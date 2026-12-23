"""HERMES semantic anchor query prediction and hierarchical cross-layer KV pruning."""
import re
from typing import Sequence

import torch
import torch.nn.functional as F

from .config import HermesConfig


DEFAULT_GLOBAL_QUERY = (
    'Summarize the video narrative, identifying main characters, key events, '
    'timeline changes, and the overall theme.'
)
DEFAULT_LOCAL_QUERY = (
    'Describe the current scene in detail, focusing on specific objects, '
    'fine-grained actions, and spatial relationships.'
)


def predict_next_queries(conv_history: Sequence[tuple[str, str, list[str] | None]]) -> tuple[str, str]:
    """Generate local and global semantic anchor queries conditioned on conversation history."""
    if conv_history:
        last_q, last_a, last_options = conv_history[-1]
        option_match = re.match(r'^\s*(?:\()?([A-Z])(?:\))?\.?\s*$', last_a)
        if option_match and last_options is not None:
            option_char = option_match.group(1)
            option_idx = ord(option_char) - ord('A')
            if 0 <= option_idx < len(last_options):
                last_a = last_options[option_idx]
        last_a = re.sub(r'[A-Z]\) ', '', last_a)
        last_round_history = f'Question: {last_q} Answer: {last_a}'
        global_query = (
            f'Context summary: {last_round_history}. '
            'Summarize the video narrative, identifying main characters, key events, '
            'timeline changes, and the overall theme.'
        )
        local_query = (
            f'Find recent details related to: {last_round_history}. '
            'Describe the current scene in detail, focusing on specific objects, '
            'fine-grained actions, and spatial relationships.'
        )
    else:
        global_query = DEFAULT_GLOBAL_QUERY
        local_query = DEFAULT_LOCAL_QUERY
    return local_query, global_query


def extract_mc_options(formatted_question: str | None) -> list[str] | None:
    if not formatted_question:
        return None
    option_matches = re.findall(
        r'\([A-Z]\)\s*(.+?)(?=\n\([A-Z]\)|\nThe best answer|\n*$)',
        formatted_question,
        re.DOTALL,
    )
    if not option_matches:
        return None
    return [opt.strip() for opt in option_matches]


def allocate_budget_by_depth(total_budget: int, num_layers: int) -> list[int]:
    """Allocate total visual token budget uniformly across decoder layers."""
    budget_per_layer = [total_budget // num_layers] * num_layers
    diff = total_budget - sum(budget_per_layer)
    budget_per_layer[-1] += diff
    return budget_per_layer


def layer_hierarchy_params(
    layer_idx: int,
    short_term_threshold: int,
    long_term_threshold: int,
    *,
    family: str,
) -> tuple[str, float, float]:
    """Return `(layer_type, recency_alpha, decay_k)` matching upstream per-backbone schedules."""
    if layer_idx < short_term_threshold:
        return 'short-term', 1.0, 20.0
    if layer_idx >= long_term_threshold:
        return 'long-term', 0.0, 0.0
    denom = max(long_term_threshold - short_term_threshold, 1)
    progress = (layer_idx - short_term_threshold) / denom
    if family == 'qwen2_5_vl':
        return 'mid-term', 0.75 - 0.6 * progress, 20.0 - 12.0 * progress
    return 'mid-term', 1.0 - 0.9 * progress, 20.0 - 19.5 * progress


def compute_keep_indices_from_visual_attentions(
    visual_attentions_per_layer: Sequence[torch.Tensor],
    visual_start_idx: int,
    num_keep: int,
    config: HermesConfig,
    *,
    family: str,
    device: torch.device,
) -> list[list[int]]:
    """Compute sorted per-layer keep indices with recency blending and top-down refinement."""
    num_layers = len(visual_attentions_per_layer)
    short_term_threshold = int(num_layers * config.short_term_ratio)
    long_term_threshold = int(num_layers * (1.0 - config.long_term_ratio))

    total_budget = num_keep * num_layers
    budget_per_layer = allocate_budget_by_depth(total_budget, num_layers)

    layer_raw_scores: list[torch.Tensor] = []
    layer_configs: list[dict] = []

    for layer_idx, visual_attn_weights in enumerate(visual_attentions_per_layer):
        layer_type, layer_recency_alpha, k = layer_hierarchy_params(
            layer_idx,
            short_term_threshold,
            long_term_threshold,
            family=family,
        )
        num_visual_tokens = int(visual_attn_weights.shape[0])
        layer_budget = budget_per_layer[layer_idx]
        if layer_type == 'long-term':
            layer_budget = max(0, layer_budget - 1)

        positions = torch.arange(num_visual_tokens, device=device, dtype=torch.float32)
        time_distances = (num_visual_tokens - 1 - positions) / max(num_visual_tokens - 1, 1)
        recency_weights = torch.exp(-k * time_distances)

        attn_norm = (visual_attn_weights - visual_attn_weights.min()) / (
            visual_attn_weights.max() - visual_attn_weights.min() + 1e-6
        )
        recency_norm = (recency_weights - recency_weights.min()) / (
            recency_weights.max() - recency_weights.min() + 1e-6
        )
        raw_score = attn_norm * (1.0 - layer_recency_alpha) + recency_norm * layer_recency_alpha

        layer_raw_scores.append(raw_score)
        layer_configs.append({
            'budget': min(layer_budget, num_visual_tokens),
            'layer_type': layer_type,
            'visual_start_idx': visual_start_idx,
        })

    refined_scores = [s.clone() for s in layer_raw_scores]
    for i in range(len(refined_scores) - 2, -1, -1):
        current_type = layer_configs[i]['layer_type']
        if current_type == 'long-term':
            gamma = config.gamma_long
        elif current_type == 'mid-term':
            gamma = config.gamma_mid
        else:
            gamma = config.gamma_short

        score_current = refined_scores[i]
        score_next = refined_scores[i + 1]
        if score_current.shape[0] != score_next.shape[0] and score_current.shape[0] > 0 and score_next.shape[0] > 0:
            score_next_interp = F.interpolate(
                score_next.view(1, 1, -1),
                size=score_current.shape[0],
                mode='linear',
                align_corners=False,
            ).view(-1)
            refined_scores[i] = (1.0 - gamma) * score_current + gamma * score_next_interp
        else:
            refined_scores[i] = (1.0 - gamma) * score_current + gamma * score_next

    keep_indices_all_layers: list[list[int]] = []
    prefix_indices = torch.arange(visual_start_idx, device=device, dtype=torch.long)
    for layer_idx, score in enumerate(refined_scores):
        cfg = layer_configs[layer_idx]
        actual_num_keep = cfg['budget']
        start_idx = cfg['visual_start_idx']
        if actual_num_keep > 0:
            topk_indices_relative = torch.topk(score, actual_num_keep, sorted=False)[1]
            topk_indices_absolute = topk_indices_relative + start_idx
            topk_indices_absolute_sorted = torch.sort(topk_indices_absolute)[0]
            keep_indices = torch.cat([prefix_indices, topk_indices_absolute_sorted]).tolist()
        else:
            keep_indices = prefix_indices.tolist()
        keep_indices_all_layers.append(keep_indices)
    return keep_indices_all_layers


def prune_kv_cache_by_attention(
    attn_weights_local: Sequence[torch.Tensor],
    attn_weights_global: Sequence[torch.Tensor],
    attn_weights_mixed: Sequence[torch.Tensor],
    *,
    visual_start_idx: int,
    num_keep: int,
    config: HermesConfig,
    family: str,
    device: torch.device,
) -> list[list[int]]:
    """Reference 3-query interface compatible with upstream `prune_kv_cache_by_attention`."""
    num_layers = len(attn_weights_local)
    short_term_threshold = int(num_layers * config.short_term_ratio)
    long_term_threshold = int(num_layers * (1.0 - config.long_term_ratio))

    question_len_local = attn_weights_local[0].shape[2]
    question_len_global = attn_weights_global[0].shape[2]
    question_len_mixed = attn_weights_mixed[0].shape[2]

    visual_attns: list[torch.Tensor] = []
    for layer_idx in range(num_layers):
        if layer_idx < short_term_threshold:
            layer_attn = attn_weights_local[layer_idx]
            q_len = question_len_local
        elif layer_idx >= long_term_threshold:
            layer_attn = attn_weights_global[layer_idx]
            q_len = question_len_global
        else:
            layer_attn = attn_weights_mixed[layer_idx]
            q_len = question_len_mixed
        visual_attns.append(layer_attn[0].mean(dim=0)[:, visual_start_idx : -q_len].mean(dim=0))

    return compute_keep_indices_from_visual_attentions(
        visual_attentions_per_layer=visual_attns,
        visual_start_idx=visual_start_idx,
        num_keep=num_keep,
        config=config,
        family=family,
        device=device,
    )
