"""Dual-signal (attention + temporal frequency) token importance and deduplication."""
from typing import Dict, List, Optional, Tuple

from logzero import logger
import torch

from .config import MuKVConfig


def target_layer_index(n_layers: int, strategy: str = 'last') -> int:
    if strategy == 'last':
        return n_layers - 1
    if strategy == 'second_last':
        return n_layers - 2 if n_layers >= 2 else n_layers - 1
    if strategy == 'middle':
        return n_layers // 2
    return n_layers - 1


def compute_fft_importance(
    kv_layers: List[Tuple[torch.Tensor, torch.Tensor]],
    init_len: int = 0,
    method: str = 'fft',
    layer_idx: Optional[int] = None,
) -> torch.Tensor:
    """Compute per-token temporal variation / high-frequency energy from post-RoPE keys."""
    del init_len  # `kv_layers` already excludes the initial prompt prefix.
    target_k = kv_layers[-1][0] if layer_idx is None else kv_layers[layer_idx][0]
    k_avg = target_k.mean(dim=(0, 1))  # (seq_len, head_dim)

    if method == 'diff':
        diff = torch.diff(k_avg, dim=0, prepend=k_avg[0:1])
        fft_importance = diff.norm(dim=-1)
    elif method == 'fft':
        k_transposed = k_avg.T  # (head_dim, seq_len)
        original_dtype = k_transposed.dtype
        if k_avg.shape[0] < 2:
            fft_importance = torch.zeros(k_avg.shape[0], device=k_avg.device, dtype=original_dtype)
        else:
            if k_transposed.dtype in (torch.float16, torch.bfloat16):
                k_transposed = k_transposed.float()
            fft_result = torch.fft.rfft(k_transposed, dim=-1)
            magnitude = torch.abs(fft_result)
            freq_bins = magnitude.shape[-1]
            high_freq_start = max(1, freq_bins // 2)
            high_freq_mask = torch.zeros_like(magnitude)
            high_freq_mask[:, high_freq_start:] = magnitude[:, high_freq_start:]
            high_freq_component = torch.fft.irfft(
                high_freq_mask * torch.exp(1j * torch.angle(fft_result)),
                n=k_avg.shape[0],
                dim=-1,
            )
            fft_importance = torch.abs(high_freq_component).mean(dim=0)
            if fft_importance.dtype != original_dtype:
                fft_importance = fft_importance.to(original_dtype)
    elif method == 'spectral_entropy':
        k_transposed = k_avg.T
        original_dtype = k_transposed.dtype
        if k_transposed.dtype in (torch.float16, torch.bfloat16):
            k_transposed = k_transposed.float()
        fft_result = torch.fft.rfft(k_transposed, dim=-1)
        power_spectrum = torch.abs(fft_result) ** 2
        prob = power_spectrum / (power_spectrum.sum(dim=-1, keepdim=True) + 1e-10)
        entropy = -(prob * torch.log(prob + 1e-10)).sum(dim=-1)
        fft_importance = entropy.mean().expand(k_avg.shape[0])
        if fft_importance.dtype != original_dtype:
            fft_importance = fft_importance.to(original_dtype)
    else:
        raise ValueError(f'Unknown FFT method: {method}')

    return (fft_importance - fft_importance.min()) / (fft_importance.max() - fft_importance.min() + 1e-8)


def compute_token_importance(
    attentions: Tuple[torch.Tensor, ...],
    kv_layers: List[Tuple[torch.Tensor, torch.Tensor]],
    init_len: int,
    granularity: int,
    *,
    importance_method: str = 'attention_fft_weighted',
    fft_enabled: bool = True,
    fft_method: str = 'fft',
    attention_weights: Optional[Dict[int, float]] = None,
    fft_weights: Optional[Dict[int, float]] = None,
    attention_layer_strategy: str = 'last',
    use_unified_layer: bool = False,
    return_components: bool = False,
):
    """Fuse incoming attention importance and temporal frequency importance."""
    n_layers = len(attentions)
    if attention_layer_strategy == 'last':
        selected_attns = [attentions[-1]]
    elif attention_layer_strategy == 'second_last':
        selected_attns = [attentions[-2]] if n_layers >= 2 else [attentions[-1]]
    elif attention_layer_strategy == 'last_5':
        selected_attns = list(attentions[-5:]) if n_layers >= 5 else list(attentions)
    elif attention_layer_strategy == 'middle':
        selected_attns = [attentions[n_layers // 2]]
    elif attention_layer_strategy == 'all_layers':
        selected_attns = list(attentions)
    else:
        selected_attns = [attentions[-1]]

    if len(selected_attns) == 1:
        attn_importance = selected_attns[0].mean(dim=0).mean(dim=0).sum(dim=0)
    elif attention_layer_strategy == 'all_layers':
        attn_importance = torch.zeros(
            attentions[0].shape[-1], device=attentions[0].device, dtype=attentions[0].dtype
        )
        for attn in selected_attns:
            attn_importance += attn.mean(dim=0).mean(dim=0).sum(dim=0)
        attn_importance = attn_importance / len(selected_attns)
    else:
        weights = [0.1, 0.15, 0.2, 0.25, 0.3][-len(selected_attns):]
        attn_importance = torch.zeros(
            attentions[0].shape[-1], device=attentions[0].device, dtype=attentions[0].dtype
        )
        for w, attn in zip(weights, selected_attns):
            attn_importance += w * attn.mean(dim=0).mean(dim=0).sum(dim=0)

    attn_importance = attn_importance[init_len:]

    if importance_method == 'attention_only' or not fft_enabled:
        if return_components:
            attn_norm = (attn_importance - attn_importance.min()) / (
                attn_importance.max() - attn_importance.min() + 1e-8
            )
            return attn_importance, attn_norm, None
        return attn_importance

    fft_layer_idx = target_layer_index(n_layers, attention_layer_strategy) if use_unified_layer else None
    fft_importance = compute_fft_importance(kv_layers, init_len, fft_method, layer_idx=fft_layer_idx)

    if importance_method == 'fft_only':
        if return_components:
            return fft_importance, None, fft_importance
        return fft_importance

    alpha = (attention_weights or {}).get(granularity, 0.7)
    beta = (fft_weights or {}).get(granularity, 0.3)

    if attn_importance.shape[0] != fft_importance.shape[0]:
        logger.warning(
            f'Length mismatch: attn={attn_importance.shape[0]}, fft={fft_importance.shape[0]}'
        )
        min_len = min(attn_importance.shape[0], fft_importance.shape[0])
        attn_importance = attn_importance[:min_len]
        fft_importance = fft_importance[:min_len]

    attn_norm = (attn_importance - attn_importance.min()) / (
        attn_importance.max() - attn_importance.min() + 1e-8
    )
    fft_norm = fft_importance
    combined = alpha * attn_norm + beta * fft_norm
    if return_components:
        return combined, attn_norm, fft_norm
    return combined


def select_tokens_with_dedup(
    full_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
    importance_scores: torch.Tensor,
    target_k: int,
    similarity_threshold: float,
    *,
    dedup_enabled: bool = False,
) -> torch.Tensor:
    """Select top-k tokens with optional cosine-similarity redundancy suppression."""
    seq_len = importance_scores.shape[0]
    candidate_k = min(int(target_k * 1.2), seq_len)
    candidate_indices = importance_scores.topk(candidate_k).indices.long().contiguous()

    if not dedup_enabled or candidate_k <= target_k:
        return candidate_indices[:target_k].contiguous()

    last_layer_k = full_kvs[-1][0].mean(dim=1).squeeze(0)
    candidate_k_vectors = last_layer_k[candidate_indices]
    norms = candidate_k_vectors.norm(dim=1, keepdim=True)
    norms = torch.where(norms == 0, torch.ones_like(norms), norms)
    candidate_k_norm = candidate_k_vectors / norms
    sim_matrix = torch.mm(candidate_k_norm, candidate_k_norm.t())

    keep_mask = torch.ones(candidate_k, dtype=torch.bool, device=sim_matrix.device)
    for i in range(candidate_k):
        if not keep_mask[i]:
            continue
        for j in range(i + 1, candidate_k):
            if sim_matrix[i, j] > similarity_threshold:
                idx_i = candidate_indices[i]
                idx_j = candidate_indices[j]
                if importance_scores[idx_i] < importance_scores[idx_j]:
                    keep_mask[i] = False
                    break
                keep_mask[j] = False

    kept_indices = candidate_indices[keep_mask]
    if len(kept_indices) > target_k:
        kept_importance = importance_scores[kept_indices]
        final_positions = kept_importance.topk(target_k).indices
        return kept_indices[final_positions]
    return kept_indices


def compress_block_kv(
    full_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
    attentions: Optional[Tuple[torch.Tensor, ...]],
    init_len: int,
    granularity: int,
    config: MuKVConfig,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, dict]:
    """Compress a single granularity block and compute its representative vector."""
    batch_size = full_kvs[0][0].shape[0]
    actual_seq_len = full_kvs[0][0].shape[2]
    device = full_kvs[0][0].device

    if not config.enable_compression:
        repr_vector = full_kvs[-1][0].mean(dim=2).reshape(batch_size, -1).squeeze(0)
        all_indices = torch.arange(actual_seq_len, device=device, dtype=torch.long)
        info = {
            'original_tokens': granularity,
            'kept_tokens': actual_seq_len,
            'compression_ratio': actual_seq_len / granularity if granularity > 0 else 1.0,
        }
        return full_kvs, repr_vector, all_indices, info

    if not attentions:
        raise ValueError('Token compression requires attention weights from eager decoder forward')

    importance_scores = compute_token_importance(
        attentions,
        full_kvs,
        init_len,
        granularity,
        importance_method=config.importance_method,
        fft_enabled=config.fft_enabled,
        fft_method=config.fft_method,
        attention_weights=config.attention_weights,
        fft_weights=config.fft_weights,
        attention_layer_strategy=config.attention_layer_strategy,
        use_unified_layer=config.use_unified_layer,
    )

    if importance_scores.dim() > 1:
        importance_scores = importance_scores.squeeze()
        if importance_scores.dim() > 1:
            importance_scores = importance_scores.flatten()

    if importance_scores.shape[0] != actual_seq_len:
        if importance_scores.shape[0] > actual_seq_len:
            importance_scores = importance_scores[-actual_seq_len:]
        else:
            padding_len = actual_seq_len - importance_scores.shape[0]
            min_val = importance_scores.min().item() if importance_scores.numel() else 0.0
            padding = torch.full(
                (padding_len,), min_val, device=importance_scores.device, dtype=importance_scores.dtype
            )
            importance_scores = torch.cat([importance_scores, padding])

    keep_ratio = config.keep_ratios.get(granularity, 0.5)
    target_k = int(actual_seq_len * keep_ratio)

    final_indices = select_tokens_with_dedup(
        full_kvs,
        importance_scores,
        target_k,
        config.dedup_threshold,
        dedup_enabled=config.dedup_enabled,
    ).to(device)

    max_idx = final_indices.max().item() if len(final_indices) > 0 else -1
    if max_idx >= actual_seq_len:
        final_indices = final_indices[final_indices < actual_seq_len]
    if len(final_indices) == 0:
        final_indices = torch.arange(actual_seq_len, device=device, dtype=torch.long)

    final_indices, _ = torch.sort(final_indices)

    compressed_kvs = []
    for k, v in full_kvs:
        layer_seq_len = k.shape[2]
        valid = final_indices[final_indices < layer_seq_len]
        if len(valid) == 0:
            valid = torch.arange(layer_seq_len, device=k.device, dtype=torch.long)
        compressed_kvs.append((k[:, :, valid, :], v[:, :, valid, :]))

    repr_vector = compressed_kvs[-1][0].mean(dim=2).reshape(batch_size, -1).squeeze(0)
    info = {
        'original_tokens': granularity,
        'kept_tokens': len(final_indices),
        'compression_ratio': len(final_indices) / granularity if granularity > 0 else 1.0,
        'importance_mean': importance_scores.mean().item(),
        'importance_std': importance_scores.std().item() if importance_scores.numel() > 1 else 0.0,
    }
    return compressed_kvs, repr_vector, final_indices, info
