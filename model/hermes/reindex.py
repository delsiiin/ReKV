"""1D RoPE and 3D M-RoPE position delta re-rotation utilities for HERMES on Transformers 5."""
from typing import Sequence
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb


def make_dynamic_cache(kv_tuples: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_tuples):
        cache.update(k.contiguous(), v.contiguous(), layer_idx)
    return cache


def contiguous_dynamic_cache(cache: DynamicCache | Sequence[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    if isinstance(cache, DynamicCache):
        for layer in cache.layers:
            if layer.get_seq_length() > 0:
                layer.keys = layer.keys.contiguous()
                layer.values = layer.values.contiguous()
        return cache
    return make_dynamic_cache(cache)


def extract_kv_tuples(cache: DynamicCache | Sequence[tuple[torch.Tensor, torch.Tensor]] | None):
    if cache is None:
        return []
    if isinstance(cache, DynamicCache):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(cache)


def get_cache_seq_len(cache) -> int:
    if cache is None:
        return 0
    if isinstance(cache, DynamicCache):
        return cache.get_seq_length()
    return cache[0][0].shape[2]


def get_cache_seq_len_per_layer(cache, num_layers: int) -> list[int]:
    if cache is None:
        return [0] * num_layers
    if isinstance(cache, DynamicCache):
        return [
            cache.layers[idx].get_seq_length() if idx < len(cache.layers) else 0
            for idx in range(num_layers)
        ]
    return [cache[idx][0].shape[2] for idx in range(len(cache))]


def truncate_dynamic_cache(cache: DynamicCache | None, target_lengths: int | Sequence[int]) -> DynamicCache | None:
    if cache is None:
        return None
    tuples = extract_kv_tuples(cache)
    truncated = []
    for layer_idx, (k_cache, v_cache) in enumerate(tuples):
        target_len = target_lengths if isinstance(target_lengths, int) else target_lengths[layer_idx]
        truncated.append((
            k_cache[:, :, :target_len, :].contiguous(),
            v_cache[:, :, :target_len, :].contiguous(),
        ))
    return make_dynamic_cache(truncated)


def get_rotary_module(llm) -> torch.nn.Module:
    if hasattr(llm, 'rotary_emb'):
        return llm.rotary_emb
    if hasattr(llm, 'model') and hasattr(llm.model, 'rotary_emb'):
        return llm.model.rotary_emb
    if hasattr(llm, 'language_model') and hasattr(llm.language_model, 'rotary_emb'):
        return llm.language_model.rotary_emb
    if hasattr(llm, 'layers') and len(llm.layers) > 0:
        attn = getattr(llm.layers[0], 'self_attn', None)
        if attn is not None and hasattr(attn, 'rotary_emb'):
            return attn.rotary_emb
    if hasattr(llm, 'model') and hasattr(llm.model, 'layers') and len(llm.model.layers) > 0:
        attn = getattr(llm.model.layers[0], 'self_attn', None)
        if attn is not None and hasattr(attn, 'rotary_emb'):
            return attn.rotary_emb
    raise AttributeError('Cannot find rotary_emb module on language model')


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if cos.dim() == 3 and x.dim() == 4:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


def rotary_delta(
    cos_old: torch.Tensor,
    sin_old: torch.Tensor,
    cos_new: torch.Tensor,
    sin_new: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute cos(new - old) and sin(new - old) for key position re-rotation."""
    cos_delta = cos_new * cos_old + sin_new * sin_old
    sin_delta = sin_new * cos_old - cos_new * sin_old
    return cos_delta, sin_delta


@torch.inference_mode()
def compute_cos_sin_1d(
    decoder,
    position_ids_1d: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_emb = get_rotary_module(decoder)
    cfg = decoder.config if hasattr(decoder, 'config') else decoder.model.config
    hidden_size = getattr(cfg, 'hidden_size', 4096)
    pos = position_ids_1d.reshape(1, -1).to(device=device, dtype=torch.long)
    dummy_h = torch.empty((1, pos.shape[1], hidden_size), device=device, dtype=dtype)
    cos, sin = rotary_emb(dummy_h, pos)
    return cos.to(dtype), sin.to(dtype)


@torch.inference_mode()
def apply_rotary_delta_1d(
    key_states: torch.Tensor,
    cos_delta: torch.Tensor,
    sin_delta: torch.Tensor,
) -> torch.Tensor:
    return apply_rotary_pos_emb_1d(key_states, cos_delta, sin_delta)


def get_mrope_section(decoder, model_config=None) -> tuple[int, int, int]:
    candidates = [getattr(decoder, 'config', None), model_config, getattr(model_config, 'text_config', None)]
    for cfg in candidates:
        if cfg is None:
            continue
        for attr in ('rope_parameters', 'rope_scaling'):
            mapping = getattr(cfg, attr, None)
            if isinstance(mapping, dict):
                sec = mapping.get('mrope_section')
                if isinstance(sec, (list, tuple)) and len(sec) == 3:
                    return tuple(int(x) for x in sec)
    return (16, 24, 24)


@torch.inference_mode()
def compute_cos_sin_3d(
    decoder,
    position_ids_3d: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_emb = get_rotary_module(decoder)
    cfg = getattr(decoder, 'config', None)
    hidden_size = getattr(cfg, 'hidden_size', None) or 4096
    if position_ids_3d.dim() == 2:
        position_ids_3d = position_ids_3d.unsqueeze(1)
    pos = position_ids_3d.to(device=device)
    dummy_h = torch.empty((1, pos.shape[-1], hidden_size), device=device, dtype=dtype)
    cos, sin = rotary_emb(dummy_h, pos)
    return cos.to(dtype), sin.to(dtype)


@torch.inference_mode()
def apply_rotary_delta_3d(
    key_states: torch.Tensor,
    cos_delta: torch.Tensor,
    sin_delta: torch.Tensor,
    mrope_section: Sequence[int],
) -> torch.Tensor:
    _, k_rot = apply_multimodal_rotary_pos_emb(
        key_states,
        key_states,
        cos_delta,
        sin_delta,
        list(mrope_section),
    )
    return k_rot


def get_qwen2_5_vl_position_ids(
    video_grid_thw: Sequence[int],
    seq_len: int,
    offset: int = 0,
    spatial_merge_size: int = 2,
    vision_config=None,
    sample_fps: float = 1.0,
) -> torch.Tensor:
    """Build [3, seq_len] 3D M-RoPE grid positions following `HERMES/inference/qwenvl_hermes.py`."""
    t, h, w = (int(video_grid_thw[0]), int(video_grid_thw[1]), int(video_grid_thw[2]))
    if vision_config is not None and hasattr(vision_config, 'spatial_merge_size'):
        spatial_merge_size = int(vision_config.spatial_merge_size)
    llm_grid_t = t
    llm_grid_h = h // spatial_merge_size
    llm_grid_w = w // spatial_merge_size

    if llm_grid_t * llm_grid_h * llm_grid_w != seq_len and t * h * w == seq_len:
        llm_grid_t, llm_grid_h, llm_grid_w = t, h, w

    if vision_config is not None:
        tokens_per_second = getattr(vision_config, 'tokens_per_second', 2)
        second_per_grid_t = 2.0 / float(sample_fps)
        range_tensor = torch.arange(llm_grid_t, dtype=torch.float32).view(-1, 1)
        expanded_range = range_tensor.expand(-1, llm_grid_h * llm_grid_w)
        time_tensor = expanded_range * second_per_grid_t * tokens_per_second
        t_index = time_tensor.flatten() + offset
    else:
        t_index = (
            torch.arange(llm_grid_t, dtype=torch.float32)
            .view(-1, 1)
            .expand(-1, llm_grid_h * llm_grid_w)
            .flatten()
            + offset
        )

    h_index = (
        torch.arange(llm_grid_h, dtype=torch.float32)
        .view(1, -1, 1)
        .expand(llm_grid_t, -1, llm_grid_w)
        .flatten()
        + offset
    )
    w_index = (
        torch.arange(llm_grid_w, dtype=torch.float32)
        .view(1, 1, -1)
        .expand(llm_grid_t, llm_grid_h, -1)
        .flatten()
        + offset
    )
    return torch.stack([t_index, h_index, w_index])
