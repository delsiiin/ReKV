"""Incremental equivalent of observation's historical-EMA segmenter."""
import math
import importlib.util

import torch

from observation.segments import EPSILON, vision_frame_distances

_HAS_TRITON = importlib.util.find_spec('triton') is not None


class OnlineSegmenter:
    def __init__(self, alpha=.2, min_frames=1, max_frames=32):
        if not 0 < alpha <= 1 or not 1 <= min_frames <= max_frames:
            raise ValueError('Invalid segment limits or EMA alpha')
        self.alpha, self.min_frames, self.max_frames = alpha, min_frames, max_frames
        self.previous = None
        self.ema = None
        self.count = 0

    def push(self, patches):
        """Return a boundary BEFORE this frame; caller closes at the cap AFTER it."""
        distances, self.previous = vision_frame_distances(patches[None], self.previous)
        boundary = False
        if len(distances):
            distance = float(distances[0])
            if not math.isfinite(distance):
                raise ValueError('Nonfinite visual distance')
            boundary = (self.ema is not None and distance > max(EPSILON, self.ema)
                        and self.count >= self.min_frames)
            self.ema = distance if self.ema is None else (1-self.alpha)*self.ema + self.alpha*distance
        if boundary:
            self.count = 0
        self.count += 1
        return boundary

    def close(self):
        self.count = 0  # Preserve EMA and the preceding visual frame.


def _fused_frame_query_mean_supported(query):
    return (query.is_cuda and torch.version.cuda is not None
            and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and 0 < query.shape[-1] <= 256 and 0 < query.shape[1] <= 4096
            and _HAS_TRITON)


def frame_query_mean(query):
    """Detached FP32 pre-RoPE frame mean: [Q heads, tokens, D] -> [Q heads, D]."""
    if query.ndim != 3 or min(query.shape) < 1 or not query.is_floating_point():
        raise ValueError('Expected nonempty floating [query heads, tokens, dim] Query')
    with torch.autocast(device_type=query.device.type, enabled=False):
        if _fused_frame_query_mean_supported(query):
            from .scoring_kernels import frame_query_mean as fused_mean
            return fused_mean(query)
        return query.float().mean(dim=1).detach()


def frame_query_stats(query):
    """Detached FP32 pre-RoPE frame mean and variance: [Q heads, tokens, D] -> [2, Q heads, D]."""
    if query.ndim != 3 or min(query.shape) < 1 or not query.is_floating_point():
        raise ValueError('Expected nonempty floating [query heads, tokens, dim] Query')
    with torch.autocast(device_type=query.device.type, enabled=False):
        if _fused_frame_query_mean_supported(query):
            from .scoring_kernels import frame_query_stats as fused_stats
            return fused_stats(query)
        qf = query.float()
        q_ref = qf[:, :1, :]
        dq = qf - q_ref
        dq_mean = dq.mean(dim=1)
        mean = q_ref.squeeze(1) + dq_mean
        var = ((dq * dq).mean(dim=1) - dq_mean * dq_mean).clamp(min=0.0)
        return torch.stack((mean, var), dim=0).detach().contiguous()


def summary_scores(query, key, *, headwise=False):
    """FP32 scores; Q=[summary tokens, query heads, d], K=[kv heads, tokens, d]."""
    if query.ndim != 3 or key.ndim != 3 or not len(query):
        raise ValueError('Empty or malformed summary Q/K')
    heads, kv_heads, dim = query.shape[1], key.shape[0], key.shape[-1]
    if heads % kv_heads or query.shape[-1] != dim:
        raise ValueError('Invalid GQA head mapping')
    query = query.to(device=key.device, dtype=torch.float32)
    key = key.float()
    if not torch.isfinite(query).all() or not torch.isfinite(key).all():
        raise ValueError('Nonfinite summary Q/K')
    # Pool queries within each GQA group, preserving independent KV heads.
    with torch.autocast(device_type=key.device.type, enabled=False):
        q = query.mean(0).reshape(kv_heads, heads // kv_heads, dim).mean(1)
        if not headwise:
            return torch.einsum('hd,hnd->n', q, key) / (kv_heads * math.sqrt(dim))
        return torch.einsum('hd,hnd->hn', q, key) / math.sqrt(dim)


def segment_summary_scores(query, keys, *, headwise=False):
    """Score equally shaped frames in one layer, pooling its Query only once.

    Return FP32 [frames, tokens], or [frames, kv_heads, tokens] with headwise=True.
    Only one layer's FP32 keys are materialized at a time by the cache caller.
    """
    if not keys or query.ndim != 3 or not len(query):
        raise ValueError('Empty or malformed summary Q/K')
    key = keys[0]
    if key.ndim != 3 or any(k.shape != key.shape or k.device != key.device for k in keys):
        raise ValueError('Scoring keys must have matching frame shapes and devices')
    kv_heads, _, dim = key.shape
    heads = query.shape[1]
    if kv_heads < 1 or dim < 1 or heads < 1 or heads % kv_heads or query.shape[-1] != dim:
        raise ValueError('Invalid GQA head mapping')
    query = query.to(device=key.device, dtype=torch.float32)
    batch = torch.stack(keys).float()
    # One host synchronization per layer instead of two per frame/layer.
    if not (torch.isfinite(query).all() & torch.isfinite(batch).all()):
        raise ValueError('Nonfinite summary Q/K')
    with torch.autocast(device_type=key.device.type, enabled=False):
        q = query.mean(0).reshape(kv_heads, heads // kv_heads, dim).mean(1)
        if not headwise:
            return torch.einsum('hd,fhnd->fn', q, batch) / (kv_heads * math.sqrt(dim))
        return torch.einsum('hd,fhnd->fhn', q, batch) / math.sqrt(dim)


def _fused_frame_scores_supported(query, keys):
    key = keys[0]
    return (key.is_cuda and torch.version.cuda is not None and 0 < key.shape[-1] <= 256
            and all(k.dtype == key.dtype and not k.requires_grad for k in keys)
            and key.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not query.requires_grad and _HAS_TRITON)


def segment_frame_query_scores(query, keys, *, headwise=False):
    """Mean pre-softmax logits over frame queries and each GQA group.

    Q=[frames, query heads, d], keys=list of [kv heads, tokens, d].
    Each query/head scores every token in the segment, without softmax or a
    causal mask. Return [frames, tokens], or [frames, kv_heads, tokens] in headwise mode.
    """
    return _frame_query_scores(query, keys, headwise=headwise)


def frame_local_query_scores(query, keys, *, headwise=True):
    """Score each frame with only its own Query mean, batched across frames.

    Q=[frames, query heads, d], K=list of [kv heads, tokens, d].
    Average within each GQA group after the dot product; return FP32
    [frames, kv heads, tokens], or average all heads for [frames, tokens]
    with headwise=False. Scores are independent of the other batch members.
    """
    return _frame_query_scores(query, keys, headwise=headwise, frame_local=True)


def _frame_query_scores(query, keys, *, headwise, frame_local=False):
    if not keys or query.ndim != 3 or len(query) != len(keys):
        raise ValueError('Expected one Query mean per frame')
    key = keys[0]
    if key.ndim != 3 or any(k.shape != key.shape or k.device != key.device for k in keys):
        raise ValueError('Scoring keys must have matching frame shapes and devices')
    kv_heads, tokens, dim = key.shape
    heads = query.shape[1]
    if min(kv_heads, tokens, dim, heads) < 1 or heads % kv_heads or query.shape[-1] != dim:
        raise ValueError('Invalid GQA head mapping')
    with torch.autocast(device_type=key.device.type, enabled=False):
        if headwise and _fused_frame_scores_supported(query, keys):
            from .scoring_kernels import frame_query_scores
            return frame_query_scores(query, keys, frame_local=frame_local)
        query = query.to(device=key.device, dtype=torch.float32)
        key = (torch.stack(keys) if frame_local else torch.cat(keys, dim=1)).float()
        if not (torch.isfinite(query).all() & torch.isfinite(key).all()):
            raise ValueError('Nonfinite frame Q/K')
        # Keep frame queries and GQA heads separate until after the dot product.
        # Grouped contraction avoids repeating the entire Key tensor per Q head.
        q = query.reshape(len(keys), kv_heads, heads // kv_heads, dim)
        if frame_local:
            logits = torch.einsum('fhgd,fhnd->fhgn', q, key) / math.sqrt(dim)
            scores = logits.mean(dim=2)
            if not headwise:
                scores = scores.mean(dim=1)
            if not torch.isfinite(scores).all():
                raise ValueError('Nonfinite frame attention scores')
            return scores
        logits = torch.einsum('fhgd,hnd->hgfn', q, key) / math.sqrt(dim)
        scores = logits.mean(dim=2).mean(dim=1) if headwise else logits.mean(dim=2).mean(dim=(0, 1))
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite frame attention scores')
        return (scores.reshape(kv_heads, len(keys), tokens).permute(1, 0, 2).contiguous()
                if headwise else scores.reshape(len(keys), tokens))


def frame_info_nucleus_scores(query_stats, keys, values, *, headwise=True, frame_local=True, cumulant_cap=4.0):
    """Compute Stage 1 Cumulant + Value-Innovation functional information scores `(psi, y_norms)`.

    `query_stats` is `[frames, 2, Q_heads, D]` (mean & var) or `[frames, Q_heads, D]` (mean only).
    `keys` and `values` are lists of `[kv_heads, tokens, D]` tensors.
    Returns `(psi[frames, kv_heads, tokens], y_norms[frames, kv_heads])` when `headwise=True`,
    or `(psi[frames, tokens], y_norms[frames])` when `headwise=False`.
    """
    if not keys or len(values) != len(keys) or len(query_stats) != len(keys):
        raise ValueError('Expected matching per-frame query stats, keys, and values')
    key0 = keys[0]
    if (key0.ndim != 3
            or any(k.shape != key0.shape or k.device != key0.device for k in keys)
            or any(v.shape != key0.shape or v.device != key0.device for v in values)):
        raise ValueError('Scoring keys and values must have matching frame shapes and devices')
    kv_heads, tokens, dim = key0.shape
    with torch.autocast(device_type=key0.device.type, enabled=False):
        qs = query_stats.to(device=key0.device, dtype=torch.float32)
        if qs.ndim == 4 and qs.shape[1] == 2:
            q_mean, q_var = qs[:, 0], qs[:, 1].clamp(min=0.0)
        elif qs.ndim == 3:
            q_mean, q_var = qs, torch.zeros_like(qs)
        else:
            raise ValueError('Expected [frames, 2, Q_heads, D] or [frames, Q_heads, D] query_stats')
        q_heads = q_mean.shape[1]
        if min(kv_heads, tokens, dim, q_heads) < 1 or q_heads % kv_heads or q_mean.shape[-1] != dim:
            raise ValueError('Invalid GQA head mapping for frame_info_nucleus')
        k_t = torch.stack(keys).float()
        v_t = torch.stack(values).float()
        if not (torch.isfinite(q_mean).all() & torch.isfinite(q_var).all()
                & torch.isfinite(k_t).all() & torch.isfinite(v_t).all()):
            raise ValueError('Nonfinite frame Q/K/V')
        group = q_heads // kv_heads
        if frame_local:
            q_hat = q_mean.reshape(len(keys), kv_heads, group, dim).mean(dim=2)
            q_var_hat = q_var.reshape(len(keys), kv_heads, group, dim).mean(dim=2)
        else:
            # Segment-wide query prior: pool mean & total variance (law of total variance) across segment frames.
            qm_g = q_mean.reshape(len(keys), kv_heads, group, dim)
            qv_g = q_var.reshape(len(keys), kv_heads, group, dim)
            seg_mean = qm_g.mean(dim=0, keepdim=True)
            seg_var = qv_g.mean(dim=0, keepdim=True) + (qm_g - seg_mean).square().mean(dim=0, keepdim=True)
            q_hat = seg_mean.mean(dim=2).expand(len(keys), -1, -1)
            q_var_hat = seg_var.mean(dim=2).expand(len(keys), -1, -1)

        k_ref = k_t[:, :, :1, :]
        k_mean = k_ref + (k_t - k_ref).mean(dim=2, keepdim=True)
        dk = k_t - k_mean
        lin = (dk * q_hat.unsqueeze(2)).sum(dim=-1) / math.sqrt(dim)
        quad = ((dk * dk * q_var_hat.unsqueeze(2)).sum(dim=-1) * (0.5 / float(dim))).clamp(max=float(cumulant_cap))
        raw_logits = lin + quad
        l_mean = raw_logits.mean(dim=-1, keepdim=True)
        l_std = ((raw_logits - l_mean).square().mean(dim=-1, keepdim=True)).clamp(min=0.0).sqrt()
        logits = raw_logits / l_std.clamp(min=1.0)
        pi = torch.softmax(logits, dim=-1)
        y_mean = torch.einsum('fhn,fhnd->fhd', pi, v_t)
        y_norms = y_mean.norm(dim=-1)
        psi = pi * (v_t - y_mean.unsqueeze(2)).norm(dim=-1)
        if not (torch.isfinite(psi).all() & torch.isfinite(y_norms).all()):
            raise ValueError('Nonfinite frame information-nucleus scores')
        if not headwise:
            return psi.mean(dim=1), y_norms.mean(dim=1)
        return psi, y_norms


def compute_info_nucleus_mask(psi, y_norms, *, nucleus_mass=0.78, dispersion_tau=0.05,
                              min_keep_ratio=0.08, max_keep_ratio=0.75):
    """Exact 18-step monotonic threshold bisection matching `_partition_info_nucleus`."""
    tokens = psi.shape[-1]
    k_min = max(1, min(tokens, int(tokens * float(min_keep_ratio))))
    k_max = max(k_min, min(tokens, int(tokens * float(max_keep_ratio))))
    z_v = psi.sum(dim=-1, keepdim=True)
    y_n = y_norms.unsqueeze(-1).clamp(min=0.0)
    eta_v = z_v / (z_v + float(dispersion_tau) * y_n + 1e-12)
    target_mass = float(nucleus_mass) * eta_v * z_v
    max_psi = psi.amax(dim=-1, keepdim=True)

    lo = torch.zeros_like(max_psi)
    hi = max_psi.clone()
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        m_mask = psi >= mid
        mass = torch.where(m_mask, psi, torch.zeros_like(psi)).sum(dim=-1, keepdim=True)
        cnt = m_mask.sum(dim=-1, keepdim=True)
        can_raise = ((mass >= target_mass) & (cnt >= k_min)) | (cnt > k_max)
        lo = torch.where(can_raise, mid, lo)
        hi = torch.where(can_raise, hi, mid)

    raw_high = psi >= lo
    raw_cnt = raw_high.sum(dim=-1, keepdim=True)
    strict_high = psi > hi
    strict_cnt = strict_high.sum(dim=-1, keepdim=True)
    tie_mask = raw_high & (~strict_high)
    tie_rank = tie_mask.to(torch.int32).cumsum(dim=-1)
    capped_high = strict_high | (tie_mask & (tie_rank <= (k_max - strict_cnt).clamp(min=0)))
    idx = torch.arange(tokens, device=psi.device).view(*((1,) * (psi.ndim - 1)), tokens)
    zero_fallback = idx < k_min
    return torch.where(max_psi <= 0.0, zero_fallback, torch.where(raw_cnt > k_max, capped_high, raw_high))
