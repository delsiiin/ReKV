"""Single-writer immutable frame cache with optional CPU storage for evicted frames."""
from bisect import bisect_left
from dataclasses import dataclass, is_dataclass, replace
from collections.abc import Callable
from operator import attrgetter
import heapq
import math
import importlib.util
import sys
import time
import weakref

import torch

from .quantization import PackedKV, CompactPackedKV
from .segments import (
    summary_scores, segment_summary_scores, segment_frame_query_scores,
    frame_local_query_scores, frame_info_nucleus_scores, compute_info_nucleus_mask,
)
from .profiling import measure
from .accounting import MemoryLedger, TrackedDict, fp16_kv_bytes_per_token
from .rotary import mrope_section_of, rotate_at, rotate_temporal_delta


_SINK_OWNERS: dict[int, weakref.ReferenceType] = {}
_DEFAULT_R8 = 6.0 * 257.0 / (65535.0 * math.sqrt(12.0))
_DISTORTION_EXPONENT = 1.25
_NOVELTY_CLAMP = 4.0
_NOVELTY_POWER = 1.0
_QA_DECAY = 0.9
_QA_LIFT_CAP = 16.0
_LN2 = math.log(2.0)
_FRAME_QUERY_STRATEGIES = ('frame_mean_query', 'frame_info_nucleus')
_ALL_SCORING_STRATEGIES = ('summary', 'frame_mean_query', 'frame_info_nucleus')
_ALL_RATE_POLICIES = ('legacy', 'info_bottleneck')
_HAS_TRITON = importlib.util.find_spec('triton') is not None


@dataclass(slots=True)
class _FrameRateStats:
    novelty_ready: bool = False
    rel_novelty: float = 1.0
    r8_ready: bool = False
    r8_exact: bool = False
    r8_group_size: int = 0
    r8: float = _DEFAULT_R8
    qa_prob: float = 0.0
    hit_score: float = 0.0
    max_bits: int = -1
    lower_summary: tuple | None = None
    head_evict_summary: tuple | None = None
    frame_evict_summary: tuple | None = None


def _unpacked_grouped_spans(hk, hv, group_size, *, is_compact=True, sqrt_weight=False):
    """Compute exact per-group 16-bit scale spans for K (along tokens) and V (along channels).

    When `sqrt_weight=True`, each group's span is multiplied by `sqrt(valid_group_len)` so
    `k_span.square().sum() / hk.numel()` and `v_span.square().sum() / hv.numel()` give the
    exact element-weighted mean squared 16-bit step without tail-group bias.
    """
    tok_dim = 0 if is_compact else 1
    ch_dim = -1
    n = hk.shape[tok_dim]
    d = hv.shape[ch_dim]
    if n <= group_size:
        k_span = ((hk.amax(dim=tok_dim).float() - hk.amin(dim=tok_dim).float()).clamp(min=1e-5) / 65535.0).clamp(max=1e5)
        if sqrt_weight:
            k_span = k_span * math.sqrt(n)
    else:
        k_parts = []
        for start in range(0, n, group_size):
            seg = hk[start:start + group_size] if is_compact else hk[:, start:start + group_size]
            span = ((seg.amax(dim=tok_dim).float() - seg.amin(dim=tok_dim).float()).clamp(min=1e-5) / 65535.0).clamp(max=1e5)
            if sqrt_weight:
                span = span * math.sqrt(seg.shape[tok_dim])
            k_parts.append(span)
        k_span = torch.cat(k_parts, dim=-1)
    if d <= group_size:
        v_span = ((hv.amax(dim=ch_dim).float() - hv.amin(dim=ch_dim).float()).clamp(min=1e-5) / 65535.0).clamp(max=1e5)
        if sqrt_weight:
            v_span = v_span * math.sqrt(d)
    else:
        v_parts = []
        for start in range(0, d, group_size):
            seg = hv[..., start:start + group_size]
            span = ((seg.amax(dim=ch_dim).float() - seg.amin(dim=ch_dim).float()).clamp(min=1e-5) / 65535.0).clamp(max=1e5)
            if sqrt_weight:
                span = span * math.sqrt(seg.shape[ch_dim])
            v_parts.append(span)
        v_span = torch.cat(v_parts, dim=-1)
    return k_span, v_span


def _packed_centered_weighted(scale, offset, length, group_size, levels):
    """Return element-weighted `(scale_w, mid_centered_w, denom)` removing per-row DC bias."""
    if scale.numel() == 0 or length <= 0:
        z = scale.new_zeros((1,))
        return z, z, 1
    num_groups = (length + group_size - 1) // group_size
    if num_groups <= 1:
        # Single group per row: between-group midpoint variance along the grouped axis is identically zero.
        return scale.reshape(-1), scale.new_zeros((1,)), max(scale.numel(), 1)
    rem = length - (num_groups - 1) * group_size
    rows = scale.numel() // num_groups
    s2 = scale.reshape(rows, num_groups)
    o2 = offset.reshape(rows, num_groups)
    w = torch.full((num_groups,), float(group_size), dtype=torch.float32, device=scale.device)
    w[-1] = float(rem)
    sw = w.sqrt()
    mid = s2 * (0.5 * levels) - o2
    mid_mean = (mid * w).sum(dim=-1, keepdim=True) / float(length)
    dm_w = ((mid - mid_mean) * sw).reshape(-1)
    s_w = (s2 * sw).reshape(-1)
    return s_w, dm_w, max(rows * length, 1)


def _combine_decoupled_r8_tensor(d8_k, sigma_k, d8_v, sigma_v):
    """Combine decoupled K and V centered relative 8-bit quantization noise ratios."""
    sqrt12 = math.sqrt(12.0)
    k_deg = (sigma_k < 1e-6) & (d8_k <= 1e-7)
    v_deg = (sigma_v < 1e-6) & (d8_v <= 1e-7)
    r8_k = torch.where(k_deg, torch.zeros_like(d8_k), d8_k / (sqrt12 * sigma_k.clamp(min=1e-12)))
    r8_v = torch.where(v_deg, torch.zeros_like(d8_v), d8_v / (sqrt12 * sigma_v.clamp(min=1e-12)))
    r8_vec = torch.where(
        k_deg & v_deg,
        torch.full_like(d8_k, _DEFAULT_R8),
        torch.where(k_deg, r8_v, torch.where(v_deg, r8_k, torch.sqrt(0.5 * (r8_k.square() + r8_v.square())))),
    )
    return torch.where(torch.isfinite(r8_vec), r8_vec.clamp(1e-6, 10.0), torch.full_like(r8_vec, _DEFAULT_R8))


def _combine_fisher_r8_tensor(d8_k, sigma_k, d8_v, sigma_v, q_nsq, dim):
    """Combine K and V 8-bit noise ratios weighted by dimensionless logit variance chi^2 = E[||q||^2] sigma_K^2 / d."""
    sqrt12 = math.sqrt(12.0)
    k_deg = (sigma_k < 1e-6) & (d8_k <= 1e-7)
    v_deg = (sigma_v < 1e-6) & (d8_v <= 1e-7)
    r8_k = torch.where(k_deg, torch.zeros_like(d8_k), d8_k / (sqrt12 * sigma_k.clamp(min=1e-12)))
    r8_v = torch.where(v_deg, torch.zeros_like(d8_v), d8_v / (sqrt12 * sigma_v.clamp(min=1e-12)))
    dim_f = dim.float().clamp(min=1.0) if isinstance(dim, torch.Tensor) else float(max(dim, 1))
    fallback_q = dim_f.expand_as(q_nsq) if isinstance(dim_f, torch.Tensor) else torch.full_like(q_nsq, dim_f)
    q_eff = torch.where(torch.isfinite(q_nsq) & (q_nsq > 0.0), q_nsq, fallback_q)
    chi_sq = (q_eff * sigma_k.square() / dim_f).clamp(min=0.0)
    w_k = chi_sq / (1.0 + chi_sq)
    w_v = 1.0 - w_k
    r8_vec = torch.where(
        k_deg & v_deg,
        torch.full_like(d8_k, _DEFAULT_R8),
        torch.where(k_deg, r8_v, torch.where(v_deg, r8_k, torch.sqrt(w_k * r8_k.square() + w_v * r8_v.square()))),
    )
    return torch.where(torch.isfinite(r8_vec), r8_vec.clamp(1e-6, 10.0), torch.full_like(r8_vec, _DEFAULT_R8))


def _combine_decoupled_r8_scalar(d8_k, sigma_k, d8_v, sigma_v):
    """Scalar counterpart of `_combine_decoupled_r8_tensor`."""
    sqrt12 = math.sqrt(12.0)
    k_deg = sigma_k < 1e-6 and d8_k <= 1e-7
    v_deg = sigma_v < 1e-6 and d8_v <= 1e-7
    if k_deg and v_deg:
        return _DEFAULT_R8
    r8_k = 0.0 if k_deg else d8_k / (sqrt12 * max(sigma_k, 1e-12))
    r8_v = 0.0 if v_deg else d8_v / (sqrt12 * max(sigma_v, 1e-12))
    if k_deg:
        val = r8_v
    elif v_deg:
        val = r8_k
    else:
        val = math.sqrt(0.5 * (r8_k * r8_k + r8_v * r8_v))
    return min(10.0, max(1e-6, val)) if math.isfinite(val) else _DEFAULT_R8


def _head_kv_bytes_for_bits(n, dim, bits, itemsize, group_size):
    if bits <= 0 or n <= 0:
        return 0
    if bits == 16:
        return 2 * n * dim * itemsize
    k_bytes = dim * (((n + 7) // 8) * bits + ((n + group_size - 1) // group_size) * 8)
    v_bytes = n * (((dim + 7) // 8) * bits + ((dim + group_size - 1) // group_size) * 8)
    return k_bytes + v_bytes


def _head_step_metrics(n, dim, bits, itemsize, idx_itemsize, group_size, num_heads=1):
    """Return (actual_saved_bytes, elements_over_eff_bytes) for one (frame, layer, head) step."""
    if n <= 0 or bits <= 0:
        return 0, 0.0
    elements = 2 * n * dim
    if bits > 2:
        to_bits = bits // 2
        actual = (_head_kv_bytes_for_bits(n, dim, bits, itemsize, group_size)
                  - _head_kv_bytes_for_bits(n, dim, to_bits, itemsize, group_size))
        logical = n * dim * (bits - to_bits) // 4
        eff = max(actual, logical, 1)
        return max(0, actual), elements / eff
    actual = _head_kv_bytes_for_bits(n, dim, 2, itemsize, group_size) + n * idx_itemsize
    amortized_overhead = dim * itemsize + 1024 // max(1, num_heads)
    logical = n * dim * 2 // 4
    eff = max(actual + amortized_overhead, logical, 1)
    return max(1, actual + amortized_overhead), elements / eff


def _head_level_bytes(n, dim, itemsize, idx_itemsize, group_size, num_heads=1):
    """Return exact alive slot byte footprints `[B_16, B_8, B_4, B_2]` (with `B_0 = 0`)."""
    if n <= 0:
        return [0, 0, 0, 0]
    overhead = n * idx_itemsize + dim * itemsize + 1024 // max(1, num_heads)
    return [
        _head_kv_bytes_for_bits(n, dim, 16, itemsize, group_size) + overhead,
        _head_kv_bytes_for_bits(n, dim, 8, itemsize, group_size) + overhead,
        _head_kv_bytes_for_bits(n, dim, 4, itemsize, group_size) + overhead,
        _head_kv_bytes_for_bits(n, dim, 2, itemsize, group_size) + overhead,
    ]


class _HeadRateTable:
    """Compact [cap, L, H] vectorized state table for per-(frame, layer, head) compression.

    Holds zero references to Frame or KV tensors; tensors are allocated lazily on
    the cache device when headwise budgeting or QA probability recording runs.
    """
    __slots__ = (
        'num_layers', 'kv_heads', 'max_heads', 'device', 'group_size',
        'ema_alpha', 'distortion_exponent', 'novelty_clamp', 'novelty_power',
        'rate_policy', 'ib_ref_bytes', 'hull_skips', 'o_proj_norms', 'val_mu_ema', 'val_mu_count',
        'val_layer_amp_ema', 'val_layer_amp_count',
        '_uniform_heads', 'last_rep_fid', 'last_full_rep',
        'cap', 'fid_to_row', 'row_to_fid', 'free_rows',
        'novelty_ema', 'novelty_pending', 'r8_pending', 'meta_dirty',
        'bits', 'frame_ids', 'rel_nov', 'r8', 'qa_prob', 'hits',
        'prefix_surprise', 'has_prefix_surprise', 'q_norm_sq', 'val_energy',
        'actual_saved', 'elem_over_eff', 'step_saved', 'step_eoe', 'slot_bytes',
        '_curr_mult', '_next_mult', '_bits_to_lvl', '_next_bits_tbl', '_target_bits_lut',
    )

    def __init__(self, num_layers, kv_heads, device, group_size, ema_alpha=0.2,
                 distortion_exponent=_DISTORTION_EXPONENT, novelty_clamp=_NOVELTY_CLAMP,
                 novelty_power=_NOVELTY_POWER, rate_policy='legacy', ib_ref_bytes=50176.0,
                 o_proj_norms=None):
        self.num_layers = num_layers
        self.kv_heads = tuple(kv_heads)
        self.max_heads = max(self.kv_heads, default=1)
        self._uniform_heads = len(set(self.kv_heads)) == 1
        self.device = torch.device(device)
        self.group_size = group_size
        self.ema_alpha = float(ema_alpha)
        self.distortion_exponent = float(distortion_exponent)
        self.novelty_clamp = float(novelty_clamp)
        self.novelty_power = float(novelty_power)
        if rate_policy not in _ALL_RATE_POLICIES:
            raise ValueError('Invalid rate_policy')
        self.rate_policy = rate_policy
        self.ib_ref_bytes = float(max(ib_ref_bytes, 256.0))
        self.hull_skips = 0
        self.o_proj_norms: torch.Tensor | None = (
            None if o_proj_norms is None
            else o_proj_norms.detach().to(device=self.device, dtype=torch.float32).contiguous()
        )
        self.val_mu_ema: torch.Tensor | None = None
        self.val_mu_count: torch.Tensor | None = None
        self.val_layer_amp_ema: torch.Tensor | None = None
        self.val_layer_amp_count: torch.Tensor | None = None
        self.last_rep_fid: int | None = None
        self.last_full_rep: torch.Tensor | None = None
        self.cap = 0
        self.fid_to_row: dict[int, int] = {}
        self.row_to_fid: list[int] = []
        self.free_rows: list[int] = []
        self.novelty_ema: torch.Tensor | None = None
        self.novelty_pending: set[int] = set()
        self.r8_pending: set[int] = set()
        self.meta_dirty: set[int] = set()
        self.bits = None
        self.frame_ids = None
        self.rel_nov = None
        self.r8 = None
        self.qa_prob = None
        self.hits = None
        self.prefix_surprise = None
        self.has_prefix_surprise = None
        self.q_norm_sq = None
        self.val_energy = None
        self.actual_saved = None
        self.elem_over_eff = None
        self.step_saved = None
        self.step_eoe = None
        self.slot_bytes = None
        self._curr_mult = None
        self._next_mult = None
        self._bits_to_lvl = None
        self._next_bits_tbl = None
        self._target_bits_lut = None

    def _grow(self, min_cap):
        new_cap = max(64, self.cap * 2 if self.cap else 64)
        while new_cap < min_cap:
            new_cap *= 2
        L, H, dev = self.num_layers, self.max_heads, self.device
        old = self.cap
        if old == 0:
            self.bits = torch.zeros((new_cap, L, H), dtype=torch.int8, device=dev)
            self.frame_ids = torch.full((new_cap,), -1, dtype=torch.int32, device=dev)
            self.rel_nov = torch.ones((new_cap, L, H), dtype=torch.float32, device=dev)
            self.r8 = torch.full((new_cap, L, H), _DEFAULT_R8, dtype=torch.float32, device=dev)
            self.qa_prob = torch.zeros((new_cap, L, H), dtype=torch.float32, device=dev)
            self.hits = torch.zeros((new_cap, L, H), dtype=torch.float32, device=dev)
            self.prefix_surprise = torch.full((new_cap, L, H), _LN2, dtype=torch.float32, device=dev)
            self.has_prefix_surprise = torch.zeros((new_cap,), dtype=torch.bool, device=dev)
            self.q_norm_sq = torch.full((new_cap, L, H), -1.0, dtype=torch.float32, device=dev)
            self.val_energy = torch.ones((new_cap, L, H), dtype=torch.float32, device=dev)
            self.actual_saved = torch.zeros((new_cap, L, H), dtype=torch.int32, device=dev)
            self.elem_over_eff = torch.zeros((new_cap, L, H), dtype=torch.float32, device=dev)
            self.step_saved = torch.zeros((new_cap, L, H, 4), dtype=torch.int32, device=dev)
            self.step_eoe = torch.zeros((new_cap, L, H, 4), dtype=torch.float32, device=dev)
            self.slot_bytes = torch.zeros((new_cap, L, H, 4), dtype=torch.int32, device=dev)
            cm = [0.0] * 17
            cm[8], cm[4], cm[2] = 1.0, 17.0, 85.0
            nm = [0.0] * 17
            nm[16], nm[8], nm[4] = 1.0, 17.0, 85.0
            btl = [0] * 17
            btl[16], btl[8], btl[4], btl[2] = 0, 1, 2, 3
            nbt = [0] * 17
            nbt[16], nbt[8], nbt[4], nbt[2] = 8, 4, 2, 0
            self._curr_mult = torch.tensor(cm, dtype=torch.float32, device=dev)
            self._next_mult = torch.tensor(nm, dtype=torch.float32, device=dev)
            self._bits_to_lvl = torch.tensor(btl, dtype=torch.long, device=dev)
            self._next_bits_tbl = torch.tensor(nbt, dtype=torch.int8, device=dev)
            self._target_bits_lut = torch.tensor([8, 4, 2, 0], dtype=torch.int8, device=dev)
        else:
            def resize(tensor, fill=0):
                out = torch.full((new_cap, *tensor.shape[1:]), fill, dtype=tensor.dtype, device=dev)
                out[:old].copy_(tensor)
                return out
            self.bits = resize(self.bits, 0)
            self.frame_ids = resize(self.frame_ids, -1)
            self.rel_nov = resize(self.rel_nov, 1.0)
            self.r8 = resize(self.r8, _DEFAULT_R8)
            self.qa_prob = resize(self.qa_prob, 0.0)
            self.hits = resize(self.hits, 0.0)
            self.prefix_surprise = resize(self.prefix_surprise, _LN2)
            self.has_prefix_surprise = resize(self.has_prefix_surprise, False)
            self.q_norm_sq = resize(self.q_norm_sq, -1.0)
            self.val_energy = resize(self.val_energy, 1.0)
            self.actual_saved = resize(self.actual_saved, 0)
            self.elem_over_eff = resize(self.elem_over_eff, 0.0)
            self.step_saved = resize(self.step_saved, 0)
            self.step_eoe = resize(self.step_eoe, 0.0)
            self.slot_bytes = resize(self.slot_bytes, 0)
        self.row_to_fid.extend([-1] * (new_cap - old))
        self.free_rows.extend(range(new_cap - 1, old - 1, -1))
        self.cap = new_cap

    def ensure_row(self, fid):
        row = self.fid_to_row.get(fid)
        if row is not None:
            return row
        if not self.free_rows:
            self._grow(self.cap + 1)
        row = self.free_rows.pop()
        self.fid_to_row[fid] = row
        self.row_to_fid[row] = fid
        self.bits[row].zero_()
        self.frame_ids[row] = fid
        self.rel_nov[row].fill_(1.0)
        self.r8[row].fill_(_DEFAULT_R8)
        self.qa_prob[row].zero_()
        self.hits[row].zero_()
        self.prefix_surprise[row].fill_(_LN2)
        self.has_prefix_surprise[row] = False
        self.q_norm_sq[row].fill_(-1.0)
        self.val_energy[row].fill_(1.0)
        self.actual_saved[row].zero_()
        self.elem_over_eff[row].zero_()
        self.step_saved[row].zero_()
        self.step_eoe[row].zero_()
        self.slot_bytes[row].zero_()
        return row

    def record_ib_inputs(self, fid, *, prefix_surprise=None, frame_queries=None):
        """Record online prefix Bayesian surprise and pre-RoPE query norm squared for IB scheduling."""
        row = self.ensure_row(fid)
        if prefix_surprise is not None and any(s is not None for s in prefix_surprise):
            if self._uniform_heads and all(s is not None and s.shape == (self.max_heads,) for s in prefix_surprise):
                stacked = torch.stack([s.float() for s in prefix_surprise])
                stacked = torch.where(torch.isfinite(stacked) & (stacked >= 0.0), stacked,
                                      torch.full_like(stacked, _LN2))
                self.prefix_surprise[row].copy_(stacked)
            else:
                for l_idx, s in enumerate(prefix_surprise):
                    if s is None:
                        continue
                    sf = s.float().reshape(-1)
                    h_cnt = min(sf.numel(), self.kv_heads[l_idx])
                    sf = torch.where(torch.isfinite(sf[:h_cnt]) & (sf[:h_cnt] >= 0.0),
                                     sf[:h_cnt], torch.full((h_cnt,), _LN2, dtype=torch.float32, device=self.device))
                    self.prefix_surprise[row, l_idx, :h_cnt] = sf
            self.has_prefix_surprise[row] = True
        if frame_queries is not None and any(q is not None for q in frame_queries):
            if self._uniform_heads and all(
                q is not None and (q.shape[0] == 2 if q.ndim == 3 else q.ndim == 2)
                for q in frame_queries
            ):
                q_e2 = [
                    (q[0].float().square() + q[1].float().clamp(min=0.0)) if q.ndim == 3 else q.float().square()
                    for q in frame_queries
                ]
                if all(qe.shape == q_e2[0].shape for qe in q_e2):
                    q_all = torch.stack(q_e2)  # [L, H_q, D]
                    grp = q_all.shape[1] // self.max_heads
                    q_nsq = q_all.reshape(self.num_layers, self.max_heads, grp, -1).sum(-1).mean(-1)
                    q_nsq = torch.where(torch.isfinite(q_nsq) & (q_nsq > 0.0), q_nsq,
                                        torch.full_like(q_nsq, -1.0))
                    self.q_norm_sq[row].copy_(q_nsq)
                    return
            for l_idx, q in enumerate(frame_queries):
                if q is None:
                    continue
                qe = (q[0].float().square() + q[1].float().clamp(min=0.0)) if q.ndim == 3 else q.float().square()
                h_kv = self.kv_heads[l_idx]
                if qe.shape[0] >= h_kv and qe.shape[0] % h_kv == 0:
                    grp = qe.shape[0] // h_kv
                    nsq = qe.reshape(h_kv, grp, -1).sum(-1).mean(-1)
                    nsq = torch.where(torch.isfinite(nsq) & (nsq > 0.0), nsq, torch.full_like(nsq, -1.0))
                    self.q_norm_sq[row, l_idx, :h_kv] = nsq

    def mark_new(self, fid):
        self.novelty_pending.add(fid)
        self.r8_pending.add(fid)
        self.meta_dirty.add(fid)

    def remove(self, fid):
        self.novelty_pending.discard(fid)
        self.r8_pending.discard(fid)
        self.meta_dirty.discard(fid)
        if self.last_rep_fid == fid:
            self.last_rep_fid = None
            self.last_full_rep = None
        row = self.fid_to_row.pop(fid, None)
        if row is not None:
            self.row_to_fid[row] = -1
            if self.bits is not None:
                self.bits[row].zero_()
                self.frame_ids[row] = -1
                self.qa_prob[row].zero_()
                self.hits[row].zero_()
                self.prefix_surprise[row].fill_(_LN2)
                self.has_prefix_surprise[row] = False
                self.q_norm_sq[row].fill_(-1.0)
                self.val_energy[row].fill_(1.0)
                self.slot_bytes[row].zero_()
            self.free_rows.append(row)

    def _stack_frame_reps(self, frame):
        if self._uniform_heads:
            return torch.stack([e.representative for e in frame.layers]).float()
        out = torch.zeros(
            (self.num_layers, self.max_heads, frame.layers[0].representative.shape[-1]),
            dtype=torch.float32, device=self.device,
        )
        for l_idx, e in enumerate(frame.layers):
            out[l_idx, :e.heads] = e.representative.float()
        return out

    def _update_novelty_pair(self, row, curr_rep, prev_rep):
        cn = curr_rep.norm(dim=-1)
        pn = prev_rep.norm(dim=-1)
        both_zero = (cn < 1e-6) & (pn < 1e-6)
        valid = (cn >= 1e-6) & (pn >= 1e-6)
        raw_cos = (curr_rep * prev_rep).sum(dim=-1) / (cn * pn).clamp(min=1e-12)
        cos = torch.where(
            both_zero, torch.ones_like(raw_cos),
            torch.where(valid, raw_cos.clamp(-1.0, 1.0), torch.zeros_like(raw_cos)),
        )
        nu = (1.0 - cos).clamp(min=0.0)
        nu = torch.where(torch.isfinite(nu), nu, torch.zeros_like(nu))
        if self.novelty_ema is None:
            self.novelty_ema = nu.clone()
            self.rel_nov[row].fill_(1.0)
        else:
            rel = (nu + 1e-4) / (self.novelty_ema + 1e-4)
            rel = torch.where((rel >= 0.85) & (rel <= 1.15), torch.ones_like(rel), rel)
            clamp_hi = self.novelty_clamp
            self.rel_nov[row].copy_(rel.clamp(1.0 / clamp_hi, clamp_hi))
            alpha = self.ema_alpha
            self.novelty_ema.mul_(1.0 - alpha).add_(nu, alpha=alpha)

    def record_novelty_from_reps(self, fid, curr_rep):
        """Incrementally update rel_nov and novelty_ema from pre-stacked [L, H, D] FP32 reps."""
        self.novelty_pending.discard(fid)
        row = self.ensure_row(fid)
        if self.last_full_rep is None or self.last_full_rep.shape != curr_rep.shape:
            self.rel_nov[row].fill_(1.0)
        else:
            self._update_novelty_pair(row, curr_rep, self.last_full_rep)
        self.last_full_rep = curr_rep
        self.last_rep_fid = fid

    def record_novelty(self, frame):
        """Incrementally update rel_nov and novelty_ema from unpruned full-frame representatives."""
        self.record_novelty_from_reps(frame.frame_id, self._stack_frame_reps(frame))

    def sync_novelty(self, frames):
        if not self.novelty_pending:
            return
        pending = sorted(fid for fid in self.novelty_pending if fid in frames)
        self.novelty_pending.clear()
        if not pending:
            return
        sorted_fids = sorted(frames)
        rep_cache: dict[int, torch.Tensor] = {}

        def stack_reps(fid_key):
            cached = rep_cache.get(fid_key)
            if cached is not None:
                return cached
            out = self._stack_frame_reps(frames[fid_key])
            rep_cache[fid_key] = out
            return out

        for fid in pending:
            row = self.ensure_row(fid)
            pos = bisect_left(sorted_fids, fid)
            curr_rep = stack_reps(fid)
            if pos == 0:
                self.rel_nov[row].fill_(1.0)
                if self.rate_policy == 'info_bottleneck' and not bool(self.has_prefix_surprise[row].item()):
                    self.prefix_surprise[row].fill_(_LN2)
            else:
                prev_fid = sorted_fids[pos - 1]
                prev_rep = (
                    self.last_full_rep
                    if (self.last_rep_fid == prev_fid and self.last_full_rep is not None
                        and self.last_full_rep.shape == curr_rep.shape)
                    else stack_reps(prev_fid)
                )
                self._update_novelty_pair(row, curr_rep, prev_rep)
                if self.rate_policy == 'info_bottleneck' and not bool(self.has_prefix_surprise[row].item()):
                    # Full-memory key surprise fallback when online attention prefix_surprise was not supplied.
                    hist_reps = torch.stack([stack_reps(sorted_fids[idx]) for idx in range(pos)], dim=0)  # [P, L, H, D]
                    cn = curr_rep.norm(dim=-1, keepdim=False).clamp(min=1e-12)
                    hn = hist_reps.norm(dim=-1, keepdim=False).clamp(min=1e-12)
                    cos_all = (hist_reps * curr_rep.unsqueeze(0)).sum(dim=-1) / (hn * cn.unsqueeze(0))
                    max_cos = cos_all.clamp(-1.0, 1.0).amax(dim=0)
                    mem_nov = (1.0 - max_cos).clamp(min=0.0)
                    # Calibrate zero-novelty baseline (mem_nov=0 -> ln(2) nats = 1.0 bit) to match online prefix_surprise.
                    self.prefix_surprise[row].copy_(torch.log1p(1.0 + mem_nov / 0.15))
            if self.last_rep_fid is None or fid >= self.last_rep_fid:
                self.last_full_rep = curr_rep
                self.last_rep_fid = fid

    def update_r8_from_packed_raw(self, raw_by_bits):
        """Fast Triton update of element-weighted r8 from raw packed descriptors."""
        from .batch_kernels import compute_r8_packed_many
        r8_flat = self.r8.view(-1)
        q_nsq_flat = self.q_norm_sq.view(-1) if self.rate_policy == 'info_bottleneck' else None
        for bits, descs in raw_by_bits.items():
            if descs:
                compute_r8_packed_many(descs, r8_flat, bits, _DEFAULT_R8, q_norm_sq_flat=q_nsq_flat)

    def update_r8_from_packed(self, packed_slots):
        """Update element-weighted r8 on device for a list of (row, layer, head, k_packed, v_packed)."""
        if not packed_slots:
            return
        dev = self.device
        if (dev.type == 'cuda' and torch.version.cuda is not None and _HAS_TRITON
                and all(kp.scale.is_cuda and kp.scale.dtype == torch.float32 and kp.scale.is_contiguous()
                        and kp.offset.is_contiguous() and vp.scale.dtype == torch.float32
                        and vp.scale.is_contiguous() and vp.offset.is_contiguous()
                        for _, _, _, kp, vp in packed_slots)):
            L, H = self.num_layers, self.max_heads
            raw_by_bits: dict[int, list] = {}
            for row, l_idx, h, kp, vp in packed_slots:
                out_idx = (row * L + l_idx) * H + h
                n_tok, dim = kp.shape[1], kp.shape[2]
                raw_by_bits.setdefault(kp.bits, []).append((
                    kp.scale.data_ptr(), kp.offset.data_ptr(),
                    vp.scale.data_ptr(), vp.offset.data_ptr(),
                    kp.scale.numel(), vp.scale.numel(), out_idx,
                    n_tok, dim, kp.group_size,
                ))
            self.update_r8_from_packed_raw(raw_by_bits)
            return
        groups: dict[int, list] = {}
        for item in packed_slots:
            groups.setdefault(item[3].bits, []).append(item)
        for bits, items in groups.items():
            factor = {8: 1.0, 4: 17.0, 2: 85.0}.get(bits, 1.0 / 257.0)
            levels = float((1 << bits) - 1)
            ks_list, km_list, vs_list, vm_list = [], [], [], []
            nk_list, nv_list, dims_list, rows, ls, hs = [], [], [], [], [], []
            for row, l_idx, h, kp, vp in items:
                ks = kp.scale if kp.scale.dtype == torch.float32 else kp.scale.float()
                ko = kp.offset if kp.offset.dtype == torch.float32 else kp.offset.float()
                vs = vp.scale if vp.scale.dtype == torch.float32 else vp.scale.float()
                vo = vp.offset if vp.offset.dtype == torch.float32 else vp.offset.float()
                ks_w, km_w, nk_denom = _packed_centered_weighted(ks, ko, kp.shape[1], kp.group_size, levels)
                vs_w, vm_w, nv_denom = _packed_centered_weighted(vs, vo, vp.shape[2], vp.group_size, levels)
                ks_list.append(ks_w)
                km_list.append(km_w)
                vs_list.append(vs_w)
                vm_list.append(vm_w)
                nk_list.append(nk_denom)
                nv_list.append(nv_denom)
                dims_list.append(kp.shape[2])
                rows.append(row)
                ls.append(l_idx)
                hs.append(h)
            norms = torch.stack(torch._foreach_norm((*ks_list, *vs_list, *km_list, *vm_list)))
            m = len(items)
            nk_t = torch.tensor(nk_list, dtype=torch.float32, device=dev)
            nv_t = torch.tensor(nv_list, dtype=torch.float32, device=dev)
            ks_sq = norms[0:m].square() / nk_t
            vs_sq = norms[m:2 * m].square() / nv_t
            km_sq = norms[2 * m:3 * m].square() / nk_t
            vm_sq = norms[3 * m:4 * m].square() / nv_t
            lev_sq_12 = (levels * levels) / 12.0
            d8_k = torch.sqrt(ks_sq) / factor
            d8_v = torch.sqrt(vs_sq) / factor
            sigma_k = torch.sqrt((km_sq + lev_sq_12 * ks_sq).clamp(min=0.0))
            sigma_v = torch.sqrt((vm_sq + lev_sq_12 * vs_sq).clamp(min=0.0))
            idx_r = torch.tensor(rows, dtype=torch.long, device=dev)
            idx_l = torch.tensor(ls, dtype=torch.long, device=dev)
            idx_h = torch.tensor(hs, dtype=torch.long, device=dev)
            if self.rate_policy == 'info_bottleneck':
                dims_t = torch.tensor(dims_list, dtype=torch.float32, device=dev)
                r8_vec = _combine_fisher_r8_tensor(
                    d8_k, sigma_k, d8_v, sigma_v, self.q_norm_sq[idx_r, idx_l, idx_h], dims_t,
                )
            else:
                r8_vec = _combine_decoupled_r8_tensor(d8_k, sigma_k, d8_v, sigma_v)
            self.r8[idx_r, idx_l, idx_h] = r8_vec

    def sync_r8(self, frames, candidate_fids, group_size=None, *, candidate_set=None):
        if group_size is not None and group_size != self.group_size:
            self.group_size = group_size
            self.r8_pending.update(self.fid_to_row.keys())
            self.meta_dirty.update(self.fid_to_row.keys())
        if not self.r8_pending:
            return
        if candidate_set is None and len(self.r8_pending) >= len(candidate_fids):
            pending = [fid for fid in candidate_fids if fid in self.r8_pending and fid in frames]
        else:
            cset = candidate_set if candidate_set is not None else set(candidate_fids)
            pending = [fid for fid in self.r8_pending if fid in cset and fid in frames]
        if not pending:
            return
        dev = self.device
        L, H = self.num_layers, self.max_heads
        grp_size = self.group_size
        use_triton_cuda = (dev.type == 'cuda' and torch.version.cuda is not None and _HAS_TRITON)
        packed_slots = []
        raw_packed_by_bits: dict[int, list] = {}
        unpacked_slots = []
        unpacked_triton_groups: dict[tuple[int, torch.dtype], list] = {}
        is_ib = self.rate_policy == 'info_bottleneck'
        ib_meta_by_group: dict[tuple[int, torch.dtype], list[tuple[int, int, int, int]]] = {}
        row_to_fid_local: dict[int, int] = {}
        for fid in sorted(pending) if is_ib else pending:
            self.r8_pending.discard(fid)
            row = self.ensure_row(fid)
            row_to_fid_local[row] = fid
            frame = frames[fid]
            for l_idx, e in enumerate(frame.layers):
                if e.high_offsets is None or not e.high_indices.numel():
                    continue
                offs = e.high_offsets
                if isinstance(e.high_k, CompactPackedKV):
                    hk, hv = e.high_k, e.high_v
                    hb = hk.effective_head_bits()
                    for h in range(e.heads):
                        if offs[h + 1] <= offs[h] or hb[h] == 0:
                            continue
                        if hb[h] == 16 and hk.unpacked is not None:
                            u0, u1 = hk.unpacked_offsets[h], hk.unpacked_offsets[h + 1]
                            if (use_triton_cuda and hk.unpacked.is_cuda and hk.unpacked.is_contiguous()
                                    and hv.unpacked.is_contiguous()
                                    and hk.unpacked.dtype in (torch.float16, torch.bfloat16, torch.float32)
                                    and hk.dim <= 256):
                                dim = hk.dim
                                row_bytes = dim * hk.unpacked.element_size()
                                out_idx = (row * L + l_idx) * H + h
                                key_g = (dim, hk.unpacked.dtype)
                                unpacked_triton_groups.setdefault(key_g, []).append((
                                    hk.unpacked.data_ptr() + u0 * row_bytes,
                                    hv.unpacked.data_ptr() + u0 * row_bytes,
                                    u1 - u0, out_idx,
                                ))
                                if is_ib:
                                    ib_meta_by_group.setdefault(key_g, []).append((fid, row, l_idx, h))
                            else:
                                unpacked_slots.append((row, l_idx, h, hk.unpacked[u0:u1], hv.unpacked[u0:u1]))
                        else:
                            if (use_triton_cuda and hk.scale.is_cuda and hk.scale.dtype == torch.float32
                                    and hk.scale.is_contiguous() and hk.offset.is_contiguous()
                                    and hv.scale.dtype == torch.float32 and hv.scale.is_contiguous()
                                    and hv.offset.is_contiguous()):
                                kp0, kp1 = hk.parameter_offsets[h], hk.parameter_offsets[h + 1]
                                vp0, vp1 = hv.parameter_offsets[h], hv.parameter_offsets[h + 1]
                                out_idx = (row * L + l_idx) * H + h
                                raw_packed_by_bits.setdefault(hb[h], []).append((
                                    hk.scale.data_ptr() + 4 * kp0, hk.offset.data_ptr() + 4 * kp0,
                                    hv.scale.data_ptr() + 4 * vp0, hv.offset.data_ptr() + 4 * vp0,
                                    kp1 - kp0, vp1 - vp0, out_idx,
                                    offs[h + 1] - offs[h], hk.dim, hk.group_size,
                                ))
                            else:
                                packed_slots.append((row, l_idx, h, hk.head(h), hv.head(h)))
                else:
                    hk, hv = e.high_k, e.high_v
                    can_triton = (use_triton_cuda and hk.is_cuda and hk.is_contiguous() and hv.is_contiguous()
                                  and hk.dtype in (torch.float16, torch.bfloat16, torch.float32)
                                  and hk.shape[-1] <= 256)
                    if can_triton:
                        dim = hk.shape[-1]
                        row_bytes = dim * hk.element_size()
                        kp_base, vp_base = hk.data_ptr(), hv.data_ptr()
                        key_g = (dim, hk.dtype)
                        grp = unpacked_triton_groups.setdefault(key_g, [])
                        ib_grp = ib_meta_by_group.setdefault(key_g, []) if is_ib else None
                        for h in range(e.heads):
                            a, b = offs[h], offs[h + 1]
                            if b > a:
                                out_idx = (row * L + l_idx) * H + h
                                grp.append((kp_base + a * row_bytes, vp_base + a * row_bytes, b - a, out_idx))
                                if ib_grp is not None:
                                    ib_grp.append((fid, row, l_idx, h))
                    else:
                        for h in range(e.heads):
                            a, b = offs[h], offs[h + 1]
                            if b > a:
                                unpacked_slots.append((row, l_idx, h, hk[a:b], hv[a:b]))
        if raw_packed_by_bits:
            self.update_r8_from_packed_raw(raw_packed_by_bits)
        if packed_slots:
            self.update_r8_from_packed(packed_slots)
        ib_val_records: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if unpacked_triton_groups:
            r8_flat = self.r8.view(-1)
            if is_ib:
                from .batch_kernels import compute_r8_ib_unpacked_many
                q_nsq_flat = self.q_norm_sq.view(-1)
                for key_g, descs in unpacked_triton_groups.items():
                    dim, dt = key_g
                    v_tok_var, v_mean = compute_r8_ib_unpacked_many(
                        descs, q_nsq_flat, r8_flat, dim, dt, _DEFAULT_R8, grp_size,
                    )
                    metas = ib_meta_by_group[key_g]
                    by_f: dict[tuple[int, int], list[int]] = {}
                    for idx_d, (fid_m, row_m, _, _) in enumerate(metas):
                        by_f.setdefault((fid_m, row_m), []).append(idx_d)
                    for (fid_m, row_m), idxs in by_f.items():
                        idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
                        ls_t = torch.tensor([metas[i][2] for i in idxs], dtype=torch.long, device=dev)
                        hs_t = torch.tensor([metas[i][3] for i in idxs], dtype=torch.long, device=dev)
                        ib_val_records.append((
                            fid_m, row_m, ls_t, hs_t,
                            v_tok_var.index_select(0, idx_t),
                            v_mean.index_select(0, idx_t),
                        ))
            else:
                from .batch_kernels import compute_r8_unpacked_many
                for (dim, dt), descs in unpacked_triton_groups.items():
                    compute_r8_unpacked_many(descs, r8_flat, dim, dt, _DEFAULT_R8, grp_size)
        if unpacked_slots:
            dev = self.device
            # Chunk by row (frame) so first-event multi-frame sync_r8 never spikes temporary CUDA memory.
            by_row: dict[int, list] = {}
            for item in unpacked_slots:
                by_row.setdefault(item[0], []).append(item)
            ordered_rows = sorted(by_row, key=lambda r: row_to_fid_local.get(r, r)) if is_ib else list(by_row)
            for row_key in ordered_rows:
                row_slots = by_row[row_key]
                u = len(row_slots)
                dim = row_slots[0][3].shape[-1]
                same_dim = all(hk.shape[-1] == dim for _, _, _, hk, _ in row_slots)
                single_group = (dim <= grp_size and all(hk.shape[0] <= grp_size for _, _, _, hk, _ in row_slots))
                idx_r = torch.tensor([x[0] for x in row_slots], dtype=torch.long, device=dev)
                idx_l = torch.tensor([x[1] for x in row_slots], dtype=torch.long, device=dev)
                idx_h = torch.tensor([x[2] for x in row_slots], dtype=torch.long, device=dev)
                if same_dim and single_group and u > 1:
                    counts = [hk.shape[0] for _, _, _, hk, _ in row_slots]
                    hk_all = torch.cat([hk for _, _, _, hk, _ in row_slots], dim=0)
                    hv_all = torch.cat([hv for _, _, _, _, hv in row_slots], dim=0)
                    counts_t = torch.tensor(counts, dtype=torch.long, device=dev)
                    slot_ids = torch.repeat_interleave(torch.arange(u, dtype=torch.long, device=dev), counts_t)
                    slot_ids_2d = slot_ids.unsqueeze(1).expand(-1, dim)
                    k_max = torch.full((u, dim), float('-inf'), dtype=hk_all.dtype, device=dev)
                    k_min = torch.full((u, dim), float('inf'), dtype=hk_all.dtype, device=dev)
                    k_max.scatter_reduce_(0, slot_ids_2d, hk_all, reduce='amax', include_self=False)
                    k_min.scatter_reduce_(0, slot_ids_2d, hk_all, reduce='amin', include_self=False)
                    k_span = ((k_max.float() - k_min.float()).clamp(min=1e-5) / 65535.0).clamp(max=1e5)
                    ks_sq = k_span.square().mean(dim=-1)
                    v_tok_span = ((hv_all.amax(dim=-1).float() - hv_all.amin(dim=-1).float()).clamp(min=1e-5) / 65535.0).clamp(max=1e5)
                    vs_sq_sum = torch.zeros(u, dtype=torch.float32, device=dev)
                    vs_sq_sum.index_add_(0, slot_ids, v_tok_span.square())
                    counts_f = counts_t.float().clamp(min=1.0)
                    vs_sq = vs_sq_sum / counts_f
                    # Center K per channel (along tokens) and V per token (along channels) to match quantization axes.
                    hk_f = hk_all.float()
                    k_sum = torch.zeros((u, dim), dtype=torch.float32, device=dev)
                    k_sum.index_add_(0, slot_ids, hk_f)
                    dk = hk_f - (k_sum / counts_f.unsqueeze(1)).index_select(0, slot_ids)
                    hk_var_sum = torch.zeros(u, dtype=torch.float32, device=dev)
                    hk_var_sum.index_add_(0, slot_ids, dk.square().sum(dim=-1))
                    hv_f = hv_all.float()
                    dv = hv_f - hv_f.mean(dim=-1, keepdim=True)
                    hv_var_sum = torch.zeros(u, dtype=torch.float32, device=dev)
                    hv_var_sum.index_add_(0, slot_ids, dv.square().sum(dim=-1))
                    denom = (counts_f * float(dim)).clamp(min=1.0)
                    sigma_k = torch.sqrt((hk_var_sum / denom).clamp(min=0.0))
                    sigma_v = torch.sqrt((hv_var_sum / denom).clamp(min=0.0))
                    d8_k = 257.0 * torch.sqrt(ks_sq)
                    d8_v = 257.0 * torch.sqrt(vs_sq)
                    if is_ib:
                        q_nsq_sub = self.q_norm_sq[idx_r, idx_l, idx_h]
                        r8_vec = _combine_fisher_r8_tensor(d8_k, sigma_k, d8_v, sigma_v, q_nsq_sub, dim)
                        v_sum = torch.zeros((u, dim), dtype=torch.float32, device=dev)
                        v_sum.index_add_(0, slot_ids, hv_f)
                        v_mean_u = v_sum / counts_f.unsqueeze(1)
                        dv_c = hv_f - v_mean_u.index_select(0, slot_ids)
                        vc_var_sum = torch.zeros(u, dtype=torch.float32, device=dev)
                        vc_var_sum.index_add_(0, slot_ids, dv_c.square().sum(dim=-1))
                        v_tok_var_u = (vc_var_sum / denom).clamp(min=0.0)
                        ib_val_records.append((
                            row_to_fid_local.get(row_key, row_key), row_key,
                            idx_l, idx_h, v_tok_var_u, v_mean_u,
                        ))
                    else:
                        r8_vec = _combine_decoupled_r8_tensor(d8_k, sigma_k, d8_v, sigma_v)
                    self.r8[idx_r, idx_l, idx_h] = r8_vec
                else:
                    hk_norms, hv_norms, k_spans, v_spans = [], [], [], []
                    nk_list, nv_list = [], []
                    v_vars_u, v_means_u = [], []
                    for _, _, _, hk, hv in row_slots:
                        hk_f = hk.float()
                        hv_f = hv.float()
                        hk_norms.append((hk_f - hk_f.mean(dim=0, keepdim=True)).norm())
                        hv_norms.append((hv_f - hv_f.mean(dim=-1, keepdim=True)).norm())
                        ks, vs = _unpacked_grouped_spans(hk, hv, grp_size, is_compact=True, sqrt_weight=True)
                        k_spans.append(ks)
                        v_spans.append(vs)
                        nk_list.append(max(hk.numel(), 1))
                        nv_list.append(max(hv.numel(), 1))
                        if is_ib:
                            vm = hv_f.mean(dim=0)
                            v_means_u.append(vm)
                            v_vars_u.append((hv_f - vm.unsqueeze(0)).square().mean())
                    span_norms = torch.stack(torch._foreach_norm((*k_spans, *v_spans)))
                    hk_n = torch.stack(hk_norms)
                    hv_n = torch.stack(hv_norms)
                    ks_n = span_norms[:u]
                    vs_n = span_norms[u:]
                    nk_t = torch.tensor(nk_list, dtype=torch.float32, device=dev)
                    nv_t = torch.tensor(nv_list, dtype=torch.float32, device=dev)
                    sigma_k = torch.sqrt((hk_n.square() / nk_t).clamp(min=0.0))
                    sigma_v = torch.sqrt((hv_n.square() / nv_t).clamp(min=0.0))
                    d8_k = 257.0 * torch.sqrt(ks_n.square() / nk_t)
                    d8_v = 257.0 * torch.sqrt(vs_n.square() / nv_t)
                    if is_ib:
                        q_nsq_sub = self.q_norm_sq[idx_r, idx_l, idx_h]
                        r8_vec = _combine_fisher_r8_tensor(d8_k, sigma_k, d8_v, sigma_v, q_nsq_sub, dim)
                        if same_dim:
                            ib_val_records.append((
                                row_to_fid_local.get(row_key, row_key), row_key,
                                idx_l, idx_h, torch.stack(v_vars_u), torch.stack(v_means_u),
                            ))
                    else:
                        r8_vec = _combine_decoupled_r8_tensor(d8_k, sigma_k, d8_v, sigma_v)
                    self.r8[idx_r, idx_l, idx_h] = r8_vec
        if is_ib and ib_val_records:
            self._update_ib_val_energy(ib_val_records)

    def _update_ib_val_energy(self, records):
        """Chronologically update Welford historical Value mean and first-order layer-calibrated Value amplitude."""
        L, H, dev = self.num_layers, self.max_heads, self.device
        for _, row, ls_t, hs_t, v_var_t, v_mean_t in sorted(records, key=lambda item: item[0]):
            dim = v_mean_t.shape[-1]
            if self.val_mu_ema is None or self.val_mu_ema.shape != (L, H, dim) or self.val_mu_count is None:
                self.val_mu_ema = torch.zeros((L, H, dim), dtype=torch.float32, device=dev)
                self.val_mu_count = torch.zeros((L, H), dtype=torch.float32, device=dev)
            if self.val_layer_amp_ema is None or self.val_layer_amp_ema.shape != (L,) or self.val_layer_amp_count is None:
                self.val_layer_amp_ema = torch.zeros((L,), dtype=torch.float32, device=dev)
                self.val_layer_amp_count = torch.zeros((L,), dtype=torch.float32, device=dev)
            cnt = self.val_mu_count[ls_t, hs_t]
            prev_mu = self.val_mu_ema[ls_t, hs_t]
            cross_innov = torch.where(
                cnt > 0.0,
                (v_mean_t - prev_mu).square().mean(dim=-1),
                torch.zeros_like(v_var_t),
            )
            # First-order RMS Value innovation amplitude, projected into residual-stream
            # output space via per-KV-head o_proj RMS norm when available so arbitrary
            # pre-o_proj per-head scales (v_h -> alpha_h v_h, W_O^(h) -> alpha_h^-1 W_O^(h)) cancel.
            raw_amp = torch.sqrt((v_var_t + cross_innov).clamp(min=0.0))
            if self.o_proj_norms is not None:
                raw_amp = raw_amp * self.o_proj_norms[ls_t, hs_t]
            new_cnt = cnt + 1.0
            self.val_mu_ema[ls_t, hs_t] = prev_mu + (v_mean_t - prev_mu) / new_cnt.unsqueeze(-1)
            self.val_mu_count[ls_t, hs_t] = new_cnt
            grid_amp = torch.zeros((L, H), dtype=torch.float32, device=dev)
            grid_m = torch.zeros((L, H), dtype=torch.float32, device=dev)
            grid_amp[ls_t, hs_t] = raw_amp
            grid_m[ls_t, hs_t] = 1.0
            layer_active = grid_m.sum(dim=-1)
            has_layer = layer_active > 0.0
            cur_layer_amp = grid_amp.sum(dim=-1) / layer_active.clamp(min=1.0)
            next_l_cnt = torch.where(has_layer, self.val_layer_amp_count + 1.0, self.val_layer_amp_count)
            updated_l_amp = torch.where(
                has_layer,
                self.val_layer_amp_ema + (cur_layer_amp - self.val_layer_amp_ema) / next_l_cnt.clamp(min=1.0),
                self.val_layer_amp_ema,
            )
            self.val_layer_amp_ema = updated_l_amp
            self.val_layer_amp_count = next_l_cnt
            layer_denom = updated_l_amp.unsqueeze(-1).clamp(min=1e-12)
            norm_amp = torch.where(
                updated_l_amp.unsqueeze(-1) > 1e-12,
                (grid_amp / layer_denom).clamp(min=1e-6),
                torch.ones_like(grid_amp),
            )
            norm_amp = torch.where(torch.isfinite(norm_amp) & (grid_m > 0.0), norm_amp, torch.ones_like(norm_amp))
            self.val_energy[row, ls_t, hs_t] = norm_amp[ls_t, hs_t]

    def sync_meta(self, frames, candidate_fids, group_size, *, candidate_set=None):
        if group_size != self.group_size:
            self.group_size = group_size
            self.r8_pending.update(self.fid_to_row.keys())
            self.meta_dirty.update(self.fid_to_row.keys())
        fid_to_row = self.fid_to_row
        meta_dirty = self.meta_dirty
        if not meta_dirty and len(fid_to_row) >= len(frames):
            # Fast O(1) check when every resident frame already has a row and nothing is dirty.
            if all(fid in fid_to_row for fid in candidate_fids):
                return
        if candidate_set is not None and len(fid_to_row) >= len(frames):
            dirty = [fid for fid in meta_dirty if fid in candidate_set and fid in frames]
            if not dirty and len(fid_to_row) >= len(candidate_fids):
                missing = [fid for fid in candidate_fids if fid not in fid_to_row and fid in frames]
                if not missing:
                    return
                dirty = missing
        else:
            dirty = [fid for fid in candidate_fids if (fid in meta_dirty or fid not in fid_to_row) and fid in frames]
        if not dirty:
            return
        L, H, dev = self.num_layers, self.max_heads, self.device
        rows = []
        bits_batch = []
        saved_batch = []
        eoe_batch = []
        step_saved_batch = []
        step_eoe_batch = []
        slot_bytes_batch = []
        for fid in dirty:
            self.meta_dirty.discard(fid)
            row = self.ensure_row(fid)
            rows.append(row)
            frame = frames[fid]
            b_grid = [[0] * H for _ in range(L)]
            s_grid = [[0] * H for _ in range(L)]
            e_grid = [[0.0] * H for _ in range(L)]
            ss_grid = [[[0, 0, 0, 0] for _ in range(H)] for _ in range(L)]
            se_grid = [[[0.0, 0.0, 0.0, 0.0] for _ in range(H)] for _ in range(L)]
            sb_grid = [[[0, 0, 0, 0] for _ in range(H)] for _ in range(L)]
            for l_idx, entry in enumerate(frame.layers):
                if entry.high_offsets is None:
                    continue
                offs = entry.high_offsets
                hb = entry.head_bit_widths()
                dim = entry.representative.shape[-1]
                itemsize = entry.dtype.itemsize
                idx_size = entry.high_indices.element_size()
                for h in range(entry.heads):
                    n = offs[h + 1] - offs[h]
                    b = hb[h]
                    if n > 0 and b > 0:
                        b_grid[l_idx][h] = b
                        sv16, eoe16 = _head_step_metrics(n, dim, 16, itemsize, idx_size, group_size, entry.heads)
                        sv8, eoe8 = _head_step_metrics(n, dim, 8, itemsize, idx_size, group_size, entry.heads)
                        sv4, eoe4 = _head_step_metrics(n, dim, 4, itemsize, idx_size, group_size, entry.heads)
                        sv2, eoe2 = _head_step_metrics(n, dim, 2, itemsize, idx_size, group_size, entry.heads)
                        ss_grid[l_idx][h] = [sv16, sv8, sv4, sv2]
                        se_grid[l_idx][h] = [eoe16, eoe8, eoe4, eoe2]
                        sb_grid[l_idx][h] = _head_level_bytes(n, dim, itemsize, idx_size, group_size, entry.heads)
                        lvl = {16: 0, 8: 1, 4: 2, 2: 3}[b]
                        s_grid[l_idx][h] = ss_grid[l_idx][h][lvl]
                        e_grid[l_idx][h] = se_grid[l_idx][h][lvl]
            bits_batch.append(b_grid)
            saved_batch.append(s_grid)
            eoe_batch.append(e_grid)
            step_saved_batch.append(ss_grid)
            step_eoe_batch.append(se_grid)
            slot_bytes_batch.append(sb_grid)
        idx_r = torch.tensor(rows, dtype=torch.long, device=dev)
        self.bits[idx_r] = torch.tensor(bits_batch, dtype=torch.int8, device=dev)
        self.actual_saved[idx_r] = torch.tensor(saved_batch, dtype=torch.int32, device=dev)
        self.elem_over_eff[idx_r] = torch.tensor(eoe_batch, dtype=torch.float32, device=dev)
        self.step_saved[idx_r] = torch.tensor(step_saved_batch, dtype=torch.int32, device=dev)
        self.step_eoe[idx_r] = torch.tensor(step_eoe_batch, dtype=torch.float32, device=dev)
        self.slot_bytes[idx_r] = torch.tensor(slot_bytes_batch, dtype=torch.int32, device=dev)

    def update_slots_meta(self, updates):
        """Fast sparse scatter update: updates is [(row, l, h, new_bits, new_saved, new_eoe), ...]."""
        if not updates:
            return
        dev = self.device
        idx_r = torch.tensor([u[0] for u in updates], dtype=torch.long, device=dev)
        idx_l = torch.tensor([u[1] for u in updates], dtype=torch.long, device=dev)
        idx_h = torch.tensor([u[2] for u in updates], dtype=torch.long, device=dev)
        self.bits[idx_r, idx_l, idx_h] = torch.tensor([u[3] for u in updates], dtype=torch.int8, device=dev)
        self.actual_saved[idx_r, idx_l, idx_h] = torch.tensor([u[4] for u in updates], dtype=torch.int32, device=dev)
        self.elem_over_eff[idx_r, idx_l, idx_h] = torch.tensor([u[5] for u in updates], dtype=torch.float32, device=dev)

    def _compute_cost(self, bits, r8, eoe, importance):
        b_idx = bits.long()
        mc = self._curr_mult[b_idx]
        mn = self._next_mult[b_idx]
        exp = self.distortion_exponent
        rc = (r8 * mc).clamp(1e-8, 1e3).pow(exp)
        rn = (r8 * mn).clamp(1e-8, 1e3).pow(exp)
        e_curr = torch.where(bits >= 16, torch.zeros_like(rc), rc / (1.0 + rc))
        e_next = torch.where(bits <= 2, torch.ones_like(rn), rn / (1.0 + rn))
        delta_err = (e_next - e_curr).clamp(min=1e-9)
        return eoe * importance * delta_err

    def _compute_ib_hull_step(self, bits, r8, weight, slot_bytes):
        """Vectorized 5-point Shoham-Gersho lower convex hull edge in exact `(slot_bytes, L1-MMSE)` space."""
        dev = bits.device
        r8_c = r8.clamp(1e-6, 100.0)
        r4_c = r8_c * 17.0
        r2_c = r8_c * 85.0
        y0 = torch.zeros_like(weight)
        y1 = weight * (r8_c / (1.0 + r8_c))
        y2 = weight * (r4_c / (1.0 + r4_c))
        y3 = weight * (r2_c / (1.0 + r2_c))
        y4 = weight
        y_pts = torch.stack((y0, y1, y2, y3, y4), dim=-1)  # [..., 5]

        b0_zero = torch.zeros((*bits.shape, 1), dtype=torch.int32, device=dev)
        b_pts = torch.cat((slot_bytes.to(torch.int32), b0_zero), dim=-1)  # [..., 5] for {16, 8, 4, 2, 0}

        c_lvl = self._bits_to_lvl[bits.clamp(0, 16).long()]  # [...,], in {0,1,2,3}
        c_idx = c_lvl.unsqueeze(-1)
        b_c = torch.gather(b_pts, -1, c_idx)
        y_c = torch.gather(y_pts, -1, c_idx)

        j_targets = torch.arange(1, 5, dtype=torch.long, device=dev).view(*((1,) * bits.ndim), 4)
        delta_b = b_c - b_pts[..., 1:]
        valid = (bits.unsqueeze(-1) > 0) & (j_targets > c_idx) & (delta_b > 0)
        dy = (y_pts[..., 1:] - y_c).clamp(min=1e-30)
        dx_step = (delta_b.float() / self.ib_ref_bytes).clamp(min=1e-12)
        slopes = torch.where(valid, dy / dx_step, torch.full_like(dy, float('inf')))
        min_cost, arg_j = slopes.min(dim=-1)  # arg_j in {0, 1, 2, 3} -> j in {1, 2, 3, 4}
        has_valid = valid.any(dim=-1)
        target_bits = torch.where(has_valid, self._target_bits_lut[arg_j], torch.zeros_like(bits))
        sv_target = torch.gather(delta_b, -1, arg_j.unsqueeze(-1)).squeeze(-1)
        hull_saved = torch.where(has_valid, sv_target.clamp(min=0), torch.zeros_like(sv_target)).to(torch.int32)
        min_cost = torch.where(has_valid, min_cost, torch.zeros_like(min_cost))
        return min_cost, target_bits, hull_saved

    def begin_event(self, active_fids, next_id, recent_frames):
        """Snapshot [M, L, H] active state once per budget event to avoid repeated index_select/pow."""
        fids = [fid for fid in active_fids if fid in self.fid_to_row]
        if not fids:
            return None
        dev = self.device
        active_rows = [self.fid_to_row[fid] for fid in fids]
        row_t = torch.tensor(active_rows, dtype=torch.long, device=dev)
        bits = self.bits.index_select(0, row_t)            # [M, L, H]
        fids_t = self.frame_ids.index_select(0, row_t)     # [M]
        r8 = self.r8.index_select(0, row_t)
        qa_prob = self.qa_prob.index_select(0, row_t)
        hits = self.hits.index_select(0, row_t)
        age = (next_id - fids_t).clamp(min=1).float().view(-1, 1, 1)
        recency = 1.0 + recent_frames / age
        if self.rate_policy == 'info_bottleneck':
            p_surp = self.prefix_surprise.index_select(0, row_t)
            v_eng = self.val_energy.index_select(0, row_t)
            slot_bytes = self.slot_bytes.index_select(0, row_t)
            qa_posterior = 1.0 + qa_prob.clamp(min=0.0) + hits.clamp(min=0.0)
            surp_norm = (p_surp / _LN2).clamp(min=1e-6)
            importance = (surp_norm * v_eng.clamp(min=1e-6) * qa_posterior * recency).clamp(min=1e-12)
            cost, target_bits, hull_saved = self._compute_ib_hull_step(bits, r8, importance, slot_bytes)
            eoe = self.elem_over_eff.index_select(0, row_t)
            return dict(
                fids=fids,
                fid_to_m={fid: m for m, fid in enumerate(fids)},
                row_t=row_t,
                bits=bits,
                hits=hits,
                saved_b=hull_saved,
                eoe=eoe,
                r8=r8,
                importance=importance,
                cost=cost,
                target_bits=target_bits,
            )
        rel_nov = self.rel_nov.index_select(0, row_t)
        saved_b = self.actual_saved.index_select(0, row_t)
        eoe = self.elem_over_eff.index_select(0, row_t)
        if self.novelty_power == 0.0:
            nov_factor = 1.0
        elif self.novelty_power == 1.0:
            nov_factor = rel_nov
        else:
            nov_factor = rel_nov.pow(self.novelty_power)
        importance = nov_factor * (1.0 + qa_prob + hits) * recency
        cost = self._compute_cost(bits, r8, eoe, importance)
        return dict(
            fids=fids,
            fid_to_m={fid: m for m, fid in enumerate(fids)},
            row_t=row_t,
            bits=bits,
            hits=hits,
            saved_b=saved_b,
            eoe=eoe,
            r8=r8,
            importance=importance,
            cost=cost,
        )

    def mark_event_deleted(self, state, deleted_fids):
        """Zero out event_state entries for whole frames evicted during a budget step."""
        if state is None or not deleted_fids:
            return
        fid_to_m = state['fid_to_m']
        del_ms = [fid_to_m[fid] for fid in deleted_fids if fid in fid_to_m]
        if del_ms:
            dm = torch.tensor(del_ms, dtype=torch.long, device=self.device)
            state['bits'][dm] = 0
            state['saved_b'][dm] = 0
            state['eoe'][dm] = 0.0
            state['cost'][dm] = 0.0
            if 'target_bits' in state:
                state['target_bits'][dm] = 0

    def plan_batch(self, event_state, deficit):
        """Exact single-sync multi-step lowering/eviction planner using top-W GPU prefilter + min-heap.

        Returns `(has_lower: bool, has_evict: bool, planned: list[tuple[fid, l, h, from_bits, to_bits]])`.
        Eliminates iterative full-table GPU argsort and lower<->evict frontier ping-pong syncs while
        preserving exact greedy `(cost, is_evict, slot_idx)` priority order across `16->8->4->2->0`.
        """
        if event_state is None or deficit <= 0:
            return False, False, []
        dev = self.device
        L, H = self.num_layers, self.max_heads
        lh = L * H
        fids = event_state['fids']
        row_t = event_state['row_t']
        bits = event_state['bits']
        saved_b = event_state['saved_b']
        eoe = event_state['eoe']
        r8 = event_state['r8']
        importance = event_state['importance']
        cost = event_state['cost']

        bits_flat = bits.reshape(-1)
        saved_flat = saved_b.reshape(-1)
        eoe_flat = eoe.reshape(-1)
        r8_flat = r8.reshape(-1)
        imp_flat = importance.reshape(-1)
        cost_flat = cost.reshape(-1)
        total_slots = bits_flat.numel()
        if total_slots == 0:
            return False, False, []

        inf = float('inf')
        active_cost = torch.where(bits_flat > 0, cost_flat, inf)
        is_ib = self.rate_policy == 'info_bottleneck' and 'target_bits' in event_state
        tbits_flat = event_state['target_bits'].reshape(-1) if is_ib else None
        exp = self.distortion_exponent
        next_bits_map = {16: 8, 8: 4, 4: 2, 2: 0}
        bits_to_lvl_map = {16: 0, 8: 1, 4: 2, 2: 3}
        lvl_to_bits_list = (16, 8, 4, 2, 0)
        curr_mult_map = {16: 0.0, 8: 1.0, 4: 17.0, 2: 85.0}
        next_mult_map = {16: 1.0, 8: 17.0, 4: 85.0, 2: 0.0}

        def _scalar_cost(nb, r8_v, eoe_v, imp_v):
            if nb >= 16:
                e_curr = 0.0
            else:
                rc = min(max(r8_v * curr_mult_map[nb], 1e-8), 1e3) ** exp
                e_curr = rc / (1.0 + rc)
            if nb <= 2:
                e_next = 1.0
            else:
                rn = min(max(r8_v * next_mult_map[nb], 1e-8), 1e3) ** exp
                e_next = rn / (1.0 + rn)
            delta_err = e_next - e_curr
            if delta_err < 1e-9:
                delta_err = 1e-9
            return eoe_v * imp_v * delta_err

        ref_b = self.ib_ref_bytes

        def _ib_hull_next(cur_b, r8_v, w_v, ir_row):
            """Scalar 5-point lower convex hull step from `cur_b` in {16, 8, 4, 2} in exact byte space."""
            c_l = bits_to_lvl_map[cur_b]
            r8_c = min(max(r8_v, 1e-6), 100.0)
            r4_c = r8_c * 17.0
            r2_c = r8_c * 85.0
            ys = (
                0.0,
                w_v * (r8_c / (1.0 + r8_c)),
                w_v * (r4_c / (1.0 + r4_c)),
                w_v * (r2_c / (1.0 + r2_c)),
                w_v,
            )
            bs = (ir_row[3], ir_row[4], ir_row[5], ir_row[6], 0)
            b_c = bs[c_l]
            y_c = ys[c_l]
            best_slope = inf
            best_j = 4
            best_sv = max(0, b_c)
            for j in range(c_l + 1, 5):
                delta_b = b_c - bs[j]
                if delta_b <= 0:
                    continue
                dy = max(ys[j] - y_c, 1e-30)
                dx = max(delta_b / ref_b, 1e-12)
                slope = dy / dx
                if slope < best_slope:
                    best_slope = slope
                    best_j = j
                    best_sv = delta_b
            return best_slope, lvl_to_bits_list[best_j], max(0, best_sv)

        # Start with a compact top-W candidate window (1 GPU topk + tiny D2H copy).
        # Each head slot typically saves ~8-32 KB, so deficit // 8192 + 128 gives a tight
        # window (~256-512 slots) while expanding 4x only if the frontier hits cutoff.
        w = min(total_slots, max(256, (int(deficit) // 8192) + 128))
        while True:
            if w < total_slots:
                top_costs, top_flat = torch.topk(active_cost, w, largest=False, sorted=False)
            else:
                top_costs = active_cost
                top_flat = torch.arange(total_slots, dtype=torch.long, device=dev)
            m_idx = torch.div(top_flat, lh, rounding_mode='floor')
            rem_idx = top_flat - m_idx * lh
            r_idx = row_t.index_select(0, m_idx)
            tbl_flat = r_idx * lh + rem_idx

            # Pack candidate floats & ints into two compact D2H transfers (via .tolist(), no .cpu()).
            f_rows = torch.cat((
                top_costs.unsqueeze(1),
                r8_flat.index_select(0, top_flat).unsqueeze(1),
                imp_flat.index_select(0, top_flat).unsqueeze(1),
                self.step_eoe.reshape(-1, 4).index_select(0, tbl_flat),
            ), dim=1).tolist()
            i_cols = [
                top_flat.unsqueeze(1),
                bits_flat.index_select(0, top_flat).to(torch.int64).unsqueeze(1),
                saved_flat.index_select(0, top_flat).to(torch.int64).unsqueeze(1),
                (self.slot_bytes if is_ib else self.step_saved).reshape(-1, 4).index_select(0, tbl_flat).to(torch.int64),
            ]
            if is_ib:
                i_cols.append(tbits_flat.index_select(0, top_flat).to(torch.int64).unsqueeze(1))
            i_rows = torch.cat(tuple(i_cols), dim=1).tolist()

            cutoff = max(row[0] for row in f_rows) if w < total_slots else inf

            lower_heap = []
            evict_heap = []
            for ci, (fr, ir) in enumerate(zip(f_rows, i_rows)):
                c_val = fr[0]
                b_val = ir[1]
                if not math.isfinite(c_val) or b_val <= 0:
                    continue
                if is_ib:
                    tb_val = ir[7]
                    if tb_val > 0:
                        lower_heap.append((c_val, ir[0], ci))
                    else:
                        evict_heap.append((c_val, ir[0], ci))
                else:
                    if b_val > 2:
                        lower_heap.append((c_val, ir[0], ci))
                    elif b_val == 2:
                        evict_heap.append((c_val, ir[0], ci))
            if not lower_heap and not evict_heap:
                return False, False, []
            heapq.heapify(lower_heap)
            heapq.heapify(evict_heap)

            cur_bits = [ir[1] for ir in i_rows]
            cur_saved = [ir[2] for ir in i_rows]
            cur_target = [ir[7] for ir in i_rows] if is_ib else None
            cur_eoe = [0.0] * len(i_rows)
            cur_cost = [fr[0] for fr in f_rows]
            touched = set()
            rem_deficit = int(deficit)
            any_lower = False
            any_evict = False
            need_expand = False
            local_hull_skips = 0

            # Exact wave-frontier equivalence with original GPU plan_batch, using two min-heaps on CPU
            # so alternating lower<->evict frontiers execute in microseconds with zero GPU syncs.
            while rem_deficit > 0 and (lower_heap or evict_heap):
                victim_cost = evict_heap[0][0] if evict_heap else inf
                min_lower = lower_heap[0][0] if lower_heap else inf
                use_lower = min_lower <= victim_cost and math.isfinite(min_lower)
                if not use_lower and not math.isfinite(victim_cost):
                    break
                if w < total_slots and (min_lower if use_lower else victim_cost) >= cutoff:
                    need_expand = True
                    break

                if use_lower:
                    wave_sv = 0
                    wave_popped = []
                    zero_only_cap = lh
                    while lower_heap and lower_heap[0][0] <= victim_cost:
                        if w < total_slots and lower_heap[0][0] >= cutoff:
                            need_expand = True
                            break
                        c_val, fidx, ci = heapq.heappop(lower_heap)
                        wave_popped.append((fidx, ci))
                        sv = cur_saved[ci]
                        if sv > 0:
                            wave_sv += sv
                            if wave_sv >= rem_deficit:
                                break
                        elif wave_sv == 0 and len(wave_popped) >= zero_only_cap:
                            # Guard against degenerate all-zero-savings waves.
                            if not lower_heap or lower_heap[0][0] > victim_cost or cur_saved[lower_heap[0][2]] <= 0:
                                break
                    if need_expand:
                        break
                    if not wave_popped:
                        break
                    any_lower = True
                    for fidx, ci in wave_popped:
                        old_b = cur_bits[ci]
                        nb = cur_target[ci] if is_ib else next_bits_map[old_b]
                        if is_ib and nb != next_bits_map[old_b]:
                            local_hull_skips += 1
                        cur_bits[ci] = nb
                        touched.add(ci)
                        lvl = bits_to_lvl_map[nb]
                        ir = i_rows[ci]
                        fr = f_rows[ci]
                        neoe = fr[3 + lvl]
                        if is_ib:
                            ncost, ntarg, nsv = _ib_hull_next(nb, fr[1], fr[2], ir)
                            cur_target[ci] = ntarg
                            cur_saved[ci] = nsv
                            cur_eoe[ci] = neoe
                            cur_cost[ci] = ncost
                            if ntarg > 0:
                                heapq.heappush(lower_heap, (ncost, fidx, ci))
                            else:
                                heapq.heappush(evict_heap, (ncost, fidx, ci))
                        else:
                            nsv = ir[3 + lvl]
                            ncost = _scalar_cost(nb, fr[1], neoe, fr[2])
                            cur_saved[ci] = nsv
                            cur_eoe[ci] = neoe
                            cur_cost[ci] = ncost
                            if nb > 2:
                                heapq.heappush(lower_heap, (ncost, fidx, ci))
                            elif nb == 2:
                                heapq.heappush(evict_heap, (ncost, fidx, ci))
                    rem_deficit -= wave_sv
                    if wave_sv <= 0:
                        break
                else:
                    wave_sv = 0
                    popped_any = False
                    while evict_heap and evict_heap[0][0] <= min_lower:
                        if w < total_slots and evict_heap[0][0] >= cutoff:
                            need_expand = True
                            break
                        c_val, fidx, ci = heapq.heappop(evict_heap)
                        popped_any = True
                        if is_ib and cur_bits[ci] > 2:
                            local_hull_skips += 1
                        sv = cur_saved[ci]
                        if sv > 0:
                            wave_sv += sv
                        cur_bits[ci] = 0
                        cur_saved[ci] = 0
                        if is_ib:
                            cur_target[ci] = 0
                        cur_eoe[ci] = 0.0
                        cur_cost[ci] = 0.0
                        touched.add(ci)
                        if wave_sv >= rem_deficit:
                            break
                    if need_expand:
                        break
                    if not popped_any:
                        break
                    any_evict = True
                    rem_deficit -= wave_sv
                    if wave_sv <= 0:
                        break

            if need_expand and w < total_slots:
                w = min(total_slots, w * 4)
                continue

            if not touched:
                return any_lower, any_evict, []

            upd_flat = []
            upd_bits = []
            upd_saved = []
            upd_tbits = []
            upd_eoe = []
            upd_cost = []
            planned = []
            for ci in sorted(touched, key=lambda idx: i_rows[idx][0]):
                fidx = i_rows[ci][0]
                fb = i_rows[ci][1]
                tb = cur_bits[ci]
                if tb == fb:
                    continue
                upd_flat.append(fidx)
                upd_bits.append(tb)
                upd_saved.append(cur_saved[ci])
                if is_ib:
                    upd_tbits.append(cur_target[ci])
                upd_eoe.append(cur_eoe[ci])
                upd_cost.append(cur_cost[ci])
                m_i, rem_i = divmod(fidx, lh)
                l_i, h_i = divmod(rem_i, H)
                planned.append((fids[m_i], l_i, h_i, fb, tb))

            if not planned:
                return any_lower, any_evict, []

            if is_ib:
                self.hull_skips += local_hull_skips
                i_upd = torch.tensor((upd_flat, upd_bits, upd_saved, upd_tbits), dtype=torch.int64, device=dev)
                tbits_flat[i_upd[0]] = i_upd[3].to(torch.int8)
            else:
                i_upd = torch.tensor((upd_flat, upd_bits, upd_saved), dtype=torch.int64, device=dev)
            f_upd = torch.tensor((upd_eoe, upd_cost), dtype=torch.float32, device=dev)
            idx_t = i_upd[0]
            bits_flat[idx_t] = i_upd[1].to(torch.int8)
            saved_flat[idx_t] = i_upd[2].to(torch.int32)
            eoe_flat[idx_t] = f_upd[0]
            cost_flat[idx_t] = f_upd[1]
            return any_lower, any_evict, planned

    def select_batch(self, active_fids, next_id, recent_frames, deficit, *, event_state=None):
        """Compatibility single-step selector returning `(is_lower, [(fid, l, h, from_bits)])`."""
        if event_state is None:
            event_state = self.begin_event(active_fids, next_id, recent_frames)
        if event_state is None:
            return True, []
        has_lower, _, planned = self.plan_batch(event_state, deficit)
        return has_lower, [(fid, l, h, fb) for fid, l, h, fb, _ in planned]


def footprint(value, seen=None, storages=None):
    """Python metadata plus actual tensor storage, deduplicating aliases."""
    seen = set() if seen is None else seen
    storages = set() if storages is None else storages
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        identity = (str(value.device), storage.data_ptr(), storage.nbytes())
        if identity not in storages:
            storages.add(identity)
            size += storage.nbytes()
    elif is_dataclass(value):
        if hasattr(value, '__dict__'):
            size += footprint(vars(value), seen, storages)
        else:
            size += sum(footprint(getattr(value, name), seen, storages) for name in value.__dataclass_fields__)
    elif isinstance(value, dict):
        size += sum(footprint(k, seen, storages) + footprint(v, seen, storages) for k, v in value.items())
    elif isinstance(value, (tuple, list, set)):
        size += sum(footprint(v, seen, storages) for v in value)
    return size


def tensor_storage_bytes(value, device_type=None, seen=None, storages=None):
    """Unique tensor payload bytes, excluding Python metadata and allocator reserves."""
    seen = set() if seen is None else seen
    storages = set() if storages is None else storages
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        identity = (str(value.device), storage.data_ptr(), storage.nbytes())
        if identity in storages or (device_type is not None and value.device.type != device_type):
            return 0
        storages.add(identity)
        return storage.nbytes()
    if is_dataclass(value):
        children = (vars(value).values() if hasattr(value, '__dict__')
                    else (getattr(value, name) for name in value.__dataclass_fields__))
        return sum(tensor_storage_bytes(child, device_type, seen, storages) for child in children)
    children = value.values() if isinstance(value, dict) else value if isinstance(value, (tuple, list)) else ()
    return sum(tensor_storage_bytes(child, device_type, seen, storages) for child in children)


def resident_copy(x, dtype=torch.float16):
    return x.detach().to(dtype=dtype).clone().contiguous()


def _fused_partition_supported(entries, scores):
    return (scores.is_cuda and torch.version.cuda is not None and scores.dtype == torch.float32
            and 0 < scores.shape[-1] <= 4096 and not scores.requires_grad
            and _HAS_TRITON
            and all(entry.high_k.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and entry.high_k.dtype == entries[0].high_k.dtype
                    and entry.high_v.shape == entry.high_k.shape
                    and entry.high_k.shape == entries[0].high_k.shape
                    and entry.high_indices.shape == (scores.shape[-1],)
                    and entry.high_indices.dtype == torch.int32
                    and all(x.device == scores.device and x.is_contiguous() and not x.requires_grad
                            for x in (entry.high_k, entry.high_v, entry.high_indices))
                    and entry.high_v.dtype == entry.high_k.dtype for entry in entries))


def _fused_frame_local_batch_supported(pending, frame_keys, frame_queries, num_layers):
    total = num_layers * len(pending)
    if total == 0 or total > 65535:
        return False
    first_e = pending[0].layers[0]
    first_k = frame_keys[0][0]
    raw_q0 = frame_queries[0][0]
    q0_is_stats = raw_q0.ndim == 3 and raw_q0.shape[0] == 2
    if first_e.high_offsets is not None or first_k.ndim != 3 or not (raw_q0.ndim == 2 or q0_is_stats):
        return False
    first_q = raw_q0[0] if q0_is_stats else raw_q0
    heads, tokens, dim = first_k.shape
    if not (0 < tokens <= 4096 and 0 < dim <= 256 and first_q.shape[0] % heads == 0 and first_q.shape[-1] == dim):
        return False
    device = first_k.device
    for layer in range(num_layers):
        for frame, k_row, q_row in zip(pending, frame_keys, frame_queries):
            e, k, q = frame.layers[layer], k_row[layer], q_row[layer]
            if (e.high_offsets is not None
                    or e.high_k.shape != first_k.shape or e.high_v.shape != first_k.shape
                    or e.high_k.dtype != first_e.high_k.dtype or e.high_v.dtype != first_e.high_k.dtype
                    or e.high_indices.shape != (tokens,) or e.high_indices.dtype != torch.int32
                    or k.shape != first_k.shape or k.dtype != first_k.dtype or k.device != device
                    or q.shape != raw_q0.shape or q.dtype != raw_q0.dtype or q.device != device
                    or any(x.device != device or not x.is_contiguous() or x.requires_grad
                           for x in (e.high_k, e.high_v, e.high_indices))
                    or k.requires_grad or q.requires_grad):
                return False
    from .segments import _fused_frame_scores_supported
    probe_scores = first_k.new_empty((1, heads, tokens), dtype=torch.float32)
    return (_fused_frame_scores_supported(first_q[None], [first_k])
            and _fused_partition_supported([first_e], probe_scores))


def _fused_frame_info_batch_supported(pending, frame_keys, frame_queries, num_layers):
    total = num_layers * len(pending)
    if total == 0 or total > 65535 or not _HAS_TRITON or torch.version.cuda is None:
        return False
    first_e = pending[0].layers[0]
    first_k = frame_keys[0][0]
    first_q = frame_queries[0][0]
    if first_e.high_offsets is not None or first_k.ndim != 3:
        return False
    q_ok = (first_q.ndim == 2) or (first_q.ndim == 3 and first_q.shape[0] == 2)
    if not q_ok:
        return False
    q_heads = first_q.shape[-2]
    q_dim = first_q.shape[-1]
    heads, tokens, dim = first_k.shape
    if not (0 < tokens <= 4096 and 0 < dim <= 256 and q_heads % heads == 0 and q_dim == dim):
        return False
    device = first_k.device
    if device.type != 'cuda' or first_k.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if first_q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    for layer in range(num_layers):
        for frame, k_row, q_row in zip(pending, frame_keys, frame_queries):
            e, k, q = frame.layers[layer], k_row[layer], q_row[layer]
            if (e.high_offsets is not None
                    or e.high_k.shape != first_k.shape or e.high_v.shape != first_k.shape
                    or e.high_k.dtype != first_e.high_k.dtype or e.high_v.dtype != first_e.high_k.dtype
                    or e.high_indices.shape != (tokens,) or e.high_indices.dtype != torch.int32
                    or k.shape != first_k.shape or k.dtype != first_k.dtype or k.device != device
                    or q.shape != first_q.shape or q.dtype != first_q.dtype or q.device != device
                    or any(x.device != device or not x.is_contiguous() or x.requires_grad
                           for x in (e.high_k, e.high_v, e.high_indices))
                    or k.requires_grad or q.requires_grad):
                return False
    return first_e.high_k.dtype in (torch.float16, torch.bfloat16, torch.float32)


def _fused_retrieval_rotary_supported(query, keys, rope):
    freq = rope.inv_freq
    return (query.is_cuda and torch.version.cuda is not None and query.is_contiguous()
            and query.ndim == 4 and query.shape[0] == 1 and query.shape[-2] > 0
            and keys.ndim == 3 and keys.shape[-1] == query.shape[-1] and keys.is_contiguous()
            and freq.ndim == 1 and 0 < freq.numel() * 2 <= query.shape[-1] <= 256
            and freq.device == query.device and freq.dtype == torch.float32
            and _HAS_TRITON)


@dataclass(frozen=True, slots=True)
class LayerFrame:
    high_indices: torch.Tensor
    high_k: torch.Tensor | PackedKV | CompactPackedKV
    high_v: torch.Tensor | PackedKV | CompactPackedKV
    low_indices: torch.Tensor
    low_k: object
    low_v: object
    representative: torch.Tensor
    bits: int = 16  # 16 denotes unquantized model dtype; otherwise integer code bits.
    dtype: torch.dtype = torch.float16
    # None denotes the rectangular, unclassified/legacy layout. Classified
    # payloads are [sum(head_lengths), D], with head-major flat token indices.
    high_offsets: tuple | None = None
    low_offsets: tuple | None = None
    # True when representative averages pre-RoPE keys (1D RoPE), eliminating
    # intra-frame phase cancellation and post-pruning spatial RoPE skew.
    representative_is_prerope: bool = False

    @classmethod
    def full(cls, key, value, dtype=torch.float16, *, representative=None, representative_is_prerope=False,
             _take_ownership=False, _high_indices=None, _empty_indices=None):
        if _take_ownership and key.dtype == dtype and key.is_contiguous():
            key = key.detach()
        else:
            key = resident_copy(key, dtype)
        if _take_ownership and value.dtype == dtype and value.is_contiguous():
            value = value.detach()
        else:
            value = resident_copy(value, dtype)
        if key.shape != value.shape or key.ndim != 3:
            raise ValueError('Expected matching [kv_heads, tokens, head_dim] tensors')
        if representative is None:
            rep = key.float().mean(1).to(dtype)
        else:
            if _take_ownership and representative.dtype == dtype and representative.is_contiguous():
                rep = representative.detach()
            else:
                rep = resident_copy(representative, dtype)
            if rep.shape != (key.shape[0], key.shape[2]) or rep.device != key.device:
                raise ValueError('Representative must match [kv_heads, head_dim] on key device')
        hi = (_high_indices if _high_indices is not None
              else torch.arange(key.shape[1], dtype=torch.int32, device=key.device))
        li = (_empty_indices if _empty_indices is not None
              else torch.empty(0, dtype=torch.int32, device=key.device))
        return cls(hi, key, value, li, None, None,
                   rep, dtype=dtype, representative_is_prerope=representative_is_prerope)

    def classify(self, query, score_key, *, headwise=False):
        """Use pre-RoPE scores to select rows from the post-RoPE KV payload."""
        if score_key.shape != self.high_k.shape:
            raise ValueError('Scoring key must match the unpartitioned frame')
        return self.classify_scores(summary_scores(query, score_key, headwise=headwise))

    def classify_scores(self, scores):
        """Partition each head at its frame-local mean; payloads own storage."""
        if scores.ndim == 2:
            if scores.shape != self.high_k.shape[:2]:
                raise ValueError('Expected one score per KV head and token')
            threshold = torch.minimum(scores.mean(-1, keepdim=True), scores.max(-1, keepdim=True).values)
            high = scores >= threshold
            counts = high.sum(-1).tolist()  # One synchronization per frame, not per head.
            high_offsets, low_offsets = [0], [0]
            for count in counts:
                high_offsets.append(high_offsets[-1] + count)
                low_offsets.append(low_offsets[-1] + scores.shape[-1] - count)
            high_rows = high.flatten().nonzero(as_tuple=True)[0]
            low_rows = (~high).flatten().nonzero(as_tuple=True)[0]
            indices = self.high_indices.expand(scores.shape[0], -1).reshape(-1)
            key, value = self.high_k.flatten(0, 1), self.high_v.flatten(0, 1)
            return replace(self, high_indices=indices.index_select(0, high_rows),
                           low_indices=indices.index_select(0, low_rows),
                           high_k=key.index_select(0, high_rows), high_v=value.index_select(0, high_rows),
                           low_k=key.index_select(0, low_rows), low_v=value.index_select(0, low_rows),
                           high_offsets=tuple(high_offsets), low_offsets=tuple(low_offsets))
        if scores.ndim != 1 or scores.shape[0] != self.high_k.shape[1]:
            raise ValueError('Expected per-head scores or an explicit shared token mask')
        threshold = torch.minimum(scores.mean(), scores.max())
        high = scores >= threshold
        # Boolean indexing would rediscover these positions for all six payloads.
        high_rows = high.nonzero(as_tuple=True)[0]
        low_rows = (~high).nonzero(as_tuple=True)[0]
        return replace(self, high_indices=self.high_indices.index_select(0, high_rows),
                       high_k=self.high_k.index_select(1, high_rows),
                       high_v=self.high_v.index_select(1, high_rows),
                       low_indices=self.high_indices.index_select(0, low_rows),
                       low_k=self.high_k.index_select(1, low_rows),
                       low_v=self.high_v.index_select(1, low_rows))

    @staticmethod
    def classify_batch(entries, scores):
        """Partition a layer's unclassified frames, with one CUDA counts readback."""
        if not entries or scores.ndim != 3 or scores.shape[0] != len(entries):
            raise ValueError('Expected [frames, KV heads, tokens] scores')
        if any(entry.high_offsets is not None or entry.high_k.shape[:2] != scores.shape[1:]
               for entry in entries):
            raise ValueError('Scores must match unpartitioned frame KV')
        if _fused_partition_supported(entries, scores):
            from .scoring_kernels import partition_frames
            return [replace(entry, **parts) for entry, parts in zip(entries, partition_frames(entries, scores))]
        return [entry.classify_scores(row) for entry, row in zip(entries, scores)]

    def classify_info_scores(self, psi):
        """Partition each head (or shared layer) using parameter-free Scheffe Value-Innovation mask."""
        high = compute_info_nucleus_mask(psi)
        if psi.ndim == 2:
            if psi.shape != self.high_k.shape[:2]:
                raise ValueError('Expected one psi score per KV head and token')
            counts = high.sum(-1).tolist()
            high_offsets, low_offsets = [0], [0]
            for count in counts:
                high_offsets.append(high_offsets[-1] + count)
                low_offsets.append(low_offsets[-1] + psi.shape[-1] - count)
            high_rows = high.flatten().nonzero(as_tuple=True)[0]
            low_rows = (~high).flatten().nonzero(as_tuple=True)[0]
            indices = self.high_indices.expand(psi.shape[0], -1).reshape(-1)
            key, value = self.high_k.flatten(0, 1), self.high_v.flatten(0, 1)
            return replace(self, high_indices=indices.index_select(0, high_rows),
                           low_indices=indices.index_select(0, low_rows),
                           high_k=key.index_select(0, high_rows), high_v=value.index_select(0, high_rows),
                           low_k=key.index_select(0, low_rows), low_v=value.index_select(0, low_rows),
                           high_offsets=tuple(high_offsets), low_offsets=tuple(low_offsets))
        if psi.ndim != 1 or psi.shape[0] != self.high_k.shape[1]:
            raise ValueError('Expected per-head or shared per-token psi scores')
        high_rows = high.nonzero(as_tuple=True)[0]
        low_rows = (~high).nonzero(as_tuple=True)[0]
        return replace(self, high_indices=self.high_indices.index_select(0, high_rows),
                       high_k=self.high_k.index_select(1, high_rows),
                       high_v=self.high_v.index_select(1, high_rows),
                       low_indices=self.high_indices.index_select(0, low_rows),
                       low_k=self.high_k.index_select(1, low_rows),
                       low_v=self.high_v.index_select(1, low_rows))

    def to_compact_full(self):
        """Convert an unpartitioned rectangular LayerFrame into equal-length compact layout."""
        if self.high_offsets is not None:
            return self
        heads, tokens = self.high_k.shape[:2]
        high_offsets = tuple(h * tokens for h in range(heads + 1))
        low_offsets = (0,) * (heads + 1)
        indices = self.high_indices.expand(heads, -1).reshape(-1).contiguous()
        return replace(
            self,
            high_indices=indices,
            high_k=self.high_k.flatten(0, 1).contiguous(),
            high_v=self.high_v.flatten(0, 1).contiguous(),
            low_indices=torch.empty(0, dtype=self.high_indices.dtype, device=self.high_indices.device),
            low_k=None,
            low_v=None,
            high_offsets=high_offsets,
            low_offsets=low_offsets,
        )

    def shrink(self, group_size):
        """Lower the retained high region by one precision level."""
        if not self.high_indices.numel() or self.bits == 2:
            return self
        if self.bits == 16 and not isinstance(self.high_k, CompactPackedKV):
            if self.high_offsets is not None:
                key = CompactPackedKV.quantize(self.high_k, self.high_offsets, group_size, axis='channel')
                value = CompactPackedKV.quantize(self.high_v, self.high_offsets, group_size, axis='token')
            else:
                key = PackedKV.quantize(self.high_k, group_size, axis='channel', bits=8)
                value = PackedKV.quantize(self.high_v, group_size, axis='token', bits=8)
        else:
            key, value = self.high_k.shrink(), self.high_v.shrink()
        return replace(self, high_k=key, high_v=value, bits=key.bits)

    def _high_representative(self, *, position_bias=None, rope_start=0):
        """Mean of surviving unquantized high-score keys per KV head.

        When `representative_is_prerope` is set (1D RoPE), surviving post-RoPE keys
        are un-rotated back to pre-RoPE coordinates using `rope_start + high_indices`
        before averaging so neither phase cancellation nor top/bottom spatial skew
        corrupts frame retrieval scores. Direct callers omitting `position_bias`
        retain the existing pre-RoPE representative instead of mixing coordinates.
        """
        if not isinstance(self.high_k, torch.Tensor):
            return self.representative
        if self.representative_is_prerope and position_bias is None:
            return self.representative
        if self.high_offsets is not None:
            if not self.high_k.shape[0]:
                return self.representative
            high_k = self.high_k.float()
            if self.representative_is_prerope:
                high_k = rotate_at(high_k, -(int(rope_start) + self.high_indices.long()), position_bias)
            rows = [high_k[a:b].mean(0) if b > a else self.representative[h].float()
                    for h, (a, b) in enumerate(zip(self.high_offsets, self.high_offsets[1:]))]
            return torch.stack(rows).to(self.dtype).contiguous()
        if not self.high_k.shape[1]:
            return self.representative
        high_k = self.high_k.float()
        if self.representative_is_prerope:
            high_k = rotate_at(high_k, -(int(rope_start) + self.high_indices.long()), position_bias)
        return high_k.mean(1).to(self.dtype).contiguous()

    def drop_low(self, *, position_bias=None, rope_start=0, representative_override=None):
        if not self.low_indices.numel():
            return self
        rep = (self._high_representative(position_bias=position_bias, rope_start=rope_start)
               if representative_override is None else representative_override)
        return replace(self, low_indices=torch.empty(0, dtype=torch.int32, device=self.high_indices.device),
                       low_k=None, low_v=None,
                       low_offsets=None if self.low_offsets is None else (0,) * len(self.low_offsets),
                       representative=rep)

    def to(self, device, *, pin_memory=False):
        """Move compressed payloads intact, including indices and quantizer metadata.

        D2H is blocking so the archive is ready before publication. Pinned CPU
        payloads can be loaded asynchronously on the retrieval stream.
        """
        device = torch.device(device)
        if self.high_indices.device == device:
            return self

        def move(value):
            if isinstance(value, torch.Tensor):
                result = value.to(device=device, non_blocking=device.type == 'cuda')
                return result.pin_memory() if pin_memory and device.type == 'cpu' else result
            if isinstance(value, CompactPackedKV):
                return replace(
                    value, data=move(value.data), scale=move(value.scale), offset=move(value.offset),
                    unpacked=None if value.unpacked is None else move(value.unpacked),
                )
            if isinstance(value, PackedKV):
                return replace(value, data=move(value.data), scale=move(value.scale), offset=move(value.offset))
            return value

        return replace(self, **{name: move(getattr(self, name)) for name in
                       ('high_indices', 'high_k', 'high_v', 'low_indices', 'low_k', 'low_v', 'representative')})

    @property
    def heads(self):
        return self.representative.shape[0]

    def head_bit_widths(self):
        """Bit-width per KV head (16/8/4/2, or 0 when evicted/empty), without device sync."""
        if isinstance(self.high_k, CompactPackedKV):
            return self.high_k.effective_head_bits()
        if self.high_offsets is not None:
            return tuple(
                self.bits if self.high_offsets[h + 1] > self.high_offsets[h] else 0
                for h in range(self.heads)
            )
        return (self.bits if self.high_indices.numel() else 0,) * self.heads

    def head_token_counts(self):
        """Actual surviving token count per KV head (high + low), without device sync."""
        if self.high_offsets is None and self.low_offsets is None:
            total = self.high_indices.numel() + self.low_indices.numel()
            return (total,) * self.heads
        return tuple(
            (self.high_indices.numel() if self.high_offsets is None else self.high_offsets[h + 1] - self.high_offsets[h])
            + (self.low_indices.numel() if self.low_offsets is None else self.low_offsets[h + 1] - self.low_offsets[h])
            for h in range(self.heads)
        )

    def head_storage_bytes(self, head):
        """Exact tensor payload bytes owned by one KV head in compact layout."""
        if self.high_offsets is None:
            return 0
        total = 0
        for payload, ids, offsets in ((self.high_k, self.high_indices, self.high_offsets),
                                      (self.low_k, self.low_indices, self.low_offsets)):
            if offsets is None or payload is None:
                continue
            t0, t1 = offsets[head], offsets[head + 1]
            if t1 > t0:
                total += (t1 - t0) * ids.element_size()
        for payload, offsets in ((self.high_k, self.high_offsets), (self.high_v, self.high_offsets),
                                 (self.low_k, self.low_offsets), (self.low_v, self.low_offsets)):
            if offsets is None or payload is None:
                continue
            t0, t1 = offsets[head], offsets[head + 1]
            if t1 == t0:
                continue
            if isinstance(payload, CompactPackedKV):
                hb = payload.effective_head_bits()[head]
                if hb == 16 and payload.unpacked is not None:
                    u0, u1 = payload.unpacked_offsets[head], payload.unpacked_offsets[head + 1]
                    total += (u1 - u0) * payload.dim * payload.unpacked.element_size()
                else:
                    total += (payload.data_offsets[head + 1] - payload.data_offsets[head]) * payload.data.element_size()
                    total += (payload.parameter_offsets[head + 1] - payload.parameter_offsets[head]) * (
                        payload.scale.element_size() + payload.offset.element_size())
            else:
                total += (t1 - t0) * payload.shape[-1] * payload.element_size()
        return total

    def drop_heads(self, drop_heads):
        """Evict a subset of KV heads from a compact layer frame, freeing their storage."""
        if self.high_offsets is None:
            raise ValueError('Per-head eviction requires compact headwise layout')
        drop = set(drop_heads)
        counts = self.head_token_counts()
        if not drop or all(counts[h] == 0 for h in drop if 0 <= h < self.heads):
            return self
        device = self.high_indices.device
        dim = self.representative.shape[-1]

        def join(parts, empty_shape, dtype):
            if not parts:
                return torch.empty(empty_shape, dtype=dtype, device=device)
            return (parts[0].clone() if len(parts) == 1 else torch.cat(parts)).contiguous()

        def slice_dense(key, value, ids, offsets):
            k_parts, v_parts, i_parts = [], [], []
            new_offsets = [0]
            for h in range(self.heads):
                a, b = offsets[h], offsets[h + 1]
                if h in drop or b == a:
                    new_offsets.append(new_offsets[-1])
                else:
                    k_parts.append(key[a:b])
                    v_parts.append(value[a:b])
                    i_parts.append(ids[a:b])
                    new_offsets.append(new_offsets[-1] + (b - a))
            return (join(k_parts, (0, dim), self.dtype),
                    join(v_parts, (0, dim), self.dtype),
                    join(i_parts, (0,), ids.dtype),
                    tuple(new_offsets))

        new_bits = self.bits
        if isinstance(self.high_k, CompactPackedKV):
            new_high_k = self.high_k.drop_heads(drop)
            new_high_v = replace(self.high_v.drop_heads(drop), head_offsets=new_high_k.head_offsets)
            new_high_offsets = new_high_k.head_offsets
            new_bits = new_high_k.bits
            id_parts = [self.high_indices[self.high_offsets[h]:self.high_offsets[h + 1]]
                        for h in range(self.heads)
                        if h not in drop and self.high_offsets[h + 1] > self.high_offsets[h]]
            new_high_indices = join(id_parts, (0,), self.high_indices.dtype)
            if new_high_offsets[-1] == 0:
                new_high_k = torch.empty((0, dim), dtype=self.dtype, device=device)
                new_high_v = torch.empty_like(new_high_k)
        else:
            new_high_k, new_high_v, new_high_indices, new_high_offsets = slice_dense(
                self.high_k, self.high_v, self.high_indices, self.high_offsets)
            if new_high_offsets[-1] == 0:
                new_bits = 0

        if self.low_offsets is not None and self.low_indices.numel():
            new_low_k, new_low_v, new_low_indices, new_low_offsets = slice_dense(
                self.low_k, self.low_v, self.low_indices, self.low_offsets)
            if new_low_offsets[-1] == 0:
                new_low_k = new_low_v = None
        else:
            new_low_k, new_low_v, new_low_indices, new_low_offsets = (
                self.low_k, self.low_v, self.low_indices, self.low_offsets)

        return replace(
            self,
            high_indices=new_high_indices, high_k=new_high_k, high_v=new_high_v, high_offsets=new_high_offsets,
            low_indices=new_low_indices, low_k=new_low_k, low_v=new_low_v, low_offsets=new_low_offsets,
            bits=new_bits,
        )

    def head_parts(self, head):
        """Views of high/low payloads for one KV head, without decoding."""
        for key, value, ids, offsets in ((self.high_k, self.high_v, self.high_indices, self.high_offsets),
                                         (self.low_k, self.low_v, self.low_indices, self.low_offsets)):
            if offsets is not None:
                start, end = offsets[head:head+2]
                if end == start:
                    continue
                def view(payload):
                    if isinstance(payload, CompactPackedKV):
                        return payload.head(head)
                    return payload[start:end][None]
                yield view(key), view(value), ids[start:end]
            elif ids.numel():
                def view(payload):
                    if isinstance(payload, PackedKV):
                        return replace(payload, data=payload.data[head:head+1], scale=payload.scale[head:head+1],
                                       offset=payload.offset[head:head+1], shape=(1, *payload.shape[1:]))
                    return payload[head:head+1]
                yield view(key), view(value), ids

    def materialize_head(self, head):
        keys, values, indices = [], [], []
        for key, value, ids in self.head_parts(head):
            keys.append(key.dequantize(dtype=self.dtype) if isinstance(key, PackedKV) else key)
            values.append(value.dequantize(dtype=self.dtype) if isinstance(value, PackedKV) else value)
            indices.append(ids)
        if not indices:
            dim = self.representative.shape[-1]
            device = self.high_indices.device
            empty = torch.empty((1, 0, dim), dtype=self.dtype, device=device)
            return empty, empty.clone(), torch.empty(0, dtype=torch.int32, device=device)
        indices = torch.cat(indices)
        order = indices.argsort()
        return torch.cat(keys, 1)[:, order].contiguous(), torch.cat(values, 1)[:, order].contiguous(), indices[order]

    def materialize(self, device=None):
        device = self.high_indices.device if device is None else torch.device(device)
        if device != self.high_indices.device:
            raise ValueError('Cache materialization must stay on the cache device; offload is disabled')
        if self.high_offsets is not None:
            parts = [self.materialize_head(h) for h in range(self.heads)]
            lengths = [part[0].shape[1] for part in parts]
            if len(set(lengths)) != 1:
                raise ValueError('Unequal head lengths require materialize_head() or headwise retrieval')
            # Recent frames retain both regions and therefore identical source
            # positions. Other equal-length heads can have distinct positions.
            ids = torch.stack([part[2] for part in parts])
            if torch.equal(ids, ids[:1].expand_as(ids)):
                ids = ids[0]
            return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), ids
        keys = [self.high_k.dequantize(device, dtype=self.dtype) if isinstance(self.high_k, PackedKV) else self.high_k.to(device)]
        values = [self.high_v.dequantize(device, dtype=self.dtype) if isinstance(self.high_v, PackedKV) else self.high_v.to(device)]
        indices = [self.high_indices]
        if self.low_indices.numel():
            keys.append(self.low_k.dequantize(device, dtype=self.dtype) if isinstance(self.low_k, PackedKV) else self.low_k.to(device))
            values.append(self.low_v.dequantize(device, dtype=self.dtype) if isinstance(self.low_v, PackedKV) else self.low_v.to(device))
            indices.append(self.low_indices)
        indices = torch.cat(indices)
        order = indices.argsort().to(device)
        return (torch.cat(keys, 1)[:, order].contiguous(),
                torch.cat(values, 1)[:, order].contiguous(), indices.sort().values)


@dataclass(frozen=True, slots=True)
class Frame:
    frame_id: int
    timestamp: float
    segment_id: int
    layers: tuple
    closed: bool = False
    hits: int = 0  # Number of questions that retrieved this frame (once per question).
    score_error: str = ''
    rope_start: int = 0
    token_count: int = 0
    grid_hw: tuple[int, int] | None = None
    # Per-(layer, KV head) historical activation counts, kept on Frame so updating
    # hit counters never mutates LayerFrame identities or invalidates EncodingPrefix.
    head_hits: tuple | None = None


@dataclass(frozen=True, slots=True)
class CacheSnapshot:
    version: int
    question_id: int
    sink: tuple
    frames: tuple
    recent_ids: tuple
    # Optional observation of the retrieval forward, before KV materialization.
    on_retrieval: Callable | None = None

    def _gather_representatives(self, layer, frames, device):
        """Transfer retrieval vectors in one batch per storage device."""
        groups = {}
        for frame in frames:
            groups.setdefault(frame.layers[layer].representative.device, []).append(frame)
        ordered = [groups[d] for d in sorted(groups, key=str)]
        parts = [torch.stack([f.layers[layer].representative for f in group]).to(device)
                 for group in ordered]
        return [f for group in ordered for f in group], (parts[0] if len(parts) == 1 else torch.cat(parts))

    def _rope1d_layout(self, sink_length, frames, max_position_embeddings=None, reserved_tokens=0, *, max_frames=None):
        """Preserve encoding-time 1D RoPE positions; compact with non-overlapping frame slots on overflow.

        Returns `(deltas_by_frame_id, qa_start)` where each surviving token `i` of frame `f`
        is placed at `f.rope_start + deltas[f.frame_id] + i` (so `delta == 0` keeps exact
        encoding-time RoPE coordinates without re-rotation, preserving intra-frame and
        inter-frame spacing). When even non-overlapping full frame slots exceed
        `max_position_embeddings - reserved_tokens`, returns `(None, None)` so callers
        fall back to strictly-monotone surviving-token compaction (`REBASE_MODE=0`)
        instead of overlapping adjacent frame intervals.
        """
        if not frames:
            return {}, sink_length
        ordered = sorted(frames, key=attrgetter('timestamp', 'frame_id'))
        max_end = max(f.rope_start + max(1, f.token_count) for f in ordered)
        qa_start = max(sink_length, max_end)
        if max_position_embeddings is None or qa_start + reserved_tokens <= max_position_embeddings:
            return {f.frame_id: 0 for f in ordered}, qa_start
        eff = ordered[-max_frames:] if (max_frames is not None and len(ordered) > max_frames) else ordered
        total_tokens = sum(max(1, f.token_count) for f in eff)
        if sink_length + total_tokens + reserved_tokens <= max_position_embeddings:
            cursor = sink_length
            deltas = {}
            for f in eff:
                deltas[f.frame_id] = cursor - f.rope_start
                cursor += max(1, f.token_count)
            return deltas, cursor
        return None, None

    def _mrope_layout(self, sink_length, frames, max_position_embeddings=None, reserved_tokens=0, *, max_frames=None):
        """Preserve original 3D M-RoPE positions; compact only the t-axis on overflow."""
        if not frames:
            return {}, sink_length
        max_spatial = max((sink_length + max(f.grid_hw) - 1 for f in frames if f.grid_hw is not None),
                          default=sink_length - 1)
        max_t = max(f.rope_start for f in frames)
        qa_start = max(max_t, max_spatial) + 1
        if max_position_embeddings is None or qa_start + reserved_tokens <= max_position_embeddings:
            return {f.frame_id: 0 for f in frames}, qa_start
        unique_ts = sorted({f.rope_start for f in frames})
        compact_map = {t: sink_length + idx for idx, t in enumerate(unique_ts)}
        deltas = {f.frame_id: compact_map[f.rope_start] - f.rope_start for f in frames}
        effective_t = len(unique_ts) if max_frames is None else min(len(unique_ts), max_frames)
        qa_start = max(sink_length + effective_t - 1, max_spatial) + 1
        if max_frames is not None and max_position_embeddings is not None:
            qa_start = min(qa_start, max(sink_length + 1, max_position_embeddings - reserved_tokens))
        return deltas, qa_start

    def _history_inputs(self, layer, query, position_bias, *, shift_keys=False, include_recent=False,
                        mean_query=True, rotary_tables=None, max_position_embeddings=None,
                        topk=None, qa_reserved_tokens=0, skip_empty_layers=False):
        protected = set(self.recent_ids)
        if skip_empty_layers:
            available = [
                f for f in self.frames
                if f.frame_id not in protected and (
                    f.layers[layer].bits != 0 or f.layers[layer].low_indices.numel() > 0
                )
            ]
        else:
            available = [f for f in self.frames if f.frame_id not in protected]
        if query.device != self.sink[layer][0].device:
            raise ValueError('Query and resident cache must be on the same device')
        if not available:
            return available, None, None, None
        available, keys = self._gather_representatives(layer, available, query.device)
        frames = available
        if include_recent:
            recent = [f for f in self.frames if f.frame_id in protected]
            if recent:
                recent, recent_keys = self._gather_representatives(layer, recent, query.device)
                keys = torch.cat((keys, recent_keys), 0)
                frames = available + recent
        if query.shape[1] % keys.shape[1]:
            raise ValueError('Invalid GQA heads')
        q = query.detach()
        offsets = None
        if position_bias is not None and mrope_section_of(position_bias) is not None:
            sink_length = self.sink[layer][0].shape[1]
            _, qa_pos = self._mrope_layout(
                sink_length, self.frames, max_position_embeddings,
                reserved_tokens=max(q.shape[-2], qa_reserved_tokens),
                max_frames=topk,
            )
            q_positions = torch.arange(qa_pos, qa_pos + q.shape[-2], device=q.device)
            q = rotate_at(q.float(), q_positions, position_bias)
            # Align every frame's temporal section right before qa_pos so all candidates
            # are scored at equal temporal distance while preserving trained (h, w) offsets.
            delta_t = torch.tensor([(qa_pos - 1) - f.rope_start for f in frames],
                                   dtype=torch.int64, device=q.device)
            keys = rotate_temporal_delta(keys.float(), delta_t[:, None], position_bias)
            q = q.float().mean(-2, keepdim=True) if mean_query else q.float()
            return (available, keys.float(), q, (frames, qa_pos) if include_recent else None)
        if position_bias is not None:
            # Pre-RoPE 1D representatives sit at position 0 and are placed at the
            # canonical frame center `-ceil(N/2)` before `q` (no phase cancellation or
            # post-pruning spatial skew); legacy post-RoPE representatives shift by `-end`.
            ends = tuple(
                max(1, (f.token_count + 1) // 2) if f.layers[layer].representative_is_prerope
                else f.rope_start + f.token_count
                for f in frames
            )
            if shift_keys and _fused_retrieval_rotary_supported(q, keys, position_bias):
                from .retrieval_kernels import rotate_retrieval_inputs
                q, keys = rotate_retrieval_inputs(q, keys, ends, position_bias, rotary_tables)
            else:
                offsets = torch.tensor(ends, dtype=torch.int64, device='cpu').to(q.device, non_blocking=True)
                q = rotate_at(q.float(), torch.arange(q.shape[-2], device=q.device), position_bias)
                if shift_keys:
                    keys = rotate_at(keys.float(), -offsets[:, None], position_bias)
        q = q.float().mean(-2, keepdim=True) if mean_query else q.float()
        return (available, keys.float(), q, frames if include_recent else offsets)

    def rank_history(self, layer, query, position_bias, *, per_head=False, max_position_embeddings=None,
                     topk=None, qa_reserved_tokens=0):
        """Rank historical candidates; optionally expose unscaled Q-head logits."""
        available, keys, q, offsets = self._history_inputs(
            layer, query, position_bias, max_position_embeddings=max_position_embeddings,
            topk=topk, qa_reserved_tokens=qa_reserved_tokens)
        if not available:
            empty = query.new_empty((query.shape[1], 0), dtype=torch.float32)
            return available, [], empty if per_head else None
        if offsets is not None:
            q = rotate_at(q.expand(len(available), -1, -1, -1), offsets[:, None, None], position_bias)
        keys = keys.repeat_interleave(query.shape[1] // keys.shape[1], 1)
        products = keys * q.squeeze(-2)
        ranking = products.sum((1, 2)).argsort(descending=True, stable=True).tolist()
        return available, ranking, products.sum(-1).T if per_head else None

    def _history_scores_and_probabilities(self, layer, query, position_bias, *, question_key=None,
                                          rotary_tables=None, max_position_embeddings=None,
                                          topk=None, qa_reserved_tokens=0, skip_empty_layers=False):
        """Compute per-head historical dot-product scores and full-prompt competitive probabilities.

        Frame representatives stand for their surviving tokens per KV head
        (`+log(retained_tokens)`) so historical/recent frames compete with individual
        sink and causal question tokens on the same token-level scale. Evicted (0-token)
        head-frames receive `-inf` score and `0.0` probability.
        Returns `(available, head_scores[Hkv, F_hist], probabilities[Hkv, F_hist], hist_logits[Hq, F_hist])`.
        """
        heads = self.sink[layer][0].shape[0]
        is_mrope = position_bias is not None and mrope_section_of(position_bias) is not None
        available, frame_keys, q, extra = self._history_inputs(
            layer, query, position_bias, shift_keys=True, include_recent=True,
            mean_query=False, rotary_tables=rotary_tables,
            max_position_embeddings=max_position_embeddings,
            topk=topk, qa_reserved_tokens=qa_reserved_tokens,
            skip_empty_layers=skip_empty_layers)
        if not available:
            empty_kv = query.new_empty((heads, 0), dtype=torch.float32)
            return (available, empty_kv, empty_kv.clone(),
                    query.new_empty((query.shape[1], 0), dtype=torch.float32))
        if is_mrope:
            frames, qa_pos = extra
        else:
            frames, qa_pos = extra, None
        if query.shape[0] != 1:
            raise ValueError('Per-head history probabilities require batch size 1')
        hist_count = len(available)
        frame_count, _, dim = frame_keys.shape
        nq = q.shape[-2]
        group = query.shape[1] // heads
        device = query.device
        counts_by_frame = [f.layers[layer].head_token_counts() for f in frames]
        with torch.autocast(device_type=device.type, enabled=False):
            key_parts = [frame_keys.permute(1, 2, 0)]
            sink_k = self.sink[layer][0]
            if sink_k.shape[1]:
                sk = sink_k.float()
                if position_bias is not None and not is_mrope:
                    sink_len = sink_k.shape[1]
                    reserved = max(nq, qa_reserved_tokens)
                    _, qa_pos_1d = self._rope1d_layout(
                        sink_len, self.frames, max_position_embeddings,
                        reserved_tokens=reserved,
                        max_frames=topk,
                    )
                    if qa_pos_1d is not None:
                        shift = torch.tensor(-qa_pos_1d, dtype=torch.int64, device=device)
                    else:
                        # Extreme short-window fallback: QA compacts strictly by surviving
                        # tokens per head (REBASE_MODE=0), so align sink_k to each head's
                        # expected surviving-token prefix length bounded by max_pos - reserved.
                        recent_count = frame_count - hist_count
                        k_hist_budget = None if topk is None else max(0, topk - recent_count)
                        max_prefix = (None if max_position_embeddings is None
                                      else max(sink_len, max_position_embeddings - reserved))
                        prefix_lengths = []
                        for h in range(heads):
                            recent_tok = sum(counts_by_frame[i][h] for i in range(hist_count, frame_count))
                            nonempty_hist = [counts_by_frame[i][h] for i in range(hist_count)
                                             if counts_by_frame[i][h] > 0]
                            if k_hist_budget is None:
                                hist_tok = sum(nonempty_hist)
                            elif nonempty_hist and k_hist_budget > 0:
                                k_eff = min(len(nonempty_hist), k_hist_budget)
                                hist_tok = round(k_eff * (sum(nonempty_hist) / len(nonempty_hist)))
                            else:
                                hist_tok = 0
                            prefix_h = sink_len + recent_tok + hist_tok
                            if max_prefix is not None:
                                prefix_h = min(prefix_h, max_prefix)
                            prefix_lengths.append(prefix_h)
                        if all(p == prefix_lengths[0] for p in prefix_lengths):
                            shift = torch.tensor(-prefix_lengths[0], dtype=torch.int64, device=device)
                        else:
                            shift = torch.tensor([-p for p in prefix_lengths], dtype=torch.int64, device=device)[:, None]
                    sk = rotate_at(sk, shift, position_bias)
                key_parts.append(sk.transpose(1, 2))
            has_question = question_key is not None
            if has_question:
                if (question_key.ndim != 4 or question_key.shape != (1, heads, nq, dim)
                        or question_key.device != device):
                    raise ValueError('question_key must match [1, kv_heads, query_len, head_dim] on query device')
                qk = question_key.detach().float()
                if position_bias is not None:
                    q_pos = torch.arange(qa_pos, qa_pos + nq, device=device) if is_mrope else torch.arange(nq, device=device)
                    qk = rotate_at(qk, q_pos, position_bias)
                key_parts.append(qk[0].transpose(1, 2))
            all_keys = key_parts[0] if len(key_parts) == 1 else torch.cat(key_parts, dim=-1)
            raw = torch.bmm(q[0].reshape(heads, group * nq, dim), all_keys).view(heads, group, nq, -1)
            hist_logits = raw[..., :hist_count].mean(2).flatten(0, 1)
            scores = raw / math.sqrt(dim)
            head_scores = scores[..., :hist_count].mean((1, 2))
            has_empty = any(c == 0 for row in counts_by_frame for c in row)
            first_count = counts_by_frame[0][0]
            if not has_empty and all(c == first_count for row in counts_by_frame for c in row):
                if first_count > 1:
                    scores[..., :frame_count] += math.log(first_count)
            else:
                log_counts = torch.tensor(
                    [[math.log(counts_by_frame[f_idx][h]) if counts_by_frame[f_idx][h] > 0 else float('-inf')
                      for f_idx in range(frame_count)]
                     for h in range(heads)],
                    dtype=torch.float32, device=device,
                ).view(heads, 1, 1, frame_count)
                scores[..., :frame_count] += log_counts
            if has_question and nq > 1:
                future = torch.triu(torch.ones((nq, nq), dtype=torch.bool, device=device), diagonal=1)
                scores[..., -nq:].masked_fill_(future, float('-inf'))
            probs = scores.softmax(-1)[..., :hist_count]
            if has_empty:
                hist_valid = torch.isfinite(log_counts[:, 0, 0, :hist_count])
                head_scores = head_scores.masked_fill(~hist_valid, float('-inf'))
                probs = torch.where(hist_valid.view(heads, 1, 1, hist_count), probs, torch.zeros_like(probs))
            probabilities = probs.mean((1, 2))
        owner_ref = _SINK_OWNERS.get(id(self.sink))
        owner = None if owner_ref is None else owner_ref()
        if owner is not None and available:
            # Convert raw softmax probability O(1/F_alive) to scale-invariant attention lift
            # F_alive * p (mean ~ history attention mass, O(1) matching hit_score) for scheduling.
            alive_counts = (
                hist_valid.sum(dim=-1, keepdim=True).to(probabilities.dtype)
                if has_empty else float(hist_count)
            )
            qa_lift = (probabilities.detach() * alive_counts).clamp(max=_QA_LIFT_CAP)
            owner._record_snapshot_probabilities(
                self.question_id,
                layer,
                tuple(f.frame_id for f in available),
                qa_lift,
            )
        return available, head_scores, probabilities, hist_logits

    def history_probabilities(self, layer, query, position_bias, *, question_key=None, rotary_tables=None,
                              max_position_embeddings=None, topk=None, qa_reserved_tokens=0):
        """Full-prompt softmax over [history, recent, sink, causal question], sliced to history."""
        available, _, probabilities, hist_logits = self._history_scores_and_probabilities(
            layer, query, position_bias, question_key=question_key, rotary_tables=rotary_tables,
            max_position_embeddings=max_position_embeddings, topk=topk,
            qa_reserved_tokens=qa_reserved_tokens)
        return available, probabilities, hist_logits

    def head_history_scores(self, layer, query, position_bias, *, question_key=None, rotary_tables=None,
                            max_position_embeddings=None, topk=None, qa_reserved_tokens=0,
                            skip_empty_layers=False):
        """Per-KV-head historical dot-product scores and competitive full-prompt softmax probabilities.

        Each KV head independently aggregates its GQA query heads over query tokens at
        equal candidate distance (1D `-ceil(N/2)` or 3D `t = qa_pos - 1`), masks evicted
        (0-token) head-frames, and records competitive probabilities (against recent, sink,
        and causal question tokens with `+log(retained_tokens)`) for QA importance in
        `_HeadRateTable` once compression has begun.
        Returns `(available, head_scores[Hkv, F_hist], probabilities[Hkv, F_hist], hist_logits[Hq, F_hist])`.
        """
        return self._history_scores_and_probabilities(
            layer, query, position_bias, question_key=question_key, rotary_tables=rotary_tables,
            max_position_embeddings=max_position_embeddings, topk=topk,
            qa_reserved_tokens=qa_reserved_tokens, skip_empty_layers=skip_empty_layers)

    def _select_head_history_by_budget(self, layer, query, position_bias, budget_tokens, *,
                                       question_key=None, rotary_tables=None,
                                       max_position_embeddings=None, topk=None,
                                       qa_reserved_tokens=0):
        """Independently select historical frames per KV head up to `budget_tokens` surviving tokens.

        Accounts for mandatory `sink` and `recent` tokens on each `(layer, head)` and
        greedily takes the highest-scoring surviving historical frames that fit within
        `sink_tokens + recent_tokens + selected_hist_tokens <= budget_tokens`, skipping
        oversized candidates so remaining budget can still be used by subsequent frames.
        """
        if budget_tokens < 1:
            raise ValueError('budget_tokens must be positive')
        protected = set(self.recent_ids)
        recent = [f for f in self.frames if f.frame_id in protected]
        available, head_scores, _, hist_logits = self.head_history_scores(
            layer, query, position_bias, question_key=question_key, rotary_tables=rotary_tables,
            max_position_embeddings=max_position_embeddings, topk=topk,
            qa_reserved_tokens=qa_reserved_tokens, skip_empty_layers=self.on_retrieval is None)
        heads = self.sink[layer][0].shape[0]
        rows = [[] for _ in range(heads)]
        if not available:
            return rows, available, hist_logits
        sink_tokens = self.sink[layer][0].shape[1]
        orders = head_scores.argsort(dim=-1, descending=True, stable=True).tolist()
        avail_counts = [f.layers[layer].head_token_counts() for f in available]
        recent_counts = [f.layers[layer].head_token_counts() for f in recent]
        selective_heads = []
        for h in range(heads):
            recent_tok = sum(row[h] for row in recent_counts)
            hist_budget = max(0, int(budget_tokens) - sink_tokens - recent_tok)
            alive_cnt = sum(1 for row in avail_counts if row[h] > 0)
            used = 0
            if hist_budget > 0:
                for idx in orders[h]:
                    c = avail_counts[idx][h]
                    if c <= 0 or used + c > hist_budget:
                        continue
                    rows[h].append(available[idx])
                    used += c
                    if used >= hist_budget:
                        break
            selective_heads.append(0 < len(rows[h]) < alive_cnt)
        owner_ref = _SINK_OWNERS.get(id(self.sink))
        owner = None if owner_ref is None else owner_ref()
        if owner is not None:
            owner._record_snapshot_selective(self.question_id, layer, tuple(selective_heads))
        return rows, available, hist_logits

    def _select_frames(self, layer, query, topk, position_bias, rotary_tables=None,
                       max_position_embeddings=None, qa_reserved_tokens=0, budget_tokens=None,
                       question_key=None):
        protected = set(self.recent_ids)
        recent = [f for f in self.frames if f.frame_id in protected]
        chronological = attrgetter('timestamp', 'frame_id')
        ids_by_head = None
        if budget_tokens is not None:
            rows, available, head_scores = self._select_head_history_by_budget(
                layer, query, position_bias, budget_tokens,
                question_key=question_key,
                rotary_tables=rotary_tables,
                max_position_embeddings=max_position_embeddings,
                topk=topk,
                qa_reserved_tokens=qa_reserved_tokens)
            unique = {f.frame_id: f for f in recent}
            ids_by_head = []
            for row in rows:
                unique.update((f.frame_id, f) for f in row)
                ids_by_head.append([f.frame_id for f in sorted(row + recent, key=chronological)])
            selected = list(unique.values())
        else:
            k = topk - len(protected)
            if k < 0:
                raise ValueError('topk must accommodate the recent frames')
            available, ranking, head_scores = self.rank_history(
                layer, query, position_bias, per_head=self.on_retrieval is not None,
                max_position_embeddings=max_position_embeddings,
                topk=topk, qa_reserved_tokens=qa_reserved_tokens)
            selected = recent + [available[i] for i in ranking[:k]]
            hist_sel = len(selected) - len(recent)
            is_selective = 0 < hist_sel < len(available)
            owner_ref = _SINK_OWNERS.get(id(self.sink))
            owner = None if owner_ref is None else owner_ref()
            if owner is not None:
                num_heads = self.sink[layer][0].shape[0]
                owner._record_snapshot_selective(self.question_id, layer, (is_selective,) * num_heads)
        selected.sort(key=chronological)
        if self.on_retrieval is not None:
            if getattr(self.on_retrieval, '_accepts_head_details', False):
                details = dict(
                    selected_by_head=ids_by_head,
                    budget_tokens=budget_tokens,
                    sink_tokens=int(self.sink[layer][0].shape[1]),
                    head_token_counts={
                        str(f.frame_id): list(f.layers[layer].head_token_counts())
                        for f in (*available, *recent)
                    },
                )
                self.on_retrieval(layer, [f.frame_id for f in available], head_scores,
                                  [f.frame_id for f in selected], details=details)
            else:
                self.on_retrieval(layer, [f.frame_id for f in available], head_scores, [f.frame_id for f in selected])
        return selected, ids_by_head

    def retrieve_layer(self, layer, query, topk=64, profiler=None, *,
                       position_bias=None, with_rope_positions=False, packed=False, headwise=False,
                       batched=False, rotary_tables=None, max_position_embeddings=None,
                       qa_reserved_tokens=0, head_activations=None, budget_tokens=None,
                       question_key=None):
        """Select frames independently per KV head up to `budget_tokens`, or fallback to shared `topk`.

        Per-head token-budget retrieval (`budget_tokens is not None`) and headwise
        retrieval return the per-head KV cache and the chronological union of frame IDs.
        Batched retrieval uses RaggedKVCache. The rectangular compatibility result
        requires equal total head lengths. Its source positions may be [heads, tokens]
        when indices differ.
        """
        device = query.device
        if device != self.sink[layer][0].device:
            raise ValueError('Query and resident cache must be on the same device')
        is_mrope = position_bias is not None and mrope_section_of(position_bias) is not None
        selected, ids_by_head = self._select_frames(
            layer, query, topk, position_bias, rotary_tables=rotary_tables,
            max_position_embeddings=max_position_embeddings,
            qa_reserved_tokens=qa_reserved_tokens, budget_tokens=budget_tokens,
            question_key=question_key)
        if head_activations is not None:
            protected = set(self.recent_ids)
            num_heads = self.sink[layer][0].shape[0]
            if ids_by_head is not None:
                head_activations[layer] = tuple(
                    tuple(fid for fid in row if fid not in protected)
                    for row in ids_by_head
                )
            else:
                hist_frames = [f for f in selected if f.frame_id not in protected]
                head_activations[layer] = tuple(
                    tuple(f.frame_id for f in hist_frames if f.layers[layer].head_token_counts()[h] > 0)
                    for h in range(num_heads)
                )
        headwise = headwise or budget_tokens is not None
        with measure(profiler, 'cache_materialization'):
            # Only selected frames and this decoder layer are loaded. The CPU
            # archive remains authoritative; retrieval does not grow residency.
            selected = [replace(frame, layers=frame.layers[:layer] +
                                (frame.layers[layer].to(device),) + frame.layers[layer+1:])
                        if frame.layers[layer].high_indices.device != device else frame for frame in selected]
            sequences = None
            if ids_by_head is not None:
                loaded = {f.frame_id: f for f in selected}
                sequences = [[loaded[i] for i in row] for row in ids_by_head]
            mrope_deltas_by_head = None
            rope_deltas_by_head = None
            qa_bases_by_head = None
            sink_length = self.sink[layer][0].shape[1]
            num_heads = self.sink[layer][0].shape[0]
            if is_mrope:
                # Prefer one cross-head shared M-RoPE layout across `selected` so shared frames
                # (including recent) keep identical (t, h, w) coordinates across all KV heads
                # even during overflow compaction; fall back per-head only if the union exceeds max_pos.
                union_fits = (
                    max_position_embeddings is None
                    or sink_length + len({f.rope_start for f in selected}) + qa_reserved_tokens
                    <= max_position_embeddings
                )
                if sequences is None or union_fits:
                    deltas, qa_start = self._mrope_layout(
                        sink_length, selected, max_position_embeddings, qa_reserved_tokens)
                    mrope_deltas_by_head = [deltas] * num_heads
                    qa_bases_by_head = [qa_start] * num_heads
                else:
                    mrope_deltas_by_head, qa_bases_by_head = [], []
                    for seq in sequences:
                        deltas, qa_start = self._mrope_layout(
                            sink_length, seq, max_position_embeddings, qa_reserved_tokens)
                        mrope_deltas_by_head.append(deltas)
                        qa_bases_by_head.append(qa_start)
            elif position_bias is not None:
                # 1D RoPE:
                # - In-window: preserve exact encoding-time absolute positions (`delta=0`,
                #   cross-head shared `qa_start = max(sink_length, max_end)`).
                # - Overflow (shared): compact `selected` into non-overlapping frame slots.
                # - Overflow (per-head): compact each head's own `sequences[head]` into
                #   non-overlapping frame slots so cross-head union never causes false overflow
                #   and each head's `qa_start` stays on its own retrieved-frame scale.
                # - Extreme short window (full frame slots do not fit): leave `rope_deltas=None`
                #   so all backends use strictly-monotone surviving-token compaction (`REBASE_MODE=0`)
                #   with zero frame-interval overlap or time inversion.
                if sequences is None:
                    deltas, qa_start = self._rope1d_layout(
                        sink_length, selected, max_position_embeddings, qa_reserved_tokens)
                    if deltas is not None:
                        rope_deltas_by_head = [deltas] * num_heads
                        qa_bases_by_head = [qa_start] * num_heads
                else:
                    max_end = max((f.rope_start + max(1, f.token_count) for f in selected), default=sink_length)
                    in_window = (
                        max_position_embeddings is None
                        or max(sink_length, max_end) + qa_reserved_tokens <= max_position_embeddings
                    )
                    if in_window:
                        deltas = {f.frame_id: 0 for f in selected}
                        qa_start = max(sink_length, max_end)
                        rope_deltas_by_head = [deltas] * num_heads
                        qa_bases_by_head = [qa_start] * num_heads
                    else:
                        head_layouts = [
                            self._rope1d_layout(sink_length, seq, max_position_embeddings, qa_reserved_tokens)
                            for seq in sequences
                        ]
                        if all(deltas is not None for deltas, _ in head_layouts):
                            rope_deltas_by_head = [deltas for deltas, _ in head_layouts]
                            qa_bases_by_head = [qa_start for _, qa_start in head_layouts]
            if batched:
                if position_bias is None or packed:
                    raise ValueError('Batched dense retrieval requires RoPE and packed=False')
                from .ragged_cache import from_frames
                reserve = (max(query.shape[-2], qa_reserved_tokens)
                           if qa_reserved_tokens > 0 else max(1024, query.shape[-2]))
                return (from_frames(self.sink[layer], selected, layer, position_bias, query.dtype,
                                    reserve=reserve,
                                    frames_by_head=sequences,
                                    mrope_deltas=mrope_deltas_by_head,
                                    rope_deltas=rope_deltas_by_head,
                                    qa_rope_bases=qa_bases_by_head),
                        tuple(f.frame_id for f in selected))
            compact = any(f.layers[layer].high_offsets is not None for f in selected)
            if headwise or compact:
                from .attention import RotaryCache
                from .packed_attention import HeadwiseRotaryCache, from_frames
                heads = []
                frame_indices = [] if headwise else [[] for _ in selected]
                sink_k, sink_v = self.sink[layer]
                for head in range(sink_k.shape[0]):
                    sequence = selected if sequences is None else sequences[head]
                    if packed:
                        if position_bias is None:
                            raise ValueError('Packed retrieval requires explicit RoPE')
                        heads.append(from_frames(
                            self.sink[layer], sequence, layer, position_bias, query.dtype, head=head,
                            mrope_deltas=None if mrope_deltas_by_head is None else mrope_deltas_by_head[head],
                            rope_deltas=None if rope_deltas_by_head is None else rope_deltas_by_head[head],
                            qa_rope_base=None if qa_bases_by_head is None else qa_bases_by_head[head]))
                    else:
                        parts = [f.layers[layer].materialize_head(head) for f in sequence]
                        if not headwise:
                            for indices, part in zip(frame_indices, parts):
                                indices.append(part[2])
                        if is_mrope:
                            deltas_h = mrope_deltas_by_head[head]
                            frame_ks = [
                                rotate_temporal_delta(p[0], deltas_h[f.frame_id], position_bias)
                                if deltas_h[f.frame_id] else p[0]
                                for f, p in zip(sequence, parts)
                            ]
                            keys = torch.cat([sink_k[head:head+1]] + frame_ks, 1)[None]
                            values = torch.cat([sink_v[head:head+1]] + [p[1] for p in parts], 1)[None]
                            positions = torch.cat([torch.arange(sink_k.shape[1], device=device)] +
                                                  [torch.full((p[2].numel(),), f.rope_start + deltas_h[f.frame_id],
                                                              dtype=torch.long, device=device)
                                                   for f, p in zip(sequence, parts)])
                            heads.append(RotaryCache(keys, values, positions, qa_rope_base=qa_bases_by_head[head]))
                        elif rope_deltas_by_head is not None:
                            deltas_h = rope_deltas_by_head[head]
                            frame_ks = [
                                rotate_at(p[0], torch.tensor(deltas_h[f.frame_id], dtype=torch.long, device=device),
                                          position_bias)
                                if deltas_h[f.frame_id] else p[0]
                                for f, p in zip(sequence, parts)
                            ]
                            keys = torch.cat([sink_k[head:head+1]] + frame_ks, 1)[None]
                            values = torch.cat([sink_v[head:head+1]] + [p[1] for p in parts], 1)[None]
                            positions = torch.cat([torch.arange(sink_k.shape[1], device=device)] +
                                                  [p[2].long() + f.rope_start + deltas_h[f.frame_id]
                                                   for f, p in zip(sequence, parts)])
                            heads.append(RotaryCache(keys, values, positions, qa_rope_base=qa_bases_by_head[head]))
                        else:
                            keys = torch.cat([sink_k[head:head+1]] + [p[0] for p in parts], 1)[None]
                            values = torch.cat([sink_v[head:head+1]] + [p[1] for p in parts], 1)[None]
                            positions = torch.cat([torch.arange(sink_k.shape[1], device=device)] +
                                                  [p[2].long()+f.rope_start for f, p in zip(sequence, parts)])
                            heads.append(RotaryCache(keys, values, positions))
                ids = tuple(f.frame_id for f in selected)
                if headwise or packed:
                    return HeadwiseRotaryCache(tuple(heads)), ids
                if len({h.key.shape[-2] for h in heads}) != 1:
                    raise ValueError('Unequal head lengths require headwise=True')
                positions = torch.stack([h.positions for h in heads])
                if torch.equal(positions, positions[:1].expand_as(positions)):
                    positions = positions[0]
                metadata = positions if with_rope_positions else tuple(
                    (f.frame_id, tuple(indices)) for f, indices in zip(selected, frame_indices))
                return torch.cat([h.key for h in heads], 1), torch.cat([h.value for h in heads], 1), ids, metadata
            if packed:
                if position_bias is None:
                    raise ValueError('Packed retrieval requires explicit RoPE')
                from .packed_attention import from_frames
                return (from_frames(self.sink[layer], selected, layer, position_bias, query.dtype,
                                    mrope_deltas=None if mrope_deltas_by_head is None else mrope_deltas_by_head[0],
                                    rope_deltas=None if rope_deltas_by_head is None else rope_deltas_by_head[0],
                                    qa_rope_base=None if qa_bases_by_head is None else qa_bases_by_head[0]),
                        tuple(f.frame_id for f in selected))
            keys, values = [self.sink[layer][0].to(device)], [self.sink[layer][1].to(device)]
            positions = []
            rope_positions = [torch.arange(keys[0].shape[1], device=device)] if with_rope_positions else None
            deltas = (None if mrope_deltas_by_head is None else mrope_deltas_by_head[0]) if is_mrope else (
                None if rope_deltas_by_head is None else rope_deltas_by_head[0])
            for frame in selected:
                key, value, ids = frame.layers[layer].materialize(device)
                if is_mrope and deltas[frame.frame_id]:
                    key = rotate_temporal_delta(key, deltas[frame.frame_id], position_bias)
                elif not is_mrope and deltas is not None and deltas[frame.frame_id]:
                    key = rotate_at(key, torch.tensor(deltas[frame.frame_id], dtype=torch.long, device=device),
                                    position_bias)
                keys.append(key)
                values.append(value)
                positions.append((frame.frame_id, ids))
                if with_rope_positions:
                    if is_mrope:
                        rope_positions.append(torch.full((ids.numel(),), frame.rope_start + deltas[frame.frame_id],
                                                         dtype=torch.long, device=device))
                    else:
                        shift = 0 if deltas is None else deltas[frame.frame_id]
                        rope_positions.append(ids.long() + frame.rope_start + shift)
            return (torch.cat(keys, 1)[None], torch.cat(values, 1)[None],
                    tuple(f.frame_id for f in selected),
                    torch.cat(rope_positions) if with_rope_positions else positions)


class StreamingKVCache:
    def __init__(self, sink, budget_tokens, frame_tokens, recent_frames=2, group_size=128, profiler=None,
                 dtype=torch.float16, compression_granularity='layer', scoring_scope='segment',
                 offload_enabled=False, position_bias=None, ema_alpha=0.2, qa_decay=_QA_DECAY,
                 distortion_exponent=_DISTORTION_EXPONENT, novelty_clamp=_NOVELTY_CLAMP,
                 novelty_power=_NOVELTY_POWER, rate_policy='legacy', o_proj_norms=None):
        self.profiler = profiler
        if rate_policy not in _ALL_RATE_POLICIES:
            raise ValueError('Invalid rate_policy')
        self.rate_policy = rate_policy
        if isinstance(ema_alpha, bool) or not isinstance(ema_alpha, (int, float)) or not (0 < ema_alpha <= 1):
            raise ValueError('Invalid ema_alpha')
        self.ema_alpha = float(ema_alpha)
        if isinstance(qa_decay, bool) or not isinstance(qa_decay, (int, float)) or not (0 < qa_decay <= 1):
            raise ValueError('Invalid qa_decay')
        self.qa_decay = float(qa_decay)
        if (isinstance(distortion_exponent, bool) or not isinstance(distortion_exponent, (int, float))
                or not math.isfinite(distortion_exponent) or distortion_exponent <= 0):
            raise ValueError('Invalid distortion_exponent')
        self.distortion_exponent = float(distortion_exponent)
        if (isinstance(novelty_clamp, bool) or not isinstance(novelty_clamp, (int, float))
                or not math.isfinite(novelty_clamp) or novelty_clamp < 1):
            raise ValueError('Invalid novelty_clamp')
        self.novelty_clamp = float(novelty_clamp)
        if (isinstance(novelty_power, bool) or not isinstance(novelty_power, (int, float))
                or not math.isfinite(novelty_power) or novelty_power < 0):
            raise ValueError('Invalid novelty_power')
        self.novelty_power = float(novelty_power)
        # For 1D RoPE models, average pre-RoPE keys for frame representatives so
        # intra-frame high-frequency phase cancellation and post-pruning spatial
        # RoPE skew are eliminated. 3D M-RoPE shares constant t within a frame and
        # preserves spatial (h, w) offsets in post-RoPE representatives.
        self._prerope_bias = (
            position_bias if (position_bias is not None and mrope_section_of(position_bias) is None) else None
        )
        if type(offload_enabled) is not bool:
            raise ValueError('offload_enabled must be a boolean')
        self.offload_enabled = offload_enabled
        if compression_granularity not in ('layer', 'head'):
            raise ValueError('Invalid compression_granularity')
        self.compression_granularity = compression_granularity
        if scoring_scope not in ('segment', 'frame'):
            raise ValueError('Invalid scoring_scope')
        self.scoring_scope = scoring_scope
        if self.rate_policy == 'info_bottleneck' and (
                self.compression_granularity != 'head' or self.offload_enabled):
            raise ValueError('rate_policy=info_bottleneck requires compression_granularity=head and offload_enabled=False')
        if budget_tokens <= 0 or recent_frames < 1 or (frame_tokens is not None and frame_tokens < 1):
            raise ValueError('Budget, recent_frames and frame_tokens must be positive')
        if group_size < 1 or group_size % 8:
            raise ValueError('group_size must be a positive multiple of eight')
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError('Cache dtype must be float16, bfloat16 or float32')
        self.dtype = dtype
        self.sink = tuple((resident_copy(k, dtype), resident_copy(v, dtype)) for k, v in sink)
        if not self.sink:
            raise ValueError('At least one layer is required')
        sink_id = id(self.sink)
        _SINK_OWNERS[sink_id] = weakref.ref(self, lambda _: _SINK_OWNERS.pop(sink_id, None))
        self._internal_budget_update = False
        self._working_defer = False
        self._working_dirty_frames: set[int] = set()
        self._working_pinned: list = []
        self._head_gen: dict[tuple[int, int], list[int]] = {}
        self._next_head_gen = 1
        self._empty_layer_cache: dict[tuple, LayerFrame] = {}
        self._arange_cache: dict[int, torch.Tensor] = {}
        self._empty_i32_cache: dict[torch.device, torch.Tensor] = {}
        self.device = self.sink[0][0].device
        if any(k.device != self.device or v.device != self.device for k, v in self.sink):
            raise ValueError('All cache layers must use one device')
        self._o_proj_norms = self._normalize_o_proj_norms(o_proj_norms)
        self.budget = budget_tokens * fp16_kv_bytes_per_token(self.sink)
        self.frame_tokens, self.recent_frames, self.group_size = frame_tokens, recent_frames, group_size
        self._frames = TrackedDict(changed=self._frame_changed)
        self.offloaded_frames = TrackedDict(changed=self._offloaded_changed)
        # Pre-RoPE scoring keys are transient work memory, never snapshot KV.
        self._score_keys = TrackedDict(changed=self._diagnostics_changed)
        self._score_queries = TrackedDict(changed=self._diagnostics_changed)
        self.next_id = self.segment_id = self.version = 0
        self.last_timestamp = float('-inf')
        self.last_activation_id = -1
        self.last_snapshot_id = -1
        self.snapshots = {}
        self.counts = dict(compressions=0, dropped_low_frames=0, evicted_frames=0,
                           evicted_head_frames=0, offloaded_frames=0, scoring_failures=0)
        self.last_event = {}
        # Conservative protected-region reserve, including split-frame tensor metadata.
        if frame_tokens is not None:
            layers = tuple(LayerFrame.full(torch.zeros(k.shape[0], frame_tokens, k.shape[-1], dtype=dtype),
                                          torch.zeros(k.shape[0], frame_tokens, k.shape[-1], dtype=dtype), dtype,
                                          representative_is_prerope=self._prerope_bias is not None)
                           for k, _ in self.sink)
            if self.compression_granularity == 'head':
                layers = tuple(x.classify_scores(torch.zeros(x.heads, frame_tokens)) for x in layers)
            reserve = tuple(Frame(i, float(i), 0, tuple(replace(x,
                low_k=torch.empty((*x.high_k.shape[:-2], 0, x.high_k.shape[-1]), dtype=dtype),
                low_v=torch.empty((*x.high_v.shape[:-2], 0, x.high_v.shape[-1]), dtype=dtype))
                for x in layers), True) for i in range(recent_frames))
            # Each recent frame owns separate storage; the prototype above shares it.
            protected = footprint((self.sink, reserve)) + (recent_frames-1)*footprint(layers) + 4096
        else:
            protected = footprint(self.sink) + 4096
        if self.budget < protected:
            raise ValueError(f'Budget {self.budget} bytes cannot hold sink/recent metadata; need at least {protected}')
        self._reset_accounting()

    @property
    def frames(self):
        return self._frames

    @frames.setter
    def frames(self, value):
        if value is self._frames:
            return
        self._frames = TrackedDict(value, changed=self._frame_changed)
        for frame_id in tuple(self._score_keys):
            if frame_id not in self._frames or self._frames[frame_id].closed:
                self._score_keys.pop(frame_id)
        for frame_id in tuple(self._score_queries):
            if frame_id not in self._frames or self._frames[frame_id].closed:
                self._score_queries.pop(frame_id)
        # Bulk replacement is a cold compatibility/debug path. Normal updates
        # use the tracked table and never rebuild the object graph.
        self._reset_accounting()

    @property
    def counts(self):
        return self._counts

    @counts.setter
    def counts(self, value):
        if value is not getattr(self, '_counts', None):
            self._counts = TrackedDict(value, changed=self._diagnostics_changed)

    @property
    def snapshots(self):
        return self._snapshots

    @snapshots.setter
    def snapshots(self, value):
        if value is not getattr(self, '_snapshots', None):
            self._snapshots = TrackedDict(value, changed=self._snapshot_changed)

    @property
    def last_event(self):
        return self._last_event

    @last_event.setter
    def last_event(self, value):
        if value is not getattr(self, '_last_event', None):
            self._last_event = TrackedDict(value, changed=self._diagnostics_changed)

    def _diagnostics_changed(self, mapping, key, previous, value):
        self._extra_working_ledger.mapping_changed(mapping, key)

    def _offloaded_changed(self, mapping, key, previous, value):
        self._offload_ledger.mapping_changed(mapping, key)
        if self.offload_enabled:
            self._cache_ledger.mapping_changed(mapping, key)

    def _normalize_o_proj_norms(self, o_proj_norms):
        if o_proj_norms is None:
            return None
        num_layers = len(self.sink)
        kv_heads = tuple(k.shape[0] for k, _ in self.sink)
        max_heads = max(kv_heads, default=1)
        out = torch.ones((num_layers, max_heads), dtype=torch.float32, device=self.device)
        if isinstance(o_proj_norms, torch.Tensor):
            if o_proj_norms.ndim != 2 or o_proj_norms.shape[0] != num_layers or o_proj_norms.shape[1] < max_heads:
                raise ValueError('o_proj_norms tensor must have shape [num_layers, >= max_kv_heads]')
            src = o_proj_norms.detach().to(device=self.device, dtype=torch.float32)
            for l_idx, h_cnt in enumerate(kv_heads):
                row = src[l_idx, :h_cnt]
                out[l_idx, :h_cnt] = torch.where(torch.isfinite(row) & (row >= 0.0), row, torch.ones_like(row))
            return out
        if len(o_proj_norms) != num_layers:
            raise ValueError('o_proj_norms length must match num_layers')
        for l_idx, (row, h_cnt) in enumerate(zip(o_proj_norms, kv_heads)):
            row_t = torch.as_tensor(row, dtype=torch.float32, device=self.device).reshape(-1)
            if row_t.numel() != h_cnt:
                raise ValueError(f'o_proj_norms[{l_idx}] must have {h_cnt} entries')
            out[l_idx, :h_cnt] = torch.where(torch.isfinite(row_t) & (row_t >= 0.0), row_t, torch.ones_like(row_t))
        return out

    def _reset_accounting(self):
        self._recent_key = None
        recent = set(self.recent_ids)
        self._accounted_recent = recent
        self._accounted_recent_ids = self.recent_ids
        self._managed = dict(self.frames)
        self._open_ids = dict.fromkeys(i for i, f in self.frames.items() if not f.closed)
        self._bits = {str(b): 0 for b in (16, 8, 4, 2, 0)}
        self._head_bits = {str(b): 0 for b in (16, 8, 4, 2, 0)}
        self._frame_counts = {}
        self._working_defer = False
        self._working_dirty_frames = set()
        self._working_pinned = []
        self._head_gen = {}
        self._next_head_gen = 1
        old_rate_stats = getattr(self, '_rate_stats', None) or {}
        old_head_table = getattr(self, '_head_table', None)
        self._rate_stats: dict[int, _FrameRateStats] = {}
        for fid in self.frames:
            prev_st = old_rate_stats.get(fid)
            if prev_st is not None and (prev_st.qa_prob > 0.0 or prev_st.hit_score > 0.0):
                self._rate_stats[fid] = _FrameRateStats(
                    qa_prob=prev_st.qa_prob,
                    hit_score=prev_st.hit_score,
                )
        self._novelty_ema: float | None = None
        self._novelty_pending: set[int] = set(self.frames)
        self._frames_with_low: set[int] = {
            fid for fid, frame in self.frames.items()
            if any(layer.low_indices.numel() for layer in frame.layers)
        }
        max_sink_dim = max((k.shape[-1] for k, _ in self.sink), default=128)
        ref_tokens = (
            self.frame_tokens if self.frame_tokens is not None
            else max((f.token_count for f in self.frames.values() if f.token_count > 0), default=196)
        )
        self._ib_ref_calibrated = self.frame_tokens is not None or any(
            f.token_count > 0 for f in self.frames.values()
        )
        ib_ref_bytes = float(max(2 * max(ref_tokens, 1) * max(max_sink_dim, 1), 256))
        self._head_table = (
            _HeadRateTable(
                len(self.sink),
                tuple(k.shape[0] for k, _ in self.sink),
                self.device,
                self.group_size,
                ema_alpha=self.ema_alpha,
                distortion_exponent=self.distortion_exponent,
                novelty_clamp=self.novelty_clamp,
                novelty_power=self.novelty_power,
                rate_policy=self.rate_policy,
                ib_ref_bytes=ib_ref_bytes,
                o_proj_norms=self._o_proj_norms,
            )
            if self.compression_granularity == 'head' and not self.offload_enabled
            else None
        )
        if self._head_table is not None:
            for fid in self.frames:
                self._head_table.mark_new(fid)
                if old_head_table is not None and old_head_table.cap > 0:
                    old_row = old_head_table.fid_to_row.get(fid)
                    if old_row is not None:
                        new_row = self._head_table.ensure_row(fid)
                        self._head_table.qa_prob[new_row].copy_(old_head_table.qa_prob[old_row])
                        self._head_table.hits[new_row].copy_(old_head_table.hits[old_row])
        self._pending_qa_probs: dict[int, dict[int, tuple[tuple[int, ...], torch.Tensor]]] = {}
        self._pending_selective: dict[int, dict[int, tuple[bool, ...]]] = {}
        for frame in self.frames.values():
            for layer in frame.layers:
                self._bits[str(layer.bits)] += 1
                for hb in layer.head_bit_widths():
                    self._head_bits[str(hb)] += 1
        self._persistent_ledger = MemoryLedger()
        self._persistent_root = self._persistent_value()
        self._offload_ledger = MemoryLedger()
        self._offload_ledger.add(self.offloaded_frames)
        self._cache_root = (self._persistent_root, self.offloaded_frames) if self.offload_enabled else self._persistent_root
        self._cache_ledger = MemoryLedger() if self.offload_enabled else self._persistent_ledger
        if self.offload_enabled:
            self._cache_ledger.add(self._cache_root)
        self._extra_working_ledger = MemoryLedger(fallback=self._cache_ledger)
        self._working_root = (self._cache_root, self.frames, self.snapshots, self.counts, self.last_event,
                              self._score_keys, self._score_queries)
        self._extra_working_objs = (self.counts, self.last_event, self._score_keys, self._score_queries)
        self._snapshots_synced: dict = {}
        self._persistent_ledger.add(self._persistent_root)
        for obj in self._extra_working_objs:
            self._extra_working_ledger.add(obj)

    def _frame_changed(self, mapping, key, previous, value):
        if value is None or value.closed:
            self._score_keys.pop(key, None)
            self._score_queries.pop(key, None)
        # Appends and eviction of non-recent frames only need the previous top-k
        # IDs. Avoid sorting every retained ID on every insertion/deletion.
        if (self._recent_key is not None and self._recent_key[0] == id(mapping)
                and self._recent_key[2] == self.recent_frames):
            if previous is None:
                self._recent_ids = tuple(sorted((*self._recent_ids, key))[-self.recent_frames:])
                self._recent_key = (id(mapping), mapping.key_version, self.recent_frames)
            elif value is None and key not in self._recent_ids:
                self._recent_key = (id(mapping), mapping.key_version, self.recent_frames)
        if previous is None or value is None or previous.layers is not value.layers:
            if previous is not None and value is not None:
                has_low = key in self._frames_with_low
                recheck_low = False
                for l_idx, (old_l, new_l) in enumerate(zip(previous.layers, value.layers)):
                    if old_l is not new_l:
                        if old_l.bits != new_l.bits:
                            self._bits[str(old_l.bits)] -= 1
                            self._bits[str(new_l.bits)] += 1
                        old_hb = old_l.head_bit_widths()
                        new_hb = new_l.head_bit_widths()
                        if old_hb != new_hb:
                            for b in old_hb:
                                self._head_bits[str(b)] -= 1
                            for b in new_hb:
                                self._head_bits[str(b)] += 1
                        if new_l.low_indices.numel():
                            has_low = True
                        elif old_l.low_indices.numel():
                            recheck_low = True
                        if not self._internal_budget_update:
                            self._head_gen.pop((key, l_idx), None)
                if recheck_low:
                    has_low = any(layer.low_indices.numel() for layer in value.layers)
                if has_low:
                    self._frames_with_low.add(key)
                else:
                    self._frames_with_low.discard(key)
            else:
                if previous is not None:
                    for l_idx, layer in enumerate(previous.layers):
                        self._bits[str(layer.bits)] -= 1
                        for b in layer.head_bit_widths():
                            self._head_bits[str(b)] -= 1
                        self._head_gen.pop((key, l_idx), None)
                if value is not None:
                    has_low = False
                    for layer in value.layers:
                        self._bits[str(layer.bits)] += 1
                        for b in layer.head_bit_widths():
                            self._head_bits[str(b)] += 1
                        if not has_low and layer.low_indices.numel():
                            has_low = True
                    if has_low:
                        self._frames_with_low.add(key)
                    else:
                        self._frames_with_low.discard(key)
            if value is not None:
                self._frame_counts.pop(key, None)
                st = self._rate_stats.get(key)
                if previous is None:
                    if st is None or not st.novelty_ready:
                        self._novelty_pending.add(key)
                if st is not None:
                    st.max_bits = -1
                    st.lower_summary = None
                    st.head_evict_summary = None
                    st.frame_evict_summary = None
                    if previous is not None and not self._internal_budget_update:
                        st.r8_ready = False
                        st.r8_exact = False
                if self._head_table is not None:
                    if previous is None:
                        self._head_table.mark_new(key)
                    elif not self._internal_budget_update:
                        self._head_table.r8_pending.add(key)
                        self._head_table.meta_dirty.add(key)
            else:
                self._frame_counts.pop(key, None)
                self._rate_stats.pop(key, None)
                self._frames_with_low.discard(key)
                self._novelty_pending.discard(key)
                if self._head_table is not None:
                    self._head_table.remove(key)
        elif previous.hits != value.hits or previous.head_hits is not value.head_hits:
            st = self._rate_stats.get(key)
            if st is not None:
                st.head_evict_summary = None
                st.frame_evict_summary = None
        if value is None or value.closed:
            self._open_ids.pop(key, None)
        else:
            self._open_ids[key] = None
        self._update_managed(key)

    def _flush_working_ledger(self):
        self._working_defer = False
        if self._working_dirty_frames:
            self._working_dirty_frames.clear()
        if self._working_pinned:
            self._working_pinned.clear()

    @staticmethod
    def _token_counts(frame):
        counts = []
        for layer in frame.layers:
            row = [layer.low_indices.numel(), 0, 0, 0]
            if isinstance(layer.high_k, CompactPackedKV):
                offs = layer.high_offsets
                for h, hb in enumerate(layer.high_k.effective_head_bits()):
                    n = offs[h + 1] - offs[h]
                    if n and hb:
                        row[{16: 0, 8: 1, 4: 2, 2: 3}[hb]] += n
            elif layer.high_indices.numel() and layer.bits:
                row[{16: 0, 8: 1, 4: 2, 2: 3}[layer.bits]] += layer.high_indices.numel()
            if layer.high_offsets is not None:
                row = [n / layer.heads for n in row]
            counts.append(tuple(row))
        return tuple(counts)

    def _update_managed(self, changed=None):
        recent_ids = self.recent_ids
        if changed is None and recent_ids == self._accounted_recent_ids:
            return
        recent = set(recent_ids)
        affected = recent ^ self._accounted_recent
        if changed is not None:
            affected.add(changed)
        for key in affected:
            frame = self.frames.get(key)
            if frame is not None:
                self._managed[key] = frame
            else:
                self._managed.pop(key, None)
            self._persistent_ledger.mapping_changed(self._managed, key)
            if self.offload_enabled:
                self._cache_ledger.mapping_changed(self._managed, key)
        self._accounted_recent = recent
        self._accounted_recent_ids = recent_ids

    def _snapshot_changed(self, mapping, key, previous, value):
        if value is None:
            self._pending_qa_probs.pop(key, None)
            old_snap = self._snapshots_synced.pop(key, None)
            if old_snap is not None:
                self._extra_working_ledger.remove(id(old_snap))
                self._extra_working_ledger.remove(id(key))

    def _persistent_value(self):
        return (self.sink, self._managed, self.budget, self.frame_tokens, self.recent_frames,
                self.group_size, self.next_id, self.segment_id, self.version, self.last_activation_id)

    def _refresh_accounting(self):
        # recent_frames and scalar configuration can also be adjusted by callers.
        self._update_managed()
        persistent = self._persistent_value()
        if all(a is b for a, b in zip(persistent, self._persistent_root)):
            persistent = self._persistent_root
        else:
            self._persistent_ledger.add(persistent)
            self._persistent_ledger.remove(id(self._persistent_root))
        base = (persistent, self.offloaded_frames) if self.offload_enabled else persistent
        if self.offload_enabled:
            if persistent is self._persistent_root:
                base = self._cache_root
            else:
                self._cache_ledger.add(base)
                self._cache_ledger.remove(id(self._cache_root))
        extra_objs = (self.counts, self.last_event, self._score_keys, self._score_queries)
        if any(a is not b for a, b in zip(extra_objs, self._extra_working_objs)):
            for old_obj, new_obj in zip(self._extra_working_objs, extra_objs):
                if old_obj is not new_obj:
                    self._extra_working_ledger.add(new_obj)
                    self._extra_working_ledger.remove(id(old_obj))
            self._extra_working_objs = extra_objs
        # Lazily sync live snapshots only when accounting stats are requested.
        if self.snapshots or self._snapshots_synced:
            for qid in tuple(self._snapshots_synced):
                if qid not in self.snapshots or self.snapshots[qid] is not self._snapshots_synced[qid]:
                    old_snap = self._snapshots_synced.pop(qid)
                    self._extra_working_ledger.remove(id(old_snap))
                    self._extra_working_ledger.remove(id(qid))
            for qid, snap in self.snapshots.items():
                if qid not in self._snapshots_synced:
                    self._extra_working_ledger.add(qid)
                    self._extra_working_ledger.add(snap)
                    self._snapshots_synced[qid] = snap
        working = (base, self.frames, self.snapshots, *extra_objs)
        if all(a is b for a, b in zip(working, self._working_root)):
            working = self._working_root
        self._persistent_root, self._working_root = persistent, working
        self._cache_root = base
        self._persistent_ledger.refresh_metadata_sizes()
        self._extra_working_ledger.refresh_metadata_sizes()
        self._offload_ledger.refresh_metadata_sizes()
        if self.offload_enabled:
            self._cache_ledger.refresh_metadata_sizes()

    def _working_delta_bytes(self):
        """Exact `footprint(_working_root) - footprint(_cache_root)` without duplicating cache frames."""
        return (
            sys.getsizeof(self._working_root)
            + sys.getsizeof(self.frames)
            + sys.getsizeof(self.snapshots)
            + self._extra_working_ledger.delta_bytes(self._cache_ledger)
        )

    @property
    def recent_ids(self):
        key = (id(self.frames), self.frames.key_version, self.recent_frames)
        if getattr(self, '_recent_key', None) != key:
            self._recent_key = key
            self._recent_ids = tuple(sorted(self.frames)[-self.recent_frames:])
        return self._recent_ids

    def _empty_layer(self, entry):
        """Per-cache canonical singleton for completely-evicted 0-bit LayerFrames.

        Deduplicated by MemoryLedger so empty layers across surviving frames consume
        zero marginal metadata or GPU representative storage.
        """
        key = (
            entry.heads,
            entry.representative.shape[-1],
            entry.dtype,
            entry.high_indices.device,
            entry.representative_is_prerope,
        )
        cached = self._empty_layer_cache.get(key)
        if cached is not None:
            return cached
        heads, dim, dtype, device, is_prerope = key
        empty_kv = torch.empty((0, dim), dtype=dtype, device=device)
        empty_ids = self._empty_i32_cache.get(device)
        if empty_ids is None:
            empty_ids = torch.empty(0, dtype=torch.int32, device=device)
            self._empty_i32_cache[device] = empty_ids
        zeros_offs = (0,) * (heads + 1)
        cached = LayerFrame(
            high_indices=empty_ids,
            high_k=empty_kv,
            high_v=empty_kv,
            low_indices=empty_ids,
            low_k=None,
            low_v=None,
            representative=torch.zeros((heads, dim), dtype=dtype, device=device),
            bits=0,
            dtype=dtype,
            high_offsets=zeros_offs,
            low_offsets=zeros_offs,
            representative_is_prerope=is_prerope,
        )
        self._empty_layer_cache[key] = cached
        return cached

    def _canonical_arange(self, token_count):
        t = self._arange_cache.get(token_count)
        if t is None:
            t = torch.arange(token_count, dtype=torch.int32, device=self.device)
            self._arange_cache[token_count] = t
        return t

    def _canonical_empty_i32(self):
        t = self._empty_i32_cache.get(self.device)
        if t is None:
            t = torch.empty(0, dtype=torch.int32, device=self.device)
            self._empty_i32_cache[self.device] = t
        return t

    def append_frame(self, timestamp, layers, *, score_keys=None, frame_queries=None,
                     prefix_surprises=None, rope_start=0, grid_hw=None, _take_ownership=False):
        """Append post-RoPE KV; supply pre-RoPE keys only when partitioning is needed."""
        if not math.isfinite(timestamp) or timestamp < self.last_timestamp:
            raise ValueError('Frame timestamps must be finite and nondecreasing')
        if len(layers) != len(self.sink):
            raise ValueError('Layer count mismatch')
        if any(k.device != self.device or v.device != self.device for k, v in layers):
            raise ValueError('Frame KV must already be on the cache device')
        if any(k.shape != v.shape or k.ndim != 3 for k, v in layers):
            raise ValueError('Expected matching [kv_heads, tokens, head_dim] tensors')
        token_count = layers[0][0].shape[1]
        expected_tokens = token_count if self.frame_tokens is None else self.frame_tokens
        if token_count < 1 or any(k.shape != (self.sink[i][0].shape[0], expected_tokens,
                                              self.sink[i][0].shape[-1]) for i, (k, _) in enumerate(layers)):
            raise ValueError('Frame KV shape mismatch')
        if not isinstance(rope_start, int) or rope_start < 0:
            raise ValueError('Frame RoPE start must be a nonnegative integer')
        if grid_hw is not None:
            grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
            if grid_hw[0] * grid_hw[1] != token_count:
                raise ValueError('grid_hw product must equal frame token count')
        if score_keys is not None:
            if len(score_keys) != len(layers) or any(
                    key.device != self.device or key.shape != k.shape
                    for key, (k, _) in zip(score_keys, layers)):
                raise ValueError('Pre-RoPE scoring keys must match frame KV shapes and device')
            if _take_ownership:
                score_keys = tuple(
                    key.detach() if (key.dtype == self.dtype and key.is_contiguous()) else resident_copy(key, self.dtype)
                    for key in score_keys
                )
            else:
                score_keys = tuple(resident_copy(key, self.dtype) for key in score_keys)
        if frame_queries is not None:
            def _valid_fq(q, k):
                if q is None or q.device != self.device or q.shape[-1] != k.shape[-1]:
                    return False
                if q.ndim == 2:
                    return q.shape[0] >= 1 and q.shape[0] % k.shape[0] == 0
                if q.ndim == 3 and q.shape[0] == 2:
                    return q.shape[1] >= 1 and q.shape[1] % k.shape[0] == 0
                return False
            if len(frame_queries) != len(layers) or any(not _valid_fq(q, k) for q, (k, _) in zip(frame_queries, layers)):
                raise ValueError('Frame Query stats/means must match layer heads, dimensions and device')
            if _take_ownership:
                frame_queries = tuple(
                    q.detach() if (q.dtype == torch.float32 and q.is_contiguous()) else q.detach().float().clone()
                    for q in frame_queries
                )
            else:
                frame_queries = tuple(q.detach().float().clone() for q in frame_queries)
        hi = self._canonical_arange(token_count)
        li = self._canonical_empty_i32()
        uniform_shapes = len(layers) > 1 and all(k.shape == layers[0][0].shape for k, _ in layers)
        reps_fp32 = None
        if self._prerope_bias is not None:
            if score_keys is not None:
                if uniform_shapes:
                    reps_fp32 = torch.stack(score_keys).float().mean(2)
                    reps_cast = reps_fp32.to(self.dtype)
                    records = tuple(
                        LayerFrame.full(k, v, self.dtype, representative=reps_cast[i].contiguous(),
                                        representative_is_prerope=True, _take_ownership=_take_ownership,
                                        _high_indices=hi, _empty_indices=li)
                        for i, (k, v) in enumerate(layers)
                    )
                else:
                    records = tuple(
                        LayerFrame.full(k, v, self.dtype, representative=sk.float().mean(1).to(self.dtype),
                                        representative_is_prerope=True, _take_ownership=_take_ownership,
                                        _high_indices=hi, _empty_indices=li)
                        for (k, v), sk in zip(layers, score_keys)
                    )
            else:
                unrot_pos = -torch.arange(rope_start, rope_start + token_count, dtype=torch.long, device=self.device)
                records = tuple(
                    LayerFrame.full(
                        k, v, self.dtype,
                        representative=rotate_at(k.detach().float(), unrot_pos, self._prerope_bias).mean(1).to(self.dtype),
                        representative_is_prerope=True, _take_ownership=_take_ownership,
                        _high_indices=hi, _empty_indices=li,
                    )
                    for k, v in layers
                )
        else:
            if uniform_shapes:
                reps_fp32 = torch.stack([k for k, _ in layers]).float().mean(2)
                reps_cast = reps_fp32.to(self.dtype)
                records = tuple(
                    LayerFrame.full(k, v, self.dtype, representative=reps_cast[i].contiguous(),
                                    _take_ownership=_take_ownership, _high_indices=hi, _empty_indices=li)
                    for i, (k, v) in enumerate(layers)
                )
            else:
                records = tuple(
                    LayerFrame.full(k, v, self.dtype, _take_ownership=_take_ownership,
                                    _high_indices=hi, _empty_indices=li)
                    for k, v in layers
                )
        frame = Frame(self.next_id, float(timestamp), self.segment_id, records,
                      rope_start=rope_start, token_count=token_count, grid_hw=grid_hw)
        self.frames[frame.frame_id] = frame
        if self._head_table is not None:
            if not self._ib_ref_calibrated and token_count > 0:
                max_sink_dim = max((k.shape[-1] for k, _ in self.sink), default=128)
                self._head_table.ib_ref_bytes = float(max(2 * token_count * max(max_sink_dim, 1), 256))
                self._ib_ref_calibrated = True
            if reps_fp32 is not None and self._head_table._uniform_heads:
                self._head_table.record_novelty_from_reps(frame.frame_id, reps_fp32)
            else:
                self._head_table.record_novelty(frame)
            if self._head_table.rate_policy == 'info_bottleneck':
                self._head_table.record_ib_inputs(
                    frame.frame_id, prefix_surprise=prefix_surprises, frame_queries=frame_queries,
                )
        if score_keys is not None:
            self._score_keys[frame.frame_id] = score_keys
        if frame_queries is not None:
            self._score_queries[frame.frame_id] = frame_queries
        self.last_timestamp = timestamp
        self.next_id += 1
        self.version += 1
        return frame.frame_id

    def append_and_close_frame(self, timestamp, layers, *, score_keys, frame_queries,
                               scoring_strategy='frame_mean_query', prefix_surprises=None,
                               rope_start=0, grid_hw=None, _take_ownership=False, return_stats=False):
        """Single-pass append + frame-local headwise score/partition + budget check for batch_size=1.

        Avoids intermediate unclassified Frame and transient score_key/score_query ledger churn
        while remaining numerically identical to `append_frame` followed by `close_segment`.
        """
        if scoring_strategy not in _FRAME_QUERY_STRATEGIES:
            raise ValueError('append_and_close_frame requires frame_mean_query or frame_info_nucleus')
        is_info_nucleus = scoring_strategy == 'frame_info_nucleus'
        num_layers = len(self.sink)
        can_fused = (
            self.scoring_scope == 'frame'
            and self.compression_granularity == 'head'
            and not self._open_ids
            and score_keys is not None
            and frame_queries is not None
            and len(layers) == num_layers
            and len(score_keys) == num_layers
            and len(frame_queries) == num_layers
            and self.device.type == 'cuda'
            and torch.version.cuda is not None
            and _HAS_TRITON
            and 0 < num_layers <= 65535
        )
        if can_fused:
            k0, v0 = layers[0]
            sk0, q0 = score_keys[0], frame_queries[0]
            q0_ok = (q0.ndim == 2) or (q0.ndim == 3 and q0.shape[0] == 2)
            q0_heads = q0.shape[-2] if q0_ok else 0
            if (k0.ndim != 3 or v0.ndim != 3 or sk0.ndim != 3 or not q0_ok
                    or k0.shape != v0.shape or sk0.shape != k0.shape
                    or not (0 < k0.shape[1] <= 4096 and 0 < k0.shape[2] <= 256)
                    or q0_heads % k0.shape[0] or q0.shape[-1] != k0.shape[-1]
                    or k0.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                    or any(
                        k.shape != k0.shape or v.shape != k0.shape or sk.shape != k0.shape or q.shape != q0.shape
                        or k.device != self.device or v.device != self.device
                        or sk.device != self.device or q.device != self.device
                        or k.dtype != self.dtype or v.dtype != self.dtype or sk.dtype != sk0.dtype
                        or q.dtype != q0.dtype or not k.is_contiguous() or not v.is_contiguous()
                        or k.requires_grad or v.requires_grad or sk.requires_grad or q.requires_grad
                        for (k, v), sk, q in zip(layers, score_keys, frame_queries)
                    )):
                can_fused = False
        if not can_fused:
            self.append_frame(
                timestamp, layers, score_keys=score_keys, frame_queries=frame_queries,
                prefix_surprises=prefix_surprises,
                rope_start=rope_start, grid_hw=grid_hw, _take_ownership=_take_ownership,
            )
            return self.close_segment(None, scoring_strategy=scoring_strategy, return_stats=return_stats)

        if not math.isfinite(timestamp) or timestamp < self.last_timestamp:
            raise ValueError('Frame timestamps must be finite and nondecreasing')
        token_count = layers[0][0].shape[1]
        expected_tokens = token_count if self.frame_tokens is None else self.frame_tokens
        if token_count < 1 or any(k.shape != (self.sink[i][0].shape[0], expected_tokens,
                                              self.sink[i][0].shape[-1]) for i, (k, _) in enumerate(layers)):
            raise ValueError('Frame KV shape mismatch')
        if not isinstance(rope_start, int) or rope_start < 0:
            raise ValueError('Frame RoPE start must be a nonnegative integer')
        if grid_hw is not None:
            grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
            if grid_hw[0] * grid_hw[1] != token_count:
                raise ValueError('grid_hw product must equal frame token count')

        began = time.monotonic()
        is_prerope = self._prerope_bias is not None
        rep_src = score_keys if is_prerope else [k for k, _ in layers]
        reps_fp32 = torch.stack(rep_src).float().mean(2)
        reps_cast = reps_fp32.to(self.dtype)

        error = ''
        with measure(self.profiler, 'token_scoring'):
            try:
                raw_pairs = [(k.detach(), v.detach()) for k, v in layers]
                if is_info_nucleus:
                    from .scoring_kernels import score_and_partition_frame_info_local
                    parts = score_and_partition_frame_info_local(
                        list(frame_queries), list(score_keys), raw_pairs, num_frames=1,
                    )
                else:
                    from .scoring_kernels import score_and_partition_frame_local
                    mean_qs = [q[0] if q.ndim == 3 else q for q in frame_queries]
                    parts = score_and_partition_frame_local(
                        mean_qs, list(score_keys), raw_pairs, num_frames=1,
                    )
                records = tuple(
                    LayerFrame(
                        high_indices=p['high_indices'],
                        high_k=p['high_k'],
                        high_v=p['high_v'],
                        low_indices=p['low_indices'],
                        low_k=p['low_k'],
                        low_v=p['low_v'],
                        representative=reps_cast[l_idx].contiguous(),
                        bits=16,
                        dtype=self.dtype,
                        high_offsets=p['high_offsets'],
                        low_offsets=p['low_offsets'],
                        representative_is_prerope=is_prerope,
                    )
                    for l_idx, p in enumerate(parts)
                )
            except (ValueError, RuntimeError) as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                error = str(exc)[:256]
                hi = self._canonical_arange(token_count)
                li = self._canonical_empty_i32()
                records = tuple(
                    LayerFrame.full(
                        k, v, self.dtype, representative=reps_cast[l_idx].contiguous(),
                        representative_is_prerope=is_prerope, _take_ownership=_take_ownership,
                        _high_indices=hi, _empty_indices=li,
                    ).to_compact_full()
                    for l_idx, (k, v) in enumerate(layers)
                )
                self.counts['scoring_failures'] += 1

        fid = self.next_id
        frame = Frame(
            fid, float(timestamp), self.segment_id, records,
            closed=True, score_error=error,
            rope_start=rope_start, token_count=token_count, grid_hw=grid_hw,
        )
        self.frames[fid] = frame
        if self._head_table is not None:
            if not self._ib_ref_calibrated and token_count > 0:
                max_sink_dim = max((k.shape[-1] for k, _ in self.sink), default=128)
                self._head_table.ib_ref_bytes = float(max(2 * token_count * max(max_sink_dim, 1), 256))
                self._ib_ref_calibrated = True
            if self._head_table._uniform_heads:
                self._head_table.record_novelty_from_reps(fid, reps_fp32)
            else:
                self._head_table.record_novelty(frame)
            if self._head_table.rate_policy == 'info_bottleneck':
                self._head_table.record_ib_inputs(
                    fid, prefix_surprise=prefix_surprises, frame_queries=frame_queries,
                )
        del reps_fp32, reps_cast, records, frame
        self.last_timestamp = timestamp
        self.next_id += 1
        self.segment_id += 1
        self.version += 2
        self.last_event = dict(
            version=self.version, quantized=0, dropped_low=0, evicted=0,
            evicted_heads=0, offloaded=0,
            before_bytes=0, after_bytes=0, elapsed_seconds=0.0,
            trigger='frame_batch_commit',
            score_error=error,
        )
        self.last_event['before_bytes'] = self.persistent_bytes()
        self._enforce_budget()
        self.last_event['elapsed_seconds'] = time.monotonic() - began
        self.last_event['after_bytes'] = self.persistent_bytes()
        if self.last_event['after_bytes'] > self.budget:
            raise MemoryError('Protected cache exceeds budget')
        return self.memory_stats() if return_stats else None

    def _persistent(self):
        self._refresh_accounting()
        return self._persistent_root

    def persistent_bytes(self):
        self._refresh_accounting()
        return self._persistent_ledger.total

    def _classify_segment(self, pending, queries, scoring_strategy='summary'):
        # Keep temporary scoring tensors scoped here so they are released before
        # budget enforcement, including when a later layer fails validation.
        frame_keys = [self._score_keys.get(frame.frame_id) for frame in pending]
        if any(keys is None for keys in frame_keys):
            raise ValueError('Missing pre-RoPE scoring keys')
        if scoring_strategy == 'frame_info_nucleus':
            frame_queries = [self._score_queries.get(frame.frame_id) for frame in pending]
            if any(row is None for row in frame_queries):
                raise ValueError('Missing frame Query stats')
            num_layers = len(self.sink)
            if (self.scoring_scope == 'frame' and self.compression_granularity == 'head'
                    and _fused_frame_info_batch_supported(pending, frame_keys, frame_queries, num_layers)):
                from .scoring_kernels import score_and_partition_frame_info_local
                flat_entries = [frame.layers[layer] for layer in range(num_layers) for frame in pending]
                flat_keys = [row[layer] for layer in range(num_layers) for row in frame_keys]
                flat_queries = [row[layer] for layer in range(num_layers) for row in frame_queries]
                batch_len = len(pending)
                parts = score_and_partition_frame_info_local(
                    flat_queries, flat_keys, flat_entries, num_frames=batch_len,
                )
                return {
                    frame.frame_id: tuple(
                        replace(frame.layers[layer], **parts[layer * batch_len + f_idx])
                        for layer in range(num_layers)
                    )
                    for f_idx, frame in enumerate(pending)
                }
            classified = [[] for _ in pending]
            headwise = self.compression_granularity == 'head'
            frame_local = self.scoring_scope == 'frame'
            for layer in range(num_layers):
                q_layer = torch.stack([row[layer] for row in frame_queries])
                keys = [row[layer] for row in frame_keys]
                entries = [frame.layers[layer] for frame in pending]
                if any(key.shape != entry.high_k.shape for entry, key in zip(entries, keys)):
                    raise ValueError('Scoring key must match the unpartitioned frame')
                values = [entry.high_v for entry in entries]
                psi = frame_info_nucleus_scores(
                    q_layer, keys, values, headwise=headwise, frame_local=frame_local,
                )
                for row_out, entry, psi_row in zip(classified, entries, psi):
                    row_out.append(entry.classify_info_scores(psi_row))
            return {frame.frame_id: tuple(row) for frame, row in zip(pending, classified)}
        if scoring_strategy == 'frame_mean_query':
            frame_queries = [self._score_queries.get(frame.frame_id) for frame in pending]
            if any(row is None for row in frame_queries):
                raise ValueError('Missing frame Query means')
            num_layers = len(self.sink)
            if (self.scoring_scope == 'frame' and self.compression_granularity == 'head'
                    and _fused_frame_local_batch_supported(pending, frame_keys, frame_queries, num_layers)):
                from .scoring_kernels import score_and_partition_frame_local
                flat_entries = [frame.layers[layer] for layer in range(num_layers) for frame in pending]
                flat_keys = [row[layer] for layer in range(num_layers) for row in frame_keys]
                flat_queries = [
                    row[layer][0] if row[layer].ndim == 3 else row[layer]
                    for layer in range(num_layers) for row in frame_queries
                ]
                batch_len = len(pending)
                parts = score_and_partition_frame_local(
                    flat_queries, flat_keys, flat_entries, num_frames=batch_len,
                )
                return {
                    frame.frame_id: tuple(
                        replace(frame.layers[layer], **parts[layer * batch_len + f_idx])
                        for layer in range(num_layers)
                    )
                    for f_idx, frame in enumerate(pending)
                }
            queries = (
                torch.stack([row[layer][0] if row[layer].ndim == 3 else row[layer] for row in frame_queries])
                for layer in range(num_layers)
            )
        classified = [[] for _ in pending]
        for layer, query in enumerate(queries):
            keys = [row[layer] for row in frame_keys]
            if any(key.shape != frame.layers[layer].high_k.shape for frame, key in zip(pending, keys)):
                raise ValueError('Scoring key must match the unpartitioned frame')
            scorer = segment_frame_query_scores if scoring_strategy == 'frame_mean_query' else segment_summary_scores
            frame_local = scoring_strategy == 'frame_mean_query' and self.scoring_scope == 'frame'
            scorer = frame_local_query_scores if frame_local else scorer
            scores = scorer(query, keys, headwise=self.compression_granularity == 'head')
            entries = [frame.layers[layer] for frame in pending]
            if scoring_strategy == 'frame_mean_query' and self.compression_granularity == 'head':
                partitioned = LayerFrame.classify_batch(entries, scores)
            else:
                partitioned = [entry.classify_scores(row) for entry, row in zip(entries, scores)]
            for row, entry in zip(classified, partitioned):
                row.append(entry)
        return {frame.frame_id: tuple(row) for frame, row in zip(pending, classified)}

    def clear_frame_queries(self):
        """Release temporary frame means, including an interrupted segment."""
        self._score_queries.clear()

    def close_segment(self, queries, error='', *, scoring_strategy='summary', return_stats=True):
        if scoring_strategy not in _ALL_SCORING_STRATEGIES:
            raise ValueError('Invalid scoring_strategy')
        if self.scoring_scope == 'frame' and scoring_strategy not in _FRAME_QUERY_STRATEGIES:
            raise ValueError('scoring_scope=frame requires frame_mean_query or frame_info_nucleus scoring')
        began = time.monotonic()
        pending = [self.frames[i] for i in self._open_ids]
        if not pending:
            return self.memory_stats() if return_stats else None
        with measure(self.profiler, 'token_scoring'):
            classified = {}
            try:
                if scoring_strategy == 'summary' and (queries is None or len(queries) != len(self.sink)):
                    raise ValueError(error or 'summary_empty')
                classified = self._classify_segment(pending, queries, scoring_strategy)
            except (ValueError, RuntimeError) as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                error = (error or str(exc))[:256]
                if self.compression_granularity == 'head':
                    classified = {
                        f.frame_id: tuple(entry.to_compact_full() for entry in f.layers)
                        for f in pending
                    }
                else:
                    classified = {f.frame_id: f.layers for f in pending}
                self.counts['scoring_failures'] += 1
            for frame in pending:
                self.frames[frame.frame_id] = replace(frame, layers=classified[frame.frame_id],
                                                     closed=True, score_error=error)
            # Drop local references before budgeting; snapshots explicitly own older versions.
            del pending, classified
        self.segment_id += 1
        self.version += 1
        self.last_event = dict(version=self.version, quantized=0, dropped_low=0, evicted=0,
                               evicted_heads=0, offloaded=0,
                               before_bytes=0, after_bytes=0, elapsed_seconds=0.0,
                               trigger='frame_batch_commit' if self.scoring_scope == 'frame' else 'segment_commit',
                               score_error=error)
        self.last_event['before_bytes'] = self.persistent_bytes()
        self._enforce_budget()
        self.last_event['elapsed_seconds'] = time.monotonic()-began
        self.last_event['after_bytes'] = self.persistent_bytes()
        if self.last_event['after_bytes'] > self.budget:
            raise MemoryError('Protected cache exceeds budget')
        return self.memory_stats() if return_stats else None

    def close_uncompressed_segment(self, *, return_stats=True):
        """Comparison baseline: retain every frame in model dtype; no policy calls."""
        pending = [self.frames[i] for i in self._open_ids]
        for frame in pending:
            self.frames[frame.frame_id] = replace(frame, closed=True)
        if pending:
            self.segment_id += 1
            self.version += 1
        return self.memory_stats() if return_stats else None

    @staticmethod
    def _frame_eviction_score(frame):
        if frame.head_hits is None:
            return float(frame.hits)
        total_heads = sum(len(row) for row in frame.head_hits)
        if total_heads == 0:
            return float(frame.hits)
        return sum(count for row in frame.head_hits for count in row) / total_heads

    def _evict_head_frames(self, candidates):
        """Evict individual (layer, KV head) frame slots in LFU-then-FIFO order."""
        head_candidates = []
        for old in candidates:
            frame = self.frames[old.frame_id]
            for layer_idx, entry in enumerate(frame.layers):
                if entry.high_offsets is None:
                    continue
                counts = entry.head_token_counts()
                for head in range(entry.heads):
                    if counts[head] > 0:
                        h_hits = (frame.head_hits[layer_idx][head]
                                  if frame.head_hits is not None else frame.hits)
                        head_candidates.append((
                            h_hits, frame.frame_id, layer_idx, head, entry.head_storage_bytes(head),
                        ))
        head_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        cursor = 0
        while self.persistent_bytes() >= self.budget and cursor < len(head_candidates):
            deficit = self.persistent_bytes() - self.budget + 1
            planned_freed = 0
            target_frame = head_candidates[cursor][1]
            layer_drops = {}
            # Apply at most one frame per pass so full-frame deletion metadata is
            # reflected in persistent_bytes() before evicting subsequent frames.
            while (cursor < len(head_candidates) and planned_freed < deficit
                   and head_candidates[cursor][1] == target_frame):
                _, _, layer_idx, head, freed = head_candidates[cursor]
                cursor += 1
                layer_drops.setdefault(layer_idx, set()).add(head)
                planned_freed += max(1, freed)
            frame = self.frames.get(target_frame)
            if frame is None:
                continue
            new_layers = list(frame.layers)
            dropped_heads = 0
            for layer_idx, drop_set in layer_drops.items():
                updated = new_layers[layer_idx].drop_heads(drop_set)
                if updated is not new_layers[layer_idx]:
                    new_layers[layer_idx] = updated
                    dropped_heads += len(drop_set)
            if dropped_heads:
                self.counts['evicted_head_frames'] = self.counts.get('evicted_head_frames', 0) + dropped_heads
                self.last_event['evicted_heads'] = self.last_event.get('evicted_heads', 0) + dropped_heads
            if all(not any(entry.head_token_counts()) for entry in new_layers):
                del self.frames[target_frame]
                self.counts['evicted_frames'] += 1
                self.last_event['evicted'] = self.last_event.get('evicted', 0) + 1
            elif dropped_heads:
                self.frames[target_frame] = replace(frame, layers=tuple(new_layers))

    def _drop_low_frame_batched(self, frame):
        """Drop low partitions across all layers of one frame, batching 1D RoPE un-rotation."""
        bias = self._prerope_bias
        layers = frame.layers
        if bias is None or self.device.type != 'cuda':
            return tuple(x.drop_low(position_bias=bias, rope_start=frame.rope_start) for x in layers)
        batch_indices = []
        k_parts = []
        idx_parts = []
        lengths = []
        for l_idx, x in enumerate(layers):
            if (x.low_indices.numel() and isinstance(x.high_k, torch.Tensor)
                    and x.high_offsets is not None and x.high_k.shape[0] > 0
                    and x.representative_is_prerope):
                batch_indices.append(l_idx)
                k_parts.append(x.high_k)
                idx_parts.append(x.high_indices)
                lengths.append(x.high_k.shape[0])
        if len(batch_indices) <= 1:
            return tuple(x.drop_low(position_bias=bias, rope_start=frame.rope_start) for x in layers)
        all_k = torch.cat(k_parts, dim=0).float()
        all_pos = -(int(frame.rope_start) + torch.cat(idx_parts, dim=0).long())
        rotated = rotate_at(all_k, all_pos, bias)
        rep_overrides = {}
        first_x = layers[batch_indices[0]]
        if _HAS_TRITON and torch.version.cuda is not None and all(
                layers[i].dtype == first_x.dtype and layers[i].representative.shape[-1] == first_x.representative.shape[-1]
                for i in batch_indices):
            from .batch_kernels import segment_mean_rows
            starts, seg_lens, fallbacks = [], [], []
            cursor = 0
            for l_idx, total_n in zip(batch_indices, lengths):
                x = layers[l_idx]
                offs = x.high_offsets
                for h in range(x.heads):
                    a, b = offs[h], offs[h + 1]
                    starts.append(cursor + a)
                    seg_lens.append(b - a)
                fallbacks.append(x.representative)
                cursor += total_n
            fb_all = torch.cat(fallbacks, dim=0)
            means_all = segment_mean_rows(rotated, starts, seg_lens, fb_all, first_x.dtype)
            slot_cur = 0
            for l_idx in batch_indices:
                h_cnt = layers[l_idx].heads
                rep_overrides[l_idx] = means_all[slot_cur:slot_cur + h_cnt].clone()
                slot_cur += h_cnt
        else:
            cursor = 0
            for l_idx, total_n in zip(batch_indices, lengths):
                x = layers[l_idx]
                seg = rotated[cursor:cursor + total_n]
                cursor += total_n
                rows = [seg[a:b].mean(0) if b > a else x.representative[h].float()
                        for h, (a, b) in enumerate(zip(x.high_offsets, x.high_offsets[1:]))]
                rep_overrides[l_idx] = torch.stack(rows).to(x.dtype).contiguous()
        return tuple(
            x.drop_low(position_bias=bias, rope_start=frame.rope_start,
                       representative_override=rep_overrides.get(l_idx))
            for l_idx, x in enumerate(layers)
        )

    def _enforce_budget(self):
        if self.persistent_bytes() < self.budget:
            return
        self.counts['compressions'] += 1
        recent = set(self.recent_ids)
        self._working_defer = True
        try:
            # Discard all eligible low regions before spending precision on high regions.
            with measure(self.profiler, 'token_pruning'):
                if self._frames_with_low:
                    prunable = sorted(
                        (self.frames[fid] for fid in tuple(self._frames_with_low)
                         if fid not in recent and fid in self.frames and self.frames[fid].closed),
                        key=lambda f: (f.timestamp, f.frame_id),
                    )
                    if prunable:
                        self._internal_budget_update = True
                        try:
                            for frame in prunable:
                                self.frames[frame.frame_id] = replace(
                                    frame,
                                    layers=self._drop_low_frame_batched(frame),
                                )
                                for l_idx in range(len(frame.layers)):
                                    self._head_gen.pop((frame.frame_id, l_idx), None)
                                self.counts['dropped_low_frames'] += 1
                                self.last_event['dropped_low'] += 1
                        finally:
                            self._internal_budget_update = False
            if self._persistent_ledger.total < self.budget:
                return
            candidate_ids = sorted(
                fid for fid, f in self.frames.items()
                if f.closed and fid not in recent
            )
            if (self._head_table is not None
                    and self.compression_granularity == 'head'
                    and not self.offload_enabled
                    and any(e.high_offsets is not None for fid in candidate_ids for e in self.frames[fid].layers)):
                self._enforce_budget_headwise(candidate_ids)
                if self._persistent_ledger.total < self.budget:
                    return
                candidate_ids = sorted(
                    fid for fid in candidate_ids if fid in self.frames
                )
            self._enforce_budget_framewise(candidate_ids)
        finally:
            self._flush_working_ledger()

    def _ensure_head_gen(self, fid, l_idx, num_heads):
        key = (fid, l_idx)
        gens = self._head_gen.get(key)
        if gens is None or len(gens) != num_heads:
            base = self._next_head_gen
            self._next_head_gen = base + num_heads
            gens = list(range(base, base + num_heads))
            self._head_gen[key] = gens
        return gens

    def _bump_head_gen(self, fid, l_idx, num_heads, changed_heads):
        gens = self._ensure_head_gen(fid, l_idx, num_heads)
        for h in changed_heads:
            gens[h] = self._next_head_gen
            self._next_head_gen += 1

    def _enforce_budget_headwise(self, candidate_ids):
        table = self._head_table
        cand_set = set(candidate_ids)
        with measure(self.profiler, 'budget_planning'):
            table.sync_novelty(self.frames)
            table.sync_r8(self.frames, candidate_ids, self.group_size, candidate_set=cand_set)
            table.sync_meta(self.frames, candidate_ids, self.group_size, candidate_set=cand_set)
            event_state = table.begin_event(candidate_ids, self.next_id, self.recent_frames)
        if event_state is None:
            return
        ran_quantization = False
        while self._persistent_ledger.total >= self.budget:
            deficit = self._persistent_ledger.total - self.budget + 1
            with measure(self.profiler, 'budget_planning'):
                has_lower, has_evict, planned = table.plan_batch(event_state, deficit)
            if not planned:
                break
            if has_lower and has_evict:
                ran_quantization = True
                with measure(self.profiler, 'head_budget_update'):
                    deleted_fids = self._apply_head_updates_batch(planned)
            elif has_lower:
                ran_quantization = True
                with measure(self.profiler, 'quantization'):
                    deleted_fids = self._apply_head_lowering_batch(planned)
            else:
                if not ran_quantization:
                    ran_quantization = True
                    with measure(self.profiler, 'quantization'):
                        pass
                with measure(self.profiler, 'frame_eviction'):
                    deleted_fids = self._apply_head_eviction_batch(planned)
            with measure(self.profiler, 'budget_planning'):
                table.mark_event_deleted(event_state, deleted_fids)

    def _apply_head_updates_batch(self, selected):
        from .batch_quantization import update_compact_layers
        lower_by_layer: dict[tuple[int, int], dict[int, tuple[int, int]]] = {}
        evict_by_layer: dict[tuple[int, int], set[int]] = {}
        evict_by_frame: dict[int, dict[int, set[int]]] = {}
        for item in selected:
            if len(item) == 5:
                fid, l_idx, h_idx, from_bits, to_bits = item
            else:
                fid, l_idx, h_idx, from_bits = item
                to_bits = 0 if from_bits == 2 else from_bits // 2
            frame = self.frames.get(fid)
            if frame is None:
                continue
            entry = frame.layers[l_idx]
            if entry.high_offsets is None:
                continue
            if to_bits == 0:
                if entry.high_offsets[h_idx + 1] <= entry.high_offsets[h_idx]:
                    continue
                evict_by_layer.setdefault((fid, l_idx), set()).add(h_idx)
                evict_by_frame.setdefault(fid, {}).setdefault(l_idx, set()).add(h_idx)
            else:
                hb = entry.head_bit_widths()
                if hb[h_idx] != from_bits or from_bits <= to_bits:
                    continue
                lower_by_layer.setdefault((fid, l_idx), {})[h_idx] = (from_bits, to_bits)

        # Fast path: whole-frame deletion when every surviving head of a frame is evicted.
        deleted_fids: set[int] = set()
        for fid, layer_drops in evict_by_frame.items():
            frame = self.frames.get(fid)
            if frame is None:
                continue
            all_dropped = True
            planned_heads = 0
            for l_idx, entry in enumerate(frame.layers):
                if entry.high_offsets is None:
                    if entry.high_indices.numel() or entry.low_indices.numel():
                        all_dropped = False
                    continue
                drop_set = layer_drops.get(l_idx)
                for h_idx, n in enumerate(entry.head_token_counts()):
                    if n > 0:
                        if drop_set is not None and h_idx in drop_set:
                            planned_heads += 1
                        else:
                            all_dropped = False
            if all_dropped and planned_heads > 0:
                self.counts['evicted_head_frames'] = self.counts.get('evicted_head_frames', 0) + planned_heads
                self.last_event['evicted_heads'] = self.last_event.get('evicted_heads', 0) + planned_heads
                del self.frames[fid]
                self.counts['evicted_frames'] += 1
                self.last_event['evicted'] = self.last_event.get('evicted', 0) + 1
                deleted_fids.add(fid)

        touched_keys = [
            key for key in dict.fromkeys((*lower_by_layer.keys(), *evict_by_layer.keys()))
            if key[0] not in deleted_fids and key[0] in self.frames
        ]
        if not touched_keys:
            return deleted_fids
        layer_requests = [
            (self.frames[fid].layers[l_idx], lower_by_layer.get((fid, l_idx), {}), evict_by_layer.get((fid, l_idx), ()))
            for fid, l_idx in touched_keys
        ]
        updated_entries = update_compact_layers(
            layer_requests, self.group_size, empty_factory=self._empty_layer,
        )
        table = self._head_table
        per_frame: dict[int, list] = {}
        per_frame_quant_layers: dict[int, int] = {}
        per_frame_evicted_heads: dict[int, int] = {}
        meta_updates = []

        for (fid, l_idx), (_, lmap, eset), new_entry in zip(touched_keys, layer_requests, updated_entries):
            frame = self.frames[fid]
            old_entry = frame.layers[l_idx]
            if new_entry is old_entry:
                continue
            if fid not in per_frame:
                per_frame[fid] = list(frame.layers)
            per_frame[fid][l_idx] = new_entry
            if lmap:
                per_frame_quant_layers[fid] = per_frame_quant_layers.get(fid, 0) + 1
            changed_heads = set(lmap.keys())
            if eset:
                counts_before = old_entry.head_token_counts()
                ev_cnt = 0
                for h_idx in eset:
                    if 0 <= h_idx < old_entry.heads and counts_before[h_idx] > 0:
                        ev_cnt += 1
                        changed_heads.add(h_idx)
                if ev_cnt:
                    per_frame_evicted_heads[fid] = per_frame_evicted_heads.get(fid, 0) + ev_cnt
            self._bump_head_gen(fid, l_idx, old_entry.heads, changed_heads)

            row = table.fid_to_row.get(fid)
            if row is not None:
                offs = new_entry.high_offsets
                dim = old_entry.representative.shape[-1]
                itemsize = old_entry.dtype.itemsize
                idx_size = old_entry.high_indices.element_size()
                for h_idx, (_, nb) in lmap.items():
                    n = offs[h_idx + 1] - offs[h_idx]
                    sv, eoe = _head_step_metrics(n, dim, nb, itemsize, idx_size, self.group_size, old_entry.heads)
                    meta_updates.append((row, l_idx, h_idx, nb, sv, eoe))
                for h_idx in eset:
                    meta_updates.append((row, l_idx, h_idx, 0, 0, 0.0))

        self._internal_budget_update = True
        try:
            for fid, new_layers in per_frame.items():
                frame = self.frames[fid]
                q_cnt = per_frame_quant_layers.get(fid, 0)
                if q_cnt:
                    self.last_event['quantized'] = self.last_event.get('quantized', 0) + q_cnt
                ev_cnt = per_frame_evicted_heads.get(fid, 0)
                if ev_cnt:
                    self.counts['evicted_head_frames'] = self.counts.get('evicted_head_frames', 0) + ev_cnt
                    self.last_event['evicted_heads'] = self.last_event.get('evicted_heads', 0) + ev_cnt
                if ev_cnt and all(not any(e.head_token_counts()) for e in new_layers):
                    del self.frames[fid]
                    self.counts['evicted_frames'] += 1
                    self.last_event['evicted'] = self.last_event.get('evicted', 0) + 1
                    deleted_fids.add(fid)
                else:
                    self.frames[fid] = replace(frame, layers=tuple(new_layers))
        finally:
            self._internal_budget_update = False

        if meta_updates:
            table.update_slots_meta(meta_updates)
        return deleted_fids

    def _apply_head_lowering_batch(self, selected):
        return self._apply_head_updates_batch(selected)

    def _apply_head_eviction_batch(self, selected):
        return self._apply_head_updates_batch(selected)

    def _enforce_budget_framewise(self, candidate_ids):
        self._ensure_rate_stats(candidate_ids, check_novelty=True)
        lower_heap = []
        evict_heap = []
        evict_gen: dict[int, int] = {}

        def push_evict(fid):
            frame = self.frames.get(fid)
            if frame is None:
                evict_gen.pop(fid, None)
                return
            gen = evict_gen.get(fid, 0) + 1
            evict_gen[fid] = gen
            heapq.heappush(evict_heap, self._evict_heap_item(frame, gen))

        def peek_evict():
            while evict_heap:
                _, _, gen, evict_cost, victim_info = evict_heap[0]
                fid = victim_info[1]
                if evict_gen.get(fid) == gen and fid in self.frames:
                    return evict_cost, victim_info
                heapq.heappop(evict_heap)
            return None, None

        for fid in candidate_ids:
            frame = self.frames[fid]
            max_b = self._cached_max_bits(frame)
            if max_b > 2:
                heapq.heappush(lower_heap, self._lowering_heap_item(frame, max_b))
            else:
                push_evict(fid)
        ran_quantization = False
        while self.persistent_bytes() >= self.budget:
            deficit = self.persistent_bytes() - self.budget + 1
            victim_cost, victim_info = peek_evict()
            batch_actions = []
            planned_freed = 0
            while lower_heap and (victim_cost is None or lower_heap[0][0] <= victim_cost):
                _, fid, from_bits = heapq.heappop(lower_heap)
                frame = self.frames.get(fid)
                if frame is None or self._cached_max_bits(frame) != from_bits:
                    continue
                actual_saved, _, _ = self._frame_lowering_bytes(frame, from_bits)
                batch_actions.append((fid, from_bits))
                planned_freed += max(0, actual_saved)
                if planned_freed >= deficit:
                    break
            if batch_actions:
                ran_quantization = True
                with measure(self.profiler, 'quantization'):
                    self._apply_lowering_batch(batch_actions)
                touched = [fid for fid, _ in batch_actions if fid in self.frames]
                self._ensure_rate_stats(touched, check_novelty=False)
                for fid in touched:
                    frame = self.frames.get(fid)
                    if frame is None:
                        continue
                    max_b = self._cached_max_bits(frame)
                    if max_b > 2:
                        heapq.heappush(lower_heap, self._lowering_heap_item(frame, max_b))
                    else:
                        push_evict(fid)
                continue
            if victim_info is None:
                break
            if not ran_quantization:
                ran_quantization = True
                with measure(self.profiler, 'quantization'):
                    pass
            with measure(self.profiler, 'frame_eviction'):
                self._apply_eviction_step(victim_info, deficit)
            target_fid = victim_info[1]
            if target_fid in self.frames:
                push_evict(target_fid)
            else:
                evict_gen.pop(target_fid, None)
        if self.persistent_bytes() >= self.budget:
            raise MemoryError('Budget cannot hold the protected cache')

    @staticmethod
    def _frame_max_bits(frame):
        return max((e.bits for e in frame.layers if e.high_indices.numel()), default=0)

    def _cached_max_bits(self, frame):
        st = self._rate_stats.setdefault(frame.frame_id, _FrameRateStats())
        if st.max_bits < 0:
            st.max_bits = self._frame_max_bits(frame)
        return st.max_bits

    @staticmethod
    def _layer_kv_bytes(entry, bits, group_size):
        if not entry.high_indices.numel():
            return 0
        dim = entry.representative.shape[-1]
        itemsize = entry.dtype.itemsize
        if entry.high_offsets is not None:
            lengths = [b - a for a, b in zip(entry.high_offsets, entry.high_offsets[1:])]
        else:
            lengths = [entry.high_indices.numel()] * entry.heads
        if bits is None:
            head_bits = entry.head_bit_widths()
        elif isinstance(bits, int):
            if bits == 0:
                return 0
            head_bits = (bits,) * len(lengths)
        else:
            head_bits = bits
        return sum(
            _head_kv_bytes_for_bits(n, dim, b, itemsize, group_size)
            for n, b in zip(lengths, head_bits)
            if n > 0 and b > 0
        )

    def _frame_lowering_bytes(self, frame, from_bits):
        st = self._rate_stats.setdefault(frame.frame_id, _FrameRateStats())
        cached = st.lower_summary
        if cached is not None and cached[0] == from_bits and cached[1] == self.group_size:
            return cached[2], cached[3], cached[4]
        actual_saved = 0
        logical_saved = 0
        elements = 0
        for entry in frame.layers:
            if entry.bits != from_bits or not entry.high_indices.numel():
                continue
            dim = entry.representative.shape[-1]
            itemsize = entry.dtype.itemsize
            hb = entry.head_bit_widths()
            if entry.high_offsets is not None:
                lengths = [b - a for a, b in zip(entry.high_offsets, entry.high_offsets[1:])]
            else:
                lengths = [entry.high_indices.numel()] * entry.heads
            for n, b in zip(lengths, hb):
                if n <= 0 or b <= 2:
                    continue
                nb = b // 2
                actual_saved += (
                    _head_kv_bytes_for_bits(n, dim, b, itemsize, self.group_size)
                    - _head_kv_bytes_for_bits(n, dim, nb, itemsize, self.group_size)
                )
                elements += 2 * n * dim
                logical_saved += n * dim * (b - nb) // 4
        eff_bytes = max(actual_saved, logical_saved, 1)
        eff_elements = max(elements, 1)
        st.lower_summary = (from_bits, self.group_size, actual_saved, eff_bytes, eff_elements)
        return actual_saved, eff_bytes, eff_elements

    def _frame_eviction_bytes(self, frame):
        actual = 0
        logical = 0
        elements = 0
        for entry in frame.layers:
            dim = entry.representative.shape[-1]
            hb = entry.head_bit_widths()
            actual += self._layer_kv_bytes(entry, hb, self.group_size)
            actual += entry.high_indices.numel() * entry.high_indices.element_size()
            actual += entry.heads * dim * entry.dtype.itemsize + 1024
            if entry.high_offsets is not None:
                lengths = [b - a for a, b in zip(entry.high_offsets, entry.high_offsets[1:])]
            else:
                lengths = [entry.high_indices.numel()] * entry.heads
            for n, b in zip(lengths, hb):
                if n > 0:
                    elements += 2 * n * dim
                    logical += n * dim * max(b, 2) // 4
        return actual, max(actual, logical, 1), max(elements, 1)

    @staticmethod
    def _distortion_at(r8, bits, exponent=_DISTORTION_EXPONENT):
        if bits >= 16:
            return 0.0
        if bits <= 0:
            return 1.0
        mult = {8: 1.0, 4: 17.0, 2: 85.0}[bits]
        rb = min(max(r8 * mult, 1e-8), 1e3)
        powered = rb ** exponent
        return powered / (1.0 + powered)

    def _frame_importance(self, frame, *, hits_override=None):
        st = self._rate_stats.get(frame.frame_id)
        rel_novelty = 1.0 if st is None else st.rel_novelty
        qa_prob = 0.0 if st is None else st.qa_prob
        if hits_override is not None:
            evict_hits = float(hits_override)
        elif not self.offload_enabled:
            evict_hits = 0.0 if st is None else st.hit_score
        elif st is not None and st.frame_evict_summary is not None:
            evict_hits = st.frame_evict_summary[1]
        else:
            evict_hits = self._frame_eviction_score(frame)
        age = max(1, self.next_id - frame.frame_id)
        recency = 1.0 + self.recent_frames / age
        if self.novelty_power == 0.0:
            nov_factor = 1.0
        elif self.novelty_power == 1.0:
            nov_factor = rel_novelty
        else:
            nov_factor = rel_novelty ** self.novelty_power
        return nov_factor * (1.0 + qa_prob + evict_hits) * recency

    def _lowering_heap_item(self, frame, from_bits):
        to_bits = from_bits // 2
        st = self._rate_stats.get(frame.frame_id)
        r8 = _DEFAULT_R8 if st is None else st.r8
        delta_err = max(1e-9, self._distortion_at(r8, to_bits, self.distortion_exponent)
                        - self._distortion_at(r8, from_bits, self.distortion_exponent))
        _, eff_bytes, elements = self._frame_lowering_bytes(frame, from_bits)
        cost = (elements * self._frame_importance(frame) * delta_err) / eff_bytes
        return (cost, frame.frame_id, from_bits)

    def _head_evict_summary(self, frame, st):
        cached = st.head_evict_summary
        if cached is not None and cached[0] == self.group_size:
            return cached
        min_hits = None
        for layer_idx, entry in enumerate(frame.layers):
            if entry.high_offsets is None:
                continue
            counts = entry.head_token_counts()
            layer_hits = frame.head_hits[layer_idx] if frame.head_hits is not None else None
            for head, n in enumerate(counts):
                if n > 0:
                    h_hits = layer_hits[head] if layer_hits is not None else frame.hits
                    if min_hits is None or h_hits < min_hits:
                        min_hits = h_hits
        if min_hits is None:
            summary = (self.group_size, None, 1, 1, 1, 1, False)
            st.head_evict_summary = summary
            return summary
        total_alive = 0
        tier_alive = 0
        tier_bytes = 0
        tier_logical = 0
        tier_elements = 0
        for layer_idx, entry in enumerate(frame.layers):
            if entry.high_offsets is None:
                continue
            dim = entry.representative.shape[-1]
            counts = entry.head_token_counts()
            layer_hits = frame.head_hits[layer_idx] if frame.head_hits is not None else None
            for head, n in enumerate(counts):
                if n <= 0:
                    continue
                total_alive += 1
                h_hits = layer_hits[head] if layer_hits is not None else frame.hits
                if h_hits == min_hits:
                    tier_alive += 1
                    tier_bytes += entry.head_storage_bytes(head)
                    tier_elements += 2 * n * dim
                    tier_logical += n * dim * 2 // 4
        rank_bytes = max(tier_bytes, tier_logical, 1)
        rank_elements = max(tier_elements, 1)
        is_full_frame = tier_alive == total_alive
        if is_full_frame:
            _, full_bytes, full_elements = self._frame_eviction_bytes(frame)
        else:
            full_bytes, full_elements = rank_bytes, rank_elements
        summary = (self.group_size, min_hits, rank_bytes, rank_elements, full_bytes, full_elements, is_full_frame)
        st.head_evict_summary = summary
        return summary

    def _frame_evict_summary(self, frame, st):
        cached = st.frame_evict_summary
        if cached is not None and cached[0] == self.group_size:
            return cached
        evict_score = self._frame_eviction_score(frame)
        _, eff_bytes, elements = self._frame_eviction_bytes(frame)
        summary = (self.group_size, evict_score, eff_bytes, elements)
        st.frame_evict_summary = summary
        return summary

    def _evict_heap_item(self, frame, gen):
        st = self._rate_stats.setdefault(frame.frame_id, _FrameRateStats())
        r8 = st.r8
        delta_err = max(1e-9, 1.0 - self._distortion_at(r8, 2, self.distortion_exponent))
        if self.compression_granularity == 'head' and not self.offload_enabled:
            _, min_hits, rank_bytes, rank_elements, full_bytes, full_elements, is_full_frame = (
                self._head_evict_summary(frame, st)
            )
            if min_hits is not None:
                imp = self._frame_importance(frame)
                rank_cost = (rank_elements * imp * delta_err) / rank_bytes
                evict_cost = (full_elements * imp * delta_err) / full_bytes if is_full_frame else rank_cost
                return (0, (rank_cost, frame.frame_id), gen, evict_cost,
                        ('head', frame.frame_id, min_hits))
        _, evict_score, eff_bytes, elements = self._frame_evict_summary(frame, st)
        if self.offload_enabled:
            imp = self._frame_importance(frame, hits_override=evict_score)
            cost = (elements * imp * delta_err) / eff_bytes
            return (1, (evict_score, frame.frame_id), gen, cost, ('frame', frame.frame_id, None))
        # Soft LFU: decayed selective hit_score and qa_prob weight importance/cost directly.
        imp = self._frame_importance(frame)
        cost = (elements * imp * delta_err) / eff_bytes
        return (1, (cost, frame.frame_id), gen, cost, ('frame', frame.frame_id, None))

    def _apply_lowering_batch(self, batch_actions):
        from .batch_quantization import supported, lower
        entries = []
        owners = []
        for fid, from_bits in batch_actions:
            frame = self.frames.get(fid)
            if frame is None:
                continue
            for layer_idx, entry in enumerate(frame.layers):
                if entry.bits == from_bits and entry.bits > 2 and entry.high_indices.numel():
                    entries.append(entry)
                    owners.append((fid, layer_idx))
        if not entries:
            return
        lowered = lower(entries, self.group_size) if supported(entries, self.group_size) else tuple(
            e.shrink(self.group_size) for e in entries
        )
        per_frame: dict[int, list] = {}
        for (fid, layer_idx), updated in zip(owners, lowered):
            if fid not in per_frame:
                per_frame[fid] = list(self.frames[fid].layers)
            per_frame[fid][layer_idx] = updated
        self._internal_budget_update = True
        try:
            for fid, new_layers in per_frame.items():
                frame = self.frames[fid]
                layers_tuple = tuple(new_layers)
                changed = sum(a is not b for a, b in zip(frame.layers, layers_tuple))
                if changed:
                    self.last_event['quantized'] += changed
                    self.frames[fid] = replace(frame, layers=layers_tuple)
        finally:
            self._internal_budget_update = False

    def _apply_eviction_step(self, victim_info, deficit):
        mode, target_fid, min_hits = victim_info
        frame = self.frames.get(target_fid)
        if frame is None:
            return
        if mode == 'head':
            layer_drops = {}
            planned_freed = 0
            for layer_idx, entry in enumerate(frame.layers):
                if entry.high_offsets is None:
                    continue
                counts = entry.head_token_counts()
                layer_hits = frame.head_hits[layer_idx] if frame.head_hits is not None else None
                for head in range(entry.heads):
                    if counts[head] <= 0:
                        continue
                    h_hits = layer_hits[head] if layer_hits is not None else frame.hits
                    if h_hits == min_hits:
                        layer_drops.setdefault(layer_idx, set()).add(head)
                        planned_freed += max(1, entry.head_storage_bytes(head))
                        if planned_freed >= deficit:
                            break
                if planned_freed >= deficit:
                    break
            all_dropped = True
            planned_heads = 0
            for layer_idx, entry in enumerate(frame.layers):
                if entry.high_offsets is None:
                    if entry.high_indices.numel() or entry.low_indices.numel():
                        all_dropped = False
                    continue
                drop_set = layer_drops.get(layer_idx)
                for head, n in enumerate(entry.head_token_counts()):
                    if n > 0:
                        if drop_set is not None and head in drop_set:
                            planned_heads += 1
                        else:
                            all_dropped = False
            if all_dropped and planned_heads > 0:
                self.counts['evicted_head_frames'] = self.counts.get('evicted_head_frames', 0) + planned_heads
                self.last_event['evicted_heads'] = self.last_event.get('evicted_heads', 0) + planned_heads
                del self.frames[target_fid]
                self.counts['evicted_frames'] += 1
                self.last_event['evicted'] = self.last_event.get('evicted', 0) + 1
                return
            new_layers = list(frame.layers)
            dropped_heads = 0
            for layer_idx, drop_set in layer_drops.items():
                updated = new_layers[layer_idx].drop_heads(drop_set)
                if updated is not new_layers[layer_idx]:
                    new_layers[layer_idx] = updated
                    dropped_heads += len(drop_set)
            if dropped_heads:
                self.counts['evicted_head_frames'] = self.counts.get('evicted_head_frames', 0) + dropped_heads
                self.last_event['evicted_heads'] = self.last_event.get('evicted_heads', 0) + dropped_heads
            if all(not any(entry.head_token_counts()) for entry in new_layers):
                del self.frames[target_fid]
                self.counts['evicted_frames'] += 1
                self.last_event['evicted'] = self.last_event.get('evicted', 0) + 1
            elif dropped_heads:
                self._internal_budget_update = True
                try:
                    self.frames[target_fid] = replace(frame, layers=tuple(new_layers))
                finally:
                    self._internal_budget_update = False
            return
        if self.offload_enabled:
            self.offloaded_frames[frame.frame_id] = replace(frame, layers=tuple(
                entry.to('cpu', pin_memory=self.device.type == 'cuda') for entry in frame.layers))
        del self.frames[target_fid]
        if self.offload_enabled:
            self.counts['offloaded_frames'] += 1
            self.last_event['offloaded'] = self.last_event.get('offloaded', 0) + 1
        else:
            self.counts['evicted_frames'] += 1
            self.last_event['evicted'] = self.last_event.get('evicted', 0) + 1

    def _ensure_rate_stats(self, candidate_ids, *, check_novelty=True):
        """Lazily populate inter-frame novelty and quantization scale sensitivity with one readback."""
        scalars = []
        novelty_tasks = []
        if check_novelty and self._novelty_pending:
            sorted_fids = sorted(self.frames)
            pending_fids = sorted(fid for fid in self._novelty_pending if fid in self.frames)
            self._novelty_pending.clear()
            for fid in pending_fids:
                st = self._rate_stats.setdefault(fid, _FrameRateStats())
                if st.novelty_ready:
                    continue
                pos = bisect_left(sorted_fids, fid)
                if pos == 0:
                    st.rel_novelty = 1.0
                    st.novelty_ready = True
                    continue
                frame = self.frames[fid]
                prev_frame = self.frames[sorted_fids[pos - 1]]
                curr_rep = torch.stack([e.representative.float() for e in frame.layers])
                prev_rep = torch.stack([e.representative.float() for e in prev_frame.layers])
                cn = curr_rep.norm(dim=-1)
                pn = prev_rep.norm(dim=-1)
                both_zero = (cn < 1e-6) & (pn < 1e-6)
                valid = (cn >= 1e-6) & (pn >= 1e-6)
                raw_cos = (curr_rep * prev_rep).sum(dim=-1) / (cn * pn).clamp(min=1e-12)
                cos = torch.where(both_zero, torch.ones_like(raw_cos),
                                  torch.where(valid, raw_cos.clamp(-1.0, 1.0), torch.zeros_like(raw_cos)))
                novelty_tasks.append((fid, len(scalars)))
                scalars.append((1.0 - cos.mean()).clamp(min=0.0))

        # Collect pending r8 layers across all candidates and batch tensor reductions via _foreach.
        packed_groups: dict[int, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]]] = {}
        unpacked_entries: list[tuple[int, torch.Tensor, torch.Tensor, bool]] = []
        r8_exact_flags: dict[int, bool] = {}
        for fid in candidate_ids:
            frame = self.frames.get(fid)
            if frame is None:
                continue
            st = self._rate_stats.setdefault(fid, _FrameRateStats())
            if st.r8_ready and st.r8_group_size == self.group_size and st.r8_exact:
                continue
            if st.r8_ready and st.r8_group_size == self.group_size:
                has_unpacked = any(
                    e.high_indices.numel() and (
                        not isinstance(e.high_k, (PackedKV, CompactPackedKV))
                        or (isinstance(e.high_k, CompactPackedKV) and e.high_k.unpacked is not None)
                    )
                    for e in frame.layers
                )
                if not has_unpacked:
                    continue
            exact = True
            layer_count = 0
            for e in frame.layers:
                if not e.high_indices.numel():
                    continue
                if isinstance(e.high_k, CompactPackedKV):
                    hk, hv = e.high_k, e.high_v
                    offs = e.high_offsets
                    all_single_group = (
                        hk.dim <= hk.group_size
                        and offs is not None
                        and all((offs[h + 1] - offs[h]) <= hk.group_size for h in range(e.heads))
                    )
                    if hk.unpacked is None and not hk.head_bits and all_single_group:
                        if hk.scale.numel() > 0 and hv.scale.numel() > 0:
                            exact = False
                            ks = hk.scale if hk.scale.dtype == torch.float32 else hk.scale.float()
                            vs = hv.scale if hv.scale.dtype == torch.float32 else hv.scale.float()
                            zero = ks.new_zeros((1,))
                            packed_groups.setdefault(e.bits, []).append((fid, ks.reshape(-1), zero, vs.reshape(-1), zero, ks.numel(), vs.numel()))
                            layer_count += 1
                    else:
                        hb = hk.effective_head_bits()
                        for h, b in enumerate(hb):
                            if b <= 0 or (offs is not None and offs[h + 1] <= offs[h]):
                                continue
                            if b == 16 and hk.unpacked is not None:
                                u0, u1 = hk.unpacked_offsets[h], hk.unpacked_offsets[h + 1]
                                if u1 > u0:
                                    unpacked_entries.append((fid, hk.unpacked[u0:u1], hv.unpacked[u0:u1], True))
                                    layer_count += 1
                            else:
                                kp0, kp1 = hk.parameter_offsets[h], hk.parameter_offsets[h + 1]
                                vp0, vp1 = hv.parameter_offsets[h], hv.parameter_offsets[h + 1]
                                if kp1 > kp0 and vp1 > vp0:
                                    exact = False
                                    levels_b = float((1 << b) - 1)
                                    ks = hk.scale[kp0:kp1]
                                    ko = hk.offset[kp0:kp1]
                                    vs = hv.scale[vp0:vp1]
                                    vo = hv.offset[vp0:vp1]
                                    if ks.dtype != torch.float32:
                                        ks = ks.float()
                                    if ko.dtype != torch.float32:
                                        ko = ko.float()
                                    if vs.dtype != torch.float32:
                                        vs = vs.float()
                                    if vo.dtype != torch.float32:
                                        vo = vo.float()
                                    n_tok = offs[h + 1] - offs[h]
                                    ks_w, km_w, nk_denom = _packed_centered_weighted(ks, ko, n_tok, hk.group_size, levels_b)
                                    vs_w, vm_w, nv_denom = _packed_centered_weighted(vs, vo, hk.dim, hv.group_size, levels_b)
                                    packed_groups.setdefault(b, []).append((fid, ks_w, km_w, vs_w, vm_w, nk_denom, nv_denom))
                                    layer_count += 1
                elif isinstance(e.high_k, PackedKV):
                    exact = False
                    levels_b = float((1 << e.bits) - 1)
                    ks = e.high_k.scale if e.high_k.scale.dtype == torch.float32 else e.high_k.scale.float()
                    ko = e.high_k.offset if e.high_k.offset.dtype == torch.float32 else e.high_k.offset.float()
                    vs = e.high_v.scale if e.high_v.scale.dtype == torch.float32 else e.high_v.scale.float()
                    vo = e.high_v.offset if e.high_v.offset.dtype == torch.float32 else e.high_v.offset.float()
                    ks_w, km_w, nk_denom = _packed_centered_weighted(ks, ko, e.high_k.shape[1], e.high_k.group_size, levels_b)
                    vs_w, vm_w, nv_denom = _packed_centered_weighted(vs, vo, e.high_v.shape[2], e.high_v.group_size, levels_b)
                    packed_groups.setdefault(e.bits, []).append((fid, ks_w, km_w, vs_w, vm_w, nk_denom, nv_denom))
                    layer_count += 1
                else:
                    if e.high_offsets is not None:
                        offs = e.high_offsets
                        for h in range(e.heads):
                            a, b = offs[h], offs[h + 1]
                            if b > a:
                                unpacked_entries.append((fid, e.high_k[a:b], e.high_v[a:b], True))
                                layer_count += 1
                    else:
                        unpacked_entries.append((fid, e.high_k, e.high_v, False))
                        layer_count += 1
            if layer_count == 0:
                st.r8 = _DEFAULT_R8
                st.r8_ready = True
                st.r8_exact = True
                st.r8_group_size = self.group_size
            else:
                r8_exact_flags[fid] = exact

        # Packed layers: batch _foreach_norm over centered element-weighted scales & midpoints.
        packed_meta: list[tuple[int, float, float, int, int, int]] = []
        for bits, items in packed_groups.items():
            factor = {8: 1.0, 4: 17.0, 2: 85.0}.get(bits, 1.0 / 257.0)
            levels = float((1 << bits) - 1)
            ks_list = [it[1] for it in items]
            km_list = [it[2] for it in items]
            vs_list = [it[3] for it in items]
            vm_list = [it[4] for it in items]
            norms = torch._foreach_norm((*ks_list, *vs_list, *km_list, *vm_list))
            m = len(items)
            base = len(scalars)
            scalars.extend(norms)
            for idx, (fid, _, _, _, _, nk, nv) in enumerate(items):
                packed_meta.append((fid, factor, levels, nk, nv, base + idx))
            # Store stride m in the last tuple slot via parallel indexing below
            packed_groups[bits] = m

        # Unpacked 16-bit layers: center K along token dim and V along channel dim.
        unpacked_meta: list[tuple[int, int, int, int]] = []
        if unpacked_entries:
            k_spans = []
            v_spans = []
            hk_norms = []
            hv_norms = []
            for fid, hk, hv, is_compact in unpacked_entries:
                tok_dim = 0 if is_compact else 1
                hk_f = hk.float()
                hv_f = hv.float()
                hk_norms.append((hk_f - hk_f.mean(dim=tok_dim, keepdim=True)).norm())
                hv_norms.append((hv_f - hv_f.mean(dim=-1, keepdim=True)).norm())
                ks, vs = _unpacked_grouped_spans(hk, hv, self.group_size, is_compact=is_compact, sqrt_weight=True)
                k_spans.append(ks)
                v_spans.append(vs)
            span_norms = torch._foreach_norm(k_spans + v_spans)
            u = len(unpacked_entries)
            base_u = len(scalars)
            scalars.extend(hk_norms)
            scalars.extend(hv_norms)
            scalars.extend(span_norms)
            for idx, (fid, hk, hv, _) in enumerate(unpacked_entries):
                unpacked_meta.append((
                    fid,
                    hk.numel(),
                    hv.numel(),
                    base_u + idx,
                ))

        if not scalars:
            return
        values = torch.stack(scalars).tolist()

        for fid, idx in novelty_tasks:
            st = self._rate_stats.get(fid)
            if st is None:
                continue
            val = float(values[idx])
            if not math.isfinite(val):
                val = 0.0
            if self._novelty_ema is None:
                self._novelty_ema = val
                st.rel_novelty = 1.0
            else:
                rel = (val + 1e-4) / (self._novelty_ema + 1e-4)
                if 0.85 <= rel <= 1.15:
                    rel = 1.0
                clamp_hi = self.novelty_clamp
                st.rel_novelty = min(clamp_hi, max(1.0 / clamp_hi, rel))
                self._novelty_ema = (1.0 - self.ema_alpha) * self._novelty_ema + self.ema_alpha * val
            st.novelty_ready = True

        r8_accum: dict[int, list[float]] = {}
        cursor = 0
        for bits, m in packed_groups.items():
            for offset in range(m):
                fid, factor, levels, nk, nv, idx = packed_meta[cursor]
                cursor += 1
                ks_n = float(values[idx])
                vs_n = float(values[idx + m])
                km_n = float(values[idx + 2 * m])
                vm_n = float(values[idx + 3 * m])
                ks_sq = (ks_n * ks_n) / max(nk, 1)
                vs_sq = (vs_n * vs_n) / max(nv, 1)
                km_sq = (km_n * km_n) / max(nk, 1)
                vm_sq = (vm_n * vm_n) / max(nv, 1)
                lev_sq_12 = (levels * levels) / 12.0
                d8_k = math.sqrt(ks_sq) / factor
                d8_v = math.sqrt(vs_sq) / factor
                sigma_k = math.sqrt(max(0.0, km_sq + lev_sq_12 * ks_sq))
                sigma_v = math.sqrt(max(0.0, vm_sq + lev_sq_12 * vs_sq))
                r8_l = _combine_decoupled_r8_scalar(d8_k, sigma_k, d8_v, sigma_v)
                r8_accum.setdefault(fid, []).append(r8_l)

        u = len(unpacked_meta)
        for fid, nk, nv, idx in unpacked_meta:
            hk_n = float(values[idx])
            hv_n = float(values[idx + u])
            ks_n = float(values[idx + 2 * u])
            vs_n = float(values[idx + 3 * u])
            sigma_k = math.sqrt(max(0.0, (hk_n * hk_n) / max(nk, 1)))
            sigma_v = math.sqrt(max(0.0, (hv_n * hv_n) / max(nv, 1)))
            d8_k = 257.0 * math.sqrt((ks_n * ks_n) / max(nk, 1))
            d8_v = 257.0 * math.sqrt((vs_n * vs_n) / max(nv, 1))
            r8_l = _combine_decoupled_r8_scalar(d8_k, sigma_k, d8_v, sigma_v)
            r8_accum.setdefault(fid, []).append(r8_l)

        for fid, vals in r8_accum.items():
            st = self._rate_stats.get(fid)
            if st is None:
                continue
            mean_val = sum(vals) / len(vals)
            st.r8 = min(10.0, max(1e-6, mean_val)) if math.isfinite(mean_val) else _DEFAULT_R8
            st.r8_ready = True
            st.r8_exact = r8_exact_flags.get(fid, False)
            st.r8_group_size = self.group_size

    def _record_snapshot_probabilities(self, question_id, layer, frame_ids, mean_probs):
        if question_id in self.snapshots:
            self._pending_qa_probs.setdefault(question_id, {})[layer] = (frame_ids, mean_probs)

    def _record_snapshot_selective(self, question_id, layer, selective_heads):
        if question_id in self.snapshots:
            self._pending_selective.setdefault(question_id, {})[layer] = selective_heads

    def _commit_qa_probabilities(self, pending_probs):
        grouped: dict[tuple[int, ...], list[torch.Tensor]] = {}
        grouped_layers: dict[tuple[int, ...], list[tuple[int, torch.Tensor]]] = {}
        table = self._head_table
        for layer, (fids, probs_hf) in pending_probs.items():
            grouped.setdefault(fids, []).append(probs_hf.mean(0))
            if table is not None and fids:
                grouped_layers.setdefault(fids, []).append((layer, probs_hf))
        if table is not None:
            for fids, layer_items in grouped_layers.items():
                cols = []
                rows = []
                for c_idx, fid in enumerate(fids):
                    if fid in self.frames:
                        cols.append(c_idx)
                        rows.append(table.ensure_row(fid))
                if not rows:
                    continue
                rows_t = torch.tensor(rows, dtype=torch.long, device=table.device)
                cols_t = torch.tensor(cols, dtype=torch.long, device=table.device)
                first_h = layer_items[0][1].shape[0]
                if len(layer_items) > 1 and all(p.shape[0] == first_h for _, p in layer_items):
                    layer_idx = torch.tensor([l for l, _ in layer_items], dtype=torch.long, device=table.device)
                    stacked = torch.stack([p for _, p in layer_items], dim=0)  # [L_sub, H, F_all]
                    vals = stacked.index_select(2, cols_t).permute(2, 0, 1).float()  # [M, L_sub, H]
                    vals = torch.where(torch.isfinite(vals) & (vals > 0.0), vals, torch.zeros_like(vals))
                    table.qa_prob[rows_t[:, None], layer_idx[None, :], :first_h] += vals
                else:
                    for layer, probs_hf in layer_items:
                        h_cnt = probs_hf.shape[0]
                        vals = probs_hf.index_select(1, cols_t).transpose(0, 1).float()
                        vals = torch.where(torch.isfinite(vals) & (vals > 0.0), vals, torch.zeros_like(vals))
                        table.qa_prob[rows_t, layer, :h_cnt] += vals
        total_layers = max(1, len(self.sink))
        for fids, tensors in grouped.items():
            summed = (tensors[0] if len(tensors) == 1 else torch.stack(tensors).sum(0)) / total_layers
            for fid, p_val in zip(fids, summed.tolist()):
                if fid in self.frames and math.isfinite(p_val) and p_val > 0.0:
                    st = self._rate_stats.setdefault(fid, _FrameRateStats())
                    st.qa_prob += float(p_val)

    def acquire_snapshot(self, question_id, cutoff=None):
        if self.snapshots or question_id <= self.last_snapshot_id:
            raise ValueError('Only one snapshot is allowed; question IDs must increase')
        if cutoff is not None and self.last_timestamp > cutoff:
            raise ValueError('Historical snapshots unavailable: submit questions in stream order')
        frames = tuple(sorted((*self.frames.values(), *self.offloaded_frames.values()), key=lambda f: f.frame_id))
        snapshot = CacheSnapshot(self.version, question_id, self.sink, frames, self.recent_ids)
        self.snapshots[question_id] = snapshot
        self.last_snapshot_id = question_id
        return snapshot

    def release_snapshot(self, question_id):
        self.snapshots.pop(question_id, None)
        self._pending_qa_probs.pop(question_id, None)
        self._pending_selective.pop(question_id, None)

    @staticmethod
    def _mutable_head_hits(frame):
        if frame.head_hits is not None:
            return [list(row) for row in frame.head_hits]
        return [[frame.hits] * layer.heads for layer in frame.layers]

    def record_activation(self, question_id, frame_ids, *, head_activations=None):
        if question_id <= self.last_activation_id:
            self._pending_qa_probs.pop(question_id, None)
            self._pending_selective.pop(question_id, None)
            return
        if question_id > self.last_snapshot_id:
            raise ValueError('Activation for an unknown question')
        pending_probs = self._pending_qa_probs.pop(question_id, None)
        pending_selective = self._pending_selective.pop(question_id, None)
        table = self._head_table
        # Exponentially decay prior QA signals (qa_prob & selective hit_score) per question
        # so stale early local-QA hits fade smoothly instead of pinning memory indefinitely.
        decay = self.qa_decay
        if decay < 1.0:
            if table is not None and table.cap > 0:
                table.qa_prob.mul_(decay)
                table.hits.mul_(decay)
            for st in self._rate_stats.values():
                if st.qa_prob > 0.0:
                    st.qa_prob *= decay
                if st.hit_score > 0.0:
                    st.hit_score *= decay
                st.head_evict_summary = None
                st.frame_evict_summary = None
        if pending_probs:
            self._commit_qa_probabilities(pending_probs)
        if head_activations is None:
            is_selective = (
                pending_selective is None
                or any(any(row) for row in pending_selective.values())
            )
            hit_r, hit_l, hit_h = [], [], []
            self._internal_budget_update = True
            try:
                for frame_id in set(frame_ids):
                    mapping = self.frames if frame_id in self.frames else self.offloaded_frames
                    if frame_id in mapping:
                        frame = mapping[frame_id]
                        updated_heads = (
                            tuple(tuple(c + 1 for c in row) for row in frame.head_hits)
                            if frame.head_hits is not None else None
                        )
                        mapping[frame_id] = replace(frame, hits=frame.hits + 1, head_hits=updated_heads)
                        if is_selective and mapping is self.frames:
                            st = self._rate_stats.setdefault(frame_id, _FrameRateStats())
                            st.hit_score += 1.0
                            st.head_evict_summary = None
                            st.frame_evict_summary = None
                            if table is not None:
                                r = table.ensure_row(frame_id)
                                for l_idx, entry in enumerate(frame.layers):
                                    counts = entry.head_token_counts()
                                    for h_idx, n in enumerate(counts):
                                        if n > 0:
                                            hit_r.append(r)
                                            hit_l.append(l_idx)
                                            hit_h.append(h_idx)
            finally:
                self._internal_budget_update = False
            if table is not None and hit_r:
                idx_r = torch.tensor(hit_r, dtype=torch.long, device=table.device)
                idx_l = torch.tensor(hit_l, dtype=torch.long, device=table.device)
                idx_h = torch.tensor(hit_h, dtype=torch.long, device=table.device)
                table.hits[idx_r, idx_l, idx_h] += 1.0
        else:
            # Record only genuine historical (layer, head) retrievals; exclude protected recent frames.
            per_frame = {}
            for layer, rows in head_activations.items():
                for head, fids in enumerate(rows):
                    for frame_id in set(fids):
                        per_frame.setdefault(frame_id, []).append((layer, head))
            hit_r, hit_l, hit_h = [], [], []
            self._internal_budget_update = True
            try:
                for frame_id, pairs in per_frame.items():
                    mapping = self.frames if frame_id in self.frames else self.offloaded_frames
                    if frame_id not in mapping:
                        continue
                    frame = mapping[frame_id]
                    counts = self._mutable_head_hits(frame)
                    for layer, head in pairs:
                        counts[layer][head] += 1
                    mapping[frame_id] = replace(
                        frame,
                        hits=frame.hits + 1,
                        head_hits=tuple(tuple(row) for row in counts),
                    )
                    if mapping is self.frames:
                        sel_pairs = [
                            (layer, head) for layer, head in pairs
                            if (pending_selective is None or layer not in pending_selective
                                or pending_selective[layer][head])
                            and frame.layers[layer].head_token_counts()[head] > 0
                        ]
                        if sel_pairs:
                            st = self._rate_stats.setdefault(frame_id, _FrameRateStats())
                            st.hit_score += 1.0
                            st.head_evict_summary = None
                            st.frame_evict_summary = None
                            if table is not None:
                                r = table.ensure_row(frame_id)
                                for layer, head in sel_pairs:
                                    hit_r.append(r)
                                    hit_l.append(layer)
                                    hit_h.append(head)
                # Also count non-historical retrieved frames (e.g. protected recent frames) in
                # Frame.hits while keeping their per-head counters untouched.
                for frame_id in set(frame_ids):
                    if frame_id in per_frame:
                        continue
                    mapping = self.frames if frame_id in self.frames else self.offloaded_frames
                    if frame_id not in mapping:
                        continue
                    frame = mapping[frame_id]
                    head_hits = (
                        frame.head_hits
                        if frame.head_hits is not None
                        else tuple((frame.hits,) * layer.heads for layer in frame.layers)
                    )
                    mapping[frame_id] = replace(
                        frame,
                        hits=frame.hits + 1,
                        head_hits=head_hits,
                    )
            finally:
                self._internal_budget_update = False
            if table is not None and hit_r:
                idx_r = torch.tensor(hit_r, dtype=torch.long, device=table.device)
                idx_l = torch.tensor(hit_l, dtype=torch.long, device=table.device)
                idx_h = torch.tensor(hit_h, dtype=torch.long, device=table.device)
                table.hits[idx_r, idx_l, idx_h] += 1.0
        self.last_activation_id = question_id

    def frame_states(self, segment_ids=None):
        """Detached diagnostics; counts are mean token positions per KV head.

        Each row holds [unquantized, INT8, INT4, INT2] counts for every decoder layer.
        Missing frame IDs below next_id were evicted; future frames are not emitted.
        No tensors, snapshots or GPU-to-CPU payload copies are retained by this report.
        """
        recent = set(self.recent_ids)
        result = []
        for frame_id in range(self.next_id):
            offloaded = frame_id in self.offloaded_frames
            frame = self.offloaded_frames[frame_id] if offloaded else self.frames.get(frame_id)
            if frame is None:
                result.append(dict(frame_id=frame_id, segment_id=(segment_ids or {}).get(frame_id),
                                   status='evicted', protected=False, counts=None, head_counts=None))
                continue
            if offloaded:
                counts_t = self._token_counts(frame)
            else:
                counts_t = self._frame_counts.get(frame_id)
                if counts_t is None:
                    counts_t = self._token_counts(frame)
                    self._frame_counts[frame_id] = counts_t
            counts = [list(row) for row in counts_t]
            head_counts = []
            for layer in frame.layers:
                rows = []
                head_bits = layer.head_bit_widths()
                for h in range(layer.heads):
                    low = (layer.low_indices.numel() if layer.low_offsets is None else
                           layer.low_offsets[h+1]-layer.low_offsets[h])
                    high = (layer.high_indices.numel() if layer.high_offsets is None else
                            layer.high_offsets[h+1]-layer.high_offsets[h])
                    row = [low, 0, 0, 0]
                    hb = head_bits[h]
                    if high and hb:
                        row[{16: 0, 8: 1, 4: 2, 2: 3}[hb]] += high
                    rows.append(row)
                head_counts.append(rows)
            result.append(dict(frame_id=frame_id, segment_id=frame.segment_id,
                               status='offloaded' if offloaded else 'closed' if frame.closed else 'open',
                               protected=frame_id in recent, counts=counts, head_counts=head_counts))
        return dict(layer_count=len(self.sink), tokens_per_frame=self.frame_tokens,
                    kv_heads=[k.shape[0] for k, _ in self.sink], count_unit='mean_tokens_per_kv_head',
                    bit_order=[16, 8, 4, 2], full_precision_dtype=str(self.dtype).removeprefix('torch.'), frames=result)

    def memory_stats(self):
        self._refresh_accounting()
        ledger = self._persistent_ledger
        pbytes = ledger.total
        working = self._working_delta_bytes()
        return dict(cache_device=str(self.device), cache_dtype=str(self.dtype).removeprefix('torch.'), offload_enabled=self.offload_enabled,
                    compression_granularity=self.compression_granularity,
                    scoring_scope=self.scoring_scope,
                    budget_bytes=self.budget, persistent_bytes=pbytes,
                    persistent_tensor_bytes=ledger.tensor_bytes,
                    persistent_cuda_bytes=ledger.cuda_bytes,
                    cache_working_bytes=working, retained_frames=len(self.frames)+len(self.offloaded_frames),
                    resident_frames=len(self.frames), offloaded_frames=len(self.offloaded_frames),
                    offloaded_bytes=self._offload_ledger.total if self.offload_enabled else 0,
                    offloaded_tensor_bytes=self._offload_ledger.tensor_bytes,
                    open_frames=len(self._open_ids),
                    bits=dict(self._bits), head_bits=dict(self._head_bits),
                    counts=dict(self.counts), last_event=dict(self.last_event))

    @torch.inference_mode()
    def rate_table_diagnostics(self, *, max_frames=256):
        """Detached CPU summary and per-slot snapshot of `_HeadRateTable` scheduling signals."""
        table = self._head_table
        if table is None or not self.frames:
            return None
        resident_fids = [
            fid for fid in sorted(self.frames)
            if self.frames[fid].closed and any(e.high_offsets is not None for e in self.frames[fid].layers)
        ]
        if not resident_fids:
            return None
        table.sync_novelty(self.frames)
        cand_set = set(resident_fids)
        table.sync_r8(self.frames, resident_fids, self.group_size, candidate_set=cand_set)
        table.sync_meta(self.frames, resident_fids, self.group_size, candidate_set=cand_set)
        state = table.begin_event(resident_fids, self.next_id, self.recent_frames)
        if state is None:
            return None
        fids = state['fids']
        row_t = state['row_t']
        bits_arr = state['bits'].cpu().tolist()
        rel_nov_arr = table.rel_nov.index_select(0, row_t).cpu().tolist()
        p_surp_arr = table.prefix_surprise.index_select(0, row_t).cpu().tolist()
        v_eng_arr = table.val_energy.index_select(0, row_t).cpu().tolist()
        r8_arr = state['r8'].cpu().tolist()
        qa_prob_arr = table.qa_prob.index_select(0, row_t).cpu().tolist()
        hits_arr = state['hits'].cpu().tolist()
        imp_arr = state['importance'].cpu().tolist()
        cost_arr = state['cost'].cpu().tolist()
        tbits_arr = state['target_bits'].cpu().tolist() if 'target_bits' in state else None
        recent = set(self.recent_ids)

        def clean_float(val):
            return round(float(val), 6) if math.isfinite(val) else None

        bit_dist = {'16': 0, '8': 0, '4': 0, '2': 0, '0': 0}
        layer_head_summary = []
        for l_idx in range(table.num_layers):
            h_cnt = table.kv_heads[l_idx]
            layer_rows = []
            for h_idx in range(h_cnt):
                bcounts = {'16': 0, '8': 0, '4': 0, '2': 0, '0': 0}
                alive = 0
                bit_sum = 0.0
                nov_sum = 0.0
                surp_sum = 0.0
                veng_sum = 0.0
                r8_sum = 0.0
                qa_sum = 0.0
                hit_sum = 0.0
                for m_idx in range(len(fids)):
                    b = int(bits_arr[m_idx][l_idx][h_idx])
                    key = str(b) if str(b) in bcounts else '0'
                    bcounts[key] += 1
                    bit_dist[key] += 1
                    if b > 0:
                        alive += 1
                        bit_sum += b
                        nv = rel_nov_arr[m_idx][l_idx][h_idx]
                        psv = p_surp_arr[m_idx][l_idx][h_idx]
                        vev = v_eng_arr[m_idx][l_idx][h_idx]
                        r8v = r8_arr[m_idx][l_idx][h_idx]
                        if math.isfinite(nv):
                            nov_sum += nv
                        if math.isfinite(psv):
                            surp_sum += psv
                        if math.isfinite(vev):
                            veng_sum += vev
                        if math.isfinite(r8v):
                            r8_sum += r8v
                    qv = qa_prob_arr[m_idx][l_idx][h_idx]
                    hv = hits_arr[m_idx][l_idx][h_idx]
                    if math.isfinite(qv):
                        qa_sum += qv
                    if math.isfinite(hv):
                        hit_sum += hv
                layer_rows.append(dict(
                    layer=l_idx, head=h_idx,
                    alive_frames=alive,
                    total_resident_frames=len(fids),
                    bit_counts=bcounts,
                    mean_bits=round(bit_sum / alive, 4) if alive else None,
                    mean_rel_nov=round(nov_sum / alive, 4) if alive else None,
                    mean_prefix_surprise=round(surp_sum / alive, 4) if alive else None,
                    mean_val_energy=round(veng_sum / alive, 4) if alive else None,
                    mean_r8=round(r8_sum / alive, 6) if alive else None,
                    total_qa_prob=round(qa_sum, 6),
                    total_hits=round(hit_sum, 4),
                ))
            layer_head_summary.append(layer_rows)

        if max_frames is None or len(fids) <= max_frames:
            sample_indices = list(range(len(fids)))
            truncated = False
        else:
            step = max(1, len(fids) // max_frames)
            sample_indices = list(range(0, len(fids), step))
            if sample_indices[-1] != len(fids) - 1:
                sample_indices.append(len(fids) - 1)
            truncated = True

        frame_rows = []
        for m_idx in sample_indices:
            fid = fids[m_idx]
            row_dict = dict(
                frame_id=fid,
                protected=fid in recent,
                bits=[[int(bits_arr[m_idx][l][h]) for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
                rel_nov=[[clean_float(rel_nov_arr[m_idx][l][h]) for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
                prefix_surprise=[[clean_float(p_surp_arr[m_idx][l][h]) for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
                val_energy=[[clean_float(v_eng_arr[m_idx][l][h]) for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
                r8=[[clean_float(r8_arr[m_idx][l][h]) for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
                qa_prob=[[clean_float(qa_prob_arr[m_idx][l][h]) for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
                hits=[[clean_float(hits_arr[m_idx][l][h]) for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
                importance=[[clean_float(imp_arr[m_idx][l][h]) for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
                cost=[[clean_float(cost_arr[m_idx][l][h]) if int(bits_arr[m_idx][l][h]) > 0 else None
                       for h in range(table.kv_heads[l])] for l in range(table.num_layers)],
            )
            if tbits_arr is not None:
                row_dict['target_bits'] = [
                    [int(tbits_arr[m_idx][l][h]) for h in range(table.kv_heads[l])]
                    for l in range(table.num_layers)
                ]
            frame_rows.append(row_dict)
        return dict(
            num_layers=table.num_layers,
            kv_heads=list(table.kv_heads),
            resident_frame_count=len(fids),
            frames_truncated=truncated,
            config=dict(
                rate_policy=table.rate_policy,
                ema_alpha=table.ema_alpha,
                qa_decay=self.qa_decay,
                distortion_exponent=table.distortion_exponent,
                novelty_clamp=table.novelty_clamp,
                novelty_power=table.novelty_power,
            ),
            hull_skips=table.hull_skips,
            bit_distribution=bit_dist,
            layer_head_summary=layer_head_summary,
            frames=frame_rows,
        )

    def audit_accounting(self):
        """Slow independent verification for tests/debugging, never budget checks."""
        stats = self.memory_stats()
        assert self.recent_ids == tuple(sorted(self.frames)[-self.recent_frames:])
        recent = set(self.recent_ids)
        expected_frames = dict(self.frames)
        assert self._managed.keys() == expected_frames.keys()
        assert all(self._managed[i] is f for i, f in expected_frames.items())
        assert set(self._open_ids) == {i for i, f in self.frames.items() if not f.closed}
        persistent = self._persistent_root
        expected = dict(persistent_bytes=footprint(persistent),
                        persistent_tensor_bytes=tensor_storage_bytes(persistent),
                        persistent_cuda_bytes=tensor_storage_bytes(persistent, 'cuda'),
                        cache_working_bytes=footprint(self._working_root)-footprint(self._cache_root),
                        offloaded_bytes=footprint(self.offloaded_frames) if self.offload_enabled else 0,
                        offloaded_tensor_bytes=tensor_storage_bytes(self.offloaded_frames))
        assert not (self.frames.keys() & self.offloaded_frames.keys())
        assert self._offload_ledger.cuda_bytes == 0
        for name, value in expected.items():
            if stats[name] != value:
                raise AssertionError(f'{name}: ledger={stats[name]}, full scan={value}')
        return stats
