"""Head-batched encoding using ReKV's online-softmax inner loop with GQA KV reuse."""
import math

import torch
import triton
import triton.language as tl

from model.rekv.attention.dot_production_attention import triton_impl as legacy
from model.rekv.attention.dot_production_attention.triton_impl import _attn_fwd_inner


@triton.jit
def _copy_segments(DESC, KOUT, VOUT, D: tl.constexpr, BT: tl.constexpr):
    row = DESC+tl.program_id(1)*8
    kp, vp = tl.load(row).to(KOUT.dtype), tl.load(row+1).to(VOUT.dtype)
    n, offset = tl.load(row+2), tl.load(row+3)
    kt, kd, vt, vd = tl.load(row+4), tl.load(row+5), tl.load(row+6), tl.load(row+7)
    t = tl.program_id(0)*BT+tl.arange(0, BT)
    d = tl.arange(0, D)
    k = tl.load(kp+t[:, None]*kt+d[None, :]*kd, t[:, None]<n, 0)
    v = tl.load(vp+t[:, None]*vt+d[None, :]*vd, t[:, None]<n, 0)
    out = (offset+t[:, None])*D+d[None, :]
    tl.store(KOUT+out, k, t[:, None]<n)
    tl.store(VOUT+out, v, t[:, None]<n)


@triton.jit(do_not_specialize=['N_HIST', 'M', 'KH', 'KT', 'KD', 'VH', 'VT', 'VD'])
def _copy_segments_and_cur(HIST_DESC, N_HIST, HEAD_DESC, K, V, KOUT, VOUT,
                           M, KH, KT, KD, VH, VT, VD, D: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(1)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    if pid < N_HIST:
        row = HIST_DESC + pid * 8
        kp, vp = tl.load(row).to(KOUT.dtype), tl.load(row + 1).to(VOUT.dtype)
        n, offset = tl.load(row + 2), tl.load(row + 3)
        kt, kd, vt, vd = tl.load(row + 4), tl.load(row + 5), tl.load(row + 6), tl.load(row + 7)
        mask = t[:, None] < n
        k = tl.load(kp + t[:, None] * kt + d[None, :] * kd, mask, 0)
        v = tl.load(vp + t[:, None] * vt + d[None, :] * vd, mask, 0)
        out = (offset + t[:, None]) * D + d[None, :]
        tl.store(KOUT + out, k, mask)
        tl.store(VOUT + out, v, mask)
    else:
        h = pid - N_HIST
        hrow = HEAD_DESC + h * 8
        past, base_offset = tl.load(hrow + 2), tl.load(hrow + 3)
        mask = t[:, None] < M
        k = tl.load(K + h * KH + t[:, None] * KT + d[None, :] * KD, mask, 0)
        v = tl.load(V + h * VH + t[:, None] * VT + d[None, :] * VD, mask, 0)
        out = (base_offset + past + t[:, None]) * D + d[None, :]
        tl.store(KOUT + out, k, mask)
        tl.store(VOUT + out, v, mask)


@triton.jit(do_not_specialize=['M'])
def _pack(DESC, K, V, KOUT, VOUT, M, D: tl.constexpr, BT: tl.constexpr):
    head = tl.program_id(1)
    row = DESC + head * 8
    kp, vp = tl.load(row), tl.load(row + 1)
    past, offset = tl.load(row + 2), tl.load(row + 3)
    kt, kd, vt, vd = tl.load(row + 4), tl.load(row + 5), tl.load(row + 6), tl.load(row + 7)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    history = t[:, None] < past
    tail = (t[:, None] >= past) & (t[:, None] < past + M)
    pk = tl.load(kp.to(K.dtype) + t[:, None] * kt + d[None, :] * kd, history, 0)
    pv = tl.load(vp.to(V.dtype) + t[:, None] * vt + d[None, :] * vd, history, 0)
    current = (head * M + t[:, None] - past) * D + d[None, :]
    ck, cv = tl.load(K + current, tail, 0), tl.load(V + current, tail, 0)
    destination = (offset + t[:, None]) * D + d[None, :]
    tl.store(KOUT + destination, tl.where(history, pk, ck), history | tail)
    tl.store(VOUT + destination, tl.where(history, pv, cv), history | tail)


@triton.jit(do_not_specialize=['M'])
def _attend(Q, K, V, DESC, OUT, M, sm_scale, G: tl.constexpr, D: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr):
    block, head = tl.program_id(0), tl.program_id(1)
    row = DESC + (head // G) * 8
    past, offset = tl.load(row + 2).to(tl.int32), tl.load(row + 3)
    total = past + M
    qp = tl.make_block_ptr(Q + head * M * D, (M, D), (D, 1), (block * BM, 0), (BM, D), (1, 0))
    kp = tl.make_block_ptr(K + offset * D, (D, total), (1, D), (0, 0), (D, BN), (0, 1))
    vp = tl.make_block_ptr(V + offset * D, (total, D), (D, 1), (0, 0), (BN, D), (1, 0))
    op = tl.make_block_ptr(OUT + head * M * D, (M, D), (D, 1), (block * BM, 0), (BM, D), (1, 0))
    q = tl.load(qp, boundary_check=(0, 1), padding_option='zero')
    acc = tl.zeros((BM, D), tl.float32)
    maximum = tl.full((BM,), float('-inf'), tl.float32)
    denominator = tl.full((BM,), 1., tl.float32)
    scale = sm_scale
    scale *= 1.4426950408889634
    # Sliding offset=past, window=total is exactly full-prefix causal attention.
    # The same tile order and accumulation as the per-head reference are used.
    acc, denominator, maximum = _attn_fwd_inner(
        acc, denominator, maximum, q, kp, vp, block, scale, total, past, total,
        BM, D, BN, True, False, False, False)
    acc = acc / denominator[:, None]
    tl.store(op, acc.to(OUT.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=['M'])
def _attend_gqa(Q, K, V, DESC, OUT, M, sm_scale, G: tl.constexpr, D: tl.constexpr,
                BM: tl.constexpr, BM_Q: tl.constexpr, BN: tl.constexpr):
    """GQA-grouped full-prefix causal attention: shares every K/V tile across all G query heads.

    Packs G query heads x BM_Q tokens into a single BM-row tile with exact tile
    order and arithmetic identical to `_attn_fwd_inner`, reducing K/V HBM traffic by Gx.
    """
    block_m, kv_head = tl.program_id(0), tl.program_id(1)
    row = DESC + kv_head * 8
    past, offset = tl.load(row + 2).to(tl.int32), tl.load(row + 3)
    total = past + M

    r = tl.arange(0, BM)
    g_local = r // BM_Q
    m_local = r % BM_Q
    q_head = kv_head * G + g_local
    q_tok = block_m * BM_Q + m_local
    q_valid = (g_local < G) & (q_tok < M)
    d = tl.arange(0, D)

    q_ptrs = Q + (q_head.to(tl.int64) * M + q_tok.to(tl.int64))[:, None] * D + d[None, :]
    q = tl.load(q_ptrs, q_valid[:, None], 0.0)

    kp = tl.make_block_ptr(K + offset * D, (D, total), (1, D), (0, 0), (D, BN), (0, 1))
    vp = tl.make_block_ptr(V + offset * D, (total, D), (D, 1), (0, 0), (BN, D), (1, 0))

    acc = tl.zeros((BM, D), tl.float32)
    m_i = tl.full((BM,), float('-inf'), tl.float32)
    l_i = tl.full((BM,), 1., tl.float32)
    qk_scale = sm_scale * 1.4426950408889634

    # Causal upper bound for this block of query tokens.
    hi = (((block_m + 1) * BM_Q - 1 + past + BN) // BN) * BN
    if hi > total:
        hi = total

    offs_n = tl.arange(0, BN)
    for start_n in range(0, hi, BN):
        start_n = tl.multiple_of(start_n, BN)
        k = tl.load(kp, boundary_check=(0, 1), padding_option='zero')
        qk = tl.zeros([BM, BN], dtype=tl.float32)
        qk += tl.dot(q, k)
        qk = qk * qk_scale
        n_pos = start_n + offs_n
        dist = q_tok[:, None] - n_pos[None, :] + past
        mask = (dist >= 0) & (dist < total)
        in_bounds = (n_pos < total)[None, :]
        qk = tl.where(mask, qk, float('-inf'))
        qk = tl.where(in_bounds, qk, float('-inf'))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk = qk - m_ij[:, None]
        p = tl.math.exp2(qk)
        p = tl.where(mask, p, 0.0)
        p = tl.where(in_bounds, p, 0.0)
        l_ij = tl.sum(p, 1)
        tmp = m_i - m_ij
        alpha_mask = (tmp != tmp)
        alpha = tl.math.exp2(tmp)
        alpha = tl.where(alpha_mask, 1., alpha)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v = tl.load(vp, boundary_check=(0, 1), padding_option='zero')
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_ij
        vp = tl.advance(vp, (BN, 0))
        kp = tl.advance(kp, (0, BN))

    acc = acc / l_i[:, None]
    out_ptrs = OUT + (q_head.to(tl.int64) * M + q_tok.to(tl.int64))[:, None] * D + d[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=q_valid[:, None])


def _launch_attend(query, packed_k, packed_v, desc, out, num_kv_heads):
    _, heads, count, dim = query.shape
    group = heads // num_kv_heads
    bm, bn = legacy._BLOCK_M, legacy._BLOCK_N
    stages = getattr(legacy, '_NUM_STAGES', 4)
    scale = 1.0 / math.sqrt(dim)

    g_pad = triton.next_power_of_2(group)
    # Use GQA-grouped kernel when multiple Q heads share each KV head and fit inside BM.
    use_gqa = group > 1 and g_pad <= 16 and bm >= g_pad * 4 and dim >= 16

    def run(block_m, block_n, num_stages):
        if use_gqa and block_m >= g_pad * 4:
            bm_q = block_m // g_pad
            _attend_gqa[(triton.cdiv(count, bm_q), num_kv_heads)](
                query, packed_k, packed_v, desc, out, count, scale,
                group, dim, block_m, bm_q, block_n,
                num_warps=4, num_stages=num_stages,
            )
        else:
            _attend[(triton.cdiv(count, block_m), heads)](
                query, packed_k, packed_v, desc, out, count, scale,
                group, dim, block_m, block_n,
                num_warps=4, num_stages=num_stages,
            )

    while True:
        try:
            run(bm, bn, stages)
            break
        except triton.OutOfResources:
            if stages > 2:
                stages = 2
                continue
            if bn <= 32:
                raise
            bn = bn // 2


def pack_and_attend(query, key, value, descriptors, tokens, longest, copies=None):
    _, heads, count, dim = query.shape
    desc = torch.tensor(descriptors, dtype=torch.int64, device=query.device)
    packed_k = torch.empty((tokens, dim), dtype=query.dtype, device=query.device)
    packed_v = torch.empty_like(packed_k)
    out = torch.empty_like(query)
    with torch.cuda.device(query.device):
        if copies is None:
            _pack[(triton.cdiv(longest, 32), len(descriptors))](desc, key, value, packed_k, packed_v, count, dim, 32)
        else:
            copy_desc = torch.tensor(copies, dtype=torch.int64, device=query.device)
            _copy_segments[(triton.cdiv(longest, 32), len(copies))](copy_desc, packed_k, packed_v, dim, 32)
        _launch_attend(query, packed_k, packed_v, desc, out, len(descriptors))
    return out


def pack_and_attend_cached(query, key, value, head_desc, hist_desc, num_hist, num_kv_heads, tokens, longest):
    """Zero-H2D-copy path using per-layer GPU descriptors cached by EncodingPrefix."""
    _, _, count, dim = query.shape
    packed_k = torch.empty((tokens, dim), dtype=query.dtype, device=query.device)
    packed_v = torch.empty_like(packed_k)
    out = torch.empty_like(query)
    with torch.cuda.device(query.device):
        _copy_segments_and_cur[(triton.cdiv(longest, 32), num_hist + num_kv_heads)](
            hist_desc, num_hist, head_desc, key, value, packed_k, packed_v,
            count, key.stride(1), key.stride(2), key.stride(3),
            value.stride(1), value.stride(2), value.stride(3), dim, 32,
        )
        _launch_attend(query, packed_k, packed_v, head_desc, out, num_kv_heads)
    return out
