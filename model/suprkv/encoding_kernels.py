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


@triton.jit(do_not_specialize=['M', 'SINK_LEN'])
def _attend(Q, K, V, DESC, OUT, SURPRISE_OUT, M, SINK_LEN, sm_scale, G: tl.constexpr, D: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, HAS_SURPRISE: tl.constexpr):
    block, head = tl.program_id(0), tl.program_id(1)
    kv_head = head // G
    row = DESC + kv_head * 8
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
    if not HAS_SURPRISE:
        # Sliding offset=past, window=total is exactly full-prefix causal attention.
        # The same tile order and accumulation as the per-head reference are used.
        acc, denominator, maximum = _attn_fwd_inner(
            acc, denominator, maximum, q, kp, vp, block, scale, total, past, total,
            BM, D, BN, True, False, False, False)
    else:
        q_tok = block * BM + tl.arange(0, BM)
        q_valid = q_tok < M
        sink_eff = tl.minimum(tl.maximum(SINK_LEN, 0), past)
        n_vid = past - sink_eff
        m_sink = tl.full((BM,), float('-inf'), tl.float32)
        l_sink = tl.full((BM,), 0., tl.float32)
        m_vid = tl.full((BM,), float('-inf'), tl.float32)
        l_vid = tl.full((BM,), 0., tl.float32)
        m_self = tl.full((BM,), float('-inf'), tl.float32)
        l_self = tl.full((BM,), 0., tl.float32)
        hi = (((block + 1) * BM - 1 + past + BN) // BN) * BN
        if hi > total:
            hi = total
        offs_n = tl.arange(0, BN)
        for start_n in range(0, hi, BN):
            start_n = tl.multiple_of(start_n, BN)
            k = tl.load(kp, boundary_check=(0, 1), padding_option='zero')
            qk = tl.zeros([BM, BN], dtype=tl.float32)
            qk += tl.dot(q, k)
            qk = qk * scale
            n_pos = start_n + offs_n
            dist = q_tok[:, None] - n_pos[None, :] + past
            mask = (dist >= 0) & (dist < total)
            in_bounds = (n_pos < total)[None, :]
            valid_ij = mask & in_bounds
            qk_masked = tl.where(valid_ij, qk, float('-inf'))
            if start_n < sink_eff:
                s_mask = (n_pos < sink_eff)[None, :] & valid_ij
                qk_s = tl.where(s_mask, qk_masked, float('-inf'))
                ms_ij = tl.maximum(m_sink, tl.max(qk_s, 1))
                ps = tl.where(s_mask & (ms_ij[:, None] > float('-inf')),
                              tl.math.exp2(qk_s - ms_ij[:, None]), 0.0)
                a_s = tl.where(m_sink == float('-inf'), 0.0, tl.math.exp2(m_sink - ms_ij))
                l_sink = l_sink * a_s + tl.sum(ps, 1)
                m_sink = ms_ij
            if start_n < past:
                if n_vid > 0:
                    if start_n + BN > sink_eff:
                        if (sink_eff > 0) | (start_n + BN > past):
                            v_mask = ((n_pos >= sink_eff) & (n_pos < past))[None, :] & valid_ij
                            qk_v = tl.where(v_mask, qk_masked, float('-inf'))
                            mv_ij = tl.maximum(m_vid, tl.max(qk_v, 1))
                            pv = tl.where(v_mask & (mv_ij[:, None] > float('-inf')),
                                          tl.math.exp2(qk_v - mv_ij[:, None]), 0.0)
                            a_v = tl.where(m_vid == float('-inf'), 0.0, tl.math.exp2(m_vid - mv_ij))
                            l_vid = l_vid * a_v + tl.sum(pv, 1)
                            m_vid = mv_ij
            if start_n + BN > past:
                c_mask = (n_pos >= past)[None, :] & valid_ij
                qk_c = tl.where(c_mask, qk_masked, float('-inf'))
                mc_ij = tl.maximum(m_self, tl.max(qk_c, 1))
                pc = tl.where(c_mask & (mc_ij[:, None] > float('-inf')),
                              tl.math.exp2(qk_c - mc_ij[:, None]), 0.0)
                a_c = tl.where(m_self == float('-inf'), 0.0, tl.math.exp2(m_self - mc_ij))
                l_self = l_self * a_c + tl.sum(pc, 1)
                m_self = mc_ij
            m_ij = tl.maximum(maximum, tl.max(qk_masked, 1))
            p = tl.where(valid_ij, tl.math.exp2(qk_masked - m_ij[:, None]), 0.0)
            l_ij = tl.sum(p, 1)
            tmp = maximum - m_ij
            alpha = tl.where(tmp != tmp, 1., tl.math.exp2(tmp))
            denominator = denominator * alpha + l_ij
            acc = acc * alpha[:, None]
            v = tl.load(vp, boundary_check=(0, 1), padding_option='zero')
            acc += tl.dot(p.to(v.dtype), v)
            maximum = m_ij
            if sink_eff == 0:
                if start_n + BN <= past:
                    m_vid = maximum
                    l_vid = denominator
            vp = tl.advance(vp, (BN, 0))
            kp = tl.advance(kp, (0, BN))

        ln2 = 0.6931471805599453
        has_sink = (sink_eff > 0) & (l_sink > 0.0) & (m_sink > float('-inf'))
        has_vid = (n_vid > 0) & (l_vid > 0.0) & (m_vid > float('-inf'))
        has_self = (l_self > 0.0) & (m_self > float('-inf'))
        log2_sink = tl.where(has_sink, m_sink + tl.math.log2(tl.maximum(l_sink, 1e-30)), float('-inf'))
        log2_vid = tl.where(has_vid, m_vid + tl.math.log2(tl.maximum(l_vid, 1e-30)), float('-inf'))
        log2_self = tl.where(has_self, m_self + tl.math.log2(tl.maximum(l_self, 1e-30)), float('-inf'))
        has_vis = has_vid | has_self
        m_vis = tl.where(has_vis, tl.maximum(log2_vid, log2_self), 0.0)
        vis_sum = (
            tl.where(has_vid, tl.math.exp2(tl.where(has_vid, log2_vid - m_vis, -100.0)), 0.0)
            + tl.where(has_self, tl.math.exp2(tl.where(has_self, log2_self - m_vis, -100.0)), 0.0)
        )
        log2_vis = tl.where(has_vis, m_vis + tl.math.log2(tl.maximum(vis_sum, 1e-30)), float('-inf'))
        diff_sv = tl.where(has_sink & has_vis, (log2_sink - log2_vis) * ln2, 0.0)
        e_abs = tl.math.exp(-tl.minimum(tl.abs(diff_sv), 80.0))
        p_vis_raw = tl.where(diff_sv > 0.0, e_abs / (1.0 + e_abs), 1.0 / (1.0 + e_abs))
        p_vis = tl.where(has_sink, tl.where(has_vis, p_vis_raw, 0.0), tl.where(has_vis, 1.0, 0.0))
        ratio = tl.maximum(n_vid.to(tl.float32), 1.0) / tl.maximum((q_tok + 1).to(tl.float32), 1.0)
        x_surp = tl.where(has_vid & has_self, (log2_self - log2_vid) * ln2 + tl.math.log(ratio), 0.0)
        s_vid_val = tl.maximum(x_surp, 0.0) + tl.math.log(1.0 + tl.math.exp(-tl.abs(x_surp)))
        s_vid = tl.where(has_vid & has_self, s_vid_val, ln2)
        s_row = tl.where(has_vis, p_vis * s_vid, ln2)
        contrib = tl.sum(tl.where(q_valid, s_row, 0.0), 0) / tl.maximum((G * M).to(tl.float32), 1.0)
        tl.atomic_add(SURPRISE_OUT + kv_head, contrib)
    acc = acc / denominator[:, None]
    tl.store(op, acc.to(OUT.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=['M', 'SINK_LEN'])
def _attend_gqa(Q, K, V, DESC, OUT, SURPRISE_OUT, M, SINK_LEN, sm_scale, G: tl.constexpr, D: tl.constexpr,
                BM: tl.constexpr, BM_Q: tl.constexpr, BN: tl.constexpr, HAS_SURPRISE: tl.constexpr):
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
    if HAS_SURPRISE:
        sink_eff = tl.minimum(tl.maximum(SINK_LEN, 0), past)
        n_vid = past - sink_eff
        m_sink = tl.full((BM,), float('-inf'), tl.float32)
        l_sink = tl.full((BM,), 0., tl.float32)
        m_vid = tl.full((BM,), float('-inf'), tl.float32)
        l_vid = tl.full((BM,), 0., tl.float32)
        m_self = tl.full((BM,), float('-inf'), tl.float32)
        l_self = tl.full((BM,), 0., tl.float32)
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
        valid_ij = mask & in_bounds
        qk = tl.where(mask, qk, float('-inf'))
        qk = tl.where(in_bounds, qk, float('-inf'))
        if HAS_SURPRISE:
            if start_n < sink_eff:
                s_mask = (n_pos < sink_eff)[None, :] & valid_ij
                qk_s = tl.where(s_mask, qk, float('-inf'))
                ms_ij = tl.maximum(m_sink, tl.max(qk_s, 1))
                ps = tl.where(s_mask & (ms_ij[:, None] > float('-inf')),
                              tl.math.exp2(qk_s - ms_ij[:, None]), 0.0)
                a_s = tl.where(m_sink == float('-inf'), 0.0, tl.math.exp2(m_sink - ms_ij))
                l_sink = l_sink * a_s + tl.sum(ps, 1)
                m_sink = ms_ij
            if start_n < past:
                if n_vid > 0:
                    if start_n + BN > sink_eff:
                        if (sink_eff > 0) | (start_n + BN > past):
                            v_mask = ((n_pos >= sink_eff) & (n_pos < past))[None, :] & valid_ij
                            qk_v = tl.where(v_mask, qk, float('-inf'))
                            mv_ij = tl.maximum(m_vid, tl.max(qk_v, 1))
                            pv = tl.where(v_mask & (mv_ij[:, None] > float('-inf')),
                                          tl.math.exp2(qk_v - mv_ij[:, None]), 0.0)
                            a_v = tl.where(m_vid == float('-inf'), 0.0, tl.math.exp2(m_vid - mv_ij))
                            l_vid = l_vid * a_v + tl.sum(pv, 1)
                            m_vid = mv_ij
            if start_n + BN > past:
                c_mask = (n_pos >= past)[None, :] & valid_ij
                qk_c = tl.where(c_mask, qk, float('-inf'))
                mc_ij = tl.maximum(m_self, tl.max(qk_c, 1))
                pc = tl.where(c_mask & (mc_ij[:, None] > float('-inf')),
                              tl.math.exp2(qk_c - mc_ij[:, None]), 0.0)
                a_c = tl.where(m_self == float('-inf'), 0.0, tl.math.exp2(m_self - mc_ij))
                l_self = l_self * a_c + tl.sum(pc, 1)
                m_self = mc_ij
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
        if HAS_SURPRISE:
            if sink_eff == 0:
                if start_n + BN <= past:
                    m_vid = m_i
                    l_vid = l_i
        vp = tl.advance(vp, (BN, 0))
        kp = tl.advance(kp, (0, BN))

    if HAS_SURPRISE:
        ln2 = 0.6931471805599453
        has_sink = (sink_eff > 0) & (l_sink > 0.0) & (m_sink > float('-inf'))
        has_vid = (n_vid > 0) & (l_vid > 0.0) & (m_vid > float('-inf'))
        has_self = (l_self > 0.0) & (m_self > float('-inf'))
        log2_sink = tl.where(has_sink, m_sink + tl.math.log2(tl.maximum(l_sink, 1e-30)), float('-inf'))
        log2_vid = tl.where(has_vid, m_vid + tl.math.log2(tl.maximum(l_vid, 1e-30)), float('-inf'))
        log2_self = tl.where(has_self, m_self + tl.math.log2(tl.maximum(l_self, 1e-30)), float('-inf'))
        has_vis = has_vid | has_self
        m_vis = tl.where(has_vis, tl.maximum(log2_vid, log2_self), 0.0)
        vis_sum = (
            tl.where(has_vid, tl.math.exp2(tl.where(has_vid, log2_vid - m_vis, -100.0)), 0.0)
            + tl.where(has_self, tl.math.exp2(tl.where(has_self, log2_self - m_vis, -100.0)), 0.0)
        )
        log2_vis = tl.where(has_vis, m_vis + tl.math.log2(tl.maximum(vis_sum, 1e-30)), float('-inf'))
        diff_sv = tl.where(has_sink & has_vis, (log2_sink - log2_vis) * ln2, 0.0)
        e_abs = tl.math.exp(-tl.minimum(tl.abs(diff_sv), 80.0))
        p_vis_raw = tl.where(diff_sv > 0.0, e_abs / (1.0 + e_abs), 1.0 / (1.0 + e_abs))
        p_vis = tl.where(has_sink, tl.where(has_vis, p_vis_raw, 0.0), tl.where(has_vis, 1.0, 0.0))
        ratio = tl.maximum(n_vid.to(tl.float32), 1.0) / tl.maximum((q_tok + 1).to(tl.float32), 1.0)
        x_surp = tl.where(has_vid & has_self, (log2_self - log2_vid) * ln2 + tl.math.log(ratio), 0.0)
        s_vid_val = tl.maximum(x_surp, 0.0) + tl.math.log(1.0 + tl.math.exp(-tl.abs(x_surp)))
        s_vid = tl.where(has_vid & has_self, s_vid_val, ln2)
        s_row = tl.where(has_vis, p_vis * s_vid, ln2)
        contrib = tl.sum(tl.where(q_valid, s_row, 0.0), 0) / tl.maximum((G * M).to(tl.float32), 1.0)
        tl.atomic_add(SURPRISE_OUT + kv_head, contrib)

    acc = acc / l_i[:, None]
    out_ptrs = OUT + (q_head.to(tl.int64) * M + q_tok.to(tl.int64))[:, None] * D + d[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=q_valid[:, None])


def _launch_attend(query, packed_k, packed_v, desc, out, num_kv_heads, surprise_out=None, *, sink_tokens=0):
    _, heads, count, dim = query.shape
    group = heads // num_kv_heads
    bm, bn = legacy._BLOCK_M, legacy._BLOCK_N
    stages = getattr(legacy, '_NUM_STAGES', 4)
    scale = 1.0 / math.sqrt(dim)
    has_surprise = surprise_out is not None
    s_ptr = surprise_out if has_surprise else out
    sink_len = max(0, int(sink_tokens))

    g_pad = triton.next_power_of_2(group)
    # Use GQA-grouped kernel when multiple Q heads share each KV head and fit inside BM.
    use_gqa = group > 1 and g_pad <= 16 and bm >= g_pad * 4 and dim >= 16

    def run(block_m, block_n, num_stages):
        if has_surprise:
            surprise_out.zero_()
        if use_gqa and block_m >= g_pad * 4:
            bm_q = block_m // g_pad
            _attend_gqa[(triton.cdiv(count, bm_q), num_kv_heads)](
                query, packed_k, packed_v, desc, out, s_ptr, count, sink_len, scale,
                group, dim, block_m, bm_q, block_n, has_surprise,
                num_warps=4, num_stages=num_stages,
            )
        else:
            _attend[(triton.cdiv(count, block_m), heads)](
                query, packed_k, packed_v, desc, out, s_ptr, count, sink_len, scale,
                group, dim, block_m, block_n, has_surprise,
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


def pack_and_attend(query, key, value, descriptors, tokens, longest, copies=None,
                    *, surprise_out=None, sink_tokens=0):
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
        _launch_attend(query, packed_k, packed_v, desc, out, len(descriptors),
                       surprise_out=surprise_out, sink_tokens=sink_tokens)
    return out


def pack_and_attend_cached(query, key, value, head_desc, hist_desc, num_hist, num_kv_heads, tokens, longest,
                           *, surprise_out=None, sink_tokens=0):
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
        _launch_attend(query, packed_k, packed_v, head_desc, out, num_kv_heads,
                       surprise_out=surprise_out, sink_tokens=sink_tokens)
    return out
