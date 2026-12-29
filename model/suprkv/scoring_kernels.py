"""CUDA segment scoring and stable, batched headwise partitioning.

Imported lazily. The reference implementations remain in segments/cache.
No full QK logits or FP32 copy of the segment's keys is written to memory.
"""
from contextlib import nullcontext

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['N', 'D', 'SH', 'ST', 'SD'])
def _frame_query_mean(Q, OUT, N, D, SH, ST, SD, BT: tl.constexpr, BD: tl.constexpr):
    head, block = tl.program_id(0), tl.program_id(1)
    d = block * BD + tl.arange(0, BD)
    total = tl.full((BD,), 0., tl.float32)
    for start in range(tl.cdiv(N, BT)):
        t = start * BT + tl.arange(0, BT)
        q = tl.load(Q + head * SH + t[:, None] * ST + d[None, :] * SD,
                    (t[:, None] < N) & (d[None, :] < D), 0).to(tl.float32)
        total += tl.sum(q, 0)
    # Nonfinite inputs propagate to the existing segment-commit validation.
    # Do not add a host synchronization to every encoded frame and layer.
    tl.store(OUT + head * D + d, total / N, d < D)


def frame_query_mean(query):
    """Fuse cast and token reduction, without materializing FP32 [H, N, D]."""
    heads, tokens, dim = query.shape
    out = torch.empty((heads, dim), dtype=torch.float32, device=query.device)
    context = torch.cuda.device(query.device) if query.is_cuda else nullcontext()
    with context:
        _frame_query_mean[(heads, triton.cdiv(dim, 16))](
            query, out, tokens, dim, *query.stride(), min(256, triton.next_power_of_2(tokens)), 16,
            enable_fp_fusion=False)
    return out


@triton.jit(do_not_specialize=['N', 'D', 'SH', 'ST', 'SD'])
def _frame_query_stats(Q, OUT_MEAN, OUT_VAR, N, D, SH, ST, SD, BT: tl.constexpr, BD: tl.constexpr):
    head, block = tl.program_id(0), tl.program_id(1)
    d = block * BD + tl.arange(0, BD)
    d_mask = d < D
    # Shift by token-0 per channel so large constant Qwen2 Q-projection biases cancel before squaring.
    q_ref = tl.load(Q + head * SH + d * SD, d_mask & (N > 0), 0).to(tl.float32)
    dq_sum = tl.full((BD,), 0., tl.float32)
    dq_sq_sum = tl.full((BD,), 0., tl.float32)
    for start in range(tl.cdiv(N, BT)):
        t = start * BT + tl.arange(0, BT)
        mask = (t[:, None] < N) & d_mask[None, :]
        q = tl.load(Q + head * SH + t[:, None] * ST + d[None, :] * SD, mask, 0).to(tl.float32)
        dq = tl.where(mask, q - q_ref[None, :], 0.0)
        dq_sum += tl.sum(dq, 0)
        dq_sq_sum += tl.sum(dq * dq, 0)
    nf = tl.maximum(N.to(tl.float32), 1.0)
    dq_mean = dq_sum / nf
    mean = q_ref + dq_mean
    var = tl.maximum(dq_sq_sum / nf - dq_mean * dq_mean, 0.0)
    # Propagate nonfinite inputs cleanly into mean/var so commit validation catches NaN/Inf.
    nonfin = (q_ref != q_ref) | (tl.abs(q_ref) == float('inf')) | (dq_sum != dq_sum) | (dq_sq_sum != dq_sq_sum)
    nan_v = tl.full((BD,), float('nan'), tl.float32)
    tl.store(OUT_MEAN + head * D + d, tl.where(nonfin, nan_v, mean), d_mask)
    tl.store(OUT_VAR + head * D + d, tl.where(nonfin, nan_v, var), d_mask)


def frame_query_stats(query):
    """Single-pass FP32 pre-RoPE query mean and variance: [Q heads, tokens, D] -> [2, Q heads, D]."""
    heads, tokens, dim = query.shape
    out = torch.empty((2, heads, dim), dtype=torch.float32, device=query.device)
    context = torch.cuda.device(query.device) if query.is_cuda else nullcontext()
    with context:
        _frame_query_stats[(heads, triton.cdiv(dim, 16))](
            query, out[0], out[1], tokens, dim, *query.stride(),
            min(256, triton.next_power_of_2(tokens)), 16,
            enable_fp_fusion=False)
    return out


@triton.jit(do_not_specialize=['F', 'N'])
def _score(Q, K, OUT, ERROR, F, N, H: tl.constexpr, G: tl.constexpr,
           D: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
           FRAME_LOCAL: tl.constexpr):
    block, h, frame = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = block * BN + tl.arange(0, BN)
    d = tl.arange(0, BD)
    # K is [key frame, KV head, token, channel], in its original dtype.
    k = tl.load(K + ((frame * H + h) * N + t[None, :]) * D + d[:, None],
                (t[None, :] < N) & (d[:, None] < D), 0).to(tl.float32)
    invalid = tl.sum(tl.sum((tl.abs(k) == float('inf')) | (k != k), 0), 0) > 0
    total = tl.full((BN,), 0., tl.float32)
    for g in range(G):
        if FRAME_LOCAL:
            q = tl.load(Q + ((frame * H + h) * G + g) * D + d, d < D, 0)
            invalid |= tl.sum((tl.abs(q) == float('inf')) | (q != q), 0) > 0
            total += tl.sum(q[:, None] * k, 0) / tl.sqrt(float(D))
        else:
            frame_sum = tl.full((BN,), 0., tl.float32)
            for start in range(tl.cdiv(F, BQ)):
                f = start * BQ + tl.arange(0, BQ)
                q = tl.load(Q + ((f[:, None] * H + h) * G + g) * D + d[None, :],
                            (f[:, None] < F) & (d[None, :] < D), 0)
                invalid |= tl.sum(tl.sum((tl.abs(q) == float('inf')) | (q != q), 0), 0) > 0
                # Keep every frame query/GQA head separate until AFTER its dot.
                logits = tl.dot(q, k, input_precision='ieee') / tl.sqrt(float(D))
                frame_sum += tl.sum(tl.where(f[:, None] < F, logits, 0.), 0)
            total += frame_sum / F
    scores = total / G
    invalid |= tl.sum(((tl.abs(scores) == float('inf')) | (scores != scores)) & (t < N), 0) > 0
    if invalid:
        tl.atomic_or(ERROR, 1)
    tl.store(OUT + (frame * H + h) * N + t, scores, t < N)


@triton.jit(do_not_specialize=['N'])
def _partition(SCORES, RANKS, COUNTS, N, H: tl.constexpr, B: tl.constexpr):
    frame, h = tl.program_id(0), tl.program_id(1)
    t = tl.arange(0, B)
    row = frame * H + h
    scores = tl.load(SCORES + row * N + t, t < N, 0.)
    mean = tl.sum(scores, 0) / N
    # FP32 mean of constant/near-constant scores can round above max(scores);
    # clamping to max preserves exact-arithmetic nonemptiness of every head.
    max_score = tl.max(tl.where(t < N, scores, -float('inf')), 0)
    high = (t < N) & (scores >= tl.minimum(mean, max_score))
    prefix = tl.cumsum(high.to(tl.int32), 0)
    # Nonnegative ranks address high; -(rank + 1) addresses low.
    rank = tl.where(high, prefix - 1, -(t - prefix + 1))
    tl.store(RANKS + row * N + t, rank, t < N)
    invalid = tl.sum(((scores != scores) | (tl.abs(scores) == float('inf'))) & (t < N), 0) > 0
    tl.store(COUNTS + row, tl.where(invalid, -1, tl.sum(high.to(tl.int32), 0)))


@triton.jit(do_not_specialize=['N'])
def _scatter(DESC, RANKS, N, H: tl.constexpr, D: tl.constexpr,
             DTYPE: tl.constexpr, B: tl.constexpr):
    frame = tl.program_id(1)
    desc = DESC + frame * (9 + 2 * H)
    i = tl.program_id(0) * B + tl.arange(0, B)
    row, d = i // D, i % D
    h, t = row // N, row % N
    valid = row < H * N
    rank = tl.load(RANKS + frame * H * N + row, valid, 0)
    high = rank >= 0
    offset = tl.load(desc + 9 + tl.where(high, h, H + h), valid, 0)
    target = offset + tl.where(high, rank, -rank - 1)
    k = tl.load(tl.load(desc).to(tl.pointer_type(DTYPE)) + i, valid, 0)
    v = tl.load(tl.load(desc + 1).to(tl.pointer_type(DTYPE)) + i, valid, 0)
    kp = tl.where(high, tl.load(desc + 3), tl.load(desc + 6)).to(tl.pointer_type(DTYPE))
    vp = tl.where(high, tl.load(desc + 4), tl.load(desc + 7)).to(tl.pointer_type(DTYPE))
    tl.store(kp + target * D + d, k, valid)
    tl.store(vp + target * D + d, v, valid)
    src_ip = tl.load(desc + 2)
    ids = tl.where(src_ip != 0, tl.load(src_ip.to(tl.pointer_type(tl.int32)) + t, valid & (d == 0) & (src_ip != 0), 0), t)
    ip = tl.where(high, tl.load(desc + 5), tl.load(desc + 8)).to(tl.pointer_type(tl.int32))
    tl.store(ip + target, ids, valid & (d == 0))


def frame_query_scores(query, keys, *, frame_local=False):
    """Validated, same-shaped keys; return FP32 [frames, heads, tokens]."""
    frames, (heads, tokens, dim) = len(keys), keys[0].shape
    query = query.to(device=keys[0].device, dtype=torch.float32).contiguous()
    keys = torch.stack(keys)
    scores = torch.empty((frames, heads, tokens), device=keys.device, dtype=torch.float32)
    error = torch.zeros((), device=keys.device, dtype=torch.int32)
    context = torch.cuda.device(keys.device) if keys.is_cuda else nullcontext()
    with context:
        _score[(triton.cdiv(tokens, 32), heads, frames)](
            query, keys, scores, error, frames, tokens, heads, query.shape[1] // heads,
            dim, 32, 32, max(32, triton.next_power_of_2(dim)), frame_local,
            enable_fp_fusion=False, num_warps=4, num_stages=1)
    if error.item():
        raise ValueError('Nonfinite frame Q/K or attention scores')
    return scores


def partition_frames(entries, scores):
    """One counts readback and one scatter launch for every frame in a layer.

    Each output region owns exact-sized storage, so dropping a low region or
    evicting one frame really releases its payload even while others survive.
    """
    frames, heads, tokens = scores.shape
    dim, device, dtype = entries[0].high_k.shape[-1], scores.device, entries[0].high_k.dtype
    scores = scores.contiguous()
    ranks = torch.empty(scores.shape, dtype=torch.int32, device=device)
    counts = torch.empty((frames, heads), dtype=torch.int32, device=device)
    context = torch.cuda.device(device) if scores.is_cuda else nullcontext()
    with context:
        _partition[(frames, heads)](scores, ranks, counts, tokens, heads, triton.next_power_of_2(tokens))
    host_counts = counts.tolist()  # Single readback for the entire layer.
    if any(n < 0 for row in host_counts for n in row):
        raise ValueError('Nonfinite frame attention scores')
    outputs, descriptors = [], []
    for entry, row in zip(entries, host_counts):
        high_offsets, low_offsets = [0], [0]
        for n in row:
            high_offsets.append(high_offsets[-1] + n)
            low_offsets.append(low_offsets[-1] + tokens - n)
        hk = torch.empty((high_offsets[-1], dim), dtype=dtype, device=device)
        hv = torch.empty_like(hk)
        hi = torch.empty(high_offsets[-1], dtype=torch.int32, device=device)
        lk = torch.empty((low_offsets[-1], dim), dtype=dtype, device=device)
        lv = torch.empty_like(lk)
        li = torch.empty(low_offsets[-1], dtype=torch.int32, device=device)
        descriptors.append([x.data_ptr() for x in
                            (entry.high_k, entry.high_v, entry.high_indices, hk, hv, hi, lk, lv, li)]
                           + high_offsets[:-1] + low_offsets[:-1])
        outputs.append(dict(high_k=hk, high_v=hv, high_indices=hi,
                            low_k=lk, low_v=lv, low_indices=li,
                            high_offsets=tuple(high_offsets), low_offsets=tuple(low_offsets)))
    desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
    scalar_type = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
    context = torch.cuda.device(device) if scores.is_cuda else nullcontext()
    with context:
        _scatter[(triton.cdiv(heads * tokens * dim, 256), frames)](
            desc, ranks, tokens, heads, dim, scalar_type, 256)
    return outputs


def score_and_partition_frame_local(queries, keys, entries, *, num_frames=0):
    """Score and partition all (layer, frame) items with one host synchronization.

    `entries` items may be either `LayerFrame` objects or `(high_k, high_v)` tensor pairs
    (identity `0..tokens-1` indices without allocating per-layer `arange`).
    When `num_frames > 0` (entries ordered layer-major `[layer * num_frames + f_idx]`),
    all layers of the same frame share one contiguous low-partition buffer (3 allocations
    per frame instead of `3 * num_layers`) since all layers of a frame drop `low_*` together.
    """
    count = len(keys)
    heads, tokens, dim = keys[0].shape
    device = keys[0].device
    first_e = entries[0]
    is_raw_pairs = isinstance(first_e, tuple)
    dtype = first_e[0].dtype if is_raw_pairs else first_e.high_k.dtype
    q_batch = torch.stack(queries).to(device=device, dtype=torch.float32).contiguous()
    k_batch = torch.stack(keys)
    scores = torch.empty((count, heads, tokens), device=device, dtype=torch.float32)
    ranks = torch.empty((count, heads, tokens), device=device, dtype=torch.int32)
    # Pack per-(item, head) counts and the scoring error flag into one readback buffer.
    status = torch.zeros(count * heads + 1, device=device, dtype=torch.int32)
    counts = status[:count * heads].view(count, heads)
    error = status[count * heads:]
    context = torch.cuda.device(device) if k_batch.is_cuda else nullcontext()
    with context:
        _score[(triton.cdiv(tokens, 32), heads, count)](
            q_batch, k_batch, scores, error, count, tokens, heads, q_batch.shape[1] // heads,
            dim, 32, 32, max(32, triton.next_power_of_2(dim)), True,
            enable_fp_fusion=False, num_warps=4, num_stages=1)
        _partition[(count, heads)](scores, ranks, counts, tokens, heads, triton.next_power_of_2(tokens))
    host_status = status.tolist()  # Single readback across all layers and frames.
    if host_status[-1] or any(n < 0 for n in host_status[:-1]):
        raise ValueError('Nonfinite frame Q/K or attention scores')

    # Precompute offsets and optionally pack per-frame low partitions into 3 shared buffers per frame.
    high_offs_list = []
    low_offs_list = []
    for idx in range(count):
        row = host_status[idx * heads:(idx + 1) * heads]
        ho, lo = [0], [0]
        for n in row:
            ho.append(ho[-1] + n)
            lo.append(lo[-1] + tokens - n)
        high_offs_list.append(ho)
        low_offs_list.append(lo)

    pack_low = num_frames > 0 and count % num_frames == 0
    if pack_low:
        frame_low_totals = [0] * num_frames
        for idx, lo in enumerate(low_offs_list):
            frame_low_totals[idx % num_frames] += lo[-1]
        frame_low_bufs = [
            (
                torch.empty((tot, dim), dtype=dtype, device=device),
                torch.empty((tot, dim), dtype=dtype, device=device),
                torch.empty(tot, dtype=torch.int32, device=device),
            )
            for tot in frame_low_totals
        ]
        frame_low_cursors = [0] * num_frames

    outputs, descriptors = [], []
    for idx, entry in enumerate(entries):
        high_offsets = high_offs_list[idx]
        low_offsets = low_offs_list[idx]
        hk = torch.empty((high_offsets[-1], dim), dtype=dtype, device=device)
        hv = torch.empty_like(hk)
        hi = torch.empty(high_offsets[-1], dtype=torch.int32, device=device)
        ln = low_offsets[-1]
        if pack_low:
            f_idx = idx % num_frames
            cur = frame_low_cursors[f_idx]
            frame_low_cursors[f_idx] = cur + ln
            blk_k, blk_v, blk_i = frame_low_bufs[f_idx]
            lk = blk_k[cur:cur + ln]
            lv = blk_v[cur:cur + ln]
            li = blk_i[cur:cur + ln]
        else:
            lk = torch.empty((ln, dim), dtype=dtype, device=device)
            lv = torch.empty_like(lk)
            li = torch.empty(ln, dtype=torch.int32, device=device)
        if is_raw_pairs:
            src_k, src_v = entry
            src_i_ptr = 0
        else:
            src_k, src_v = entry.high_k, entry.high_v
            src_i_ptr = entry.high_indices.data_ptr()
        descriptors.append([
            src_k.data_ptr(), src_v.data_ptr(), src_i_ptr,
            hk.data_ptr(), hv.data_ptr(), hi.data_ptr(),
            lk.data_ptr(), lv.data_ptr(), li.data_ptr(),
        ] + high_offsets[:-1] + low_offsets[:-1])
        outputs.append(dict(high_k=hk, high_v=hv, high_indices=hi,
                            low_k=lk, low_v=lv, low_indices=li,
                            high_offsets=tuple(high_offsets), low_offsets=tuple(low_offsets)))
    desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
    scalar_type = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
    with context:
        _scatter[(triton.cdiv(heads * tokens * dim, 256), count)](
            desc, ranks, tokens, heads, dim, scalar_type, 256)
    return outputs


@triton.jit(do_not_specialize=['N'])
def _score_info_nucleus(Q_MEAN, Q_VAR, K, V_PTRS, LOGITS, PSI_OUT, Y_NORM_OUT, ERROR,
                        N, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                        VDTYPE: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                        CUMULANT_CAP: tl.constexpr):
    h, item = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, BD)
    d_mask = d < D
    nf = tl.maximum(N.to(tl.float32), 1.0)

    # Collapse GQA query mean & variance linearly across G heads in registers.
    q_hat = tl.zeros((BD,), tl.float32)
    q_var_hat = tl.zeros((BD,), tl.float32)
    for g in range(G):
        q_idx = ((item * H + h) * G + g) * D + d
        qm = tl.load(Q_MEAN + q_idx, d_mask, 0.0)
        qv = tl.load(Q_VAR + q_idx, d_mask, 0.0)
        q_hat += qm
        q_var_hat += qv
    q_hat = q_hat / float(G)
    q_var_hat = tl.maximum(q_var_hat / float(G), 0.0)
    invalid = (tl.sum(((tl.abs(q_hat) == float('inf')) | (q_hat != q_hat)
                       | (tl.abs(q_var_hat) == float('inf')) | (q_var_hat != q_var_hat)) & d_mask, 0) > 0)

    k_base = K + (item * H + h) * N * D
    v_base = tl.load(V_PTRS + item).to(tl.pointer_type(VDTYPE)) + h * N * D

    # Pass 1: exact shifted mean pre-RoPE key per channel to remove DC channel bias.
    k_ref = tl.load(k_base + d, d_mask & (N > 0), 0.0).to(tl.float32)
    dk_sum = tl.zeros((BD,), tl.float32)
    for start in range(0, N, BN):
        t = start + tl.arange(0, BN)
        mask = (t[:, None] < N) & d_mask[None, :]
        k = tl.load(k_base + t[:, None] * D + d[None, :], mask, 0.0).to(tl.float32)
        invalid |= tl.sum(tl.sum(((tl.abs(k) == float('inf')) | (k != k)) & mask, 0), 0) > 0
        dk_sum += tl.sum(tl.where(mask, k - k_ref[None, :], 0.0), 0)
    k_mean = k_ref + dk_sum / nf

    # Pass 2: compute 2nd-order cumulant logits and their variance for Jaynes canonical temperature max(std, 1).
    inv_sqrt_d = 1.0 / tl.sqrt(float(D))
    inv_2d = 0.5 / float(D)
    row_tok_base = (item * H + h) * N
    l_sum = 0.0
    l_sq_sum = 0.0

    for start in range(0, N, BN):
        t = start + tl.arange(0, BN)
        t_mask = t < N
        mask = t_mask[:, None] & d_mask[None, :]
        k = tl.load(k_base + t[:, None] * D + d[None, :], mask, 0.0).to(tl.float32)
        dk = tl.where(mask, k - k_mean[None, :], 0.0)
        lin = tl.sum(dk * q_hat[None, :], 1) * inv_sqrt_d
        quad = tl.minimum(tl.sum(dk * dk * q_var_hat[None, :], 1) * inv_2d, CUMULANT_CAP)
        raw_l = tl.where(t_mask, lin + quad, 0.0)
        l_sum += tl.sum(raw_l, 0)
        l_sq_sum += tl.sum(raw_l * raw_l, 0)
        tl.store(LOGITS + row_tok_base + t, tl.where(t_mask, raw_l, -float('inf')), t_mask)

    l_mean = l_sum / nf
    l_std = tl.sqrt(tl.maximum(l_sq_sum / nf - l_mean * l_mean, 0.0))
    inv_temp = 1.0 / tl.maximum(l_std, 1.0)

    # Pass 2b: online softmax over canonical tempered logits + expected value y_f = sum_t pi_t v_t.
    m_i = -float('inf')
    l_i = 0.0
    y_acc = tl.zeros((BD,), tl.float32)
    for start in range(0, N, BN):
        t = start + tl.arange(0, BN)
        t_mask = t < N
        mask = t_mask[:, None] & d_mask[None, :]
        raw_l = tl.load(LOGITS + row_tok_base + t, t_mask, -float('inf'))
        logit = tl.where(t_mask, raw_l * inv_temp, -float('inf'))
        tl.store(LOGITS + row_tok_base + t, logit, t_mask)
        v = tl.load(v_base + t[:, None] * D + d[None, :], mask, 0.0).to(tl.float32)
        invalid |= tl.sum(tl.sum(((tl.abs(v) == float('inf')) | (v != v)) & mask, 0), 0) > 0

        blk_max = tl.max(logit, 0)
        m_new = tl.maximum(m_i, blk_max)
        alpha = tl.where(m_i == -float('inf'), 0.0, tl.exp(m_i - m_new))
        w = tl.where(t_mask & (m_new > -float('inf')), tl.exp(logit - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(w, 0)
        y_acc = y_acc * alpha + tl.sum(w[:, None] * v, 0)
        m_i = m_new

    denom = tl.maximum(l_i, 1e-20)
    y_mean = y_acc / denom
    y_norm = tl.sqrt(tl.sum(tl.where(d_mask, y_mean * y_mean, 0.0), 0))
    tl.store(Y_NORM_OUT + item * H + h, y_norm)

    # Pass 3: functional value-innovation mass psi_t = pi_t * ||v_t - y_f||_2.
    for start in range(0, N, BN):
        t = start + tl.arange(0, BN)
        t_mask = t < N
        mask = t_mask[:, None] & d_mask[None, :]
        logit = tl.load(LOGITS + row_tok_base + t, t_mask, -float('inf'))
        v = tl.load(v_base + t[:, None] * D + d[None, :], mask, 0.0).to(tl.float32)
        pi = tl.where(t_mask & (m_i > -float('inf')), tl.exp(logit - m_i) / denom, 0.0)
        dv = tl.where(mask, v - y_mean[None, :], 0.0)
        psi = pi * tl.sqrt(tl.sum(dv * dv, 1))
        invalid |= tl.sum(((tl.abs(psi) == float('inf')) | (psi != psi)) & t_mask, 0) > 0
        tl.store(PSI_OUT + row_tok_base + t, psi, t_mask)

    if invalid:
        tl.atomic_or(ERROR, 1)


@triton.jit(do_not_specialize=['N', 'K_MIN', 'K_MAX'])
def _partition_info_nucleus(PSI, Y_NORMS, RANKS, COUNTS, N, K_MIN, K_MAX,
                            NUCLEUS_MASS, DISPERSION_TAU, H: tl.constexpr, B: tl.constexpr):
    item, h = tl.program_id(0), tl.program_id(1)
    t = tl.arange(0, B)
    t_mask = t < N
    row = item * H + h
    psi = tl.load(PSI + row * N + t, t_mask, 0.0)
    y_norm = tl.load(Y_NORMS + row)
    invalid = ((y_norm != y_norm) | (tl.abs(y_norm) == float('inf'))
               | (tl.sum(((psi != psi) | (tl.abs(psi) == float('inf')) | (psi < 0.0)) & t_mask, 0) > 0))

    z_v = tl.sum(tl.where(t_mask, psi, 0.0), 0)
    eta_v = z_v / (z_v + DISPERSION_TAU * tl.maximum(y_norm, 0.0) + 1e-12)
    target_mass = NUCLEUS_MASS * eta_v * z_v
    max_psi = tl.max(tl.where(t_mask, psi, 0.0), 0)

    lo = 0.0
    hi = max_psi
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        m_mask = t_mask & (psi >= mid)
        mass = tl.sum(tl.where(m_mask, psi, 0.0), 0)
        cnt = tl.sum(m_mask.to(tl.int32), 0)
        can_raise = ((mass >= target_mass) & (cnt >= K_MIN)) | (cnt > K_MAX)
        lo = tl.where(can_raise, mid, lo)
        hi = tl.where(can_raise, hi, mid)

    raw_high = t_mask & (psi >= lo)
    raw_cnt = tl.sum(raw_high.to(tl.int32), 0)
    strict_high = t_mask & (psi > hi)
    strict_cnt = tl.sum(strict_high.to(tl.int32), 0)
    tie_mask = raw_high & (~strict_high)
    tie_rank = tl.cumsum(tie_mask.to(tl.int32), 0)
    capped_high = strict_high | (tie_mask & (tie_rank <= tl.maximum(K_MAX - strict_cnt, 0)))
    high = tl.where(max_psi <= 0.0, t < K_MIN, tl.where(raw_cnt > K_MAX, capped_high, raw_high))

    prefix = tl.cumsum(high.to(tl.int32), 0)
    rank = tl.where(high, prefix - 1, -(t - prefix + 1))
    tl.store(RANKS + row * N + t, rank, t_mask)
    tl.store(COUNTS + row, tl.where(invalid, -1, tl.sum(high.to(tl.int32), 0)))


def score_and_partition_frame_info_local(queries, keys, entries, *, num_frames=0,
                                         nucleus_mass=0.78, dispersion_tau=0.05,
                                         min_keep_ratio=0.08, max_keep_ratio=0.75):
    """Fused Stage 1 Cumulant + Value-Innovation Information-Nucleus scoring and partitioning."""
    count = len(keys)
    heads, tokens, dim = keys[0].shape
    device = keys[0].device
    first_e = entries[0]
    is_raw_pairs = isinstance(first_e, tuple)
    dtype = first_e[0].dtype if is_raw_pairs else first_e.high_k.dtype

    q_stacked = torch.stack(queries).to(device=device, dtype=torch.float32)
    if q_stacked.ndim == 4 and q_stacked.shape[1] == 2:
        q_mean = q_stacked[:, 0].contiguous()
        q_var = q_stacked[:, 1].contiguous()
    elif q_stacked.ndim == 3:
        q_mean = q_stacked.contiguous()
        q_var = torch.zeros_like(q_mean)
    else:
        raise ValueError('Expected [2, Q_heads, D] or [Q_heads, D] frame query stats')

    k_batch = torch.stack(keys).contiguous()
    v_ptrs = torch.tensor(
        [(e[1] if is_raw_pairs else e.high_v).data_ptr() for e in entries],
        dtype=torch.int64, device=device,
    )
    logits_buf = torch.empty((count, heads, tokens), device=device, dtype=torch.float32)
    psi_scores = torch.empty((count, heads, tokens), device=device, dtype=torch.float32)
    y_norms = torch.empty((count, heads), device=device, dtype=torch.float32)
    ranks = torch.empty((count, heads, tokens), device=device, dtype=torch.int32)
    status = torch.zeros(count * heads + 1, device=device, dtype=torch.int32)
    counts = status[:count * heads].view(count, heads)
    error = status[count * heads:]

    k_min = max(1, min(tokens, int(tokens * float(min_keep_ratio))))
    k_max = max(k_min, min(tokens, int(tokens * float(max_keep_ratio))))
    v_scalar = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
    context = torch.cuda.device(device) if k_batch.is_cuda else nullcontext()
    with context:
        _score_info_nucleus[(heads, count)](
            q_mean, q_var, k_batch, v_ptrs, logits_buf, psi_scores, y_norms, error,
            tokens, heads, q_mean.shape[1] // heads, dim, v_scalar,
            min(64, max(16, triton.next_power_of_2(min(tokens, 64)))),
            max(16, triton.next_power_of_2(dim)), 4.0,
            enable_fp_fusion=False, num_warps=4, num_stages=1,
        )
        _partition_info_nucleus[(count, heads)](
            psi_scores, y_norms, ranks, counts, tokens, k_min, k_max,
            float(nucleus_mass), float(dispersion_tau), heads, triton.next_power_of_2(tokens),
            enable_fp_fusion=False,
        )
    del logits_buf, psi_scores, y_norms
    host_status = status.tolist()
    if host_status[-1] or any(n < 0 for n in host_status[:-1]):
        raise ValueError('Nonfinite frame Q/K/V or information-nucleus scores')

    high_offs_list = []
    low_offs_list = []
    for idx in range(count):
        row = host_status[idx * heads:(idx + 1) * heads]
        ho, row_lo = [0], [0]
        for n in row:
            ho.append(ho[-1] + n)
            row_lo.append(row_lo[-1] + tokens - n)
        high_offs_list.append(ho)
        low_offs_list.append(row_lo)

    pack_low = num_frames > 0 and count % num_frames == 0
    if pack_low:
        frame_low_totals = [0] * num_frames
        for idx, lo_row in enumerate(low_offs_list):
            frame_low_totals[idx % num_frames] += lo_row[-1]
        frame_low_bufs = [
            (
                torch.empty((tot, dim), dtype=dtype, device=device),
                torch.empty((tot, dim), dtype=dtype, device=device),
                torch.empty(tot, dtype=torch.int32, device=device),
            )
            for tot in frame_low_totals
        ]
        frame_low_cursors = [0] * num_frames

    outputs, descriptors = [], []
    for idx, entry in enumerate(entries):
        high_offsets = high_offs_list[idx]
        low_offsets = low_offs_list[idx]
        hk = torch.empty((high_offsets[-1], dim), dtype=dtype, device=device)
        hv = torch.empty_like(hk)
        hi = torch.empty(high_offsets[-1], dtype=torch.int32, device=device)
        ln = low_offsets[-1]
        if pack_low:
            f_idx = idx % num_frames
            cur = frame_low_cursors[f_idx]
            frame_low_cursors[f_idx] = cur + ln
            blk_k, blk_v, blk_i = frame_low_bufs[f_idx]
            lk = blk_k[cur:cur + ln]
            lv = blk_v[cur:cur + ln]
            li = blk_i[cur:cur + ln]
        else:
            lk = torch.empty((ln, dim), dtype=dtype, device=device)
            lv = torch.empty_like(lk)
            li = torch.empty(ln, dtype=torch.int32, device=device)
        if is_raw_pairs:
            src_k, src_v = entry
            src_i_ptr = 0
        else:
            src_k, src_v = entry.high_k, entry.high_v
            src_i_ptr = entry.high_indices.data_ptr()
        descriptors.append([
            src_k.data_ptr(), src_v.data_ptr(), src_i_ptr,
            hk.data_ptr(), hv.data_ptr(), hi.data_ptr(),
            lk.data_ptr(), lv.data_ptr(), li.data_ptr(),
        ] + high_offsets[:-1] + low_offsets[:-1])
        outputs.append(dict(high_k=hk, high_v=hv, high_indices=hi,
                            low_k=lk, low_v=lv, low_indices=li,
                            high_offsets=tuple(high_offsets), low_offsets=tuple(low_offsets)))
    desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
    scalar_type = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
    with context:
        _scatter[(triton.cdiv(heads * tokens * dim, 256), count)](
            desc, ranks, tokens, heads, dim, scalar_type, 256)
    return outputs
