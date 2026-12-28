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
