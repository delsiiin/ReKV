"""Multi-payload CUDA launches; each result retains independent storage."""
from dataclasses import replace
from collections import defaultdict

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .packed_kernels import _encode_group, _lower_codes
from .ragged_kernels import _read


@triton.jit
def _restore_batch(DESC, D: tl.constexpr, DTYPE: tl.constexpr, STEPS: tl.constexpr,
                   BT: tl.constexpr, BD: tl.constexpr):
    row = DESC+tl.program_id(1)*23
    kp, ks, kz = tl.load(row), tl.load(row+1), tl.load(row+2)
    vp, vs, vz = tl.load(row+3), tl.load(row+4), tl.load(row+5)
    ip, other = tl.load(row+6), tl.load(row+7)
    other_n, n = tl.load(row+8), tl.load(row+9)
    bits, group = tl.load(row+10), tl.load(row+11)
    kw, kg, vw, vg = tl.load(row+12), tl.load(row+13), tl.load(row+14), tl.load(row+15)
    kt, kd, vt, vd = tl.load(row+16), tl.load(row+17), tl.load(row+18), tl.load(row+19)
    kout = tl.load(row+20).to(tl.pointer_type(DTYPE))
    vout = tl.load(row+21).to(tl.pointer_type(DTYPE))
    iout = tl.load(row+22)
    t = tl.program_id(0)*BT+tl.arange(0, BT)
    d = tl.arange(0, BD)
    ids = tl.load(ip.to(tl.pointer_type(tl.int32))+t, t<n, 0)
    rank = t
    if other_n>0:
        lo = tl.full((BT,), 0, tl.int32)
        hi = lo+other_n.to(tl.int32)
        for _ in range(STEPS):
            mid = (lo+hi)//2
            other_id = tl.load(other.to(tl.pointer_type(tl.int32))+mid, (mid<other_n) & (t<n), 0x7fffffff)
            right = (lo<hi) & (other_id<ids)
            hi = tl.where((lo<hi) & ~right, mid, hi)
            lo = tl.where(right, mid+1, lo)
        rank += lo
    k = _read(kp, ks, kz, t[:, None], d[None, :], n, D, bits, group, kw, kg, kt, kd, True, DTYPE)
    v = _read(vp, vs, vz, t[:, None], d[None, :], n, D, bits, group, vw, vg, vt, vd, False, DTYPE)
    mask = (t[:, None]<n) & (d[None, :]<D)
    tl.store(kout+rank[:, None]*D+d[None, :], k, mask)
    tl.store(vout+rank[:, None]*D+d[None, :], v, mask)
    if iout!=0:
        tl.store(iout.to(tl.pointer_type(tl.int32))+rank, ids, t<n)


def restore_many(descriptors, device, dtype, dim):
    desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
    maximum = max(max(row[8:10]) for row in descriptors)
    scalar = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
    with torch.cuda.device(device):
        _restore_batch[(triton.cdiv(maximum, 16), len(descriptors))](desc, dim, scalar,
            maximum.bit_length(), 16, max(16, triton.next_power_of_2(dim)), enable_fp_fusion=False)


@triton.jit
def _restore_batch_rot(DESC, FREQ, D: tl.constexpr, HALF: tl.constexpr, DISTANCE,
                       DTYPE: tl.constexpr, STEPS: tl.constexpr,
                       BT: tl.constexpr, BD: tl.constexpr):
    row = DESC + tl.program_id(1) * 25
    kp, ks, kz = tl.load(row), tl.load(row + 1), tl.load(row + 2)
    vp, vs, vz = tl.load(row + 3), tl.load(row + 4), tl.load(row + 5)
    ip, other = tl.load(row + 6), tl.load(row + 7)
    other_n, n = tl.load(row + 8), tl.load(row + 9)
    bits, group = tl.load(row + 10), tl.load(row + 11)
    kw, kg, vw, vg = tl.load(row + 12), tl.load(row + 13), tl.load(row + 14), tl.load(row + 15)
    kt, kd, vt, vd = tl.load(row + 16), tl.load(row + 17), tl.load(row + 18), tl.load(row + 19)
    kout = tl.load(row + 20).to(tl.pointer_type(DTYPE))
    vout = tl.load(row + 21).to(tl.pointer_type(DTYPE))
    iout = tl.load(row + 22)
    rot_mode, rot_val = tl.load(row + 23), tl.load(row + 24)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    ids = tl.load(ip.to(tl.pointer_type(tl.int32)) + t, t < n, 0)
    rank = t
    if other_n > 0:
        lo = tl.full((BT,), 0, tl.int32)
        hi = lo + other_n.to(tl.int32)
        for _ in range(STEPS):
            mid = (lo + hi) // 2
            other_id = tl.load(other.to(tl.pointer_type(tl.int32)) + mid, (mid < other_n) & (t < n), 0x7fffffff)
            right = (lo < hi) & (other_id < ids)
            hi = tl.where((lo < hi) & ~right, mid, hi)
            lo = tl.where(right, mid + 1, lo)
        rank += lo
    k = _read(kp, ks, kz, t[:, None], d[None, :], n, D, bits, group, kw, kg, kt, kd, True, DTYPE)
    if rot_mode != 0:
        partner = tl.where(d < 2 * HALF, tl.where(d < HALF, d + HALF, d - HALF), d)
        other_k = _read(kp, ks, kz, t[:, None], partner[None, :], n, D, bits, group, kw, kg, kt, kd, True, DTYPE)
        freq = tl.load(FREQ + d % HALF, d < 2 * HALF, 0).to(tl.float32)
        delta = rot_val + tl.where(rot_mode == 1, tl.zeros((BT,), tl.int64), (rank - ids).to(tl.int64))
        angle = delta.to(tl.float32)[:, None] * DISTANCE * freq[None, :]
        rotated = k * libdevice.cos(angle) + tl.where(d[None, :] < HALF, -other_k, other_k) * libdevice.sin(angle)
        k = tl.where(d[None, :] < 2 * HALF, rotated, k)
    v = _read(vp, vs, vz, t[:, None], d[None, :], n, D, bits, group, vw, vg, vt, vd, False, DTYPE)
    mask = (t[:, None] < n) & (d[None, :] < D)
    tl.store(kout + rank[:, None] * D + d[None, :], k, mask)
    tl.store(vout + rank[:, None] * D + d[None, :], v, mask)
    if iout != 0:
        tl.store(iout.to(tl.pointer_type(tl.int32)) + rank, ids, t < n)


def restore_many_rotated(descriptors, device, dtype, dim, rope):
    desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
    maximum = max(max(row[8:10]) for row in descriptors)
    scalar = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
    freq = rope.inv_freq
    if freq.device != device:
        freq = freq.to(device)
    with torch.cuda.device(device):
        _restore_batch_rot[(triton.cdiv(maximum, 16), len(descriptors))](
            desc, freq, dim, freq.numel(), rope.distance_scale,
            scalar, maximum.bit_length(), 16, max(16, triton.next_power_of_2(dim)),
            enable_fp_fusion=False,
        )


@triton.jit
def _quantize_batch(DESC, ERROR, DTYPE: tl.constexpr, GROUP: tl.constexpr, BITS: tl.constexpr, BLOCK: tl.constexpr):
    job, task = tl.program_id(0), tl.program_id(1)
    desc = DESC + task*8
    xp = tl.load(desc).to(tl.pointer_type(DTYPE))
    p = tl.load(desc+1).to(tl.pointer_type(tl.int16))
    s = tl.load(desc+2).to(tl.pointer_type(tl.float32))
    z = tl.load(desc+3).to(tl.pointer_type(tl.float32))
    rows, length = tl.load(desc+4), tl.load(desc+5)
    sr, sc = tl.load(desc+6), tl.load(desc+7)
    groups = tl.cdiv(length, GROUP)
    if job < rows*groups:
        row, g = job//groups, job%groups
        i = tl.arange(0, BLOCK)
        col = g*GROUP+i
        valid = (i<GROUP) & (col<length)
        x = tl.load(xp+row*sr+col*sc, valid, 0).to(tl.float32)
        if tl.sum(((x!=x) | (tl.abs(x)==float('inf'))) & valid, 0)>0:
            tl.atomic_or(ERROR, 1)
        word, scale, offset = _encode_group(x, valid, BITS, BLOCK)
        PACK: tl.constexpr = 16 // BITS
        words = tl.cdiv(length, 8)*8 // PACK
        wi = tl.arange(0, BLOCK // PACK)
        wc = g*(GROUP // PACK)+wi
        tl.store(p+row*words+wc, word, (wi < GROUP // PACK) & (wc < words))
        tl.store(s+row*groups+g, scale)
        tl.store(z+row*groups+g, offset)


@triton.jit
def _shrink_batch(DESC, FROM_BITS: tl.constexpr, TO_BITS: tl.constexpr, BLOCK: tl.constexpr):
    desc = DESC+tl.program_id(1)*8
    p = tl.load(desc).to(tl.pointer_type(tl.int16))
    s = tl.load(desc+1).to(tl.pointer_type(tl.float32))
    out = tl.load(desc+2).to(tl.pointer_type(tl.int16))
    os = tl.load(desc+3).to(tl.pointer_type(tl.float32))
    words, params = tl.load(desc+4), tl.load(desc+5)
    src_o = tl.load(desc+6)
    dst_o = tl.load(desc+7)
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    lanes = tl.arange(0, 16//TO_BITS)
    indices = i[:, None]*(16//TO_BITS)+lanes[None, :]
    word = tl.load(p+indices//(16//FROM_BITS), i[:, None]<words, 0).to(tl.int32)
    code = (word >> ((16//FROM_BITS-1-indices%(16//FROM_BITS))*FROM_BITS)) & ((1<<FROM_BITS)-1)
    if FROM_BITS == 8 and TO_BITS == 2:
        code = _lower_codes(code, 4)
        code = _lower_codes(code, 2)
    else:
        code = _lower_codes(code, TO_BITS)
    result = tl.sum(code << ((16//TO_BITS-1-lanes[None, :])*TO_BITS), 1)
    tl.store(out+i, result, i<words)
    scale = tl.load(s+i, i<params, 0)
    if FROM_BITS == 8 and TO_BITS == 2:
        scale = (scale * 17.0) * 5.0
    else:
        scale = scale * (2**TO_BITS + 1)
    tl.store(os+i, scale, i<params)
    if src_o != 0:
        off = tl.load(src_o.to(tl.pointer_type(tl.float32))+i, i<params, 0)
        tl.store(dst_o.to(tl.pointer_type(tl.float32))+i, off, i<params)


def quantize_many(requests):
    from .batch_quantization import allocate_quantized
    results, groups = [], defaultdict(list)
    for value, offsets, group, axis in requests:
        result, descriptors = allocate_quantized(value, offsets, group, axis)
        results.append(result)
        groups[(value.device, value.dtype, group)].extend(descriptors)
    errors = {}
    for (device, dtype, group), descriptors in groups.items():
        if not descriptors:
            continue
        if device not in errors:
            errors[device] = torch.zeros((), dtype=torch.int32, device=device)
        desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
        jobs = max(row[4]*triton.cdiv(row[5], group) for row in descriptors)
        scalar = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
        with torch.cuda.device(device):
            _quantize_batch[(jobs, len(descriptors))](desc, errors[device], scalar, group, 8,
                                                      triton.next_power_of_2(group), enable_fp_fusion=False)
    # One readback per device for the entire event, instead of every K and V.
    if any(error.item() for error in errors.values()):
        raise ValueError('Expected nonempty finite [heads, tokens, channels] KV')
    return results


def shrink_many(payloads):
    from .quantization import CompactPackedKV
    results, groups = [], defaultdict(list)
    for p in payloads:
        data = torch.empty((*p.data.shape[:-1], p.data.shape[-1]//2), dtype=p.data.dtype, device=p.data.device)
        scale = torch.empty_like(p.scale)
        changes = dict(data=data, scale=scale, bits=p.bits//2)
        if isinstance(p, CompactPackedKV):
            changes['data_offsets'] = tuple(x//2 for x in p.data_offsets)
        results.append(replace(p, **changes))
        groups[(p.data.device, p.bits)].append((p.data.data_ptr(), p.scale.data_ptr(), data.data_ptr(),
                                              scale.data_ptr(), data.numel(), scale.numel(), 0, 0))
    for (device, bits), descriptors in groups.items():
        desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
        count = max(max(row[4:6]) for row in descriptors)
        with torch.cuda.device(device):
            _shrink_batch[(triton.cdiv(count, 128), len(descriptors))](desc, bits, bits // 2, 128)
    return results


@triton.jit
def _copy_i16_batch(DESC, BLOCK: tl.constexpr):
    desc = DESC + tl.program_id(1) * 3
    src = tl.load(desc).to(tl.pointer_type(tl.int16))
    dst = tl.load(desc + 1).to(tl.pointer_type(tl.int16))
    n = tl.load(desc + 2)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    tl.store(dst + i, tl.load(src + i, mask, 0), mask)


def _launch_bucketed_copy(device, descriptors):
    """Bucket slice copies by length to avoid 2D grid launch waste across tiny/large copies."""
    if not descriptors:
        return
    # Four coarse buckets keep launch count <= 4 while eliminating ~90% of empty blocks.
    buckets = ([], [], [], [])
    for item in descriptors:
        n = item[2]
        if n <= 256:
            buckets[0].append(item)
        elif n <= 1024:
            buckets[1].append(item)
        elif n <= 4096:
            buckets[2].append(item)
        else:
            buckets[3].append(item)
    with torch.cuda.device(device):
        for bucket in buckets:
            if not bucket:
                continue
            desc = torch.tensor(bucket, dtype=torch.int64, device=device)
            count = max(row[2] for row in bucket)
            _copy_i16_batch[(triton.cdiv(count, 256), len(bucket))](desc, 256)


def run_compact_head_updates(q_groups, s_groups, c_groups):
    """Execute direct-write quantization, shrinking, and slice copies in minimal Triton launches."""
    errors = {}
    for key, descriptors in q_groups.items():
        if not descriptors:
            continue
        if len(key) == 4:
            device, dtype, group, to_bits = key
        else:
            device, dtype, group = key
            to_bits = 8
        if device not in errors:
            errors[device] = torch.zeros((), dtype=torch.int32, device=device)
        scalar = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
        # Split 1-group and multi-group quant descriptors so small heads do not launch 2x empty blocks.
        small, large = [], []
        for row in descriptors:
            j = row[4] * triton.cdiv(row[5], group)
            (small if j <= 128 else large).append((row, j))
        with torch.cuda.device(device):
            for bucket in (small, large):
                if not bucket:
                    continue
                rows = [r for r, _ in bucket]
                jobs = max(j for _, j in bucket)
                desc = torch.tensor(rows, dtype=torch.int64, device=device)
                _quantize_batch[(jobs, len(rows))](desc, errors[device], scalar, group, to_bits,
                                                   triton.next_power_of_2(group), enable_fp_fusion=False)
    for key, descriptors in s_groups.items():
        if not descriptors:
            continue
        if len(key) == 3:
            device, from_bits, to_bits = key
        else:
            device, from_bits = key
            to_bits = from_bits // 2
        desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
        count = max(max(row[4:6]) for row in descriptors)
        with torch.cuda.device(device):
            _shrink_batch[(triton.cdiv(count, 128), len(descriptors))](desc, from_bits, to_bits, 128)
    for device, descriptors in c_groups.items():
        _launch_bucketed_copy(device, descriptors)
    if any(error.item() for error in errors.values()):
        raise ValueError('Expected nonempty finite [heads, tokens, channels] KV')


@triton.jit
def _r8_unpacked_batch(DESC, OUT, D: tl.constexpr, GROUP: tl.constexpr, DTYPE: tl.constexpr,
                       DEFAULT_R8: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    slot = tl.program_id(0)
    row = DESC + slot * 4
    kp = tl.load(row).to(tl.pointer_type(DTYPE))
    vp = tl.load(row + 1).to(tl.pointer_type(DTYPE))
    n = tl.load(row + 2)
    out_idx = tl.load(row + 3)

    d = tl.arange(0, BD)
    d_mask = d < D
    # Shift K by token-0 reference per channel so large constant DC biases cancel before squaring.
    k_ref = tl.load(kp + d, d_mask & (n > 0), 0.0).to(tl.float32)
    dk_sum = tl.zeros((BD,), dtype=tl.float32)
    dk_sq_sum = tl.zeros((BD,), dtype=tl.float32)
    hv_var_sum = 0.0
    ks_sq_sum = 0.0
    vs_sq_sum = 0.0

    n_k_groups_i = tl.maximum(tl.cdiv(n, GROUP), 1)
    for g_idx in range(0, n_k_groups_i):
        g_start = g_idx * GROUP
        g_end = tl.minimum(g_start + GROUP, n)
        g_len = tl.maximum(g_end - g_start, 0).to(tl.float32)
        k_max = tl.full((BD,), -float('inf'), tl.float32)
        k_min = tl.full((BD,), float('inf'), tl.float32)
        for sub in range(0, GROUP, BT):
            t = g_start + sub + tl.arange(0, BT)
            t_mask = t < g_end
            mask = t_mask[:, None] & d_mask[None, :]
            hk = tl.load(kp + t[:, None] * D + d[None, :], mask, 0.0).to(tl.float32)
            hv = tl.load(vp + t[:, None] * D + d[None, :], mask, 0.0).to(tl.float32)

            k_max = tl.maximum(k_max, tl.max(tl.where(mask, hk, -float('inf')), axis=0))
            k_min = tl.minimum(k_min, tl.min(tl.where(mask, hk, float('inf')), axis=0))
            dk = tl.where(mask, hk - k_ref[None, :], 0.0)
            dk_sum += tl.sum(dk, axis=0)
            dk_sq_sum += tl.sum(dk * dk, axis=0)

            v_mean = tl.sum(hv, axis=1) / D
            dv = tl.where(mask, hv - v_mean[:, None], 0.0)
            hv_var_sum += tl.sum(tl.sum(dv * dv, axis=1), axis=0)

            if GROUP >= D:
                v_max = tl.max(tl.where(mask, hv, -float('inf')), axis=1)
                v_min = tl.min(tl.where(mask, hv, float('inf')), axis=1)
                v_span = tl.minimum(tl.maximum(v_max - v_min, 1e-5) / 65535.0, 1e5)
                vs_sq_sum += tl.sum(tl.where(t_mask, v_span * v_span, 0.0), axis=0)
            else:
                for vg_start in range(0, D, GROUP):
                    vg_len = tl.minimum(GROUP, D - vg_start).to(tl.float32)
                    vg_mask = mask & (d[None, :] >= vg_start) & (d[None, :] < vg_start + GROUP)
                    v_max = tl.max(tl.where(vg_mask, hv, -float('inf')), axis=1)
                    v_min = tl.min(tl.where(vg_mask, hv, float('inf')), axis=1)
                    v_span = tl.minimum(tl.maximum(v_max - v_min, 1e-5) / 65535.0, 1e5)
                    vs_sq_sum += vg_len * tl.sum(tl.where(t_mask, v_span * v_span, 0.0), axis=0)

        k_span = tl.minimum(tl.maximum(k_max - k_min, 1e-5) / 65535.0, 1e5)
        ks_sq_sum += g_len * tl.sum(tl.where(d_mask, k_span * k_span, 0.0), axis=0)

    nf = tl.maximum(n.to(tl.float32), 1.0)
    denom = tl.maximum(nf * D, 1.0)
    ks_sq = ks_sq_sum / denom
    vs_sq = vs_sq_sum / nf if GROUP >= D else vs_sq_sum / denom

    dk_mean = dk_sum / nf
    k_var_ch = tl.maximum(dk_sq_sum / nf - dk_mean * dk_mean, 0.0)
    sigma_k = tl.sqrt(tl.sum(tl.where(d_mask, k_var_ch, 0.0), axis=0) / D)
    sigma_v = tl.sqrt(tl.maximum(hv_var_sum / denom, 0.0))

    d8_k = 257.0 * tl.sqrt(ks_sq)
    d8_v = 257.0 * tl.sqrt(vs_sq)
    sqrt12 = 3.4641016151377544
    k_deg = (sigma_k < 1e-6) & (d8_k <= 1e-7)
    v_deg = (sigma_v < 1e-6) & (d8_v <= 1e-7)
    r8_k = tl.where(k_deg, 0.0, d8_k / (sqrt12 * tl.maximum(sigma_k, 1e-12)))
    r8_v = tl.where(v_deg, 0.0, d8_v / (sqrt12 * tl.maximum(sigma_v, 1e-12)))
    r8 = tl.where(
        k_deg & v_deg, DEFAULT_R8,
        tl.where(k_deg, r8_v, tl.where(v_deg, r8_k, tl.sqrt(0.5 * (r8_k * r8_k + r8_v * r8_v)))),
    )
    is_fin = (r8 == r8) & (tl.abs(r8) != float('inf'))
    r8 = tl.where(is_fin, tl.minimum(tl.maximum(r8, 1e-6), 10.0), DEFAULT_R8)
    tl.store(OUT + out_idx, r8)


def compute_r8_unpacked_many(descriptors, out_flat, dim, dtype, default_r8, group_size=128):
    if not descriptors:
        return
    device = out_flat.device
    desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
    scalar = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
    bd = max(16, triton.next_power_of_2(dim))
    with torch.cuda.device(device):
        _r8_unpacked_batch[(len(descriptors),)](
            desc, out_flat, dim, int(group_size), scalar, float(default_r8), 32, bd, enable_fp_fusion=False,
        )


@triton.jit
def _r8_ib_unpacked_batch(DESC, Q_NORM_SQ, OUT_R8, OUT_V_VAR, OUT_V_MEAN,
                          D: tl.constexpr, GROUP: tl.constexpr, DTYPE: tl.constexpr,
                          DEFAULT_R8: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    """Single-pass Fisher-weighted r8 + intra-slot value variance + channel-mean value vector."""
    slot = tl.program_id(0)
    row = DESC + slot * 4
    kp = tl.load(row).to(tl.pointer_type(DTYPE))
    vp = tl.load(row + 1).to(tl.pointer_type(DTYPE))
    n = tl.load(row + 2)
    out_idx = tl.load(row + 3)

    d = tl.arange(0, BD)
    d_mask = d < D
    k_ref = tl.load(kp + d, d_mask & (n > 0), 0.0).to(tl.float32)
    v_ref = tl.load(vp + d, d_mask & (n > 0), 0.0).to(tl.float32)
    dk_sum = tl.zeros((BD,), dtype=tl.float32)
    dk_sq_sum = tl.zeros((BD,), dtype=tl.float32)
    dv_ch_sum = tl.zeros((BD,), dtype=tl.float32)
    dv_ch_sq_sum = tl.zeros((BD,), dtype=tl.float32)
    hv_var_sum = 0.0
    ks_sq_sum = 0.0
    vs_sq_sum = 0.0

    n_k_groups_i = tl.maximum(tl.cdiv(n, GROUP), 1)
    for g_idx in range(0, n_k_groups_i):
        g_start = g_idx * GROUP
        g_end = tl.minimum(g_start + GROUP, n)
        g_len = tl.maximum(g_end - g_start, 0).to(tl.float32)
        k_max = tl.full((BD,), -float('inf'), tl.float32)
        k_min = tl.full((BD,), float('inf'), tl.float32)
        for sub in range(0, GROUP, BT):
            t = g_start + sub + tl.arange(0, BT)
            t_mask = t < g_end
            mask = t_mask[:, None] & d_mask[None, :]
            hk = tl.load(kp + t[:, None] * D + d[None, :], mask, 0.0).to(tl.float32)
            hv = tl.load(vp + t[:, None] * D + d[None, :], mask, 0.0).to(tl.float32)

            k_max = tl.maximum(k_max, tl.max(tl.where(mask, hk, -float('inf')), axis=0))
            k_min = tl.minimum(k_min, tl.min(tl.where(mask, hk, float('inf')), axis=0))
            dk = tl.where(mask, hk - k_ref[None, :], 0.0)
            dk_sum += tl.sum(dk, axis=0)
            dk_sq_sum += tl.sum(dk * dk, axis=0)

            dv_c = tl.where(mask, hv - v_ref[None, :], 0.0)
            dv_ch_sum += tl.sum(dv_c, axis=0)
            dv_ch_sq_sum += tl.sum(dv_c * dv_c, axis=0)

            v_mean_tok = tl.sum(hv, axis=1) / D
            dv_tok = tl.where(mask, hv - v_mean_tok[:, None], 0.0)
            hv_var_sum += tl.sum(tl.sum(dv_tok * dv_tok, axis=1), axis=0)

            if GROUP >= D:
                v_max = tl.max(tl.where(mask, hv, -float('inf')), axis=1)
                v_min = tl.min(tl.where(mask, hv, float('inf')), axis=1)
                v_span = tl.minimum(tl.maximum(v_max - v_min, 1e-5) / 65535.0, 1e5)
                vs_sq_sum += tl.sum(tl.where(t_mask, v_span * v_span, 0.0), axis=0)
            else:
                for vg_start in range(0, D, GROUP):
                    vg_len = tl.minimum(GROUP, D - vg_start).to(tl.float32)
                    vg_mask = mask & (d[None, :] >= vg_start) & (d[None, :] < vg_start + GROUP)
                    v_max = tl.max(tl.where(vg_mask, hv, -float('inf')), axis=1)
                    v_min = tl.min(tl.where(vg_mask, hv, float('inf')), axis=1)
                    v_span = tl.minimum(tl.maximum(v_max - v_min, 1e-5) / 65535.0, 1e5)
                    vs_sq_sum += vg_len * tl.sum(tl.where(t_mask, v_span * v_span, 0.0), axis=0)

        k_span = tl.minimum(tl.maximum(k_max - k_min, 1e-5) / 65535.0, 1e5)
        ks_sq_sum += g_len * tl.sum(tl.where(d_mask, k_span * k_span, 0.0), axis=0)

    nf = tl.maximum(n.to(tl.float32), 1.0)
    denom = tl.maximum(nf * D, 1.0)
    ks_sq = ks_sq_sum / denom
    vs_sq = vs_sq_sum / nf if GROUP >= D else vs_sq_sum / denom

    dk_mean = dk_sum / nf
    k_var_ch = tl.maximum(dk_sq_sum / nf - dk_mean * dk_mean, 0.0)
    sigma_k_sq = tl.sum(tl.where(d_mask, k_var_ch, 0.0), axis=0) / D
    sigma_k = tl.sqrt(sigma_k_sq)
    sigma_v = tl.sqrt(tl.maximum(hv_var_sum / denom, 0.0))

    dv_ch_mean = dv_ch_sum / nf
    v_var_ch = tl.maximum(dv_ch_sq_sum / nf - dv_ch_mean * dv_ch_mean, 0.0)
    v_tok_var = tl.sum(tl.where(d_mask, v_var_ch, 0.0), axis=0) / D
    v_mean_vec = v_ref + dv_ch_mean
    tl.store(OUT_V_VAR + slot, v_tok_var)
    tl.store(OUT_V_MEAN + slot * D + d, v_mean_vec, d_mask)

    d8_k = 257.0 * tl.sqrt(ks_sq)
    d8_v = 257.0 * tl.sqrt(vs_sq)
    sqrt12 = 3.4641016151377544
    k_deg = (sigma_k < 1e-6) & (d8_k <= 1e-7)
    v_deg = (sigma_v < 1e-6) & (d8_v <= 1e-7)
    r8_k = tl.where(k_deg, 0.0, d8_k / (sqrt12 * tl.maximum(sigma_k, 1e-12)))
    r8_v = tl.where(v_deg, 0.0, d8_v / (sqrt12 * tl.maximum(sigma_v, 1e-12)))

    q_nsq = tl.load(Q_NORM_SQ + out_idx)
    q_nsq_eff = tl.where((q_nsq > 0.0) & (q_nsq == q_nsq) & (tl.abs(q_nsq) != float('inf')), q_nsq, float(D))
    chi_sq = tl.maximum(q_nsq_eff * sigma_k_sq / float(D), 0.0)
    w_k = chi_sq / (1.0 + chi_sq)
    w_v = 1.0 - w_k
    r8 = tl.where(
        k_deg & v_deg, DEFAULT_R8,
        tl.where(k_deg, r8_v, tl.where(v_deg, r8_k, tl.sqrt(w_k * r8_k * r8_k + w_v * r8_v * r8_v))),
    )
    is_fin = (r8 == r8) & (tl.abs(r8) != float('inf'))
    r8 = tl.where(is_fin, tl.minimum(tl.maximum(r8, 1e-6), 10.0), DEFAULT_R8)
    tl.store(OUT_R8 + out_idx, r8)


def compute_r8_ib_unpacked_many(descriptors, q_norm_sq_flat, out_r8_flat, dim, dtype, default_r8, group_size=128):
    """Return `(v_tok_var[num_descs], v_mean[num_descs, dim])` and write Fisher-weighted `r8` in place."""
    device = out_r8_flat.device
    num_descs = len(descriptors)
    v_tok_var = torch.empty((num_descs,), dtype=torch.float32, device=device)
    v_mean = torch.empty((num_descs, dim), dtype=torch.float32, device=device)
    if not descriptors:
        return v_tok_var, v_mean
    desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
    scalar = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype]
    bd = max(16, triton.next_power_of_2(dim))
    with torch.cuda.device(device):
        _r8_ib_unpacked_batch[(num_descs,)](
            desc, q_norm_sq_flat, out_r8_flat, v_tok_var, v_mean,
            dim, int(group_size), scalar, float(default_r8), 32, bd, enable_fp_fusion=False,
        )
    return v_tok_var, v_mean


@triton.jit
def _r8_packed_batch(DESC, Q_NORM_SQ, OUT, FACTOR: tl.constexpr, LEVELS: tl.constexpr,
                     DEFAULT_R8: tl.constexpr, BLOCK: tl.constexpr, USE_FISHER: tl.constexpr):
    slot = tl.program_id(0)
    row = DESC + slot * 10
    ks_p = tl.load(row).to(tl.pointer_type(tl.float32))
    ko_p = tl.load(row + 1).to(tl.pointer_type(tl.float32))
    vs_p = tl.load(row + 2).to(tl.pointer_type(tl.float32))
    vo_p = tl.load(row + 3).to(tl.pointer_type(tl.float32))
    nk = tl.load(row + 4)
    nv = tl.load(row + 5)
    out_idx = tl.load(row + 6)
    n_tok = tl.load(row + 7)
    dim = tl.load(row + 8)
    group_size = tl.load(row + 9)

    kg = tl.maximum(tl.cdiv(n_tok, group_size), 1)
    vg = tl.maximum(tl.cdiv(dim, group_size), 1)
    half_lev = 0.5 * LEVELS
    n_tok_f = tl.maximum(n_tok.to(tl.float32), 1.0)
    dim_f = tl.maximum(dim.to(tl.float32), 1.0)

    # K: [dim, kg] grouped along tokens; remove per-channel mean midpoint across token groups.
    ks_sum = 0.0
    km_var_sum = 0.0
    for c_start in range(0, dim, BLOCK):
        c = c_start + tl.arange(0, BLOCK)
        cm = c < dim
        if kg == 1:
            idx = c
            m = cm & (idx < nk)
            ks = tl.load(ks_p + idx, m, 0.0)
            ks_sum += n_tok_f * tl.sum(tl.where(m, ks * ks, 0.0), axis=0)
        else:
            c_m_sum = tl.zeros((BLOCK,), dtype=tl.float32)
            for g in range(0, kg):
                idx = c * kg + g
                m = cm & (idx < nk)
                ks = tl.load(ks_p + idx, m, 0.0)
                ko = tl.load(ko_p + idx, m, 0.0)
                wk = tl.maximum(tl.minimum(group_size, n_tok - g * group_size), 0).to(tl.float32)
                ks_sum += wk * tl.sum(tl.where(m, ks * ks, 0.0), axis=0)
                km = ks * half_lev - ko
                c_m_sum += tl.where(m, wk * km, 0.0)
            c_mean = c_m_sum / n_tok_f
            for g in range(0, kg):
                idx = c * kg + g
                m = cm & (idx < nk)
                ks = tl.load(ks_p + idx, m, 0.0)
                ko = tl.load(ko_p + idx, m, 0.0)
                wk = tl.maximum(tl.minimum(group_size, n_tok - g * group_size), 0).to(tl.float32)
                dm = (ks * half_lev - ko) - c_mean
                km_var_sum += wk * tl.sum(tl.where(m, dm * dm, 0.0), axis=0)

    # V: [n_tok, vg] grouped along channels; remove per-token mean midpoint across channel groups.
    vs_sum = 0.0
    vm_var_sum = 0.0
    for t_start in range(0, n_tok, BLOCK):
        t = t_start + tl.arange(0, BLOCK)
        tm = t < n_tok
        if vg == 1:
            idx = t
            m = tm & (idx < nv)
            vs = tl.load(vs_p + idx, m, 0.0)
            vs_sum += dim_f * tl.sum(tl.where(m, vs * vs, 0.0), axis=0)
        else:
            t_m_sum = tl.zeros((BLOCK,), dtype=tl.float32)
            for g in range(0, vg):
                idx = t * vg + g
                m = tm & (idx < nv)
                vs = tl.load(vs_p + idx, m, 0.0)
                vo = tl.load(vo_p + idx, m, 0.0)
                wv = tl.maximum(tl.minimum(group_size, dim - g * group_size), 0).to(tl.float32)
                vs_sum += wv * tl.sum(tl.where(m, vs * vs, 0.0), axis=0)
                vm = vs * half_lev - vo
                t_m_sum += tl.where(m, wv * vm, 0.0)
            t_mean = t_m_sum / dim_f
            for g in range(0, vg):
                idx = t * vg + g
                m = tm & (idx < nv)
                vs = tl.load(vs_p + idx, m, 0.0)
                vo = tl.load(vo_p + idx, m, 0.0)
                wv = tl.maximum(tl.minimum(group_size, dim - g * group_size), 0).to(tl.float32)
                dm = (vs * half_lev - vo) - t_mean
                vm_var_sum += wv * tl.sum(tl.where(m, dm * dm, 0.0), axis=0)

    denom = tl.maximum(n_tok_f * dim_f, 1.0)
    ks_sq = ks_sum / denom
    vs_sq = vs_sum / denom
    lev_sq_12 = (LEVELS * LEVELS) / 12.0
    sigma_k_sq = tl.maximum(km_var_sum / denom + lev_sq_12 * ks_sq, 0.0)
    sigma_k = tl.sqrt(sigma_k_sq)
    sigma_v = tl.sqrt(tl.maximum(vm_var_sum / denom + lev_sq_12 * vs_sq, 0.0))
    d8_k = tl.sqrt(ks_sq) / FACTOR
    d8_v = tl.sqrt(vs_sq) / FACTOR
    sqrt12 = 3.4641016151377544
    k_deg = (sigma_k < 1e-6) & (d8_k <= 1e-7)
    v_deg = (sigma_v < 1e-6) & (d8_v <= 1e-7)
    r8_k = tl.where(k_deg, 0.0, d8_k / (sqrt12 * tl.maximum(sigma_k, 1e-12)))
    r8_v = tl.where(v_deg, 0.0, d8_v / (sqrt12 * tl.maximum(sigma_v, 1e-12)))
    if USE_FISHER:
        q_nsq = tl.load(Q_NORM_SQ + out_idx)
        q_nsq_eff = tl.where((q_nsq > 0.0) & (q_nsq == q_nsq) & (tl.abs(q_nsq) != float('inf')), q_nsq, dim_f)
        chi_sq = tl.maximum(q_nsq_eff * sigma_k_sq / dim_f, 0.0)
        w_k = chi_sq / (1.0 + chi_sq)
        w_v = 1.0 - w_k
    else:
        w_k = 0.5
        w_v = 0.5
    r8 = tl.where(
        k_deg & v_deg, DEFAULT_R8,
        tl.where(k_deg, r8_v, tl.where(v_deg, r8_k, tl.sqrt(w_k * r8_k * r8_k + w_v * r8_v * r8_v))),
    )
    is_fin = (r8 == r8) & (tl.abs(r8) != float('inf'))
    r8 = tl.where(is_fin, tl.minimum(tl.maximum(r8, 1e-6), 10.0), DEFAULT_R8)
    tl.store(OUT + out_idx, r8)


def compute_r8_packed_many(descriptors, out_flat, bits, default_r8, *, q_norm_sq_flat=None):
    if not descriptors:
        return
    device = out_flat.device
    factor = {8: 1.0, 4: 17.0, 2: 85.0}.get(bits, 1.0 / 257.0)
    levels = float((1 << bits) - 1)
    desc = torch.tensor(descriptors, dtype=torch.int64, device=device)
    use_fisher = q_norm_sq_flat is not None
    q_ptr = q_norm_sq_flat if use_fisher else out_flat
    with torch.cuda.device(device):
        _r8_packed_batch[(len(descriptors),)](
            desc, q_ptr, out_flat, float(factor), levels, float(default_r8), 256,
            use_fisher, enable_fp_fusion=False,
        )


@triton.jit
def _segment_mean_kernel(X, STARTS, LENGTHS, FALLBACK, OUT, D: tl.constexpr,
                         BT: tl.constexpr, BD: tl.constexpr):
    slot = tl.program_id(0)
    start = tl.load(STARTS + slot)
    n = tl.load(LENGTHS + slot)
    d = tl.arange(0, BD)
    d_mask = d < D
    if n <= 0:
        fb = tl.load(FALLBACK + slot * D + d, d_mask, 0.0)
        tl.store(OUT + slot * D + d, fb, d_mask)
        return
    acc = tl.zeros((BD,), dtype=tl.float32)
    for base in range(0, n, BT):
        t = base + tl.arange(0, BT)
        m = (t[:, None] < n) & d_mask[None, :]
        vals = tl.load(X + (start + t[:, None]) * D + d[None, :], m, 0.0).to(tl.float32)
        acc += tl.sum(vals, axis=0)
    mean = acc / n.to(tl.float32)
    tl.store(OUT + slot * D + d, mean.to(OUT.dtype.element_ty), d_mask)


def segment_mean_rows(x, starts, lengths, fallback, out_dtype):
    """Deterministic single-launch mean over variable-length contiguous row slices of `x`."""
    num_slots = len(starts)
    dim = x.shape[-1]
    device = x.device
    out = torch.empty((num_slots, dim), dtype=out_dtype, device=device)
    if num_slots == 0:
        return out
    starts_t = torch.tensor(starts, dtype=torch.int64, device=device)
    lengths_t = torch.tensor(lengths, dtype=torch.int64, device=device)
    bd = max(16, triton.next_power_of_2(dim))
    with torch.cuda.device(device):
        _segment_mean_kernel[(num_slots,)](
            x.contiguous(), starts_t, lengths_t, fallback.contiguous(), out, dim, 32, bd,
            enable_fp_fusion=False,
        )
    return out
