"""Batch a budget event without sharing storage between canonical payloads."""
from dataclasses import replace
import importlib.util

import torch

from .quantization import PackedKV, CompactPackedKV


_HAS_TRITON = importlib.util.find_spec('triton') is not None


def supported(entries, group_size):
    def payload_ok(payload):
        if isinstance(payload, (PackedKV, CompactPackedKV)):
            if isinstance(payload, CompactPackedKV) and payload.unpacked is not None:
                return False
            return all(x.is_cuda and x.is_contiguous() for x in (payload.data, payload.scale, payload.offset))
        return payload.is_cuda and payload.dtype in (torch.float16, torch.bfloat16, torch.float32)
    return (bool(entries) and group_size <= 4096 and torch.version.cuda is not None
            and _HAS_TRITON
            and all(e.high_indices.is_cuda and e.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and payload_ok(e.high_k) and payload_ok(e.high_v)
                    for e in entries))


def lower(entries, group_size):
    """One precision step for every eligible entry; publish only after success."""
    from .batch_kernels import quantize_many, shrink_many
    fresh, packed, owners = [], [], []
    for index, entry in enumerate(entries):
        if entry.bits == 2 or not entry.high_indices.numel():
            continue
        for name, axis in (('high_k', 'channel'), ('high_v', 'token')):
            payload = getattr(entry, name)
            if entry.bits == 16:
                fresh.append((payload, entry.high_offsets, group_size, axis))
                owners.append((index, name, True, len(fresh)-1))
            else:
                packed.append(payload)
                owners.append((index, name, False, len(packed)-1))
    quantized = quantize_many(fresh)
    lowered = shrink_many(packed)
    changes = {}
    for index, name, initial, position in owners:
        result = quantized[position] if initial else lowered[position]
        changes.setdefault(index, {})[name] = result
    return tuple(replace(entry, **changes[i], bits=changes[i]['high_k'].bits) if i in changes else entry
                 for i, entry in enumerate(entries))


def lower_heads(requests, group_size):
    """Batch one precision step for independent (entry, head, from_bits) slots.

    Returns a list of (new_k_packed, new_v_packed, new_bits) aligned with requests.
    Sibling heads are never copied or mutated here.
    """
    if not requests:
        return []
    use_cuda = (group_size <= 4096 and torch.version.cuda is not None and _HAS_TRITON)
    fresh, packed, owners = [], [], []
    for req_idx, (entry, head, from_bits) in enumerate(requests):
        if from_bits <= 2:
            continue
        for name, axis in (('high_k', 'channel'), ('high_v', 'token')):
            payload = getattr(entry, name)
            if isinstance(payload, CompactPackedKV):
                hb = payload.effective_head_bits()[head]
                if hb != from_bits or entry.high_offsets[head + 1] <= entry.high_offsets[head]:
                    continue
                part = payload.head(head)
                if from_bits == 16:
                    if not (use_cuda and part.is_cuda and part.dtype in (torch.float16, torch.bfloat16, torch.float32)):
                        use_cuda = False
                    fresh.append((part, None, group_size, axis))
                    owners.append((req_idx, name, True, len(fresh) - 1))
                else:
                    slot = PackedKV(
                        part.data.contiguous(), part.scale.contiguous(),
                        part.offset.contiguous(),
                        part.shape, part.bits, part.group_size, part.axis,
                    )
                    if not (use_cuda and all(x.is_cuda and x.is_contiguous()
                                             for x in (slot.data, slot.scale, slot.offset))):
                        use_cuda = False
                    packed.append(slot)
                    owners.append((req_idx, name, False, len(packed) - 1))
            elif from_bits == 16:
                a, b = entry.high_offsets[head], entry.high_offsets[head + 1]
                if b <= a:
                    continue
                slot = payload[a:b][None]
                if not (use_cuda and slot.is_cuda and slot.dtype in (torch.float16, torch.bfloat16, torch.float32)):
                    use_cuda = False
                fresh.append((slot, None, group_size, axis))
                owners.append((req_idx, name, True, len(fresh) - 1))
    if use_cuda:
        from .batch_kernels import quantize_many, shrink_many
        quantized = quantize_many(fresh) if fresh else []
        lowered = shrink_many(packed) if packed else []
    else:
        quantized = [PackedKV.quantize(val, grp, axis=ax, bits=8) for val, _, grp, ax in fresh]
        lowered = [p.shrink() for p in packed]
    out = [None] * len(requests)
    pair_map = {}
    for req_idx, name, is_fresh, pos in owners:
        pair_map.setdefault(req_idx, {})[name] = quantized[pos] if is_fresh else lowered[pos]
    for req_idx, pair in pair_map.items():
        if 'high_k' in pair and 'high_v' in pair:
            out[req_idx] = (pair['high_k'], pair['high_v'], pair['high_k'].bits)
    return out


def update_compact_layers(layer_requests, group_size, *, empty_factory=None):
    """Directly allocate and populate updated LayerFrame KV for mixed per-head lowering and eviction.

    `layer_requests` is a list of `(entry, lower_map: dict[int, int], evict_set: set[int])`.
    Returns a list of updated `LayerFrame` objects aligned with `layer_requests`.
    On CUDA, fuses quantization, bit-shrinking (with offset copy), untouched slice copy,
    and surviving index compaction into minimal Triton launches.
    """
    if not layer_requests:
        return []
    use_cuda = (group_size <= 4096 and torch.version.cuda is not None and _HAS_TRITON)
    if use_cuda:
        for entry, _, evict_set in layer_requests:
            if not (entry.high_indices.is_cuda and entry.high_indices.is_contiguous()
                    and entry.high_indices.dtype == torch.int32
                    and entry.dtype in (torch.float16, torch.bfloat16, torch.float32)):
                use_cuda = False
                break
            if evict_set and entry.low_indices.numel():
                use_cuda = False
                break
            for payload in (entry.high_k, entry.high_v):
                if isinstance(payload, CompactPackedKV):
                    if not all(x.is_cuda and x.is_contiguous() for x in (payload.data, payload.scale, payload.offset)):
                        use_cuda = False
                        break
                    if payload.unpacked is not None and not (payload.unpacked.is_cuda and payload.unpacked.is_contiguous()):
                        use_cuda = False
                        break
                elif not (payload.is_cuda and payload.is_contiguous()):
                    use_cuda = False
                    break
            if not use_cuda:
                break

    if not use_cuda:
        results = []
        for entry, lower_map, evict_set in layer_requests:
            cur = entry
            if lower_map:
                hmap = {}
                for h, target in lower_map.items():
                    fb, nb = target if isinstance(target, tuple) else (target, target // 2)
                    if fb <= nb or nb < 2:
                        continue
                    k_part = cur.high_k.head(h) if isinstance(cur.high_k, CompactPackedKV) else cur.high_k[cur.high_offsets[h]:cur.high_offsets[h+1]][None]
                    v_part = cur.high_v.head(h) if isinstance(cur.high_v, CompactPackedKV) else cur.high_v[cur.high_offsets[h]:cur.high_offsets[h+1]][None]
                    if fb == 16:
                        k_part = PackedKV.quantize(k_part, group_size, axis='channel', bits=8)
                        v_part = PackedKV.quantize(v_part, group_size, axis='token', bits=8)
                    while k_part.bits > nb:
                        k_part = k_part.shrink()
                        v_part = v_part.shrink()
                    hmap[h] = (k_part, v_part)
                if hmap:
                    dim = cur.representative.shape[-1]
                    new_hk = CompactPackedKV.from_head_updates(
                        cur.high_k, cur.high_offsets, dim, cur.bits, group_size, 'channel',
                        {h: nk for h, (nk, _) in hmap.items()},
                    )
                    new_hv = CompactPackedKV.from_head_updates(
                        cur.high_v, cur.high_offsets, dim, cur.bits, group_size, 'token',
                        {h: nv for h, (_, nv) in hmap.items()},
                    )
                    cur = replace(cur, high_k=new_hk, high_v=new_hv, high_offsets=new_hk.head_offsets, bits=new_hk.bits)
            if evict_set:
                cur = cur.drop_heads(evict_set)
            if (empty_factory is not None and cur.bits == 0 and cur.high_offsets is not None
                    and cur.high_offsets[-1] == 0 and not cur.low_indices.numel()):
                cur = empty_factory(cur)
            results.append(cur)
        return results

    from collections import defaultdict
    from .batch_kernels import run_compact_head_updates

    q_groups = defaultdict(list)
    s_groups = defaultdict(list)
    c_groups = defaultdict(list)
    results = []

    for entry, lower_map, evict_set in layer_requests:
        offs = entry.high_offsets
        num_heads = len(offs) - 1
        dim = entry.representative.shape[-1]
        device = entry.high_indices.device
        dtype = entry.dtype
        c_list = c_groups[device]
        elem_i16 = dtype.itemsize // 2

        has_evict = bool(evict_set)
        if has_evict:
            new_head_offs = [0]
            for h in range(num_heads):
                n = offs[h + 1] - offs[h]
                if h in evict_set or n <= 0:
                    new_head_offs.append(new_head_offs[-1])
                else:
                    new_head_offs.append(new_head_offs[-1] + n)
            new_head_offs_t = tuple(new_head_offs)
            total_toks = new_head_offs[-1]
            if total_toks == 0:
                if empty_factory is not None and not entry.low_indices.numel():
                    results.append(empty_factory(entry))
                else:
                    empty_kv = torch.empty((0, dim), dtype=dtype, device=device)
                    empty_ids = torch.empty(0, dtype=entry.high_indices.dtype, device=device)
                    results.append(replace(
                        entry, high_indices=empty_ids, high_k=empty_kv, high_v=torch.empty_like(empty_kv),
                        high_offsets=new_head_offs_t, bits=0,
                    ))
                continue
            new_high_indices = torch.empty(total_toks, dtype=entry.high_indices.dtype, device=device)
            src_i_ptr = entry.high_indices.data_ptr()
            dst_i_ptr = new_high_indices.data_ptr()
            for h in range(num_heads):
                if h in evict_set:
                    continue
                a, b = offs[h], offs[h + 1]
                n = b - a
                if n > 0:
                    dst_a = new_head_offs[h]
                    c_list.append((src_i_ptr + 4 * a, dst_i_ptr + 4 * dst_a, n * 2))
        else:
            new_head_offs_t = offs
            new_high_indices = entry.high_indices

        is_compact_k = isinstance(entry.high_k, CompactPackedKV)
        prev_hb_k = entry.high_k.effective_head_bits() if is_compact_k else tuple(
            entry.bits if offs[h + 1] > offs[h] else 0 for h in range(num_heads)
        )
        # Fast path: dense 16-bit layer with only evictions (no lowering) stays dense Tensor.
        if not is_compact_k and not lower_map:
            total_toks = new_head_offs_t[-1]
            new_hk = torch.empty((total_toks, dim), dtype=dtype, device=device)
            new_hv = torch.empty_like(new_hk)
            sk_ptr, sv_ptr = entry.high_k.data_ptr(), entry.high_v.data_ptr()
            dk_ptr, dv_ptr = new_hk.data_ptr(), new_hv.data_ptr()
            row_bytes = dim * dtype.itemsize
            for h in range(num_heads):
                if h in evict_set:
                    continue
                a, b = offs[h], offs[h + 1]
                n = b - a
                if n > 0:
                    dst_a = new_head_offs_t[h]
                    c_list.append((sk_ptr + a * row_bytes, dk_ptr + dst_a * row_bytes, n * dim * elem_i16))
                    c_list.append((sv_ptr + a * row_bytes, dv_ptr + dst_a * row_bytes, n * dim * elem_i16))
            results.append(replace(
                entry, high_indices=new_high_indices, high_k=new_hk, high_v=new_hv,
                high_offsets=new_head_offs_t, bits=entry.bits,
            ))
            continue

        pair_out = []
        for payload, axis in ((entry.high_k, 'channel'), (entry.high_v, 'token')):
            is_compact = isinstance(payload, CompactPackedKV)
            prev_hb = prev_hb_k
            data_offs, param_offs, unpacked_offs = [0], [0], [0]
            new_hb = []
            plan = []
            max_b = 0
            uniform_b = True
            for h in range(num_heads):
                n = offs[h + 1] - offs[h]
                if h in evict_set or n <= 0 or prev_hb[h] == 0:
                    new_hb.append(0)
                    data_offs.append(data_offs[-1])
                    param_offs.append(param_offs[-1])
                    unpacked_offs.append(unpacked_offs[-1])
                    plan.append(('empty', 0, 0))
                    continue
                target = lower_map.get(h)
                if target is not None:
                    fb, nb = target if isinstance(target, tuple) else (target, target // 2)
                else:
                    fb, nb = None, None
                if fb is not None and fb == prev_hb[h] and fb > nb >= 2:
                    rows, length = (dim, n) if axis == 'channel' else (n, dim)
                    d_words = rows * (((length + 7) // 8 * 8) // (16 // nb))
                    p_elems = rows * ((length + group_size - 1) // group_size)
                    new_hb.append(nb)
                    if max_b == 0:
                        max_b = nb
                    elif nb != max_b:
                        uniform_b = False
                        if nb > max_b:
                            max_b = nb
                    data_offs.append(data_offs[-1] + d_words)
                    param_offs.append(param_offs[-1] + p_elems)
                    unpacked_offs.append(unpacked_offs[-1])
                    plan.append(('quant' if fb == 16 else 'shrink', fb, nb))
                elif prev_hb[h] == 16:
                    new_hb.append(16)
                    uniform_b = False
                    if 16 > max_b:
                        max_b = 16
                    data_offs.append(data_offs[-1])
                    param_offs.append(param_offs[-1])
                    unpacked_offs.append(unpacked_offs[-1] + n)
                    plan.append(('copy_unpacked', 16, 16))
                else:
                    hb = prev_hb[h]
                    d_words = payload.data_offsets[h + 1] - payload.data_offsets[h]
                    p_elems = payload.parameter_offsets[h + 1] - payload.parameter_offsets[h]
                    new_hb.append(hb)
                    if max_b == 0:
                        max_b = hb
                    elif hb != max_b:
                        uniform_b = False
                        if hb > max_b:
                            max_b = hb
                    data_offs.append(data_offs[-1] + d_words)
                    param_offs.append(param_offs[-1] + p_elems)
                    unpacked_offs.append(unpacked_offs[-1])
                    plan.append(('copy_packed', hb, hb))

            total_d = data_offs[-1]
            total_p = param_offs[-1]
            total_u = unpacked_offs[-1]
            data = torch.empty(total_d, dtype=torch.int16, device=device)
            scale = torch.empty(total_p, dtype=torch.float32, device=device)
            offset = torch.empty(total_p, dtype=torch.float32, device=device)
            unpacked = torch.empty((total_u, dim), dtype=dtype, device=device) if total_u else None

            d_ptr = data.data_ptr()
            s_ptr = scale.data_ptr()
            o_ptr = offset.data_ptr()
            u_ptr = 0 if unpacked is None else unpacked.data_ptr()

            for h, (kind, fb, nb) in enumerate(plan):
                if kind == 'empty':
                    continue
                n = offs[h + 1] - offs[h]
                d0, d1 = data_offs[h], data_offs[h + 1]
                p0, p1 = param_offs[h], param_offs[h + 1]
                if kind == 'quant':
                    rows, length = (dim, n) if axis == 'channel' else (n, dim)
                    if is_compact:
                        src_t = payload.unpacked
                        src_start = payload.unpacked_offsets[h]
                    else:
                        src_t = payload
                        src_start = offs[h]
                    sr, sc = (src_t.stride(-1), src_t.stride(-2)) if axis == 'channel' else src_t.stride()[-2:]
                    q_groups[(device, dtype, group_size, nb)].append((
                        src_t.data_ptr() + src_start * src_t.stride(0) * dtype.itemsize,
                        d_ptr + 2 * d0, s_ptr + 4 * p0, o_ptr + 4 * p0,
                        rows, length, sr, sc,
                    ))
                elif kind == 'shrink':
                    old_d0 = payload.data_offsets[h]
                    old_p0 = payload.parameter_offsets[h]
                    words = d1 - d0
                    params = p1 - p0
                    s_groups[(device, fb, nb)].append((
                        payload.data.data_ptr() + 2 * old_d0,
                        payload.scale.data_ptr() + 4 * old_p0,
                        d_ptr + 2 * d0, s_ptr + 4 * p0,
                        words, params,
                        payload.offset.data_ptr() + 4 * old_p0,
                        o_ptr + 4 * p0,
                    ))
                elif kind == 'copy_packed':
                    old_d0 = payload.data_offsets[h]
                    old_p0 = payload.parameter_offsets[h]
                    words = d1 - d0
                    params = p1 - p0
                    if words:
                        c_list.append((payload.data.data_ptr() + 2 * old_d0, d_ptr + 2 * d0, words))
                    if params:
                        c_list.append((payload.scale.data_ptr() + 4 * old_p0, s_ptr + 4 * p0, params * 2))
                        c_list.append((payload.offset.data_ptr() + 4 * old_p0, o_ptr + 4 * p0, params * 2))
                elif kind == 'copy_unpacked':
                    u0 = unpacked_offs[h]
                    if is_compact:
                        src_t = payload.unpacked
                        src_start = payload.unpacked_offsets[h]
                    else:
                        src_t = payload
                        src_start = offs[h]
                    c_list.append((
                        src_t.data_ptr() + src_start * dim * dtype.itemsize,
                        u_ptr + u0 * dim * dtype.itemsize,
                        n * dim * elem_i16,
                    ))

            is_uniform = (unpacked is None and uniform_b)
            pair_out.append(CompactPackedKV(
                data, scale, offset, new_head_offs_t, dim, max_b, group_size, axis,
                tuple(data_offs), tuple(param_offs),
                head_bits=() if is_uniform else tuple(new_hb),
                unpacked=unpacked,
                unpacked_offsets=tuple(unpacked_offs) if unpacked is not None else (),
            ))
        results.append(replace(
            entry, high_indices=new_high_indices, high_k=pair_out[0], high_v=pair_out[1],
            high_offsets=new_head_offs_t, bits=pair_out[0].bits,
        ))

    run_compact_head_updates(q_groups, s_groups, c_groups)
    return results


def lower_compact_layers(layer_requests, group_size):
    """Directly allocate and populate updated CompactPackedKV layers for mixed per-head lowering."""
    updated = update_compact_layers([(entry, head_map, ()) for entry, head_map in layer_requests], group_size)
    return [(e.high_k, e.high_v) for e in updated]


def allocate_quantized(value, offsets, group, axis):
    """Return the original layout plus per-head generic row/column descriptors."""
    compact = offsets is not None
    if compact:
        if (value.ndim != 2 or offsets[0] != 0 or offsets[-1] != len(value)
                or any(b < a for a, b in zip(offsets, offsets[1:]))):
            raise ValueError('Compact offsets must be nondecreasing and span the payload')
        lengths = [b-a for a, b in zip(offsets, offsets[1:])]
    else:
        if value.ndim != 3 or min(value.shape) < 1:
            raise ValueError('Expected nonempty [heads, tokens, channels] KV')
        lengths = [value.shape[1]]*value.shape[0]
    dim = value.shape[-1]
    data_offsets, parameter_offsets = [0], [0]
    for n in lengths:
        if n == 0:
            data_offsets.append(data_offsets[-1])
            parameter_offsets.append(parameter_offsets[-1])
            continue
        rows, length = (dim, n) if axis == 'channel' else (n, dim)
        data_offsets.append(data_offsets[-1]+rows*((length+7)//8*8)//2)
        parameter_offsets.append(parameter_offsets[-1]+rows*((length+group-1)//group))
    data = torch.empty(data_offsets[-1], dtype=torch.int16, device=value.device)
    scale = torch.empty(parameter_offsets[-1], dtype=torch.float32, device=value.device)
    offset = torch.empty_like(scale)
    if compact:
        result = CompactPackedKV(data, scale, offset, tuple(offsets), dim, 8, group, axis,
                                 tuple(data_offsets), tuple(parameter_offsets))
    else:
        rows, length = (dim, lengths[0]) if axis == 'channel' else (lengths[0], dim)
        result = PackedKV(data.view(len(lengths), rows, (length+7)//8*4),
                          scale.view(len(lengths), rows, (length+group-1)//group),
                          offset.view(len(lengths), rows, (length+group-1)//group),
                          tuple(value.shape), 8, group, axis)
    descriptors = []
    for h, n in enumerate(lengths):
        if n == 0:
            continue
        start = offsets[h]*value.stride(0) if compact else h*value.stride(0)
        rows, length = (dim, n) if axis == 'channel' else (n, dim)
        sr, sc = (value.stride(-1), value.stride(-2)) if axis == 'channel' else value.stride()[-2:]
        descriptors.append((value.data_ptr()+start*value.element_size(),
            data.data_ptr()+2*data_offsets[h], scale.data_ptr()+4*parameter_offsets[h],
            offset.data_ptr()+4*parameter_offsets[h], rows, length, sr, sc))
    return result, descriptors
