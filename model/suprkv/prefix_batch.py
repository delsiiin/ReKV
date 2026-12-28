"""Restore invalidated frame/layer payloads in batches, without RoPE rebasing."""
from collections import defaultdict
import importlib.util

import torch

from .quantization import PackedKV, CompactPackedKV
from .ragged_cache import _range, _payload


_HAS_TRITON = importlib.util.find_spec('triton') is not None


def supported(entry):
    return (entry.high_indices.is_cuda and torch.version.cuda is not None
            and entry.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and _HAS_TRITON)


def materialize_many(entries, *, need_indices=True, head_subsets=None, rot_specs=None, rope=None):
    """Restore invalidated frame/layer payloads in one batched Triton launch.

    When `rot_specs` and `rope` are provided (1D RoPE encoding rollover), fuses
    position-delta RoPE rotation directly into the dequantization kernel,
    eliminating per-head index allocations and Python `rotate_at` loops.
    `rot_specs[idx]` is a per-head tuple/list of `(rot_mode, rot_val)` where:
      - `rot_mode == 0`: no rotation
      - `rot_mode == 1`: scalar delta `rot_val`
      - `rot_mode == 2`: compact surviving-token placement with `rot_val = target_start - rope_start`
    """
    use_rot = rot_specs is not None and rope is not None
    groups, results = defaultdict(list), []
    for idx, entry in enumerate(entries):
        device, dtype, dim = entry.high_indices.device, entry.dtype, entry.representative.shape[-1]
        compact = entry.high_offsets is not None
        subset = None if head_subsets is None else head_subsets[idx]
        rspec = None if not use_rot else rot_specs[idx]
        parts = []
        if not compact:
            n = entry.high_indices.numel()+entry.low_indices.numel()
            k = torch.empty((entry.heads, n, dim), dtype=dtype, device=device)
            v = torch.empty_like(k)
            ids = torch.empty(n, dtype=torch.int32, device=device) if need_indices else None
            parts.append((k, v, ids))
        for head in range(entry.heads):
            if compact and subset is not None and head not in subset:
                parts.append(None)
                continue
            ranges = [_range(entry, True, head), _range(entry, False, head)]
            n = sum(count for _, count in ranges)
            if compact:
                k = torch.empty((1, n, dim), dtype=dtype, device=device)
                v = torch.empty_like(k)
                ids = torch.empty(n, dtype=torch.int32, device=device) if need_indices else None
                parts.append((k, v, ids))
            shift = 0 if compact else head*n*dim*dtype.itemsize
            rot_mode, rot_val = (0, 0) if rspec is None else rspec[head if compact else 0]
            for part, high in enumerate((True, False)):
                start, count = ranges[part]
                if not count:
                    continue
                other_start, other_n = ranges[1-part]
                key, value, index, other, offsets = (
                    (entry.high_k, entry.high_v, entry.high_indices, entry.low_indices, entry.high_offsets)
                    if high else (entry.low_k, entry.low_v, entry.low_indices, entry.high_indices, entry.low_offsets))
                if isinstance(key, CompactPackedKV):
                    hb = key.effective_head_bits()[head]
                    packed = hb in (8, 4, 2)
                    bits, group = (hb, key.group_size) if packed else (0, 1)
                else:
                    packed = isinstance(key, PackedKV)
                    bits, group = (key.bits, key.group_size) if packed else (0, 1)
                kp, ks, kz, kt, kd = _payload(key, head, start, offsets is not None)
                vp, vs, vz, vt, vd = _payload(value, head, start, offsets is not None)
                row = (kp, ks, kz, vp, vs, vz,
                    index.data_ptr()+start*index.element_size(),
                    other.data_ptr()+other_start*other_ids_size(other) if other_n else 0,
                    other_n, count, bits, group,
                    ((count+7)//8*8)//(16//bits) if packed else 0, (count+group-1)//group,
                    ((dim+7)//8*8)//(16//bits) if packed else 0, (dim+group-1)//group,
                    kt, kd, vt, vd, k.data_ptr()+shift, v.data_ptr()+shift,
                    ids.data_ptr() if (ids is not None and (compact or head == 0)) else 0)
                if use_rot:
                    row = (*row, rot_mode, rot_val)
                groups[(device, dtype, dim)].append(row)
        results.append(tuple(parts))
    if use_rot:
        from .batch_kernels import restore_many_rotated
        for (device, dtype, dim), descriptors in groups.items():
            restore_many_rotated(descriptors, device, dtype, dim, rope)
    else:
        from .batch_kernels import restore_many
        for (device, dtype, dim), descriptors in groups.items():
            restore_many(descriptors, device, dtype, dim)
    return results


def other_ids_size(tensor):
    return tensor.element_size()
