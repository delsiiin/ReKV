"""KIVI grouping directions with PM-KVQ INT16 initialization and packed shrinking."""
from dataclasses import dataclass
import importlib.util
from numbers import Integral

import torch
import torch.nn.functional as F


_HAS_TRITON = importlib.util.find_spec('triton') is not None


def _compact_quantization_supported(value, group_size):
    return (value.is_cuda and torch.version.cuda is not None
            and value.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and group_size <= 4096 and _HAS_TRITON)


@dataclass(frozen=True, slots=True)
class PackedKV:
    data: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    shape: tuple
    bits: int
    group_size: int
    axis: str = 'token'

    @classmethod
    def quantize(cls, value, group_size=128, *, axis='token', bits=16, backend='auto'):
        """Initialize unsigned 16-bit codes from [heads, tokens, channels].

        'channel' fixes each channel and groups tokens (K); 'token' fixes each
        token and groups channels (V). Codes and parameters use the grouped
        dimension last; shape always describes the original input layout.
        PM-KVQ affine arithmetic: symmetric=False, round_zeros=False.
        Range arithmetic/parameters use FP32 for every model dtype. Tail groups
        are an extension: valid elements set the range, only packed codes are padded.
        """
        if axis not in ('channel', 'token'):
            raise ValueError("axis must be 'channel' or 'token'")
        if group_size < 1 or group_size % 8:
            raise ValueError('group_size must be a positive multiple of eight')
        if value.ndim != 3 or min(value.shape) < 1 or not torch.isfinite(value).all():
            raise ValueError('Expected nonempty finite [heads, tokens, channels] KV')
        if bits not in (16, 8, 4, 2):
            raise ValueError('Only 16/8/4/2 bit storage is supported')
        if backend not in ('auto', 'torch', 'triton'):
            raise ValueError('backend must be auto, torch or triton')
        use_triton = (value.is_cuda and torch.version.cuda is not None
                      and value.dtype in (torch.float16, torch.bfloat16, torch.float32)
                      and group_size <= 4096 and _HAS_TRITON)
        if backend == 'triton' and not use_triton:
            raise ValueError('Triton quantization requires CUDA FP16/BF16/FP32 and group_size <= 4096')
        if backend != 'torch' and use_triton:
            from .packed_kernels import quantize
            data, scale, offset = quantize(value, group_size, axis, bits)
            return cls(data, scale, offset, tuple(value.shape), bits, group_size, axis)
        x = value.detach().float()
        if axis == 'channel':
            x = x.transpose(1, 2)
        codes, scales, offsets = [], [], []
        for start in range(0, x.shape[-1], group_size):
            group = x[..., start:start+group_size]
            lo, hi = group.amin(-1, keepdim=True), group.amax(-1, keepdim=True)
            scale = ((hi-lo).clamp(min=1e-5)/65535).clamp(max=1e5)
            offset = -lo
            codes.append(((group+offset)/scale).round().clamp(0, 65535).to(torch.int32))
            scales.append(scale)
            offsets.append(offset)
        codes = torch.cat(codes, -1)
        # PM-KVQ packs into int16 words; 2-bit storage needs eight codes per word.
        codes = F.pad(codes, (0, (-codes.shape[-1]) % 8))
        result = cls(pack(codes, 16), torch.cat(scales, -1), torch.cat(offsets, -1),
                     tuple(value.shape), 16, group_size, axis)
        while result.bits > bits:
            result = result.shrink(backend=backend)
        return result

    def shrink(self, *, backend='auto'):
        use_triton = self._use_triton(backend, torch.float32)
        if self.bits == 2:
            return self
        n = self.bits // 2
        if use_triton:
            from .packed_kernels import shrink
            data, scale = shrink(self)
            return PackedKV(data, scale, self.offset, self.shape, n, self.group_size, self.axis)
        codes = unpack(self.data, self.bits)
        # PM-KVQ's integer bit-shift expression. int32 wraparound for 16-bit input
        # is intentional; the final mask restores unsigned n-bit codes.
        codes = (((codes << (2*n)) - (codes << n) + codes
                  + (2**(3*n-1)-2**(2*n-1)+2**(n-1))) >> (3*n)) & (2**n-1)
        return PackedKV(pack(codes, n), self.scale*(2**n+1),
                        self.offset, self.shape, n, self.group_size, self.axis)

    def _use_triton(self, backend, dtype):
        if backend not in ('auto', 'torch', 'triton'):
            raise ValueError('backend must be auto, torch or triton')
        supported = (self.data.device.type == 'cuda' and torch.version.cuda is not None
                     and dtype in (torch.float16, torch.bfloat16, torch.float32)
                     and all(x.is_contiguous() for x in (self.data, self.scale, self.offset))
                     and _HAS_TRITON)
        if backend == 'triton' and not supported:
            raise ValueError('Triton requires contiguous CUDA storage and FP16/BF16/FP32 operands')
        return backend != 'torch' and supported

    def dequantize(self, device=None, dtype=torch.float16, *, backend='auto'):
        device = self.data.device if device is None else torch.device(device)
        if device != self.data.device:
            raise ValueError('Dequantization must stay on the cache device')
        if self._use_triton(backend, dtype):
            from .packed_kernels import dequantize
            return dequantize(self, dtype)
        length = self.shape[-2] if self.axis == 'channel' else self.shape[-1]
        codes = unpack(self.data, self.bits)[..., :length].float()
        scale = self.scale.repeat_interleave(self.group_size, -1)[..., :length]
        offset = self.offset.repeat_interleave(self.group_size, -1)[..., :length]
        value = (codes*scale-offset).to(dtype)
        if self.axis == 'channel':
            value = value.transpose(1, 2)
        return value.contiguous()

    def matmul(self, left, *, transpose=False, backend='auto'):
        """left @ KV (or KV.T), decoding tiles inside the CUDA GEMM.

        left is [query_heads, rows, reduction] or [batch, query_heads,
        rows, reduction]. KV is shared across batches, with GQA heads mapped
        without repeat_interleave. The torch backend is the numerical oracle.
        """
        reduction = self.shape[2] if transpose else self.shape[1]
        if (left.ndim not in (3, 4) or not left.is_floating_point()
                or left.device != self.data.device or left.shape[-1] != reduction
                or left.shape[-3] < 1 or left.shape[-3] % self.shape[0]):
            raise ValueError('Expected same-device floating [batch?, GQA heads, rows, reduction]')
        if self._use_triton(backend, left.dtype) and not left.requires_grad:
            if left.numel() == 0:
                return left.new_empty((*left.shape[:-1], self.shape[1] if transpose else self.shape[2]))
            from .packed_kernels import matmul
            return matmul(self, left, transpose)
        dense = self.dequantize(dtype=left.dtype, backend='torch')
        dense = dense.repeat_interleave(left.shape[-3] // self.shape[0], 0)
        return left @ (dense.transpose(-1, -2) if transpose else dense)


@dataclass(frozen=True, slots=True)
class CompactPackedKV:
    """Flat packed payload; every head retains its own quantization boundaries and bit-width.

    Offsets are immutable host metadata, avoiding device synchronization during
    reads. Only per-row packing alignment is padded, never to the longest head.
    When heads within one layer hold different precisions (16/8/4/2/0), `head_bits`
    records each head's bit-width and `unpacked` stores any surviving 16-bit heads.
    """
    data: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    head_offsets: tuple
    dim: int
    bits: int
    group_size: int
    axis: str
    data_offsets: tuple
    parameter_offsets: tuple
    head_bits: tuple = ()
    unpacked: torch.Tensor | None = None
    unpacked_offsets: tuple = ()

    def effective_head_bits(self):
        if self.head_bits:
            return self.head_bits
        return tuple(
            self.bits if self.head_offsets[h + 1] > self.head_offsets[h] else 0
            for h in range(len(self.head_offsets) - 1)
        )

    @classmethod
    def quantize(cls, value, head_offsets, group_size, *, axis, bits=8, backend='auto'):
        head_offsets = tuple(head_offsets)
        if (value.ndim != 2 or min(value.shape) < 1 or len(head_offsets) < 2
                or any(not isinstance(n, Integral) for n in head_offsets)
                or head_offsets[0] != 0 or head_offsets[-1] != len(value)):
            raise ValueError('Expected compact [total_head_tokens, dim] payload and offsets')
        if any(end < start for start, end in zip(head_offsets, head_offsets[1:])):
            raise ValueError('Head offsets must be nondecreasing')
        if axis not in ('channel', 'token'):
            raise ValueError("axis must be 'channel' or 'token'")
        if group_size < 1 or group_size % 8:
            raise ValueError('group_size must be a positive multiple of eight')
        if bits not in (16, 8, 4, 2):
            raise ValueError('Only 16/8/4/2 bit storage is supported')
        if backend not in ('auto', 'torch', 'triton'):
            raise ValueError('backend must be auto, torch or triton')
        use_triton = _compact_quantization_supported(value, group_size)
        if backend == 'triton' and not use_triton:
            raise ValueError('Triton quantization requires CUDA FP16/BF16/FP32 and group_size <= 4096')
        if backend != 'torch' and use_triton:
            from .packed_kernels import quantize_compact
            data, scale, offset, data_offsets, parameter_offsets = quantize_compact(
                value, head_offsets, group_size, axis, bits)
            return cls(data, scale, offset, head_offsets, value.shape[-1], bits, group_size, axis,
                       data_offsets, parameter_offsets)
        parts, data_offsets, parameter_offsets = [], [0], [0]
        for start, end in zip(head_offsets, head_offsets[1:]):
            if end == start:
                data_offsets.append(data_offsets[-1])
                parameter_offsets.append(parameter_offsets[-1])
                continue
            part = PackedKV.quantize(value[start:end][None], group_size, axis=axis, bits=bits, backend=backend)
            parts.append(part)
            data_offsets.append(data_offsets[-1] + part.data.numel())
            parameter_offsets.append(parameter_offsets[-1] + part.scale.numel())
        if parts:
            data, scale, offset = (torch.cat([getattr(p, name).flatten() for p in parts])
                                   for name in ('data', 'scale', 'offset'))
        else:
            data = torch.empty(0, dtype=torch.int16, device=value.device)
            scale = torch.empty(0, dtype=torch.float32, device=value.device)
            offset = torch.empty_like(scale)
        return cls(data, scale, offset,
                   tuple(head_offsets), value.shape[-1], bits, group_size, axis,
                   tuple(data_offsets), tuple(parameter_offsets))

    def head(self, index):
        hb = self.effective_head_bits()[index]
        tokens = self.head_offsets[index+1] - self.head_offsets[index]
        if hb == 16 and self.unpacked is not None:
            u0, u1 = self.unpacked_offsets[index:index+2]
            return self.unpacked[u0:u1][None]
        bits = hb if hb > 0 else self.bits
        rows, length = (self.dim, tokens) if self.axis == 'channel' else (tokens, self.dim)
        words = 0 if tokens == 0 else ((length + 7) // 8 * 8) // (16 // bits)
        groups = 0 if tokens == 0 else (length + self.group_size - 1) // self.group_size
        begin, end = self.data_offsets[index:index+2]
        pbegin, pend = self.parameter_offsets[index:index+2]
        return PackedKV(self.data[begin:end].view(1, rows, words),
                        self.scale[pbegin:pend].view(1, rows, groups),
                        self.offset[pbegin:pend].view(1, rows, groups),
                        (1, tokens, self.dim), bits, self.group_size, self.axis)

    def shrink(self, *, backend='auto'):
        hb = self.effective_head_bits()
        active_bits = {b for b in hb if b > 0}
        if not active_bits or active_bits == {2}:
            return self
        if self.unpacked is None and len(active_bits) == 1 and self.data.numel() > 0:
            # Uniform packed payload: process flat storage with one kernel launch.
            flat = PackedKV(self.data, self.scale, self.offset, (), self.bits, self.group_size, self.axis)
            lowered = flat.shrink(backend=backend)
            new_hb = tuple(lowered.bits if b > 0 else 0 for b in hb) if self.head_bits else ()
            return CompactPackedKV(lowered.data, lowered.scale, lowered.offset,
                                   self.head_offsets, self.dim, lowered.bits, self.group_size, self.axis,
                                   tuple(x // 2 for x in self.data_offsets), self.parameter_offsets,
                                   head_bits=new_hb)
        updates = {}
        for h, b in enumerate(hb):
            if b <= 2:
                continue
            part = self.head(h)
            if isinstance(part, PackedKV):
                updates[h] = part.shrink(backend=backend)
            else:
                updates[h] = PackedKV.quantize(part, self.group_size, axis=self.axis, bits=8, backend=backend)
        return self.from_head_updates(self, self.head_offsets, self.dim, self.bits,
                                      self.group_size, self.axis, updates)

    @classmethod
    def from_head_updates(cls, existing, head_offsets, dim, bits, group_size, axis, updates):
        """Assemble a CompactPackedKV replacing only heads in `updates` (head -> PackedKV)."""
        head_offsets = tuple(head_offsets)
        num_heads = len(head_offsets) - 1
        data_parts, scale_parts, offset_parts, unpacked_parts = [], [], [], []
        data_offs, param_offs, unpacked_offs = [0], [0], [0]
        new_head_bits = []
        is_compact = isinstance(existing, cls)
        prev_hb = existing.effective_head_bits() if is_compact else None
        device = existing.data.device if is_compact else existing.device
        unpacked_dtype = (existing.unpacked.dtype if is_compact and existing.unpacked is not None
                          else (existing.dtype if not is_compact else torch.float16))
        for h in range(num_heads):
            t0, t1 = head_offsets[h], head_offsets[h + 1]
            if h in updates:
                p = updates[h]
                if p is None or t1 == t0:
                    new_head_bits.append(0)
                    data_offs.append(data_offs[-1])
                    param_offs.append(param_offs[-1])
                    unpacked_offs.append(unpacked_offs[-1])
                else:
                    d_flat = p.data.reshape(-1)
                    s_flat = p.scale.reshape(-1)
                    o_flat = p.offset.reshape(-1)
                    data_parts.append(d_flat)
                    scale_parts.append(s_flat)
                    offset_parts.append(o_flat)
                    new_head_bits.append(p.bits)
                    data_offs.append(data_offs[-1] + d_flat.numel())
                    param_offs.append(param_offs[-1] + s_flat.numel())
                    unpacked_offs.append(unpacked_offs[-1])
            elif t1 == t0:
                new_head_bits.append(0)
                data_offs.append(data_offs[-1])
                param_offs.append(param_offs[-1])
                unpacked_offs.append(unpacked_offs[-1])
            elif is_compact:
                hb = prev_hb[h]
                if hb == 0:
                    new_head_bits.append(0)
                    data_offs.append(data_offs[-1])
                    param_offs.append(param_offs[-1])
                    unpacked_offs.append(unpacked_offs[-1])
                elif hb == 16 and existing.unpacked is not None:
                    u0, u1 = existing.unpacked_offsets[h], existing.unpacked_offsets[h + 1]
                    unpacked_parts.append(existing.unpacked[u0:u1])
                    new_head_bits.append(16)
                    data_offs.append(data_offs[-1])
                    param_offs.append(param_offs[-1])
                    unpacked_offs.append(unpacked_offs[-1] + (u1 - u0))
                else:
                    d0, d1 = existing.data_offsets[h], existing.data_offsets[h + 1]
                    p0, p1 = existing.parameter_offsets[h], existing.parameter_offsets[h + 1]
                    data_parts.append(existing.data[d0:d1])
                    scale_parts.append(existing.scale[p0:p1])
                    offset_parts.append(existing.offset[p0:p1])
                    new_head_bits.append(hb)
                    data_offs.append(data_offs[-1] + (d1 - d0))
                    param_offs.append(param_offs[-1] + (p1 - p0))
                    unpacked_offs.append(unpacked_offs[-1])
            else:
                unpacked_parts.append(existing[t0:t1])
                new_head_bits.append(bits)
                data_offs.append(data_offs[-1])
                param_offs.append(param_offs[-1])
                unpacked_offs.append(unpacked_offs[-1] + (t1 - t0))
        join = lambda parts: (parts[0].clone() if len(parts) == 1 else torch.cat(parts)).contiguous()
        if data_parts:
            data = join(data_parts)
            scale = join(scale_parts)
            offset = join(offset_parts)
        else:
            data = torch.empty(0, dtype=torch.int16, device=device)
            scale = torch.empty(0, dtype=torch.float32, device=device)
            offset = torch.empty(0, dtype=torch.float32, device=device)
        if unpacked_parts:
            unpacked = join(unpacked_parts)
            u_offs = tuple(unpacked_offs)
        else:
            unpacked = None
            u_offs = ()
        max_b = max((b for b in new_head_bits if b > 0), default=0)
        is_uniform = (unpacked is None and all(
            b == (max_b if head_offsets[h + 1] > head_offsets[h] else 0)
            for h, b in enumerate(new_head_bits)
        ))
        return cls(
            data, scale, offset, head_offsets, dim, max_b, group_size, axis,
            tuple(data_offs), tuple(param_offs),
            head_bits=() if is_uniform else tuple(new_head_bits),
            unpacked=unpacked, unpacked_offsets=u_offs,
        )

    def drop_heads(self, drop_heads):
        """Remove selected heads into new owning buffers without re-quantizing survivors."""
        drop = set(drop_heads)
        num_heads = len(self.head_offsets) - 1
        if not drop or all(self.head_offsets[h + 1] == self.head_offsets[h] for h in drop if 0 <= h < num_heads):
            return self
        hb = self.effective_head_bits()
        data_parts, scale_parts, offset_parts, unpacked_parts = [], [], [], []
        head_offsets, data_offsets, parameter_offsets, unpacked_offs = [0], [0], [0], [0]
        new_hb = []
        for h in range(num_heads):
            t0, t1 = self.head_offsets[h], self.head_offsets[h + 1]
            d0, d1 = self.data_offsets[h], self.data_offsets[h + 1]
            p0, p1 = self.parameter_offsets[h], self.parameter_offsets[h + 1]
            if h in drop or t1 == t0 or hb[h] == 0:
                head_offsets.append(head_offsets[-1])
                data_offsets.append(data_offsets[-1])
                parameter_offsets.append(parameter_offsets[-1])
                unpacked_offs.append(unpacked_offs[-1])
                new_hb.append(0)
            elif hb[h] == 16 and self.unpacked is not None:
                u0, u1 = self.unpacked_offsets[h], self.unpacked_offsets[h + 1]
                unpacked_parts.append(self.unpacked[u0:u1])
                head_offsets.append(head_offsets[-1] + (t1 - t0))
                data_offsets.append(data_offsets[-1])
                parameter_offsets.append(parameter_offsets[-1])
                unpacked_offs.append(unpacked_offs[-1] + (u1 - u0))
                new_hb.append(16)
            else:
                data_parts.append(self.data[d0:d1])
                scale_parts.append(self.scale[p0:p1])
                offset_parts.append(self.offset[p0:p1])
                head_offsets.append(head_offsets[-1] + (t1 - t0))
                data_offsets.append(data_offsets[-1] + (d1 - d0))
                parameter_offsets.append(parameter_offsets[-1] + (p1 - p0))
                unpacked_offs.append(unpacked_offs[-1])
                new_hb.append(hb[h])
        join = lambda parts: (parts[0].clone() if len(parts) == 1 else torch.cat(parts)).contiguous()
        if data_parts:
            data, scale, offset = join(data_parts), join(scale_parts), join(offset_parts)
        else:
            data = torch.empty(0, dtype=self.data.dtype, device=self.data.device)
            scale = torch.empty(0, dtype=self.scale.dtype, device=self.scale.device)
            offset = torch.empty(0, dtype=self.offset.dtype, device=self.offset.device)
        if unpacked_parts:
            unpacked = join(unpacked_parts)
            u_offs = tuple(unpacked_offs)
        else:
            unpacked = None
            u_offs = ()
        max_b = max((b for b in new_hb if b > 0), default=0)
        return CompactPackedKV(
            data, scale, offset, tuple(head_offsets), self.dim, max_b,
            self.group_size, self.axis, tuple(data_offsets), tuple(parameter_offsets),
            head_bits=tuple(new_hb) if self.head_bits else (),
            unpacked=unpacked, unpacked_offsets=u_offs,
        )

    def dequantize(self, device=None, dtype=torch.float16, *, backend='auto'):
        parts = []
        for h in range(len(self.head_offsets)-1):
            if self.head_offsets[h+1] <= self.head_offsets[h]:
                continue
            part = self.head(h)
            if isinstance(part, PackedKV):
                parts.append(part.dequantize(device, dtype, backend=backend)[0])
            else:
                target = part.device if device is None else torch.device(device)
                parts.append(part[0].to(device=target, dtype=dtype))
        if not parts:
            target = self.data.device if device is None else torch.device(device)
            return torch.empty((0, self.dim), dtype=dtype, device=target)
        return torch.cat(parts)


def pack(codes, bits):
    """PM-KVQ int16 containers, first code in the most significant bits."""
    if bits not in (16, 8, 4, 2):
        raise ValueError('Only 16/8/4/2 bit storage is supported')
    per_word = 16 // bits
    if codes.shape[-1] % per_word:
        raise ValueError('Unaligned quantization group')
    x = codes.to(torch.int32).reshape(*codes.shape[:-1], -1, per_word)
    shifts = torch.arange(per_word-1, -1, -1, device=x.device, dtype=torch.int32)*bits
    return (x << shifts).sum(-1).to(torch.int16).contiguous()


def unpack(data, bits):
    if bits not in (16, 8, 4, 2):
        raise ValueError('Only 16/8/4/2 bit storage is supported')
    per_word = 16 // bits
    shifts = torch.arange(per_word-1, -1, -1, device=data.device, dtype=torch.int32)*bits
    return ((data.to(torch.int32).unsqueeze(-1) >> shifts) & ((1 << bits)-1)).flatten(-2)
