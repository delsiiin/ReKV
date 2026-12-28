"""Question-local packed KV, retaining the snapshot's immutable GPU payloads."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .quantization import PackedKV
from .rotary import mrope_section_of, rotate_at, rotate_temporal_delta, temporal_delta_cos_sin


@dataclass(frozen=True, slots=True)
class HeadwiseRotaryCache:
    """Question-local caches with an independent logical length per KV head."""
    heads: tuple
    encoding_plan: object = None


@dataclass(frozen=True)
class AttentionChunk:
    key: object
    value: object
    ranks: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    positions: torch.Tensor | None = None

    @classmethod
    def create(cls, key, value, ranks, stored_positions, rope):
        delta = ranks - stored_positions
        angles = delta.float()[:, None] * rope.distance_scale * rope.inv_freq.to(ranks.device)
        if not isinstance(key, PackedKV):
            key = rotate_at(key, delta, rope)
            value = value.contiguous()
        ranks_c = ranks.contiguous()
        return cls(key, value, ranks_c, angles.cos().contiguous(), angles.sin().contiguous(), ranks_c)

    @classmethod
    def create_delta(cls, key, value, ranks, delta, rope, *, positions=None):
        half = rope.inv_freq.numel()
        ranks_c = ranks.contiguous()
        pos_c = ranks_c if positions is None else positions.contiguous()
        if delta == 0:
            cos = torch.ones((ranks.numel(), half), dtype=torch.float32, device=ranks.device)
            sin = torch.zeros((ranks.numel(), half), dtype=torch.float32, device=ranks.device)
            if not isinstance(key, PackedKV):
                key = key.contiguous()
                value = value.contiguous()
            return cls(key, value, ranks_c, cos, sin, pos_c)
        angles = torch.full((ranks.numel(), 1), float(delta), dtype=torch.float32, device=ranks.device)
        angles = angles * rope.distance_scale * rope.inv_freq.to(ranks.device)
        if not isinstance(key, PackedKV):
            key = rotate_at(key, torch.tensor(delta, dtype=torch.long, device=key.device), rope)
            value = value.contiguous()
        return cls(key, value, ranks_c, angles.cos().contiguous(), angles.sin().contiguous(), pos_c)

    @classmethod
    def create_mrope(cls, key, value, ranks, delta_t, rope, *, positions=None):
        cos, sin = temporal_delta_cos_sin(delta_t, ranks.numel(), rope, ranks.device)
        if not isinstance(key, PackedKV):
            if delta_t != 0:
                key = rotate_temporal_delta(key, delta_t, rope)
            else:
                key = key.contiguous()
            value = value.contiguous()
        ranks_c = ranks.contiguous()
        pos_c = ranks_c if positions is None else positions.contiguous()
        return cls(key, value, ranks_c, cos, sin, pos_c)


@dataclass(frozen=True)
class PackedRotaryCache:
    chunks: tuple
    length: int
    dtype: torch.dtype
    # Generated tokens share one dense tail, instead of one kernel per token.
    generated: int = 0
    # When set (3D M-RoPE QA), text tokens rotate from rope_base + generated.
    rope_base: int | None = None

    def append(self, key, value, rope):
        count = key.shape[-2]
        ranks = torch.arange(self.length, self.length + count, device=key.device)
        pos_start = self.length if self.rope_base is None else self.rope_base + self.generated
        positions = torch.arange(pos_start, pos_start + count, device=key.device)
        # New keys already use their logical positions. Dense chunks do not
        # read rotation tables; reuse a buffer instead of launching trig ops.
        dummy = key.new_empty((0, rope.inv_freq.numel()))
        chunk = AttentionChunk(key[0].contiguous(), value[0].contiguous(), ranks, dummy, dummy, positions)
        chunks = self.chunks
        if self.generated:
            tail = chunks[-1]
            tail_pos = tail.ranks if tail.positions is None else tail.positions
            chunk = AttentionChunk(torch.cat((tail.key, chunk.key), 1),
                                   torch.cat((tail.value, chunk.value), 1),
                                   torch.cat((tail.ranks, ranks)),
                                   dummy, dummy,
                                   torch.cat((tail_pos, positions)))
            chunks = chunks[:-1]
        return PackedRotaryCache((*chunks, chunk), self.length + count, self.dtype,
                                 self.generated + count, self.rope_base)

    def materialize(self):
        """Fallback for window rollover; returns keys with their actual post-rotation RoPE positions."""
        keys, values, ranks, positions = [], [], [], []
        for chunk in self.chunks:
            k, v = chunk.key, chunk.value
            if isinstance(k, PackedKV):
                k = k.dequantize(dtype=self.dtype)
                half = chunk.cos.shape[-1]
                part = k[..., :2*half].float()
                a, b = part.chunk(2, -1)
                cos = torch.cat((chunk.cos, chunk.cos), -1)
                sin = torch.cat((chunk.sin, chunk.sin), -1)
                k = torch.cat(((part*cos + torch.cat((-b, a), -1)*sin).to(self.dtype),
                               k[..., 2*half:]), -1)
                v = v.dequantize(dtype=self.dtype)
            keys.append(k)
            values.append(v)
            ranks.append(chunk.ranks)
            positions.append(chunk.ranks if chunk.positions is None else chunk.positions)
        ranks = torch.cat(ranks)
        positions = torch.cat(positions)
        # Coalesced K groups have masked padding between original frames.
        order = ranks.argsort()[:self.length]
        return (torch.cat(keys, 1)[:, order][None].contiguous(),
                torch.cat(values, 1)[:, order][None].contiguous(), positions[order])

    def attend(self, query, rope):
        from .packed_kernels import attention_chunks
        past = self.length - query.shape[-2]
        rope_start = past if self.rope_base is None else self.rope_base + self.generated - query.shape[-2]
        q = rotate_at(query, torch.arange(rope_start, rope_start + query.shape[-2], device=query.device), rope)
        return attention_chunks(q, self.chunks, past)


def coalesce(chunks):
    """Batch equal formats once per question, without decoding/requantizing.

    Pad K along tokens to complete each frame's last quantization group. V and
    ranks receive matching masked rows. Parameters remain byte-for-byte intact.
    This trades a question-local packed copy for fewer per-token launches.
    """
    groups = {}
    for chunk in chunks:
        k = chunk.key
        key = (k.bits, k.group_size) if isinstance(k, PackedKV) else (0, 0)
        groups.setdefault(key, []).append(chunk)
    merged = []
    for (bits, group), parts in groups.items():
        if len(parts) == 1:
            merged.append(parts[0])
            continue
        keys, values, ranks, cos, sin, positions = [], [], [], [], [], []
        for part in parts:
            k, v = part.key, part.value
            padding = (-k.shape[1]) % group if bits else 0
            if bits and padding:
                h, t, d = k.shape
                words = (t + padding) // (16 // bits)
                k = PackedKV(F.pad(k.data, (0, words-k.data.shape[-1])), k.scale, k.offset,
                             (h, t+padding, d), bits, group, 'channel')
                v = PackedKV(F.pad(v.data, (0, 0, 0, padding)),
                             F.pad(v.scale, (0, 0, 0, padding)), F.pad(v.offset, (0, 0, 0, padding)),
                             (h, t+padding, d), bits, group, 'token')
            keys.append(k)
            values.append(v)
            # F.pad's constant is converted through a float; INT64_MAX rounds
            # out of range and can become negative, accidentally unmasking it.
            ranks.append(F.pad(part.ranks, (0, padding), value=torch.iinfo(torch.int32).max) if padding else part.ranks)
            part_pos = part.ranks if part.positions is None else part.positions
            positions.append(F.pad(part_pos, (0, padding)) if padding else part_pos)
            cos.append(F.pad(part.cos, (0, 0, 0, padding)) if padding else part.cos)
            sin.append(F.pad(part.sin, (0, 0, 0, padding)) if padding else part.sin)
        if bits:
            h, _, d = keys[0].shape
            shape = (h, sum(k.shape[1] for k in keys), d)
            def combine(payloads, axis):
                dim = 2 if axis == 'channel' else 1
                return PackedKV(*(torch.cat([getattr(p, name) for p in payloads], dim)
                                  for name in ('data', 'scale', 'offset')),
                                shape, bits, group, axis)
            key, value = combine(keys, 'channel'), combine(values, 'token')
        else:
            key, value = torch.cat(keys, 1), torch.cat(values, 1)
        merged.append(AttentionChunk(key, value, torch.cat(ranks), torch.cat(cos), torch.cat(sin),
                                     torch.cat(positions)))
    return tuple(merged)


def from_frames(sink, frames, layer, rope, dtype, *, head=None, mrope_deltas=None, rope_deltas=None, qa_rope_base=None):
    key, value = sink
    if head is not None:
        key, value = key[head:head+1], value[head:head+1]
    is_mrope = mrope_section_of(rope) is not None
    ranks = torch.arange(key.shape[1], device=key.device)
    if ranks.numel():
        if is_mrope:
            chunks = [AttentionChunk.create_mrope(key, value, ranks, 0, rope)]
        elif rope_deltas is not None:
            chunks = [AttentionChunk.create_delta(key, value, ranks, 0, rope)]
        else:
            chunks = [AttentionChunk.create(key, value, ranks, ranks, rope)]
    else:
        chunks = []
    length = key.shape[1]
    for frame in frames:
        entry = frame.layers[layer]
        parts = list(entry.head_parts(head)) if head is not None else [
            (entry.high_k, entry.high_v, entry.high_indices),
            (entry.low_k, entry.low_v, entry.low_indices)]
        if not parts:
            continue
        indices = torch.cat([p[2] for p in parts])
        # high/low partitions are not chronological; ranks preserve the same
        # causal positions as materialize(). Storage itself need not be sorted.
        ranks = indices.argsort().argsort() + length
        offset = 0
        delta_t = 0 if (not is_mrope or mrope_deltas is None) else int(mrope_deltas.get(frame.frame_id, 0))
        delta_1d = 0 if (is_mrope or rope_deltas is None) else int(rope_deltas.get(frame.frame_id, 0))
        for k, v, ids in parts:
            rank = ranks[offset:offset+ids.numel()]
            offset += ids.numel()
            if ids.numel():
                if is_mrope:
                    pos = torch.full((ids.numel(),), frame.rope_start + delta_t, dtype=torch.long, device=ids.device)
                    chunks.append(AttentionChunk.create_mrope(k, v, rank, delta_t, rope, positions=pos))
                elif rope_deltas is not None:
                    pos = ids.long() + frame.rope_start + delta_1d
                    chunks.append(AttentionChunk.create_delta(k, v, rank, delta_1d, rope, positions=pos))
                else:
                    chunks.append(AttentionChunk.create(k, v, rank, ids.long()+frame.rope_start, rope))
        length += indices.numel()
    return PackedRotaryCache(coalesce(chunks), length, dtype, rope_base=qa_rope_base)
