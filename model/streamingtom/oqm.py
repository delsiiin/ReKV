"""Online Quantized Memory for one video and one decoder layer."""
from typing import NamedTuple

import torch
import torch.nn.functional as F


class MemoryBlock(NamedTuple):
    group_keys: torch.Tensor
    kv: tuple[torch.Tensor, ...]

    def keep_suffix(self, start):
        # A slice alone would keep the whole evicted batch's storage alive.
        return MemoryBlock(self.group_keys[start:].clone(memory_format=torch.contiguous_format),
                           tuple(t[:, :, start:].clone(memory_format=torch.contiguous_format) for t in self.kv))

    def frame_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.group_keys, *self.kv)) // len(self.group_keys)


class LayerMemory:
    __slots__ = ('config', 'prefix', 'blocks')

    def __init__(self, config, prefix):
        self.config = config
        self.prefix = prefix  # Unquantized post-RoPE system/user KV.
        self.blocks = [] if config.cache_size is None else ()

    def _pack(self, groups):
        # [K/V, heads, frames, retained patches, head_dim]. Each channel has
        # its own min and scale across the retained tokens of one frame.
        bits = self.config.oqm_quantization_bits
        levels = (1 << bits) - 1
        mins = groups.amin(dim=3, keepdim=True)
        scales = ((groups.amax(dim=3, keepdim=True) - mins) / levels).clamp_min(1e-8)
        codes = ((groups - mins) / scales).clamp(0, levels).round().to(torch.uint8)
        per_byte = 8 // bits
        codes = codes.unflatten(3, (-1, per_byte))
        shifts = (torch.arange(per_byte, device=codes.device) * bits).view(-1, 1)
        packed = (codes << shifts).sum(dim=4).to(torch.uint8)
        return packed, scales, mins

    def _unpack(self, block):
        if not self.config.oqm_enable_quantization:
            return block[0]
        packed, scales, mins = block
        bits = self.config.oqm_quantization_bits
        shifts = (torch.arange(8 // bits, device=packed.device) * bits).view(-1, 1)
        codes = ((packed.unsqueeze(4) >> shifts) & ((1 << bits) - 1)).flatten(3, 4)
        return codes.to(scales.dtype) * scales + mins

    def encode_block(self, group_keys, keys, values):
        group_size = self.config.oqm_group_size
        groups = torch.cat((keys, values), dim=0).unflatten(2, (-1, group_size))
        kv = self._pack(groups) if self.config.oqm_enable_quantization else (groups,)
        return MemoryBlock(group_keys, kv)

    def select(self, query):
        # Average GQA heads within each KV head, then average question tokens.
        keys = torch.cat([block.group_keys for block in self.blocks])
        heads = self.prefix[0].shape[1]
        query = query[0].unflatten(0, (heads, -1)).mean(1).mean(1).reshape(-1)
        size = self.config.oqm_group_size
        count = (self.config.oqm_retrieval_max_tokens + size - 1) // size
        if count >= len(keys):
            return torch.arange(len(keys), device=keys.device)
        scores = F.normalize(keys.float(), dim=1) @ F.normalize(query.float(), dim=0)
        return scores.topk(count, sorted=False).indices.sort().values

    def _with_prefix(self, visual):
        keys, values = visual.flatten(2, 3).split(1, dim=0)
        return torch.cat((self.prefix[0], keys), dim=2), torch.cat((self.prefix[1], values), dim=2)

    def retrieve(self, indices):
        # Gather in packed form, and dequantize only the selected frame groups.
        parts_by_kind = zip(*(block.kv for block in self.blocks))
        selected = tuple(torch.cat(parts, dim=2).index_select(2, indices) for parts in parts_by_kind)
        return self._with_prefix(self._unpack(selected))

    def window(self):
        if not self.blocks:
            return self.prefix
        # The reference's unquantized ablation keeps the entire encode history.
        if not self.config.oqm_enable_quantization:
            return self._with_prefix(torch.cat([block.kv[0] for block in self.blocks], dim=2))
        remaining = self.config.oqm_sliding_window_size // self.config.oqm_group_size
        recent = []
        for block in reversed(self.blocks):
            take = min(remaining, len(block.group_keys))
            recent.append(self._unpack(tuple(t[:, :, -take:] for t in block.kv)))
            remaining -= take
            if remaining == 0:
                break
        return self._with_prefix(torch.cat(recent[::-1], dim=2))
