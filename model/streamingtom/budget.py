"""FIFO byte budget for the persistent OQM cache across all decoder layers."""
import torch

from model.suprkv.accounting import MemoryLedger, fp16_kv_bytes_per_token
from .oqm import MemoryBlock


def _one_frame_block(layer):
    # Infer the real packed shapes/dtypes without running quantization on the GPU.
    key = layer.prefix[0]
    heads, dim = key.shape[1], key.shape[-1]
    keys = key.new_empty((1, heads, layer.config.oqm_group_size, dim), device='meta')
    block = layer.encode_block(keys.new_empty((1, heads * dim)), keys, keys)
    # Independent CPU storages let the ledger measure the same footprint as CUDA.
    return MemoryBlock(torch.empty_like(block.group_keys, device='cpu'),
                       tuple(torch.empty_like(t, device='cpu') for t in block.kv))


class CacheBudget:
    def __init__(self, layers, cache_size):
        self.layers = layers
        token_bytes = fp16_kv_bytes_per_token(layer.prefix for layer in layers)
        self.budget_bytes = cache_size * token_bytes
        self.ledger = MemoryLedger()
        self.ledger.add(layers)
        for layer in layers:
            self.ledger.add(layer.prefix)
        # Measure the same containers and tensor metadata as a one-frame commit.
        probes = [(_one_frame_block(layer),) for layer in layers]
        for history in probes:
            self.ledger.add(history)
        minimum = self.ledger.total // token_bytes + 1
        if cache_size < minimum:
            raise ValueError(f'cache_size must be at least {minimum} FP16-equivalent tokens '
                             'to hold the prefix and one complete frame')
        self._replace_histories(probes, [layer.blocks for layer in layers])

    def _replace_histories(self, before, after):
        # Keep shared blocks registered during the swap. Only new/removed blocks
        # require walking tensors and their underlying storages.
        for history in after:
            self.ledger.add(history)
        for history in before:
            self.ledger.remove(id(history))

    def commit(self, blocks):
        previous = [layer.blocks for layer in self.layers]
        histories = [(*history, block) for history, block in zip(previous, blocks, strict=True)]
        self._replace_histories(previous, histories)
        try:
            while self.ledger.total >= self.budget_bytes:
                oldest = [history[0] for history in histories]
                frame_bytes = sum(block.frame_bytes() for block in oldest)
                drop = (self.ledger.total - self.budget_bytes) // frame_bytes + 1
                if drop >= len(oldest[0].group_keys):
                    retained = [history[1:] for history in histories]
                else:
                    retained = [(history[0].keep_suffix(drop), *history[1:]) for history in histories]
                self._replace_histories(histories, retained)
                histories = retained
        except BaseException:
            # A failed allocation while compacting must leave this batch retryable.
            self._replace_histories(histories, previous)
            raise

        for layer, history in zip(self.layers, histories):
            layer.blocks = history
