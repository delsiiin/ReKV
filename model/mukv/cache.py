"""Multi-granularity CPU-offloaded KV cache store for MuKV."""
from typing import Iterable, List, Tuple

import numpy as np
import torch


class MuKVMultiGrainKVCache:
    """Store and retrieve compressed KV blocks independently at each granularity."""

    def __init__(self, granularities: Iterable[int], device: torch.device | str = 'cuda'):
        self.granularities = tuple(int(g) for g in granularities)
        self.device = torch.device(device)
        self.kv_stores = {
            gran: {
                'keys': [],               # List[List[(k_cpu, v_cpu)]]
                'repr_vectors': [],       # List[torch.Tensor]
                'token_indices': [],      # List[torch.Tensor]
                'compression_stats': [],  # List[dict]
            }
            for gran in self.granularities
        }

    def store_kv_cache(
        self,
        granularity: int,
        kv_layers: List[Tuple[torch.Tensor, torch.Tensor]],
        repr_vector: torch.Tensor,
        token_indices: torch.Tensor,
        compression_info: dict,
    ):
        kv_layers_cpu = [(k.detach().cpu(), v.detach().cpu()) for k, v in kv_layers]
        repr_cpu = repr_vector.detach().cpu()
        indices_cpu = token_indices.detach().cpu()

        store = self.kv_stores[granularity]
        store['keys'].append(kv_layers_cpu)
        store['repr_vectors'].append(repr_cpu)
        store['token_indices'].append(indices_cpu)
        store['compression_stats'].append(compression_info)

    def materialize_block(
        self,
        granularity: int,
        block_idx: int,
        device: torch.device | str | None = None,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        target = self.device if device is None else torch.device(device)
        kv_layers_cpu = self.kv_stores[granularity]['keys'][block_idx]
        return [(k.to(target), v.to(target)) for k, v in kv_layers_cpu]

    def retrieve_candidates(
        self,
        granularity: int,
        query_vector: torch.Tensor,
        topk: int,
        *,
        device: torch.device | str | None = None,
    ) -> List[Tuple[torch.Tensor, float, int]]:
        """Return top-k `(repr_vec_on_device, cosine_score, block_idx)` candidates."""
        target = self.device if device is None else torch.device(device)
        store = self.kv_stores[granularity]
        repr_list = store['repr_vectors']
        if not repr_list or topk <= 0:
            return []

        repr_tensors = torch.stack(repr_list).to(target)
        query_gpu = query_vector.to(target)
        similarities = torch.cosine_similarity(query_gpu.unsqueeze(0), repr_tensors, dim=1)

        actual_topk = min(topk, len(similarities))
        scores, indices = torch.topk(similarities, actual_topk)
        candidates = []
        for score, idx in zip(scores, indices):
            block_idx = int(idx.item())
            candidates.append((repr_tensors[block_idx], float(score.item()), block_idx))
        return candidates

    def retrieve_kv_cache(
        self,
        granularity: int,
        query_vector: torch.Tensor,
        topk: int,
    ) -> List[List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Single-stage top-k retrieval returning materialized GPU KV blocks."""
        candidates = self.retrieve_candidates(granularity, query_vector, topk)
        return [self.materialize_block(granularity, block_idx) for _, _, block_idx in candidates]

    def memory_bytes(self) -> int:
        total_bytes = 0
        for gran in self.granularities:
            store = self.kv_stores[gran]
            for kv_layers_cpu in store['keys']:
                for k, v in kv_layers_cpu:
                    total_bytes += k.numel() * k.element_size()
                    total_bytes += v.numel() * v.element_size()
            for repr_vec in store['repr_vectors']:
                total_bytes += repr_vec.numel() * repr_vec.element_size()
        return total_bytes

    def get_stats(self) -> dict:
        stats = {}
        for gran in self.granularities:
            store = self.kv_stores[gran]
            n_blocks = len(store['keys'])
            if n_blocks > 0:
                avg_tokens = float(np.mean([len(indices) for indices in store['token_indices']]))
                avg_ratio = avg_tokens / gran if gran > 0 else 0.0
            else:
                avg_tokens = 0.0
                avg_ratio = 0.0
            stats[gran] = {
                'n_blocks': n_blocks,
                'avg_tokens_per_block': avg_tokens,
                'avg_keep_ratio': avg_ratio,
            }
        return stats
