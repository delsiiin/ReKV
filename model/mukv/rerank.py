"""Context-aware coarse-to-fine reranking for MuKV multi-granularity retrieval."""
from typing import Any, List, Tuple

import torch


Candidate = Tuple[torch.Tensor, float, Any, int]


@torch.inference_mode()
def rerank_with_context(
    query_vector: torch.Tensor,
    coarse_candidates: List[Candidate],
    medium_candidates: List[Candidate],
    fine_candidates: List[Candidate],
    *,
    alpha: float = 0.3,
    beta: float = 0.3,
    top_n: int = 5,
    reverse: bool = False,
) -> Tuple[List[Candidate], List[Candidate], List[Candidate]]:
    """Rerank medium and fine candidates using global scene context from top-N coarse blocks."""
    sorted_coarse = sorted(coarse_candidates, key=lambda x: x[1], reverse=True)
    top_n_coarse = sorted_coarse[:min(top_n, len(sorted_coarse))]

    if len(top_n_coarse) > 0:
        coarse_vectors = torch.stack([c[0] for c in top_n_coarse])
        global_context_vector = coarse_vectors.mean(dim=0)
    else:
        global_context_vector = query_vector

    reranked_medium = list(medium_candidates)
    for i, (repr_vec, orig_score, payload, idx) in enumerate(reranked_medium):
        consistency = torch.cosine_similarity(
            repr_vec.unsqueeze(0), global_context_vector.unsqueeze(0), dim=1
        ).item()
        reranked_score = (1.0 - alpha) * orig_score + alpha * consistency
        reranked_medium[i] = (repr_vec, reranked_score, payload, idx)

    reranked_fine = list(fine_candidates)
    for i, (repr_vec, orig_score, payload, idx) in enumerate(reranked_fine):
        consistency = torch.cosine_similarity(
            repr_vec.unsqueeze(0), global_context_vector.unsqueeze(0), dim=1
        ).item()
        reranked_score = (1.0 - beta) * orig_score + beta * consistency
        reranked_fine[i] = (repr_vec, reranked_score, payload, idx)

    coarse_sorted = sorted_coarse
    medium_sorted = sorted(reranked_medium, key=lambda x: x[1], reverse=True)
    fine_sorted = sorted(reranked_fine, key=lambda x: x[1], reverse=True)

    if reverse:
        medium_sorted = medium_sorted[::-1]
        fine_sorted = fine_sorted[::-1]
        coarse_sorted = coarse_sorted[::-1]

    return coarse_sorted, medium_sorted, fine_sorted
