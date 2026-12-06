"""Pre-RoPE VSB compression and PaR retrieval from LiveVLM/modules/cache_utils.py."""
import math

import torch
from transformers.models.qwen2.modeling_qwen2 import repeat_kv


def _attention_scores(query, keys):
    heads_per_kv = query.size(1) // keys.size(1)
    logits = query @ repeat_kv(keys, heads_per_kv).transpose(-1, -2) / math.sqrt(keys.size(-1))
    return logits.softmax(dim=-1, dtype=torch.float32).to(query.dtype).mean(dim=-2)


def _scatter_indices(ranked, keep, scatter_ratio):
    """Select independently per KV head and restore the original token order."""
    if scatter_ratio == 0:
        return ranked[..., :keep].sort().values
    ranked = ranked.squeeze(0)  # one video per worker
    heads, length = ranked.shape
    top = int(keep * (1 - scatter_ratio))
    bucket_width = (length + keep - 1) // keep
    buckets = ranked // bucket_width
    selected = torch.zeros_like(ranked, dtype=torch.bool)
    selected.scatter_(1, ranked[:, :top], True)
    occupied = selected.new_zeros(heads, keep)
    occupied.scatter_(1, buckets[:, :top], True)
    # The source excludes buckets occupied by the initial top tokens only.
    eligible = ~occupied.gather(1, buckets[:, top:])
    rows, cols = (eligible & (eligible.cumsum(1) <= keep - top)).nonzero(as_tuple=True)
    selected[rows, ranked[:, top:][rows, cols]] = True

    # Preserve the source fill ordering: rank entries are used as a score
    # at the corresponding column of the token mask.
    missing = keep - selected.sum(dim=1)
    if missing.gt(0).any():
        order = ((~selected).float() * (length + 1) - ranked.float()).argsort(descending=True)
        fill = torch.arange(length, device=ranked.device) < missing[:, None]
        selected |= torch.zeros_like(selected).scatter_(1, order, fill)
    return selected.nonzero(as_tuple=True)[1].reshape(1, heads, keep)


def compress(kv, query, prefix_len, config):
    keys, values = kv
    end = keys.size(2) - config.recent_tokens
    keep = config.cache_size - config.recent_tokens - prefix_len
    if keep == 0:
        return tuple(torch.cat((t[:, :, :prefix_len], t[:, :, end:]), dim=2) for t in kv)
    # Include the prefix in the softmax denominator and exclude recent keys.
    scores = _attention_scores(query[:, :, -32:], keys[:, :, :end])[:, :, prefix_len:]
    scores = scores.unflatten(1, (keys.size(1), -1)).mean(dim=2)
    indices = _scatter_indices(scores.argsort(descending=True), keep, config.scatter_ratio)
    gather = indices.unsqueeze(-1).expand(-1, -1, -1, keys.size(-1))
    return tuple(torch.cat((t[:, :, :prefix_len], t[:, :, prefix_len:end].gather(2, gather),
                            t[:, :, end:]), dim=2) for t in (keys, values))


def retrieve(kv, query, observation_len, prefix_len, config):
    """Select full chunks once on question prefill. Keep the remainder with the recent tail."""
    keys, values = kv
    chunk_size = config.chunk_size
    num_chunks = (keys.size(2) - config.recent_tokens - prefix_len) // chunk_size
    if num_chunks <= 0 or config.retr_ratio == 1:
        return kv
    end = prefix_len + num_chunks * chunk_size
    mean_keys = keys[:, :, prefix_len:end].unflatten(2, (num_chunks, chunk_size)).mean(dim=3)
    observed = query[:, :, :observation_len].mean(dim=2, keepdim=True)
    scores = _attention_scores(observed, mean_keys).unflatten(1, (keys.size(1), -1)).mean(dim=2)
    keep = int(num_chunks * config.retr_ratio)
    chunks = scores.argsort(descending=True)[..., :keep].sort().values
    indices = chunks.unsqueeze(-1) * chunk_size + torch.arange(chunk_size, device=keys.device)
    gather = indices.flatten(2).unsqueeze(-1).expand(-1, -1, -1, keys.size(-1))
    return tuple(torch.cat((t[:, :, :prefix_len], t[:, :, prefix_len:end].gather(2, gather),
                            t[:, :, end:]), dim=2) for t in (keys, values))
