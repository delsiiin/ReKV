"""ReKV attention with per-layer ragged retrieval and device-resident compressed KV."""
from dataclasses import dataclass
import importlib.util
import torch
from model.rekv.attention.dot_production_attention import get_multi_stage_dot_production_attention
from .rotary import mrope_section_of, rotate_at, rotate_at_3d
from .packed_attention import PackedRotaryCache, HeadwiseRotaryCache
from .ragged_cache import RaggedKVCache, supported as ragged_supported
from .segments import frame_query_mean, frame_query_stats
from .encoding_attention import supported as encoding_attention_supported, attend as encoding_attention
from .encoding_attention import EncodingSegments


_HAS_TRITON = importlib.util.find_spec('triton') is not None


@dataclass(slots=True)
class RotaryCache:
    """Post-RoPE keys with their actual rotation positions; values are unrotated."""
    key: torch.Tensor
    value: torch.Tensor
    positions: torch.Tensor
    # When set (3D M-RoPE QA), cached keys already carry their target 3D rotations
    # and subsequent text tokens rotate at qa_rope_base + arange(length).
    qa_rope_base: int | None = None

    def __iter__(self):
        return iter((self.key, self.value))

    def __getitem__(self, index):
        return (self.key, self.value)[index]


@dataclass(slots=True)
class EncodingKV:
    """Post-RoPE prefix used only by absolute-position video encoding.

    Cached keys already carry their original rotations. Unlike retrieval and
    sliding-window caches, this path never rebases them and needs no position
    tensor for the historical prefix.
    """
    key: torch.Tensor
    value: torch.Tensor


@dataclass(slots=True)
class EncodeLayer:
    past: RotaryCache | EncodingKV | HeadwiseRotaryCache
    captured: object = None
    score_key: object = None
    position_start: int = 0
    capture_scores: bool = True
    capture_frame_query: bool = False
    capture_query_stats: bool = False
    capture_prefix_surprise: bool = False
    frame_query: object = None
    prefix_surprise: object = None
    # Absolute position for full-prefix video encoding. None retains the
    # sliding-window path used by compatibility callers.
    next_position: int | None = None
    # Canonical storage position when the encoding view has rolled over inside
    # max_position_embeddings while persistent cache keeps monotonic rope_start.
    store_position: int | None = None
    # Explicit [3, length] 3D M-RoPE positions for Qwen2.5-VL video encoding.
    positions: torch.Tensor | None = None
    # Number of leading text-sink tokens in `past`, excluded from video-history length calibration.
    sink_tokens: int = 0


@dataclass(slots=True)
class RetrieveLayer:
    snapshot: object
    layer: int
    topk: int
    hits: set
    profiler: object = None
    observe_headwise: bool = False
    rotary_tables: dict | None = None
    max_position_embeddings: int | None = None
    qa_reserved_tokens: int = 0
    head_activations: dict | None = None
    budget_tokens: int | None = None


def streaming_attention_forward(n_local, n_init, fattn=True, packed_attention=False, **kwargs):
    Attn, use_fattn = get_multi_stage_dot_production_attention(fattn)

    def forward(self, query, key_value, position_bias, use_cache, past_key_value,
                project_q, project_k, project_v, attention_out, dim_head, num_heads, num_heads_kv):
        window = getattr(self, '_streaming_n_local', n_local)
        batch, length, _ = query.shape
        q = project_q(query).view(batch, length, num_heads, dim_head).transpose(1, 2).contiguous()
        k = project_k(key_value).view(batch, -1, num_heads_kv, dim_head).transpose(1, 2).contiguous()
        v = project_v(key_value).view(batch, -1, num_heads_kv, dim_head).transpose(1, 2).contiguous()
        retrieving = isinstance(past_key_value, RetrieveLayer)
        encoding = isinstance(past_key_value, EncodeLayer)
        if encoding and (past_key_value.next_position is not None or past_key_value.positions is not None):
            # Every resident token participates, including dequantized history.
            # Keep original RoPE positions after pruning, even when individual
            # KV heads retain different numbers of tokens.
            context = past_key_value
            # When batch==1 and transpose(1,2).contiguous() allocated fresh storage (num_heads_kv>1 and length>1),
            # raw k/v own independent contiguous buffers and are never mutated in-place.
            fresh_kv = (batch == 1 and num_heads_kv > 1 and length > 1)
            if context.capture_scores:
                context.score_key = k[0].detach() if fresh_kv else k[0].detach().clone()
            if context.capture_query_stats:
                context.frame_query = frame_query_stats(q[0])
            elif context.capture_frame_query:
                context.frame_query = frame_query_mean(q[0])
            if context.positions is not None:
                q = rotate_at_3d(q, context.positions, position_bias)
                k = rotate_at_3d(k, context.positions, position_bias)
                context.position_start = int(context.positions[0, 0].item())
                context.captured = (
                    k[0].detach() if batch == 1 else k[0].detach().clone(),
                    v[0].detach() if fresh_kv else v[0].detach().clone(),
                )
            else:
                raw_k = k
                positions = torch.arange(context.next_position, context.next_position + length, device=q.device)
                q = rotate_at(q, positions, position_bias)
                k = rotate_at(raw_k, positions, position_bias)
                store_pos = context.store_position
                if store_pos is not None and store_pos != context.next_position:
                    store_positions = torch.arange(store_pos, store_pos + length, device=q.device)
                    stored_k = rotate_at(raw_k, store_positions, position_bias)
                    context.position_start = store_pos
                    context.captured = (
                        stored_k[0].detach() if batch == 1 else stored_k[0].detach().clone(),
                        v[0].detach() if fresh_kv else v[0].detach().clone(),
                    )
                else:
                    context.position_start = context.next_position
                    context.captured = (
                        k[0].detach() if batch == 1 else k[0].detach().clone(),
                        v[0].detach() if fresh_kv else v[0].detach().clone(),
                    )
            attn_type = Attn if dim_head in (16, 32, 64, 128) else get_multi_stage_dot_production_attention(False)[0]

            def _pytorch_prefix_surprise(hq, hk, past_k, sink_tokens=0):
                """Exact FP32 sink-decoupled length-invariant Bayesian prefix surprise matching `_attend_gqa`."""
                ln2 = 0.6931471805599453
                past_len = past_k.shape[-2]
                cur_len = hk.shape[-2]
                sink_eff = min(max(int(sink_tokens), 0), past_len)
                n_vid = past_len - sink_eff
                if past_len <= 0:
                    return hq.new_full((hk.shape[1],), ln2, dtype=torch.float32)
                qf = hq[0].float()
                kf_past = past_k[0].float()
                kf_cur = hk[0].float()
                kv_h = kf_cur.shape[0]
                grp = qf.shape[0] // kv_h
                scale = 1.0 / (qf.shape[-1] ** 0.5)
                qf_g = qf.view(kv_h, grp, cur_len, -1)
                logits_self = torch.einsum('hgmd,hnd->hgmn', qf_g, kf_cur) * scale
                causal = torch.triu(torch.ones((cur_len, cur_len), dtype=torch.bool, device=hq.device), diagonal=1)
                logits_self = logits_self.masked_fill(causal, float('-inf'))
                lse_self = torch.logsumexp(logits_self, dim=-1)
                if n_vid > 0:
                    logits_vid = torch.einsum('hgmd,hnd->hgmn', qf_g, kf_past[:, sink_eff:]) * scale
                    lse_vid = torch.logsumexp(logits_vid, dim=-1)
                    lse_vis = torch.logaddexp(lse_vid, lse_self)
                    t_idx = torch.arange(1, cur_len + 1, dtype=torch.float32, device=hq.device).view(1, 1, cur_len)
                    x_surp = (lse_self - lse_vid) + torch.log(float(n_vid) / t_idx)
                    s_vid = torch.nn.functional.softplus(x_surp)
                else:
                    lse_vis = lse_self
                    s_vid = torch.full_like(lse_self, ln2)
                if sink_eff > 0:
                    logits_sink = torch.einsum('hgmd,hnd->hgmn', qf_g, kf_past[:, :sink_eff]) * scale
                    lse_sink = torch.logsumexp(logits_sink, dim=-1)
                    p_vis = torch.sigmoid(lse_vis - lse_sink)
                else:
                    p_vis = torch.ones_like(lse_vis)
                return (p_vis * s_vid).mean(dim=(1, 2)).detach()

            def attend(hq, hk, hv, past):
                if isinstance(past, EncodingSegments):
                    past = past.materialize()
                keys = torch.cat((past.key, hk), -2)
                values = torch.cat((past.value, hv), -2)
                attention = attn_type(hq.shape, hq.dtype, hq.device)
                attention.append(hq, keys, values, sliding_window=keys.shape[-2], end=True)
                return attention.get_result()[0]

            if isinstance(context.past, HeadwiseRotaryCache):
                if num_heads % num_heads_kv or len(context.past.heads) != num_heads_kv:
                    raise ValueError('Invalid headwise encoding prefix')
                if use_fattn and encoding_attention_supported(q):
                    surprise_buf = (
                        torch.zeros((num_heads_kv,), dtype=torch.float32, device=q.device)
                        if context.capture_prefix_surprise else None
                    )
                    result = encoding_attention(
                        q, k, v, context.past.heads,
                        plan=context.past.encoding_plan,
                        surprise_out=surprise_buf,
                        sink_tokens=context.sink_tokens,
                    )
                    if surprise_buf is not None:
                        context.prefix_surprise = surprise_buf
                else:
                    group = num_heads // num_heads_kv
                    s_parts = [] if context.capture_prefix_surprise else None
                    outs = []
                    for h, past in enumerate(context.past.heads):
                        mat_past = past.materialize() if isinstance(past, EncodingSegments) else past
                        hq_h = q[:, h*group:(h+1)*group]
                        hk_h = k[:, h:h+1]
                        hv_h = v[:, h:h+1]
                        if s_parts is not None:
                            s_parts.append(_pytorch_prefix_surprise(
                                hq_h, hk_h, mat_past.key, sink_tokens=context.sink_tokens))
                        outs.append(attend(hq_h, hk_h, hv_h, mat_past))
                    if s_parts is not None:
                        context.prefix_surprise = torch.cat(s_parts, dim=0)
                    result = torch.cat(outs, 1)
            elif isinstance(context.past, (RotaryCache, EncodingKV)):
                mat_past = context.past.materialize() if isinstance(context.past, EncodingSegments) else context.past
                if context.capture_prefix_surprise:
                    context.prefix_surprise = _pytorch_prefix_surprise(
                        q, k, mat_past.key, sink_tokens=context.sink_tokens)
                result = attend(q, k, v, mat_past)
            else:
                raise ValueError('Full-prefix encoding requires explicit post-RoPE KV')
            result = result.transpose(1, 2).reshape(batch, length, num_heads*dim_head)
            return attention_out(result), context
        # Compression produces distinct token sequences per KV head. Each GQA
        # group keeps its own RoPE coordinates and cache length. Batch supported
        # CUDA inference; retain the dense/packed/sliding compatibility paths.
        is_mrope = mrope_section_of(position_bias) is not None
        headwise_past = past_key_value if isinstance(past_key_value, (HeadwiseRotaryCache, RaggedKVCache)) else None
        if retrieving and (is_mrope or past_key_value.budget_tokens is not None or past_key_value.observe_headwise or any(
                f.layers[past_key_value.layer].high_offsets is not None for f in past_key_value.snapshot.frames)):
            use_packed = (packed_attention and q.is_cuda and batch == 1
                          and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                          and torch.version.cuda is not None and dim_head <= 256
                          and 0 < position_bias.inv_freq.numel()*2 <= dim_head
                          and _HAS_TRITON
                          and not torch.is_grad_enabled())
            headwise_past, ids = past_key_value.snapshot.retrieve_layer(
                past_key_value.layer, q, past_key_value.topk, past_key_value.profiler,
                position_bias=position_bias, packed=use_packed, headwise=True,
                batched=not use_packed and ragged_supported(q)
                        and 0 < position_bias.inv_freq.numel()*2 <= dim_head,
                max_position_embeddings=past_key_value.max_position_embeddings,
                qa_reserved_tokens=past_key_value.qa_reserved_tokens,
                head_activations=past_key_value.head_activations,
                **({'budget_tokens': past_key_value.budget_tokens} if past_key_value.budget_tokens is not None else {}),
                **({'rotary_tables': past_key_value.rotary_tables} if past_key_value.rotary_tables is not None else {}),
                **({'question_key': k} if past_key_value.budget_tokens is not None or past_key_value.observe_headwise else {}))
            past_key_value.hits.update(ids)
        if isinstance(headwise_past, RaggedKVCache):
            if ragged_supported(q) and headwise_past.max_length + length <= window:
                result = headwise_past.attend(q, k, v, position_bias, commit=not retrieving)
                result = result.transpose(1, 2).reshape(batch, length, num_heads*dim_head)
                return attention_out(result), headwise_past
            headwise_past = headwise_past.as_headwise()
        if headwise_past is not None:
            if num_heads % num_heads_kv or len(headwise_past.heads) != num_heads_kv:
                raise ValueError('Invalid headwise GQA cache')
            outputs, updated = [], []
            group = num_heads // num_heads_kv
            for head, past in enumerate(headwise_past.heads):
                hq = q[:, head*group:(head+1)*group].transpose(1, 2).reshape(batch, length, group*dim_head)
                hk = k[:, head:head+1].transpose(1, 2).reshape(batch, -1, dim_head)
                hv = v[:, head:head+1].transpose(1, 2).reshape(batch, -1, dim_head)
                result, current = forward(self, hq, hk, position_bias, use_cache, past,
                                          lambda _: hq, lambda _: hk, lambda _: hv, lambda x: x,
                                          dim_head, group, 1)
                outputs.append(result)
                updated.append(current)
            return attention_out(torch.cat(outputs, -1)), (headwise_past if retrieving else
                                                          HeadwiseRotaryCache(tuple(updated)))
        # QA normally fits in its deliberately enlarged window. Keep compressed
        # payloads through prefill and decode; fall back to the established
        # sliding/sink implementation if the window is exceeded.
        packed_past = past_key_value if isinstance(past_key_value, PackedRotaryCache) else None
        if (retrieving and packed_attention and q.is_cuda and batch == 1
                and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and torch.version.cuda is not None and dim_head <= 256
                and 0 < position_bias.inv_freq.numel()*2 <= dim_head
                and _HAS_TRITON
                and not torch.is_grad_enabled()):
            packed_past, ids = past_key_value.snapshot.retrieve_layer(
                past_key_value.layer, q, past_key_value.topk, past_key_value.profiler,
                position_bias=position_bias, packed=True,
                max_position_embeddings=past_key_value.max_position_embeddings,
                qa_reserved_tokens=past_key_value.qa_reserved_tokens,
                head_activations=past_key_value.head_activations)
            past_key_value.hits.update(ids)
        if packed_past is not None:
            total = packed_past.length + k.shape[-2]
            if total <= window and not torch.is_grad_enabled():
                pos_start = (packed_past.length if packed_past.rope_base is None
                             else packed_past.rope_base + packed_past.generated)
                positions = torch.arange(pos_start, pos_start + k.shape[-2], device=q.device)
                current = packed_past.append(rotate_at(k, positions, position_bias), v, position_bias)
                result = current.attend(q, position_bias)
                result = result.transpose(1, 2).reshape(batch, length, num_heads*dim_head)
                return attention_out(result), packed_past if retrieving else current
            pk, pv, positions = packed_past.materialize()
            next_base = None if packed_past.rope_base is None else packed_past.rope_base + packed_past.generated
            if not retrieving or (is_mrope and next_base is not None):
                past_key_value = RotaryCache(pk, pv, positions, qa_rope_base=next_base)
        retrieved_dense = False
        if retrieving and packed_past is None and position_bias is not None and not is_mrope:
            pk, pv, ids, positions = past_key_value.snapshot.retrieve_layer(
                past_key_value.layer, q, past_key_value.topk, past_key_value.profiler,
                position_bias=position_bias, with_rope_positions=True,
                max_position_embeddings=past_key_value.max_position_embeddings,
                qa_reserved_tokens=past_key_value.qa_reserved_tokens,
                head_activations=past_key_value.head_activations)
            past_key_value.hits.update(ids)
            retrieved_dense = True
            selected_ids = set(ids)
            selected_frames = [f for f in past_key_value.snapshot.frames if f.frame_id in selected_ids]
            _, qa_base = past_key_value.snapshot._rope1d_layout(
                past_key_value.snapshot.sink[past_key_value.layer][0].shape[1],
                selected_frames,
                past_key_value.max_position_embeddings,
                past_key_value.qa_reserved_tokens,
            )
            if qa_base is not None:
                past_key_value = RotaryCache(pk, pv, positions, qa_rope_base=qa_base)
        if (isinstance(past_key_value, RotaryCache) and past_key_value.qa_rope_base is not None
                and (is_mrope or past_key_value.key.shape[-2] + length <= window)):
            # Preserved/frame-aligned RoPE QA path (3D M-RoPE or 1D RoPE): cached keys
            # already carry their target rotations; QA text tokens rotate at qa_rope_base + arange(length).
            pk, pv = past_key_value
            base = past_key_value.qa_rope_base
            text_positions = torch.arange(base, base + length, device=q.device)
            lq = rotate_at(q, text_positions, position_bias)
            lk = rotate_at(k, text_positions, position_bias)
            keys = torch.cat([pk, lk], -2)
            values = torch.cat([pv, v], -2)
            attn_type = Attn if dim_head in (16, 32, 64, 128) else get_multi_stage_dot_production_attention(False)[0]
            attn = attn_type(lq.shape, lq.dtype, lq.device)
            attn.append(lq, keys, values, sliding_window=keys.shape[-2], end=True)
            result, _ = attn.get_result()
            result = result.transpose(1, 2).reshape(batch, length, num_heads*dim_head)
            if retrieving:
                return attention_out(result), past_key_value
            updated_positions = torch.cat((past_key_value.positions, text_positions))
            updated = RotaryCache(keys, values, updated_positions, qa_rope_base=base + length)
            return attention_out(result), updated
        if retrieving:
            if packed_past is None and not retrieved_dense:
                pk, pv, ids, positions = past_key_value.snapshot.retrieve_layer(
                    past_key_value.layer, q, past_key_value.topk, past_key_value.profiler,
                    position_bias=position_bias, with_rope_positions=True,
                    head_activations=past_key_value.head_activations)
                past_key_value.hits.update(ids)
        elif encoding:
            if not isinstance(past_key_value.past, RotaryCache):
                raise ValueError('Streaming encoding requires post-RoPE keys with explicit positions')
            pk, pv = past_key_value.past
            positions = past_key_value.past.positions
            if past_key_value.capture_scores:
                past_key_value.score_key = k[0].detach().clone()
            if past_key_value.capture_frame_query:
                past_key_value.frame_query = frame_query_mean(q[0])
        elif past_key_value is None:
            pk, pv = k[:, :, :0], v[:, :, :0]
            positions = torch.empty(0, dtype=torch.long, device=q.device)
        else:
            if not isinstance(past_key_value, RotaryCache):
                raise ValueError('Streaming decoding requires post-RoPE keys with explicit positions')
            pk, pv = past_key_value
            positions = past_key_value.positions
        total = pk.shape[-2] + k.shape[-2]
        local_start = max(0, total-length-window)
        new_positions = torch.arange(pk.shape[-2]-local_start, total-local_start, device=q.device)
        # Capture exactly the rotated K used by the local attention stage.
        k = rotate_at(k, new_positions, position_bias)
        if encoding:
            past_key_value.position_start = pk.shape[-2]-local_start
            past_key_value.captured = (k[0].detach().clone(), v[0].detach().clone())
        cached_positions = torch.cat((positions, new_positions))
        k, v = torch.cat([pk, k], -2), torch.cat([pv, v], -2)
        # Match ReKV's sliding local attention plus the complementary sink stage.
        lk, lv = k[:, :, local_start:], v[:, :, local_start:]
        target_positions = torch.arange(lk.shape[-2], device=q.device)
        # R(target - stored) R(stored) K = R(target) K. Never apply the
        # full target rotation again to an already rotated cached key.
        lk = rotate_at(lk, target_positions-cached_positions[local_start:], position_bias)
        lq = rotate_at(q, target_positions[-length:], position_bias)
        # The existing flash implementation only supports these head sizes.
        # Keep the packed backend's larger/non-power-of-two heads usable when
        # crossing back to the dense sliding-window path.
        attn_type = Attn if dim_head in (16, 32, 64, 128) else get_multi_stage_dot_production_attention(False)[0]
        attn = attn_type(lq.shape, lq.dtype, lq.device)
        attn.append(lq, lk, lv, sliding_window=window)
        if total > window:
            iq = rotate_at(q, torch.full((length,), window-1, device=q.device), position_bias)
            # ReKV's complementary sink stage uses zero-position keys.
            ik = rotate_at(k[:, :, :n_init], -cached_positions[:n_init], position_bias)
            iv = v[:, :, :n_init].contiguous()
        else:
            iq, ik, iv = q, k[:, :, :0], v[:, :, :0]
        attn.append(iq, ik, iv, end=True,
                    sliding_window=(total-length, window), complement_sliding_window=True)
        result, _ = attn.get_result()
        result = result.transpose(1, 2).reshape(batch, length, num_heads*dim_head)
        if encoding:
            updated = past_key_value  # Device-resident capture; the caller owns canonical storage.
        elif retrieving:
            updated = RotaryCache(pk, pv, positions)  # Retrieval query is not added to video memory.
        elif total <= n_init+window:
            updated = RotaryCache(k, v, cached_positions)
        else:
            updated = RotaryCache(torch.cat([k[:, :, :n_init], k[:, :, -window:]], -2),
                                  torch.cat([v[:, :, :n_init], v[:, :, -window:]], -2),
                                  torch.cat([cached_positions[:n_init], cached_positions[-window:]]))
        return attention_out(result), updated

    return forward
