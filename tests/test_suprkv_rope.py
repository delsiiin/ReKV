"""Post-RoPE storage, independent pre-RoPE scoring, and sliding/retrieval rebasing."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import weakref

import torch

from model.rekv.attention.rope import RotaryEmbeddingESM
from model.rekv.attention.dot_production_attention.torch_impl import TorchMultiStageDotProductionAttention
from model.suprkv.attention import EncodeLayer, RetrieveLayer, RotaryCache, streaming_attention_forward
from model.suprkv.cache import StreamingKVCache
from model.suprkv.quantization import PackedKV
from model.suprkv.rotary import rotate_at
from model.suprkv.segments import summary_scores


def reference_rotate(x, positions, rope):
    """Independent rotation matrix reference, including partial rotary dimensions."""
    half = rope.inv_freq.numel()
    angle = positions[..., None].float() * rope.distance_scale * rope.inv_freq
    a, b = x[..., :half].float(), x[..., half:2*half].float()
    return torch.cat((a*angle.cos()-b*angle.sin(),
                      a*angle.sin()+b*angle.cos(), x[..., 2*half:].float()), -1).to(x.dtype)


def legacy_attention(q, raw_k, value, rope, window, sink):
    """Previous raw-K path, used only as an uncompressed attention oracle."""
    start = max(0, raw_k.shape[-2]-q.shape[-2]-window)
    local_k = raw_k[:, :, start:]
    lq, lk = rope(q, local_k)
    attention = TorchMultiStageDotProductionAttention(lq.shape, q.dtype, q.device)
    attention.append(lq, lk, value[:, :, start:], sliding_window=window)
    if raw_k.shape[-2] > window:
        iq = rope.apply_rotary_pos_emb_one_angle(q, window)
        ik, iv = raw_k[:, :, :sink], value[:, :, :sink]
    else:
        iq, ik, iv = q, raw_k[:, :, :0], value[:, :, :0]
    attention.append(iq, ik, iv, sliding_window=(raw_k.shape[-2]-q.shape[-2], window),
                     complement_sliding_window=True, end=True)
    return attention.get_result()[0]


class PostRoPETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.rope = RotaryEmbeddingESM(8, base=10000, distance_scale=.7)

    def forward(self, q, k, v, past=None, window=4, sink=2, fattn=False):
        # Explicit projections allow independent Q/K/V and GQA head counts.
        flatten = lambda x: x.transpose(1, 2).flatten(-2)
        fn = streaming_attention_forward(window, sink, fattn=fattn)
        output, updated = fn(SimpleNamespace(), flatten(q), flatten(k), self.rope, True, past,
            lambda _: flatten(q), lambda _: flatten(k), lambda _: flatten(v), lambda x: x,
            q.shape[-1], q.shape[1], k.shape[1])
        return output.view(1, q.shape[-2], q.shape[1], q.shape[-1]).transpose(1, 2), updated

    def test_incremental_attention_matches_raw_reference_across_window_rollover(self):
        past = None
        raw_k, values = torch.empty(1, 2, 0, 8), torch.empty(1, 2, 0, 8)
        for length in (2, 3, 3, 1, 1, 3):
            q, k, v = torch.randn(1, 4, length, 8), torch.randn(1, 2, length, 8), torch.randn(1, 2, length, 8)
            raw_k, values = torch.cat((raw_k, k), -2), torch.cat((values, v), -2)
            expected = legacy_attention(q, raw_k, values, self.rope, 4, 2)
            actual, past = self.forward(q, k, v, past)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            self.assertIsInstance(past, RotaryCache)
            if raw_k.shape[-2] > 6:
                raw_k = torch.cat((raw_k[:, :, :2], raw_k[:, :, -4:]), -2)
                values = torch.cat((values[:, :, :2], values[:, :, -4:]), -2)
            torch.testing.assert_close(past.key, reference_rotate(raw_k, past.positions, self.rope),
                                       rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(past.value, values)

    def test_capture_uses_actual_rotated_key_and_separate_raw_scoring_copy(self):
        sink_raw = torch.randn(1, 2, 2, 8)
        sink_v = torch.randn_like(sink_raw)
        sink_positions = torch.arange(2)
        context = EncodeLayer(RotaryCache(reference_rotate(sink_raw, sink_positions, self.rope),
                                        sink_v, sink_positions))
        q, k, v = torch.randn(1, 4, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)
        actual, _ = self.forward(q, k, v, context)
        expected = legacy_attention(q, torch.cat((sink_raw, k), -2), torch.cat((sink_v, v), -2), self.rope, 4, 2)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(context.score_key, k[0], rtol=0, atol=0)
        torch.testing.assert_close(context.captured[0], reference_rotate(k, torch.arange(2, 6), self.rope)[0])
        torch.testing.assert_close(context.captured[1], v[0], rtol=0, atol=0)
        self.assertEqual(context.position_start, 2)
        self.assertFalse(torch.allclose(context.score_key, context.captured[0]))
        context.capture_scores, context.score_key = False, None
        self.forward(q, k, v, context)
        self.assertIsNone(context.score_key)

    def make_partitioned(self):
        cache = StreamingKVCache([(torch.zeros(2, 2, 8), torch.zeros(2, 2, 8))],
                                 100000, 4, group_size=8, compression_granularity="head")
        raw = torch.zeros(2, 4, 8, dtype=torch.float16)
        raw[:, :, 0] = torch.tensor([3., -2., 1., -4.])
        post = reference_rotate(raw, torch.arange(10, 14), self.rope)
        value = torch.randn_like(raw)
        cache.append_frame(0., [(post, value)], score_keys=[raw], rope_start=10)
        return cache, raw, post, value

    def test_partition_scores_raw_but_packs_post_rope_and_releases_raw(self):
        cache, raw, post, value = self.make_partitioned()
        query = torch.ones(2, 4, 8)
        self.assertFalse(torch.equal(summary_scores(query, raw) >= summary_scores(query, raw).mean(),
                                     summary_scores(query, post) >= summary_scores(query, post).mean()))
        transient = weakref.ref(cache._score_keys[0][0])
        snapshot = cache.acquire_snapshot(1)
        cache.audit_accounting()
        cache.close_segment([query])
        self.assertFalse(cache._score_keys)
        self.assertIsNone(transient())  # Even an open-frame snapshot must not pin raw K.
        layer = cache.frames[0].layers[0]
        self.assertEqual(layer.high_indices.tolist(), [0, 2, 0, 2])
        torch.testing.assert_close(layer.high_k, post[:, [0, 2]].flatten(0, 1), rtol=0, atol=0)
        torch.testing.assert_close(layer.high_v, value[:, [0, 2]].flatten(0, 1), rtol=0, atol=0)
        torch.testing.assert_close(layer.representative, post.float().mean(1).half())
        packed = layer.drop_low().shrink(8)
        expected = PackedKV.quantize(post[:, [0, 2]], 8, axis='channel').shrink()
        torch.testing.assert_close(packed.high_k.data, expected.data.flatten(), rtol=0, atol=0)
        torch.testing.assert_close(packed.high_k.scale, expected.scale.flatten(), rtol=0, atol=0)
        torch.testing.assert_close(snapshot.frames[0].layers[0].high_k, post, rtol=0, atol=0)
        cache.audit_accounting()

    def test_pruned_retrieval_preserves_original_positions_and_decode_continues(self):
        cache, raw, post, value = self.make_partitioned()
        cache.close_segment([torch.ones(2, 4, 8)])
        frame = cache.frames[0]
        cache.frames[0] = replace(frame, layers=(frame.layers[0].drop_low().shrink(8),))
        snapshot = cache.acquire_snapshot(1)
        q, k, v = torch.randn(1, 4, 2, 8).half(), torch.randn(1, 2, 2, 8).half(), torch.randn(1, 2, 2, 8).half()
        keys, values, _, positions = snapshot.retrieve_layer(0, q, 2, position_bias=self.rope, with_rope_positions=True)
        self.assertEqual(positions.tolist(), [0, 1, 10, 12])
        hits = set()
        context = RetrieveLayer(snapshot, 0, 2, hits)
        actual, past = self.forward(q, k, v, context, window=64)

        def absolute_attention(q_in, cached_k, cached_v, new_k, new_v, qa_base):
            nq = q_in.shape[-2]
            text_pos = torch.arange(qa_base, qa_base + nq, device=q_in.device)
            rq = reference_rotate(q_in.float(), text_pos, self.rope)
            rk = torch.cat((cached_k.float(), reference_rotate(new_k.float(), text_pos, self.rope)), -2)
            rv = torch.cat((cached_v.float(), new_v.float()), -2)
            rk = rk.repeat_interleave(q_in.shape[1] // rk.shape[1], 1)
            rv = rv.repeat_interleave(q_in.shape[1] // rv.shape[1], 1)
            scores = (rq @ rk.transpose(-1, -2)) / (q_in.shape[-1] ** 0.5)
            if nq > 1:
                future = torch.triu(torch.ones((nq, nq), dtype=torch.bool, device=q_in.device), diagonal=1)
                scores[..., -nq:].masked_fill_(future, float('-inf'))
            return (scores.softmax(-1) @ rv).to(q_in.dtype)

        # Frame 0 starts at 10 with 4 tokens -> qa_rope_base = 14; surviving keys keep [0, 1, 10, 12].
        expected = absolute_attention(q, keys, values, k, v, qa_base=14)
        torch.testing.assert_close(actual, expected, rtol=.004, atol=.003)
        self.assertEqual(hits, {0})
        torch.testing.assert_close(torch.cat([h.key for h in past.heads], 1), keys, rtol=0, atol=0)
        self.assertTrue(all(h.key.shape[-2] == 4 for h in past.heads))  # Query isn't persisted.
        self.assertTrue(all(h.qa_rope_base == 14 for h in past.heads))
        actual, decoded = self.forward(q[:, :, :1], k[:, :, :1], v[:, :, :1], past, window=64)
        expected = absolute_attention(q[:, :, :1], keys, values, k[:, :, :1], v[:, :, :1], qa_base=14)
        torch.testing.assert_close(actual, expected, rtol=.004, atol=.003)
        for head in decoded.heads:
            self.assertEqual(head.positions.tolist(), [0, 1, 10, 12, 14])
            self.assertEqual(head.qa_rope_base, 15)

    def test_scoring_failure_and_uncompressed_commit_release_raw_keys(self):
        for mode in ('missing_summary', 'invalid_query', 'uncompressed'):
            cache, _, post, _ = self.make_partitioned()
            transient = weakref.ref(cache._score_keys[0][0])
            if mode == 'uncompressed':
                cache.close_uncompressed_segment()
            else:
                cache.close_segment(None if mode == 'missing_summary' else [torch.ones(1, 3, 8)])
            self.assertIsNone(transient())
            self.assertFalse(cache._score_keys)
            entry = cache.frames[0].layers[0]
            if mode == 'uncompressed':
                torch.testing.assert_close(entry.high_k, post)
            else:
                self.assertEqual(entry.high_offsets, (0, 4, 8))
                self.assertEqual(entry.low_offsets, (0, 0, 0))
                torch.testing.assert_close(entry.materialize()[0], post)
            cache.audit_accounting()
        cache, _, _, _ = self.make_partitioned()
        cache._score_keys.clear()
        cache.close_segment([torch.ones(2, 4, 8)])
        self.assertIn('Missing pre-RoPE', cache.frames[0].score_error)
        self.assertEqual(cache.frames[0].layers[0].high_offsets, (0, 4, 8))
        self.assertEqual(cache.frames[0].layers[0].head_token_counts(), (4, 4))

    def test_partial_rope_and_negative_position_deltas(self):
        rope = RotaryEmbeddingESM(4, distance_scale=2)
        x = torch.randn(1, 2, 3, 8)
        positions = torch.tensor([-7, 0, 11])
        torch.testing.assert_close(rotate_at(x, positions, rope), reference_rotate(x, positions, rope))
        torch.testing.assert_close(rotate_at(x, positions, rope)[..., 4:], x[..., 4:], rtol=0, atol=0)

    def test_retrieval_scores_post_rope_representatives_with_aligned_queries(self):
        cache = StreamingKVCache([(torch.zeros(2, 2, 8), torch.zeros(2, 2, 8))],
                                 100000, 4, recent_frames=1, group_size=8)
        for i, start in enumerate((0, 7, 19, 32)):
            raw = torch.randn(2, 4, 8).half()
            post = reference_rotate(raw, torch.arange(start, start+4), self.rope)
            cache.append_frame(i, [(post, raw)], rope_start=start)
        cache.close_uncompressed_segment()
        snapshot = cache.acquire_snapshot(1)
        query = torch.randn(1, 4, 3, 8).half()
        scores = []
        per_head = []
        for frame in snapshot.frames[:-1]:
            q = reference_rotate(query.float(), torch.arange(3)+frame.rope_start+4, self.rope).mean(-2)[0]
            representative = frame.layers[0].representative.float().repeat_interleave(2, 0)
            scores.append(float((q*representative).sum()))
            per_head.append((q*representative).sum(-1))
        chosen = sorted(sorted(range(3), key=lambda i: scores[i], reverse=True)[:2]+[3])
        _, _, frame_ids, positions = snapshot.retrieve_layer(0, query, 3, position_bias=self.rope,
                                                            with_rope_positions=True)
        self.assertEqual(list(frame_ids), chosen)
        expected_positions = [0, 1]
        for i in chosen:
            start = cache.frames[i].rope_start
            expected_positions.extend(range(start, start+4))
        self.assertEqual(positions.tolist(), expected_positions)
        captured = []
        traced = replace(snapshot, on_retrieval=lambda *args: captured.append(args))
        _, _, traced_ids, _ = traced.retrieve_layer(0, query, 3, position_bias=self.rope)
        layer, candidates, head_scores, selected = captured.pop()
        self.assertEqual((layer, candidates, selected, traced_ids), (0, [0, 1, 2], chosen, frame_ids))
        torch.testing.assert_close(head_scores, torch.stack(per_head, dim=1))
        recent_only = replace(traced, frames=(snapshot.frames[-1],))
        recent_only.retrieve_layer(0, query, 1, position_bias=self.rope)
        _, candidates, head_scores, selected = captured.pop()
        self.assertEqual((candidates, tuple(head_scores.shape), selected), ([], (4, 0), [3]))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_attention_with_post_rope_keys_and_window_rollover(self):
        self.rope = RotaryEmbeddingESM(16, distance_scale=.7).cuda()
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            past = None
            raw_k = torch.empty(1, 2, 0, 16, device='cuda', dtype=dtype)
            values = torch.empty_like(raw_k)
            for length in (2, 3, 3, 1):
                q = torch.randn(1, 4, length, 16, device='cuda', dtype=dtype)
                k, v = torch.randn_like(q[:, :2]), torch.randn_like(q[:, :2])
                raw_k, values = torch.cat((raw_k, k), -2), torch.cat((values, v), -2)
                expected = legacy_attention(q, raw_k, values, self.rope, 4, 2)
                actual, past = self.forward(q, k, v, past, fattn=dtype != torch.float32)
                tolerance = .025 if dtype == torch.bfloat16 else .005
                torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
                self.assertEqual(past.key.dtype, dtype)
                self.assertEqual(past.key.device.type, 'cuda')
                self.assertEqual(past.positions.device.type, 'cuda')
                if raw_k.shape[-2] > 6:
                    raw_k = torch.cat((raw_k[:, :, :2], raw_k[:, :, -4:]), -2)
                    values = torch.cat((values[:, :, :2], values[:, :, -4:]), -2)

    @torch.inference_mode()
    def test_onevision_append_stores_absolute_positions_beyond_recent_frames(self):
        from transformers import Qwen2Config, Qwen2Model
        from model.suprkv.onevision import OneVisionEngine
        from unittest.mock import patch
        for compressed in (True, False):
            decoder = Qwen2Model(Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=48,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).half().eval()
            features = torch.randn(1, 196, 32).half()
            model = SimpleNamespace(dtype=torch.float16, parameters=decoder.parameters,
                model=SimpleNamespace(language_model=decoder,
                    get_video_features=lambda **kwargs: SimpleNamespace(pooler_output=features)),
                config=SimpleNamespace(vision_feature_layer=-1, vision_feature_select_strategy='default'))
            tokenizer = lambda *args, **kwargs: SimpleNamespace(input_ids=torch.tensor([[1, 2]]))
            processor = SimpleNamespace(tokenizer=tokenizer,
                video_processor=lambda **kwargs: SimpleNamespace(pixel_values_videos=torch.zeros(1)))
            config = dict(device='cpu', recent_frames=2, group_size=8, budget_tokens=100000,
                          ema_alpha=.2, min_segment_frames=1, max_segment_frames=100,
                          summary_max_new_tokens=2, compression_enabled=compressed,
                          scoring_strategy='summary', scoring_scope='segment',
                          compression_granularity='layer', rate_policy='legacy')
            engine = OneVisionEngine(config, model=model, processor=processor)
            engine.segmenter = SimpleNamespace(push=lambda _: False, count=1, max_frames=100)
            observed = []
            hook = decoder.layers[0].self_attn.k_proj.register_forward_hook(
                lambda module, args, output: observed.append(output.detach().clone()))
            try:
                with patch('model.suprkv.onevision.selected_vision_features', return_value=torch.zeros(1, 4, 32)):
                    for i, expected_start in enumerate((2, 198, 394, 590)):
                        engine.append_frame(None, float(i))
                        frame = engine.cache.frames[i]
                        raw = observed[-1][0].reshape(196, 2, 8).transpose(0, 1)
                        expected = reference_rotate(raw, torch.arange(expected_start, expected_start+196),
                                                    decoder.position_bias)
                        self.assertEqual(frame.rope_start, expected_start)
                        torch.testing.assert_close(frame.layers[0].high_k, expected, rtol=0, atol=0)
                        if compressed:
                            torch.testing.assert_close(engine.cache._score_keys[i][0], raw, rtol=0, atol=0)
                        else:
                            self.assertFalse(engine.cache._score_keys)
                        engine.cache.audit_accounting()
                if compressed:
                    engine.cache.close_segment([torch.ones(2, 4, 8)]*2)
                    self.assertFalse(engine.cache._score_keys)
                engine.reset()
                self.assertFalse(engine.cache.frames)
                self.assertFalse(engine.cache._score_keys)
            finally:
                hook.remove()

    @torch.inference_mode()
    def test_encoding_1d_rope_rollover_keeps_encoding_in_window_and_storage_monotonic(self):
        from model.suprkv.encoding import EncodingPrefix

        def exact_causal_attention(q, k, v):
            nq, nk = q.shape[-2], k.shape[-2]
            past = nk - nq
            k_rep = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
            v_rep = v.repeat_interleave(q.shape[1] // v.shape[1], 1)
            scores = (q.float() @ k_rep.float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
            mask = torch.arange(nk, device=q.device)[None, :] <= (past + torch.arange(nq, device=q.device))[:, None]
            scores = scores.masked_fill(~mask[None, None], float('-inf'))
            return (scores.softmax(-1) @ v_rep.float()).to(q.dtype)

        for device in (('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',)):
            dtype = torch.float32 if device == 'cpu' else torch.float16
            rope = RotaryEmbeddingESM(16, base=10000, distance_scale=.7).to(device)
            sink_raw = torch.randn(2, 2, 16, device=device, dtype=dtype)
            sink_k = reference_rotate(sink_raw, torch.arange(2, device=device), rope)
            sink_v = torch.randn_like(sink_k)
            # Small max_position_embeddings=32 with frame_tokens=4:
            # frames 0..6 fit naturally (2 + 7*4 = 30 <= 32); frame 7 (2 + 8*4 = 34 > 32) triggers rollover.
            max_pos = 32
            frame_tokens = 4
            cache = StreamingKVCache(
                [(sink_k, sink_v)], budget_tokens=100000, frame_tokens=frame_tokens,
                recent_frames=2, group_size=8, dtype=dtype,
                compression_granularity='head', scoring_scope='frame', position_bias=rope,
            )
            prefix = EncodingPrefix()
            raw_frames = {}
            tol = 1e-4 if dtype == torch.float32 else 5e-3

            # Append 12 frames (frames 0..11): crosses rollover (Tier 2 surviving-token compaction & cap)
            # while evicting frame 0 early and compressing older frames mid-epoch.
            for fid in range(12):
                contexts = prefix.contexts(
                    cache, capture_scores=True, capture_frame_query=True,
                    max_position_embeddings=max_pos, position_bias=rope,
                )
                ctx = contexts[0]
                expected_natural = 2 + fid * frame_tokens
                self.assertLessEqual(ctx.next_position + frame_tokens, max_pos)
                if fid <= 6:
                    self.assertEqual(ctx.next_position, expected_natural)
                    self.assertIsNone(ctx.store_position)
                else:
                    self.assertEqual(ctx.store_position, expected_natural)

                q = torch.randn(1, 4, frame_tokens, 16, device=device, dtype=dtype)
                k = torch.randn(1, 2, frame_tokens, 16, device=device, dtype=dtype)
                v = torch.randn(1, 2, frame_tokens, 16, device=device, dtype=dtype)
                flatten = lambda x: x.transpose(1, 2).flatten(-2)
                fn = streaming_attention_forward(100, 2, fattn=device == 'cuda' and dtype != torch.float32)
                actual, _ = fn(
                    SimpleNamespace(), flatten(q), flatten(k), rope, True, ctx,
                    lambda _: flatten(q), lambda _: flatten(k), lambda _: flatten(v), lambda x: x,
                    16, 4, 2,
                )
                actual = actual.view(1, frame_tokens, 4, 16).transpose(1, 2)

                # Verify stored captured K/V keeps canonical monotonic natural_pos (zero conflict with QA / drop_low).
                self.assertEqual(ctx.position_start, expected_natural)
                expected_stored_k = reference_rotate(
                    k, torch.arange(expected_natural, expected_natural + frame_tokens, device=device), rope)[0]
                torch.testing.assert_close(ctx.captured[0], expected_stored_k, rtol=tol, atol=tol)
                torch.testing.assert_close(ctx.captured[1], v[0], rtol=0, atol=0)
                torch.testing.assert_close(ctx.score_key, k[0], rtol=0, atol=0)

                # Verify encoding attention output matches independent pre-RoPE oracle using epoch positions.
                if fid >= 7:
                    enc_pos = torch.arange(ctx.next_position, ctx.next_position + frame_tokens, device=device)
                    q_rot = reference_rotate(q, enc_pos, rope)
                    k_cur_rot = reference_rotate(k, enc_pos, rope)
                    expected_heads = []
                    for h in range(2):
                        k_parts = [sink_k[h:h+1]]
                        v_parts = [sink_v[h:h+1]]
                        for prev_fid in sorted(cache.frames):
                            pf = cache.frames[prev_fid]
                            spec = prefix._enc_head_spec(pf, 0, h, frame_tokens)
                            if spec is None:
                                continue
                            pk_raw, pv_raw = raw_frames[prev_fid]
                            _, _, pids = pf.layers[0].materialize_head(h)
                            if not pids.numel():
                                continue
                            kind, val = spec
                            if kind == 'scalar':
                                pos_h = pids.long() + pf.rope_start + val
                            else:
                                pos_h = torch.arange(val, val + pids.numel(), device=device, dtype=torch.long)
                            # Every token in the encoding view must sit strictly inside [0, max_pos).
                            self.assertTrue(bool((pos_h >= 0).all() and (pos_h < ctx.next_position).all()))
                            k_parts.append(reference_rotate(pk_raw[h:h+1, pids.long()], pos_h, rope))
                            v_parts.append(pv_raw[h:h+1, pids.long()])
                        k_all = torch.cat(k_parts + [k_cur_rot[0, h:h+1]], dim=1)[None]
                        v_all = torch.cat(v_parts + [v[0, h:h+1]], dim=1)[None]
                        expected_heads.append(exact_causal_attention(q_rot[:, h*2:(h+1)*2], k_all, v_all))
                    expected_out = torch.cat(expected_heads, dim=1)
                    torch.testing.assert_close(actual, expected_out, rtol=tol, atol=tol)

                raw_frames[fid] = (k[0].clone(), v[0].clone())
                cache.append_frame(
                    float(fid), [ctx.captured], score_keys=[ctx.score_key],
                    frame_queries=[ctx.frame_query], rope_start=ctx.position_start,
                )
                cache.close_segment(None, scoring_strategy='frame_mean_query')
                # Drop low on non-recent frames to exercise pruned headwise compaction & pre-RoPE un-rotation.
                if fid >= 2:
                    old_f = cache.frames[fid - 2]
                    dropped = old_f.layers[0].drop_low(position_bias=rope, rope_start=old_f.rope_start)
                    cache.frames[fid - 2] = replace(old_f, layers=(dropped,))
                    # Verify drop_low un-rotation recovers exact pre-RoPE mean of surviving high keys.
                    pk_raw, _ = raw_frames[fid - 2]
                    for h in range(2):
                        a, b = dropped.high_offsets[h], dropped.high_offsets[h + 1]
                        if b > a:
                            hi = dropped.high_indices[a:b].long()
                            torch.testing.assert_close(
                                dropped.representative[h], pk_raw[h, hi].float().mean(0).to(dtype),
                                rtol=tol, atol=tol,
                            )
                # Exercise mid-epoch quantization invalidation & re-materialization on an earlier frame.
                if fid == 8 and 3 in cache.frames:
                    f3 = cache.frames[3]
                    cache.frames[3] = replace(f3, layers=(f3.layers[0].shrink(8),))
                    # Re-check raw_frames[3] against dequantized K on subsequent frames by replacing with dequantized raw.
                    dk_parts, dv_parts = [], []
                    for h in range(2):
                        dk, dv, dids = cache.frames[3].layers[0].materialize_head(h)
                        unrot = reference_rotate(dk, -(f3.rope_start + dids.long()), rope)
                        full_k = raw_frames[3][0][h:h+1].clone()
                        full_v = raw_frames[3][1][h:h+1].clone()
                        full_k[:, dids.long()] = unrot
                        full_v[:, dids.long()] = dv
                        dk_parts.append(full_k)
                        dv_parts.append(full_v)
                    raw_frames[3] = (torch.cat(dk_parts, 0), torch.cat(dv_parts, 0))
                prefix.prune(cache.frames)

            # Verify persistent rope_start remains strictly monotonic across all frames and QA retrieval works cleanly.
            fids = sorted(cache.frames)
            rope_starts = [cache.frames[i].rope_start for i in fids]
            self.assertEqual(rope_starts, [2 + i * frame_tokens for i in fids])
            snapshot = cache.acquire_snapshot(1)
            qa_q = torch.randn(1, 4, 2, 16, device=device, dtype=dtype)
            retrieved, selected_ids = snapshot.retrieve_layer(
                0, qa_q, topk=4, position_bias=rope, headwise=True,
                batched=device == 'cuda', max_position_embeddings=max_pos, qa_reserved_tokens=6,
            )
            self.assertTrue(selected_ids)
            if hasattr(retrieved, 'heads'):
                for head in retrieved.heads:
                    diffs = head.positions[1:] - head.positions[:-1]
                    self.assertTrue(bool((diffs > 0).all()))
            cache.release_snapshot(1)
            cache.audit_accounting()

            # Also verify Tier-1 frame-slot rollover when resident frames fit with headroom
            # (e.g., early frames were evicted before natural_pos crosses max_pos).
            cache_t1 = StreamingKVCache(
                [(sink_k, sink_v)], budget_tokens=100000, frame_tokens=frame_tokens,
                recent_frames=2, group_size=8, dtype=dtype,
                compression_granularity='head', scoring_scope='frame', position_bias=rope,
            )
            prefix_t1 = EncodingPrefix()
            for fid in range(9):
                if fid == 7:
                    # Evict oldest frames so only 3 resident frames remain (3*4=12 <= tier1_cap=20).
                    for evict_fid in range(4):
                        del cache_t1.frames[evict_fid]
                    prefix_t1.prune(cache_t1.frames)
                ctxs = prefix_t1.contexts(
                    cache_t1, capture_scores=True, capture_frame_query=True,
                    max_position_embeddings=max_pos, position_bias=rope,
                )
                ctx = ctxs[0]
                self.assertLessEqual(ctx.next_position + frame_tokens, max_pos)
                if fid == 7:
                    self.assertEqual(prefix_t1._enc_plan_mode, 'frame')
                    self.assertEqual(ctx.next_position, 2 + 3 * frame_tokens)
                    self.assertEqual(ctx.store_position, 2 + 7 * frame_tokens)
                elif fid == 8:
                    self.assertEqual(prefix_t1._enc_plan_mode, 'frame')
                    self.assertEqual(ctx.next_position, 2 + 4 * frame_tokens)
                    self.assertEqual(ctx.store_position, 2 + 8 * frame_tokens)
                q = torch.randn(1, 4, frame_tokens, 16, device=device, dtype=dtype)
                k = torch.randn(1, 2, frame_tokens, 16, device=device, dtype=dtype)
                v = torch.randn(1, 2, frame_tokens, 16, device=device, dtype=dtype)
                flatten = lambda x: x.transpose(1, 2).flatten(-2)
                fn = streaming_attention_forward(100, 2, fattn=device == 'cuda' and dtype != torch.float32)
                fn(
                    SimpleNamespace(), flatten(q), flatten(k), rope, True, ctx,
                    lambda _: flatten(q), lambda _: flatten(k), lambda _: flatten(v), lambda x: x,
                    16, 4, 2,
                )
                self.assertEqual(ctx.position_start, 2 + fid * frame_tokens)
                cache_t1.append_frame(
                    float(fid), [ctx.captured], score_keys=[ctx.score_key],
                    frame_queries=[ctx.frame_query], rope_start=ctx.position_start,
                )
                cache_t1.close_segment(None, scoring_strategy='frame_mean_query')
                prefix_t1.prune(cache_t1.frames)
            cache_t1.audit_accounting()


if __name__ == '__main__':
    unittest.main()
