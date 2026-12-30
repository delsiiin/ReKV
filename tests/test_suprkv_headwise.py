"""Independent head masks, compact storage, quantization and ragged GQA decode."""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from model.rekv.attention.rope import RotaryEmbeddingESM
from model.suprkv.attention import RetrieveLayer, streaming_attention_forward
from model.suprkv.cache import LayerFrame, StreamingKVCache
from model.suprkv.packed_attention import HeadwiseRotaryCache, PackedRotaryCache
from model.suprkv.quantization import CompactPackedKV, PackedKV
from model.suprkv.ragged_cache import RaggedKVCache
from model.suprkv.runtime import StreamingConfig
from model.suprkv.segments import summary_scores, segment_summary_scores, segment_frame_query_scores
from test_suprkv_rope import reference_rotate


def reference_attention(q, raw_k, values, rope, window, sink):
    """Dense FP32 oracle with explicit causal/window masks and partial RoPE."""
    total, count = raw_k.shape[-2], q.shape[-2]
    start = max(0, total-count-window)
    local = raw_k[:, :, start:]
    positions = torch.arange(local.shape[-2], device=q.device)
    qlocal = reference_rotate(q, positions[-count:], rope)
    klocal = reference_rotate(local, positions, rope).expand(-1, q.shape[1], -1, -1)
    scores = qlocal @ klocal.transpose(-1, -2) / q.shape[-1]**.5
    distance = positions[-count:, None] - positions[None, :]
    scores = scores.masked_fill((distance < 0) | (distance >= window), float('-inf'))
    payload = values[:, :, start:].expand(-1, q.shape[1], -1, -1)
    if total > window:
        qsink = reference_rotate(q, torch.full((count,), window-1, device=q.device), rope)
        ksink = raw_k[:, :, :sink].expand(-1, q.shape[1], -1, -1)
        sink_scores = qsink @ ksink.transpose(-1, -2) / q.shape[-1]**.5
        distance = torch.arange(total-count, total, device=q.device)[:, None] - torch.arange(sink, device=q.device)[None, :]
        sink_scores = sink_scores.masked_fill(distance < window, float('-inf'))
        scores = torch.cat((scores, sink_scores), -1)
        payload = torch.cat((payload, values[:, :, :sink].expand(-1, q.shape[1], -1, -1)), -2)
    return scores.softmax(-1) @ payload


class HeadwiseTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda is not None
                         and importlib.util.find_spec('triton') is not None, 'CUDA and Triton required')
    def test_retrieval_rotary_inputs_match_fp32_and_respect_candidate_order(self):
        from model.suprkv.retrieval_kernels import rotate_retrieval_inputs
        from model.suprkv.rotary import rotate_at

        for dtype, dim, rotary_dim in ((torch.float16, 128, 128), (torch.bfloat16, 96, 48),
                                       (torch.float32, 32, 16)):
            rope = RotaryEmbeddingESM(rotary_dim, distance_scale=.7).cuda()
            q = torch.randn(1, 6, 27, dim, dtype=dtype, device='cuda')
            keys = torch.randn(19, 2, dim, dtype=dtype, device='cuda')
            ends = tuple(10002 + 196 * i for i in range(len(keys)))
            tables = {}
            for offsets in (ends, ends, ends[::-1]):
                query, representatives = rotate_retrieval_inputs(q, keys, offsets, rope, tables)
                expected_q = rotate_at(q.float(), torch.arange(27, device='cuda'), rope)
                expected_k = rotate_at(keys.float(), -torch.tensor(offsets, device='cuda')[:, None], rope)
                torch.testing.assert_close(query, expected_q, rtol=0, atol=0)
                torch.testing.assert_close(representatives, expected_k, rtol=0, atol=0)
            self.assertEqual(len(tables), 2)
            # Distinct RotaryEmbeddingESM instances sharing one cache dict must never compare Tensor keys.
            other_rope = RotaryEmbeddingESM(rotary_dim, base=20000.0, distance_scale=.7).cuda()
            q2, k2 = rotate_retrieval_inputs(q, keys, ends, other_rope, tables)
            torch.testing.assert_close(q2, rotate_at(q.float(), torch.arange(27, device='cuda'), other_rope), rtol=0, atol=0)
            torch.testing.assert_close(k2, rotate_at(keys.float(), -torch.tensor(ends, device='cuda')[:, None], other_rope), rtol=0, atol=0)
            self.assertEqual(len(tables), 3)

    @torch.inference_mode()
    def test_per_head_budget_retrieval_assigns_frames_and_uses_them_for_gqa(self):
        # Each KV head independently ranks historical frames by its GQA group's
        # dot-product mean and selects frames up to `budget_tokens` surviving tokens.
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            torch.manual_seed(28)
            rope = RotaryEmbeddingESM(8).to(device)
            sink = torch.zeros(2, 2, 16, device=device)
            cache = StreamingKVCache([(sink, sink)], 10000, 2, recent_frames=1, dtype=sink.dtype)
            # 4 historical frames (0..3) + 1 recent frame (4); dims 8..9 are unrotated.
            # Head 0 strongly prefers frames (0, 1); Head 1 strongly prefers frames (2, 3).
            h0_scores = [20.0, 16.0, -5.0, -8.0, 0.0]
            h1_scores = [-6.0, -9.0, 22.0, 18.0, 0.0]
            for f in range(5):
                key = torch.randn_like(sink) * 0.1
                key[0, :, 8] = h0_scores[f]
                key[1, :, 9] = h1_scores[f]
                cache.append_frame(f, [(key, torch.randn_like(key))], rope_start=10+3*f)
            snapshot = cache.acquire_snapshot(1)
            q = torch.zeros(1, 4, 2, 16, device=device)
            q[:, 0:2, :, 8] = 1.0  # KV head 0's GQA group reads dim 8
            q[:, 2:4, :, 9] = 1.0  # KV head 1's GQA group reads dim 9
            # sink=2, recent=2, budget_tokens=8 -> hist_budget=4 -> 2 historical frames per head.
            cache_rows = [[0, 1, 4], [2, 3, 4]]
            expected_positions = [[0, 1] + [10+3*f+i for f in row for i in range(2)] for row in cache_rows]
            k, v = torch.randn_like(q[:, :2]), torch.randn_like(q[:, :2])
            dense, hits = snapshot.retrieve_layer(0, q, 2, position_bias=rope, budget_tokens=8)
            self.assertEqual(hits, (0, 1, 2, 3, 4))
            self.assertEqual([h.positions.tolist() for h in dense.heads], expected_positions)
            for h, row in enumerate(cache_rows):
                values = torch.cat([sink[h]] + [cache.frames[f].layers[0].high_v[h] for f in row])
                torch.testing.assert_close(dense.heads[h].value[0, 0], values)
            # Legacy topk path without budget_tokens remains available for compatibility.
            self.assertEqual(len(snapshot.retrieve_layer(0, q, 2, position_bias=rope)[2]), 2)

            for packed in ([False, True] if device == 'cuda' else [False]):
                hits = set()
                context = RetrieveLayer(snapshot, 0, 2, hits, budget_tokens=8)
                actual, past = self.forward(q, k, v, context, rope, 64, packed=packed)
                self.assertEqual(hits, {0, 1, 2, 3, 4})
                if device == 'cuda':
                    if packed:
                        self.assertTrue(all(isinstance(h, PackedRotaryCache) for h in past.heads))
                    else:
                        self.assertIsInstance(past, RaggedKVCache)
                outputs = []
                for h, prefix in enumerate(dense.heads):
                    raw = reference_rotate(prefix.key, -prefix.positions, rope)
                    values = torch.cat((prefix.value, v[:, h:h+1]), -2)
                    outputs.append(reference_attention(q[:, 2*h:2*h+2],
                        torch.cat((raw, k[:, h:h+1]), -2), values, rope, 64, 2))
                expected = torch.cat(outputs, 1)
                torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
                prefill, _ = self.forward(q, k, v, past, rope, 64, packed=packed)
                torch.testing.assert_close(prefill, expected, rtol=3e-4, atol=3e-4)

    def test_budget_tokens_extremes_and_stable_ties(self):
        sink = torch.zeros(2, 1, 8)
        cache = StreamingKVCache([(sink, sink)], 10000, 1, recent_frames=1, dtype=sink.dtype)
        for f in range(5):
            cache.append_frame(f, [(sink, sink)], rope_start=1+f)
        snapshot = cache.acquire_snapshot(1)
        q = torch.zeros(1, 4, 1, 8)
        with self.assertRaisesRegex(ValueError, 'budget_tokens'):
            snapshot.retrieve_layer(0, q, budget_tokens=0)
        # sink=1, recent=1 (frame 4 at pos 5), historical frames 0..3 at pos 1..4.
        for budget, expected in [(1, [[0, 5], [0, 5]]),
                                 (2, [[0, 5], [0, 5]]),
                                 (4, [[0, 1, 2, 5], [0, 1, 2, 5]]),
                                 (10, [list(range(6)), list(range(6))])]:
            with torch.autocast('cpu', dtype=torch.bfloat16):
                past, _ = snapshot.retrieve_layer(0, q, budget_tokens=budget)
            self.assertEqual([h.positions.tolist() for h in past.heads], expected)

    @torch.inference_mode()
    def test_history_probabilities_competitive_denominator_and_independent_head_budgets(self):
        # Diagnostic `history_probabilities` (used by observation/head_budget) suppresses
        # sink/recent/question competitors, while runtime `budget_tokens` retrieval keeps
        # each KV head's historical token budget independent (no cross-head stealing).
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            rope = RotaryEmbeddingESM(8).to(device)
            for competitor in ('sink', 'recent', 'question'):
                sink = torch.zeros(2, 2, 16, device=device)
                if competitor == 'sink':
                    sink[1, 0, 8] = 60.0
                cache = StreamingKVCache([(sink, sink)], 10000, 4, recent_frames=1, dtype=sink.dtype)
                # 4 historical frames (0..3) + 1 recent frame (4); dims 8..15 are unrotated.
                hist_scores = [24.0, 4.0, 4.0, 4.0]
                for f, score in enumerate(hist_scores):
                    key = torch.zeros(2, 4, 16, device=device)
                    key[0, :, 8] = score
                    cache.append_frame(f, [(key, key)], rope_start=2 + 4 * f)
                recent_key = torch.zeros(2, 4, 16, device=device)
                if competitor == 'recent':
                    recent_key[1, :, 8] = 60.0
                cache.append_frame(4, [(recent_key, recent_key)], rope_start=2 + 16)
                snapshot = cache.acquire_snapshot(1)
                q = torch.zeros(1, 4, 2, 16, device=device)
                q[:, :, :, 8] = 1.0
                qk = torch.zeros(1, 2, 2, 16, device=device)
                if competitor == 'question':
                    qk[:, 1, 0, 8] = 60.0
                    qk[:, 1, 1, 8] = 60.0
                _, probs, _ = snapshot.history_probabilities(0, q, rope, question_key=qk)
                # Head 1's diagnostic historical mass is suppressed close to zero by the competitor.
                self.assertGreater(float(probs[0].sum()), 0.9)
                self.assertLess(float(probs[1].sum()), 1e-3)
                # Runtime budget_tokens = 2 sink + 4 recent + 8 hist = 14 -> each head independently
                # gets 2 historical frames (total 14 tokens), with zero cross-head budget stealing.
                past, hits = snapshot.retrieve_layer(0, q, 3, position_bias=rope, budget_tokens=14)
                self.assertEqual(hits, (0, 1, 4))
                self.assertEqual([h.key.shape[-2] for h in past.heads], [2 + 3 * 4, 2 + 3 * 4])

                hits_set = set()
                context = RetrieveLayer(snapshot, 0, 3, hits_set, budget_tokens=14)
                _, retrieved = self.forward(q, qk, torch.zeros_like(qk), context, rope, 128)
                self.assertEqual(hits_set, {0, 1, 4})
                lengths = retrieved.host_lengths if isinstance(retrieved, RaggedKVCache) else tuple(
                    h.key.shape[-2] for h in retrieved.heads)
                self.assertEqual(lengths, (2 + 3 * 4, 2 + 3 * 4))

            # Causal masking check: a massive question key only at token 1 must not
            # suppress token 0's historical probability.
            sink = torch.zeros(1, 1, 16, device=device)
            cache = StreamingKVCache([(sink, sink)], 10000, 1, recent_frames=1, dtype=sink.dtype)
            for f in range(3):
                cache.append_frame(f, [(torch.zeros(1, 1, 16, device=device),
                                        torch.zeros(1, 1, 16, device=device))], rope_start=1 + f)
            snapshot = cache.acquire_snapshot(1)
            q = torch.zeros(1, 2, 2, 16, device=device)
            q[:, :, :, 8] = 1.0
            qk = torch.zeros(1, 1, 2, 16, device=device)
            qk[:, 0, 1, 8] = 80.0
            _, probs, _ = snapshot.history_probabilities(0, q, rope, question_key=qk)
            # Token 0 sees 1 sink + 2 hist + 1 recent + 1 q0 (all logit 0) -> 1/5 per hist frame.
            # Token 1 is dominated by q1 (logit 20) -> ~0 per hist frame.
            torch.testing.assert_close(probs, torch.full((1, 2), 0.1, device=device), rtol=1e-4, atol=1e-4)

    @torch.inference_mode()
    def test_budget_retrieval_uses_per_head_surviving_token_counts_after_pruning(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            rope = RotaryEmbeddingESM(8).to(device)
            # Head mode: pruned historical frames keep 1 token in head 0 and 12 tokens in head 1,
            # while the protected recent frame retains all 16 tokens in both heads.
            sink = torch.zeros(2, 2, 16, device=device)
            cache = StreamingKVCache([(sink, sink)], 100000, 16, recent_frames=1,
                                     group_size=8, dtype=torch.float32, compression_granularity='head')
            for f in range(3):
                kv = torch.zeros(2, 16, 16, device=device)
                cache.append_frame(f, [(kv, kv)], rope_start=2 + 16 * f)
            head_scores = torch.full((2, 16), -1.0, device=device)
            head_scores[0, :1] = 100.0
            head_scores[1, :12] = 10.0
            for f in (0, 1):
                entry = cache.frames[f].layers[0].classify_scores(head_scores).drop_low()
                self.assertEqual(entry.head_token_counts(), (1, 12))
                cache.frames[f] = replace(cache.frames[f], layers=(entry,), closed=True)
            q = torch.zeros(1, 4, 2, 16, device=device)
            qk = torch.zeros(1, 2, 2, 16, device=device)
            for quantized in (False, True):
                if quantized:
                    for f in (0, 1):
                        entry = cache.frames[f].layers[0].shrink(8)
                        self.assertEqual(entry.head_token_counts(), (1, 12))
                        cache.frames[f] = replace(cache.frames[f], layers=(entry,))
                snapshot = cache.acquire_snapshot(1 + int(quantized))
                _, probs, _ = snapshot.history_probabilities(0, q, rope, question_key=qk)
                # Zero logits: weights are [1, 1, 16, 1, 1, 1, 0/1] for head 0 and [12, 12, 16, 1, 1, 1, 0/1] for head 1.
                expected_h0 = 0.5 * (1 / 21 + 1 / 22)
                expected_h1 = 0.5 * (12 / 43 + 12 / 44)
                expected = torch.tensor([[expected_h0, expected_h0], [expected_h1, expected_h1]], device=device)
                torch.testing.assert_close(probs, expected, rtol=1e-5, atol=1e-6)
                # budget_tokens = 2 sink + 16 recent + 12 hist = 30.
                # Head 0 (1 tok/frame) fits both historical frames (2+1+1+16=20 <= 30);
                # Head 1 (12 tok/frame) fits only 1 historical frame (2+12+16=30 <= 30).
                head_acts = {}
                past, hits = snapshot.retrieve_layer(0, q, 2, position_bias=rope,
                                                     budget_tokens=30, head_activations=head_acts)
                self.assertEqual(hits, (0, 1, 2))
                self.assertEqual(head_acts[0], ((0, 1), (0,)))
                self.assertEqual([h.key.shape[-2] for h in past.heads], [2 + 1 + 1 + 16, 2 + 12 + 16])
                cache.release_snapshot(1 + int(quantized))

            # Layer mode: pruned historical frames retain 4 tokens in all heads vs 16 in recent.
            layer_cache = StreamingKVCache([(sink, sink)], 100000, 16, recent_frames=1,
                                           group_size=8, dtype=torch.float32, compression_granularity='layer')
            for f in range(3):
                kv = torch.zeros(2, 16, 16, device=device)
                layer_cache.append_frame(f, [(kv, kv)], rope_start=2 + 16 * f)
            layer_scores = torch.full((16,), -1.0, device=device)
            layer_scores[:4] = 10.0
            for f in (0, 1):
                entry = layer_cache.frames[f].layers[0].classify_scores(layer_scores).drop_low()
                self.assertEqual(entry.head_token_counts(), (4, 4))
                layer_cache.frames[f] = replace(layer_cache.frames[f], layers=(entry,), closed=True)
            snapshot = layer_cache.acquire_snapshot(1)
            _, probs, _ = snapshot.history_probabilities(0, q, rope, question_key=qk)
            # Zero logits: weights are [4, 4, 16, 1, 1, 1, 0/1] -> denominators 27 and 28.
            expected_layer = 0.5 * (4 / 27 + 4 / 28)
            torch.testing.assert_close(probs, torch.full((2, 2), expected_layer, device=device), rtol=1e-5, atol=1e-6)
            layer_cache.release_snapshot(1)

    @torch.inference_mode()
    def test_per_head_lfu_eviction_excludes_recent_and_masks_evicted_heads(self):
        from model.suprkv.encoding import EncodingPrefix
        from model.suprkv.batch_quantization import lower
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            torch.manual_seed(77)
            rope = RotaryEmbeddingESM(8).to(device)
            sink = torch.zeros(2, 2, 16, device=device)
            cache = StreamingKVCache([(sink, sink)], 100000, 8, recent_frames=1,
                                     group_size=8, dtype=torch.float32, compression_granularity='head')
            for f in range(3):
                kv = torch.randn(2, 8, 16, device=device)
                cache.append_frame(f, [(kv, kv + 1)], score_keys=[kv], rope_start=2 + 8 * f)
            cache.close_segment([torch.ones(2, 4, 16, device=device)])
            for f in (0, 1):
                entry = cache.frames[f].layers[0].drop_low().shrink(8).shrink(8)  # 4-bit CompactPackedKV
                cache.frames[f] = replace(cache.frames[f], layers=(entry,))
            prefix = EncodingPrefix()
            prefix.contexts(cache, capture_scores=False, capture_frame_query=False)
            # Choose a selective per-head budget (fits 1 historical frame, rejects the 2nd) so
            # selective hit gating records scheduling heat for head 0 -> frame 0 and head 1 -> frame 1.
            c0 = cache.frames[0].layers[0].head_token_counts()
            c1 = cache.frames[1].layers[0].head_token_counts()
            sel_budget = 2 + 8 + max(c0[0], c1[1])
            self.assertLess(sel_budget, 2 + 8 + min(c0[0] + c1[0], c0[1] + c1[1]))
            # Question 1 & 2: head 0 retrieves frame 0, head 1 retrieves frame 1; recent frame 2 is excluded.
            for qid in (1, 2):
                snap = cache.acquire_snapshot(qid)
                head_acts = {}
                snap.retrieve_layer(0, torch.zeros(1, 4, 1, 16, device=device), topk=2,
                                    position_bias=rope, budget_tokens=sel_budget, head_activations=head_acts)
                # Ensure recent frame 2 is never recorded in head_activations.
                self.assertNotIn(2, head_acts[0][0])
                self.assertNotIn(2, head_acts[0][1])
                cache.record_activation(qid, {0, 1, 2}, head_activations={0: ((0,), (1,))})
                cache.release_snapshot(qid)
            # Updating head_hits lives on Frame, so EncodingPrefix must not mark frames dirty.
            with patch.object(cache.frames, 'get', wraps=cache.frames.get) as get:
                prefix.prune(cache.frames)
                self.assertEqual(get.call_count, 0)
            self.assertEqual(cache.frames[0].head_hits, ((2, 0),))
            self.assertEqual(cache.frames[1].head_hits, ((0, 2),))
            self.assertEqual(cache.frames[2].head_hits, ((0, 0),))
            self.assertEqual(cache.frames[2].hits, 2)
            # Scheduling table stores decayed selective hit heat (0.9 + 1.0 = 1.9 on selected heads).
            r0 = cache._head_table.fid_to_row[0]
            r1 = cache._head_table.fid_to_row[1]
            self.assertAlmostEqual(float(cache._head_table.hits[r0, 0, 0]), 1.9, places=5)
            self.assertEqual(float(cache._head_table.hits[r0, 0, 1]), 0.0)
            self.assertEqual(float(cache._head_table.hits[r1, 0, 0]), 0.0)
            self.assertAlmostEqual(float(cache._head_table.hits[r1, 0, 1]), 1.9, places=5)

            # Budget pressure forces dropping exactly two zero-hit (layer, head) slots:
            # head 1 of frame 0 (hits=0) and head 0 of frame 1 (hits=0), while preserving
            # head 0 of frame 0 (hits=2) and head 1 of frame 1 (hits=2).
            drop_bytes = (cache.frames[0].layers[0].head_storage_bytes(1)
                          + cache.frames[1].layers[0].head_storage_bytes(0))
            # Leave just enough room after dropping both zero-hit head slots (and 4-bit -> 2-bit shrink).
            f0_h0_2bit = cache.frames[0].layers[0].shrink(8).head_storage_bytes(0)
            f1_h1_2bit = cache.frames[1].layers[0].shrink(8).head_storage_bytes(1)
            f0_h1_2bit = cache.frames[0].layers[0].shrink(8).head_storage_bytes(1)
            f1_h0_2bit = cache.frames[1].layers[0].shrink(8).head_storage_bytes(0)
            self.assertGreater(drop_bytes, 0)
            # First step to 2-bit so eviction runs directly on 2-bit CompactPackedKV.
            for f in (0, 1):
                cache.frames[f] = replace(cache.frames[f], layers=(cache.frames[f].layers[0].shrink(8),))
            before_bytes = cache.persistent_bytes()
            cache.budget = before_bytes - (f0_h1_2bit + f1_h0_2bit // 2)
            cache._enforce_budget()
            stats = cache.audit_accounting()
            self.assertLess(stats['persistent_bytes'], cache.budget)
            self.assertEqual(stats['counts']['evicted_head_frames'], 2)
            self.assertEqual(stats['counts']['evicted_frames'], 0)
            self.assertIn(0, cache.frames)
            self.assertIn(1, cache.frames)
            # Head 0 kept frame 0 and dropped frame 1; head 1 dropped frame 0 and kept frame 1.
            self.assertGreater(cache.frames[0].layers[0].head_token_counts()[0], 0)
            self.assertEqual(cache.frames[0].layers[0].head_token_counts()[1], 0)
            self.assertEqual(cache.frames[1].layers[0].head_token_counts()[0], 0)
            self.assertGreater(cache.frames[1].layers[0].head_token_counts()[1], 0)
            self.assertEqual(cache.frames[0].layers[0].head_storage_bytes(0), f0_h0_2bit)
            self.assertEqual(cache.frames[1].layers[0].head_storage_bytes(1), f1_h1_2bit)

            # Evicted head-frames have exact -inf score / 0.0 probability and are never selected.
            snap = cache.acquire_snapshot(3)
            q = torch.zeros(1, 4, 2, 16, device=device)
            qk = torch.zeros(1, 2, 2, 16, device=device)
            _, probs, _ = snap.history_probabilities(0, q, rope, question_key=qk)
            self.assertGreater(float(probs[0, 0]), 0.0)
            self.assertEqual(float(probs[0, 1]), 0.0)
            self.assertEqual(float(probs[1, 0]), 0.0)
            self.assertGreater(float(probs[1, 1]), 0.0)
            _, h_scores, h_probs, _ = snap.head_history_scores(0, q, rope)
            self.assertTrue(torch.isneginf(h_scores[0, 1]))
            self.assertTrue(torch.isneginf(h_scores[1, 0]))
            self.assertEqual(float(h_probs[0, 1]), 0.0)
            self.assertEqual(float(h_probs[1, 0]), 0.0)
            # Competitive denominator includes sink (2) and recent (8), so zero-query probs are c/(c+8+2) < 1.0.
            c0 = cache.frames[0].layers[0].head_token_counts()[0]
            c1 = cache.frames[1].layers[0].head_token_counts()[1]
            self.assertAlmostEqual(float(h_probs[0, 0]), c0 / (c0 + 8 + 2), places=5)
            self.assertAlmostEqual(float(h_probs[1, 1]), c1 / (c1 + 8 + 2), places=5)
            # With question_key passed, head_history_scores probabilities match history_probabilities exactly.
            _, _, h_probs_qk, _ = snap.head_history_scores(0, q, rope, question_key=qk)
            torch.testing.assert_close(h_probs_qk, probs, rtol=1e-5, atol=1e-6)
            self.assertLess(float(h_probs_qk[0, 0]), float(h_probs[0, 0]))
            head_acts = {}
            past, hits = snap.retrieve_layer(0, q, topk=2, position_bias=rope,
                                             budget_tokens=18, head_activations=head_acts)
            self.assertEqual(head_acts[0], ((0,), (1,)))
            self.assertEqual(hits, (0, 1, 2))
            self.assertEqual(past.heads[0].key.shape[-2],
                             2 + cache.frames[0].layers[0].head_token_counts()[0] + 8)
            self.assertEqual(past.heads[1].key.shape[-2],
                             2 + cache.frames[1].layers[0].head_token_counts()[1] + 8)
            # EncodingPrefix, ragged, packed, and empty-head materialization all work cleanly.
            prefix.contexts(cache, capture_scores=False, capture_frame_query=False)
            self.assertEqual(cache.frames[0].layers[0].materialize_head(1)[0].shape, (1, 0, 16))
            if device == 'cuda':
                ragged, _ = snap.retrieve_layer(0, q, topk=2, position_bias=rope,
                                                batched=True, budget_tokens=18)
                self.assertEqual(ragged.host_lengths, tuple(h.key.shape[-2] for h in past.heads))
                packed, _ = snap.retrieve_layer(0, q, topk=2, position_bias=rope,
                                                packed=True, budget_tokens=18)
                self.assertEqual(tuple(h.length for h in packed.heads), ragged.host_lengths)
                # Batch quantization lower() on entries with empty heads is a safe no-op at 2-bit and works at 16-bit.
                self.assertEqual(len(lower([cache.frames[0].layers[0]], 8)), 1)
            cache.release_snapshot(3)

            # Dropping the remaining head of frame 0 deletes the empty frame completely.
            cache.budget = cache.persistent_bytes() - 1
            cache._enforce_budget()
            self.assertNotIn(0, cache.frames)
            self.assertEqual(cache.counts['evicted_frames'], 1)
            cache.audit_accounting()

    @torch.inference_mode()
    def test_per_head_budget_retrieval_independent_across_mha_and_strict_prefix_stop(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            rope = RotaryEmbeddingESM(8).to(device)
            heads = 8  # Simulates multi-head attention (many KV heads).
            sink = torch.zeros(heads, 1, 16, device=device)
            cache = StreamingKVCache([(sink, sink)], 100000, 1, recent_frames=1, dtype=torch.float32)
            # 10 historical frames + 1 recent frame. Each head h prefers a distinct cyclic subset.
            for f in range(10):
                key = torch.zeros(heads, 1, 16, device=device)
                for h in range(heads):
                    key[h, :, 8] = float((f + h) % 10)
                cache.append_frame(f, [(key, key)], rope_start=1 + f)
            cache.append_frame(10, [(torch.zeros(heads, 1, 16, device=device),
                                     torch.zeros(heads, 1, 16, device=device))], rope_start=11)
            snap = cache.acquire_snapshot(1)
            q = torch.zeros(1, heads, 1, 16, device=device)
            q[:, :, :, 8] = 1.0
            # budget_tokens = 1 sink + 1 recent + 3 hist = 5 -> every head independently gets top-3.
            head_acts = {}
            past, _ = snap.retrieve_layer(0, q, topk=1, position_bias=rope,
                                          budget_tokens=5, head_activations=head_acts)
            for h in range(heads):
                expected_top3 = tuple(sorted(((9 - h) % 10, (8 - h) % 10, (7 - h) % 10)))
                self.assertEqual(head_acts[0][h], expected_top3)
            self.assertEqual([h.key.shape[-2] for h in past.heads], [5] * heads)
            cache.release_snapshot(1)

            # Greedy variable-length packing: when the next highest-scoring frame would exceed
            # remaining hist_budget, skip it and pack a smaller frame that still fits.
            sink2 = torch.zeros(1, 2, 16, device=device)
            cache2 = StreamingKVCache([(sink2, sink2)], 100000, 8, recent_frames=1,
                                      group_size=8, dtype=torch.float32, compression_granularity='head')
            # Frame 0 (score 30, keep 6 tok), Frame 1 (score 20, keep 8 tok),
            # Frame 2 (score 10, keep 2 tok), Recent frame 3 (keep 8 tok).
            for f, score in enumerate((30.0, 20.0, 10.0, 0.0)):
                kv = torch.zeros(1, 8, 16, device=device)
                kv[0, :, 8] = score
                cache2.append_frame(f, [(kv, kv)], rope_start=2 + 8 * f)
            for f, keep in ((0, 6), (1, 8), (2, 2)):
                sc = torch.full((1, 8), -1.0, device=device)
                sc[0, :keep] = 10.0
                entry = cache2.frames[f].layers[0].classify_scores(sc).drop_low()
                self.assertEqual(entry.head_token_counts(), (keep,))
                cache2.frames[f] = replace(cache2.frames[f], layers=(entry,), closed=True)
            snap2 = cache2.acquire_snapshot(1)
            q2 = torch.zeros(1, 2, 1, 16, device=device)
            q2[:, :, :, 8] = 1.0
            # sink=2, recent=8, budget_tokens=20 -> hist_budget=10.
            # Frame 0 takes 6 (<=10); Frame 1 needs 8 (6+8=14 > 10) -> skip; Frame 2 takes 2 (6+2=8 <= 10).
            head_acts2 = {}
            past2, hits2 = snap2.retrieve_layer(0, q2, position_bias=rope,
                                                budget_tokens=20, head_activations=head_acts2)
            self.assertEqual(head_acts2[0], ((0, 2),))
            self.assertEqual(hits2, (0, 2, 3))
            self.assertEqual(past2.heads[0].key.shape[-2], 2 + 6 + 2 + 8)
            cache2.release_snapshot(1)

    def test_default_restores_original_scoring_and_shared_cache_layout(self):
        torch.manual_seed(18)
        query = torch.randn(3, 6, 8)
        keys = list(torch.randn(3, 2, 5, 8))
        pooled = query.mean(0).reshape(2, 3, 8).mean(1)
        # Preserve the original contraction/reduction order, not just equality
        # to a post-hoc mean of the new headwise scores.
        reference = torch.einsum('hd,fhnd->fn', pooled, torch.stack(keys)) / (2*8**.5)
        torch.testing.assert_close(segment_summary_scores(query, keys), reference, rtol=0, atol=0)
        torch.testing.assert_close(summary_scores(query, keys[0]),
                                   torch.einsum('hd,hnd->n', pooled, keys[0])/(2*8**.5), rtol=0, atol=0)
        logits = torch.einsum('fhgd,hnd->hgfn', query.reshape(3, 2, 3, 8), torch.cat(keys, 1))/8**.5
        frame_reference = logits.mean(2).mean((0, 1)).reshape(3, 5)
        torch.testing.assert_close(segment_frame_query_scores(query, keys), frame_reference, rtol=0, atol=0)
        for strategy, expected in (('summary', reference), ('frame_mean_query', frame_reference)):
            for mode in ('layer', 'head'):
                kwargs = {} if mode == 'layer' else dict(compression_granularity='head')
                cache = StreamingKVCache([(keys[0][:, :2], keys[0][:, :2])], 100000, 5,
                                         dtype=torch.float32, group_size=8, **kwargs)
                for i, key in enumerate(keys):
                    cache.append_frame(i, [(key, key+1)], score_keys=[key], frame_queries=[query[i]])
                cache.close_segment([query] if strategy == 'summary' else None, scoring_strategy=strategy)
                for i, frame in cache.frames.items():
                    entry = frame.layers[0]
                    if mode == 'layer':
                        ids = torch.where(expected[i] >= expected[i].mean())[0]
                        self.assertIsNone(entry.high_offsets)
                        self.assertEqual(entry.high_indices.tolist(), ids.tolist())
                        torch.testing.assert_close(entry.high_k, keys[i][:, ids], rtol=0, atol=0)
                        packed = entry.drop_low().shrink(8)
                        self.assertIsInstance(packed.high_k, PackedKV)
                        original = PackedKV.quantize(keys[i][:, ids], 8, axis='channel', bits=8)
                        torch.testing.assert_close(packed.high_k.data, original.data, rtol=0, atol=0)
                    else:
                        self.assertIsNotNone(entry.high_offsets)
                        self.assertEqual(entry.high_k.ndim, 2)
                self.assertEqual(cache.memory_stats()['compression_granularity'], mode)
                cache.audit_accounting()

    def test_switch_defaults_and_validation(self):
        self.assertEqual(StreamingConfig().compression_granularity, 'head')
        self.assertEqual(StreamingConfig(compression_granularity='layer', rate_policy='legacy').compression_granularity, 'layer')
        sink = torch.zeros(1, 2, 8)
        for invalid in ('heads', '', True, None):
            with self.assertRaisesRegex(ValueError, 'compression_granularity'):
                StreamingConfig(compression_granularity=invalid)
            with self.assertRaisesRegex(ValueError, 'compression_granularity'):
                StreamingKVCache([(sink, sink)], 100000, 5, compression_granularity=invalid)

    def test_each_head_uses_own_mean_and_owns_compact_storage(self):
        # Global averaging would erase both heads' distinct choices.
        scores = torch.tensor([[9., -1., -1., -1., -1.], [-9., 1., 1., 1., 1.]])
        key = torch.arange(2*5*8).reshape(2, 5, 8).float()
        source = LayerFrame.full(key, key+100, torch.float32)
        split = source.classify_scores(scores)
        self.assertEqual(split.high_offsets, (0, 1, 5))
        self.assertEqual(split.low_offsets, (0, 4, 5))
        self.assertEqual(split.high_indices.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(split.low_indices.tolist(), [1, 2, 3, 4, 0])
        pruned = split.drop_low()
        self.assertEqual(pruned.high_k.shape, (5, 8))
        self.assertEqual(pruned.high_k.untyped_storage().nbytes(), 5*8*4)
        self.assertNotEqual(pruned.high_k.data_ptr(), source.high_k.data_ptr())
        for h, ids in enumerate(([0], [1, 2, 3, 4])):
            k, v, indices = pruned.materialize_head(h)
            self.assertEqual(indices.tolist(), ids)
            torch.testing.assert_close(k[0], key[h, ids])
            torch.testing.assert_close(v[0], key[h, ids]+100)
        full_k, full_v, full_indices = split.materialize()
        torch.testing.assert_close(full_k, key)
        torch.testing.assert_close(full_v, key+100)
        self.assertEqual(full_indices.tolist(), list(range(5)))
        with self.assertRaisesRegex(ValueError, 'Unequal head lengths'):
            pruned.materialize()

    def test_ties_are_high_and_heads_with_no_low_tokens_are_valid(self):
        key = torch.randn(3, 5, 8)
        layer = LayerFrame.full(key, key).classify_scores(torch.tensor([
            [0., 0., 0., 0., 0.], [-2., 0., 0., 0., 2.], [1., 1., 1., 1., 1.]]))
        self.assertEqual(layer.high_offsets, (0, 5, 9, 14))
        self.assertEqual(layer.low_offsets, (0, 0, 1, 1))
        layer = layer.drop_low().shrink(8)
        for h, count in enumerate((5, 4, 5)):
            self.assertEqual(layer.materialize_head(h)[0].shape, (1, count, 8))
        self.assertEqual(layer.low_offsets, (0, 0, 0, 0))

    def test_budget_prunes_independently_and_preserves_recent_and_snapshot(self):
        sink = torch.zeros(2, 2, 128)
        key = torch.tensor([[9., -1., -1., -1., -1.], [-9., 1., 1., 1., 1.]])
        key = key[..., None].expand(2, 5, 128)
        cache = StreamingKVCache([(sink, sink)], 100000, 5, recent_frames=1, compression_granularity="head")
        for i in range(3):
            cache.append_frame(i, [(key, key+10)], score_keys=[key])
        cache.close_segment([torch.ones(2, 4, 128)])
        self.assertEqual(cache.counts['scoring_failures'], 0)
        for frame in cache.frames.values():
            self.assertEqual(frame.layers[0].high_offsets, (0, 1, 5))
        snapshot = cache.acquire_snapshot(1)
        protected = cache.frames[2]
        cache.budget = cache.persistent_bytes()-100
        cache._enforce_budget()
        self.assertEqual(cache.counts['dropped_low_frames'], 2)
        self.assertEqual(cache.counts['evicted_frames'], 0)
        self.assertLessEqual(cache.persistent_bytes(), cache.budget)
        self.assertIs(cache.frames[2], protected)
        for i in (0, 1):
            layer = cache.frames[i].layers[0]
            self.assertEqual(layer.bits, 16)
            self.assertEqual(layer.high_offsets, (0, 1, 5))
            self.assertEqual(layer.low_offsets, (0, 0, 0))
            self.assertEqual(snapshot.frames[i].layers[0].low_offsets, (0, 4, 5))
        cache.audit_accounting()
        cache.release_snapshot(1)
        cache.audit_accounting()

    def test_compact_quantization_matches_independent_heads_at_every_precision(self):
        torch.manual_seed(101)
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                for axis in ('channel', 'token'):
                    # Distinct magnitudes expose accidental groups spanning heads.
                    lengths = (1, 9, 37)
                    offsets = (0, 1, 10, 47)
                    x = torch.cat([torch.randn(n, 10, device=device)*(.1+100*h)
                                   for h, n in enumerate(lengths)]).to(dtype)
                    compact = CompactPackedKV.quantize(x, offsets, 24, axis=axis)
                    reference = [PackedKV.quantize(x[a:b][None], 24, axis=axis, bits=8, backend='torch')
                                 for a, b in zip(offsets, offsets[1:])]
                    for bits in (8, 4, 2):
                        self.assertEqual(compact.bits, bits)
                        self.assertEqual(compact.data.numel(), sum(p.data.numel() for p in reference))
                        for h, expected in enumerate(reference):
                            actual = compact.head(h)
                            for field in ('data', 'scale', 'offset'):
                                torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
                            torch.testing.assert_close(actual.dequantize(dtype=dtype),
                                                       expected.dequantize(dtype=dtype, backend='torch'), rtol=0, atol=0)
                        torch.testing.assert_close(compact.dequantize(dtype=dtype),
                                                   torch.cat([p.dequantize(dtype=dtype)[0] for p in reference]), rtol=0, atol=0)
                        compact = compact.shrink()
                        reference = [p.shrink(backend='torch') for p in reference]

    def make_cache(self, bits, device='cpu', dtype=torch.float32):
        torch.manual_seed(47)
        rope = RotaryEmbeddingESM(8, distance_scale=.7).to(device)
        sink = torch.randn(2, 2, 16, device=device, dtype=dtype)
        cache = StreamingKVCache([(sink, torch.randn_like(sink))], 100000, 5,
                                 recent_frames=1, group_size=8, dtype=dtype, compression_granularity="head")
        for i in range(3):
            raw = torch.randn(2, 5, 16, device=device, dtype=dtype)
            positions = torch.arange(17+i*5, 22+i*5, device=device)
            key = reference_rotate(raw, positions, rope)
            cache.append_frame(i, [(key, torch.randn_like(key))], score_keys=[raw], rope_start=17+i*5)
        cache.close_segment([torch.zeros(2, 4, 16, device=device)])
        # Distinct counts AND different positions in the two heads. The recent
        # frame remains complete, as in actual budget enforcement.
        scores = torch.tensor([[9., -1., -1., -1., -1.], [-9., 1., 1., 1., 1.]], device=device)
        for i in range(2):
            old = cache.frames[i]
            k, v, _ = old.layers[0].materialize()
            layer = LayerFrame.full(k, v, dtype).classify_scores(scores).drop_low()
            while layer.bits > bits:
                layer = layer.shrink(8)
            cache.frames[i] = replace(old, layers=(layer,))
        return cache, rope

    def forward(self, q, k, v, past, rope, window, packed=False):
        flat = lambda x: x.transpose(1, 2).flatten(-2)
        fn = streaming_attention_forward(window, 2, fattn=False, packed_attention=packed)
        out, past = fn(SimpleNamespace(), flat(q), flat(k), rope, True, past,
                       lambda _: flat(q), lambda _: flat(k), lambda _: flat(v), lambda x: x,
                       q.shape[-1], q.shape[1], k.shape[1])
        return out.view(1, q.shape[-2], q.shape[1], q.shape[-1]).transpose(1, 2), past

    @torch.inference_mode()
    def test_gqa_prefill_decode_and_window_rollover_match_independent_dense_oracle(self):
        for bits in (16, 8, 4, 2):
            cache, rope = self.make_cache(bits)
            snapshot = cache.acquire_snapshot(1)
            retrieved, ids = snapshot.retrieve_layer(0, torch.ones(1, 4, 1, 16), 3,
                                                     position_bias=rope, headwise=True)
            self.assertEqual(ids, (0, 1, 2))
            self.assertEqual([h.key.shape[-2] for h in retrieved.heads], [9, 15])
            # Cross-head shared qa_rope_base = max(f.rope_start + f.token_count) = 27 + 5 = 32.
            self.assertEqual([h.qa_rope_base for h in retrieved.heads], [32, 32])
            with self.assertRaisesRegex(ValueError, 'headwise=True'):
                snapshot.retrieve_layer(0, torch.ones(1, 4, 1, 16), 3, position_bias=rope)
            cached_k = [h.key.clone() for h in retrieved.heads]
            raw_k = [reference_rotate(h.key, -h.positions, rope) for h in retrieved.heads]
            values = [h.value.clone() for h in retrieved.heads]
            qa_base = 32
            preserved_active = True
            hits = set()
            past = RetrieveLayer(snapshot, 0, 3, hits)
            for step, (length, window) in enumerate(((3, 100), (2, 100), (1, 4), (3, 4), (1, 4))):
                q, k = torch.randn(1, 4, length, 16), torch.randn(1, 2, length, 16)
                v = torch.randn_like(k)
                expected = []
                use_preserved = preserved_active and all(rk.shape[-2] + length <= window for rk in cached_k)
                if use_preserved:
                    text_pos = torch.arange(qa_base, qa_base + length)
                    for h in range(2):
                        rq = reference_rotate(q[:, h*2:h*2+2], text_pos, rope)
                        rk = torch.cat((cached_k[h], reference_rotate(k[:, h:h+1], text_pos, rope)), -2)
                        rv = torch.cat((values[h], v[:, h:h+1]), -2)
                        scores = (rq @ rk.expand(-1, 2, -1, -1).transpose(-1, -2)) / (16 ** 0.5)
                        if length > 1:
                            future = torch.triu(torch.ones((length, length), dtype=torch.bool), diagonal=1)
                            scores[..., -length:].masked_fill_(future, float('-inf'))
                        expected.append(scores.softmax(-1) @ rv.expand(-1, 2, -1, -1))
                        if step:  # Retrieval probe is not part of the generated prefix.
                            cached_k[h], values[h] = rk, rv
                            raw_k[h] = torch.cat((raw_k[h], k[:, h:h+1]), -2)
                    if step:
                        qa_base += length
                else:
                    preserved_active = False
                    for h in range(2):
                        rk_raw = torch.cat((raw_k[h], k[:, h:h+1]), -2)
                        rv = torch.cat((values[h], v[:, h:h+1]), -2)
                        expected.append(reference_attention(q[:, h*2:h*2+2], rk_raw, rv, rope, window, 2))
                        if step:
                            if rk_raw.shape[-2] > 2 + window:
                                raw_k[h] = torch.cat((rk_raw[:, :, :2], rk_raw[:, :, -window:]), -2)
                                values[h] = torch.cat((rv[:, :, :2], rv[:, :, -window:]), -2)
                            else:
                                raw_k[h], values[h] = rk_raw, rv
                actual, past = self.forward(q, k, v, past, rope, window)
                self.assertIsInstance(past, HeadwiseRotaryCache)
                if not use_preserved and step:
                    for head_past in past.heads:
                        self.assertIsNone(head_past.qa_rope_base)
                        self.assertLessEqual(head_past.key.shape[-2], 2 + window)
                torch.testing.assert_close(actual, torch.cat(expected, 1), rtol=3e-5, atol=3e-6)
            self.assertEqual(hits, {0, 1, 2})
            cache.audit_accounting()
            cache.release_snapshot(1)

    @torch.inference_mode()
    def test_packed_and_ragged_window_rollover_preserve_exact_positions(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() and torch.version.cuda is not None
                             and importlib.util.find_spec('triton') is not None else [])
        for device in devices:
            for bits in (16, 4):
                with self.subTest(device=device, bits=bits):
                    cache, rope = self.make_cache(bits, device=device, dtype=torch.float32)
                    snapshot = cache.acquire_snapshot(1)
                    probe_q = torch.ones(1, 4, 1, 16, device=device)
                    dense_init, _ = snapshot.retrieve_layer(0, probe_q, 3, position_bias=rope, headwise=True)
                    packed_init, _ = snapshot.retrieve_layer(0, probe_q, 3, position_bias=rope, headwise=True, packed=True)
                    for d_h, p_h in zip(dense_init.heads, packed_init.heads):
                        pk, pv, ppos = p_h.materialize()
                        torch.testing.assert_close(pk, d_h.key, rtol=2e-5, atol=2e-6)
                        torch.testing.assert_close(pv, d_h.value, rtol=2e-5, atol=2e-6)
                        torch.testing.assert_close(ppos, d_h.positions, rtol=0, atol=0)
                    if device == 'cuda':
                        ragged_init, _ = snapshot.retrieve_layer(0, probe_q, 3, position_bias=rope, batched=True)
                        rag_hw = ragged_init.as_headwise()
                        for d_h, r_h in zip(dense_init.heads, rag_hw.heads):
                            torch.testing.assert_close(r_h.key, d_h.key, rtol=2e-5, atol=2e-6)
                            torch.testing.assert_close(r_h.value, d_h.value, rtol=2e-5, atol=2e-6)
                            torch.testing.assert_close(r_h.positions, d_h.positions, rtol=0, atol=0)
                    # Overflow window=4 from RetrieveLayer on dense, packed, and (CUDA) ragged must all agree.
                    steps = [(torch.randn(1, 4, n, 16, device=device),
                              torch.randn(1, 2, n, 16, device=device),
                              torch.randn(1, 2, n, 16, device=device), w)
                             for n, w in ((2, 100), (2, 100), (1, 4), (2, 4))]
                    dense_past = RetrieveLayer(snapshot, 0, 3, set())
                    packed_past = RetrieveLayer(snapshot, 0, 3, set())
                    ragged_past = RetrieveLayer(snapshot, 0, 3, set()) if device == 'cuda' else None
                    for q, k, v, w in steps:
                        with patch('model.suprkv.attention.ragged_supported', return_value=False):
                            out_d, dense_past = self.forward(q, k, v, dense_past, rope, w, packed=False)
                        out_p, packed_past = self.forward(q, k, v, packed_past, rope, w, packed=True)
                        torch.testing.assert_close(out_p, out_d, rtol=2e-4, atol=2e-4)
                        if ragged_past is not None:
                            out_r, ragged_past = self.forward(q, k, v, ragged_past, rope, w, packed=False)
                            torch.testing.assert_close(out_r, out_d, rtol=2e-4, atol=2e-4)
                    self.assertIsInstance(packed_past, HeadwiseRotaryCache)
                    for h in packed_past.heads:
                        self.assertLessEqual(h.key.shape[-2], 2 + 4)
                    if ragged_past is not None:
                        self.assertIsInstance(ragged_past, HeadwiseRotaryCache)
                        for h in ragged_past.heads:
                            self.assertLessEqual(h.key.shape[-2], 2 + 4)
                    cache.release_snapshot(1)

    def test_packed_views_preserve_positions_and_accounting_keeps_snapshots_immutable(self):
        cache, rope = self.make_cache(4)
        snapshot = cache.acquire_snapshot(1)
        query = torch.ones(1, 4, 1, 16)
        dense, _ = snapshot.retrieve_layer(0, query, 3, position_bias=rope, headwise=True)
        packed, _ = snapshot.retrieve_layer(0, query, 3, headwise=True, packed=True, position_bias=rope)
        for raw, compressed in zip(dense.heads, packed.heads):
            k, v, ranks = compressed.materialize()
            # In-window 1D RoPE preserves encoding positions directly (delta == 0 -> no re-rotation).
            torch.testing.assert_close(k, raw.key, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(v, raw.value)
            self.assertEqual(compressed.rope_base, raw.qa_rope_base)
        before = snapshot.frames[0].layers[0].high_k.data.clone()
        old = cache.frames[0]
        cache.frames[0] = replace(old, layers=(old.layers[0].shrink(8),))
        cache.audit_accounting()
        torch.testing.assert_close(snapshot.frames[0].layers[0].high_k.data, before, rtol=0, atol=0)
        state = cache.frame_states()
        self.assertEqual(state['count_unit'], 'mean_tokens_per_kv_head')
        self.assertEqual(state['frames'][0]['head_counts'], [[[0, 0, 0, 1], [0, 0, 0, 4]]])
        self.assertEqual(state['frames'][0]['counts'], [[0, 0, 0, 2.5]])
        cache.release_snapshot(1)
        cache.audit_accounting()

    @torch.inference_mode()
    def test_1d_rope_qa_preserves_cross_head_phase_alignment_and_compacts_on_overflow(self):
        from model.suprkv.rotary import rotate_at
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            torch.manual_seed(11)
            rope = RotaryEmbeddingESM(16, base=10000).to(device)
            sink_k = rotate_at(torch.randn(2, 2, 16, device=device), torch.arange(2, device=device), rope)
            sink_v = torch.zeros_like(sink_k)
            cache = StreamingKVCache([(sink_k, sink_v)], 10**9, 64, recent_frames=1,
                                     group_size=8, dtype=torch.float32,
                                     compression_granularity='head', position_bias=rope)
            raw_frames = []
            for f in range(12):
                raw = torch.randn(2, 64, 16, device=device)
                post = reference_rotate(raw, torch.arange(2 + 64 * f, 2 + 64 * (f + 1), device=device), rope)
                cache.append_frame(float(f), [(post, torch.zeros_like(post))],
                                   score_keys=[raw], rope_start=2 + 64 * f)
                raw_frames.append(raw)
            # Prune historical frames (0..10): head 0 keeps 16 tokens, head 1 keeps 48 tokens; recent (11) keeps 64.
            head_scores = torch.full((2, 64), -1.0, device=device)
            head_scores[0, :16] = 10.0
            head_scores[1, :48] = 10.0
            for f in range(11):
                entry = cache.frames[f].layers[0].classify_scores(head_scores).drop_low(
                    position_bias=rope, rope_start=cache.frames[f].rope_start)
                cache.frames[f] = replace(cache.frames[f], layers=(entry,), closed=True)
            cache.frames[11] = replace(cache.frames[11], closed=True)
            snapshot = cache.acquire_snapshot(1)
            q = torch.randn(1, 4, 3, 16, device=device)
            qk = torch.randn(1, 2, 3, 16, device=device)

            def check_sink_probs(probs, expected_qa_pos_by_head):
                q_rot = rotate_at(q, torch.arange(3, device=device), rope)
                qk_rot = rotate_at(qk, torch.arange(3, device=device), rope)
                anchor = (64 + 1) // 2
                frame_reps = torch.stack([
                    torch.stack([raw_frames[f][0, :16].mean(0), raw_frames[f][1, :48].mean(0)])
                    for f in range(11)
                ] + [raw_frames[11].mean(1)])
                frame_rot = rotate_at(frame_reps, torch.full((12, 1), -anchor, device=device), rope)
                sink_rot = torch.stack([
                    rotate_at(sink_k[h], torch.tensor(-expected_qa_pos_by_head[h], device=device), rope)
                    for h in range(2)
                ])
                ref_probs = []
                for h in range(2):
                    keys_h = torch.cat([frame_rot[:, h], sink_rot[h], qk_rot[0, h]], dim=0)
                    scores_h = (q_rot[0, 2*h:2*h+2] @ keys_h.T) / (16 ** 0.5)
                    cnt = [16 if h == 0 else 48] * 11 + [64]
                    scores_h[..., :12] += torch.tensor([float(torch.tensor(c).float().log()) for c in cnt], device=device)
                    future = torch.triu(torch.ones((3, 3), dtype=torch.bool, device=device), diagonal=1)
                    scores_h[..., -3:].masked_fill_(future, float('-inf'))
                    ref_probs.append(scores_h.softmax(-1)[..., :11].mean((0, 1)))
                torch.testing.assert_close(probs, torch.stack(ref_probs), rtol=1e-4, atol=1e-4)

            # Regime 1 (in-window, max_pos=4096): qa_pos = 2 + 12*64 = 770 matches exact encoding end.
            _, probs_t1, _ = snapshot.history_probabilities(
                0, q, rope, question_key=qk, topk=4, max_position_embeddings=4096)
            check_sink_probs(probs_t1, (770, 770))

            # Regime 2 (overflow frame-slot compaction, max_pos=400, topk=4): 2 + 4*64 = 258 <= 400 - 10.
            _, probs_t2, _ = snapshot.history_probabilities(
                0, q, rope, question_key=qk, topk=4, max_position_embeddings=400, qa_reserved_tokens=10)
            check_sink_probs(probs_t2, (258, 258))

            # Regime 3 (extreme short window, max_pos=200, reserved=10 -> max_prefix=190):
            # 2 + 4*64 = 258 > 190 -> _rope1d_layout returns (None, None) -> falls back to per-head
            # surviving-token distances: head 0 = 2 + 64 + 3*16 = 114, head 1 = min(2 + 64 + 3*48, 190) = 190.
            self.assertEqual(
                snapshot._rope1d_layout(2, snapshot.frames, max_position_embeddings=200, reserved_tokens=10, max_frames=4),
                (None, None),
            )
            _, probs_t3, _ = snapshot.history_probabilities(
                0, q, rope, question_key=qk, topk=4, max_position_embeddings=200, qa_reserved_tokens=10)
            check_sink_probs(probs_t3, (114, 190))

            # Verify Regime 1 (in-window) and Regime 2 (overflow where cross-head union can exceed max_pos
            # while each head fits non-overlapping full frame slots; never overlapping or inverted!).
            # budget_tokens = 2 sink + 64 recent + 48 hist = 114 ->
            # Head 0 (16 tok/hist) gets 3 hist + 1 recent = 4 frames (qa_rope_base=258);
            # Head 1 (48 tok/hist) gets 1 hist + 1 recent = 2 frames (qa_rope_base=130).
            for max_pos, reserved, expect_shared_base in ((4096, 10, True), (460, 10, False)):
                dense, ids = snapshot.retrieve_layer(
                    0, q, 4, position_bias=rope, budget_tokens=114,
                    max_position_embeddings=max_pos, qa_reserved_tokens=reserved)
                for h_cache in dense.heads:
                    self.assertIsNotNone(h_cache.qa_rope_base)
                    self.assertLessEqual(h_cache.qa_rope_base + reserved, max_pos)
                    # Strictly monotone increasing RoPE positions (ZERO overlap or time inversion).
                    self.assertTrue(bool((h_cache.positions[1:] > h_cache.positions[:-1]).all()))
                    # Recent frame keeps exact intra-frame spacing and identical relative distance to q across heads.
                    recent_pos = h_cache.positions[-64:]
                    self.assertEqual((recent_pos - recent_pos[0]).tolist(), list(range(64)))
                    self.assertEqual((h_cache.qa_rope_base - recent_pos).tolist(), list(range(64, 0, -1)))
                if expect_shared_base:
                    self.assertEqual(dense.heads[0].qa_rope_base, dense.heads[1].qa_rope_base)
                    self.assertEqual(dense.heads[0].positions[-64:].tolist(), dense.heads[1].positions[-64:].tolist())
                else:
                    self.assertEqual([h.qa_rope_base for h in dense.heads], [2 + 4 * 64, 2 + 2 * 64])
                if device == 'cuda':
                    ragged, r_ids = snapshot.retrieve_layer(
                        0, q, 4, position_bias=rope, budget_tokens=114, batched=True,
                        max_position_embeddings=max_pos, qa_reserved_tokens=reserved)
                    packed, p_ids = snapshot.retrieve_layer(
                        0, q, 4, position_bias=rope, budget_tokens=114, packed=True,
                        max_position_embeddings=max_pos, qa_reserved_tokens=reserved)
                    self.assertEqual(ids, r_ids)
                    self.assertEqual(ids, p_ids)
                    self.assertEqual(ragged.host_rope_bases, tuple(h.qa_rope_base for h in dense.heads))
                    for h, (dh, ph) in enumerate(zip(dense.heads, packed.heads)):
                        start, n = ragged.host_offsets[h], ragged.host_lengths[h]
                        torch.testing.assert_close(ragged.key[start:start+n], dh.key[0, 0], rtol=1e-4, atol=1e-4)
                        pk, pv, _ = ph.materialize()
                        torch.testing.assert_close(pk, dh.key, rtol=1e-4, atol=1e-4)
                        torch.testing.assert_close(pv, dh.value, rtol=0, atol=0)
                        self.assertEqual(ph.rope_base, dh.qa_rope_base)

            # Verify Regime 3 (extreme short window max_pos=120): cleanly falls back to REBASE_MODE=0
            # (strictly-monotone surviving-token compaction, qa_rope_base=None, zero frame overlap).
            dense_fb, ids_fb = snapshot.retrieve_layer(
                0, q, 4, position_bias=rope, budget_tokens=114,
                max_position_embeddings=120, qa_reserved_tokens=10)
            self.assertTrue(all(h.qa_rope_base is None for h in dense_fb.heads))
            if device == 'cuda':
                ragged_fb, _ = snapshot.retrieve_layer(
                    0, q, 4, position_bias=rope, budget_tokens=114, batched=True,
                    max_position_embeddings=120, qa_reserved_tokens=10)
                packed_fb, _ = snapshot.retrieve_layer(
                    0, q, 4, position_bias=rope, budget_tokens=114, packed=True,
                    max_position_embeddings=120, qa_reserved_tokens=10)
                self.assertIsNone(ragged_fb.host_rope_bases)
                for h, (dh, ph) in enumerate(zip(dense_fb.heads, packed_fb.heads)):
                    self.assertIsNone(ph.rope_base)
                    start, n = ragged_fb.host_offsets[h], ragged_fb.host_lengths[h]
                    expected_rebased = rotate_at(dh.key, torch.arange(n, device=device) - dh.positions, rope)
                    torch.testing.assert_close(ragged_fb.key[start:start+n], expected_rebased[0, 0], rtol=1e-4, atol=1e-4)
                    pk, pv, _ = ph.materialize()
                    torch.testing.assert_close(pk, expected_rebased, rtol=1e-4, atol=1e-4)
                    torch.testing.assert_close(pv, dh.value, rtol=0, atol=0)

    @torch.inference_mode()
    def test_1d_rope_prerope_representative_avoids_phase_cancellation_and_spatial_skew(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            rope = RotaryEmbeddingESM(16, base=10000).to(device)
            sink = torch.zeros(2, 2, 16, device=device)
            cache = StreamingKVCache([(sink, sink)], 10**9, 196, recent_frames=1,
                                     group_size=8, dtype=torch.float32,
                                     compression_granularity='head', position_bias=rope)
            # Identical constant high-frequency semantic vector across all 196 tokens.
            raw = torch.zeros(2, 196, 16, device=device)
            raw[:, :, 0] = 1.0
            raw[:, :, 8] = 0.5
            # Append two historical frames at very different rope_start offsets, plus one recent frame.
            # Frame 0 passes score_keys; Frame 1 omits score_keys (uncompressed fallback un-rotates post-RoPE K).
            post0 = reference_rotate(raw, torch.arange(10, 206, device=device), rope)
            post1 = reference_rotate(raw, torch.arange(5000, 5196, device=device), rope)
            post2 = reference_rotate(raw, torch.arange(10000, 10196, device=device), rope)
            cache.append_frame(0.0, [(post0, torch.zeros_like(post0))], score_keys=[raw], rope_start=10)
            cache.append_frame(1.0, [(post1, torch.zeros_like(post1))], rope_start=5000)
            cache.append_frame(2.0, [(post2, torch.zeros_like(post2))], score_keys=[raw], rope_start=10000)
            # Pre-RoPE representative keeps full norm (no 196-token phase cancellation) and matches across paths.
            rep0 = cache.frames[0].layers[0].representative
            rep1 = cache.frames[1].layers[0].representative
            torch.testing.assert_close(rep0, raw.mean(1), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(rep1, raw.mean(1), rtol=1e-4, atol=1e-4)
            # Compare against legacy post-RoPE mean norm (which collapses to <0.02 in dim 0).
            self.assertLess(float(post0.mean(1)[0, 0].abs()), 0.05)
            self.assertGreater(float(rep0[0, 0].abs()), 0.99)
            # Now prune Frame 0 to keep TOP patches [0..31] and Frame 1 to keep BOTTOM patches [164..195].
            top_scores = torch.full((2, 196), -1.0, device=device)
            top_scores[:, :32] = 10.0
            bot_scores = torch.full((2, 196), -1.0, device=device)
            bot_scores[:, 164:] = 10.0
            cache.frames[0] = replace(cache.frames[0], layers=(cache.frames[0].layers[0].classify_scores(top_scores),), closed=True)
            cache.frames[1] = replace(cache.frames[1], layers=(cache.frames[1].layers[0].classify_scores(bot_scores),), closed=True)
            cache.frames[2] = replace(cache.frames[2], closed=True)
            # Trigger _enforce_budget drop_low (un-rotates surviving post-RoPE high_k by -(rope_start + high_indices)).
            cache.last_event = dict(dropped_low=0, quantized=0, evicted=0)
            cache.budget = cache.persistent_bytes() - 1000
            cache._enforce_budget()
            cache.audit_accounting()
            self.assertEqual(cache.frames[0].layers[0].low_indices.numel(), 0)
            self.assertEqual(cache.frames[1].layers[0].low_indices.numel(), 0)
            torch.testing.assert_close(cache.frames[0].layers[0].representative, raw.mean(1), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(cache.frames[1].layers[0].representative, raw.mean(1), rtol=1e-4, atol=1e-4)
            # Top-surviving Frame 0 and bottom-surviving Frame 1 must score identically in both rank_history & history_probabilities.
            snapshot = cache.acquire_snapshot(1)
            q = torch.randn(1, 4, 2, 16, device=device)
            _, _, rank_logits = snapshot.rank_history(0, q, rope, per_head=True, topk=2)
            _, probs, prob_logits = snapshot.history_probabilities(0, q, rope, topk=2)
            torch.testing.assert_close(rank_logits[:, 0], rank_logits[:, 1], rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(prob_logits[:, 0], prob_logits[:, 1], rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(rank_logits, prob_logits, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(probs[:, 0], probs[:, 1], rtol=1e-4, atol=1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    @torch.inference_mode()
    def test_cuda_packed_ragged_attention_without_dense_materialization(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for bits in (8, 4, 2):
                cache, rope = self.make_cache(bits, 'cuda', dtype)
                snapshot = cache.acquire_snapshot(1)
                dense, packed = RetrieveLayer(snapshot, 0, 3, set()), RetrieveLayer(snapshot, 0, 3, set())
                for step, (length, window) in enumerate(((3, 100), (1, 100), (2, 4), (1, 4))):
                    q = torch.randn(1, 4, length, 16, device='cuda', dtype=dtype)
                    k, v = torch.randn_like(q[:, :2]), torch.randn_like(q[:, :2])
                    expected, dense = self.forward(q, k, v, dense, rope, window)
                    if step < 2:
                        with patch.object(PackedKV, 'dequantize', side_effect=AssertionError('dense KV')), \
                             patch.object(LayerFrame, 'materialize_head', side_effect=AssertionError('dense frame')):
                            actual, packed = self.forward(q, k, v, packed, rope, window, True)
                        self.assertTrue(all(isinstance(h, PackedRotaryCache) for h in packed.heads))
                    else:
                        actual, packed = self.forward(q, k, v, packed, rope, window, True)
                    tol = .03 if dtype == torch.bfloat16 else .006 if dtype == torch.float16 else 3e-5
                    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


if __name__ == '__main__':
    unittest.main()
