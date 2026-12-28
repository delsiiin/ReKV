"""Regression checks for the normalization axis and real per-head materialization."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch

from observation.head_budget import RetrievalProbe, head_probabilities, allocations, fixed_allocation, pick_frames, reference_curves
from model.rekv.attention.rope import RotaryEmbeddingESM
from model.suprkv.cache import StreamingKVCache
from model.suprkv.ragged_cache import from_frames
from model.suprkv.rotary import rotate_at


class HeadBudgetTests(unittest.TestCase):
    def test_probabilities_before_grouping_and_flattening(self):
        logits = torch.tensor([[4., 1., 0.], [0., 2., 0.], [1., 1., 1.], [1., 1., 1.]])
        probs = head_probabilities(logits, 2, 4)
        expected = (logits / 2).softmax(-1).reshape(2, 2, 3).mean(1)
        np.testing.assert_allclose(probs, expected)
        np.testing.assert_allclose(probs, head_probabilities(logits + torch.tensor([[5], [-3], [4], [-8]]), 2, 4))
        np.testing.assert_array_equal(allocations(probs, 1), [2, 0])
        shifted = np.array([[.6, .2, .2], [.4, .3, .3]])
        np.testing.assert_array_equal(allocations(shifted, 1), [1, 1])
        np.testing.assert_array_equal(fixed_allocation([.9, .1], 4, 3), [3, 1])

    def test_full_prompt_softmax_matches_production_and_uniform_reference(self):
        # Verify 3D full-prompt softmax slicing with causal question masking.
        prompt_logits = torch.zeros(4, 2, 6)  # 2 hist + 1 recent + 1 sink + 2 causal question
        prompt_logits[2:, :, 3] = 40.0  # Sink dominates KV head 1
        probs = head_probabilities(prompt_logits, 2, 4, history_count=2, causal_question=2)
        np.testing.assert_allclose(probs[0], [(1/5 + 1/6) / 2] * 2, atol=1e-6)
        self.assertLess(probs[1].sum(), 1e-6)
        np.testing.assert_array_equal(allocations(probs, 1), [2, 0])

        # Verify RetrievalProbe uses the exact same full-prompt probabilities as CacheSnapshot.
        rope = RotaryEmbeddingESM(4)
        sink = torch.zeros(2, 1, 8)
        sink[1, 0, 4] = 40.0
        cache = StreamingKVCache([(sink, sink)], 10000, 1, recent_frames=1, dtype=torch.float32)
        for i in range(4):
            cache.append_frame(i, [(torch.zeros(2, 1, 8), torch.zeros(2, 1, 8))], rope_start=1 + i)
        snapshot = cache.acquire_snapshot(1)
        q = torch.zeros(1, 4, 2, 8)
        q[:, :, :, 4] = 1.0
        qk = torch.zeros(1, 2, 2, 8)
        probe = RetrievalProbe(snapshot, 'adaptive')
        probe.retrieve_layer(0, q, topk=2, profiler=None, position_bias=rope, batched=False, question_key=qk)
        _, prod_probs, _ = snapshot.history_probabilities(0, q, rope, question_key=qk)
        np.testing.assert_allclose(probe.layers[0]['prob'], prod_probs.numpy(), rtol=0, atol=0)
        self.assertEqual(probe.layers[0]['history_quotas'], [2, 0])
        # Head 0 has zero logits everywhere -> matches uniform reference history_mass: 3*(1/6 + 1/7)/2.
        self.assertAlmostEqual(float(probe.layers[0]['prob'][0].sum()), 3 * (1/6 + 1/7) / 2, places=6)

    def test_reference_mask_includes_sink_recent_and_causal_question(self):
        # Zero Q gives uniform weights over visible tokens. Query positions see
        # 5 then 6 keys: sink + two historical tokens + recent + question prefix.
        rope = RotaryEmbeddingESM(4)
        sink = torch.zeros(1, 1, 4)
        cache = StreamingKVCache([(sink, sink)], 10000, 1, recent_frames=1, dtype=torch.float32)
        for i in range(3):
            cache.append_frame(i, [(sink, sink)])
        snapshot = cache.acquire_snapshot(1)
        trace = dict(selected=[[0, 1, 2]], candidate_ids=[0, 1], prob=np.array([[.25, .75]]))
        probe = SimpleNamespace(full_queries=[torch.zeros(1, 2, 2, 4)], snapshot=snapshot,
                                layers=[trace], by_id={f.frame_id: f for f in snapshot.frames})
        past = SimpleNamespace(key=torch.zeros(6, 4), host_offsets=(0, 6), host_lengths=(4,))
        engine = SimpleNamespace(decoder=SimpleNamespace(position_bias=rope))
        row = reference_curves(engine, probe, [past])[0]['heads'][0]
        self.assertAlmostEqual(row['history_mass'], 1/5+1/6, places=6)
        np.testing.assert_allclose(row['coverage'], [.5, 1.], atol=1e-6)
        self.assertEqual(row['rank'], [1, 0])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    @torch.inference_mode()
    def test_different_frame_sequences_materialize_at_each_heads_own_positions(self):
        device = 'cuda'
        rope = RotaryEmbeddingESM(32).to(device)
        sink = torch.zeros(2, 3, 32, device=device)
        cache = StreamingKVCache([(sink, sink)], 10000, 4, dtype=torch.float32)
        for f in range(4):
            kv = torch.arange(2*4*32, device=device).float().reshape(2, 4, 32)/256 + f
            cache.append_frame(f, [(kv, -kv)], rope_start=11+9*f)
        frames = cache.acquire_snapshot(1).frames
        selected = [[frames[0], frames[2], frames[3]], [frames[3]]]
        result = from_frames((sink, sink), (), 0, rope, sink.dtype, frames_by_head=selected)
        self.assertEqual(result.host_lengths, (15, 7))
        for h, sequence in enumerate(selected):
            keys, values, source = [sink[h]], [sink[h]], [torch.arange(3, device=device)]
            for frame in sequence:
                k, v, idx = frame.layers[0].materialize_head(h)
                keys.append(k[0])
                values.append(v[0])
                source.append(idx.long()+frame.rope_start)
            n = result.host_lengths[h]
            start = result.host_offsets[h]
            expected = rotate_at(torch.cat(keys), torch.arange(n, device=device)-torch.cat(source), rope)
            torch.testing.assert_close(result.key[start:start+n], expected, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(result.value[start:start+n], torch.cat(values))

    def test_head_budget_helpers_skip_per_head_zero_bit_evicted_frames(self):
        prob = np.array([[0.9, 0.05, 0.05], [0.8, 0.15, 0.05]])
        # Frame 0 evicted on head 1 only.
        alive = np.array([[True, True, True], [False, True, True]])
        self.assertEqual(allocations(prob, 1, alive=alive).tolist(), [1, 1])
        self.assertEqual(fixed_allocation([0.5, 0.5], 5, alive.sum(axis=1)).tolist(), [3, 2])
        orders = np.argsort(-np.where(alive, prob, -np.inf), axis=1, kind='stable')
        picked = pick_frames(orders, [2, 2], [10, 20, 30], [99], alive=alive)
        self.assertEqual(picked, [[10, 20, 99], [20, 30, 99]])
        # Verify RetrievalProbe + reference_curves handle a 0-token evicted head frame cleanly.
        rope = RotaryEmbeddingESM(4)
        sink = torch.zeros(2, 1, 8)
        cache = StreamingKVCache([(sink, sink)], 10000, 2, recent_frames=1, dtype=torch.float32,
                                 compression_granularity='head')
        for i in range(4):
            kv = torch.zeros(2, 2, 8)
            cache.append_frame(i, [(kv, kv)], score_keys=[kv], rope_start=1 + i * 2)
        cache.close_segment([torch.zeros(1, 4, 8)])
        # Drop head 1 on frame 0 to simulate per-head 0-bit eviction.
        f0 = cache.frames[0]
        cache.frames[0] = f0.__class__(
            f0.frame_id, f0.timestamp, f0.segment_id,
            (f0.layers[0].drop_heads({1}),),
            closed=True, rope_start=f0.rope_start, token_count=f0.token_count,
        )
        snapshot = cache.acquire_snapshot(1)
        q = torch.zeros(1, 4, 2, 8)
        qk = torch.zeros(1, 2, 2, 8)
        probe = RetrievalProbe(snapshot, 'full')
        past, _ = probe.retrieve_layer(0, q, topk=3, profiler=None, position_bias=rope, batched=False, question_key=qk)
        self.assertNotIn(0, probe.layers[0]['selected'][1])
        self.assertIn(0, probe.layers[0]['selected'][0])
        engine = SimpleNamespace(decoder=SimpleNamespace(position_bias=rope))
        curves = reference_curves(engine, probe, [past])
        self.assertEqual(curves[0]['heads'][1]['mass_by_frame'][0], 0.0)
