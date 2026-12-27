"""Event-batched quantization, dirty-frame invalidation and prefix restoration."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from model.suprkv.cache import LayerFrame, StreamingKVCache
from model.suprkv.encoding import EncodingPrefix
from model.suprkv.batch_quantization import lower
from model.suprkv.prefix_batch import materialize_many
from model.suprkv.encoding_attention import EncodingSegments, attend


class InvalidationTests(unittest.TestCase):
    def test_only_changed_frames_are_checked_and_rebinding_is_safe(self):
        torch.set_num_threads(1)
        sink = torch.zeros(2, 2, 8)
        cache = StreamingKVCache([(sink, sink)], 10000, 16, dtype=torch.float32)
        for i in range(3):
            k = torch.randn(2, 16, 8)
            cache.append_frame(i, [(k, k)], score_keys=[k])
        prefix = EncodingPrefix()
        kwargs = dict(capture_scores=False, capture_frame_query=False)
        prefix.contexts(cache, **kwargs)
        with patch.object(cache.frames, 'get', wraps=cache.frames.get) as get:
            prefix.prune(cache.frames)
            self.assertEqual(get.call_count, 0)
        cache.frames[0] = replace(cache.frames[0], hits=1)
        with patch.object(cache.frames, 'get', wraps=cache.frames.get) as get:
            prefix.prune(cache.frames)
            self.assertEqual(get.call_count, 0)
        old = cache.frames[1]
        classified = old.layers[0].classify_scores(torch.randn(16))
        cache.frames[1] = replace(old, layers=(classified,))
        # Multiple changes to the same frame are coalesced into one check.
        cache.frames[1] = replace(cache.frames[1], layers=(classified.drop_low(),))
        with patch.object(cache.frames, 'get', wraps=cache.frames.get) as get:
            prefix.prune(cache.frames)
            self.assertEqual(get.call_count, 1)
        self.assertNotIn((1, 0), prefix.entries)
        self.assertIn((0, 0), prefix.entries)
        prefix.contexts(cache, **kwargs)
        del cache.frames[0]
        prefix.prune(cache.frames)
        self.assertNotIn((0, 0), prefix.entries)
        previous = cache.frames
        cache.frames = dict(cache.frames)
        prefix.contexts(cache, **kwargs)
        self.assertFalse(previous._listeners)
        prefix.prune(dict(cache.frames))
        self.assertFalse(cache.frames._listeners)
        prefix.contexts(cache, **kwargs)
        prefix.clear()
        self.assertFalse(cache.frames._listeners)
        self.assertEqual(prefix.working_bytes, 0)

    def test_quantization_skips_already_2bit_frames_without_invalidating_prefix(self):
        torch.set_num_threads(1)
        torch.manual_seed(55)
        sink = torch.zeros(2, 2, 128)
        cache = StreamingKVCache([(sink, sink)] * 2, 1000000, 64, recent_frames=1,
                                 group_size=128, dtype=torch.float32, compression_granularity='head')
        for i in range(4):
            keys = [torch.randn(2, 64, 128) for _ in range(2)]
            cache.append_frame(float(i), [(k, k + 1) for k in keys], score_keys=keys)
        cache.close_segment([torch.ones(2, 4, 128)] * 2)
        # Frames 0 and 1 are already at 2-bit; frame 2 is high-only 16-bit; frame 3 is recent.
        for i in (0, 1):
            cache.frames[i] = replace(cache.frames[i], layers=tuple(
                x.drop_low().shrink(128).shrink(128).shrink(128) for x in cache.frames[i].layers))
        cache.frames[2] = replace(cache.frames[2], layers=tuple(x.drop_low() for x in cache.frames[2].layers))
        prefix = EncodingPrefix()
        prefix.contexts(cache, capture_scores=False, capture_frame_query=False)
        old_0, old_1, old_2 = cache.frames[0], cache.frames[1], cache.frames[2]
        cache.budget = cache.persistent_bytes() - 100
        cache._enforce_budget()
        # Unchanged 2-bit frames must keep exact Frame identity and never dirty EncodingPrefix.
        # Per-head deficit-driven lowering only compresses the minimum needed layer/head(s) of frame 2.
        self.assertIs(cache.frames[0], old_0)
        self.assertIs(cache.frames[1], old_1)
        self.assertIsNot(cache.frames[2], old_2)
        self.assertGreaterEqual(cache.last_event['quantized'], 1)
        self.assertLessEqual(cache.last_event['quantized'], 2)
        self.assertEqual(cache.counts['evicted_head_frames'], 0)
        with patch.object(cache.frames, 'get', wraps=cache.frames.get) as get:
            prefix.prune(cache.frames)
            self.assertEqual(get.call_count, 1)
        cache.audit_accounting()


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class BatchCudaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(733)
        torch.set_num_threads(1)

    def entries(self, dtype, group):
        entries = []
        for compact in (False, True):
            for n in (17, 137, 196):
                k = torch.randn(3, n, 24, device='cuda', dtype=dtype)
                entry = LayerFrame.full(k, torch.randn_like(k), dtype)
                scores = torch.randn((3, n) if compact else (n,), device='cuda')
                entry = entry.classify_scores(scores)
                entries.append(entry)
                entry = entry.drop_low()
                entries.append(entry)
                for _ in range(3):
                    entry = entry.shrink(group)
                    entries.append(entry)
        return entries

    @torch.inference_mode()
    def test_quantized_payloads_and_restoration_are_exact(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for group in (8, 128):
                with self.subTest(dtype=dtype, group=group):
                    entries = self.entries(dtype, group)
                    expected = [e.shrink(group) for e in entries]
                    actual = lower(entries, group)
                    for old, a, b in zip(entries, actual, expected):
                        self.assertEqual(a.bits, b.bits)
                        self.assertIs(a.representative, old.representative)
                        if old.bits == 2:
                            self.assertIs(a, old)
                        for name in ('high_k', 'high_v'):
                            x, y = getattr(a, name), getattr(b, name)
                            for field in ('data', 'scale', 'offset'):
                                torch.testing.assert_close(getattr(x, field), getattr(y, field), rtol=0, atol=0)
                            for field in ('bits', 'group_size', 'axis'):
                                self.assertEqual(getattr(x, field), getattr(y, field))
                    restored = materialize_many(entries)
                    for entry, parts in zip(entries, restored):
                        reference = (tuple(entry.materialize_head(h) for h in range(entry.heads))
                                     if entry.high_offsets is not None else (entry.materialize(),))
                        for a, b in zip(parts, reference):
                            for x, y in zip(a, b):
                                torch.testing.assert_close(x, y, rtol=0, atol=0)

    @torch.inference_mode()
    def test_nonfinite_quantization_rejected_without_modifying_inputs(self):
        good = torch.randn(2, 17, 24, device='cuda')
        bad = good.clone()
        bad[1, 3, 4] = float('nan')
        entries = [LayerFrame.full(x, x, torch.float32) for x in (good, bad)]
        with self.assertRaisesRegex(ValueError, 'finite'):
            lower(entries, 8)
        torch.testing.assert_close(entries[0].high_k, good, rtol=0, atol=0)
        self.assertEqual(entries[0].bits, 16)

    @torch.inference_mode()
    def test_segmented_attention_matches_joined_prefix(self):
        for dtype in (torch.float16, torch.bfloat16):
            heads = []
            for h in range(4):
                parts = tuple((torch.randn(1, n, 64, device='cuda', dtype=dtype),
                               torch.randn(1, n, 64, device='cuda', dtype=dtype)) for n in (0, 3, 31+h*17, 137))
                heads.append(EncodingSegments(parts))
            q = torch.randn(1, 12, 196, 64, device='cuda', dtype=dtype)
            k = torch.randn(1, 4, 196, 64, device='cuda', dtype=dtype)
            v = torch.randn_like(k)
            expected = attend(q, k, v, [h.materialize() for h in heads])
            actual = attend(q, k, v, heads)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
