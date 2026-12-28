import math
import unittest
from dataclasses import replace
import numpy as np
import torch

from model.suprkv.quantization import PackedKV, pack, unpack
from model.suprkv.segments import OnlineSegmenter, summary_scores
from model.suprkv.cache import StreamingKVCache, LayerFrame, footprint
from observation.segments import segment_by_ema, vision_frame_distances, mean_segment_attention


def make_cache(frames=6, layers=2, tokens=16, dim=128, granularity='head'):
    torch.manual_seed(9)
    cache = StreamingKVCache([(torch.randn(2, 2, dim), torch.randn(2, 2, dim)) for _ in range(layers)],
                             100000, tokens, group_size=128, compression_granularity=granularity)
    queries = [torch.ones(3, 4, dim) * (-1 if layer % 2 else 1) for layer in range(layers)]
    for i in range(frames):
        data = []
        for layer in range(layers):
            key = torch.randn(2, tokens, dim) + torch.linspace(-2, 2, tokens)[None, :, None]
            data.append((key, torch.randn_like(key)))
        cache.append_frame(float(i), data, score_keys=[k for k, _ in data])
    cache.close_segment(queries)
    return cache, queries


class QuantizationTests(unittest.TestCase):
    def test_selected_dtype_survives_storage_scoring_and_all_compression_levels(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.randn(2, 16, 128).to(dtype)
            # BF16 values outside FP16's range must survive protected storage.
            if dtype == torch.bfloat16:
                x[:, 0] = 100000
            cache = StreamingKVCache([(x[:, :2], x[:, :2])], 100000, 16, dtype=dtype)
            cache.append_frame(0., [(x, x)], score_keys=[x])
            self.assertEqual(cache.sink[0][0].dtype, dtype)
            self.assertEqual(cache._score_keys[0][0].dtype, dtype)
            layer = cache.frames[0].layers[0]
            torch.testing.assert_close(layer.high_k, x, rtol=0, atol=0)
            for bits in (16, 8, 4, 2):
                self.assertEqual(layer.bits, bits)
                key, value, _ = layer.materialize()
                self.assertEqual(key.dtype, dtype)
                self.assertEqual(value.dtype, dtype)
                self.assertTrue(torch.isfinite(key).all())
                self.assertTrue(torch.isfinite(value).all())
                layer = layer.shrink(128)
            cache.close_segment([torch.ones(2, 4, 128)])
            self.assertEqual(cache.frame_states()['full_precision_dtype'], str(dtype).removeprefix('torch.'))
            cache.audit_accounting()

    def test_channel_groups_use_tokens_and_exclude_padding_from_ranges(self):
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            # Noncontiguous input, distinct channels/heads, and a short last group.
            x = (torch.arange(2*10*19, device=device).reshape(2, 10, 19).float()+100).transpose(1, 2)
            x[:, :, 2] = 42
            p = PackedKV.quantize(x, 8, axis='channel')
            self.assertEqual(p.scale.shape, (2, 10, 3))
            self.assertEqual(p.data.shape, (2, 10, 24))
            for group, start in enumerate(range(0, 19, 8)):
                part = x[:, start:start+8, :]
                lo, hi = part.amin(1), part.amax(1)
                torch.testing.assert_close(p.offset[..., group], -lo)
                torch.testing.assert_close(p.scale[..., group], ((hi-lo).clamp(min=1e-5)/65535).clamp(max=1e5))
            initial_scale = p.scale.clone()
            multiplier = 1
            for bits, factor in ((16, 1), (8, 257), (4, 17), (2, 5)):
                multiplier *= factor
                self.assertEqual(p.axis, 'channel')
                self.assertEqual(p.bits, bits)
                self.assertEqual(p.shape, tuple(x.shape))
                self.assertEqual(p.data.numel()*p.data.element_size(), 2*10*24*bits//8)
                torch.testing.assert_close(p.scale, initial_scale*multiplier)
                decoded = p.dequantize(dtype=torch.float32)
                self.assertEqual(decoded.shape, x.shape)
                self.assertTrue(decoded.is_contiguous())
                torch.testing.assert_close(decoded[:, :, 2], x[:, :, 2], rtol=0, atol=0)
                p = p.shrink()

    def test_channel_layout_matches_transposed_reference_through_all_bit_widths(self):
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            for tokens, channels, group in ((1, 10, 128), (7, 128, 128), (9, 10, 8), (33, 17, 24)):
                x = torch.randn(2, tokens, channels, device=device).half()
                p = PackedKV.quantize(x, group, axis='channel')
                reference = PackedKV.quantize(x.transpose(1, 2), group, axis='token')
                for bits in (16, 8, 4, 2):
                    with self.subTest(device=device, tokens=tokens, channels=channels, bits=bits):
                        self.assertEqual(p.axis, 'channel')
                        torch.testing.assert_close(p.data, reference.data, rtol=0, atol=0)
                        torch.testing.assert_close(p.scale, reference.scale, rtol=0, atol=0)
                        torch.testing.assert_close(p.offset, reference.offset, rtol=0, atol=0)
                        for dtype in (torch.float16, torch.float32):
                            torch.testing.assert_close(p.dequantize(dtype=dtype),
                                reference.dequantize(dtype=dtype).transpose(1, 2), rtol=0, atol=0)
                    p, reference = p.shrink(), reference.shrink()
        with self.assertRaisesRegex(ValueError, 'axis'):
            PackedKV.quantize(torch.ones(1, 8, 8), axis='invalid')

    def test_key_channels_and_value_tokens_have_independent_ranges(self):
        x = torch.arange(2*16*16).reshape(2, 16, 16).float()
        changed = x.clone()
        changed[0, 0, 0] = 10000
        for axis in ('channel', 'token'):
            before = PackedKV.quantize(x, 8, axis=axis)
            after = PackedKV.quantize(changed, 8, axis=axis)
            expected_changed = torch.zeros_like(before.scale, dtype=torch.bool)
            expected_changed[0, 0, 0] = True
            self.assertTrue(torch.equal(before.scale != after.scale, expected_changed))
            if axis == 'channel':
                torch.testing.assert_close(before.dequantize()[:, :, 1:], after.dequantize()[:, :, 1:])
            else:
                torch.testing.assert_close(before.dequantize()[:, 1:, :], after.dequantize()[:, 1:, :])

    def test_real_packing_and_integer_shrinking(self):
        for bits in (16, 8, 4, 2):
            codes = torch.arange(65536).reshape(2, 32768) % 2**bits
            packed = pack(codes, bits)
            self.assertEqual(packed.dtype, torch.int16)
            self.assertEqual(packed.numel()*packed.element_size(), codes.numel()*bits//8)
            torch.testing.assert_close(unpack(packed, bits), codes.int())
        x = torch.randn(2, 7, 130, dtype=torch.float16)
        p = PackedKV.quantize(x)
        self.assertEqual(p.scale.dtype, torch.float32)
        for bits in (16, 8, 4, 2):
            self.assertEqual(p.bits, bits)
            self.assertEqual(p.dequantize().shape, x.shape)
            self.assertTrue(torch.isfinite(p.dequantize()).all())
            p = p.shrink()

    def test_matches_local_pmkvq_codes_parameters_and_dequantization(self):
        import ast
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]/'PM-KVQ'
        if not root.is_dir():
            self.skipTest('Local PM-KVQ source is unavailable')
        sys.path.insert(0, str(root))
        try:
            from pm_kvq.quantization.quantizer.quantizer import UntrainableQuantizer
            from pm_kvq.quantization.quantizer.pack_funcs import pack_funcs, unpack_funcs
        finally:
            sys.path.pop(0)
        # Load the actual pure shrinking function without its obsolete CacheConfig imports.
        source = root/'pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py'
        tree = ast.parse(source.read_text())
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='bit_width_shrinking')
        method.decorator_list = []
        namespace = dict(torch=torch, pack_funcs=pack_funcs, unpack_funcs=unpack_funcs)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            torch.manual_seed(8)
            x = torch.randn(2, 7, 256, device=device)
            x[:, 0] = 3.  # constant groups
            x[:, 1] *= 1e-4  # PM-KVQ's minimum-scale clamp matters
            x[:, 2, 0] = 10000.  # no outlier calibration or exclusion
            p = PackedKV.quantize(x)
            reference = UntrainableQuantizer(n_bits=16, granularity='per_group', symmetric=False,
                                            group_size=128, round_zeros=False, pack=True)
            data, scale, offset = reference.real_quant(x, return_params=True)
            for bits in (16, 8, 4, 2):
                with self.subTest(device=device, bits=bits):
                    torch.testing.assert_close(p.data, data, rtol=0, atol=0)
                    torch.testing.assert_close(p.scale, scale, rtol=0, atol=0)
                    torch.testing.assert_close(p.offset, offset, rtol=0, atol=0)
                    decoder = UntrainableQuantizer(n_bits=bits, granularity='per_group', symmetric=False,
                                                  group_size=128, round_zeros=False, pack=True)
                    torch.testing.assert_close(p.dequantize(dtype=torch.bfloat16),
                                               decoder.dequant(data, scale, offset), rtol=0, atol=0)
                    if bits > 2:
                        data, scale, offset = namespace['bit_width_shrinking'](data, scale, offset, bits)
                        p = p.shrink()

    def test_first_compression_preserves_small_range_through_int2(self):
        x = torch.linspace(0., .1, 128).reshape(1, 1, 128)
        initial = PackedKV.quantize(x)
        self.assertEqual(initial.bits, 16)
        torch.testing.assert_close(initial.scale, torch.full((1, 1, 1), .1/65535))
        compressed = initial.shrink()
        self.assertEqual(compressed.bits, 8)
        torch.testing.assert_close(compressed.scale, initial.scale*257)
        # Small-range groups (hi - lo < 0.65535) must keep full code utilization down to INT2.
        q8 = unpack(compressed.data, 8)
        self.assertEqual((int(q8.min()), int(q8.max())), (0, 255))
        q4_packed = compressed.shrink()
        q4 = unpack(q4_packed.data, 4)
        self.assertEqual((int(q4.min()), int(q4.max())), (0, 15))
        q2_packed = q4_packed.shrink()
        q2 = unpack(q2_packed.data, 2)
        self.assertEqual((int(q2.min()), int(q2.max())), (0, 3))
        self.assertLessEqual(float((q2_packed.dequantize(dtype=torch.float32) - x).abs().max()), .1/6 + 1e-5)
        # Constant / sub-epsilon groups still clamp range at 1e-5 before dividing by 65535.
        tiny = torch.full((1, 1, 128), 3.0)
        tiny_packed = PackedKV.quantize(tiny)
        torch.testing.assert_close(tiny_packed.scale, torch.full((1, 1, 1), 1e-5/65535))
        # Both start at INT16, but K groups tokens and V groups channels.
        record = LayerFrame.full(x, x)
        compressed = PackedKV.quantize(x.half()).shrink()
        compressed_key = PackedKV.quantize(x.half(), axis='channel').shrink()
        record = record.shrink(128)
        self.assertEqual(record.bits, 8)
        torch.testing.assert_close(record.high_k.data, compressed_key.data, rtol=0, atol=0)
        torch.testing.assert_close(record.high_v.data, compressed.data, rtol=0, atol=0)
        torch.testing.assert_close(record.high_k.scale, compressed_key.scale, rtol=0, atol=0)
        torch.testing.assert_close(record.high_v.scale, compressed.scale, rtol=0, atol=0)


    def test_group_boundaries_and_padding_do_not_change_ranges(self):
        torch.manual_seed(2)
        x = torch.rand(2, 7, 10)*4+10
        p = PackedKV.quantize(x, group_size=8)
        expected_chunks = []
        for group, start in enumerate(range(0, x.shape[-1], 8)):
            part = x[..., start:start+8]
            lo, hi = part.amin(-1), part.amax(-1)
            scale = ((hi-lo).clamp(min=1e-5)/65535).clamp(max=1e5)
            torch.testing.assert_close(p.scale[..., group], scale)
            torch.testing.assert_close(p.offset[..., group], -lo)
            codes = ((part-lo[..., None])/scale[..., None]).round().clamp(0, 65535)
            expected_chunks.append(codes*scale[..., None]+lo[..., None])
        torch.testing.assert_close(p.dequantize(dtype=torch.float32), torch.cat(expected_chunks, -1))
        for bits in (16, 8, 4, 2):
            self.assertEqual(p.data.shape[-1], 16*bits//16)
            self.assertEqual(p.dequantize().shape, x.shape)
            p = p.shrink()
        with self.assertRaises(ValueError):
            PackedKV.quantize(x, group_size=4)

    def test_constant_groups_and_storage_accounting(self):
        p = PackedKV.quantize(torch.full((1, 3, 128), 2., dtype=torch.float16))
        for bits in (16, 8, 4, 2):
            torch.testing.assert_close(p.dequantize(), torch.full((1, 3, 128), 2., dtype=torch.float16))
            p = p.shrink()
        tensor = torch.zeros(100)
        self.assertGreaterEqual(footprint(tensor[:1]), 400)
        self.assertLess(footprint([tensor, tensor[:1]]), footprint([tensor.clone(), tensor.clone()]))


class SegmentTests(unittest.TestCase):
    def test_incremental_matches_observation_and_preserves_ema(self):
        torch.manual_seed(5)
        features = torch.randn(12, 9, 4)
        distance, _ = vision_frame_distances(features)
        expected = segment_by_ema(distance, [dict(index=i, timestamp=i) for i in range(12)])
        segmenter = OnlineSegmenter(max_frames=100)
        starts = [0]
        for i, frame in enumerate(features):
            if segmenter.push(frame):
                starts.append(i)
        self.assertEqual(starts, [x['start_frame'] for x in expected['segments']])
        ema = segmenter.ema
        segmenter.close()
        self.assertEqual(segmenter.ema, ema)
        self.assertEqual(segmenter.count, 0)
        constant = OnlineSegmenter(max_frames=3)
        ends = []
        for i in range(8):
            self.assertFalse(constant.push(torch.ones(4, 2)))
            if constant.count >= constant.max_frames:
                ends.append(i)
                constant.close()
        self.assertEqual(ends, [2, 5])

    def test_scores_match_observation_per_layer(self):
        rng = np.random.default_rng(20)
        query, key = rng.normal(size=(5, 24)), rng.normal(size=(7, 8))
        expected, _ = mean_segment_attention(query, key, 6, 2)
        actual = summary_scores(torch.tensor(query).reshape(5, 6, 4),
                                torch.tensor(key).reshape(7, 2, 4).transpose(0, 1))
        self.assertEqual(actual.dtype, torch.float32)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-6)
        zero = summary_scores(torch.zeros(2, 4, 8), torch.ones(2, 5, 8))
        self.assertTrue((zero >= zero.mean()).all())
        with self.assertRaises(ValueError):
            summary_scores(torch.zeros(0, 4, 8), torch.ones(2, 5, 8))


class CacheTests(unittest.TestCase):
    def test_frame_states_report_each_layer_bit_width_and_eviction_without_mutation(self):
        import json
        cache, _ = make_cache(frames=4)
        original = cache.frame_states()
        self.assertEqual(original['bit_order'], [16, 8, 4, 2])
        self.assertEqual(original['layer_count'], 2)
        self.assertEqual(original['tokens_per_frame'], 16)
        self.assertTrue(all(row == [16, 0, 0, 0] for frame in original['frames'] for row in frame['counts']))
        first = cache.frames[0]
        cache.frames[0] = replace(first, layers=(first.layers[0].shrink(128), first.layers[1].shrink(128).shrink(128)))
        second = cache.frames[1]
        cache.frames[1] = replace(second, layers=(second.layers[0].shrink(128).shrink(128).shrink(128), second.layers[1].drop_low()))
        states = cache.frame_states()
        self.assertEqual(states['frames'][0]['counts'][0], [first.layers[0].low_indices.numel()/2, first.layers[0].high_indices.numel()/2, 0, 0])
        self.assertEqual(states['frames'][0]['counts'][1], [first.layers[1].low_indices.numel()/2, 0, first.layers[1].high_indices.numel()/2, 0])
        self.assertEqual(states['frames'][1]['counts'][0][-1], second.layers[0].high_indices.numel()/2)
        self.assertEqual(sum(states['frames'][1]['counts'][1]), second.layers[1].high_indices.numel()/2)
        self.assertEqual([f['frame_id'] for f in states['frames'] if f['protected']], [2, 3])
        known_segments = {f.frame_id:f.segment_id for f in cache.frames.values()}
        del cache.frames[0]
        self.assertEqual(cache.frame_states(known_segments)['frames'][0]['segment_id'], first.segment_id)
        evicted = cache.frame_states()['frames'][0]
        self.assertEqual(evicted, dict(frame_id=0, segment_id=None, status='evicted', protected=False, counts=None, head_counts=None))
        # Earlier reports remain independent scalar data after later policy changes.
        self.assertEqual(original['frames'][0]['counts'], [[16, 0, 0, 0]]*2)
        json.dumps(states, allow_nan=False)
        cache.append_frame(4., [(torch.ones(2, 16, 128), torch.ones(2, 16, 128))]*2)
        current = cache.frame_states()
        self.assertEqual(current['frames'][-1]['status'], 'open')
        self.assertEqual(current['frames'][-1]['counts'], [[16, 0, 0, 0]]*2)
        self.assertEqual(len(current['frames']), 5)  # No future frame entries.

    def test_quantize_high_once_per_event_and_preserve_protected(self):
        cache, queries = make_cache()
        original = dict(cache.frames)
        # Set budgets at each uniform precision tier so all non-recent frames step down cleanly,
        # while also checking that a small 1 KB deficit lowers only the minimum needed frames.
        pruned = dict(original)
        for i in range(4):
            pruned[i] = replace(pruned[i], layers=tuple(x.drop_low() for x in pruned[i].layers))
        cache.frames = dict(pruned)
        small_deficit_budget = cache.persistent_bytes() - 1000
        tier_budgets = {}
        for expected in (8, 4, 2):
            for i in range(4):
                cache.frames[i] = replace(
                    cache.frames[i],
                    layers=tuple(x.shrink(128) for x in cache.frames[i].layers),
                )
            tier_budgets[expected] = cache.persistent_bytes() + 1
        cache.frames = dict(original)
        cache.budget = small_deficit_budget
        cache._enforce_budget()
        self.assertLessEqual(cache.persistent_bytes(), cache.budget)
        # Incremental per-head deficit-driven lowering compresses only a subset of heads instead of all 16.
        all_bits = [b for i in range(4) for l in cache.frames[i].layers for b in l.head_bit_widths()]
        self.assertIn(8, all_bits)
        self.assertIn(16, all_bits)
        for expected in (8, 4, 2):
            cache.budget = tier_budgets[expected]
            cache._enforce_budget()
            self.assertLessEqual(cache.persistent_bytes(), cache.budget)
            self.assertEqual(len(cache.frames), 6)
            for frame in cache.frames.values():
                for layer, before in zip(frame.layers, original[frame.frame_id].layers):
                    if frame.frame_id in cache.recent_ids:
                        self.assertIs(layer, before)
                        self.assertEqual(layer.bits, 16)
                    else:
                        self.assertEqual(layer.high_k.axis, 'channel')
                        self.assertEqual(layer.high_v.axis, 'token')
                        self.assertEqual(layer.low_indices.numel(), 0)
                        self.assertIsNone(layer.low_k)
                        self.assertIsNone(layer.low_v)
                        expected_rep = torch.stack([
                            before.high_k[a:b].float().mean(0)
                            for a, b in zip(before.high_offsets, before.high_offsets[1:])
                        ]).to(before.dtype)
                        torch.testing.assert_close(layer.representative, expected_rep, rtol=0, atol=0)
                        for head, hb in enumerate(layer.head_bit_widths()):
                            key, value, indices = layer.materialize_head(head)
                            if hb == 0:
                                self.assertEqual(key.shape[1], 0)
                                continue
                            part_k, part_v = layer.high_k.head(head), layer.high_v.head(head)
                            torch.testing.assert_close(key, part_k.dequantize() if hb < 16 else part_k)
                            torch.testing.assert_close(value, part_v.dequantize() if hb < 16 else part_v)
                            start, end = before.high_offsets[head:head+2]
                            torch.testing.assert_close(indices, before.high_indices[start:end])
            self.assertEqual(cache.counts['dropped_low_frames'], 4)
        self.assertTrue(all(b <= 4 for i in range(4) for l in cache.frames[i].layers for b in l.head_bit_widths()))
        self.assertTrue(any(b == 2 for i in range(4) for l in cache.frames[i].layers for b in l.head_bit_widths()))
        cache.audit_accounting()
        cache.budget = 10**9
        data = [(torch.randn(2, 16, 128), torch.randn(2, 16, 128)) for _ in range(2)]
        cache.append_frame(6., data, score_keys=[k for k, _ in data])
        cache.close_segment(queries)
        self.assertEqual(cache.frames[6].layers[0].bits, 16)

    def test_drop_all_eligible_low_regions_before_quantization(self):
        from unittest.mock import patch
        cache, _ = make_cache()
        original = dict(cache.frames)
        cache.budget = cache.persistent_bytes()-1000
        with patch.object(PackedKV, 'quantize', side_effect=AssertionError('Low deletion suffices')):
            cache._enforce_budget()
        self.assertEqual(cache.counts['dropped_low_frames'], 4)
        self.assertEqual(cache.last_event['quantized'], 0)
        self.assertEqual(len(cache.frames), 6)
        for i, frame in cache.frames.items():
            for layer, before in zip(frame.layers, original[i].layers):
                if i in cache.recent_ids:
                    self.assertIs(layer, before)
                else:
                    self.assertEqual(layer.low_indices.numel(), 0)
                    self.assertIsNone(layer.low_k)
                    self.assertIsNone(layer.low_v)
                    self.assertEqual(layer.bits, 16)
                    torch.testing.assert_close(layer.high_k, before.high_k, rtol=0, atol=0)
                    torch.testing.assert_close(layer.high_v, before.high_v, rtol=0, atol=0)
        self.assertLessEqual(cache.persistent_bytes(), cache.budget)

    def test_budget_noop_open_frames_and_recent_transition(self):
        cache, queries = make_cache()
        original = dict(cache.frames)
        cache.budget = cache.persistent_bytes()+1
        cache._enforce_budget()
        self.assertTrue(all(cache.frames[i] is frame for i, frame in original.items()))
        for i in range(6, 9):
            data = [(torch.randn(2, 16, 128), torch.randn(2, 16, 128))]*2
            cache.append_frame(i, data, score_keys=[k for k, _ in data])
        opened = {i: cache.frames[i] for i in range(6, 9)}
        cache.budget = cache.persistent_bytes()-1000
        cache._enforce_budget()
        self.assertTrue(all(cache.frames[i] is frame for i, frame in opened.items()))
        self.assertTrue(all(not layer.low_indices.numel() for i in range(6) for layer in cache.frames[i].layers))
        cache.budget = 10**9
        cache.close_segment(queries)
        self.assertTrue(cache.frames[6].layers[0].low_indices.numel())
        cache.budget = cache.persistent_bytes()-1000
        cache._enforce_budget()
        self.assertFalse(cache.frames[6].layers[0].low_indices.numel())
        self.assertEqual(cache.frames[7].layers[0].bits, 16)
        self.assertEqual(cache.frames[8].layers[0].bits, 16)

    def test_all_high_fallback_can_be_compressed_without_pruning(self):
        cache, _ = make_cache(frames=0)
        for i in range(6):
            key = torch.randn(2, 16, 128)
            cache.append_frame(i, [(key, key)]*2)
        cache.close_segment(None)
        original = dict(cache.frames)
        for i in range(4):
            cache.frames[i] = replace(cache.frames[i], layers=tuple(x.shrink(128) for x in cache.frames[i].layers))
        all_8bit_budget = cache.persistent_bytes() + 1
        cache.frames = dict(original)
        # A 1 KB deficit lowers only the single head needed (1 layer); full 8-bit budget lowers all 4 non-recent frames to 8-bit.
        cache.budget = cache.persistent_bytes() - 1000
        cache._enforce_budget()
        self.assertEqual(cache.counts['dropped_low_frames'], 0)
        self.assertEqual(cache.last_event['quantized'], 1)
        self.assertLess(cache.persistent_bytes(), cache.budget)
        cache.budget = all_8bit_budget
        cache._enforce_budget()
        self.assertEqual(len(cache.frames), 6)
        for i, frame in cache.frames.items():
            self.assertEqual(frame.score_error, 'summary_empty')
            for layer in frame.layers:
                self.assertEqual(layer.high_offsets, (0, 16, 32))
                self.assertEqual(layer.head_token_counts(), (16, 16))
                if i in cache.recent_ids:
                    self.assertEqual(layer.head_bit_widths(), (16, 16))
                else:
                    self.assertTrue(all(0 < b < 16 for b in layer.head_bit_widths()))
            if i in cache.recent_ids:
                self.assertIs(frame, original[i])
        self.assertLessEqual(cache.persistent_bytes(), cache.budget)

    def test_quantized_high_materialization_preserves_original_token_order(self):
        key = torch.tensor([3., -2., 1., -4.]).view(1, 4, 1).expand(2, 4, 128)
        value = key + 10
        layer = LayerFrame.full(key, value).classify(torch.ones(3, 4, 128), key, headwise=True)
        self.assertEqual(layer.high_indices.tolist(), [0, 2, 0, 2])
        compressed = layer.shrink(128)
        k, v, indices = compressed.materialize()
        self.assertEqual(indices.tolist(), [0, 1, 2, 3])
        expected_key = key.half().clone()
        expected_key[:, [0, 2]] = compressed.high_k.dequantize().view(2, 2, 128)
        torch.testing.assert_close(k, expected_key, rtol=0, atol=0)
        torch.testing.assert_close(v, value.half(), rtol=0, atol=0)
        pruned = compressed.drop_low()
        self.assertEqual(pruned.bits, 8)
        k, v, indices = pruned.materialize()
        self.assertEqual(indices.tolist(), [0, 2])
        torch.testing.assert_close(k, expected_key[:, [0, 2]], rtol=0, atol=0)
        torch.testing.assert_close(v, value[:, [0, 2]].half(), rtol=0, atol=0)
        self.assertIs(pruned.drop_low(), pruned)

    def test_drop_low_updates_representative_from_unquantized_high_tokens(self):
        # Uncompressed / pre-pruning frames keep full-frame mean; dropping low-score
        # tokens updates representative from unquantized surviving high_k (per head in
        # head mode), and subsequent quantization preserves that unquantized mean.
        key = torch.tensor([
            [[10., 0., 0., 0.], [20., 0., 0., 0.], [-100., 0., 0., 0.], [-200., 0., 0., 0.]],
            [[-50., 0., 0., 0.], [30., 0., 0., 0.], [50., 0., 0., 0.], [70., 0., 0., 0.]],
        ], dtype=torch.float32)
        value = torch.zeros_like(key)
        full_mean = key.mean(1)

        # Layer granularity: shared mask keeps tokens [0, 1].
        layer_entry = LayerFrame.full(key, value, torch.float32)
        torch.testing.assert_close(layer_entry.representative, full_mean)
        classified = layer_entry.classify_scores(torch.tensor([5., 5., -5., -5.]))
        torch.testing.assert_close(classified.representative, full_mean)
        pruned = classified.drop_low()
        expected_layer = key[:, :2].mean(1)
        torch.testing.assert_close(pruned.representative, expected_layer)
        quantized = pruned.shrink(8).shrink(8)
        torch.testing.assert_close(quantized.representative, expected_layer, rtol=0, atol=0)

        # Head granularity: head 0 keeps [0, 1], head 1 keeps [1, 2, 3].
        head_entry = LayerFrame.full(key, value, torch.float32)
        classified_h = head_entry.classify_scores(torch.tensor([[5., 5., -5., -5.], [-5., 5., 5., 5.]]))
        torch.testing.assert_close(classified_h.representative, full_mean)
        pruned_h = classified_h.drop_low()
        expected_head = torch.stack([key[0, :2].mean(0), key[1, 1:].mean(0)])
        torch.testing.assert_close(pruned_h.representative, expected_head)
        quantized_h = pruned_h.shrink(8).shrink(8)
        torch.testing.assert_close(quantized_h.representative, expected_head, rtol=0, atol=0)

    def test_lfu_then_insertion_order_and_snapshot_is_immutable(self):
        cache, _ = make_cache(granularity='layer')
        snap = cache.acquire_snapshot(1, cutoff=5.)
        original = snap.frames[0].layers[0].materialize()[0].clone()
        cache.record_activation(1, [0, 0, 2])
        cache.record_activation(1, [0, 1])
        self.assertEqual(cache.frames[0].hits, 1)
        self.assertEqual(cache.frames[1].hits, 0)
        active = dict(cache.frames)
        for i in range(4):
            frame = cache.frames[i]
            cache.frames[i] = replace(frame, layers=tuple(
                x.drop_low().shrink(128).shrink(128).shrink(128) for x in frame.layers))
        all_2bit = cache.persistent_bytes()
        cache.frames = active
        cache.budget = all_2bit - 1000
        cache._enforce_budget()
        self.assertNotIn(1, cache.frames)  # oldest zero-hit frame, not frame 0
        self.assertIn(0, cache.frames)
        torch.testing.assert_close(snap.frames[0].layers[0].materialize()[0], original, rtol=0, atol=0)
        self.assertGreater(cache.memory_stats()['cache_working_bytes'], 0)
        cache.release_snapshot(1)
        self.assertFalse(cache.snapshots)

    def test_layer_masks_ragged_retrieval_recent_and_open_frames(self):
        cache, _ = make_cache()
        frame = cache.frames[0]
        cache.frames[0] = replace(frame, layers=tuple(x.drop_low() for x in frame.layers))
        cache.append_frame(6., [(torch.randn(2, 16, 128), torch.randn(2, 16, 128)) for _ in range(2)])
        with self.assertRaises(ValueError):
            cache.acquire_snapshot(1, cutoff=5.)
        snap = cache.acquire_snapshot(1, cutoff=6.)
        for layer in range(2):
            retrieved, ids = snap.retrieve_layer(layer, torch.ones(1, 4, 3, 128), topk=7, headwise=True)
            self.assertEqual(len(set(ids)), 7)
            self.assertIn(6, ids)
            for head, part in enumerate(retrieved.heads):
                self.assertEqual(part.key.shape, part.value.shape)
                self.assertEqual(part.key.shape[-2], 2+sum(
                    f.layers[layer].materialize_head(head)[2].numel() for f in snap.frames))
        self.assertFalse(torch.equal(frame.layers[0].high_indices, frame.layers[1].high_indices))
        _, _, ids, _ = snap.retrieve_layer(0, torch.ones(1, 4, 3, 128), topk=2)
        self.assertEqual(ids, (5, 6))

    def test_eviction_uses_retrieve_frequency_then_fifo_with_equal_timestamps(self):
        for hits, expected_order in [((3, 1, 1, 2, 0, 0), (1, 2)),
                                     ((0, 0, 0, 0, 0, 0), (0, 1))]:
            with self.subTest(hits=hits):
                cache, _ = make_cache(granularity='layer')
                for question_id in range(max(hits)):
                    cache.acquire_snapshot(question_id)
                    selected = [i for i, count in enumerate(hits) if count > question_id]
                    cache.record_activation(question_id, selected + selected)
                    cache.release_snapshot(question_id)
                self.assertEqual(tuple(f.hits for f in cache.frames.values()), hits)
                # Equal timestamps are allowed; insertion IDs must break hit ties.
                for i, frame in list(cache.frames.items()):
                    layers = frame.layers if i in cache.recent_ids else tuple(x.drop_low().shrink(128).shrink(128).shrink(128) for x in frame.layers)
                    cache.frames[i] = replace(frame, timestamp=5., layers=layers)
                # Mapping iteration order must not determine the eviction order.
                cache.frames = dict(reversed(list(cache.frames.items())))
                for victim in expected_order:
                    before = set(cache.frames)
                    cache.budget = cache.persistent_bytes()-500
                    cache._enforce_budget()
                    self.assertEqual(before-set(cache.frames), {victim})
                    self.assertTrue({4, 5}.issubset(cache.frames))
                    self.assertLessEqual(cache.persistent_bytes(), cache.budget)

    def test_tied_hits_evict_oldest_and_exact_commit_bytes(self):
        cache, _ = make_cache(granularity='layer')
        saved = dict(cache.frames)
        for i in range(4):
            frame = cache.frames[i]
            cache.frames[i] = replace(frame, layers=tuple(
                x.drop_low().shrink(128).shrink(128).shrink(128) for x in frame.layers))
        cache.budget = cache.persistent_bytes() - 500
        cache.frames = saved
        cache._enforce_budget()
        self.assertNotIn(0, cache.frames)
        self.assertIn(1, cache.frames)
        self.assertLessEqual(cache.persistent_bytes(), cache.budget)
        cache.budget = 10**9
        cache.append_frame(6., [(torch.randn(2, 16, 128), torch.randn(2, 16, 128)) for _ in range(2)])
        result = cache.close_segment(None)
        self.assertEqual(result['last_event']['after_bytes'], result['persistent_bytes'])
        self.assertEqual(result['last_event']['score_error'], 'summary_empty')

    def test_empty_summary_and_sink_only_and_budget_rejection(self):
        cache, _ = make_cache(frames=0)
        snap = cache.acquire_snapshot(0)
        k, v, ids, _ = snap.retrieve_layer(0, torch.ones(1, 4, 3, 128), topk=2)
        self.assertEqual(k.shape[-2], 2)
        self.assertEqual(ids, ())
        cache.release_snapshot(0)
        cache.append_frame(0., [(torch.ones(2, 16, 128), torch.zeros(2, 16, 128)) for _ in range(2)])
        cache.close_segment(None)
        self.assertEqual(cache.frames[0].score_error, 'summary_empty')
        self.assertEqual(cache.frames[0].layers[0].high_offsets, (0, 16, 32))
        self.assertEqual(cache.frames[0].layers[0].head_token_counts(), (16, 16))
        with self.assertRaises(ValueError):
            StreamingKVCache(cache.sink, 1, 16)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for no-offload coverage')
class ResidentCudaTests(unittest.TestCase):
    def test_cache_quantization_snapshot_and_retrieval_stay_on_cuda(self):
        from unittest.mock import patch
        from dataclasses import fields, is_dataclass
        device = torch.device('cuda:0')
        sink = [(torch.randn(2, 2, 128, device=device), torch.randn(2, 2, 128, device=device))]*2
        original_to = torch.Tensor.to
        def no_offload(tensor, *args, **kwargs):
            target = kwargs.get('device', args[0] if args else None)
            if isinstance(target, torch.Tensor):
                target = target.device
            if isinstance(target, (str, torch.device)) and tensor.is_cuda and torch.device(target).type == 'cpu':
                raise AssertionError('CUDA tensor offloaded to CPU')
            return original_to(tensor, *args, **kwargs)
        with patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('Tensor.cpu is forbidden')), \
                patch.object(torch.Tensor, 'to', no_offload):
            cache = StreamingKVCache(sink, 100000, 16, compression_granularity="head")
            for i in range(6):
                key = torch.randn(2, 16, 128, device=device)
                cache.append_frame(i, [(key, key), (key, key)], score_keys=[key, key])
            cache.close_segment([torch.ones(3, 4, 128, device=device)]*2)
            snap = cache.acquire_snapshot(1)
            original = snap.frames[0].layers[0].materialize()[0].clone()
            cache.budget = cache.persistent_bytes()-1000
            cache._enforce_budget()
            self.assertEqual(cache.frames[0].layers[0].bits, 16)
            for bits in (8, 4, 2):
                while cache.frames[0].layers[0].bits > bits:
                    cache.budget = cache.persistent_bytes() - 1000
                    cache._enforce_budget()
                self.assertEqual(cache.frames[0].layers[0].bits, bits)
            def assert_device(value):
                if isinstance(value, torch.Tensor):
                    self.assertEqual(value.device, device)
                elif is_dataclass(value):
                    for field in fields(value):
                        assert_device(getattr(value, field.name))
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        assert_device(item)
            for frame in cache.frames.values():
                assert_device(frame)
            assert_device(cache.sink)
            torch.testing.assert_close(snap.frames[0].layers[0].materialize()[0], original)
            new_snapshot = type(snap)(cache.version, 2, cache.sink, tuple(cache.frames.values()), cache.recent_ids)
            retrieved, _ = new_snapshot.retrieve_layer(0, torch.ones(1, 4, 2, 128, device=device), headwise=True)
            assert_device(retrieved)
            cache.release_snapshot(1)
            self.assertEqual(cache.memory_stats()['cache_device'], 'cuda:0')
            self.assertFalse(cache.memory_stats()['offload_enabled'])
            self.assertEqual(cache.frame_states()['frames'][0]['counts'][0][3], cache.frames[0].layers[0].high_indices.numel()/2)
            with self.assertRaisesRegex(ValueError, 'offload'):
                cache.frames[0].layers[0].materialize('cpu')


class DynamicPyramidTests(unittest.TestCase):
    def test_steady_state_stream_maintains_multi_tier_precision_pyramid(self):
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(1024)
                sink = [(torch.zeros(2, 2, 64, device=device), torch.zeros(2, 2, 64, device=device)) for _ in range(2)]
                # Budget accommodates 2 recent (16-bit) + ~8-10 compressed historical frames, forcing steady-state eviction.
                cache = StreamingKVCache(
                    sink, 160, 32, recent_frames=2, group_size=64, dtype=torch.float16,
                    compression_granularity='head', scoring_scope='frame',
                )
                base_pattern = torch.randn(2, 32, 64, device=device, dtype=torch.float16)
                alt_pattern = torch.randn(2, 32, 64, device=device, dtype=torch.float16)
                q = [torch.ones(4, 64, device=device, dtype=torch.float32)] * 2
                for t in range(28):
                    # Three temporal regimes: static duplicates (evicted), moderate drift (2-bit), sharp scene cuts (8/4-bit).
                    if t in (18, 23, 25):
                        k = torch.randn(2, 32, 64, device=device, dtype=torch.float16) * 2.5
                    elif t % 3 == 1:
                        k = 0.75 * base_pattern + 0.65 * alt_pattern + 0.1 * torch.randn(2, 32, 64, device=device, dtype=torch.float16)
                    else:
                        k = base_pattern + 0.01 * torch.randn(2, 32, 64, device=device, dtype=torch.float16)
                    cache.append_frame(float(t), [(k, k), (k, k)], score_keys=[k, k], frame_queries=q)
                    cache.close_segment(None, scoring_strategy='frame_mean_query')
                    stats = cache.audit_accounting()
                    self.assertLess(stats['persistent_bytes'], cache.budget)
                # Steady-state must have triggered evictions AND kept multiple non-recent precision tiers alive (>2-bit).
                self.assertGreater(cache.counts['evicted_frames'] + cache.counts['evicted_head_frames'], 0)
                non_recent_bits = {
                    layer.bits
                    for fid, frame in cache.frames.items()
                    if fid not in cache.recent_ids
                    for layer in frame.layers
                    if layer.high_indices.numel()
                }
                self.assertIn(2, non_recent_bits)
                self.assertTrue(bool(non_recent_bits & {8, 4}),
                                f'Expected 8/4-bit tiers to survive in steady state, got {non_recent_bits}')

    def test_outlier_scale_sensitivity_evicts_cold_2bit_before_crushing_outlier_4bit(self):
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(77)
                sink = [(torch.zeros(2, 2, 64, device=device), torch.zeros(2, 2, 64, device=device))]
                cache = StreamingKVCache(sink, 100000, 32, recent_frames=1, group_size=64,
                                         dtype=torch.float32, compression_granularity='head')
                # Frame 0 & 1: smooth low-novelty background frames already at 2-bit.
                base = torch.ones(2, 32, 64, device=device) + 0.05 * torch.randn(2, 32, 64, device=device)
                for f in (0, 1):
                    kv = base + 0.005 * torch.randn(2, 32, 64, device=device)
                    cache.append_frame(float(f), [(kv, kv)], score_keys=[kv])
                # Frame 2: sharp novel frame with extreme channel/token outliers (high quantization scale distortion).
                outlier = -base.clone()
                outlier[:, 0, 0] = 500.0
                outlier[:, 1, -1] = -500.0
                cache.append_frame(2.0, [(outlier, outlier)], score_keys=[outlier])
                # Frame 3: protected recent frame.
                cache.append_frame(3.0, [(base, base)], score_keys=[base])
                cache.close_segment([torch.ones(2, 4, 64, device=device)])
                for f in (0, 1):
                    entry = cache.frames[f].layers[0].drop_low().shrink(64).shrink(64).shrink(64)
                    cache.frames[f] = replace(cache.frames[f], layers=(entry,))
                entry2 = cache.frames[2].layers[0].drop_low().shrink(64).shrink(64)  # 4-bit
                cache.frames[2] = replace(cache.frames[2], layers=(entry2,))
                # Require freeing ~400 bytes: evicting cold 2-bit head/frame 0 is cheaper per byte than 4->2 on outlier frame 2.
                cache.budget = cache.persistent_bytes() - 400
                cache._enforce_budget()
                cache.audit_accounting()
                self.assertEqual(cache.frames[2].layers[0].bits, 4)
                self.assertGreater(cache.counts['evicted_head_frames'] + cache.counts['evicted_frames'], 0)

    def test_qa_probability_and_hits_protect_retrieved_frames_without_dirtying_prefix(self):
        from model.rekv.attention.rope import RotaryEmbeddingESM
        from model.suprkv.encoding import EncodingPrefix
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(314)
                rope = RotaryEmbeddingESM(16).to(device)
                sink = [(torch.zeros(2, 2, 32, device=device), torch.zeros(2, 2, 32, device=device))]
                cache = StreamingKVCache(sink, 100000, 32, recent_frames=1, group_size=32,
                                         dtype=torch.float32, compression_granularity='head', position_bias=rope)
                for f in range(5):
                    kv = torch.randn(2, 32, 32, device=device)
                    if f == 1:
                        # Keep matching dynamic range/variance while aligning unrotated dims 16..31 with the query.
                        kv[:, :, 16:] = kv[:, :, 16:].abs() + 1.5
                    else:
                        kv[:, :, 16:] = -kv[:, :, 16:].abs() - 1.5
                    cache.append_frame(float(f), [(kv, kv)], score_keys=[kv], rope_start=2 + 32 * f)
                cache.close_segment([torch.ones(2, 4, 32, device=device)])
                for f in range(4):
                    cache.frames[f] = replace(cache.frames[f], layers=(cache.frames[f].layers[0].drop_low().shrink(32),))
                prefix = EncodingPrefix()
                prefix.contexts(cache, capture_scores=False, capture_frame_query=False)
                # Non-selective retrieval (budget fits all 4 historical frames) must NOT inflate
                # scheduling hit_score/table.hits, while competitive qa_prob and integer Frame.hits record.
                snap0 = cache.acquire_snapshot(0)
                q = torch.zeros(1, 4, 2, 32, device=device)
                q[:, :, :, 16:] = 1.0
                head_acts0 = {}
                _, ids0 = snap0.retrieve_layer(0, q, topk=5, position_bias=rope, budget_tokens=1000,
                                               head_activations=head_acts0)
                self.assertEqual(set(ids0), {0, 1, 2, 3, 4})
                cache.record_activation(0, ids0, head_activations=head_acts0)
                cache.release_snapshot(0)
                self.assertEqual(cache.frames[1].hits, 1)
                self.assertEqual(cache._rate_stats[1].hit_score, 0.0)
                row1 = cache._head_table.fid_to_row[1]
                self.assertEqual(float(cache._head_table.hits[row1, 0].sum()), 0.0)
                qa_prob_after_q0 = cache._rate_stats[1].qa_prob
                self.assertGreater(qa_prob_after_q0, 0.5)
                # Selective retrieval (budget_tokens=56 selects 1 of 4 historical frames) decays prior
                # qa_prob by qa_decay and increments scheduling hit_score/table.hits on the selected frame.
                snap = cache.acquire_snapshot(1)
                head_acts = {}
                _, ids = snap.retrieve_layer(0, q, topk=2, position_bias=rope, budget_tokens=56,
                                             head_activations=head_acts)
                self.assertIn(1, ids)
                cache.record_activation(1, ids, head_activations=head_acts)
                cache.release_snapshot(1)
                self.assertAlmostEqual(cache._rate_stats[1].hit_score, 1.0, places=5)
                self.assertAlmostEqual(float(cache._head_table.hits[row1, 0, 0]), 1.0, places=5)
                self.assertAlmostEqual(float(cache._head_table.hits[row1, 0, 1]), 1.0, places=5)
                self.assertAlmostEqual(cache._rate_stats[1].qa_prob, qa_prob_after_q0 * (1.0 + cache.qa_decay), places=4)
                # Squeeze budget by 2.2 cold-frame steps -> QA-hot Frame 1 keeps all heads at 8-bit while cold heads drop to 4-bit.
                cold_saved = sorted(cache._frame_lowering_bytes(cache.frames[f], 8)[0] for f in (0, 2, 3))
                cache.budget = cache.persistent_bytes() - (cold_saved[0] + cold_saved[1] + cold_saved[2] // 2)
                cache._enforce_budget()
                cache.audit_accounting()
                self.assertEqual(cache.frames[1].layers[0].head_bit_widths(), (8, 8))
                cold_head_bits = [b for f in (0, 2, 3) for b in cache.frames[f].layers[0].head_bit_widths()]
                self.assertGreaterEqual(cold_head_bits.count(4), 5)

    def test_per_head_independent_mixed_precision_within_same_layer(self):
        """Within a single (frame, layer), distinct heads hold independent precisions (16/8/4/2/0)."""
        from model.rekv.attention.rope import RotaryEmbeddingESM
        from model.suprkv.encoding import EncodingPrefix
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(404)
                rope = RotaryEmbeddingESM(64).to(device)
                sink = [(torch.zeros(2, 2, 128, device=device, dtype=torch.float16),
                         torch.zeros(2, 2, 128, device=device, dtype=torch.float16))]
                cache = StreamingKVCache(sink, 100000, 64, recent_frames=1, group_size=64,
                                         dtype=torch.float16, compression_granularity='head', position_bias=rope)
                base_h0 = torch.ones(64, 128, device=device, dtype=torch.float16) + 0.02 * torch.randn(64, 128, device=device, dtype=torch.float16)
                base_h1 = torch.ones(64, 128, device=device, dtype=torch.float16) + 0.02 * torch.randn(64, 128, device=device, dtype=torch.float16)
                for f in range(5):
                    k = torch.stack([
                        base_h0 + 0.005 * torch.randn_like(base_h0),
                        base_h1 + 0.005 * torch.randn_like(base_h1),
                    ])
                    if f == 2:
                        # Only head 0 has a sharp scene-cut + outlier; head 1 remains a static duplicate.
                        k[0] = -base_h0 + 0.2 * torch.randn_like(base_h0)
                        k[0, 0, 0] = 200.0
                    cache.append_frame(float(f), [(k, k)], score_keys=[k], rope_start=2 + 64 * f)
                cache.close_segment([torch.ones(2, 4, 128, device=device, dtype=torch.float16)])
                for f in range(4):
                    cache.frames[f] = replace(cache.frames[f], layers=(cache.frames[f].layers[0].drop_low().shrink(64),))
                # Squeeze by ~5.5 single-head 8->4 steps: 7 cold heads compete while outlier+novel head 0 of Frame 2 stays 8-bit.
                one_head_saved = cache._frame_lowering_bytes(cache.frames[0], 8)[0] // 2
                cache.budget = cache.persistent_bytes() - int(one_head_saved * 5.5)
                cache._enforce_budget()
                cache.audit_accounting()
                hb2 = cache.frames[2].layers[0].head_bit_widths()
                self.assertEqual(hb2, (8, 4), f'Expected mixed (8, 4) precision in Frame 2, got {hb2}')
                # Verify EncodingPrefix, materialize_head, frame_states, and retrieval all work on mixed-bit layer.
                prefix = EncodingPrefix()
                prefix.contexts(cache, capture_scores=False, capture_frame_query=False)
                states = cache.frame_states()['frames'][2]
                self.assertEqual(len(states['head_counts'][0]), 2)
                snap = cache.acquire_snapshot(1)
                q = torch.ones(1, 2, 2, 128, device=device, dtype=torch.float16)
                res, ids = snap.retrieve_layer(0, q, topk=5, position_bias=rope, headwise=True)
                self.assertIn(2, ids)
                self.assertIsNotNone(res)
                cache.release_snapshot(1)

    def test_head_table_incremental_novelty_uses_unpruned_reps_and_ema_alpha(self):
        sink = [(torch.zeros(2, 2, 16), torch.zeros(2, 2, 16))]
        for bad_alpha in (0, -0.1, 1.5, True):
            with self.assertRaisesRegex(ValueError, 'ema_alpha'):
                StreamingKVCache(sink, 100000, 8, compression_granularity='head', ema_alpha=bad_alpha)
        cache_fast = StreamingKVCache(sink, 100000, 8, recent_frames=1, group_size=8,
                                      dtype=torch.float32, compression_granularity='head', ema_alpha=0.5)
        cache_slow = StreamingKVCache(sink, 100000, 8, recent_frames=1, group_size=8,
                                      dtype=torch.float32, compression_granularity='head', ema_alpha=0.1)
        # Frame 0: orthogonal high vs low tokens so pruning dramatically changes its representative.
        f0 = torch.zeros(2, 8, 16)
        f0[:, :4, 0] = 1.0
        f0[:, 4:, 1] = 1.0
        # Frame 1 & Frame 2: f1 identical to f0 before pruning; f2 strictly orthogonal to f0.
        f1 = f0.clone()
        f2 = torch.zeros_like(f0)
        f2[:, :, 2] = 1.0  # Orthogonal jump on frame 2.
        scores = torch.tensor([[10., 10., 10., 10., -1., -1., -1., -1.]] * 2)
        for cache in (cache_fast, cache_slow):
            cache.append_frame(0.0, [(f0, f0)], score_keys=[f0])
            # Prune frame 0 before frame 1 arrives: its stored representative shifts to [1, 0, ...],
            # while _HeadRateTable.last_full_rep keeps the unpruned full-frame mean [0.5, 0.5, ...].
            cache.frames[0] = replace(cache.frames[0], layers=(cache.frames[0].layers[0].classify_scores(scores).drop_low(),), closed=True)
            cache.append_frame(1.0, [(f1, f1)], score_keys=[f1])
            # Frame 1 equals unpruned Frame 0 -> nu must be 0.0 despite Frame 0 having been pruned.
            torch.testing.assert_close(cache._head_table.novelty_ema, torch.zeros(1, 2), atol=1e-6, rtol=0)
            cache.append_frame(2.0, [(f2, f2)], score_keys=[f2])
        # EMA updates must reflect the configured ema_alpha (0.5 vs 0.1).
        torch.testing.assert_close(cache_fast._head_table.novelty_ema, torch.full((1, 2), 0.5), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache_slow._head_table.novelty_ema, torch.full((1, 2), 0.1), atol=1e-5, rtol=1e-5)
        # Completely deleting the last frame clears last_full_rep so deleted frames are not compared against.
        del cache_fast.frames[2]
        self.assertIsNone(cache_fast._head_table.last_full_rep)
        cache_fast.append_frame(3.0, [(f0, f0)], score_keys=[f0])
        row3 = cache_fast._head_table.fid_to_row[3]
        torch.testing.assert_close(cache_fast._head_table.rel_nov[row3], torch.ones(1, 2), atol=1e-6, rtol=0)
        cache_fast.audit_accounting()

    def test_head_scoring_failure_uses_compact_layout_and_participates_in_headwise_budget(self):
        torch.manual_seed(99)
        sink = [(torch.zeros(2, 2, 64), torch.zeros(2, 2, 64))]
        cache = StreamingKVCache(sink, 100000, 32, recent_frames=1, group_size=32,
                                 dtype=torch.float32, compression_granularity='head')
        # Frame 0: scoring fails (missing score_keys) -> falls back to equal-length compact layout.
        k0 = torch.randn(2, 32, 64)
        cache.append_frame(0.0, [(k0, k0)])
        cache.close_segment([torch.ones(2, 4, 64)])
        self.assertEqual(cache.counts['scoring_failures'], 1)
        e0 = cache.frames[0].layers[0]
        self.assertEqual(e0.high_offsets, (0, 32, 64))
        self.assertEqual(e0.low_offsets, (0, 0, 0))
        # Frame 1 (normal) and Frame 2 (recent).
        for f in (1, 2):
            kf = torch.randn(2, 32, 64)
            cache.append_frame(float(f), [(kf, kf)], score_keys=[kf])
        cache.close_segment([torch.ones(2, 4, 64)])
        # Drop low on Frame 1 first so budget pressure directly tests headwise lowering of fallback Frame 0 vs Frame 1.
        cache.frames[1] = replace(cache.frames[1], layers=(cache.frames[1].layers[0].drop_low(),))
        # Mark Frame 1 as retrieved so Frame 0 (failed scoring, hits=0) is lowered first.
        snap = cache.acquire_snapshot(1)
        cache.record_activation(1, {1, 2}, head_activations={0: ((1,), (1,))})
        cache.release_snapshot(1)
        cache.budget = cache.persistent_bytes() - 4000
        cache._enforce_budget()
        cache.audit_accounting()
        self.assertIn(1, cache.frames)
        self.assertEqual(cache.frames[1].layers[0].head_bit_widths(), (16, 16))
        self.assertTrue(any(b < 16 for b in cache.frames[0].layers[0].head_bit_widths()))

    def test_mixed_precision_compact_layer_kv_bytes_and_rate_stats(self):
        from model.suprkv.quantization import CompactPackedKV, PackedKV
        torch.manual_seed(123)
        sink = [(torch.zeros(3, 2, 16), torch.zeros(3, 2, 16))]
        cache = StreamingKVCache(sink, 100000, 16, recent_frames=1, group_size=8,
                                 dtype=torch.float32, compression_granularity='head')
        k = torch.randn(3, 16, 16)
        v = torch.randn(3, 16, 16)
        cache.append_frame(0.0, [(k, v)], score_keys=[k])
        cache.append_frame(1.0, [(k, v)], score_keys=[k])
        compact_entry = cache.frames[0].layers[0].to_compact_full()
        # Build mixed-precision CompactPackedKV: head 0 = 16-bit (unpacked), head 1 = 8-bit, head 2 = 2-bit.
        p1_k = PackedKV.quantize(k[1:2], 8, axis='channel', bits=8)
        p1_v = PackedKV.quantize(v[1:2], 8, axis='token', bits=8)
        p2_k = PackedKV.quantize(k[2:3], 8, axis='channel', bits=2)
        p2_v = PackedKV.quantize(v[2:3], 8, axis='token', bits=2)
        mixed_k = CompactPackedKV.from_head_updates(
            compact_entry.high_k, compact_entry.high_offsets, 16, 16, 8, 'channel', {1: p1_k, 2: p2_k},
        )
        mixed_v = CompactPackedKV.from_head_updates(
            compact_entry.high_v, compact_entry.high_offsets, 16, 16, 8, 'token', {1: p1_v, 2: p2_v},
        )
        mixed_entry = replace(compact_entry, high_k=mixed_k, high_v=mixed_v, bits=mixed_k.bits)
        self.assertEqual(mixed_entry.head_bit_widths(), (16, 8, 2))
        cache.frames[0] = replace(cache.frames[0], layers=(mixed_entry,), closed=True)
        # _layer_kv_bytes(None) must sum each head's actual bit-width bytes, not 16-bit for all 3 heads.
        from model.suprkv.cache import _head_kv_bytes_for_bits
        expected_bytes = sum(_head_kv_bytes_for_bits(16, 16, b, 4, 8) for b in (16, 8, 2))
        self.assertEqual(cache._layer_kv_bytes(mixed_entry, None, 8), expected_bytes)
        self.assertEqual(cache._layer_kv_bytes(mixed_entry, (16, 8, 2), 8), expected_bytes)
        # _ensure_rate_stats must compute per-head r8 using each head's true bit-width (no 257*85 blowup).
        cache._ensure_rate_stats([0], check_novelty=False)
        r8_mixed = cache._rate_stats[0].r8
        self.assertTrue(1e-4 < r8_mixed < 1.0, f'Unexpected mixed r8={r8_mixed}')
        # Also verify 16-bit-only CompactPackedKV (empty scale tensor) stays valid without crashing.
        only16_entry = mixed_entry.drop_heads({1, 2})
        self.assertEqual(only16_entry.head_bit_widths(), (16, 0, 0))
        self.assertEqual(only16_entry.high_k.scale.numel(), 0)
        cache.frames[0] = replace(cache.frames[0], layers=(only16_entry,), closed=True)
        cache._rate_stats.pop(0, None)
        cache._ensure_rate_stats([0], check_novelty=False)
        self.assertTrue(1e-4 < cache._rate_stats[0].r8 < 1.0)
        cache.audit_accounting()

    def test_r8_outlier_sensitivity_preserved_after_16_to_8_and_direct_lowering(self):
        from model.suprkv.batch_quantization import update_compact_layers
        from model.suprkv.quantization import CompactPackedKV
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(303)
                sink = [(torch.zeros(2, 2, 32, device=device, dtype=torch.float32),
                         torch.zeros(2, 2, 32, device=device, dtype=torch.float32))]
                cache = StreamingKVCache(sink, 10**9, 32, recent_frames=1, group_size=32,
                                         dtype=torch.float32, compression_granularity='head')
                # Head 0 has a sharp outlier (true r8 >> 1/255); Head 1 is clean uniform (r8 ~ 1/255).
                clean = torch.linspace(-1.0, 1.0, 32 * 32, device=device, dtype=torch.float32).view(32, 32)
                outlier = clean * 0.2
                outlier[0, 0] = 40.0
                kv = torch.stack([outlier, clean])
                cache.append_frame(0.0, [(kv, kv)], score_keys=[kv])
                cache.append_frame(1.0, [(kv.clone(), kv.clone())], score_keys=[kv])
                cache.frames[0] = replace(cache.frames[0], layers=(cache.frames[0].layers[0].to_compact_full(),), closed=True)
                cache.frames[1] = replace(cache.frames[1], closed=True)
                table = cache._head_table
                table.sync_novelty(cache.frames)
                table.sync_r8(cache.frames, [0], cache.group_size)
                table.sync_meta(cache.frames, [0], cache.group_size)
                row = table.fid_to_row[0]
                r8_before_outlier = float(table.r8[row, 0, 0])
                r8_before_clean = float(table.r8[row, 0, 1])
                self.assertGreater(r8_before_outlier, 1.5 / 255.0)
                self.assertGreater(r8_before_outlier, 1.5 * r8_before_clean)
                # Lower both heads 16->8 via real _enforce_budget (leave headroom for CompactPackedKV wrapper metadata).
                one_16_to_8 = int(table.step_saved[row, 0, 0, 0])
                cache.budget = cache.persistent_bytes() - int(one_16_to_8 * 1.4)
                cache._enforce_budget()
                self.assertEqual(cache.frames[0].layers[0].head_bit_widths(), (8, 8))
                self.assertAlmostEqual(float(table.r8[row, 0, 0]), r8_before_outlier, places=6)
                self.assertAlmostEqual(float(table.r8[row, 0, 1]), r8_before_clean, places=6)
                # Under 8->4 pressure for one head, clean head 1 must lower before outlier head 0.
                one_head_saved = int(table.step_saved[row, 0, 1, 1])
                cache.budget = cache.persistent_bytes() - max(1, one_head_saved // 2)
                cache._enforce_budget()
                self.assertEqual(cache.frames[0].layers[0].head_bit_widths(), (8, 4))
                # Single-pass 16->4 and 16->2 direct lowering must match sequential quantize(8).shrink() bit-for-bit.
                raw_entry = cache.frames[1].layers[0].to_compact_full()
                for target_bits in (8, 4, 2):
                    direct = update_compact_layers([(raw_entry, {0: (16, target_bits), 1: (16, target_bits)}, ())], 32)[0]
                    ref_k = CompactPackedKV.quantize(raw_entry.high_k, raw_entry.high_offsets, 32, axis='channel')
                    ref_v = CompactPackedKV.quantize(raw_entry.high_v, raw_entry.high_offsets, 32, axis='token')
                    while ref_k.bits > target_bits:
                        ref_k, ref_v = ref_k.shrink(), ref_v.shrink()
                    self.assertEqual(direct.head_bit_widths(), (target_bits, target_bits))
                    torch.testing.assert_close(direct.high_k.data, ref_k.data, rtol=0, atol=0)
                    torch.testing.assert_close(direct.high_k.scale, ref_k.scale, rtol=0, atol=0)
                    torch.testing.assert_close(direct.high_k.offset, ref_k.offset, rtol=0, atol=0)
                    torch.testing.assert_close(direct.high_v.data, ref_v.data, rtol=0, atol=0)
                    torch.testing.assert_close(direct.high_v.scale, ref_v.scale, rtol=0, atol=0)
                    torch.testing.assert_close(direct.high_v.offset, ref_v.offset, rtol=0, atol=0)

    def test_r8_unpacked_respects_group_size_on_cpu_and_cuda(self):
        from model.suprkv.cache import _unpacked_grouped_spans
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(405)
                # tokens=20 > group_size=8 and dim=24 > group_size=8 so both K (token) and V (channel) split into 3 groups.
                sink = [(torch.zeros(2, 2, 24, device=device, dtype=torch.float32),
                         torch.zeros(2, 2, 24, device=device, dtype=torch.float32))]
                cache = StreamingKVCache(sink, 10**9, 20, recent_frames=1, group_size=8,
                                         dtype=torch.float32, compression_granularity='head')
                hk = torch.randn(2, 20, 24, device=device, dtype=torch.float32) * 0.1
                hv = torch.randn(2, 20, 24, device=device, dtype=torch.float32) * 0.1
                # Localized spikes in group 0 only -> grouped span << ungrouped full-span.
                hk[0, 0, :] = 20.0
                hv[0, :, 0] = 20.0
                cache.append_frame(0.0, [(hk, hv)], score_keys=[hk])
                cache.append_frame(1.0, [(hk, hv)], score_keys=[hk])
                cache.frames[0] = replace(cache.frames[0], layers=(cache.frames[0].layers[0].to_compact_full(),), closed=True)
                cache.frames[1] = replace(cache.frames[1], closed=True)
                table = cache._head_table
                table.sync_r8(cache.frames, [0], group_size=8)
                row = table.fid_to_row[0]
                for h in range(2):
                    ks, vs = _unpacked_grouped_spans(hk[h], hv[h], 8, is_compact=True, sqrt_weight=True)
                    d8_k = 257.0 * math.sqrt(float(ks.square().sum()) / hk[h].numel())
                    d8_v = 257.0 * math.sqrt(float(vs.square().sum()) / hv[h].numel())
                    sigma_k = math.sqrt(float((hk[h] - hk[h].mean(dim=0, keepdim=True)).square().mean()))
                    sigma_v = math.sqrt(float((hv[h] - hv[h].mean(dim=-1, keepdim=True)).square().mean()))
                    r8_k = d8_k / (math.sqrt(12.0) * max(sigma_k, 1e-12))
                    r8_v = d8_v / (math.sqrt(12.0) * max(sigma_v, 1e-12))
                    expected_r8 = max(1e-6, min(10.0, math.sqrt(0.5 * (r8_k * r8_k + r8_v * r8_v))))
                    self.assertAlmostEqual(float(table.r8[row, 0, h]), expected_r8, places=5)
                r8_g8 = float(table.r8[row, 0, 0])
                # Changing group_size to 32 (ungrouped) must invalidate and recompute a strictly larger r8.
                table.sync_r8(cache.frames, [0], group_size=32)
                r8_g32 = float(table.r8[row, 0, 0])
                self.assertGreater(r8_g32, r8_g8 * 1.4)

    def test_r8_tail_group_element_weighted_no_128_to_129_drop(self):
        """Adding 1 token across group_size=128 (128->129) must not drop r8 by ~29% on unpacked or packed paths."""
        from model.suprkv.quantization import CompactPackedKV
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(406)
                dim = 128
                # Base 128 tokens with realistic dynamic range, plus 1 extra token for the 129-token head.
                base_k = torch.randn(128, dim, device=device, dtype=torch.float32)
                base_k[0, :] = 12.0
                base_v = torch.randn(128, dim, device=device, dtype=torch.float32) * 0.1
                extra_k = torch.zeros(1, dim, device=device, dtype=torch.float32)
                extra_v = torch.zeros(1, dim, device=device, dtype=torch.float32)
                k128, v128 = base_k, base_v
                k129 = torch.cat([base_k, extra_k], dim=0)
                v129 = torch.cat([base_v, extra_v], dim=0)

                sink = [(torch.zeros(2, 2, dim, device=device, dtype=torch.float32),
                         torch.zeros(2, 2, dim, device=device, dtype=torch.float32))]
                cache = StreamingKVCache(sink, 10**9, 130, recent_frames=1, group_size=128,
                                         dtype=torch.float32, compression_granularity='head')
                dummy = torch.zeros(2, 130, dim, device=device, dtype=torch.float32)
                cache.append_frame(0.0, [(dummy, dummy)], score_keys=[dummy])
                cache.append_frame(1.0, [(dummy.clone(), dummy.clone())], score_keys=[dummy])
                # Head 0 has 128 tokens (1 full K-group); Head 1 has 129 tokens (128 + 1-token tail group).
                e0 = replace(
                    cache.frames[0].layers[0],
                    high_k=torch.cat([k128, k129], dim=0),
                    high_v=torch.cat([v128, v129], dim=0),
                    high_indices=torch.cat([
                        torch.arange(128, dtype=torch.int32, device=device),
                        torch.arange(129, dtype=torch.int32, device=device),
                    ]),
                    high_offsets=(0, 128, 257),
                    low_offsets=(0, 0, 0),
                )
                cache.frames[0] = replace(cache.frames[0], layers=(e0,), closed=True)
                cache.frames[1] = replace(cache.frames[1], closed=True)
                table = cache._head_table
                table.sync_r8(cache.frames, [0], group_size=128)
                row = table.fid_to_row[0]
                r8_128 = float(table.r8[row, 0, 0])
                r8_129 = float(table.r8[row, 0, 1])
                # Element-weighted r8 changes smoothly (< 2%), whereas unweighted group mean drops ~29%.
                self.assertAlmostEqual(r8_129 / r8_128, 1.0, delta=0.02)

                # Also verify packed path (Triton on CUDA / PyTorch on CPU) and framewise _ensure_rate_stats.
                pk = CompactPackedKV.quantize(e0.high_k, e0.high_offsets, 128, axis='channel', bits=8)
                pv = CompactPackedKV.quantize(e0.high_v, e0.high_offsets, 128, axis='token', bits=8)
                e0_packed = replace(e0, high_k=pk, high_v=pv, bits=8)
                cache.frames[0] = replace(cache.frames[0], layers=(e0_packed,), closed=True)
                table.sync_r8(cache.frames, [0], group_size=128)
                pr8_128 = float(table.r8[row, 0, 0])
                pr8_129 = float(table.r8[row, 0, 1])
                self.assertAlmostEqual(pr8_129 / pr8_128, 1.0, delta=0.02)
                cache._rate_stats.pop(0, None)
                cache._ensure_rate_stats([0], check_novelty=False)
                self.assertAlmostEqual(cache._rate_stats[0].r8, 0.5 * (pr8_128 + pr8_129), places=5)

    def test_qa_decay_and_soft_lfu_evict_stale_hit_frame_over_fresh_novel_frame(self):
        from model.suprkv.runtime import StreamingConfig
        for bad in (0.0, -0.1, 1.5, True):
            with self.assertRaises(ValueError):
                StreamingConfig(qa_decay=bad)
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(505)
                sink = [(torch.zeros(2, 2, 16, device=device, dtype=torch.float32),
                         torch.zeros(2, 2, 16, device=device, dtype=torch.float32))]
                cache = StreamingKVCache(sink, 10**9, 16, recent_frames=1, group_size=8,
                                         dtype=torch.float32, compression_granularity='head', qa_decay=0.9)
                # Frames 0, 1, 2 are nearly identical static background (low novelty on Frame 1),
                # while Frame 3 is a sharp scene cut (high novelty). Frame 4 is protected recent.
                bg = torch.ones(2, 16, 16, device=device, dtype=torch.float32)
                bg[:, :, 8:] = 0.0
                bg = bg + 0.05 * torch.randn_like(bg)
                cut = torch.zeros(2, 16, 16, device=device, dtype=torch.float32)
                cut[:, :, 8:] = 1.0
                cut = cut + 0.05 * torch.randn_like(cut)
                for f, kv in enumerate((bg, bg.clone(), bg.clone(), cut, cut.clone())):
                    cache.append_frame(float(f), [(kv, kv)], score_keys=[kv])
                cache.close_segment([torch.ones(2, 4, 16, device=device, dtype=torch.float32)])
                # Move historical frames 0..3 to uniform 2-bit so eviction directly compares Soft LFU costs.
                for f in range(4):
                    e = cache.frames[f].layers[0].drop_low().shrink(8).shrink(8).shrink(8)
                    cache.frames[f] = replace(cache.frames[f], layers=(e,))
                # Frame 1 (low-novelty static duplicate) gets 1 hit at q=0, followed by 10 questions hitting Frame 0.
                cache.acquire_snapshot(0)
                cache.record_activation(0, {1}, head_activations={0: ((1,), (1,))})
                cache.release_snapshot(0)
                for qid in range(1, 11):
                    cache.acquire_snapshot(qid)
                    cache.record_activation(qid, {0}, head_activations={0: ((0,), (0,))})
                    cache.release_snapshot(qid)
                table = cache._head_table
                r1 = table.fid_to_row[1]
                r3 = table.fid_to_row[3]
                # Observable integer Frame.hits remains exact (1 > 0), while decayed scheduling heat fades to 0.9^10.
                self.assertEqual(cache.frames[1].hits, 1)
                self.assertEqual(cache.frames[3].hits, 0)
                self.assertAlmostEqual(float(table.hits[r1, 0, 0]), 0.9 ** 10, places=5)
                self.assertEqual(float(table.hits[r3, 0, 0]), 0.0)
                # Under Soft LFU, stale low-novelty Frame 1 (hits=1, decayed ~0.35) must be evicted
                # BEFORE fresh high-novelty scene-cut Frame 3 (hits=0).
                for expected_victim in (2, 1):
                    kv_b = (cache.frames[expected_victim].layers[0].head_storage_bytes(0)
                            + cache.frames[expected_victim].layers[0].head_storage_bytes(1))
                    cache.budget = cache.persistent_bytes() - (kv_b + 1)
                    cache._enforce_budget()
                    self.assertNotIn(expected_victim, cache.frames)
                cache.audit_accounting()
                self.assertIn(0, cache.frames)
                self.assertIn(3, cache.frames)
                self.assertTrue(all(n > 0 for n in cache.frames[3].layers[0].head_token_counts()))

    def test_distortion_exponent_and_novelty_hyperparameters_wired_to_head_and_frame_schedulers(self):
        from model.suprkv.runtime import StreamingConfig
        for bad in (0.0, -1.0, float('inf'), float('nan'), True):
            with self.assertRaises(ValueError):
                StreamingConfig(distortion_exponent=bad)
        for bad in (0.5, 0.0, -2.0, float('inf'), float('nan'), True):
            with self.assertRaises(ValueError):
                StreamingConfig(novelty_clamp=bad)
        for bad in (-0.1, float('inf'), float('nan'), True):
            with self.assertRaises(ValueError):
                StreamingConfig(novelty_power=bad)
        cfg = StreamingConfig(distortion_exponent=2.0, novelty_clamp=1.0, novelty_power=0.0)
        self.assertEqual((cfg.distortion_exponent, cfg.novelty_clamp, cfg.novelty_power), (2.0, 1.0, 0.0))

        torch.manual_seed(707)
        sink = [(torch.zeros(2, 2, 16, dtype=torch.float32),
                 torch.zeros(2, 2, 16, dtype=torch.float32))]
        noise = 0.25 * torch.randn(2, 16, 16, dtype=torch.float32)
        bg = torch.ones(2, 16, 16, dtype=torch.float32)
        bg[:, :, 8:] = 0.0
        bg = bg + noise
        cut = torch.zeros(2, 16, 16, dtype=torch.float32)
        cut[:, :, 8:] = 1.0
        cut = cut + noise

        def build_cache(granularity, *, distortion_exponent=1.25, novelty_clamp=4.0, novelty_power=1.0):
            cache = StreamingKVCache(
                sink, 10**9, 16, recent_frames=1, group_size=8, dtype=torch.float32,
                compression_granularity=granularity,
                distortion_exponent=distortion_exponent,
                novelty_clamp=novelty_clamp,
                novelty_power=novelty_power,
            )
            # Frame 0 -> Frame 1: slight perturbation establishes a small novelty_ema;
            # Frame 2 -> Frame 3: orthogonal cut triggers upper clamp.
            bg_slight = bg.clone()
            bg_slight[:, :, 8] += 0.15
            for f, kv in enumerate((bg, bg_slight, bg.clone(), cut, cut.clone())):
                cache.append_frame(float(f), [(kv, kv)], score_keys=[kv])
            cache.close_segment([torch.ones(2, 4, 16, dtype=torch.float32)])
            return cache

        # Headwise: novelty_clamp bounds rel_nov to [1/M, M], novelty_power scales importance,
        # and distortion_exponent changes _compute_cost.
        c_clamp2 = build_cache('head', distortion_exponent=1.25, novelty_clamp=2.0, novelty_power=1.0)
        c_clamp6 = build_cache('head', distortion_exponent=1.25, novelty_clamp=6.0, novelty_power=1.0)
        c_pow0 = build_cache('head', distortion_exponent=1.25, novelty_clamp=4.0, novelty_power=0.0)
        c_pow2 = build_cache('head', distortion_exponent=1.25, novelty_clamp=4.0, novelty_power=2.0)
        c_exp1 = build_cache('head', distortion_exponent=1.25, novelty_clamp=4.0, novelty_power=1.0)
        c_exp2 = build_cache('head', distortion_exponent=2.0, novelty_clamp=4.0, novelty_power=1.0)

        self.assertAlmostEqual(float(c_clamp2._head_table.rel_nov[c_clamp2._head_table.fid_to_row[3], 0, 0]), 2.0, places=5)
        self.assertAlmostEqual(float(c_clamp6._head_table.rel_nov[c_clamp6._head_table.fid_to_row[3], 0, 0]), 6.0, places=5)

        for c in (c_pow0, c_pow2, c_exp1, c_exp2):
            c._head_table.sync_r8(c.frames, [0, 1, 2, 3], c.group_size)
            c._head_table.sync_meta(c.frames, [0, 1, 2, 3], c.group_size)
        st_pow0 = c_pow0._head_table.begin_event([3], c_pow0.next_id, c_pow0.recent_frames)
        st_pow2 = c_pow2._head_table.begin_event([3], c_pow2.next_id, c_pow2.recent_frames)
        st_exp1 = c_exp1._head_table.begin_event([3], c_exp1.next_id, c_exp1.recent_frames)
        st_exp2 = c_exp2._head_table.begin_event([3], c_exp2.next_id, c_exp2.recent_frames)

        # novelty_power=0 removes novelty scaling (recency only); power=2 squares rel_nov (4^2 = 16).
        expected_recency = 1.0 + c_pow0.recent_frames / (c_pow0.next_id - 3)
        self.assertAlmostEqual(float(st_pow0['importance'][0, 0, 0]), expected_recency, places=5)
        self.assertAlmostEqual(float(st_pow2['importance'][0, 0, 0]), (4.0 ** 2) * expected_recency, places=5)
        # Higher distortion_exponent lowers 16->8 marginal cost when r8 < 1 (r8^2 < r8^1.25).
        self.assertGreater(float(st_exp1['cost'][0, 0, 0]), float(st_exp2['cost'][0, 0, 0]) * 5.0)

        # Framewise: verify clamp, power, and distortion_exponent propagate identically.
        f_clamp2 = build_cache('layer', distortion_exponent=1.25, novelty_clamp=2.0, novelty_power=1.0)
        f_pow0 = build_cache('layer', distortion_exponent=1.25, novelty_clamp=4.0, novelty_power=0.0)
        f_pow2 = build_cache('layer', distortion_exponent=1.25, novelty_clamp=4.0, novelty_power=2.0)
        f_exp1 = build_cache('layer', distortion_exponent=1.25, novelty_clamp=4.0, novelty_power=1.0)
        f_exp2 = build_cache('layer', distortion_exponent=2.0, novelty_clamp=4.0, novelty_power=1.0)
        for c in (f_clamp2, f_pow0, f_pow2, f_exp1, f_exp2):
            c._ensure_rate_stats([0, 1, 2, 3], check_novelty=True)
        self.assertAlmostEqual(f_clamp2._rate_stats[3].rel_novelty, 2.0, places=5)
        self.assertAlmostEqual(f_pow0._frame_importance(f_pow0.frames[3]), expected_recency, places=5)
        self.assertAlmostEqual(f_pow2._frame_importance(f_pow2.frames[3]), (4.0 ** 2) * expected_recency, places=5)
        self.assertGreater(
            f_exp1._lowering_heap_item(f_exp1.frames[0], 16)[0],
            f_exp2._lowering_heap_item(f_exp2.frames[0], 16)[0] * 5.0,
        )

    def test_r8_dc_bias_invariance_and_kv_scale_decoupling(self):
        """Centered per-axis sigma + K/V decoupling prevents large K bias or ||K||>>||V|| from masking sensitivity."""
        from model.suprkv.quantization import CompactPackedKV
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        torch.manual_seed(808)
        dim = 128
        n_tok = 32
        base_k_cpu = torch.randn(n_tok, dim, dtype=torch.float32) * 0.5
        base_v_cpu = torch.randn(n_tok, dim, dtype=torch.float32) * 0.1
        bias_cpu = torch.linspace(80.0, 120.0, dim, dtype=torch.float32).unsqueeze(0)
        r8_by_device = {}
        packed_by_device = {}
        for device in devices:
            with self.subTest(device=device):
                sink = [(torch.zeros(2, 2, dim, device=device, dtype=torch.float32),
                         torch.zeros(2, 2, dim, device=device, dtype=torch.float32))]
                base_k = base_k_cpu.to(device)
                base_v = base_v_cpu.to(device)
                bias = bias_cpu.to(device)
                # Head 0: clean zero-mean K/V; Head 1: identical K + massive +100 per-channel DC bias (like Qwen2 L0).
                k_pair = torch.stack([base_k, base_k + bias])
                v_pair = torch.stack([base_v, base_v])
                cache = StreamingKVCache(sink, 10**9, n_tok, recent_frames=1, group_size=16,
                                         dtype=torch.float32, compression_granularity='head')
                cache.append_frame(0.0, [(k_pair, v_pair)], score_keys=[k_pair])
                cache.append_frame(1.0, [(k_pair.clone(), v_pair.clone())], score_keys=[k_pair])
                cache.frames[0] = replace(cache.frames[0], layers=(cache.frames[0].layers[0].to_compact_full(),), closed=True)
                cache.frames[1] = replace(cache.frames[1], closed=True)
                table = cache._head_table
                table.sync_r8(cache.frames, [0], group_size=16)
                row = table.fid_to_row[0]
                r8_nobias = float(table.r8[row, 0, 0])
                r8_withbias = float(table.r8[row, 0, 1])
                self.assertAlmostEqual(r8_nobias, r8_withbias, places=4)
                r8_by_device[device] = r8_nobias
                # Also verify packed path stays DC-bias invariant and matches CPU/CUDA.
                e0 = cache.frames[0].layers[0]
                pk = CompactPackedKV.quantize(e0.high_k, e0.high_offsets, 16, axis='channel', bits=8)
                pv = CompactPackedKV.quantize(e0.high_v, e0.high_offsets, 16, axis='token', bits=8)
                cache.frames[0] = replace(cache.frames[0], layers=(replace(e0, high_k=pk, high_v=pv, bits=8),), closed=True)
                table.sync_r8(cache.frames, [0], group_size=16)
                self.assertAlmostEqual(float(table.r8[row, 0, 0]), float(table.r8[row, 0, 1]), places=4)
                packed_by_device[device] = float(table.r8[row, 0, 0])

                # Decoupling check: ||K|| = 50 * ||V|| must NOT hide a strong V outlier in Head 1.
                k_huge = torch.stack([base_k * 50.0, base_k * 50.0])
                v_out = base_v.clone()
                v_out[:, 0] = 6.0
                v_cmp = torch.stack([base_v, v_out])
                cache2 = StreamingKVCache(sink, 10**9, n_tok, recent_frames=1, group_size=128,
                                          dtype=torch.float32, compression_granularity='head')
                cache2.append_frame(0.0, [(k_huge, v_cmp)], score_keys=[k_huge])
                cache2.append_frame(1.0, [(k_huge.clone(), v_cmp.clone())], score_keys=[k_huge])
                cache2.frames[0] = replace(cache2.frames[0], layers=(cache2.frames[0].layers[0].to_compact_full(),), closed=True)
                cache2.frames[1] = replace(cache2.frames[1], closed=True)
                t2 = cache2._head_table
                t2.sync_r8(cache2.frames, [0], group_size=128)
                r2 = t2.fid_to_row[0]
                self.assertGreater(float(t2.r8[r2, 0, 1]), float(t2.r8[r2, 0, 0]) * 1.4)
        if 'cpu' in r8_by_device and 'cuda:0' in r8_by_device:
            self.assertAlmostEqual(r8_by_device['cpu'], r8_by_device['cuda:0'], places=5)
            self.assertAlmostEqual(packed_by_device['cpu'], packed_by_device['cuda:0'], places=5)

    def test_qa_prob_alive_frame_lift_normalization_and_cap(self):
        """Scheduling qa_prob records F_alive * p (capped at _QA_LIFT_CAP) while history_probabilities stays raw."""
        from model.rekv.attention.rope import RotaryEmbeddingESM
        from model.suprkv.cache import _QA_LIFT_CAP
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(909)
                rope = RotaryEmbeddingESM(16).to(device)
                sink = [(torch.zeros(2, 2, 32, device=device), torch.zeros(2, 2, 32, device=device))]
                cache = StreamingKVCache(sink, 10**9, 16, recent_frames=1, group_size=16,
                                         dtype=torch.float32, compression_granularity='head', position_bias=rope)
                # 25 historical frames (0..24) + 1 recent frame (25); Frame 1 strongly matches q.
                for f in range(26):
                    kv = torch.zeros(2, 16, 32, device=device)
                    kv[:, :, 16:] = 3.0 if f == 1 else -3.0
                    cache.append_frame(float(f), [(kv, kv)], score_keys=[kv], rope_start=2 + 16 * f)
                cache.close_segment([torch.ones(2, 4, 32, device=device)])
                # Evict head 0 on frames 2..21 (leaving 5 alive frames on head 0 vs 25 alive frames on head 1).
                for f in range(2, 22):
                    e = cache.frames[f].layers[0].drop_low().drop_heads({0})
                    cache.frames[f] = replace(cache.frames[f], layers=(e,))
                snap = cache.acquire_snapshot(0)
                q = torch.zeros(1, 4, 2, 32, device=device)
                q[:, :, :, 16:] = 1.0
                avail, raw_probs, _ = snap.history_probabilities(0, q, rope)
                # Raw history_probabilities remain true softmax probabilities <= 1.
                self.assertLessEqual(float(raw_probs.sum(dim=-1).max()), 1.0 + 1e-5)
                idx1 = [f.frame_id for f in avail].index(1)
                p_h0 = float(raw_probs[0, idx1])
                p_h1 = float(raw_probs[1, idx1])
                cache.record_activation(0, {1, 25}, head_activations={0: ((1,), (1,))})
                cache.release_snapshot(0)
                row1 = cache._head_table.fid_to_row[1]
                # Head 0 has 5 alive frames (5 * p_h0 <= 5 < _QA_LIFT_CAP); Head 1 has 25 alive frames (capped at _QA_LIFT_CAP).
                self.assertAlmostEqual(float(cache._head_table.qa_prob[row1, 0, 0]), min(_QA_LIFT_CAP, 5.0 * p_h0), places=4)
                self.assertAlmostEqual(float(cache._head_table.qa_prob[row1, 0, 1]), min(_QA_LIFT_CAP, 25.0 * p_h1), places=4)
                self.assertAlmostEqual(float(cache._head_table.qa_prob[row1, 0, 1]), _QA_LIFT_CAP, places=4)


if __name__ == '__main__':
    unittest.main()
