"""Frame-mean Q diagnostics: independent dense reference and HTTP contract."""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from observation.segments import TokenStateStore, frame_query_attention
from observation.server import ObservationService, handler_for, validate_params


class FrameQueryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.frames = [dict(index=i, token_start=2+i*3, token_end=5+i*3) for i in range(3)]
        self.result = dict(model=dict(layers=2, heads=4, kv_heads=2), frames=self.frames,
            sequence=dict(tokens_per_frame=3), segment_experiment=dict(frame_query_attention={}, segments=[
                dict(id=0, start_frame=0, end_frame=2, frame_indices=[0, 1]),
                dict(id=1, start_frame=2, end_frame=3, frame_indices=[2])]))
        torch.manual_seed(39)
        self.queries, self.keys = [], []
        for layer in range(2):
            # Includes prompt/suffix outliers which must not enter the means or scores.
            q = torch.randn(1, 13, 16).bfloat16()
            q[:, :2] = 1000; q[:, 11:] = -1000
            k = torch.randn(1, 13, 8)
            TokenStateStore(self.root, 'frame_query').frame_queries(layer, q, self.frames)
            TokenStateStore(self.root).video(layer, k, self.frames)
            self.queries.append(q[:, 2:11].float().reshape(3, 3, 4, 4).mean(1))
            self.keys.append(k[:, 2:11].reshape(3, 3, 2, 4))

    def reference(self, layer, start=0, end=2, head=None):
        q = self.queries[layer][start:end].double().permute(1, 0, 2)
        k = self.keys[layer][start:end].double().reshape(-1, 2, 4).permute(1, 0, 2).repeat_interleave(2, 0)
        logits = q @ k.transpose(-1, -2) / 2
        if head is not None:
            logits = logits[head:head+1]
        return logits.mean((0, 1)).numpy(), logits.softmax(-1).mean((0, 1)).numpy()

    def test_each_head_matches_dense_gqa_and_recovers_head_average(self):
        for layer in ('0', '1', 'all'):
            pieces_by_head = []
            for head in range(4):
                expected = np.mean([self.reference(i, head=head)
                    for i in (range(2) if layer == 'all' else [int(layer)])], axis=0)
                pieces = [frame_query_attention(self.root, self.result, 0, f, layer, str(head))
                          for f in range(2)]
                for measure, row in zip(('pre_softmax', 'post_softmax'), expected):
                    np.testing.assert_allclose(np.concatenate([p[measure] for p in pieces]), row, atol=1e-12)
                self.assertEqual(pieces[0]['head'], str(head))
                self.assertEqual(pieces[0]['kv_head'], head // 2)
                self.assertEqual(pieces[0]['query_heads'], 4)
                self.assertEqual(pieces[0]['kv_heads'], 2)
                self.assertEqual(pieces[0]['frame_masses'], pieces[1]['frame_masses'])
                self.assertAlmostEqual(pieces[0]['segment_mass'], 1.)
                self.assertAlmostEqual(pieces[0]['post_frame_mean'], np.mean(pieces[0]['post_softmax']))
                json.dumps(pieces, allow_nan=False)
                pieces_by_head.append(pieces[0])
            averaged = frame_query_attention(self.root, self.result, 0, 0, layer)
            self.assertEqual(averaged['head'], 'all')
            self.assertIsNone(averaged['kv_head'])
            for measure in ('pre_softmax', 'post_softmax'):
                np.testing.assert_allclose(np.mean([p[measure] for p in pieces_by_head], axis=0),
                                           averaged[measure], atol=1e-12)
            self.assertFalse(np.allclose(pieces_by_head[0]['post_softmax'], pieces_by_head[1]['post_softmax']))
        for head in ('-1', '4', '', 'ALL', '../0', '1.5', '０', None, True, 0):
            with self.assertRaisesRegex(ValueError, 'head'):
                frame_query_attention(self.root, self.result, 0, 0, '0', head)

    def test_fp32_frame_pooling_and_dense_gqa_layer_aggregation(self):
        for layer in range(2):
            saved = np.load(self.root / f'frame_query_means/video-{layer}.npy')
            self.assertEqual(saved.dtype, np.float32)
            np.testing.assert_array_equal(saved, self.queries[layer].reshape(3, 16))
        for selected in ('0', '1', 'all'):
            reference = [self.reference(i) for i in (range(2) if selected == 'all' else [int(selected)])]
            expected = np.mean(reference, axis=0)
            pieces = [frame_query_attention(self.root, self.result, 0, i, selected) for i in range(2)]
            for measure, row in zip(('pre_softmax', 'post_softmax'), expected):
                np.testing.assert_allclose(np.concatenate([p[measure] for p in pieces]), row, atol=1e-12)
            self.assertEqual(pieces[0]['frame_masses'], pieces[1]['frame_masses'])
            self.assertAlmostEqual(pieces[0]['segment_mass'], 1.)
            self.assertLess(sum(pieces[0]['post_softmax']), 1.)
            self.assertEqual(pieces[1]['frame_token_start'], 5)
            self.assertEqual(pieces[0]['query_count'], 2)
            self.assertAlmostEqual(pieces[0]['pre_frame_mean'], np.mean(pieces[0]['pre_softmax']))
            json.dumps(pieces, allow_nan=False)
        single = frame_query_attention(self.root, self.result, 1, 2, '0')
        np.testing.assert_allclose(single['post_softmax'], self.reference(0, 2, 3)[1])

    def test_zero_queries_and_validation(self):
        for layer in range(2):
            np.save(self.root / f'frame_query_means/video-{layer}.npy', np.zeros((3, 16), np.float32))
        result = frame_query_attention(self.root, self.result, 0, 0, 'all')
        np.testing.assert_array_equal(result['pre_softmax'], [0, 0, 0])
        np.testing.assert_allclose(result['post_softmax'], [1/6]*3)
        for args in [(0, 2, 'all'), (-1, 0, 'all'), (0, -1, 'all'), (0, 0, '2'),
                     (0, 0, '../0'), (True, 0, '0')]:
            with self.assertRaises(ValueError):
                frame_query_attention(self.root, self.result, *args)
        for bad in (np.zeros((2, 16)), np.zeros((3, 15)), np.full((3, 16), np.nan)):
            np.save(self.root / 'frame_query_means/video-0.npy', bad)
            with self.assertRaises(ValueError):
                frame_query_attention(self.root, self.result, 0, 0, '0')
        (self.root / 'frame_query_means/video-0.npy').unlink()
        with self.assertRaisesRegex(ValueError, 'regenerate'):
            frame_query_attention(self.root, self.result, 0, 0, '0')
        del self.result['segment_experiment']['frame_query_attention']
        with self.assertRaisesRegex(ValueError, 'regenerate'):
            frame_query_attention(self.root, self.result, 0, 0, '0')

    def test_service_and_route_validate_completed_result(self):
        job = 'a'*24
        (self.root/job).mkdir()
        for name in ('token_keys', 'frame_query_means'):
            (self.root/name).rename(self.root/job/name)
        (self.root/job/'result.json').write_text(json.dumps(self.result))
        service = ObservationService.__new__(ObservationService)
        service.cache = self.root; service.similarity_lock = threading.Lock()
        handler = handler_for(service).__new__(handler_for(service))
        handler.send_json = Mock()
        handler.path = f'/api/frame-query-attention/{job}?segment=0&frame=0&layer=all'
        handler.do_GET()
        self.assertEqual(handler.send_json.call_args.args[0]['query_count'], 2)
        self.assertEqual(handler.send_json.call_args.args[0]['head'], 'all')
        handler.path = f'/api/frame-query-attention/{job}?segment=0&frame=0&layer=1&head=3'
        handler.do_GET()
        actual = handler.send_json.call_args.args[0]
        self.assertEqual(actual['head'], '3')
        self.assertEqual(actual['kv_head'], 1)
        np.testing.assert_allclose(actual['post_softmax'], self.reference(1, head=3)[1][:3], atol=1e-12)
        for query in ('segment=0&frame=2&layer=all', 'segment=0&frame=0&layer=all&frame=1',
                      'segment=0&frame=0&layer=all&rope=pre', 'segment=0&layer=all',
                      'segment=0&frame=0&layer=0&head=4', 'segment=0&frame=0&layer=0&head=',
                      'segment=0&frame=0&layer=0&head=1&head=2'):
            handler.path = f'/api/frame-query-attention/{job}?{query}'
            handler.do_GET()
            self.assertEqual(handler.send_json.call_args.args[1], 404)
        (self.root/job/'result.json').unlink()
        with self.assertRaises(FileNotFoundError):
            service.frame_query_attention(job, 0, 0, 'all')

    def test_strategy_validation_ignores_unused_summarizer(self):
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[{}]))
        for valid_strategy in ('frame_mean_query', 'frame_info_nucleus'):
            params = dict(sample_id='x', mode='compression', scoring_strategy=valid_strategy,
                          summarizer_model_path='  /missing/checkpoint  ')
            actual = validate_params(params, dataset)
            self.assertEqual(actual['scoring_strategy'], valid_strategy)
            self.assertIsNone(actual['summarizer_model_path'])
        for strategy in ('invalid', None, [], True):
            with self.assertRaises(ValueError):
                validate_params(dict(params, scoring_strategy=strategy), dataset)

    def test_frame_scope_and_kv_head_group_aggregation(self):
        for kv_idx in range(2):
            expected_seg = np.mean([self.reference(0, 0, 2, head=h) for h in range(kv_idx * 2, (kv_idx + 1) * 2)], axis=0)
            seg_pieces = [frame_query_attention(self.root, self.result, 0, f, '0', f'kv:{kv_idx}', scope='segment')
                          for f in range(2)]
            for measure, row in zip(('pre_softmax', 'post_softmax'), expected_seg):
                np.testing.assert_allclose(np.concatenate([p[measure] for p in seg_pieces]), row, atol=1e-12)
            self.assertEqual(seg_pieces[0]['head'], f'kv:{kv_idx}')
            self.assertEqual(seg_pieces[0]['head_mode'], 'kv_group')
            self.assertEqual(seg_pieces[0]['kv_head'], kv_idx)
            self.assertEqual(seg_pieces[0]['scope'], 'segment')

            expected_frame = np.mean([self.reference(0, 1, 2, head=h) for h in range(kv_idx * 2, (kv_idx + 1) * 2)], axis=0)
            frame_only = frame_query_attention(self.root, self.result, 0, 1, '0', f'kv:{kv_idx}', scope='frame')
            np.testing.assert_allclose(frame_only['pre_softmax'], expected_frame[0], atol=1e-12)
            np.testing.assert_allclose(frame_only['post_softmax'], expected_frame[1], atol=1e-12)
            self.assertEqual(frame_only['scope'], 'frame')
            self.assertEqual(frame_only['query_count'], 1)
            self.assertEqual(frame_only['segment_tokens'], 3)
            self.assertAlmostEqual(frame_only['segment_mass'], 1.0)

        for bad_head in ('kv:', 'kv:-1', 'kv:2', 'kv:all'):
            with self.assertRaisesRegex(ValueError, 'head'):
                frame_query_attention(self.root, self.result, 0, 0, '0', bad_head)
        for bad_scope in ('invalid', '', None):
            with self.assertRaisesRegex(ValueError, 'scope'):
                frame_query_attention(self.root, self.result, 0, 0, '0', 'all', scope=bad_scope)

        job = 'b' * 24
        (self.root / job).mkdir()
        for name in ('token_keys', 'frame_query_means'):
            (self.root / name).rename(self.root / job / name)
        (self.root / job / 'result.json').write_text(json.dumps(self.result))
        service = ObservationService.__new__(ObservationService)
        service.cache = self.root; service.similarity_lock = threading.Lock()
        handler = handler_for(service).__new__(handler_for(service))
        handler.send_json = Mock()
        handler.path = f'/api/frame-query-attention/{job}?segment=0&frame=1&layer=0&head=kv:1&scope=frame'
        handler.do_GET()
        payload = handler.send_json.call_args.args[0]
        self.assertEqual(payload['scope'], 'frame')
        self.assertEqual(payload['head'], 'kv:1')
        self.assertEqual(payload['kv_head'], 1)
        self.assertEqual(payload['query_count'], 1)

    def test_frame_info_nucleus_matches_suprkv_kernel_and_http_route(self):
        from model.suprkv.segments import compute_info_nucleus_mask, frame_info_nucleus_scores
        torch.manual_seed(77)
        q_means, q_vars, keys, values = [], [], [], []
        for layer in range(2):
            q = torch.randn(1, 13, 16).bfloat16()
            q[:, :2] = 1000; q[:, 11:] = -1000
            k = torch.randn(1, 13, 8).half()
            v = torch.randn(1, 13, 8).half()
            v[:, :2] = 500; v[:, 11:] = -500
            TokenStateStore(self.root, 'frame_query').frame_queries(layer, q, self.frames)
            TokenStateStore(self.root, 'frame_query_var').frame_query_vars(layer, q, self.frames)
            TokenStateStore(self.root).video(layer, k, self.frames)
            TokenStateStore(self.root, 'value').video(layer, v, self.frames)
            qf = q[:, 2:11].float().reshape(3, 3, 4, 4)
            q_means.append(qf.mean(dim=1))
            q_vars.append((qf - qf.mean(dim=1, keepdim=True)).square().mean(dim=1))
            keys.append(k[:, 2:11].float().reshape(3, 3, 2, 4).permute(0, 2, 1, 3))
            values.append(v[:, 2:11].float().reshape(3, 3, 2, 4).permute(0, 2, 1, 3))

        q_stats0 = torch.stack([q_means[0], q_vars[0]], dim=1)
        # Frame-local scope matches frame_info_nucleus_scores per-KV-head and layer-mean.
        psi_head = frame_info_nucleus_scores(
            q_stats0[1:2], [keys[0][1]], [values[0][1]],
            headwise=True, frame_local=True,
        )  # [1, 2, 3]
        for kv_idx in range(2):
            out = frame_query_attention(self.root, self.result, 0, 1, '0', f'kv:{kv_idx}',
                                        scope='frame', strategy='frame_info_nucleus')
            np.testing.assert_allclose(out['pre_softmax'], psi_head[0, kv_idx].numpy(), rtol=1e-5, atol=1e-6)
            expected_keep = compute_info_nucleus_mask(psi_head[:, kv_idx])[0].numpy()
            self.assertEqual(out['pre_pruned'], (~expected_keep).tolist())
            self.assertEqual(out['scoring_strategy'], 'frame_info_nucleus')
            self.assertEqual(out['pruning_rule'], 'scheffe')
            self.assertAlmostEqual(out['segment_mass'], 1.0, places=6)

        psi_layer = frame_info_nucleus_scores(
            q_stats0[1:2], [keys[0][1]], [values[0][1]],
            headwise=False, frame_local=True,
        )
        out_all = frame_query_attention(self.root, self.result, 0, 1, '0', 'all',
                                        scope='frame', strategy='frame_info_nucleus')
        np.testing.assert_allclose(out_all['pre_softmax'], psi_layer[0].numpy(), rtol=1e-5, atol=1e-6)

        # Segment scope pools Query prior via Law of Total Variance across frames in the segment.
        psi_seg = frame_info_nucleus_scores(
            q_stats0[:2], [keys[0][0], keys[0][1]], [values[0][0], values[0][1]],
            headwise=True, frame_local=False,
        )
        for f_idx in range(2):
            seg_out = frame_query_attention(self.root, self.result, 0, f_idx, '0', 'kv:0',
                                            scope='segment', strategy='frame_info_nucleus')
            np.testing.assert_allclose(seg_out['pre_softmax'], psi_seg[f_idx, 0].numpy(), rtol=1e-5, atol=1e-6)
            self.assertAlmostEqual(seg_out['segment_mass'], 2.0, places=6)

        # Degenerate constant-V frame keeps 1 anchor token instead of pruning the entire frame.
        v_const = np.ones((3, 3, 8), dtype=np.float16)
        np.save(self.root / 'token_values/video-0.npy', v_const)
        flat_out = frame_query_attention(self.root, self.result, 0, 0, '0', 'kv:0',
                                         scope='frame', strategy='frame_info_nucleus')
        np.testing.assert_allclose(flat_out['pre_softmax'], [0.0, 0.0, 0.0], atol=1e-7)
        self.assertEqual(flat_out['pre_pruned'], [False, True, True])
        np.save(self.root / 'token_values/video-0.npy',
                values[0].permute(0, 2, 1, 3).reshape(3, 3, 8).numpy().astype(np.float16))

        for bad_strategy in ('summary', '', None, 1):
            with self.assertRaisesRegex(ValueError, 'strategy'):
                frame_query_attention(self.root, self.result, 0, 0, '0', 'all', strategy=bad_strategy)

        job = 'c' * 24
        (self.root / job).mkdir()
        for name in ('token_keys', 'token_values', 'frame_query_means', 'frame_query_vars'):
            (self.root / name).rename(self.root / job / name)
        (self.root / job / 'result.json').write_text(json.dumps(self.result))
        service = ObservationService.__new__(ObservationService)
        service.cache = self.root; service.similarity_lock = threading.Lock()
        handler = handler_for(service).__new__(handler_for(service))
        handler.send_json = Mock()
        handler.path = (f'/api/frame-query-attention/{job}'
                        '?segment=0&frame=1&layer=0&head=kv:0&scope=frame&strategy=frame_info_nucleus')
        handler.do_GET()
        route_out = handler.send_json.call_args.args[0]
        self.assertEqual(route_out['scoring_strategy'], 'frame_info_nucleus')
        self.assertEqual(route_out['pruning_rule'], 'scheffe')
        handler.path = f'/api/frame-query-attention/{job}?segment=0&frame=1&layer=0&strategy=invalid'
        handler.do_GET()
        self.assertEqual(handler.send_json.call_args.args[1], 404)


if __name__ == '__main__':
    unittest.main()
