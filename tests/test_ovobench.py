import csv
import glob
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from video_qa import base, run_eval
from video_qa.eval.eval_ovobench import score, score_response
from video_qa.hermes_ovobench_vqa import HermesOVOBenchVQA
from video_qa.infinipot_ovobench_vqa import InfiniPotOVOBenchVQA
from video_qa.livevlm_ovobench_vqa import LiveVLMOVOBenchVQA
from video_qa.mukv_ovobench_vqa import MuKVOVOBenchVQA
from video_qa.methods import get_method, validate_arguments
from video_qa.native_ovobench_vqa import NativeOVOBenchVQA
from video_qa.ovobench import build_prompt, group_videos, ovobench_prefix_length
from video_qa.rekv_ovobench_vqa import ReKVOVOBenchVQA
from video_qa.sampling import load_samples
from video_qa.streamkv_ovobench_vqa import StreamKVOVOBenchVQA
from video_qa.streamingtom_ovobench_vqa import StreamingTOMOVOBenchVQA
from video_qa.suprkv_ovobench_vqa import SuPrKVOVOBenchVQA


class OVOBenchTests(unittest.TestCase):
    def _sample_annotations(self):
        return [
            dict(
                id=0,
                task='EPM',
                video='Ego4D/clips/v1.mp4',
                realtime=3,
                question='Where was the cup?',
                answer='Table',
                options=['Floor', 'Table', 'Chair'],
                gt=1,
            ),
            dict(
                id=1,
                task='FPD',
                video='Ego4D/clips/v1.mp4',
                realtime=0.03,
                question='What will happen next?',
                answer='Open door',
                options=['Open door', 'Close door'],
                gt=0,
            ),
            dict(
                id=2,
                task='REC',
                video='Ego4D/clips/v1.mp4',
                activity='jumping',
                test_info=[
                    dict(realtime=4.2, count=2),
                    dict(realtime=2.0, count=1),
                ],
            ),
            dict(
                id=3,
                task='SSR',
                video='COIN/v2.mp4',
                test_info=[
                    dict(realtime=2.0, step='cut apples', type=1),
                    dict(realtime=1.5, step='wash apples', type=0),
                ],
            ),
            dict(
                id=4,
                task='CRR',
                video='MovieNet/v3.mp4',
                question='What color is the car?',
                test_info=[
                    dict(realtime=2.0, type=0),
                    dict(realtime=4.0, type=1),
                ],
            ),
        ]

    def test_group_videos_flattens_sorts_and_builds_reference_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'ovo_bench_new.json'
            path.write_text(json.dumps(self._sample_annotations()))
            samples = load_samples(path, dataset='ovobench')
            self.assertEqual(len(samples), 3)
            self.assertEqual([v['video_id'] for v in samples],
                             ['Ego4D/clips/v1.mp4', 'COIN/v2.mp4', 'MovieNet/v3.mp4'])

            first = samples[0]
            self.assertEqual(first['video_path'], str(root / 'src_videos/Ego4D/clips/v1.mp4'))
            # Sorted chronologically by realtime: FPD(0.03), REC(2.0), EPM(3), REC(4.2)
            self.assertEqual(
                [(q['id'], q['test_idx'], q['task'], q['realtime'], q['end_time'], q['ground_truth'])
                 for q in first['conversations']],
                [
                    (1, None, 'FPD', 0.03, 1.0, 'A'),
                    (2, 1, 'REC', 2.0, 2.0, '1'),
                    (0, None, 'EPM', 3.0, 3.0, 'B'),
                    (2, 0, 'REC', 4.2, 5.0, '2'),
                ],
            )
            self.assertEqual(first['conversations'][0]['chunk_path'], str(root / 'chunked_videos/1.mp4'))
            self.assertEqual(first['conversations'][1]['chunk_path'], str(root / 'chunked_videos/2_1.mp4'))
            self.assertIn('A. Open door; B. Close door;', first['conversations'][0]['prompt'])
            self.assertIn('How many times did they jumping?', first['conversations'][1]['prompt'])
            self.assertEqual(first['conversations'][1]['question'], 'How many times did they jumping?')

            second = samples[1]
            self.assertEqual(
                [(q['test_idx'], q['realtime'], q['end_time'], q['ground_truth'], q['question'])
                 for q in second['conversations']],
                [
                    (1, 1.5, 2.0, 'No', 'wash apples'),
                    (0, 2.0, 2.0, 'Yes', 'cut apples'),
                ],
            )
            self.assertIn('wash apples', second['conversations'][0]['prompt'])
            self.assertIn('What color is the car?', samples[2]['conversations'][0]['prompt'])

            limited = load_samples(path, max_samples=2, dataset='ovobench')
            self.assertEqual(len(limited), 2)

    def test_streaming_and_prompts_across_all_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'ovo_bench_new.json'
            path.write_text(json.dumps(self._sample_annotations()))
            video, = load_samples(path, max_samples=1, dataset='ovobench')
            src_file = Path(video['video_path'])
            src_file.parent.mkdir(parents=True)
            # Save a 6-frame 1-FPS NPY array so every worker can read real frames directly.
            video_npy = src_file.with_suffix('.npy')
            np.save(video_npy, np.broadcast_to(
                np.arange(6, dtype=np.uint8)[:, None, None, None], (6, 2, 2, 3)))
            video['video_path'] = str(video_npy)

            for cls in (NativeOVOBenchVQA, ReKVOVOBenchVQA, SuPrKVOVOBenchVQA,
                        StreamKVOVOBenchVQA, InfiniPotOVOBenchVQA, StreamingTOMOVOBenchVQA,
                        LiveVLMOVOBenchVQA, MuKVOVOBenchVQA, HermesOVOBenchVQA):
                with self.subTest(worker=cls.__name__):
                    runtime = Mock()
                    runtime.config = SimpleNamespace(max_frames_num=32)
                    runtime.video_loading_options = dict(frame_factor=1, resize=False)
                    runtime.memory_stats.return_value = {}
                    runtime.get_prompt.side_effect = lambda text: text
                    runtime.question_answering.side_effect = ['A', '1', 'B', 'Count is 2.']
                    worker = cls([video], root, 1, runtime, num_chunks=1, chunk_idx=0)
                    worker.analyze_a_video(video)

                    calls = runtime.question_answering.call_args_list
                    self.assertEqual(len(calls), 4)
                    self.assertEqual([c.kwargs['max_new_tokens'] for c in calls], [16, 16, 16, 16])
                    self.assertIn('Options:\nA. Open door; B. Close door;', calls[0].args[0]['prompt'])
                    self.assertEqual(calls[0].args[0]['question'], 'What will happen next?')
                    self.assertIn('How many times did they jumping?', calls[1].args[0]['prompt'])

                    if cls is InfiniPotOVOBenchVQA:
                        # Cutoffs are [1.0, 2.0, 3.0, 5.0] -> 4 distinct prefixes.
                        self.assertEqual(runtime.set_video.call_count, 4)
                    elif cls is StreamKVOVOBenchVQA:
                        prefixes = [c.args[0][:, 0, 0, 0].tolist()
                                    for c in runtime.encode_video.call_args_list]
                        self.assertEqual(prefixes, [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3, 4]])
                    elif cls is ReKVOVOBenchVQA:
                        frames = [c.args[0].flatten()[0].item()
                                  for c in runtime.encode_video.call_args_list]
                        self.assertEqual(frames, [0, 1, 2, 3, 4])
                        self.assertEqual(runtime.clear_cache.call_count, 1)
                    else:
                        frames = [int(c.args[0].flat[0]) for c in runtime.append_frame.call_args_list]
                        self.assertEqual(frames, [0, 1, 2, 3, 4])
                        self.assertEqual(runtime.reset.call_count, 1)

                    self.assertEqual([r['qa_acc'] for r in worker.records], [100.0, 100.0, 100.0, 100.0])
                    self.assertEqual([r['task'] for r in worker.records], ['FPD', 'REC', 'EPM', 'REC'])

    def test_early_cutoff_at_half_fps_still_sees_first_frame(self):
        self.assertEqual(ovobench_prefix_length(1.0, 0.5), 1)
        self.assertEqual(ovobench_prefix_length(0.0, 1.0), 0)
        self.assertEqual(ovobench_prefix_length(5.0, 0.5), 2)
        with self.assertRaises(ValueError):
            ovobench_prefix_length(-1.0, 1.0)

    def test_chunked_video_fallback_when_source_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chunk_dir = root / 'chunked_videos'
            chunk_dir.mkdir()
            c0 = chunk_dir / '0.npy'
            c1 = chunk_dir / '1.npy'
            np.save(c0, np.broadcast_to(np.arange(3, dtype=np.uint8)[:, None, None, None], (3, 2, 2, 3)))
            np.save(c1, np.broadcast_to(np.arange(2, dtype=np.uint8)[:, None, None, None], (2, 2, 2, 3)))
            video = dict(
                video_id='Ego4D/clips/missing.mp4',
                video_path=str(root / 'src_videos/Ego4D/clips/missing.mp4'),
                conversations=[
                    dict(id=1, test_idx=None, category='realtime', task='FPD', realtime=1.0,
                         end_time=1.0, question='q1', prompt='p1', choices=['a', 'b'],
                         ground_truth='A', chunk_path=str(c1)),
                    dict(id=0, test_idx=None, category='backward', task='EPM', realtime=3.0,
                         end_time=3.0, question='q0', prompt='p0', choices=['a', 'b'],
                         ground_truth='B', chunk_path=str(c0)),
                ],
            )
            for cls in (NativeOVOBenchVQA, StreamKVOVOBenchVQA, InfiniPotOVOBenchVQA):
                with self.subTest(worker=cls.__name__):
                    runtime = Mock()
                    runtime.config = SimpleNamespace(max_frames_num=32)
                    runtime.video_loading_options = dict(frame_factor=1, resize=False)
                    runtime.get_prompt.side_effect = lambda text: text
                    runtime.question_answering.side_effect = ['A', 'B']
                    worker = cls([video], root, 1, runtime, num_chunks=1, chunk_idx=0)
                    worker.analyze_a_video(video)
                    if cls is NativeOVOBenchVQA:
                        self.assertEqual(runtime.reset.call_count, 2)
                        self.assertEqual([int(c.args[0].flat[0]) for c in runtime.append_frame.call_args_list],
                                         [0, 1, 0, 1, 2])
                    elif cls is StreamKVOVOBenchVQA:
                        self.assertEqual([c.args[0][:, 0, 0, 0].tolist()
                                          for c in runtime.encode_video.call_args_list],
                                         [[0, 1], [0, 1, 2]])
                    else:
                        self.assertEqual(runtime.set_video.call_count, 2)
                    self.assertEqual([r['qa_acc'] for r in worker.records], [100.0, 100.0])

    def test_scoring_rules_and_reference_parity(self):
        self.assertEqual(score_response('EPM', 'The answer is B.', 'B'), 1)
        self.assertEqual(score_response('EPM', '', 'B'), 0)
        self.assertEqual(score_response('EPM', None, 'B'), 0)
        self.assertEqual(score_response('REC', 'They performed it 12 times.', '12'), 1)
        self.assertEqual(score_response('REC', '1 or 2', '1'), 0)
        self.assertEqual(score_response('REC', 'none', '0'), 0)
        self.assertEqual(score_response('SSR', 'Y', 'Yes'), 1)
        self.assertEqual(score_response('SSR', 'N', 'No'), 1)
        self.assertEqual(score_response('SSR', 'Yes, currently doing it.', 'Yes'), 1)
        self.assertEqual(score_response('CRR', 'No, not enough info.', 'No'), 1)
        self.assertEqual(score_response('CRR', 'yes', 'Yes'), 0)

        # Partial subset (only 2 categories present) must not crash.
        partial = score([
            dict(task='EPM', ground_truth='A', pred_answer='A'),
            dict(task='EPM', ground_truth='B', pred_answer='C'),
            dict(task='REC', ground_truth='3', pred_answer='3'),
        ])
        self.assertAlmostEqual(partial['categories']['backward']['accuracy'], 50.0)
        self.assertAlmostEqual(partial['categories']['forward']['accuracy'], 100.0)
        self.assertAlmostEqual(partial['ovobench_accuracy'], 75.0)
        self.assertEqual(score([])['ovobench_accuracy'], 0.0)

        # Verify exact parity with official OVO-Bench reference results when present.
        repo_root = Path(__file__).resolve().parents[1]
        ref_dir = repo_root / 'OVO-Bench/results/LLaVA_OneVision'
        if ref_dir.exists():
            rows = []
            for file_path in sorted(glob.glob(str(ref_dir / '*.json'))):
                payload = json.loads(Path(file_path).read_text())
                for key in ('backward', 'realtime'):
                    for entry in payload[key]:
                        rows.append(dict(task=entry['task'], ground_truth=entry['ground_truth'],
                                         pred_answer=entry['response']))
                for entry in payload['forward']:
                    for info in entry['test_info']:
                        gt = str(info['count']) if entry['task'] == 'REC' else ('Yes' if info['type'] == 1 else 'No')
                        rows.append(dict(task=entry['task'], ground_truth=gt, pred_answer=info['response']))
            report = score(rows)
            self.assertAlmostEqual(report['categories']['backward']['accuracy'], 43.71, places=2)
            self.assertAlmostEqual(report['categories']['realtime']['accuracy'], 64.02, places=2)
            self.assertAlmostEqual(report['categories']['forward']['accuracy'], 50.50, places=2)
            self.assertAlmostEqual(report['ovobench_accuracy'], 52.74, places=2)

    def test_real_annotation_manifest_if_available(self):
        repo_root = Path(__file__).resolve().parents[1]
        anno_path = repo_root / 'OVO-Bench/data/ovo_bench_new.json'
        if not anno_path.exists():
            self.skipTest('OVO-Bench annotations not present')
        samples = load_samples(anno_path, dataset='ovobench')
        self.assertEqual(len(samples), 644)
        self.assertEqual(sum(len(v['conversations']) for v in samples), 3035)
        for video in samples:
            ends = [q['end_time'] for q in video['conversations']]
            self.assertEqual(ends, sorted(ends))
            self.assertTrue(all(q['question'].strip() for q in video['conversations']))

    def test_launcher_resume_defaults_and_score_only(self):
        for method in ('native', 'rekv', 'suprkv', 'streamkv', 'infinipot', 'streamingtom', 'livevlm', 'mukv', 'hermes'):
            args = run_eval.build_parser().parse_args(['--method', method, '--dataset', 'ovobench'])
            validate_arguments(args, get_method(method))
            if method in ('native', 'infinipot'):
                self.assertEqual(args.max_new_tokens, 16)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            anno_path = root / 'ovo_bench_new.json'
            anno_path.write_text(json.dumps([
                dict(id=0, task='EPM', video='v.npy', realtime=1, question='Q1?',
                     options=['x', 'y'], gt=1),
                dict(id=1, task='CRR', video='v.npy', question='Q2?',
                     test_info=[dict(realtime=2, type=1)]),
            ]))
            video_file = root / 'src_videos/v.npy'
            video_file.parent.mkdir(parents=True)
            np.save(video_file, np.zeros((4, 2, 2, 3), dtype=np.uint8))

            report = root / 'ovobench_metrics.json'
            report.write_text('stale')
            method, runtime = get_method('native'), Mock()
            runtime.get_prompt.side_effect = lambda text: text
            runtime.question_answering.side_effect = ['B', RuntimeError('interrupted')]

            def launch(command, devices, token):
                base.work(NativeOVOBenchVQA, method='native', argv=[*command[3:], '--progress-token', token])

            route = (str(anno_path), 'ovobench', 'ovobench')
            with patch.dict(run_eval.DATASETS, ovobench=route), \
                    patch.object(method, 'result_dir', return_value=directory), \
                    patch.object(method, 'load', return_value=(runtime, None)), \
                    patch.object(run_eval, 'run_workers', side_effect=launch):
                args = ['--dataset', 'ovobench', '--method', 'native']
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    run_eval.main(args)
                self.assertFalse(report.exists())
                runtime.question_answering.side_effect = ['No']
                run_eval.main([*args, '--resume'])

            with (root / 'results.csv').open(newline='') as predictions:
                rows = list(csv.DictReader(predictions))
            self.assertEqual([(r['task'], r['pred_answer']) for r in rows], [('EPM', 'B'), ('CRR', 'No')])
            metrics = json.loads(report.read_text())
            self.assertAlmostEqual(metrics['ovobench_accuracy'], 50.0)

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(get_method('rekv'), 'result_dir', return_value=directory), \
                patch.object(run_eval, 'load_samples', side_effect=AssertionError):
            with (Path(directory) / 'results.csv').open('w', newline='') as target:
                writer = csv.DictWriter(target, ('task', 'ground_truth', 'pred_answer'))
                writer.writeheader()
                writer.writerow(dict(task='EPM', ground_truth='B', pred_answer='B'))
                writer.writerow(dict(task='OCR', ground_truth='A', pred_answer='A'))
                writer.writerow(dict(task='SSR', ground_truth='Yes', pred_answer='Y'))
            run_eval.main(['--dataset', 'ovobench', '--only_eval'])
            metrics = json.loads((Path(directory) / 'ovobench_metrics.json').read_text())
            self.assertAlmostEqual(metrics['ovobench_accuracy'], 100.0)


if __name__ == '__main__':
    unittest.main()
