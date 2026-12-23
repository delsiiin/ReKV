import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from video_qa import base, run_eval
from video_qa.eval.eval_odvbench import extract_choice, score
from video_qa.hermes_odvbench_vqa import HermesODVBenchVQA
from video_qa.infinipot_odvbench_vqa import InfiniPotODVBenchVQA
from video_qa.livevlm_odvbench_vqa import LiveVLMODVBenchVQA
from video_qa.mukv_odvbench_vqa import MuKVODVBenchVQA
from video_qa.methods import get_method, validate_arguments
from video_qa.native_odvbench_vqa import NativeODVBenchVQA
from video_qa.odvbench import clip_indices
from video_qa.rekv_odvbench_vqa import ReKVODVBenchVQA
from video_qa.sampling import load_samples
from video_qa.streamkv_odvbench_vqa import StreamKVODVBenchVQA
from video_qa.streamingtom_odvbench_vqa import StreamingTOMODVBenchVQA
from video_qa.suprkv_odvbench_vqa import SuPrKVODVBenchVQA


class ODVBenchTests(unittest.TestCase):
    def test_independent_clips_and_prompt_on_all_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'ODVbench.json'
            base = dict(video='TS_Retrieval/test_video/one.mp4', task='static', subtask='perception',
                        question='Which sign?', candidates=['Stop', 'Yield'], answer='Yield')
            path.write_text(json.dumps([dict(base, start=2, end=7),
                                        dict(base, video='TR_Analysis/other.mp4', start=0, end=6),
                                        dict(base, start=0, end=1, subsubtask='sign')]))
            video, = load_samples(path, 1, dataset='odvbench')
            self.assertEqual(video['video_archive'], str(root / 'TS_Retrieval.zip'))
            self.assertEqual(video['video_member'], 'test_video/one.mp4')
            self.assertEqual(video['video_path'], str(root / base['video']))
            self.assertEqual([q['question_id'] for q in video['conversations']], [0, 2])

            reader = MagicMock()
            reader.__len__.return_value = 100
            reader.get_avg_fps.return_value = 10.
            pixels = np.arange(100, dtype=np.uint8)[:, None, None, None].repeat(3, axis=3)
            reader.__getitem__.side_effect = lambda i: Mock(asnumpy=lambda: pixels[i])
            reader.get_batch.side_effect = lambda ii: Mock(asnumpy=lambda: pixels[ii])
            for cls in (NativeODVBenchVQA, ReKVODVBenchVQA, SuPrKVODVBenchVQA,
                        StreamKVODVBenchVQA, InfiniPotODVBenchVQA, StreamingTOMODVBenchVQA,
                        LiveVLMODVBenchVQA, MuKVODVBenchVQA, HermesODVBenchVQA):
                with self.subTest(worker=cls.__name__), patch('video_qa.odvbench_vqa.VideoReader',
                                                            return_value=reader):
                    runtime = Mock()
                    runtime.config = SimpleNamespace(max_frames_num=32)
                    runtime.video_loading_options = dict(frame_factor=1, resize=False)
                    runtime.memory_stats.return_value = {}
                    runtime.get_prompt.side_effect = lambda text: text
                    runtime.question_answering.side_effect = ['The answer is\n(b).', '']
                    worker = cls([video], root, 1, runtime, num_chunks=1, chunk_idx=0)
                    # Bypass archive staging for this synthetic reader.
                    worker.analyze_a_video(video)
                    expected = [[23, 31, 40, 48, 56, 65], [0, 3, 5, 8]]
                    if cls is InfiniPotODVBenchVQA:
                        clips = [c.args[0][:, 0, 0, 0].tolist() for c in runtime.set_video.call_args_list]
                    elif cls is StreamKVODVBenchVQA:
                        clips = [c.args[0][:, 0, 0, 0].tolist() for c in runtime.encode_video.call_args_list]
                    else:
                        if cls is ReKVODVBenchVQA:
                            frames = [c.args[0].flatten()[0].item() for c in runtime.encode_video.call_args_list]
                            self.assertEqual(runtime.clear_cache.call_count, 2)
                        else:
                            frames = [int(c.args[0].flat[0]) for c in runtime.append_frame.call_args_list]
                            self.assertEqual(runtime.reset.call_count, 2)
                        clips = [frames[:6], frames[6:]]
                    self.assertEqual(clips, expected)
                    call = runtime.question_answering.call_args_list[0]
                    self.assertEqual(call.kwargs['max_new_tokens'], 16)
                    self.assertIn('6 frames sampled from the past 4.2 seconds', call.args[0]['prompt'])
                    self.assertTrue(call.args[0]['prompt'].endswith(
                        "Which sign?\nA. Stop\nB. Yield\nAnswer with the option's letter from the given choices directly."))
                    self.assertEqual([r['qa_acc'] for r in worker.records], [100., 0.])
                    self.assertEqual(worker.records[0]['pred_answer'], 'The answer is\n(b).')
                    self.assertEqual(worker.records[1]['subsubtask'], 'sign')

    def test_clip_clamping_cap_and_short_window(self):
        self.assertEqual(clip_indices(100, 10., 7., 12., 1).tolist(), [73, 80, 87, 94])
        self.assertEqual(clip_indices(100, 10., 0., .1, 1).tolist(), [0])
        self.assertEqual(len(clip_indices(1000, 10., 0., 20., .5)), 11)
        self.assertEqual(len(clip_indices(1000, 10., 0., 20., 2, max_frames=8)), 8)
        with self.assertRaises(ValueError):
            clip_indices(100, 10., 2., 1., 1)

    def test_launcher_resumes_at_next_question_and_replaces_old_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'ODVbench.json'
            (root / 'TS_Retrieval').mkdir()
            (root / 'TS_Retrieval/v.mp4').touch()
            doc = dict(video='TS_Retrieval/v.mp4', task='static', subtask='memory',
                       question='Which?', candidates=['x', 'y'], answer='y', start=0)
            path.write_text(json.dumps([dict(doc, end=5), dict(doc, end=1)]))
            report = root / 'odvbench_metrics.json'
            report.write_text('previous run')
            method, runtime, reader = get_method('native'), Mock(), MagicMock()
            reader.__len__.return_value = 100
            reader.get_avg_fps.return_value = 10.
            runtime.question_answering.side_effect = ['B', RuntimeError('interrupted')]

            def launch(command, devices, token):
                base.work(NativeODVBenchVQA, method='native', argv=[*command[3:], '--progress-token', token])

            route = (str(path), 'odvbench', 'odvbench')
            with patch.dict(run_eval.DATASETS, odvbench=route), \
                    patch.object(method, 'result_dir', return_value=directory), \
                    patch.object(method, 'load', return_value=(runtime, None)), \
                    patch.object(run_eval, 'run_workers', side_effect=launch), \
                    patch('video_qa.odvbench_vqa.VideoReader', return_value=reader), \
                    patch.object(NativeODVBenchVQA, 'encode_window'):
                args = ['--dataset', 'odvbench', '--method', 'native']
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    run_eval.main(args)
                self.assertFalse(report.exists())
                runtime.question_answering.side_effect = ['A']
                run_eval.main([*args, '--resume'])
            with (root / 'results.csv').open(newline='') as predictions:
                self.assertEqual([(r['question_id'], r['pred_answer']) for r in csv.DictReader(predictions)],
                                 [('0', 'B'), ('1', 'A')])
            self.assertEqual(json.loads(report.read_text())['odvbench_accuracy'], 50.)

    def test_scores_match_reference_empty_and_weighted_groups(self):
        for raw, letter in [('b. description', 'B'), ('(B)', 'B'), ('option:\nd', 'D'),
                            ('E)', 'E'), ('B/C', 'B'), ('unknown', ''), ('Choice F', '')]:
            self.assertEqual(extract_choice(raw), letter)
        rows = [dict(task=task, subtask='perception', correct_choice=gt, pred_answer=answer)
                for task, gt, answer in [('static', 'B', '(B)'), ('static', 'A', ''),
                                         ('dynamic', 'C', 'unknown'), ('events', '', 'A')]]
        rows[0]['subsubtask'] = 'sign'
        report = score(rows)
        self.assertEqual((report['answered'], report['correct'], report['odvbench_accuracy']), (3, 1, 50.))
        self.assertEqual(report['tasks']['static']['subsubtasks']['sign']['accuracy'], 100.)
        self.assertEqual(score([])['odvbench_accuracy'], 0.)

    def test_defaults_and_score_only(self):
        for method in ('native', 'rekv', 'suprkv', 'streamkv', 'infinipot', 'streamingtom', 'livevlm', 'mukv', 'hermes'):
            args = run_eval.build_parser().parse_args(['--method', method, '--dataset', 'odvbench'])
            validate_arguments(args, get_method(method))
            self.assertEqual(args.sample_fps, 1.)
            if method in ('native', 'infinipot'):
                self.assertEqual(args.max_new_tokens, 16)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(get_method('rekv'), 'result_dir', return_value=directory), \
                patch.object(run_eval, 'load_samples', side_effect=AssertionError):
            with (Path(directory) / 'results.csv').open('w', newline='') as target:
                writer = csv.DictWriter(target, ('task', 'subtask', 'correct_choice', 'pred_answer'))
                writer.writeheader()
                writer.writerow(dict(task='events', subtask='risk', correct_choice='B', pred_answer='(b)'))
            run_eval.main(['--dataset', 'odvbench', '--only_eval'])
            report = json.loads((Path(directory) / 'odvbench_metrics.json').read_text())
            self.assertEqual(report['odvbench_accuracy'], 100.)


if __name__ == '__main__':
    unittest.main()
