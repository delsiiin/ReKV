"""StreamingBench annotation, polling, archive, and scoring contracts."""
import csv
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from video_qa import run_eval
from video_qa.eval.eval_proactive import score
from video_qa.hermes_proactive_vqa import HermesProactiveVQA
from video_qa.infinipot_proactive_vqa import InfiniPotProactiveVQA
from video_qa.native_proactive_vqa import NativeProactiveVQA
from video_qa.rekv_proactive_vqa import ReKVProactiveVQA
from video_qa.sampling import load_samples, local_video_path
from video_qa.streamkv_proactive_vqa import StreamKVProactiveVQA
from video_qa.livevlm_proactive_vqa import LiveVLMProactiveVQA
from video_qa.mukv_proactive_vqa import MuKVProactiveVQA
from video_qa.streamingtom_proactive_vqa import StreamingTOMProactiveVQA
from video_qa.streamkv_stream_vqa import StreamKVStreamVQA
from video_qa.suprkv_proactive_vqa import SuPrKVProactiveVQA


class StreamingBenchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.video = self.root / 'frames.npy'
        np.save(self.video, np.broadcast_to(np.arange(5, dtype=np.uint8)[:, None, None, None],
                                           (5, 2, 2, 3)))

    def test_manifests_and_score_only_dispatch(self):
        for task, count in [('omni', 1500), ('real', 2495), ('sqa', 250), ('proactive', 250)]:
            dataset = 'streamingbench_' + task
            path, mode, scorer = run_eval.DATASETS[dataset]
            samples = load_samples(Path(__file__).resolve().parents[1] / path)
            self.assertEqual(sum(len(v['conversations']) for v in samples), count)
            self.assertEqual(len({v['video_id'] for v in samples}), len(samples))
            for video in samples:
                ends = [q['end_time'] for q in video['conversations']]
                self.assertEqual(ends, sorted(ends))
            self.assertEqual((mode, scorer), ('proactive', 'proactive') if task == 'proactive'
                             else ('stream', 'multiple_choice'))
            with patch.object(run_eval, 'load_samples', side_effect=AssertionError), \
                    patch.object(run_eval, 'exec') as execute:
                run_eval.main(['--method', 'streamkv', '--dataset', dataset, '--only_eval'])
                self.assertIn(f'eval_{scorer}.py', execute.call_args.args[0])

    def test_archive_is_local_to_each_worker_and_cleaned_on_failure(self):
        archive = self.root / 'Real-Time Visual Understanding_1-50.zip'
        with zipfile.ZipFile(archive, 'w') as output:
            output.write(self.video, 'sample_1/video.npy')
        sample = dict(video_path=str(self.root / 'missing.npy'), video_archive=str(archive),
                      video_member='sample_1/video.npy')
        with self.assertRaisesRegex(RuntimeError, 'inference failed'):
            with local_video_path(sample) as first, local_video_path(sample) as second:
                self.assertNotEqual(first, second)
                np.testing.assert_array_equal(np.load(first), np.load(self.video))
                raise RuntimeError('inference failed')
        self.assertFalse(Path(first).exists())
        self.assertFalse(Path(second).exists())
        sample.update(video_path=str(self.video), video_archive='unused')
        with local_video_path(sample) as existing:
            self.assertEqual(existing, str(self.video))

    def test_mc_early_cutoff_and_duplicate_option_text(self):
        runtime = Mock()
        runtime.question_answering.return_value = 'C)'
        question = dict(question='which?', end_time=1, answer='same',
                        choices=['same', 'different', 'same'], correct_choice='C')
        video = dict(video_id='v', video_path=str(self.video), conversations=[question])
        worker = StreamKVStreamVQA([video], self.root, .5, runtime)
        worker.analyze_a_video(video)
        self.assertEqual(runtime.encode_video.call_args.args[0][:, 0, 0, 0].tolist(), [0])
        self.assertEqual(worker.records[0]['qa_acc'], 100)

    def test_proactive_prefixes_and_misses_with_all_workers(self):
        questions = [
            dict(question='signal', ground_truth_output='007', ground_truth_time=1,
                 start_time=1, end_time=3, task_type='Proactive Output'),
            dict(question='absent', ground_truth_output='B', ground_truth_time=4,
                 start_time=3, end_time=7),
        ]
        sample = dict(video_id='v', video_path=str(self.video), conversations=questions)
        for worker in (StreamKVProactiveVQA, ReKVProactiveVQA, NativeProactiveVQA,
                       SuPrKVProactiveVQA, InfiniPotProactiveVQA, StreamingTOMProactiveVQA,
                       LiveVLMProactiveVQA, MuKVProactiveVQA, HermesProactiveVQA):
            with self.subTest(worker=worker):
                runtime = Mock()
                runtime.config = SimpleNamespace(max_frames_num=32)
                runtime.memory_stats.return_value = {}
                runtime.video_loading_options = dict(frame_factor=1, resize=False)
                runtime.MAX_GEN_TOKENS = 300
                runtime.question_answering.side_effect = ['no', 'no', 'Yes.', '007', 'no', 'no']
                flow = worker([sample], self.root, 1, runtime, num_chunks=1, chunk_idx=0)
                flow.analyze()
                calls = runtime.question_answering.call_args_list
                self.assertEqual([c.kwargs['max_new_tokens'] for c in calls], [8, 8, 8, 32, 8, 8])
                self.assertIn('Is it the right time to output "007"?', calls[0].args[0]['question'])
                self.assertIn('Question: signal\n', calls[3].args[0]['question'])
                if worker is StreamKVProactiveVQA:
                    clips = [c.args[0][:, 0, 0, 0].tolist() for c in runtime.encode_video.call_args_list]
                    self.assertEqual(clips, [[1], [1, 2], [1, 2, 3], [1, 2, 3], [3], [3, 4]])
                if worker is InfiniPotProactiveVQA:
                    self.assertEqual(runtime.MAX_GEN_TOKENS, 300)
                    self.assertEqual(runtime.set_video.call_args.args[0][:, 0, 0, 0].tolist(), [3, 4])
                self.assertEqual([r['answered_time'] for r in flow.records], [3, None])
                self.assertEqual([r['n_polls'] for r in flow.records], [3, 2])
                with (self.root / '1_0.csv').open(newline='') as results:
                    self.assertEqual(score(csv.DictReader(results)), (2, 1, 1, 1))

    def test_score_requires_trigger_time_and_exact_target_text(self):
        rows = [dict(gt_time='2', gt_output='007', answered_time=t, final_answer=a)
                for t, a in [('0', 'code 007'), ('4', '7'), ('4.01', '007'), ('', '007')]]
        self.assertEqual(score(rows), (4, 3, 2, 1))


if __name__ == '__main__':
    unittest.main()
