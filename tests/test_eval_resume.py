"""Interrupt and resume the launcher using CPU workers without model weights."""
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from video_qa import base, run_eval
from video_qa.methods import get_method
from video_qa.native_proactive_vqa import NativeProactiveVQA
from video_qa.native_stream_vqa import NativeStreamVQA


class EvalResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.csv = self.root / 'results.csv'
        self.annotation = self.root / 'annotations.json'
        self.repeated = '问, "x"\nagain'
        samples = [
            dict(video_id='v', video_path='one', conversations=[
                dict(question=self.repeated, answer='a', end_time=1),
                dict(question=self.repeated, answer='b', end_time=3),
                dict(question='mc', choices=['a', 'b'], answer='b', question_type='choice', end_time=4)]),
            dict(video_id='v', video_path='two', conversations=[
                dict(question='other chunk', answer='c', end_time=2)])]
        self.annotation.write_text(json.dumps(samples))
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.method = get_method('native')
        stack.enter_context(patch.dict(run_eval.DATASETS, {'rvs_ego': (str(self.annotation), 'stream', 'open_ended')}))
        stack.enter_context(patch.object(self.method, 'result_dir', return_value=str(self.root)))
        self.scorer = stack.enter_context(patch.object(run_eval, 'score_results'))
        self.runtime = Mock()
        self.runtime.get_prompt.side_effect = lambda prompt, **kwargs: prompt
        self.load = stack.enter_context(patch.object(self.method, 'load', return_value=(self.runtime, None)))
        stack.enter_context(patch.object(NativeStreamVQA, 'frame_source',
                                        side_effect=lambda *_: ((i, i) for i in range(5))))
        self.workers = stack.enter_context(patch.object(run_eval, 'run_workers', side_effect=self.run_workers))

    def run_workers(self, command, devices, token):
        for index in reversed(range(len(devices))):
            base.work(NativeStreamVQA, method='native',
                      argv=[*command[3:], '--chunk_idx', str(index), '--progress-token', token])

    def run_eval(self, *extra):
        run_eval.main(['--method', 'native', '--dataset', 'rvs_ego', '--num_chunks', '2',
                       '--gpus', '0,1', *extra])

    def rows(self):
        with self.csv.open(encoding='utf-8', newline='') as output:
            return list(csv.DictReader(output))

    def interrupt(self):
        def answer(inputs, **opts):
            if self.runtime.question_answering.call_count == 3:
                self.assertEqual([row['question'] for row in self.rows()], ['other chunk', self.repeated])
                raise KeyboardInterrupt
            return inputs['question']

        self.runtime.question_answering.side_effect = answer
        with self.assertRaises(KeyboardInterrupt):
            self.run_eval()
        self.scorer.assert_not_called()

    def test_live_csv_and_resume_partial_video_and_completed_chunk(self):
        self.interrupt()
        with self.csv.open('ab') as file:
            file.write(b'"torn,unfinished')
        self.runtime.reset_mock()
        self.runtime.question_answering.side_effect = ['saved on resume', 'B)']
        self.run_eval('--resume', '--gpus', '3,4')
        self.assertEqual([call.args[0]['question'] for call in self.runtime.question_answering.call_args_list],
                         [self.repeated, 'mc'])
        self.assertEqual([call.args[1] for call in self.runtime.append_frame.call_args_list], list(range(4)))
        self.assertEqual(self.load.call_count, 3)  # Two workers initially, one unfinished worker on resume.
        rows = self.rows()
        self.assertEqual([r['question'] for r in rows], [self.repeated, self.repeated, 'mc', 'other chunk'])
        self.assertEqual([r['pred_answer'] for r in rows], [self.repeated.replace('\n', ''), 'saved on resume',
                                                           'B)', 'other chunk'])
        self.assertEqual(rows[2]['qa_acc'], '100.0')
        self.assertEqual(rows[2]['task'], 'choice')
        self.scorer.assert_called_once()
        cache = self.root / 'tmp'
        cache.mkdir()
        score = cache / 'v_0.json'
        score.write_text('cached')
        self.run_eval('--resume', '--gpus', '')
        self.assertEqual(self.workers.call_count, 2)
        self.assertEqual(score.read_text(), 'cached')
        self.assertEqual(self.rows(), rows)
        self.runtime.question_answering.side_effect = lambda *_a, **_kw: 'new'
        self.run_eval()
        self.assertFalse(score.exists())
        self.assertEqual([r['pred_answer'] for r in self.rows()], ['new'] * 4)

    def test_proactive_missed_trigger_is_a_completed_answer(self):
        samples = [dict(video_id='v', video_path='one', conversations=[
            dict(question=q, ground_truth_output='yes', ground_truth_time=1, start_time=0, end_time=1)
            for q in ['miss', 'hit']])]
        self.annotation.write_text(json.dumps(samples))

        def workers(command, devices, token):
            base.work(NativeProactiveVQA, method='native', argv=[*command[3:], '--progress-token', token])

        def result(q, time):
            return dict(question=q, gt_output='yes', gt_time=1, start_time=0, end_time=1,
                        triggered=time is not None, answered_time=time,
                        final_answer='yes' if time is not None else '', n_polls=1)

        with patch.dict(run_eval.DATASETS, {'rvs_ego': (str(self.annotation), 'proactive', 'proactive')}), \
                patch.object(run_eval, 'run_workers', side_effect=workers), \
                patch.object(NativeProactiveVQA, 'poll_question',
                             side_effect=[result('miss', None), KeyboardInterrupt, result('hit', 0)]) as poll:
            with self.assertRaises(KeyboardInterrupt):
                self.run_eval()
            self.assertEqual(self.rows()[0]['final_answer'], '')
            self.run_eval('--resume')
            self.assertEqual([c.args[1]['question'] for c in poll.call_args_list], ['miss', 'hit', 'hit'])
        self.assertEqual([r['answered_time'] for r in self.rows()], ['', '0'])

    def test_incomplete_scoring_and_incompatible_resumes_preserve_saved_answers(self):
        self.interrupt()
        saved = self.rows()
        for args in [('--only_eval',), ('--resume', '--num_chunks', '1'),
                     ('--resume', '--max_new_tokens', '8')]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.run_eval(*args)
        self.annotation.write_text(self.annotation.read_text().replace('other chunk', 'changed'))
        with self.assertRaises(SystemExit):
            self.run_eval('--resume')
        self.assertEqual(self.rows(), saved)
        self.assertEqual(self.workers.call_count, 1)
        self.scorer.assert_not_called()
