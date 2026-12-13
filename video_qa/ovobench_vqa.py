"""Shared OVO-Bench streaming evaluation with optional pre-chunked clip fallback."""
import math
from itertools import islice
from pathlib import Path

import torch

from video_qa.eval.eval_ovobench import score_response
from video_qa.flows import StreamVQA
from video_qa.ovobench import ovobench_prefix_length


class OVOBenchVQA(StreamVQA):
    dataset = 'ovobench'
    max_new_tokens = 16

    def use_chunked_clips(self, video_sample):
        if Path(video_sample['video_path']).exists():
            return False
        chunks = [sample.get('chunk_path') for sample in video_sample['conversations']]
        return bool(chunks) and all(path and Path(path).exists() for path in chunks)

    def encode_chunk(self, video_sample, sample):
        self.start_video()
        frames, _ = self.stream_source(dict(video_sample, video_path=sample['chunk_path']))
        try:
            count = 0
            for timestamp, frame in frames:
                self.consume_frame(frame, timestamp)
                count += 1
                del frame
            if not count:
                raise ValueError(f"Video has no sampled frames: {sample['chunk_path']}")
            self.finish_encoding()
        finally:
            frames.close()

    def answer_question(self, video_sample, sample):
        prompt = sample['prompt']
        inputs = dict(
            question=sample['question'],
            formatted_question=prompt,
            prompt=self.qa_model.get_prompt(prompt),
        )
        prediction = self.qa_model.question_answering(inputs, max_new_tokens=self.max_new_tokens)
        score = score_response(sample['task'], prediction, sample['ground_truth'])
        record = dict(
            video_id=video_sample['video_id'],
            question_id=sample['id'],
            test_idx='' if sample['test_idx'] is None else sample['test_idx'],
            category=sample['category'],
            task=sample['task'],
            realtime=sample['realtime'],
            end_time=sample['end_time'],
            question=sample['question'],
            choices=sample.get('choices', ''),
            ground_truth=sample['ground_truth'],
            pred_answer=prediction,
            qa_acc=100.0 * score,
        )
        self.save_answer(record)

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        questions = video_sample['conversations']
        if self.use_chunked_clips(video_sample):
            for sample in questions:
                self.encode_chunk(video_sample, sample)
                self.answer_question(video_sample, sample)
            return self.finish_video(video_sample)

        cutoffs = [float(sample.get('end_time', math.nan)) for sample in questions]
        if any(not math.isfinite(t) or t < 0 for t in cutoffs) or any(
                earlier > later for earlier, later in zip(cutoffs, cutoffs[1:])):
            raise ValueError(
                f"Question end_time must be finite, nonnegative and chronological: {video_sample['video_id']}"
            )
        self.start_video()
        frames, rate = self.stream_source(video_sample)
        try:
            count = 0
            for sample, cutoff in zip(questions, cutoffs):
                end_index = ovobench_prefix_length(cutoff, rate)
                for timestamp, frame in islice(frames, max(0, end_index - count)):
                    self.consume_frame(frame, timestamp)
                    count += 1
                    del frame
                self.answer_question(video_sample, sample)
            self.finish_encoding()
        finally:
            frames.close()
        return self.finish_video(video_sample)
