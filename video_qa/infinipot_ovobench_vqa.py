import math

import torch

from model.infinipot.video import load_video
from video_qa.base import work
from video_qa.ovobench_vqa import OVOBenchVQA


class InfiniPotOVOBenchVQA(OVOBenchVQA):
    """Evaluate OVO-Bench prefixes (or pre-chunked clips) with InfiniPot-V."""

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        questions = video_sample['conversations']
        options = getattr(self.qa_model, 'video_loading_options', {})
        if self.use_chunked_clips(video_sample):
            self.qa_model.reset()
            try:
                for sample in questions:
                    self.qa_model.set_video(load_video(
                        sample['chunk_path'], sample_fps=self.sample_fps,
                        max_frames=self.qa_model.config.max_frames_num, end_time=None,
                        **options))
                    self.answer_question(video_sample, sample)
            finally:
                self.qa_model.reset()
            return self.finish_video(video_sample)

        cutoffs = [float(sample.get('end_time', math.nan)) for sample in questions]
        if any(not math.isfinite(t) or t < 0 for t in cutoffs) or any(
                earlier > later for earlier, later in zip(cutoffs, cutoffs[1:])):
            raise ValueError(
                f"Question end_time must be finite, nonnegative and chronological: {video_sample['video_id']}"
            )
        self.qa_model.reset()
        previous_cutoff = object()
        try:
            for sample, cutoff in zip(questions, cutoffs):
                if cutoff != previous_cutoff:
                    self.qa_model.set_video(load_video(
                        video_sample['video_path'], sample_fps=self.sample_fps,
                        max_frames=self.qa_model.config.max_frames_num, end_time=cutoff,
                        **options))
                    previous_cutoff = cutoff
                self.answer_question(video_sample, sample)
        finally:
            self.qa_model.reset()
        return self.finish_video(video_sample)


if __name__ == '__main__':
    work(InfiniPotOVOBenchVQA, method='infinipot')
