import math

import torch

from video_qa.base import work
from video_qa.ovobench import ovobench_prefix_length
from video_qa.ovobench_vqa import OVOBenchVQA
from video_qa.streamkv_sampling import StreamKVVideoSource


class StreamKVOVOBenchVQA(StreamKVVideoSource, OVOBenchVQA):
    """Reuse StreamKV archives for OVO-Bench queries sharing a visible prefix."""

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        questions = video_sample['conversations']
        if self.use_chunked_clips(video_sample):
            try:
                for sample in questions:
                    clip = torch.from_numpy(self.load_video(sample['chunk_path']))
                    self.qa_model.clear_cache()
                    self.qa_model.encode_init_prompt()
                    self.qa_model.encode_video(clip)
                    self.answer_question(video_sample, sample)
            finally:
                self.qa_model.clear_cache()
            return self.finish_video(video_sample)

        cutoffs = [float(sample.get('end_time', math.nan)) for sample in questions]
        if any(not math.isfinite(t) or t < 0 for t in cutoffs) or any(
                earlier > later for earlier, later in zip(cutoffs, cutoffs[1:])):
            raise ValueError(
                f"Question end_time must be finite, nonnegative and chronological: {video_sample['video_id']}"
            )
        video = torch.from_numpy(self.load_video(video_sample['video_path']))
        encoded_frames = None
        try:
            for sample, cutoff in zip(questions, cutoffs):
                prefix = video[:ovobench_prefix_length(cutoff, self.sample_fps)]
                if encoded_frames != len(prefix):
                    self.qa_model.clear_cache()
                    self.qa_model.encode_init_prompt()
                    self.qa_model.encode_video(prefix)
                    encoded_frames = len(prefix)
                self.answer_question(video_sample, sample)
        finally:
            self.qa_model.clear_cache()
        return self.finish_video(video_sample)


if __name__ == '__main__':
    work(StreamKVOVOBenchVQA, method='streamkv')
