from video_qa.base import work
from video_qa.livevlm_vqa import LiveVLMLifecycle, frame_source
from video_qa.ovobench_vqa import OVOBenchVQA


class LiveVLMOVOBenchVQA(LiveVLMLifecycle, OVOBenchVQA):
    # Pending clips flush at each question, so resume must replay those boundaries.
    replay_answer_prefix = True

    def stream_source(self, video_sample):
        return frame_source(video_sample['video_path'], self.sample_fps)


if __name__ == '__main__':
    work(LiveVLMOVOBenchVQA, method='livevlm')
