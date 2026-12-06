from video_qa.base import work
from video_qa.flows import OfflineVQA
from video_qa.livevlm_vqa import LiveVLMLifecycle, frame_source


class LiveVLMOfflineVQA(LiveVLMLifecycle, OfflineVQA):
    def frame_source(self, video_sample):
        frames, _ = frame_source(video_sample['video_path'], self.sample_fps)
        return frames


if __name__ == '__main__':
    work(LiveVLMOfflineVQA, method='livevlm')
