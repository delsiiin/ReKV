import numpy as np
import torch

from model.infinipot.video import frame_indices, resize_video
from video_qa.base import work
from video_qa.proactive_vqa import ProactiveVQA


class InfiniPotProactiveVQA(ProactiveVQA):
    def encode_clip(self, clip):
        runtime = self.qa_model
        options = getattr(runtime, 'video_loading_options', {})
        indices = frame_indices(len(clip), self.sample_fps, self.sample_fps,
                                runtime.config.max_frames_num, options.get('frame_factor', 2))
        frames = np.stack([clip[i][1] for i in indices.tolist()])
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)
        runtime.set_video(resize_video(video) if options.get('resize', True) else video)

    def video_open_qa(self, question, max_new_tokens):
        # InfiniPot reads its generation limit from the runtime in both decoding paths.
        previous_limit = self.qa_model.MAX_GEN_TOKENS
        try:
            self.qa_model.MAX_GEN_TOKENS = min(previous_limit, max_new_tokens)
            return super().video_open_qa(question, max_new_tokens)
        finally:
            self.qa_model.MAX_GEN_TOKENS = previous_limit


if __name__ == '__main__':
    work(InfiniPotProactiveVQA, method='infinipot')
