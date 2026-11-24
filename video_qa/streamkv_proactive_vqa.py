import numpy as np
import torch

from video_qa.base import work
from video_qa.proactive_vqa import ProactiveVQA


class StreamKVProactiveVQA(ProactiveVQA):
    def encode_clip(self, clip):
        self.qa_model.clear_cache()
        self.qa_model.encode_init_prompt()
        self.qa_model.encode_video(torch.from_numpy(np.stack([frame for _, frame in clip])))


if __name__ == '__main__':
    work(StreamKVProactiveVQA, method='streamkv')
