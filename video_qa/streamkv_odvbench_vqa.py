import torch

from video_qa.base import work
from video_qa.odvbench_vqa import ODVBenchVQA


class StreamKVODVBenchVQA(ODVBenchVQA):
    def encode_window(self, reader, indices, fps):
        self.qa_model.clear_cache()
        self.qa_model.encode_init_prompt()
        self.qa_model.encode_video(torch.from_numpy(reader.get_batch(indices).asnumpy()))


if __name__ == '__main__':
    work(StreamKVODVBenchVQA, method='streamkv')
