from video_qa.base import work
from video_qa.livevlm_vqa import LiveVLMLifecycle
from video_qa.odvbench_vqa import ODVBenchVQA


class LiveVLMODVBenchVQA(LiveVLMLifecycle, ODVBenchVQA):
    """Encode an independent visible window for each ODVBench question."""


if __name__ == '__main__':
    work(LiveVLMODVBenchVQA, method='livevlm')
