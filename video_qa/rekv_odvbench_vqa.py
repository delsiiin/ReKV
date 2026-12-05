from video_qa.base import work
from video_qa.methods.lifecycle import ReKVLifecycle
from video_qa.odvbench_vqa import ODVBenchVQA


class ReKVODVBenchVQA(ReKVLifecycle, ODVBenchVQA):
    """Build a fresh ReKV cache for each ODVBench clip."""


if __name__ == '__main__':
    work(ReKVODVBenchVQA, method='rekv')
