from video_qa.base import work
from video_qa.methods.lifecycle import MuKVLifecycle
from video_qa.odvbench_vqa import ODVBenchVQA


class MuKVODVBenchVQA(MuKVLifecycle, ODVBenchVQA):
    """Encode an independent MuKV multi-granularity archive for each ODVBench question window."""


if __name__ == '__main__':
    work(MuKVODVBenchVQA, method='mukv')
