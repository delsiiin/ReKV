from video_qa.base import work
from video_qa.methods.lifecycle import SuPrKVLifecycle
from video_qa.ovobench_vqa import OVOBenchVQA


class SuPrKVOVOBenchVQA(SuPrKVLifecycle, OVOBenchVQA):
    """Stream OVO-Bench videos incrementally through SuPr-KV."""


if __name__ == '__main__':
    work(SuPrKVOVOBenchVQA, method='suprkv')
