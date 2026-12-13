from video_qa.base import work
from video_qa.methods.lifecycle import ReKVLifecycle
from video_qa.ovobench_vqa import OVOBenchVQA


class ReKVOVOBenchVQA(ReKVLifecycle, OVOBenchVQA):
    """Stream OVO-Bench videos incrementally into ReKV's retrievable KV cache."""


if __name__ == '__main__':
    work(ReKVOVOBenchVQA, method='rekv')
