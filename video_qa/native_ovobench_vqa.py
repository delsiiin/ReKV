from video_qa.base import work
from video_qa.methods.lifecycle import NativeLifecycle
from video_qa.ovobench_vqa import OVOBenchVQA


class NativeOVOBenchVQA(NativeLifecycle, OVOBenchVQA):
    """Answer OVO-Bench queries with the native model over visible video prefixes."""


if __name__ == '__main__':
    work(NativeOVOBenchVQA, method='native')
