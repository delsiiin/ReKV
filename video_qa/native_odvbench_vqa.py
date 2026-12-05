from video_qa.base import work
from video_qa.methods.lifecycle import NativeLifecycle
from video_qa.odvbench_vqa import ODVBenchVQA


class NativeODVBenchVQA(NativeLifecycle, ODVBenchVQA):
    """Answer with the native model using the frames in the question window."""


if __name__ == '__main__':
    work(NativeODVBenchVQA, method='native')
