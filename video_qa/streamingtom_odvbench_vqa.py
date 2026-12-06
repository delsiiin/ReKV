from video_qa.base import work
from video_qa.odvbench_vqa import ODVBenchVQA
from video_qa.methods.lifecycle import StreamingTOMLifecycle


class StreamingTOMODVBenchVQA(StreamingTOMLifecycle, ODVBenchVQA):
    """Use an independent StreamingTOM memory for each visible clip."""


if __name__ == '__main__':
    work(StreamingTOMODVBenchVQA, method='streamingtom')
