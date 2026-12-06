from video_qa.base import work
from video_qa.proactive_vqa import ProactiveVQA
from video_qa.methods.lifecycle import StreamingTOMLifecycle


class StreamingTOMProactiveVQA(StreamingTOMLifecycle, ProactiveVQA):
    """Use an independent StreamingTOM memory for each visible clip."""


if __name__ == '__main__':
    work(StreamingTOMProactiveVQA, method='streamingtom')
