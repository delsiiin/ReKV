from video_qa.base import work
from video_qa.livevlm_vqa import LiveVLMLifecycle
from video_qa.proactive_vqa import ProactiveVQA


class LiveVLMProactiveVQA(LiveVLMLifecycle, ProactiveVQA):
    """Encode the benchmark's visible clip for each poll."""


if __name__ == '__main__':
    work(LiveVLMProactiveVQA, method='livevlm')
