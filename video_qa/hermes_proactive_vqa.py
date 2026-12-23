from video_qa.base import work
from video_qa.methods.lifecycle import HermesLifecycle
from video_qa.proactive_vqa import ProactiveVQA


class HermesProactiveVQA(HermesLifecycle, ProactiveVQA):
    """Encode the visible clip with HERMES for each proactive poll."""


if __name__ == '__main__':
    work(HermesProactiveVQA, method='hermes')
