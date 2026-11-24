from video_qa.base import work
from video_qa.methods.lifecycle import ReKVLifecycle
from video_qa.proactive_vqa import ProactiveVQA


class ReKVProactiveVQA(ReKVLifecycle, ProactiveVQA):
    """Poll each visible clip using the ReKV video lifecycle."""


if __name__ == '__main__':
    work(ReKVProactiveVQA, method='rekv')
