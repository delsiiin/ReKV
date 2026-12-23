from video_qa.base import work
from video_qa.methods.lifecycle import MuKVLifecycle
from video_qa.proactive_vqa import ProactiveVQA


class MuKVProactiveVQA(MuKVLifecycle, ProactiveVQA):
    """Encode the visible clip with MuKV for each proactive poll."""


if __name__ == '__main__':
    work(MuKVProactiveVQA, method='mukv')
