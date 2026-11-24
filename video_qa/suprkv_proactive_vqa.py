from video_qa.base import work
from video_qa.methods.lifecycle import SuPrKVLifecycle
from video_qa.proactive_vqa import ProactiveVQA


class SuPrKVProactiveVQA(SuPrKVLifecycle, ProactiveVQA):
    """Poll each visible clip using the SuPrKV video lifecycle."""


if __name__ == '__main__':
    work(SuPrKVProactiveVQA, method='suprkv')
