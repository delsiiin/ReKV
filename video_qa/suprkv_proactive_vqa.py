from video_qa.base import work
from video_qa.methods.lifecycle import SuPrKVLifecycle
from video_qa.proactive_vqa import ProactiveVQA


class SuPrKVProactiveVQA(SuPrKVLifecycle, ProactiveVQA):
    """Each proactive question starts with a fresh clip and retrieval history."""
    replay_answer_prefix = False


if __name__ == '__main__':
    work(SuPrKVProactiveVQA, method='suprkv')
