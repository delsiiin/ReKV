from video_qa.base import work
from video_qa.flows import StreamVQA
from video_qa.methods.lifecycle import HermesLifecycle


class HermesStreamVQA(HermesLifecycle, StreamVQA):
    # Pending chunks flush at cutoffs and prior answers condition predict_next_question().
    replay_answer_prefix = True


if __name__ == '__main__':
    work(HermesStreamVQA, method='hermes')
