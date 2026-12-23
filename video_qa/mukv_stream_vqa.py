from video_qa.base import work
from video_qa.flows import StreamVQA
from video_qa.methods.lifecycle import MuKVLifecycle


class MuKVStreamVQA(MuKVLifecycle, StreamVQA):
    # Pending frame batches flush at each question cutoff, so resume must replay those boundaries.
    replay_answer_prefix = True


if __name__ == '__main__':
    work(MuKVStreamVQA, method='mukv')
