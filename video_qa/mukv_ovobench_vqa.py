from video_qa.base import work
from video_qa.methods.lifecycle import MuKVLifecycle
from video_qa.ovobench_vqa import OVOBenchVQA


class MuKVOVOBenchVQA(MuKVLifecycle, OVOBenchVQA):
    # Pending frame batches flush at each question cutoff, so resume must replay those boundaries.
    replay_answer_prefix = True


if __name__ == '__main__':
    work(MuKVOVOBenchVQA, method='mukv')
