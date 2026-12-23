from video_qa.base import work
from video_qa.methods.lifecycle import HermesLifecycle
from video_qa.ovobench_vqa import OVOBenchVQA


class HermesOVOBenchVQA(HermesLifecycle, OVOBenchVQA):
    # Pending chunks flush at cutoffs and prior answers condition predict_next_question().
    replay_answer_prefix = True


if __name__ == '__main__':
    work(HermesOVOBenchVQA, method='hermes')
