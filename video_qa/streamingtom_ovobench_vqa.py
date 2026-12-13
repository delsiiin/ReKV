from video_qa.base import work
from video_qa.methods.lifecycle import StreamingTOMLifecycle
from video_qa.ovobench_vqa import OVOBenchVQA


class StreamingTOMOVOBenchVQA(StreamingTOMLifecycle, OVOBenchVQA):
    # Replaying earlier question boundaries restores the same partial prefill batches.
    replay_answer_prefix = True


if __name__ == '__main__':
    work(StreamingTOMOVOBenchVQA, method='streamingtom')
