from video_qa.base import work
from video_qa.flows import StreamVQA
from video_qa.methods.lifecycle import StreamingTOMLifecycle


class StreamingTOMStreamVQA(StreamingTOMLifecycle, StreamVQA):
    # Replaying earlier question boundaries restores the same partial prefill batches.
    replay_answer_prefix = True


if __name__ == '__main__':
    work(StreamingTOMStreamVQA, method='streamingtom')
