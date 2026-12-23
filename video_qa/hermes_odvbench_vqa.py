from video_qa.base import work
from video_qa.methods.lifecycle import HermesLifecycle
from video_qa.odvbench_vqa import ODVBenchVQA


class HermesODVBenchVQA(HermesLifecycle, ODVBenchVQA):
    """Encode an independent HERMES hierarchical KV cache for each ODVBench question window."""


if __name__ == '__main__':
    work(HermesODVBenchVQA, method='hermes')
