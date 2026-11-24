from video_qa.base import work
from video_qa.methods.lifecycle import NativeLifecycle
from video_qa.proactive_vqa import ProactiveVQA


class NativeProactiveVQA(NativeLifecycle, ProactiveVQA):
    """Poll each visible clip using the Native video lifecycle."""


if __name__ == '__main__':
    work(NativeProactiveVQA, method='native')
