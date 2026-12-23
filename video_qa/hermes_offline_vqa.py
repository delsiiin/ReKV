from video_qa.base import work
from video_qa.flows import OfflineVQA
from video_qa.methods.lifecycle import HermesLifecycle


class HermesOfflineVQA(HermesLifecycle, OfflineVQA):
    """Offline HERMES evaluation over the full sampled video."""

    dataset = 'offline'


if __name__ == '__main__':
    work(HermesOfflineVQA, method='hermes')
