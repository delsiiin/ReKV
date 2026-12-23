from video_qa.base import work
from video_qa.flows import OfflineVQA
from video_qa.methods.lifecycle import MuKVLifecycle


class MuKVOfflineVQA(MuKVLifecycle, OfflineVQA):
    """Offline MuKV evaluation over the full sampled video."""


if __name__ == '__main__':
    work(MuKVOfflineVQA, method='mukv')
