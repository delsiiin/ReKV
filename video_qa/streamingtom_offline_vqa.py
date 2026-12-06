"""Offline StreamingTOM with the reference duration-based uniform sampler."""
import math
from pathlib import Path

import numpy as np

from video_qa.base import work
from video_qa.flows import OfflineVQA
from video_qa.methods.lifecycle import StreamingTOMLifecycle


class StreamingTOMOfflineVQA(StreamingTOMLifecycle, OfflineVQA):
    dataset = 'offline'

    def frame_source(self, video_sample):
        path = video_sample['video_path']
        if Path(path).suffix == '.npy':
            video = np.load(path, mmap_mode='r')
            fps = 1.
        else:
            from decord import VideoReader, cpu
            video = VideoReader(path, ctx=cpu(0), num_threads=1)
            fps = video.get_avg_fps()
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Source video FPS must be finite and positive')
        duration = len(video) / fps
        rate = self.sample_fps
        if rate == 'auto':
            rate = 0.2 if duration > 1800 else 0.5
        count = min(len(video), max(1, math.ceil(duration * rate)))
        for index in np.linspace(0, len(video) - 1, count, dtype=int):
            frame = video[int(index)]
            yield index / fps, frame.asnumpy() if hasattr(frame, 'asnumpy') else frame


if __name__ == '__main__':
    work(StreamingTOMOfflineVQA, method='streamingtom')
