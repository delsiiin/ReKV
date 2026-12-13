"""Dataset selection and video frame sampling for evaluation workers."""
import argparse
import json
import math
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path


def sampling_rate(value):
    return 'auto' if value == 'auto' else float(value)


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def load_samples(anno_path, max_samples=0, *, dataset=None):
    """Select the first max_samples video records; zero means all records."""
    if max_samples < 0:
        raise ValueError("max_samples must be nonnegative")
    with open(anno_path) as annotation_file:
        samples = json.load(annotation_file)
    if dataset == 'odvbench':
        from video_qa.odvbench import group_videos
        samples = group_videos(samples, Path(anno_path).parent)
    elif dataset == 'ovobench':
        from video_qa.ovobench import group_videos
        samples = group_videos(samples, Path(anno_path).parent)
    return samples[:max_samples] if max_samples else samples


def split_samples(samples, num_chunks):
    """Split records into exactly num_chunks nonempty, contiguous chunks."""
    if not 1 <= num_chunks <= len(samples):
        raise ValueError("num_chunks must be between 1 and the number of selected samples")
    size, remainder = divmod(len(samples), num_chunks)
    chunks = []
    start = 0
    for index in range(num_chunks):
        end = start + size + (index < remainder)
        chunks.append(samples[start:end])
        start = end
    return chunks


def stream_prefix_length(sample, scaled_end_time):
    # Early StreamingBench MC questions can precede the second sample. The
    # frame at time zero is already visible and gives retrieval a visual block.
    minimum = 1 if 'choices' in sample and scaled_end_time > 0 else 0
    return max(minimum, int(scaled_end_time))


@contextmanager
def local_video_path(sample):
    """Use an unpacked video when available, otherwise stage one ZIP member per worker."""
    path = sample['video_path']
    if 'video_archive' not in sample or Path(path).exists():
        yield path
        return
    member = sample['video_member']
    with tempfile.TemporaryDirectory() as directory:
        local_path = Path(directory) / Path(member).name
        with zipfile.ZipFile(sample['video_archive']) as archive, archive.open(member) as source:
            with local_path.open('wb') as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
        yield str(local_path)


def sampled_frames(path, fps=1., *, start_index=0, stop_index=None):
    """Yield timestamped frames selected by the original ReKV sampling rules.

    NPY inputs are 1-FPS arrays sampled with linspace. Other videos use
    int(round(source_fps) / fps) as a fixed frame-index stride. Timestamps
    still refer to source indices, using the unrounded average video FPS.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be finite and positive')
    if str(path).endswith('.npy'):
        import numpy as np

        if fps > 1:
            raise ValueError('Pre-sampled NPY videos support at most 1 FPS')
        video = np.load(path, mmap_mode='r')
        indices = np.linspace(0, len(video) - 1, int(len(video) * fps), dtype=int)
        for index in indices[start_index:stop_index]:
            yield float(index), np.asarray(video[index]).copy()
    else:
        from decord import VideoReader, cpu

        video = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        native_fps = video.get_avg_fps()
        if not math.isfinite(native_fps) or native_fps <= 0:
            raise ValueError('Source video FPS must be finite and positive')
        stride = int(round(native_fps) / fps)
        if stride < 1:
            raise ValueError('Sample FPS produces a zero frame stride')
        for index in range(0, len(video), stride)[start_index:stop_index]:
            yield index/native_fps, video[index].asnumpy()
