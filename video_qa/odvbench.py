"""Adapt the released ODVBench JSON and StreamForest's Decord clip sampler."""
import math
from string import ascii_uppercase


def group_videos(documents, root):
    videos = {}
    for index, doc in enumerate(documents):
        video = doc['video']
        if video not in videos:
            archive, member = video.split('/', 1)
            videos[video] = dict(video_id=video, video_path=str(root / video),
                                 video_archive=str(root / (archive + '.zip')),
                                 video_member=member, conversations=[])
        videos[video]['conversations'].append(dict(doc, question_id=index))
    return list(videos.values())


def clip_indices(total, fps, start, end, sample_fps, max_frames=2048):
    """StreamForest dynamic_fps1 with local_num_frames=1 and min_num_frames=4."""
    import numpy as np

    if not (math.isfinite(fps) and fps > 0 and math.isfinite(sample_fps) and sample_fps > 0):
        raise ValueError('Video and sampling FPS must be finite and positive')
    offset, length = 0, total
    if start is not None or end is not None:
        if start is None or end is None or not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f'Invalid ODVBench window [{start}, {end}]')
        start = max(0, start)
        end = min(end, total / fps - 0.1)
        offset, length = int(start * fps), int((end - start) * fps)
    if length < 1:
        raise ValueError(f'ODVBench window [{start}, {end}] contains no source frames')
    count = min(length, max_frames, max(4, int(length / fps * sample_fps + 1)))
    edges = np.linspace(0, length, count + 1).astype(int)
    return offset + (edges[:-1] + edges[1:] - 1) // 2


def question_prompt(doc, indices, fps):
    # short_online_v2 in StreamForest/scripts/eval/run_eval.sh uses rounded seconds.
    first, last = round(indices[0] / fps, 1), round(indices[-1] / fps, 1)
    timing = (f'The video contains {len(indices)} frames sampled from the past {last-first:.1f} '
              f'seconds ago ({first:.1f}s of the entire video) up to the present moment '
              f'({last:.1f}s of the entire video).')
    options = '\n'.join(f'{letter}. {text}' for letter, text in zip(ascii_uppercase, doc['candidates']))
    return (f"{timing} {doc['question']}\n{options}\n"
            "Answer with the option's letter from the given choices directly.")
