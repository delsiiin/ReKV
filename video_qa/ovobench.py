"""Adapt the released OVO-Bench JSON annotations and prompt templates."""
import math
from pathlib import Path

from video_qa.eval.eval_ovobench import (
    BACKWARD_TASKS,
    CATEGORIES,
    FORWARD_TASKS,
    REAL_TIME_TASKS,
    TASK_CATEGORY,
)

# Prompt templates preserved verbatim from OVO-Bench/constant.py.
BR_PROMPT_TEMPLATE = """
Question: {}
Options:
{}

Respond only with the letter corresponding to your chosen option (e.g., A, B, C). 
Do not include any additional text or explanation in your response.
"""

REC_PROMPT_TEMPLATE = """
You're watching a video in which people may perform a certain type of action repetively. 
The person performing this kind of action are referred to as 'they' in the following statement.
You're task is to count how many times have different people in the video perform this kind of action in total.
One complete motion counts as one. 
Now, answer the following question: {}
Provide your answer as a single number (e.g., 0, 1, 2, 3…) indicating the total count.
Do not include any additional text or explanation in your response.
"""

SSR_PROMPT_TEMPLATE = """
You're watching a tutorial video which contain a sequential of steps. 
The following is one step from the whole procedures: 
{}
Your task is to determine if the man or woman in the video is currently performing this step.
Answer only with “Yes” or “No”.
Do not include any additional text or explanation in your response.
"""

CRR_PROMPT_TEMPLATE = """
You're responsible of answering questions based on the video content. 
The following question are relevant to the latest frames, i.e. the end of the video.
{}
Decide whether existing visual content, especially latest frames, i.e. frames that near the end of the video, provide enough information for answering the question.
Answer only with “Yes” or “No”.
Do not include any additional text or explanation in your response.
"""


def build_prompt(task, *, question=None, options=None, activity=None, step=None):
    """Build the reference OVO-Bench prompt for any of the 12 tasks."""
    if task in BACKWARD_TASKS or task in REAL_TIME_TASKS:
        if not question or not options:
            raise ValueError(f'Task {task} requires question and options')
        formatted_options = '; '.join(f'{chr(65 + i)}. {option}' for i, option in enumerate(options)) + ';'
        return BR_PROMPT_TEMPLATE.format(question, formatted_options)
    if task == 'REC':
        if not activity:
            raise ValueError('REC task requires activity')
        return REC_PROMPT_TEMPLATE.format(f'How many times did they {activity}?')
    if task == 'SSR':
        if not step:
            raise ValueError('SSR task requires step')
        return SSR_PROMPT_TEMPLATE.format(step)
    if task == 'CRR':
        if not question:
            raise ValueError('CRR task requires question')
        return CRR_PROMPT_TEMPLATE.format(question)
    raise ValueError(f'Unknown OVO-Bench task: {task}')


def ovobench_prefix_length(end_time, rate):
    """Number of sampled frames visible up to end_time (at least 1 when end_time > 0)."""
    scaled = float(end_time) * float(rate)
    if not math.isfinite(scaled) or scaled < 0:
        raise ValueError(f'Invalid OVO-Bench prefix cutoff: end_time={end_time}, rate={rate}')
    minimum = 1 if scaled > 0 else 0
    return max(minimum, int(scaled))


def _resolve_video_path(root, video):
    src_path = root / 'src_videos' / video
    direct_path = root / video
    if src_path.exists() or not direct_path.exists():
        return str(src_path)
    return str(direct_path)


def _validate_realtime(value, item_id):
    realtime = float(value)
    if not math.isfinite(realtime) or realtime < 0:
        raise ValueError(f'Invalid OVO-Bench realtime {value!r} for item {item_id}')
    return realtime


def group_videos(documents, root):
    """Flatten OVO-Bench annotations into chronological per-video streaming records."""
    root = Path(root)
    videos = {}
    order = 0
    for doc in documents:
        task = doc['task']
        category = TASK_CATEGORY.get(task)
        if category is None:
            raise ValueError(f'Unknown OVO-Bench task: {task}')
        video = doc['video']
        item_id = doc['id']
        if video not in videos:
            videos[video] = dict(
                video_id=video,
                video_path=_resolve_video_path(root, video),
                conversations=[],
            )
        if category in ('backward', 'realtime'):
            realtime = _validate_realtime(doc['realtime'], item_id)
            options = list(doc['options'])
            gt_index = int(doc['gt'])
            if not 0 <= gt_index < len(options):
                raise ValueError(f'Invalid gt index {gt_index} for OVO-Bench item {item_id}')
            question = doc['question']
            prompt = build_prompt(task, question=question, options=options)
            chunk_path = str(root / 'chunked_videos' / f'{item_id}.mp4')
            videos[video]['conversations'].append((
                realtime,
                order,
                dict(
                    id=item_id,
                    test_idx=None,
                    category=category,
                    task=task,
                    realtime=realtime,
                    end_time=float(math.ceil(realtime)),
                    question=question,
                    prompt=prompt,
                    choices=options,
                    ground_truth=chr(65 + gt_index),
                    chunk_path=chunk_path,
                ),
            ))
            order += 1
        else:
            for test_idx, info in enumerate(doc['test_info']):
                realtime = _validate_realtime(info['realtime'], f'{item_id}_{test_idx}')
                if task == 'REC':
                    activity = doc['activity']
                    question = f'How many times did they {activity}?'
                    prompt = build_prompt(task, activity=activity)
                    ground_truth = str(info['count'])
                elif task == 'SSR':
                    step = info['step']
                    question = step
                    prompt = build_prompt(task, step=step)
                    if info['type'] not in (0, 1):
                        raise ValueError(f'Invalid SSR type {info["type"]!r} for item {item_id}_{test_idx}')
                    ground_truth = 'Yes' if info['type'] == 1 else 'No'
                else:  # CRR
                    question = doc['question']
                    prompt = build_prompt(task, question=question)
                    if info['type'] not in (0, 1):
                        raise ValueError(f'Invalid CRR type {info["type"]!r} for item {item_id}_{test_idx}')
                    ground_truth = 'Yes' if info['type'] == 1 else 'No'
                chunk_path = str(root / 'chunked_videos' / f'{item_id}_{test_idx}.mp4')
                videos[video]['conversations'].append((
                    realtime,
                    order,
                    dict(
                        id=item_id,
                        test_idx=test_idx,
                        category=category,
                        task=task,
                        realtime=realtime,
                        end_time=float(math.ceil(realtime)),
                        question=question,
                        prompt=prompt,
                        ground_truth=ground_truth,
                        chunk_path=chunk_path,
                    ),
                ))
                order += 1

    grouped = []
    for entry in videos.values():
        entry['conversations'].sort(key=lambda item: (item[0], item[1]))
        entry['conversations'] = [item[2] for item in entry['conversations']]
        grouped.append(entry)
    return grouped
