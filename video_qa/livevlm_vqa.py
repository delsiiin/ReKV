"""LiveVLM's MLVU sampler and multiple-choice prompt."""
import math
from pathlib import Path

import numpy as np

from video_qa.methods.lifecycle import NativeLifecycle


def frame_source(path, sample_fps):
    if Path(path).suffix == '.npy':
        video = np.load(path, mmap_mode='r')
        fps = 1.
    else:
        from decord import VideoReader, cpu
        video = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        fps = video.get_avg_fps()
    if not math.isfinite(fps) or round(fps) < 1:
        raise ValueError('Source FPS must round to a positive integer')
    rate = 0.2 if len(video) > 1800 * round(fps) else sample_fps
    stride = int(round(fps) / rate)
    if stride < 1:
        raise ValueError('Sample FPS produces a zero frame stride')

    def frames():
        for index in range(0, len(video), stride):
            frame = video[index]
            yield index / fps, frame.asnumpy() if hasattr(frame, 'asnumpy') else frame

    return frames(), rate


class LiveVLMLifecycle(NativeLifecycle):
    def finish_encoding(self):
        self.qa_model.flush()

    def format_mcqa_prompt(self, question, candidates):
        options = []
        for letter, text in zip(self.choice_letters, candidates):
            options.append(text if text.startswith((f'{letter}.', f'({letter})', f'{letter})'))
                           else f'{letter}. {text}')
        formatted = f'Question: {question}\nOptions:\n' + '\n'.join(options) + '\n\nOnly give the best option.'
        return dict(question=question, formatted_question=formatted, prompt=self.qa_model.get_prompt(formatted, mc=True))

    def video_close_qa(self, question, candidates, correct_choice):
        inputs = self.format_mcqa_prompt(question, candidates)
        answer = self.qa_model.question_answering(inputs)
        # Upstream MLVU letter extraction, extended to the dataset's choice count.
        letters = self.choice_letters[:len(candidates)]
        first = answer[:1].upper()
        detail = answer[answer.index('answer is'):] if 'answer is ' in answer else answer
        letter = next((c for c in letters if f'{c}:' in detail or f'{c})' in detail),
                      first if first in letters else '')
        return dict(pred_answer=answer.replace('\n', ''), pred_choice=letter, acc=float(letter == correct_choice))
