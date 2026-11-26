"""StreamingBench Proactive Output polling shared by the method workers."""
import math
from contextlib import closing

import torch

from video_qa.flows import VideoFlow
from video_qa.sampling import sampled_frames


# Same prompt for trigger and content queries as in the StreamKV reference.
PROMPT_TEMPLATE_PROACTIVE = '''You are an advanced image question-answering AI assistant. You have been provided with images and a question related to the images. Your task is to carefully analyze the images and provide the answer to the question. You need to carefully confirm whether the images content meet the conditions of the question, and then output the correct content.

Question: {}

The answer is:
'''


class ProactiveVQA(VideoFlow):
    def encode_clip(self, clip):
        self.start_video()
        for timestamp, frame in clip:
            self.consume_frame(frame, timestamp)
        self.finish_encoding()

    def ask_on_clip(self, clip, question, max_new_tokens):
        # Trigger and content each start a fresh inference on the same visible clip.
        self.encode_clip(clip)
        prompt = PROMPT_TEMPLATE_PROACTIVE.format(question)
        return self.video_open_qa(prompt, max_new_tokens=max_new_tokens)['pred_answer']

    def poll_question(self, path, sample):
        start, end = float(sample['start_time']), float(sample['end_time'])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError(f'Invalid proactive window [{start}, {end}] for {path}')
        first, last = int(start * self.sample_fps), int(end * self.sample_fps)
        question, target = sample['question'], sample['ground_truth_output']
        trigger = f'{question} Is it the right time to output "{target}"? You can only answer yes or no.'
        clip = []
        answered_time, answer = None, ''
        with closing(sampled_frames(path, self.sample_fps, start_index=first, stop_index=last + 1)) as frames:
            for index, entry in enumerate(frames, first):
                clip.append(entry)
                if 'yes' in self.ask_on_clip(clip, trigger, 8).strip().lower():
                    answer = self.ask_on_clip(clip, question, 32)
                    answered_time = index / self.sample_fps
                    break
        return dict(question=question, gt_output=target, gt_time=sample['ground_truth_time'],
                    start_time=start, end_time=end, triggered=answered_time is not None,
                    answered_time=answered_time, final_answer=answer, n_polls=len(clip))

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        for sample in video_sample['conversations']:
            result = self.poll_question(video_sample['video_path'], sample)
            if 'task_type' in sample:
                result['task'] = sample['task_type']
            self.save_answer(dict(video_id=video_sample['video_id'], **result))
        return self.finish_video(video_sample)
