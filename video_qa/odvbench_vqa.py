"""Evaluate each ODVBench question on its independently sampled video window."""
from string import ascii_uppercase

import torch
from decord import VideoReader, cpu

from video_qa.eval.eval_odvbench import extract_choice
from video_qa.flows import VideoFlow
from video_qa.odvbench import clip_indices, question_prompt


class ODVBenchVQA(VideoFlow):
    dataset = 'odvbench'
    max_clip_frames = 2048

    def encode_window(self, reader, indices, fps):
        self.start_video()
        for index in indices:
            self.consume_frame(reader[int(index)].asnumpy(), float(index / fps))
        self.finish_encoding()

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        reader = VideoReader(video_sample['video_path'], ctx=cpu(0), num_threads=1)
        fps = reader.get_avg_fps()
        for doc in video_sample['conversations']:
            start, end = doc.get('start'), doc.get('end')
            indices = clip_indices(len(reader), fps, start, end, self.sample_fps, self.max_clip_frames)
            self.encode_window(reader, indices, fps)
            prompt = question_prompt(doc, indices, fps)
            inputs = dict(question=doc['question'], formatted_question=prompt,
                          prompt=self.qa_model.get_prompt(prompt))
            prediction = self.qa_model.question_answering(inputs, max_new_tokens=16)
            choices, answer = doc['candidates'], doc['answer']
            correct = ascii_uppercase[choices.index(answer)] if answer in choices else ''
            letter = extract_choice(prediction)
            record = dict(video_id=video_sample['video_id'], question_id=doc['question_id'],
                          start_time=start, end_time=end, task=doc['task'], subtask=doc['subtask'],
                          question=doc['question'], choices=choices, answer=answer,
                          correct_choice=correct, pred_answer=prediction, pred_choice=letter,
                          qa_acc=100. * bool(correct and letter == correct))
            if 'subsubtask' in doc:
                record['subsubtask'] = doc['subsubtask']
            self.save_answer(record)
        return self.finish_video(video_sample)
