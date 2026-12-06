"""Method-neutral QA prompts, records, dataset partitioning and worker setup."""
import warnings
import random
import os
import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import logging
import logzero
from logzero import logger

from video_qa.sampling import sampling_rate, load_samples, local_video_path, nonnegative_int, sampled_frames, split_samples
from video_qa.eval_progress import chunk_writer, pending_samples
from video_qa.model_paths import MODEL_PATHS
from video_qa.methods import get_method, validate_arguments


class BaseVQA:
    dataset = None
    replay_answer_prefix = False
    save_video_stats = False

    def __init__(self, anno, save_dir, sample_fps,
                 qa_model, qa_processor=None,
                 num_chunks=None, chunk_idx=None,
                 record_metadata=None) -> None:
        
        self.sample_fps = sample_fps

        self.qa_model = qa_model
        self.qa_processor = qa_processor

        self.record_metadata = dict(record_metadata or {})
        self.num_chunks = num_chunks
        self.chunk_idx = chunk_idx
        if num_chunks is not None:
            anno = self.get_chunk(anno, num_chunks, chunk_idx)
        self.anno = anno
        self.eval_grounding = 'temporal_windows' in anno[0]['conversations'][0]

        self.progress = None
        self._replay_count = 0
        self.save_dir = save_dir
        self.choice_letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        self.record = {tuple(self.record_metadata.values()): []}

    @property
    def records(self):
        return self.record[tuple(self.record_metadata.values())]

    def split_list(self, lst, n):
        return split_samples(lst, n)

    def get_chunk(self, lst, n, k):
        chunks = self.split_list(lst, n)
        return chunks[k]

    def load_video(self, video_path):
        frames = [frame for _, frame in sampled_frames(video_path, self.sample_fps)]
        if not frames:
            raise ValueError(f'Video has no sampled frames: {video_path}')
        video = np.stack(frames)
        logger.debug(f'video shape: {video.shape}')
        return video
    
    def format_mcqa_prompt(self, question, candidates):
        assert len(question) > 0, f"Q: {question}"

        formatted_choices = "\n".join(["(" + self.choice_letters[i] + ") " + candidate for i, candidate in enumerate(candidates)])
        formatted_question = f"Question: {question}\nOptions:\n{formatted_choices}\nOnly give the best option."

        return {
            "question": f"{question}",
            "formatted_question": formatted_question,
            "prompt": self.qa_model.get_prompt(formatted_question, mc=True)
        }

    def extract_characters_regex(self, s):
        s = s.strip()
        if not s:
            return ''
        if ")" in s:
            index = s.index(")")
            pred = s[index - 1 : index]
            return pred
        else:
            return s[0]

    def video_open_qa(self, question, max_new_tokens=1024, **generation_options):
        inputs = {'question': question, 'prompt': self.qa_model.get_prompt(question)}
        answer = self.qa_model.question_answering(inputs, max_new_tokens=max_new_tokens, **generation_options)
        return {'pred_answer': answer.replace('\n', '')}

    def video_close_qa(self, question, candidates, correct_choice, **generation_options):
        inputs = self.format_mcqa_prompt(question, candidates)
        answer = self.qa_model.question_answering(inputs, max_new_tokens=16, **generation_options)
        letter = self.extract_characters_regex(answer)
        return {'pred_answer': answer.replace('\n', ''), 'pred_choice': letter,
                'acc': float(letter == correct_choice)}

    def record_answer(self, video_sample, sample, *, max_new_tokens=1024):
        question, answer = sample['question'], sample['answer']
        record = dict(video_id=video_sample['video_id'], question=question)
        if 'choices' in sample:
            choices = sample['choices']
            # Existing benchmark convention when the ground truth is private.
            if answer is None:
                answer = choices[0]
            # Some StreamingBench options repeat the same text under different letters.
            correct = sample.get('correct_choice') or self.choice_letters[choices.index(answer)]
            result = self.video_close_qa(question, choices, correct)
            record.update(choices=choices, answer=answer, correct_choice=correct,
                          pred_answer=result['pred_answer'], pred_choice=result['pred_choice'],
                          qa_acc=result['acc'] * 100)
        else:
            result = self.video_open_qa(question, max_new_tokens=max_new_tokens)
            record.update(answer=answer, pred_answer=result['pred_answer'])
        if 'question_type' in sample:
            record['task'] = sample['question_type']
        self.save_answer(record)

    def save_answer(self, record):
        if self.progress is None:
            self.records.append(record)
            return
        self._questions_left -= 1
        if self._replay_count:
            self._replay_count -= 1
            return
        row = {**record, **self.record_metadata}
        if self._questions_left or not self.save_video_stats:
            self.progress.append(row)
        else:
            # Commit the last answer and any end-of-video statistics together.
            self._last_answer = row

    def analyze_a_video(self, video_sample):
        raise NotImplementedError

    def analyze(self, debug=False):
        video_annos = self.anno[:1] if debug else self.anno
        for video_sample in tqdm(video_annos):
            logger.debug(f'video_id: {video_sample["video_id"]}')
            with local_video_path(video_sample) as path:
                self._last_answer = None
                self._questions_left = len(video_sample['conversations'])
                stats = self.analyze_a_video(dict(video_sample, video_path=path))
                if self.progress is not None:
                    if self._questions_left:
                        raise RuntimeError('Worker did not produce one answer per question')
                    if self._last_answer is not None:
                        self.progress.append(self._last_answer, stats)

        if self.progress is not None:
            return

        final_df = pd.DataFrame(self.records)
        for name, value in self.record_metadata.items():
            final_df[name] = value
        final_df.to_csv(f'{self.save_dir}/{self.num_chunks}_{self.chunk_idx}.csv', index=False)


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes'):
        return True
    elif value.lower() in ('false', '0', 'no'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def build_parser(method='rekv'):
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_fps", '--sample-fps', type=sampling_rate,
                        default=get_method(method).default_sample_fps)
    parser.add_argument("--num_chunks", '--num-chunks', type=int, default=1)
    parser.add_argument("--max_samples", '--max-samples', type=nonnegative_int, default=0,
                        help="Maximum video samples before chunking; 0 uses the full dataset.")
    parser.add_argument("--chunk_idx", '--chunk-idx', type=int, default=0)
    parser.add_argument("--save_dir", '--save-dir', type=str, required=True)
    parser.add_argument("--anno_path", '--anno-path', type=str, required=True)
    parser.add_argument("--progress-token", help=argparse.SUPPRESS)
    parser.add_argument("--model", choices=MODEL_PATHS, default="llava_ov_7b")
    parser.add_argument("--debug", type=str2bool, nargs='?', const=True, default=False)
    get_method(method).add_arguments(parser)
    return parser


def work(QA_CLASS, method='rekv', argv=None):
    logging.set_verbosity_error()
    parser = build_parser(method)
    parser.set_defaults(dataset=QA_CLASS.dataset, sample_fps=None)
    args = parser.parse_args(argv)
    implementation = get_method(method)
    try:
        validate_arguments(args, implementation)
    except ValueError as error:
        parser.error(str(error))

    if not args.debug:
        logzero.loglevel(logging.INFO)
        warnings.filterwarnings('ignore')

    os.makedirs(args.save_dir, exist_ok=True)

    # fix random seed
    random.seed(2024)
    logger.info('seed: 2024')

    # Select globally before chunking, and validate before loading the model.
    anno = load_samples(args.anno_path, args.max_samples, dataset=args.dataset)
    if not 1 <= args.num_chunks <= len(anno):
        parser.error("num_chunks must be between 1 and the number of selected samples")
    if not 0 <= args.chunk_idx < args.num_chunks:
        parser.error("chunk_idx must be between 0 and num_chunks - 1")

    with chunk_writer(args.save_dir, args.chunk_idx, args.progress_token) as progress:
        if progress is not None:
            chunk = split_samples(anno, args.num_chunks)[args.chunk_idx]
            pending, replay_count = pending_samples(chunk[:1] if args.debug else chunk, progress.position,
                                                   replay_prefix=QA_CLASS.replay_answer_prefix)
            logger.info(f'Chunk {args.chunk_idx}: {progress.position} saved answers, {len(pending)} videos pending')
            if not pending:
                return

        videoqa_model, videoqa_processor = implementation.load(args)
        try:
            analyzer = QA_CLASS(
                anno=anno,
                sample_fps=args.sample_fps,
                qa_model=videoqa_model,
                qa_processor=videoqa_processor,
                num_chunks=args.num_chunks,
                chunk_idx=args.chunk_idx,
                save_dir=args.save_dir,
                **implementation.analyzer_kwargs(args),
            )
            if progress is not None:
                analyzer.anno = pending
                analyzer.progress = progress
                analyzer._replay_count = replay_count
            analyzer.analyze(debug=args.debug)
        finally:
            implementation.close(videoqa_model)
