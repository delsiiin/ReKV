"""Reference StreamingTOM configuration and worker dispatch."""
import math
from dataclasses import asdict, fields

from model.streamingtom.config import StreamingTOMConfig
from video_qa.datasets import DATASETS
from video_qa.model_paths import MODEL_PATHS
from .common import Method, add_option, boolean


def offline(dataset):
    return dataset == 'offline' or (dataset in DATASETS and DATASETS[dataset][1] == 'offline')


class StreamingTOMMethod(Method):
    name = 'streamingtom'
    default_sample_fps = 0.5
    defaults = asdict(StreamingTOMConfig())
    options = (*defaults, 'model_path', 'max_new_tokens')

    def default_fps_for(self, dataset):
        return 'auto' if offline(dataset) else self.default_sample_fps

    def config(self, args):
        return StreamingTOMConfig(**{key: getattr(args, key) for key in self.defaults
                                     if getattr(args, key, None) is not None})

    def add_arguments(self, parser):
        add_option(parser, '--cache_size', '--cache-size', type=int, default=None,
                   help='Persistent KV budget in FP16-equivalent tokens for StreamingTOM or tokens for LiveVLM.')
        for field in fields(StreamingTOMConfig):
            if field.name == 'cache_size':
                continue
            add_option(parser, '--' + field.name, '--' + field.name.replace('_', '-'),
                       type=boolean if field.type is bool else field.type, default=None)
        add_option(parser, '--model_path', '--model-path', default=None)
        add_option(parser, '--max_new_tokens', '--max-new-tokens', type=int, default=None)

    def validate(self, args):
        if args.model != 'llava_ov_7b':
            raise ValueError('streamingtom supports the reference llava_ov_7b preset')
        if args.sample_fps != 'auto' and (not math.isfinite(args.sample_fps) or args.sample_fps <= 0):
            raise ValueError('sample_fps must be finite and positive')
        if getattr(args, 'max_new_tokens', None) is not None and args.max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        self.config(args)

    def worker_arguments(self, args):
        # Forward explicit False and use the same effective settings for resume.
        values = {**asdict(self.config(args)), 'model_path': getattr(args, 'model_path', None),
                  'max_new_tokens': getattr(args, 'max_new_tokens', None)}
        return [part for key, value in values.items() if value is not None
                for part in ('--' + key, str(value))]

    def result_dir(self, args, dataset):
        c = self.config(args)
        setting = (f'ctr{c.ctr_retain_tokens}-{c.ctr_similarity_threshold}-{c.ctr_k}-{c.ctr_beta}'
                   f'_oqm{int(c.oqm_enable_quantization)}-{c.oqm_quantization_bits}'
                   f'_window{c.oqm_sliding_window_size}_budget{c.oqm_retrieval_max_tokens}'
                   f'_batch{c.streaming_encoder_batch_size}_full{int(c.streamingtom_use_full_prompt)}'
                   f'_gen{getattr(args, "max_new_tokens", None) or "default"}')
        if c.cache_size is not None:
            setting += f'_cache{c.cache_size}'
        return f'results/streamingtom/{args.model}/{dataset}/{setting}/fps_{args.sample_fps}'

    def load(self, args):
        import torch
        from model.streamingtom.runtime import StreamingTOMRuntime
        torch.manual_seed(1234)  # lmms-eval default for the DPC density tie breaker.
        runtime = StreamingTOMRuntime.load(args.model_path or MODEL_PATHS[args.model], self.config(args),
                                           args.max_new_tokens)
        return runtime, runtime.processor

    def analyzer_kwargs(self, args):
        settings = asdict(self.config(args))
        if settings['cache_size'] is None:
            del settings['cache_size']
        return dict(record_metadata={'method': self.name, **settings,
                                     'sample_fps': args.sample_fps, 'max_new_tokens': args.max_new_tokens})

    def close(self, model):
        model.close()
