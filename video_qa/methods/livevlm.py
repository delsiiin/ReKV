from dataclasses import asdict, fields
import math

from model.livevlm.config import LiveVLMConfig
from video_qa.model_paths import MODEL_PATHS
from .common import Method, add_option


class LiveVLMMethod(Method):
    name = 'livevlm'
    default_sample_fps = 0.5
    defaults = asdict(LiveVLMConfig())
    options = (*defaults, 'model_path', 'max_new_tokens')

    def config(self, args):
        return LiveVLMConfig(**{key: getattr(args, key) for key in self.defaults
                                if getattr(args, key, None) is not None})

    def add_arguments(self, parser):
        for field in fields(LiveVLMConfig):
            add_option(parser, '--' + field.name, '--' + field.name.replace('_', '-'),
                       type=field.type, default=None)
        add_option(parser, '--model_path', '--model-path', default=None)
        add_option(parser, '--max_new_tokens', '--max-new-tokens', type=int, default=None)

    def validate(self, args):
        if args.model != 'llava_ov_7b':
            raise ValueError('livevlm supports the reference llava_ov_7b preset')
        if not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
            raise ValueError('sample_fps must be finite and positive')
        if args.max_new_tokens is not None and args.max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        self.config(args)

    def result_dir(self, args, dataset):
        c = self.config(args)
        setting = (f'cache{c.cache_size}_clip{c.clip_frame_num}_recent{c.recent_frames}'
                   f'_scatter{c.scatter_ratio}_chunk{c.chunk_size}_retr{c.retr_ratio}'
                   f'_gen{args.max_new_tokens or "default"}')
        return f'results/livevlm/{args.model}/{dataset}/{setting}/fps_{args.sample_fps}'

    def load(self, args):
        from model.livevlm.runtime import LiveVLMRuntime
        runtime = LiveVLMRuntime.load(args.model_path or MODEL_PATHS[args.model], self.config(args),
                                      args.max_new_tokens)
        return runtime, runtime.processor

    def analyzer_kwargs(self, args):
        return dict(record_metadata={'method': self.name, **asdict(self.config(args)),
                                     'sample_fps': args.sample_fps, 'max_new_tokens': args.max_new_tokens})

    def close(self, model):
        model.reset()
