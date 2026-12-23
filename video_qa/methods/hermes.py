"""HERMES configuration, CLI parsing and worker dispatch without heavy model imports."""
import argparse
from dataclasses import asdict, fields
import math

from model.hermes.config import HermesConfig, STREAMING_MODES, normalize_streaming_mode
from model.video_backbone import model_family
from video_qa.datasets import DATASETS
from video_qa.model_paths import MODEL_PATHS
from .common import Method, add_option


def _streaming_option(value: str) -> str:
    try:
        return normalize_streaming_mode(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _dataset_mode(dataset: str | None) -> str | None:
    if dataset in DATASETS:
        return DATASETS[dataset][1]
    return dataset


class HermesMethod(Method):
    name = 'hermes'
    default_sample_fps = 0.5
    defaults = asdict(HermesConfig())
    options = (*defaults, 'model_path', 'max_new_tokens')

    def config(self, args) -> HermesConfig:
        overrides = {
            key: getattr(args, key)
            for key in self.defaults
            if getattr(args, key, None) is not None
        }
        return HermesConfig(**overrides)

    def resolved_streaming(self, args, dataset: str | None = None) -> bool:
        ds = getattr(args, 'dataset', None) if dataset is None else dataset
        return self.config(args).resolve_streaming(_dataset_mode(ds))

    def add_arguments(self, parser):
        for field in fields(HermesConfig):
            kwargs = dict(default=None)
            if field.name == 'streaming':
                kwargs['type'] = _streaming_option
                kwargs['choices'] = STREAMING_MODES
            else:
                kwargs['type'] = field.type
            add_option(parser, '--' + field.name, '--' + field.name.replace('_', '-'), **kwargs)
        add_option(parser, '--model_path', '--model-path', default=None)
        add_option(parser, '--max_new_tokens', '--max-new-tokens', type=int, default=None)

    def validate(self, args):
        if model_family(args.model) not in ('onevision', 'qwen2_5_vl'):
            raise ValueError(
                'hermes supports LLaVA-OneVision and Qwen2.5-VL presets '
                '(llava_ov_*, qwen2_5_vl_*)'
            )
        if not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
            raise ValueError('sample_fps must be finite and positive')
        if getattr(args, 'max_new_tokens', None) is not None and args.max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        self.config(args)

    def worker_arguments(self, args):
        c = self.config(args)
        values = asdict(c)
        if c.streaming == 'auto' and getattr(args, 'dataset', None) is not None:
            values['streaming'] = 'true' if self.resolved_streaming(args) else 'false'
        values['model_path'] = getattr(args, 'model_path', None)
        values['max_new_tokens'] = getattr(args, 'max_new_tokens', None)
        return [part for key, val in values.items() if val is not None for part in ('--' + key, str(val))]

    def result_dir(self, args, dataset):
        c = self.config(args)
        stream_flag = int(self.resolved_streaming(args, dataset))
        setting = (
            f'kv{c.kv_size}_chunk{c.encode_chunk_size}'
            f'_st{c.short_term_ratio:g}_lt{c.long_term_ratio:g}'
            f'_g{c.gamma_short:g}-{c.gamma_mid:g}-{c.gamma_long:g}'
            f'_rep{c.repetition_penalty:g}_temp{c.temperature:g}'
            f'_stream{stream_flag}_gen{getattr(args, "max_new_tokens", None) or "default"}'
        )
        return f'results/hermes/{args.model}/{dataset}/{setting}/fps_{args.sample_fps:g}'

    def load(self, args):
        from model.hermes.runtime import load_hermes_runtime

        c = self.config(args)
        runtime = load_hermes_runtime(
            args.model,
            getattr(args, 'model_path', None) or MODEL_PATHS[args.model],
            c,
            max_new_tokens=getattr(args, 'max_new_tokens', None),
            sample_fps=args.sample_fps,
            streaming=self.resolved_streaming(args),
        )
        return runtime, runtime.processor

    def analyzer_kwargs(self, args):
        c = self.config(args)
        metadata = {'method': self.name, **asdict(c)}
        metadata['streaming'] = 'true' if self.resolved_streaming(args) else 'false'
        metadata['sample_fps'] = args.sample_fps
        metadata['max_new_tokens'] = getattr(args, 'max_new_tokens', None)
        return dict(record_metadata=metadata)

    def close(self, model):
        model.close()
