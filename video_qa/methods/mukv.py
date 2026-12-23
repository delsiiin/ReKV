"""MuKV configuration, CLI parsing and worker dispatch without heavy model imports."""
import argparse
from dataclasses import asdict, fields
import math

from model.mukv.config import (
    ATTENTION_LAYER_STRATEGIES,
    FFT_METHODS,
    IMPORTANCE_METHODS,
    MuKVConfig,
)
from model.video_backbone import model_family
from video_qa.model_paths import MODEL_PATHS
from .common import Method, add_option, add_retrieval_arguments, boolean


def _parse_int_sequence(values, *, allow_auto: bool = False):
    if values is None:
        return None
    if isinstance(values, tuple):
        return values
    raw_items = [values] if isinstance(values, str) else list(values)
    tokens = [tok.strip() for item in raw_items for tok in str(item).split(',') if tok.strip()]
    if not tokens:
        raise ValueError('Expected at least one integer value')
    if allow_auto and len(tokens) == 1 and tokens[0].lower() in ('auto', 'none'):
        return 'auto'
    try:
        return tuple(int(tok) for tok in tokens)
    except ValueError as exc:
        raise ValueError(f'Expected integer list, got {values!r}') from exc


def _int_token(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError('Expected integer or comma-separated integers')
    for part in stripped.split(','):
        part = part.strip()
        if not part:
            continue
        try:
            int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f'Invalid integer: {part!r}') from exc
    return stripped


def _topk_token(value: str) -> str:
    stripped = value.strip()
    if stripped.lower() in ('auto', 'none'):
        return 'auto'
    return _int_token(stripped)


class MuKVMethod(Method):
    name = 'mukv'
    default_sample_fps = 0.5
    defaults = asdict(MuKVConfig())
    options = (*defaults, 'model_path', 'max_new_tokens')

    def config(self, args) -> MuKVConfig:
        overrides = {}
        for key in self.defaults:
            val = getattr(args, key, None)
            if val is None:
                continue
            if key == 'granularities':
                overrides[key] = _parse_int_sequence(val, allow_auto=False)
            elif key == 'granularity_topks':
                parsed = _parse_int_sequence(val, allow_auto=True)
                overrides[key] = None if parsed == 'auto' else parsed
            else:
                overrides[key] = val

        # When retrieve_size or granularity count changes without explicit per-grain
        # quotas, distribute retrieve_size via MuKV's inverse-granularity rule.
        if 'granularity_topks' not in overrides:
            custom_size = 'retrieve_size' in overrides and overrides['retrieve_size'] != self.defaults['retrieve_size']
            custom_grans = (
                'granularities' in overrides
                and len(overrides['granularities']) != len(self.defaults['granularities'])
            )
            if custom_size or custom_grans:
                overrides['granularity_topks'] = None

        return MuKVConfig(**overrides)

    def add_arguments(self, parser):
        add_retrieval_arguments(parser)
        add_option(parser, '--granularities', nargs='+', type=_int_token, default=None,
                   help='MuKV token block granularities (default: 49 196 784).')
        add_option(parser, '--granularity_topks', '--granularity-topks', nargs='+', type=_topk_token,
                   default=None, help='Per-granularity retrieval block quotas or auto (default: 20 32 12).')
        for field in fields(MuKVConfig):
            if field.name in ('retrieve_size', 'granularities', 'granularity_topks'):
                continue
            kwargs = dict(default=None)
            if field.type is bool:
                kwargs['type'] = boolean
            else:
                kwargs['type'] = field.type
            if field.name == 'importance_method':
                kwargs['choices'] = IMPORTANCE_METHODS
            elif field.name == 'fft_method':
                kwargs['choices'] = FFT_METHODS
            elif field.name == 'attention_layer_strategy':
                kwargs['choices'] = ATTENTION_LAYER_STRATEGIES
            add_option(parser, '--' + field.name, '--' + field.name.replace('_', '-'), **kwargs)
        add_option(parser, '--model_path', '--model-path', default=None)
        add_option(parser, '--max_new_tokens', '--max-new-tokens', type=int, default=None)

    def validate(self, args):
        if model_family(args.model) != 'onevision':
            raise ValueError('mukv supports LLaVA-OneVision presets (llava_ov_0.5b, llava_ov_7b, llava_ov_72b)')
        if not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
            raise ValueError('sample_fps must be finite and positive')
        if getattr(args, 'max_new_tokens', None) is not None and args.max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        self.config(args)

    def worker_arguments(self, args):
        c = self.config(args)
        values = asdict(c)
        values['granularities'] = ','.join(map(str, c.granularities))
        values['granularity_topks'] = (
            'auto' if c.granularity_topks is None else ','.join(map(str, c.granularity_topks))
        )
        values['model_path'] = getattr(args, 'model_path', None)
        values['max_new_tokens'] = getattr(args, 'max_new_tokens', None)
        return [part for key, val in values.items() if val is not None for part in ('--' + key, str(val))]

    def result_dir(self, args, dataset):
        c = self.config(args)
        grans = '-'.join(map(str, c.granularities))
        topks = '-'.join(map(str, c.resolved_topks))
        comp_tag = (f'comp{int(c.enable_compression)}'
                    f'_r{c.keep_ratio_49:g}-{c.keep_ratio_196:g}-{c.keep_ratio_784:g}'
                    f'_{c.importance_method}')
        fft_tag = (f'fft{int(c.fft_enabled)}-{c.fft_method}'
                   f'_a{c.attention_weight_49:g}-{c.attention_weight_196:g}-{c.attention_weight_784:g}'
                   f'_{c.attention_layer_strategy}_u{int(c.use_unified_layer)}')
        dedup_tag = f'dedup{int(c.dedup_enabled)}-{c.dedup_threshold:g}'
        rerank_tag = (f'rr{int(c.enable_rerank)}-{c.rerank_alpha:g}-{c.rerank_beta:g}'
                      f'-n{c.rerank_top_n}{"-rev" if c.rerank_reverse else ""}')
        chunk_gen = f'chunk{c.encode_chunk_size}_gen{getattr(args, "max_new_tokens", None) or "default"}'
        setting = f'g{grans}_k{topks}_{comp_tag}_{fft_tag}_{dedup_tag}_{rerank_tag}_{chunk_gen}'
        return f'results/mukv/{args.model}/{dataset}/{setting}/fps_{args.sample_fps:g}'

    def load(self, args):
        import torch
        from model.mukv.runtime import MuKVRuntime

        torch.manual_seed(0)
        runtime = MuKVRuntime.load(
            getattr(args, 'model_path', None) or MODEL_PATHS[args.model],
            self.config(args),
            getattr(args, 'max_new_tokens', None),
        )
        return runtime, runtime.processor

    def analyzer_kwargs(self, args):
        c = self.config(args)
        metadata = {'method': self.name, **asdict(c)}
        metadata['granularities'] = ','.join(map(str, c.granularities))
        metadata['granularity_topks'] = ','.join(map(str, c.resolved_topks))
        metadata['sample_fps'] = args.sample_fps
        metadata['max_new_tokens'] = getattr(args, 'max_new_tokens', None)
        return dict(record_metadata=metadata)

    def close(self, model):
        model.close()
