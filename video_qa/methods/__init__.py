"""Register a method here to add loading, CLI, result layout and worker dispatch."""
from .hermes import HermesMethod
from .livevlm import LiveVLMMethod
from .mukv import MuKVMethod
from .native import NativeMethod
from .rekv import ReKVMethod
from .suprkv import SuPrKVMethod
from .streamkv import StreamKVMethod
from .streamingtom import StreamingTOMMethod
from .infinipot import InfiniPotMethod

METHODS = {method.name: method for method in (
    ReKVMethod(), SuPrKVMethod(), NativeMethod(), StreamKVMethod(), InfiniPotMethod(), StreamingTOMMethod(),
    LiveVLMMethod(), MuKVMethod(), HermesMethod(),
)}


def get_method(name):
    try:
        return METHODS[name]
    except KeyError:
        raise ValueError(f'Unknown inference method: {name}') from None


def apply_eval_defaults(args, method, dataset):
    odvbench = dataset == 'odvbench'
    if getattr(args, 'sample_fps', None) is None:
        args.sample_fps = 1.0 if odvbench else method.default_fps_for(dataset)
    if dataset in ('odvbench', 'ovobench') and method.name in ('native', 'infinipot'):
        # These runtimes take the generation limit from model configuration.
        limit = getattr(args, 'max_new_tokens', None)
        args.max_new_tokens = 16 if limit is None else min(limit, 16)


def validate_arguments(args, method):
    """Reject explicitly supplied options belonging to other methods."""
    apply_eval_defaults(args, method, getattr(args, 'dataset', None))
    if args.sample_fps == 'auto' and method.default_fps_for(getattr(args, 'dataset', None)) != 'auto':
        raise ValueError('Automatic FPS is supported by offline StreamingTOM evaluation')
    for candidate in METHODS.values():
        for name in set(candidate.options) - set(method.options):
            value = getattr(args, name, None)
            if value is not None and (value is not False or candidate.defaults.get(name) is True):
                raise ValueError(f'--{name} is not supported by --method {method.name}')
    method.validate(args)
