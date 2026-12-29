import hashlib
import math
import re

from video_qa.model_paths import MODEL_PATHS
from model.video_backbone import model_family
from .common import Method, add_option, add_retrieval_arguments, retrieval_size


def add_suprkv_arguments(parser):
    parser.add_argument('--offload', '--offload-enabled', '--offload_enabled', dest='offload_enabled',
                        action='store_true', default=None,
                        help='Keep evicted SuPrKV frames on CPU and reload selected KV for retrieval (default: disabled).')
    parser.add_argument('--no-offload', dest='offload_enabled', action='store_false')
    parser.add_argument('--compression_granularity', '--compression-granularity', choices=('layer', 'head'),
                        default=None, help='layer: original shared-head masks (default); head: per-KV-head masks and compact storage.')
    parser.add_argument('--scoring_strategy', '--scoring-strategy',
                        choices=('summary', 'frame_mean_query', 'frame_info_nucleus'),
                        default=None, help='KV token scoring Query/Information source (default: summary).')
    parser.add_argument('--rate_policy', '--rate-policy', choices=('legacy', 'info_bottleneck'),
                        default=None, help='Slot bit-lowering & eviction rate-distortion policy (default: legacy).')
    parser.add_argument('--ib_beta_scale', '--ib-beta-scale', type=float, default=None,
                        help='Task-SNR scale factor for Gaussian Information-Bottleneck rate policy (default: 1.0).')
    parser.add_argument('--info_nucleus_mass', '--info-nucleus-mass', type=float, default=None,
                        help='Target functional value-information mass in (0, 1] for frame_info_nucleus (default: 0.80).')
    parser.add_argument('--info_dispersion_tau', '--info-dispersion-tau', type=float, default=None,
                        help='Relative value dispersion gate constant >= 0 for frame_info_nucleus (default: 0.25).')
    parser.add_argument('--info_min_keep_ratio', '--info-min-keep-ratio', type=float, default=None,
                        help='Minimum token retention ratio per head for frame_info_nucleus (default: 0.08).')
    parser.add_argument('--info_max_keep_ratio', '--info-max-keep-ratio', type=float, default=None,
                        help='Maximum token retention ratio per head for frame_info_nucleus (default: 0.75).')
    parser.add_argument('--frame_score_batch_size', '--frame-score-batch-size', type=int, default=None,
                        help='Frames per scoring/compression batch with --scoring-scope frame (default: 1).')
    parser.add_argument('--scoring_scope', '--scoring-scope', choices=('segment', 'frame'), default=None,
                        help='segment: original segmentation and segment-wide scoring (default); frame: independent frame scoring, requires frame_mean_query or frame_info_nucleus.')
    # None preserves StreamingConfig defaults; forward only explicitly specified arguments.
    add_option(parser, '--model_path', '--model-path', type=str, default=None,
                        help='Model path or Hugging Face ID, overriding the preset path for --model.')
    parser.add_argument('--summarizer_model_path', '--summarizer-model-path', default=None,
                        help='Independent OneVision summary model ID or directory; default: use the main model.')
    parser.add_argument('--budget_tokens', '--budget-tokens', type=int, default=None,
                        help='SuPrKV: persistent KV budget in FP16-equivalent tokens (default: 8192).')
    parser.add_argument('--qa_budget_tokens', '--qa-budget-tokens', type=int, default=None,
                        help='SuPrKV: explicit per-KV-head surviving-token budget for QA retrieval (default: sink + retrieve_size * frame_tokens).')
    parser.add_argument('--recent_frames', '--recent-frames', type=int, default=None,
                        help='Number of recent sampled frames kept at original precision, also counted toward the retrieval quota (default: 2).')
    parser.add_argument('--group_size', '--group-size', type=int, default=None,
                        help='Quantization group size: K grouped along tokens and V along channels (default: 128; must be a multiple of 8).')
    parser.add_argument('--ema_alpha', '--ema-alpha', type=float, default=None,
                        help='EMA update coefficient for inter-frame distance; larger values respond faster to recent changes (default: 0.2).')
    parser.add_argument('--qa_decay', '--qa-decay', type=float, default=None,
                        help='Exponential decay factor in (0, 1] applied per question to prior QA probability and selective hit signals (default: 0.9).')
    parser.add_argument('--distortion_exponent', '--distortion-exponent', type=float, default=None,
                        help='Quantization distortion curve exponent (> 0) controlling bit-lowering vs eviction trade-off (default: 1.25).')
    parser.add_argument('--novelty_clamp', '--novelty-clamp', type=float, default=None,
                        help='Symmetric clamp upper bound (>= 1) for relative inter-frame novelty in [1/M, M]; 1.0 disables novelty scaling (default: 4.0).')
    parser.add_argument('--novelty_power', '--novelty-power', type=float, default=None,
                        help='Exponent (>= 0) controlling inter-frame novelty strength (rel_nov ** power); 0.0 disables novelty (default: 1.0).')
    parser.add_argument('--min_segment_frames', '--min-segment-frames', type=int, default=None,
                        help='Minimum number of sampled frames before visual changes can trigger a segment boundary (default: 4).')
    parser.add_argument('--max_segment_frames', '--max-segment-frames', type=int, default=None,
                        help='Maximum sampled frames per segment before summarization and compression (default: 32).')
    parser.add_argument('--summary_max_new_tokens', '--summary-max-new-tokens', type=int, default=None,
                        help='Maximum tokens generated for segment summaries used to score KV importance (default: 256).')
    add_option(parser, '--max_new_tokens', '--max-new-tokens', type=int, default=None,
                        help='Answer token limit; SuPr-KV streaming defaults to 256, native uses per-task defaults.')
    parser.add_argument('--packed_attention', '--packed-attention', action='store_true',
                        help='Enable the attention kernel that reads low-bit KV directly (disabled by default).')


def config_overrides(args):
    values = dict(model_path=args.model_path, budget_tokens=args.budget_tokens,
                  qa_budget_tokens=getattr(args, 'qa_budget_tokens', None),
                  scoring_strategy=getattr(args, 'scoring_strategy', None),
                  compression_granularity=getattr(args, 'compression_granularity', None),
                  frame_score_batch_size=getattr(args, 'frame_score_batch_size', None),
                  scoring_scope=getattr(args, 'scoring_scope', None),
                  offload_enabled=getattr(args, 'offload_enabled', None),
                  summarizer_model_path=getattr(args, 'summarizer_model_path', None),
                  recent_frames=args.recent_frames, group_size=args.group_size,
                  ema_alpha=args.ema_alpha, qa_decay=getattr(args, 'qa_decay', None),
                  distortion_exponent=getattr(args, 'distortion_exponent', None),
                  novelty_clamp=getattr(args, 'novelty_clamp', None),
                  novelty_power=getattr(args, 'novelty_power', None),
                  rate_policy=getattr(args, 'rate_policy', None),
                  ib_beta_scale=getattr(args, 'ib_beta_scale', None),
                  info_nucleus_mass=getattr(args, 'info_nucleus_mass', None),
                  info_dispersion_tau=getattr(args, 'info_dispersion_tau', None),
                  info_min_keep_ratio=getattr(args, 'info_min_keep_ratio', None),
                  info_max_keep_ratio=getattr(args, 'info_max_keep_ratio', None),
                  min_segment_frames=args.min_segment_frames,
                  max_segment_frames=args.max_segment_frames,
                  summary_max_new_tokens=args.summary_max_new_tokens,
                  max_new_tokens=args.max_new_tokens)
    return {name: value for name, value in values.items() if value is not None}


def make_config(args):
    from model.suprkv.runtime import StreamingConfig

    values = dict(model_path=MODEL_PATHS[args.model], device=args.device or 'cuda:0',
                  model_family=model_family(args.model),
                  topk=retrieval_size(args), packed_attention=args.packed_attention)
    values.update(config_overrides(args))
    return StreamingConfig(**values)


class SuPrKVMethod(Method):
    name = 'suprkv'
    defaults = dict(retrieve_size=64)
    options = ('retrieve_size', 'model_path', 'summarizer_model_path', 'scoring_strategy', 'compression_granularity', 'device', 'budget_tokens', 'qa_budget_tokens', 'recent_frames',
               'group_size', 'ema_alpha', 'qa_decay', 'distortion_exponent', 'novelty_clamp', 'novelty_power',
               'rate_policy', 'ib_beta_scale', 'info_nucleus_mass', 'info_dispersion_tau',
               'info_min_keep_ratio', 'info_max_keep_ratio',
               'min_segment_frames', 'max_segment_frames', 'frame_score_batch_size', 'scoring_scope',
               'summary_max_new_tokens', 'max_new_tokens', 'packed_attention', 'offload_enabled')

    def add_arguments(self, parser):
        add_retrieval_arguments(parser)
        add_suprkv_arguments(parser)
        add_option(parser, '--device', default=None)

    def validate(self, args):
        if retrieval_size(args) < 1:
            raise ValueError('retrieve_size must be positive')
        qa_decay = getattr(args, 'qa_decay', None)
        if qa_decay is not None and (not math.isfinite(qa_decay) or not (0 < qa_decay <= 1)):
            raise ValueError('qa_decay must be in (0, 1]')
        distortion_exponent = getattr(args, 'distortion_exponent', None)
        if distortion_exponent is not None and (not math.isfinite(distortion_exponent) or distortion_exponent <= 0):
            raise ValueError('distortion_exponent must be a positive finite number')
        novelty_clamp = getattr(args, 'novelty_clamp', None)
        if novelty_clamp is not None and (not math.isfinite(novelty_clamp) or novelty_clamp < 1):
            raise ValueError('novelty_clamp must be a finite number >= 1')
        novelty_power = getattr(args, 'novelty_power', None)
        if novelty_power is not None and (not math.isfinite(novelty_power) or novelty_power < 0):
            raise ValueError('novelty_power must be a finite number >= 0')
        ib_beta_scale = getattr(args, 'ib_beta_scale', None)
        if ib_beta_scale is not None and (not math.isfinite(ib_beta_scale) or ib_beta_scale <= 0):
            raise ValueError('ib_beta_scale must be a positive finite number')
        info_nucleus_mass = getattr(args, 'info_nucleus_mass', None)
        if info_nucleus_mass is not None and (not math.isfinite(info_nucleus_mass) or not (0 < info_nucleus_mass <= 1)):
            raise ValueError('info_nucleus_mass must be in (0, 1]')
        info_dispersion_tau = getattr(args, 'info_dispersion_tau', None)
        if info_dispersion_tau is not None and (not math.isfinite(info_dispersion_tau) or info_dispersion_tau < 0):
            raise ValueError('info_dispersion_tau must be a finite number >= 0')
        min_kr = getattr(args, 'info_min_keep_ratio', None)
        max_kr = getattr(args, 'info_max_keep_ratio', None)
        eff_min_kr = 0.08 if min_kr is None else min_kr
        eff_max_kr = 0.75 if max_kr is None else max_kr
        if (not math.isfinite(eff_min_kr) or not math.isfinite(eff_max_kr)
                or not (0.0 < eff_min_kr <= eff_max_kr <= 1.0)):
            raise ValueError('info_min_keep_ratio and info_max_keep_ratio must satisfy 0 < min <= max <= 1')

    def result_dir(self, args, dataset):
        budget = getattr(args, 'budget_tokens', None)
        budget = 8192 if budget is None else budget
        directory = (f'results/suprkv/{args.model}/{dataset}/'
                     f'{retrieval_size(args)}-{args.sample_fps}/budget_{budget}')
        if getattr(args, 'offload_enabled', False):
            directory += '/offload_cpu'
        qa_budget = getattr(args, 'qa_budget_tokens', None)
        if qa_budget is not None:
            directory += f'/qa_budget_{qa_budget}'
        if getattr(args, 'compression_granularity', None) == 'head':
            directory += '/compression_head'
        recent_frames = getattr(args, 'recent_frames', None)
        if recent_frames is not None and recent_frames != 2:
            directory += f'/recent_{recent_frames}'
        group_size = getattr(args, 'group_size', None)
        if group_size is not None and group_size != 128:
            directory += f'/group_{group_size}'
        ema_alpha = getattr(args, 'ema_alpha', None)
        if ema_alpha is not None and not math.isclose(ema_alpha, 0.2, rel_tol=0.0, abs_tol=1e-9):
            directory += f'/ema_{ema_alpha:g}'
        qa_decay = getattr(args, 'qa_decay', None)
        if qa_decay is not None and not math.isclose(qa_decay, 0.9, rel_tol=0.0, abs_tol=1e-9):
            directory += f'/qa_decay_{qa_decay:g}'
        distortion_exponent = getattr(args, 'distortion_exponent', None)
        if distortion_exponent is not None and not math.isclose(distortion_exponent, 1.25, rel_tol=0.0, abs_tol=1e-9):
            directory += f'/distortion_exponent_{distortion_exponent:g}'
        novelty_clamp = getattr(args, 'novelty_clamp', None)
        if novelty_clamp is not None and not math.isclose(novelty_clamp, 4.0, rel_tol=0.0, abs_tol=1e-9):
            directory += f'/novelty_clamp_{novelty_clamp:g}'
        novelty_power = getattr(args, 'novelty_power', None)
        if novelty_power is not None and not math.isclose(novelty_power, 1.0, rel_tol=0.0, abs_tol=1e-9):
            directory += f'/novelty_power_{novelty_power:g}'
        if getattr(args, 'packed_attention', False):
            directory += '/packed_attention'
        if getattr(args, 'rate_policy', None) == 'info_bottleneck':
            directory += '/rate_info_bottleneck'
            ib_beta_scale = getattr(args, 'ib_beta_scale', None)
            if ib_beta_scale is not None and not math.isclose(ib_beta_scale, 1.0, rel_tol=0.0, abs_tol=1e-9):
                directory += f'/ib_beta_{ib_beta_scale:g}'
        if getattr(args, 'scoring_strategy', None) == 'frame_mean_query':
            directory += '/scoring_frame_mean_query'
            if getattr(args, 'scoring_scope', None) == 'frame':
                batch_size = getattr(args, 'frame_score_batch_size', None)
                directory += f'/per_frame/batch_{1 if batch_size is None else batch_size}'
            return directory
        if getattr(args, 'scoring_strategy', None) == 'frame_info_nucleus':
            directory += '/scoring_frame_info_nucleus'
            nm = getattr(args, 'info_nucleus_mass', None)
            if nm is not None and not math.isclose(nm, 0.78, rel_tol=0.0, abs_tol=1e-9):
                directory += f'/nucleus_{nm:g}'
            dtau = getattr(args, 'info_dispersion_tau', None)
            if dtau is not None and not math.isclose(dtau, 0.05, rel_tol=0.0, abs_tol=1e-9):
                directory += f'/dtau_{dtau:g}'
            min_kr = getattr(args, 'info_min_keep_ratio', None)
            if min_kr is not None and not math.isclose(min_kr, 0.08, rel_tol=0.0, abs_tol=1e-9):
                directory += f'/minkeep_{min_kr:g}'
            max_kr = getattr(args, 'info_max_keep_ratio', None)
            if max_kr is not None and not math.isclose(max_kr, 0.75, rel_tol=0.0, abs_tol=1e-9):
                directory += f'/maxkeep_{max_kr:g}'
            if getattr(args, 'scoring_scope', None) == 'frame':
                batch_size = getattr(args, 'frame_score_batch_size', None)
                directory += f'/per_frame/batch_{1 if batch_size is None else batch_size}'
            return directory
        path = getattr(args, 'summarizer_model_path', None)
        if path is not None:
            path = path.strip()
            name = re.sub(r'[^A-Za-z0-9_.-]', '_', path.rstrip('/').split('/')[-1])[:80]
            digest = hashlib.sha256(path.encode()).hexdigest()[:8]
            directory += f'/summarizer_{name}-{digest}'
        return directory

    def load(self, args):
        from model.suprkv.runtime import StreamingRuntime
        return StreamingRuntime(make_config(args)), None

    def close(self, model):
        model.close()

    def analyzer_kwargs(self, args):
        return dict(retrieve_size=retrieval_size(args), chunk_size=1)
