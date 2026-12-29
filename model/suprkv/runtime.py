"""ReKV-style single-process execution: load once, encode, answer, then resume."""
import gc
import math
import os
from dataclasses import dataclass, asdict

import torch


@dataclass(frozen=True)
class StreamingConfig:
    model_path: str = 'llava-hf/llava-onevision-qwen2-7b-ov-hf'
    device: str = 'cuda:0'
    # Compatibility aliases: different devices cannot share one model instance.
    encode_device: str | None = None
    qa_device: str | None = None
    budget_tokens: int = 8192
    recent_frames: int = 2
    topk: int = 64
    group_size: int = 128
    packed_attention: bool = False
    ema_alpha: float = .2
    min_segment_frames: int = 4
    max_segment_frames: int = 32
    summary_max_new_tokens: int = 256
    max_new_tokens: int = 256
    summarizer_model_path: str | None = None
    scoring_strategy: str = 'summary'
    compression_granularity: str = 'layer'
    model_family: str = 'onevision'
    frame_score_batch_size: int = 1
    scoring_scope: str = 'segment'
    offload_enabled: bool = False
    qa_budget_tokens: int | None = None
    qa_decay: float = 0.9
    distortion_exponent: float = 1.25
    novelty_clamp: float = 4.0
    novelty_power: float = 1.0
    rate_policy: str = 'legacy'
    ib_beta_scale: float = 1.0
    info_nucleus_mass: float = 0.78
    info_dispersion_tau: float = 0.05
    info_min_keep_ratio: float = 0.08
    info_max_keep_ratio: float = 0.75

    def __post_init__(self):
        if type(self.offload_enabled) is not bool:
            raise ValueError('offload_enabled must be a boolean')
        if self.qa_budget_tokens is not None and (
                type(self.qa_budget_tokens) is not int or self.qa_budget_tokens < 1):
            raise ValueError('qa_budget_tokens must be a positive integer or null')
        if (isinstance(self.qa_decay, bool) or not isinstance(self.qa_decay, (int, float))
                or not (0 < self.qa_decay <= 1)):
            raise ValueError('qa_decay must be in (0, 1]')
        if (isinstance(self.distortion_exponent, bool) or not isinstance(self.distortion_exponent, (int, float))
                or not math.isfinite(self.distortion_exponent) or self.distortion_exponent <= 0):
            raise ValueError('distortion_exponent must be a positive finite number')
        if (isinstance(self.novelty_clamp, bool) or not isinstance(self.novelty_clamp, (int, float))
                or not math.isfinite(self.novelty_clamp) or self.novelty_clamp < 1):
            raise ValueError('novelty_clamp must be a finite number >= 1')
        if (isinstance(self.novelty_power, bool) or not isinstance(self.novelty_power, (int, float))
                or not math.isfinite(self.novelty_power) or self.novelty_power < 0):
            raise ValueError('novelty_power must be a finite number >= 0')
        if self.rate_policy not in ('legacy', 'info_bottleneck'):
            raise ValueError('Invalid rate_policy')
        if (isinstance(self.ib_beta_scale, bool) or not isinstance(self.ib_beta_scale, (int, float))
                or not math.isfinite(self.ib_beta_scale) or self.ib_beta_scale <= 0):
            raise ValueError('ib_beta_scale must be a positive finite number')
        if (isinstance(self.info_nucleus_mass, bool) or not isinstance(self.info_nucleus_mass, (int, float))
                or not math.isfinite(self.info_nucleus_mass) or not (0.0 < self.info_nucleus_mass <= 1.0)):
            raise ValueError('info_nucleus_mass must be in (0, 1]')
        if (isinstance(self.info_dispersion_tau, bool) or not isinstance(self.info_dispersion_tau, (int, float))
                or not math.isfinite(self.info_dispersion_tau) or self.info_dispersion_tau < 0.0):
            raise ValueError('info_dispersion_tau must be a finite number >= 0')
        if (isinstance(self.info_min_keep_ratio, bool) or not isinstance(self.info_min_keep_ratio, (int, float))
                or isinstance(self.info_max_keep_ratio, bool) or not isinstance(self.info_max_keep_ratio, (int, float))
                or not (0.0 < self.info_min_keep_ratio <= self.info_max_keep_ratio <= 1.0)):
            raise ValueError('info_min_keep_ratio and info_max_keep_ratio must satisfy 0 < min <= max <= 1')
        if self.model_family not in ('onevision', 'qwen2_5_vl', 'video_llava'):
            raise ValueError('Unsupported SuPr-KV model_family')
        if self.compression_granularity not in ('layer', 'head'):
            raise ValueError('Invalid compression_granularity')
        if self.scoring_strategy not in ('summary', 'frame_mean_query', 'frame_info_nucleus'):
            raise ValueError('Invalid scoring_strategy')
        if self.scoring_scope not in ('segment', 'frame'):
            raise ValueError('Invalid scoring_scope')
        if self.scoring_scope == 'frame' and self.scoring_strategy not in ('frame_mean_query', 'frame_info_nucleus'):
            raise ValueError('scoring_scope=frame requires frame_mean_query or frame_info_nucleus')
        if type(self.frame_score_batch_size) is not int or self.frame_score_batch_size < 1:
            raise ValueError('frame_score_batch_size must be a positive integer')
        if self.scoring_strategy in ('frame_mean_query', 'frame_info_nucleus'):
            object.__setattr__(self, 'summarizer_model_path', None)
        value = self.summarizer_model_path
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError('summarizer_model_path must be a nonempty string or null')
        if value is not None:
            object.__setattr__(self, 'summarizer_model_path', value.strip())
        aliases = [v for v in (self.encode_device, self.qa_device) if v is not None]
        def canonical(value):
            d = torch.device(value)
            return str(torch.device('cuda', 0 if d.index is None else d.index)) if d.type == 'cuda' else str(d)
        chosen = canonical(aliases[0] if aliases else self.device)
        if any(canonical(v) != chosen for v in aliases) or (aliases and self.device != 'cuda:0' and canonical(self.device) != chosen):
            raise ValueError('Single-model runtime requires one device; use --device and remove split-device options')
        object.__setattr__(self, 'device', chosen)
        if self.topk < self.recent_frames or self.recent_frames < 1:
            raise ValueError('topk must be >= recent_frames >= 1')
        if not 1 <= self.min_segment_frames <= self.max_segment_frames:
            raise ValueError('Invalid segment size limits')
        if not 0 < self.ema_alpha <= 1:
            raise ValueError('Invalid EMA alpha')
        if min(self.budget_tokens, self.summary_max_new_tokens, self.max_new_tokens) < 1:
            raise ValueError('Budgets and generation limits must be positive')
        if self.group_size < 1 or self.group_size % 8:
            raise ValueError('Invalid group size')



class StreamingRuntime:
    """Main model and optional summarizer in the calling process, executing sequentially.

    Submit frames/questions in chronological order. ask() blocks until generation
    completes; subsequent frames cannot affect that question's cache view.
    """
    def __init__(self, config=None, model_factory=None):
        self.config = config or StreamingConfig()
        if model_factory is None:
            if self.config.model_family == 'qwen2_5_vl':
                from .qwen2_5_vl import Qwen2_5_VLEngine
                model_factory = Qwen2_5_VLEngine
            elif self.config.model_family == 'video_llava':
                from .video_llava import VideoLlavaEngine
                model_factory = VideoLlavaEngine
            else:
                from .onevision import OneVisionEngine
                model_factory = OneVisionEngine
        self.model = model_factory(asdict(self.config))
        self.question_id = 0
        self.closed = False
        self.last_timestamp = float('-inf')
        self.startup = dict(inference_pid=os.getpid(), model_instances=1 + bool(self.config.summarizer_model_path),
                            execution_mode='sequential', device=self.config.device)

    def _ensure_open(self):
        if self.closed:
            raise RuntimeError('Runtime is closed')

    def _call(self, method, *args, **kwargs):
        self._ensure_open()
        try:
            return getattr(self.model, method)(*args, **kwargs)
        except BaseException:
            self.close()
            raise

    def append_frame(self, image, timestamp):
        self._ensure_open()
        timestamp = float(timestamp)
        if not math.isfinite(timestamp) or timestamp < self.last_timestamp:
            raise ValueError('Frame timestamps must be finite and chronological')
        self._call('append_frame', image, timestamp)
        self.last_timestamp = timestamp
        return self.memory_stats()

    def close_segment(self):
        return self._call('close_segment')

    def get_prompt(self, query, mc=False):
        """Use the selected backbone's chat suffix."""
        from model.video_backbone import question_prompt
        return question_prompt(self.config.model_family, query, mc=mc)

    def question_answering(self, input_text, max_new_tokens=128, retrieved_indices=None):
        """Adapt ReKV's separate retrieval question and generation prompt."""
        if retrieved_indices is not None:
            raise NotImplementedError('SuPr-KV does not support external retrieved_indices')
        return self.ask(input_text['question'], prompt=input_text['prompt'],
                        max_new_tokens=max_new_tokens)['answer']

    def ask(self, question, cutoff=None, *, prompt=None, max_new_tokens=None):
        """Optional generation overrides apply only to this answer, not stream defaults."""
        self._ensure_open()
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Question must not be empty')
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError('Generation prompt must not be empty')
        if max_new_tokens is not None and (not isinstance(max_new_tokens, int) or max_new_tokens < 1):
            raise ValueError('max_new_tokens must be a positive integer')
        if cutoff is not None and not math.isfinite(float(cutoff)):
            raise ValueError('Question cutoff must be finite')
        cutoff = self.last_timestamp if cutoff is None else float(cutoff)
        if cutoff < self.last_timestamp:
            raise ValueError('Question cutoff precedes encoded frames; historical snapshots are unavailable')
        if hasattr(self.model, 'flush_pending_frames'):
            # Encode any buffered tail frame (e.g., Qwen2.5-VL odd frame before QA) without lookahead.
            self._call('flush_pending_frames')
        if self.config.scoring_scope == 'frame':
            # Commit a partial scoring batch before taking the question's view.
            self._call('close_segment')
        self.question_id += 1
        question_id = self.question_id
        cache = self.model.cache
        snapshot = cache.acquire_snapshot(question_id, cutoff)
        def retrieved(hits, head_activations=None):
            cache.record_activation(question_id, hits, head_activations=head_activations)
            cache.release_snapshot(question_id)
        retrieved._accepts_head_activations = True
        try:
            overrides = {}
            if prompt is not None:
                overrides['prompt'] = prompt
            if max_new_tokens is not None:
                overrides['max_new_tokens'] = max_new_tokens
            return self._call('answer', snapshot, question, retrieved, **overrides)
        finally:
            cache.release_snapshot(question_id)

    def reset(self):
        self._call('reset')  # Reuse weights; only the video state is cleared.
        self.last_timestamp = float('-inf')
        return self.memory_stats()

    def memory_stats(self):
        return self._call('stats')

    def close(self):
        if not self.closed:
            self.closed = True
            self.model.cache.snapshots.clear()
            self.model = None
            gc.collect()  # Release bound-forward/module cycles in this process.

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *args):
        self.close()
