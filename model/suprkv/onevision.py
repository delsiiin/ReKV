"""Single-process OneVision model. Native isolated summaries, ReKV streaming attention."""
from contextlib import contextmanager
from functools import partial
import math
import time
import resource
import os

import torch
from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor

from model.rekv.patch import patch_hf
from model.loading import load_pretrained
from model.video_backbone import INITIAL_PROMPTS, question_prompt
from observation.engine import greedy_token_ids
from observation.segments import selected_vision_features, capture_queries
from .attention import RetrieveLayer, streaming_attention_forward
from .encoding import EncodingPrefix
from .cache import StreamingKVCache
from .segments import OnlineSegmenter
from .profiling import stage, measure
from .summarizer import OneVisionSummarizer, Summarizer, validate_summarizer_path


@contextmanager
def native_decoder(decoder):
    modules = [decoder] + [layer.self_attn for layer in decoder.layers]
    previous = [module.forward for module in modules]
    try:
        for module in modules:
            module.forward = module._old_forward
        yield
    finally:
        for module, forward in zip(modules, previous):
            module.forward = forward


@torch.no_grad()
def extract_o_proj_head_norms(decoder):
    """Return `[num_layers, max_kv_heads]` FP32 per-KV-head output-projection RMS norms.

    For each KV head `h` with GQA query group `G_h`, computes
    `||W_O^{(l, G_h)}||_F / sqrt(D_out)`, mapping pre-`o_proj` per-element Value RMS
    amplitude into residual-stream RMS output perturbation space. Returns `None` if the
    decoder does not expose standard dense 2D `self_attn.o_proj.weight` tensors.
    """
    layers = getattr(decoder, 'layers', None)
    if not layers:
        return None
    per_layer = []
    max_kv = 0
    for layer in layers:
        attn = getattr(layer, 'self_attn', None)
        o_proj = getattr(attn, 'o_proj', None)
        weight = getattr(o_proj, 'weight', None)
        cfg = getattr(attn, 'config', None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or cfg is None:
            return None
        num_heads = getattr(cfg, 'num_attention_heads', None)
        num_kv_heads = getattr(cfg, 'num_key_value_heads', None)
        if (not isinstance(num_heads, int) or not isinstance(num_kv_heads, int)
                or num_heads < 1 or num_kv_heads < 1 or num_heads % num_kv_heads):
            return None
        head_dim = getattr(attn, 'head_dim', weight.shape[1] // num_heads)
        out_dim, in_dim = weight.shape
        if out_dim < 1 or not isinstance(head_dim, int) or head_dim < 1 or in_dim != num_heads * head_dim:
            return None
        group = num_heads // num_kv_heads
        w = weight.detach().float().view(out_dim, num_kv_heads, group, head_dim)
        norms = w.square().sum(dim=(0, 2, 3)).sqrt() / math.sqrt(float(out_dim))
        norms = torch.where(torch.isfinite(norms) & (norms >= 0.0), norms, torch.ones_like(norms))
        per_layer.append(norms)
        if num_kv_heads > max_kv:
            max_kv = num_kv_heads
    if not per_layer:
        return None
    device = per_layer[0].device
    out = torch.ones((len(per_layer), max_kv), dtype=torch.float32, device=device)
    for l_idx, row in enumerate(per_layer):
        out[l_idx, :row.numel()] = row.to(device=device, dtype=torch.float32)
    return out


class OneVisionEngine:
    family = 'onevision'
    frame_tokens = 196
    model_class = LlavaOnevisionForConditionalGeneration
    processor_class = LlavaOnevisionProcessor
    summarizer_class = OneVisionSummarizer

    def __init__(self, config, *, model=None, processor=None, profiler=None,
                 check_cancel=lambda: None, summarizer: Summarizer | None = None):
        self.config = config
        self.profiler = profiler
        self.check_cancel = check_cancel
        self.compression_enabled = config.get('compression_enabled', True)
        self.scoring_strategy = config.get('scoring_strategy', 'frame_info_nucleus')
        if self.scoring_strategy not in ('summary', 'frame_mean_query', 'frame_info_nucleus'):
            raise ValueError('Invalid scoring_strategy')
        granularity = config.get('compression_granularity', 'head')
        offload = config.get('offload_enabled', False)
        self.rate_policy = config.get(
            'rate_policy',
            'info_bottleneck' if (granularity == 'head' and not offload) else 'legacy',
        )
        if self.rate_policy not in ('legacy', 'info_bottleneck'):
            raise ValueError('Invalid rate_policy')
        if (self.compression_enabled and self.rate_policy == 'info_bottleneck'
                and (granularity != 'head' or offload)):
            raise ValueError('rate_policy=info_bottleneck requires compression_granularity=head and offload_enabled=False')
        scope = config.get(
            'scoring_scope',
            'frame' if self.scoring_strategy in ('frame_mean_query', 'frame_info_nucleus') else 'segment',
        )
        if scope not in ('segment', 'frame'):
            raise ValueError('Invalid scoring_scope')
        if scope == 'frame' and self.scoring_strategy not in ('frame_mean_query', 'frame_info_nucleus'):
            raise ValueError('scoring_scope=frame requires frame_mean_query or frame_info_nucleus')
        self.compression_granularity = granularity
        self.scoring_scope = scope
        self.framewise_scoring = scope == 'frame'
        self.frame_score_batch_size = config.get('frame_score_batch_size', 1)
        if type(self.frame_score_batch_size) is not int or self.frame_score_batch_size < 1:
            raise ValueError('frame_score_batch_size must be a positive integer')
        device = config['device']
        if str(device).startswith('cuda'):
            torch.cuda.set_device(device)
        if (model is None) != (processor is None):
            raise ValueError('Provide both model and processor, or neither')
        if model is None:
            self.model, self.processor = self._load_model(config)
        else:
            self.model, self.processor = model, processor
        if self.model.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError('Streaming model requires float16, bfloat16 or float32')
        self.dtype = self.model.dtype
        self.decoder = self.model.model.language_model
        self.frame_tokens = self._frame_token_count()
        self._model_parameter_bytes = sum(p.numel()*p.element_size() for p in self.model.parameters())
        self.device = self.decoder.get_input_embeddings().weight.device
        self._o_proj_head_norms = extract_o_proj_head_norms(self.decoder)
        self.tokenizer = self.processor.tokenizer
        self.prefix = self.tokenizer(INITIAL_PROMPTS[self.family], return_tensors='pt').input_ids.to(self.device)
        self.sink_tokens = self.prefix.shape[1]
        local = config['recent_frames'] * (self.frame_tokens or 196)
        patch_hf(self.decoder, attention_factory=streaming_attention_forward,
                 n_local=local, n_init=self.sink_tokens,
                 packed_attention=config.get('packed_attention', False),
                 fattn=str(device).startswith('cuda') and self.dtype != torch.float32)
        self._configure_position_bias()
        self.main_summarizer = self.summarizer_class(self.model, self.processor,
            config.get('model_path', 'main'), partial(native_decoder, self.decoder))
        path = validate_summarizer_path(config.get('summarizer_model_path')) if self.scoring_strategy == 'summary' else None
        self.summarizer = None
        if self.compression_enabled and self.scoring_strategy == 'summary':
            self.check_cancel()
            self.summarizer = summarizer if summarizer is not None else (
                OneVisionSummarizer.load(path, self.device, self.dtype) if path else None)
            self.check_cancel()
        self.features, self.frame_info = [], []
        self.cache = None
        self.encoding_prefix = EncodingPrefix()
        self.timings = dict(summary_seconds=0., score_compress_seconds=0., encode_seconds=0.)
        self.reset()

    def _load_model(self, config):
        processor = self.processor_class.from_pretrained(config['model_path'])
        device = config['device']
        model = load_pretrained(
            self.model_class, config['model_path'], device=device,
            dtype=torch.float32 if str(device) == 'cpu' else torch.float16,
            attn_implementation='sdpa').eval()
        return model, processor

    def _configure_position_bias(self):
        """Hook for backbones that attach extra RoPE metadata (e.g. Qwen2.5-VL M-RoPE)."""

    def _frame_token_count(self):
        return self.frame_tokens

    def _window_frame_tokens(self):
        if self.frame_tokens is not None:
            return self.frame_tokens
        if self.cache is not None and self.cache.frames:
            return max(f.token_count for f in self.cache.frames.values())
        return 196

    def _stop_token_ids(self):
        ids = set()
        tok_eos = getattr(self.tokenizer, 'eos_token_id', None)
        if isinstance(tok_eos, int):
            ids.add(tok_eos)
        elif isinstance(tok_eos, (list, tuple, set)):
            ids.update(int(x) for x in tok_eos if x is not None)
        if not (isinstance(tok_eos, int) and tok_eos < 0):
            gen_eos = getattr(getattr(self.model, 'generation_config', None), 'eos_token_id', None)
            if isinstance(gen_eos, int):
                ids.add(gen_eos)
            elif isinstance(gen_eos, (list, tuple, set)):
                ids.update(int(x) for x in gen_eos if x is not None)
        return ids

    def _question_ids(self, text):
        ids = self.tokenizer(text, return_tensors='pt').input_ids
        # Video-LLaVA's BOS belongs only to the initial sink prompt.
        return ids[:, 1:] if self.family == 'video_llava' else ids

    def _set_window(self, mode, max_new_tokens=None, *, qa_prefix_tokens=None):
        if mode == 'encode':
            window = self.config['recent_frames'] * self._window_frame_tokens()
        else:
            limit = self.config.get('max_new_tokens', 256) if max_new_tokens is None else max_new_tokens
            if qa_prefix_tokens is None:
                qa_prefix_tokens = self.config['topk'] * self._window_frame_tokens() + 1024
            window = qa_prefix_tokens + limit
        for layer in self.decoder.layers:
            layer.self_attn._streaming_n_local = window

    @torch.inference_mode()
    @stage('cache_init')
    def reset(self):
        self.encoding_prefix.clear()
        self._set_window('encode')
        # Capture the actual initialization K/V through the same ReKV attention path.
        output = self.decoder(input_ids=self.prefix, use_cache=True, return_dict=True)
        sink = tuple((k[0], v[0]) for k, v in output.past_key_values)
        self.cache = StreamingKVCache(sink, self.config['budget_tokens'], self.frame_tokens,
                                      self.config['recent_frames'], self.config['group_size'], profiler=self.profiler,
                                      dtype=self.dtype, compression_granularity=self.compression_granularity,
                                      scoring_scope=self.scoring_scope,
                                      offload_enabled=self.config.get('offload_enabled', False),
                                      position_bias=getattr(self.decoder, 'position_bias', None),
                                      ema_alpha=self.config.get('ema_alpha', 0.2),
                                      qa_decay=self.config.get('qa_decay', 0.9),
                                      distortion_exponent=self.config.get('distortion_exponent', 1.25),
                                      novelty_clamp=self.config.get('novelty_clamp', 4.0),
                                      novelty_power=self.config.get('novelty_power', 1.0),
                                      rate_policy=self.rate_policy,
                                      o_proj_norms=self._o_proj_head_norms)
        self.segmenter = (None if self.framewise_scoring else
                          OnlineSegmenter(self.config['ema_alpha'], self.config['min_segment_frames'],
                                          self.config['max_segment_frames']))
        self.clear_segment()
        self.summary_counts = dict(summarizer_failures=0, summary_retries=0, summary_failures=0)
        self.last_summary = None
        self.timings = dict(summary_seconds=0., score_compress_seconds=0., encode_seconds=0.,
                            summarizer_vision_seconds=0.)

    def clear_segment(self):
        self.features, self.frame_info, self.summarizer_features = [], [], []
        self.summarizer_error = ''
        if self.cache is not None:
            self.cache.clear_frame_queries()

    def _summary_length(self, features, frames):
        return self.main_summarizer.context_length(features, frames)

    @staticmethod
    def _recoverable_error(exc):
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            raise exc
        return f'{type(exc).__name__}: {exc}'[:256]

    def _external_feature(self, image):
        began = time.monotonic()
        try:
            self.check_cancel()
            with measure(self.profiler, 'summarizer_vision_encoding'):
                return self.summarizer.encode_frame(image), ''
        except (ValueError, RuntimeError) as exc:
            return None, self._recoverable_error(exc)
        finally:
            self.timings['summarizer_vision_seconds'] += time.monotonic()-began

    def _frame_features(self, image):
        pixels = self.processor.video_processor(videos=[image], do_sample_frames=False,
                    return_tensors='pt').pixel_values_videos.to(self.device, self.dtype)
        output = self.model.model.get_video_features(pixel_values=pixels,
                    vision_feature_layer=self.model.config.vision_feature_layer,
                    vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
                    return_dict=True)
        feature = output.pooler_output.reshape(1, -1, self.decoder.config.hidden_size)
        raw = (selected_vision_features(output, self.model.config.vision_feature_layer,
                                       self.model.config.vision_feature_select_strategy)[0]
               if self.compression_enabled and not self.framewise_scoring else None)
        return feature, raw

    @torch.inference_mode()
    @stage('video_encoding')
    def append_frame(self, image, timestamp):
        self.check_cancel()
        began = time.monotonic()
        closed_seconds = 0.
        with measure(self.profiler, 'vision_encoding'):
            feature, raw = self._frame_features(image)
            if feature.shape[1] != self.frame_tokens:
                raise ValueError(f'Expected {self.frame_tokens} frame tokens; got {feature.shape[1]}')
        info = dict(index=self.cache.next_id, timestamp=float(timestamp))
        summary_feature = None
        if self.compression_enabled and not self.framewise_scoring:
            reserve = self.config['summary_max_new_tokens']
            with measure(self.profiler, 'segmentation'):
                boundary = self.segmenter.push(raw)
                context_full = (self.scoring_strategy == 'summary' and
                    self._summary_length(self.features+[feature], self.frame_info+[info]) + reserve > self.main_summarizer.context_limit)
            if self.frame_info and (boundary or context_full):
                close_started = time.monotonic()
                self.close_segment(reset_segmenter=False)
                closed_seconds += time.monotonic()-close_started
                self.segmenter.count = 1
            if (self.scoring_strategy == 'summary' and
                    self._summary_length([feature], [info]) + reserve > self.main_summarizer.context_limit):
                raise ValueError('Even one frame plus summary prompt exceeds the model context')
            if self.summarizer is not None and not self.summarizer_error:
                summary_feature, failure = self._external_feature(image)
                external_full = False
                if not failure:
                    try:
                        length = self.summarizer.context_length(self.summarizer_features+[summary_feature], self.frame_info+[info])
                        external_full = length + reserve > self.summarizer.context_limit
                        if self.summarizer.context_length([summary_feature], [info]) + reserve > self.summarizer.context_limit:
                            raise ValueError('One frame exceeds summarizer context capacity')
                    except (ValueError, RuntimeError) as exc:
                        failure = self._recoverable_error(exc)
                if self.features and external_full:
                    close_started = time.monotonic()
                    self.close_segment(reset_segmenter=False)
                    closed_seconds += time.monotonic()-close_started
                    self.segmenter.count = 1
                if failure:
                    self.summarizer_error = failure
                    self.summarizer_features = []
                    summary_feature = None
        is_frame_query_mode = self.scoring_strategy in ('frame_mean_query', 'frame_info_nucleus')
        need_ib_signals = (
            self.compression_enabled
            and self.rate_policy == 'info_bottleneck'
            and self.cache.compression_granularity == 'head'
            and not self.cache.offload_enabled
        )
        with measure(self.profiler, 'encoding_prefix'):
            contexts = self.encoding_prefix.contexts(self.cache,
                capture_scores=self.compression_enabled,
                capture_frame_query=self.compression_enabled and (self.scoring_strategy == 'frame_mean_query' or need_ib_signals),
                capture_query_stats=self.compression_enabled and (self.scoring_strategy == 'frame_info_nucleus' or need_ib_signals),
                capture_prefix_surprise=need_ib_signals,
                max_position_embeddings=getattr(self.decoder.config, 'max_position_embeddings', None),
                position_bias=getattr(self.decoder, 'position_bias', None))
        self._set_window('encode')
        self.decoder(inputs_embeds=feature, past_key_values=contexts, use_cache=True, return_dict=True)
        # Single-pass fast path for frame-local headwise scoring with batch_size=1:
        # avoids intermediate unclassified Frame and transient score_key/score_query ledger churn.
        if (self.compression_enabled and self.framewise_scoring
                and is_frame_query_mode
                and self.frame_score_batch_size == 1
                and self.cache.compression_granularity == 'head'
                and not self.frame_info and not self.cache._open_ids):
            captured = [context.captured for context in contexts]
            s_keys = [context.score_key for context in contexts]
            f_queries = [context.frame_query for context in contexts]
            p_surps = [context.prefix_surprise for context in contexts] if need_ib_signals else None
            rope_start = contexts[0].position_start
            del contexts
            self.timings['encode_seconds'] += time.monotonic() - began - closed_seconds
            self.check_cancel()
            commit_began = time.monotonic()
            record = dict(segment_id=self.cache.segment_id, scoring_strategy=self.scoring_strategy,
                          rate_policy=self.rate_policy,
                          summary_enabled=False, scoring_scope='frame', scored_frames=1)
            with measure(self.profiler, 'segment_commit'):
                try:
                    self.cache.append_and_close_frame(
                        timestamp, captured, score_keys=s_keys, frame_queries=f_queries,
                        scoring_strategy=self.scoring_strategy, prefix_surprises=p_surps,
                        rope_start=rope_start, _take_ownership=True, return_stats=False,
                    )
                finally:
                    del captured, s_keys, f_queries, p_surps
                    self.encoding_prefix.prune(self.cache.frames)
                    self.clear_segment()
            self.timings['score_compress_seconds'] += time.monotonic() - commit_began
            self.last_summary = record
            if self.cache.last_event is not None:
                self.cache.last_event.update(record)
            return
        self.cache.append_frame(timestamp, [context.captured for context in contexts],
                                score_keys=[context.score_key for context in contexts] if self.compression_enabled else None,
                                frame_queries=[context.frame_query for context in contexts]
                                    if self.compression_enabled and (is_frame_query_mode or need_ib_signals) else None,
                                prefix_surprises=[context.prefix_surprise for context in contexts]
                                    if need_ib_signals else None,
                                rope_start=contexts[0].position_start,
                                _take_ownership=True)
        del contexts
        if not self.compression_enabled:
            self.cache.close_uncompressed_segment(return_stats=False)
            self.timings['encode_seconds'] += time.monotonic()-began
            return
        if self.scoring_strategy == 'summary':
            self.features.append(feature.detach().clone())
        if summary_feature is not None:
            self.summarizer_features.append(summary_feature)
        self.frame_info.append(info)
        self.timings['encode_seconds'] += time.monotonic()-began-closed_seconds
        if (self.cache.persistent_bytes() >= self.cache.budget or
                (len(self.frame_info) >= self.frame_score_batch_size if self.framewise_scoring else
                 self.segmenter.count >= self.segmenter.max_frames)):
            self.close_segment(return_stats=False)

    @torch.inference_mode()
    @stage('segment_commit')
    def close_segment(self, reset_segmenter=True, *, return_stats=True):
        """Flush pending frames; in framewise mode this commits a scoring batch."""
        self.check_cancel()
        if not self.compression_enabled:
            return self.stats(self.cache.close_uncompressed_segment(return_stats=return_stats)) if return_stats else self.cache.close_uncompressed_segment(return_stats=False)
        if not self.frame_info:
            return self.stats() if return_stats else None
        if self.scoring_strategy in ('frame_mean_query', 'frame_info_nucleus'):
            began = time.monotonic()
            record = dict(segment_id=self.cache.segment_id, scoring_strategy=self.scoring_strategy,
                          rate_policy=self.rate_policy,
                          summary_enabled=False, scoring_scope='frame' if self.framewise_scoring else 'segment',
                          scored_frames=len(self.frame_info))
            try:
                cache_stats = self.cache.close_segment(None, scoring_strategy=self.scoring_strategy,
                                                       return_stats=return_stats)
            finally:
                self.encoding_prefix.prune(self.cache.frames)
                self.clear_segment()
            self.timings['score_compress_seconds'] += time.monotonic()-began
            self.last_summary = record
            if self.cache.last_event is not None:
                self.cache.last_event.update(record)
                if cache_stats is not None:
                    cache_stats['last_event'] = dict(self.cache.last_event)
            if reset_segmenter and self.segmenter is not None:
                self.segmenter.close()
            return self.stats(cache_stats) if return_stats else None
        began = time.monotonic()
        queries, error, text = None, '', ''
        first_error = self.summarizer_error
        retried = False
        source = self.summarizer.model_path if self.summarizer is not None else self.main_summarizer.model_path
        try:
            with measure(self.profiler, 'summary_generation'):
                if self.summarizer is not None:
                    if not first_error:
                        try:
                            text = self.summarizer.generate(self.summarizer_features, self.frame_info,
                                self.config['summary_max_new_tokens'], self.check_cancel).strip()
                            if not text:
                                first_error = 'summary_empty'
                        except (ValueError, RuntimeError) as exc:
                            first_error = self._recoverable_error(exc)
                    if first_error:
                        self.summary_counts['summarizer_failures'] += 1
                        self.summary_counts['summary_retries'] += 1
                        retried = True
                if self.summarizer is None or retried:
                    source = self.main_summarizer.model_path
                    text = self.main_summarizer.generate(self.features, self.frame_info,
                        self.config['summary_max_new_tokens'], self.check_cancel).strip()
                if not text:
                    error = 'summary_empty'
            if text:
                with native_decoder(self.decoder), measure(self.profiler, 'summary_query'):
                    content = self.tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.to(self.device)
                    combined = torch.cat([self.prefix, content], 1)
                    queries = [None]*len(self.decoder.layers)
                    def capture(layer, states):
                        attention = self.decoder.layers[layer].self_attn
                        queries[layer] = states[0, self.prefix.shape[1]:].reshape(-1,
                            attention.config.num_attention_heads, attention.head_dim).detach().clone()
                    with capture_queries(self.decoder, capture):
                        self.decoder(input_ids=combined, use_cache=False, return_dict=True)
        except (ValueError, RuntimeError) as exc:
            error = self._recoverable_error(exc)
            queries = None
        self.timings['summary_seconds'] += time.monotonic()-began
        if error:
            self.summary_counts['summary_failures'] += 1
        record = dict(segment_id=self.cache.segment_id, scoring_strategy=self.scoring_strategy,
                      summary_enabled=True, summary=text, summary_source=source,
                      summarizer_error=first_error, summary_retried=retried,
                      summary_retry_succeeded=bool(text) if retried else None, summary_error=error)
        began = time.monotonic()
        try:
            cache_stats = self.cache.close_segment(queries, error)
        finally:
            self.encoding_prefix.prune(self.cache.frames)
            self.clear_segment()
        self.timings['score_compress_seconds'] += time.monotonic()-began
        # Store only the latest record; observation copies each commit into its artifact.
        self.last_summary = record
        if self.cache.last_event is not None:
            self.cache.last_event.update(record)
            cache_stats['last_event'] = dict(self.cache.last_event)
        if reset_segmenter:
            self.segmenter.close()
        stats = self.stats(cache_stats)
        stats.update(record)
        return stats

    def _qa_budget_tokens(self, snapshot):
        """Per-KV-head surviving-token budget for QA retrieval, decoupled from storage budget_tokens."""
        explicit = self.config.get('qa_budget_tokens')
        if explicit is not None:
            return int(explicit)
        topk = self.config.get('topk')
        if topk is None:
            return self.config.get('budget_tokens')
        sink_length = snapshot.sink[0][0].shape[1]
        if self.frame_tokens is not None:
            unit_tokens = self.frame_tokens
        elif snapshot.frames:
            unit_tokens = max(f.token_count for f in snapshot.frames)
        else:
            unit_tokens = 196
        return sink_length + int(topk) * unit_tokens

    @torch.inference_mode()
    @stage('answer_generation')
    def answer(self, snapshot, question, on_retrieved, *, prompt=None, max_new_tokens=None):
        """Complete retrieval and generation before allowing further video encoding."""
        began = time.monotonic()
        limit = self.config['max_new_tokens'] if max_new_tokens is None else max_new_tokens
        qa_budget = self._qa_budget_tokens(snapshot)
        rotary_tables = {}
        hits = set()
        head_activations = {}
        ids = self._question_ids(question).to(self.device)
        prompt_ids = self._question_ids(question_prompt(self.family, question) if prompt is None else prompt)
        max_pos = getattr(self.decoder.config, 'max_position_embeddings', None)
        qa_reserved = max(ids.shape[-1], prompt_ids.shape[-1]) + limit
        contexts = [RetrieveLayer(snapshot, layer, self.config['topk'], hits, getattr(self, 'profiler', None),
                                  rotary_tables=rotary_tables,
                                  max_position_embeddings=max_pos, qa_reserved_tokens=qa_reserved,
                                  head_activations=head_activations,
                                  budget_tokens=qa_budget)
                    for layer in range(len(self.decoder.layers))]
        qa_prefix_tokens = None
        if qa_budget is not None:
            sink_length = snapshot.sink[0][0].shape[1]
            protected = set(snapshot.recent_ids)
            recent_tokens = sum(f.token_count for f in snapshot.frames if f.frame_id in protected)
            qa_prefix_tokens = max(qa_budget, sink_length + recent_tokens) + max(ids.shape[-1], prompt_ids.shape[-1])
        self._set_window('qa', max_new_tokens=limit, qa_prefix_tokens=qa_prefix_tokens)
        with measure(getattr(self, 'profiler', None), 'retrieval'):
            result = self.decoder(input_ids=ids, past_key_values=contexts, use_cache=True, return_dict=True)
        past = result.past_key_values
        del result, contexts, snapshot, rotary_tables
        if getattr(on_retrieved, '_accepts_head_activations', False):
            on_retrieved(hits, head_activations)
        else:
            on_retrieved(hits)
        output = self.decoder(input_ids=prompt_ids.to(self.device),
                              past_key_values=past, use_cache=True, return_dict=True)
        del past
        tokens, reason = greedy_token_ids(self.decoder, self.model.lm_head, output,
                         limit, self._stop_token_ids(), getattr(self, 'check_cancel', lambda: None))
        answer = self.tokenizer.decode(
            tokens,
            skip_special_tokens=True,
            spaces_between_special_tokens=False,
            clean_up_tokenization_spaces=True,
        )
        return dict(answer=answer,
                    hit_frames=sorted(hits), finish_reason=reason, qa_seconds=time.monotonic()-began,
                    inference_pid=os.getpid(),
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    gpu_peak_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else 0)

    def stats(self, cache_stats=None):
        result = self.cache.memory_stats() if cache_stats is None else dict(cache_stats)
        result.update(self.timings)
        result['scoring_strategy'] = self.scoring_strategy
        result['rate_policy'] = self.rate_policy
        result['scoring_scope'] = 'frame' if self.framewise_scoring else 'segment'
        result['frame_score_batch_size'] = self.frame_score_batch_size
        result['encoding_prefix_working_bytes'] = self.encoding_prefix.working_bytes
        result['inference_pid'] = os.getpid()
        result['model_instances'] = 1 + (self.summarizer is not None)
        extra_bytes = self.summarizer.parameter_bytes if self.summarizer is not None else 0
        result['model_parameter_bytes'] = self._model_parameter_bytes + extra_bytes
        result['summarizer_parameter_bytes'] = extra_bytes
        result['summarizer_model_path'] = self.summarizer.model_path if self.summarizer is not None else None
        result.update(self.summary_counts)
        result['last_summary'] = self.last_summary
        result['feature_working_bytes'] = sum(x.untyped_storage().nbytes()
                                            for x in self.features + self.summarizer_features)
        result['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        result['gpu_peak_bytes'] = torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else 0
        return result
