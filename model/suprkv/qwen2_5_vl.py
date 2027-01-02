"""Native Qwen2.5-VL frontend for SuPr-KV: dynamic aspect ratio, 2-frame temporal patches, and 3D M-RoPE."""
import math
import time

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

from observation.segments import SUMMARY_SYSTEM, summary_prompt
from .onevision import OneVisionEngine
from .profiling import measure, stage
from .rotary import build_video_mrope_positions
from .summarizer import OneVisionSummarizer


# Per-temporal-patch visual token cap for short (2-frame) Qwen2.5-VL clips.
# Checkpoint preprocessor_config.json sets max_pixels (~12.8M) for whole videos;
# without a per-patch cap, 1080p/2.5K 2-frame clips stay unscaled (~2691/5187
# tokens/patch), exceeding protected recent-frame budgets and Triton fast paths.
DEFAULT_MAX_PATCH_TOKENS = 512


def resolve_mrope_section(decoder, model_config=None) -> tuple[int, int, int]:
    """Read (s_t, s_h, s_w) from the checkpoint config; fallback to Qwen2.5-VL default."""
    candidates = [getattr(decoder, 'config', None), model_config, getattr(model_config, 'text_config', None)]
    for cfg in candidates:
        if cfg is None:
            continue
        for attr in ('rope_parameters', 'rope_scaling'):
            mapping = getattr(cfg, attr, None)
            if isinstance(mapping, dict):
                sec = mapping.get('mrope_section')
                if isinstance(sec, (list, tuple)) and len(sec) == 3:
                    return tuple(int(x) for x in sec)
    return (16, 24, 24)


def _infer_grid_hw(feature: torch.Tensor, frame_info: dict) -> tuple[int, int]:
    grid_hw = frame_info.get('grid_hw') if isinstance(frame_info, dict) else None
    if grid_hw is not None:
        return int(grid_hw[0]), int(grid_hw[1])
    tokens = int(feature.shape[1])
    side = math.isqrt(tokens)
    if side * side == tokens:
        return side, side
    return 1, tokens


class Qwen2_5_VLSummarizer(OneVisionSummarizer):
    """Reuse per-patch visual features with native Qwen2.5-VL video 3D M-RoPE for summaries."""
    family = 'qwen2_5_vl'

    def prompt_ids(self, frames):
        prefix = f'<|im_start|>system\n{SUMMARY_SYSTEM}<|im_end|>\n<|im_start|>user\n<|vision_start|>'
        suffix = f'<|vision_end|>\n{summary_prompt(frames)}<|im_end|>\n<|im_start|>assistant\n'
        return tuple(self.tokenizer(text, return_tensors='pt').input_ids.to(self.device)
                     for text in (prefix, suffix))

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

    def _inputs_and_positions(self, features, frames):
        if not features or len(features) != len(frames):
            raise ValueError('Summary requires one feature per temporal patch')
        prefix, suffix = self.prompt_ids(frames)
        embed = self.decoder.get_input_embeddings()
        prefix_len = int(prefix.shape[1])
        suffix_len = int(suffix.shape[1])
        tokens_per_second = float(getattr(self.model.config.vision_config, 'tokens_per_second', 2))
        first_ts = float(frames[0].get('t_start', frames[0].get('timestamp', 0.0)))

        pos_parts = [torch.arange(prefix_len, dtype=torch.long, device=self.device).view(1, -1).expand(3, -1)]
        inputs = [embed(prefix)]
        max_video_pos = prefix_len - 1
        for feature, info in zip(features, frames):
            grid_h, grid_w = _infer_grid_hw(feature, info)
            if feature.shape[1] != grid_h * grid_w:
                raise ValueError(f'Summary feature length {feature.shape[1]} != grid {grid_h}x{grid_w}')
            ts = float(info.get('t_start', info.get('timestamp', 0.0)))
            t_pos = prefix_len + int(math.floor(max(0.0, ts - first_ts) * tokens_per_second + 1e-6))
            pos_parts.append(build_video_mrope_positions(t_pos, grid_h, grid_w, prefix_len, self.device))
            max_video_pos = max(max_video_pos, t_pos, prefix_len + max(grid_h, grid_w) - 1)
            inputs.append(feature.to(self.device, self.dtype))

        suffix_start = max_video_pos + 1
        pos_parts.append(
            torch.arange(suffix_start, suffix_start + suffix_len, dtype=torch.long, device=self.device)
            .view(1, -1).expand(3, -1)
        )
        inputs.append(embed(suffix))
        positions = torch.cat(pos_parts, dim=1).unsqueeze(1).contiguous()
        return torch.cat(inputs, dim=1), positions

    @torch.inference_mode()
    def generate(self, features, frames, max_new_tokens, check_cancel):
        if max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        check_cancel()
        stop_ids = self._stop_token_ids()
        with self.decoder_context():
            inputs, positions = self._inputs_and_positions(features, frames)
            output = self.decoder(inputs_embeds=inputs, position_ids=positions,
                                  use_cache=True, return_dict=True)
            next_position = int(positions.max()) + 1
            tokens = []
            for step in range(max_new_tokens):
                check_cancel()
                token = int(self.model.lm_head(output.last_hidden_state[:, -1:])[0, -1].argmax())
                tokens.append(token)
                if token in stop_ids or step + 1 == max_new_tokens:
                    break
                output = self.decoder(
                    input_ids=torch.tensor([[token]], device=self.device),
                    position_ids=torch.full((3, 1, 1), next_position + step, device=self.device),
                    past_key_values=output.past_key_values, use_cache=True, return_dict=True)
        return self.tokenizer.decode(tokens, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False).strip()


class Qwen2_5_VLEngine(OneVisionEngine):
    """Native Qwen2.5-VL engine with dynamic spatial resolution, 2-frame temporal patches, and 3D M-RoPE."""
    family = 'qwen2_5_vl'
    frame_tokens = None
    model_class = Qwen2_5_VLForConditionalGeneration
    processor_class = Qwen2_5_VLProcessor
    summarizer_class = Qwen2_5_VLSummarizer

    def _configure_position_bias(self):
        self.mrope_section = resolve_mrope_section(self.decoder, self.model.config)
        self.decoder.position_bias.mrope_section = self.mrope_section
        vision = self.model.config.vision_config
        self.temporal_patch_size = max(1, int(getattr(vision, 'temporal_patch_size', 2)))
        self.tokens_per_second = float(getattr(vision, 'tokens_per_second', 2))
        patch_size = max(1, int(getattr(vision, 'patch_size', 14)))
        spatial_merge = max(1, int(getattr(vision, 'spatial_merge_size', 2)))
        token_pixels = (patch_size * spatial_merge) ** 2
        max_patch_tokens = self.config.get('qwen_max_patch_tokens', DEFAULT_MAX_PATCH_TOKENS)
        self._video_processor_size = self._resolve_video_processor_size(max_patch_tokens, token_pixels)

    def _resolve_video_processor_size(self, max_patch_tokens: int | None, token_pixels: int) -> dict | None:
        if max_patch_tokens is None:
            return None
        if isinstance(max_patch_tokens, bool) or not isinstance(max_patch_tokens, int) or max_patch_tokens < 1:
            raise ValueError('qwen_max_patch_tokens must be a positive integer or null')
        cap_pixels = max_patch_tokens * token_pixels
        size = getattr(getattr(self.processor, 'video_processor', None), 'size', None)
        longest = size.get('longest_edge') if isinstance(size, dict) else getattr(size, 'longest_edge', None)
        shortest = size.get('shortest_edge') if isinstance(size, dict) else getattr(size, 'shortest_edge', None)
        if longest is not None and int(longest) <= cap_pixels:
            return None
        min_pixels = min(int(shortest), cap_pixels) if shortest is not None else min(4 * token_pixels, cap_pixels)
        return {'shortest_edge': min_pixels, 'longest_edge': cap_pixels}

    def reset(self):
        self._pending_frames = []
        self._first_timestamp = None
        self._last_t_pos = None
        self._expected_frame_shape = None
        super().reset()

    def _encode_clip_features(self, frames):
        clip = torch.stack(frames)
        processor_kwargs = dict(
            videos=[clip],
            input_data_format='channels_last',
            do_sample_frames=False,
            return_tensors='pt',
        )
        if self._video_processor_size is not None:
            processor_kwargs['size'] = self._video_processor_size
        batch = self.processor.video_processor(**processor_kwargs)
        grid = batch.video_grid_thw
        if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
            raise ValueError(f'Expected single temporal patch from Qwen2.5-VL video processor; got grid {grid.tolist()}')
        spatial_merge = int(self.model.config.vision_config.spatial_merge_size)
        grid_h = int(grid[0, 1]) // spatial_merge
        grid_w = int(grid[0, 2]) // spatial_merge
        visual = self.model.model.visual
        output = self.model.model.get_video_features(
            pixel_values_videos=batch.pixel_values_videos.to(visual.device, visual.dtype),
            video_grid_thw=grid.to(visual.device),
            return_dict=True,
        )
        pooled = output.pooler_output
        tokens = pooled[0] if isinstance(pooled, (tuple, list)) else pooled
        feature = tokens.reshape(1, -1, self.decoder.config.hidden_size).to(self.device, self.dtype)
        if feature.shape[1] != grid_h * grid_w:
            raise ValueError(f'Expected {grid_h * grid_w} visual tokens for grid {(grid_h, grid_w)}; got {feature.shape[1]}')
        return feature, feature[0], (grid_h, grid_w)

    @torch.inference_mode()
    def append_frame(self, image, timestamp):
        self.check_cancel()
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError('Frame timestamp must be finite')
        frame = torch.as_tensor(image)
        if frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError('Expected an RGB frame with shape (H, W, 3)')
        if self._expected_frame_shape is not None and tuple(frame.shape) != self._expected_frame_shape:
            raise ValueError('Frames in a video must have the same shape')
        self._expected_frame_shape = tuple(frame.shape)
        self._pending_frames.append((frame.detach().cpu().clone(), timestamp))
        if len(self._pending_frames) >= self.temporal_patch_size:
            self.flush_pending_frames()

    @torch.inference_mode()
    def flush_pending_frames(self):
        """Encode buffered frames as one native temporal patch (pads a single tail frame with no lookahead)."""
        if not self._pending_frames:
            return
        batch = self._pending_frames
        self._pending_frames = []
        frames = [item[0] for item in batch]
        ts_start, ts_end = batch[0][1], batch[-1][1]
        if self._first_timestamp is None:
            self._first_timestamp = ts_start
        t_offset = int(math.floor(max(0.0, ts_start - self._first_timestamp) * self.tokens_per_second + 1e-6))
        t_pos = self.sink_tokens + t_offset
        if self._last_t_pos is not None and t_pos <= self._last_t_pos:
            t_pos = self._last_t_pos + 1
        self._last_t_pos = t_pos
        self._encode_temporal_patch(frames, ts_start=ts_start, ts_end=ts_end, t_pos=t_pos)

    @torch.inference_mode()
    @stage('video_encoding')
    def _encode_temporal_patch(self, frames, *, ts_start, ts_end, t_pos):
        self.check_cancel()
        began = time.monotonic()
        closed_seconds = 0.
        with measure(self.profiler, 'vision_encoding'):
            feature, raw, grid_hw = self._encode_clip_features(frames)
        info = dict(index=self.cache.next_id, timestamp=float(ts_end),
                    t_start=float(ts_start), grid_hw=grid_hw)
        summary_feature = None
        if self.compression_enabled and not self.framewise_scoring:
            reserve = self.config['summary_max_new_tokens']
            with measure(self.profiler, 'segmentation'):
                boundary = self.segmenter.push(raw)
                context_full = (self.scoring_strategy == 'summary' and
                    self._summary_length(self.features + [feature], self.frame_info + [info]) + reserve
                    > self.main_summarizer.context_limit)
            if self.frame_info and (boundary or context_full):
                close_started = time.monotonic()
                self.close_segment(reset_segmenter=False)
                closed_seconds += time.monotonic() - close_started
                self.segmenter.count = 1
            if (self.scoring_strategy == 'summary' and
                    self._summary_length([feature], [info]) + reserve > self.main_summarizer.context_limit):
                raise ValueError('Even one temporal patch plus summary prompt exceeds the model context')
            if self.summarizer is not None and not self.summarizer_error:
                summary_feature, failure = self._external_feature(frames[-1].numpy())
                external_full = False
                if not failure:
                    try:
                        length = self.summarizer.context_length(
                            self.summarizer_features + [summary_feature], self.frame_info + [info])
                        external_full = length + reserve > self.summarizer.context_limit
                        if self.summarizer.context_length([summary_feature], [info]) + reserve > self.summarizer.context_limit:
                            raise ValueError('One temporal patch exceeds summarizer context capacity')
                    except (ValueError, RuntimeError) as exc:
                        failure = self._recoverable_error(exc)
                if self.features and external_full:
                    close_started = time.monotonic()
                    self.close_segment(reset_segmenter=False)
                    closed_seconds += time.monotonic() - close_started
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
        positions_3d = build_video_mrope_positions(t_pos, grid_hw[0], grid_hw[1], self.sink_tokens, self.device)
        with measure(self.profiler, 'encoding_prefix'):
            contexts = self.encoding_prefix.contexts(
                self.cache,
                capture_scores=self.compression_enabled,
                capture_frame_query=self.compression_enabled and (self.scoring_strategy == 'frame_mean_query' or need_ib_signals),
                capture_query_stats=self.compression_enabled and (self.scoring_strategy == 'frame_info_nucleus' or need_ib_signals),
                capture_prefix_surprise=need_ib_signals,
                positions=positions_3d,
            )
        self._set_window('encode')
        self.decoder(inputs_embeds=feature, past_key_values=contexts, use_cache=True, return_dict=True)
        if (self.compression_enabled and self.framewise_scoring
                and is_frame_query_mode
                and self.frame_score_batch_size == 1
                and self.cache.compression_granularity == 'head'
                and not self.frame_info and not self.cache._open_ids):
            kv = [context.captured for context in contexts]
            sk = [context.score_key for context in contexts]
            fq = [context.frame_query for context in contexts]
            ps = [context.prefix_surprise for context in contexts] if need_ib_signals else None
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
                        ts_end, kv, score_keys=sk, frame_queries=fq,
                        scoring_strategy=self.scoring_strategy, prefix_surprises=ps,
                        rope_start=t_pos, grid_hw=grid_hw,
                        _take_ownership=True, return_stats=False,
                    )
                finally:
                    del kv, sk, fq, ps
                    self.encoding_prefix.prune(self.cache.frames)
                    self.clear_segment()
            self.timings['score_compress_seconds'] += time.monotonic() - commit_began
            self.last_summary = record
            if self.cache.last_event is not None:
                self.cache.last_event.update(record)
            return
        self.cache.append_frame(
            ts_end,
            [context.captured for context in contexts],
            score_keys=[context.score_key for context in contexts] if self.compression_enabled else None,
            frame_queries=[context.frame_query for context in contexts]
                if self.compression_enabled and (is_frame_query_mode or need_ib_signals) else None,
            prefix_surprises=[context.prefix_surprise for context in contexts]
                if need_ib_signals else None,
            rope_start=t_pos,
            grid_hw=grid_hw,
            _take_ownership=True,
        )
        del contexts
        if not self.compression_enabled:
            self.cache.close_uncompressed_segment(return_stats=False)
            self.timings['encode_seconds'] += time.monotonic() - began
            return
        if self.scoring_strategy == 'summary':
            self.features.append(feature.detach().clone())
        if summary_feature is not None:
            self.summarizer_features.append(summary_feature)
        self.frame_info.append(info)
        self.timings['encode_seconds'] += time.monotonic() - began - closed_seconds
        if (self.cache.persistent_bytes() >= self.cache.budget or
                (len(self.frame_info) >= self.frame_score_batch_size if self.framewise_scoring else
                 self.segmenter.count >= self.segmenter.max_frames)):
            self.close_segment(return_stats=False)

    @torch.inference_mode()
    @stage('segment_commit')
    def close_segment(self, reset_segmenter=True, *, return_stats=True):
        """Flush any odd buffered tail frame before committing the open segment."""
        self.flush_pending_frames()
        return super().close_segment(reset_segmenter=reset_segmenter, return_stats=return_stats)

    def stats(self, cache_stats=None):
        result = super().stats(cache_stats)
        result['pending_frames'] = len(self._pending_frames)
        result['temporal_patch_size'] = self.temporal_patch_size
        return result
