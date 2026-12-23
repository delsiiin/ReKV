"""HERMES hierarchical KV cache runtimes for LLaVA-OneVision and Qwen2.5-VL on Transformers 5."""
from typing import Sequence
import numpy as np
import torch
import torch.nn.functional as F
from logzero import logger
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

from model.loading import load_pretrained
from model.video_backbone import INITIAL_PROMPTS, model_family, preprocess_video, video_features
from .config import HermesConfig
from .pruning import (
    allocate_budget_by_depth,
    compute_keep_indices_from_visual_attentions,
    extract_mc_options,
    predict_next_queries,
    prune_kv_cache_by_attention,
)
from .reindex import (
    apply_rotary_delta_1d,
    apply_rotary_delta_3d,
    apply_rotary_pos_emb_1d,
    compute_cos_sin_1d,
    compute_cos_sin_3d,
    contiguous_dynamic_cache,
    extract_kv_tuples,
    get_cache_seq_len,
    get_cache_seq_len_per_layer,
    get_mrope_section,
    get_qwen2_5_vl_position_ids,
    make_dynamic_cache,
    rotary_delta,
    truncate_dynamic_cache,
)


QWEN_HERMES_SYSTEM_PROMPT = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'


class HermesBaseRuntime:
    """Shared streaming lifecycle, layer-wise hook dispatch, hierarchical pruning, and QA decoding."""

    family: str = ''
    is_3d_rope: bool = False

    def __init__(
        self,
        model,
        processor,
        config: HermesConfig | None = None,
        max_new_tokens: int | None = None,
        *,
        streaming: bool | None = None,
    ):
        self.model = model.eval()
        self.decoder = model.model.language_model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.config = config or HermesConfig()
        self.max_new_tokens = max_new_tokens
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        self.streaming = self.config.resolve_streaming() if streaming is None else bool(streaming)

        self.num_layers = int(self.decoder.config.num_hidden_layers)
        self.short_term_ratio = self.config.short_term_ratio
        self.long_term_ratio = self.config.long_term_ratio
        self.short_term_threshold = int(self.num_layers * self.short_term_ratio)
        self.long_term_threshold = int(self.num_layers * (1.0 - self.long_term_ratio))

        self._layer_position_ids: dict[int, torch.Tensor] = {}
        self._hook_handles: list = []
        self._register_forward_hooks()

        system_prompt = self._system_prompt()
        self.init_prompt_ids = self.tokenizer(system_prompt, return_tensors='pt').input_ids.to(self.device)
        self.visual_start_idx = int(self.init_prompt_ids.shape[-1])
        self.reset()

    def _system_prompt(self) -> str:
        raise NotImplementedError

    @property
    def kv_size(self) -> int:
        return self.config.kv_size

    @property
    def device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_prompt(self, query: str, mc: bool = False) -> str:
        prompt = f'\n{query}<|im_end|><|im_start|>assistant\n'
        if mc:
            prompt += 'Best option: ('
        return prompt

    def _register_forward_hooks(self):
        self._clear_forward_hooks()
        attn_impl = getattr(self.decoder.config, '_attn_implementation', None)

        def make_hook(layer_idx: int):
            def hook(module, args, kwargs):
                hidden_states = args[0] if args else kwargs.get('hidden_states')
                if layer_idx in self._layer_position_ids and hidden_states is not None:
                    layer_pos = self._layer_position_ids[layer_idx]
                    kwargs['position_embeddings'] = self.decoder.rotary_emb(hidden_states, layer_pos)
                    kwargs['position_ids'] = None if self.is_3d_rope else layer_pos

                attn_mask = kwargs.get('attention_mask')
                pkv = kwargs.get('past_key_values')
                if pkv is not None and hidden_states is not None:
                    past_len = pkv.layers[layer_idx].get_seq_length() if layer_idx < len(pkv.layers) else 0
                    q_len = hidden_states.shape[1]
                    kv_len = past_len + q_len
                    if isinstance(attn_mask, torch.Tensor) and attn_mask.ndim == 4:
                        if attn_mask.shape[-1] != kv_len:
                            q_idx = torch.arange(q_len, device=hidden_states.device)[:, None] + past_len
                            kv_idx = torch.arange(kv_len, device=hidden_states.device)[None, :]
                            bool_mask = (kv_idx <= q_idx)[None, None, :, :].expand(
                                hidden_states.shape[0], 1, q_len, kv_len
                            )
                            if attn_mask.dtype == torch.bool:
                                kwargs['attention_mask'] = bool_mask
                            else:
                                min_val = torch.finfo(attn_mask.dtype).min
                                kwargs['attention_mask'] = torch.where(
                                    bool_mask,
                                    torch.zeros((), device=hidden_states.device, dtype=attn_mask.dtype),
                                    min_val,
                                )
                    elif (
                        attn_mask is None
                        and q_len > 1
                        and past_len > 0
                        and getattr(self.decoder.config, '_attn_implementation', attn_impl) == 'sdpa'
                    ):
                        q_idx = torch.arange(q_len, device=hidden_states.device)[:, None] + past_len
                        kv_idx = torch.arange(kv_len, device=hidden_states.device)[None, :]
                        kwargs['attention_mask'] = (kv_idx <= q_idx)[None, None, :, :].expand(
                            hidden_states.shape[0], 1, q_len, kv_len
                        )
                return args, kwargs

            return hook

        for layer_idx, layer in enumerate(self.decoder.layers):
            handle = layer.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True)
            self._hook_handles.append(handle)

    def _clear_forward_hooks(self):
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []

    def clear_cache(self):
        self.pending = []
        self.kv_cache = None
        self.conv_history = []
        self._position_ids_cache = [None for _ in range(self.num_layers)]
        self._layer_position_ids.clear()
        self.last_encoded_frames = 0
        self.total_processed_frames = 0
        if self.device.type == 'cuda' and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def reset(self):
        self.clear_cache()

    def close(self):
        self.clear_cache()
        self._clear_forward_hooks()

    def calc_kv_cache_memory(self) -> int:
        if self.kv_cache is None:
            return 0
        total = 0
        for k, v in extract_kv_tuples(self.kv_cache):
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
        return total

    def _get_cache_seq_len_per_layer(self) -> list[int]:
        return get_cache_seq_len_per_layer(self.kv_cache, self.num_layers)

    def _sanitize_keep_indices(self, keep_indices_1d: torch.Tensor, seq_len: int) -> torch.Tensor:
        keep_indices_1d = keep_indices_1d.to(self.device, dtype=torch.long)
        keep_indices_1d = keep_indices_1d[(keep_indices_1d >= 0) & (keep_indices_1d < seq_len)]
        if keep_indices_1d.numel() == 0:
            return torch.tensor([0], device=self.device, dtype=torch.long)
        return torch.unique(keep_indices_1d, sorted=True)

    def allocate_budget_by_depth(self, total_budget: int, num_layers: int) -> list[int]:
        return allocate_budget_by_depth(total_budget, num_layers)

    @torch.inference_mode()
    def predict_next_question(self) -> tuple[str, str]:
        return predict_next_queries(self.conv_history)

    def prune_kv_cache_by_attention(
        self,
        attn_weights_local: Sequence[torch.Tensor],
        attn_weights_global: Sequence[torch.Tensor],
        attn_weights_mixed: Sequence[torch.Tensor],
        num_keep: int = 3000,
    ) -> list[list[int]]:
        return prune_kv_cache_by_attention(
            attn_weights_local,
            attn_weights_global,
            attn_weights_mixed,
            visual_start_idx=self.visual_start_idx,
            num_keep=num_keep,
            config=self.config,
            family=self.family,
            device=self.device,
        )

    def _compute_layer_attention_weights(
        self,
        inputs_embeds: torch.Tensor,
        layer_idx: int,
        past_k: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.inference_mode()
    def _compute_attention_scores_manually(self, input_ids: torch.Tensor, past_key_values) -> list[torch.Tensor]:
        inputs_embeds = self.get_input_embeddings()(input_ids)
        kv_tuples = extract_kv_tuples(past_key_values)
        return [
            self._compute_layer_attention_weights(inputs_embeds, layer_idx, kv_tuples[layer_idx][0])
            for layer_idx in range(self.num_layers)
        ]

    def _shrink_positions_and_rerotate_keys(self, keep_indices_per_layer: Sequence[Sequence[int] | torch.Tensor]):
        raise NotImplementedError

    @torch.inference_mode()
    def apply_kv_cache_pruning_strict(self, keep_indices_all_layers: Sequence[Sequence[int] | torch.Tensor]):
        if self.kv_cache is None:
            logger.warning('No KV-Cache to prune')
            return
        if not keep_indices_all_layers or len(keep_indices_all_layers[0]) == 0:
            logger.warning('Empty keep_indices; skip pruning')
            return
        self._shrink_positions_and_rerotate_keys(keep_indices_all_layers)
        logger.debug(f'Strict-shrunk KV cache. New length: {get_cache_seq_len(self.kv_cache)}')

    @torch.inference_mode()
    def pseudo_forward(self, local_question: str | None = None, global_question: str | None = None):
        if self.kv_cache is None:
            return
        current_k_states_len = get_cache_seq_len(self.kv_cache)
        if current_k_states_len <= self.kv_size or current_k_states_len <= self.visual_start_idx:
            return

        if local_question is None:
            local_question = 'What is happening in the video?'
        if global_question is None:
            global_question = 'What is the main topic of the video?'
        mixed_question = f'{local_question}; {global_question}'

        local_ids = torch.as_tensor(
            [self.tokenizer(local_question).input_ids], device=self.device, dtype=torch.long
        )
        global_ids = torch.as_tensor(
            [self.tokenizer(global_question).input_ids], device=self.device, dtype=torch.long
        )
        mixed_ids = torch.as_tensor(
            [self.tokenizer(mixed_question).input_ids], device=self.device, dtype=torch.long
        )

        embed = self.get_input_embeddings()
        local_embeds = embed(local_ids)
        global_embeds = embed(global_ids)
        mixed_embeds = embed(mixed_ids)

        q_len_local = local_ids.shape[1]
        q_len_global = global_ids.shape[1]
        q_len_mixed = mixed_ids.shape[1]

        kv_tuples = extract_kv_tuples(self.kv_cache)
        visual_attns: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            if layer_idx < self.short_term_threshold:
                q_embeds, q_len = local_embeds, q_len_local
            elif layer_idx >= self.long_term_threshold:
                q_embeds, q_len = global_embeds, q_len_global
            else:
                q_embeds, q_len = mixed_embeds, q_len_mixed
            layer_attn = self._compute_layer_attention_weights(q_embeds, layer_idx, kv_tuples[layer_idx][0])
            visual_attns.append(layer_attn[0].mean(dim=0)[:, self.visual_start_idx : -q_len].mean(dim=0))

        keep_indices_all_layers = compute_keep_indices_from_visual_attentions(
            visual_attentions_per_layer=visual_attns,
            visual_start_idx=self.visual_start_idx,
            num_keep=self.kv_size,
            config=self.config,
            family=self.family,
            device=self.device,
        )
        self.apply_kv_cache_pruning_strict(keep_indices_all_layers)

    @torch.inference_mode()
    def predict_and_compress(self):
        local_question, global_question = self.predict_next_question()
        self.pseudo_forward(local_question, global_question)

    def encode_init_prompt(self):
        raise NotImplementedError

    def encode_video_chunk(self, video_chunk):
        raise NotImplementedError

    @torch.inference_mode()
    def append_frame(self, frame, timestamp=None):
        del timestamp
        self.pending.append(frame)
        if len(self.pending) >= self.config.encode_chunk_size:
            self.flush()

    @torch.inference_mode()
    def flush(self):
        if not self.pending:
            return
        batch = list(self.pending)
        self.pending.clear()
        if self.kv_cache is None:
            self.encode_init_prompt()
        frames = np.stack(batch) if isinstance(batch[0], np.ndarray) else torch.stack(batch)
        self.encode_video_chunk(frames)
        self.predict_and_compress()

    @torch.inference_mode()
    def encode_video(self, video, encode_chunk_size: int | None = None):
        self.flush()
        if self.kv_cache is None:
            self.encode_init_prompt()
        chunk_size = encode_chunk_size or self.config.encode_chunk_size
        if chunk_size < 1:
            raise ValueError('encode_chunk_size must be positive')
        num_frames = len(video)
        for start in range(0, num_frames, chunk_size):
            self.encode_video_chunk(video[start : start + chunk_size])
            self.predict_and_compress()

    def _prepare_text_step_positions(self, q_len: int, batch: int) -> tuple[list[int], torch.Tensor]:
        raise NotImplementedError

    def _append_text_step_positions(self, offsets: list[int], q_len: int):
        raise NotImplementedError

    def _truncate_position_ids_cache(self, target_lengths: list[int]):
        raise NotImplementedError

    @torch.inference_mode()
    def question_answering(
        self,
        input_text: dict,
        max_new_tokens: int = 128,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
        pseudo_forward: bool = False,
        retrieved_indices=None,
    ) -> str:
        del retrieved_indices
        self.flush()
        if self.kv_cache is None:
            self.encode_init_prompt()

        limit = max_new_tokens if self.max_new_tokens is None else (
            self.max_new_tokens if max_new_tokens is None else min(max_new_tokens, self.max_new_tokens)
        )
        if limit < 1:
            raise ValueError('max_new_tokens must be positive')

        temp = self.config.temperature if temperature is None else float(temperature)
        rep_penalty = self.config.repetition_penalty if repetition_penalty is None else float(repetition_penalty)

        eos_ids = self.tokenizer.eos_token_id
        stop_token_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
        output_ids: list[int] = []

        prompt = input_text['prompt']
        input_ids = torch.as_tensor([self.tokenizer(prompt).input_ids], device=self.device, dtype=torch.long)
        inputs_embeds = self.get_input_embeddings()(input_ids)
        q_len_prefill = int(inputs_embeds.shape[1])
        batch = int(inputs_embeds.shape[0])

        past_lens_prefill = self._get_cache_seq_len_per_layer()
        try:
            offsets_prefill, default_pos = self._prepare_text_step_positions(q_len_prefill, batch)
            try:
                out = self.decoder(
                    inputs_embeds=inputs_embeds,
                    use_cache=True,
                    past_key_values=self.kv_cache,
                    position_ids=default_pos,
                    return_dict=True,
                )
            finally:
                self._layer_position_ids.clear()

            past_key_values = out.past_key_values
            logits = self.model.lm_head(out.last_hidden_state[:, -1:, :])
            self._append_text_step_positions(offsets_prefill, q_len_prefill)

            for step in range(limit):
                last_token_logits = logits[0, -1, :].clone()

                if rep_penalty != 1.0 and output_ids:
                    for token_id in set(output_ids):
                        if last_token_logits[token_id] < 0:
                            last_token_logits[token_id] *= rep_penalty
                        else:
                            last_token_logits[token_id] /= rep_penalty

                if temp == 0.0:
                    _, indices = torch.topk(last_token_logits, 1)
                    token = int(indices[0].item())
                else:
                    scaled_logits = last_token_logits / temp
                    scaled_logits = torch.nan_to_num(
                        scaled_logits, nan=-float('inf'), posinf=float('inf'), neginf=-float('inf')
                    )
                    probs = F.softmax(scaled_logits, dim=-1)
                    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
                    probs_sum = probs.sum()
                    if probs_sum > 0:
                        probs = probs / probs_sum
                        token = int(torch.multinomial(probs, num_samples=1).item())
                    else:
                        _, indices = torch.topk(last_token_logits, 1)
                        token = int(indices[0].item())

                output_ids.append(token)
                if token in stop_token_ids or step == limit - 1:
                    break

                step_offsets, step_default_pos = self._prepare_text_step_positions(1, 1)
                try:
                    out = self.decoder(
                        input_ids=torch.as_tensor([[token]], device=self.device, dtype=torch.long),
                        use_cache=True,
                        past_key_values=past_key_values,
                        position_ids=step_default_pos,
                        return_dict=True,
                    )
                finally:
                    self._layer_position_ids.clear()

                logits = self.model.lm_head(out.last_hidden_state[:, -1:, :])
                past_key_values = out.past_key_values
                self._append_text_step_positions(step_offsets, 1)

            output = self.tokenizer.decode(
                output_ids,
                skip_special_tokens=True,
                spaces_between_special_tokens=False,
                clean_up_tokenization_spaces=True,
            )

            if not pseudo_forward:
                current_question = input_text.get('question', prompt)
                current_options = extract_mc_options(input_text.get('formatted_question'))
                self.conv_history.append((current_question, output, current_options))

            return output
        finally:
            self._layer_position_ids.clear()
            self.kv_cache = truncate_dynamic_cache(self.kv_cache, past_lens_prefill)
            self._truncate_position_ids_cache(past_lens_prefill)


class HermesOneVisionRuntime(HermesBaseRuntime):
    """HERMES 1D RoPE hierarchical memory runtime for LLaVA-OneVision."""

    family = 'onevision'
    is_3d_rope = False

    @classmethod
    def load(
        cls,
        model_path: str,
        config: HermesConfig | None = None,
        max_new_tokens: int | None = None,
        *,
        streaming: bool | None = None,
        device: str | None = None,
    ):
        from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor

        processor = LlavaOnevisionProcessor.from_pretrained(model_path)
        if hasattr(processor, 'tokenizer'):
            processor.tokenizer.padding_side = 'left'
        dtype = torch.float32 if device == 'cpu' else torch.float16
        model = load_pretrained(LlavaOnevisionForConditionalGeneration, model_path, device=device, dtype=dtype)
        return cls(model, processor, config, max_new_tokens, streaming=streaming)

    def _system_prompt(self) -> str:
        return INITIAL_PROMPTS['onevision']

    def _build_position_ids(self, past_len: int, q_len: int, batch: int) -> torch.Tensor:
        pos_1d = torch.arange(past_len, past_len + q_len, device=self.device, dtype=torch.long)
        return pos_1d.view(1, -1).expand(batch, -1)

    def _get_next_start_pos_per_layer(self) -> list[int]:
        next_pos: list[int] = []
        for layer_idx in range(self.num_layers):
            cache = self._position_ids_cache[layer_idx]
            if cache is not None and cache.numel() > 0:
                next_pos.append(int(cache[-1].item()) + 1)
            else:
                next_pos.append(0)
        return next_pos

    def _append_position_ids_layer(self, layer_idx: int, start: int, length: int):
        new_pos = torch.arange(start, start + length, device=self.device, dtype=torch.long)
        if self._position_ids_cache[layer_idx] is None:
            self._position_ids_cache[layer_idx] = new_pos
        else:
            self._position_ids_cache[layer_idx] = torch.cat([self._position_ids_cache[layer_idx], new_pos], dim=0)

    def _append_position_ids(self, start_per_layer: int | Sequence[int], length: int):
        if isinstance(start_per_layer, int):
            for layer_idx in range(self.num_layers):
                self._append_position_ids_layer(layer_idx, start_per_layer, length)
        else:
            for layer_idx in range(self.num_layers):
                self._append_position_ids_layer(layer_idx, start_per_layer[layer_idx], length)

    def _prepare_text_step_positions(self, q_len: int, batch: int) -> tuple[list[int], torch.Tensor]:
        starts = self._get_next_start_pos_per_layer()
        self._layer_position_ids.clear()
        for layer_idx in range(self.num_layers):
            self._layer_position_ids[layer_idx] = self._build_position_ids(starts[layer_idx], q_len, batch)
        return starts, self._layer_position_ids[0]

    def _append_text_step_positions(self, offsets: list[int], q_len: int):
        self._append_position_ids(offsets, q_len)

    def _truncate_position_ids_cache(self, target_lengths: list[int]):
        for layer_idx in range(self.num_layers):
            cache = self._position_ids_cache[layer_idx]
            if cache is not None and cache.numel() > target_lengths[layer_idx]:
                self._position_ids_cache[layer_idx] = cache[: target_lengths[layer_idx]].contiguous()

    @torch.inference_mode()
    def encode_init_prompt(self):
        ids = self.init_prompt_ids
        if ids.device != self.device:
            ids = ids.to(self.device)
        self._layer_position_ids.clear()
        output = self.decoder(input_ids=ids, use_cache=True, return_dict=True)
        self.kv_cache = contiguous_dynamic_cache(output.past_key_values)
        self.visual_start_idx = get_cache_seq_len(self.kv_cache)
        self.total_processed_frames = 0
        self.last_encoded_frames = 0
        curr_lens = self._get_cache_seq_len_per_layer()
        for layer_idx in range(self.num_layers):
            self._position_ids_cache[layer_idx] = torch.arange(
                curr_lens[layer_idx], device=self.device, dtype=torch.long
            )

    @torch.inference_mode()
    def encode_video_chunk(self, video_chunk):
        if video_chunk is None or len(video_chunk) == 0:
            return
        if self.kv_cache is None:
            self.encode_init_prompt()

        num_frames = len(video_chunk)
        pixels = preprocess_video(self.processor, 'onevision', video_chunk).to(self.device, self.dtype)
        features = video_features(self.model, 'onevision', pixels).to(self.device, self.dtype)

        start_pos_per_layer = self._get_next_start_pos_per_layer()
        q_len = int(features.shape[1])
        batch = int(features.shape[0])

        self._layer_position_ids.clear()
        for layer_idx in range(self.num_layers):
            self._layer_position_ids[layer_idx] = self._build_position_ids(
                start_pos_per_layer[layer_idx], q_len, batch
            )
        default_position_ids = self._layer_position_ids[0]

        try:
            out = self.decoder(
                inputs_embeds=features,
                past_key_values=self.kv_cache,
                use_cache=True,
                return_dict=True,
                position_ids=default_position_ids,
            )
        finally:
            self._layer_position_ids.clear()

        self.kv_cache = contiguous_dynamic_cache(out.past_key_values)
        self._append_position_ids(start_pos_per_layer, q_len)
        self.last_encoded_frames = num_frames
        self.total_processed_frames += num_frames

    def _compute_layer_attention_weights(
        self,
        inputs_embeds: torch.Tensor,
        layer_idx: int,
        past_k: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.decoder.config
        num_heads = cfg.num_attention_heads
        num_kv_heads = cfg.num_key_value_heads
        head_dim = getattr(cfg, 'head_dim', cfg.hidden_size // num_heads)
        batch, q_len, _ = inputs_embeds.shape

        start_pos = (
            int(self._position_ids_cache[layer_idx][-1].item()) + 1
            if self._position_ids_cache[layer_idx] is not None and self._position_ids_cache[layer_idx].numel() > 0
            else 0
        )
        position_ids = self._build_position_ids(start_pos, q_len, batch)

        layer = self.decoder.layers[layer_idx]
        hidden_norm = layer.input_layernorm(inputs_embeds)
        attn = layer.self_attn

        query_states = attn.q_proj(hidden_norm).view(batch, q_len, num_heads, head_dim).transpose(1, 2)
        key_states = attn.k_proj(hidden_norm).view(batch, q_len, num_kv_heads, head_dim).transpose(1, 2)

        cos, sin = self.decoder.rotary_emb(inputs_embeds, position_ids)
        query_states = apply_rotary_pos_emb_1d(query_states, cos, sin)
        key_states = apply_rotary_pos_emb_1d(key_states, cos, sin)

        key_states = torch.cat([past_k, key_states], dim=2)
        if num_kv_heads != num_heads:
            n_rep = num_heads // num_kv_heads
            key_states = torch.repeat_interleave(key_states, n_rep, dim=1)

        attn_weights = torch.matmul(query_states.float(), key_states.float().transpose(-2, -1)) / (head_dim ** 0.5)
        return F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

    @torch.inference_mode()
    def _shrink_positions_and_rerotate_keys(self, keep_indices_per_layer):
        device = self.device
        curr_lens = self._get_cache_seq_len_per_layer()
        for layer_idx in range(self.num_layers):
            if (
                self._position_ids_cache[layer_idx] is None
                or self._position_ids_cache[layer_idx].numel() != curr_lens[layer_idx]
            ):
                self._position_ids_cache[layer_idx] = torch.arange(
                    curr_lens[layer_idx], device=device, dtype=torch.long
                )

        max_pos_limit = getattr(self.decoder.config, 'max_position_embeddings', 32768)
        compact_threshold = max_pos_limit - 1024
        current_max_pos = 0
        for cache in self._position_ids_cache:
            if cache is not None and cache.numel() > 0:
                current_max_pos = max(current_max_pos, int(cache[-1].item()))

        should_compact = (current_max_pos > compact_threshold) if self.streaming else True
        old_position_ids_cache = [cache.clone() for cache in self._position_ids_cache]

        kv_tuples = extract_kv_tuples(self.kv_cache)
        dtype = kv_tuples[0][0].dtype
        new_kv_tuples: list[tuple[torch.Tensor, torch.Tensor]] = []

        for layer_idx, (k_layer, v_layer) in enumerate(kv_tuples):
            keep_indices_layer = keep_indices_per_layer[layer_idx]
            if not isinstance(keep_indices_layer, torch.Tensor):
                keep_indices_layer = torch.as_tensor(keep_indices_layer, dtype=torch.long, device=device)
            seq_len_layer = k_layer.shape[2]
            safe_idx = self._sanitize_keep_indices(keep_indices_layer, seq_len_layer)
            is_long_term = layer_idx >= self.long_term_threshold

            k_kept = torch.index_select(k_layer, dim=2, index=safe_idx)
            v_kept = torch.index_select(v_layer, dim=2, index=safe_idx)
            old_pos_kept = old_position_ids_cache[layer_idx].index_select(0, safe_idx)

            if should_compact:
                new_pos_kept = torch.arange(len(safe_idx), device=device, dtype=torch.long)
                cos_old, sin_old = compute_cos_sin_1d(self.decoder, old_pos_kept, dtype, device)
                cos_new, sin_new = compute_cos_sin_1d(self.decoder, new_pos_kept, dtype, device)
                cos_delta, sin_delta = rotary_delta(cos_old, sin_old, cos_new, sin_new)
                k_kept_final = apply_rotary_delta_1d(k_kept, cos_delta, sin_delta)
            else:
                new_pos_kept = old_pos_kept
                k_kept_final = k_kept

            if is_long_term:
                mask = torch.ones(seq_len_layer, dtype=torch.bool, device=device)
                mask[safe_idx] = False
                prune_indices = torch.nonzero(mask).squeeze(1)
                if prune_indices.numel() > 0:
                    k_pruned = torch.index_select(k_layer, dim=2, index=prune_indices)
                    v_pruned = torch.index_select(v_layer, dim=2, index=prune_indices)
                    v_summary = v_pruned.mean(dim=2, keepdim=True)
                    old_pos_pruned = old_position_ids_cache[layer_idx].index_select(0, prune_indices)

                    summary_pos_id = len(safe_idx) if should_compact else int(new_pos_kept[-1].item()) + 1
                    summary_pos_tensor = torch.tensor([summary_pos_id], device=device, dtype=torch.long)
                    target_pos_pruned = summary_pos_tensor.repeat(old_pos_pruned.shape[0])

                    cos_old, sin_old = compute_cos_sin_1d(self.decoder, old_pos_pruned, dtype, device)
                    cos_new, sin_new = compute_cos_sin_1d(self.decoder, target_pos_pruned, dtype, device)
                    cos_delta, sin_delta = rotary_delta(cos_old, sin_old, cos_new, sin_new)
                    k_pruned_aligned = apply_rotary_delta_1d(k_pruned, cos_delta, sin_delta)
                    k_summary_final = k_pruned_aligned.mean(dim=2, keepdim=True)

                    k_final = torch.cat([k_kept_final, k_summary_final], dim=2)
                    v_final = torch.cat([v_kept, v_summary], dim=2)
                    new_pos_layer = torch.cat([new_pos_kept, summary_pos_tensor])
                else:
                    k_final = k_kept_final
                    v_final = v_kept
                    new_pos_layer = new_pos_kept
            else:
                k_final = k_kept_final
                v_final = v_kept
                new_pos_layer = new_pos_kept

            new_kv_tuples.append((k_final.contiguous(), v_final.contiguous()))
            self._position_ids_cache[layer_idx] = new_pos_layer.clone()

        self.kv_cache = make_dynamic_cache(new_kv_tuples)


class HermesQwenVLRuntime(HermesBaseRuntime):
    """HERMES 3D M-RoPE hierarchical memory runtime for Qwen2.5-VL."""

    family = 'qwen2_5_vl'
    is_3d_rope = True

    def __init__(
        self,
        model,
        processor,
        config: HermesConfig | None = None,
        max_new_tokens: int | None = None,
        *,
        sample_fps: float = 0.5,
        streaming: bool | None = None,
    ):
        self.sample_fps = float(sample_fps)
        self._mrope_section = get_mrope_section(model.model.language_model, model.config)
        super().__init__(model, processor, config, max_new_tokens, streaming=streaming)

    @classmethod
    def load(
        cls,
        model_path: str,
        config: HermesConfig | None = None,
        max_new_tokens: int | None = None,
        *,
        sample_fps: float = 0.5,
        streaming: bool | None = None,
        device: str | None = None,
    ):
        from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

        processor = Qwen2_5_VLProcessor.from_pretrained(model_path)
        dtype = torch.float32 if device == 'cpu' else torch.float16
        model = load_pretrained(Qwen2_5_VLForConditionalGeneration, model_path, device=device, dtype=dtype)
        return cls(model, processor, config, max_new_tokens, sample_fps=sample_fps, streaming=streaming)

    def _system_prompt(self) -> str:
        return QWEN_HERMES_SYSTEM_PROMPT

    def _get_next_global_offset_per_layer(self) -> list[int]:
        offsets: list[int] = []
        for layer_idx in range(self.num_layers):
            cache = self._position_ids_cache[layer_idx]
            if cache is not None and cache.numel() > 0:
                offsets.append(int(cache.max().item()) + 1)
            else:
                offsets.append(0)
        return offsets

    def _build_position_ids_3d_for_text(self, global_offset: int, q_len: int, batch: int) -> torch.Tensor:
        pos_1d = torch.arange(global_offset, global_offset + q_len, device=self.device, dtype=torch.float32)
        return pos_1d.view(1, 1, -1).expand(3, batch, -1).clone()

    def _build_position_ids_3d_for_vision(self, grid_pos_ids: torch.Tensor, batch: int) -> torch.Tensor:
        return grid_pos_ids.unsqueeze(1).expand(3, batch, -1).clone()

    def _append_position_ids_layer(self, layer_idx: int, start_per_dim: Sequence[float], length: int):
        new_pos = torch.zeros((3, length), device=self.device, dtype=torch.float32)
        for dim in range(3):
            new_pos[dim, :] = torch.arange(
                start_per_dim[dim], start_per_dim[dim] + length, device=self.device, dtype=torch.float32
            )
        if self._position_ids_cache[layer_idx] is None:
            self._position_ids_cache[layer_idx] = new_pos
        else:
            self._position_ids_cache[layer_idx] = torch.cat([self._position_ids_cache[layer_idx], new_pos], dim=1)

    def _append_position_ids_layer_explicit(self, layer_idx: int, new_pos: torch.Tensor):
        new_pos = new_pos.to(self.device, dtype=torch.float32)
        if self._position_ids_cache[layer_idx] is None:
            self._position_ids_cache[layer_idx] = new_pos
        else:
            self._position_ids_cache[layer_idx] = torch.cat([self._position_ids_cache[layer_idx], new_pos], dim=1)

    def _prepare_text_step_positions(self, q_len: int, batch: int) -> tuple[list[int], torch.Tensor]:
        offsets = self._get_next_global_offset_per_layer()
        self._layer_position_ids.clear()
        for layer_idx in range(self.num_layers):
            self._layer_position_ids[layer_idx] = self._build_position_ids_3d_for_text(
                offsets[layer_idx], q_len, batch
            )
        return offsets, self._layer_position_ids[0]

    def _append_text_step_positions(self, offsets: list[int], q_len: int):
        for layer_idx in range(self.num_layers):
            off = offsets[layer_idx]
            self._append_position_ids_layer(layer_idx, [off, off, off], q_len)

    def _truncate_position_ids_cache(self, target_lengths: list[int]):
        for layer_idx in range(self.num_layers):
            cache = self._position_ids_cache[layer_idx]
            if cache is not None and cache.shape[1] > target_lengths[layer_idx]:
                self._position_ids_cache[layer_idx] = cache[:, : target_lengths[layer_idx]].contiguous()

    @torch.inference_mode()
    def encode_init_prompt(self):
        ids = self.init_prompt_ids
        if ids.device != self.device:
            ids = ids.to(self.device)
        seq_len = int(ids.shape[-1])
        position_ids_3d = self._build_position_ids_3d_for_text(0, seq_len, 1)
        self._layer_position_ids.clear()
        output = self.decoder(
            input_ids=ids,
            use_cache=True,
            return_dict=True,
            position_ids=position_ids_3d,
        )
        self.kv_cache = contiguous_dynamic_cache(output.past_key_values)
        self.visual_start_idx = get_cache_seq_len(self.kv_cache)
        self.total_processed_frames = 0
        self.last_encoded_frames = 0

        curr_lens = self._get_cache_seq_len_per_layer()
        for layer_idx in range(self.num_layers):
            pos = torch.arange(curr_lens[layer_idx], device=self.device, dtype=torch.float32)
            self._position_ids_cache[layer_idx] = pos.unsqueeze(0).expand(3, -1).clone()

    @torch.inference_mode()
    def encode_video_chunk(self, video_chunk):
        if video_chunk is None or len(video_chunk) == 0:
            return
        if self.kv_cache is None:
            self.encode_init_prompt()

        if isinstance(video_chunk, list):
            video_chunk = np.stack(video_chunk) if isinstance(video_chunk[0], np.ndarray) else torch.stack(video_chunk)
        chunk_tensor = torch.as_tensor(video_chunk)
        num_frames = int(chunk_tensor.shape[0])
        if chunk_tensor.ndim == 4 and chunk_tensor.shape[-1] == 3:
            chunk_tensor = chunk_tensor.permute(0, 3, 1, 2)

        video_input = self.processor.video_processor(
            videos=[chunk_tensor],
            input_data_format='channels_first',
            do_sample_frames=False,
            return_tensors='pt',
        )
        pixel_values_videos = video_input['pixel_values_videos'].to(self.device, self.dtype)
        video_grid_thw = video_input['video_grid_thw'].to(self.device)
        raw_features = self.model.get_video_features(
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
        )
        pooled = getattr(raw_features, 'pooler_output', raw_features)
        features = pooled[0].unsqueeze(0).to(self.device, self.dtype)

        global_offset_per_layer = self._get_next_global_offset_per_layer()
        q_len = int(features.shape[1])
        batch = int(features.shape[0])
        base_offset = global_offset_per_layer[0]

        grid_pos_ids = get_qwen2_5_vl_position_ids(
            video_grid_thw[0].tolist(),
            q_len,
            offset=base_offset,
            vision_config=self.model.config.vision_config,
            sample_fps=self.sample_fps,
        ).to(self.device)

        self._layer_position_ids.clear()
        layer_grid_positions: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            layer_offset = global_offset_per_layer[layer_idx]
            current_layer_pos = grid_pos_ids.clone()
            if layer_offset != base_offset:
                current_layer_pos = current_layer_pos + (layer_offset - base_offset)
            layer_grid_positions.append(current_layer_pos)
            self._layer_position_ids[layer_idx] = self._build_position_ids_3d_for_vision(current_layer_pos, batch)

        default_position_ids_3d = self._layer_position_ids[0]
        try:
            out = self.decoder(
                inputs_embeds=features,
                past_key_values=self.kv_cache,
                use_cache=True,
                return_dict=True,
                position_ids=default_position_ids_3d,
            )
        finally:
            self._layer_position_ids.clear()

        self.kv_cache = contiguous_dynamic_cache(out.past_key_values)
        for layer_idx, current_layer_pos in enumerate(layer_grid_positions):
            self._append_position_ids_layer_explicit(layer_idx, current_layer_pos)

        self.last_encoded_frames = num_frames
        self.total_processed_frames += num_frames

    def _compute_layer_attention_weights(
        self,
        inputs_embeds: torch.Tensor,
        layer_idx: int,
        past_k: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.decoder.config
        num_heads = cfg.num_attention_heads
        num_kv_heads = cfg.num_key_value_heads
        head_dim = cfg.hidden_size // num_heads
        batch, q_len, _ = inputs_embeds.shape

        cache = self._position_ids_cache[layer_idx]
        layer_offset = int(cache.max().item()) + 1 if cache is not None and cache.numel() > 0 else 0
        position_ids_3d = self._build_position_ids_3d_for_text(layer_offset, q_len, batch)

        layer = self.decoder.layers[layer_idx]
        hidden_norm = layer.input_layernorm(inputs_embeds)
        attn = layer.self_attn

        query_states = attn.q_proj(hidden_norm).view(batch, q_len, num_heads, head_dim).transpose(1, 2)
        key_states = attn.k_proj(hidden_norm).view(batch, q_len, num_kv_heads, head_dim).transpose(1, 2)

        cos, sin = self.decoder.rotary_emb(inputs_embeds, position_ids_3d)
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, list(self._mrope_section)
        )

        key_states = torch.cat([past_k, key_states], dim=2)
        if num_kv_heads != num_heads:
            n_rep = num_heads // num_kv_heads
            key_states = torch.repeat_interleave(key_states, n_rep, dim=1)

        attn_weights = torch.matmul(query_states.float(), key_states.float().transpose(-2, -1)) / (head_dim ** 0.5)
        softmax_dtype = torch.float16 if query_states.dtype == torch.float16 else torch.float32
        return F.softmax(attn_weights, dim=-1, dtype=softmax_dtype).to(query_states.dtype)

    @torch.inference_mode()
    def _shrink_positions_and_rerotate_keys(self, keep_indices_per_layer):
        device = self.device
        curr_lens = self._get_cache_seq_len_per_layer()
        for layer_idx in range(self.num_layers):
            layer_len = curr_lens[layer_idx] if layer_idx < len(curr_lens) else curr_lens[0]
            if (
                self._position_ids_cache[layer_idx] is None
                or self._position_ids_cache[layer_idx].shape[1] != layer_len
            ):
                pos = torch.arange(layer_len, device=device, dtype=torch.float32)
                self._position_ids_cache[layer_idx] = pos.unsqueeze(0).expand(3, -1).clone()

        max_pos_limit = getattr(self.decoder.config, 'max_position_embeddings', 128000)
        compact_threshold = max_pos_limit - 1024
        current_max_pos = 0.0
        for layer_cache in self._position_ids_cache:
            if layer_cache is not None and layer_cache.numel() > 0:
                current_max_pos = max(current_max_pos, float(layer_cache.max().item()))

        should_compact = (current_max_pos > compact_threshold) if self.streaming else True
        old_position_ids_cache = [
            cache.clone() if cache is not None else None for cache in self._position_ids_cache
        ]

        kv_tuples = extract_kv_tuples(self.kv_cache)
        dtype = kv_tuples[0][0].dtype
        mrope_section = self._mrope_section
        new_kv_tuples: list[tuple[torch.Tensor, torch.Tensor]] = []

        for layer_idx, (k_layer, v_layer) in enumerate(kv_tuples):
            keep_indices_layer = keep_indices_per_layer[layer_idx]
            if not isinstance(keep_indices_layer, torch.Tensor):
                keep_indices_layer = torch.as_tensor(keep_indices_layer, dtype=torch.long, device=device)
            seq_len_layer = k_layer.shape[2]
            safe_idx = self._sanitize_keep_indices(keep_indices_layer, seq_len_layer)
            is_long_term = layer_idx >= self.long_term_threshold

            k_kept = torch.index_select(k_layer, dim=2, index=safe_idx)
            v_kept = torch.index_select(v_layer, dim=2, index=safe_idx)
            old_pos_kept = old_position_ids_cache[layer_idx][:, safe_idx]

            if should_compact:
                new_pos_kept = old_pos_kept.clone()
                if new_pos_kept.shape[1] > 0:
                    text_offset = self.visual_start_idx
                    num_text_kept = int((safe_idx < text_offset).sum().item())
                    num_video_kept = int((safe_idx >= text_offset).sum().item())
                    if num_video_kept > 0:
                        video_indices_in_kept = torch.arange(num_text_kept, new_pos_kept.shape[1], device=device)
                        old_video_pos = old_pos_kept[:, video_indices_in_kept]
                        for dim in range(3):
                            old_vals = old_video_pos[dim]
                            unique_vals, inverse_indices = torch.unique(
                                old_vals, sorted=True, return_inverse=True
                            )
                            compact_map = torch.arange(len(unique_vals), device=device) + text_offset
                            new_pos_kept[dim, video_indices_in_kept] = compact_map[inverse_indices].to(
                                new_pos_kept.dtype
                            )

                cos_old, sin_old = compute_cos_sin_3d(self.decoder, old_pos_kept, dtype, device)
                cos_new, sin_new = compute_cos_sin_3d(self.decoder, new_pos_kept, dtype, device)
                cos_delta, sin_delta = rotary_delta(cos_old, sin_old, cos_new, sin_new)
                k_kept_final = apply_rotary_delta_3d(k_kept, cos_delta, sin_delta, mrope_section)
            else:
                new_pos_kept = old_pos_kept
                k_kept_final = k_kept

            if is_long_term:
                mask = torch.ones(seq_len_layer, dtype=torch.bool, device=device)
                mask[safe_idx] = False
                prune_indices = torch.nonzero(mask).squeeze(1)
                if prune_indices.numel() > 0:
                    k_pruned = torch.index_select(k_layer, dim=2, index=prune_indices)
                    v_pruned = torch.index_select(v_layer, dim=2, index=prune_indices)
                    v_summary = v_pruned.mean(dim=2, keepdim=True)
                    old_pos_pruned = old_position_ids_cache[layer_idx][:, prune_indices]

                    summary_pos_id = float(new_pos_kept.max().item()) + 1.0
                    summary_pos_tensor = torch.tensor(
                        [summary_pos_id], device=device, dtype=torch.float32
                    ).repeat(3, 1)
                    target_pos_pruned = summary_pos_tensor.expand(3, old_pos_pruned.shape[1])

                    cos_old, sin_old = compute_cos_sin_3d(self.decoder, old_pos_pruned, dtype, device)
                    cos_new, sin_new = compute_cos_sin_3d(self.decoder, target_pos_pruned, dtype, device)
                    cos_delta, sin_delta = rotary_delta(cos_old, sin_old, cos_new, sin_new)
                    k_pruned_aligned = apply_rotary_delta_3d(k_pruned, cos_delta, sin_delta, mrope_section)
                    k_summary_final = k_pruned_aligned.mean(dim=2, keepdim=True)

                    k_final = torch.cat([k_kept_final, k_summary_final], dim=2)
                    v_final = torch.cat([v_kept, v_summary], dim=2)
                    new_pos_layer = torch.cat([new_pos_kept, summary_pos_tensor], dim=1)
                else:
                    k_final = k_kept_final
                    v_final = v_kept
                    new_pos_layer = new_pos_kept
            else:
                k_final = k_kept_final
                v_final = v_kept
                new_pos_layer = new_pos_kept

            new_kv_tuples.append((k_final.contiguous(), v_final.contiguous()))
            self._position_ids_cache[layer_idx] = new_pos_layer.clone()

        self.kv_cache = make_dynamic_cache(new_kv_tuples)


def load_hermes_runtime(
    model_name: str,
    model_path: str,
    config: HermesConfig | None = None,
    *,
    max_new_tokens: int | None = None,
    sample_fps: float = 0.5,
    streaming: bool | None = None,
    device: str | None = None,
) -> HermesBaseRuntime:
    family = model_family(model_name)
    if family == 'onevision':
        return HermesOneVisionRuntime.load(
            model_path,
            config,
            max_new_tokens,
            streaming=streaming,
            device=device,
        )
    if family == 'qwen2_5_vl':
        return HermesQwenVLRuntime.load(
            model_path,
            config,
            max_new_tokens,
            sample_fps=sample_fps,
            streaming=streaming,
            device=device,
        )
    raise ValueError(f'HERMES does not support model architecture: {model_name}')
