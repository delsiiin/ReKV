"""MuKV multi-granularity runtime adapted to Transformers 5 LLaVA-OneVision."""
import numpy as np
import torch
from logzero import logger
from transformers.cache_utils import DynamicCache

from model.loading import load_pretrained
from model.video_backbone import INITIAL_PROMPTS, preprocess_video, question_prompt, video_features
from .cache import MuKVMultiGrainKVCache
from .compression import compress_block_kv, target_layer_index
from .config import MuKVConfig, PATCHES_PER_FRAME
from .rerank import rerank_with_context


def _make_dynamic_cache(kv_tuples):
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_tuples):
        cache.update(k.clone(), v.clone(), layer_idx)
    return cache


def _extract_kv_tuples(cache):
    return tuple((layer.keys, layer.values) for layer in cache.layers)


class MuKVRuntime:
    """Multi-grained KV compression and context-aware reranking runtime."""

    def __init__(
        self,
        model,
        processor,
        config: MuKVConfig | None = None,
        max_new_tokens: int | None = None,
        *,
        n_frame_tokens: int = PATCHES_PER_FRAME,
    ):
        self.model = model.eval()
        self.decoder = model.model.language_model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.config = config or MuKVConfig()
        self.max_new_tokens = max_new_tokens
        self.n_frame_tokens = n_frame_tokens

        init_prompt = INITIAL_PROMPTS['onevision']
        self.init_prompt_ids = self.tokenizer(init_prompt, return_tensors='pt').input_ids.to(self.device)
        self.reset()

    @classmethod
    def load(cls, model_path: str, config: MuKVConfig | None = None, max_new_tokens: int | None = None,
             *, device: str | None = None):
        from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor

        processor = LlavaOnevisionProcessor.from_pretrained(model_path)
        dtype = torch.float32 if device == 'cpu' else torch.float16
        model = load_pretrained(LlavaOnevisionForConditionalGeneration, model_path, device=device, dtype=dtype)
        return cls(model, processor, config, max_new_tokens)

    @property
    def device(self) -> torch.device:
        return self.decoder.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    @property
    def granularities(self) -> tuple[int, ...]:
        return self.config.granularities

    @property
    def granularity_topks(self) -> tuple[int, ...]:
        return self.config.resolved_topks

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_prompt(self, query: str, mc: bool = False) -> str:
        return question_prompt('onevision', query, mc)

    def clear_cache(self):
        self.pending = []
        self.multigran_kv_store = MuKVMultiGrainKVCache(self.config.granularities, self.device)
        self.init_kv_cache = None
        if self.device.type == 'cuda' and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def reset(self):
        self.clear_cache()

    def close(self):
        self.clear_cache()

    def calc_kv_cache_memory(self) -> int:
        return self.multigran_kv_store.memory_bytes()

    def _forward_decoder(self, *, input_ids=None, inputs_embeds=None, past_kv=None,
                         output_attentions: bool = False):
        cache = None if past_kv is None else (
            past_kv if isinstance(past_kv, DynamicCache) else _make_dynamic_cache(past_kv)
        )
        prev_impl = getattr(self.decoder.config, '_attn_implementation', None)
        need_eager = output_attentions and prev_impl != 'eager'
        if need_eager:
            self.decoder.set_attn_implementation('eager')
        try:
            return self.decoder(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                past_key_values=cache,
                use_cache=True,
                output_attentions=output_attentions,
                return_dict=True,
            )
        finally:
            if need_eager and prev_impl is not None:
                self.decoder.set_attn_implementation(prev_impl)

    @torch.inference_mode()
    def encode_init_prompt(self):
        ids = self.init_prompt_ids
        if not isinstance(ids, torch.Tensor):
            ids = torch.as_tensor([ids], device=self.device)
        elif ids.device != self.device:
            ids = ids.to(self.device)
        output = self._forward_decoder(input_ids=ids, output_attentions=False)
        self.init_kv_cache = tuple(
            (k.detach().clone(), v.detach().clone())
            for k, v in _extract_kv_tuples(output.past_key_values)
        )

    def _get_video_features(self, pixel_values_videos: torch.Tensor) -> torch.Tensor:
        return video_features(self.model, 'onevision', pixel_values_videos)

    def _encode_granularity_chunk(self, visual_features: torch.Tensor, granularity: int):
        batch_size, n_tokens, hidden_dim = visual_features.shape
        n_blocks = n_tokens // granularity
        if n_blocks == 0:
            return

        blocks = visual_features[:, :n_blocks * granularity].reshape(
            batch_size, n_blocks, granularity, hidden_dim
        )
        init_len = self.init_kv_cache[0][0].shape[2]

        for block_idx in range(n_blocks):
            block_features = blocks[:, block_idx]
            output = self._forward_decoder(
                inputs_embeds=block_features,
                past_kv=self.init_kv_cache,
                output_attentions=self.config.enable_compression,
            )
            full_kvs = [
                (k[:, :, init_len:, :], v[:, :, init_len:, :])
                for k, v in _extract_kv_tuples(output.past_key_values)
            ]
            stored_kvs, repr_vector, final_indices, info = compress_block_kv(
                full_kvs,
                output.attentions if self.config.enable_compression else None,
                init_len,
                granularity,
                self.config,
            )
            self.multigran_kv_store.store_kv_cache(
                granularity=granularity,
                kv_layers=stored_kvs,
                repr_vector=repr_vector,
                token_indices=final_indices,
                compression_info=info,
            )

    def _encode_frames_batch(self, frames):
        if self.init_kv_cache is None:
            self.encode_init_prompt()
        if isinstance(frames, list):
            frames = np.stack(frames) if isinstance(frames[0], np.ndarray) else torch.stack(frames)
        pixel_values = preprocess_video(self.processor, 'onevision', frames).to(self.device, self.dtype)
        visual_features = self._get_video_features(pixel_values)
        for granularity in self.config.granularities:
            self._encode_granularity_chunk(visual_features, granularity)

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
        self._encode_frames_batch(batch)

    @torch.inference_mode()
    def encode_video(self, video, encode_chunk_size: int | None = None):
        self.flush()
        if self.init_kv_cache is None:
            self.encode_init_prompt()
        chunk_size = encode_chunk_size or self.config.encode_chunk_size
        num_frames = len(video)
        for start in range(0, num_frames, chunk_size):
            self._encode_frames_batch(video[start:start + chunk_size])
        logger.debug(f'MuKV stored KV memory: {self.calc_kv_cache_memory() / (1024 ** 2):.2f} MB')

    def _extract_query_vector(self, question_text: str) -> torch.Tensor:
        token_ids = self.tokenizer(question_text).input_ids
        input_ids = torch.as_tensor([token_ids], device=self.device)
        inputs_embeds = self.get_input_embeddings()(input_ids)
        question_output = self._forward_decoder(
            inputs_embeds=inputs_embeds,
            past_kv=self.init_kv_cache,
            output_attentions=False,
        )
        pkv_tuples = _extract_kv_tuples(question_output.past_key_values)
        if not pkv_tuples:
            raise RuntimeError('Failed to obtain past_key_values for question query')
        if self.config.use_unified_layer:
            layer_idx = target_layer_index(len(pkv_tuples), self.config.attention_layer_strategy)
            selected_k = pkv_tuples[layer_idx][0][:, :, -1, :]
        else:
            selected_k = pkv_tuples[-1][0][:, :, -1, :]
        return selected_k.reshape(selected_k.size(0), -1).squeeze(0)

    def _retrieve_blocks(self, query_vector: torch.Tensor):
        topks = self.granularity_topks
        stage1_topks = [tk * 2 for tk in topks] if self.config.enable_rerank else list(topks)

        all_candidates = {}
        for gran, tk in zip(self.config.granularities, stage1_topks):
            raw = self.multigran_kv_store.retrieve_candidates(gran, query_vector, tk, device=self.device)
            all_candidates[gran] = [(repr_vec, score, None, idx) for repr_vec, score, idx in raw]

        if self.config.enable_rerank and len(self.config.granularities) == 3:
            fine_gran, medium_gran, coarse_gran = self.config.granularities
            coarse_sorted, medium_sorted, fine_sorted = rerank_with_context(
                query_vector,
                all_candidates[coarse_gran],
                all_candidates[medium_gran],
                all_candidates[fine_gran],
                alpha=self.config.rerank_alpha,
                beta=self.config.rerank_beta,
                top_n=self.config.rerank_top_n,
                reverse=self.config.rerank_reverse,
            )
            final_selected = {
                fine_gran: fine_sorted[:topks[0]],
                medium_gran: medium_sorted[:topks[1]],
                coarse_gran: coarse_sorted[:topks[2]],
            }
        else:
            final_selected = {}
            for gran, tk in zip(self.config.granularities, topks):
                sorted_cands = sorted(all_candidates[gran], key=lambda x: x[1], reverse=True)
                if self.config.rerank_reverse:
                    sorted_cands = sorted_cands[::-1]
                final_selected[gran] = sorted_cands[:tk]

        retrieved_blocks = []
        for gran in self.config.granularities:
            for _, _, _, block_idx in final_selected[gran]:
                retrieved_blocks.append(
                    self.multigran_kv_store.materialize_block(gran, block_idx, device=self.device)
                )
        return retrieved_blocks

    @torch.inference_mode()
    def question_answering(self, input_text: dict, max_new_tokens: int = 128, retrieved_indices=None) -> str:
        del retrieved_indices
        self.flush()
        if self.init_kv_cache is None:
            self.encode_init_prompt()

        limit = max_new_tokens if self.max_new_tokens is None else (
            self.max_new_tokens if max_new_tokens is None else min(max_new_tokens, self.max_new_tokens)
        )
        if limit < 1:
            raise ValueError('max_new_tokens must be positive')

        question_text = input_text.get('question') or input_text['prompt']
        query_vector = self._extract_query_vector(question_text)
        all_retrieved_kvs = self._retrieve_blocks(query_vector)

        if not all_retrieved_kvs:
            combined_kv = self.init_kv_cache
        else:
            combined = []
            n_layers = len(self.init_kv_cache)
            for layer_idx in range(n_layers):
                init_k, init_v = self.init_kv_cache[layer_idx]
                layer_keys = [init_k]
                layer_values = [init_v]
                for retrieved_kv_layers in all_retrieved_kvs:
                    if layer_idx < len(retrieved_kv_layers):
                        layer_k, layer_v = retrieved_kv_layers[layer_idx]
                        layer_keys.append(layer_k)
                        layer_values.append(layer_v)
                combined.append((torch.cat(layer_keys, dim=2), torch.cat(layer_values, dim=2)))
            combined_kv = tuple(combined)

        stop_ids = self.tokenizer.eos_token_id
        stop_token_ids = set(stop_ids if isinstance(stop_ids, (list, tuple)) else [stop_ids])

        output_ids = []
        cache = _make_dynamic_cache(combined_kv)
        token = None

        for i in range(limit):
            if i == 0:
                prompt_ids = self.tokenizer(input_text['prompt']).input_ids
                input_ids = torch.as_tensor([prompt_ids], device=self.device)
                inputs_embeds = self.get_input_embeddings()(input_ids)
                out = self._forward_decoder(inputs_embeds=inputs_embeds, past_kv=cache, output_attentions=False)
            else:
                out = self._forward_decoder(
                    input_ids=torch.as_tensor([[token]], device=self.device),
                    past_kv=cache,
                    output_attentions=False,
                )
            cache = out.past_key_values
            logits = self.model.lm_head(out.last_hidden_state[:, -1:, :])
            last_token_logits = logits[0, -1, :]
            _, indices = torch.topk(last_token_logits, min(2, last_token_logits.numel()))
            token = int(indices[0].item())
            output_ids.append(token)
            if token in stop_token_ids:
                break

        return self.tokenizer.decode(
            output_ids,
            skip_special_tokens=True,
            spaces_between_special_tokens=False,
            clean_up_tokenization_spaces=True,
        )
