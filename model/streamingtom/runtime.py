"""StreamingTOM encode, layerwise retrieval and generation on Transformers 5."""
from contextlib import ExitStack

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import repeat_kv, rotate_half
from transformers.models.siglip.image_processing_pil_siglip import SiglipImageProcessorPil

from model.loading import load_pretrained
from .budget import CacheBudget
from .config import StreamingTOMConfig
from .ctr import CTR
from .oqm import LayerMemory
from .vision import encode_frames


PRE_QUESTION = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
POST_QUESTION = '<|im_end|>\n<|im_start|>assistant\n'
INIT_IDS = (151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198)


def rotate(states, embeddings):
    cos, sin = embeddings
    return states * cos.unsqueeze(1) + rotate_half(states) * sin.unsqueeze(1)


def sample_token(logits, do_sample, temperature, top_k, top_p):
    if not do_sample:
        return logits.argmax().item()
    if temperature and temperature != 1.0:
        logits = logits / temperature
    probs = logits.softmax(dim=-1)
    if top_k and top_k > 0:
        values, indices = probs.topk(min(top_k, probs.numel()))
        probs = torch.zeros_like(probs).scatter_(0, indices, values)
    if top_p and top_p < 1.0:
        values, indices = probs.sort(descending=True)
        # Keep the first token that crosses the cumulative probability threshold.
        exclude = values.cumsum(0) > top_p
        probs[indices[1:][exclude[:-1]]] = 0
    return torch.multinomial(probs / probs.sum(), num_samples=1).item()


class StreamingTOMRuntime:
    def __init__(self, model, processor, config=None, max_new_tokens=None):
        self.model = model.eval()
        self.decoder = model.model.language_model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        size = model.config.vision_config.image_size
        self.image_processor = SiglipImageProcessorPil(size={'height': size, 'width': size})
        self.config = config or StreamingTOMConfig()
        self.ctr = CTR(self.config)
        self.max_new_tokens = max_new_tokens
        self.reset()

    @classmethod
    def load(cls, model_path, config, max_new_tokens=None):
        from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor
        processor = LlavaOnevisionProcessor.from_pretrained(model_path)
        model = load_pretrained(LlavaOnevisionForConditionalGeneration, model_path, dtype=torch.float16,
                                attn_implementation={'vision_config': 'eager', 'text_config': 'sdpa'})
        return cls(model, processor, config, max_new_tokens)

    def reset(self):
        self.pending = []
        self.ctr_state = {}
        self.memory = []
        self.cache_budget = None

    def close(self):
        self.reset()

    def get_prompt(self, question, mc=False):
        # The benchmark supplies options inside the user turn for MC questions.
        return question.strip()

    @property
    def device(self):
        return self.decoder.embed_tokens.weight.device

    def _init_system_prompt(self):
        if not self.memory:
            ids = torch.tensor([INIT_IDS], device=self.device)
            cache = self.decoder(input_ids=ids, use_cache=True).past_key_values
            layers = [LayerMemory(self.config, (layer.keys, layer.values)) for layer in cache.layers]
            if self.config.cache_size is not None:
                self.cache_budget = CacheBudget(layers, self.config.cache_size)
            self.memory = layers

    @torch.inference_mode()
    def append_frame(self, frame, timestamp):
        self.pending.append(frame)
        if len(self.pending) == self.config.streaming_encoder_batch_size:
            self.flush()

    @torch.inference_mode()
    def flush(self):
        if not self.pending:
            return
        self._init_system_prompt()
        pixels = self.image_processor(self.pending, return_tensors='pt',
                                      input_data_format='channels_last').pixel_values
        features, scores = encode_frames(self.model.model, pixels.to(self.device, self.model.dtype))
        compressed, state = self.ctr.compress_features(features, dict(ctr_state=self.ctr_state.copy()), scores)

        cache = DynamicCache()
        group_keys = []
        size = self.config.oqm_group_size

        def collect_keys(module, inputs, output):
            # k_proj emits [1, frames * group_size, kv_heads * head_dim], before RoPE.
            group_keys.append(output.reshape(-1, size, output.shape[-1]).mean(dim=1))

        with ExitStack() as hooks:
            for i, (memory, layer) in enumerate(zip(self.memory, self.decoder.layers)):
                cache.update(*memory.window(), i)
                hooks.enter_context(layer.self_attn.k_proj.register_forward_hook(collect_keys))
            start = cache.get_seq_length()
            self.decoder(inputs_embeds=compressed.unsqueeze(0), past_key_values=cache, use_cache=True)

        # Publish a batch only after every layer has finished quantizing it.
        blocks = [memory.encode_block(raw, layer.keys[:, :, start:], layer.values[:, :, start:])
                  for memory, raw, layer in zip(self.memory, group_keys, cache.layers, strict=True)]
        if self.cache_budget is None:
            for memory, block in zip(self.memory, blocks):
                memory.blocks.append(block)
        else:
            self.cache_budget.commit(blocks)
        self.ctr_state = state['ctr_state']
        self.pending.clear()

    def _retrieval_pass(self, question_ids):
        hidden = self.decoder.embed_tokens(question_ids)
        positions = torch.arange(hidden.shape[1], device=self.device).unsqueeze(0)
        query_rope = self.decoder.rotary_emb(hidden, positions)
        selected = []
        for layer, memory in zip(self.decoder.layers, self.memory):
            normed = layer.input_layernorm(hidden)
            attention = layer.self_attn
            shape = (*hidden.shape[:2], -1, attention.head_dim)
            q, k, v = [proj(normed).view(shape).transpose(1, 2)
                       for proj in (attention.q_proj, attention.k_proj, attention.v_proj)]
            indices = memory.select(q)
            selected.append(indices)
            history_k, history_v = memory.retrieve(indices)
            keys = torch.cat((history_k, k), dim=2)
            values = torch.cat((history_v, v), dim=2)
            # The reference rotates the concatenated keys again in the retrieval
            # pass. Questions start at zero and use the source SDPA causal flag.
            k_positions = torch.arange(keys.size(2), device=self.device).unsqueeze(0)
            keys = rotate(keys, self.decoder.rotary_emb(keys, k_positions))
            heads_per_kv = attention.num_key_value_groups
            output = F.scaled_dot_product_attention(
                rotate(q, query_rope).contiguous(), repeat_kv(keys, heads_per_kv).contiguous(),
                repeat_kv(values, heads_per_kv).contiguous(), is_causal=q.size(2) > 1,
                scale=attention.scaling)
            hidden = hidden + attention.o_proj(output.transpose(1, 2).reshape_as(hidden))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return selected

    @torch.inference_mode()
    def question_answering(self, inputs, max_new_tokens=128, *, do_sample=False,
                           temperature=None, top_k=None, top_p=None):
        self.flush()
        self._init_system_prompt()
        question = inputs['prompt']
        cache = DynamicCache()
        if self.memory[0].blocks:
            ids = self.tokenizer(question, return_tensors='pt').input_ids.to(self.device)
            selected = self._retrieval_pass(ids)
            for i, (memory, indices) in enumerate(zip(self.memory, selected)):
                cache.update(*memory.retrieve(indices), i)
        else:
            # A timestamp can precede the first sampled frame.
            for i, memory in enumerate(self.memory):
                cache.update(*memory.prefix, i)

        prompt = (PRE_QUESTION if self.config.streamingtom_use_full_prompt else '') + question + POST_QUESTION
        ids = self.tokenizer(prompt, return_tensors='pt').input_ids.to(self.device)
        generated = []
        limit = min(max_new_tokens, self.max_new_tokens) if self.max_new_tokens is not None else max_new_tokens
        for _ in range(limit):
            hidden = self.decoder(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state
            logits = self.model.lm_head(hidden[:, -1:])[0, 0]
            token = sample_token(logits, do_sample, temperature, top_k, top_p)
            generated.append(token)
            if token == self.tokenizer.eos_token_id:
                break
            ids = ids.new_tensor([[token]])
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
