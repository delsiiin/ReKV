"""LiveVLM clip encoding and question decoding with the HF OneVision weights."""
import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right
from transformers.models.qwen2.modeling_qwen2 import repeat_kv, rotate_half
from transformers.models.siglip.image_processing_pil_siglip import SiglipImageProcessorPil

from model.loading import load_pretrained
from model.video_backbone import video_features
from .cache import compress, retrieve
from .config import PATCHES_PER_FRAME


PREFIX = '<|im_start|>system \nYou are a helpful assistant.<|im_end|>\n<|im_start|>user \n'
ASSISTANT = '<|im_end|>\n<|im_start|>assistant\n'
MC_SUFFIX = 'Best option: ('


def select_frames(features):
    similarity = F.cosine_similarity(features[:-1], features[1:], dim=-1).mean(dim=-1)
    # Always retain frame zero, even if it duplicates the preceding clip's last frame.
    indices = torch.where(similarity < 0.8)[0] + 1
    return features[torch.cat((indices.new_zeros(1), indices))]


class RotaryTable:
    """One shared copy of the tables built by the source Qwen2RotaryEmbedding."""

    def __init__(self, config, head_dim, device, dtype):
        self.device, self.dtype = device, dtype
        base = config.rope_parameters['rope_theta']
        # The original constructs this table on CPU during model initialization.
        # Computing it on CUDA changes FP16 rounding and later VSB rankings.
        powers = torch.arange(0, head_dim, 2, device='cpu', dtype=torch.float32) / head_dim
        self.inv_freq = 1.0 / (base ** powers)
        self._build(config.max_position_embeddings)
        self.inv_freq = self.inv_freq.to(device)

    def _build(self, length):
        positions = torch.arange(length, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq)
        angles = torch.cat((freqs, freqs), dim=-1)
        self.cos = angles.cos().to(self.device, self.dtype)
        self.sin = angles.sin().to(self.device, self.dtype)

    def __call__(self, length):
        # The source requests kv_length + 1 and grows on the model device.
        if length + 1 > self.cos.size(0):
            self._build(length + 1)
        return self.cos[:length], self.sin[:length]


def live_attention(query, keys, values, rotary, groups):
    """Apply dense positions to the current KV view and right-align the causal mask."""
    cos, sin = rotary(keys.size(2))
    q_len = query.size(2)
    query = query * cos[-q_len:] + rotate_half(query) * sin[-q_len:]
    keys = keys * cos + rotate_half(keys) * sin
    keys, values = repeat_kv(keys, groups), repeat_kv(values, groups)
    if query.is_cuda:
        from flash_attn import flash_attn_func
        return flash_attn_func(query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
                               causal=True)
    mask = causal_lower_right(q_len, keys.size(2))
    return F.scaled_dot_product_attention(query, keys, values, attn_mask=mask).transpose(1, 2)


class LiveVLMRuntime:
    def __init__(self, model, processor, config, max_new_tokens=None):
        self.model = model.eval()
        self.decoder = model.model.language_model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.config = config
        self.max_new_tokens = max_new_tokens
        self.device = self.decoder.embed_tokens.weight.device
        self.rotary = RotaryTable(self.decoder.config, self.decoder.layers[0].self_attn.head_dim,
                                  self.device, model.dtype)
        size = model.config.vision_config.image_size
        self.image_processor = SiglipImageProcessorPil(size={'height': size, 'width': size})
        self.prefix_ids = self._ids(PREFIX)
        self.prefix_len = self.prefix_ids.size(1)
        if config.cache_size < self.prefix_len + config.recent_tokens:
            raise ValueError(f'cache_size must fit the {self.prefix_len}-token prefix and recent_frames')
        self.reset()

    @classmethod
    def load(cls, model_path, config, max_new_tokens=None):
        from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor
        processor = LlavaOnevisionProcessor.from_pretrained(model_path)
        model = load_pretrained(LlavaOnevisionForConditionalGeneration, model_path, dtype=torch.float16,
                                attn_implementation={'vision_config': 'eager', 'text_config': 'sdpa'})
        return cls(model, processor, config, max_new_tokens)

    def _ids(self, text):
        return self.tokenizer(text, return_tensors='pt').input_ids.to(self.device)

    def reset(self):
        self.pending = []
        self.video_cache = []

    def append_frame(self, frame, timestamp):
        self.pending.append(frame)
        if len(self.pending) >= self.config.clip_frame_num:
            self.flush()

    def _forward(self, hidden, history, *, encode=False, observation_len=None):
        # Build a new per-layer view so failed clips and temporary answers cannot
        # partially change the published video cache.
        updated = []
        for index, layer in enumerate(self.decoder.layers):
            attention = layer.self_attn
            normed = layer.input_layernorm(hidden)
            shape = (*hidden.shape[:2], -1, attention.head_dim)
            query, keys, values = (proj(normed).view(shape).transpose(1, 2)
                                   for proj in (attention.q_proj, attention.k_proj, attention.v_proj))
            if history:
                prev = history[index]
                if observation_len is not None:
                    prev = retrieve(prev, query, observation_len, self.prefix_len, self.config)
                keys = torch.cat((prev[0], keys), dim=2)
                values = torch.cat((prev[1], values), dim=2)
            output = live_attention(query, keys, values, self.rotary,
                                    attention.num_key_value_groups)
            hidden = hidden + attention.o_proj(output.reshape_as(hidden))
            kv = (keys, values)
            if encode and keys.size(2) >= self.config.cache_size:
                kv = compress(kv, query, self.prefix_len, self.config)
            updated.append(kv)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return hidden, updated

    @torch.inference_mode()
    def flush(self):
        if not self.pending:
            return
        pixels = self.image_processor(self.pending, return_tensors='pt',
                                      input_data_format='channels_last').pixel_values
        features = video_features(self.model, 'onevision', pixels.to(self.device, self.model.dtype).unsqueeze(0))
        features = features.reshape(len(self.pending), -1, features.size(-1))
        if features.size(1) != PATCHES_PER_FRAME:
            raise ValueError('LiveVLM expects 196 pooled OneVision tokens per frame')
        hidden = select_frames(features).flatten(0, 1).unsqueeze(0)
        if not self.video_cache:
            hidden = torch.cat((self.decoder.embed_tokens(self.prefix_ids), hidden), dim=1)
        # The source truncates multimodal prefill after inserting the visual tokens.
        hidden = hidden[:, :self.model.config.text_config.max_position_embeddings]
        # Upstream generates one unused token per clip. Only its prefill updates KV.
        _, self.video_cache = self._forward(hidden, self.video_cache, encode=True)
        self.pending.clear()

    def get_prompt(self, question, mc=False):
        return '\n' + question + ASSISTANT + (MC_SUFFIX if mc else '')

    @torch.inference_mode()
    def question_answering(self, inputs, max_new_tokens=None):
        self.flush()
        prompt = inputs['prompt']
        observation_len = self._ids('Question: ' + inputs['question']).size(1)
        ids = self._ids(prompt if self.video_cache else PREFIX + prompt)
        limit = self.max_new_tokens
        if limit is None:
            limit = 8 if prompt.endswith(MC_SUFFIX) else 128
        if max_new_tokens is not None:
            limit = min(limit, max_new_tokens)
        cache = self.video_cache
        generated = []
        # Upstream resizes the output vocabulary to end at <image>.
        output_weights = self.model.lm_head.weight[:self.model.config.image_token_index + 1]
        for _ in range(limit):
            hidden, cache = self._forward(self.decoder.embed_tokens(ids), cache, observation_len=observation_len)
            observation_len = None  # Subsequent tokens attend to the same retrieved history.
            logits = F.linear(self.decoder.norm(hidden), output_weights)
            ids = logits[:, -1].argmax(dim=-1, keepdim=True)
            token = ids.item()
            generated.append(token)
            if token == self.tokenizer.eos_token_id:
                break
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
