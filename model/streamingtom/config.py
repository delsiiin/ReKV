from dataclasses import dataclass


@dataclass(frozen=True)
class StreamingTOMConfig:
    ctr_similarity_threshold: float = 0.9
    ctr_retain_tokens: int = 50
    ctr_k: int = 7
    ctr_beta: float = 0.6
    oqm_retrieval_max_tokens: int = 12544
    oqm_enable_quantization: bool = True
    oqm_quantization_bits: int = 4
    oqm_group_size: int = 50
    oqm_init_token_count: int = 14
    oqm_sliding_window_size: int = 4800
    streaming_encoder_batch_size: int = 32
    streamingtom_use_full_prompt: bool = False
    cache_size: int | None = None

    def __post_init__(self):
        if self.cache_size is not None and (type(self.cache_size) is not int or self.cache_size < 1):
            raise ValueError('cache_size must be a positive integer in FP16-equivalent tokens')
        if not 0 <= self.ctr_similarity_threshold <= 1 or not 0 <= self.ctr_beta <= 1:
            raise ValueError('ctr_similarity_threshold and ctr_beta must be in [0, 1]')
        if not 1 <= self.ctr_retain_tokens == self.oqm_group_size <= 196:
            raise ValueError('ctr_retain_tokens must equal oqm_group_size and be in [1, 196]')
        if min(self.ctr_k, self.oqm_retrieval_max_tokens, self.streaming_encoder_batch_size) < 1:
            raise ValueError('ctr_k, oqm_retrieval_max_tokens and streaming_encoder_batch_size must be positive')
        if self.oqm_init_token_count != 14:
            raise ValueError('The reference OneVision system/user prefix has 14 tokens')
        if self.oqm_quantization_bits not in (2, 4) or self.oqm_group_size % (8 // self.oqm_quantization_bits):
            raise ValueError('OQM requires 2 or 4 bits and a group size divisible by 8 / bits')
        if self.oqm_sliding_window_size < 1 or self.oqm_sliding_window_size % self.oqm_group_size:
            raise ValueError('oqm_sliding_window_size must be a positive multiple of oqm_group_size')
