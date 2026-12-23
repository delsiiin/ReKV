"""Dependency-free MuKV configuration matching the released main experiment profile."""
from dataclasses import dataclass
import math


PATCHES_PER_FRAME = 196

IMPORTANCE_METHODS = ('attention_fft_weighted', 'attention_only', 'fft_only')
FFT_METHODS = ('diff', 'fft', 'spectral_entropy')
ATTENTION_LAYER_STRATEGIES = ('last', 'second_last', 'last_5', 'middle', 'all_layers')


@dataclass(frozen=True)
class MuKVConfig:
    retrieve_size: int = 64
    granularities: tuple[int, ...] = (49, 196, 784)
    granularity_topks: tuple[int, ...] | None = (20, 32, 12)
    encode_chunk_size: int = 64
    enable_compression: bool = True
    keep_ratio_49: float = 0.1
    keep_ratio_196: float = 0.1
    keep_ratio_784: float = 0.8
    importance_method: str = 'attention_fft_weighted'
    dedup_enabled: bool = False
    dedup_threshold: float = 0.90
    fft_enabled: bool = True
    fft_method: str = 'fft'
    attention_weight_49: float = 0.5
    attention_weight_196: float = 0.7
    attention_weight_784: float = 0.8
    attention_layer_strategy: str = 'last'
    use_unified_layer: bool = False
    enable_rerank: bool = True
    rerank_alpha: float = 0.3
    rerank_beta: float = 0.3
    rerank_top_n: int = 5
    rerank_reverse: bool = False

    def __post_init__(self):
        granularities = tuple(int(g) for g in self.granularities)
        object.__setattr__(self, 'granularities', granularities)
        if self.granularity_topks is not None:
            topks = tuple(int(k) for k in self.granularity_topks)
            object.__setattr__(self, 'granularity_topks', topks)

        if self.retrieve_size < 1 or self.encode_chunk_size < 1 or self.rerank_top_n < 1:
            raise ValueError('retrieve_size, encode_chunk_size and rerank_top_n must be positive')
        if not granularities or any(g < 1 for g in granularities):
            raise ValueError('granularities must contain positive token block sizes')
        if len(set(granularities)) != len(granularities):
            raise ValueError('granularities must be distinct')

        if self.granularity_topks is not None:
            if len(self.granularity_topks) != len(granularities):
                raise ValueError('granularity_topks must have the same length as granularities')
            if any(k < 0 for k in self.granularity_topks):
                raise ValueError('granularity_topks entries must be nonnegative')
            if sum(self.granularity_topks) != self.retrieve_size:
                raise ValueError(
                    f'granularity_topks sum {sum(self.granularity_topks)} != retrieve_size {self.retrieve_size}'
                )

        for name in ('keep_ratio_49', 'keep_ratio_196', 'keep_ratio_784'):
            ratio = getattr(self, name)
            if not math.isfinite(ratio) or not (0.0 < ratio <= 1.0):
                raise ValueError(f'{name} must be in (0, 1]')

        for name in ('dedup_threshold', 'attention_weight_49', 'attention_weight_196',
                     'attention_weight_784', 'rerank_alpha', 'rerank_beta'):
            val = getattr(self, name)
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f'{name} must be between 0 and 1')

        if self.importance_method not in IMPORTANCE_METHODS:
            raise ValueError(f'importance_method must be one of {IMPORTANCE_METHODS}')
        if self.fft_method not in FFT_METHODS:
            raise ValueError(f'fft_method must be one of {FFT_METHODS}')
        if self.attention_layer_strategy not in ATTENTION_LAYER_STRATEGIES:
            raise ValueError(f'attention_layer_strategy must be one of {ATTENTION_LAYER_STRATEGIES}')

    @property
    def resolved_topks(self) -> tuple[int, ...]:
        if self.granularity_topks is not None:
            return self.granularity_topks
        weights = [1.0 / gran for gran in self.granularities]
        total_weight = sum(weights)
        topks = [int(self.retrieve_size * w / total_weight) for w in weights]
        topks[0] += self.retrieve_size - sum(topks)
        return tuple(topks)

    @property
    def keep_ratios(self) -> dict[int, float]:
        if len(self.granularities) == 3:
            g0, g1, g2 = self.granularities
            return {g0: self.keep_ratio_49, g1: self.keep_ratio_196, g2: self.keep_ratio_784}
        return {49: self.keep_ratio_49, 196: self.keep_ratio_196, 784: self.keep_ratio_784}

    @property
    def attention_weights(self) -> dict[int, float]:
        if len(self.granularities) == 3:
            g0, g1, g2 = self.granularities
            return {g0: self.attention_weight_49, g1: self.attention_weight_196, g2: self.attention_weight_784}
        return {49: self.attention_weight_49, 196: self.attention_weight_196, 784: self.attention_weight_784}

    @property
    def fft_weights(self) -> dict[int, float]:
        return {gran: 1.0 - weight for gran, weight in self.attention_weights.items()}
