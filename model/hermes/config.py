"""Configuration and hyperparameter validation for HERMES hierarchical KV memory."""
from dataclasses import dataclass
import math


STREAMING_MODES = ('auto', 'true', 'false')


def normalize_streaming_mode(value) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if value is None:
        return 'auto'
    text = str(value).strip().lower()
    if text == 'auto':
        return 'auto'
    if text in ('true', '1', 'yes'):
        return 'true'
    if text in ('false', '0', 'no'):
        return 'false'
    raise ValueError(f'streaming must be one of {STREAMING_MODES}, got {value!r}')


@dataclass(frozen=True)
class HermesConfig:
    """HERMES hierarchical KV cache parameters following upstream inference defaults."""

    kv_size: int = 6000
    encode_chunk_size: int = 16
    short_term_ratio: float = 0.1
    long_term_ratio: float = 0.3
    gamma_short: float = 0.1
    gamma_mid: float = 0.3
    gamma_long: float = 0.4
    repetition_penalty: float = 1.1
    temperature: float = 0.0
    streaming: str = 'auto'

    def __post_init__(self):
        object.__setattr__(self, 'streaming', normalize_streaming_mode(self.streaming))
        if self.kv_size < 1:
            raise ValueError('kv_size must be positive')
        if self.encode_chunk_size < 1:
            raise ValueError('encode_chunk_size must be positive')
        if not (math.isfinite(self.short_term_ratio) and 0.0 <= self.short_term_ratio <= 1.0):
            raise ValueError('short_term_ratio must be in [0, 1]')
        if not (math.isfinite(self.long_term_ratio) and 0.0 <= self.long_term_ratio <= 1.0):
            raise ValueError('long_term_ratio must be in [0, 1]')
        if self.short_term_ratio + self.long_term_ratio > 1.0 + 1e-9:
            raise ValueError('short_term_ratio + long_term_ratio must not exceed 1')
        for name in ('gamma_short', 'gamma_mid', 'gamma_long'):
            val = getattr(self, name)
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(f'{name} must be in [0, 1]')
        if not (math.isfinite(self.repetition_penalty) and self.repetition_penalty > 0.0):
            raise ValueError('repetition_penalty must be finite and positive')
        if not (math.isfinite(self.temperature) and self.temperature >= 0.0):
            raise ValueError('temperature must be finite and non-negative')

    def resolve_streaming(self, dataset_mode: str | None = None) -> bool:
        """Resolve online vs. offline position compaction policy.

        Matches upstream `HERMES/video_qa/run_infer.py`: offline benchmarks
        always compact kept positions left (`streaming=False`), whereas online
        streaming benchmarks preserve logical positions until nearing
        `max_position_embeddings - 1024` (`streaming=True`).
        """
        if self.streaming == 'true':
            return True
        if self.streaming == 'false':
            return False
        if dataset_mode is None:
            return True
        return dataset_mode in ('stream', 'ovobench', 'proactive')
