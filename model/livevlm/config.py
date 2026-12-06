from dataclasses import dataclass


PATCHES_PER_FRAME = 196


@dataclass(frozen=True)
class LiveVLMConfig:
    clip_frame_num: int = 32
    cache_size: int = 12000
    recent_frames: int = 2
    scatter_ratio: float = 0.5
    chunk_size: int = 16
    retr_ratio: float = 0.4

    @property
    def recent_tokens(self):
        return self.recent_frames * PATCHES_PER_FRAME

    def __post_init__(self):
        if min(self.clip_frame_num, self.chunk_size, self.cache_size) < 1:
            raise ValueError('clip_frame_num, chunk_size and cache_size must be positive')
        if self.recent_frames < 0 or self.cache_size <= self.recent_tokens:
            raise ValueError('cache_size must leave room for the prefix after reserving recent_frames')
        if not (0 <= self.scatter_ratio <= 1 and 0 <= self.retr_ratio <= 1):
            raise ValueError('scatter_ratio and retr_ratio must be between 0 and 1')
