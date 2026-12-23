"""Explicit RoPE and 3D M-RoPE rotations for stored keys and position-delta rebasing."""
import torch


def mrope_section_of(rope) -> tuple[int, int, int] | None:
    """Return (s_t, s_h, s_w) when a RoPE object carries Qwen2.5-VL M-RoPE sections."""
    section = getattr(rope, 'mrope_section', None)
    if section is None:
        return None
    if len(section) != 3:
        raise ValueError(f'Expected 3 M-RoPE sections, got {section}')
    return tuple(int(x) for x in section)


def build_video_mrope_positions(t_pos: int, grid_h: int, grid_w: int,
                                spatial_start: int, device) -> torch.Tensor:
    """Build native Qwen2.5-VL [3, grid_h * grid_w] (t, h, w) positions for one temporal patch."""
    if grid_h < 1 or grid_w < 1:
        raise ValueError('Visual grid dimensions must be positive')
    count = grid_h * grid_w
    t_index = torch.full((count,), int(t_pos), dtype=torch.long, device=device)
    h_index = (torch.arange(grid_h, dtype=torch.long, device=device)
               .view(-1, 1).expand(grid_h, grid_w).reshape(-1) + int(spatial_start))
    w_index = (torch.arange(grid_w, dtype=torch.long, device=device)
               .view(1, -1).expand(grid_h, grid_w).reshape(-1) + int(spatial_start))
    return torch.stack((t_index, h_index, w_index), dim=0)


def _apply_angles(value: torch.Tensor, angles_half: torch.Tensor) -> torch.Tensor:
    rotary_dim = angles_half.shape[-1] * 2
    if rotary_dim > value.shape[-1]:
        raise ValueError('RoPE dimension exceeds the head dimension')
    angles = torch.cat((angles_half, angles_half), -1)
    part = value[..., :rotary_dim].float()
    first, second = part.chunk(2, -1)
    rotated = part * angles.cos() + torch.cat((-second, first), -1) * angles.sin()
    return torch.cat((rotated.to(value.dtype), value[..., rotary_dim:]), -1).contiguous()


def rotate_at(value, positions, rope):
    """Apply R(positions), including negative deltas, without a dense position table."""
    rotary_dim = rope.inv_freq.numel() * 2
    if rotary_dim > value.shape[-1]:
        raise ValueError('RoPE dimension exceeds the head dimension')
    angles = positions.to(device=value.device, dtype=torch.float32)[..., None]
    angles = angles * rope.distance_scale * rope.inv_freq.to(value.device)
    return _apply_angles(value, angles)


def rotate_at_3d(value, positions_3d, rope):
    """Apply Qwen2.5-VL 3D M-RoPE using positions_3d of shape (3, ...)."""
    section = mrope_section_of(rope)
    if section is None:
        raise ValueError('3D M-RoPE requires rope.mrope_section')
    s_t, s_h, s_w = section
    half = rope.inv_freq.numel()
    if s_t + s_h + s_w != half:
        raise ValueError(f'M-RoPE section {section} does not sum to half rotary dim {half}')
    if positions_3d.shape[0] != 3:
        raise ValueError(f'Expected positions_3d with leading dim 3, got {tuple(positions_3d.shape)}')
    pos = positions_3d.to(device=value.device, dtype=torch.float32)
    freq = (rope.distance_scale * rope.inv_freq.to(value.device)).float()
    angles_half = torch.cat((
        pos[0][..., None] * freq[:s_t],
        pos[1][..., None] * freq[s_t:s_t + s_h],
        pos[2][..., None] * freq[s_t + s_h:half],
    ), dim=-1)
    return _apply_angles(value, angles_half)


def rotate_temporal_delta(value, delta_t, rope):
    """Rotate only the temporal M-RoPE section by delta_t, leaving spatial (h, w) untouched."""
    section = mrope_section_of(rope)
    if section is None:
        raise ValueError('Temporal M-RoPE delta requires rope.mrope_section')
    s_t = section[0]
    half = rope.inv_freq.numel()
    rotary_dim = half * 2
    if rotary_dim > value.shape[-1]:
        raise ValueError('RoPE dimension exceeds the head dimension')
    if isinstance(delta_t, (int, float)):
        if delta_t == 0:
            return value
        delta = torch.tensor(delta_t, device=value.device, dtype=torch.float32)
    else:
        delta = delta_t.to(device=value.device, dtype=torch.float32)
    freq_t = (rope.distance_scale * rope.inv_freq[:s_t].to(value.device)).float()
    angles_t = delta[..., None] * freq_t
    cos_t = angles_t.cos()
    sin_t = angles_t.sin()
    out = value.clone()
    first = value[..., :s_t].float()
    second = value[..., half:half + s_t].float()
    out[..., :s_t] = (first * cos_t - second * sin_t).to(value.dtype)
    out[..., half:half + s_t] = (second * cos_t + first * sin_t).to(value.dtype)
    return out.contiguous()


def temporal_delta_cos_sin(delta_t, count: int, rope, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [count, half] (cos, sin) tables rotating only the M-RoPE temporal section."""
    section = mrope_section_of(rope)
    if section is None:
        raise ValueError('Temporal M-RoPE tables require rope.mrope_section')
    s_t = section[0]
    half = rope.inv_freq.numel()
    cos = torch.ones((count, half), dtype=torch.float32, device=device)
    sin = torch.zeros((count, half), dtype=torch.float32, device=device)
    if isinstance(delta_t, (int, float)):
        if delta_t == 0 or count == 0:
            return cos, sin
        delta = torch.full((count, 1), float(delta_t), dtype=torch.float32, device=device)
    else:
        delta = delta_t.to(device=device, dtype=torch.float32)[:, None]
    freq_t = (rope.distance_scale * rope.inv_freq[:s_t].to(device)).float()
    angles = delta * freq_t[None, :]
    cos[:, :s_t] = angles.cos()
    sin[:, :s_t] = angles.sin()
    return cos.contiguous(), sin.contiguous()
