"""FP32 rotary inputs for per-head frame retrieval."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _rotate_rows(INPUT, OUT, COS, SIN, rows, position, count,
                 D: tl.constexpr, HALF: tl.constexpr, BD: tl.constexpr):
    d = tl.arange(0, BD)
    partner = tl.where(d < HALF, d + HALF, tl.where(d < 2 * HALF, d - HALF, d))
    base = rows.to(tl.int64)[:, None] * D
    valid = rows[:, None] < count
    x = tl.load(INPUT + base + d[None, :], valid & (d[None, :] < D), 0).to(tl.float32)
    other = tl.load(INPUT + base + partner[None, :], valid & (d[None, :] < D), 0).to(tl.float32)
    index = position.to(tl.int64)[:, None] * HALF + (d % HALF)[None, :]
    cos = tl.load(COS + index, valid, 0)
    sin = tl.load(SIN + index, valid, 0)
    partner_value = tl.where(d[None, :] < HALF, -other, other)
    # Match the two separately rounded products and addition in rotate_at.
    rotated = libdevice.add_rn(libdevice.mul_rn(x, cos), libdevice.mul_rn(partner_value, sin))
    tl.store(OUT + base + d[None, :], tl.where(d[None, :] < 2 * HALF, rotated, x), valid & (d[None, :] < D))


@triton.jit(do_not_specialize=['T', 'F'])
def _rotate_inputs(Q, K, QOUT, KOUT, COS, SIN, T, F,
                   HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
                   BR: tl.constexpr, BD: tl.constexpr):
    tile = tl.program_id(0)
    q_tiles = tl.cdiv(HQ * T, BR)
    if tile < q_tiles:
        rows = tile * BR + tl.arange(0, BR)
        _rotate_rows(Q, QOUT, COS, SIN, rows, rows % T, HQ * T, D, HALF, BD)
    else:
        rows = (tile - q_tiles) * BR + tl.arange(0, BR)
        _rotate_rows(K, KOUT, COS, SIN, rows, T + rows // HK, F * HK, D, HALF, BD)


def rotate_retrieval_inputs(query, keys, offsets, rope, rotary_tables=None):
    """Rotate question tokens locally and shift frame representatives by -offset."""
    _, hq, tokens, dim = query.shape
    frames, hk, _ = keys.shape
    # Frame order can differ by storage device across layers. Only reuse
    # tables for the exact positions and frequencies within this question.
    signature = (
        tokens,
        offsets,
        id(rope.inv_freq),
        rope.inv_freq.data_ptr(),
        tuple(rope.inv_freq.shape),
        rope.inv_freq.device,
        float(rope.distance_scale),
    )
    tables = None if rotary_tables is None else rotary_tables.get(signature)
    if tables is None:
        positions = [*range(tokens), *(-end for end in offsets)]
        pos = torch.tensor(positions, dtype=torch.float32, device='cpu').to(query.device, non_blocking=True)
        angles = (pos[:, None] * rope.distance_scale) * rope.inv_freq
        tables = angles.cos(), angles.sin()
        if rotary_tables is not None:
            rotary_tables[signature] = tables
    q = torch.empty_like(query, dtype=torch.float32)
    k = torch.empty_like(keys, dtype=torch.float32)
    rows = 8
    tiles = triton.cdiv(hq * tokens, rows) + triton.cdiv(frames * hk, rows)
    with torch.cuda.device(query.device):
        _rotate_inputs[(tiles,)](query, keys, q, k, *tables, tokens, frames,
                                 hq, hk, dim, rope.inv_freq.numel(), rows, triton.next_power_of_2(dim),
                                 enable_fp_fusion=False)
    return q, k
