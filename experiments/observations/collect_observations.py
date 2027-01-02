#!/usr/bin/env python3
"""DiP-KV Observation Verification Measurement Pipeline (Section 3 & Figure 2).

Implements the exact protocol specified in `experiments/observations/experiments_design.md`:
  - Frozen LLaVA-OneVision-7B (Qwen2 decoder, FP16, L=28, H_q=28, H_kv=4, d=128, N=196)
  - Causal streaming RVS-Ego + RVS-Movie traversal at sample_fps=0.5
  - Single-pass uncompressed causal video encoding with sliding-window RoPE guardrail
    (exact full prefill for prefixes <= n_local; sliding-window encoding beyond n_local
    while archiving 100% uncompressed K/V states for all frames)
  - Read-only post-hoc question-to-video reference attention auditing across all causal
    frames (zero cache mutation / exact rewind)
  - Full metrics for Obs. 1 (intra-frame self-information vs. ||v|| and prior pi),
    Obs. 2 (inter-head spatial specialization, complementarity, layer-shared degradation,
    and pre-o_proj Value scale disparity), Obs. 3A (inter-head historical retrieval
    overlap & sparsity-driven horizon expansion), and Obs. 3B (short-term temporal
    re-activation locality, hypergeometric memoryless null, same-event vs. topic-shift,
    and multi-lag re-activation counts)
  - Automated extraction of qualitative showcase candidates for Fig. 2(a), 2(b), and 2(c)

All outputs are written strictly under `experiments/observations/outputs/`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.suprkv.onevision import extract_o_proj_head_norms
from model.suprkv.segments import (
    compute_info_nucleus_mask,
    frame_info_nucleus_scores,
    frame_query_stats,
)
from observation.data import RVSDataset, sample_indices
from observation.engine import INIT_PROMPT, question_inputs
from observation.spatial import video_token_layout
from video_qa.sampling import stream_prefix_length


DEFAULT_MODEL_PATH = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
DEFAULT_DATA_ROOT = REPO_ROOT / "data/rvs"
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs"

DT_BIN_EDGES = [
    ("0_30s", 0.0, 30.0),
    ("30_60s", 30.0, 60.0),
    ("60_120s", 60.0, 120.0),
    ("120_300s", 120.0, 300.0),
    ("gt_300s", 300.0, float("inf")),
]
DK_BUCKETS = [1, 2, 3, 4, 5, 6, 7]  # 7 represents >= 7


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_positions(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Apply exact Qwen2 1D RoPE to tensor [..., seq_len, head_dim] at arbitrary integer positions."""
    pos = positions.to(device=x.device, dtype=torch.float32)
    freq = inv_freq.to(device=x.device, dtype=torch.float32)
    angles = pos[..., None] * freq  # [..., seq_len, head_dim//2]
    emb = torch.cat((angles, angles), dim=-1)
    cos = emb.cos() * attention_scaling
    sin = emb.sin() * attention_scaling
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    xf = x.float()
    rotated = xf * cos + _rotate_half(xf) * sin
    return rotated.to(dtype=x.dtype)


def open_frame_source(
    path: Path,
    sample_fps: float,
    *,
    start_time: float = 0.0,
    max_frames: int | None = None,
) -> tuple[Any, str, list[int], list[dict[str, Any]], dict[str, Any]]:
    """Open RVS video/npy source and compute exact `observation.data.sample_indices` without loading all pixels."""
    path = Path(path)
    if path.suffix == ".npy":
        source = np.load(path, mmap_mode="r", allow_pickle=False)
        if source.ndim != 4 or source.shape[-1] != 3 or source.dtype != np.uint8:
            raise ValueError("Expected RVS movie uint8 [frames, height, width, RGB]")
        fps, kind = 1.0, "npy"
        total = len(source)
        h_img, w_img = int(source.shape[1]), int(source.shape[2])
    else:
        from decord import VideoReader, cpu

        source = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        fps, kind = float(source.get_avg_fps()), "video"
        total = len(source)
        first = source[0].asnumpy()
        h_img, w_img = int(first.shape[0]), int(first.shape[1])

    indices, available = sample_indices(total, fps, sample_fps, kind, start_time, max_frames)
    frames = [
        dict(
            index=i,
            source_index=int(src_idx),
            timestamp=float(src_idx / fps),
            width=w_img,
            height=h_img,
        )
        for i, src_idx in enumerate(indices)
    ]
    meta = dict(
        source_frames=int(total),
        source_fps=float(fps),
        source_duration=float(total / fps),
        available_sampled_frames=int(available),
        processed_frames=len(frames),
        truncated=bool(available > len(frames)),
    )
    return source, kind, indices, frames, meta


def read_frame_batch(source: Any, kind: str, src_indices: list[int]) -> np.ndarray:
    """Read a batch of RGB uint8 frames cleanly (decord num_threads=1 safe)."""
    if kind == "npy":
        return np.asarray(source[src_indices], dtype=np.uint8)
    return np.stack([source[int(i)].asnumpy() for i in src_indices], axis=0)


def decode_sampled_frames_fast(
    path: Path,
    sample_fps: float,
    *,
    start_time: float = 0.0,
    max_frames: int | None = None,
    num_threads: int = 1,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Decode sampled frames using exact `observation.data.sample_indices` rules."""
    source, kind, indices, frames, meta = open_frame_source(
        path, sample_fps, start_time=start_time, max_frames=max_frames
    )
    images = read_frame_batch(source, kind, indices)
    return images, frames, meta


def compute_frame_rgb_uniform_masks(
    images: np.ndarray,
    spatial_layout: dict[str, Any],
) -> np.ndarray:
    """Compute per-frame boolean [T, 196] low-texture-or-border RGB patch mask via spatial.py boxes."""
    t_count, h_img, w_img, _ = images.shape
    rows = int(spatial_layout["rows"])
    cols = int(spatial_layout["cols"])
    cells = spatial_layout["cells"]
    n_tok = len(cells)

    # Precompute pixel slices and border flag per spatial cell.
    slices: list[tuple[int, int, int, int]] = []
    border_mask = np.zeros(n_tok, dtype=bool)
    for cell in cells:
        idx = int(cell["index"])
        r, c = int(cell["row"]), int(cell["col"])
        x0, y0, x1, y1 = cell["box"]
        px0 = max(0, min(w_img - 1, int(math.floor(x0 * w_img))))
        px1 = max(px0 + 1, min(w_img, int(math.ceil(x1 * w_img))))
        py0 = max(0, min(h_img - 1, int(math.floor(y0 * h_img))))
        py1 = max(py0 + 1, min(h_img, int(math.ceil(y1 * h_img))))
        slices.append((py0, py1, px0, px1))
        if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
            border_mask[idx] = True

    uniform_or_border = np.zeros((t_count, n_tok), dtype=bool)
    # Vectorized grayscale conversion per frame (float32 in [0, 1]) for fast cell variance + gradient.
    for f_idx in range(t_count):
        rgb = images[f_idx].astype(np.float32) / 255.0
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        # Compute cell RGB variance across all 3 channels.
        variances = np.empty(n_tok, dtype=np.float32)
        for idx, (py0, py1, px0, px1) in enumerate(slices):
            patch = rgb[py0:py1, px0:px1]
            # Total variance across RGB + local finite-diff gradient energy.
            v_rgb = float(patch.var())
            gpatch = gray[py0:py1, px0:px1]
            if gpatch.shape[0] > 1 and gpatch.shape[1] > 1:
                gx = np.abs(gpatch[:, 1:] - gpatch[:, :-1]).mean()
                gy = np.abs(gpatch[1:, :] - gpatch[:-1, :]).mean()
                grad = float(0.5 * (gx + gy))
            else:
                grad = 0.0
            variances[idx] = v_rgb + grad * grad
        q25 = float(np.percentile(variances, 25.0))
        uniform_or_border[f_idx] = (variances <= q25) | border_mask
    return uniform_or_border


def stage1_intra_frame_components(
    q_stats: torch.Tensor,
    k_pre: torch.Tensor,
    v: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute exact Stage-1 DiP-KV quantities matching `model/suprkv/segments.py`.

    Inputs (single frame or batch of F frames):
      q_stats: [F, 2, H_q, d] FP32
      k_pre:   [F, H_kv, N, d] FP16/FP32
      v:       [F, H_kv, N, d] FP16/FP32
    Returns dict of FP32/bool tensors:
      pi [F, H_kv, N], v_dev [F, H_kv, N], psi [F, H_kv, N], vnorm [F, H_kv, N],
      y_mean [F, H_kv, d], mask_head [F, H_kv, N], psi_shared [F, N], mask_shared [F, N].
    """
    f_cnt, h_kv, n_tok, dim = k_pre.shape
    q_mean = q_stats[:, 0].float()
    q_var = q_stats[:, 1].float().clamp(min=0.0)
    h_q = q_mean.shape[1]
    group = h_q // h_kv

    k_t = k_pre.float()
    v_t = v.float()

    qm_g = q_mean.reshape(f_cnt, h_kv, group, dim)
    qv_g = q_var.reshape(f_cnt, h_kv, group, dim)
    q_hat = qm_g.mean(dim=2)
    q_var_hat = (qv_g.mean(dim=2) + (qm_g - q_hat.unsqueeze(2)).square().mean(dim=2)).clamp(min=0.0)

    k_ref = k_t[:, :, :1, :]
    k_mean = k_ref + (k_t - k_ref).mean(dim=2, keepdim=True)
    dk = k_t - k_mean
    m_t = (dk * q_hat.unsqueeze(2)).sum(dim=-1) / math.sqrt(dim)
    s_sq = ((dk * dk * q_var_hat.unsqueeze(2)).sum(dim=-1) / float(dim)).clamp(min=0.0)

    temp_sq = 1.0 + (m_t.square() + s_sq).mean(dim=-1, keepdim=True)
    inv_temp = torch.rsqrt(temp_sq)
    logits = m_t * inv_temp + 0.5 * torch.log1p(s_sq / temp_sq)
    pi = torch.softmax(logits, dim=-1)

    v_ref = v_t[:, :, :1, :]
    y_mean = v_ref.squeeze(2) + torch.einsum("fhn,fhnd->fhd", pi, v_t - v_ref)
    v_dev = (v_t - y_mean.unsqueeze(2)).norm(dim=-1)
    psi = pi * v_dev
    vnorm = v_t.norm(dim=-1)

    head_disp = torch.sqrt((pi * v_dev.square()).sum(dim=-1, keepdim=True).clamp(min=0.0))
    psi_norm = torch.where(head_disp > 1e-12, psi / head_disp.clamp(min=1e-12), torch.zeros_like(psi))
    psi_shared = psi_norm.mean(dim=1)

    mask_head = compute_info_nucleus_mask(psi)
    mask_shared = compute_info_nucleus_mask(psi_shared)

    return dict(
        pi=pi,
        v_dev=v_dev,
        psi=psi,
        vnorm=vnorm,
        y_mean=y_mean,
        mask_head=mask_head,
        psi_shared=psi_shared,
        mask_shared=mask_shared,
    )


def question_content_slice(tokenizer, question: str) -> tuple[torch.Tensor, slice]:
    """Return full `question_inputs` token IDs `[1, n_q]` and content-only slice excluding chat template."""
    full_ids = question_inputs(tokenizer, question)  # [1, n_q]
    tail_ids = tokenizer("<|im_end|><|im_start|>assistant\n", add_special_tokens=False).input_ids
    n_q = int(full_ids.shape[1])
    end = n_q - len(tail_ids) if len(tail_ids) > 0 and full_ids[0, -len(tail_ids) :].tolist() == tail_ids else n_q
    end = max(1, end)
    # Exclude leading newline token if actual question tokens follow.
    nl_ids = tokenizer("\n", add_special_tokens=False).input_ids
    start = 0
    if len(nl_ids) == 1 and end > 1 and int(full_ids[0, 0].item()) == int(nl_ids[0]):
        start = 1
    return full_ids, slice(start, end)


def _matched_topk_mask(scores: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Given scores [..., N] and integer keep counts [...], return boolean top-count mask [..., N]."""
    n_tok = scores.shape[-1]
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    ranks = torch.empty_like(order)
    arange = torch.arange(n_tok, device=scores.device).expand_as(order)
    ranks.scatter_(-1, order, arange)
    return ranks < counts.unsqueeze(-1)


def _native_mean_mask(scores: torch.Tensor) -> torch.Tensor:
    """Retain `{i : s_i > mean(s)}` with 1-token fallback if flat."""
    n_tok = scores.shape[-1]
    mean_s = scores.mean(dim=-1, keepdim=True)
    max_s = scores.amax(dim=-1, keepdim=True)
    is_flat = max_s <= mean_s * (1.0 + 1e-6)
    idx = torch.arange(n_tok, device=scores.device).view(*((1,) * (scores.ndim - 1)), n_tok)
    return torch.where(is_flat, idx == 0, scores > mean_s)


def _spearman_corr_batch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact rank-based Spearman correlation along last dim for tensors [..., M] (M >= 3)."""
    m = x.shape[-1]
    rx = torch.argsort(torch.argsort(x, dim=-1, stable=True), dim=-1).float()
    ry = torch.argsort(torch.argsort(y, dim=-1, stable=True), dim=-1).float()
    rx = rx - rx.mean(dim=-1, keepdim=True)
    ry = ry - ry.mean(dim=-1, keepdim=True)
    denom = (rx.square().sum(dim=-1) * ry.square().sum(dim=-1)).sqrt().clamp(min=1e-12)
    return (rx * ry).sum(dim=-1) / denom


def _greedy_skip_pack_count(order_idx: np.ndarray, token_counts: np.ndarray, budget: int) -> list[int]:
    """Greedily skip-pack frames in descending score order under token budget `budget`."""
    used = 0
    picked: list[int] = []
    for fid in order_idx:
        c = int(token_counts[fid])
        if c <= 0:
            continue
        if used + c <= budget:
            picked.append(int(fid))
            used += c
            if used >= budget:
                break
    return picked


class RunningMean:
    """Numerically stable streaming mean/std accumulator."""

    def __init__(self) -> None:
        self.sum = 0.0
        self.sum_sq = 0.0
        self.count = 0

    def update(self, val: float, weight: int = 1) -> None:
        if not math.isfinite(val) or weight <= 0:
            return
        self.sum += val * weight
        self.sum_sq += (val * val) * weight
        self.count += weight

    def update_array(self, arr: np.ndarray | torch.Tensor) -> None:
        if isinstance(arr, torch.Tensor):
            a = arr.detach().float()
            finite = torch.isfinite(a)
            if not finite.any():
                return
            a = a[finite]
            self.sum += float(a.sum().item())
            self.sum_sq += float(a.square().sum().item())
            self.count += int(a.numel())
        else:
            a = np.asarray(arr, dtype=np.float64)
            a = a[np.isfinite(a)]
            if a.size == 0:
                return
            self.sum += float(a.sum())
            self.sum_sq += float((a * a).sum())
            self.count += int(a.size)

    def to_dict(self) -> dict[str, Any]:
        if self.count == 0:
            return dict(sum=0.0, sum_sq=0.0, count=0, mean=None)
        mean = self.sum / self.count
        var = max(0.0, self.sum_sq / self.count - mean * mean)
        return dict(sum=self.sum, sum_sq=self.sum_sq, count=self.count, mean=mean, std=math.sqrt(var))


class PaperObservationRunner:
    """Encodes RVS videos causally without compression and audits Obs. 1, 2, 3A, 3B."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        *,
        device: str = "cuda:0",
        dtype_name: str = "float16",
        n_local_frames: int = 80,
        chunk_frames: int = 8,
        recent_frames: int = 2,
        topk_list: tuple[int, ...] = (8, 16, 32, 64),
        react_k_list: tuple[int, ...] = (8, 16, 32),
        kv_archive_device: str = "auto",
        local_files_only: bool = True,
    ) -> None:
        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype_name = dtype_name
        self.dtype = getattr(torch, dtype_name)
        self.n_local_frames = int(n_local_frames)
        self.chunk_frames = int(chunk_frames)
        self.recent_frames = int(recent_frames)
        self.topk_list = tuple(sorted(set(topk_list)))
        self.react_k_list = tuple(sorted(set(react_k_list)))
        self.kv_archive_device = kv_archive_device
        self.local_files_only = local_files_only

        self.processor = None
        self.model = None
        self.decoder = None
        self.num_layers = 0
        self.num_q_heads = 0
        self.num_kv_heads = 0
        self.head_dim = 0
        self.group_size = 0
        self.max_pos = 0
        self.inv_freq: torch.Tensor | None = None
        self.attn_scaling = 1.0
        self.omega_norms: np.ndarray | None = None
        self.sink_ids: torch.Tensor | None = None
        self.sink_len = 0

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor

        self.processor = LlavaOnevisionProcessor.from_pretrained(
            self.model_path, local_files_only=self.local_files_only
        )
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            self.model_path,
            dtype=self.dtype,
            device_map=str(self.device),
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=self.local_files_only,
        ).eval()
        self.decoder = self.model.model.language_model
        cfg = self.decoder.config
        if cfg.model_type != "qwen2":
            raise ValueError(f"Expected qwen2 decoder, got {cfg.model_type}")
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.hidden_size // cfg.num_attention_heads)
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.max_pos = int(cfg.max_position_embeddings)

        # Runtime geometry assertions per Section 2.1 of experiments_design.md.
        assert self.num_layers == 28, f"Expected L=28, got {self.num_layers}"
        assert self.num_q_heads == 28, f"Expected H_q=28, got {self.num_q_heads}"
        assert self.num_kv_heads == 4, f"Expected H_kv=4, got {self.num_kv_heads}"
        assert self.head_dim == 128, f"Expected d=128, got {self.head_dim}"

        rotary = self.decoder.rotary_emb
        self.inv_freq = rotary.inv_freq.detach().to(device=self.device, dtype=torch.float32)
        self.attn_scaling = float(getattr(rotary, "attention_scaling", 1.0))

        omega = extract_o_proj_head_norms(self.decoder)
        if omega is None:
            raise RuntimeError("Failed to extract frozen o_proj head norms")
        self.omega_norms = omega.detach().cpu().numpy().astype(np.float64)

        self.sink_ids = self.processor.tokenizer(INIT_PROMPT, return_tensors="pt").input_ids.to(self.device)
        self.sink_len = int(self.sink_ids.shape[1])

    @torch.inference_mode()
    def _extract_video_features_streaming(
        self,
        source: Any,
        kind: str,
        indices: list[int],
        batch_size: int = 16,
    ) -> tuple[torch.Tensor, tuple[int, int], int, dict[str, Any], np.ndarray]:
        """Stream-decode RGB frames in small batches, extracting vision features & RGB uniformity masks."""
        feats = []
        rgb_unif_parts = []
        processed_shape = None
        spatial = None
        tokens_per_frame = 196
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch_imgs = read_frame_batch(source, kind, batch_idx)
            px = self.processor.video_processor(
                videos=batch_imgs,
                do_sample_frames=False,
                return_tensors="pt",
            ).pixel_values_videos.to(device=self.device, dtype=self.dtype)
            if processed_shape is not None and processed_shape != tuple(px.shape[-2:]):
                raise ValueError("Processed frame dimensions changed across batches")
            processed_shape = tuple(px.shape[-2:])
            out = self.model.model.get_video_features(
                pixel_values=px,
                vision_feature_layer=self.model.config.vision_feature_layer,
                vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
                return_dict=True,
            )
            pool_out = out.pooler_output.to(self.device)
            feats.append(pool_out)
            if spatial is None:
                tokens_per_frame = int(pool_out.shape[1] // len(batch_idx))
                assert tokens_per_frame == 196, f"Expected N=196, got {tokens_per_frame}"
                spatial = video_token_layout(
                    self.processor.video_processor,
                    self.model.config.vision_config,
                    processed_shape,
                    tokens_per_frame,
                )
            rgb_unif_parts.append(compute_frame_rgb_uniform_masks(batch_imgs, spatial))
            if (start // batch_size) % 20 == 0 or start + batch_size >= len(indices):
                print(f"    [Vision] {min(start + batch_size, len(indices))}/{len(indices)} frames", flush=True)
            del out, px, batch_imgs
        vfeat = torch.cat(feats, dim=1)
        rgb_unif_np = np.concatenate(rgb_unif_parts, axis=0)
        return vfeat, processed_shape, tokens_per_frame, spatial, rgb_unif_np

    @torch.inference_mode()
    def _extract_video_features(
        self, images: np.ndarray, batch_size: int = 16
    ) -> tuple[torch.Tensor, tuple[int, int], int]:
        feats = []
        processed_shape = None
        for start in range(0, len(images), batch_size):
            px = self.processor.video_processor(
                videos=images[start : start + batch_size],
                do_sample_frames=False,
                return_tensors="pt",
            ).pixel_values_videos.to(device=self.device, dtype=self.dtype)
            if processed_shape is not None and processed_shape != tuple(px.shape[-2:]):
                raise ValueError("Processed frame dimensions changed across batches")
            processed_shape = tuple(px.shape[-2:])
            out = self.model.model.get_video_features(
                pixel_values=px,
                vision_feature_layer=self.model.config.vision_feature_layer,
                vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
                return_dict=True,
            )
            feats.append(out.pooler_output.to(self.device))
            del out, px
        vfeat = torch.cat(feats, dim=1)  # [1, T * N, D]
        if vfeat.shape[1] % len(images) != 0:
            raise ValueError("Video features do not divide evenly into frames")
        tokens_per_frame = int(vfeat.shape[1] // len(images))
        assert tokens_per_frame == 196, f"Expected N=196, got {tokens_per_frame}"
        return vfeat, processed_shape, tokens_per_frame

    @torch.inference_mode()
    def _encode_prefix_and_video(
        self,
        vfeat: torch.Tensor,
        num_frames: int,
        tokens_per_frame: int,
    ) -> dict[str, Any]:
        """Uncompressed causal encoding of INIT_PROMPT + video frames with sliding-window RoPE guardrail.

        When total visual frames <= `self.n_local_frames`, this is bit-exact full causal prefill.
        Beyond `self.n_local_frames`, the encoding attention attends to `[sink, last n_local_frames]`
        while archiving 100% uncompressed pre-RoPE K, aligned post-RoPE K, and V for ALL frames.
        """
        emb = self.decoder.get_input_embeddings()
        layers = self.decoder.layers
        L, H_q, H_kv, d, N = self.num_layers, self.num_q_heads, self.num_kv_heads, self.head_dim, tokens_per_frame
        sink_len = self.sink_len
        n_local_tok = self.n_local_frames * N

        # Decide archive storage device (GPU preferred on 72GB RTX PRO 5000 if fits comfortably).
        need_bytes = 2 * L * num_frames * H_kv * N * d * 2  # K_pre + V in FP16
        if self.kv_archive_device == "cuda":
            archive_dev = self.device
        elif self.kv_archive_device == "cpu":
            archive_dev = torch.device("cpu")
        else:
            free_mem, _ = torch.cuda.mem_get_info(self.device)
            archive_dev = self.device if free_mem > need_bytes + 12 * (1024**3) else torch.device("cpu")

        # Pre-allocate archives: [L, T, H_kv, N, d] FP16.
        k_archive = torch.empty((L, num_frames, H_kv, N, d), dtype=self.dtype, device=archive_dev)
        v_archive = torch.empty((L, num_frames, H_kv, N, d), dtype=self.dtype, device=archive_dev)

        # Compact per-frame Stage-1 scores & masks kept on GPU (~79 MB each for 1800 frames).
        psi_all = torch.empty((L, num_frames, H_kv, N), dtype=torch.float16, device=self.device)
        pi_all = torch.empty((L, num_frames, H_kv, N), dtype=torch.float16, device=self.device)
        vnorm_all = torch.empty((L, num_frames, H_kv, N), dtype=torch.float16, device=self.device)
        v_dev_all = torch.empty((L, num_frames, H_kv, N), dtype=torch.float16, device=self.device)
        mask_head_all = torch.empty((L, num_frames, H_kv, N), dtype=torch.bool, device=self.device)
        mask_shared_all = torch.empty((L, num_frames, N), dtype=torch.bool, device=self.device)
        psi_shared_all = torch.empty((L, num_frames, N), dtype=torch.float16, device=self.device)

        # Pre-RoPE summary keys for DiP-KV retrieval alignment audit: [L, T, H_kv, d] FP16.
        summary_k_full = torch.empty((L, num_frames, H_kv, d), dtype=self.dtype, device=self.device)
        summary_k_high = torch.empty((L, num_frames, H_kv, d), dtype=self.dtype, device=self.device)

        # Obs. 2 streaming accumulators across all (frame, layer).
        iou_mat_sum = np.zeros((L, H_kv, H_kv), dtype=np.float64)
        iou_pair_sum = 0.0
        iou_pair_sum_sq = 0.0
        iou_pair_cnt = 0
        keep_ratio_sum = np.zeros((L, H_kv), dtype=np.float64)
        intra_spread_sum = 0.0
        intra_spread_cnt = 0
        union_cov_sum = 0.0
        single_cov_sum = 0.0
        excl_of_frame_sum = 0.0
        excl_of_union_sum = 0.0
        drop_loss_sum = 0.0
        pad_rate_sum = 0.0
        pad_norm_psi_sum = 0.0
        pad_norm_psi_cnt = 0
        hw_recon_err_sum = 0.0
        sh_recon_err_sum = 0.0
        recon_cnt = 0
        v_sq_sum = np.zeros((L, H_kv), dtype=np.float64)
        v_elem_cnt = 0

        # 1) Encode system prompt prefix (sink).
        sink_h = emb(self.sink_ids)  # [1, sink_len, hidden]
        sink_pos = torch.arange(sink_len, device=self.device, dtype=torch.long)
        sink_k_pre = torch.empty((L, H_kv, sink_len, d), dtype=self.dtype, device=self.device)
        sink_k_post = torch.empty((L, H_kv, sink_len, d), dtype=self.dtype, device=self.device)
        sink_v = torch.empty((L, H_kv, sink_len, d), dtype=self.dtype, device=self.device)

        h_state = sink_h
        for l_idx, layer in enumerate(layers):
            attn = layer.self_attn
            residual = h_state
            normed = layer.input_layernorm(h_state)
            q_p = attn.q_proj(normed).view(1, sink_len, H_q, d).transpose(1, 2)
            k_p = attn.k_proj(normed).view(1, sink_len, H_kv, d).transpose(1, 2)
            v_p = attn.v_proj(normed).view(1, sink_len, H_kv, d).transpose(1, 2)
            q_r = apply_rope_positions(q_p, sink_pos, self.inv_freq, self.attn_scaling)
            k_r = apply_rope_positions(k_p, sink_pos, self.inv_freq, self.attn_scaling)
            sink_k_pre[l_idx] = k_p[0]
            sink_k_post[l_idx] = k_r[0]
            sink_v[l_idx] = v_p[0]
            attn_out = F.scaled_dot_product_attention(
                q_r, k_r, v_p, is_causal=True, enable_gqa=True, scale=attn.scaling
            )
            attn_out = attn_out.transpose(1, 2).reshape(1, sink_len, H_q * d)
            h_state = residual + attn.o_proj(attn_out)
            h_state = h_state + layer.mlp(layer.post_attention_layernorm(h_state))

        # Active sliding window of pre-RoPE K and V per layer: lists of [H_kv, win_len, d].
        win_k_pre = [torch.empty((H_kv, 0, d), dtype=self.dtype, device=self.device) for _ in range(L)]
        win_v = [torch.empty((H_kv, 0, d), dtype=self.dtype, device=self.device) for _ in range(L)]

        # 2) Stream video frames causally in chunks.
        for f_start in range(0, num_frames, self.chunk_frames):
            f_end = min(num_frames, f_start + self.chunk_frames)
            c_frames = f_end - f_start
            c_len = c_frames * N
            h_state = vfeat[:, f_start * N : f_end * N, :]  # [1, c_len, hidden]

            for l_idx, layer in enumerate(layers):
                attn = layer.self_attn
                residual = h_state
                normed = layer.input_layernorm(h_state)
                q_p = attn.q_proj(normed).view(1, c_len, H_q, d).transpose(1, 2)   # [1, H_q, c_len, d]
                k_p = attn.k_proj(normed).view(1, c_len, H_kv, d).transpose(1, 2)  # [1, H_kv, c_len, d]
                v_p = attn.v_proj(normed).view(1, c_len, H_kv, d).transpose(1, 2)  # [1, H_kv, c_len, d]

                # ---- Capture exact pre-RoPE frame states & Stage-1 quantities ----
                q_pf = q_p[0].view(H_q, c_frames, N, d).transpose(0, 1).contiguous()      # [c_f, H_q, N, d]
                k_pf = k_p[0].view(H_kv, c_frames, N, d).transpose(0, 1).contiguous()     # [c_f, H_kv, N, d]
                v_pf = v_p[0].view(H_kv, c_frames, N, d).transpose(0, 1).contiguous()     # [c_f, H_kv, N, d]

                # Archive uncompressed K_pre and V.
                k_archive[l_idx, f_start:f_end].copy_(k_pf, non_blocking=True)
                v_archive[l_idx, f_start:f_end].copy_(v_pf, non_blocking=True)

                # Compute exact `frame_query_stats` per frame via model/suprkv/segments.py.
                q_stats_list = [frame_query_stats(q_pf[fi]) for fi in range(c_frames)]
                q_stats = torch.stack(q_stats_list, dim=0)  # [c_f, 2, H_q, d] FP32
                s1 = stage1_intra_frame_components(q_stats, k_pf, v_pf)

                psi_c = s1["psi"]                 # [c_f, H_kv, N]
                pi_c = s1["pi"]                   # [c_f, H_kv, N]
                vnorm_c = s1["vnorm"]             # [c_f, H_kv, N]
                v_dev_c = s1["v_dev"]             # [c_f, H_kv, N]
                mask_h_c = s1["mask_head"]        # [c_f, H_kv, N]
                mask_s_c = s1["mask_shared"]      # [c_f, N]
                psi_s_c = s1["psi_shared"]        # [c_f, N]
                y_mean_c = s1["y_mean"]           # [c_f, H_kv, d]

                psi_all[l_idx, f_start:f_end] = psi_c.half()
                pi_all[l_idx, f_start:f_end] = pi_c.half()
                vnorm_all[l_idx, f_start:f_end] = vnorm_c.half()
                v_dev_all[l_idx, f_start:f_end] = v_dev_c.half()
                mask_head_all[l_idx, f_start:f_end] = mask_h_c
                mask_shared_all[l_idx, f_start:f_end] = mask_s_c
                psi_shared_all[l_idx, f_start:f_end] = psi_s_c.half()

                # Pre-RoPE summary keys (full frame & high-nucleus mean).
                kf_fp32 = k_pf.float()
                summary_k_full[l_idx, f_start:f_end] = kf_fp32.mean(dim=2).to(self.dtype)
                mh_f = mask_h_c.float()
                mh_cnt = mh_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                summary_k_high[l_idx, f_start:f_end] = (
                    (kf_fp32 * mh_f.unsqueeze(-1)).sum(dim=2) / mh_cnt
                ).to(self.dtype)

                # ---- Accumulate Obs. 2 spatial specialization & shared-mask degradation ----
                # Value RMS accumulation
                v_sq_sum[l_idx] += v_pf.float().square().sum(dim=(0, 2, 3)).cpu().numpy()
                if l_idx == 0:
                    v_elem_cnt += c_frames * N * d

                # Pairwise 4x4 IoU [c_f, H_kv, H_kv]
                mh_u = mh_f  # [c_f, 4, N]
                inter = torch.einsum("fhn,fkn->fhk", mh_u, mh_u)
                sums = mh_u.sum(dim=-1)  # [c_f, 4]
                union = (sums.unsqueeze(2) + sums.unsqueeze(1) - inter).clamp(min=1.0)
                iou_c = inter / union  # [c_f, 4, 4]
                iou_mat_sum[l_idx] += iou_c.sum(dim=0).cpu().numpy()

                tri_u = torch.triu(torch.ones((H_kv, H_kv), dtype=torch.bool, device=self.device), diagonal=1)
                off_vals = iou_c[:, tri_u]  # [c_f, 6]
                iou_pair_sum += float(off_vals.sum().item())
                iou_pair_sum_sq += float(off_vals.square().sum().item())
                iou_pair_cnt += int(off_vals.numel())

                # Per-head keep ratios & spread
                r_c = sums / float(N)  # [c_f, 4]
                keep_ratio_sum[l_idx] += r_c.sum(dim=0).cpu().numpy()
                intra_spread_sum += float((r_c.amax(dim=-1) - r_c.amin(dim=-1)).sum().item())
                intra_spread_cnt += c_frames

                # Complementarity: union coverage, single-head coverage, head-exclusive tokens
                head_counts_tok = mask_h_c.sum(dim=1)  # [c_f, N] in 0..4
                union_mask = head_counts_tok > 0
                excl_mask = head_counts_tok == 1
                union_cov_sum += float(union_mask.float().mean(dim=-1).sum().item())
                single_cov_sum += float(r_c.mean(dim=-1).sum().item())
                excl_of_frame_sum += float(excl_mask.float().mean(dim=-1).sum().item())
                excl_of_union_sum += float(
                    (excl_mask.float().sum(dim=-1) / union_mask.float().sum(dim=-1).clamp(min=1.0)).sum().item()
                )

                # Layer-shared avg mask degradation
                # 1) Sparse-head peak drop loss
                h_min = torch.argmin(sums, dim=-1)  # [c_f]
                f_idx_ar = torch.arange(c_frames, device=self.device)
                mh_sparse = mask_h_c[f_idx_ar, h_min]  # [c_f, N]
                psi_sparse = psi_c[f_idx_ar, h_min]    # [c_f, N]
                dropped_sparse = mh_sparse & (~mask_s_c)
                drop_num = (psi_sparse * dropped_sparse.float()).sum(dim=-1)
                drop_den = (psi_sparse * mh_sparse.float()).sum(dim=-1).clamp(min=1e-12)
                drop_loss_sum += float((drop_num / drop_den).sum().item())

                # 2) Low-innovation padding rate & normalized psi on padded tokens
                ms_exp = mask_s_c.unsqueeze(1).expand_as(mask_h_c)  # [c_f, 4, N]
                padded = ms_exp & (~mask_h_c)
                ms_cnt = mask_s_c.float().sum(dim=-1, keepdim=True).clamp(min=1.0)  # [c_f, 1]
                pad_rate = padded.float().sum(dim=-1) / ms_cnt  # [c_f, 4]
                pad_rate_sum += float(pad_rate.mean(dim=-1).sum().item())
                psi_norm_rel = psi_c / psi_c.mean(dim=-1, keepdim=True).clamp(min=1e-12)
                if padded.any():
                    pad_vals = psi_norm_rel[padded]
                    pad_norm_psi_sum += float(pad_vals.sum().item())
                    pad_norm_psi_cnt += int(pad_vals.numel())

                # 3) Proposition 4.1 output reconstruction error at matched per-layer total tokens
                # Headwise: mask_h_c; Shared matched-budget: top m_shared = round(sum_h |I_h^+| / H_kv)
                m_shared = torch.round(sums.mean(dim=-1)).long().clamp(min=1, max=N)  # [c_f]
                mask_s_matched = _matched_topk_mask(psi_s_c, m_shared).unsqueeze(1).expand_as(mask_h_c)
                v_fp32 = v_pf.float()
                y_norm = y_mean_c.norm(dim=-1).clamp(min=1e-12)  # [c_f, 4]

                for err_kind, m_use in (("hw", mask_h_c), ("sh", mask_s_matched)):
                    w = pi_c * m_use.float()
                    w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    y_hat = torch.einsum("fhn,fhnd->fhd", w, v_fp32) / w_sum
                    rel_e = (y_hat - y_mean_c).norm(dim=-1) / y_norm  # [c_f, 4]
                    if err_kind == "hw":
                        hw_recon_err_sum += float(rel_e.mean(dim=-1).sum().item())
                    else:
                        sh_recon_err_sum += float(rel_e.mean(dim=-1).sum().item())
                recon_cnt += c_frames

                # ---- Causal sliding-window attention to produce next-layer hidden states ----
                wk_pre = win_k_pre[l_idx]  # [H_kv, win_len, d]
                wv = win_v[l_idx]
                win_len = int(wk_pre.shape[1])

                cur_pos = torch.arange(sink_len + win_len, sink_len + win_len + c_len, device=self.device, dtype=torch.long)
                q_r = apply_rope_positions(q_p, cur_pos, self.inv_freq, self.attn_scaling)
                k_r = apply_rope_positions(k_p, cur_pos, self.inv_freq, self.attn_scaling)

                if win_len > 0:
                    win_pos = torch.arange(sink_len, sink_len + win_len, device=self.device, dtype=torch.long)
                    wk_r = apply_rope_positions(wk_pre.unsqueeze(0), win_pos, self.inv_freq, self.attn_scaling)
                    k_full = torch.cat([sink_k_post[l_idx].unsqueeze(0), wk_r, k_r], dim=2)
                    v_full = torch.cat([sink_v[l_idx].unsqueeze(0), wv.unsqueeze(0), v_p], dim=2)
                else:
                    k_full = torch.cat([sink_k_post[l_idx].unsqueeze(0), k_r], dim=2)
                    v_full = torch.cat([sink_v[l_idx].unsqueeze(0), v_p], dim=2)

                past_len = sink_len + win_len
                total_len = past_len + c_len
                # Causal mask: chunk token i attends to [0 .. past_len + i].
                attn_mask = torch.zeros((1, 1, c_len, total_len), dtype=torch.bool, device=self.device)
                attn_mask[:, :, :, :past_len] = True
                tril = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=self.device))
                attn_mask[:, :, :, past_len:] = tril

                attn_out = F.scaled_dot_product_attention(
                    q_r, k_full, v_full, attn_mask=attn_mask, enable_gqa=True, scale=attn.scaling
                )
                attn_out = attn_out.transpose(1, 2).reshape(1, c_len, H_q * d)
                h_state = residual + attn.o_proj(attn_out)
                h_state = h_state + layer.mlp(layer.post_attention_layernorm(h_state))

                # Update sliding window [keep last n_local_tok tokens].
                new_wk = torch.cat([wk_pre, k_p[0]], dim=1)
                new_wv = torch.cat([wv, v_p[0]], dim=1)
                if new_wk.shape[1] > n_local_tok:
                    new_wk = new_wk[:, -n_local_tok:].contiguous()
                    new_wv = new_wv[:, -n_local_tok:].contiguous()
                win_k_pre[l_idx] = new_wk
                win_v[l_idx] = new_wv

        del win_k_pre, win_v
        torch.cuda.empty_cache()

        # Finalize Obs. 2 per-video stats.
        total_fl = float(num_frames * L)
        rms_v = np.sqrt(v_sq_sum / max(1, v_elem_cnt))  # [L, H_kv]
        cal_v = rms_v * self.omega_norms                # [L, H_kv]
        raw_ratio = (rms_v.max(axis=1) / np.maximum(rms_v.min(axis=1), 1e-12)).mean()
        cal_ratio = (cal_v.max(axis=1) / np.maximum(cal_v.min(axis=1), 1e-12)).mean()

        obs2_video = dict(
            num_frames=int(num_frames),
            iou_matrix_4x4_by_layer=(iou_mat_sum / max(1, num_frames)).tolist(),
            iou_pair_sum=iou_pair_sum,
            iou_pair_sum_sq=iou_pair_sum_sq,
            iou_pair_count=iou_pair_cnt,
            keep_ratio_28x4=(keep_ratio_sum / max(1, num_frames)).tolist(),
            intra_spread_sum=intra_spread_sum,
            intra_spread_count=intra_spread_cnt,
            union_cov_sum=union_cov_sum,
            single_cov_sum=single_cov_sum,
            excl_of_frame_sum=excl_of_frame_sum,
            excl_of_union_sum=excl_of_union_sum,
            drop_loss_sum=drop_loss_sum,
            pad_rate_sum=pad_rate_sum,
            pad_norm_psi_sum=pad_norm_psi_sum,
            pad_norm_psi_count=pad_norm_psi_cnt,
            hw_recon_err_sum=hw_recon_err_sum,
            sh_recon_err_sum=sh_recon_err_sum,
            recon_count=recon_cnt,
            v_sq_sum_28x4=v_sq_sum.tolist(),
            v_elem_count=int(v_elem_cnt),
            raw_v_rms_max_min_ratio=float(raw_ratio),
            cal_v_rms_max_min_ratio=float(cal_ratio),
        )

        # Precompute aligned post-RoPE keys (-196 .. -1) once for fast long-video auditing.
        # Keep in k_archive_aligned ONLY if we have free VRAM; otherwise rotate per-block on the fly.
        pos_frame_aligned = torch.arange(-N, 0, device=self.device, dtype=torch.long)
        free_mem, _ = torch.cuda.mem_get_info(self.device)
        k_aligned = None
        if archive_dev.type == "cuda" and free_mem > need_bytes // 2 + 8 * (1024**3):
            k_aligned = torch.empty_like(k_archive)
            for l_idx in range(L):
                for s in range(0, num_frames, 64):
                    e = min(num_frames, s + 64)
                    k_aligned[l_idx, s:e] = apply_rope_positions(
                        k_archive[l_idx, s:e], pos_frame_aligned, self.inv_freq, self.attn_scaling
                    )

        return dict(
            sink_k_pre=sink_k_pre,
            sink_k_post=sink_k_post,
            sink_v=sink_v,
            k_archive=k_archive,
            k_aligned=k_aligned,
            v_archive=v_archive,
            psi=psi_all,
            pi=pi_all,
            vnorm=vnorm_all,
            v_dev=v_dev_all,
            mask_head=mask_head_all,
            mask_shared=mask_shared_all,
            psi_shared=psi_shared_all,
            summary_k_full=summary_k_full,
            summary_k_high=summary_k_high,
            obs2_video=obs2_video,
            archive_device=str(archive_dev),
        )

    @torch.inference_mode()
    def _audit_question_exact(
        self,
        state: dict[str, Any],
        suffix_ids: torch.Tensor,
        content_slice: slice,
        t_m: int,
        gt_frame_indices: list[int],
        *,
        block_frames: int = 64,
        audit_topk_frames: int = 8,
    ) -> dict[str, Any]:
        """Read-only exact post-hoc question-to-video attention audit over causal frames [0..t_m-1].

        Never mutates `state` (exact rewind guarantee).
        Uses native causal RoPE when `sink_len + t_m * 196 + n_q <= max_position_embeddings`,
        and equal-distance frame-aligned RoPE (`-196..0` for history, `-R*196..0` for recent,
        `-n_local` for sink) for long prefixes > max_position_embeddings.
        """
        emb = self.decoder.get_input_embeddings()
        layers = self.decoder.layers
        L, H_q, H_kv, G, d = self.num_layers, self.num_q_heads, self.num_kv_heads, self.group_size, self.head_dim
        N = 196
        sink_len = self.sink_len
        n_q = int(suffix_ids.shape[1])
        use_native_rope = (sink_len + t_m * N + n_q) <= self.max_pos

        sink_k_pre = state["sink_k_pre"]
        sink_k_post = state["sink_k_post"]
        sink_v = state["sink_v"]
        k_archive = state["k_archive"]
        k_aligned = state["k_aligned"]
        v_archive = state["v_archive"]
        summary_k_full = state["summary_k_full"]

        pos_frame_aligned = torch.arange(-N, 0, device=self.device, dtype=torch.long)
        pos_q_zero = torch.arange(0, n_q, device=self.device, dtype=torch.long)
        pos_q_native = torch.arange(sink_len + t_m * N, sink_len + t_m * N + n_q, device=self.device, dtype=torch.long)
        pos_sink_aligned = torch.arange(
            -self.n_local_frames * N, -self.n_local_frames * N + sink_len, device=self.device, dtype=torch.long
        )
        causal_q_mask = torch.triu(torch.ones((n_q, n_q), dtype=torch.bool, device=self.device), diagonal=1)

        # Outputs per layer:
        # frame_mass: [L, H_kv, t_m] exact post-hoc M^{(l,h)}_q(f)
        # summary_scores: [L, H_kv, t_m] exact DiP-KV summary score z_bar
        frame_mass = torch.empty((L, H_kv, t_m), dtype=torch.float32, device=self.device)
        summary_scores = torch.empty((L, H_kv, t_m), dtype=torch.float32, device=self.device)
        # Token-level attention on union(gt_frame_indices, topk_audit_frames) per layer.
        gt_set = sorted({f for f in gt_frame_indices if 0 <= f < t_m})
        token_attn_gt: list[torch.Tensor] = []     # [len(gt_set), H_kv, N] per layer
        token_attn_top8: list[tuple[torch.Tensor, torch.Tensor]] = []  # (fids [H_kv, K8], attn [H_kv, K8, N])

        h_state = emb(suffix_ids)  # [1, n_q, hidden]
        q_c_start = content_slice.start or 0
        q_c_stop = content_slice.stop or n_q
        q_c_pos = torch.arange(0, q_c_stop - q_c_start, device=self.device, dtype=torch.long)
        sum_k_pos = torch.tensor([-((N + 1) // 2)], device=self.device, dtype=torch.long)

        for l_idx, layer in enumerate(layers):
            attn = layer.self_attn
            scale = float(attn.scaling)
            residual = h_state
            normed = layer.input_layernorm(h_state)
            q_p = attn.q_proj(normed).view(1, n_q, H_q, d).transpose(1, 2)   # [1, H_q, n_q, d]
            k_p = attn.k_proj(normed).view(1, n_q, H_kv, d).transpose(1, 2)  # [1, H_kv, n_q, d]
            v_p = attn.v_proj(normed).view(1, n_q, H_kv, d).transpose(1, 2)  # [1, H_kv, n_q, d]

            # --- DiP-KV online summary score z_bar_{f, l, h} (pre-RoPE summary key at -98) ---
            q_content_r = apply_rope_positions(
                q_p[:, :, q_c_start:q_c_stop, :], q_c_pos, self.inv_freq, self.attn_scaling
            )[0].float().view(H_kv, G, q_c_stop - q_c_start, d)  # [H_kv, G, n_c, d]
            sk_all = summary_k_full[l_idx, :t_m]  # [t_m, H_kv, d]
            sk_rot = apply_rope_positions(
                sk_all.transpose(0, 1).unsqueeze(2), sum_k_pos, self.inv_freq, self.attn_scaling
            ).squeeze(2).float()  # [H_kv, t_m, d]
            z_raw = torch.einsum("hgud,hfd->hguf", q_content_r, sk_rot) * scale
            summary_scores[l_idx] = z_raw.mean(dim=(1, 2))

            # --- Exact post-RoPE attention over [sink, all t_m uncompressed frames, self-question] ---
            q_pos = pos_q_native if use_native_rope else pos_q_zero
            q_r_h = apply_rope_positions(q_p, q_pos, self.inv_freq, self.attn_scaling)[0].view(H_kv, G, n_q, d)
            q_r = q_r_h.float()
            q_r_bmm = q_r_h.reshape(H_kv, G * n_q, d)  # FP16 for Tensor Core bmm
            k_q_r = apply_rope_positions(k_p, q_pos, self.inv_freq, self.attn_scaling)[0].float()  # [H_kv, n_q, d]
            v_q_f = v_p[0].float()

            if use_native_rope:
                sk_r = sink_k_post[l_idx].float()  # [H_kv, sink_len, d]
            else:
                sk_r = apply_rope_positions(
                    sink_k_pre[l_idx].unsqueeze(0), pos_sink_aligned, self.inv_freq, self.attn_scaling
                )[0].float()
            sv_f = sink_v[l_idx].float()

            # Online FlashAttention-style exact accumulation over sink + self-question + video frame blocks.
            # Sink logits: [H_kv, G, n_q, sink_len]
            logits_sink = torch.einsum("hgud,hsd->hgus", q_r, sk_r) * scale
            # Causal question self logits: [H_kv, G, n_q, n_q]
            logits_self = torch.einsum("hgud,hvd->hguv", q_r, k_q_r) * scale
            logits_self = logits_self.masked_fill(causal_q_mask.view(1, 1, n_q, n_q), float("-inf"))

            # Initialize running max, denom, and weighted V accumulator from [sink, self].
            logits_text = torch.cat([logits_sink, logits_self], dim=-1)  # [H_kv, G, n_q, sink+n_q]
            v_text = torch.cat([sv_f, v_q_f], dim=1)  # [H_kv, sink+n_q, d]
            m_run = logits_text.amax(dim=-1)  # [H_kv, G, n_q]
            exp_text = torch.exp(logits_text - m_run.unsqueeze(-1))
            l_run = exp_text.sum(dim=-1)      # [H_kv, G, n_q]
            o_run = torch.einsum("hgut,htd->hgud", exp_text, v_text)  # [H_kv, G, n_q, d]

            frame_lse = torch.empty((H_kv, G, n_q, t_m), dtype=torch.float32, device=self.device)
            recent_start = max(0, t_m - self.recent_frames)

            for s in range(0, t_m, block_frames):
                e = min(t_m, s + block_frames)
                bf = e - s
                if use_native_rope:
                    kb_pre = k_archive[l_idx, s:e].to(self.device, non_blocking=True)  # [bf, H_kv, N, d]
                    pos_b = torch.arange(
                        sink_len + s * N, sink_len + e * N, device=self.device, dtype=torch.long
                    ).view(bf, N)
                    kb_r = apply_rope_positions(
                        kb_pre, pos_b.unsqueeze(1), self.inv_freq, self.attn_scaling
                    )  # [bf, H_kv, N, d]
                else:
                    if k_aligned is not None and e <= recent_start:
                        kb_r = k_aligned[l_idx, s:e]  # [bf, H_kv, N, d]
                    else:
                        kb_pre = k_archive[l_idx, s:e].to(self.device, non_blocking=True)
                        # Historical frames at [-N..-1], protected recent R frames at [-R*N..-1].
                        if s >= recent_start:
                            # Entire block is recent
                            r_off = (s - t_m) * N
                            pos_b = torch.arange(r_off, r_off + bf * N, device=self.device, dtype=torch.long).view(bf, N)
                            kb_r = apply_rope_positions(
                                kb_pre, pos_b.unsqueeze(1), self.inv_freq, self.attn_scaling
                            )
                        elif e <= recent_start:
                            kb_r = apply_rope_positions(kb_pre, pos_frame_aligned, self.inv_freq, self.attn_scaling)
                        else:
                            # Mixed block containing both history and recent frames
                            split = recent_start - s
                            kb_hist = apply_rope_positions(kb_pre[:split], pos_frame_aligned, self.inv_freq, self.attn_scaling)
                            r_cnt = bf - split
                            pos_rec = torch.arange(-r_cnt * N, 0, device=self.device, dtype=torch.long).view(r_cnt, N)
                            kb_rec = apply_rope_positions(
                                kb_pre[split:], pos_rec.unsqueeze(1), self.inv_freq, self.attn_scaling
                            )
                            kb_r = torch.cat([kb_hist, kb_rec], dim=0)

                vb = v_archive[l_idx, s:e].to(self.device, non_blocking=True)  # [bf, H_kv, N, d]
                # Reshape to [H_kv, bf * N, d] and use Tensor Core FP16 bmm + FP32 softmax
                kb_flat = kb_r.permute(1, 0, 2, 3).reshape(H_kv, bf * N, d)
                vb_flat = vb.permute(1, 0, 2, 3).reshape(H_kv, bf * N, d)

                # logits_b: [H_kv, G, n_q, bf * N] in FP32
                logits_b = (
                    torch.bmm(q_r_bmm, kb_flat.transpose(1, 2)).float().view(H_kv, G, n_q, bf * N) * scale
                )
                # Per-frame LSE for exact frame attention mass M^{(l,h)}_q(f)
                logits_b_4d = logits_b.view(H_kv, G, n_q, bf, N)
                frame_lse[:, :, :, s:e] = torch.logsumexp(logits_b_4d, dim=-1)

                # Online softmax update for exact attention output
                m_b = logits_b.amax(dim=-1)
                m_new = torch.maximum(m_run, m_b)
                alpha_old = torch.exp(m_run - m_new)
                exp_b = torch.exp(logits_b - m_new.unsqueeze(-1))
                l_run = l_run * alpha_old + exp_b.sum(dim=-1)
                exp_b_h = exp_b.view(H_kv, G * n_q, bf * N).to(self.dtype)
                o_b = torch.bmm(exp_b_h, vb_flat).float().view(H_kv, G, n_q, d)
                o_run = o_run * alpha_old.unsqueeze(-1) + o_b
                m_run = m_new

            total_lse = m_run + torch.log(l_run.clamp(min=1e-30))  # [H_kv, G, n_q]
            # Exact per-KV-head frame mass over question CONTENT tokens Q_m!
            frame_probs = torch.exp(
                frame_lse[:, :, q_c_start:q_c_stop, :] - total_lse[:, :, q_c_start:q_c_stop].unsqueeze(-1)
            )  # [H_kv, G, n_c, t_m]
            f_mass_l = frame_probs.mean(dim=(1, 2))  # [H_kv, t_m]
            frame_mass[l_idx] = f_mass_l

            # Compute exact token-level attention a^{(l,h)}_q(f, i) on GT frames and top-8 frames.
            k8 = min(audit_topk_frames, t_m)
            top8_fids = torch.topk(f_mass_l, k=k8, dim=-1).indices  # [H_kv, k8]
            need_fids = sorted(set(gt_set).union(top8_fids.reshape(-1).tolist()))
            if need_fids:
                fid_tensor = torch.tensor(need_fids, device=self.device, dtype=torch.long)
                fid_arch = fid_tensor.to(k_archive.device)
                if use_native_rope:
                    kb_need = k_archive[l_idx, fid_arch].to(self.device)  # [nf, H_kv, N, d]
                    pos_need = (sink_len + fid_tensor[:, None] * N) + torch.arange(N, device=self.device)[None, :]
                    kb_need_r = apply_rope_positions(
                        kb_need, pos_need.unsqueeze(1), self.inv_freq, self.attn_scaling
                    )
                else:
                    if k_aligned is not None and max(need_fids) < recent_start:
                        kb_need_r = k_aligned[l_idx, fid_tensor]
                    else:
                        kb_need = k_archive[l_idx, fid_arch].to(self.device)
                        pos_rows = []
                        for fid in need_fids:
                            if fid >= recent_start:
                                r_off = (fid - t_m) * N
                                pos_rows.append(torch.arange(r_off, r_off + N, device=self.device, dtype=torch.long))
                            else:
                                pos_rows.append(pos_frame_aligned)
                        pos_need = torch.stack(pos_rows, dim=0)  # [nf, N]
                        kb_need_r = apply_rope_positions(
                            kb_need, pos_need.unsqueeze(1), self.inv_freq, self.attn_scaling
                        )

                # [nf, H_kv, N, d] -> logits against q_r[:, :, q_c_start:q_c_stop, :]
                q_c_r = q_r[:, :, q_c_start:q_c_stop, :]  # [H_kv, G, n_c, d]
                lse_c = total_lse[:, :, q_c_start:q_c_stop]  # [H_kv, G, n_c]
                logits_need = torch.einsum("hgud,fhnd->fhgun", q_c_r, kb_need_r.float()) * scale
                probs_need = torch.exp(logits_need - lse_c[None, :, :, :, None]).mean(dim=(2, 3))  # [nf, H_kv, N]
                fid_to_pos = {fid: idx for idx, fid in enumerate(need_fids)}

                if gt_set:
                    gt_idx_t = torch.tensor([fid_to_pos[f] for f in gt_set], device=self.device, dtype=torch.long)
                    token_attn_gt.append(probs_need[gt_idx_t])  # [len(gt), H_kv, N]
                else:
                    token_attn_gt.append(torch.empty((0, H_kv, N), dtype=torch.float32, device=self.device))

                top8_attn = torch.empty((H_kv, k8, N), dtype=torch.float32, device=self.device)
                top8_cpu = top8_fids.cpu().tolist()
                for h in range(H_kv):
                    row_idx = torch.tensor([fid_to_pos[f] for f in top8_cpu[h]], device=self.device, dtype=torch.long)
                    top8_attn[h] = probs_need[row_idx, h]
                token_attn_top8.append((top8_fids, top8_attn))
            else:
                token_attn_gt.append(torch.empty((0, H_kv, N), dtype=torch.float32, device=self.device))
                token_attn_top8.append(
                    (
                        torch.empty((H_kv, 0), dtype=torch.long, device=self.device),
                        torch.empty((H_kv, 0, N), dtype=torch.float32, device=self.device),
                    )
                )

            # Finish decoder layer forward pass for question tokens
            attn_out = (o_run / l_run.clamp(min=1e-30).unsqueeze(-1)).to(self.dtype)
            attn_out = attn_out.reshape(H_q, n_q, d).transpose(0, 1).reshape(1, n_q, H_q * d)
            h_state = residual + attn.o_proj(attn_out)
            h_state = h_state + layer.mlp(layer.post_attention_layernorm(h_state))

        return dict(
            use_native_rope=use_native_rope,
            frame_mass=frame_mass,             # [L, H_kv, t_m]
            summary_scores=summary_scores,     # [L, H_kv, t_m]
            gt_fids=gt_set,
            token_attn_gt=token_attn_gt,       # list[L] of [len(gt), H_kv, N]
            token_attn_top8=token_attn_top8,   # list[L] of ([H_kv, k8], [H_kv, k8, N])
            last_hidden=h_state.detach(),      # for rewind verification in smoke test
        )

    @torch.inference_mode()
    def _accumulate_obs1_on_frames(
        self,
        acc: dict[str, Any],
        a_tok: torch.Tensor,
        vnorm: torch.Tensor,
        pi: torch.Tensor,
        psi: torch.Tensor,
        v_dev: torch.Tensor,
        mask_self: torch.Tensor,
        v_vals: torch.Tensor,
        rgb_unif: torch.Tensor,
    ) -> None:
        """Vectorized Obs. 1 metric accumulation on a batch of slots [S, N].

        Inputs:
          a_tok:     [S, N] raw post-hoc QA token attention mass a^{(l,h)}_q(f, i)
          vnorm, pi, psi, v_dev: [S, N] FP32
          mask_self: [S, N] bool (Stage-1 variational nucleus)
          v_vals:    [S, N, d] FP32
          rgb_unif:  [S, N] bool (low-texture or border RGB patch)
        """
        if a_tok.numel() == 0:
            return
        n_tok = a_tok.shape[-1]
        mass = a_tok.sum(dim=-1, keepdim=True)
        valid = mass.squeeze(-1) > 1e-12
        if not valid.any():
            return
        a_tok = a_tok[valid]
        mass = mass[valid]
        vnorm = vnorm[valid]
        pi = pi[valid]
        psi = psi[valid]
        v_dev = v_dev[valid]
        mask_self = mask_self[valid]
        v_vals = v_vals[valid]
        rgb_unif = rgb_unif[valid]

        a_tilde = a_tok / mass  # [S, N], sums to 1 per slot
        n_s = mask_self.sum(dim=-1).clamp(min=1)  # [S]
        keep_ratio = n_s.float() / float(n_tok)

        # Primary zero-innovation homogeneous sink set S^{sink}:
        # bottom 50% Value deviation AND below-uniform QA mass (< 1/N).
        med_vdev = v_dev.median(dim=-1, keepdim=True).values
        low_qa = a_tilde < (1.0 / float(n_tok))
        sink_primary = (v_dev <= med_vdev) & low_qa
        sink_rgb = rgb_unif & low_qa

        # Exact full attention output y = sum_i a_tilde_i v_i
        y_full = torch.einsum("sn,snd->sd", a_tilde, v_vals)
        y_norm = y_full.norm(dim=-1).clamp(min=1e-12)

        # Mechanism diagnostic: top-10% pi tokens (top 20 out of 196)
        k10 = max(1, int(round(0.10 * n_tok)))
        top10_mask = _matched_topk_mask(pi, torch.full((pi.shape[0],), k10, device=pi.device, dtype=torch.long))
        rel_dev = v_dev / v_dev.mean(dim=-1, keepdim=True).clamp(min=1e-12)
        hi_pi_low_qa = top10_mask & low_qa
        hi_pi_hi_qa = top10_mask & (~low_qa)
        if hi_pi_low_qa.any():
            acc["sink_collapse"]["high_pi_low_qa"].update_array(rel_dev[hi_pi_low_qa])
        if hi_pi_hi_qa.any():
            acc["sink_collapse"]["high_pi_high_qa"].update_array(rel_dev[hi_pi_hi_qa])

        # Matched-budget random null: exact expected recall = n_s / N.
        acc["matched_budget"]["random_null"]["qa_recall"].update_array(keep_ratio)

        # Evaluate both regimes: matched_budget and native_mean_threshold.
        proxies = [
            ("vnorm", vnorm, _matched_topk_mask(vnorm, n_s), _native_mean_mask(vnorm)),
            ("prior", pi, _matched_topk_mask(pi, n_s), _native_mean_mask(pi)),
            ("self_info", psi, mask_self, mask_self),
        ]
        for pname, _, m_matched, m_native in proxies:
            for regime, mask in (("matched_budget", m_matched), ("native_mean_threshold", m_native)):
                mf = mask.float()
                cnt = mf.sum(dim=-1).clamp(min=1.0)
                kr = cnt / float(n_tok)
                qa_rec = (a_tilde * mf).sum(dim=-1)
                enrich = qa_rec / kr.clamp(min=1e-12)

                leak_tok = (mask & sink_primary).float().sum(dim=-1) / cnt
                pi_sel = (pi * mf).sum(dim=-1).clamp(min=1e-12)
                leak_mass = (pi * (mask & sink_primary).float()).sum(dim=-1) / pi_sel
                leak_rgb = (mask & sink_rgb).float().sum(dim=-1) / cnt

                # Relative output error e_out
                w_sel = a_tilde * mf
                w_sum = w_sel.sum(dim=-1)
                y_hat = torch.einsum("sn,snd->sd", w_sel, v_vals) / w_sum.clamp(min=1e-12).unsqueeze(-1)
                rel_err = torch.where(
                    w_sum > 1e-12,
                    (y_hat - y_full).norm(dim=-1) / y_norm,
                    torch.ones_like(w_sum),
                )

                bucket = acc[regime][pname]
                bucket["keep_ratio"].update_array(kr)
                bucket["qa_recall"].update_array(qa_rec)
                bucket["enrichment"].update_array(enrich)
                bucket["sink_leak_token"].update_array(leak_tok)
                bucket["sink_leak_mass"].update_array(leak_mass)
                bucket["sink_leak_rgb"].update_array(leak_rgb)
                bucket["output_rel_err"].update_array(rel_err)

    def _new_obs1_acc(self) -> dict[str, Any]:
        def _proxy_bucket() -> dict[str, RunningMean]:
            return {
                k: RunningMean()
                for k in (
                    "keep_ratio",
                    "qa_recall",
                    "enrichment",
                    "sink_leak_token",
                    "sink_leak_mass",
                    "sink_leak_rgb",
                    "output_rel_err",
                )
            }

        return dict(
            matched_budget=dict(
                vnorm=_proxy_bucket(),
                prior=_proxy_bucket(),
                self_info=_proxy_bucket(),
                random_null=dict(qa_recall=RunningMean()),
            ),
            native_mean_threshold=dict(
                vnorm=_proxy_bucket(),
                prior=_proxy_bucket(),
                self_info=_proxy_bucket(),
            ),
            sink_collapse=dict(
                high_pi_low_qa=RunningMean(),
                high_pi_high_qa=RunningMean(),
            ),
        )

    @staticmethod
    def _serialize_obs1(acc: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in acc.items():
            if isinstance(v, RunningMean):
                out[k] = v.to_dict()
            elif isinstance(v, dict):
                out[k] = PaperObservationRunner._serialize_obs1(v)
            else:
                out[k] = v
        return out

    @torch.inference_mode()
    def process_video(
        self,
        dataset: RVSDataset,
        sample_id: str,
        *,
        sample_fps: float = 0.5,
        max_frames: int | None = None,
        max_questions: int | None = None,
        decode_threads: int = 4,
        collect_showcases: bool = True,
    ) -> dict[str, Any]:
        """Run complete causal measurement on a single RVS video."""
        self.load()
        t0 = time.monotonic()
        record = dataset.get(sample_id)
        video_path = dataset.video_path(record)

        # Validate question chronology strictly per StreamVQA / Section 2.2.
        questions = list(record.get("conversations", []))
        if max_questions is not None:
            questions = questions[:max_questions]
        cutoffs = [float(q.get("end_time", math.nan)) for q in questions]
        if any(not math.isfinite(t) or t < 0 for t in cutoffs) or any(
            a > b for a, b in zip(cutoffs, cutoffs[1:])
        ):
            raise ValueError(f"Non-chronological or invalid end_time in {sample_id}")

        source, kind, indices, frames, decode_meta = open_frame_source(
            video_path, sample_fps, start_time=0.0, max_frames=max_frames
        )
        num_frames = len(frames)
        frame_timestamps = np.array([f["timestamp"] for f in frames], dtype=np.float64)

        vfeat, processed_shape, tokens_per_frame, spatial, rgb_unif_np = (
            self._extract_video_features_streaming(source, kind, indices, batch_size=16)
        )
        rgb_unif_t = torch.from_numpy(rgb_unif_np).to(self.device)

        # 1) Uncompressed causal encoding pass (no future questions disclosed) + Obs. 2.
        state = self._encode_prefix_and_video(vfeat, num_frames, tokens_per_frame)
        del vfeat
        torch.cuda.empty_cache()

        L, H_kv, N = self.num_layers, self.num_kv_heads, tokens_per_frame
        R = self.recent_frames

        # Precompute per-(l, f, h) nucleus token counts [L, T, H_kv] on CPU for fast skip-packing.
        nucleus_counts_np = state["mask_head"].sum(dim=-1).cpu().numpy().astype(np.int32)  # [L, T, H_kv]

        # Obs. 1 accumulators (both GT-interval primary & Top-8 audit secondary).
        obs1_gt = self._new_obs1_acc()
        obs1_top8 = self._new_obs1_acc()

        # Obs. 3A accumulators by K (both exact post-hoc attention & DiP-KV summary score).
        obs3a: dict[str, dict[str, Any]] = {}
        for k_val in self.topk_list:
            obs3a[str(k_val)] = dict(
                exact_overlap=RunningMean(),
                exact_jaccard=RunningMean(),
                exact_vs_shared=RunningMean(),
                summary_overlap=RunningMean(),
                summary_jaccard=RunningMean(),
                summary_vs_shared=RunningMean(),
                random_overlap=RunningMean(),
                packed_frames_all=RunningMean(),
                packed_frames_min_head=RunningMean(),
                packed_frames_max_head=RunningMean(),
                horizon_exp_min_head=RunningMean(),
                horizon_exp_max_head=RunningMean(),
                n_valid_questions=0,
            )
        summary_spearman = RunningMean()

        # Store per-question historical top-K selections for vectorized Obs. 3B computation.
        # Record per question: t_m, f_alive, start_time, end_time, question text, and top-K indices per react_k.
        q_records: list[dict[str, Any]] = []
        react_topk_exact: dict[int, list[torch.Tensor]] = {k: [] for k in self.react_k_list}  # each [L, H_kv, K]
        react_q_meta: list[dict[str, Any]] = []

        # Showcase candidates collected during this video.
        best_obs12: dict[str, Any] | None = None
        best_obs3_ret: dict[str, Any] | None = None

        native_rope_q = 0
        aligned_rope_q = 0
        max_causal_prefix = 0
        evaluated_q = 0

        for q_idx, (q_item, cutoff) in enumerate(zip(questions, cutoffs)):
            end_index = stream_prefix_length(q_item, cutoff * sample_fps)
            t_m = min(num_frames, int(end_index))
            if t_m < 1:
                continue
            evaluated_q += 1
            max_causal_prefix = max(max_causal_prefix, t_m)

            q_text = str(q_item["question"])
            q_start_t = float(q_item.get("start_time", 0.0))
            q_end_t = float(cutoff)
            suffix_ids, c_slice = question_content_slice(self.processor.tokenizer, q_text)
            suffix_ids = suffix_ids.to(self.device)

            # Ground-truth evidence interval frames inside causal prefix [0..t_m-1]
            gt_fids = [
                f for f in range(t_m) if q_start_t - 1e-6 <= frame_timestamps[f] <= q_end_t + 1e-6
            ]

            audit = self._audit_question_exact(state, suffix_ids, c_slice, t_m, gt_fids)
            if audit["use_native_rope"]:
                native_rope_q += 1
            else:
                aligned_rope_q += 1

            frame_mass = audit["frame_mass"]          # [L, H_kv, t_m]
            sum_scores = audit["summary_scores"]      # [L, H_kv, t_m]
            token_attn_gt = audit["token_attn_gt"]    # list[L] of [n_gt, H_kv, N]
            token_attn_top8 = audit["token_attn_top8"]

            # ---- Obs. 1 Accumulation ----
            # Primary: GT evidence interval frames (if any inside causal prefix)
            if audit["gt_fids"]:
                gt_t = torch.tensor(audit["gt_fids"], device=self.device, dtype=torch.long)
                gt_arch = gt_t.to(state["v_archive"].device)
                n_gt = len(audit["gt_fids"])
                rgb_gt = rgb_unif_t[gt_t].unsqueeze(1).expand(n_gt, H_kv, N).reshape(-1, N)
                for l_idx in range(L):
                    a_l = token_attn_gt[l_idx].reshape(-1, N)  # [n_gt * H_kv, N]
                    v_l = state["v_archive"][l_idx, gt_arch].to(self.device).float().reshape(-1, N, self.head_dim)
                    self._accumulate_obs1_on_frames(
                        obs1_gt,
                        a_l,
                        state["vnorm"][l_idx, gt_t].float().reshape(-1, N),
                        state["pi"][l_idx, gt_t].float().reshape(-1, N),
                        state["psi"][l_idx, gt_t].float().reshape(-1, N),
                        state["v_dev"][l_idx, gt_t].float().reshape(-1, N),
                        state["mask_head"][l_idx, gt_t].reshape(-1, N),
                        v_l,
                        rgb_gt,
                    )

            # Secondary: Top-8 frames ranked by post-hoc M^{(l,h)}_q(f)
            for l_idx in range(L):
                fids_8, attn_8 = token_attn_top8[l_idx]  # [H_kv, k8], [H_kv, k8, N]
                if fids_8.numel() == 0:
                    continue
                k8 = fids_8.shape[1]
                h_idx_grid = torch.arange(H_kv, device=self.device).unsqueeze(1).expand(H_kv, k8)
                a_l = attn_8.reshape(-1, N)
                v_dev_arch = state["v_archive"].device
                v_l = state["v_archive"][
                    l_idx, fids_8.reshape(-1).to(v_dev_arch), h_idx_grid.reshape(-1).to(v_dev_arch)
                ].to(self.device).float()
                self._accumulate_obs1_on_frames(
                    obs1_top8,
                    a_l,
                    state["vnorm"][l_idx, fids_8.reshape(-1), h_idx_grid.reshape(-1)].float(),
                    state["pi"][l_idx, fids_8.reshape(-1), h_idx_grid.reshape(-1)].float(),
                    state["psi"][l_idx, fids_8.reshape(-1), h_idx_grid.reshape(-1)].float(),
                    state["v_dev"][l_idx, fids_8.reshape(-1), h_idx_grid.reshape(-1)].float(),
                    state["mask_head"][l_idx, fids_8.reshape(-1), h_idx_grid.reshape(-1)],
                    v_l,
                    rgb_unif_t[fids_8.reshape(-1)],
                )

            # ---- Showcase Obs. 1+2 joint candidate search (mid-to-late layers 10..22 on GT frames) ----
            if collect_showcases and audit["gt_fids"] and (best_obs12 is None or q_idx % 3 == 0):
                # Inspect up to 12 evenly spaced GT frames for showcase quality.
                gt_list = audit["gt_fids"]
                step_s = max(1, len(gt_list) // 12)
                sub_pos = list(range(0, len(gt_list), step_s))[:12]
                for l_idx in range(10, 23):
                    a_gt_l = token_attn_gt[l_idx]  # [n_gt, H_kv, N]
                    for pos_i in sub_pos:
                        fid = gt_list[pos_i]
                        a_fh = a_gt_l[pos_i]  # [H_kv, N]
                        m_fh = a_fh.sum(dim=-1)
                        if (m_fh < 1e-6).any():
                            continue
                        a_til = a_fh / m_fh.unsqueeze(-1)
                        mh = state["mask_head"][l_idx, fid]        # [4, N]
                        ms = state["mask_shared"][l_idx, fid]      # [N]
                        psi_fh = state["psi"][l_idx, fid].float()
                        pi_fh = state["pi"][l_idx, fid].float()
                        vn_fh = state["vnorm"][l_idx, fid].float()
                        vd_fh = state["v_dev"][l_idx, fid].float()

                        # Obs. 2 criteria: low mean pairwise IoU, wide nucleus spread, high drop loss
                        mh_f = mh.float()
                        inter = mh_f @ mh_f.T
                        cnts = mh_f.sum(dim=-1)
                        uni = (cnts[:, None] + cnts[None, :] - inter).clamp(min=1.0)
                        iou_m = inter / uni
                        tri = torch.triu(torch.ones((H_kv, H_kv), dtype=torch.bool, device=self.device), diagonal=1)
                        mean_iou = float(iou_m[tri].mean().item())
                        ratios = (cnts / float(N)).cpu().numpy()
                        spread = float(ratios.max() - ratios.min())
                        h_sp = int(np.argmin(ratios))
                        drop_loss = float(
                            (psi_fh[h_sp] * (mh[h_sp] & (~ms)).float()).sum().item()
                            / max(1e-12, (psi_fh[h_sp] * mh[h_sp].float()).sum().item())
                        )

                        # Smooth joint showcase score across layers (no brittle hard rejection)
                        # Prefer Ego4D frames slightly (crisp egocentric hand-object scenes per Section 3.4)
                        n_s = cnts.long().clamp(min=1)
                        m_vn = _matched_topk_mask(vn_fh, n_s)
                        m_pi = _matched_topk_mask(pi_fh, n_s)
                        rec_self = (a_til * mh_f).sum(dim=-1)
                        rec_vn = (a_til * m_vn.float()).sum(dim=-1)
                        rec_pi = (a_til * m_pi.float()).sum(dim=-1)
                        med_vd = vd_fh.median(dim=-1, keepdim=True).values
                        sink_m = (vd_fh <= med_vd) & (a_til < 1.0 / float(N))
                        leak_self = (mh & sink_m).float().sum(dim=-1) / n_s.float()
                        leak_pi = (m_pi & sink_m).float().sum(dim=-1) / n_s.float()

                        # Pick best head h_vis for Fig. 2(a) on this (fid, l_idx)
                        gain_rec = (rec_self - rec_vn).cpu().numpy()
                        red_leak = ((leak_pi - leak_self) / leak_pi.clamp(min=1e-6)).cpu().numpy()
                        h_vis = int(np.argmax(gain_rec + 0.7 * red_leak + 0.4 * rec_self.cpu().numpy()))

                        ego_bonus = 0.20 if record["split"] == "ego" else 0.0
                        score_cand = (
                            ego_bonus
                            + 1.8 * float(gain_rec[h_vis])
                            + 1.2 * float(red_leak[h_vis])
                            + 2.0 * spread
                            + 1.2 * drop_loss
                            - 1.8 * mean_iou
                            + 0.6 * float(rec_self[h_vis].item())
                        )
                        if best_obs12 is None or score_cand > best_obs12["score"]:
                            best_obs12 = dict(
                                score=float(score_cand),
                                sample_id=sample_id,
                                split=record["split"],
                                video_id=record["video_id"],
                                question_idx=int(q_idx),
                                question=q_text,
                                start_time=q_start_t,
                                end_time=q_end_t,
                                frame_idx=int(fid),
                                timestamp=float(frame_timestamps[fid]),
                                layer=int(l_idx),
                                head_for_obs1=int(h_vis),
                                mean_iou=mean_iou,
                                iou_matrix_4x4=iou_m.cpu().numpy().astype(np.float32),
                                keep_ratios=ratios.astype(np.float32),
                                spread=spread,
                                drop_loss=drop_loss,
                                obs1_rec_self=float(rec_self[h_vis].item()),
                                obs1_rec_vnorm=float(rec_vn[h_vis].item()),
                                obs1_rec_prior=float(rec_pi[h_vis].item()),
                                obs1_leak_self=float(leak_self[h_vis].item()),
                                obs1_leak_prior=float(leak_pi[h_vis].item()),
                                source_index=int(frames[fid]["source_index"]),
                                spatial_boxes=np.array([c["box"] for c in spatial["cells"]], dtype=np.float32),
                                qa_attn=a_til.cpu().numpy().astype(np.float32),
                                vnorm=vn_fh.cpu().numpy().astype(np.float32),
                                pi=pi_fh.cpu().numpy().astype(np.float32),
                                psi=psi_fh.cpu().numpy().astype(np.float32),
                                psi_shared=state["psi_shared"][l_idx, fid].float().cpu().numpy().astype(np.float32),
                                mask_head=mh.cpu().numpy().astype(bool),
                                mask_shared=ms.cpu().numpy().astype(bool),
                            )

            # ---- Obs. 3A Historical Frame Selection & Horizon Expansion ----
            f_alive = t_m - R
            if f_alive >= 3:
                hist_exact = frame_mass[:, :, :f_alive]    # [L, H_kv, f_alive]
                hist_summ = sum_scores[:, :, :f_alive]     # [L, H_kv, f_alive]

                # Spearman rank correlation between DiP-KV summary score and exact QA frame attention
                sp = _spearman_corr_batch(hist_summ, hist_exact)  # [L, H_kv]
                summary_spearman.update_array(sp)

                # Save top-K selections for Obs. 3B (vectorized later across all questions in this video)
                q_meta_entry = dict(
                    q_idx=int(q_idx),
                    question=q_text,
                    start_time=q_start_t,
                    end_time=q_end_t,
                    t_m=int(t_m),
                    f_alive=int(f_alive),
                )
                react_q_meta.append(q_meta_entry)
                for rk in self.react_k_list:
                    if f_alive >= 2 * rk:
                        tk_idx = torch.topk(hist_exact, k=rk, dim=-1).indices  # [L, H_kv, rk]
                        react_topk_exact[rk].append(tk_idx)
                    else:
                        react_topk_exact[rk].append(None)

                # Compute Obs. 3A metrics for every K where f_alive >= 2*K
                for k_val in self.topk_list:
                    if f_alive < 2 * k_val:
                        continue
                    rec_k = obs3a[str(k_val)]
                    rec_k["n_valid_questions"] += 1
                    rec_k["random_overlap"].update(float(k_val) / float(f_alive))

                    for mode_name, scores_t in (("exact", hist_exact), ("summary", hist_summ)):
                        # Per-head top-K binary indicator [L, H_kv, f_alive]
                        top_h = torch.topk(scores_t, k=k_val, dim=-1).indices  # [L, H_kv, K]
                        bin_h = torch.zeros((L, H_kv, f_alive), dtype=torch.float32, device=self.device)
                        bin_h.scatter_(-1, top_h, 1.0)

                        # Layer-shared top-K
                        shared_sc = scores_t.mean(dim=1)  # [L, f_alive]
                        top_sh = torch.topk(shared_sc, k=k_val, dim=-1).indices  # [L, K]
                        bin_sh = torch.zeros((L, f_alive), dtype=torch.float32, device=self.device)
                        bin_sh.scatter_(-1, top_sh, 1.0)

                        # Pairwise overlap & Jaccard across 6 unordered pairs
                        inter = torch.einsum("lhf,lkf->lhk", bin_h, bin_h)  # [L, 4, 4]
                        tri = torch.triu(torch.ones((H_kv, H_kv), dtype=torch.bool, device=self.device), diagonal=1)
                        inter_pairs = inter[:, tri]  # [L, 6]
                        ov = inter_pairs / float(k_val)
                        jac = inter_pairs / (2.0 * k_val - inter_pairs).clamp(min=1.0)
                        vs_sh = torch.einsum("lhf,lf->lh", bin_h, bin_sh) / float(k_val)

                        rec_k[f"{mode_name}_overlap"].update_array(ov)
                        rec_k[f"{mode_name}_jaccard"].update_array(jac)
                        rec_k[f"{mode_name}_vs_shared"].update_array(vs_sh)

                    # Sparsity-driven horizon expansion under equal surviving-token budget B_hist = (K - R) * N
                    # (Evaluate cleanly across all L layers and H_kv heads!)
                    b_hist = max(1, k_val - R) * N
                    # Sort historical frames by exact post-hoc frame attention on GPU, transfer orders to CPU once
                    order_all = torch.argsort(hist_exact, dim=-1, descending=True, stable=True).cpu().numpy()  # [L, 4, f_alive]
                    nc_hist = nucleus_counts_np[:, :f_alive, :]  # [L, f_alive, 4]
                    packed_counts = np.zeros((L, H_kv), dtype=np.int32)
                    # Vectorized prefix-sum fast path + exact skip-pack fallback
                    for l_i in range(L):
                        for h_i in range(H_kv):
                            ord_lh = order_all[l_i, h_i]
                            cnt_lh = nc_hist[l_i, :, h_i]
                            # Fast exact skip-packing
                            used = 0
                            p_cnt = 0
                            for fid in ord_lh:
                                c = int(cnt_lh[fid])
                                if c <= 0:
                                    continue
                                if used + c <= b_hist:
                                    used += c
                                    p_cnt += 1
                                    if used >= b_hist:
                                        break
                            packed_counts[l_i, h_i] = p_cnt
                    base_hist = float(max(1, k_val - R))
                    rec_k["packed_frames_all"].update_array(packed_counts.astype(np.float64))
                    min_h = packed_counts.min(axis=1).astype(np.float64)
                    max_h = packed_counts.max(axis=1).astype(np.float64)
                    rec_k["packed_frames_min_head"].update_array(min_h)
                    rec_k["packed_frames_max_head"].update_array(max_h)
                    rec_k["horizon_exp_min_head"].update_array(min_h / base_hist)
                    rec_k["horizon_exp_max_head"].update_array(max_h / base_hist)

                    # Collect Fig. 2(c) Top retrieval showcase candidate (at K=16, f_alive in 32..320)
                    if collect_showcases and k_val == 16 and 32 <= f_alive <= 320:
                        for l_i in range(4, 26):
                            p_row = packed_counts[l_i]
                            if p_row.min() < 1:
                                continue
                            ratio_exp = float(p_row.max()) / float(p_row.min())
                            # Pairwise overlap at this layer
                            scores_l = hist_exact[l_i]  # [4, f_alive]
                            top_hl = torch.topk(scores_l, k=k_val, dim=-1).indices
                            bin_hl = torch.zeros((H_kv, f_alive), dtype=torch.float32, device=self.device)
                            bin_hl.scatter_(-1, top_hl, 1.0)
                            inter_l = bin_hl @ bin_hl.T
                            tri_l = torch.triu(torch.ones((H_kv, H_kv), dtype=torch.bool, device=self.device), diagonal=1)
                            ov_l = float((inter_l[tri_l] / float(k_val)).mean().item())
                            # Prefer strong horizon expansion disparity and clean moderate-low overlap (~0.30-0.55)
                            dist_f = abs(f_alive - 120) / 120.0
                            cand_sc = 2.0 * min(ratio_exp, 2.5) - 1.5 * abs(ov_l - 0.40) - 0.3 * dist_f
                            if best_obs3_ret is None or cand_sc > best_obs3_ret["score"]:
                                top_sh_l = torch.topk(scores_l.mean(dim=0), k=k_val).indices.cpu().tolist()
                                packed_lists = [
                                    _greedy_skip_pack_count(order_all[l_i, h_i], nc_hist[l_i, :, h_i], b_hist)
                                    for h_i in range(H_kv)
                                ]
                                best_obs3_ret = dict(
                                    score=float(cand_sc),
                                    sample_id=sample_id,
                                    split=record["split"],
                                    video_id=record["video_id"],
                                    question_idx=int(q_idx),
                                    question=q_text,
                                    start_time=q_start_t,
                                    end_time=q_end_t,
                                    layer=int(l_i),
                                    K=int(k_val),
                                    recent_frames=int(R),
                                    t_m=int(t_m),
                                    f_alive=int(f_alive),
                                    b_hist_tokens=int(b_hist),
                                    inter_head_overlap=ov_l,
                                    expansion_max_over_min=ratio_exp,
                                    shared_topk=sorted(top_sh_l),
                                    head_topk=[sorted(top_hl[h_i].cpu().tolist()) for h_i in range(H_kv)],
                                    head_packed_frames=[sorted(pl) for pl in packed_lists],
                                    head_packed_counts=[len(pl) for pl in packed_lists],
                                    head_mean_keep_ratios=[
                                        float(nc_hist[l_i, :, h_i].mean() / float(N)) for h_i in range(H_kv)
                                    ],
                                    frame_timestamps=frame_timestamps[:t_m].tolist(),
                                )

            q_records.append(dict(q_idx=int(q_idx), end_time=q_end_t, start_time=q_start_t, t_m=int(t_m)))

        # ---- Obs. 3B Sequential Temporal Re-Activation Locality (Vectorized across all M*(M-1)/2 pairs) ----
        obs3b = self._compute_obs3b_video(
            react_q_meta, react_topk_exact, num_frames, sample_id, record, frame_timestamps, collect_showcases
        )

        # Attach original RGB frame ONLY for the winning obs12 showcase candidate (avoids 11 GB RAM hold)
        if best_obs12 is not None:
            best_obs12["rgb"] = read_frame_batch(source, kind, [best_obs12["source_index"]])[0]

        # Extract Obs. 2 summary and free GPU state cleanly before returning
        obs2_video = state["obs2_video"]
        del state
        gc.collect()
        torch.cuda.empty_cache()

        elapsed = time.monotonic() - t0
        return dict(
            sample_id=sample_id,
            split=record["split"],
            video_id=record["video_id"],
            duration=float(record.get("duration", decode_meta["source_duration"])),
            decode_meta=decode_meta,
            n_frames=int(num_frames),
            n_questions_total=len(questions),
            n_questions_evaluated=int(evaluated_q),
            native_rope_questions=int(native_rope_q),
            aligned_rope_questions=int(aligned_rope_q),
            max_causal_prefix_frames=int(max_causal_prefix),
            elapsed_seconds=float(elapsed),
            obs1_gt=self._serialize_obs1(obs1_gt),
            obs1_top8=self._serialize_obs1(obs1_top8),
            obs2=obs2_video,
            obs3a={
                k: {
                    mk: (mv.to_dict() if isinstance(mv, RunningMean) else mv)
                    for mk, mv in rec.items()
                }
                for k, rec in obs3a.items()
            },
            summary_vs_exact_spearman=summary_spearman.to_dict(),
            obs3b=obs3b["metrics"],
            showcases=dict(
                obs12=best_obs12,
                obs3_retrieval=best_obs3_ret,
                obs3_reactivation=obs3b["showcase"],
            ),
        )

    @torch.inference_mode()
    def _compute_obs3b_video(
        self,
        q_meta: list[dict[str, Any]],
        react_topk: dict[int, list[torch.Tensor | None]],
        num_frames: int,
        sample_id: str,
        record: dict[str, Any],
        frame_timestamps: np.ndarray,
        collect_showcases: bool,
    ) -> dict[str, Any]:
        """Vectorized Obs. 3B temporal re-activation analysis across all ordered pairs (m < m')."""
        L, H_kv = self.num_layers, self.num_kv_heads
        metrics_by_k: dict[str, Any] = {}
        best_raster: dict[str, Any] | None = None

        for rk in self.react_k_list:
            # Keep only questions valid for this K (f_alive >= 2*K)
            valid_pos = [i for i, t in enumerate(react_topk[rk]) if t is not None]
            m_cnt = len(valid_pos)
            if m_cnt < 2:
                metrics_by_k[str(rk)] = dict(n_valid_questions=m_cnt, n_pairs=0)
                continue

            # Stack indices: [M, L, H_kv, K] -> binary [L, H_kv, M, F]
            max_f = max(q_meta[i]["f_alive"] for i in valid_pos)
            idx_stack = torch.stack([react_topk[rk][i] for i in valid_pos], dim=0)  # [M, L, H_kv, K]
            idx_lhmk = idx_stack.permute(1, 2, 0, 3).contiguous()  # [L, H_kv, M, K]

            bin_h = torch.zeros((L, H_kv, m_cnt, max_f), dtype=torch.float16, device=self.device)
            bin_h.scatter_(-1, idx_lhmk, 1.0)

            # Pairwise intersections across ALL (m, m') per (L, H_kv): [L, H_kv, M, M]
            # Use float32 accumulation via batched matmul per layer to keep memory tiny.
            p_react_head = torch.empty((m_cnt, m_cnt), dtype=torch.float64)
            p_react_union = torch.empty((m_cnt, m_cnt), dtype=torch.float64)
            union_sizes_l = torch.zeros((L, m_cnt), dtype=torch.float32, device=self.device)

            # Accumulate mean over L and H_kv directly on GPU
            head_sum = torch.zeros((m_cnt, m_cnt), dtype=torch.float64, device=self.device)
            union_sum = torch.zeros((m_cnt, m_cnt), dtype=torch.float64, device=self.device)
            union_mem_sum = torch.zeros((m_cnt, m_cnt), dtype=torch.float64, device=self.device)

            f_alive_arr = np.array([q_meta[i]["f_alive"] for i in valid_pos], dtype=np.float64)
            f_alive_t = torch.from_numpy(f_alive_arr).to(self.device)  # [M]

            for l_i in range(L):
                bh = bin_h[l_i].float()  # [H_kv, M, max_f]
                inter_h = torch.bmm(bh, bh.transpose(1, 2)) / float(rk)  # [H_kv, M, M]
                head_sum += inter_h.mean(dim=0).double()

                bu = (bh.sum(dim=0) > 0.5).float()  # [M, max_f]
                u_sz = bu.sum(dim=-1).clamp(min=1.0)  # [M]
                union_sizes_l[l_i] = u_sz
                inter_u = (bu @ bu.T) / u_sz[:, None]  # |F_m \cap F_m'| / |F_m|
                union_sum += inter_u.double()
                # Exact memoryless baseline for union: |F_m'| / f_alive(m')
                u_mem = (u_sz.double() / f_alive_t.clamp(min=1.0))[None, :].expand(m_cnt, m_cnt)
                union_mem_sum += u_mem

            p_react_head = (head_sum / float(L)).cpu().numpy()        # [M, M]
            p_react_union = (union_sum / float(L)).cpu().numpy()      # [M, M]
            p_mem_union = (union_mem_sum / float(L)).cpu().numpy()    # [M, M]
            p_mem_head = np.broadcast_to((float(rk) / f_alive_arr)[None, :], (m_cnt, m_cnt))

            # Build pairwise metadata masks for m < m'
            orig_q_idx = np.array([q_meta[i]["q_idx"] for i in valid_pos], dtype=np.int64)
            end_t = np.array([q_meta[i]["end_time"] for i in valid_pos], dtype=np.float64)
            start_t = np.array([q_meta[i]["start_time"] for i in valid_pos], dtype=np.float64)

            ii, jj = np.triu_indices(m_cnt, k=1)
            dk_vals = orig_q_idx[jj] - orig_q_idx[ii]
            dt_vals = end_t[jj] - end_t[ii]
            event_gap = start_t[jj] - end_t[ii]  # <= 30s same/overlapping event; > 120s topic shift

            pr_h = p_react_head[ii, jj]
            pm_h = p_mem_head[ii, jj]
            pr_u = p_react_union[ii, jj]
            pm_u = p_mem_union[ii, jj]

            def _agg_mask(mask_arr: np.ndarray) -> dict[str, Any]:
                cnt = int(mask_arr.sum())
                if cnt == 0:
                    return dict(
                        count=0,
                        p_react_sum=0.0,
                        p_mem_sum=0.0,
                        p_react_union_sum=0.0,
                        p_mem_union_sum=0.0,
                    )
                return dict(
                    count=cnt,
                    p_react_sum=float(pr_h[mask_arr].sum()),
                    p_mem_sum=float(pm_h[mask_arr].sum()),
                    p_react_union_sum=float(pr_u[mask_arr].sum()),
                    p_mem_union_sum=float(pm_u[mask_arr].sum()),
                )

            by_dk = {}
            for dk in DK_BUCKETS:
                m_dk = (dk_vals >= dk) if dk == 7 else (dk_vals == dk)
                by_dk[str(dk)] = _agg_mask(m_dk)

            # Fine-grained dk = 1..12 for high-resolution exponential decay fit!
            by_dk_fine = {}
            for dk in range(1, 13):
                by_dk_fine[str(dk)] = _agg_mask(dk_vals == dk)

            by_dt = {}
            for bname, lo, hi in DT_BIN_EDGES:
                if lo == 0.0:
                    m_dt = (dt_vals >= lo) & (dt_vals <= hi)
                else:
                    m_dt = (dt_vals > lo) & (dt_vals <= hi)
                by_dt[bname] = _agg_mask(m_dt)

            local_60s = _agg_mask(dt_vals <= 60.0)
            same_event = _agg_mask(event_gap <= 30.0)
            topic_shift = _agg_mask(event_gap > 120.0)

            metrics_by_k[str(rk)] = dict(
                n_valid_questions=m_cnt,
                n_pairs=int(len(ii)),
                by_dk=by_dk,
                by_dk_fine=by_dk_fine,
                by_dt=by_dt,
                local_le_60s=local_60s,
                same_event=same_event,
                topic_shift=topic_shift,
            )

            # ---- Fig. 2(c) Bottom-Left Showcase: 4 chronological questions (q1,q2,q3 local vs q4 topic shift) ----
            if collect_showcases and rk == 16 and m_cnt >= 4:
                # Find quadruples (a < b < c < d) where end_t[c]-end_t[a] <= 60s and end_t[d]-end_t[c] > 120s
                # and high local overlap among (a,b,c) vs low overlap with d.
                # Search up to 30 anchor windows cleanly.
                anchors = list(range(0, m_cnt - 3, max(1, (m_cnt - 3) // 25)))
                for a in anchors:
                    b, c = a + 1, a + 2
                    if end_t[c] - end_t[a] > 60.0:
                        continue
                    # Find first d > c with dt > 150s and event_gap > 120s
                    d_cands = np.where((end_t[c + 1 :] - end_t[c] > 150.0) & (start_t[c + 1 :] - end_t[c] > 120.0))[0]
                    if len(d_cands) == 0:
                        continue
                    d_idx = c + 1 + int(d_cands[0])
                    local_ov = float((p_react_head[a, b] + p_react_head[b, c] + p_react_head[a, c]) / 3.0)
                    shift_ov = float((p_react_head[a, d_idx] + p_react_head[b, d_idx] + p_react_head[c, d_idx]) / 3.0)
                    contrast = local_ov - shift_ov
                    if local_ov < 0.40 or contrast < 0.25:
                        continue
                    if best_raster is None or contrast > best_raster["score"]:
                        # Pick a mid-to-late layer (10..22) and head with sharpest contrast for clean raster
                        q4 = [a, b, c, d_idx]
                        best_lh_sc = -1.0
                        best_l, best_h = 16, 0
                        for l_i in range(10, 23):
                            bh_4 = bin_h[l_i, :, q4, :].float()  # [H_kv, 4, max_f]
                            inter_4 = torch.bmm(bh_4, bh_4.transpose(1, 2)) / float(rk)  # [H_kv, 4, 4]
                            for h_i in range(H_kv):
                                lo_h = float((inter_4[h_i, 0, 1] + inter_4[h_i, 1, 2] + inter_4[h_i, 0, 2]).item() / 3.0)
                                sh_h = float((inter_4[h_i, 0, 3] + inter_4[h_i, 1, 3] + inter_4[h_i, 2, 3]).item() / 3.0)
                                if lo_h - sh_h > best_lh_sc:
                                    best_lh_sc = lo_h - sh_h
                                    best_l, best_h = l_i, h_i
                        t_show = int(q_meta[valid_pos[d_idx]]["f_alive"])
                        mat_4 = bin_h[best_l, best_h, q4, :t_show].cpu().numpy().astype(np.uint8)
                        best_raster = dict(
                            score=float(contrast),
                            sample_id=sample_id,
                            split=record["split"],
                            video_id=record["video_id"],
                            layer=int(best_l),
                            head=int(best_h),
                            K=int(rk),
                            local_mean_overlap=local_ov,
                            shift_mean_overlap=shift_ov,
                            layer_head_contrast=float(best_lh_sc),
                            f_alive_max=int(t_show),
                            questions=[
                                dict(
                                    q_idx=int(q_meta[valid_pos[idx]]["q_idx"]),
                                    question=q_meta[valid_pos[idx]]["question"],
                                    start_time=float(q_meta[valid_pos[idx]]["start_time"]),
                                    end_time=float(q_meta[valid_pos[idx]]["end_time"]),
                                    f_alive=int(q_meta[valid_pos[idx]]["f_alive"]),
                                )
                                for idx in q4
                            ],
                            activation_matrix=mat_4.tolist(),
                            frame_timestamps=frame_timestamps[:t_show].tolist(),
                        )

            del bin_h

        return dict(metrics=metrics_by_k, showcase=best_raster)


def _save_showcase_candidate(out_dir: Path, sample_tag: str, showcases: dict[str, Any]) -> dict[str, Any]:
    """Persist per-video showcase candidates cleanly inside `outputs/showcase_candidates/`."""
    sc_dir = out_dir / "showcase_candidates" / "per_video"
    sc_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Any] = {}

    c12 = showcases.get("obs12")
    if c12 is not None:
        npz_path = sc_dir / f"{sample_tag}_obs12.npz"
        meta = {k: v for k, v in c12.items() if not isinstance(v, np.ndarray)}
        arrays = {k: v for k, v in c12.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(npz_path, **arrays, meta_json=np.array(json.dumps(meta)))
        saved["obs12"] = dict(path=str(npz_path.relative_to(out_dir)), score=c12["score"], meta=meta)

    c3r = showcases.get("obs3_retrieval")
    if c3r is not None:
        j_path = sc_dir / f"{sample_tag}_obs3_retrieval.json"
        j_path.write_text(json.dumps(c3r, indent=2), encoding="utf-8")
        saved["obs3_retrieval"] = dict(path=str(j_path.relative_to(out_dir)), score=c3r["score"])

    c3t = showcases.get("obs3_reactivation")
    if c3t is not None:
        j_path = sc_dir / f"{sample_tag}_obs3_reactivation.json"
        j_path.write_text(json.dumps(c3t, indent=2), encoding="utf-8")
        saved["obs3_reactivation"] = dict(path=str(j_path.relative_to(out_dir)), score=c3t["score"])

    return saved


def _select_sample_ids(dataset: RVSDataset, splits: list[str], max_videos: int | None) -> list[str]:
    ids = [sid for sid, r in dataset.records.items() if r["split"] in splits]
    if max_videos is not None:
        ids = ids[:max_videos]
    return ids


def _run_worker(args: argparse.Namespace, sample_ids: list[str], gpu_id: str | None) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    pv_dir = out_dir / "per_video"
    pv_dir.mkdir(parents=True, exist_ok=True)

    dataset = RVSDataset(args.data_root)
    runner = PaperObservationRunner(
        model_path=args.model_path,
        device=device,
        dtype_name=args.dtype,
        n_local_frames=args.n_local_frames,
        chunk_frames=args.chunk_frames,
        recent_frames=args.recent_frames,
        topk_list=tuple(args.topk),
        react_k_list=tuple(args.react_k),
        kv_archive_device=args.kv_archive_device,
        local_files_only=not args.allow_download,
    )
    runner.load()

    tag = f"[GPU {gpu_id}]" if gpu_id is not None else "[Worker]"
    for idx, sid in enumerate(sample_ids, 1):
        safe_name = sid.replace(":", "_")
        out_json = pv_dir / f"{safe_name}.json"
        if args.resume and out_json.is_file():
            print(f"{tag} [{idx}/{len(sample_ids)}] Skipping completed {sid}", flush=True)
            continue
        print(f"{tag} [{idx}/{len(sample_ids)}] Processing {sid} ...", flush=True)
        res = runner.process_video(
            dataset,
            sid,
            sample_fps=args.sample_fps,
            max_frames=args.max_frames,
            max_questions=args.max_questions,
            decode_threads=args.decode_threads,
            collect_showcases=not args.no_showcases,
        )
        saved_sc = _save_showcase_candidate(out_dir, safe_name, res.pop("showcases"))
        res["showcase_refs"] = saved_sc
        tmp_path = out_json.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        tmp_path.replace(out_json)
        print(
            f"{tag} [{idx}/{len(sample_ids)}] Done {sid}: "
            f"{res['n_frames']} frames, {res['n_questions_evaluated']} Qs, {res['elapsed_seconds']:.1f}s",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--splits", nargs="+", default=["ego", "movie"], choices=["ego", "movie"])
    p.add_argument("--sample-fps", type=float, default=0.5)
    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--max-questions", type=int, default=None)
    p.add_argument("--sample-ids", nargs="+", default=None, help="Optional explicit list of sample IDs (e.g. ego:0)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--topk", nargs="+", type=int, default=[8, 16, 32, 64])
    p.add_argument("--react-k", nargs="+", type=int, default=[8, 16, 32])
    p.add_argument("--recent-frames", type=int, default=2)
    p.add_argument("--n-local-frames", type=int, default=80)
    p.add_argument("--chunk-frames", type=int, default=8)
    p.add_argument("--decode-threads", type=int, default=4)
    p.add_argument("--kv-archive-device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--gpus", type=str, default="3", help="Comma-separated GPU IDs (e.g. '2,3')")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-showcases", action="store_true")
    p.add_argument("--allow-download", action="store_true")
    # Internal worker mode flag
    p.add_argument("--worker-gpu", type=str, default=None, help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = RVSDataset(args.data_root)
    if args.sample_ids:
        sample_ids = list(args.sample_ids)
    else:
        sample_ids = _select_sample_ids(dataset, args.splits, args.max_videos)

    if args.worker_gpu is not None:
        _run_worker(args, sample_ids, args.worker_gpu)
        return

    # Write run config metadata
    versions = {}
    for pkg in ("torch", "transformers", "numpy", "matplotlib", "PIL"):
        try:
            versions[pkg] = importlib.metadata.version(pkg if pkg != "PIL" else "pillow")
        except Exception:
            versions[pkg] = "unknown"
    config_doc = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=_git_commit(),
        model_path=args.model_path,
        data_root=str(args.data_root),
        splits=args.splits,
        sample_fps=args.sample_fps,
        dtype=args.dtype,
        seed=args.seed,
        topk=args.topk,
        react_k=args.react_k,
        recent_frames=args.recent_frames,
        n_local_frames=args.n_local_frames,
        chunk_frames=args.chunk_frames,
        gpus=args.gpus,
        n_selected_videos=len(sample_ids),
        sample_ids=sample_ids,
        versions=versions,
    )
    (out_dir / "config.json").write_text(json.dumps(config_doc, indent=2), encoding="utf-8")

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpu_list) <= 1:
        _run_worker(args, sample_ids, gpu_list[0] if gpu_list else None)
        return

    # Interleave videos across GPUs (balances long Ego4D videos and shorter MovieNet videos evenly).
    shards = [sample_ids[i :: len(gpu_list)] for i in range(len(gpu_list))]
    procs = []
    for gpu_id, shard in zip(gpu_list, shards):
        if not shard:
            continue
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--data-root", str(args.data_root),
            "--model-path", args.model_path,
            "--splits", *args.splits,
            "--sample-fps", str(args.sample_fps),
            "--dtype", args.dtype,
            "--seed", str(args.seed),
            "--topk", *map(str, args.topk),
            "--react-k", *map(str, args.react_k),
            "--recent-frames", str(args.recent_frames),
            "--n-local-frames", str(args.n_local_frames),
            "--chunk-frames", str(args.chunk_frames),
            "--decode-threads", str(args.decode_threads),
            "--kv-archive-device", args.kv_archive_device,
            "--output-dir", str(out_dir),
            "--worker-gpu", gpu_id,
            "--sample-ids", *shard,
        ]
        if args.max_frames is not None:
            cmd += ["--max-frames", str(args.max_frames)]
        if args.max_questions is not None:
            cmd += ["--max-questions", str(args.max_questions)]
        if args.resume:
            cmd.append("--resume")
        if args.no_showcases:
            cmd.append("--no-showcases")
        if args.allow_download:
            cmd.append("--allow-download")
        worker_env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_id)
        print(f"Launching GPU {gpu_id} worker with {len(shard)} videos: {shard[:4]}...", flush=True)
        procs.append((gpu_id, subprocess.Popen(cmd, env=worker_env)))

    failed = []
    for gpu_id, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((gpu_id, rc))
    if failed:
        raise RuntimeError(f"Worker(s) failed: {failed}")
    print("All GPU workers completed successfully.", flush=True)


if __name__ == "__main__":
    main()
