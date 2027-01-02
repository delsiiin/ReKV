#!/usr/bin/env python3
"""Exhaustive GPU-vectorized search over ALL (question, frame, layer, head) slots on RVS-Ego.

Unlike the lightweight inline showcase sampling in `collect_observations.py` (which sampled
q_idx % 3 and 12 frames over layers 10..22), this script exhaustively evaluates:
  - Fig. 2(b): ALL (layer l in 0..27, frame f in 0..T-1) = 28 * T slots per video
  - Fig. 2(a) & Joint Fig. 2(a)+(b): ALL (question q in 0..M-1, GT frame f, layer l in 0..27,
    head h in 0..3) slots per video — ZERO subsampling of questions, frames, layers, or heads!

All operations are fully vectorized on GPU. Outputs are stored strictly under
`experiments/observations/outputs/exhaustive_ego_search/`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from observation.data import RVSDataset
from video_qa.sampling import stream_prefix_length

from experiments.observations.collect_observations import (
    DEFAULT_DATA_ROOT,
    DEFAULT_MODEL_PATH,
    PaperObservationRunner,
    _matched_topk_mask,
    open_frame_source,
    question_content_slice,
    read_frame_batch,
)
from experiments.observations.aggregate_and_plot import (
    aggregate_videos,
    plot_fig2a,
    plot_fig2b,
)

DEFAULT_OUT_DIR = THIS_DIR / "outputs" / "exhaustive_ego_search"


@torch.inference_mode()
def exhaustive_scan_video(
    runner: PaperObservationRunner,
    dataset: RVSDataset,
    sample_id: str,
    *,
    sample_fps: float = 0.5,
    top_k_save: int = 3,
) -> dict[str, Any]:
    """Exhaustively scan EVERY (frame, layer, head, question) slot of one RVS video."""
    runner.load()
    t0 = time.monotonic()
    record = dataset.get(sample_id)
    video_path = dataset.video_path(record)
    questions = list(record.get("conversations", []))

    source, kind, indices, frames, decode_meta = open_frame_source(
        video_path, sample_fps, start_time=0.0, max_frames=None
    )
    num_frames = len(frames)
    frame_timestamps = np.array([f["timestamp"] for f in frames], dtype=np.float64)

    vfeat, processed_shape, tokens_per_frame, spatial, rgb_unif_np = (
        runner._extract_video_features_streaming(source, kind, indices, batch_size=16)
    )
    state = runner._encode_prefix_and_video(vfeat, num_frames, tokens_per_frame)
    del vfeat
    torch.cuda.empty_cache()

    L, H_kv, N = runner.num_layers, runner.num_kv_heads, tokens_per_frame
    device = runner.device
    spatial_boxes = np.array([c["box"] for c in spatial["cells"]], dtype=np.float32)

    # =========================================================================
    # PART 1: EXHAUSTIVE Fig. 2(b) scan over ALL [L=28, T] (layer, frame) pairs!
    # =========================================================================
    mh_all = state["mask_head"]       # [L, T, 4, N] bool
    ms_all = state["mask_shared"]     # [L, T, N] bool
    psi_all = state["psi"]            # [L, T, 4, N] fp16

    mean_iou_lt = torch.empty((L, num_frames), dtype=torch.float32, device=device)
    spread_lt = torch.empty((L, num_frames), dtype=torch.float32, device=device)
    drop_loss_lt = torch.empty((L, num_frames), dtype=torch.float32, device=device)
    pad_rate_lt = torch.empty((L, num_frames), dtype=torch.float32, device=device)
    min_keep_lt = torch.empty((L, num_frames), dtype=torch.float32, device=device)
    max_keep_lt = torch.empty((L, num_frames), dtype=torch.float32, device=device)
    ratios_lt = torch.empty((L, num_frames, H_kv), dtype=torch.float32, device=device)
    tri_4 = torch.triu(torch.ones((H_kv, H_kv), dtype=torch.bool, device=device), diagonal=1)

    for l_idx in range(L):
        mh_f = mh_all[l_idx].float()         # [T, 4, N]
        ms_b = ms_all[l_idx]                 # [T, N]
        psi_f = psi_all[l_idx].float()       # [T, 4, N]

        inter = torch.einsum("thn,tkn->thk", mh_f, mh_f)  # [T, 4, 4]
        cnts = mh_f.sum(dim=-1)                            # [T, 4]
        uni = (cnts.unsqueeze(2) + cnts.unsqueeze(1) - inter).clamp(min=1.0)
        iou = inter / uni
        mean_iou_lt[l_idx] = iou[:, tri_4].mean(dim=-1)

        r = cnts / float(N)
        ratios_lt[l_idx] = r
        min_keep_lt[l_idx] = r.amin(dim=-1)
        max_keep_lt[l_idx] = r.amax(dim=-1)
        spread_lt[l_idx] = max_keep_lt[l_idx] - min_keep_lt[l_idx]

        h_sp = torch.argmin(cnts, dim=-1)  # [T]
        t_ar = torch.arange(num_frames, device=device)
        mh_sp = mh_all[l_idx, t_ar, h_sp]  # [T, N]
        psi_sp = psi_f[t_ar, h_sp]         # [T, N]
        dropped = mh_sp & (~ms_b)
        drop_num = (psi_sp * dropped.float()).sum(dim=-1)
        drop_den = (psi_sp * mh_sp.float()).sum(dim=-1).clamp(min=1e-12)
        drop_loss_lt[l_idx] = drop_num / drop_den

        padded = ms_b.unsqueeze(1) & (~mh_all[l_idx])
        ms_cnt = ms_b.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        pad_rate_lt[l_idx] = (padded.float().sum(dim=-1) / ms_cnt).mean(dim=-1)

    # Fig. 2(b) score: strongly rewards wide per-head sparsity spread, low pairwise IoU, high shared drop loss
    # (penalizes degenerate frames where any head keeps < 8% or > 70% tokens)
    valid_2b = (min_keep_lt >= 0.08) & (max_keep_lt <= 0.70)
    score_2b_lt = (
        3.5 * spread_lt
        + 1.6 * drop_loss_lt
        + 0.6 * pad_rate_lt
        - 2.2 * mean_iou_lt
    )
    score_2b_lt = torch.where(valid_2b, score_2b_lt, torch.full_like(score_2b_lt, -1e9))

    # Extract top-K distinct frames for Fig. 2(b) (deduplicated by >= 15s apart so candidates are diverse)
    flat_order_2b = torch.argsort(score_2b_lt.reshape(-1), descending=True).cpu().tolist()
    top_2b_entries: list[dict[str, Any]] = []
    for flat_idx in flat_order_2b:
        l_i, f_i = divmod(flat_idx, num_frames)
        sc_val = float(score_2b_lt[l_i, f_i].item())
        if sc_val < -1e8:
            break
        ts_f = float(frame_timestamps[f_i])
        if any(abs(ts_f - e["timestamp"]) < 15.0 and l_i == e["layer"] for e in top_2b_entries):
            continue
        mh_lf = mh_all[l_i, f_i].float()
        inter_lf = mh_lf @ mh_lf.T
        cnt_lf = mh_lf.sum(dim=-1)
        iou_lf = (inter_lf / (cnt_lf[:, None] + cnt_lf[None, :] - inter_lf).clamp(min=1.0)).cpu().numpy()
        top_2b_entries.append(
            dict(
                category="best_fig2b",
                score=sc_val,
                sample_id=sample_id,
                split=record["split"],
                video_id=record["video_id"],
                frame_idx=int(f_i),
                source_index=int(frames[f_i]["source_index"]),
                timestamp=ts_f,
                layer=int(l_i),
                mean_iou=float(mean_iou_lt[l_i, f_i].item()),
                iou_matrix_4x4=iou_lf.astype(np.float32),
                keep_ratios=ratios_lt[l_i, f_i].cpu().numpy().astype(np.float32),
                keep_ratios_list=[float(x) for x in ratios_lt[l_i, f_i].cpu().tolist()],
                spread=float(spread_lt[l_i, f_i].item()),
                drop_loss=float(drop_loss_lt[l_i, f_i].item()),
                pad_rate=float(pad_rate_lt[l_i, f_i].item()),
                psi=state["psi"][l_i, f_i].float().cpu().numpy().astype(np.float32),
                psi_shared=state["psi_shared"][l_i, f_i].float().cpu().numpy().astype(np.float32),
                mask_head=state["mask_head"][l_i, f_i].cpu().numpy().astype(bool),
                mask_shared=state["mask_shared"][l_i, f_i].cpu().numpy().astype(bool),
                spatial_boxes=spatial_boxes,
            )
        )
        if len(top_2b_entries) >= top_k_save:
            break

    # =========================================================================
    # PART 2: EXHAUSTIVE Fig. 2(a) & Joint Fig. 2(a)+(b) scan over ALL
    #         (question q, GT frame f, layer l=0..27, head h=0..3) slots!
    # =========================================================================
    top_2a_list: list[dict[str, Any]] = []
    top_joint_list: list[dict[str, Any]] = []
    total_slots_2a = 0

    def _insert_topk(
        buf: list[dict[str, Any]],
        cand: dict[str, Any],
        k_lim: int,
        *,
        min_time_gap: float = 15.0,
    ) -> None:
        # Replace existing entry if same frame window & higher score, else append & trim
        for idx, ex in enumerate(buf):
            if abs(ex["timestamp"] - cand["timestamp"]) < min_time_gap and ex["layer"] == cand["layer"]:
                if cand["score"] > ex["score"]:
                    buf[idx] = cand
                    buf.sort(key=lambda x: -x["score"])
                return
        buf.append(cand)
        buf.sort(key=lambda x: -x["score"])
        if len(buf) > k_lim:
            del buf[k_lim:]

    for q_idx, q_item in enumerate(questions):
        cutoff = float(q_item["end_time"])
        t_m = min(num_frames, int(stream_prefix_length(q_item, cutoff * sample_fps)))
        if t_m < 1:
            continue
        q_text = str(q_item["question"])
        q_start_t = float(q_item.get("start_time", 0.0))
        gt_fids = [f for f in range(t_m) if q_start_t - 1e-6 <= frame_timestamps[f] <= cutoff + 1e-6]
        if not gt_fids:
            continue

        suffix_ids, c_slice = question_content_slice(runner.processor.tokenizer, q_text)
        suffix_ids = suffix_ids.to(device)
        audit = runner._audit_question_exact(state, suffix_ids, c_slice, t_m, gt_fids)

        gt_t = torch.tensor(audit["gt_fids"], device=device, dtype=torch.long)  # [n_gt]
        n_gt = len(audit["gt_fids"])
        # Stack exact QA token attention across ALL 28 layers: [L, n_gt, 4, N]
        a_all = torch.stack(audit["token_attn_gt"], dim=0)  # [L, n_gt, 4, N]
        m_all = a_all.sum(dim=-1, keepdim=True)             # [L, n_gt, 4, 1]
        valid_a = (m_all.squeeze(-1) > 1e-6)                # [L, n_gt, 4]
        a_til = a_all / m_all.clamp(min=1e-12)              # [L, n_gt, 4, N]

        # Gather Stage-1 tensors for all [L, n_gt, 4, N]
        mh_q = state["mask_head"][:, gt_t]                  # [L, n_gt, 4, N]
        psi_q = state["psi"][:, gt_t].float()
        pi_q = state["pi"][:, gt_t].float()
        vn_q = state["vnorm"][:, gt_t].float()
        vd_q = state["v_dev"][:, gt_t].float()

        n_s = mh_q.sum(dim=-1).clamp(min=1)                 # [L, n_gt, 4]
        keep_r = n_s.float() / float(N)
        m_vn = _matched_topk_mask(vn_q, n_s)
        m_pi = _matched_topk_mask(pi_q, n_s)

        rec_self = (a_til * mh_q.float()).sum(dim=-1)       # [L, n_gt, 4]
        rec_vn = (a_til * m_vn.float()).sum(dim=-1)
        rec_pi = (a_til * m_pi.float()).sum(dim=-1)

        med_vd = vd_q.median(dim=-1, keepdim=True).values
        sink_m = (vd_q <= med_vd) & (a_til < 1.0 / float(N))
        leak_self = (mh_q & sink_m).float().sum(dim=-1) / n_s.float()
        leak_pi = (m_pi & sink_m).float().sum(dim=-1) / n_s.float()
        leak_vn = (m_vn & sink_m).float().sum(dim=-1) / n_s.float()

        gain_rec = rec_self - rec_vn
        abs_leak_drop = leak_pi - leak_self
        rel_leak_drop = abs_leak_drop / leak_pi.clamp(min=1e-6)

        total_slots_2a += int(valid_a.sum().item())

        # ---- Exhaustive Fig. 2(a) Score across ALL [L, n_gt, 4] ----
        # Rewards: high Self-Info recall, huge margin over V-Norm, large absolute & relative sink-leak reduction vs Prior,
        # clean pruning rate (keep_r in [0.15, 0.45]), and Self-Info >= Prior - 0.03 on recall!
        good_2a = valid_a & (keep_r >= 0.15) & (keep_r <= 0.45) & (rec_self >= 0.70) & (abs_leak_drop >= 0.15)
        score_2a = (
            1.8 * gain_rec
            + 2.4 * abs_leak_drop
            + 1.4 * rel_leak_drop
            + 0.8 * rec_self
            + 0.6 * (0.45 - keep_r)
            - 1.5 * torch.clamp(rec_pi - rec_self, min=0.0)
        )
        score_2a = torch.where(good_2a, score_2a, torch.full_like(score_2a, -1e9))

        # Check top candidate from this question for Fig. 2(a)
        max_2a_val = float(score_2a.amax().item())
        min_keep_2a = top_2a_list[-1]["score"] if len(top_2a_list) >= top_k_save else -1e8
        if max_2a_val > min_keep_2a:
            flat_best = int(torch.argmax(score_2a).item())
            l_i = flat_best // (n_gt * H_kv)
            rem = flat_best % (n_gt * H_kv)
            pos_i = rem // H_kv
            h_i = rem % H_kv
            fid = int(audit["gt_fids"][pos_i])
            mh_lf = state["mask_head"][l_i, fid].float()
            inter_lf = mh_lf @ mh_lf.T
            cnt_lf = mh_lf.sum(dim=-1)
            iou_lf = (inter_lf / (cnt_lf[:, None] + cnt_lf[None, :] - inter_lf).clamp(min=1.0)).cpu().numpy()
            cand_2a = dict(
                category="best_fig2a",
                score=max_2a_val,
                sample_id=sample_id,
                split=record["split"],
                video_id=record["video_id"],
                question_idx=int(q_idx),
                question=q_text,
                start_time=q_start_t,
                end_time=cutoff,
                frame_idx=fid,
                source_index=int(frames[fid]["source_index"]),
                timestamp=float(frame_timestamps[fid]),
                layer=int(l_i),
                head_for_obs1=int(h_i),
                mean_iou=float(mean_iou_lt[l_i, fid].item()),
                iou_matrix_4x4=iou_lf.astype(np.float32),
                keep_ratios=ratios_lt[l_i, fid].cpu().numpy().astype(np.float32),
                keep_ratios_list=[float(x) for x in ratios_lt[l_i, fid].cpu().tolist()],
                spread=float(spread_lt[l_i, fid].item()),
                drop_loss=float(drop_loss_lt[l_i, fid].item()),
                obs1_rec_self=float(rec_self[l_i, pos_i, h_i].item()),
                obs1_rec_vnorm=float(rec_vn[l_i, pos_i, h_i].item()),
                obs1_rec_prior=float(rec_pi[l_i, pos_i, h_i].item()),
                obs1_leak_self=float(leak_self[l_i, pos_i, h_i].item()),
                obs1_leak_prior=float(leak_pi[l_i, pos_i, h_i].item()),
                obs1_leak_vnorm=float(leak_vn[l_i, pos_i, h_i].item()),
                qa_attn=a_til[l_i, pos_i].cpu().numpy().astype(np.float32),
                vnorm=vn_q[l_i, pos_i].cpu().numpy().astype(np.float32),
                pi=pi_q[l_i, pos_i].cpu().numpy().astype(np.float32),
                psi=psi_q[l_i, pos_i].cpu().numpy().astype(np.float32),
                psi_shared=state["psi_shared"][l_i, fid].float().cpu().numpy().astype(np.float32),
                mask_head=state["mask_head"][l_i, fid].cpu().numpy().astype(bool),
                mask_shared=state["mask_shared"][l_i, fid].cpu().numpy().astype(bool),
                spatial_boxes=spatial_boxes,
            )
            _insert_topk(top_2a_list, cand_2a, top_k_save)

        # ---- Exhaustive JOINT Fig. 2(a) + Fig. 2(b) Score across ALL [L, n_gt, 4] ----
        # Same frame f_t & same layer l* simultaneously excels at BOTH Fig. 2(a) AND Fig. 2(b)!
        sc_2b_q = score_2b_lt[:, gt_t].unsqueeze(-1).expand(L, n_gt, H_kv)
        sp_q = spread_lt[:, gt_t].unsqueeze(-1).expand(L, n_gt, H_kv)
        dl_q = drop_loss_lt[:, gt_t].unsqueeze(-1).expand(L, n_gt, H_kv)
        iou_q = mean_iou_lt[:, gt_t].unsqueeze(-1).expand(L, n_gt, H_kv)
        good_joint = good_2a & (sp_q >= 0.12) & (dl_q >= 0.25) & (iou_q <= 0.42)
        score_joint = score_2a + 1.15 * sc_2b_q
        score_joint = torch.where(good_joint, score_joint, torch.full_like(score_joint, -1e9))

        max_j_val = float(score_joint.amax().item())
        min_keep_j = top_joint_list[-1]["score"] if len(top_joint_list) >= top_k_save else -1e8
        if max_j_val > min_keep_j:
            flat_best = int(torch.argmax(score_joint).item())
            l_i = flat_best // (n_gt * H_kv)
            rem = flat_best % (n_gt * H_kv)
            pos_i = rem // H_kv
            h_i = rem % H_kv
            fid = int(audit["gt_fids"][pos_i])
            mh_lf = state["mask_head"][l_i, fid].float()
            inter_lf = mh_lf @ mh_lf.T
            cnt_lf = mh_lf.sum(dim=-1)
            iou_lf = (inter_lf / (cnt_lf[:, None] + cnt_lf[None, :] - inter_lf).clamp(min=1.0)).cpu().numpy()
            cand_j = dict(
                category="best_joint",
                score=max_j_val,
                score_2a=float(score_2a[l_i, pos_i, h_i].item()),
                score_2b=float(score_2b_lt[l_i, fid].item()),
                sample_id=sample_id,
                split=record["split"],
                video_id=record["video_id"],
                question_idx=int(q_idx),
                question=q_text,
                start_time=q_start_t,
                end_time=cutoff,
                frame_idx=fid,
                source_index=int(frames[fid]["source_index"]),
                timestamp=float(frame_timestamps[fid]),
                layer=int(l_i),
                head_for_obs1=int(h_i),
                mean_iou=float(mean_iou_lt[l_i, fid].item()),
                iou_matrix_4x4=iou_lf.astype(np.float32),
                keep_ratios=ratios_lt[l_i, fid].cpu().numpy().astype(np.float32),
                keep_ratios_list=[float(x) for x in ratios_lt[l_i, fid].cpu().tolist()],
                spread=float(spread_lt[l_i, fid].item()),
                drop_loss=float(drop_loss_lt[l_i, fid].item()),
                obs1_rec_self=float(rec_self[l_i, pos_i, h_i].item()),
                obs1_rec_vnorm=float(rec_vn[l_i, pos_i, h_i].item()),
                obs1_rec_prior=float(rec_pi[l_i, pos_i, h_i].item()),
                obs1_leak_self=float(leak_self[l_i, pos_i, h_i].item()),
                obs1_leak_prior=float(leak_pi[l_i, pos_i, h_i].item()),
                obs1_leak_vnorm=float(leak_vn[l_i, pos_i, h_i].item()),
                qa_attn=a_til[l_i, pos_i].cpu().numpy().astype(np.float32),
                vnorm=vn_q[l_i, pos_i].cpu().numpy().astype(np.float32),
                pi=pi_q[l_i, pos_i].cpu().numpy().astype(np.float32),
                psi=psi_q[l_i, pos_i].cpu().numpy().astype(np.float32),
                psi_shared=state["psi_shared"][l_i, fid].float().cpu().numpy().astype(np.float32),
                mask_head=state["mask_head"][l_i, fid].cpu().numpy().astype(bool),
                mask_shared=state["mask_shared"][l_i, fid].cpu().numpy().astype(bool),
                spatial_boxes=spatial_boxes,
            )
            _insert_topk(top_joint_list, cand_j, top_k_save)

    # Fetch original RGB frames ONLY for the top surviving candidates!
    for bucket in (top_2a_list, top_2b_entries, top_joint_list):
        for cand in bucket:
            cand["rgb"] = read_frame_batch(source, kind, [cand["source_index"]])[0]

    del state
    gc.collect()
    torch.cuda.empty_cache()

    return dict(
        sample_id=sample_id,
        video_id=record["video_id"],
        n_frames=num_frames,
        n_questions=len(questions),
        total_2b_layer_frame_slots=int(L * num_frames),
        total_2a_q_frame_layer_head_slots=int(total_slots_2a),
        elapsed_seconds=float(time.monotonic() - t0),
        best_fig2a=top_2a_list,
        best_fig2b=top_2b_entries,
        best_joint=top_joint_list,
    )


def _save_video_search_result(out_dir: Path, sample_id: str, res: dict[str, Any]) -> None:
    safe = sample_id.replace(":", "_")
    v_dir = out_dir / "per_video" / safe
    v_dir.mkdir(parents=True, exist_ok=True)
    summary_doc = {k: v for k, v in res.items() if k not in ("best_fig2a", "best_fig2b", "best_joint")}

    for cat in ("best_fig2a", "best_fig2b", "best_joint"):
        entries_meta = []
        for rank, cand in enumerate(res[cat], 1):
            npz_path = v_dir / f"{cat}_{rank}.npz"
            meta = {k: v for k, v in cand.items() if not isinstance(v, np.ndarray)}
            arrays = {k: v for k, v in cand.items() if isinstance(v, np.ndarray)}
            np.savez_compressed(npz_path, **arrays, meta_json=np.array(json.dumps(meta)))
            entries_meta.append(dict(rank=rank, npz=str(npz_path.relative_to(out_dir)), **meta))
        summary_doc[cat] = entries_meta

    (out_dir / "per_video" / f"{safe}.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")


def _run_worker(args: argparse.Namespace, sample_ids: list[str], gpu_id: str | None) -> None:
    out_dir = Path(args.output_dir)
    (out_dir / "per_video").mkdir(parents=True, exist_ok=True)
    ds = RVSDataset(args.data_root)
    runner = PaperObservationRunner(
        model_path=args.model_path,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype_name=args.dtype,
    )
    runner.load()
    tag = f"[GPU {gpu_id}]" if gpu_id is not None else "[Worker]"
    for idx, sid in enumerate(sample_ids, 1):
        safe = sid.replace(":", "_")
        done_json = out_dir / "per_video" / f"{safe}.json"
        if args.resume and done_json.is_file():
            print(f"{tag} [{idx}/{len(sample_ids)}] Skipping completed {sid}", flush=True)
            continue
        print(f"{tag} [{idx}/{len(sample_ids)}] Exhaustive scan {sid} ...", flush=True)
        res = exhaustive_scan_video(runner, ds, sid, sample_fps=args.sample_fps, top_k_save=args.top_k)
        _save_video_search_result(out_dir, sid, res)
        j0 = res["best_joint"][0] if res["best_joint"] else None
        a0 = res["best_fig2a"][0] if res["best_fig2a"] else None
        b0 = res["best_fig2b"][0] if res["best_fig2b"] else None
        print(
            f"{tag} [{idx}/{len(sample_ids)}] Done {sid} in {res['elapsed_seconds']:.1f}s "
            f"(2b_slots={res['total_2b_layer_frame_slots']:,}, 2a_slots={res['total_2a_q_frame_layer_head_slots']:,}) | "
            f"Best2a={'L'+str(a0['layer'])+'H'+str(a0['head_for_obs1'])+'f'+str(a0['frame_idx']) if a0 else None} | "
            f"Best2b={'L'+str(b0['layer'])+'f'+str(b0['frame_idx']) if b0 else None} | "
            f"BestJoint={'L'+str(j0['layer'])+'H'+str(j0['head_for_obs1'])+'f'+str(j0['frame_idx']) if j0 else None}",
            flush=True,
        )


def summarize_and_render(out_dir: Path, main_outputs_dir: Path) -> None:
    """Rank all exhaustive candidates across all scanned Ego videos, write report, and render Morandi PDFs."""
    pv_files = sorted((out_dir / "per_video").glob("*.json"))
    if not pv_files:
        raise FileNotFoundError(f"No search JSON files found in {out_dir / 'per_video'}")

    docs = [json.loads(p.read_text(encoding="utf-8")) for p in pv_files]
    main_summary_path = main_outputs_dir / "summary_metrics.json"
    main_summary = json.loads(main_summary_path.read_text(encoding="utf-8"))

    # Collect global ranked lists
    global_cat: dict[str, list[dict[str, Any]]] = dict(best_fig2a=[], best_fig2b=[], best_joint=[])
    for doc in docs:
        for cat in global_cat:
            global_cat[cat].extend(doc.get(cat, []))
    for cat in global_cat:
        global_cat[cat].sort(key=lambda x: -x["score"])

    # Write global JSON + Markdown audit table
    report = dict(
        scanned_videos=[
            dict(
                sample_id=d["sample_id"],
                video_id=d["video_id"],
                n_frames=d["n_frames"],
                n_questions=d["n_questions"],
                total_2b_slots=d["total_2b_layer_frame_slots"],
                total_2a_slots=d["total_2a_q_frame_layer_head_slots"],
            )
            for d in docs
        ],
        global_top=dict(
            best_fig2a=global_cat["best_fig2a"][:10],
            best_fig2b=global_cat["best_fig2b"][:10],
            best_joint=global_cat["best_joint"][:10],
        ),
    )
    (out_dir / "search_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Exhaustive RVS-Ego Showcase Search Report (All Frames × All 28 Layers × All 4 Heads × All Questions)",
        "",
        "## 1. Exhaustive Search Coverage",
        "| Sample | Video ID | Frames | Questions | Fig. 2b Slots (L×T) | Fig. 2a/Joint Slots (Q×GT_F×L×H) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for v in report["scanned_videos"]:
        lines.append(
            f"| `{v['sample_id']}` | `{v['video_id'][:12]}` | {v['n_frames']:,} | {v['n_questions']:,} | "
            f"{v['total_2b_slots']:,} | {v['total_2a_slots']:,} |"
        )

    lines.extend([
        "",
        "## 2. Global Top-5 Joint Fig. 2(a) + Fig. 2(b) Winners (Same Frame & Layer)",
        "| Rank | Sample | Frame (`t`) | Layer / Head | Self Recall vs VNorm | Sink Leak (`Prior→Self`) | Mean IoU | Spread | Shared Drop | Score |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for r, c in enumerate(global_cat["best_joint"][:5], 1):
        lines.append(
            f"| {r} | `{c['sample_id']}` | `f{c['frame_idx']}` (`{c['timestamp']:.0f}s`) | `L{c['layer']} / H{c['head_for_obs1']}` | "
            f"**{100*c['obs1_rec_self']:.1f}%** vs {100*c['obs1_rec_vnorm']:.1f}% | "
            f"**{100*c['obs1_leak_prior']:.1f}%→{100*c['obs1_leak_self']:.1f}%** | "
            f"{100*c['mean_iou']:.1f}% | **{100*c['spread']:.1f}%** | **{100*c['drop_loss']:.1f}%** | {c['score']:.2f} |"
        )

    lines.extend([
        "",
        "## 3. Global Top-5 Standalone Fig. 2(a) Winners",
        "| Rank | Sample | Frame (`t`) | Layer / Head | Self Recall vs VNorm | Sink Leak (`Prior→Self`) | Keep% | Question |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ])
    for r, c in enumerate(global_cat["best_fig2a"][:5], 1):
        kr_list = c.get("keep_ratios_list") or []
        kr_h = 100.0 * float(kr_list[c["head_for_obs1"]]) if c["head_for_obs1"] < len(kr_list) else 0.0
        lines.append(
            f"| {r} | `{c['sample_id']}` | `f{c['frame_idx']}` (`{c['timestamp']:.0f}s`) | `L{c['layer']} / H{c['head_for_obs1']}` | "
            f"**{100*c['obs1_rec_self']:.1f}%** vs {100*c['obs1_rec_vnorm']:.1f}% | "
            f"**{100*c['obs1_leak_prior']:.1f}%→{100*c['obs1_leak_self']:.1f}%** | "
            f"{kr_h:.1f}% | {c['question'][:48]} |"
        )

    lines.extend([
        "",
        "## 4. Global Top-5 Standalone Fig. 2(b) Winners",
        "| Rank | Sample | Frame (`t`) | Layer | Mean IoU | Spread | Shared Drop | Pad Rate | Score |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r, c in enumerate(global_cat["best_fig2b"][:5], 1):
        lines.append(
            f"| {r} | `{c['sample_id']}` | `f{c['frame_idx']}` (`{c['timestamp']:.0f}s`) | `L{c['layer']}` | "
            f"**{100*c['mean_iou']:.1f}%** | **{100*c['spread']:.1f}%** | **{100*c['drop_loss']:.1f}%** | "
            f"{100*c['pad_rate']:.1f}% | {c['score']:.2f} |"
        )

    (out_dir / "search_report.md").write_text("\n".join(lines), encoding="utf-8")

    # Render Morandi PDFs + PNGs for:
    #   (1) Global Top-3 Joint winners (fig2a + fig2b on exact same frame & layer)
    #   (2) Global #1 standalone Fig. 2a and #1 standalone Fig. 2b
    #   (3) Per-video #1 Joint winner for each of the 5 Ego videos
    plots_root = out_dir / "plots"
    for r, c in enumerate(global_cat["best_joint"][:3], 1):
        p_dir = plots_root / f"global_joint_rank{r}_{c['sample_id'].replace(':', '_')}_L{c['layer']}_f{c['frame_idx']}"
        npz_p = out_dir / c["npz"]
        plot_fig2a(main_outputs_dir, main_summary, npz_p, plots_dir=p_dir)
        plot_fig2b(main_outputs_dir, main_summary, npz_p, plots_dir=p_dir)

    if global_cat["best_fig2a"]:
        c = global_cat["best_fig2a"][0]
        p_dir = plots_root / f"global_best2a_{c['sample_id'].replace(':', '_')}_L{c['layer']}_H{c['head_for_obs1']}_f{c['frame_idx']}"
        plot_fig2a(main_outputs_dir, main_summary, out_dir / c["npz"], plots_dir=p_dir)
    if global_cat["best_fig2b"]:
        c = global_cat["best_fig2b"][0]
        p_dir = plots_root / f"global_best2b_{c['sample_id'].replace(':', '_')}_L{c['layer']}_f{c['frame_idx']}"
        plot_fig2b(main_outputs_dir, main_summary, out_dir / c["npz"], plots_dir=p_dir)

    for doc in docs:
        if doc.get("best_joint"):
            c = doc["best_joint"][0]
            p_dir = plots_root / "per_video_best_joint" / doc["sample_id"].replace(":", "_")
            npz_p = out_dir / c["npz"]
            plot_fig2a(main_outputs_dir, main_summary, npz_p, plots_dir=p_dir)
            plot_fig2b(main_outputs_dir, main_summary, npz_p, plots_dir=p_dir)

    print(f"Wrote {out_dir / 'search_report.md'} and rendered all candidate PDFs under {plots_root}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--sample-ids", nargs="+", default=["ego:0", "ego:1", "ego:2", "ego:3", "ego:4"])
    p.add_argument("--sample-fps", type=float, default=0.5)
    p.add_argument("--dtype", type=str, default="float16")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--gpus", type=str, default="2,3")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--main-outputs-dir", type=Path, default=THIS_DIR / "outputs")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--worker-gpu", type=str, default=None, help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        summarize_and_render(out_dir, Path(args.main_outputs_dir))
        return

    if args.worker_gpu is not None:
        _run_worker(args, list(args.sample_ids), args.worker_gpu)
        return

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    shards = [args.sample_ids[i :: len(gpu_list)] for i in range(len(gpu_list))]
    procs = []
    for gpu_id, shard in zip(gpu_list, shards):
        if not shard:
            continue
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--data-root", str(args.data_root),
            "--model-path", args.model_path,
            "--sample-fps", str(args.sample_fps),
            "--dtype", args.dtype,
            "--top-k", str(args.top_k),
            "--output-dir", str(out_dir),
            "--main-outputs-dir", str(args.main_outputs_dir),
            "--worker-gpu", gpu_id,
            "--sample-ids", *shard,
        ]
        if args.resume:
            cmd.append("--resume")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_id)
        print(f"Launching GPU {gpu_id} exhaustive worker for {shard} ...", flush=True)
        procs.append((gpu_id, subprocess.Popen(cmd, env=env)))

    failed = [(g, p.wait()) for g, p in procs]
    failed = [(g, rc) for g, rc in failed if rc != 0]
    if failed:
        raise RuntimeError(f"Exhaustive worker(s) failed: {failed}")
    summarize_and_render(out_dir, Path(args.main_outputs_dir))


if __name__ == "__main__":
    main()
