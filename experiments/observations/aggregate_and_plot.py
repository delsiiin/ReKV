#!/usr/bin/env python3
"""CPU-only aggregation, bootstrap CIs, exponential decay fit, and publication PDF export.

Reads `experiments/observations/outputs/per_video/*.json` and `showcase_candidates/per_video/*`,
computes exact global + per-split summaries, 95% video-level bootstrap CIs, and exponential
decay fits, and writes:
  - `outputs/summary_metrics.json` (canonical contract 1-to-1 with TBD_1a..TBD_3b)
  - `outputs/summary_table.md`     (full audit report with split & layer breakdowns)
  - `outputs/showcase_candidates/obs12_candidate_<rank>.npz`
  - `outputs/showcase_candidates/obs3_retrieval_<rank>.json`
  - `outputs/showcase_candidates/obs3_reactivation_<rank>.json`
  - `outputs/plots/fig2a_intra_frame_self_info.pdf` (+ `.png`)
  - `outputs/plots/fig2b_head_spatial_specialization.pdf` (+ `.png`)
  - `outputs/plots/fig2c_head_temporal_retrieval.pdf` (+ `.png`)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs"
DT_ORDER = ["0_30s", "30_60s", "60_120s", "120_300s", "gt_300s"]
DT_LABELS = ["0-30s", "30-60s", "60-120s", "120-300s", ">300s"]
DK_BUCKETS = ["1", "2", "3", "4", "5", "6", "7"]
DK_LABELS = ["1", "2", "3", "4", "5", "6", "7+"]

# Unified Morandi color palette (cohesive, muted, publication-grade across all 3 figures)
PALETTE = {
    "vnorm": "#A8A29E",       # Morandi warm taupe-gray
    "prior": "#C9A77C",       # Morandi warm ochre / sand
    "self_info": "#6B8BA4",   # Morandi slate blue (Ours / Primary)
    "sage": "#7D9B84",        # Morandi sage green
    "lavender": "#9286A6",    # Morandi dusty lavender
    "terracotta": "#B8736A",  # Morandi dusty terracotta / rose
    "mist_blue": "#AFC4D4",   # Morandi mist blue (protected recent)
    "shared": "#4F5B66",      # Morandi deep slate (layer-shared)
    "dark": "#3A3D42",        # Soft charcoal ink
    "light_bg": "#F4F1EC",    # Warm Morandi alabaster
    "future_bg": "#E3DFD8",   # Muted warm stone (future causal mask)
    "grid": "#D8D3CC",        # Subtle warm hairline grid
    "null_line": "#857F79",   # Muted stone gray (baselines)
}

MORANDI_CMAPS = {
    "qa": LinearSegmentedColormap.from_list("morandi_qa", ["#F2ECE4", "#D8B48E", "#C07E6E", "#8A4D46"]),
    "blue": LinearSegmentedColormap.from_list("morandi_blue", ["#EDF1F4", "#A4BACB", "#6B8BA4", "#425E74"]),
    "ochre": LinearSegmentedColormap.from_list("morandi_ochre", ["#F4EEE4", "#DFC6A6", "#C9A77C", "#8F6E47"]),
    "sage": LinearSegmentedColormap.from_list("morandi_sage", ["#ECF1ED", "#B2C7B7", "#7D9B84", "#4D6A54"]),
    "lavender": LinearSegmentedColormap.from_list("morandi_lavender", ["#EFEBF4", "#BEB4CE", "#9286A6", "#5F5274"]),
    "stone": LinearSegmentedColormap.from_list("morandi_stone", ["#F1EEE9", "#BEB9B2", "#7C7771"]),
    "iou": LinearSegmentedColormap.from_list("morandi_iou", ["#F4F1EC", "#CEDAE2", "#8FA9BC", "#5E7E97", "#3D566A"]),
}

MORANDI_HEAD_BARS = [
    PALETTE["self_info"],   # H0: slate blue
    PALETTE["lavender"],    # H1: dusty lavender
    PALETTE["sage"],        # H2: sage green
    PALETTE["prior"],       # H3: warm ochre
]


def configure_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": PALETTE["dark"],
        "axes.edgecolor": PALETTE["dark"],
        "axes.labelcolor": PALETTE["dark"],
        "xtick.color": PALETTE["dark"],
        "ytick.color": PALETTE["dark"],
        "axes.linewidth": 0.9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def _merge_running(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    s = sum(float(d.get("sum", 0.0)) for d in dicts)
    ss = sum(float(d.get("sum_sq", 0.0)) for d in dicts)
    c = sum(int(d.get("count", 0)) for d in dicts)
    if c <= 0:
        return dict(mean=None, std=None, count=0)
    mean = s / c
    var = max(0.0, ss / c - mean * mean)
    return dict(mean=mean, std=math.sqrt(var), count=c)


def _bootstrap_ratio_ci(
    nums: np.ndarray,
    dens: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float | None, list[float | None]]:
    """Video-level nonparametric bootstrap 95% CI for ratio `sum(nums)/sum(dens)`."""
    mask = dens > 0
    if not np.any(mask):
        return None, [None, None]
    n_arr = nums[mask]
    d_arr = dens[mask]
    est = float(n_arr.sum() / d_arr.sum())
    if len(n_arr) < 2:
        return est, [est, est]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n_arr), size=(n_boot, len(n_arr)))
    b_num = n_arr[idx].sum(axis=1)
    b_den = np.maximum(d_arr[idx].sum(axis=1), 1e-12)
    b_vals = b_num / b_den
    lo, hi = np.percentile(b_vals, [2.5, 97.5])
    return est, [float(lo), float(hi)]


def _bootstrap_lift_ci(
    pr_sums: np.ndarray,
    pm_sums: np.ndarray,
    counts: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float | None, list[float | None], float | None, float | None]:
    """Video-level bootstrap 95% CI for Lift = E[P_react] / E[P_mem]."""
    mask = counts > 0
    if not np.any(mask):
        return None, [None, None], None, None
    pr = pr_sums[mask]
    pm = pm_sums[mask]
    cnt = counts[mask]
    p_react = float(pr.sum() / cnt.sum())
    p_mem = float(pm.sum() / cnt.sum())
    lift = float(p_react / max(p_mem, 1e-12))
    if len(pr) < 2:
        return lift, [lift, lift], p_react, p_mem
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pr), size=(n_boot, len(pr)))
    b_pr = pr[idx].sum(axis=1)
    b_pm = np.maximum(pm[idx].sum(axis=1), 1e-12)
    b_lift = b_pr / b_pm
    lo, hi = np.percentile(b_lift, [2.5, 97.5])
    return lift, [float(lo), float(hi)], p_react, p_mem


def fit_exponential_decay(x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    """Globally optimal nonlinear least squares fit of `y ~ P_inf + A * gamma^x` using pure NumPy.

    For any fixed `gamma in (0.02, 0.995)`, `(P_inf, A)` has an exact closed-form 2x2 linear
    least-squares solution. Coarse grid search + golden-section refinement finds the global optimum.
    """
    valid = np.isfinite(x) & np.isfinite(y)
    xv = x[valid].astype(np.float64)
    yv = y[valid].astype(np.float64)
    if len(xv) < 3:
        return dict(p_inf=None, amplitude=None, gamma_hat=None, r2=None)

    def _solve_for_gamma(g: float) -> tuple[float, float, float]:
        basis = np.power(g, xv)
        X = np.column_stack([np.ones_like(basis), basis])
        # Constrained non-negative A >= 0, P_inf >= 0 if unconstrained violates bounds
        coef, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
        p_inf, amp = float(coef[0]), float(coef[1])
        if amp < 0.0:
            amp = 0.0
            p_inf = float(yv.mean())
        if p_inf < 0.0:
            p_inf = 0.0
            amp = float(max(0.0, np.dot(basis, yv) / max(1e-12, np.dot(basis, basis))))
        pred = p_inf + amp * basis
        sse = float(np.sum((yv - pred) ** 2))
        return sse, p_inf, amp

    grid = np.linspace(0.05, 0.99, 377)
    best_g = 0.8
    best_sse = float("inf")
    for g in grid:
        sse, _, _ = _solve_for_gamma(float(g))
        if sse < best_sse:
            best_sse = sse
            best_g = float(g)

    # Golden-section refinement around best_g
    lo = max(0.01, best_g - 0.02)
    hi = min(0.999, best_g + 0.02)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(48):
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        if _solve_for_gamma(c1)[0] < _solve_for_gamma(c2)[0]:
            hi = c2
        else:
            lo = c1
    g_opt = 0.5 * (lo + hi)
    sse, p_inf, amp = _solve_for_gamma(g_opt)
    sst = float(np.sum((yv - yv.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > 1e-15 else 1.0
    return dict(p_inf=float(p_inf), amplitude=float(amp), gamma_hat=float(g_opt), r2=float(r2))


def aggregate_videos(videos: list[dict[str, Any]], *, omega_norms: np.ndarray | None = None) -> dict[str, Any]:
    """Aggregate per-video JSON records into canonical `summary_metrics.json` structure."""
    if not videos:
        raise ValueError("No per-video JSON files found to aggregate")

    n_ego = sum(1 for v in videos if v["split"] == "ego")
    n_movie = sum(1 for v in videos if v["split"] == "movie")
    n_frames_total = sum(int(v["n_frames"]) for v in videos)
    n_questions_total = sum(int(v["n_questions_evaluated"]) for v in videos)
    n_multi = sum(1 for v in videos if int(v["n_questions_evaluated"]) >= 2)
    n_native_rope = sum(int(v.get("native_rope_questions", 0)) for v in videos)
    n_aligned_rope = sum(int(v.get("aligned_rope_questions", 0)) for v in videos)
    max_prefix = max(int(v.get("max_causal_prefix_frames", 0)) for v in videos)

    # ---------- Obs. 1 Aggregation (GT-interval primary & Top-8 secondary) ----------
    def _agg_obs1_source(source_key: str) -> dict[str, Any]:
        out: dict[str, Any] = dict(matched_budget={}, native_mean_threshold={}, sink_collapse={})
        for regime in ("matched_budget", "native_mean_threshold"):
            proxies = ("vnorm", "prior", "self_info")
            for p in proxies:
                p_out: dict[str, Any] = {}
                for mname in (
                    "keep_ratio",
                    "qa_recall",
                    "enrichment",
                    "sink_leak_token",
                    "sink_leak_mass",
                    "sink_leak_rgb",
                    "output_rel_err",
                ):
                    merged = _merge_running([v[source_key][regime][p][mname] for v in videos])
                    nums = np.array([v[source_key][regime][p][mname]["sum"] for v in videos], dtype=np.float64)
                    dens = np.array([v[source_key][regime][p][mname]["count"] for v in videos], dtype=np.float64)
                    _, ci = _bootstrap_ratio_ci(nums, dens)
                    p_out[mname] = merged["mean"]
                    p_out[f"{mname}_std"] = merged["std"]
                    p_out[f"{mname}_ci95"] = ci
                out[regime][p] = p_out
            if regime == "matched_budget":
                rn = _merge_running([v[source_key][regime]["random_null"]["qa_recall"] for v in videos])
                out[regime]["random_null"] = dict(qa_recall=rn["mean"], qa_recall_std=rn["std"])
        for ck in ("high_pi_low_qa", "high_pi_high_qa"):
            merged = _merge_running([v[source_key]["sink_collapse"][ck] for v in videos])
            out["sink_collapse"][f"{ck}_mean_rel_dev"] = merged["mean"]
        return out

    obs1_gt = _agg_obs1_source("obs1_gt")
    obs1_top8 = _agg_obs1_source("obs1_top8")

    # ---------- Obs. 2 Aggregation ----------
    weights_f = np.array([float(v["obs2"]["num_frames"]) for v in videos], dtype=np.float64)
    w_tot = float(weights_f.sum())
    iou_by_layer = np.zeros((28, 4, 4), dtype=np.float64)
    keep_28x4 = np.zeros((28, 4), dtype=np.float64)
    v_sq_28x4 = np.zeros((28, 4), dtype=np.float64)
    v_elem_total = 0

    for v, wf in zip(videos, weights_f):
        o2 = v["obs2"]
        iou_by_layer += np.asarray(o2["iou_matrix_4x4_by_layer"], dtype=np.float64) * wf
        keep_28x4 += np.asarray(o2["keep_ratio_28x4"], dtype=np.float64) * wf
        v_sq_28x4 += np.asarray(o2["v_sq_sum_28x4"], dtype=np.float64)
        v_elem_total += int(o2["v_elem_count"])

    iou_by_layer /= max(w_tot, 1.0)
    keep_28x4 /= max(w_tot, 1.0)
    iou_4x4_global = iou_by_layer.mean(axis=0)
    tri_idx = np.triu_indices(4, k=1)
    per_layer_iou = [float(iou_by_layer[l][tri_idx].mean()) for l in range(28)]

    iou_sum = np.array([v["obs2"]["iou_pair_sum"] for v in videos], dtype=np.float64)
    iou_sum_sq = np.array([v["obs2"]["iou_pair_sum_sq"] for v in videos], dtype=np.float64)
    iou_cnt = np.array([v["obs2"]["iou_pair_count"] for v in videos], dtype=np.float64)
    iou_mean, iou_ci = _bootstrap_ratio_ci(iou_sum, iou_cnt)
    iou_std = math.sqrt(max(0.0, float(iou_sum_sq.sum() / max(1.0, iou_cnt.sum())) - (iou_mean or 0.0) ** 2))

    # Global prune rate across all (f, l, h) with video-level bootstrap CI
    vid_keep_sums = np.array(
        [np.asarray(v["obs2"]["keep_ratio_28x4"], dtype=np.float64).sum() * v["obs2"]["num_frames"] for v in videos],
        dtype=np.float64,
    )
    vid_slot_cnts = np.array([28.0 * 4.0 * v["obs2"]["num_frames"] for v in videos], dtype=np.float64)
    keep_mean, keep_ci = _bootstrap_ratio_ci(vid_keep_sums, vid_slot_cnts)
    prune_mean = 1.0 - keep_mean if keep_mean is not None else None
    prune_ci = [1.0 - keep_ci[1], 1.0 - keep_ci[0]] if keep_ci[0] is not None else [None, None]
    # Per-head keep ratio std across all 112 heads
    flat_heads = keep_28x4.reshape(-1)
    prune_std_heads = float(np.std(1.0 - flat_heads))

    def _sum_over_fl(field: str, denom_field: str = "intra_spread_count") -> float:
        num = sum(float(v["obs2"][field]) for v in videos)
        den = sum(float(v["obs2"][denom_field]) for v in videos)
        return num / max(den, 1.0)

    intra_spread = _sum_over_fl("intra_spread_sum")
    union_cov = _sum_over_fl("union_cov_sum")
    single_cov = _sum_over_fl("single_cov_sum")
    excl_frame = _sum_over_fl("excl_of_frame_sum")
    excl_union = _sum_over_fl("excl_of_union_sum")
    drop_loss = _sum_over_fl("drop_loss_sum")
    pad_rate = _sum_over_fl("pad_rate_sum")
    pad_psi_num = sum(float(v["obs2"]["pad_norm_psi_sum"]) for v in videos)
    pad_psi_den = sum(float(v["obs2"]["pad_norm_psi_count"]) for v in videos)
    pad_norm_psi = pad_psi_num / max(pad_psi_den, 1.0)
    hw_recon = _sum_over_fl("hw_recon_err_sum", "recon_count")
    sh_recon = _sum_over_fl("sh_recon_err_sum", "recon_count")

    # Value RMS disparity (raw vs omega-calibrated, using global pooled RMS per (l, h))
    rms_v_global = np.sqrt(v_sq_28x4 / max(1, v_elem_total))
    raw_v_ratio = float((rms_v_global.max(axis=1) / np.maximum(rms_v_global.min(axis=1), 1e-12)).mean())
    if omega_norms is not None:
        cal_v = rms_v_global * omega_norms
        cal_v_ratio = float((cal_v.max(axis=1) / np.maximum(cal_v.min(axis=1), 1e-12)).mean())
    else:
        cal_v_ratio = float(
            np.average([v["obs2"]["cal_v_rms_max_min_ratio"] for v in videos], weights=weights_f)
        )

    # ---------- Obs. 3A Aggregation ----------
    k_keys = sorted(videos[0]["obs3a"].keys(), key=int)
    obs3a_by_k: dict[str, Any] = {}
    for kk in k_keys:
        ex_ov = _merge_running([v["obs3a"][kk]["exact_overlap"] for v in videos])
        ex_ov_n = np.array([v["obs3a"][kk]["exact_overlap"]["sum"] for v in videos], dtype=np.float64)
        ex_ov_d = np.array([v["obs3a"][kk]["exact_overlap"]["count"] for v in videos], dtype=np.float64)
        _, ex_ov_ci = _bootstrap_ratio_ci(ex_ov_n, ex_ov_d)

        ex_jac = _merge_running([v["obs3a"][kk]["exact_jaccard"] for v in videos])
        ex_sh = _merge_running([v["obs3a"][kk]["exact_vs_shared"] for v in videos])
        su_ov = _merge_running([v["obs3a"][kk]["summary_overlap"] for v in videos])
        su_jac = _merge_running([v["obs3a"][kk]["summary_jaccard"] for v in videos])
        su_sh = _merge_running([v["obs3a"][kk]["summary_vs_shared"] for v in videos])
        rnd_ov = _merge_running([v["obs3a"][kk]["random_overlap"] for v in videos])
        pk_all = _merge_running([v["obs3a"][kk]["packed_frames_all"] for v in videos])
        pk_min = _merge_running([v["obs3a"][kk]["packed_frames_min_head"] for v in videos])
        pk_max = _merge_running([v["obs3a"][kk]["packed_frames_max_head"] for v in videos])
        exp_min = _merge_running([v["obs3a"][kk]["horizon_exp_min_head"] for v in videos])
        exp_max = _merge_running([v["obs3a"][kk]["horizon_exp_max_head"] for v in videos])
        n_vq = sum(int(v["obs3a"][kk]["n_valid_questions"]) for v in videos)

        obs3a_by_k[kk] = dict(
            n_valid_questions=n_vq,
            inter_head_overlap=ex_ov["mean"],
            inter_head_overlap_std=ex_ov["std"],
            inter_head_overlap_ci95=ex_ov_ci,
            inter_head_jaccard=ex_jac["mean"],
            vs_shared_overlap=ex_sh["mean"],
            summary_inter_head_overlap=su_ov["mean"],
            summary_inter_head_jaccard=su_jac["mean"],
            summary_vs_shared_overlap=su_sh["mean"],
            random_overlap_baseline=rnd_ov["mean"],
            packed_frames_mean=pk_all["mean"],
            packed_frames_min_to_max=[pk_min["mean"], pk_max["mean"]],
            horizon_expansion_min_to_max=[exp_min["mean"], exp_max["mean"]],
        )

    sp_merged = _merge_running([v["summary_vs_exact_spearman"] for v in videos])

    # ---------- Obs. 3B Aggregation (primary K=16 + all K in react_k) ----------
    def _agg_obs3b_for_k(rk_str: str) -> dict[str, Any]:
        # By delta_k (1..6, 7+)
        dk_rows = []
        for dk in DK_BUCKETS:
            pr = np.array([v["obs3b"].get(rk_str, {}).get("by_dk", {}).get(dk, {}).get("p_react_sum", 0.0) for v in videos])
            pm = np.array([v["obs3b"].get(rk_str, {}).get("by_dk", {}).get(dk, {}).get("p_mem_sum", 0.0) for v in videos])
            cnt = np.array([v["obs3b"].get(rk_str, {}).get("by_dk", {}).get(dk, {}).get("count", 0) for v in videos], dtype=np.float64)
            p_r, ci_r = _bootstrap_ratio_ci(pr, cnt)
            p_m, _ = _bootstrap_ratio_ci(pm, cnt)
            lift, ci_l, _, _ = _bootstrap_lift_ci(pr, pm, cnt)
            # Layer-union re-activation
            pru = np.array([v["obs3b"].get(rk_str, {}).get("by_dk", {}).get(dk, {}).get("p_react_union_sum", 0.0) for v in videos])
            pmu = np.array([v["obs3b"].get(rk_str, {}).get("by_dk", {}).get(dk, {}).get("p_mem_union_sum", 0.0) for v in videos])
            lift_u, _, p_ru, p_mu = _bootstrap_lift_ci(pru, pmu, cnt)
            dk_rows.append(
                dict(
                    delta_k=int(dk),
                    label="7+" if dk == "7" else dk,
                    count=int(cnt.sum()),
                    p_react=p_r,
                    p_react_ci95=ci_r,
                    p_mem=p_m,
                    lift=lift,
                    lift_ci95=ci_l,
                    p_react_union=p_ru,
                    p_mem_union=p_mu,
                    lift_union=lift_u,
                )
            )

        # Fine-grained dk = 1..12 for exponential decay fit
        dk_fine_x, dk_fine_y = [], []
        dk_fine_rows = []
        for dk_i in range(1, 13):
            dk_s = str(dk_i)
            pr = np.array([v["obs3b"].get(rk_str, {}).get("by_dk_fine", {}).get(dk_s, {}).get("p_react_sum", 0.0) for v in videos])
            pm = np.array([v["obs3b"].get(rk_str, {}).get("by_dk_fine", {}).get(dk_s, {}).get("p_mem_sum", 0.0) for v in videos])
            cnt = np.array([v["obs3b"].get(rk_str, {}).get("by_dk_fine", {}).get(dk_s, {}).get("count", 0) for v in videos], dtype=np.float64)
            p_r, ci_r = _bootstrap_ratio_ci(pr, cnt)
            p_m, _ = _bootstrap_ratio_ci(pm, cnt)
            dk_fine_rows.append(dict(delta_k=dk_i, count=int(cnt.sum()), p_react=p_r, p_react_ci95=ci_r, p_mem=p_m))
            if p_r is not None and cnt.sum() >= 10:
                dk_fine_x.append(float(dk_i))
                dk_fine_y.append(float(p_r))
        decay_fit = fit_exponential_decay(np.array(dk_fine_x), np.array(dk_fine_y))

        # By delta_t bins
        dt_rows = []
        for bname, blabel in zip(DT_ORDER, DT_LABELS):
            pr = np.array([v["obs3b"].get(rk_str, {}).get("by_dt", {}).get(bname, {}).get("p_react_sum", 0.0) for v in videos])
            pm = np.array([v["obs3b"].get(rk_str, {}).get("by_dt", {}).get(bname, {}).get("p_mem_sum", 0.0) for v in videos])
            cnt = np.array([v["obs3b"].get(rk_str, {}).get("by_dt", {}).get(bname, {}).get("count", 0) for v in videos], dtype=np.float64)
            p_r, ci_r = _bootstrap_ratio_ci(pr, cnt)
            p_m, _ = _bootstrap_ratio_ci(pm, cnt)
            lift, ci_l, _, _ = _bootstrap_lift_ci(pr, pm, cnt)
            dt_rows.append(
                dict(
                    bin=bname,
                    label=blabel,
                    count=int(cnt.sum()),
                    p_react=p_r,
                    p_react_ci95=ci_r,
                    p_mem=p_m,
                    lift=lift,
                    lift_ci95=ci_l,
                )
            )

        # Local window <= 60s, same-event, topic-shift
        def _agg_special(key: str) -> dict[str, Any]:
            pr = np.array([v["obs3b"].get(rk_str, {}).get(key, {}).get("p_react_sum", 0.0) for v in videos])
            pm = np.array([v["obs3b"].get(rk_str, {}).get(key, {}).get("p_mem_sum", 0.0) for v in videos])
            cnt = np.array([v["obs3b"].get(rk_str, {}).get(key, {}).get("count", 0) for v in videos], dtype=np.float64)
            lift, ci_l, p_r, p_m = _bootstrap_lift_ci(pr, pm, cnt)
            return dict(count=int(cnt.sum()), lift=lift, ci95=ci_l, p_react=p_r, p_mem=p_m)

        return dict(
            by_delta_k=dk_rows,
            by_delta_k_fine=dk_fine_rows,
            by_delta_t_bins=dt_rows,
            local_le_60s=_agg_special("local_le_60s"),
            same_event=_agg_special("same_event"),
            topic_shift=_agg_special("topic_shift"),
            exp_decay_fit=decay_fit,
        )

    obs3b_by_k = {rk: _agg_obs3b_for_k(rk) for rk in sorted(videos[0]["obs3b"].keys(), key=int)}
    primary_rk = "16" if "16" in obs3b_by_k else sorted(obs3b_by_k.keys(), key=int)[0]
    obs3b_prim = obs3b_by_k[primary_rk]

    # ---------- Canonical TBD Fill Keys (1-to-1 with Section 7 contract) ----------
    # Primary Obs. 1 recall: GT evidence interval `self_info`
    tbd_1a_mean = obs1_gt["matched_budget"]["self_info"]["qa_recall"]
    tbd_1a_std = obs1_gt["matched_budget"]["self_info"]["qa_recall_std"]
    tbd_1a_ci = obs1_gt["matched_budget"]["self_info"]["qa_recall_ci95"]

    tbd_3a_k = "16" if "16" in obs3a_by_k else k_keys[0]
    tbd_3a_rec = obs3a_by_k[tbd_3a_k]

    summary = dict(
        meta=dict(
            model_path="llava-hf/llava-onevision-qwen2-7b-ov-hf",
            dtype="float16",
            sample_fps=0.5,
            layers=28,
            q_heads=28,
            kv_heads=4,
            tokens_per_frame=196,
            n_videos=dict(ego=n_ego, movie=n_movie, total=len(videos)),
            n_frames_total=n_frames_total,
            n_questions_total=n_questions_total,
            n_multi_question_videos=n_multi,
            native_rope_questions=n_native_rope,
            aligned_rope_questions=n_aligned_rope,
            max_causal_prefix_frames=max_prefix,
        ),
        paper_tbd_fill=dict(
            TBD_1a_qa_evidence_mass_recall_pct=dict(
                mean=None if tbd_1a_mean is None else 100.0 * tbd_1a_mean,
                std=None if tbd_1a_std is None else 100.0 * tbd_1a_std,
                ci95=[None if x is None else 100.0 * x for x in tbd_1a_ci],
            ),
            TBD_1b_pruned_low_innovation_tokens_pct=dict(
                mean=None if prune_mean is None else 100.0 * prune_mean,
                std=100.0 * prune_std_heads,
                ci95=[None if x is None else 100.0 * x for x in prune_ci],
            ),
            TBD_2a_inter_head_mask_iou_pct=dict(
                mean=None if iou_mean is None else 100.0 * iou_mean,
                std=100.0 * iou_std,
                ci95=[None if x is None else 100.0 * x for x in iou_ci],
            ),
            TBD_2b_per_head_retained_ratio_span_pct=dict(
                min_head_mean=100.0 * float(flat_heads.min()),
                max_head_mean=100.0 * float(flat_heads.max()),
                p05=100.0 * float(np.percentile(flat_heads, 5.0)),
                p95=100.0 * float(np.percentile(flat_heads, 95.0)),
                mean_intra_layer_spread_pct=100.0 * intra_spread,
            ),
            TBD_3a_inter_head_topk_overlap_pct=dict(
                K=int(tbd_3a_k),
                mean=None if tbd_3a_rec["inter_head_overlap"] is None else 100.0 * tbd_3a_rec["inter_head_overlap"],
                std=None if tbd_3a_rec["inter_head_overlap_std"] is None else 100.0 * tbd_3a_rec["inter_head_overlap_std"],
                ci95=[None if x is None else 100.0 * x for x in tbd_3a_rec["inter_head_overlap_ci95"]],
            ),
            TBD_3b_local_reactivation_lift_x=dict(
                delta_t_sec=60,
                K=int(primary_rk),
                lift=obs3b_prim["local_le_60s"]["lift"],
                ci95=obs3b_prim["local_le_60s"]["ci95"],
                p_react=obs3b_prim["local_le_60s"]["p_react"],
                p_mem=obs3b_prim["local_le_60s"]["p_mem"],
            ),
        ),
        obs1_intra_frame=dict(
            matched_budget=obs1_gt["matched_budget"],
            native_mean_threshold=obs1_gt["native_mean_threshold"],
            sink_value_collapse=obs1_gt["sink_collapse"],
            top8_audit_secondary=obs1_top8,
        ),
        obs2_head_specialization=dict(
            iou_matrix_4x4_mean=iou_4x4_global.tolist(),
            per_layer_mean_iou=per_layer_iou,
            per_head_mean_keep_ratio_28x4=keep_28x4.tolist(),
            mean_intra_layer_spread=intra_spread,
            layer_union_coverage=union_cov,
            single_head_mean_coverage=single_cov,
            head_exclusive_token_fraction=excl_frame,
            head_exclusive_of_union_fraction=excl_union,
            layer_shared_mask_degradation=dict(
                sparse_head_peak_drop_loss=drop_loss,
                low_innovation_padding_rate=pad_rate,
                low_innovation_padded_mean_norm_psi=pad_norm_psi,
                headwise_output_rel_err=hw_recon,
                shared_output_rel_err=sh_recon,
            ),
            value_scale_max_min_ratio=dict(
                raw_pre_wo=raw_v_ratio,
                omega_calibrated=cal_v_ratio,
            ),
        ),
        obs3_temporal_retrieval=dict(
            by_K=obs3a_by_k,
            summary_vs_exact_attn_rank_spearman=sp_merged["mean"],
            summary_vs_exact_attn_rank_spearman_std=sp_merged["std"],
            primary_reactivation_K=int(primary_rk),
            reactivation_by_delta_k=obs3b_prim["by_delta_k"],
            reactivation_by_delta_k_fine=obs3b_prim["by_delta_k_fine"],
            reactivation_by_delta_t_bins=obs3b_prim["by_delta_t_bins"],
            same_event_vs_topic_shift=dict(
                same_event_lift=obs3b_prim["same_event"]["lift"],
                same_event_p_react=obs3b_prim["same_event"]["p_react"],
                same_event_p_mem=obs3b_prim["same_event"]["p_mem"],
                topic_shift_lift=obs3b_prim["topic_shift"]["lift"],
                topic_shift_p_react=obs3b_prim["topic_shift"]["p_react"],
                topic_shift_p_mem=obs3b_prim["topic_shift"]["p_mem"],
            ),
            exp_decay_fit=obs3b_prim["exp_decay_fit"],
            reactivation_all_K=obs3b_by_k,
        ),
    )
    return summary


def select_and_promote_showcases(out_dir: Path, videos: list[dict[str, Any]], top_m: int = 5) -> dict[str, Any]:
    """Rank per-video showcase candidates globally and copy top-M into canonical `showcase_candidates/`."""
    sc_root = out_dir / "showcase_candidates"
    sc_root.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[tuple[float, Path]]] = dict(obs12=[], obs3_retrieval=[], obs3_reactivation=[])

    for v in videos:
        refs = v.get("showcase_refs") or {}
        for key in buckets:
            ref = refs.get(key)
            if not ref:
                continue
            p = out_dir / ref["path"]
            if p.is_file():
                buckets[key].append((float(ref["score"]), p))

    promoted: dict[str, list[str]] = {}
    for key, items in buckets.items():
        items.sort(key=lambda x: -x[0])
        out_paths = []
        for rank, (_, src) in enumerate(items[:top_m], 1):
            if key == "obs12":
                dst = sc_root / f"obs12_candidate_{rank}.npz"
            elif key == "obs3_retrieval":
                dst = sc_root / f"obs3_retrieval_{rank}.json"
            else:
                dst = sc_root / f"obs3_reactivation_{rank}.json"
            shutil.copy2(src, dst)
            out_paths.append(str(dst))
        promoted[key] = out_paths
    return promoted


def _fmt_pct(v: float | None, digits: int = 2) -> str:
    return "N/A" if v is None else f"{100.0 * v:.{digits}f}%"


def _fmt_num(v: float | None, digits: int = 3) -> str:
    return "N/A" if v is None else f"{v:.{digits}f}"


def write_summary_markdown(
    out_path: Path,
    summary_all: dict[str, Any],
    by_split: dict[str, dict[str, Any]],
    promoted: dict[str, list[str]],
) -> None:
    """Write human-readable audit report `summary_table.md` with full breakdowns."""
    m = summary_all["meta"]
    tbd = summary_all["paper_tbd_fill"]
    o1 = summary_all["obs1_intra_frame"]
    o2 = summary_all["obs2_head_specialization"]
    o3 = summary_all["obs3_temporal_retrieval"]

    lines: list[str] = [
        "# DiP-KV Observation Verification Summary Report",
        "",
        "## 1. Cohort & Protocol Metadata",
        f"- **Model**: `{m['model_path']}` (`{m['dtype']}`, L={m['layers']}, H_q={m['q_heads']}, H_kv={m['kv_heads']}, N={m['tokens_per_frame']})",
        f"- **RVS Cohort**: Total **{m['n_videos']['total']}** videos (`RVS-Ego`: {m['n_videos']['ego']}, `RVS-Movie`: {m['n_videos']['movie']}), "
        f"**{m['n_frames_total']:,}** sampled frames (`sample_fps={m['sample_fps']}`), **{m['n_questions_total']:,}** causal questions ({m['n_multi_question_videos']} multi-question videos).",
        f"- **Long-Video Context Guardrail**: Max causal prefix = {m['max_causal_prefix_frames']} frames; "
        f"exact native-RoPE questions = {m['native_rope_questions']}, equal-distance frame-aligned RoPE questions = {m['aligned_rope_questions']}.",
        "",
        "## 2. Canonical `[TBD]` Fill Table (Section 3 of `paper.tex`)",
        "| Placeholder ID | Value | 95% Video Bootstrap CI | Notes |",
        "| :--- | :--- | :--- | :--- |",
        f"| `TBD_1a` (QA Evidence Mass Recall) | **{tbd['TBD_1a_qa_evidence_mass_recall_pct']['mean']:.2f}%** (±{tbd['TBD_1a_qa_evidence_mass_recall_pct']['std']:.2f}%) | "
        f"[{tbd['TBD_1a_qa_evidence_mass_recall_pct']['ci95'][0]:.2f}%, {tbd['TBD_1a_qa_evidence_mass_recall_pct']['ci95'][1]:.2f}%] | Primary GT-interval frames, `self_info` |",
        f"| `TBD_1b` (Pruned Low-Innovation Tokens) | **{tbd['TBD_1b_pruned_low_innovation_tokens_pct']['mean']:.2f}%** (±{tbd['TBD_1b_pruned_low_innovation_tokens_pct']['std']:.2f}% across 112 heads) | "
        f"[{tbd['TBD_1b_pruned_low_innovation_tokens_pct']['ci95'][0]:.2f}%, {tbd['TBD_1b_pruned_low_innovation_tokens_pct']['ci95'][1]:.2f}%] | All frames, layers, KV heads |",
        f"| `TBD_2a` (Inter-Head Spatial Mask IoU) | **{tbd['TBD_2a_inter_head_mask_iou_pct']['mean']:.2f}%** (±{tbd['TBD_2a_inter_head_mask_iou_pct']['std']:.2f}%) | "
        f"[{tbd['TBD_2a_inter_head_mask_iou_pct']['ci95'][0]:.2f}%, {tbd['TBD_2a_inter_head_mask_iou_pct']['ci95'][1]:.2f}%] | 6 unordered pairs across 28 layers |",
        f"| `TBD_2b` (Per-Head Retained Ratio Span) | **{tbd['TBD_2b_per_head_retained_ratio_span_pct']['min_head_mean']:.1f}%–{tbd['TBD_2b_per_head_retained_ratio_span_pct']['max_head_mean']:.1f}%** (P5–P95: {tbd['TBD_2b_per_head_retained_ratio_span_pct']['p05']:.1f}%–{tbd['TBD_2b_per_head_retained_ratio_span_pct']['p95']:.1f}%) | Mean intra-layer spread: {tbd['TBD_2b_per_head_retained_ratio_span_pct']['mean_intra_layer_spread_pct']:.1f}% | Across 112 KV heads |",
        f"| `TBD_3a` (Inter-Head Top-{tbd['TBD_3a_inter_head_topk_overlap_pct']['K']} Overlap) | **{tbd['TBD_3a_inter_head_topk_overlap_pct']['mean']:.2f}%** (±{tbd['TBD_3a_inter_head_topk_overlap_pct']['std']:.2f}%) | "
        f"[{tbd['TBD_3a_inter_head_topk_overlap_pct']['ci95'][0]:.2f}%, {tbd['TBD_3a_inter_head_topk_overlap_pct']['ci95'][1]:.2f}%] | Exact post-hoc QA frame attention |",
        f"| `TBD_3b` (Local Re-Activation Lift, Δt ≤ 60s) | **{tbd['TBD_3b_local_reactivation_lift_x']['lift']:.2f}×** (P_react={_fmt_pct(tbd['TBD_3b_local_reactivation_lift_x']['p_react'])}, P_mem={_fmt_pct(tbd['TBD_3b_local_reactivation_lift_x']['p_mem'])}) | "
        f"[{tbd['TBD_3b_local_reactivation_lift_x']['ci95'][0]:.2f}×, {tbd['TBD_3b_local_reactivation_lift_x']['ci95'][1]:.2f}×] | K={tbd['TBD_3b_local_reactivation_lift_x']['K']} hypergeometric baseline |",
        "",
        "## 3. Observation 1 — Intra-Frame Self-Information vs. Proxies",
        "### Matched-Budget Regime (Primary, GT Evidence Frames)",
        "| Proxy | Keep Ratio | QA Evidence Recall | Enrichment | Sink Leakage (Token) | Sink Leakage (Mass) | Sink Leakage (RGB) | Output Rel. Err |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pname, plabel in [("vnorm", "Value Norm ||v_i||"), ("prior", "Self-Attn Prior π_i"), ("self_info", "Self-Info ψ_i (Ours)")]:
        r = o1["matched_budget"][pname]
        lines.append(
            f"| {plabel} | {_fmt_pct(r['keep_ratio'])} | **{_fmt_pct(r['qa_recall'])}** | {_fmt_num(r['enrichment'], 2)}× | "
            f"{_fmt_pct(r['sink_leak_token'])} | {_fmt_pct(r['sink_leak_mass'])} | {_fmt_pct(r['sink_leak_rgb'])} | {_fmt_num(r['output_rel_err'], 3)} |"
        )
    lines.append(f"| Random Null (Analytical) | {_fmt_pct(o1['matched_budget']['self_info']['keep_ratio'])} | {_fmt_pct(o1['matched_budget']['random_null']['qa_recall'])} | 1.00× | — | — | — | — |")

    lines.extend([
        "",
        "### Native Mean Threshold Regime (GT Evidence Frames)",
        "| Proxy | Keep Ratio | QA Evidence Recall | Enrichment | Sink Leakage (Token) | Output Rel. Err |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pname, plabel in [("vnorm", "Value Norm ||v_i||"), ("prior", "Self-Attn Prior π_i"), ("self_info", "Self-Info ψ_i (Ours)")]:
        r = o1["native_mean_threshold"][pname]
        lines.append(
            f"| {plabel} | {_fmt_pct(r['keep_ratio'])} | {_fmt_pct(r['qa_recall'])} | {_fmt_num(r['enrichment'], 2)}× | "
            f"{_fmt_pct(r['sink_leak_token'])} | {_fmt_num(r['output_rel_err'], 3)} |"
        )
    lines.extend([
        "",
        f"- **Sink Value Collapse Diagnostic (Top-10% π tokens)**: Low-QA sink candidates mean relative Value deviation = "
        f"`{_fmt_num(o1['sink_value_collapse']['high_pi_low_qa_mean_rel_dev'], 3)}` vs. High-QA target candidates = "
        f"`{_fmt_num(o1['sink_value_collapse']['high_pi_high_qa_mean_rel_dev'], 3)}`.",
        f"- **Top-8 Audit Frames Secondary Check (`self_info` matched-budget)**: QA Recall = "
        f"`{_fmt_pct(o1['top8_audit_secondary']['matched_budget']['self_info']['qa_recall'])}` vs. `vnorm` "
        f"`{_fmt_pct(o1['top8_audit_secondary']['matched_budget']['vnorm']['qa_recall'])}`, Sink Leakage = "
        f"`{_fmt_pct(o1['top8_audit_secondary']['matched_budget']['self_info']['sink_leak_token'])}` vs. `prior` "
        f"`{_fmt_pct(o1['top8_audit_secondary']['matched_budget']['prior']['sink_leak_token'])}`.",
        "",
        "## 4. Observation 2 — Inter-Head Spatial Specialization & Layer-Shared Degradation",
        f"- **Layer-Union Coverage vs. Single-Head Coverage**: `{_fmt_pct(o2['layer_union_coverage'])}` vs. `{_fmt_pct(o2['single_head_mean_coverage'])}` "
        f"(Head-exclusive tokens = `{_fmt_pct(o2['head_exclusive_token_fraction'])}` of frame / `{_fmt_pct(o2['head_exclusive_of_union_fraction'])}` of union).",
        f"- **Layer-Shared Avg. Mask Degradation**: Sparse-head peak drop loss = `{_fmt_pct(o2['layer_shared_mask_degradation']['sparse_head_peak_drop_loss'])}`, "
        f"Low-innovation padding rate = `{_fmt_pct(o2['layer_shared_mask_degradation']['low_innovation_padding_rate'])}` "
        f"(mean normalized ψ/ψ̄ on padded tokens = `{_fmt_num(o2['layer_shared_mask_degradation']['low_innovation_padded_mean_norm_psi'], 3)}`).",
        f"- **Matched-Token Output Reconstruction Error (Prop. 4.1)**: Head-wise = `{_fmt_num(o2['layer_shared_mask_degradation']['headwise_output_rel_err'], 4)}` "
        f"vs. Layer-Shared = `{_fmt_num(o2['layer_shared_mask_degradation']['shared_output_rel_err'], 4)}`.",
        f"- **Pre-`o_proj` Value Scale Max/Min Ratio**: Raw = `{_fmt_num(o2['value_scale_max_min_ratio']['raw_pre_wo'], 2)}×` -> "
        f"`ω`-calibrated = `{_fmt_num(o2['value_scale_max_min_ratio']['omega_calibrated'], 2)}×`.",
        "",
        "## 5. Observation 3A — Temporal Head Specialization & Horizon Expansion",
        "| Top-K | Valid Qs | Exact Inter-Head Overlap | Exact Jaccard | vs. Shared | Summary Overlap | Random Base | Packed Frames (Min–Max Head) | Horizon Exp. (Min–Max) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for kk, rec in sorted(o3["by_K"].items(), key=lambda kv: int(kv[0])):
        pmn, pmx = rec["packed_frames_min_to_max"]
        emn, emx = rec["horizon_expansion_min_to_max"]
        lines.append(
            f"| {kk} | {rec['n_valid_questions']} | **{_fmt_pct(rec['inter_head_overlap'])}** | {_fmt_pct(rec['inter_head_jaccard'])} | "
            f"{_fmt_pct(rec['vs_shared_overlap'])} | {_fmt_pct(rec['summary_inter_head_overlap'])} | {_fmt_pct(rec['random_overlap_baseline'])} | "
            f"{_fmt_num(pmn, 1)}–{_fmt_num(pmx, 1)} | {_fmt_num(emn, 2)}×–{_fmt_num(emx, 2)}× |"
        )
    lines.extend([
        f"- **DiP-KV Summary Key vs. Exact Post-Hoc Frame Attention Spearman ρ**: `{_fmt_num(o3['summary_vs_exact_attn_rank_spearman'], 3)}` (±{_fmt_num(o3['summary_vs_exact_attn_rank_spearman_std'], 3)}).",
        "",
        f"## 6. Observation 3B — Temporal Re-Activation Locality (Primary K={o3['primary_reactivation_K']})",
        "| Time-Lag Bin Δt | Pairs | P_react | P_mem | Lift | 95% CI |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    for row in o3["reactivation_by_delta_t_bins"]:
        ci_s = f"[{_fmt_num(row['lift_ci95'][0], 2)}×, {_fmt_num(row['lift_ci95'][1], 2)}×]" if row["lift_ci95"][0] is not None else "N/A"
        lines.append(
            f"| {row['label']} | {row['count']:,} | {_fmt_pct(row['p_react'])} | {_fmt_pct(row['p_mem'])} | **{_fmt_num(row['lift'], 2)}×** | {ci_s} |"
        )
    se = o3["same_event_vs_topic_shift"]
    dfit = o3["exp_decay_fit"]
    lines.extend([
        "",
        f"- **Same-Event (gap ≤ 30s) vs. Topic Shift (gap > 120s)**: Lift = `{_fmt_num(se['same_event_lift'], 2)}×` (P_react={_fmt_pct(se['same_event_p_react'])}) "
        f"vs. `{_fmt_num(se['topic_shift_lift'], 2)}×` (P_react={_fmt_pct(se['topic_shift_p_react'])}).",
        f"- **Exponential Decay Fit (`P_inf + A * gamma^Δk`)**: `P_inf={_fmt_num(dfit['p_inf'], 4)}`, `A={_fmt_num(dfit['amplitude'], 4)}`, "
        f"`gamma_hat={_fmt_num(dfit['gamma_hat'], 4)}`, `R^2={_fmt_num(dfit['r2'], 4)}`.",
        "",
        "## 7. Per-Split Breakdown (`RVS-Ego` vs. `RVS-Movie`)",
        "| Split | Videos | Frames | Qs | TBD_1a Recall | TBD_1b Prune | TBD_2a IoU | TBD_3a Ov@16 | TBD_3b Lift (≤60s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sp_name, sp_sum in by_split.items():
        st = sp_sum["paper_tbd_fill"]
        sm = sp_sum["meta"]
        lines.append(
            f"| `{sp_name}` | {sm['n_videos']['total']} | {sm['n_frames_total']:,} | {sm['n_questions_total']:,} | "
            f"{_fmt_num(st['TBD_1a_qa_evidence_mass_recall_pct']['mean'], 2)}% | "
            f"{_fmt_num(st['TBD_1b_pruned_low_innovation_tokens_pct']['mean'], 2)}% | "
            f"{_fmt_num(st['TBD_2a_inter_head_mask_iou_pct']['mean'], 2)}% | "
            f"{_fmt_num(st['TBD_3a_inter_head_topk_overlap_pct']['mean'], 2)}% | "
            f"{_fmt_num(st['TBD_3b_local_reactivation_lift_x']['lift'], 2)}× |"
        )
    lines.extend([
        "",
        "## 8. Promoted Real-Data Showcase Assets",
        f"- `obs12`: {promoted.get('obs12', [])[:3]}",
        f"- `obs3_retrieval`: {promoted.get('obs3_retrieval', [])[:3]}",
        f"- `obs3_reactivation`: {promoted.get('obs3_reactivation', [])[:3]}",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ==============================================================================
# Publication-Grade Figure Renderers (3 Standalone PDFs + 300-DPI PNGs)
# ==============================================================================

def _draw_patch_overlay(
    ax: plt.Axes,
    rgb: np.ndarray,
    boxes: np.ndarray,
    score_196: np.ndarray,
    mask_196: np.ndarray | None,
    *,
    cmap_name: str = "inferno",
    dim_pruned: bool = True,
    alpha_heat: float = 0.52,
    border_color: str | None = None,
    title: str = "",
    subtitle: str = "",
    dropped_mask: np.ndarray | None = None,
    padded_mask: np.ndarray | None = None,
) -> None:
    """Render an RGB frame with aligned 14x14 bilinear patch-grid overlay via exact spatial.py boxes."""
    h_img, w_img = rgb.shape[:2]
    ax.imshow(rgb)

    # Normalize score robustly (5th to 99th percentile) for vivid visual contrast
    s = np.asarray(score_196, dtype=np.float64)
    lo = float(np.percentile(s, 5.0))
    hi = float(np.percentile(s, 99.0))
    norm_s = np.clip((s - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    cmap = MORANDI_CMAPS[cmap_name] if cmap_name in MORANDI_CMAPS else plt.get_cmap(cmap_name)

    for idx in range(len(boxes)):
        x0, y0, x1, y1 = boxes[idx]
        rx, ry = x0 * w_img, y0 * h_img
        rw, rh = (x1 - x0) * w_img, (y1 - y0) * h_img

        kept = True if mask_196 is None else bool(mask_196[idx])
        is_drop = False if dropped_mask is None else bool(dropped_mask[idx])
        is_pad = False if padded_mask is None else bool(padded_mask[idx])

        if is_pad:
            ax.add_patch(
                Rectangle((rx, ry), rw, rh, facecolor=PALETTE["terracotta"], edgecolor="#DEC0BC", alpha=0.46, linewidth=0.35)
            )
        elif kept:
            col = cmap(float(norm_s[idx]))
            ax.add_patch(
                Rectangle(
                    (rx, ry),
                    rw,
                    rh,
                    facecolor=col,
                    edgecolor=border_color if border_color else (1, 1, 1, 0.25),
                    alpha=alpha_heat * (0.38 + 0.62 * float(norm_s[idx])),
                    linewidth=0.35 if border_color is None else 0.55,
                )
            )
            if border_color:
                ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="none", edgecolor=border_color, alpha=0.80, linewidth=0.50))
        elif dim_pruned:
            ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="#2C3036", edgecolor="none", alpha=0.56))

        if is_drop:
            # Crisp Morandi terracotta 'x' marker on sparse-head tokens dropped by layer-shared averaging
            cx, cy = rx + 0.5 * rw, ry + 0.5 * rh
            ax.plot(cx, cy, marker="x", color="#D97C72", markersize=3.4, markeredgewidth=0.95)

    ax.set_xlim(0, w_img)
    ax.set_ylim(h_img, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(PALETTE["dark"])
        sp.set_linewidth(0.85)
    if title:
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=3.5)
    if subtitle:
        ax.text(
            0.03,
            0.04,
            subtitle,
            transform=ax.transAxes,
            fontsize=7.3,
            fontweight="bold",
            color="#F9F7F4",
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#35383D", edgecolor="none", alpha=0.82),
        )


def _cohort_tag(summary: dict[str, Any], *, sample_label: str | None = None) -> str:
    m = summary["meta"]
    if sample_label:
        return f"{sample_label} · {m['n_frames_total']:,} frames, {m['n_questions_total']:,} Qs"
    nv = m["n_videos"]
    if nv["ego"] >= 10 and nv["movie"] >= 22:
        return f"RVS Full Split ({nv['total']} videos, {m['n_questions_total']:,} Qs)"
    return f"RVS ({nv['ego']} Ego + {nv['movie']} Movie · {m['n_frames_total']:,} frames, {m['n_questions_total']:,} Qs)"


def plot_fig2a(
    out_dir: Path,
    summary: dict[str, Any],
    obs12_npz: Path | None,
    *,
    plots_dir: Path | None = None,
    sample_label: str | None = None,
) -> Path:
    """Render Figure 2(a): Intra-Frame Self-Information Suppresses Homogeneous Sinks."""
    configure_publication_style()
    fig = plt.figure(figsize=(9.0, 5.0))
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.22, 1.0], hspace=0.34,
        left=0.065, right=0.985, top=0.90, bottom=0.11,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.08)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.28)

    # Top row: 4 aligned 14x14 patch-grid overlays on real RVS frame f_t
    if obs12_npz is not None and obs12_npz.is_file():
        data = np.load(obs12_npz, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        rgb = data["rgb"]
        boxes = data["spatial_boxes"]
        h_vis = int(meta["head_for_obs1"])
        qa_a = data["qa_attn"][h_vis]
        vn = data["vnorm"][h_vis]
        pi = data["pi"][h_vis]
        psi = data["psi"][h_vis]
        m_self = data["mask_head"][h_vis].astype(bool)
        n_s = int(m_self.sum())
        m_vn = np.zeros_like(m_self)
        m_vn[np.argsort(-vn, kind="stable")[:n_s]] = True
        m_pi = np.zeros_like(m_self)
        m_pi[np.argsort(-pi, kind="stable")[:n_s]] = True

        # Matched-budget oracle QA contour (exact same top-n_s budget across all 4 cards)
        qa_top = np.zeros_like(m_self)
        qa_top[np.argsort(-qa_a, kind="stable")[:n_s]] = True
        keep_pct = 100.0 * n_s / len(m_self)

        panels = [
            (qa_a, qa_top, "qa", True, "#DFC2A0", r"Frame $f_t$ & Post-Hoc QA Target",
             f"L{meta['layer']} H{h_vis} · top-{keep_pct:.0f}% (t={meta['timestamp']:.0f}s)"),
            (vn, m_vn, "stone", True, "#C9C3BC", r"Value Norm $\|v_i\|_2$ Only",
             f"Recall {100*meta['obs1_rec_vnorm']:.1f}% · {keep_pct:.0f}% kept"),
            (pi, m_pi, "ochre", True, "#DEC3A0", r"Self-Attn Prior $\pi_i$ Only",
             f"Sink Leak {100*meta['obs1_leak_prior']:.1f}% · {keep_pct:.0f}% kept"),
            (psi, m_self, "blue", True, "#B3C9DA", r"Self-Info $\psi_i > \bar{\psi}$ (Ours)",
             f"Recall {100*meta['obs1_rec_self']:.1f}% · Leak {100*meta['obs1_leak_self']:.1f}%"),
        ]
        for col, (sc, mk, cm, dimp, bc, ttl, sub) in enumerate(panels):
            ax = fig.add_subplot(gs_top[0, col])
            _draw_patch_overlay(ax, rgb, boxes, sc, mk, cmap_name=cm, dim_pruned=dimp, border_color=bc, title=ttl, subtitle=sub)
    else:
        for col in range(4):
            ax = fig.add_subplot(gs_top[0, col])
            ax.text(0.5, 0.5, "No showcase frame", ha="center", va="center")
            ax.axis("off")

    # Bottom row: Left = QA Evidence Recall; Right = Uniform Sink Leakage (dataset-wide matched-budget)
    mb = summary["obs1_intra_frame"]["matched_budget"]
    proxies = ["vnorm", "prior", "self_info"]
    xlabels = [r"$\|v_i\|_2$" + "\n(V-Norm)", r"Prior $\pi_i$" + "\n(Log-MGF)", r"Self-Info $\psi_i$" + "\n(Ours)"]
    colors = [PALETTE["vnorm"], PALETTE["prior"], PALETTE["self_info"]]
    x = np.arange(len(proxies))

    # Left subplot: QA Evidence Recall (%)
    ax_l = fig.add_subplot(gs_bot[0, 0])
    vals_rec = [100.0 * (mb[p]["qa_recall"] or 0.0) for p in proxies]
    err_rec = [
        [
            max(0.0, 100.0 * ((mb[p]["qa_recall"] or 0.0) - (mb[p]["qa_recall_ci95"][0] or 0.0)))
            for p in proxies
        ],
        [
            max(0.0, 100.0 * ((mb[p]["qa_recall_ci95"][1] or 0.0) - (mb[p]["qa_recall"] or 0.0)))
            for p in proxies
        ],
    ]
    bars_l = ax_l.bar(x, vals_rec, width=0.50, color=colors, edgecolor=PALETTE["dark"], linewidth=0.9, zorder=3)
    ax_l.errorbar(x, vals_rec, yerr=err_rec, fmt="none", ecolor=PALETTE["dark"], elinewidth=1.1, capsize=3.5, zorder=4)
    rnd_pct = 100.0 * (mb["random_null"]["qa_recall"] or 0.0)
    ax_l.axhline(rnd_pct, color=PALETTE["null_line"], linestyle="--", linewidth=1.0, zorder=2, label=f"Random Null ({rnd_pct:.1f}%)")
    for b, v in zip(bars_l, vals_rec):
        ax_l.text(b.get_x() + b.get_width() / 2.0, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax_l.set_xticks(x, xlabels)
    ax_l.set_ylabel("QA Evidence Recall (%)")
    ax_l.set_title("QA Evidence Recall (Matched Budget)", fontsize=9.3)
    ax_l.set_ylim(0, min(105, max(vals_rec) * 1.32 + 6))
    ax_l.grid(axis="y", linestyle="--", color=PALETTE["grid"], alpha=0.8, zorder=0)
    ax_l.legend(loc="upper left", frameon=True, facecolor="#FAF8F5", framealpha=0.94, edgecolor=PALETTE["grid"], fontsize=7.6)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    # Right subplot: Uniform Sink Leakage (%)
    ax_r = fig.add_subplot(gs_bot[0, 1])
    vals_lk = [100.0 * (mb[p]["sink_leak_token"] or 0.0) for p in proxies]
    err_lk = [
        [
            max(0.0, 100.0 * ((mb[p]["sink_leak_token"] or 0.0) - (mb[p]["sink_leak_token_ci95"][0] or 0.0)))
            for p in proxies
        ],
        [
            max(0.0, 100.0 * ((mb[p]["sink_leak_token_ci95"][1] or 0.0) - (mb[p]["sink_leak_token"] or 0.0)))
            for p in proxies
        ],
    ]
    bars_r = ax_r.bar(x, vals_lk, width=0.50, color=colors, edgecolor=PALETTE["dark"], linewidth=0.9, zorder=3)
    ax_r.errorbar(x, vals_lk, yerr=err_lk, fmt="none", ecolor=PALETTE["dark"], elinewidth=1.1, capsize=3.5, zorder=4)
    for b, v in zip(bars_r, vals_lk):
        ax_r.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax_r.set_xticks(x, xlabels)
    ax_r.set_ylabel("Uniform Sink Leakage (%)")
    ax_r.set_title("Zero-Innovation Sink Leakage (Lower is Better)", fontsize=9.3)
    ax_r.set_ylim(0, max(vals_lk) * 1.32 + 5)
    ax_r.grid(axis="y", linestyle="--", color=PALETTE["grid"], alpha=0.8, zorder=0)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    prune_pct = summary["paper_tbd_fill"]["TBD_1b_pruned_low_innovation_tokens_pct"]["mean"]
    fig.suptitle(
        f"(a) Intra-Frame Self-Information Suppresses Homogeneous Sinks "
        f"({_cohort_tag(summary, sample_label=sample_label)} · Prunes {prune_pct:.1f}%)",
        fontsize=10.1, fontweight="bold", y=0.968,
    )

    plots_dir = plots_dir if plots_dir is not None else (out_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = plots_dir / "fig2a_intra_frame_self_info.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(pdf_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def plot_fig2b(
    out_dir: Path,
    summary: dict[str, Any],
    obs12_npz: Path | None,
    *,
    plots_dir: Path | None = None,
    sample_label: str | None = None,
) -> Path:
    """Render Figure 2(b): Visual Functional Specialization Across Intra-Layer KV Heads."""
    configure_publication_style()
    fig = plt.figure(figsize=(9.0, 5.1))
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.20, 1.05], hspace=0.35,
        left=0.06, right=0.985, top=0.90, bottom=0.10,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.08)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.0, 1.15], wspace=0.36)

    showcase_ratios = None
    showcase_layer = None
    if obs12_npz is not None and obs12_npz.is_file():
        data = np.load(obs12_npz, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        rgb = data["rgb"]
        boxes = data["spatial_boxes"]
        psi_h = data["psi"]                # [4, 196]
        psi_sh = data["psi_shared"]        # [196]
        m_h = data["mask_head"].astype(bool)   # [4, 196]
        m_sh = data["mask_shared"].astype(bool)
        ratios = data["keep_ratios"]
        showcase_ratios = ratios
        showcase_layer = int(meta["layer"])

        # Sort 4 heads from sparsest to broadest; display 3 most distinct (sparsest, middle, broadest) + Layer-Shared
        order_h = np.argsort(ratios)
        pick3 = [int(order_h[0]), int(order_h[1]), int(order_h[3])]
        h_cmaps = ["blue", "lavender", "ochre"]
        h_borders = ["#B3C9DA", "#CCC3DB", "#E1C8A8"]
        h_roles = ["Compact Head", "Mid-Sparsity", "Broad Layout"]

        for col, (hi, cm, bc, role) in enumerate(zip(pick3, h_cmaps, h_borders, h_roles)):
            ax = fig.add_subplot(gs_top[0, col])
            _draw_patch_overlay(
                ax, rgb, boxes, psi_h[hi], m_h[hi],
                cmap_name=cm, dim_pruned=True, border_color=bc,
                title=f"KV Head {hi} ({role})",
                subtitle=f"L{showcase_layer} · {100*ratios[hi]:.1f}% kept",
            )

        # Card 4: Layer-Shared Avg. Mask highlighting dropped sparse-head tokens (x) & padded tokens (terracotta tint)
        h_sparse = int(order_h[0])
        dropped = m_h[h_sparse] & (~m_sh)
        padded = m_sh & (~m_h[h_sparse])
        ax_sh = fig.add_subplot(gs_top[0, 3])
        _draw_patch_overlay(
            ax_sh, rgb, boxes, psi_sh, m_sh,
            cmap_name="stone", dim_pruned=True, alpha_heat=0.38,
            title="Layer-Shared Avg. Mask",
            subtitle=f"Drops {100*meta['drop_loss']:.0f}% H{h_sparse} mass",
            dropped_mask=dropped,
            padded_mask=padded,
        )
    else:
        for col in range(4):
            ax = fig.add_subplot(gs_top[0, col])
            ax.text(0.5, 0.5, "No showcase frame", ha="center", va="center")
            ax.axis("off")

    o2 = summary["obs2_head_specialization"]

    # Bottom-Left: 4x4 Inter-Head Mask IoU Matrix (dataset-wide mean across all frames & layers)
    ax_iou = fig.add_subplot(gs_bot[0, 0])
    iou_mat = np.asarray(o2["iou_matrix_4x4_mean"], dtype=np.float64)
    im = ax_iou.imshow(iou_mat, cmap=MORANDI_CMAPS["iou"], vmin=0.0, vmax=1.0, aspect="auto")
    for r in range(4):
        for c in range(4):
            val = iou_mat[r, c]
            txt_col = "#F9F7F4" if val > 0.58 else PALETTE["dark"]
            ax_iou.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=txt_col)
    ax_iou.set_xticks(range(4), [f"H{i}" for i in range(4)])
    ax_iou.set_yticks(range(4), [f"H{i}" for i in range(4)])
    ax_iou.set_title("Inter-Head Spatial Mask IoU (Mean)", fontsize=9.3)
    cbar = fig.colorbar(im, ax=ax_iou, fraction=0.048, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5)

    # Bottom-Right: Nucleus Size |I_s^+| / N bar chart (showcase layer mean vs. showcase frame)
    ax_bar = fig.add_subplot(gs_bot[0, 1])
    keep_28x4 = np.asarray(o2["per_head_mean_keep_ratio_28x4"], dtype=np.float64)
    l_ref = showcase_layer if showcase_layer is not None else int(np.argmax(keep_28x4.max(axis=1) - keep_28x4.min(axis=1)))
    layer_means = 100.0 * keep_28x4[l_ref]
    x = np.arange(4)
    bar_cols = MORANDI_HEAD_BARS
    w = 0.35
    b1 = ax_bar.bar(x - w / 2, layer_means, width=w, color=bar_cols, edgecolor=PALETTE["dark"], linewidth=0.85,
                    label=f"Layer {l_ref} Mean", zorder=3)
    max_bar = float(layer_means.max())
    if showcase_ratios is not None:
        sc_vals = 100.0 * showcase_ratios
        b2 = ax_bar.bar(x + w / 2, sc_vals, width=w, color=bar_cols, edgecolor=PALETTE["dark"], linewidth=0.85,
                        alpha=0.45, hatch="//", label=r"Showcase Frame $f_t$", zorder=3)
        max_bar = max(max_bar, float(sc_vals.max()))
        for bi, v in zip(b2, sc_vals):
            ax_bar.text(bi.get_x() + bi.get_width() / 2.0, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#5C5955")
    for bi, v in zip(b1, layer_means):
        ax_bar.text(bi.get_x() + bi.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Reference span band across all 112 heads
    span = summary["paper_tbd_fill"]["TBD_2b_per_head_retained_ratio_span_pct"]
    ax_bar.axhspan(span["p05"], span["p95"], color=PALETTE["grid"], alpha=0.35, zorder=1,
                   label=f"112 Heads P5–P95 ({span['p05']:.0f}–{span['p95']:.0f}%)")
    ax_bar.set_xticks(x, [f"KV Head {i}" for i in range(4)])
    ax_bar.set_ylabel(r"Nucleus Size $|\mathcal{I}_s^+|/N$ (%)")
    ax_bar.set_title("Per-Head Spatial Sparsity Heterogeneity", fontsize=9.3)
    ax_bar.set_ylim(0, max(max_bar, span["max_head_mean"]) * 1.44 + 8)
    ax_bar.grid(axis="y", linestyle="--", color=PALETTE["grid"], alpha=0.8, zorder=0)
    ax_bar.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FAF8F5", framealpha=0.94, edgecolor=PALETTE["grid"], fontsize=6.8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    mean_iou_pct = summary["paper_tbd_fill"]["TBD_2a_inter_head_mask_iou_pct"]["mean"]
    prefix_b = f"[{sample_label}] " if sample_label else ""
    fig.suptitle(
        f"(b) {prefix_b}Intra-Layer KV Heads Specialize Spatially (Mean Pairwise IoU = {mean_iou_pct:.1f}%, "
        f"Head Keep Ratios {span['min_head_mean']:.0f}%–{span['max_head_mean']:.0f}%)",
        fontsize=10.1, fontweight="bold", y=0.968,
    )

    plots_dir = plots_dir if plots_dir is not None else (out_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = plots_dir / "fig2b_head_spatial_specialization.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(pdf_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def plot_fig2c(
    out_dir: Path,
    summary: dict[str, Any],
    ret_json: Path | None,
    react_json: Path | None,
    *,
    plots_dir: Path | None = None,
    sample_label: str | None = None,
) -> Path:
    """Render Figure 2(c): Head-Specific Temporal Retrieval & Local Re-Activation Locality."""
    configure_publication_style()
    fig = plt.figure(figsize=(8.9, 5.65))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[1.02, 1.15], hspace=0.62, wspace=0.26,
        left=0.08, right=0.91, top=0.90, bottom=0.10,
    )

    # ---------- Top Panel: Per-Head Historical Frame Selection Matrix + Equal-Budget Packed Counts ----------
    ax_top = fig.add_subplot(gs[0, :])
    if ret_json is not None and ret_json.is_file():
        rdat = json.loads(ret_json.read_text(encoding="utf-8"))
        t_m = int(rdat["t_m"])
        f_alive = int(rdat["f_alive"])
        r_cnt = int(rdat["recent_frames"])
        shared_set = set(rdat["shared_topk"])
        head_packed = [set(lst) for lst in rdat["head_packed_frames"]]
        head_topk = [set(lst) for lst in rdat["head_topk"]]
        packed_counts = rdat["head_packed_counts"]

        # Build 5 x t_m categorical matrix:
        # 0=Unselected, 1=Shared Top-K, 2=Head Selected (in Shared), 3=Head Exclusive (packed/top-K), 4=Recent Protected
        mat = np.zeros((5, t_m), dtype=np.uint8)
        for fid in shared_set:
            if fid < f_alive:
                mat[0, fid] = 1
        for h in range(4):
            for fid in head_packed[h]:
                if fid < f_alive:
                    mat[1 + h, fid] = 2 if fid in shared_set else 3
        mat[:, f_alive:t_m] = 4

        cmap_top = ListedColormap([
            PALETTE["light_bg"],
            PALETTE["shared"],
            PALETTE["self_info"],
            PALETTE["prior"],
            PALETTE["mist_blue"],
        ])
        ax_top.imshow(mat, cmap=cmap_top, vmin=-0.5, vmax=4.5, aspect="auto", interpolation="nearest")
        ax_top.axhline(0.5, color=PALETTE["dark"], linewidth=1.0)
        for r_line in (1.5, 2.5, 3.5):
            ax_top.axhline(r_line, color="#FAF8F5", linewidth=0.6)
        ax_top.axvline(f_alive - 0.5, color="#52728A", linestyle="--", linewidth=0.9)

        ax_top.set_yticks(range(5), ["Shared", "KV H0", "KV H1", "KV H2", "KV H3"])
        ax_top.set_xlabel(f"Causally Arrived Video Frames ($f_1 \\dots f_{{{t_m}}}$, Protected Recent $R={r_cnt}$)")
        ax_top.set_title(
            f"Head-Specific Historical Selection & Equal-Token-Budget Horizon Packing "
            f"(L{rdat['layer']}, Top-{rdat['K']} Overlap = {100*rdat['inter_head_overlap']:.1f}%)",
            fontsize=9.3,
        )
        # Right-margin exact packed frame counts under equal surviving-token budget B_hist
        base_hist = int(rdat["K"]) - r_cnt
        right_labels = [f"{base_hist} hist."] + [f"{c} hist." for c in packed_counts]
        for row_i, lbl in enumerate(right_labels):
            col_txt = PALETTE["dark"] if row_i == 0 else (PALETTE["self_info"] if packed_counts[row_i - 1] == max(packed_counts) else PALETTE["shared"])
            ax_top.text(
                1.012, row_i, lbl,
                transform=ax_top.get_yaxis_transform(),
                va="center", ha="left", fontsize=8.0, fontweight="bold", color=col_txt,
            )
        ax_top.legend(
            handles=[
                Patch(facecolor=PALETTE["shared"], label="Shared Top-K"),
                Patch(facecolor=PALETTE["self_info"], label="Head & Shared"),
                Patch(facecolor=PALETTE["prior"], label="Head-Specific Packed"),
                Patch(facecolor=PALETTE["mist_blue"], label="Recent Protected"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4, frameon=False, fontsize=7.8,
        )
    else:
        ax_top.text(0.5, 0.5, "No retrieval showcase", ha="center", va="center")

    # ---------- Bottom-Left: Multi-Query Activation Raster (q1..q3 local vs q4 topic shift) ----------
    ax_bl = fig.add_subplot(gs[1, 0])
    if react_json is not None and react_json.is_file():
        tdat = json.loads(react_json.read_text(encoding="utf-8"))
        act = np.asarray(tdat["activation_matrix"], dtype=np.uint8)  # [4, T_show]
        qs = tdat["questions"]
        t_show = act.shape[1]

        # Color re-activated frames (active in >=2 of q1..q3) teal-blue, q4 topic-shift frames vermilion
        col_mat = np.zeros_like(act, dtype=np.uint8)
        local_freq = act[:3].sum(axis=0)
        for r in range(3):
            col_mat[r] = np.where((act[r] > 0) & (local_freq >= 2), 2, np.where(act[r] > 0, 1, 0))
        col_mat[3] = np.where((act[3] > 0) & (local_freq >= 1), 2, np.where(act[3] > 0, 3, 0))
        # Mark future non-causal frames after each question's f_alive in light gray
        for r, qinfo in enumerate(qs):
            fa = int(qinfo["f_alive"])
            if fa < t_show:
                col_mat[r, fa:] = 4

        cmap_bl = ListedColormap([
            PALETTE["light_bg"],
            PALETTE["mist_blue"],
            PALETTE["self_info"],
            PALETTE["terracotta"],
            PALETTE["future_bg"],
        ])
        ax_bl.imshow(col_mat, cmap=cmap_bl, vmin=-0.5, vmax=4.5, aspect="auto", interpolation="nearest")
        ax_bl.axhline(2.5, color=PALETTE["terracotta"], linestyle="--", linewidth=1.1)
        t0 = qs[0]["end_time"]
        ylabels = [
            f"$q_{i+1}$ (+{qs[i]['end_time'] - t0:.0f}s)" if i > 0 else "$q_1$ (0s)"
            for i in range(4)
        ]
        ax_bl.set_yticks(range(4), ylabels)
        ax_bl.set_xlabel("Historical Frame Index")
        ax_bl.set_title(
            f"Multi-Query Activation Raster (L{tdat['layer']} H{tdat['head']})\n"
            f"Local $q_1$-$q_3$ vs. Topic Shift $q_4$",
            fontsize=8.8,
        )
        ax_bl.legend(
            handles=[
                Patch(facecolor=PALETTE["self_info"], label="Re-Activated"),
                Patch(facecolor=PALETTE["terracotta"], label="New Topic ($q_4$)"),
                Patch(facecolor=PALETTE["future_bg"], label="Future (Causal)"),
            ],
            loc="lower right", frameon=True, facecolor="#FAF8F5", framealpha=0.94, edgecolor=PALETTE["grid"], fontsize=6.7,
        )
    else:
        ax_bl.text(0.5, 0.5, "No reactivation raster", ha="center", va="center")

    # ---------- Bottom-Right: Empirical Re-Activation Probability vs. Query Lag Δk + Decay Fit ----------
    ax_br = fig.add_subplot(gs[1, 1])
    o3 = summary["obs3_temporal_retrieval"]
    dk_rows = o3["reactivation_by_delta_k"]
    xs = np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.float64)
    ys = np.array([100.0 * (r["p_react"] or 0.0) for r in dk_rows], dtype=np.float64)
    lo = np.array([100.0 * (r["p_react_ci95"][0] or r["p_react"] or 0.0) for r in dk_rows], dtype=np.float64)
    hi = np.array([100.0 * (r["p_react_ci95"][1] or r["p_react"] or 0.0) for r in dk_rows], dtype=np.float64)
    p_mem_mean = float(np.mean([100.0 * (r["p_mem"] or 0.0) for r in dk_rows]))

    # Empirical curve + 95% bootstrap CI band
    ax_br.fill_between(xs, lo, hi, color=PALETTE["self_info"], alpha=0.22, zorder=2)
    ax_br.plot(xs, ys, marker="o", markersize=4.5, linewidth=1.8, color=PALETTE["self_info"],
               label="Empirical Re-Act. (95% CI)", zorder=4)

    # Exponential decay fit curve
    dfit = o3["exp_decay_fit"]
    if dfit["gamma_hat"] is not None:
        x_smooth = np.linspace(1.0, 7.0, 120)
        y_fit = 100.0 * (dfit["p_inf"] + dfit["amplitude"] * np.power(dfit["gamma_hat"], x_smooth))
        ax_br.plot(x_smooth, y_fit, linestyle="-.", linewidth=1.5, color=PALETTE["terracotta"],
                   label=rf"Decay $\propto \gamma^{{\Delta k}}$ ($\hat{{\gamma}}={dfit['gamma_hat']:.2f}$)", zorder=3)

    # Baselines: Memoryless null & No-Decay Lock
    ax_br.axhline(p_mem_mean, color=PALETTE["null_line"], linestyle="--", linewidth=1.1,
                  label=f"Memoryless Null ({p_mem_mean:.1f}%)", zorder=2)
    ax_br.axhline(ys[0], color=PALETTE["vnorm"], linestyle=":", linewidth=1.0, label="No Decay (Lock)", zorder=1)

    ax_br.set_xticks(xs, DK_LABELS)
    ax_br.set_xlabel(r"Query Step Lag $\Delta k$")
    ax_br.set_ylabel("Re-Activation Prob. (%)")
    lift_x = summary["paper_tbd_fill"]["TBD_3b_local_reactivation_lift_x"]["lift"]
    ax_br.set_title(f"Short-Term Locality & Decay (Lift {lift_x:.1f}× at $\\Delta t \\leq 60$s)", fontsize=8.8)
    ax_br.set_ylim(0, max(float(hi.max()), ys[0]) * 1.15 + 6)
    ax_br.grid(True, linestyle="--", color=PALETTE["grid"], alpha=0.8, zorder=0)
    ax_br.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), frameon=True, facecolor="#FAF8F5", framealpha=0.94, edgecolor=PALETTE["grid"], fontsize=6.9)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["right"].set_visible(False)

    ov16 = summary["paper_tbd_fill"]["TBD_3a_inter_head_topk_overlap_pct"]["mean"]
    prefix_c = f"[{sample_label}] " if sample_label else ""
    fig.suptitle(
        f"(c) {prefix_c}Head Specialization Extends Temporally (Top-16 Overlap = {ov16:.1f}%) "
        f"with Smooth Re-Activation Decay",
        fontsize=10.1, fontweight="bold", y=0.975,
    )

    plots_dir = plots_dir if plots_dir is not None else (out_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = plots_dir / "fig2c_head_temporal_retrieval.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(pdf_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--top-m-showcases", type=int, default=5)
    p.add_argument("--obs12-rank", type=int, default=1, help="1-based rank of obs12 showcase candidate to plot")
    p.add_argument("--obs3-ret-rank", type=int, default=1, help="1-based rank of obs3 retrieval candidate to plot")
    p.add_argument("--obs3-react-rank", type=int, default=1, help="1-based rank of obs3 reactivation candidate to plot")
    p.add_argument(
        "--per-sample",
        action="store_true",
        help="Also export standalone 3 PDFs for every individual video under plots/per_sample/<sample>/",
    )
    p.add_argument(
        "--sample-ids",
        nargs="+",
        default=None,
        help="Optional subset of sample tags (e.g. ego_0 movie_0 or ego:0) when exporting per-sample PDFs",
    )
    return p.parse_args()


def export_per_sample_plots(
    out_dir: Path,
    videos: list[dict[str, Any]],
    filter_ids: list[str] | None = None,
) -> dict[str, list[str]]:
    """Export standalone (fig2a, fig2b, fig2c) PDFs for each individual video using its own data & showcases."""
    allowed = None
    if filter_ids:
        allowed = {s.replace(":", "_") for s in filter_ids}
    exported: dict[str, list[str]] = {}
    for v in videos:
        sid = str(v["sample_id"])
        tag = sid.replace(":", "_")
        if allowed is not None and tag not in allowed:
            continue
        s_summary = aggregate_videos([v])
        refs = v.get("showcase_refs") or {}
        obs12_p = (out_dir / refs["obs12"]["path"]) if refs.get("obs12") else None
        ret_p = (out_dir / refs["obs3_retrieval"]["path"]) if refs.get("obs3_retrieval") else None
        react_p = (out_dir / refs["obs3_reactivation"]["path"]) if refs.get("obs3_reactivation") else None
        if obs12_p is not None and not obs12_p.is_file():
            obs12_p = None
        if ret_p is not None and not ret_p.is_file():
            ret_p = None
        if react_p is not None and not react_p.is_file():
            react_p = None

        p_dir = out_dir / "plots" / "per_sample" / tag
        p_dir.mkdir(parents=True, exist_ok=True)
        (p_dir / "summary_metrics.json").write_text(json.dumps(s_summary, indent=2), encoding="utf-8")
        lbl = f"{sid} ({str(v.get('video_id', ''))[:10]})"
        pa = plot_fig2a(out_dir, s_summary, obs12_p, plots_dir=p_dir, sample_label=lbl)
        pb = plot_fig2b(out_dir, s_summary, obs12_p, plots_dir=p_dir, sample_label=lbl)
        pc = plot_fig2c(out_dir, s_summary, ret_p, react_p, plots_dir=p_dir, sample_label=lbl)
        exported[sid] = [str(pa), str(pb), str(pc)]
    return exported


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    pv_dir = out_dir / "per_video"
    json_files = sorted(pv_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No per-video JSONs found in {pv_dir}")

    videos = [json.loads(p.read_text(encoding="utf-8")) for p in json_files]
    print(f"Loaded {len(videos)} per-video observation files from {pv_dir}")

    summary_all = aggregate_videos(videos)
    by_split = {}
    for sp in ("ego", "movie"):
        sub = [v for v in videos if v["split"] == sp]
        if sub:
            by_split[sp] = aggregate_videos(sub)
    summary_all["by_split"] = by_split

    promoted = select_and_promote_showcases(out_dir, videos, top_m=args.top_m_showcases)
    summary_all["promoted_showcases"] = promoted

    metrics_path = out_dir / "summary_metrics.json"
    metrics_path.write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
    print(f"Wrote {metrics_path}")

    table_path = out_dir / "summary_table.md"
    write_summary_markdown(table_path, summary_all, by_split, promoted)
    print(f"Wrote {table_path}")

    sc_dir = out_dir / "showcase_candidates"
    obs12_p = sc_dir / f"obs12_candidate_{args.obs12_rank}.npz"
    ret_p = sc_dir / f"obs3_retrieval_{args.obs3_ret_rank}.json"
    react_p = sc_dir / f"obs3_reactivation_{args.obs3_react_rank}.json"

    pdf_a = plot_fig2a(out_dir, summary_all, obs12_p if obs12_p.is_file() else None)
    pdf_b = plot_fig2b(out_dir, summary_all, obs12_p if obs12_p.is_file() else None)
    pdf_c = plot_fig2c(
        out_dir,
        summary_all,
        ret_p if ret_p.is_file() else None,
        react_p if react_p.is_file() else None,
    )
    print("Exported Aggregated PDFs:")
    for p in (pdf_a, pdf_b, pdf_c):
        print(f"  - {p}")

    if args.per_sample:
        per_s = export_per_sample_plots(out_dir, videos, args.sample_ids)
        print(f"Exported per-sample PDFs for {len(per_s)} samples:")
        for sid, paths in per_s.items():
            print(f"  [{sid}] -> {Path(paths[0]).parent}")


if __name__ == "__main__":
    main()
