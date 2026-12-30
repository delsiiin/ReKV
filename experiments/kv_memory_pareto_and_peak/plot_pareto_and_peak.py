#!/usr/bin/env python3
"""Render the publication-grade two-panel Matplotlib figure (`llava_ov_7b` on `rvs_ego`):
  (a) Left subplot:  Reference-style scatter Pareto plot (4-sided box, prominent star for Ours,
                     black-outlined filled circles for baselines, direct serif labels, and
                     dual perpendicular gradient green directional block arrows).
  (b) Right subplot: Partitioned (piecewise-magnified) Y-axis expanding the 14.5-20.5 GiB
                     concentrated GPU regime while simultaneously displaying the upper
                     20.5-75 GiB regime AND the offloaded CPU KV RAM usage (`GPU + CPU RAM`)
                     for CPU-offloading methods (`ReKV`, `StreamKV`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import matplotlib.pyplot as plt
from matplotlib.scale import FuncScale
import matplotlib.ticker as mticker
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.kv_memory_pareto_and_peak.methods_spec import METHOD_STYLES

ARROW_GREEN_CMAP = LinearSegmentedColormap.from_list(
    "ref_green_arrow",
    ["#FFFFFF", "#DDF2B2", "#97D12B", "#5BA800"],
)


def configure_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.05,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def _bold_ticks(ax: plt.Axes) -> None:
    for lbl in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        lbl.set_fontweight("bold")


def _style_box_grid(ax: plt.Axes) -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#111111")
        ax.spines[side].set_linewidth(1.05)
    ax.grid(True, which="major", linestyle="--", linewidth=0.65, color="#D4D4D4", alpha=0.85)
    ax.set_axisbelow(True)


def _draw_gradient_block_arrow(
    ax: plt.Axes,
    *,
    direction: str,
    bbox_axes: tuple[float, float, float, float],
    label: str,
) -> None:
    """Draw a smooth white-to-green gradient block arrow in axes-fraction coordinates."""
    x0, y0, x1, y1 = bbox_axes
    w = x1 - x0
    h = y1 - y0

    if direction == "up":
        cx = 0.5 * (x0 + x1)
        shaft_half = 0.27 * w
        head_y = y0 + 0.68 * h
        verts = np.array([
            [cx - shaft_half, y0],
            [cx + shaft_half, y0],
            [cx + shaft_half, head_y],
            [x1, head_y],
            [cx, y1],
            [x0, head_y],
            [cx - shaft_half, head_y],
        ])
        grad = np.linspace(0.0, 1.0, 256).reshape(256, 1)
        grad = np.repeat(grad, 32, axis=1)
        origin = "lower"
    elif direction == "left":
        cy = 0.5 * (y0 + y1)
        shaft_half = 0.26 * h
        head_x = x0 + 0.22 * w
        verts = np.array([
            [x1, cy - shaft_half],
            [x1, cy + shaft_half],
            [head_x, cy + shaft_half],
            [head_x, y1],
            [x0, cy],
            [head_x, y0],
            [head_x, cy - shaft_half],
        ])
        grad = np.linspace(1.0, 0.0, 256).reshape(1, 256)
        grad = np.repeat(grad, 32, axis=0)
        origin = "lower"
    else:
        raise ValueError(f"Unsupported arrow direction: {direction}")

    poly = Polygon(
        verts,
        closed=True,
        facecolor="none",
        edgecolor="#1A1A1A",
        linewidth=0.8,
        transform=ax.transAxes,
        zorder=6,
    )
    im = ax.imshow(
        grad,
        cmap=ARROW_GREEN_CMAP,
        vmin=0.0,
        vmax=1.0,
        extent=(x0, x1, y0, y1),
        origin=origin,
        aspect="auto",
        interpolation="bicubic",
        transform=ax.transAxes,
        zorder=5,
        clip_on=True,
    )
    im.set_clip_path(poly)
    ax.add_patch(poly)

    if direction == "up":
        ax.text(
            x1 + 0.008,
            y0 + 0.40 * h,
            label,
            transform=ax.transAxes,
            rotation=90,
            ha="left",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color="#58A600",
            zorder=7,
        )
    else:
        ax.text(
            x0 + 0.56 * w,
            y0 + 0.78 * h,
            label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
            color="#58A600",
            zorder=7,
        )


def _fmt_kv_gib(val: float) -> str:
    return f"{val:.2f} GiB"


def _plot_pareto_panel(
    ax: plt.Axes,
    pareto_data: dict[str, Any],
    *,
    show_pending_kv_guides: bool = False,
    suprkv_pareto_profiles: list[str] | None = None,
) -> None:
    """Plot Subplot (a) following the uploaded ThinKV scatter style."""
    raw_entries: list[dict[str, Any]] = pareto_data.get("entries") or []
    if suprkv_pareto_profiles and "all" not in suprkv_pareto_profiles:
        allowed_suprkv = set(suprkv_pareto_profiles)
        entries = [
            e for e in raw_entries
            if e.get("method") != "suprkv" or e.get("id") in allowed_suprkv
        ]
    else:
        entries = raw_entries
    measured = [
        e for e in entries
        if e.get("status") == "measured"
        and e.get("kv_gib_per_hour") is not None
        and e.get("accuracy_pct") is not None
    ]
    oom_entries = [
        e for e in entries
        if e.get("status") == "oom" and e.get("kv_gib_per_hour") is not None
    ]
    pending = [
        e for e in entries
        if e.get("status") not in ("measured", "oom") and e.get("kv_gib_per_hour") is not None
    ]

    ax.set_xscale("log")
    ax.minorticks_off()
    _style_box_grid(ax)

    all_x = [
        float(e["kv_gib_per_hour"])
        for e in (measured + oom_entries + (pending if show_pending_kv_guides else []))
        if e.get("kv_gib_per_hour")
    ]
    xmin = min(min(all_x) * 0.36, 0.075) if all_x else 0.075
    xmax = max(all_x) * 1.95 if all_x else 36.0
    ax.set_xlim(xmin, xmax)

    if measured:
        ys = [float(e["accuracy_pct"]) for e in measured]
        y_min_val, y_max_val = min(ys), max(ys)
        y_span = max(y_max_val - y_min_val, 4.0)
        if y_span > 12.0:
            ylo = max(0.0, y_min_val - y_span * 0.30)
            yhi = y_max_val + y_span * 0.28
        else:
            ylo = y_min_val - y_span * 0.62
            yhi = y_max_val + y_span * 0.44
        ax.set_ylim(ylo, yhi)
    else:
        ax.set_ylim(44.0, 61.5)

    # Connect SuPr-KV multi-budget curve if >= 2 budgets have RVS-ego accuracy
    supr_measured = sorted(
        [e for e in measured if e.get("method") == "suprkv"],
        key=lambda e: float(e["kv_gib_per_hour"]),
    )
    if len(supr_measured) >= 2:
        st = METHOD_STYLES["suprkv"]
        ax.plot(
            [float(e["kv_gib_per_hour"]) for e in supr_measured],
            [float(e["accuracy_pct"]) for e in supr_measured],
            color=st["color"],
            linestyle="-",
            linewidth=2.0,
            alpha=0.88,
            zorder=7,
        )

    # Plot points with marker shapes strictly aligned with METHOD_STYLES / top legend
    marker_size_by_shape: dict[str, float] = {
        "*": 300.0,
        "s": 125.0,
        "^": 155.0,
        "v": 155.0,
        "p": 165.0,
        "P": 160.0,
        "D": 135.0,
        "X": 150.0,
        "o": 145.0,
    }
    label_offsets_by_id: dict[str, tuple[float, float, str, str]] = {
        "infinipot": (36, -1, "center", "center"),
        "livevlm": (10, 8, "center", "bottom"),
        "streamingtom": (12, -10, "center", "top"),
        "streamkv": (-34, 1, "center", "center"),
        "rekv": (-3, 8, "center", "bottom"),
        "mukv": (-34, -2, "center", "center"),
        "hermes": (-6, 14, "right", "bottom"),
        "native": (-12, -10, "center", "top"),
    }
    supr_idx_map = {e["id"]: i for i, e in enumerate(supr_measured)}
    for e in sorted(measured, key=lambda item: float(item["kv_gib_per_hour"])):
        st = METHOD_STYLES[e["style_key"]]
        x = float(e["kv_gib_per_hour"])
        y = float(e["accuracy_pct"])
        kv_sub = f"({_fmt_kv_gib(x)})"
        is_ours = e["method"] == "suprkv"
        m_shape = st["marker"]

        if is_ours:
            ax.scatter(
                [x],
                [y],
                s=300 if len(supr_measured) == 1 else 235,
                color=st["color"],
                marker=m_shape,
                edgecolors="#111111",
                linewidths=1.05,
                zorder=10,
            )
            if len(supr_measured) == 1:
                ax.annotate(
                    f"SuPr-KV (Ours)\n{kv_sub}",
                    xy=(x, y),
                    xytext=(4, -12),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=9.1,
                    fontweight="bold",
                    color="#000000",
                    linespacing=1.12,
                    zorder=11,
                )
            else:
                s_idx = supr_idx_map[e["id"]]
                short_b = e.get("short_budget") or ""
                if len(supr_measured) == 2:
                    if s_idx == 0:
                        dx_b, dy_b, ha_b, va_b = (-14, 7, "center", "bottom")
                    else:
                        dx_b, dy_b, ha_b, va_b = (6, -11, "left", "top")
                    is_anchor = s_idx == 0
                elif len(supr_measured) == 3:
                    if s_idx == 0:
                        dx_b, dy_b, ha_b, va_b = (-8, 8, "center", "bottom")
                    elif s_idx == 1:
                        dx_b, dy_b, ha_b, va_b = (0, -11, "center", "top")
                    else:
                        dx_b, dy_b, ha_b, va_b = (7, -14, "left", "top")
                    is_anchor = s_idx == 1
                else:
                    is_anchor = s_idx == len(supr_measured) // 2
                    dx_b = 0
                    dy_b = 8 if (s_idx % 2 == 0) else -10
                    ha_b = "center"
                    va_b = "bottom" if dy_b > 0 else "top"
                ax.annotate(
                    f"{short_b}\n{kv_sub}",
                    xy=(x, y),
                    xytext=(dx_b, dy_b),
                    textcoords="offset points",
                    ha=ha_b,
                    va=va_b,
                    fontsize=7.6,
                    fontweight="bold",
                    color=st["color"],
                    linespacing=1.08,
                    zorder=11,
                )
                if is_anchor:
                    if len(supr_measured) == 2:
                        anchor_dx, anchor_dy = 6, -13
                    elif len(supr_measured) == 3:
                        anchor_dx, anchor_dy = 16, -32
                    else:
                        anchor_dx, anchor_dy = 0, (-28 if dy_b < 0 else -13)
                    ax.annotate(
                        "SuPr-KV (Ours)",
                        xy=(x, y),
                        xytext=(anchor_dx, anchor_dy),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=9.1,
                        fontweight="bold",
                        color="#000000",
                        zorder=11,
                    )
        else:
            is_oom_annotated = e["id"] == "native" and bool(e.get("oom_at_frames"))
            ax.scatter(
                [x],
                [y],
                s=marker_size_by_shape.get(m_shape, 150.0),
                color=st["color"],
                marker=m_shape,
                edgecolors="#B91C1C" if is_oom_annotated else "#111111",
                linewidths=1.15 if is_oom_annotated else 0.95,
                zorder=8,
            )
            dx, dy, ha, va = label_offsets_by_id.get(
                e["id"],
                (-8, -9, "center", "top") if x > 6.0 else (9, -2, "left", "center"),
            )
            lbl_text = f"{e['label']} (OOM)\n{kv_sub}" if is_oom_annotated else f"{e['label']}\n{kv_sub}"
            ax.annotate(
                lbl_text,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.5,
                fontweight="bold" if is_oom_annotated else "normal",
                color="#991B1B" if is_oom_annotated else "#000000",
                linespacing=1.12,
                zorder=11,
            )

    # Render OOM entries (e.g. Full-KV = 18.84 GiB/h, OOM at 1,600f < 1,800f on 72GB GPU)
    if oom_entries:
        ylo_cur, yhi_cur = ax.get_ylim()
        for e in oom_entries:
            st = METHOD_STYLES[e["style_key"]]
            ox = float(e["kv_gib_per_hour"])
            oy = ylo_cur + 0.16 * (yhi_cur - ylo_cur)
            kv_sub = f"({_fmt_kv_gib(ox)}, OOM)"
            ax.axvline(
                ox,
                ymin=0.0,
                ymax=0.30,
                color="#B91C1C",
                linestyle=":",
                linewidth=1.25,
                alpha=0.82,
                zorder=4,
            )
            ax.scatter(
                [ox],
                [oy],
                s=marker_size_by_shape.get(st["marker"], 150.0),
                color=st["color"],
                marker=st["marker"],
                edgecolors="#B91C1C",
                linewidths=1.15,
                zorder=9,
            )
            ax.annotate(
                f"{e['label']}\n{kv_sub}",
                xy=(ox, oy),
                xytext=(-9, 2),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color="#991B1B",
                linespacing=1.12,
                zorder=11,
            )

    # Signature dual perpendicular gradient green block arrows in bottom-left corner
    _draw_gradient_block_arrow(
        ax,
        direction="up",
        bbox_axes=(0.032, 0.130, 0.112, 0.495),
        label="Accurate",
    )
    _draw_gradient_block_arrow(
        ax,
        direction="left",
        bbox_axes=(0.120, 0.026, 0.525, 0.120),
        label="Low KV",
    )

    # Unobtrusive top-spine measured-KV ticks for methods whose RVS-ego QA grading is still pending
    if show_pending_kv_guides and pending:
        ylo, yhi = ax.get_ylim()
        pending_sorted = sorted(pending, key=lambda item: float(item["kv_gib_per_hour"]))
        tier_cycle = [0.960, 0.895]
        ha_by_id = {
            "suprkv_2k": "center",
            "suprkv_4k": "center",
            "suprkv_6k": "center",
            "suprkv_10k": "center",
        }
        for idx, e in enumerate(pending_sorted):
            st = METHOD_STYLES[e["style_key"]]
            px = float(e["kv_gib_per_hour"])
            y_frac = tier_cycle[idx % len(tier_cycle)]
            ax.axvline(
                px,
                ymin=y_frac,
                ymax=1.0,
                color=st["color"],
                linestyle=":",
                linewidth=1.0,
                alpha=0.82,
                zorder=3,
            )
            ax.scatter(
                [px],
                [ylo + (yhi - ylo) * 0.985],
                marker="|",
                s=40,
                color=st["color"],
                linewidths=1.4,
                zorder=5,
            )
            short_lbl = f"{e['short_budget']}" if e.get("short_budget") else e["label"]
            val_str = f"{px:.2f}G" if px < 2.0 else f"{px:.1f}G"
            ha_lbl = ha_by_id.get(e["id"], "center")
            ax.text(
                px,
                ylo + (yhi - ylo) * (y_frac - 0.008),
                f"{short_lbl}\n({val_str})",
                ha=ha_lbl,
                va="top",
                fontsize=5.6,
                color=st["color"],
                fontweight="bold",
            )

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks([t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if xmin <= t <= xmax])
    ax.set_xlabel("KV Cache Memory (GiB / hour)")
    ax.set_ylabel("RVS-ego Accuracy (%)")
    ax.set_title("(a) KV Cache Memory vs. RVS-ego Accuracy", pad=7)
    _bold_ticks(ax)


def _make_partitioned_yscale(
    y_min: float = 14.4,
    y_split: float = 20.4,
    y_max: float = 76.0,
    low_share: float = 0.56,
):
    """Piecewise-linear Y transform: [y_min, y_split] occupies `low_share` of panel height."""
    high_share = 1.0 - low_share

    def _forward(y):
        arr = np.asarray(y, dtype=float)
        low_part = (arr - y_min) / (y_split - y_min) * low_share
        high_part = low_share + (arr - y_split) / (y_max - y_split) * high_share
        return np.where(arr <= y_split, low_part, high_part)

    def _inverse(u):
        arr = np.asarray(u, dtype=float)
        low_y = y_min + (arr / low_share) * (y_split - y_min)
        high_y = y_split + ((arr - low_share) / high_share) * (y_max - y_split)
        return np.where(arr <= low_share, low_y, high_y)

    return _forward, _inverse


def _draw_axis_break_slashes(ax: plt.Axes, y_frac: float) -> None:
    """Draw double-slash `//` scale-partition marks on left and right Y-spines."""
    dx = 0.014
    dy = 0.018
    gap = 0.015
    for x_center in (0.0, 1.0):
        # Small white mask over the spine between the two slashes
        ax.plot(
            [x_center, x_center],
            [y_frac - gap, y_frac + gap],
            transform=ax.transAxes,
            color="#FFFFFF",
            linewidth=2.4,
            clip_on=False,
            zorder=12,
        )
        for offset in (-gap, gap):
            ax.plot(
                [x_center - dx, x_center + dx],
                [y_frac + offset - dy, y_frac + offset + dy],
                transform=ax.transAxes,
                color="#111111",
                linewidth=1.0,
                clip_on=False,
                zorder=13,
            )


def _plot_peak_memory_panel(
    ax: plt.Axes,
    peak_data: dict[str, Any],
    *,
    suprkv_peak_profile: str = "suprkv_6k",
) -> list[Any]:
    """Plot Subplot (b) with partitioned Y-axis and CPU-offload RAM bands."""
    _style_box_grid(ax)
    profiles: dict[str, Any] = peak_data.get("profiles") or {}

    max_x = max(
        [3000]
        + [
            int(r["frames"])
            for prof in profiles.values()
            if prof.get("curve_in_subplot_b", True)
            for r in (prof.get("records") or [])
        ]
    )
    max_total_mem = max(
        [72.0]
        + [
            float(r["peak_gpu_gib"]) + float(r.get("persistent_kv", {}).get("cpu_gib", 0.0))
            for prof in profiles.values()
            if prof.get("curve_in_subplot_b", True)
            for r in (prof.get("records") or [])
        ]
    )

    y_min, y_split, y_max, low_share = 14.4, 20.8, max(83.5, max_total_mem * 1.12), 0.56
    fwd, inv = _make_partitioned_yscale(y_min, y_split, y_max, low_share)
    ax.set_yscale(FuncScale(ax, (fwd, inv)))
    ax.set_ylim(y_min, y_max)
    ax.set_yticks([15, 16, 17, 18, 19, 20, 30, 45, 60, 71])
    ax.minorticks_off()

    # Regime partition divider at y = y_split GiB + spine break slashes `//`
    ax.axhline(
        y_split,
        color="#6B7280",
        linestyle=(0, (5, 2.5)),
        linewidth=0.85,
        alpha=0.8,
        zorder=2,
    )
    _draw_axis_break_slashes(ax, low_share)

    static_gib = peak_data.get("median_model_static_gib")
    gpu_cap_gib = peak_data.get("gpu_capacity_gib")

    if isinstance(static_gib, (int, float)):
        ax.axhline(
            float(static_gib),
            color="#6B7280",
            linestyle=(0, (3, 2)),
            linewidth=0.95,
            zorder=1,
        )
        ax.text(
            max_x + 55,
            float(static_gib) - 0.10,
            f"Model Weights ({static_gib:.1f} GiB)",
            ha="right",
            va="top",
            fontsize=7.0,
            fontweight="bold",
            color="#4B5563",
        )

    plot_order = [
        "native",
        "streamkv",
        "rekv",
        "mukv",
        "livevlm",
        "streamingtom",
        "hermes",
        "infinipot",
        suprkv_peak_profile,
    ]
    has_oom = any((profiles.get(pid) or {}).get("oom") for pid in plot_order)
    if has_oom and isinstance(gpu_cap_gib, (int, float)):
        ax.axhline(
            float(gpu_cap_gib),
            color="#B91C1C",
            linestyle=(0, (4, 2)),
            linewidth=1.0,
            alpha=0.78,
            zorder=1,
        )
        ax.text(
            35,
            float(gpu_cap_gib) + 1.1,
            f"GPU Capacity ({gpu_cap_gib:.1f} GiB)",
            ha="left",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color="#B91C1C",
        )

    legend_handles: list[Any] = []
    has_cpu_offload = False

    for pid in plot_order:
        prof = profiles.get(pid)
        if not prof or (pid != suprkv_peak_profile and not prof.get("curve_in_subplot_b", True)):
            continue
        records = prof.get("records") or []
        st = METHOD_STYLES[prof["style_key"]]
        if not records and not prof.get("oom"):
            continue

        xs = [int(r["frames"]) for r in records]
        ys_gpu = [float(r["peak_gpu_gib"]) for r in records]
        ys_cpu = [float(r.get("persistent_kv", {}).get("cpu_gib", 0.0)) for r in records]

        is_ours = prof["style_key"] == "suprkv"
        ax.plot(
            xs,
            ys_gpu,
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            marker=st["marker"],
            markersize=7.6 if is_ours else st["markersize"] - 0.8,
            markeredgecolor="#111111" if is_ours else "#FFFFFF",
            markeredgewidth=0.7 if is_ours else 0.65,
            zorder=st["zorder"],
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                marker=st["marker"],
                markersize=st["markersize"] - 0.8,
                markeredgecolor="#111111" if is_ours else "#FFFFFF",
                markeredgewidth=0.65,
                label=st["display"],
            )
        )

        # Overlay GPU + Offloaded CPU KV RAM curve & shaded band for CPU-offload methods (ReKV, StreamKV, MuKV)
        if max(ys_cpu, default=0.0) > 0.5:
            has_cpu_offload = True
            ys_total = [g + c for g, c in zip(ys_gpu, ys_cpu)]
            hatch_by_pid = {
                "rekv": "///",
                "streamkv": "\\\\\\",
                "mukv": "...",
            }
            ax.fill_between(
                xs,
                ys_gpu,
                ys_total,
                color=st["color"],
                alpha=0.11 if pid == "mukv" else 0.13,
                hatch=hatch_by_pid.get(pid, "///"),
                edgecolor=st["color"],
                linewidth=0.0,
                zorder=st["zorder"] - 2,
            )
            ax.plot(
                xs,
                ys_total,
                color=st["color"],
                linestyle=":",
                linewidth=1.45,
                marker=st["marker"],
                markersize=st["markersize"] - 1.2,
                markerfacecolor="#FFFFFF",
                markeredgecolor=st["color"],
                markeredgewidth=1.15,
                zorder=st["zorder"] - 1,
            )
            # Annotate the exact CPU RAM offload contribution at the final frame checkpoint (3,000 frames)
            end_x, end_tot, end_cpu = xs[-1], ys_total[-1], ys_cpu[-1]
            if pid == "streamkv":
                ax.annotate(
                    f"{prof['label']} +RAM ({end_tot:.1f}G, +{end_cpu:.1f}G CPU)",
                    xy=(end_x, end_tot),
                    xytext=(end_x - 95, 62.5),
                    textcoords="data",
                    ha="right",
                    va="center",
                    fontsize=6.4,
                    fontweight="bold",
                    color="#B45309",
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#B45309",
                        "lw": 0.9,
                        "shrinkA": 1,
                        "shrinkB": 3,
                    },
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.90},
                    zorder=10,
                )
            elif pid == "mukv":
                ax.annotate(
                    f"{prof['label']} +RAM ({end_tot:.1f}G, +{end_cpu:.1f}G CPU)",
                    xy=(end_x, end_tot),
                    xytext=(end_x - 135, 39.5),
                    textcoords="data",
                    ha="right",
                    va="center",
                    fontsize=6.4,
                    fontweight="bold",
                    color=st["color"],
                    arrowprops={
                        "arrowstyle": "->",
                        "color": st["color"],
                        "lw": 0.85,
                        "shrinkA": 1,
                        "shrinkB": 3,
                    },
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.90},
                    zorder=10,
                )
            else:
                ax.annotate(
                    f"{prof['label']} +RAM ({end_tot:.1f}G, +{end_cpu:.1f}G CPU)",
                    xy=(end_x, end_tot),
                    xytext=(end_x - 130, 24.5),
                    textcoords="data",
                    ha="right",
                    va="center",
                    fontsize=6.4,
                    fontweight="bold",
                    color=st["color"],
                    arrowprops={
                        "arrowstyle": "->",
                        "color": st["color"],
                        "lw": 0.85,
                        "shrinkA": 1,
                        "shrinkB": 3,
                    },
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.90},
                    zorder=10,
                )

        oom = prof.get("oom")
        if oom and xs:
            oom_x = int(oom["oom_at_frames"])
            oom_y = float(gpu_cap_gib or (max(ys_gpu) * 1.12))
            ax.plot(
                [xs[-1], oom_x],
                [ys_gpu[-1], oom_y],
                color="#B91C1C",
                linestyle=":",
                linewidth=1.4,
                zorder=st["zorder"],
            )
            ax.scatter(
                [oom_x],
                [oom_y],
                marker="X",
                s=74,
                color="#DC2626",
                edgecolors="#7F1D1D",
                linewidths=0.75,
                zorder=10,
            )
            ax.annotate(
                f"OOM ({oom_x:,}f)",
                xy=(oom_x, oom_y),
                xytext=(-4, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#B91C1C",
                zorder=11,
            )

    if has_cpu_offload:
        legend_handles.append(
            Patch(
                facecolor="#E67E22",
                alpha=0.22,
                edgecolor="#D55E00",
                hatch="///",
                label="+Offloaded CPU KV RAM (GPU+RAM)",
            )
        )

    ax.set_xlim(-60, max_x + 125)
    if max_x >= 2500:
        ax.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
        ax.set_xlabel("Input Frames (0.5 FPS)")
    else:
        ax.set_xticks([0, 300, 600, 900, 1200, 1500, 1800])
        ax.set_xlabel("Input Frames (0.5 FPS)")
    ax.set_ylabel("Peak Memory: GPU VRAM & CPU RAM (GiB)")
    ax.set_title("(b) Peak Memory vs. Input Frames", pad=7)
    _bold_ticks(ax)
    return legend_handles


def render_figure(
    pareto_json: Path,
    peak_json: Path,
    out_base: Path,
    *,
    show_pending_kv_guides: bool = False,
    suprkv_peak_profile: str = "suprkv_6k",
    suprkv_pareto_profiles: list[str] | None = None,
) -> tuple[Path, Path]:
    configure_publication_style()
    pareto_data = json.loads(pareto_json.read_text(encoding="utf-8"))
    peak_data = json.loads(peak_json.read_text(encoding="utf-8"))

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(7.55, 3.45),
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.24},
    )

    _plot_pareto_panel(
        ax_left,
        pareto_data,
        show_pending_kv_guides=show_pending_kv_guides,
        suprkv_pareto_profiles=suprkv_pareto_profiles,
    )
    legend_handles = _plot_peak_memory_panel(
        ax_right,
        peak_data,
        suprkv_peak_profile=suprkv_peak_profile,
    )

    # Desired row-major legend order across 2 rows of 5
    desired_order = [
        "Full-KV",
        "ReKV",
        "StreamKV",
        "MuKV",
        "InfiniPot-V",
        "LiveVLM",
        "StreamingTOM",
        "HERMES",
        "SuPr-KV",
        "Offloaded CPU",
    ]

    def _legend_rank(handle: Any) -> int:
        lbl = handle.get_label()
        for idx, token in enumerate(desired_order):
            if token in lbl:
                return idx
        return len(desired_order)

    legend_handles.sort(key=_legend_rank)
    if legend_handles:
        ncol = 5 if len(legend_handles) > 8 else 4
        nrows = (len(legend_handles) + ncol - 1) // ncol
        # Matplotlib fills multi-column legends column-first; transpose so reading order is left-to-right per row.
        transposed_handles = [
            legend_handles[r * ncol + c]
            for c in range(ncol)
            for r in range(nrows)
            if r * ncol + c < len(legend_handles)
        ]
        leg = fig.legend(
            handles=transposed_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=ncol,
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#D1D5DB",
            framealpha=0.96,
            fontsize=7.4 if ncol == 5 else 8.0,
            columnspacing=0.85 if ncol == 5 else 1.1,
            handletextpad=0.40,
            handlelength=1.9 if ncol == 5 else 2.1,
        )
        for txt in leg.get_texts():
            txt.set_fontweight("bold")

    fig.subplots_adjust(top=0.79, bottom=0.155, left=0.08, right=0.985, wspace=0.235)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_base.with_suffix(".pdf")
    png_path = out_base.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[plot] Saved vector PDF -> {pdf_path}", flush=True)
    print(f"[plot] Saved 300-DPI PNG -> {png_path}", flush=True)
    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pareto-json", default=str(THIS_DIR / "outputs" / "pareto_rvs_ego_kv_hour.json"))
    parser.add_argument("--peak-json", default=str(THIS_DIR / "outputs" / "peak_memory_vs_frames.json"))
    parser.add_argument(
        "--out-base",
        default=str(THIS_DIR / "outputs" / "fig_pareto_and_peak_memory"),
    )
    parser.add_argument("--show-pending-kv-guides", action="store_true")
    parser.add_argument("--hide-pending-kv-guides", action="store_true")
    parser.add_argument(
        "--suprkv-peak-profile",
        default="suprkv_6k",
        help="SuPr-KV budget profile plotted in Subplot (b) (default: suprkv_6k).",
    )
    parser.add_argument(
        "--suprkv-pareto-profiles",
        nargs="+",
        default=["suprkv_6k"],
        help="SuPr-KV budget profile(s) plotted in Subplot (a); pass 'all' for all budgets (default: suprkv_6k).",
    )
    args = parser.parse_args()
    render_figure(
        Path(args.pareto_json).resolve(),
        Path(args.peak_json).resolve(),
        Path(args.out_base).resolve(),
        show_pending_kv_guides=bool(args.show_pending_kv_guides and not args.hide_pending_kv_guides),
        suprkv_peak_profile=args.suprkv_peak_profile,
        suprkv_pareto_profiles=args.suprkv_pareto_profiles,
    )


if __name__ == "__main__":
    main()
