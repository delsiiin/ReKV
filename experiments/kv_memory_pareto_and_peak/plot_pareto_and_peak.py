#!/usr/bin/env python3
"""Render the publication-grade two-panel Matplotlib figure (`llava_ov_7b` on `rvs_ego`):
  (a) Left subplot:  KV Cache Memory (GiB/hour) vs. RVS-ego Accuracy (%) Pareto Frontier
  (b) Right subplot: Peak GPU Memory (GiB) vs. Input Frames across streaming methods
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.kv_memory_pareto_and_peak.methods_spec import METHOD_STYLES


def configure_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def _bold_ticks(ax: plt.Axes) -> None:
    for lbl in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        lbl.set_fontweight("bold")


def _style_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, color="#D9D9D9", alpha=0.8)
    ax.set_axisbelow(True)


def _plot_pareto_panel(
    ax: plt.Axes,
    pareto_data: dict[str, Any],
    *,
    show_pending_kv_guides: bool = True,
) -> None:
    entries: list[dict[str, Any]] = pareto_data.get("entries") or []
    measured = [
        e for e in entries
        if e.get("status") == "measured"
        and e.get("kv_gib_per_hour") is not None
        and e.get("accuracy_pct") is not None
    ]
    pending = [
        e for e in entries
        if e.get("status") != "measured" and e.get("kv_gib_per_hour") is not None
    ]

    ax.set_xscale("log")
    _style_spines(ax)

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
            linewidth=2.1,
            alpha=0.92,
            zorder=st["zorder"] - 1,
        )

    frontier = sorted(
        [e for e in measured if e.get("on_pareto_frontier")],
        key=lambda e: float(e["kv_gib_per_hour"]),
    )
    if len(frontier) >= 2:
        ax.plot(
            [float(e["kv_gib_per_hour"]) for e in frontier],
            [float(e["accuracy_pct"]) for e in frontier],
            color="#1F2937",
            linestyle=(0, (4, 2.5)),
            linewidth=1.35,
            alpha=0.78,
            zorder=3,
        )

    measured_sorted = sorted(measured, key=lambda e: (float(e["kv_gib_per_hour"]), float(e["accuracy_pct"])))
    for e in measured_sorted:
        st = METHOD_STYLES[e["style_key"]]
        x = float(e["kv_gib_per_hour"])
        y = float(e["accuracy_pct"])
        is_front = bool(e.get("on_pareto_frontier"))

        if is_front:
            ax.scatter(
                [x],
                [y],
                s=115,
                facecolors="none",
                edgecolors="#111827",
                linewidths=1.1,
                linestyle="--",
                zorder=st["zorder"] - 1,
            )

        ax.scatter(
            [x],
            [y],
            s=58 if e["style_key"] == "suprkv" else 48,
            color=st["color"],
            marker=st["marker"],
            edgecolors="#FFFFFF",
            linewidths=0.75,
            zorder=st["zorder"],
        )

        dx, dy, ha = (8, 6, "left")
        if x > 5.0:
            dx, ha = -8, "right"
        elif 1.0 <= x <= 5.0:
            dx, dy, ha = 8, -9, "left"

        ax.annotate(
            f"{e['label']} ({y:.1f}%)",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.6,
            fontweight="bold" if e["style_key"] == "suprkv" or is_front else "normal",
            color="#111827",
            zorder=10,
        )

    all_x = [
        float(e["kv_gib_per_hour"])
        for e in (measured + (pending if show_pending_kv_guides else []))
        if e.get("kv_gib_per_hour")
    ]
    xmin = min(all_x) * 0.65 if all_x else 0.08
    xmax = max(all_x) * 1.48 if all_x else 25.0
    ax.set_xlim(xmin, xmax)

    if measured:
        ys = [float(e["accuracy_pct"]) for e in measured]
        y_span = max(max(ys) - min(ys), 2.5)
        ylo = min(ys) - y_span * 0.72
        yhi = max(ys) + y_span * 0.58
        ax.set_ylim(ylo, yhi)

    # Show empirically measured 1-hour KV footprints along the bottom axis for methods
    # whose RVS-ego QA grading is still pending (no fabricated accuracy points).
    if show_pending_kv_guides and pending:
        ylo, yhi = ax.get_ylim()
        tier_Cycle = [0.055, 0.145, 0.235]
        for idx, e in enumerate(sorted(pending, key=lambda item: float(item["kv_gib_per_hour"]))):
            st = METHOD_STYLES[e["style_key"]]
            px = float(e["kv_gib_per_hour"])
            y_frac = tier_Cycle[idx % len(tier_Cycle)]
            ax.axvline(
                px,
                ymin=0.0,
                ymax=y_frac,
                color=st["color"],
                linestyle=":",
                linewidth=1.1,
                alpha=0.82,
                zorder=2,
            )
            ax.scatter(
                [px],
                [ylo + (yhi - ylo) * 0.028],
                marker="|",
                s=52,
                color=st["color"],
                linewidths=1.5,
                zorder=5,
            )
            short_lbl = f"SuPr {e['short_budget']}" if e.get("short_budget") else e["label"]
            val_str = f"{px:.2f}G" if px < 2.0 else f"{px:.1f}G"
            ax.text(
                px,
                ylo + (yhi - ylo) * (y_frac + 0.01),
                f"{short_lbl}\n({val_str})",
                ha="center",
                va="bottom",
                fontsize=6.3,
                color=st["color"],
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.10", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
            )

    ax.annotate(
        "Better (Lower KV, Higher Acc.)",
        xy=(0.04, 0.94),
        xycoords="axes fraction",
        fontsize=7.5,
        fontweight="bold",
        color="#1E3A8A",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "linewidth": 0.7},
    )

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks([t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if xmin <= t <= xmax])
    ax.set_xlabel("Persistent KV Cache Memory (GiB / hour, Log Scale)")
    ax.set_ylabel("RVS-ego Accuracy (%)")
    ax.set_title("(a) KV Memory vs. RVS-ego Performance", pad=7)
    _bold_ticks(ax)


def _plot_peak_memory_panel(ax: plt.Axes, peak_data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    _style_spines(ax)
    profiles: dict[str, Any] = peak_data.get("profiles") or {}

    plot_order = [
        "native",
        "streamkv",
        "rekv",
        "livevlm",
        "streamingtom",
        "infinipot",
        "suprkv_8k",
    ]

    static_gib = peak_data.get("median_model_static_gib")
    gpu_cap_gib = peak_data.get("gpu_capacity_gib")

    if isinstance(static_gib, (int, float)):
        ax.axhline(
            float(static_gib),
            color="#6B7280",
            linestyle=(0, (3, 2)),
            linewidth=1.0,
            zorder=1,
        )
        ax.text(
            1785,
            float(static_gib) - 0.9,
            f"Model Weights ({static_gib:.1f} GiB)",
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color="#4B5563",
        )

    has_oom = any((profiles.get(pid) or {}).get("oom") for pid in plot_order)
    if has_oom and isinstance(gpu_cap_gib, (int, float)):
        ax.axhline(
            float(gpu_cap_gib),
            color="#B91C1C",
            linestyle=(0, (4, 2)),
            linewidth=1.0,
            alpha=0.75,
            zorder=1,
        )
        ax.text(
            1785,
            float(gpu_cap_gib) - 1.2,
            f"GPU Limit ({gpu_cap_gib:.1f} GiB)",
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color="#B91C1C",
        )

    legend_entries: list[tuple[str, dict[str, Any]]] = []
    max_y = float(static_gib or 20.0)

    for pid in plot_order:
        prof = profiles.get(pid)
        if not prof or not prof.get("curve_in_subplot_b", True):
            continue
        records = prof.get("records") or []
        st = METHOD_STYLES[prof["style_key"]]
        if not records and not prof.get("oom"):
            continue

        xs = [int(r["frames"]) for r in records]
        ys = [float(r["peak_gpu_gib"]) for r in records]
        if ys:
            max_y = max(max_y, max(ys))

        ax.plot(
            xs,
            ys,
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            marker=st["marker"],
            markersize=st["markersize"] - 1.0,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.65,
            zorder=st["zorder"],
        )
        legend_entries.append((st["display"], st))

        oom = prof.get("oom")
        if oom and xs:
            oom_x = int(oom["oom_at_frames"])
            oom_y = float(gpu_cap_gib or (max(ys) * 1.12))
            max_y = max(max_y, oom_y)
            ax.plot(
                [xs[-1], oom_x],
                [ys[-1], oom_y],
                color="#B91C1C",
                linestyle=":",
                linewidth=1.4,
                zorder=st["zorder"],
            )
            ax.scatter(
                [oom_x],
                [oom_y],
                marker="X",
                s=72,
                color="#DC2626",
                edgecolors="#7F1D1D",
                linewidths=0.7,
                zorder=10,
            )
            ax.annotate(
                f"OOM ({oom_x}f)",
                xy=(oom_x, oom_y),
                xytext=(8, -6),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color="#B91C1C",
                zorder=11,
            )

    ax.set_xlim(-30, 1875)
    ax.set_xticks([0, 300, 600, 900, 1200, 1500, 1800])
    y_bottom = max(10.0, float(static_gib or 15.0) - 3.5)
    ax.set_ylim(y_bottom, max_y * 1.08)
    ax.set_xlabel("Input Frames (0.5 FPS; 1,800 Frames = 1.0 Hour)")
    ax.set_ylabel("Peak GPU Memory (GiB)")
    ax.set_title("(b) Peak GPU Memory vs. Input Frames", pad=7)
    _bold_ticks(ax)
    return legend_entries


def render_figure(
    pareto_json: Path,
    peak_json: Path,
    out_base: Path,
    *,
    show_pending_kv_guides: bool = True,
) -> tuple[Path, Path]:
    configure_publication_style()
    pareto_data = json.loads(pareto_json.read_text(encoding="utf-8"))
    peak_data = json.loads(peak_json.read_text(encoding="utf-8"))

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(7.25, 3.25),
        gridspec_kw={"width_ratios": [1.02, 1.05], "wspace": 0.25},
    )

    _plot_pareto_panel(ax_left, pareto_data, show_pending_kv_guides=show_pending_kv_guides)
    legend_items = _plot_peak_memory_panel(ax_right, peak_data)

    handles: list[Line2D] = []
    seen_labels: set[str] = set()
    ordered_legend = sorted(
        legend_items,
        key=lambda item: (0 if "SuPr-KV" in item[0] else 1, -item[1]["zorder"]),
    )
    for label, st in ordered_legend:
        if label in seen_labels:
            continue
        seen_labels.add(label)
        handles.append(
            Line2D(
                [0],
                [0],
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                marker=st["marker"],
                markersize=st["markersize"] - 0.8,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.6,
                label=label,
            )
        )

    if handles:
        leg = fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=min(4, len(handles)),
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#D1D5DB",
            framealpha=0.95,
            columnspacing=1.2,
            handletextpad=0.5,
            handlelength=2.2,
        )
        for txt in leg.get_texts():
            txt.set_fontweight("bold")

    fig.subplots_adjust(top=0.79, bottom=0.16, left=0.085, right=0.985, wspace=0.24)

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
    parser.add_argument("--hide-pending-kv-guides", action="store_true")
    args = parser.parse_args()
    render_figure(
        Path(args.pareto_json).resolve(),
        Path(args.peak_json).resolve(),
        Path(args.out_base).resolve(),
        show_pending_kv_guides=not args.hide_pending_kv_guides,
    )


if __name__ == "__main__":
    main()
