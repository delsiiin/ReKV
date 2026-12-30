#!/usr/bin/env python3
"""Aggregate 1-hour Persistent KV Cache Memory (GiB/hour) and RVS-ego Task Performance.

Model: `llava_ov_7b` ONLY.
Dataset: `rvs_ego` ONLY.
Method configs: strictly follow `run_methods.sh` defaults, with `SuPr-KV` multi-budget
settings (`budget_tokens = qa_budget_tokens` in `2048`, `4096`, `6144`, `8192`, `10240` tokens).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.kv_memory_pareto_and_peak.methods_spec import GIB, METHOD_STYLES

LLAVA_OV_7B_FP16_TOKEN_BYTES = 28 * 4 * 128 * 2 * 2  # 57,344 B
LLAVA_OV_7B_TOKENS_PER_FRAME = 196
ONE_HOUR_FRAMES_0_5_FPS = 1800


def _video_bootstrap_ci(results_json_path: Path, n_boot: int = 2000, seed: int = 2026) -> tuple[float, float] | None:
    data = json.loads(results_json_path.read_text(encoding="utf-8"))
    by_video: dict[str, list[int]] = {}
    for key, val in data.items():
        if key in ("accuracy", "average_score") or not isinstance(val, list) or not val:
            continue
        vid = key.rsplit("_", 1)[0]
        pred_yes = 1 if str(val[0].get("pred", "")).strip().lower() == "yes" else 0
        by_video.setdefault(vid, []).append(pred_yes)
    if len(by_video) < 2:
        return None
    videos = sorted(by_video.keys())
    counts = [(sum(by_video[v]), len(by_video[v])) for v in videos]
    rng = random.Random(seed)
    k = len(counts)
    samples: list[float] = []
    for _ in range(n_boot):
        num = 0
        den = 0
        for _ in range(k):
            c_yes, c_tot = counts[rng.randrange(k)]
            num += c_yes
            den += c_tot
        if den > 0:
            samples.append(100.0 * num / den)
    samples.sort()
    return round(samples[int(0.025 * len(samples))], 2), round(samples[int(0.975 * len(samples))], 2)


def _find_first_results_json(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def _lookup_measured_kv_1h(peak_data: dict[str, Any], profile_id: str) -> dict[str, Any] | None:
    prof = (peak_data.get("profiles") or {}).get(profile_id)
    if not prof:
        return None
    oh = prof.get("one_hour_kv")
    if oh and isinstance(oh.get("total_bytes"), int):
        return {
            "kv_bytes_per_hour": int(oh["total_bytes"]),
            "kv_gib_per_hour": float(oh["total_gib"]),
            "gpu_kv_gib_per_hour": float(oh["gpu_gib"]),
            "cpu_kv_gib_per_hour": float(oh["cpu_gib"]),
            "kv_source": f"measured_1h ({oh.get('protocol', '1h')})",
            "peak_gpu_gib_at_1h": float(oh["peak_gpu_gib"]),
        }
    records = prof.get("records") or []
    exact = [r for r in records if int(r["frames"]) == ONE_HOUR_FRAMES_0_5_FPS]
    if not exact:
        return None
    chosen = exact[-1]
    pkv = chosen["persistent_kv"]
    return {
        "kv_bytes_per_hour": int(pkv["total_bytes"]),
        "kv_gib_per_hour": float(pkv["total_gib"]),
        "gpu_kv_gib_per_hour": float(pkv["gpu_gib"]),
        "cpu_kv_gib_per_hour": float(pkv["cpu_gib"]),
        "kv_source": f"measured_gpu_profile_{chosen['frames']}f",
        "peak_gpu_gib_at_1h": float(chosen["peak_gpu_gib"]),
    }


def _suprkv_stats_jsonl_kv(stats_path: Path) -> dict[str, Any] | None:
    if not stats_path.is_file():
        return None
    rows = [
        json.loads(line)
        for line in stats_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tensor_bytes = [
        int(r["memory"]["persistent_tensor_bytes"]) + int(r["memory"].get("offloaded_tensor_bytes", 0))
        for r in rows
        if "memory" in r
    ]
    if not tensor_bytes:
        return None
    mean_bytes = int(round(sum(tensor_bytes) / len(tensor_bytes)))
    return {
        "kv_bytes_per_hour": mean_bytes,
        "kv_gib_per_hour": mean_bytes / GIB,
        "gpu_kv_gib_per_hour": mean_bytes / GIB,
        "cpu_kv_gib_per_hour": 0.0,
        "kv_source": f"measured_rvs_ego_stats_jsonl_mean_{len(tensor_bytes)}videos",
    }


def _analytical_kv_1h(entry_id: str, budget_tokens: int | None = None) -> dict[str, Any]:
    frame_kv_bytes = LLAVA_OV_7B_TOKENS_PER_FRAME * LLAVA_OV_7B_FP16_TOKEN_BYTES
    if entry_id.startswith("suprkv"):
        assert budget_tokens is not None
        b = budget_tokens * LLAVA_OV_7B_FP16_TOKEN_BYTES
        return {
            "kv_bytes_per_hour": b,
            "kv_gib_per_hour": b / GIB,
            "gpu_kv_gib_per_hour": b / GIB,
            "cpu_kv_gib_per_hour": 0.0,
            "kv_source": "analytical_budget_ceiling",
        }
    if entry_id == "rekv":
        cpu_b = ONE_HOUR_FRAMES_0_5_FPS * frame_kv_bytes
        idx_b = ONE_HOUR_FRAMES_0_5_FPS * 28 * 3584 * 2
        tot = cpu_b + idx_b
        return {
            "kv_bytes_per_hour": tot,
            "kv_gib_per_hour": tot / GIB,
            "gpu_kv_gib_per_hour": idx_b / GIB,
            "cpu_kv_gib_per_hour": cpu_b / GIB,
            "kv_source": "analytical_1800f_0.5fps",
        }
    if entry_id == "streamkv":
        kept_frames = int(round(ONE_HOUR_FRAMES_0_5_FPS * 0.6 + (ONE_HOUR_FRAMES_0_5_FPS / 32.0)))
        cpu_b = kept_frames * frame_kv_bytes
        idx_b = kept_frames * 28 * 3584 * 2
        tot = cpu_b + idx_b
        return {
            "kv_bytes_per_hour": tot,
            "kv_gib_per_hour": tot / GIB,
            "gpu_kv_gib_per_hour": idx_b / GIB,
            "cpu_kv_gib_per_hour": cpu_b / GIB,
            "kv_source": "analytical_1800f_0.5fps_ratio0.6",
        }
    if entry_id == "infinipot":
        b = (3 + 31 * LLAVA_OV_7B_TOKENS_PER_FRAME) * LLAVA_OV_7B_FP16_TOKEN_BYTES
        return {
            "kv_bytes_per_hour": b,
            "kv_gib_per_hour": b / GIB,
            "gpu_kv_gib_per_hour": b / GIB,
            "cpu_kv_gib_per_hour": 0.0,
            "kv_source": "analytical_block31_keep21",
        }
    if entry_id == "livevlm":
        b = 12000 * LLAVA_OV_7B_FP16_TOKEN_BYTES
        return {
            "kv_bytes_per_hour": b,
            "kv_gib_per_hour": b / GIB,
            "gpu_kv_gib_per_hour": b / GIB,
            "cpu_kv_gib_per_hour": 0.0,
            "kv_source": "analytical_cache12000",
        }
    if entry_id == "streamingtom":
        per_frame_layer = (2 * 4 * 50 * 128) // 2 + 2 * (2 * 4 * 1 * 128 * 2) + (4 * 128 * 2)
        b = 14 * LLAVA_OV_7B_FP16_TOKEN_BYTES + ONE_HOUR_FRAMES_0_5_FPS * 28 * per_frame_layer
        return {
            "kv_bytes_per_hour": b,
            "kv_gib_per_hour": b / GIB,
            "gpu_kv_gib_per_hour": b / GIB,
            "cpu_kv_gib_per_hour": 0.0,
            "kv_source": "analytical_1800f_ctr50_oqm4bit",
        }
    if entry_id == "mukv":
        total_visual_tokens = ONE_HOUR_FRAMES_0_5_FPS * LLAVA_OV_7B_TOKENS_PER_FRAME
        n_blocks_49 = total_visual_tokens // 49
        n_blocks_196 = total_visual_tokens // 196
        n_blocks_784 = total_visual_tokens // 784
        kept_tokens = n_blocks_49 * int(49 * 0.1) + n_blocks_196 * int(196 * 0.1) + n_blocks_784 * int(784 * 0.8)
        repr_bytes = (n_blocks_49 + n_blocks_196 + n_blocks_784) * (4 * 128 * 2)
        cpu_b = kept_tokens * LLAVA_OV_7B_FP16_TOKEN_BYTES + repr_bytes
        gpu_b = 14 * LLAVA_OV_7B_FP16_TOKEN_BYTES
        tot = cpu_b + gpu_b
        return {
            "kv_bytes_per_hour": tot,
            "kv_gib_per_hour": tot / GIB,
            "gpu_kv_gib_per_hour": gpu_b / GIB,
            "cpu_kv_gib_per_hour": cpu_b / GIB,
            "kv_source": "analytical_1800f_0.5fps_g49-196-784_r0.1-0.1-0.8",
        }
    if entry_id == "hermes":
        b = (14 + 6000) * LLAVA_OV_7B_FP16_TOKEN_BYTES
        return {
            "kv_bytes_per_hour": b,
            "kv_gib_per_hour": b / GIB,
            "gpu_kv_gib_per_hour": b / GIB,
            "cpu_kv_gib_per_hour": 0.0,
            "kv_source": "analytical_kv6000",
        }
    if entry_id == "native":
        b = (14 + ONE_HOUR_FRAMES_0_5_FPS * LLAVA_OV_7B_TOKENS_PER_FRAME) * LLAVA_OV_7B_FP16_TOKEN_BYTES
        return {
            "kv_bytes_per_hour": b,
            "kv_gib_per_hour": b / GIB,
            "gpu_kv_gib_per_hour": b / GIB,
            "cpu_kv_gib_per_hour": 0.0,
            "kv_source": "analytical_1800f_0.5fps_fp16_full_kv (OOM at 1600f on 72GB GPU)",
        }
    raise ValueError(f"No analytical fallback for {entry_id}")


def compute_pareto_frontier(points: list[dict[str, Any]]) -> list[str]:
    valid = [
        p for p in points
        if p.get("status") == "measured"
        and isinstance(p.get("kv_gib_per_hour"), (int, float))
        and isinstance(p.get("accuracy_pct"), (int, float))
    ]
    valid.sort(key=lambda p: (float(p["kv_gib_per_hour"]), -float(p["accuracy_pct"])))
    frontier_ids: list[str] = []
    best_acc = float("-inf")
    for p in valid:
        acc = float(p["accuracy_pct"])
        if acc > best_acc + 1e-9:
            frontier_ids.append(p["id"])
            best_acc = acc
    return frontier_ids


def collect(output_dir: Path, overrides_path: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    local_runs = output_dir / "rvs_ego_runs"
    repo_results = REPO_ROOT / "results"

    peak_json = output_dir / "peak_memory_vs_frames.json"
    peak_data = json.loads(peak_json.read_text(encoding="utf-8")) if peak_json.exists() else {}

    default_template_entries = {
        "rekv": {"accuracy_pct": None, "average_score": None, "note": ""},
        "streamkv": {"accuracy_pct": None, "average_score": None, "note": ""},
        "infinipot": {"accuracy_pct": None, "average_score": None, "note": ""},
        "livevlm": {"accuracy_pct": None, "average_score": None, "note": ""},
        "mukv": {"accuracy_pct": None, "average_score": None, "note": ""},
        "hermes": {"accuracy_pct": None, "average_score": None, "note": ""},
        "suprkv_2k": {"accuracy_pct": None, "average_score": None, "note": ""},
        "suprkv_4k": {"accuracy_pct": None, "average_score": None, "note": ""},
        "suprkv_6k": {"accuracy_pct": None, "average_score": None, "note": ""},
        "suprkv_10k": {"accuracy_pct": None, "average_score": None, "note": ""},
        "native": {"accuracy_pct": None, "average_score": None, "note": ""},
    }
    if not overrides_path.exists():
        overrides_path.write_text(
            json.dumps(
                {
                    "_comment": (
                        "Optional manual overrides for RVS-ego (llava_ov_7b, run_methods.sh defaults). "
                        "Keep null to auto-discover from results/ and outputs/rvs_ego_runs/."
                    ),
                    "entries": default_template_entries,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    overrides = (json.loads(overrides_path.read_text(encoding="utf-8")).get("entries") or {})

    # Exact `run_methods.sh` result_dir paths for `llava_ov_7b` + `rvs_ego`!
    specs: list[dict[str, Any]] = [
        {
            "id": "suprkv_2k",
            "method": "suprkv",
            "style_key": "suprkv",
            "label": "SuPr-KV (2K)",
            "short_budget": "2K",
            "budget_tokens": 2048,
            "qa_budget_tokens": 2048,
            "profile_id": "suprkv_2k",
            "result_candidates": [
                local_runs / "results/suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_2048/qa_budget_2048/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
                repo_results / "suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_2048/qa_budget_2048/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
            ],
        },
        {
            "id": "suprkv_4k",
            "method": "suprkv",
            "style_key": "suprkv",
            "label": "SuPr-KV (4K)",
            "short_budget": "4K",
            "budget_tokens": 4096,
            "qa_budget_tokens": 4096,
            "profile_id": "suprkv_4k",
            "stats_jsonl": repo_results / "suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_4096/qa_budget_4096/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/1_0.stats.jsonl",
            "result_candidates": [
                local_runs / "results/suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_4096/qa_budget_4096/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
                repo_results / "suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_4096/qa_budget_4096/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
            ],
        },
        {
            "id": "suprkv_6k",
            "method": "suprkv",
            "style_key": "suprkv",
            "label": "SuPr-KV (6K)",
            "short_budget": "6K",
            "budget_tokens": 6144,
            "qa_budget_tokens": 6144,
            "profile_id": "suprkv_6k",
            "stats_jsonl": repo_results / "suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_6144/qa_budget_6144/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/1_0.stats.jsonl",
            "result_candidates": [
                local_runs / "results/suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_6144/qa_budget_6144/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
                repo_results / "suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_6144/qa_budget_6144/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
            ],
        },
        {
            "id": "suprkv_8k",
            "method": "suprkv",
            "style_key": "suprkv",
            "label": "SuPr-KV (8K)",
            "short_budget": "8K",
            "budget_tokens": 8192,
            "qa_budget_tokens": 8192,
            "profile_id": "suprkv_8k",
            "stats_jsonl": repo_results / "suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_8192/qa_budget_8192/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/1_0.stats.jsonl",
            "result_candidates": [
                local_runs / "results/suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_8192/qa_budget_8192/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
                repo_results / "suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_8192/qa_budget_8192/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
            ],
        },
        {
            "id": "suprkv_10k",
            "method": "suprkv",
            "style_key": "suprkv",
            "label": "SuPr-KV (10K)",
            "short_budget": "10K",
            "budget_tokens": 10240,
            "qa_budget_tokens": 10240,
            "profile_id": "suprkv_10k",
            "result_candidates": [
                local_runs / "results/suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_10240/qa_budget_10240/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
                repo_results / "suprkv/llava_ov_7b/rvs_ego/64-0.5/budget_10240/qa_budget_10240/compression_head/rate_info_bottleneck/scoring_frame_info_nucleus/per_frame/batch_1/results.json",
            ],
        },
        {
            "id": "streamingtom",
            "method": "streamingtom",
            "style_key": "streamingtom",
            "label": "StreamingTOM",
            "budget_tokens": None,
            "profile_id": "streamingtom",
            "result_candidates": [
                local_runs / "results/streamingtom/llava_ov_7b/rvs_ego/ctr50-0.9-7-0.6_oqm1-4_window4800_budget12544_batch32_full0_gendefault/fps_0.5/results.json",
                repo_results / "streamingtom/llava_ov_7b/rvs_ego/ctr50-0.9-7-0.6_oqm1-4_window4800_budget12544_batch32_full0_gendefault/fps_0.5/results.json",
            ],
        },
        {
            "id": "livevlm",
            "method": "livevlm",
            "style_key": "livevlm",
            "label": "LiveVLM",
            "budget_tokens": 12000,
            "profile_id": "livevlm",
            # Exact run_methods.sh default (`cache_size=12000`)
            "result_candidates": [
                local_runs / "results/livevlm/llava_ov_7b/rvs_ego/cache12000_clip32_recent2_scatter0.5_chunk16_retr0.4_gendefault/fps_0.5/results.json",
                repo_results / "livevlm/llava_ov_7b/rvs_ego/cache12000_clip32_recent2_scatter0.5_chunk16_retr0.4_gendefault/fps_0.5/results.json",
            ],
        },
        {
            "id": "infinipot",
            "method": "infinipot",
            "style_key": "infinipot",
            "label": "InfiniPot-V",
            "budget_tokens": None,
            "profile_id": "infinipot",
            "result_candidates": [
                local_runs / "results/infinipot/llava_ov_7b/rvs_ego/infinipot-v_block31_keep21_frames768_tar0.5_query0.25_pool0_perframe0_gen300/fps_2/results.json",
                repo_results / "infinipot/llava_ov_7b/rvs_ego/infinipot-v_block31_keep21_frames768_tar0.5_query0.25_pool0_perframe0_gen300/fps_2/results.json",
            ],
        },
        {
            "id": "streamkv",
            "method": "streamkv",
            "style_key": "streamkv",
            "label": "StreamKV",
            "budget_tokens": None,
            "profile_id": "streamkv",
            "result_candidates": [
                local_runs / "results/streamkv/source/llava_ov_7b/rvs_ego/semantic_4-64_theta0.99_summary1_compress0.6-1_retrieve64-0.5_recent1-8_local15000_chunk1/fps_0.5/results.json",
                repo_results / "streamkv/source/llava_ov_7b/rvs_ego/semantic_4-64_theta0.99_summary1_compress0.6-1_retrieve64-0.5_recent1-8_local15000_chunk1/fps_0.5/results.json",
            ],
        },
        {
            "id": "rekv",
            "method": "rekv",
            "style_key": "rekv",
            "label": "ReKV",
            "budget_tokens": None,
            "profile_id": "rekv",
            "result_candidates": [
                local_runs / "results/llava_ov_7b/rvs_ego/64-0.5/results.json",
                repo_results / "llava_ov_7b/rvs_ego/64-0.5/results.json",
            ],
        },
        {
            "id": "mukv",
            "method": "mukv",
            "style_key": "mukv",
            "label": "MuKV",
            "budget_tokens": None,
            "profile_id": "mukv",
            "result_candidates": [
                local_runs / "results/mukv/llava_ov_7b/rvs_ego/g49-196-784_k20-32-12_comp1_r0.1-0.1-0.8_attention_fft_weighted_fft1-fft_a0.5-0.7-0.8_last_u0_dedup0-0.9_rr1-0.3-0.3-n5_chunk64_gendefault/fps_0.5/results.json",
                repo_results / "mukv/llava_ov_7b/rvs_ego/g49-196-784_k20-32-12_comp1_r0.1-0.1-0.8_attention_fft_weighted_fft1-fft_a0.5-0.7-0.8_last_u0_dedup0-0.9_rr1-0.3-0.3-n5_chunk64_gendefault/fps_0.5/results.json",
            ],
        },
        {
            "id": "hermes",
            "method": "hermes",
            "style_key": "hermes",
            "label": "HERMES",
            "budget_tokens": 6000,
            "profile_id": "hermes",
            "result_candidates": [
                local_runs / "results/hermes/llava_ov_7b/rvs_ego/kv6000_chunk16_st0.1_lt0.3_g0.1-0.3-0.4_rep1.1_temp0_stream1_gendefault/fps_0.5/results.json",
                repo_results / "hermes/llava_ov_7b/rvs_ego/kv6000_chunk16_st0.1_lt0.3_g0.1-0.3-0.4_rep1.1_temp0_stream1_gendefault/fps_0.5/results.json",
            ],
        },
        {
            "id": "native",
            "method": "native",
            "style_key": "native",
            "label": "Full-KV",
            "budget_tokens": None,
            "profile_id": "native",
            "result_candidates": [
                local_runs / "results/native/llava_ov_7b/rvs_ego/fps_0.5/results.json",
                repo_results / "native/llava_ov_7b/rvs_ego/fps_0.5/results.json",
            ],
        },
    ]

    entries: list[dict[str, Any]] = []
    for sp in specs:
        eid = sp["id"]
        kv = _lookup_measured_kv_1h(peak_data, sp["profile_id"])
        if kv is None and "stats_jsonl" in sp:
            kv = _suprkv_stats_jsonl_kv(sp["stats_jsonl"])
        if kv is None:
            kv = _analytical_kv_1h(eid, sp.get("budget_tokens"))

        rpath = _find_first_results_json(sp["result_candidates"])
        ov = overrides.get(eid) or {}
        acc_pct: float | None = None
        avg_score: float | None = None
        n_questions: int | None = None
        ci95: tuple[float, float] | None = None
        eval_source: str | None = None

        if ov.get("accuracy_pct") is not None:
            acc_pct = float(ov["accuracy_pct"])
            avg_score = float(ov["average_score"]) if ov.get("average_score") is not None else None
            eval_source = f"manual_override ({ov.get('note') or overrides_path.name})"
        elif rpath is not None:
            rdata = json.loads(rpath.read_text(encoding="utf-8"))
            acc_pct = float(rdata["accuracy"]) * 100.0
            avg_score = float(rdata["average_score"])
            n_questions = sum(1 for k in rdata if k not in ("accuracy", "average_score"))
            ci95 = _video_bootstrap_ci(rpath)
            eval_source = str(rpath.relative_to(REPO_ROOT))

        prof_meta = (peak_data.get("profiles") or {}).get(sp["profile_id"]) or {}
        oom_meta = prof_meta.get("oom")
        if acc_pct is not None:
            entry_status = "measured"
        elif eid == "native" and oom_meta:
            entry_status = "oom"
        else:
            entry_status = "pending_eval"

        entries.append({
            "id": eid,
            "method": sp["method"],
            "style_key": sp["style_key"],
            "label": sp["label"],
            "short_budget": sp.get("short_budget"),
            "budget_tokens": sp.get("budget_tokens"),
            "qa_budget_tokens": sp.get("qa_budget_tokens"),
            "status": entry_status,
            "oom_at_frames": int(oom_meta["oom_at_frames"]) if oom_meta and "oom_at_frames" in oom_meta else None,
            "accuracy_pct": round(acc_pct, 4) if acc_pct is not None else None,
            "average_score": round(avg_score, 4) if avg_score is not None else None,
            "video_bootstrap_ci95_pct": list(ci95) if ci95 is not None else None,
            "num_questions": n_questions,
            "eval_source": eval_source,
            **kv,
        })

    frontier_ids = compute_pareto_frontier(entries)
    for e in entries:
        e["on_pareto_frontier"] = e["id"] in frontier_ids

    payload = {
        "schema_version": 2,
        "experiment": "pareto_kv_cache_memory_per_hour_vs_rvs_ego_accuracy",
        "model": "llava_ov_7b",
        "dataset": "rvs_ego",
        "config_policy": "run_methods.sh defaults on llava_ov_7b + rvs_ego; suprkv scales budget_tokens = qa_budget_tokens",
        "x_metric": "Persistent KV Cache Memory (GPU + CPU Offload, GiB / hour)",
        "x_direction": "lower_is_better",
        "y_metric": "RVS-ego Accuracy (%)",
        "y_direction": "higher_is_better",
        "pareto_frontier_ids": frontier_ids,
        "styles": METHOD_STYLES,
        "entries": entries,
    }

    out_json = output_dir / "pareto_rvs_ego_kv_hour.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    out_csv = output_dir / "summary_table.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id",
            "label",
            "status",
            "kv_gib_per_hour",
            "gpu_kv_gib_per_hour",
            "cpu_kv_gib_per_hour",
            "peak_gpu_gib_at_1h",
            "rvs_ego_accuracy_pct",
            "rvs_ego_avg_score",
            "on_pareto_frontier",
            "kv_source",
            "eval_source",
        ])
        for e in entries:
            writer.writerow([
                e["id"],
                e["label"],
                e["status"],
                f"{e['kv_gib_per_hour']:.4f}",
                f"{e['gpu_kv_gib_per_hour']:.4f}",
                f"{e['cpu_kv_gib_per_hour']:.4f}",
                f"{e['peak_gpu_gib_at_1h']:.2f}" if e.get("peak_gpu_gib_at_1h") is not None else "",
                f"{e['accuracy_pct']:.2f}" if e["accuracy_pct"] is not None else "",
                f"{e['average_score']:.3f}" if e["average_score"] is not None else "",
                e["on_pareto_frontier"],
                e["kv_source"],
                e["eval_source"] or "",
            ])

    measured_cnt = sum(1 for e in entries if e["status"] == "measured")
    pending_cnt = len(entries) - measured_cnt
    print(
        f"[pareto] Aggregated {len(entries)} entries ({measured_cnt} with RVS-ego accuracy, "
        f"{pending_cnt} pending RVS-ego eval) -> {out_json}",
        flush=True,
    )
    print(f"[pareto] Pareto frontier IDs: {frontier_ids}", flush=True)
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(THIS_DIR / "outputs"))
    parser.add_argument(
        "--overrides",
        default=str(THIS_DIR / "manual_rvs_ego_overrides.json"),
        help="Optional JSON file inside experiments/ for externally evaluated RVS-ego numbers.",
    )
    args = parser.parse_args()
    collect(Path(args.output_dir).resolve(), Path(args.overrides).resolve())


if __name__ == "__main__":
    main()
