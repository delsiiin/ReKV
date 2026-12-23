#!/usr/bin/env python3
"""Run supplementary RVS-ego evaluations (`llava_ov_7b`) strictly inside `experiments/`.

All presets match `run_methods.sh` defaults on `llava_ov_7b` + `rvs_ego` (`suprkv` varies
`budget_tokens`), redirecting outputs to `experiments/kv_memory_pareto_and_peak/outputs/rvs_ego_runs/`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PRESETS: dict[str, list[str]] = {
    "rekv": [
        "--method", "rekv",
        "--model", "llava_ov_7b",
        "--dataset", "rvs_ego",
        "--sample_fps", "0.5",
        "--n_local", "15000",
        "--retrieve_size", "64",
    ],
    "streamkv": [
        "--method", "streamkv",
        "--model", "llava_ov_7b",
        "--dataset", "rvs_ego",
        "--sample_fps", "0.5",
        "--segment_mode", "semantic",
        "--min_segment_size", "4",
        "--max_segment_size", "64",
        "--segment_theta", "0.99",
        "--use_segment_summary", "true",
        "--n_local", "15000",
        "--compression_ratio", "0.6",
        "--compress_temp", "1",
        "--retrieve_size", "64",
        "--retrieve_temp", "0.5",
        "--retrieve_local", "true",
        "--retrieve_local_size", "8",
    ],
    "infinipot": [
        "--method", "infinipot",
        "--model", "llava_ov_7b",
        "--dataset", "rvs_ego",
        "--sample_fps", "2",
        "--block_size", "31",
        "--compress_frame_num", "21",
        "--compression_method", "infinipot-v",
        "--max_frames_num", "768",
        "--tar_ratio", "0.5",
        "--query_ratio", "0.25",
    ],
    "streamingtom": [
        "--method", "streamingtom",
        "--model", "llava_ov_7b",
        "--dataset", "rvs_ego",
    ],
    "livevlm": [
        "--method", "livevlm",
        "--model", "llava_ov_7b",
        "--dataset", "rvs_ego",
        "--sample_fps", "0.5",
        "--clip_frame_num", "32",
        "--cache_size", "12000",
        "--recent_frames", "2",
        "--scatter_ratio", "0.5",
        "--chunk_size", "16",
        "--retr_ratio", "0.4",
    ],
    "mukv": [
        "--method", "mukv",
        "--model", "llava_ov_7b",
        "--dataset", "rvs_ego",
        "--sample_fps", "0.5",
        "--retrieve_size", "64",
        "--granularities", "49,196,784",
        "--granularity_topks", "20,32,12",
        "--encode_chunk_size", "64",
        "--enable_compression", "true",
        "--keep_ratio_49", "0.1",
        "--keep_ratio_196", "0.1",
        "--keep_ratio_784", "0.8",
        "--importance_method", "attention_fft_weighted",
        "--dedup_enabled", "false",
        "--dedup_threshold", "0.90",
        "--fft_enabled", "true",
        "--fft_method", "fft",
        "--attention_weight_49", "0.5",
        "--attention_weight_196", "0.7",
        "--attention_weight_784", "0.8",
        "--attention_layer_strategy", "last",
        "--use_unified_layer", "false",
        "--enable_rerank", "true",
        "--rerank_alpha", "0.3",
        "--rerank_beta", "0.3",
        "--rerank_top_n", "5",
        "--rerank_reverse", "false",
    ],
    "hermes": [
        "--method", "hermes",
        "--model", "llava_ov_7b",
        "--dataset", "rvs_ego",
        "--sample_fps", "0.5",
        "--kv_size", "6000",
        "--encode_chunk_size", "16",
        "--short_term_ratio", "0.1",
        "--long_term_ratio", "0.3",
    ],
    **{
        f"suprkv_{tag}": [
            "--method", "suprkv",
            "--model", "llava_ov_7b",
            "--dataset", "rvs_ego",
            "--sample_fps", "0.5",
            "--retrieve_size", "64",
            "--budget_tokens", str(budget),
            "--max_segment_frames", "32",
            "--recent_frames", "2",
            "--min_segment_frames", "4",
            "--scoring_strategy", "frame_mean_query",
            "--scoring_scope", "frame",
            "--frame-score-batch-size", "8",
            "--summary_max_new_tokens", "128",
            "--max_new_tokens", "256",
            "--compression-granularity", "head",
        ]
        for tag, budget in (("2k", 2048), ("4k", 4096), ("6k", 6144), ("8k", 8192), ("10k", 10240))
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=sorted(PRESETS))
    parser.add_argument("--gpus", default="2")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-scoring", action="store_true")
    parser.add_argument("--runs-root", default=str(THIS_DIR / "outputs" / "rvs_ego_runs"))
    args = parser.parse_args()

    runs_root = Path(args.runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO_ROOT)

    from video_qa import run_eval

    orig_get_eval_settings = run_eval.get_eval_settings
    orig_exec = run_eval.exec

    def _redirected_settings(*s_args, **s_kwargs):
        chunks, rel_dir = orig_get_eval_settings(*s_args, **s_kwargs)
        return chunks, str(runs_root / rel_dir)

    def _patched_exec(cmd, sub=False, device=None):
        if isinstance(cmd, list) and cmd and cmd[0] == "python":
            cmd = [sys.executable, *cmd[1:]]
        elif isinstance(cmd, str) and cmd.startswith("python "):
            if args.skip_scoring and "video_qa/eval/" in cmd:
                print("[run_missing_rvs_ego] Skipping external answer scoring (--skip-scoring).", flush=True)
                return
            cmd = f"{sys.executable} {cmd[len('python '):]}"
        return orig_exec(cmd, sub=sub, device=device)

    if args.preset == "rekv":
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    run_eval.get_eval_settings = _redirected_settings
    run_eval.exec = _patched_exec

    cli_argv = [
        *PRESETS[args.preset],
        "--gpus", args.gpus,
        "--num_chunks", str(args.num_chunks),
        "--max_samples", str(args.max_samples),
    ]
    if args.resume:
        cli_argv.append("--resume")

    print(f"[run_missing_rvs_ego] Launching preset={args.preset} -> {runs_root}", flush=True)
    run_eval.main(cli_argv)

    subprocess.run(
        [sys.executable, "-m", "experiments.kv_memory_pareto_and_peak.collect_pareto"],
        cwd=str(REPO_ROOT),
        check=True,
    )


if __name__ == "__main__":
    main()
