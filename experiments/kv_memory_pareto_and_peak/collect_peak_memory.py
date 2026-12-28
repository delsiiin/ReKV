#!/usr/bin/env python3
"""Profile Peak GPU Memory vs. Input Frames (up to 3,000 frames) and 1-hour Persistent KV Cache.

All baseline parameters strictly follow `run_methods.sh` on `llava_ov_7b` + `rvs_ego`.
Only `suprkv` varies `budget_tokens` (with matching `qa_budget_tokens`: 2048, 4096, 6144, 8192, 10240).
Supports 1 or more GPUs (`--gpus 0,1`), running at most ONE isolated subprocess per GPU at a time,
streaming live progress to stdout and `outputs/per_method/<profile>.log`.

Usage (from repository root):
  /home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_peak_memory \
      --gpus 0,1
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.kv_memory_pareto_and_peak.methods_spec import (
    GIB,
    METHOD_STYLES,
    measure_persistent_kv,
    unique_tensor_bytes,
)

DEFAULT_FRAMES = [32, 96, 256, 512, 768, 1024, 1408, 1800, 2400, 3000]
NATIVE_FRAMES = [32, 96, 256, 512, 768, 1024, 1280, 1408, 1600, 1800, 2400, 3000]

DEFAULT_VIDEO_ID = "20bc995f-c3de-4789-bd7a-34cf1a313b0c"
DEFAULT_VIDEO_REL = "data/rvs/ego/videos/20bc995f-c3de-4789-bd7a-34cf1a313b0c.mp4"
# Same-resolution (1080x1440 @ 30 FPS) real RVS-ego Ego4D videos to extend 0.5-FPS stream beyond 1,800f (1h) up to 3,000f+
CONTINUATION_VIDEO_RELS = (
    "data/rvs/ego/videos/0fa75cb3-c4a0-4232-bdc4-15116ed39d88.mp4",
    "data/rvs/ego/videos/879dd163-7588-45d1-9466-a5deabc59167.mp4",
)
DEFAULT_QUESTION = "Did I serve gruel before serving potato balls?"


def _suprkv_profile(budget_tokens: int, tag: str, *, in_subplot_b: bool) -> dict[str, Any]:
    """Exact `suprkv_args` from `run_methods.sh`, scaling `budget_tokens` & `qa_budget_tokens` together."""
    return {
        "style_key": "suprkv",
        "family": "suprkv",
        "label": "SuPr-KV" if in_subplot_b else f"SuPr-KV ({tag})",
        "pareto_label": f"SuPr-KV ({tag})",
        "curve_in_subplot_b": in_subplot_b,
        "frames": DEFAULT_FRAMES,
        "sample_fps": 0.5,
        "qa_max_new_tokens": 256,
        "params": {
            "retrieve_size": 64,
            "budget_tokens": budget_tokens,
            "qa_budget_tokens": budget_tokens,
            "recent_frames": 2,
            "scoring_strategy": "frame_mean_query",
            "scoring_scope": "frame",
            "frame_score_batch_size": 1,
            "max_new_tokens": 256,
            "compression_granularity": "head",
            "qa_decay": 0.9,
            "distortion_exponent": 1.25,
            "novelty_clamp": 4.0,
            "novelty_power": 1.0,
        },
    }


# Strictly aligned with `run_methods.sh` defaults for `llava_ov_7b` on `rvs_ego`!
PROFILES: dict[str, dict[str, Any]] = {
    "rekv": {
        "style_key": "rekv",
        "family": "rekv",
        "label": "ReKV",
        "pareto_label": "ReKV",
        "curve_in_subplot_b": True,
        "frames": DEFAULT_FRAMES,
        "sample_fps": 0.5,
        "qa_max_new_tokens": 256,
        "params": {
            "n_local": 15000,
            "retrieve_size": 64,
            "retrieve_chunk_size": 1,
        },
    },
    "suprkv_8k": _suprkv_profile(8192, "8K", in_subplot_b=False),
    "streamkv": {
        "style_key": "streamkv",
        "family": "streamkv",
        "label": "StreamKV",
        "pareto_label": "StreamKV",
        "curve_in_subplot_b": True,
        "frames": DEFAULT_FRAMES,
        "sample_fps": 0.5,
        "qa_max_new_tokens": 256,
        "params": {
            "segment_mode": "semantic",
            "min_segment_size": 4,
            "max_segment_size": 64,
            "segment_theta": 0.99,
            "use_segment_summary": True,
            "n_local": 15000,
            "compression_ratio": 0.6,
            "compress_temp": 1.0,
            "retrieve_size": 64,
            "retrieve_temp": 0.5,
            "retrieve_local": True,
            "retrieve_local_size": 8,
            "retrieve_chunk_size": 1,
        },
    },
    "infinipot": {
        "style_key": "infinipot",
        "family": "infinipot",
        "label": "InfiniPot-V",
        "pareto_label": "InfiniPot-V",
        "curve_in_subplot_b": True,
        "frames": DEFAULT_FRAMES,
        "sample_fps": 2.0,  # Exact run_methods.sh default for infinipot
        "qa_max_new_tokens": 300,
        "params": {
            "block_size": 31,
            "compress_frame_num": 21,
            "compression_method": "infinipot-v",
            "max_frames_num": 768,
            "tar_ratio": 0.5,
            "query_ratio": 0.25,
        },
    },
    "streamingtom": {
        "style_key": "streamingtom",
        "family": "streamingtom",
        "label": "StreamingTOM",
        "pareto_label": "StreamingTOM",
        "curve_in_subplot_b": True,
        "frames": DEFAULT_FRAMES,
        "sample_fps": 0.5,
        "qa_max_new_tokens": 256,
        # Exact `streamingtom_args` in `run_methods.sh`: all StreamingTOMConfig() defaults (cache_size=None)
        "params": {},
    },
    "livevlm": {
        "style_key": "livevlm",
        "family": "livevlm",
        "label": "LiveVLM",
        "pareto_label": "LiveVLM",
        "curve_in_subplot_b": True,
        "frames": DEFAULT_FRAMES,
        "sample_fps": 0.5,
        "qa_max_new_tokens": 256,  # LiveVLMRuntime clamps open-ended to 128 when max_new_tokens is unset in CLI
        "params": {
            "clip_frame_num": 32,
            "cache_size": 12000,  # Exact run_methods.sh default (--cache_size 12000)
            "recent_frames": 2,
            "scatter_ratio": 0.5,
            "chunk_size": 16,
            "retr_ratio": 0.4,
        },
    },
    "mukv": {
        "style_key": "mukv",
        "family": "mukv",
        "label": "MuKV",
        "pareto_label": "MuKV",
        "curve_in_subplot_b": True,
        "frames": DEFAULT_FRAMES,
        "sample_fps": 0.5,
        "qa_max_new_tokens": 256,
        "params": {
            "retrieve_size": 64,
            "granularities": (49, 196, 784),
            "granularity_topks": (20, 32, 12),
            "encode_chunk_size": 64,
            "enable_compression": True,
            "keep_ratio_49": 0.1,
            "keep_ratio_196": 0.1,
            "keep_ratio_784": 0.8,
            "importance_method": "attention_fft_weighted",
            "dedup_enabled": False,
            "dedup_threshold": 0.90,
            "fft_enabled": True,
            "fft_method": "fft",
            "attention_weight_49": 0.5,
            "attention_weight_196": 0.7,
            "attention_weight_784": 0.8,
            "attention_layer_strategy": "last",
            "use_unified_layer": False,
            "enable_rerank": True,
            "rerank_alpha": 0.3,
            "rerank_beta": 0.3,
            "rerank_top_n": 5,
            "rerank_reverse": False,
        },
    },
    "hermes": {
        "style_key": "hermes",
        "family": "hermes",
        "label": "HERMES",
        "pareto_label": "HERMES",
        "curve_in_subplot_b": True,
        "frames": DEFAULT_FRAMES,
        "sample_fps": 0.5,
        "qa_max_new_tokens": 256,
        "params": {
            "kv_size": 6000,
            "encode_chunk_size": 16,
            "short_term_ratio": 0.1,
            "long_term_ratio": 0.3,
            "streaming": "true",
        },
    },
    "native": {
        "style_key": "native",
        "family": "native",
        "label": "Full-Context (Native)",
        "pareto_label": "Full-Context (Native)",
        "curve_in_subplot_b": True,
        "frames": NATIVE_FRAMES,
        "sample_fps": 0.5,
        "qa_max_new_tokens": 256,
        "params": {},
    },
    # Additional SuPr-KV budget settings (2K, 4K, 6K, 8K, 10K; Subplot (b) uses 4K matching run_methods.sh)
    "suprkv_2k": _suprkv_profile(2048, "2K", in_subplot_b=False),
    "suprkv_4k": _suprkv_profile(4096, "4K", in_subplot_b=True),
    "suprkv_6k": _suprkv_profile(6144, "6K", in_subplot_b=False),
    "suprkv_10k": _suprkv_profile(10240, "10K", in_subplot_b=False),
}

# Longest tasks scheduled first for balanced 2-GPU execution (`--gpus 0,1`)
DEFAULT_PROFILE_ORDER = [
    "streamkv",
    "infinipot",
    "mukv",
    "rekv",
    "suprkv_8k",
    "hermes",
    "streamingtom",
    "livevlm",
    "native",
    "suprkv_2k",
    "suprkv_4k",
    "suprkv_6k",
    "suprkv_10k",
]

CANONICAL_MERGE_ORDER = [
    "rekv",
    "streamkv",
    "infinipot",
    "streamingtom",
    "livevlm",
    "mukv",
    "hermes",
    "native",
    "suprkv_2k",
    "suprkv_4k",
    "suprkv_6k",
    "suprkv_8k",
    "suprkv_10k",
]


def _is_oom(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _load_runtime(profile: dict[str, Any], model_name: str):
    import torch
    from video_qa.model_paths import MODEL_PATHS

    model_path = MODEL_PATHS[model_name]
    family = profile["family"]
    p = profile["params"]

    if family == "suprkv":
        from model.suprkv.runtime import StreamingConfig, StreamingRuntime
        from model.video_backbone import model_family

        cfg = StreamingConfig(
            model_path=model_path,
            device="cuda:0",
            model_family=model_family(model_name),
            topk=p["retrieve_size"],
            budget_tokens=p["budget_tokens"],
            qa_budget_tokens=p["qa_budget_tokens"],
            recent_frames=p["recent_frames"],
            scoring_strategy=p["scoring_strategy"],
            scoring_scope=p["scoring_scope"],
            frame_score_batch_size=p["frame_score_batch_size"],
            compression_granularity=p["compression_granularity"],
            max_new_tokens=p["max_new_tokens"],
            qa_decay=p["qa_decay"],
            distortion_exponent=p["distortion_exponent"],
            novelty_clamp=p["novelty_clamp"],
            novelty_power=p["novelty_power"],
        )
        return StreamingRuntime(cfg)

    if family == "rekv":
        from model.rekv.llava_onevision_rekv import load_model

        model, _ = load_model(
            model_path=model_path,
            n_local=p["n_local"],
            topk=p["retrieve_size"],
            chunk_size=p["retrieve_chunk_size"],
        )
        return model

    if family == "streamkv":
        from model.streamkv.config import StreamKVConfig
        from model.streamkv.runtime import StreamKVRuntime

        cfg = StreamKVConfig(**p)
        return StreamKVRuntime.load(model_path, cfg)

    if family == "infinipot":
        from model.infinipot.config import InfiniPotConfig
        from model.infinipot.onevision import InfiniPotOneVisionRuntime

        cfg = InfiniPotConfig(**p)
        return InfiniPotOneVisionRuntime.load(model_path, cfg, max_new_tokens=None)

    if family == "streamingtom":
        from model.streamingtom.config import StreamingTOMConfig
        from model.streamingtom.runtime import StreamingTOMRuntime

        torch.manual_seed(1234)
        cfg = StreamingTOMConfig(**p)
        return StreamingTOMRuntime.load(model_path, cfg, max_new_tokens=None)

    if family == "livevlm":
        from model.livevlm.config import LiveVLMConfig
        from model.livevlm.runtime import LiveVLMRuntime

        cfg = LiveVLMConfig(**p)
        return LiveVLMRuntime.load(model_path, cfg, max_new_tokens=None)

    if family == "mukv":
        from model.mukv.config import MuKVConfig
        from model.mukv.runtime import MuKVRuntime

        torch.manual_seed(0)
        cfg = MuKVConfig(**p)
        return MuKVRuntime.load(model_path, cfg, max_new_tokens=None)

    if family == "hermes":
        from model.hermes.config import HermesConfig
        from model.hermes.runtime import load_hermes_runtime

        cfg = HermesConfig(**p)
        return load_hermes_runtime(
            model_name,
            model_path,
            cfg,
            max_new_tokens=None,
            sample_fps=float(profile["sample_fps"]),
            streaming=cfg.resolve_streaming("stream"),
        )

    if family == "native":
        from model.native.runtime import NativeRuntime

        return NativeRuntime.load(
            model_name,
            model_path,
            device="cuda:0",
            max_new_tokens=None,
            sample_fps=0.5,
        )

    raise ValueError(f"Unknown family: {family}")


def _ask_probe_question(family: str, runtime: Any, question: str, qa_max_new_tokens: int) -> tuple[str, int]:
    """Run one question-answering pass matching `StreamVQA.record_answer`."""
    if family == "suprkv":
        ans = runtime.ask(question)["answer"]
        return ans, 0

    if family == "native":
        captured = {"kv_bytes": 0}

        def _hook(module, inputs, output):
            pkv = getattr(output, "past_key_values", None)
            if pkv is not None:
                b = unique_tensor_bytes(pkv, device_type="cuda")
                if b > captured["kv_bytes"]:
                    captured["kv_bytes"] = b

        handle = runtime.decoder.register_forward_hook(_hook)
        try:
            inputs = {"question": question, "prompt": runtime.get_prompt(question)}
            ans = runtime.question_answering(inputs, max_new_tokens=qa_max_new_tokens)
        finally:
            handle.remove()
        return ans, int(captured["kv_bytes"])

    inputs = {"question": question, "prompt": runtime.get_prompt(question)}
    ans = runtime.question_answering(inputs, max_new_tokens=qa_max_new_tokens)
    return ans, 0


def _chained_rvs_ego_frames(primary_video: Path, fps: float, max_frames: int):
    """Yield real RVS-ego frames at `fps` up to `max_frames`.

    Frames 1..1,800 (0..3,600s = 1.0 hour at 0.5 FPS) come exclusively from `primary_video`,
    preserving exact single-video 1-hour parity. Frames >1,800 continue seamlessly from
    same-resolution (1080x1440 @ 30 FPS) RVS-ego videos with monotonic timestamps.
    """
    from video_qa.sampling import sampled_frames

    video_chain = [primary_video]
    for rel in CONTINUATION_VIDEO_RELS:
        cand = (REPO_ROOT / rel).resolve()
        if cand.is_file() and cand != primary_video.resolve():
            video_chain.append(cand)

    yielded = 0
    time_offset = 0.0
    first_cap = int(round(3600.0 * fps))
    for v_idx, vpath in enumerate(video_chain):
        if yielded >= max_frames:
            break
        per_video_cap = first_cap if (v_idx == 0 and len(video_chain) > 1) else (max_frames - yielded)
        taken = 0
        last_ts = 0.0
        gen = sampled_frames(str(vpath), fps)
        try:
            for ts, frame in gen:
                yield time_offset + float(ts), frame
                last_ts = float(ts)
                yielded += 1
                taken += 1
                if yielded >= max_frames or taken >= per_video_cap:
                    break
        finally:
            gen.close()
        time_offset += max(3600.0, last_ts + (1.0 / fps))


def run_single_worker(
    profile_id: str,
    model_name: str,
    video_path: Path,
    question: str,
    frames_override: list[int] | None,
    out_file: Path,
) -> None:
    """Isolated single-GPU worker: profiles one method across requested frame counts + 1h KV."""
    import numpy as np
    import torch

    profile = PROFILES[profile_id]
    family = profile["family"]
    qa_max_new_tokens = int(profile["qa_max_new_tokens"])
    checkpoints = sorted(set(frames_override if frames_override else profile["frames"]))
    max_needed = max(checkpoints)

    # Subplot (b) sweeps controlled Input Frames from the same 0.5 FPS stream (1800f = 1.0h, 3000f = 1.67h).
    stream_fps_for_frames = 0.5

    torch.cuda.init()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    gpu_name = torch.cuda.get_device_name(device)
    gpu_total_bytes = int(torch.cuda.get_device_properties(device).total_memory)

    t0 = time.perf_counter()
    runtime = _load_runtime(profile, model_name)
    torch.cuda.synchronize(device)
    model_static_bytes = int(torch.cuda.memory_allocated(device))
    model_load_peak_bytes = int(torch.cuda.max_memory_allocated(device))

    records: list[dict[str, Any]] = []
    oom_info: dict[str, Any] | None = None
    one_hour_protocol_kv: dict[str, Any] | None = None

    print(
        f"[{profile_id}] Loaded on {gpu_name} | static_weights={model_static_bytes / GIB:.2f} GiB | "
        f"checkpoints={checkpoints}",
        flush=True,
    )

    if family in ("streamkv", "infinipot"):
        decoded: list[Any] = []
        gen = _chained_rvs_ego_frames(video_path, stream_fps_for_frames, max_needed)
        try:
            for _, frame in gen:
                decoded.append(frame)
                if len(decoded) >= max_needed:
                    break
        finally:
            gen.close()
        if len(decoded) < max_needed:
            raise RuntimeError(f"Video {video_path} yielded only {len(decoded)} frames (< {max_needed})")
        video_array = np.stack(decoded)
        del decoded

        for target_n in checkpoints:
            step_t0 = time.perf_counter()
            try:
                if family == "streamkv":
                    runtime.clear_cache()
                else:
                    runtime.reset()
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

                if family == "streamkv":
                    runtime.encode_init_prompt()
                    runtime.encode_video(torch.from_numpy(video_array[:target_n]))
                    torch.cuda.synchronize(device)
                    encode_peak_bytes = int(torch.cuda.max_memory_allocated(device))
                    kv_info = measure_persistent_kv(family, runtime)

                    torch.cuda.reset_peak_memory_stats(device)
                    ans, _ = _ask_probe_question(family, runtime, question, qa_max_new_tokens)
                    torch.cuda.synchronize(device)
                    qa_peak_bytes = int(torch.cuda.max_memory_allocated(device))
                else:
                    runtime.set_video(video_array[:target_n])
                    ans, _ = _ask_probe_question(family, runtime, question, qa_max_new_tokens)
                    torch.cuda.synchronize(device)
                    qa_peak_bytes = int(torch.cuda.max_memory_allocated(device))
                    encode_peak_bytes = qa_peak_bytes
                    kv_info = measure_persistent_kv(family, runtime)

                e2e_peak = max(encode_peak_bytes, qa_peak_bytes)
                elapsed = time.perf_counter() - step_t0
                rec = {
                    "frames": int(target_n),
                    "video_seconds": float(target_n / stream_fps_for_frames),
                    "peak_gpu_bytes": e2e_peak,
                    "peak_gpu_gib": e2e_peak / GIB,
                    "encode_peak_gpu_bytes": encode_peak_bytes,
                    "qa_peak_gpu_bytes": qa_peak_bytes,
                    "dynamic_peak_over_weights_gib": max(0, e2e_peak - model_static_bytes) / GIB,
                    "persistent_kv": {
                        **kv_info,
                        "total_gib": kv_info["total_bytes"] / GIB,
                        "gpu_gib": kv_info["gpu_bytes"] / GIB,
                        "cpu_gib": kv_info["cpu_bytes"] / GIB,
                    },
                    "elapsed_seconds": round(elapsed, 3),
                    "answer_preview": ans[:80],
                }
                records.append(rec)
                print(
                    f"[{profile_id}] N={target_n:4d} | peak_gpu={rec['peak_gpu_gib']:.2f} GiB | "
                    f"kv_total={rec['persistent_kv']['total_gib']:.3f} GiB ({elapsed:.1f}s)",
                    flush=True,
                )
            except BaseException as exc:
                if _is_oom(exc):
                    oom_info = {
                        "oom_at_frames": int(target_n),
                        "video_seconds": float(target_n / stream_fps_for_frames),
                        "gpu_total_gib": gpu_total_bytes / GIB,
                        "error": str(exc).splitlines()[0][:200],
                    }
                    print(f"[{profile_id}] OOM at N={target_n} frames!", flush=True)
                    torch.cuda.empty_cache()
                    break
                raise

        # For InfiniPot, also measure exact 1-hour (end_time=3600s) KV under run_methods.sh's
        # `sample_fps=2, max_frames_num=768` via `model.infinipot.video.load_video`!
        if family == "infinipot":
            from model.infinipot.video import load_video as infinipot_load_video

            del video_array
            runtime.reset()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            v_1h = infinipot_load_video(
                str(video_path),
                sample_fps=float(profile["sample_fps"]),
                max_frames=int(profile["params"]["max_frames_num"]),
                end_time=3600.0,
                **getattr(runtime, "video_loading_options", {}),
            )
            runtime.set_video(v_1h)
            _ask_probe_question(family, runtime, question, qa_max_new_tokens)
            torch.cuda.synchronize(device)
            peak_1h = int(torch.cuda.max_memory_allocated(device))
            kv_1h = measure_persistent_kv(family, runtime)
            one_hour_protocol_kv = {
                "protocol": f"sample_fps={profile['sample_fps']}, max_frames_num={profile['params']['max_frames_num']}, end_time=3600s",
                "sampled_frames_1h": int(len(v_1h)),
                "peak_gpu_bytes": peak_1h,
                "peak_gpu_gib": peak_1h / GIB,
                **kv_1h,
                "total_gib": kv_1h["total_bytes"] / GIB,
                "gpu_gib": kv_1h["gpu_bytes"] / GIB,
                "cpu_gib": kv_1h["cpu_bytes"] / GIB,
            }
            print(
                f"[{profile_id}] 1-hour protocol ({len(v_1h)}f @ {profile['sample_fps']} FPS) | "
                f"kv_total={one_hour_protocol_kv['total_gib']:.3f} GiB/h | peak_gpu={peak_1h / GIB:.2f} GiB",
                flush=True,
            )
    else:
        if family == "rekv":
            runtime.clear_cache()
        else:
            runtime.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        if family == "rekv":
            runtime.encode_init_prompt()

        cumulative_encode_peak = int(torch.cuda.max_memory_allocated(device))
        checkpoint_idx = 0
        frame_count = 0

        # LiveVLM has its own frame_source in `video_qa.livevlm_vqa` (0.5 FPS <= 30 min, 0.2 FPS > 30 min)
        # for 1-hour RVS-ego evaluation! For Subplot (b) ("vs Input Frames"), we feed exact `sampled_frames`
        # at 0.5 FPS so all curves share identical N input frames; then for LiveVLM we also verify 1-hour
        # `livevlm_vqa.frame_source` if rate differs. (Note: LiveVLM cache saturates at 12,000 tokens either way!)
        gen = _chained_rvs_ego_frames(video_path, stream_fps_for_frames, max_needed)
        try:
            for timestamp, frame in gen:
                try:
                    if family == "rekv":
                        runtime.encode_video(torch.from_numpy(frame).unsqueeze(0))
                    else:
                        runtime.append_frame(frame, timestamp)
                    frame_count += 1
                    del frame
                    cur_peak = int(torch.cuda.max_memory_allocated(device))
                    if cur_peak > cumulative_encode_peak:
                        cumulative_encode_peak = cur_peak
                except BaseException as exc:
                    if _is_oom(exc):
                        oom_info = {
                            "oom_at_frames": int(frame_count + 1),
                            "stage": "encode",
                            "video_seconds": float((frame_count + 1) / stream_fps_for_frames),
                            "gpu_total_gib": gpu_total_bytes / GIB,
                            "error": str(exc).splitlines()[0][:200],
                        }
                        print(f"[{profile_id}] OOM during encode at frame {frame_count + 1}!", flush=True)
                        break
                    raise

                if checkpoint_idx < len(checkpoints) and frame_count == checkpoints[checkpoint_idx]:
                    target_n = checkpoints[checkpoint_idx]
                    checkpoint_idx += 1
                    step_t0 = time.perf_counter()
                    try:
                        if family in ("streamingtom", "livevlm", "mukv", "hermes"):
                            runtime.flush()
                        elif family == "suprkv":
                            runtime.close_segment()
                        torch.cuda.synchronize(device)
                        cur_peak = int(torch.cuda.max_memory_allocated(device))
                        if cur_peak > cumulative_encode_peak:
                            cumulative_encode_peak = cur_peak

                        torch.cuda.reset_peak_memory_stats(device)
                        ans, native_kv_bytes = _ask_probe_question(
                            family, runtime, question, qa_max_new_tokens
                        )
                        torch.cuda.synchronize(device)
                        qa_peak_bytes = int(torch.cuda.max_memory_allocated(device))

                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)

                        kv_info = measure_persistent_kv(
                            family, runtime, native_last_kv_bytes=native_kv_bytes
                        )
                        e2e_peak = max(cumulative_encode_peak, qa_peak_bytes)
                        elapsed = time.perf_counter() - step_t0
                        rec = {
                            "frames": int(target_n),
                            "video_seconds": float(target_n / stream_fps_for_frames),
                            "peak_gpu_bytes": e2e_peak,
                            "peak_gpu_gib": e2e_peak / GIB,
                            "encode_peak_gpu_bytes": cumulative_encode_peak,
                            "qa_peak_gpu_bytes": qa_peak_bytes,
                            "dynamic_peak_over_weights_gib": max(0, e2e_peak - model_static_bytes) / GIB,
                            "persistent_kv": {
                                **kv_info,
                                "total_gib": kv_info["total_bytes"] / GIB,
                                "gpu_gib": kv_info["gpu_bytes"] / GIB,
                                "cpu_gib": kv_info["cpu_bytes"] / GIB,
                            },
                            "qa_elapsed_seconds": round(elapsed, 3),
                            "answer_preview": ans[:80],
                        }
                        records.append(rec)
                        print(
                            f"[{profile_id}] N={target_n:4d} | peak_gpu={rec['peak_gpu_gib']:.2f} GiB | "
                            f"kv_total={rec['persistent_kv']['total_gib']:.3f} GiB (qa {elapsed:.1f}s)",
                            flush=True,
                        )
                    except BaseException as exc:
                        if _is_oom(exc):
                            oom_info = {
                                "oom_at_frames": int(target_n),
                                "stage": "qa_prefill_or_decode",
                                "video_seconds": float(target_n / stream_fps_for_frames),
                                "gpu_total_gib": gpu_total_bytes / GIB,
                                "error": str(exc).splitlines()[0][:200],
                            }
                            print(f"[{profile_id}] OOM during QA at N={target_n} frames!", flush=True)
                            torch.cuda.empty_cache()
                            break
                        raise

                if frame_count >= max_needed or checkpoint_idx >= len(checkpoints):
                    break
        finally:
            gen.close()

        # For LiveVLM, also measure exact 1-hour RVS-ego stream (`livevlm_vqa.frame_source` @ 0.2 FPS for >30m video)
        if family == "livevlm" and oom_info is None:
            from video_qa.livevlm_vqa import frame_source as livevlm_frame_source
            from video_qa.sampling import stream_prefix_length

            runtime.reset()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            l_frames, eff_rate = livevlm_frame_source(str(video_path), float(profile["sample_fps"]))
            target_1h_count = stream_prefix_length({"end_time": 3600.0}, 3600.0 * eff_rate)
            c_1h = 0
            try:
                for ts, fr in l_frames:
                    runtime.append_frame(fr, ts)
                    c_1h += 1
                    del fr
                    if c_1h >= target_1h_count:
                        break
                runtime.flush()
                _ask_probe_question(family, runtime, question, qa_max_new_tokens)
                torch.cuda.synchronize(device)
                peak_1h = int(torch.cuda.max_memory_allocated(device))
                kv_1h = measure_persistent_kv(family, runtime)
                one_hour_protocol_kv = {
                    "protocol": f"livevlm_vqa.frame_source(sample_fps={profile['sample_fps']}) -> effective_rate={eff_rate}, end_time=3600s",
                    "sampled_frames_1h": c_1h,
                    "peak_gpu_bytes": peak_1h,
                    "peak_gpu_gib": peak_1h / GIB,
                    **kv_1h,
                    "total_gib": kv_1h["total_bytes"] / GIB,
                    "gpu_gib": kv_1h["gpu_bytes"] / GIB,
                    "cpu_gib": kv_1h["cpu_bytes"] / GIB,
                }
                print(
                    f"[{profile_id}] 1-hour protocol ({c_1h}f @ {eff_rate} FPS) | "
                    f"kv_total={one_hour_protocol_kv['total_gib']:.3f} GiB/h | peak_gpu={peak_1h / GIB:.2f} GiB",
                    flush=True,
                )
            finally:
                l_frames.close()

        if hasattr(runtime, "close"):
            runtime.close()
        elif hasattr(runtime, "clear_cache"):
            runtime.clear_cache()

    if one_hour_protocol_kv is None and records:
        last_1800 = [r for r in records if int(r["frames"]) == 1800]
        if last_1800:
            r1h = last_1800[-1]
            one_hour_protocol_kv = {
                "protocol": "sampled_frames(sample_fps=0.5), 1800 frames = 3600s",
                "sampled_frames_1h": 1800,
                "peak_gpu_bytes": r1h["peak_gpu_bytes"],
                "peak_gpu_gib": r1h["peak_gpu_gib"],
                **r1h["persistent_kv"],
            }

    payload = {
        "profile_id": profile_id,
        "label": profile["label"],
        "pareto_label": profile["pareto_label"],
        "family": family,
        "style_key": profile["style_key"],
        "curve_in_subplot_b": profile["curve_in_subplot_b"],
        "model": model_name,
        "dataset": "rvs_ego",
        "video_id": video_path.stem,
        "sample_fps": profile["sample_fps"],
        "question": question,
        "qa_max_new_tokens": qa_max_new_tokens,
        "params": profile["params"],
        "gpu_name": gpu_name,
        "gpu_total_bytes": gpu_total_bytes,
        "gpu_total_gib": gpu_total_bytes / GIB,
        "model_static_bytes": model_static_bytes,
        "model_static_gib": model_static_bytes / GIB,
        "model_load_peak_bytes": model_load_peak_bytes,
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
        "one_hour_kv": one_hour_protocol_kv,
        "records": records,
        "oom": oom_info,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_file.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(out_file)
    print(f"[{profile_id}] Completed -> {out_file.name} ({payload['total_wall_seconds']}s)\n", flush=True)


def _parse_gpu_ids(raw: str) -> list[str]:
    ids: list[str] = []
    for part in str(raw).split(","):
        g = part.strip()
        if not g:
            continue
        if g not in ids:
            ids.append(g)
    if not ids:
        raise ValueError("At least one GPU ID is required in --gpus (e.g. --gpus 0,1).")
    return ids


def coordinate(args: argparse.Namespace) -> None:
    if args.model != "llava_ov_7b":
        raise ValueError("This experiment is restricted to --model llava_ov_7b.")

    out_dir = Path(args.output_dir).resolve()
    per_method_dir = out_dir / "per_method"
    per_method_dir.mkdir(parents=True, exist_ok=True)

    # Remove retired profile files (e.g. suprkv_16k) when running full default suite
    if not args.profiles:
        for stale in ("suprkv_16k.json", "suprkv_16k.log"):
            stale_path = per_method_dir / stale
            if stale_path.exists():
                stale_path.unlink()

    gpu_ids = _parse_gpu_ids(args.gpus)
    profiles = args.profiles or DEFAULT_PROFILE_ORDER
    for pid in profiles:
        if pid not in PROFILES:
            raise ValueError(f"Unknown profile {pid!r}; available: {sorted(PROFILES)}")

    total = len(profiles)
    task_queue: queue.Queue[tuple[int, str]] = queue.Queue()
    for idx, pid in enumerate(profiles, start=1):
        out_file = per_method_dir / f"{pid}.json"
        if args.resume and out_file.exists():
            print(f"[{idx}/{total}] Skip existing {pid} -> {out_file.name}", flush=True)
            continue
        task_queue.put((idx, pid))

    print_lock = threading.Lock()
    errors: list[BaseException] = []
    stop_event = threading.Event()

    def _gpu_slot_worker(gpu_id: str) -> None:
        while not stop_event.is_set():
            try:
                idx, pid = task_queue.get_nowait()
            except queue.Empty:
                return
            out_file = per_method_dir / f"{pid}.json"
            log_file = per_method_dir / f"{pid}.log"
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--worker-profile",
                pid,
                "--model",
                args.model,
                "--video-path",
                str(Path(args.video_path).resolve()),
                "--question",
                args.question,
                "--worker-out",
                str(out_file),
            ]
            if args.frames:
                cmd.extend(["--frames", *(str(f) for f in args.frames)])

            env = os.environ.copy()
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

            with print_lock:
                print(f"=== [{idx}/{total}] Launching {pid} on GPU {gpu_id} ===", flush=True)

            try:
                with log_file.open("w", encoding="utf-8") as log_stream:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        log_stream.write(line)
                        log_stream.flush()
                        stripped = line.rstrip("\r\n")
                        if stripped and not stripped.startswith("Loading weights:"):
                            with print_lock:
                                sys.stdout.write(f"[GPU {gpu_id}] {stripped}\n")
                                sys.stdout.flush()
                    ret = proc.wait()
                if ret != 0:
                    raise RuntimeError(
                        f"Worker {pid} on GPU {gpu_id} exited with code {ret} (see {log_file})"
                    )
            except BaseException as exc:
                stop_event.set()
                with print_lock:
                    errors.append(exc)
                return
            finally:
                task_queue.task_done()

    threads = [
        threading.Thread(target=_gpu_slot_worker, args=(gid,), daemon=True)
        for gid in gpu_ids[: max(1, min(len(gpu_ids), total))]
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise errors[0]

    # Merge all completed per_method/*.json into canonical peak_memory_vs_frames.json
    merged_profiles: dict[str, Any] = {}
    for pid in CANONICAL_MERGE_ORDER:
        pfile = per_method_dir / f"{pid}.json"
        if pfile.exists():
            merged_profiles[pid] = json.loads(pfile.read_text(encoding="utf-8"))

    static_gibs = [
        v["model_static_gib"]
        for v in merged_profiles.values()
        if isinstance(v.get("model_static_gib"), (int, float))
    ]
    gpu_totals = [
        v["gpu_total_gib"]
        for v in merged_profiles.values()
        if isinstance(v.get("gpu_total_gib"), (int, float))
    ]
    max_tested_frames = max(
        (
            int(r["frames"])
            for v in merged_profiles.values()
            for r in (v.get("records") or [])
        ),
        default=3000,
    )
    summary = {
        "schema_version": 3,
        "experiment": "peak_gpu_memory_vs_input_frames_and_1h_kv_footprint",
        "execution_mode": "isolated_per_gpu_pool" if len(gpu_ids) > 1 else "single_gpu_sequential",
        "gpu_ids": gpu_ids,
        "model": args.model,
        "dataset": "rvs_ego",
        "video_path": args.video_path,
        "continuation_video_paths": list(CONTINUATION_VIDEO_RELS),
        "one_hour_frames_at_0_5_fps": 1800,
        "max_input_frames": max_tested_frames,
        "question": args.question,
        "median_model_static_gib": sorted(static_gibs)[len(static_gibs) // 2] if static_gibs else None,
        "gpu_capacity_gib": max(gpu_totals) if gpu_totals else None,
        "gpu_name": next((v.get("gpu_name") for v in merged_profiles.values() if v.get("gpu_name")), None),
        "styles": METHOD_STYLES,
        "profiles": merged_profiles,
    }
    combined_path = out_dir / "peak_memory_vs_frames.json"
    combined_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"=== Merged {len(merged_profiles)} profiles -> {combined_path} ===", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpus",
        "--gpu",
        dest="gpus",
        default="0,1",
        help="Comma-separated GPU IDs (one isolated worker subprocess per GPU, e.g. --gpus 0,1).",
    )
    parser.add_argument("--model", default="llava_ov_7b", choices=["llava_ov_7b"])
    parser.add_argument("--video-path", default=str(REPO_ROOT / DEFAULT_VIDEO_REL))
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--frames", type=int, nargs="+", default=None, help="Optional override of frame checkpoints.")
    parser.add_argument("--profiles", nargs="+", default=None, help="Optional subset of profile IDs.")
    parser.add_argument("--resume", action="store_true", help="Skip profiles already saved in outputs/per_method/.")
    parser.add_argument("--output-dir", default=str(THIS_DIR / "outputs"))

    parser.add_argument("--worker-profile", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.worker_profile:
        run_single_worker(
            profile_id=args.worker_profile,
            model_name=args.model,
            video_path=Path(args.video_path),
            question=args.question,
            frames_override=args.frames,
            out_file=Path(args.worker_out),
        )
    else:
        coordinate(args)


if __name__ == "__main__":
    main()
