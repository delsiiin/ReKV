"""Unified method styling and non-invasive persistent KV Cache memory accounting.

All baseline configurations follow `run_methods.sh` on `llava_ov_7b` + `rvs_ego`;
only `SuPr-KV` varies `budget_tokens` (with matching `qa_budget_tokens`). All functions are strictly read-only over
external repository objects.
"""
from __future__ import annotations

from dataclasses import is_dataclass
from typing import Any

GIB = float(1024 ** 3)
MIB = float(1024 ** 2)

# Coherent publication-grade palette (consistent across Subplots a & b).
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "suprkv": {
        "display": "SuPr-KV (Ours)",
        "color": "#0072B2",
        "marker": "*",
        "linestyle": "-",
        "linewidth": 2.3,
        "markersize": 9.2,
        "zorder": 9,
    },
    "streamingtom": {
        "display": "StreamingTOM",
        "color": "#E377C2",
        "marker": "P",
        "linestyle": "-",
        "linewidth": 1.8,
        "markersize": 6.4,
        "zorder": 6,
    },
    "livevlm": {
        "display": "LiveVLM",
        "color": "#0B7285",
        "marker": "p",
        "linestyle": "-",
        "linewidth": 1.8,
        "markersize": 6.2,
        "zorder": 6,
    },
    "infinipot": {
        "display": "InfiniPot-V",
        "color": "#2CA02C",
        "marker": "v",
        "linestyle": "-.",
        "linewidth": 1.75,
        "markersize": 6.0,
        "zorder": 5,
    },
    "streamkv": {
        "display": "StreamKV",
        "color": "#E69F00",
        "marker": "^",
        "linestyle": "-.",
        "linewidth": 1.8,
        "markersize": 6.0,
        "zorder": 5,
    },
    "rekv": {
        "display": "ReKV",
        "color": "#D55E00",
        "marker": "s",
        "linestyle": "--",
        "linewidth": 1.8,
        "markersize": 5.6,
        "zorder": 5,
    },
    "mukv": {
        "display": "MuKV",
        "color": "#6A3D9A",
        "marker": "D",
        "linestyle": "--",
        "linewidth": 1.8,
        "markersize": 5.6,
        "zorder": 5,
    },
    "hermes": {
        "display": "HERMES",
        "color": "#8C564B",
        "marker": "o",
        "linestyle": "-",
        "linewidth": 1.8,
        "markersize": 5.8,
        "zorder": 6,
    },
    "native": {
        "display": "Full-KV",
        "color": "#2B2B2B",
        "marker": "X",
        "linestyle": ":",
        "linewidth": 1.9,
        "markersize": 6.0,
        "zorder": 7,
    },
}


def unique_tensor_bytes(
    value: Any,
    *,
    device_type: str | None = None,
    seen: set[int] | None = None,
    storages: set[tuple[str, int, int]] | None = None,
) -> int:
    """Compute unique underlying tensor storage bytes without double-counting views."""
    import torch

    if value is None:
        return 0
    seen = set() if seen is None else seen
    storages = set() if storages is None else storages
    obj_id = id(value)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    if isinstance(value, torch.Tensor):
        if device_type is not None and value.device.type != device_type:
            return 0
        storage = value.untyped_storage()
        nbytes = int(storage.nbytes())
        if nbytes == 0:
            return 0
        identity = (str(value.device), int(storage.data_ptr()), nbytes)
        if identity in storages:
            return 0
        storages.add(identity)
        return nbytes

    if hasattr(value, "layers") and isinstance(getattr(value, "layers"), (list, tuple)):
        total = 0
        for layer in value.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if t is not None:
                    total += unique_tensor_bytes(t, device_type=device_type, seen=seen, storages=storages)
        return total

    if hasattr(value, "key_cache") and hasattr(value, "value_cache"):
        return unique_tensor_bytes(
            (value.key_cache, value.value_cache),
            device_type=device_type,
            seen=seen,
            storages=storages,
        )

    if is_dataclass(value):
        return unique_tensor_bytes(vars(value), device_type=device_type, seen=seen, storages=storages)
    if isinstance(value, dict):
        return sum(
            unique_tensor_bytes(v, device_type=device_type, seen=seen, storages=storages)
            for v in value.values()
        )
    if isinstance(value, (list, tuple, set)):
        return sum(
            unique_tensor_bytes(v, device_type=device_type, seen=seen, storages=storages)
            for v in value
        )
    return 0


def measure_persistent_kv(method_family: str, runtime: Any, *, native_last_kv_bytes: int = 0) -> dict[str, Any]:
    """Measure persistent KV Cache memory (GPU + CPU Offload combined) in bytes."""
    if method_family == "suprkv":
        stats = runtime.memory_stats()
        gpu_bytes = int(stats.get("persistent_cuda_bytes", stats.get("persistent_tensor_bytes", 0)))
        cpu_bytes = int(stats.get("offloaded_tensor_bytes", 0))
        total_bytes = gpu_bytes + cpu_bytes
        bits = {str(k): int(v) for k, v in (stats.get("bits") or {}).items()}
        head_bits = {str(k): int(v) for k, v in (stats.get("head_bits") or {}).items()}
        return {
            "total_bytes": total_bytes,
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": cpu_bytes,
            "managed_total_bytes": int(stats.get("persistent_bytes", 0)) + int(stats.get("offloaded_bytes", 0)),
            "retained_frames": int(stats.get("retained_frames", 0)),
            "bits": bits,
            "head_bits": head_bits,
        }

    if method_family in ("rekv", "streamkv"):
        kv_cache = getattr(runtime, "kv_cache", None) or []
        cpu_bytes = int(sum(cm.calculate_cpu_memory() for cm in kv_cache))
        seen: set[int] = set()
        storages: set[tuple[str, int, int]] = set()
        gpu_init_rem = 0
        gpu_index_active = 0
        gpu_unoffloaded_local = 0
        gpu_pool_bytes = 0
        total_blocks = 0
        for cm in kv_cache:
            if not getattr(cm, "initialized", False):
                continue
            gpu_init_rem += unique_tensor_bytes(
                (cm.init_k, cm.init_v, cm.global_remainder),
                device_type="cuda",
                seen=seen,
                storages=storages,
            )
            for vec in cm.block_k:
                gpu_index_active += int(vec.length) * int(vec.hidden_size) * int(vec.data.element_size())
            if not getattr(cm, "init_exc", False):
                gpu_unoffloaded_local += unique_tensor_bytes(
                    (cm.local_k, cm.local_v),
                    device_type="cuda",
                    seen=seen,
                    storages=storages,
                )
            gpu_pool_bytes += unique_tensor_bytes(
                (cm.cuda_cache.data, cm.global_buffer, cm.local_k, cm.local_v),
                device_type="cuda",
            )
            total_blocks += sum(len(u_blocks) for u_blocks in cm.global_blocks)
        gpu_bytes = gpu_init_rem + gpu_index_active + gpu_unoffloaded_local
        return {
            "total_bytes": cpu_bytes + gpu_bytes,
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": cpu_bytes,
            "gpu_working_pool_bytes": gpu_pool_bytes,
            "avg_blocks_per_layer": (total_blocks / len(kv_cache)) if kv_cache else 0.0,
        }

    if method_family == "streamingtom":
        layers = getattr(runtime, "memory", None) or []
        payload = [
            (m.prefix, [(b.group_keys, b.kv) for b in m.blocks])
            for m in layers
        ]
        gpu_bytes = unique_tensor_bytes(payload, device_type="cuda")
        retained_frames = sum(len(b.group_keys) for b in layers[0].blocks) if layers else 0
        return {
            "total_bytes": gpu_bytes,
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": 0,
            "retained_frames": int(retained_frames),
        }

    if method_family == "livevlm":
        video_cache = getattr(runtime, "video_cache", None) or []
        gpu_bytes = unique_tensor_bytes(video_cache, device_type="cuda")
        seq_tokens = int(video_cache[0][0].size(2)) if video_cache else 0
        return {
            "total_bytes": gpu_bytes,
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": 0,
            "cached_tokens_per_layer": seq_tokens,
        }

    if method_family == "infinipot":
        prefill_cache = getattr(runtime, "_prefill_cache", None)
        gpu_bytes = unique_tensor_bytes(prefill_cache, device_type="cuda")
        seq_tokens = int(prefill_cache.get_seq_length()) if prefill_cache is not None else 0
        return {
            "total_bytes": gpu_bytes,
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": 0,
            "cached_tokens_per_layer": seq_tokens,
        }

    if method_family == "mukv":
        init_kv = getattr(runtime, "init_kv_cache", None)
        gpu_bytes = unique_tensor_bytes(init_kv, device_type="cuda")
        store = getattr(runtime, "multigran_kv_store", None)
        kv_stores = getattr(store, "kv_stores", None) or {}
        cpu_payload = [
            (s.get("keys"), s.get("repr_vectors"))
            for s in kv_stores.values()
        ]
        cpu_bytes = unique_tensor_bytes(cpu_payload, device_type="cpu")
        blocks_per_gran = {
            str(gran): len(s.get("keys") or [])
            for gran, s in kv_stores.items()
        }
        return {
            "total_bytes": cpu_bytes + gpu_bytes,
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": cpu_bytes,
            "blocks_per_granularity": blocks_per_gran,
        }

    if method_family == "hermes":
        kv_cache = getattr(runtime, "kv_cache", None)
        gpu_bytes = unique_tensor_bytes(kv_cache, device_type="cuda")
        seq_lens = [
            int(layer.keys.size(2))
            for layer in getattr(kv_cache, "layers", [])
            if getattr(layer, "keys", None) is not None
        ]
        return {
            "total_bytes": gpu_bytes,
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": 0,
            "avg_cached_tokens_per_layer": (sum(seq_lens) / len(seq_lens)) if seq_lens else 0.0,
            "max_cached_tokens_per_layer": max(seq_lens) if seq_lens else 0,
        }

    if method_family == "native":
        embed_bytes = unique_tensor_bytes(getattr(runtime, "frames", None), device_type="cuda")
        return {
            "total_bytes": int(native_last_kv_bytes),
            "gpu_bytes": int(native_last_kv_bytes),
            "cpu_bytes": 0,
            "stored_visual_embeddings_bytes": embed_bytes,
        }

    raise ValueError(f"Unsupported method_family: {method_family}")
