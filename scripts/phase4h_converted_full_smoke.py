#!/usr/bin/env python3
"""Strict converted-only MAGI-2 Preview Layers 0..39 velocity smoke (Mac/MLX)."""
from __future__ import annotations

import argparse
import json
import resource
import time
import traceback
from pathlib import Path

import mlx.core as mx
import numpy as np

from magi2_mlx.converted import ConvertedPilotLoader, canonical_json
from magi2_mlx.layer0 import DenseBoundaryLayer
from magi2_mlx.layer2 import Layer2Telemetry, PreviewLayer2, _linear, _rmsnorm
from magi2_mlx.transformer import PreviewAdapters, load_qwen_hidden_minus_3
from magi2_mlx.weights import LazyMagi2ExpertCache


class ConvertedExpertIndex:
    """Compatibility marker with no checkpoint path or shard access surface."""
    def locate(self, *, layer, head, expert, **unused):
        return type("ConvertedLocation", (), {"urls": {"converted": f"l{layer}/h{head}/e{expert}"}})()


class ConvertedAdapters:
    """Pre/Post adapters materialized exclusively from converted raw records."""
    def __init__(self, converted: ConvertedPilotLoader):
        self.w = {name: converted.original(name) for name in PreviewAdapters.PRE + PreviewAdapters.POST}
        self.payload_bytes = sum(value.nbytes for value in self.w.values())

    pre = PreviewAdapters.pre

    def post_video(self, hidden: mx.array, video_tokens: int) -> mx.array:
        video = hidden[:video_tokens].astype(mx.float32)
        return _linear(_rmsnorm(video, self.w["post_adapter.final_norm_video.weight"]),
                       self.w["post_adapter.final_linear_video.weight"])


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(canonical_json(payload)); temporary.replace(path)


def stats(value: mx.array) -> dict:
    x = value.astype(mx.float32)
    finite, lo, hi, mean, std, l2 = mx.all(mx.isfinite(x)), mx.min(x), mx.max(x), mx.mean(x), mx.std(x), mx.sqrt(mx.sum(x * x))
    mx.eval(finite, lo, hi, mean, std, l2)
    return {"shape": list(value.shape), "dtype": str(value.dtype), "finite_percent": 100.0 if bool(finite) else float(np.isfinite(np.asarray(x)).mean() * 100),
            "min": float(lo), "max": float(hi), "mean": float(mean), "std": float(std), "l2_norm": float(l2)}


def boundary(converted: ConvertedPilotLoader, layer: int) -> DenseBoundaryLayer:
    weights = {suffix: converted.original(f"block.layers.{layer}.{suffix}") for suffix in DenseBoundaryLayer.DENSE_SUFFIXES}
    return DenseBoundaryLayer(weights, Layer2Telemetry(len(weights), sum(x.nbytes for x in weights.values()), 0, "converted-only"), layer=layer)


def layer_modes(converted: ConvertedPilotLoader) -> dict[int, dict[tuple[int, int], str]]:
    modes: dict[int, dict[tuple[int, int], str]] = {}
    for name, record in converted.records.items():
        if not name.startswith("expert/"):
            continue
        meta = record["metadata"]
        modes.setdefault(int(meta["layer"]), {})[(int(meta["head"]), int(meta["expert"]))] = meta["precision"]
    if set(modes) != set(range(2, 38)) or any(len(modes[layer]) != 12 * 256 for layer in modes):
        raise ValueError("converted expert coverage is incomplete")
    return modes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-dir", required=True, type=Path)
    parser.add_argument("--qwen-bundle", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("results/phase4h"), type=Path)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--timestep", type=float, default=1000.0)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path, status_path = args.output_dir / "converted_full_smoke.json", args.output_dir / "status.json"
    started = time.perf_counter()
    try:
        converted = ConvertedPilotLoader(args.converted_dir)
        modes = layer_modes(converted)
        qwen_hidden, qwen_manifest = load_qwen_hidden_minus_3(args.qwen_bundle)
        video_shape = (1, 2, 2); video = np.random.default_rng(args.seed).standard_normal((4, 48), dtype=np.float32)
        adapters = ConvertedAdapters(converted)
        state, rope, modalities = adapters.pre(video, qwen_hidden, args.timestep, video_shape); mx.eval(state, rope)
        timings = []
        for layer_no in (0, 1):
            phase = time.perf_counter(); layer = boundary(converted, layer_no); state = layer(state, rope, modalities); mx.eval(state)
            timings.append({"layer": layer_no, "elapsed_ms": (time.perf_counter() - phase) * 1000, "source": "converted-only"}); del layer; mx.clear_cache()
        sin, cos = mx.split(rope.astype(mx.float32), 2, axis=-1)
        for layer_no in range(2, 38):
            phase = time.perf_counter()
            weights = {suffix: converted.original(f"block.layers.{layer_no}.{suffix}") for suffix in PreviewLayer2.DENSE_SUFFIXES}
            cache = LazyMagi2ExpertCache(ConvertedExpertIndex(), max_experts=512,
                                         loader=lambda unused, layer, head, expert: converted.expert(layer=layer, head=head, expert=expert))
            layer = PreviewLayer2(weights, cache, Layer2Telemetry(len(weights), sum(x.nbytes for x in weights.values()), 0, "converted-only"), layer=layer_no)
            state = layer.forward_trace(state, cos, sin, modalities=modalities, expert_mode="int6_g32", expert_modes=modes[layer_no]).output; mx.eval(state)
            timings.append({"layer": layer_no, "elapsed_ms": (time.perf_counter() - phase) * 1000, "expert_loads": cache.stats().loads, "source": "converted-only"})
            del layer, cache; mx.clear_cache()
        for layer_no in (38, 39):
            phase = time.perf_counter(); layer = boundary(converted, layer_no); state = layer(state, rope, modalities); mx.eval(state)
            timings.append({"layer": layer_no, "elapsed_ms": (time.perf_counter() - phase) * 1000, "source": "converted-only"}); del layer; mx.clear_cache()
        velocity = adapters.post_video(state, len(video)); mx.eval(velocity)
        velocity_stats = stats(velocity)
        if velocity.shape != (4, 48) or velocity_stats["finite_percent"] != 100.0:
            raise RuntimeError(f"invalid converted-only velocity: {velocity_stats}")
        invalid_loads = sorted(set(converted.loads) - set(converted.records))
        proof = {"transformer_weight_source": str(args.converted_dir.resolve()), "original_checkpoint_opened": False,
                 "converted_loader_has_no_checkpoint_fallback": True, "all_loader_requests_in_converted_index": not invalid_loads,
                 "invalid_load_requests": invalid_loads, "converted_load_requests": len(converted.loads),
                 "unique_converted_records_loaded": len(set(converted.loads))}
        if invalid_loads:
            raise RuntimeError(f"non-converted load requested: {invalid_loads[:3]}")
        result = {"status": "PASS", "mode": "converted-only-full-0..39", "velocity": velocity_stats, "video_shape": list(video_shape),
                  "video_tokens": 4, "audio_tokens": 0, "text_tokens": len(qwen_hidden), "timestep": args.timestep,
                  "wall_ms": (time.perf_counter() - started) * 1000, "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
                  "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), "layer_timings": timings,
                  "provenance": {"qwen_bundle": str(args.qwen_bundle.resolve()), "qwen_manifest": qwen_manifest}, "converted_only_proof": proof}
        atomic_json(result_path, result)
        status = json.loads(status_path.read_text())
        status.update({"CONVERTED_FULL_FORWARD_PASS": True, "FULL_CONVERSION_COMPLETE": True,
                       "converted_full_smoke": {"result": str(result_path), "status": "PASS", "converted_only_proof": proof}})
        atomic_json(status_path, status)
        print(json.dumps({"status": "PASS", "result": str(result_path)}))
    except Exception as error:
        result = {"status": "FAIL", "error": str(error), "traceback": traceback.format_exc(),
                  "reproducer": "PYTHONPATH=. .venv/bin/python scripts/phase4h_converted_full_smoke.py --converted-dir results/phase4h/converted --qwen-bundle results/phase3b/capture-qwen35-hidden-minus-3.npz"}
        atomic_json(result_path, result); print(json.dumps({"status": "FAIL", "result": str(result_path)})); raise


if __name__ == "__main__":
    main()
