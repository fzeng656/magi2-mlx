#!/usr/bin/env python3
"""Mac-only genuine Preview transformer velocity smoke (no sampler or VAE)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time
import traceback

import mlx.core as mx
import numpy as np

from magi2_mlx.layer0 import DenseBoundaryLayer
from magi2_mlx.transformer import (PreviewAdapters, PreviewTransformer, load_qwen_hidden_minus_3,
                                   telemetry_json)
from magi2_mlx.weights import LocalMagi2CheckpointIndex, LocalShardReader


def stats(value: mx.array) -> dict[str, float | bool | list[int]]:
    x = value.astype(mx.float32)
    values = [mx.all(mx.isfinite(x)), mx.min(x), mx.max(x), mx.mean(x), mx.std(x), mx.sqrt(mx.sum(x * x))]
    mx.eval(*values)
    return {"shape": list(value.shape), "finite": bool(values[0]), "min": float(values[1]), "max": float(values[2]),
            "mean": float(values[3]), "std": float(values[4]), "l2_norm": float(values[5])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--qwen-bundle", required=True, type=Path)
    parser.add_argument("--expert-plan", required=True, type=Path)
    parser.add_argument("--output-dir", default="results/phase4f", type=Path)
    parser.add_argument("--boundary-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--timestep", type=float, default=1000.0)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.output_dir / "status.json"
    try:
        qwen_hidden, manifest = load_qwen_hidden_minus_3(args.qwen_bundle)
        # Smallest real video grid: patch-size-one latent noise, 1x2x2 = four tokens.
        video_shape = (1, 2, 2); rng = np.random.default_rng(args.seed)
        video = rng.standard_normal((4, 48), dtype=np.float32)
        index = LocalMagi2CheckpointIndex.from_path(args.index)
        if args.boundary_only:
            rows = []
            with LocalShardReader(index, max_open_shards=3) as reader:
                adapters = PreviewAdapters(index, reader); state, rope, modalities = adapters.pre(video, qwen_hidden, args.timestep, video_shape)
                for number in (0, 1, 38, 39):
                    started = time.perf_counter(); block = DenseBoundaryLayer.from_local(index, reader, layer=number)
                    y = block(state, rope, modalities); mx.eval(y)
                    rows.append({"layer": number, "elapsed_ms": (time.perf_counter() - started) * 1000,
                                 "dense_payload_bytes": block.telemetry.dense_payload_bytes, **stats(y)})
                    del block
            result = {"status": "PASS", "mode": "real-boundary-only", "video_shape": list(video_shape), "text_tokens": len(qwen_hidden), "layers": rows}
        else:
            started = time.perf_counter(); transformer = PreviewTransformer(index, expert_modes=PreviewTransformer.expert_plan(args.expert_plan))
            velocity, telemetry = transformer.forward(video, qwen_hidden, timestep=args.timestep, video_shape=video_shape)
            elapsed = (time.perf_counter() - started) * 1000
            velocity_stats = stats(velocity)
            if velocity.shape != (4, 48) or not velocity_stats["finite"]:
                raise RuntimeError(f"invalid genuine velocity: {velocity_stats}")
            np.savez_compressed(args.output_dir / "velocity.npz", velocity=np.asarray(velocity.astype(mx.float32)), video_noise=video)
            result = {"status": "PASS", "mode": "genuine-real-checkpoint", "velocity": velocity_stats,
                      "video_shape": list(video_shape), "video_tokens": 4, "audio_tokens": 0, "text_tokens": len(qwen_hidden),
                      "timestep": args.timestep, "wall_ms": elapsed, "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
                      "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), "layers": telemetry_json(telemetry),
                      "provenance": {"qwen_bundle": str(args.qwen_bundle), "qwen_manifest": manifest, "checkpoint": str(args.index), "expert_plan": str(args.expert_plan)}}
        status_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"status": result["status"], "output": str(status_path), "mode": result["mode"]}))
    except Exception as error:
        result = {"status": "BLOCKED", "error": str(error), "traceback": traceback.format_exc(),
                  "reproducer": "PYTHONPATH=. .venv/bin/python scripts/phase4f_real_velocity.py --index weights/MAGI-2-preview/preview/model.safetensors.index.json --qwen-bundle results/phase3b/capture-qwen35-hidden-minus-3.npz --expert-plan results/phase3d/expert_precision_plan.json"}
        status_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        raise


if __name__ == "__main__":
    main()
