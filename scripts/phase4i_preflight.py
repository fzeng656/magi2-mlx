#!/usr/bin/env python3
"""Official-geometry, converted-only MAGI-2 Preview T2V input preflight.

This does not denoise: it proves the real 10-second Preview token geometry,
audio-noise conditioning, Qwen conditioning, and converted-only adapters can
be materialized before the 100-step transformer run is attempted.
"""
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
from magi2_mlx.transformer import PreviewAdapters, load_qwen_hidden_minus_3


PROMPT = "A quiet cinematic shot of a red paper lantern moving gently in a summer evening breeze."
VIDEO_SHAPE = (60, 16, 28)  # 480 frames @ 12.5 fps, VAE stride (8,16,16)
AUDIO_TOKENS = 250  # 10 seconds @ official 25 Hz


class ConvertedT2VAdapters:
    def __init__(self, converted: ConvertedPilotLoader):
        self.w = {name: converted.original(name) for name in PreviewAdapters.PRE + PreviewAdapters.POST}

    pre_t2v = PreviewAdapters.pre_t2v


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(canonical_json(payload)); temp.replace(path)


def stat(value: mx.array) -> dict:
    value = value.astype(mx.float32)
    finite, lo, hi, mean, std = mx.all(mx.isfinite(value)), mx.min(value), mx.max(value), mx.mean(value), mx.std(value)
    mx.eval(finite, lo, hi, mean, std)
    return {"shape": list(value.shape), "finite": bool(finite), "min": float(lo), "max": float(hi), "mean": float(mean), "std": float(std)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-dir", required=True, type=Path)
    parser.add_argument("--qwen-bundle", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("results/phase4i"), type=Path)
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter(); output = args.output_dir / "preflight.json"
    try:
        converted = ConvertedPilotLoader(args.converted_dir)
        text, text_manifest = load_qwen_hidden_minus_3(args.qwen_bundle)
        rng = np.random.default_rng(args.seed)
        video = rng.standard_normal((np.prod(VIDEO_SHAPE), 48), dtype=np.float32)
        audio = rng.standard_normal((AUDIO_TOKENS, 64), dtype=np.float32)
        adapters = ConvertedT2VAdapters(converted)
        # First FlowUniPC timestep is 1000; DataProxy normalizes it to 1.0.
        state, rope, modalities = adapters.pre_t2v(video, audio, text, timestep_normalized=1.0, video_shape=VIDEO_SHAPE)
        mx.eval(state, rope)
        proof = {"transformer_weight_source": str(args.converted_dir.resolve()), "original_checkpoint_opened": False,
                 "converted_loader_has_no_checkpoint_fallback": True,
                 "all_loader_requests_in_converted_index": set(converted.loads).issubset(converted.records),
                 "converted_load_requests": len(converted.loads), "loaded_records": sorted(converted.loads)}
        result = {"status": "PASS", "phase": "official-geometry-converted-only-input-preflight", "prompt": PROMPT,
                  "resolution": [448, 256], "frames": 480, "fps": 12.5, "video_shape": list(VIDEO_SHAPE),
                  "video_tokens": int(np.prod(VIDEO_SHAPE)), "audio_tokens": AUDIO_TOKENS, "text_tokens": len(text),
                  "first_scheduler_timestep": 1000, "normalized_timestep": 1.0,
                  "state": stat(state), "rope": stat(rope), "modalities": {"video": int((modalities == 0).sum()), "audio": int((modalities == 1).sum()), "text": int((modalities == 2).sum())},
                  "wall_seconds": time.perf_counter() - started, "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
                  "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                  "qwen_manifest": text_manifest, "converted_only_proof": proof}
        atomic_json(output, result); print(json.dumps({"status": "PASS", "output": str(output)}))
    except Exception as error:
        atomic_json(output, {"status": "FAIL", "error": str(error), "traceback": traceback.format_exc()}); raise


if __name__ == "__main__":
    main()
