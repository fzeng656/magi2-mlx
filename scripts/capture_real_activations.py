#!/usr/bin/env python3
"""Capture a bounded, real MAGI-2 Preview PreAdapter activation.

This intentionally avoids a full generation and Qwen/VAE downloads.  It uses
the official Preview sampler's *actual initial condition* (Gaussian video
latent channels) and applies the official checkpoint's ``pre_adapter`` video
linear weights.  Thus it is real-model-derived, but is explicitly *not*
encoder-derived: no Qwen text embedding or VAE encode ran.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


OFFICIAL_REPO = "https://github.com/SandAI-org/MAGI-2-preview"
OFFICIAL_COMMIT = "f68a0f9bbccbea56e0177a9bd912abc3b18ffe61"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_video_embedder(checkpoint_index: Path) -> tuple[np.ndarray, np.ndarray, Path]:
    # safe_open is essential: model-00002 is a multi-GB shard; do not materialize it.
    from safetensors import safe_open
    index = json.loads(checkpoint_index.read_text(encoding="utf-8"))
    weights = index["weight_map"]
    shard = checkpoint_index.parent / weights["pre_adapter.video_embedder.weight"]
    if weights["pre_adapter.video_embedder.bias"] != shard.name:
        raise ValueError("official video embedder weight/bias unexpectedly split across shards")
    with safe_open(str(shard), framework="np") as handle:
        weight = np.asarray(handle.get_tensor("pre_adapter.video_embedder.weight"), dtype=np.float32)
        bias = np.asarray(handle.get_tensor("pre_adapter.video_embedder.bias"), dtype=np.float32)
    if weight.shape != (12288, 48) or bias.shape != (12288,):
        raise ValueError(f"unexpected official video PreAdapter shapes: {weight.shape}, {bias.shape}")
    return weight, bias, shard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="official preview/model.safetensors.index.json")
    parser.add_argument("--output", required=True, type=Path, help="output .npz path")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--timestep", type=float, default=1000.0)
    parser.add_argument("--prompt", default="Phase 3B bounded real PreAdapter calibration capture")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    weight, bias, shard = _load_video_embedder(args.checkpoint)
    # Official inference_engine.py initializes video latent with torch.randn
    # (1, z_dim=48, latent_T, latent_H, latent_W).  With patch_size=1, each
    # selected video token is exactly one 48-channel vector before PreAdapter.
    rng = np.random.default_rng(args.seed)
    video_tokens = rng.standard_normal((args.tokens, 48), dtype=np.float32)
    activation = video_tokens @ weight.T + bias
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, activation=activation.astype(np.float32), video_latent_tokens=video_tokens)
    manifest = {
        "format": "magi2-activation-bundle", "version": 1,
        "name": "official-preview-video-noise-preadapter",
        "real_model_derived": True, "real_encoder_derived": False,
        "modality": 0, "timestep": args.timestep,
        "activation": {"key": "activation", "shape": list(activation.shape), "dtype": "float32"},
        "provenance": {
            "prompt": args.prompt, "seed": args.seed,
            "official_repo": OFFICIAL_REPO, "official_commit": OFFICIAL_COMMIT,
            "official_path": "inference/pipeline/inference_engine.py: latent=torch.randn; inference/model/magi2_preview.py:PreAdapter.video_embedder",
            "input": "bounded video-only selection of official initial Gaussian latent tokens, channels=48, patch_size=1",
            "real_components": ["Preview checkpoint pre_adapter.video_embedder.weight", "Preview checkpoint pre_adapter.video_embedder.bias"],
            "mocked_or_omitted": ["Qwen text encoder and tokenizer", "video VAE encode", "audio tokens", "text/audio conditioning", "full official CUDA pipeline"],
        },
        "sources": {"checkpoint_index": str(args.checkpoint.resolve()), "checkpoint_index_sha256": _sha256(args.checkpoint),
                    "pre_adapter_shard": str(shard.resolve()), "pre_adapter_shard_sha256": _sha256(shard)},
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"npz": str(args.output), "manifest": str(args.output.with_suffix('.json')),
                      "shape": list(activation.shape), "real_model_derived": True, "real_encoder_derived": False}))


if __name__ == "__main__":
    main()
