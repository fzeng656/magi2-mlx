#!/usr/bin/env python3
"""Capture bounded, real MAGI-2 Preview PreAdapter activations.

Two deliberately distinct sources are supported:

* the Preview sampler's initial Gaussian video latent (model-derived only),
* the official local Qwen3.5 text encoder, using ``hidden_states[-3]`` and
  the real Preview ``pre_adapter.text_embedder`` (encoder-derived).

Neither mode runs a sampler or downloads weights.  The manifest says exactly
which mode created a bundle so calibration cannot confuse the two.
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


def _load_embedder(checkpoint_index: Path, modality: str,
                   expected_input_width: int) -> tuple[np.ndarray, np.ndarray, Path]:
    # safe_open is essential: model-00002 is a multi-GB shard; do not materialize it.
    from safetensors import safe_open
    index = json.loads(checkpoint_index.read_text(encoding="utf-8"))
    weights = index["weight_map"]
    weight_name = f"pre_adapter.{modality}_embedder.weight"
    bias_name = f"pre_adapter.{modality}_embedder.bias"
    shard = checkpoint_index.parent / weights[weight_name]
    if weights[bias_name] != shard.name:
        raise ValueError(f"official {modality} embedder weight/bias unexpectedly split across shards")
    with safe_open(str(shard), framework="np") as handle:
        weight = np.asarray(handle.get_tensor(weight_name), dtype=np.float32)
        bias = np.asarray(handle.get_tensor(bias_name), dtype=np.float32)
    if weight.shape != (12288, expected_input_width) or bias.shape != (12288,):
        raise ValueError(f"unexpected official {modality} PreAdapter shapes: {weight.shape}, {bias.shape}")
    return weight, bias, shard


def _encode_qwen_hidden_minus_3(model_path: Path, prompt: str, device: str) -> np.ndarray:
    """Run the official Qwen3.5 text path and return the requested 5120-wide state.

    This mirrors ``inference/model/qwen35.py``: the official Qwen3.5 text
    class receives the local tokenizer IDs with hidden-state output enabled.
    ``-3`` is explicit rather than using a model's last state so later
    calibration results retain the exact requested layer-selection contract.
    """
    import torch
    from tokenizers import Regex, pre_tokenizers
    from transformers import AutoTokenizer, Qwen3_5TextModel

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="right", local_files_only=True)
    # Preserve the official wrapper's CJK splitting before its existing
    # tokenizer pre-tokenizer.  It is harmless for ordinary English prompts.
    original_pre_tokenizer = tokenizer.backend_tokenizer.pre_tokenizer
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            pattern=Regex(r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"),
            behavior="isolated"),
        original_pre_tokenizer,
    ])
    target = torch.device(device)
    loader_args = {"torch_dtype": torch.bfloat16, "local_files_only": True,
                   "low_cpu_mem_usage": True}
    try:
        # This is the class used by the pinned official wrapper.
        model = Qwen3_5TextModel.from_pretrained(model_path, **loader_args)
    except AttributeError as error:
        # Transformers 5.3.0 currently parses this checkpoint's outer
        # Qwen3_5Config for the text-only class.  Its full local model owns
        # the same ``model.language_model`` text module and checkpoint keys.
        if "vocab_size" not in str(error):
            raise
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **loader_args).model.language_model
    model = model.to(target).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    encoded = tokenizer([prompt], return_tensors="pt", padding="longest", truncation=True,
                        max_length=7000).to(target)
    with torch.inference_mode():
        output = model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
                       output_hidden_states=True, return_dict=True)
    hidden = output.hidden_states[-3]
    if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] != 5120:
        raise ValueError(f"unexpected Qwen3.5 hidden_states[-3] shape: {tuple(hidden.shape)}")
    return hidden[0].float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="official preview/model.safetensors.index.json")
    parser.add_argument("--output", required=True, type=Path, help="output .npz path")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--timestep", type=float, default=1000.0)
    parser.add_argument("--prompt", default="Phase 3B bounded real PreAdapter calibration capture")
    parser.add_argument("--text-encoder", type=Path,
                        help="fully downloaded official Qwen3.5 encoder directory; enables encoder-derived text mode")
    parser.add_argument("--device", default="mps", help="PyTorch device for --text-encoder (default: mps)")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.text_encoder:
        text_hidden = _encode_qwen_hidden_minus_3(args.text_encoder, args.prompt, args.device)
        weight, bias, shard = _load_embedder(args.checkpoint, "text", 5120)
        activation = text_hidden @ weight.T + bias
        bundle_name, modality = "official-qwen35-hidden-minus-3-text-preadapter", 2
        payload = {"qwen_hidden_states_minus_3": text_hidden}
        real_encoder_derived = True
        input_description = "official local Qwen3.5 tokenizer/text encoder hidden_states[-3], width=5120"
        components = ["official Qwen3.5 tokenizer", "official Qwen3.5TextModel hidden_states[-3]",
                      "Preview checkpoint pre_adapter.text_embedder.weight", "Preview checkpoint pre_adapter.text_embedder.bias"]
        omitted = ["video VAE encode", "audio tokens", "full official CUDA pipeline"]
    else:
        weight, bias, shard = _load_embedder(args.checkpoint, "video", 48)
        # Official inference_engine.py initializes video latent with torch.randn
        # (1, z_dim=48, latent_T, latent_H, latent_W).  With patch_size=1, each
        # selected video token is exactly one 48-channel vector before PreAdapter.
        rng = np.random.default_rng(args.seed)
        video_tokens = rng.standard_normal((args.tokens, 48), dtype=np.float32)
        activation = video_tokens @ weight.T + bias
        bundle_name, modality = "official-preview-video-noise-preadapter", 0
        payload = {"video_latent_tokens": video_tokens}
        real_encoder_derived = False
        input_description = "bounded video-only selection of official initial Gaussian latent tokens, channels=48, patch_size=1"
        components = ["Preview checkpoint pre_adapter.video_embedder.weight", "Preview checkpoint pre_adapter.video_embedder.bias"]
        omitted = ["Qwen text encoder and tokenizer", "video VAE encode", "audio tokens", "text/audio conditioning", "full official CUDA pipeline"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, activation=activation.astype(np.float32), **payload)
    manifest = {
        "format": "magi2-activation-bundle", "version": 1,
        "name": bundle_name,
        "real_model_derived": True, "real_encoder_derived": real_encoder_derived,
        "modality": modality, "timestep": args.timestep,
        "activation": {"key": "activation", "shape": list(activation.shape), "dtype": "float32"},
        "provenance": {
            "prompt": args.prompt, "seed": args.seed,
            "official_repo": OFFICIAL_REPO, "official_commit": OFFICIAL_COMMIT,
            "official_path": ("inference/model/qwen35.py: Qwen3_5TextModel output_hidden_states=True; "
                              "hidden_states[-3]; inference/model/magi2_preview.py:PreAdapter.text_embedder"
                              if real_encoder_derived else
                              "inference/pipeline/inference_engine.py: latent=torch.randn; inference/model/magi2_preview.py:PreAdapter.video_embedder"),
            "input": input_description,
            "real_components": components,
            "mocked_or_omitted": omitted,
        },
        "sources": {"checkpoint_index": str(args.checkpoint.resolve()), "checkpoint_index_sha256": _sha256(args.checkpoint),
                    "pre_adapter_shard": str(shard.resolve()), "pre_adapter_shard_sha256": _sha256(shard)},
    }
    if args.text_encoder:
        manifest["sources"]["text_encoder"] = str(args.text_encoder.resolve())
        for filename in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
            candidate = args.text_encoder / filename
            if candidate.is_file():
                manifest["sources"][f"text_encoder_{filename}_sha256"] = _sha256(candidate)
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"npz": str(args.output), "manifest": str(args.output.with_suffix('.json')),
                      "shape": list(activation.shape), "real_model_derived": True,
                      "real_encoder_derived": real_encoder_derived}))


if __name__ == "__main__":
    main()
