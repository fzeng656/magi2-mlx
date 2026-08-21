"""Dependency-free, executable constants for the *official Preview* block.

This is intentionally a contract, not a partial forward implementation.  It
keeps the MLX loader/implementation boundary honest until the dense and MHC
paths are implemented together.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PreviewLayer2Shapes:
    """Observed Layer-2 shapes from the official Preview safetensors headers."""
    hidden_size: int = 3072
    streams: int = 4
    block_width: int = 12288
    stream_hidden_size: int = 3072
    query_heads: int = 24
    qkv_heads: int = 24
    attention_head_dim: int = 128
    moe_heads: int = 12
    moe_head_dim: int = 256
    experts_per_head: int = 256
    top_k: int = 6
    expert_intermediate_size: int = 1280


LAYER2_TENSOR_SHAPES: dict[str, tuple[str, tuple[int, ...]]] = {
    "attention.pre_norm.weight": ("F32", (3072,)),
    "attention.linear_g.weight": ("BF16", (24, 3072)),
    "attention.linear_qkv.weight": ("BF16", (9216, 3072)),
    "attention.linear_proj.weight": ("BF16", (3072, 3072)),
    "attention.q_norm.weight": ("F32", (128,)),
    "attention.k_norm.weight": ("F32", (128,)),
    "attention.sinks": ("F32", (1, 24)),
    "mhc_alpha_pre_attn": ("F32", (1,)),
    "mhc_alpha_post_attn": ("F32", (1,)),
    "mhc_alpha_res_attn": ("F32", (1,)),
    "mhc_alpha_pre_mlp": ("F32", (1,)),
    "mhc_alpha_post_mlp": ("F32", (1,)),
    "mhc_alpha_res_mlp": ("F32", (1,)),
    "mhc_bias_pre_attn": ("F32", (4,)),
    "mhc_bias_post_attn": ("F32", (4,)),
    "mhc_bias_res_attn": ("F32", (4, 4)),
    "mhc_bias_pre_mlp": ("F32", (4,)),
    "mhc_bias_post_mlp": ("F32", (4,)),
    "mhc_bias_res_mlp": ("F32", (4, 4)),
    "mhc_norm.weight": ("F32", (12288,)),
    "mhc_phi_fused_attn": ("F32", (12288, 24)),
    "mhc_phi_fused_mlp": ("F32", (12288, 24)),
    "mlp.pre_norm.weight": ("F32", (9216,)),
    "mlp.split_linear.weight": ("BF16", (3072, 3072)),
    "mlp.merge_linear.weight": ("BF16", (3072, 3072)),
    "mlp.moe_mlp.gate": ("F32", (3072, 256)),
    "mlp.moe_mlp.router.expert_bias": ("F32", (3072,)),
    "mlp.moe_mlp.W_gate": ("BF16", (3072, 256, 1280)),
    "mlp.moe_mlp.W_up": ("BF16", (3072, 256, 1280)),
    "mlp.moe_mlp.W_down": ("BF16", (3072, 1280, 256)),
    "mlp.shared_expert_fc1.weight": ("BF16", (2560, 3072)),
    "mlp.shared_expert_fc2.weight": ("BF16", (3072, 1280)),
    "mlp.modality_specific_shared_expert_fc1.weight": ("BF16", (7680, 3072)),
    "mlp.modality_specific_shared_expert_fc2.weight": ("BF16", (9216, 1280)),
}


def layer_tensor_name(layer: int, suffix: str) -> str:
    """Return an official `block.layers.<L>` tensor name without aliasing."""
    if layer < 0:
        raise ValueError("layer must be non-negative")
    if suffix not in LAYER2_TENSOR_SHAPES:
        raise KeyError(f"unknown Preview block tensor suffix: {suffix}")
    return f"block.layers.{layer}.{suffix}"


def validate_layer2_header(entries: dict[str, dict[str, object]]) -> None:
    """Validate the checkpoint metadata needed to start a real Layer-2 port.

    `entries` is the subset of a safetensors JSON header keyed by full official
    name; payload bytes are never read.
    """
    for suffix, (dtype, shape) in LAYER2_TENSOR_SHAPES.items():
        name = layer_tensor_name(2, suffix)
        spec = entries.get(name)
        if not isinstance(spec, dict):
            raise KeyError(f"missing official Preview tensor: {name}")
        if spec.get("dtype") != dtype or tuple(spec.get("shape", ())) != shape:
            raise ValueError(f"unexpected Preview tensor contract for {name}: {spec!r}")
