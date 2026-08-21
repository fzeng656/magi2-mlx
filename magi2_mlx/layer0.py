"""Real MAGI-2 Preview Layer-0 dense multimodal MLX block.

Layer 0 is a boundary layer: unlike Layers 2--37 it is a three-modality
dense SwiGLU7 layer, but it retains the four-stream MHC residual contract.
The input and output are the official virtual-width PreAdapter activations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import mlx.core as mx

from .layer2 import (HEAD_DIM, HEADS, HIDDEN, STREAMS, Layer2Telemetry,
                     PreviewMHC, _grouped_linear, _grouped_rmsnorm, _linear)
from .model import apply_rope, swiglu7
from .weights import LocalMagi2CheckpointIndex, LocalShardReader, LocalTensorLoader


INTERMEDIATE = 8192
ROTARY_DIM = 96
SUPPORTED_BOUNDARY_LAYERS = (0, 1, 38, 39)

LAYER0_TENSOR_SHAPES: dict[str, tuple[str, tuple[int, ...]]] = {
    "attention.pre_norm.weight": ("F32", (3 * HIDDEN,)),
    "attention.linear_g.weight": ("BF16", (3 * HEADS, HIDDEN)),
    "attention.linear_qkv.weight": ("BF16", (3 * HIDDEN * 3, HIDDEN)),
    "attention.linear_proj.weight": ("BF16", (3 * HIDDEN, HIDDEN)),
    "attention.q_norm.weight": ("F32", (3 * HEAD_DIM,)),
    "attention.k_norm.weight": ("F32", (3 * HEAD_DIM,)),
    "attention.sinks": ("F32", (1, HEADS)),
    "mhc_alpha_pre_attn": ("F32", (1,)), "mhc_alpha_post_attn": ("F32", (1,)),
    "mhc_alpha_res_attn": ("F32", (1,)), "mhc_alpha_pre_mlp": ("F32", (1,)),
    "mhc_alpha_post_mlp": ("F32", (1,)), "mhc_alpha_res_mlp": ("F32", (1,)),
    "mhc_bias_pre_attn": ("F32", (STREAMS,)), "mhc_bias_post_attn": ("F32", (STREAMS,)),
    "mhc_bias_res_attn": ("F32", (STREAMS, STREAMS)), "mhc_bias_pre_mlp": ("F32", (STREAMS,)),
    "mhc_bias_post_mlp": ("F32", (STREAMS,)), "mhc_bias_res_mlp": ("F32", (STREAMS, STREAMS)),
    "mhc_norm.weight": ("F32", (3 * STREAMS * HIDDEN,)),
    # MHC norm is modality-grouped, while phi itself is shared across groups.
    "mhc_phi_fused_attn": ("F32", (STREAMS * HIDDEN, STREAMS * (STREAMS + 2))),
    "mhc_phi_fused_mlp": ("F32", (STREAMS * HIDDEN, STREAMS * (STREAMS + 2))),
    "mlp.pre_norm.weight": ("F32", (3 * HIDDEN,)),
    "mlp.up_gate_proj.weight": ("BF16", (3 * INTERMEDIATE * 2, HIDDEN)),
    "mlp.down_proj.weight": ("BF16", (3 * HIDDEN, INTERMEDIATE)),
}


def apply_preview_rope(q_or_k: mx.array, rope: mx.array) -> mx.array:
    """Apply Preview's 96-D Fourier RoPE, retaining each head's 32-D tail."""
    if q_or_k.ndim != 3 or q_or_k.shape[1:] != (HEADS, HEAD_DIM):
        raise ValueError("Preview Q/K must be (tokens,24,128)")
    if rope.shape != (q_or_k.shape[0], ROTARY_DIM):
        raise ValueError("Preview Layer 0 RoPE must be (tokens,96)")
    sin, cos = mx.split(rope.astype(mx.float32), 2, axis=-1)
    return apply_rope(q_or_k[None], cos, sin)[0].astype(q_or_k.dtype)


@dataclass(frozen=True)
class DenseBoundaryTrace:
    attention: mx.array
    mlp: mx.array
    output: mx.array


class DenseBoundaryLayer:
    """Exact reusable dense multimodal Preview boundary layer (Layer 0)."""
    DENSE_SUFFIXES = (
        "attention.pre_norm.weight", "attention.linear_g.weight", "attention.linear_qkv.weight",
        "attention.linear_proj.weight", "attention.q_norm.weight", "attention.k_norm.weight", "attention.sinks",
        "mhc_alpha_pre_attn", "mhc_alpha_post_attn", "mhc_alpha_res_attn", "mhc_alpha_pre_mlp",
        "mhc_alpha_post_mlp", "mhc_alpha_res_mlp", "mhc_bias_pre_attn", "mhc_bias_post_attn",
        "mhc_bias_res_attn", "mhc_bias_pre_mlp", "mhc_bias_post_mlp", "mhc_bias_res_mlp",
        "mhc_norm.weight", "mhc_phi_fused_attn", "mhc_phi_fused_mlp",
        "mlp.pre_norm.weight", "mlp.up_gate_proj.weight", "mlp.down_proj.weight",
    )

    def __init__(self, weights: Mapping[str, mx.array], telemetry: Layer2Telemetry, *, layer: int = 0):
        if layer < 0:
            raise ValueError("layer must be non-negative")
        self.w, self.telemetry, self.layer = dict(weights), telemetry, layer
        self.mhc = PreviewMHC(self.w)

    @classmethod
    def from_local(cls, index: LocalMagi2CheckpointIndex, reader: LocalShardReader,
                   *, layer: int = 0) -> "DenseBoundaryLayer":
        """Load only this dense boundary block from local safetensors slices."""
        if layer not in SUPPORTED_BOUNDARY_LAYERS:
            raise ValueError(f"dense multimodal boundary loader supports {SUPPORTED_BOUNDARY_LAYERS}, got {layer}")
        loader = LocalTensorLoader(reader)
        for suffix, (dtype, shape) in LAYER0_TENSOR_SHAPES.items():
            _, spec = reader._spec(f"block.layers.{layer}.{suffix}")
            if spec.get("dtype") != dtype or tuple(spec.get("shape", ())) != shape:
                raise ValueError(f"unexpected Preview dense boundary tensor {suffix}: {spec}")
        weights = {suffix: loader.load(f"block.layers.{layer}.{suffix}") for suffix in cls.DENSE_SUFFIXES}
        stats = loader.stats()
        return cls(weights, Layer2Telemetry(stats.tensor_loads, stats.payload_bytes, 0, "local-slice"), layer=layer)

    @staticmethod
    def _modalities(modalities: np.ndarray, tokens: int) -> np.ndarray:
        value = np.asarray(modalities, dtype=np.int32).reshape(-1)
        if value.shape != (tokens,) or np.any((value < 0) | (value > 2)):
            raise ValueError("Layer 0 requires one video/audio/text modality id per token")
        return value

    def attention(self, x: mx.array, rope: mx.array, modalities: np.ndarray) -> mx.array:
        modalities = self._modalities(modalities, x.shape[0])
        norm = _grouped_rmsnorm(x, self.w["attention.pre_norm.weight"], modalities).astype(mx.bfloat16)
        gate = _grouped_linear(norm, self.w["attention.linear_g.weight"], modalities, out_features=HEADS)
        q, k, v = mx.split(_grouped_linear(norm, self.w["attention.linear_qkv.weight"], modalities,
                                            out_features=HIDDEN * 3), [HIDDEN, HIDDEN * 2], axis=-1)
        q = _grouped_rmsnorm(q.reshape(-1, HEADS, HEAD_DIM), self.w["attention.q_norm.weight"], modalities).astype(mx.float32)
        k = _grouped_rmsnorm(k.reshape(-1, HEADS, HEAD_DIM), self.w["attention.k_norm.weight"], modalities).astype(mx.float32)
        q, k = apply_preview_rope(q, rope), apply_preview_rope(k, rope)
        v = v.reshape(-1, HEADS, HEAD_DIM).astype(mx.float32)
        scores = mx.einsum("thd,shd->ths", q, k) * (HEAD_DIM ** -0.5)
        sink = mx.broadcast_to(self.w["attention.sinks"].astype(mx.float32).reshape(1, HEADS, 1), (x.shape[0], HEADS, 1))
        probs = mx.softmax(mx.concatenate((scores, sink), axis=-1), axis=-1)[..., :x.shape[0]]
        out = mx.einsum("ths,shd->thd", probs, v)
        out = out * mx.sigmoid(gate.reshape(-1, HEADS, 1).astype(mx.float32))
        return _grouped_linear(out.reshape(-1, HIDDEN).astype(mx.bfloat16), self.w["attention.linear_proj.weight"], modalities, out_features=HIDDEN)

    def mlp(self, x: mx.array, modalities: np.ndarray) -> mx.array:
        modalities = self._modalities(modalities, x.shape[0])
        norm = _grouped_rmsnorm(x, self.w["mlp.pre_norm.weight"], modalities).astype(mx.bfloat16)
        up_gate = _grouped_linear(norm, self.w["mlp.up_gate_proj.weight"], modalities, out_features=INTERMEDIATE * 2)
        activated = swiglu7(up_gate.astype(mx.bfloat16))
        return _grouped_linear(activated, self.w["mlp.down_proj.weight"], modalities, out_features=HIDDEN)

    def forward_trace(self, preadapter_output: mx.array, rope: mx.array, modalities: np.ndarray) -> DenseBoundaryTrace:
        if preadapter_output.ndim != 2 or preadapter_output.shape[1] != STREAMS * HIDDEN:
            raise ValueError("Layer 0 input must be official PreAdapter output (tokens,12288)")
        modalities = self._modalities(modalities, preadapter_output.shape[0])
        streams = preadapter_output.reshape(-1, STREAMS, HIDDEN)
        attn_in, attn_state = self.mhc.pre(streams, "attn", modalities)
        attention = self.attention(attn_in, rope, modalities)
        after_attn = self.mhc.bridge(streams, attention, attn_state, "attn")
        mlp_in, mlp_state = self.mhc.pre(after_attn, "mlp", modalities)
        mlp = self.mlp(mlp_in, modalities)
        output = self.mhc.bridge(after_attn, mlp, mlp_state, "mlp").reshape(-1, STREAMS * HIDDEN)
        return DenseBoundaryTrace(attention, mlp, output)

    def __call__(self, preadapter_output: mx.array, rope: mx.array, modalities: np.ndarray) -> mx.array:
        return self.forward_trace(preadapter_output, rope, modalities).output
