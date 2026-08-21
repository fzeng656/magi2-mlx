"""Bounded, real MAGI-2 Preview Layer-2 MLX forward.

The input is the official PreAdapter output (T, 4*3072).  This module does
not implement PreAdapter or any other transformer layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Mapping
import numpy as np

import mlx.core as mx

from .model import Magi2HeadSparseMoE, RouterTopKTrace, apply_rope, router_topk, router_topk_trace, swiglu7
from .weights import (LazyMagi2ExpertCache, LocalMagi2CheckpointIndex, LocalShardReader,
                      LocalTensorLoader, Magi2CheckpointIndex, RemoteTensorRangeLoader)

HIDDEN, STREAMS, HEADS, HEAD_DIM = 3072, 4, 24, 128
MOE_HEADS, MOE_HEAD_DIM, EXPERTS, TOP_K = 12, 256, 256, 6
ROTARY_DIM = 96


def _linear(x: mx.array, weight: mx.array) -> mx.array:
    """Official PyTorch F.linear layout: checkpoint is (out_features, in_features)."""
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(f"linear input {x.shape} does not match checkpoint {weight.shape}")
    return x @ weight.T


def _rmsnorm(x: mx.array, weight: mx.array) -> mx.array:
    if x.shape[-1] != weight.shape[-1]:
        raise ValueError(f"RMSNorm input {x.shape} does not match weight {weight.shape}")
    x32 = x.astype(mx.float32)
    return x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + 1e-6) * (weight.astype(mx.float32) + 1.0)


def _grouped_rmsnorm(x: mx.array, weight: mx.array, modalities: np.ndarray | None) -> mx.array:
    """Official MultiModalityRMSNorm on already modality-permuted tokens."""
    if modalities is None or weight.shape[-1] == x.shape[-1]:
        return _rmsnorm(x, weight)
    groups = weight.shape[-1] // x.shape[-1]
    if groups != 3:
        raise ValueError("grouped RMSNorm must have exactly three Preview modality patterns")
    modalities = np.asarray(modalities, dtype=np.int32).reshape(-1)
    if modalities.shape[0] != x.shape[0] or np.any((modalities < 0) | (modalities >= groups)):
        raise ValueError("grouped RMSNorm modality mapping does not match token sequence")
    selected = weight.reshape(groups, x.shape[-1])[mx.array(modalities)]
    # Q/K norms retain a head axis: one modality scale applies to every head
    # of a token, matching MultiModalityRMSNorm's grouped-head broadcast.
    if x.ndim > 2:
        selected = selected.reshape((x.shape[0],) + (1,) * (x.ndim - 2) + (x.shape[-1],))
    return _rmsnorm(x, selected)


def _grouped_linear(x: mx.array, weight: mx.array, modalities: np.ndarray | None, *, out_features: int) -> mx.array:
    """Official CustomGroupedLinear, with weights stored `(group*out,in)`.

    Each modality is evaluated against its one checkpoint matrix.  In
    particular, do not gather ``weight[modalities]``: that would expand a
    `(3, out, in)` tensor into `(tokens, out, in)`.
    """
    if modalities is None or weight.shape[0] == out_features:
        return _linear(x, weight)
    if weight.shape != (3 * out_features, x.shape[-1]):
        raise ValueError("grouped linear checkpoint shape does not match official three-pattern layout")
    modalities = np.asarray(modalities, dtype=np.int32).reshape(-1)
    if modalities.shape[0] != x.shape[0] or np.any((modalities < 0) | (modalities > 2)):
        raise ValueError("grouped linear modality mapping does not match token sequence")
    grouped = weight.reshape(3, out_features, weight.shape[1])
    output = mx.zeros((x.shape[0], out_features), dtype=x.dtype)
    for modality in range(3):
        token_ids = np.flatnonzero(modalities == modality).astype(np.int32)
        if token_ids.size:
            ids = mx.array(token_ids)
            output = output.at[ids].add(_linear(x[ids], grouped[modality].astype(x.dtype)))
    return output


def _grouped_phi(x: mx.array, phi: mx.array, modalities: np.ndarray | None) -> mx.array:
    """MHC phi is checkpoint-packed as `(group*in, out)`, unlike F.linear.

    Evaluate three bounded token subsets rather than materializing one phi
    matrix per token.
    """
    if modalities is None or phi.shape[0] == x.shape[-1]:
        return x @ phi.astype(mx.float32)
    if phi.shape[0] != 3 * x.shape[-1]:
        raise ValueError("grouped MHC phi shape does not match 3*block width")
    modalities = np.asarray(modalities, dtype=np.int32).reshape(-1)
    if modalities.shape[0] != x.shape[0] or np.any((modalities < 0) | (modalities > 2)):
        raise ValueError("grouped MHC phi modality mapping does not match token sequence")
    grouped = phi.reshape(3, x.shape[-1], -1)
    output = mx.zeros((x.shape[0], phi.shape[-1]), dtype=mx.float32)
    for modality in range(3):
        token_ids = np.flatnonzero(modalities == modality).astype(np.int32)
        if token_ids.size:
            ids = mx.array(token_ids)
            output = output.at[ids].add(x[ids] @ grouped[modality].astype(mx.float32))
    return output


def _sinkhorn(h: mx.array, iters: int = 20, eps: float = 1e-12) -> mx.array:
    """Exact Preview order: normalize dim -2 then dim -1 for 20 iterations."""
    out = mx.exp(h.astype(mx.float32) - mx.max(h.astype(mx.float32), axis=(-2, -1), keepdims=True))
    for _ in range(iters):
        out = out / (mx.sum(out, axis=-2, keepdims=True) + eps)
        out = out / (mx.sum(out, axis=-1, keepdims=True) + eps)
    return out


def mhc_reference_pre(streams: np.ndarray, norm_weight: np.ndarray, phi: np.ndarray, alpha: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Small NumPy reference of the official MHC pre-mix for MLX comparison."""
    flat = streams.reshape(streams.shape[0], -1).astype(np.float32)
    norm = flat / np.sqrt(np.mean(flat * flat, axis=-1, keepdims=True) + 1e-6) * (norm_weight.astype(np.float32) + 1)
    fused = norm @ phi.astype(np.float32)
    pre, post, residual = np.split(fused, [STREAMS, STREAMS * 2], axis=-1)
    pre = 1 / (1 + np.exp(-(alpha.astype(np.float32) * (1 / sqrt(STREAMS * HIDDEN)) * pre + bias.astype(np.float32))))
    return np.einsum("tn,tnc->tc", pre, streams), (post, residual.reshape(-1, STREAMS, STREAMS))


def mhc_reference_bridge(residual: np.ndarray, out: np.ndarray, state: tuple[np.ndarray, np.ndarray], alpha_post: np.ndarray, bias_post: np.ndarray, alpha_res: np.ndarray, bias_res: np.ndarray) -> np.ndarray:
    """Small NumPy reference of the Preview MHC post/residual bridge."""
    post_raw, res_raw = state
    scale = 1 / sqrt(STREAMS * HIDDEN)
    post = 2 / (1 + np.exp(-(alpha_post * scale * post_raw + bias_post)))
    h = alpha_res * scale * res_raw + bias_res
    mixed = np.exp(h - np.max(h, axis=(-2, -1), keepdims=True))
    for _ in range(20):
        mixed /= mixed.sum(axis=-2, keepdims=True) + 1e-12
        mixed /= mixed.sum(axis=-1, keepdims=True) + 1e-12
    return np.einsum("tij,tjc->tic", mixed, residual) + post[..., None] * out[:, None, :]


@dataclass
class MHCState:
    post_raw: mx.array
    res_raw: mx.array


class PreviewMHC:
    """The official four-stream MHC transforms; no ordinary residual shortcut."""
    def __init__(self, weights: Mapping[str, mx.array]):
        self.w = weights
        self.scale = 1.0 / sqrt(STREAMS * HIDDEN)

    def pre(self, streams: mx.array, phase: str, modalities: np.ndarray | None = None) -> tuple[mx.array, MHCState]:
        if streams.ndim != 3 or streams.shape[1:] != (STREAMS, HIDDEN):
            raise ValueError("MHC requires (tokens, 4, 3072)")
        flat = streams.reshape(-1, STREAMS * HIDDEN)
        phi = self.w[f"mhc_phi_fused_{phase}"]
        fused = _grouped_phi(_grouped_rmsnorm(flat, self.w["mhc_norm.weight"], modalities), phi, modalities)
        pre_raw, post_raw, res_raw = mx.split(fused, [STREAMS, STREAMS * 2], axis=-1)
        pre = mx.sigmoid(self.w[f"mhc_alpha_pre_{phase}"].astype(mx.float32) * self.scale * pre_raw + self.w[f"mhc_bias_pre_{phase}"].astype(mx.float32))
        return mx.einsum("tn,tnc->tc", pre.astype(streams.dtype), streams), MHCState(post_raw, res_raw.reshape(-1, STREAMS, STREAMS))

    def bridge(self, residual: mx.array, out: mx.array, state: MHCState, phase: str) -> mx.array:
        if out.shape[-1] != HIDDEN:
            raise ValueError("MHC bridge requires single-stream (tokens, 3072) output")
        post = 2.0 * mx.sigmoid(self.w[f"mhc_alpha_post_{phase}"].astype(mx.float32) * self.scale * state.post_raw + self.w[f"mhc_bias_post_{phase}"].astype(mx.float32))
        h = self.w[f"mhc_alpha_res_{phase}"].astype(mx.float32) * self.scale * state.res_raw + self.w[f"mhc_bias_res_{phase}"].astype(mx.float32)
        residual_mix = _sinkhorn(h)
        return mx.einsum("tij,tjc->tic", residual_mix.astype(residual.dtype), residual) + post[..., None].astype(out.dtype) * out[:, None, :]


@dataclass(frozen=True)
class Layer2Telemetry:
    dense_requests: int
    dense_payload_bytes: int
    dense_header_bytes: int
    source: str = "remote-range"


@dataclass(frozen=True)
class LayerTrace:
    """Comparable pre/post-residual tensors for a real bounded block call."""
    attention: mx.array
    moe: mx.array
    output: mx.array
    router_probs: mx.array
    router_indices: mx.array
    router_hidden: mx.array
    router: RouterTopKTrace


class PreviewLayer2:
    """Real Layer-2 sequencing with bounded remote tensor ownership."""
    DENSE_SUFFIXES = (
        "attention.pre_norm.weight", "attention.linear_g.weight", "attention.linear_qkv.weight",
        "attention.linear_proj.weight", "attention.q_norm.weight", "attention.k_norm.weight", "attention.sinks",
        "mhc_alpha_pre_attn", "mhc_alpha_post_attn", "mhc_alpha_res_attn", "mhc_alpha_pre_mlp",
        "mhc_alpha_post_mlp", "mhc_alpha_res_mlp", "mhc_bias_pre_attn", "mhc_bias_post_attn",
        "mhc_bias_res_attn", "mhc_bias_pre_mlp", "mhc_bias_post_mlp", "mhc_bias_res_mlp",
        "mhc_norm.weight", "mhc_phi_fused_attn", "mhc_phi_fused_mlp", "mlp.pre_norm.weight",
        "mlp.split_linear.weight", "mlp.merge_linear.weight", "mlp.moe_mlp.gate",
        "mlp.moe_mlp.router.expert_bias", "mlp.shared_expert_fc1.weight", "mlp.shared_expert_fc2.weight",
        "mlp.modality_specific_shared_expert_fc1.weight", "mlp.modality_specific_shared_expert_fc2.weight",
    )

    def __init__(self, weights: Mapping[str, mx.array], expert_cache: LazyMagi2ExpertCache, telemetry: Layer2Telemetry, *, layer: int):
        self.w, self.expert_cache, self.telemetry = dict(weights), expert_cache, telemetry
        self.layer = layer
        self.mhc = PreviewMHC(self.w)
        self.last_router_probs: mx.array | None = None
        self.last_router_indices: mx.array | None = None

    @classmethod
    def from_remote(cls, index: Magi2CheckpointIndex, expert_cache: LazyMagi2ExpertCache, *, layer: int = 2) -> "PreviewLayer2":
        if not 2 <= layer <= 37:
            raise ValueError("bounded Preview MoE implementation supports layers 2..37")
        loader = RemoteTensorRangeLoader(index)
        weights = {suffix: loader.load(f"block.layers.{layer}.{suffix}") for suffix in cls.DENSE_SUFFIXES}
        stats = loader.stats()
        return cls(weights, expert_cache, Layer2Telemetry(stats.requests, stats.payload_bytes, stats.header_bytes), layer=layer)

    @classmethod
    def from_local(cls, index: LocalMagi2CheckpointIndex, reader: LocalShardReader,
                   expert_cache: LazyMagi2ExpertCache, *, layer: int = 2) -> "PreviewLayer2":
        """Construct the numerically identical block from local shard slices.

        ``reader`` is owned by the enclosing streamed-layer loop, so its tiny
        handle LRU is released immediately after that layer's cases finish.
        """
        if not 2 <= layer <= 37:
            raise ValueError("bounded Preview MoE implementation supports layers 2..37")
        loader = LocalTensorLoader(reader)
        weights = {suffix: loader.load(f"block.layers.{layer}.{suffix}") for suffix in cls.DENSE_SUFFIXES}
        stats = loader.stats()
        return cls(weights, expert_cache,
                   Layer2Telemetry(stats.tensor_loads, stats.payload_bytes, 0, "local-slice"), layer=layer)

    def attention(self, x: mx.array, cos: mx.array, sin: mx.array, *, modalities: np.ndarray | None = None) -> mx.array:
        if (x.ndim != 2 or x.shape[-1] != HIDDEN or cos.shape != sin.shape or
                cos.shape not in {(x.shape[0], ROTARY_DIM // 2), (x.shape[0], HEAD_DIM // 2)}):
            raise ValueError("Preview attention requires x=(T,3072), cos/sin=(T,48) for real 96-D RoPE")
        norm = _grouped_rmsnorm(x, self.w["attention.pre_norm.weight"], modalities)
        gate = _grouped_linear(norm, self.w["attention.linear_g.weight"], modalities, out_features=HEADS)
        q, k, v = mx.split(_grouped_linear(norm, self.w["attention.linear_qkv.weight"], modalities, out_features=HIDDEN * 3), [HIDDEN, HIDDEN * 2], axis=-1)
        q = _grouped_rmsnorm(q.reshape(-1, HEADS, HEAD_DIM), self.w["attention.q_norm.weight"], modalities).astype(mx.float32)
        k = _grouped_rmsnorm(k.reshape(-1, HEADS, HEAD_DIM), self.w["attention.k_norm.weight"], modalities).astype(mx.float32)
        v = v.reshape(-1, HEADS, HEAD_DIM).astype(mx.float32)
        q, k = apply_rope(q[None], cos, sin)[0].astype(mx.float32), apply_rope(k[None], cos, sin)[0].astype(mx.float32)
        scores = mx.einsum("thd,shd->ths", q, k) * (HEAD_DIM ** -0.5)
        # Official sink layout is `sh`: one extra scalar logit/head and zero value.
        sink_scores = mx.broadcast_to(self.w["attention.sinks"].astype(mx.float32).reshape(1, HEADS, 1), (x.shape[0], HEADS, 1))
        probs = mx.softmax(mx.concatenate((scores, sink_scores), axis=-1), axis=-1)[..., :x.shape[0]]
        attn = mx.einsum("ths,shd->thd", probs, v)
        gated = attn * mx.sigmoid(gate.reshape(-1, HEADS, 1).astype(mx.float32))
        return _grouped_linear(gated.reshape(-1, HIDDEN).astype(mx.bfloat16), self.w["attention.linear_proj.weight"], modalities, out_features=HIDDEN)

    def _shared(self, norm: mx.array, modalities: np.ndarray | None) -> mx.array:
        if modalities is None:
            modalities = np.zeros(norm.shape[0], dtype=np.int32)
        x1 = _linear(norm, self.w["mlp.shared_expert_fc1.weight"])
        x2 = _grouped_linear(norm, self.w["mlp.modality_specific_shared_expert_fc1.weight"], modalities, out_features=2560)
        activated = swiglu7(mx.concatenate((x1, x2), axis=-1).astype(mx.bfloat16))
        a, b = mx.split(activated, [1280], axis=-1)
        out1 = _linear(a, self.w["mlp.shared_expert_fc2.weight"])
        return out1 + _grouped_linear(b, self.w["mlp.modality_specific_shared_expert_fc2.weight"], modalities, out_features=HIDDEN)

    def _router_trace(self, x: mx.array, *, modalities: np.ndarray | None) -> tuple[mx.array, mx.array, RouterTopKTrace]:
        """Return the exact per-head input/logits/selection before expert loading."""
        # Official Layer-2 MLP has three modality norm patterns even though layer 2 is not mm-attention.
        norm = _grouped_rmsnorm(x, self.w["mlp.pre_norm.weight"], modalities).astype(mx.bfloat16)
        moe_input = _linear(norm, self.w["mlp.split_linear.weight"])
        if moe_input.shape[-1] != HIDDEN:
            raise AssertionError("Preview split_linear must preserve Layer-2 width")
        heads = moe_input.reshape(-1, MOE_HEADS, MOE_HEAD_DIM)
        gate = self.w["mlp.moe_mlp.gate"].reshape(MOE_HEADS, EXPERTS, MOE_HEAD_DIM)
        logits = mx.einsum("thd,hed->the", heads.astype(mx.float32), gate.astype(mx.float32))
        bias = self.w["mlp.moe_mlp.router.expert_bias"].reshape(MOE_HEADS, EXPERTS)
        return heads, norm, router_topk_trace(logits, TOP_K, expert_bias=bias)

    def mlp(self, x: mx.array, *, modalities: np.ndarray | None = None, expert_mode: str = "int4",
            expert_modes: Mapping[tuple[int, int], str] | None = None,
            route: tuple[mx.array, mx.array] | None = None) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, RouterTopKTrace]:
        heads, norm, auto_route = self._router_trace(x, modalities=modalities)
        if expert_mode not in {"int4", "int6_g32", "int8_g32", "bf16"}:
            raise ValueError("expert_mode must be int4, int6_g32, int8_g32 or bf16")
        def get_expert(head: int, expert: int):
            loaded = self.expert_cache.get(layer=self.layer, head=head, expert=expert)
            selected_mode = expert_mode if expert_modes is None else expert_modes.get((head, expert), expert_mode)
            if selected_mode not in {"int4", "int6_g32", "int8_g32", "bf16"}:
                raise ValueError("expert_modes values must be int4, int6_g32, int8_g32 or bf16")
            if selected_mode == "int4":
                return loaded
            if selected_mode == "int6_g32":
                class Int6G32Expert:
                    def __call__(self, inputs):
                        return loaded.int4_forward(inputs, group_size=32, bits=6)
                return Int6G32Expert()
            if selected_mode == "int8_g32":
                class Int8G32Expert:
                    def __call__(self, inputs):
                        return loaded.int4_forward(inputs, group_size=32, bits=8)
                return Int8G32Expert()
            class BF16Expert:
                def __call__(self, inputs):
                    return loaded.bf16_forward(inputs)
            return BF16Expert()
        sparse = Magi2HeadSparseMoE(get_expert, num_heads=MOE_HEADS, top_k=TOP_K)
        if route is None:
            probs, indices = auto_route.probs, auto_route.indices
            moe = sparse.dispatch(heads, probs, indices)
        else:
            probs, indices = route
            moe = sparse.dispatch(heads, probs, indices)
        self.last_router_probs, self.last_router_indices = probs, indices
        moe_out = _linear(moe.reshape(-1, HIDDEN), self.w["mlp.merge_linear.weight"])
        return moe_out + self._shared(norm, modalities), moe_out, probs, indices, heads, auto_route

    def route_for_preadapter_output(self, preadapter_output: mx.array, cos: mx.array, sin: mx.array, *, modality: int = 0) -> tuple[mx.array, mx.array]:
        """Probe the true router for a path input without loading/dispatching experts."""
        trace = self.router_trace_for_preadapter_output(preadapter_output, cos, sin, modality=modality)
        return trace.probs, trace.indices

    def router_trace_for_preadapter_output(self, preadapter_output: mx.array, cos: mx.array, sin: mx.array, *, modality: int = 0) -> RouterTopKTrace:
        """True router diagnostics without loading or dispatching experts."""
        streams = preadapter_output.reshape(-1, STREAMS, HIDDEN)
        modalities = np.full(streams.shape[0], modality, dtype=np.int32)
        attn_in, attn_state = self.mhc.pre(streams, "attn", modalities)
        after_attn = self.mhc.bridge(streams, self.attention(attn_in, cos, sin, modalities=modalities), attn_state, "attn")
        mlp_in, _ = self.mhc.pre(after_attn, "mlp", modalities)
        _, _, trace = self._router_trace(mlp_in, modalities=modalities)
        return trace

    def forward_trace(self, preadapter_output: mx.array, cos: mx.array, sin: mx.array, *, modality: int = 0,
                      modalities: np.ndarray | None = None,
                      expert_mode: str = "int4", expert_modes: Mapping[tuple[int, int], str] | None = None,
                      route: tuple[mx.array, mx.array] | None = None) -> LayerTrace:
        if preadapter_output.ndim != 2 or preadapter_output.shape[-1] != STREAMS * HIDDEN:
            raise ValueError("Layer 2 input must be official PreAdapter output (T,12288)")
        streams = preadapter_output.reshape(-1, STREAMS, HIDDEN)
        modalities = np.full(streams.shape[0], modality, dtype=np.int32) if modalities is None else np.asarray(modalities, dtype=np.int32)
        attn_in, attn_state = self.mhc.pre(streams, "attn", modalities)
        attention = self.attention(attn_in, cos, sin, modalities=modalities)
        streams_after_attn = self.mhc.bridge(streams, attention, attn_state, "attn")
        mlp_in, mlp_state = self.mhc.pre(streams_after_attn, "mlp", modalities)
        mlp, moe, probs, indices, router_hidden, router = self.mlp(
            mlp_in, modalities=modalities, expert_mode=expert_mode, expert_modes=expert_modes, route=route)
        output = self.mhc.bridge(streams_after_attn, mlp, mlp_state, "mlp").reshape(-1, STREAMS * HIDDEN)
        return LayerTrace(attention, moe, output, probs, indices, router_hidden, router)

    def __call__(self, preadapter_output: mx.array, cos: mx.array, sin: mx.array, *, modality: int = 0) -> mx.array:
        return self.forward_trace(preadapter_output, cos, sin, modality=modality).output
