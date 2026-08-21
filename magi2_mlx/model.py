"""MLX Preview primitives, including a minimal per-head sparse MoE path."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

import mlx.core as mx
import mlx.nn as nn

from .int4 import Int4Linear


@dataclass(frozen=True)
class RouterTopKTrace:
    """Auditable Preview router values for every token/head decision.

    ``scores`` are unbiased sigmoid scores; ``choice_scores`` additionally
    include ``expert_bias`` and are used only for Top-K selection.
    """
    scores: mx.array
    choice_scores: mx.array
    probs: mx.array
    indices: mx.array
    ranked_indices: mx.array
    ranked_choice_scores: mx.array
    sixth_seventh_margin: mx.array


def swiglu7(x: mx.array, alpha: float = 1.702, limit: float = 7.0) -> mx.array:
    out_dtype = x.dtype
    gate, linear = x[..., ::2].astype(mx.float32), x[..., 1::2].astype(mx.float32)
    gate = mx.minimum(gate, limit)
    linear = mx.clip(linear, -limit, limit)
    return (gate * mx.sigmoid(alpha * gate) * (linear + 1)).astype(out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,))

    def __call__(self, x: mx.array) -> mx.array:
        x32 = x.astype(mx.float32)
        return (x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + self.eps) * self.weight).astype(x.dtype)


def _rotate_half(x: mx.array) -> mx.array:
    first, second = mx.split(x, 2, axis=-1)
    return mx.concatenate([-second, first], axis=-1)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Non-interleaved RoPE. x=(B,T,H,D); cos/sin=(T,D/2)."""
    rotary_dim = cos.shape[-1] * 2
    cos = mx.repeat(cos[None, :, None, :], 2, axis=-1)
    sin = mx.repeat(sin[None, :, None, :], 2, axis=-1)
    rotary = x[..., :rotary_dim]
    rotated = rotary * cos + _rotate_half(rotary) * sin
    return mx.concatenate([rotated, x[..., rotary_dim:]], axis=-1).astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, hidden_size: int, head_dim: int, num_heads_kv: int):
        super().__init__()
        self.num_heads_q, self.num_heads_kv, self.head_dim = hidden_size // head_dim, num_heads_kv, head_dim
        q_size, kv_size = self.num_heads_q * head_dim, num_heads_kv * head_dim
        self.pre_norm, self.q_norm, self.k_norm = RMSNorm(hidden_size), RMSNorm(head_dim), RMSNorm(head_dim)
        self.qkv = nn.Linear(hidden_size, q_size + 2 * kv_size, bias=False)
        self.proj = nn.Linear(q_size, hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, self.num_heads_q, bias=False)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        b, t, _ = x.shape
        q_size, kv_size = self.num_heads_q * self.head_dim, self.num_heads_kv * self.head_dim
        q, k, v = mx.split(self.qkv(self.pre_norm(x)), [q_size, q_size + kv_size], axis=-1)
        q = self.q_norm(q.reshape(b, t, self.num_heads_q, self.head_dim))
        k = self.k_norm(k.reshape(b, t, self.num_heads_kv, self.head_dim))
        v = v.reshape(b, t, self.num_heads_kv, self.head_dim)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        repeats = self.num_heads_q // self.num_heads_kv
        k, v = mx.repeat(k, repeats, axis=2), mx.repeat(v, repeats, axis=2)
        out = mx.fast.scaled_dot_product_attention(mx.transpose(q, (0, 2, 1, 3)), mx.transpose(k, (0, 2, 1, 3)), mx.transpose(v, (0, 2, 1, 3)), scale=self.head_dim ** -0.5)
        out = mx.transpose(out, (0, 2, 1, 3)).reshape(b, t, q_size)
        gate = mx.repeat(mx.sigmoid(self.gate(x)), self.head_dim, axis=-1)
        return self.proj(out * gate)


class SwiGLU7MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.pre_norm = RMSNorm(hidden_size)
        self.up_gate = nn.Linear(hidden_size, intermediate_size * 2, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(swiglu7(self.up_gate(self.pre_norm(x))))


def router_topk(
    router_logits: mx.array, top_k: int, *, expert_bias: mx.array | None = None,
    score_func: str = "sigmoid", route_norm: bool = True, route_scale: float = 4.9,
) -> tuple[mx.array, mx.array]:
    """Preview routing: biased selection, unbiased sigmoid scores, norm then scale."""
    trace = router_topk_trace(
        router_logits, top_k, expert_bias=expert_bias, score_func=score_func,
        route_norm=route_norm, route_scale=route_scale,
    )
    return trace.probs, trace.indices


def router_topk_trace(
    router_logits: mx.array, top_k: int, *, expert_bias: mx.array | None = None,
    score_func: str = "sigmoid", route_norm: bool = True, route_scale: float = 4.9,
) -> RouterTopKTrace:
    """Return exact Top-K inputs plus the descending Top-(K+1) boundary."""
    if not 0 < top_k <= router_logits.shape[-1]:
        raise ValueError("top_k must be in [1, num_experts]")
    logits = router_logits.astype(mx.float32)
    if score_func == "sigmoid":
        scores = mx.sigmoid(logits)
    elif score_func == "softmax":
        scores = mx.softmax(logits, axis=-1)
    else:
        raise ValueError(f"unsupported router score_func: {score_func}")
    choice_scores = scores if expert_bias is None else scores + expert_bias.astype(mx.float32)
    ranked_indices = mx.argsort(choice_scores, axis=-1)[..., -(top_k + 1):][..., ::-1]
    ranked_choice_scores = mx.take_along_axis(choice_scores, ranked_indices, axis=-1)
    indices = ranked_indices[..., :top_k]
    probs = mx.take_along_axis(scores, indices, axis=-1)
    if route_norm:
        probs = probs / mx.maximum(mx.sum(probs, axis=-1, keepdims=True), mx.array(1e-12))
    return RouterTopKTrace(
        scores, choice_scores, probs * route_scale, indices, ranked_indices,
        ranked_choice_scores, ranked_choice_scores[..., top_k - 1] - ranked_choice_scores[..., top_k],
    )


class Int4SwiGLUExpert:
    """One per-head MAGI expert using its three MLX-native INT4 matrices."""
    def __init__(self, gate: Int4Linear, up: Int4Linear, down: Int4Linear):
        self.gate, self.up, self.down = gate, up, down

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = self.gate(x), self.up(x)
        paired = mx.stack((gate, up), axis=-1).reshape(*gate.shape[:-1], gate.shape[-1] * 2)
        return self.down(swiglu7(paired))


@dataclass(frozen=True)
class SparseDispatchStats:
    """Host-side control-plane accounting; activations and GEMMs remain on MLX."""
    selected_experts: int
    routed_assignments: int


class SparseMoE:
    """Top-k token gather/scatter dispatch without an all-expert compute loop."""
    def __init__(self, expert_getter: Callable[[int], Int4SwiGLUExpert], top_k: int):
        self.expert_getter, self.top_k = expert_getter, top_k
        self.last_stats = SparseDispatchStats(0, 0)

    def dispatch(self, x: mx.array, probs: mx.array, indices: mx.array) -> mx.array:
        if x.ndim != 2 or probs.shape != indices.shape or probs.shape[0] != x.shape[0]:
            raise ValueError("sparse MoE expects x=(tokens, dims), probs/indices=(tokens, top_k)")
        # The index tensor is tiny (tokens * top_k).  It is synchronized only to
        # form Python-level batches for a lazy weight cache; no activations or
        # expert math leave MLX/Metal, and only selected experts are invoked.
        host_indices = np.asarray(indices)
        selected = np.unique(host_indices)
        output = mx.zeros_like(x)
        for expert_id in selected.tolist():
            token_slots = np.argwhere(host_indices == expert_id)
            token_ids = mx.array(token_slots[:, 0])
            slot_ids = mx.array(token_slots[:, 1])
            gathered = x[token_ids]
            weighted = self.expert_getter(int(expert_id))(gathered) * probs[token_ids, slot_ids, None].astype(x.dtype)
            output = output.at[token_ids].add(weighted)
        self.last_stats = SparseDispatchStats(len(selected), int(host_indices.size))
        return output

    def __call__(self, x: mx.array, router_logits: mx.array, *, expert_bias: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
        probs, indices = router_topk(router_logits, self.top_k, expert_bias=expert_bias)
        return self.dispatch(x, probs, indices), probs, indices


class MinimalMoE:
    """Compatibility facade for a fixed small list of experts."""
    def __init__(self, experts: list[Int4SwiGLUExpert], top_k: int):
        if not experts:
            raise ValueError("at least one expert is required")
        self.experts, self.top_k = experts, top_k

    def __call__(self, x: mx.array, router_logits: mx.array, *, expert_bias: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
        sparse = SparseMoE(lambda expert_id: self.experts[expert_id], self.top_k)
        output, probs, indices = sparse(x, router_logits, expert_bias=expert_bias)
        self.last_stats = sparse.last_stats
        return output, probs, indices


class Magi2HeadSparseMoE:
    """Twelve-head MAGI-2 organisation, lazily resolving only each head's routes."""
    def __init__(self, expert_getter: Callable[[int, int], Int4SwiGLUExpert], *, num_heads: int = 12, top_k: int = 6):
        self.expert_getter, self.num_heads, self.top_k = expert_getter, num_heads, top_k
        self.last_stats: tuple[SparseDispatchStats, ...] = ()

    def __call__(self, x: mx.array, router_logits: mx.array, *, expert_bias: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
        if x.ndim != 3 or x.shape[1] != self.num_heads:
            raise ValueError("x must be (tokens, num_heads, head_dim)")
        if router_logits.shape[:2] != x.shape[:2]:
            raise ValueError("router logits must be (tokens, num_heads, num_experts)")
        if expert_bias is not None and expert_bias.shape != (self.num_heads, router_logits.shape[-1]):
            raise ValueError("expert_bias must be (num_heads, num_experts)")
        outputs, all_probs, all_indices, stats = [], [], [], []
        for head in range(self.num_heads):
            sparse = SparseMoE(lambda expert, head=head: self.expert_getter(head, expert), self.top_k)
            bias = None if expert_bias is None else expert_bias[head]
            output, probs, indices = sparse(x[:, head, :], router_logits[:, head, :], expert_bias=bias)
            outputs.append(output)
            all_probs.append(probs)
            all_indices.append(indices)
            stats.append(sparse.last_stats)
        self.last_stats = tuple(stats)
        return mx.stack(outputs, axis=1), mx.stack(all_probs, axis=1), mx.stack(all_indices, axis=1)

    def dispatch(self, x: mx.array, probs: mx.array, indices: mx.array) -> mx.array:
        """Run a caller-supplied route exactly; used for BF16/INT4 parity."""
        if x.ndim != 3 or x.shape[1] != self.num_heads:
            raise ValueError("x must be (tokens, num_heads, head_dim)")
        if probs.shape != indices.shape or probs.shape[:2] != x.shape[:2] or probs.shape[-1] != self.top_k:
            raise ValueError("route must be (tokens, num_heads, top_k)")
        outputs, stats = [], []
        for head in range(self.num_heads):
            sparse = SparseMoE(lambda expert, head=head: self.expert_getter(head, expert), self.top_k)
            outputs.append(sparse.dispatch(x[:, head, :], probs[:, head, :], indices[:, head, :]))
            stats.append(sparse.last_stats)
        self.last_stats = tuple(stats)
        return mx.stack(outputs, axis=1)


class TransformerBlock(nn.Module):
    """Legacy dense skeleton, not the official Preview MHC TransformerLayer.

    Retained only for the Phase-1 primitive smoke path.  Production Preview
    loading must target the explicit MHC/attention/MoE contract documented in
    ``PREVIEW_BLOCK_CONTRACT.md``; it must not bind this class as Layer 2.
    """
    def __init__(self, hidden_size: int, head_dim: int, num_heads_kv: int, intermediate_size: int):
        super().__init__()
        self.attention = Attention(hidden_size, head_dim, num_heads_kv)
        self.mlp = SwiGLU7MLP(hidden_size, intermediate_size)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attention(x, cos, sin)
        return x + self.mlp(x)
