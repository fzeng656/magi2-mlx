"""These tests execute MLX ops; they skip only on hosts without MLX."""
from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from magi2_mlx.int4 import Int4Linear
from magi2_mlx.model import RMSNorm, TransformerBlock, apply_rope, swiglu7


def _rope_tables(tokens: int, dim: int):
    positions = mx.arange(tokens, dtype=mx.float32)[:, None]
    frequencies = 1.0 / (10000.0 ** (mx.arange(dim // 2, dtype=mx.float32) / (dim // 2)))
    angles = positions * frequencies[None, :]
    return mx.cos(angles), mx.sin(angles)


def test_mlx_phase1_block_forward_is_real_mlx():
    mx.random.seed(7)
    x = mx.random.normal((2, 5, 32)).astype(mx.float16)
    cos, sin = _rope_tables(5, 8)
    norm = RMSNorm(32)(x)
    rope = apply_rope(x.reshape(2, 5, 4, 8), cos, sin)
    activation = swiglu7(mx.random.normal((2, 5, 64)).astype(mx.float16))
    block = TransformerBlock(32, 8, 2, 32)
    y = block(x, cos, sin)
    mx.eval(norm, rope, activation, y)
    assert norm.shape == x.shape and norm.dtype == mx.float16
    assert rope.shape == (2, 5, 4, 8) and rope.dtype == mx.float16
    assert activation.shape == (2, 5, 32) and activation.dtype == mx.float16
    # MLX Linear parameters initialize in fp32, so the residual block promotes
    # its final output while the explicitly low-precision primitives stay fp16.
    assert y.shape == x.shape and y.dtype == mx.float32
    assert np.isfinite(np.array(y)).all()


def test_single_expert_native_int4_forward_error():
    mx.random.seed(11)
    x = mx.random.normal((3, 64)).astype(mx.float16)
    weight = mx.random.normal((64, 64)).astype(mx.float16)
    expert = Int4Linear.from_float(weight, group_size=32)
    quantized = expert(x)
    reference = x @ weight.T
    mx.eval(quantized, reference, expert.weight, expert.scales, expert.biases)
    relative_l2 = float(mx.sqrt(mx.sum((quantized - reference) ** 2)) / mx.sqrt(mx.sum(reference ** 2)))
    assert expert.weight.dtype == mx.uint32
    assert quantized.shape == reference.shape == (3, 64)
    assert relative_l2 < 0.20
