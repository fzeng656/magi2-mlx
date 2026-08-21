"""No-weight, tiny shape/dtype/forward smoke test for the Phase-1 equations."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import ast

from magi2_mlx.config import load_model_config


def swiglu7_np(x):
    gate, linear = x[..., ::2].astype(np.float32), x[..., 1::2].astype(np.float32)
    gate, linear = np.minimum(gate, 7.0), np.clip(linear, -7.0, 7.0)
    return (gate / (1 + np.exp(-1.702 * gate)) * (linear + 1)).astype(x.dtype)


def rmsnorm_np(x):
    return (x.astype(np.float32) / np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)


def test_official_preview_config_and_tiny_forward():
    root = Path(__file__).parents[1]
    cfg = load_model_config(root / ".reference/MAGI-2-preview/configs/magi2_preview.json")
    assert (cfg.num_layers, cfg.hidden_size, cfg.num_heads_q, cfg.num_heads_kv) == (40, 3072, 24, 24)
    assert cfg.moe_num_experts == 256 and cfg.moe_top_k == 6 and len(cfg.moe_layers) == 36
    assert (cfg.moe_score_func, cfg.moe_route_norm, cfg.moe_route_scale) == ("sigmoid", True, 4.9)
    assert (cfg.mhc_enabled, cfg.mhc_num_stream, cfg.mhc_block_width) == (True, 4, 12288)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 5, 32), dtype=np.float32).astype(np.float16)
    # Tiny residual SwiGLU7 forward validates the split/dtype contract without MLX installed.
    up = rng.standard_normal((32, 64), dtype=np.float32).astype(np.float16)
    down = rng.standard_normal((32, 32), dtype=np.float32).astype(np.float16)
    y = x + (swiglu7_np(rmsnorm_np(x) @ up) @ down).astype(np.float16)
    assert y.shape == x.shape and y.dtype == np.float16 and np.isfinite(y).all()
    assert math.isclose(float(swiglu7_np(np.array([[-20, 20]], np.float16))[0, 0]), -0.0, abs_tol=1e-3)
    # The MLX source is syntax-checked even on this non-Apple host.
    ast.parse((root / "magi2_mlx/model.py").read_text())
