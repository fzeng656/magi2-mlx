"""Phase 2D MLX unit coverage; real checkpoint execution is integration-only."""
from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from magi2_mlx.layer2 import HIDDEN, STREAMS, PreviewMHC, mhc_reference_bridge, mhc_reference_pre
from magi2_mlx.model import router_topk


def _mhc_weights(seed: int = 9):
    rng = np.random.default_rng(seed)
    def a(shape): return mx.array(rng.standard_normal(shape, dtype=np.float32) * 0.01)
    return {
        "mhc_norm.weight": a((STREAMS * HIDDEN,)),
        "mhc_phi_fused_attn": a((STREAMS * HIDDEN, 24)),
        "mhc_alpha_pre_attn": a((1,)), "mhc_alpha_post_attn": a((1,)), "mhc_alpha_res_attn": a((1,)),
        "mhc_bias_pre_attn": a((STREAMS,)), "mhc_bias_post_attn": a((STREAMS,)), "mhc_bias_res_attn": a((STREAMS, STREAMS)),
    }


def test_mhc_mlx_matches_cpu_reference_and_is_not_plain_residual():
    weights = _mhc_weights()
    rng = np.random.default_rng(10)
    streams = rng.standard_normal((1, STREAMS, HIDDEN), dtype=np.float32).astype(np.float16)
    out = rng.standard_normal((1, HIDDEN), dtype=np.float32).astype(np.float16)
    mhc = PreviewMHC(weights)
    ml_pre, ml_state = mhc.pre(mx.array(streams), "attn")
    ml_bridge = mhc.bridge(mx.array(streams), mx.array(out), ml_state, "attn")
    mx.eval(ml_pre, ml_bridge)
    np_weights = {key: np.array(value) for key, value in weights.items()}
    ref_pre, ref_state = mhc_reference_pre(streams, np_weights["mhc_norm.weight"], np_weights["mhc_phi_fused_attn"], np_weights["mhc_alpha_pre_attn"], np_weights["mhc_bias_pre_attn"])
    ref_bridge = mhc_reference_bridge(streams, out, ref_state, np_weights["mhc_alpha_post_attn"], np_weights["mhc_bias_post_attn"], np_weights["mhc_alpha_res_attn"], np_weights["mhc_bias_res_attn"])
    assert np.max(np.abs(np.array(ml_pre) - ref_pre)) < 2e-3
    # Bridge returns the original FP16 stream dtype after float32 Sinkhorn math.
    assert np.max(np.abs(np.array(ml_bridge) - ref_bridge)) < 4e-3
    assert not np.allclose(np.array(ml_bridge), streams + out[:, None, :])


def test_preview_router_bias_selects_but_does_not_weight_and_scales_top6():
    logits = mx.array([[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], dtype=mx.float32)
    bias = mx.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    probs, indices = router_topk(logits, 6, expert_bias=bias)
    mx.eval(probs, indices)
    idx, p = np.array(indices)[0], np.array(probs)[0]
    assert 0 in idx and np.isclose(p.sum(), 4.9, atol=1e-5)
    expected = 1 / (1 + np.exp(-np.asarray(logits)[0, idx]))
    assert np.allclose(p / 4.9, expected / expected.sum(), atol=1e-5)
