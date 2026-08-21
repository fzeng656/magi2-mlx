"""Phase 2B runs native MLX/Metal; it skips only on hosts without MLX."""
from __future__ import annotations

import numpy as np
import pytest
import time

mx = pytest.importorskip("mlx.core")

from magi2_mlx.int4 import Int4Linear
from magi2_mlx.model import Int4SwiGLUExpert, MinimalMoE, router_topk, swiglu7
from magi2_mlx.weights import (
    _remote_bf16_first_axis_slice,
    load_remote_magi2_int4_expert,
    magi2_expert_names,
    remote_safetensors_header,
)


def _tiny_expert(seed: int) -> Int4SwiGLUExpert:
    mx.random.seed(seed)
    # All input dimensions are group-size aligned, like the real expert matrices.
    return Int4SwiGLUExpert(
        Int4Linear.from_float(mx.random.normal((32, 32)).astype(mx.float16)),
        Int4Linear.from_float(mx.random.normal((32, 32)).astype(mx.float16)),
        Int4Linear.from_float(mx.random.normal((32, 32)).astype(mx.float16)),
    )


def test_router_topk_and_moe_combine_stay_on_mlx():
    x = mx.ones((3, 32), dtype=mx.float16)
    logits = mx.array([[0.0, 4.0, 1.0], [3.0, 2.0, 1.0], [0.0, 1.0, 5.0]], dtype=mx.float32)
    probs, indices = router_topk(logits, top_k=2)
    y, combined_probs, combined_indices = MinimalMoE([_tiny_expert(i) for i in range(3)], top_k=2)(x, logits)
    mx.eval(probs, indices, y, combined_probs, combined_indices)
    assert probs.shape == indices.shape == (3, 2)
    assert y.shape == x.shape and y.dtype == mx.float16
    assert np.allclose(np.array(mx.sum(probs, axis=-1)), 4.9, atol=1e-5)
    assert np.array(indices)[0, -1] == 1
    assert np.array(combined_indices).shape == (3, 2)


@pytest.mark.integration
def test_real_magi2_range_expert_to_int4_forward_error():
    """Fetches exactly one BF16 row from each official packed tensor (~2 MiB total)."""
    base = "https://huggingface.co/sand-ai/MAGI-2-preview/resolve/main/preview/"
    urls = {
        "gate": base + "model-00018-of-00056.safetensors",
        "up": base + "model-00019-of-00056.safetensors",
        "down": base + "model-00018-of-00056.safetensors",
    }
    names = magi2_expert_names(layer=2, head=0, expert=0)
    headers = {kind: remote_safetensors_header(url) for kind, url in urls.items()}
    float_weights = {
        kind: _remote_bf16_first_axis_slice(urls[kind], headers[kind], getattr(names, kind), 0)
        for kind in urls
    }
    loaded = load_remote_magi2_int4_expert(urls, layer=2, head=0, expert=0)
    x = mx.random.normal((2, 256)).astype(mx.bfloat16)
    gate = x @ float_weights["gate"]
    up = x @ float_weights["up"]
    paired = mx.stack((gate, up), axis=-1).reshape(2, 2560)
    reference = swiglu7(paired) @ float_weights["down"]
    started = time.perf_counter()
    quantized = Int4SwiGLUExpert(loaded.gate, loaded.up, loaded.down)(x)
    mx.eval(reference, quantized)
    forward_ms = (time.perf_counter() - started) * 1000
    relative_l2 = float(mx.sqrt(mx.sum((quantized - reference) ** 2)) / mx.sqrt(mx.sum(reference ** 2)))
    print(f"real-expert INT4 relative_l2={relative_l2:.6f} forward_ms={forward_ms:.2f}")
    assert loaded.names.flattened_expert == 0
    assert quantized.shape == reference.shape == (2, 256)
    assert quantized.dtype == mx.bfloat16
    assert relative_l2 < 0.25
