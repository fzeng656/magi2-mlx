"""Mac-only real BF16-vs-INT4 Phase-2E gate for bounded Preview layers."""
from __future__ import annotations

import gc
import time
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from magi2_mlx.layer2 import HEAD_DIM, PreviewLayer2
from magi2_mlx.weights import LazyMagi2ExpertCache, Magi2CheckpointIndex


def _metric(actual, reference):
    delta = (actual.astype(mx.float32) - reference.astype(mx.float32))
    mx.eval(delta)
    denom = mx.sqrt(mx.sum(reference.astype(mx.float32) ** 2))
    return float(mx.sqrt(mx.sum(delta * delta)) / denom), float(mx.max(mx.abs(delta)))


@pytest.mark.integration
def test_real_preview_bf16_int4_single_and_two_layer_gate():
    index = Magi2CheckpointIndex.from_url(
        "https://huggingface.co/sand-ai/MAGI-2-preview/resolve/main/preview/model.safetensors.index.json"
    )
    cache = LazyMagi2ExpertCache(index, max_experts=72)
    tokens = 1
    mx.random.seed(20260810)
    initial = mx.random.normal((tokens, 12288)).astype(mx.bfloat16)
    pos = mx.arange(tokens, dtype=mx.float32)[:, None]
    freq = 1.0 / (10000.0 ** (mx.arange(HEAD_DIM // 2, dtype=mx.float32) / (HEAD_DIM // 2)))
    cos, sin = mx.cos(pos * freq), mx.sin(pos * freq)

    results = []
    int4_input = bf16_input = initial
    for layer in (2, 3):
        load_started = time.perf_counter()
        block = PreviewLayer2.from_remote(index, cache, layer=layer)
        dense_load_ms = (time.perf_counter() - load_started) * 1000
        int4_started = time.perf_counter()
        int4 = block.forward_trace(int4_input, cos, sin, expert_mode="int4")
        mx.eval(int4.output, int4.router_probs, int4.router_indices)
        int4_ms = (time.perf_counter() - int4_started) * 1000
        stats_after_int4 = cache.stats()
        bf16_started = time.perf_counter()
        # This is the direct quantization comparison: route is literally the
        # int4 route, and BF16 rows came from the same cache entries/ranges.
        bf16_forced = block.forward_trace(
            bf16_input, cos, sin, expert_mode="bf16", route=(int4.router_probs, int4.router_indices)
        )
        mx.eval(bf16_forced.output)
        bf16_ms = (time.perf_counter() - bf16_started) * 1000
        stats_after_bf16 = cache.stats()
        attention_l2, attention_max = _metric(int4.attention, bf16_forced.attention)
        moe_l2, moe_max = _metric(int4.moe, bf16_forced.moe)
        block_l2, block_max = _metric(int4.output, bf16_forced.output)
        same_indices = bool(np.array_equal(np.asarray(int4.router_indices), np.asarray(bf16_forced.router_indices)))
        same_probs = bool(np.array_equal(np.asarray(int4.router_probs), np.asarray(bf16_forced.router_probs)))
        free_probs, free_indices = block.route_for_preadapter_output(bf16_input, cos, sin)
        mx.eval(free_probs, free_indices)
        free_indices_match = bool(np.array_equal(np.asarray(int4.router_indices), np.asarray(free_indices)))
        assert same_indices and same_probs
        assert np.isfinite(np.asarray(int4.output.astype(mx.float32))).all()
        assert np.isfinite(np.asarray(bf16_forced.output.astype(mx.float32))).all()
        assert int4.output.shape == bf16_forced.output.shape == (tokens, 12288)
        results.append({
            "layer": layer, "dense_load_ms": dense_load_ms, "int4_ms": int4_ms, "bf16_ms": bf16_ms,
            "attention_l2": attention_l2, "attention_max": attention_max,
            "moe_l2": moe_l2, "moe_max": moe_max, "block_l2": block_l2, "block_max": block_max,
            "after_int4": stats_after_int4, "after_bf16": stats_after_bf16,
            "free_router_indices_match": free_indices_match,
            "int4_bytes": cache.resident_bytes, "bf16_bytes": cache.resident_bf16_reference_bytes,
        })
        int4_input, bf16_input = int4.output, bf16_forced.output
        del int4, bf16_forced, block
        gc.collect()
        mx.clear_cache()

    print("phase2e-real", results, "peak_memory", mx.get_peak_memory())
    assert results[0]["after_int4"].loads == 72
    # Layer 3 has a different cache key, so bounded LRU must evict Layer 2.
    assert results[1]["after_int4"].evictions >= 72
