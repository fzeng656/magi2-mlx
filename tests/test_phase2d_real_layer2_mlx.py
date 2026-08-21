"""Mac-only bounded real Preview Layer-2 smoke/telemetry test."""
from __future__ import annotations

import time
import pytest

mx = pytest.importorskip("mlx.core")

from magi2_mlx.layer2 import HEAD_DIM, PreviewLayer2
from magi2_mlx.weights import LazyMagi2ExpertCache, Magi2CheckpointIndex


@pytest.mark.integration
def test_real_preview_layer2_bounded_mlx_metal():
    index_url = "https://huggingface.co/sand-ai/MAGI-2-preview/resolve/main/preview/model.safetensors.index.json"
    index = Magi2CheckpointIndex.from_url(index_url)
    cache = LazyMagi2ExpertCache(index, max_experts=72)
    started = time.perf_counter()
    block = PreviewLayer2.from_remote(index, cache)
    dense_load_ms = (time.perf_counter() - started) * 1000
    tokens = 1
    mx.random.seed(20260810)
    x = mx.random.normal((tokens, 12288)).astype(mx.bfloat16)
    positions = mx.arange(tokens, dtype=mx.float32)[:, None]
    frequencies = 1.0 / (10000.0 ** (mx.arange(HEAD_DIM // 2, dtype=mx.float32) / (HEAD_DIM // 2)))
    cos, sin = mx.cos(positions * frequencies), mx.sin(positions * frequencies)

    started = time.perf_counter()
    y = block(x, cos, sin, modality=0)
    mx.eval(y, block.last_router_probs, block.last_router_indices)
    cold_ms = (time.perf_counter() - started) * 1000
    cold_cache = cache.stats()

    started = time.perf_counter()
    y_warm = block(x, cos, sin, modality=0)
    mx.eval(y_warm)
    warm_ms = (time.perf_counter() - started) * 1000
    warm_cache = cache.stats()
    delta = (y - y_warm).astype(mx.float32)
    mx.eval(delta)
    repeat_l2 = float(mx.sqrt(mx.sum(delta * delta)) / mx.sqrt(mx.sum(y.astype(mx.float32) ** 2)))
    peak_memory = None
    try:
        peak_memory = mx.get_peak_memory()
    except AttributeError:
        pass
    print(
        "real-layer2 "
        f"shape={y.shape} dtype={y.dtype} dense_payload={block.telemetry.dense_payload_bytes} "
        f"dense_headers={block.telemetry.dense_header_bytes} dense_load_ms={dense_load_ms:.2f} "
        f"cold_ms={cold_ms:.2f} warm_ms={warm_ms:.2f} "
        f"cold_cache={cold_cache} warm_cache={warm_cache} "
        f"router_shape={block.last_router_probs.shape} router_sums={mx.sum(block.last_router_probs, axis=-1)} "
        f"repeat_rel_l2={repeat_l2:.8f} peak_memory={peak_memory}"
    )
    assert y.shape == (tokens, 12288) and y.dtype == mx.bfloat16
    assert block.last_router_probs.shape == block.last_router_indices.shape == (tokens, 12, 6)
    assert cold_cache.loads == 72 and warm_cache.hits >= 72
    assert repeat_l2 == 0.0
