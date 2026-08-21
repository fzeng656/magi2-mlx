"""Phase 2C sparse gather/scatter tests; run natively on MLX/Metal when available."""
from __future__ import annotations

import numpy as np
import pytest
import time

mx = pytest.importorskip("mlx.core")

from magi2_mlx.int4 import Int4Linear
from magi2_mlx.model import Int4SwiGLUExpert, Magi2HeadSparseMoE, SparseMoE, router_topk
from magi2_mlx.weights import LazyMagi2ExpertCache, Magi2CheckpointIndex


def _tiny_expert(seed: int) -> Int4SwiGLUExpert:
    mx.random.seed(seed)
    return Int4SwiGLUExpert(
        Int4Linear.from_float(mx.random.normal((32, 32)).astype(mx.float16)),
        Int4Linear.from_float(mx.random.normal((32, 32)).astype(mx.float16)),
        Int4Linear.from_float(mx.random.normal((32, 32)).astype(mx.float16)),
    )


def test_sparse_gather_scatter_matches_reference_and_skips_unselected_256_experts():
    x = mx.random.normal((4, 32)).astype(mx.float16)
    logits = np.full((4, 256), -20.0, dtype=np.float32)
    routed = ((0, 3, 11, 47, 100, 255), (1, 3, 8, 47, 99, 254), (2, 9, 17, 63, 128, 253), (4, 10, 18, 64, 129, 252))
    for token, expert_ids in enumerate(routed):
        logits[token, list(expert_ids)] = np.arange(6, dtype=np.float32)
    experts, calls = {}, []
    def get(expert_id: int):
        calls.append(expert_id)
        return experts.setdefault(expert_id, _tiny_expert(expert_id))

    sparse = SparseMoE(get, top_k=6)
    output, probs, indices = sparse(x, mx.array(logits))
    reference = mx.zeros_like(x)
    for expert_id in np.unique(np.asarray(indices)).tolist():
        selected_prob = mx.sum(mx.where(indices == expert_id, probs, 0.0), axis=-1, keepdims=True)
        reference = reference + get(expert_id)(x) * selected_prob.astype(x.dtype)
    mx.eval(output, reference, probs, indices)
    assert probs.shape == indices.shape == (4, 6)
    assert np.all((np.asarray(indices) >= 0) & (np.asarray(indices) < 256))
    assert sparse.last_stats.routed_assignments == 24
    assert sparse.last_stats.selected_experts == len(set(calls)) < 256
    delta = np.asarray((output - reference).astype(mx.float32))
    reference_np = np.asarray(reference.astype(mx.float32))
    relative_l2 = np.linalg.norm(delta) / np.linalg.norm(reference_np)
    # Gathered INT4 GEMMs use different Metal tile/reduction shapes from the
    # full-token reference; require the meaningful numerical metric instead of
    # a brittle elementwise FP16 comparison.
    assert relative_l2 < 5e-3


def test_twelve_head_sparse_layout_preserves_head_axis():
    x = mx.ones((1, 12, 32), dtype=mx.float16)
    logits = mx.zeros((1, 12, 256), dtype=mx.float32)
    experts = {}
    def get(head: int, expert: int):
        return experts.setdefault((head, expert), _tiny_expert(head * 256 + expert))
    output, probs, indices = Magi2HeadSparseMoE(get, top_k=1)(x, logits)
    mx.eval(output, probs, indices)
    assert output.shape == x.shape and probs.shape == indices.shape == (1, 12, 1)
    assert np.all((np.asarray(indices) >= 0) & (np.asarray(indices) < 256))


@pytest.mark.integration
def test_real_layer2_top6_lazy_cache_sparse_forward_metrics():
    """Official Preview Layer 2: six exact expert rows, never a full shard."""
    index_url = "https://huggingface.co/sand-ai/MAGI-2-preview/resolve/main/preview/model.safetensors.index.json"
    cache = LazyMagi2ExpertCache(Magi2CheckpointIndex.from_url(index_url), max_experts=12)
    x = mx.random.normal((2, 256)).astype(mx.bfloat16)
    logits = np.full((2, 256), -20.0, dtype=np.float32)
    logits[:, [0, 1, 2, 3, 4, 5]] = np.arange(6, dtype=np.float32)
    sparse = SparseMoE(lambda expert: cache.get(layer=2, head=0, expert=expert), top_k=6)
    load_started = time.perf_counter()
    output, probs, indices = sparse(x, mx.array(logits))
    mx.eval(output, probs, indices)
    cold_ms = (time.perf_counter() - load_started) * 1000
    after_cold = cache.stats()

    forward_started = time.perf_counter()
    cached_output, _, _ = sparse(x, mx.array(logits))
    mx.eval(cached_output)
    cached_ms = (time.perf_counter() - forward_started) * 1000
    after_warm = cache.stats()

    reference = mx.zeros_like(x)
    for expert_id in np.unique(np.asarray(indices)).tolist():
        selected_prob = mx.sum(mx.where(indices == expert_id, probs, 0.0), axis=-1, keepdims=True)
        reference = reference + cache.get(layer=2, head=0, expert=expert_id)(x) * selected_prob.astype(x.dtype)
    mx.eval(reference)
    delta = np.asarray((output - reference).astype(mx.float32))
    reference_np = np.asarray(reference.astype(mx.float32))
    relative_l2 = float(np.linalg.norm(delta) / np.linalg.norm(reference_np))
    print(
        "real-layer2-top6 "
        f"selected={sparse.last_stats.selected_experts} cache_cold=h{after_cold.hits}/m{after_cold.misses} "
        f"cache_warm=h{after_warm.hits}/m{after_warm.misses} resident_bytes={after_warm.resident_bytes} "
        f"cold_ms={cold_ms:.2f} warm_ms={cached_ms:.2f} relative_l2={relative_l2:.8f}"
    )
    assert set(np.unique(np.asarray(indices)).tolist()) == {0, 1, 2, 3, 4, 5}
    assert after_cold.loads == after_cold.misses == 6 and after_cold.hits == 0
    assert after_warm.hits == 6 and after_warm.resident_experts == 6 and after_warm.resident_bytes > 0
    assert relative_l2 < 5e-3
