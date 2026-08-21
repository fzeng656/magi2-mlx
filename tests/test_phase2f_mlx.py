"""Mac-only bounded diagnosis of real Preview Layer-3 router divergence."""
from __future__ import annotations

import json
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from magi2_mlx.layer2 import HEAD_DIM, PreviewLayer2
from magi2_mlx.weights import LazyMagi2ExpertCache, Magi2CheckpointIndex


def _metric(actual, reference):
    delta = actual.astype(mx.float32) - reference.astype(mx.float32)
    mx.eval(delta)
    denominator = mx.maximum(mx.sqrt(mx.sum(reference.astype(mx.float32) ** 2)), mx.array(1e-12))
    return {"relative_l2": float(mx.sqrt(mx.sum(delta * delta)) / denominator), "max_abs": float(mx.max(mx.abs(delta)))}


def _route_rows(int4, bf16):
    """Host-only audit table: T*12 is deliberately small bounded control data."""
    for array in (int4.router.indices, int4.router.ranked_choice_scores, int4.router.scores,
                  int4.router.probs, int4.router.sixth_seventh_margin,
                  bf16.router.indices, bf16.router.ranked_choice_scores, bf16.router.scores,
                  bf16.router.probs, bf16.router.sixth_seventh_margin):
        mx.eval(array)
    rows = []
    for token in range(int4.router.indices.shape[0]):
        for head in range(int4.router.indices.shape[1]):
            i_idx = np.asarray(int4.router.indices)[token, head].tolist()
            b_idx = np.asarray(bf16.router.indices)[token, head].tolist()
            i_scores = np.asarray(int4.router.scores)[token, head]
            b_scores = np.asarray(bf16.router.scores)[token, head]
            rows.append({
                "token": token, "head": head,
                "int4_top6": i_idx, "bf16_top6": b_idx,
                "int4_biased_top7": np.asarray(int4.router.ranked_choice_scores)[token, head].tolist(),
                "bf16_biased_top7": np.asarray(bf16.router.ranked_choice_scores)[token, head].tolist(),
                "int4_raw_top6": i_scores[i_idx].tolist(), "bf16_raw_top6": b_scores[b_idx].tolist(),
                "int4_weights": np.asarray(int4.router.probs)[token, head].tolist(),
                "bf16_weights": np.asarray(bf16.router.probs)[token, head].tolist(),
                "int4_margin_6_7": float(np.asarray(int4.router.sixth_seventh_margin)[token, head]),
                "bf16_margin_6_7": float(np.asarray(bf16.router.sixth_seventh_margin)[token, head]),
                # A ranking permutation keeps the selected expert *set* intact;
                # record it separately from a true Top-6 membership replacement.
                "divergent": set(i_idx) != set(b_idx), "order_changed": i_idx != b_idx,
                "entered": sorted(set(i_idx) - set(b_idx)), "exited": sorted(set(b_idx) - set(i_idx)),
            })
    return rows


def _route_rate(rows):
    return sum(row["divergent"] for row in rows), len(rows)


@pytest.mark.integration
def test_real_preview_router_divergence_multitoken_modalities_and_int6():
    index = Magi2CheckpointIndex.from_url(
        "https://huggingface.co/sand-ai/MAGI-2-preview/resolve/main/preview/model.safetensors.index.json"
    )
    # T=2 can select up to 144 distinct experts/layer.  The cap remains bounded
    # and intentionally evicts across layers/modality passes rather than retaining a model.
    cache = LazyMagi2ExpertCache(index, max_experts=144)
    mx.random.seed(20260811)
    initial = mx.random.normal((2, 12288)).astype(mx.bfloat16)
    pos = mx.arange(2, dtype=mx.float32)[:, None]
    freq = 1.0 / (10000.0 ** (mx.arange(HEAD_DIM // 2, dtype=mx.float32) / (HEAD_DIM // 2)))
    cos, sin = mx.cos(pos * freq), mx.sin(pos * freq)
    reported = {}

    for modality in (0, 1):
        layer2 = PreviewLayer2.from_remote(index, cache, layer=2)
        l2_int4 = layer2.forward_trace(initial, cos, sin, modality=modality, expert_mode="int4")
        l2_bf16 = layer2.forward_trace(
            initial, cos, sin, modality=modality, expert_mode="bf16",
            route=(l2_int4.router_probs, l2_int4.router_indices),
        )
        layer3 = PreviewLayer2.from_remote(index, cache, layer=3)
        l3_int4_free = layer3.forward_trace(l2_int4.output, cos, sin, modality=modality, expert_mode="int4")
        l3_bf16_free = layer3.forward_trace(l2_bf16.output, cos, sin, modality=modality, expert_mode="bf16")
        # (a) BF16 hidden/input, but INT4 experts: router must remain exactly the
        # BF16 free route because expert precision is downstream from selection.
        l3_bf_hidden_int4 = layer3.forward_trace(l2_bf16.output, cos, sin, modality=modality, expert_mode="int4")
        # (b) INT4 hidden/input with BF16-path route: isolates route replacement.
        l3_int4_bf_route = layer3.forward_trace(
            l2_int4.output, cos, sin, modality=modality, expert_mode="int4",
            route=(l3_bf16_free.router_probs, l3_bf16_free.router_indices),
        )
        for trace in (l3_int4_free, l3_bf16_free, l3_bf_hidden_int4, l3_int4_bf_route):
            mx.eval(trace.output, trace.router_hidden, trace.router.indices, trace.router.probs)
            assert np.isfinite(np.asarray(trace.output.astype(mx.float32))).all()
        assert np.array_equal(np.asarray(l3_bf_hidden_int4.router_indices), np.asarray(l3_bf16_free.router_indices))
        assert np.array_equal(np.asarray(l3_bf_hidden_int4.router_probs), np.asarray(l3_bf16_free.router_probs))
        rows = _route_rows(l3_int4_free, l3_bf16_free)
        divergent, total = _route_rate(rows)
        reported[f"modality_{modality}"] = {
            "router_hidden": _metric(l3_int4_free.router_hidden, l3_bf16_free.router_hidden),
            "free_block": _metric(l3_int4_free.output, l3_bf16_free.output),
            "same_bf_hidden_int4_experts": _metric(l3_bf_hidden_int4.output, l3_bf16_free.output),
            "int4_hidden_forced_bf_route": _metric(l3_int4_bf_route.output, l3_bf16_free.output),
            "route_only_delta": _metric(l3_int4_free.output, l3_int4_bf_route.output),
            "divergent_decisions": divergent, "total_decisions": total,
            "order_changed_decisions": sum(row["order_changed"] for row in rows),
            "rows": rows,
        }

        if modality == 0:
            # MLX supports groups 32/64/128, not group 16; INT6-g32 is the
            # smallest directly supported higher-fidelity alternative.
            l2_int6 = layer2.forward_trace(initial, cos, sin, modality=0, expert_mode="int6_g32")
            l3_int6 = layer3.forward_trace(l2_int6.output, cos, sin, modality=0, expert_mode="int6_g32")
            int6_rows = _route_rows(l3_int6, l3_bf16_free)
            expert = cache.get(layer=3, head=0, expert=int(np.asarray(l3_int4_free.router_indices)[0, 0, 0]))
            expert_input = l3_int4_free.router_hidden[:1, 0, :]
            expert_bf16, expert_g32, expert_int6 = expert.bf16_forward(expert_input), expert(expert_input), expert.int4_forward(expert_input, group_size=32, bits=6)
            mx.eval(expert_bf16, expert_g32, expert_int6)
            reported["int6_vs_int4_modality_0"] = {
                "single_expert_g32": _metric(expert_g32, expert_bf16),
                "single_expert_int6": _metric(expert_int6, expert_bf16),
                "layer2_int6_forced_route": _metric(l2_int6.output, l2_bf16.output),
                "layer3_int6_free": _metric(l3_int6.output, l3_bf16_free.output),
                "int6_divergent_decisions": _route_rate(int6_rows),
                "int4_g32_resident_bytes": cache.resident_bytes,
                "int6_g32_variant_bytes": sum(
                    item[0].variant_nbytes(group_size=32, bits=6) for item in cache._entries.values()
                ),
            }
    print("phase2f-real", json.dumps(reported, sort_keys=True), "peak_memory", mx.get_peak_memory())
    assert reported["modality_0"]["total_decisions"] == 24
    assert reported["modality_1"]["total_decisions"] == 24
