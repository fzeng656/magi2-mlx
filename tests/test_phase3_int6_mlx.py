"""Mac-only final INT6-g32 validation on bounded real Preview layers.

This remains deliberately small: T=3 and layers 2--4.  It Range-loads only
expert rows selected by actual routes and never downloads a checkpoint shard.
"""
from __future__ import annotations

import json
import gc
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from magi2_mlx.layer2 import HEAD_DIM, PreviewLayer2
from magi2_mlx.weights import LazyMagi2ExpertCache, Magi2CheckpointIndex


def _metric(actual, reference):
    delta = actual.astype(mx.float32) - reference.astype(mx.float32)
    ref = reference.astype(mx.float32)
    mx.eval(delta, ref)
    denominator = mx.maximum(mx.sqrt(mx.sum(ref * ref)), mx.array(1e-12))
    return {
        "relative_l2": float(mx.sqrt(mx.sum(delta * delta)) / denominator),
        "max_abs": float(mx.max(mx.abs(delta))),
    }


def _finite(value):
    mx.eval(value)
    return bool(np.isfinite(np.asarray(value.astype(mx.float32))).all())


def _set_rows(candidate, reference):
    """Small host audit of all T*12 Top-6 decisions, including Top-6/7 gaps."""
    for value in (
        candidate.router.indices, candidate.router.ranked_choice_scores,
        candidate.router.sixth_seventh_margin, reference.router.indices,
        reference.router.ranked_choice_scores, reference.router.sixth_seventh_margin,
    ):
        mx.eval(value)
    c_idx, r_idx = np.asarray(candidate.router.indices), np.asarray(reference.router.indices)
    c_ranked, r_ranked = np.asarray(candidate.router.ranked_choice_scores), np.asarray(reference.router.ranked_choice_scores)
    c_margin, r_margin = np.asarray(candidate.router.sixth_seventh_margin), np.asarray(reference.router.sixth_seventh_margin)
    rows = []
    for token in range(c_idx.shape[0]):
        for head in range(c_idx.shape[1]):
            candidate_set, reference_set = set(c_idx[token, head].tolist()), set(r_idx[token, head].tolist())
            if candidate_set != reference_set:
                rows.append({
                    "token": token, "head": head,
                    "int6_top6": c_idx[token, head].tolist(), "bf16_top6": r_idx[token, head].tolist(),
                    "entered": sorted(candidate_set - reference_set), "exited": sorted(reference_set - candidate_set),
                    "int6_biased_top7": c_ranked[token, head].tolist(), "bf16_biased_top7": r_ranked[token, head].tolist(),
                    "int6_margin_6_7": float(c_margin[token, head]), "bf16_margin_6_7": float(r_margin[token, head]),
                    "jaccard": len(candidate_set & reference_set) / len(candidate_set | reference_set),
                })
    return rows


@pytest.mark.integration
def test_real_preview_int6_g32_three_tokens_three_layers_two_modalities():
    index = Magi2CheckpointIndex.from_url(
        "https://huggingface.co/sand-ai/MAGI-2-preview/resolve/main/preview/model.safetensors.index.json"
    )
    # A layer can select at most T * 12 * 6 = 216 distinct rows per path.  The
    # two free paths can be disjoint, so 432 is an explicit bounded maximum.
    cache = LazyMagi2ExpertCache(index, max_experts=432)
    tokens, layers = 3, (2, 3, 4)
    mx.random.seed(20260812)
    initial = mx.random.normal((tokens, 12288)).astype(mx.bfloat16)
    positions = mx.arange(tokens, dtype=mx.float32)[:, None]
    frequencies = 1.0 / (10000.0 ** (mx.arange(HEAD_DIM // 2, dtype=mx.float32) / (HEAD_DIM // 2)))
    cos, sin = mx.cos(positions * frequencies), mx.sin(positions * frequencies)
    report = {"tokens": tokens, "layers": list(layers), "modalities": {}}

    for modality in (0, 1):
        int6_input = bf16_input = initial
        layer_reports = []
        for layer_number in layers:
            layer = PreviewLayer2.from_remote(index, cache, layer=layer_number)
            # Independent free paths are the deployment-relevant comparison.
            int6 = layer.forward_trace(int6_input, cos, sin, modality=modality, expert_mode="int6_g32")
            bf16 = layer.forward_trace(bf16_input, cos, sin, modality=modality, expert_mode="bf16")
            values = (int6.attention, bf16.attention, int6.router_hidden, bf16.router_hidden,
                      int6.moe, bf16.moe, int6.output, bf16.output)
            assert all(_finite(value) for value in values)
            rows = _set_rows(int6, bf16)
            decisions = tokens * 12
            layer_reports.append({
                "layer": layer_number,
                "pre_router_hidden": _metric(int6.router_hidden, bf16.router_hidden),
                "attention": _metric(int6.attention, bf16.attention),
                "moe": _metric(int6.moe, bf16.moe),
                "full_block": _metric(int6.output, bf16.output),
                "nan_or_inf": False,
                "changed_token_heads": len(rows),
                "total_token_heads": decisions,
                "set_overlap_jaccard_mean": (sum(row["jaccard"] for row in rows) + (decisions - len(rows))) / decisions,
                "divergences": rows,
            })
            int6_input, bf16_input = int6.output, bf16.output
            del int6, bf16, layer
            gc.collect()
            mx.clear_cache()
        report["modalities"][str(modality)] = layer_reports

    print("phase3-int6-real", json.dumps(report, sort_keys=True), "peak_memory", mx.get_peak_memory())
    assert all(len(report["modalities"][str(modality)]) == 3 for modality in (0, 1))
