"""Mac-only Phase 3A stratified, bounded INT4/INT6 sensitivity scan.

Run only on the Mac MLX 0.32.0 venv.  It deliberately uses labelled synthetic
PreAdapter proxies, never calls them VAE/text-derived activations, and Range
loads selected expert rows plus the dense tensors needed by each sampled layer.
"""
from __future__ import annotations

import gc
import json
import os
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from magi2_mlx.calibration import default_cases, preadapter_proxy
from magi2_mlx.layer2 import HEAD_DIM, PreviewLayer2
from magi2_mlx.weights import LazyMagi2ExpertCache, Magi2CheckpointIndex

SAMPLED_LAYERS = (2, 3, 4, 14, 25, 37)


def _metric(actual, reference):
    delta, ref = actual.astype(mx.float32) - reference.astype(mx.float32), reference.astype(mx.float32)
    mx.eval(delta, ref)
    return {"relative_l2": float(mx.sqrt(mx.sum(delta * delta)) / mx.maximum(mx.sqrt(mx.sum(ref * ref)), mx.array(1e-12))),
            "max_abs": float(mx.max(mx.abs(delta)))}


def _set_audit(candidate, reference):
    for value in (candidate.router.indices, candidate.router.ranked_choice_scores,
                  candidate.router.sixth_seventh_margin, reference.router.indices,
                  reference.router.ranked_choice_scores, reference.router.sixth_seventh_margin):
        mx.eval(value)
    c_idx, r_idx = np.asarray(candidate.router.indices), np.asarray(reference.router.indices)
    c7, r7 = np.asarray(candidate.router.ranked_choice_scores), np.asarray(reference.router.ranked_choice_scores)
    cm, rm = np.asarray(candidate.router.sixth_seventh_margin), np.asarray(reference.router.sixth_seventh_margin)
    rows = []
    for token in range(c_idx.shape[0]):
        for head in range(c_idx.shape[1]):
            candidate_set, reference_set = set(c_idx[token, head]), set(r_idx[token, head])
            if candidate_set != reference_set:
                rows.append({"token": token, "head": head,
                             "entered": sorted(candidate_set - reference_set), "exited": sorted(reference_set - candidate_set),
                             "int6_margin_6_7": float(cm[token, head]), "bf16_margin_6_7": float(rm[token, head]),
                             "int6_biased_top7": c7[token, head].tolist(), "bf16_biased_top7": r7[token, head].tolist()})
    return rows


@pytest.mark.integration
def test_phase3a_stratified_int4_int6_scan():
    """Six layers, two labelled cases, modalities 0/1; no bulk conversion."""
    if os.environ.get("MAGI2_RUN_PHASE3A") != "1":
        pytest.skip("set MAGI2_RUN_PHASE3A=1 on the dedicated Mac MLX venv")
    index = Magi2CheckpointIndex.from_url("https://huggingface.co/sand-ai/MAGI-2-preview/resolve/main/preview/model.safetensors.index.json")
    pos = mx.arange(3, dtype=mx.float32)[:, None]
    freq = 1.0 / (10000.0 ** (mx.arange(HEAD_DIM // 2, dtype=mx.float32) / (HEAD_DIM // 2)))
    cos, sin = mx.cos(pos * freq), mx.sin(pos * freq)
    report = {"layers": list(SAMPLED_LAYERS), "modalities": [0, 1], "cases": []}
    for case in default_cases(tokens=3):
        case_report = {"name": case.name, "seed": case.seed, "input_class": case.input_class,
                       "real_encoder_derived": case.real_encoder_derived, "modalities": {}}
        initial = mx.array(preadapter_proxy(case)).astype(mx.bfloat16)
        for modality in (0, 1):
            # Bounded: enough for two paths at T=3 in one layer, but never model-wide.
            cache = LazyMagi2ExpertCache(index, max_experts=432)
            layers = []
            for number in SAMPLED_LAYERS:
                # 2->3->4 is a true short sequential window.  The later
                # stratified samples are isolated probes: jumping from Layer 4
                # to Layer 14 would create a fabricated transformer state.
                if number == 2:
                    int6_input = int4_input = bf16_input = initial
                    context = "sequential-window-start"
                elif number in (3, 4):
                    context = "sequential-window"
                else:
                    int6_input = int4_input = bf16_input = initial
                    context = "isolated-layer"
                layer = PreviewLayer2.from_remote(index, cache, layer=number)
                bf16 = layer.forward_trace(bf16_input, cos, sin, modality=modality, expert_mode="bf16")
                int6 = layer.forward_trace(int6_input, cos, sin, modality=modality, expert_mode="int6_g32")
                int4 = layer.forward_trace(int4_input, cos, sin, modality=modality, expert_mode="int4")
                rows6, rows4 = _set_audit(int6, bf16), _set_audit(int4, bf16)
                decisions = case.tokens * 12
                layers.append({"layer": number, "context": context, "int6": {"pre_router_hidden": _metric(int6.router_hidden, bf16.router_hidden), "attention": _metric(int6.attention, bf16.attention), "expert_moe": _metric(int6.moe, bf16.moe), "full_block": _metric(int6.output, bf16.output), "set_divergences": len(rows6), "decisions": decisions, "divergences": rows6}, "int4": {"pre_router_hidden": _metric(int4.router_hidden, bf16.router_hidden), "attention": _metric(int4.attention, bf16.attention), "expert_moe": _metric(int4.moe, bf16.moe), "full_block": _metric(int4.output, bf16.output), "set_divergences": len(rows4), "decisions": decisions, "divergences": rows4}})
                int6_input, int4_input, bf16_input = int6.output, int4.output, bf16.output
                del layer, int6, int4, bf16
                gc.collect(); mx.clear_cache()
            case_report["modalities"][str(modality)] = layers
        report["cases"].append(case_report)
    print("phase3a-sensitivity", json.dumps(report, sort_keys=True), "peak_memory", mx.get_peak_memory())
    assert all(len(c["modalities"]["0"]) == len(SAMPLED_LAYERS) for c in report["cases"])
