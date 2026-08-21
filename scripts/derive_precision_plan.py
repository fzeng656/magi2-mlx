#!/usr/bin/env python3
"""Derive a non-approving Phase 3C per-layer precision/storage plan."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


FIXED_HIGH_PRECISION = ["router", "router.expert_bias", "gate", "MHC/control", "dense/shared paths"]
# Header-derived MAGI Preview payload inventory.  These constants are exact
# byte counts from the local official safetensors index, not disk estimates.
MAIN_MOE_BF16_BYTES = 217_432_719_360
KNOWN_NON_MOE_BYTES = 10_675_138_816
LAYERS = tuple(range(2, 38))
QUANTIZED_BYTES_PER_BF16_BYTE = {"int6_g32": 7 / 16, "int8_g32": 9 / 16, "bf16": 1.0}


def _candidate_rows(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        for entry in row["entries"]:
            grouped[entry.get("candidate", "int6_g32")].append({"layer": row["layer"], **entry})
    return grouped


def _storage(per_layer: dict[int, str]) -> dict:
    if set(per_layer) != set(LAYERS):
        raise ValueError("storage estimate needs every main MoE layer 2..37")
    per_layer_bf16 = MAIN_MOE_BF16_BYTES // len(LAYERS)
    main = sum(int(per_layer_bf16 * QUANTIZED_BYTES_PER_BF16_BYTE[per_layer[layer]]) for layer in LAYERS)
    total = main + KNOWN_NON_MOE_BYTES
    return {"main_moe_bytes": main, "known_non_moe_bytes": KNOWN_NON_MOE_BYTES,
            "payload_only_total_bytes": total, "payload_only_total_gib": total / 2**30,
            "headroom_to_128_gib_bytes": 128 * 2**30 - total,
            "feasible_as_payload_only": total <= 128 * 2**30,
            "caveat": "Payload-only lower bound; MLX allocator, runtime activations, quantization workspaces and the text encoder require additional memory."}


def derive_plan(rows: list[dict], *, source: str, max_rel_l2: float, max_set_divergences: int) -> dict:
    """Select INT8 unless a candidate's all entries meet the stated threshold."""
    grouped = _candidate_rows(rows)
    candidates = {}
    for name, entries in grouped.items():
        by_layer: dict[int, list[dict]] = defaultdict(list)
        for entry in entries:
            by_layer[entry["layer"]].append(entry)
        candidates[name] = {"layers": {
            str(layer): {"max_full_block_relative_l2": max(item["full_block"]["relative_l2"] for item in layer_entries),
                         "max_expert_moe_relative_l2": max(item["expert_moe"]["relative_l2"] for item in layer_entries),
                         "total_top6_set_divergences": sum(item["top6_set_divergences"] for item in layer_entries),
                         "minimum_top6_jaccard_mean": min(item["top6_jaccard_mean"] for item in layer_entries),
                         "expert_mode": {item["expert_mode"] for item in layer_entries}.pop()}
            for layer, layer_entries in sorted(by_layer.items())}}
    # Conservative threshold-derived policy: only use INT6 on layers proven
    # clean in the threshold trajectory; promote all other main experts to INT8.
    threshold = grouped.get("threshold_from_int6_trace", [])
    by_layer: dict[int, list[dict]] = defaultdict(list)
    for entry in threshold:
        by_layer[entry["layer"]].append(entry)
    per_layer = {}
    for layer in LAYERS:
        entries = by_layer.get(layer, [])
        clean = bool(entries) and max(item["full_block"]["relative_l2"] for item in entries) <= max_rel_l2 and sum(item["top6_set_divergences"] for item in entries) <= max_set_divergences
        per_layer[layer] = "int6_g32" if clean else "int8_g32"
    return {"source": source, "target_hardware": "128GB Apple Silicon", "gate_approval": False,
            "gate_status": "CALIBRATED_NO_BULK_CONVERSION", "thresholds": {"max_full_block_relative_l2": max_rel_l2, "max_top6_set_divergences": max_set_divergences},
            "fixed_high_precision": FIXED_HIGH_PRECISION,
            "recommendation": "Do not bulk-convert the checkpoint. This is a payload-only precision plan derived from independent free-route calibration.",
            "candidate_metrics": candidates,
            "per_layer_main_expert_precision": {str(layer): per_layer[layer] for layer in LAYERS},
            "storage_estimate": _storage(per_layer)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", help="Phase 3C JSONL")
    parser.add_argument("--output", default="precision_plan.json")
    parser.add_argument("--max-rel-l2", type=float, default=0.02)
    parser.add_argument("--max-set-divergences", type=int, default=0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.report).read_text(encoding="utf-8").splitlines() if line]
    plan = derive_plan(rows, source=str(Path(args.report)), max_rel_l2=args.max_rel_l2,
                       max_set_divergences=args.max_set_divergences)
    Path(args.output).write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
