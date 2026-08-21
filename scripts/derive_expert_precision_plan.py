#!/usr/bin/env python3
"""Turn Phase 3D selected-expert sensitivity into a budgeted precision plan."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LAYERS = range(2, 38)
HEADS, EXPERTS = 12, 256
MAIN_MOE_BF16_BYTES, KNOWN_NON_MOE_BYTES = 217_432_719_360, 10_675_138_816
EXPERT_BF16_BYTES = MAIN_MOE_BF16_BYTES // (36 * HEADS * EXPERTS)
BYTES = {"int6_g32": EXPERT_BF16_BYTES * 7 // 16, "int8_g32": EXPERT_BF16_BYTES * 9 // 16}


def derive_plan(records: list[dict], *, target_payload_gib: float, validation_rows: list[dict] | None = None) -> dict:
    """Keep all main experts INT6; spend the remaining budget on high-risk INT8."""
    target = int(target_payload_gib * 2**30)
    by_key = {(x["layer"], x["head"], x["expert"]): x for x in records}
    scored = []
    for key, item in by_key.items():
        # Usage is a probability-weighted count, boundary exposure is the
        # sum of inverse 6/7 margins, and contribution is measured directly
        # from this expert's selected BF16 vs INT6 output.
        score = item["usage_probability"] * (item["int6_weighted_relative_l2"] + 0.25 * item["int6_relative_l2"]) * (1.0 + item["boundary_exposure"])
        scored.append((score, key))
    scored.sort(reverse=True)
    scores = {key: score for score, key in scored}
    base = KNOWN_NON_MOE_BYTES + 36 * HEADS * EXPERTS * BYTES["int6_g32"]
    upgrade = BYTES["int8_g32"] - BYTES["int6_g32"]
    slots = max(0, (target - base) // upgrade)
    promoted = {key for _, key in scored[:slots]}
    experts = []
    for layer in LAYERS:
        for head in range(HEADS):
            for expert in range(EXPERTS):
                key = (layer, head, expert)
                evidence = by_key.get(key)
                experts.append({"layer": layer, "head": head, "expert": expert,
                                "precision": "int8_g32" if key in promoted else "int6_g32",
                                "sensitivity_score": 0.0 if evidence is None else scores[key]})
    main = sum(BYTES[item["precision"]] for item in experts)
    total = main + KNOWN_NON_MOE_BYTES
    gate = {"status": "PENDING_SEQUENTIAL_FREE_ROUTE_VALIDATION", "gate_approval": False,
            "requirement": "Validate this exact per-expert plan across L2--L37 against independent BF16 before any conversion."}
    if validation_rows:
        entries = [row["entries"][0] for row in validation_rows]
        divergences = sum(item["top6_set_divergences"] for item in entries)
        gate = {"status": "PASS" if divergences == 0 else "BLOCKED_ROUTE_INSTABILITY", "gate_approval": divergences == 0,
                "layers": len(entries), "worst_full_block_relative_l2": max(item["full_block"]["relative_l2"] for item in entries),
                "worst_expert_moe_relative_l2": max(item["expert_moe"]["relative_l2"] for item in entries),
                "total_top6_set_divergences": divergences,
                "minimum_top6_jaccard_mean": min(item["top6_jaccard_mean"] for item in entries)}
    return {"schema_version": 1, "target_payload_gib": target_payload_gib,
            "fixed_high_precision": ["router", "router.expert_bias", "gate", "MHC/control", "dense/shared paths"],
            "method": "BF16 free-route usage + Top6/Top7 exposure + selected-expert BF16/INT6 contribution sensitivity",
            "experts": experts,
            "counts": {"int6_g32": len(experts) - len(promoted), "int8_g32": len(promoted)},
            "storage_estimate": {"main_moe_bytes": main, "known_non_moe_bytes": KNOWN_NON_MOE_BYTES,
                                 "payload_only_total_bytes": total, "payload_only_total_gib": total / 2**30,
                                 "target_met": total <= target, "headroom_to_128_gib_bytes": 128 * 2**30 - total},
            "numerical_gate": gate}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sensitivity_json")
    parser.add_argument("--output", default="expert_precision_plan.json")
    parser.add_argument("--target-payload-gib", type=float, default=105.0)
    parser.add_argument("--validation-report", help="completed Phase 3D validation JSONL")
    args = parser.parse_args()
    payload = json.loads(Path(args.sensitivity_json).read_text())
    validation = None if not args.validation_report else [json.loads(line) for line in Path(args.validation_report).read_text().splitlines() if line]
    plan = derive_plan(payload["experts"], target_payload_gib=args.target_payload_gib, validation_rows=validation)
    Path(args.output).write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
