from __future__ import annotations

import importlib.util
from pathlib import Path


def _module():
    source = Path(__file__).parents[1] / "scripts" / "derive_expert_precision_plan.py"
    spec = importlib.util.spec_from_file_location("phase3d_plan", source)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_expert_plan_is_complete_budgeted_and_prefers_high_sensitivity():
    module = _module()
    records = [
        {"layer": 2, "head": 0, "expert": 1, "usage_probability": 1.0, "boundary_exposure": 2.0,
         "int6_relative_l2": .1, "int6_weighted_relative_l2": .1},
        {"layer": 2, "head": 0, "expert": 2, "usage_probability": .1, "boundary_exposure": 0.0,
         "int6_relative_l2": .001, "int6_weighted_relative_l2": .001},
    ]
    plan = module.derive_plan(records, target_payload_gib=105.0)
    assert len(plan["experts"]) == 36 * 12 * 256
    assert plan["storage_estimate"]["target_met"] is True
    selected = {(x["layer"], x["head"], x["expert"]): x["precision"] for x in plan["experts"]}
    assert selected[2, 0, 1] == "int8_g32"
    assert plan["numerical_gate"]["gate_approval"] is False


def test_expert_plan_marks_route_divergence_as_blocked():
    module = _module()
    rows = [{"entries": [{"top6_set_divergences": 1, "full_block": {"relative_l2": .1},
                            "expert_moe": {"relative_l2": .2}, "top6_jaccard_mean": .9}]}]
    plan = module.derive_plan([], target_payload_gib=105.0, validation_rows=rows)
    assert plan["numerical_gate"]["status"] == "BLOCKED_ROUTE_INSTABILITY"
