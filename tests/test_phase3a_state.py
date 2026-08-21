from __future__ import annotations

import json
import ast
import importlib.util
from pathlib import Path
import numpy as np

from magi2_mlx.phase3a import Phase3AStateStore


def test_phase3a_state_store_is_append_safe_and_restores_tiny_trajectories(tmp_path):
    store = Phase3AStateStore(tmp_path)
    store.append_layer({"layer": 2, "entries": []})
    states = {"case__m0__bf16": np.arange(6, dtype=np.float32).reshape(1, 6),
              "case__m0__int6_g32": np.ones((1, 6), dtype=np.float32)}
    store.checkpoint(last_completed_layer=2, states=states, metadata={"phase": "3A-R"})
    assert [json.loads(line)["layer"] for line in store.report_path.read_text().splitlines()] == [2]
    assert store.load_progress()["last_completed_layer"] == 2
    restored = store.load_states()
    assert np.array_equal(restored["case__m0__bf16"], states["case__m0__bf16"])


def test_phase3a_launcher_keeps_metric_reference_and_serializes_float32_states():
    source = Path(__file__).parents[1] / "scripts" / "phase3a_local_stream.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    metric = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_metric")
    first, second = metric.body[:2]
    assert isinstance(first, ast.Assign) and isinstance(second, ast.Assign)
    assert ast.unparse(first.targets[0]) == "ref"
    assert "reference.astype(mx.float32)" in ast.unparse(first.value)
    assert ast.unparse(second.targets[0]) == "delta"
    assert ast.unparse(second.value).endswith("- ref")
    text = source.read_text(encoding="utf-8")
    assert "np.asarray(bf16.output.astype(mx.float32))" in text
    assert "np.asarray(result.output.astype(mx.float32))" in text


def test_phase3c_launcher_declares_int8_and_requested_mixed_policies():
    text = (Path(__file__).parents[1] / "scripts" / "phase3a_local_stream.py").read_text(encoding="utf-8")
    assert '"int8_g32"' in text
    assert 'mixed_a_int6_l2_16_int8_l17_37' in text
    assert 'mixed_b_int6_l2_29_int8_l30_37' in text
    assert 'threshold_from_int6_trace' in text


def test_precision_plan_uses_threshold_trace_and_exact_payload_accounting(tmp_path):
    source = Path(__file__).parents[1] / "scripts" / "derive_precision_plan.py"
    spec = importlib.util.spec_from_file_location("derive_precision_plan", source)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    rows = [{"layer": layer, "entries": [{"candidate": "threshold_from_int6_trace", "expert_mode": "int6_g32",
             "full_block": {"relative_l2": 0.01 if layer == 2 else 0.03}, "expert_moe": {"relative_l2": 0.02},
             "top6_set_divergences": 0 if layer == 2 else 1, "top6_jaccard_mean": 1.0}]} for layer in range(2, 38)]
    plan = module.derive_plan(rows, source="fixture.jsonl", max_rel_l2=0.02, max_set_divergences=0)
    assert plan["gate_approval"] is False
    assert plan["per_layer_main_expert_precision"]["2"] == "int6_g32"
    assert plan["per_layer_main_expert_precision"]["3"] == "int8_g32"
    assert plan["storage_estimate"]["main_moe_bytes"] == 121_550_929_920
    assert plan["storage_estimate"]["known_non_moe_bytes"] == 10_675_138_816
