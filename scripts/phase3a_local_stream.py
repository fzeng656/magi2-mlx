#!/usr/bin/env python3
"""Phase 3C: local-shard, continuous precision calibration.

This is intentionally a launcher script, not an automatically-running pytest
test.  Default execution is the full 2..37 scan and must be started manually
on the Mac that owns the local official checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

# Direct execution from ``scripts/`` must find the adjacent project package;
# this keeps the documented Mac command independent of editable installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magi2_mlx.activation_bundle import load_activation_bundle
from magi2_mlx.calibration import default_cases, preadapter_proxy
from magi2_mlx.layer2 import HEAD_DIM, PreviewLayer2
from magi2_mlx.phase3a import Phase3AStateStore
from magi2_mlx.weights import (LazyMagi2ExpertCache, LocalMagi2ExpertLoader,
                                LocalMagi2CheckpointIndex, LocalShardReader)


def _metric(actual, reference):
    ref = reference.astype(mx.float32)
    delta = actual.astype(mx.float32) - ref
    mx.eval(delta, ref)
    return {"relative_l2": float(mx.sqrt(mx.sum(delta * delta)) /
                                 mx.maximum(mx.sqrt(mx.sum(ref * ref)), mx.array(1e-12))),
            "max_abs": float(mx.max(mx.abs(delta)))}


def _route_audit(candidate, reference):
    for value in (candidate.router.indices, reference.router.indices,
                  candidate.router.sixth_seventh_margin, reference.router.sixth_seventh_margin):
        mx.eval(value)
    got, base = np.asarray(candidate.router.indices), np.asarray(reference.router.indices)
    got_margin, base_margin = (np.asarray(candidate.router.sixth_seventh_margin),
                               np.asarray(reference.router.sixth_seventh_margin))
    jaccards, changed = [], 0
    for token in range(got.shape[0]):
        for head in range(got.shape[1]):
            a, b = set(got[token, head].tolist()), set(base[token, head].tolist())
            jaccards.append(len(a & b) / len(a | b))
            changed += a != b
    return {"top6_set_divergences": changed, "decisions": len(jaccards),
            "top6_jaccard_mean": float(np.mean(jaccards)),
            "bf16_margin_6_7": {"min": float(np.min(base_margin)), "median": float(np.median(base_margin))},
            "int6_margin_6_7": {"min": float(np.min(got_margin)), "median": float(np.median(got_margin))}}


def _rope(tokens: int):
    positions = mx.arange(tokens, dtype=mx.float32)[:, None]
    frequencies = 1.0 / (10000.0 ** (mx.arange(HEAD_DIM // 2, dtype=mx.float32) / (HEAD_DIM // 2)))
    return mx.cos(positions * frequencies), mx.sin(positions * frequencies)


def _state_key(case_name: str, modality: int, precision: str) -> str:
    return f"{case_name}__m{modality}__{precision}"


def _mode_for_layer(candidate: str, layer: int, threshold_schedule: dict[int, str] | None = None) -> str:
    """Fixed Phase 3C policies; BF16 is always the independent reference."""
    if candidate == "bf16":
        return "bf16"
    if candidate == "int8_g32":
        return "int8_g32"
    if candidate == "mixed_a_int6_l2_16_int8_l17_37":
        return "int6_g32" if layer <= 16 else "int8_g32"
    if candidate == "mixed_b_int6_l2_29_int8_l30_37":
        return "int6_g32" if layer <= 29 else "int8_g32"
    if candidate == "threshold_from_int6_trace" and threshold_schedule is not None:
        return threshold_schedule[layer]
    raise ValueError(f"unknown Phase 3C candidate: {candidate}")


DEFAULT_CANDIDATES = ("bf16", "int8_g32", "mixed_a_int6_l2_16_int8_l17_37",
                      "mixed_b_int6_l2_29_int8_l30_37")


def _expert_plan(path: str | Path) -> dict[int, dict[tuple[int, int], str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    grouped: dict[int, dict[tuple[int, int], str]] = {}
    for item in payload["experts"]:
        grouped.setdefault(int(item["layer"]), {})[(int(item["head"]), int(item["expert"]))] = item["precision"]
    if set(grouped) != set(range(2, 38)) or any(len(value) != 12 * 256 for value in grouped.values()):
        raise ValueError("expert plan must define all 36 * 12 * 256 main experts")
    return grouped


def _threshold_schedule(path: str | Path, *, max_rel_l2: float, max_divergences: int) -> dict[int, str]:
    """Promote only clean layers from an already-completed INT6 trace."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
    schedule = {}
    for row in rows:
        entries = [entry for entry in row["entries"] if entry.get("candidate", "int6_g32") == "int6_g32"]
        if not entries:
            continue
        clean = (max(entry["full_block"]["relative_l2"] for entry in entries) <= max_rel_l2 and
                 sum(entry["top6_set_divergences"] for entry in entries) <= max_divergences)
        schedule[int(row["layer"])] = "int6_g32" if clean else "int8_g32"
    if set(schedule) != set(range(2, 38)):
        raise ValueError("INT6 trace must contain layers 2..37 for threshold schedule")
    return schedule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.environ.get("MAGI2_LOCAL_CHECKPOINT"),
                        help="local preview/model.safetensors.index.json (or MAGI2_LOCAL_CHECKPOINT)")
    parser.add_argument("--output-dir", default="results/phase3a-r")
    parser.add_argument("--layers", default="2-37", help="inclusive range, e.g. 2-3 for smoke")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-open-shards", type=int, default=3)
    parser.add_argument("--max-experts", type=int, default=2048)
    parser.add_argument("--activation-bundle", action="append", default=[],
                        help="captured .npz bundle; repeatable, uses its adjacent JSON manifest")
    parser.add_argument("--candidates", nargs="+", default=list(DEFAULT_CANDIDATES),
                        help="independent free-route trajectories to compare against BF16")
    parser.add_argument("--int6-trace", help="completed 2..37 INT6 JSONL for optional threshold candidate")
    parser.add_argument("--threshold-max-rel-l2", type=float, default=0.02)
    parser.add_argument("--threshold-max-divergences", type=int, default=0)
    parser.add_argument("--expert-plan", help="Phase 3D expert_precision_plan.json for the expert_plan candidate")
    args = parser.parse_args()
    if not args.checkpoint:
        parser.error("--checkpoint or MAGI2_LOCAL_CHECKPOINT is required")
    allowed = set(DEFAULT_CANDIDATES) | {"threshold_from_int6_trace", "expert_plan"}
    if not set(args.candidates) <= allowed or "bf16" not in args.candidates:
        parser.error("--candidates must be known candidates and include bf16")
    threshold_schedule = None
    if "threshold_from_int6_trace" in args.candidates:
        if not args.int6_trace:
            parser.error("threshold_from_int6_trace requires --int6-trace")
        threshold_schedule = _threshold_schedule(args.int6_trace, max_rel_l2=args.threshold_max_rel_l2,
                                                 max_divergences=args.threshold_max_divergences)
    expert_plan = None
    if "expert_plan" in args.candidates:
        if not args.expert_plan:
            parser.error("expert_plan requires --expert-plan")
        expert_plan = _expert_plan(args.expert_plan)
    first, last = (int(value) for value in args.layers.split("-", 1))
    if not 2 <= first <= last <= 37:
        parser.error("--layers must lie within 2-37")

    index, store = LocalMagi2CheckpointIndex.from_path(args.checkpoint), Phase3AStateStore(args.output_dir)
    if args.activation_bundle:
        inputs = []
        for bundle_path in args.activation_bundle:
            bundle = load_activation_bundle(bundle_path)
            inputs.append({"name": bundle.name, "seed": bundle.manifest.get("provenance", {}).get("seed"),
                           "input_class": "captured-real-model-activation", "real_encoder_derived": bool(bundle.manifest["real_encoder_derived"]),
                           "real_model_derived": True, "modality": bundle.modality, "activation": bundle.activation,
                           "bundle_manifest": bundle.manifest})
    else:
        inputs = [{"name": case.name, "seed": case.seed, "input_class": case.input_class,
                   "real_encoder_derived": False, "real_model_derived": False, "modality": modality,
                   "activation": preadapter_proxy(case), "bundle_manifest": None}
                  for case in default_cases(tokens=3) for modality in (0, 1)]
    progress = store.load_progress() if args.resume else None
    if progress:
        states = store.load_states()
        start = int(progress["last_completed_layer"]) + 1
        if start < first or start > last + 1:
            raise RuntimeError("resume checkpoint does not match requested layer range")
    else:
        states = {_state_key(item["name"], item["modality"], candidate): item["activation"].astype(np.float32)
                  for item in inputs for candidate in args.candidates}
        start = first

    for number in range(start, last + 1):
        started = time.monotonic()
        # Reader/cache lifetime is exactly one layer. Dense weights load once;
        # all case/modality/precision routes share cached BF16 expert rows.
        with LocalShardReader(index, max_open_shards=args.max_open_shards) as reader:
            cache = LazyMagi2ExpertCache(index, max_experts=args.max_experts,
                                         loader=LocalMagi2ExpertLoader(reader))
            block = PreviewLayer2.from_local(index, reader, cache, layer=number)
            entries = []
            next_states = dict(states)
            for item in inputs:
                modality = item["modality"]
                cos, sin = _rope(item["activation"].shape[0])
                bf_key = _state_key(item["name"], modality, "bf16")
                bf16 = block.forward_trace(mx.array(states[bf_key]).astype(mx.bfloat16), cos, sin,
                                               modality=modality, expert_mode="bf16")
                for candidate in args.candidates:
                    if candidate == "bf16":
                        continue
                    candidate_key = _state_key(item["name"], modality, candidate)
                    mode = "int6_g32" if candidate == "expert_plan" else _mode_for_layer(candidate, number, threshold_schedule)
                    result = block.forward_trace(mx.array(states[candidate_key]).astype(mx.bfloat16), cos, sin,
                                                 modality=modality, expert_mode=mode,
                                                 expert_modes=None if candidate != "expert_plan" else expert_plan[number])
                    entries.append({"case": item["name"], "seed": item["seed"], "input_class": item["input_class"],
                                    "real_encoder_derived": item["real_encoder_derived"], "real_model_derived": item["real_model_derived"],
                                    "activation_bundle": item["bundle_manifest"], "modality": modality,
                                    "candidate": candidate, "expert_mode": mode,
                                    "comparison": f"free-route BF16 vs {candidate}",
                                    "pre_router_hidden": _metric(result.router_hidden, bf16.router_hidden),
                                    "attention": _metric(result.attention, bf16.attention),
                                    "expert_moe": _metric(result.moe, bf16.moe),
                                    "full_block": _metric(result.output, bf16.output),
                                    **_route_audit(result, bf16)})
                    mx.eval(result.output)
                    next_states[candidate_key] = np.asarray(result.output.astype(mx.float32))
                # NPZ resumes must preserve the numerical trajectory, not
                # serialize MLX BF16 host views (which NumPy cannot safely
                # reinterpret on every MLX/NumPy combination).
                next_states[bf_key] = np.asarray(bf16.output.astype(mx.float32))
            reader_stats, cache_stats = reader.stats(), cache.stats()
            record = {"phase": "3A-R", "layer": number, "entries": entries,
                      "synthetic_proxy_only": not bool(args.activation_bundle),
                      "dense": {"requests": block.telemetry.dense_requests,
                                "payload_bytes": block.telemetry.dense_payload_bytes, "source": block.telemetry.source},
                      "local_io": reader_stats.__dict__, "expert_cache": cache_stats.__dict__,
                      "elapsed_seconds": round(time.monotonic() - started, 3),
                      "mlx_peak_memory_bytes": int(mx.get_peak_memory())}
            store.append_layer(record)
            states = next_states
        store.checkpoint(last_completed_layer=number, states=states,
                         metadata={"phase": "3A-R", "checkpoint": str(index.index_path),
                                   "layers": args.layers, "synthetic_proxy_only": not bool(args.activation_bundle),
                                   "activation_bundles": args.activation_bundle})
        print(f"phase3a-r layer={number} entries={len(entries)} elapsed_s={record['elapsed_seconds']:.1f} "
              f"expert_loads={record['expert_cache']['loads']} io_bytes={record['local_io']['payload_bytes']}", flush=True)
        del block, cache
        gc.collect(); mx.clear_cache()


if __name__ == "__main__":
    main()
