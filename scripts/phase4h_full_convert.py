#!/usr/bin/env python3
"""Phase 4H full, resumable MAGI-2 Preview conversion (Mac/MLX only)."""
from __future__ import annotations

import argparse
import json
import re
import resource
import time
import traceback
from pathlib import Path

import mlx.core as mx

from magi2_mlx.converted import (ConvertedPilotWriter, canonical_json, sha256_file,
                                  verify_converted_pilot)
from magi2_mlx.int4 import Int4Linear
from magi2_mlx.weights import LocalMagi2CheckpointIndex, LocalShardReader

PACKED = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.(W_gate|W_up|W_down)$")


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(canonical_json(value)); tmp.replace(path)


def expert_plan(path: Path) -> dict[tuple[int, int, int], str]:
    rows = json.loads(path.read_text())["experts"]
    plan = {(int(x["layer"]), int(x["head"]), int(x["expert"])): x["precision"] for x in rows}
    expected = {(l, h, e) for l in range(2, 38) for h in range(12) for e in range(256)}
    if set(plan) != expected or not set(plan.values()) <= {"int6_g32", "int8_g32"}:
        raise ValueError("Phase 3D plan is not exactly complete for L2..L37")
    return plan


def expected_names(weight_map: dict[str, str]) -> set[str]:
    packed = {name for name in weight_map if PACKED.match(name)}
    if len(packed) != 36 * 3:
        raise ValueError(f"expected 108 packed MoE tensors, found {len(packed)}")
    raw = {"raw/" + name for name in weight_map if name not in packed}
    experts = {f"expert/l{l}/h{h}/e{e}" for l in range(2, 38) for h in range(12) for e in range(256)}
    return raw | experts


def verify_full(root: Path, wanted: set[str], plan: dict[tuple[int, int, int], str]) -> dict:
    base = verify_converted_pilot(root); index = json.loads((root / "index.json").read_text())
    records = index.get("tensors", {}); errors = list(base["errors"])
    have = set(records)
    missing, extra = wanted - have, have - wanted
    if missing: errors.append(f"missing:{len(missing)}")
    if extra: errors.append(f"unexpected:{len(extra)}")
    int6 = int8 = raw = 0
    for name, row in records.items():
        meta = row.get("metadata", {})
        if name.startswith("expert/"):
            m = re.match(r"expert/l(\d+)/h(\d+)/e(\d+)$", name)
            if not m: errors.append("bad_expert_name:" + name); continue
            key = tuple(map(int, m.groups())); expected_precision = plan.get(key)
            if meta.get("precision") != expected_precision or meta.get("bits") != (6 if expected_precision == "int6_g32" else 8) or meta.get("group_size") != 32:
                errors.append("expert_metadata:" + name)
            if meta.get("source_dtype") != "BF16" or set(row.get("arrays", {})) != {f"{k}.{x}" for k in ("gate", "up", "down") for x in ("weight", "scales", "biases")}:
                errors.append("expert_arrays:" + name)
            int6 += expected_precision == "int6_g32"; int8 += expected_precision == "int8_g32"
        elif name.startswith("raw/"):
            raw += 1
            if meta.get("kind") != "raw" or meta.get("source_dtype") not in {"BF16", "F32"}:
                errors.append("raw_metadata:" + name)
    # Logical <=5GiB manifest, each digest covers the immutable component hashes.
    groups, current, used = [], [], 0
    for name in sorted(records):
        row = records[name]
        if current and used + row["bytes"] > index["target_shard_bytes"]:
            groups.append(current); current, used = [], 0
        current.append(name); used += row["bytes"]
    if current: groups.append(current)
    shard_rows = []
    for n, names in enumerate(groups):
        payload = [{"name": x, "path": records[x]["path"], "bytes": records[x]["bytes"], "sha256": records[x]["sha256"]} for x in names]
        shard_rows.append({"shard": f"logical-{n:05d}", "bytes": sum(x["bytes"] for x in payload), "tensor_count": len(payload), "sha256": __import__("hashlib").sha256(canonical_json(payload).encode()).hexdigest(), "tensors": payload})
    manifest = {"format": "magi2-mlx-converted-v1", "expected_tensor_count": len(wanted), "tensor_count": len(records), "shards": shard_rows,
                "counts": {"raw_high_precision": raw, "int6_g32": int6, "int8_g32": int8}}
    atomic_json(root / "manifest.json", manifest)
    return {**base, "ok": not errors, "errors": errors, "expected_tensor_count": len(wanted), "raw_high_precision": raw,
            "int6_g32": int6, "int8_g32": int8, "shard_count": len(shard_rows)}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--index", required=True, type=Path); p.add_argument("--expert-plan", required=True, type=Path)
    p.add_argument("--output-dir", default=Path("results/phase4h"), type=Path); p.add_argument("--converted-dir", type=Path); p.add_argument("--shard-bytes", type=int, default=5 * 2**30); p.add_argument("--checkpoint-every", type=int, default=32)
    args = p.parse_args(); args.converted_dir = args.converted_dir or args.output_dir / "converted"; args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time(); status_path = args.output_dir / "status.json"; progress_path = args.output_dir / "progress.jsonl"
    current = {"status": "RUNNING", "FULL_CONVERSION_COMPLETE": False, "CONVERTED_FULL_FORWARD_PASS": False}
    def publish(**more):
        current.update(more); current.update({"elapsed_seconds": time.time()-started, "mlx_peak_memory_bytes": int(mx.get_peak_memory()), "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)})
        atomic_json(status_path, current)
        with progress_path.open("a") as stream: stream.write(json.dumps(current, sort_keys=True) + "\n")
    try:
        plan = expert_plan(args.expert_plan); checkpoint = LocalMagi2CheckpointIndex.from_path(args.index); wanted = expected_names(checkpoint.weight_map)
        source = {"checkpoint_index": str(args.index.resolve()), "checkpoint_index_sha256": sha256_file(args.index)}
        provenance = {"path": str(args.expert_plan.resolve()), "sha256": sha256_file(args.expert_plan), "method": json.loads(args.expert_plan.read_text()).get("method")}
        writer = ConvertedPilotWriter(args.converted_dir, source=source, precision_plan=provenance, target_shard_bytes=args.shard_bytes, checkpoint_every=args.checkpoint_every)
        done = len(writer.records); written = skipped = 0
        publish(total_tensors=len(wanted), converted_tensors=done, bytes_written=sum(x["bytes"] for x in writer.records.values()), current="resume", int6_count=sum(x.get("metadata",{}).get("bits")==6 for x in writer.records.values()), int8_count=sum(x.get("metadata",{}).get("bits")==8 for x in writer.records.values()), high_precision_count=sum(x.get("metadata",{}).get("kind")=="raw" for x in writer.records.values()), shard_count=0)
        with LocalShardReader(checkpoint, max_open_shards=3) as reader:
            for name in sorted(checkpoint.weight_map):
                if PACKED.match(name): continue
                _, spec = reader._spec(name); value = reader.load(name)
                skip = writer.write("raw/" + name, {"value": value}, metadata={"kind":"raw", "source_dtype": spec["dtype"], "source_shape": spec["shape"]})
                skipped += skip; written += not skip; done += 1
                if done % args.checkpoint_every == 0: publish(total_tensors=len(wanted), converted_tensors=done, bytes_written=sum(x["bytes"] for x in writer.records.values()), current=name, written=written, skipped=skipped, int6_count=sum(x.get("metadata",{}).get("bits")==6 for x in writer.records.values()), int8_count=sum(x.get("metadata",{}).get("bits")==8 for x in writer.records.values()), high_precision_count=sum(x.get("metadata",{}).get("kind")=="raw" for x in writer.records.values()), shard_count=0)
            for layer in range(2, 38):
                for head in range(12):
                    for expert in range(256):
                        precision = plan[(layer, head, expert)]; bits = 6 if precision == "int6_g32" else 8
                        logical = f"expert/l{layer}/h{head}/e{expert}"
                        if writer._valid(logical): skip = True
                        else:
                            prefix = f"block.layers.{layer}.mlp.moe_mlp."
                            rows = {kind: reader.load_expert_row(prefix + source_name, head * 256 + expert) for kind, source_name in (("gate","W_gate"),("up","W_up"),("down","W_down"))}
                            q = {kind: Int4Linear.from_float(rows[kind].T, group_size=32, bits=bits) for kind in rows}
                            values = {f"{kind}.{field}": getattr(q[kind], field) for kind in q for field in ("weight", "scales", "biases")}
                            skip = writer.write(logical, values, metadata={"kind":"expert", "layer":layer, "head":head, "expert":expert, "precision":precision, "bits":bits, "group_size":32, "source_dtype":"BF16", "source_shape":[256,1280]})
                        skipped += skip; written += not skip; done += 1
                        if done % args.checkpoint_every == 0: publish(total_tensors=len(wanted), converted_tensors=done, bytes_written=sum(x["bytes"] for x in writer.records.values()), current=logical, written=written, skipped=skipped, int6_count=sum(x.get("metadata",{}).get("bits")==6 for x in writer.records.values()), int8_count=sum(x.get("metadata",{}).get("bits")==8 for x in writer.records.values()), high_precision_count=sum(x.get("metadata",{}).get("kind")=="raw" for x in writer.records.values()), shard_count=0)
        writer.checkpoint(); verifier = verify_full(args.converted_dir, wanted, plan)
        atomic_json(args.output_dir / "verifier.json", verifier)
        publish(status="PASS" if verifier["ok"] else "FAIL", FULL_CONVERSION_COMPLETE=bool(verifier["ok"]), verifier=verifier, total_tensors=len(wanted), converted_tensors=len(writer.records), bytes_written=sum(x["bytes"] for x in writer.records.values()), written=written, skipped=skipped, current="complete", int6_count=verifier["int6_g32"], int8_count=verifier["int8_g32"], high_precision_count=verifier["raw_high_precision"], shard_count=verifier["shard_count"])
        if not verifier["ok"]: raise SystemExit(1)
    except Exception as error:
        publish(status="FAIL", latest_error=str(error), traceback=traceback.format_exc(), FULL_CONVERSION_COMPLETE=False)
        raise

if __name__ == "__main__": main()
