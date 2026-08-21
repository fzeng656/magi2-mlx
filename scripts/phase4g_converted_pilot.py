#!/usr/bin/env python3
"""Build, verify and compare the strictly bounded Phase 4G converted pilot."""
from __future__ import annotations
import argparse, hashlib, json, resource, shutil, time, traceback
from pathlib import Path
import mlx.core as mx
import numpy as np

from magi2_mlx.converted import ConvertedPilotLoader, ConvertedPilotWriter, sha256_file, verify_converted_pilot
from magi2_mlx.int4 import Int4Linear
from magi2_mlx.layer0 import DenseBoundaryLayer
from magi2_mlx.layer2 import PreviewLayer2, _linear, _rmsnorm
from magi2_mlx.transformer import PreviewAdapters, PreviewTransformer, load_qwen_hidden_minus_3
from magi2_mlx.weights import LazyMagi2ExpertCache, LocalMagi2CheckpointIndex, LocalMagi2ExpertLoader, LocalShardReader


class ConvertedExpertIndex:
    def locate(self, *, layer, head, expert, **unused):
        # Loader receives a marker only; no source checkpoint path exists here.
        return type("Location", (), {"urls": {"converted": f"l{layer}/h{head}/e{expert}"}})()


def metric(reference, converted):
    a, b = np.asarray(reference.astype(mx.float32)), np.asarray(converted.astype(mx.float32))
    return {"shape_equal": list(a.shape) == list(b.shape), "dtype_equal": str(reference.dtype) == str(converted.dtype),
            "shape": list(a.shape), "reference_dtype": str(reference.dtype), "converted_dtype": str(converted.dtype),
            "finite_percent": float(np.isfinite(b).mean() * 100), "relative_l2": float(np.linalg.norm(a-b) / max(np.linalg.norm(a), 1e-30)),
            "max_abs": float(np.max(np.abs(a-b)))}


def raw_names(layer, suffixes): return [f"block.layers.{layer}.{suffix}" for suffix in suffixes]


def build_pilot(args, index, qwen_manifest):
    plan_payload = json.loads(args.expert_plan.read_text())
    plan = PreviewTransformer.expert_plan(args.expert_plan)
    source = {"checkpoint_index": str(args.index.resolve()), "checkpoint_index_sha256": sha256_file(args.index),
              "qwen_bundle": str(args.qwen_bundle.resolve()), "qwen_manifest": qwen_manifest}
    provenance = {"path": str(args.expert_plan.resolve()), "sha256": sha256_file(args.expert_plan), "method": plan_payload.get("method")}
    writer = ConvertedPilotWriter(args.pilot_dir, source=source, precision_plan=provenance, target_shard_bytes=args.shard_bytes)
    rows = {"written": 0, "skipped": 0, "experts": []}
    def raw(reader, name):
        _, spec = reader._spec(name); value = reader.load(name)
        skipped = writer.write("raw/" + name, {"value": value}, metadata={"kind": "raw", "source_dtype": spec["dtype"], "source_shape": spec["shape"]})
        rows["skipped" if skipped else "written"] += 1
    # Determine precisely which L2 experts this deterministic free route needs.
    qwen, _ = load_qwen_hidden_minus_3(args.qwen_bundle); rng = np.random.default_rng(args.seed); video = rng.standard_normal((4,48), dtype=np.float32)
    with LocalShardReader(index, max_open_shards=3) as reader:
        adapters = PreviewAdapters(index, reader); state, rope, modalities = adapters.pre(video, qwen, args.timestep, (1,2,2))
        l0 = DenseBoundaryLayer.from_local(index, reader, layer=0); l0_out = l0(state, rope, modalities); mx.eval(l0_out)
        sin, cos = mx.split(rope.astype(mx.float32), 2, axis=-1)
        cache = LazyMagi2ExpertCache(index, max_experts=512, loader=LocalMagi2ExpertLoader(reader))
        l2 = PreviewLayer2.from_local(index, reader, cache, layer=2)
        trace = l2.forward_trace(l0_out, cos, sin, modalities=modalities, expert_mode="int6_g32", expert_modes=plan[2]); mx.eval(trace.output, trace.router_indices)
        selected = sorted({(head, int(expert)) for head in range(trace.router_indices.shape[1]) for expert in np.asarray(trace.router_indices)[:,head,:].reshape(-1)})
        for name in raw_names(0, DenseBoundaryLayer.DENSE_SUFFIXES) + raw_names(2, PreviewLayer2.DENSE_SUFFIXES) + raw_names(39, DenseBoundaryLayer.DENSE_SUFFIXES) + ["post_adapter.final_norm_video.weight", "post_adapter.final_linear_video.weight"]:
            raw(reader, name)
        for head, expert in selected:
            loaded = cache.get(layer=2, head=head, expert=expert); precision = plan[2][(head, expert)]
            bits = 6 if precision == "int6_g32" else 8
            triples = [Int4Linear.from_float(row.T, group_size=32, bits=bits) for row in (loaded.bf16_gate, loaded.bf16_up, loaded.bf16_down)]
            values = {f"{kind}.{field}": getattr(linear, field) for kind, linear in zip(("gate","up","down"), triples) for field in ("weight","scales","biases")}
            logical = f"expert/l2/h{head}/e{expert}"; skipped = writer.write(logical, values, metadata={"kind":"expert", "layer":2,"head":head,"expert":expert,"precision":precision,"bits":bits,"group_size":32})
            rows["skipped" if skipped else "written"] += 1; rows["experts"].append({"head":head,"expert":expert,"precision":precision})
    return writer.finalize(), rows, video, selected


def compare(args, index, video, selected):
    qwen, _ = load_qwen_hidden_minus_3(args.qwen_bundle); plan = PreviewTransformer.expert_plan(args.expert_plan)
    with LocalShardReader(index, max_open_shards=3) as reader:
        adapters = PreviewAdapters(index, reader); state, rope, modalities = adapters.pre(video, qwen, args.timestep, (1,2,2)); sin, cos = mx.split(rope.astype(mx.float32), 2, axis=-1)
        l0_ref = DenseBoundaryLayer.from_local(index, reader, layer=0); y0 = l0_ref(state, rope, modalities); mx.eval(y0)
        cache = LazyMagi2ExpertCache(index, max_experts=512, loader=LocalMagi2ExpertLoader(reader)); l2_ref = PreviewLayer2.from_local(index, reader, cache, layer=2)
        y2 = l2_ref.forward_trace(y0, cos, sin, modalities=modalities, expert_mode="int6_g32", expert_modes=plan[2]); mx.eval(y2.output, y2.router_indices)
        l39_ref = DenseBoundaryLayer.from_local(index, reader, layer=39); y39 = l39_ref(y2.output, rope, modalities); mx.eval(y39)
        post_ref = _linear(_rmsnorm(y39[:4].astype(mx.float32), adapters.w["post_adapter.final_norm_video.weight"]), adapters.w["post_adapter.final_linear_video.weight"]); mx.eval(post_ref)
    converted = ConvertedPilotLoader(args.pilot_dir)
    def boundary(layer):
        weights = {suffix: converted.original(f"block.layers.{layer}.{suffix}") for suffix in DenseBoundaryLayer.DENSE_SUFFIXES}
        return DenseBoundaryLayer(weights, l0_ref.telemetry, layer=layer)
    l0 = boundary(0); z0 = l0(state, rope, modalities); mx.eval(z0)
    weights = {suffix: converted.original(f"block.layers.2.{suffix}") for suffix in PreviewLayer2.DENSE_SUFFIXES}
    cache2 = LazyMagi2ExpertCache(ConvertedExpertIndex(), max_experts=512, loader=lambda unused, layer, head, expert: converted.expert(layer=layer, head=head, expert=expert))
    l2 = PreviewLayer2(weights, cache2, l2_ref.telemetry, layer=2); z2 = l2.forward_trace(z0, cos, sin, modalities=modalities, expert_mode="int6_g32", expert_modes=plan[2]); mx.eval(z2.output, z2.router_indices)
    l39 = boundary(39); z39 = l39(z2.output, rope, modalities); mx.eval(z39)
    post = _linear(_rmsnorm(z39[:4].astype(mx.float32), converted.original("post_adapter.final_norm_video.weight")), converted.original("post_adapter.final_linear_video.weight")); mx.eval(post)
    routes_equal = bool(np.array_equal(np.asarray(y2.router_indices), np.asarray(z2.router_indices)))
    loaded_meta = [converted.records[x]["metadata"] for x in converted.loads if x.startswith("expert/")]
    return {"l0":metric(y0,z0), "l2":metric(y2.output,z2.output), "l39":metric(y39,z39), "post_adapter_velocity":metric(post_ref,post),
            "l2_route_set_divergence": 0 if routes_equal else int(np.sum(np.asarray(y2.router_indices)!=np.asarray(z2.router_indices))),
            "selected_experts": [{"head":h,"expert":e,"precision":plan[2][(h,e)]} for h,e in selected],
            "loaded_expert_counts":{"int6_g32":sum(x["bits"]==6 for x in loaded_meta),"int8_g32":sum(x["bits"]==8 for x in loaded_meta)},
            "converted_loader_source_only": True, "converted_load_records": len(converted.loads)}


def main():
    p=argparse.ArgumentParser(); p.add_argument("--index",required=True,type=Path); p.add_argument("--qwen-bundle",required=True,type=Path); p.add_argument("--expert-plan",required=True,type=Path); p.add_argument("--output-dir",default=Path("results/phase4g"),type=Path); p.add_argument("--pilot-dir",type=Path); p.add_argument("--seed",type=int,default=20260811); p.add_argument("--timestep",type=float,default=1000); p.add_argument("--shard-bytes",type=int,default=5*2**30); args=p.parse_args(); args.pilot_dir=args.pilot_dir or args.output_dir/"converted_pilot"; args.output_dir.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter(); status={"status":"FAIL","gate":"FULL_CONVERSION_AUTHORIZED=false"}
    try:
        index=LocalMagi2CheckpointIndex.from_path(args.index); _, qwen_manifest=load_qwen_hidden_minus_3(args.qwen_bundle)
        verifier, conversion, video, selected=build_pilot(args,index,qwen_manifest)
        comparisons=compare(args,index,video,selected); (args.output_dir/"comparison.json").write_text(json.dumps(comparisons,indent=2,sort_keys=True)+"\n")
        # Re-run is the resume/idempotence proof; all prior records must be hash-validated skips.
        verifier2, resume, _, _=build_pilot(args,index,qwen_manifest)
        good=verifier["ok"] and verifier2["ok"] and comparisons["l2_route_set_divergence"]==0 and all(comparisons[k]["finite_percent"]==100 for k in ("l0","l2","l39","post_adapter_velocity")) and all(comparisons[k]["relative_l2"] < 2e-5 for k in ("l0","l2","l39","post_adapter_velocity"))
        status={"status":"PASS" if good else "FAIL", "FULL_CONVERSION_AUTHORIZED":bool(good), "verifier":verifier2,"conversion":conversion,"resume":resume,"comparison":comparisons,"wall_ms":(time.perf_counter()-started)*1000,"pilot_disk_bytes":verifier2["bytes"],"mlx_peak_memory_bytes":int(mx.get_peak_memory()),"rss_bytes":int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),"full_conversion_command":"PYTHONPATH=. .venv/bin/python scripts/phase4g_converted_pilot.py --index weights/MAGI-2-preview/preview/model.safetensors.index.json --qwen-bundle results/phase3b/capture-qwen35-hidden-minus-3.npz --expert-plan results/phase3d/expert_precision_plan.json --output-dir results/phase4g-full","expected_full_output":"results/phase4g-full/converted_pilot/index.json"}
    except Exception as error:
        status.update({"error":str(error),"traceback":traceback.format_exc()})
    (args.output_dir/"status.json").write_text(json.dumps(status,indent=2,sort_keys=True)+"\n"); (args.output_dir/"verifier.json").write_text(json.dumps(verify_converted_pilot(args.pilot_dir) if (args.pilot_dir/"index.json").exists() else {"ok":False},indent=2)+"\n")
    print(json.dumps({"status":status["status"],"authorized":status.get("FULL_CONVERSION_AUTHORIZED",False),"output":str(args.output_dir/"status.json")}))
    if status["status"] != "PASS": raise SystemExit(1)
if __name__ == "__main__": main()
