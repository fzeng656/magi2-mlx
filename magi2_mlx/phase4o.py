"""Layer-bank converted runtime used by the bounded Phase 4O sampler.

Banks are derived *only* from the hash-addressed Phase 4H converted store.
They intentionally duplicate that store on disk: the runtime trade is a
single safetensors open and a bounded number of MLX materialisations per layer
instead of thousands of tiny record opens.  A bank is released after its layer.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Iterable

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .converted import FORMAT, canonical_json, sha256_file
from .int4 import Int4Linear
from .weights import Magi2Int4Expert, magi2_expert_names

BANK_FORMAT = "magi2-mlx-layer-bank-v1"
FIELDS = ("gate.weight", "gate.scales", "gate.biases", "up.weight", "up.scales", "up.biases", "down.weight", "down.scales", "down.biases")


def build_layer_banks(converted_root: str | Path, bank_root: str | Path, *, layers: Iterable[int] = range(2, 38)) -> dict[str, Any]:
    """Create atomic layer banks from converted files, never an original shard.

    One layer is assembled at a time.  The largest temporary host allocation is
    one layer's expert payload (about 3--4 GiB on Preview), deliberately far
    below the Phase4N cache experiment.
    """
    source = Path(converted_root); out = Path(bank_root)
    index_path = source / "index.json"; index_bytes = index_path.read_bytes()
    index = json.loads(index_bytes)
    if index.get("format") != FORMAT:
        raise ValueError("layer banks require a converted-v1 source")
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"format": BANK_FORMAT, "source_index_sha256": hashlib.sha256(index_bytes).hexdigest(), "layers": {}}
    records: dict[str, Any] = index["tensors"]
    for layer in layers:
        destination = out / f"layer-{layer:02d}.safetensors"
        groups: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
        dense: list[tuple[str, str]] = []
        prefix = f"expert/l{layer}/"
        raw_prefix = f"raw/block.layers.{layer}."
        for name, row in records.items():
            if name.startswith(prefix):
                meta = row["metadata"]; groups.setdefault((int(meta["bits"]), int(meta["group_size"])), []).append((int(meta["head"]), int(meta["expert"]), name))
            elif name.startswith(raw_prefix):
                dense.append((name[len(raw_prefix):], name))
        if not groups:
            raise ValueError(f"converted source has no experts for layer {layer}")
        arrays: dict[str, np.ndarray] = {}; group_rows: list[dict[str, Any]] = []
        # Dense tensors retain their exact bit patterns in the bank.
        for suffix, name in dense:
            with safe_open(str(source / records[name]["path"]), framework="np") as handle:
                arrays[f"dense/{suffix}"] = np.array(handle.get_tensor("value"), copy=True)
        for gi, ((bits, group_size), members) in enumerate(sorted(groups.items())):
            members.sort()
            collected: dict[str, list[np.ndarray]] = {field: [] for field in FIELDS}
            for _, _, name in members:
                with safe_open(str(source / records[name]["path"]), framework="np") as handle:
                    for field in FIELDS:
                        collected[field].append(np.array(handle.get_tensor(field), copy=True))
            for field, values in collected.items():
                arrays[f"g{gi}/{field}"] = np.stack(values, axis=0)
            group_rows.append({"key": f"g{gi}", "bits": bits, "group_size": group_size,
                               "members": [[head, expert] for head, expert, _ in members]})
            del collected
        temporary = destination.with_suffix(".partial")
        save_file(arrays, str(temporary), metadata={"format": BANK_FORMAT, "layer": str(layer)})
        with temporary.open("rb") as handle: os.fsync(handle.fileno())
        os.replace(temporary, destination)
        manifest["layers"][str(layer)] = {"path": destination.name, "bytes": destination.stat().st_size,
                                             "sha256": sha256_file(destination), "groups": group_rows,
                                             "dense": sorted(suffix for suffix, _ in dense)}
        del arrays
    temporary = out / "index.partial"; temporary.write_text(canonical_json(manifest)); os.replace(temporary, out / "index.json")
    return manifest


class _LayerBank(AbstractContextManager):
    def __init__(self, owner: "LayerBankConvertedLoader", layer: int):
        self.owner, self.layer = owner, layer; self.row = owner.bank_index["layers"][str(layer)]
        self.path = owner.bank_root / self.row["path"]
        if not self.path.is_file() or self.path.stat().st_size != self.row["bytes"]:
            raise ValueError(f"invalid layer bank {layer}")
        self.direct_mlx = owner.direct_mlx
        started = time.perf_counter()
        # MLX's safetensors reader constructs MLX arrays directly.  This is
        # deliberately opt-in: the established NumPy route remains the exact
        # Phase4O reference until the sampler's latent gate accepts this path.
        self.handle = mx.load(str(self.path)) if self.direct_mlx else safe_open(str(self.path), framework="np")
        owner.profile_data["file_opens"] += 1; owner.profile_data["safetensors_seconds"] += time.perf_counter() - started
        owner.profile_data["converted_load_requests"] += 1; owner._unique.add(f"bank/l{layer}")
        self.groups = {row["key"]: row for row in self.row["groups"]}; self._arrays: dict[str, dict[str, mx.array]] = {}

    def dense(self, suffixes: Iterable[str]) -> dict[str, mx.array]:
        started = time.perf_counter(); result = {}
        for suffix in suffixes:
            raw = self.handle[f"dense/{suffix}"] if self.direct_mlx else self.handle.get_tensor(f"dense/{suffix}")
            is_bf16 = raw.dtype == (mx.uint16 if self.direct_mlx else np.uint16)
            result[suffix] = raw.view(mx.bfloat16) if is_bf16 else raw
        self.owner.profile_data["mlx_array_seconds"] += time.perf_counter() - started
        self.owner.profile_data["converted_load_requests"] += len(result); self.owner._unique.update(f"dense/l{self.layer}/{x}" for x in result)
        self.owner._set_resident(sum(int(x.nbytes) for x in result.values()))
        return result

    def expert(self, *, layer: int, head: int, expert: int) -> Magi2Int4Expert:
        if layer != self.layer: raise ValueError("expert requested outside resident layer")
        for key, row in self.groups.items():
            try: slot = row["members"].index([head, expert])
            except ValueError: continue
            if key not in self._arrays:
                started = time.perf_counter(); packed = {}
                for field in FIELDS:
                    raw = self.handle[f"{key}/{field}"] if self.direct_mlx else self.handle.get_tensor(f"{key}/{field}")
                    is_bf16 = raw.dtype == (mx.uint16 if self.direct_mlx else np.uint16)
                    packed[field] = raw.view(mx.bfloat16) if is_bf16 else raw
                self.owner.profile_data["mlx_array_seconds"] += time.perf_counter() - started
                self.owner.profile_data["converted_load_requests"] += len(FIELDS); self.owner._unique.add(f"expert-group/l{layer}/{key}")
                self._arrays[key] = packed; self.owner._set_resident(sum(int(x.nbytes) for x in packed.values()))
            values = self._arrays[key]; bits, group_size = int(row["bits"]), int(row["group_size"])
            linears = [Int4Linear(values[f"{kind}.weight"][slot], values[f"{kind}.scales"][slot], values[f"{kind}.biases"][slot], group_size, bits) for kind in ("gate", "up", "down")]
            loaded = Magi2Int4Expert(magi2_expert_names(layer, head, expert), *linears); loaded._variants[(group_size, bits)] = tuple(linears)
            return loaded
        raise KeyError(f"missing bank expert l{layer}/h{head}/e{expert}")

    def __exit__(self, *exc: object) -> None:
        if not self.direct_mlx and hasattr(self.handle, "__exit__"):
            self.handle.__exit__(None, None, None)
        self.handle = None  # releases mmap before MLX objects are dropped by caller
        self._arrays.clear()
        self.owner._resident = 0; self.owner.profile_data["layer_residency_bytes"] = 0


class LayerBankConvertedLoader:
    """Converted-only loader whose residency unit is exactly one Transformer layer."""
    def __init__(self, converted_root: str | Path, bank_root: str | Path, *, direct_mlx: bool = False):
        self.root = Path(converted_root); self.bank_root = Path(bank_root)
        self.index = json.loads((self.root / "index.json").read_text()); self.records = self.index["tensors"]
        self.bank_index = json.loads((self.bank_root / "index.json").read_text())
        if self.index.get("format") != FORMAT or self.bank_index.get("format") != BANK_FORMAT:
            raise ValueError("invalid converted or layer-bank format")
        if self.bank_index["source_index_sha256"] != sha256_file(self.root / "index.json"):
            raise ValueError("layer banks were not derived from this converted index")
        self.direct_mlx = direct_mlx
        self.loads: list[str] = []; self._unique: set[str] = set(); self._resident = 0
        self.profile_data = {"converted_load_requests": 0, "file_opens": 0, "safetensors_seconds": 0.0,
                             "mlx_array_seconds": 0.0, "layer_residency_bytes": 0, "layer_residency_peak_bytes": 0}

    def _set_resident(self, added: int) -> None:
        self._resident += added; self.profile_data["layer_residency_bytes"] = self._resident
        self.profile_data["layer_residency_peak_bytes"] = max(self.profile_data["layer_residency_peak_bytes"], self._resident)

    def open_layer(self, layer: int):
        if str(layer) in self.bank_index["layers"]:
            return _LayerBank(self, layer)
        # Boundary layers have no experts, so retaining the old converted-only
        # record scope is both smaller and avoids manufacturing empty banks.
        owner = self
        class _BoundaryRecords(AbstractContextManager):
            def dense(self, suffixes: Iterable[str]) -> dict[str, mx.array]:
                return {suffix: owner.original(f"block.layers.{layer}.{suffix}") for suffix in suffixes}
            def expert(self, **unused: Any) -> Magi2Int4Expert:
                raise ValueError("boundary layers have no expert bank")
            def __exit__(self, *exc: object) -> None: return None
        return _BoundaryRecords()
    def original(self, checkpoint_name: str) -> mx.array:
        name = "raw/" + checkpoint_name; row = self.records[name]; started = time.perf_counter()
        with safe_open(str(self.root / row["path"]), framework="np") as handle: raw = handle.get_tensor("value")
        decoded = time.perf_counter(); value = mx.array(raw).view(mx.bfloat16) if row["metadata"].get("source_dtype") == "BF16" else mx.array(raw)
        self.loads.append(name); self._unique.add(name); self.profile_data["converted_load_requests"] += 1; self.profile_data["file_opens"] += 1
        self.profile_data["safetensors_seconds"] += decoded-started; self.profile_data["mlx_array_seconds"] += time.perf_counter()-decoded
        return value
    def profile(self) -> dict[str, Any]: return {**self.profile_data, "unique_records": len(self._unique)}
