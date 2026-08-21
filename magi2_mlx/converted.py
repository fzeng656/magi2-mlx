"""Durable, resumable converted-weight storage for the bounded Phase 4G pilot.

The format deliberately stores one tensor per safetensors file.  This avoids a
whole-shard RAM buffer while keeping every output independently hashable and
atomic; the deterministic JSON index groups the files into logical <=5 GiB
shards for the eventual streaming converter.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .int4 import Int4Linear
from .weights import Magi2Int4Expert, Magi2ExpertNames, magi2_expert_names


FORMAT = "magi2-mlx-converted-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def _numpy(value: mx.array) -> np.ndarray:
    """Evaluate an MLX value before safetensors writes it."""
    mx.eval(value)
    # MLX's BF16 PEP-3118 exporter is intentionally not a NumPy dtype.  Its
    # explicit uint16 view preserves the exact on-disk BF16 bit pattern.
    if value.dtype == mx.bfloat16:
        return np.array(value.view(mx.uint16), copy=True)
    return np.array(value, copy=True)


class ConvertedPilotWriter:
    """Atomic per-tensor writer with hash-checked resume semantics."""
    def __init__(self, root: str | Path, *, source: dict[str, Any], precision_plan: dict[str, Any],
                 target_shard_bytes: int = 5 * 2**30, checkpoint_every: int = 1):
        self.root = Path(root)
        self.tensor_root = self.root / "tensors"
        self.index_path = self.root / "index.json"
        self.progress_path = self.root / "progress.json"
        if checkpoint_every < 1:
            raise ValueError("checkpoint_every must be positive")
        self.target_shard_bytes, self.checkpoint_every = target_shard_bytes, checkpoint_every
        self._unflushed = 0
        self.source, self.precision_plan = source, precision_plan
        self.root.mkdir(parents=True, exist_ok=True); self.tensor_root.mkdir(exist_ok=True)
        self.records: dict[str, dict[str, Any]] = {}
        if self.index_path.exists():
            payload = json.loads(self.index_path.read_text())
            if payload.get("format") != FORMAT:
                raise ValueError("converted output has incompatible format")
            if payload.get("source") != source or payload.get("precision_plan") != precision_plan:
                raise ValueError("converted output provenance differs; refuse unsafe resume")
            self.records = dict(payload.get("tensors", {}))

    def _path(self, logical_name: str) -> Path:
        safe = hashlib.sha256(logical_name.encode()).hexdigest()
        return self.tensor_root / f"{safe}.safetensors"

    def _valid(self, name: str) -> bool:
        row = self.records.get(name)
        if not row:
            return False
        path = self.root / row["path"]
        return path.is_file() and path.stat().st_size == row["bytes"] and sha256_file(path) == row["sha256"]

    def write(self, name: str, values: dict[str, mx.array], *, metadata: dict[str, Any]) -> bool:
        """Return True when a verified previous file was retained."""
        if self._valid(name):
            return True
        path = self._path(name); temporary = path.with_suffix(".partial")
        arrays = {key: _numpy(value) for key, value in values.items()}
        save_file(arrays, str(temporary), metadata={"logical_name": name, "metadata": json.dumps(metadata, sort_keys=True)})
        with temporary.open("rb") as completed:
            os.fsync(completed.fileno())
        os.replace(temporary, path)
        self.records[name] = {"path": str(path.relative_to(self.root)), "bytes": path.stat().st_size,
                              "sha256": sha256_file(path), "arrays": {key: {"shape": list(value.shape), "dtype": "BF16" if values[key].dtype == mx.bfloat16 else str(value.dtype)} for key, value in arrays.items()},
                              "metadata": metadata}
        self._unflushed += 1
        if self._unflushed >= self.checkpoint_every:
            self.checkpoint()
        return False

    def checkpoint(self) -> None:
        """Persist a bounded batch of verified records for interruption-safe resume."""
        self._flush(progress=True)
        self._unflushed = 0

    def _flush(self, *, progress: bool) -> None:
        payload = {"format": FORMAT, "source": self.source, "precision_plan": self.precision_plan,
                   "target_shard_bytes": self.target_shard_bytes, "tensors": self.records}
        temporary = self.index_path.with_suffix(".partial")
        temporary.write_text(canonical_json(payload)); os.replace(temporary, self.index_path)
        if progress:
            self.progress_path.write_text(canonical_json({"format": FORMAT, "complete_tensors": sorted(self.records), "count": len(self.records)}))

    def finalize(self) -> dict[str, Any]:
        self.checkpoint()
        verified = verify_converted_pilot(self.root)
        if not verified["ok"]:
            raise RuntimeError(f"converted verifier failed: {verified}")
        return verified


def verify_converted_pilot(root: str | Path) -> dict[str, Any]:
    root = Path(root); index = json.loads((root / "index.json").read_text())
    errors: list[str] = []; total = 0
    for name, row in index.get("tensors", {}).items():
        path = root / row["path"]
        if not path.is_file(): errors.append(f"missing:{name}"); continue
        total += path.stat().st_size
        if path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]:
            errors.append(f"hash:{name}"); continue
        try:
            with safe_open(str(path), framework="np") as handle:
                if set(handle.keys()) != set(row["arrays"]): errors.append(f"arrays:{name}")
        except Exception as error:
            errors.append(f"read:{name}:{error}")
    return {"ok": not errors, "format": index.get("format"), "tensor_count": len(index.get("tensors", {})),
            "bytes": total, "errors": errors}


class ConvertedPilotLoader:
    """Strict loader: it has no source checkpoint argument and cannot fall back."""
    def __init__(self, root: str | Path, *, cache_bytes: int = 0):
        self.root = Path(root); self.index = json.loads((self.root / "index.json").read_text())
        verdict = verify_converted_pilot(self.root)
        if self.index.get("format") != FORMAT or not verdict["ok"]:
            raise ValueError(f"invalid/incomplete converted pilot: {verdict}")
        self.records = self.index["tensors"]
        if cache_bytes < 0:
            raise ValueError("cache_bytes must be non-negative")
        self.cache_bytes = cache_bytes
        # Cache host NumPy payloads, not MLX arrays.  Retaining one MLX array
        # per converted record exhausts Metal's buffer-object limit long before
        # unified memory is full.  A hit therefore skips safetensors I/O while
        # materialising short-lived MLX arrays for the current component.
        self._cache: OrderedDict[str, tuple[dict[str, np.ndarray], int]] = OrderedDict()
        self._cache_size = 0
        self.loads: list[str] = []
        # Keep this accounting independent of MLX's allocator counters.  It
        # distinguishes safetensors/mmap work from array materialisation and
        # makes production sampler profiles comparable between runs.
        self.load_profile = {"requests": 0, "cache_hits": 0, "file_opens": 0, "bytes": 0,
                             "safetensors_seconds": 0.0,
                             "mlx_array_seconds": 0.0}

    def load(self, name: str) -> dict[str, mx.array]:
        row = self.records.get(name)
        if row is None: raise KeyError(f"converted pilot lacks tensor {name}")
        self.load_profile["requests"] += 1
        cached = self._cache.get(name)
        if cached is not None:
            self._cache.move_to_end(name)
            self.loads.append(name)
            self.load_profile["cache_hits"] += 1
            started = time.perf_counter()
            result = {key: (mx.array(value).view(mx.bfloat16) if row["arrays"][key]["dtype"] == "BF16" else mx.array(value))
                      for key, value in cached[0].items()}
            self.load_profile["mlx_array_seconds"] += time.perf_counter() - started
            return result
        opened = time.perf_counter()
        with safe_open(str(self.root / row["path"]), framework="np") as handle:
            arrays = {key: handle.get_tensor(key) for key in handle.keys()}
            decoded = time.perf_counter()
            # Materialise before the mmap handle closes; this is required by
            # safetensors backends that return a view into that mapping.
            result = {key: (mx.array(value).view(mx.bfloat16) if row["arrays"][key]["dtype"] == "BF16" else mx.array(value))
                      for key, value in arrays.items()}
        finished = time.perf_counter()
        self.loads.append(name)
        self.load_profile["file_opens"] += 1
        self.load_profile["bytes"] += int(row["bytes"])
        self.load_profile["safetensors_seconds"] += decoded - opened
        self.load_profile["mlx_array_seconds"] += finished - decoded
        if self.cache_bytes:
            size = int(row["bytes"])
            # Do not evict a useful resident component merely to admit an item
            # that can never fit under the configured production budget.
            if size <= self.cache_bytes:
                while self._cache and self._cache_size + size > self.cache_bytes:
                    _, (_, retired) = self._cache.popitem(last=False)
                    self._cache_size -= retired
                # safetensors' NumPy binding returns an owned ndarray.  Keep
                # that payload directly: copying it here doubled the first
                # pass's 100 GiB traffic without improving cache safety.
                self._cache[name] = (arrays, size)
                self._cache_size += size
        return result

    def profile(self) -> dict[str, Any]:
        """A JSON-safe loader hot-path snapshot for sampler status artifacts."""
        unique = set(self.loads)
        return {**self.load_profile, "unique_records": len(unique),
                "unique_record_bytes": sum(int(self.records[name]["bytes"]) for name in unique),
                "cache_budget_bytes": self.cache_bytes, "cache_resident_bytes": self._cache_size,
                "cache_resident_records": len(self._cache)}

    def open_layer(self, layer: int):
        """Compatibility residency scope; Phase4O overrides this with a bank."""
        loader = self
        class _Records:
            def __enter__(self): return self
            def __exit__(self, *unused): return None
            def dense(self, suffixes): return {suffix: loader.original(f"block.layers.{layer}.{suffix}") for suffix in suffixes}
            def expert(self, **kwargs): return loader.expert(**kwargs)
        return _Records()

    def original(self, checkpoint_name: str) -> mx.array:
        name = "raw/" + checkpoint_name
        value = self.load(name)["value"]
        return value.view(mx.bfloat16) if self.records[name]["metadata"].get("source_dtype") == "BF16" else value

    def expert(self, *, layer: int, head: int, expert: int) -> Magi2Int4Expert:
        name = f"expert/l{layer}/h{head}/e{expert}"
        arrays = self.load(name); meta = self.records[name]["metadata"]
        bits, group_size = int(meta["bits"]), int(meta["group_size"])
        linears = []
        for kind in ("gate", "up", "down"):
            linears.append(Int4Linear(arrays[f"{kind}.weight"], arrays[f"{kind}.scales"], arrays[f"{kind}.biases"], group_size, bits))
        loaded = Magi2Int4Expert(magi2_expert_names(layer, head, expert), *linears)
        loaded._variants[(group_size, bits)] = tuple(linears)
        return loaded
