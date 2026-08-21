"""Safetensors inspection plus minimal official MAGI-2 MoE weight loading."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import mmap
import time
from pathlib import Path
from collections import OrderedDict
from urllib.request import Request, urlopen
from urllib.parse import urljoin
from typing import Callable

import numpy as np
from safetensors import safe_open


@dataclass(frozen=True)
class TensorInfo:
    checkpoint_name: str
    module_name: str
    shape: tuple[int, ...]


_NAME_RULES = (
    ("transformer_blocks.", "blocks."),
    ("attn.qkv.", "attention.qkv."),
    ("attn.proj.", "attention.proj."),
    ("ffn.up_gate.", "mlp.up_gate."),
    ("ffn.down.", "mlp.down."),
)


def checkpoint_to_module_name(name: str) -> str:
    """Map the intentionally small Phase-2A checkpoint subset to module paths."""
    mapped = name
    for source, target in _NAME_RULES:
        mapped = mapped.replace(source, target)
    return mapped


def inspect_safetensors(path: str | Path) -> list[TensorInfo]:
    """Read tensor names/shapes only; no tensor payload is materialized."""
    with safe_open(str(path), framework="np") as handle:
        return [
            TensorInfo(name, checkpoint_to_module_name(name), tuple(handle.get_slice(name).get_shape()))
            for name in handle.keys()
        ]


@dataclass(frozen=True)
class Magi2ExpertNames:
    """The official flattened expert index is ``head * 256 + expert``."""
    layer: int
    flattened_expert: int
    gate: str
    up: str
    down: str


@dataclass
class Magi2Int4Expert:
    """One real MAGI-2 per-head expert, converted to native MLX INT4."""
    names: Magi2ExpertNames
    gate: "Int4Linear"
    up: "Int4Linear"
    down: "Int4Linear"
    bf16_gate: object | None = None
    bf16_up: object | None = None
    bf16_down: object | None = None
    _variants: dict[tuple[int, int], tuple["Int4Linear", "Int4Linear", "Int4Linear"]] = field(default_factory=dict, repr=False)

    def __call__(self, x):
        """Execute directly so a lazy cache can be passed to sparse dispatch."""
        from .model import Int4SwiGLUExpert
        return Int4SwiGLUExpert(self.gate, self.up, self.down)(x)

    def bf16_forward(self, x):
        """The exact same Range-loaded expert rows before Phase-2 INT4 conversion."""
        if self.bf16_gate is None or self.bf16_up is None or self.bf16_down is None:
            raise RuntimeError("BF16 reference rows were not retained by this expert loader")
        import mlx.core as mx
        from .model import swiglu7
        gate, up = x @ self.bf16_gate, x @ self.bf16_up
        paired = mx.stack((gate, up), axis=-1).reshape(*gate.shape[:-1], gate.shape[-1] * 2)
        return swiglu7(paired) @ self.bf16_down

    def int4_forward(self, x, *, group_size: int = 32, bits: int = 4):
        """Run a cached alternate groupwise quantization without a new Range read."""
        from .model import Int4SwiGLUExpert
        if (group_size, bits) == (self.gate.group_size, self.gate.bits):
            return self(x)
        # Persistent converted pilots intentionally retain only their selected
        # quantized representation.  A pre-populated variant is therefore a
        # valid source-free alternative to BF16-derived on-the-fly conversion.
        variant = self._variants.get((group_size, bits))
        if variant is not None:
            return Int4SwiGLUExpert(*variant)(x)
        if self.bf16_gate is None or self.bf16_up is None or self.bf16_down is None:
            raise RuntimeError("alternate INT4 precision needs retained BF16 rows")
        from .int4 import Int4Linear
        variant = tuple(Int4Linear.from_float(row.T, group_size=group_size, bits=bits)
                        for row in (self.bf16_gate, self.bf16_up, self.bf16_down))
        self._variants[(group_size, bits)] = variant
        return Int4SwiGLUExpert(*variant)(x)

    def variant_nbytes(self, *, group_size: int, bits: int) -> int:
        variant = self._variants.get((group_size, bits))
        if variant is None:
            return 0
        return sum(array.nbytes for linear in variant for array in (linear.weight, linear.scales, linear.biases))


@dataclass(frozen=True)
class Magi2ExpertLocation:
    """Remote shard URLs for one logical ``(layer, head, expert)`` key."""
    names: Magi2ExpertNames
    urls: dict[str, str]


@dataclass(frozen=True)
class ExpertCacheStats:
    hits: int
    misses: int
    loads: int
    evictions: int
    resident_experts: int
    resident_bytes: int
    max_experts: int
    max_bytes: int | None


_MOE_SUFFIXES = {"gate": "gate", "up": "W_up", "down": "W_down"}
_BF16_BYTES = 2


class SafetensorsHeader(dict):
    """Parsed safetensors metadata with its bounded-range header length."""
    def __init__(self, tensors: dict[str, dict[str, object]], header_len: int):
        super().__init__(tensors)
        self.header_len = header_len


@dataclass(frozen=True)
class RangeLoadStats:
    """Auditable payload accounting for bounded non-expert tensor loads."""
    requests: int
    payload_bytes: int
    header_bytes: int


class RemoteTensorRangeLoader:
    """Load named full tensors by HTTP Range, never a safetensors shard.

    Dense Layer-2 matrices are intentionally loaded whole because a forward
    needs every row; the enclosing shard is never downloaded. Headers are
    reused per URL and accounting separates headers from payload.
    """
    def __init__(self, index: "Magi2CheckpointIndex"):
        self.index = index
        self._headers: dict[str, SafetensorsHeader] = {}
        self._requests = self._payload_bytes = self._header_bytes = 0
        self.records: list[tuple[str, str, int]] = []

    def _header(self, url: str) -> SafetensorsHeader:
        header = self._headers.get(url)
        if header is None:
            header = remote_safetensors_header(url)
            self._headers[url] = header
            self._header_bytes += 8 + header.header_len
        return header

    def load(self, name: str):
        shard = self.index.weight_map.get(name)
        if not isinstance(shard, str):
            raise KeyError(f"checkpoint index has no entry for {name}")
        url = urljoin(self.index.index_url, shard)
        header = self._header(url)
        spec = header.get(name)
        if not isinstance(spec, dict):
            raise KeyError(f"safetensors header has no entry for {name}")
        dtype, shape = spec.get("dtype"), tuple(spec.get("shape", ()))
        if dtype not in {"F32", "BF16"}:
            raise ValueError(f"unsupported bounded tensor dtype for {name}: {dtype}")
        start_offset, end_offset = spec["data_offsets"]
        nbytes = int(end_offset) - int(start_offset)
        start = 8 + header.header_len + int(start_offset)
        raw = _range(url, start, start + nbytes - 1)
        self._requests += 1
        self._payload_bytes += nbytes
        self.records.append((name, shard, nbytes))
        import mlx.core as mx
        np_dtype = np.float32 if dtype == "F32" else np.uint16
        value = mx.array(np.frombuffer(raw, dtype=np_dtype).reshape(shape))
        return value if dtype == "F32" else value.view(mx.bfloat16)

    def stats(self) -> RangeLoadStats:
        return RangeLoadStats(self._requests, self._payload_bytes, self._header_bytes)


class LocalMagi2CheckpointIndex:
    """Index lookup for a complete, local Preview checkpoint.

    This deliberately mirrors the small ``Magi2CheckpointIndex`` surface used
    by the expert cache, but its locations are filesystem paths.  It never
    constructs an HTTP URL.
    """
    def __init__(self, index_path: str | Path, weight_map: dict[str, str]):
        self.index_path = Path(index_path).resolve()
        self.root = self.index_path.parent
        self.weight_map = weight_map

    @classmethod
    def from_path(cls, index_path: str | Path) -> "LocalMagi2CheckpointIndex":
        path = Path(index_path)
        with path.open("r", encoding="utf-8") as source:
            payload = json.load(source)
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("checkpoint index has no weight_map")
        return cls(path, weight_map)

    def shard_path(self, name: str) -> Path:
        shard = self.weight_map.get(name)
        if not isinstance(shard, str):
            raise KeyError(f"checkpoint index has no entry for {name}")
        path = (self.root / shard).resolve()
        if self.root not in path.parents and path != self.root:
            raise ValueError(f"checkpoint shard escapes index root: {shard}")
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint shard missing for {name}: {path}")
        return path

    def locate(self, *, layer: int, head: int, expert: int, num_experts: int = 256) -> Magi2ExpertLocation:
        names = magi2_expert_names(layer, head, expert, num_experts=num_experts)
        # ``urls`` is retained as an API compatibility field; values are paths.
        return Magi2ExpertLocation(names, {kind: str(self.shard_path(getattr(names, kind)))
                                           for kind in ("gate", "up", "down")})


@dataclass(frozen=True)
class LocalLoadStats:
    tensor_loads: int
    expert_row_loads: int
    payload_bytes: int
    opened_shards: int
    handle_hits: int
    evictions: int
    resident_handles: int


class LocalShardReader:
    """Small-LRU local safetensors reader using metadata and tensor slices.

    A shard is opened through ``safe_open`` and remains owned by at most
    ``max_open_shards`` entries.  Dense tensors are necessarily materialized
    for a block forward; packed experts materialize exactly one axis-0 row.
    """
    def __init__(self, index: LocalMagi2CheckpointIndex, *, max_open_shards: int = 3):
        if max_open_shards < 1:
            raise ValueError("max_open_shards must be positive")
        self.index, self.max_open_shards = index, max_open_shards
        self._handles: OrderedDict[Path, tuple[object, mmap.mmap, SafetensorsHeader]] = OrderedDict()
        self._tensor_loads = self._expert_row_loads = self._payload_bytes = 0
        self._opened_shards = self._handle_hits = self._evictions = 0

    def close(self) -> None:
        while self._handles:
            _, (source, mapped, _) = self._handles.popitem(last=False)
            mapped.close()
            source.close()

    def __enter__(self):
        return self

    def __exit__(self, *unused) -> None:
        self.close()

    def _handle(self, path: Path):
        handle = self._handles.get(path)
        if handle is not None:
            self._handle_hits += 1
            self._handles.move_to_end(path)
            return handle
        while len(self._handles) >= self.max_open_shards:
            _, (source, mapped, _) = self._handles.popitem(last=False)
            mapped.close()
            source.close()
            self._evictions += 1
        source = path.open("rb")
        header_len = int.from_bytes(source.read(8), "little")
        if not 2 <= header_len <= 16 * 1024 * 1024:
            source.close()
            raise ValueError(f"invalid local safetensors header length: {header_len}")
        header = SafetensorsHeader(json.loads(source.read(header_len)), header_len)
        mapped = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        handle = (source, mapped, header)
        self._handles[path] = handle
        self._opened_shards += 1
        return handle

    @staticmethod
    def _mlx_value(value: np.ndarray, dtype: str):
        import mlx.core as mx
        array = np.asarray(value)
        if dtype == "F32":
            return mx.array(array.astype(np.float32, copy=False))
        if dtype == "BF16":
            # safetensors' NumPy backend exposes BF16 storage as uint16.
            return mx.array(array.view(np.uint16)).view(mx.bfloat16)
        raise ValueError(f"unsupported local tensor dtype: {dtype}")

    def _spec(self, name: str):
        path = self.index.shard_path(name)
        _, _, header = self._handle(path)
        spec = header.get(name)
        if not isinstance(spec, dict):
            raise KeyError(f"local safetensors header has no entry for {name}")
        return path, spec

    def _slice(self, path: Path, spec: dict[str, object], start: int, count: int) -> np.ndarray:
        _, mapped, header = self._handle(path)
        data_start, data_end = spec["data_offsets"]
        if not 0 <= start <= start + count <= int(data_end) - int(data_start):
            raise ValueError("local safetensors slice exceeds tensor bounds")
        raw_start = 8 + header.header_len + int(data_start) + start
        # Copy exactly the requested bytes out of the mmap before a handle can
        # be evicted; no whole shard/tensor ndarray is materialized.
        return np.frombuffer(mapped, dtype=np.uint8, count=count, offset=raw_start).copy()

    def load(self, name: str):
        path, spec = self._spec(name)
        dtype, shape = spec.get("dtype"), tuple(spec.get("shape", ()))
        if dtype not in {"F32", "BF16"}:
            raise ValueError(f"unsupported local tensor dtype for {name}: {dtype}")
        nbytes = int(np.prod(shape)) * (4 if dtype == "F32" else 2)
        raw = self._slice(path, spec, 0, nbytes)
        value = raw.view(np.float32 if dtype == "F32" else np.uint16).reshape(shape)
        self._tensor_loads += 1
        self._payload_bytes += nbytes
        return self._mlx_value(value, dtype)

    def load_expert_row(self, name: str, flattened_expert: int):
        path, spec = self._spec(name)
        dtype, shape = spec.get("dtype"), tuple(spec.get("shape", ()))
        if dtype != "BF16" or len(shape) != 3 or not 0 <= flattened_expert < shape[0]:
            raise ValueError(f"{name} is not a BF16 rank-3 packed expert tensor")
        row_bytes = int(np.prod(shape[1:])) * _BF16_BYTES
        value = self._slice(path, spec, flattened_expert * row_bytes, row_bytes).view(np.uint16).reshape(shape[1:])
        self._expert_row_loads += 1
        self._payload_bytes += row_bytes
        return self._mlx_value(value, dtype)

    def stats(self) -> LocalLoadStats:
        return LocalLoadStats(self._tensor_loads, self._expert_row_loads, self._payload_bytes,
                              self._opened_shards, self._handle_hits, self._evictions, len(self._handles))


class LocalTensorLoader:
    """Dense-tensor adapter matching ``RemoteTensorRangeLoader``'s API."""
    def __init__(self, reader: LocalShardReader):
        self.reader = reader

    def load(self, name: str):
        return self.reader.load(name)

    def stats(self) -> LocalLoadStats:
        return self.reader.stats()


def magi2_expert_names(layer: int, head: int, expert: int, *, num_experts: int = 256) -> Magi2ExpertNames:
    """Return the three official checkpoint names for exactly one head/expert."""
    if layer < 0 or head < 0 or not 0 <= expert < num_experts:
        raise ValueError("invalid MAGI-2 layer/head/expert index")
    prefix = f"block.layers.{layer}.mlp.moe_mlp"
    flattened = head * num_experts + expert
    return Magi2ExpertNames(
        layer, flattened,
        gate=f"{prefix}.W_gate", up=f"{prefix}.W_up", down=f"{prefix}.W_down",
    )


def validate_magi2_moe_shapes(
    tensors: dict[str, tuple[int, ...]], *, num_heads: int = 12, num_experts: int = 256,
    head_dim: int = 256, expert_dim: int = 1280,
) -> None:
    """Reject a checkpoint whose MAGI-2 packed-MoE layout is not the official one."""
    packed = num_heads * num_experts
    expected = {
        "gate": (packed, head_dim, expert_dim),
        "up": (packed, head_dim, expert_dim),
        "down": (packed, expert_dim, head_dim),
    }
    if tensors != expected:
        raise ValueError(f"unexpected MAGI-2 MoE shapes: {tensors!r}; expected {expected!r}")


def _range(url: str, start: int, end: int, *, attempts: int = 3) -> bytes:
    """Strict bounded Range read with finite retry for transient Hub responses."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=30) as response:
                data = response.read(end - start + 1)
                if response.status == 206 and len(data) == end - start + 1:
                    return data
                last_error = RuntimeError(
                    f"server did not honor bounded Range {start}-{end}: "
                    f"status={response.status}, bytes={len(data)}"
                )
        except Exception as error:  # retry only a bounded read; never accept a full response
            last_error = error
        if attempt + 1 < attempts:
            time.sleep(0.25 * (attempt + 1))
    raise RuntimeError(f"bounded safetensors Range failed after {attempts} attempts") from last_error


class Magi2CheckpointIndex:
    """Official weight-map lookup without downloading any checkpoint shard."""
    def __init__(self, index_url: str, weight_map: dict[str, str]):
        self.index_url = index_url
        self.weight_map = weight_map

    @classmethod
    def from_url(cls, index_url: str) -> "Magi2CheckpointIndex":
        with urlopen(index_url, timeout=30) as response:
            payload = json.load(response)
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("checkpoint index has no weight_map")
        return cls(index_url, weight_map)

    def locate(self, *, layer: int, head: int, expert: int, num_experts: int = 256) -> Magi2ExpertLocation:
        names = magi2_expert_names(layer, head, expert, num_experts=num_experts)
        urls: dict[str, str] = {}
        for kind in ("gate", "up", "down"):
            name = getattr(names, kind)
            shard = self.weight_map.get(name)
            if not isinstance(shard, str):
                raise KeyError(f"checkpoint index has no entry for {name}")
            urls[kind] = urljoin(self.index_url, shard)
        return Magi2ExpertLocation(names, urls)


def remote_safetensors_header(url: str) -> SafetensorsHeader:
    """Read only a safetensors header through HTTP Range (never a full shard)."""
    header_len = int.from_bytes(_range(url, 0, 7), "little")
    if not 2 <= header_len <= 16 * 1024 * 1024:
        raise ValueError(f"invalid safetensors header length: {header_len}")
    return SafetensorsHeader(json.loads(_range(url, 8, 7 + header_len)), header_len)


def _remote_bf16_first_axis_slice(url: str, header: dict[str, dict[str, object]], name: str, index: int):
    spec = header[name]
    shape = tuple(spec["shape"])
    if spec["dtype"] != "BF16" or len(shape) != 3 or not 0 <= index < shape[0]:
        raise ValueError(f"{name} is not a BF16 rank-3 packed expert tensor")
    data_start, data_end = spec["data_offsets"]
    row_bytes = shape[1] * shape[2] * _BF16_BYTES
    # Safetensors offsets are relative to the data section, immediately after the JSON header.
    header_len = getattr(header, "header_len", None)
    if header_len is None:  # keeps this helper usable with an externally parsed plain dict
        header_len = int.from_bytes(_range(url, 0, 7), "little")
    start = 8 + header_len + data_start + index * row_bytes
    raw = _range(url, start, start + row_bytes - 1)
    import mlx.core as mx
    return mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape[1:])).view(mx.bfloat16)


def int4_expert_nbytes(expert: Magi2Int4Expert) -> int:
    """Approximate resident MLX allocation, excluding allocator/cached GPU pages."""
    return sum(
        array.nbytes
        for linear in (expert.gate, expert.up, expert.down)
        for array in (linear.weight, linear.scales, linear.biases)
    )


def bf16_reference_nbytes(expert: Magi2Int4Expert) -> int:
    """Resident exact-reference bytes retained for Phase-2E, if available."""
    return sum(
        getattr(array, "nbytes", 0)
        for array in (expert.bf16_gate, expert.bf16_up, expert.bf16_down)
        if array is not None
    )


class LazyMagi2ExpertCache:
    """Bounded LRU cache; entries are loaded only after routing selects them.

    Keys are ``(layer, head, expert)``.  The default of 12 entries is enough to
    keep one selected expert per MAGI-2 head, while remaining extensible to the
    256 experts per head without making all of them resident.
    """
    def __init__(
        self, index: Magi2CheckpointIndex, *, max_experts: int = 12,
        max_bytes: int | None = None,
        loader: Callable[..., Magi2Int4Expert] = None,
    ):
        if max_experts < 1 or max_bytes is not None and max_bytes < 1:
            raise ValueError("cache limits must be positive")
        self.index, self.max_experts, self.max_bytes = index, max_experts, max_bytes
        self.loader = loader or RemoteMagi2ExpertLoader()
        self._entries: OrderedDict[tuple[int, int, int], tuple[Magi2Int4Expert, int]] = OrderedDict()
        self._hits = self._misses = self._loads = self._evictions = 0

    def get(self, *, layer: int, head: int, expert: int) -> Magi2Int4Expert:
        key = (layer, head, expert)
        if key in self._entries:
            self._hits += 1
            self._entries.move_to_end(key)
            return self._entries[key][0]
        self._misses += 1
        location = self.index.locate(layer=layer, head=head, expert=expert)
        loaded = self.loader(location.urls, layer=layer, head=head, expert=expert)
        size = int4_expert_nbytes(loaded)
        self._loads += 1
        while self._entries and (
            len(self._entries) >= self.max_experts or
            self.max_bytes is not None and self.resident_bytes + size > self.max_bytes
        ):
            self._entries.popitem(last=False)
            self._evictions += 1
        # An entry larger than the byte budget is returned but deliberately not
        # retained; this preserves the memory ceiling instead of silently growing it.
        if self.max_bytes is None or size <= self.max_bytes:
            self._entries[key] = (loaded, size)
        return loaded

    @property
    def resident_bytes(self) -> int:
        """INT4 storage only, retained for Phase-2C compatibility/accounting."""
        return sum(size for _, size in self._entries.values())

    @property
    def resident_bf16_reference_bytes(self) -> int:
        return sum(bf16_reference_nbytes(expert) for expert, _ in self._entries.values())

    @property
    def resident_total_bytes(self) -> int:
        return self.resident_bytes + self.resident_bf16_reference_bytes

    def stats(self) -> ExpertCacheStats:
        return ExpertCacheStats(
            self._hits, self._misses, self._loads, self._evictions,
            len(self._entries), self.resident_bytes, self.max_experts, self.max_bytes,
        )


def load_remote_magi2_int4_expert(
    urls: dict[str, str], *, layer: int, head: int, expert: int,
    num_heads: int = 12, num_experts: int = 256, head_dim: int = 256, expert_dim: int = 1280,
    headers: dict[str, dict[str, dict[str, object]]] | None = None,
) -> Magi2Int4Expert:
    """Fetch only one packed expert's BF16 rows and immediately INT4-quantize them."""
    from .int4 import Int4Linear

    names = magi2_expert_names(layer, head, expert, num_experts=num_experts)
    headers = headers or {kind: remote_safetensors_header(url) for kind, url in urls.items()}
    tensor_names = {"gate": names.gate, "up": names.up, "down": names.down}
    validate_magi2_moe_shapes(
        {kind: tuple(headers[kind][tensor_names[kind]]["shape"]) for kind in tensor_names},
        num_heads=num_heads, num_experts=num_experts, head_dim=head_dim, expert_dim=expert_dim,
    )
    rows = {
        kind: _remote_bf16_first_axis_slice(urls[kind], headers[kind], tensor_names[kind], names.flattened_expert)
        for kind in tensor_names
    }
    # Official MAGI stores GEMM matrices as (input, output); MLX quantized_matmul
    # consumes the transposed (output, input) layout used by Int4Linear.
    # Keep exact BF16 rows alongside their INT4 storage for Phase-2E.  They are
    # loaded once, keyed by the same lazy `(layer, head, expert)` entry, so the
    # reference path neither fetches another shard range nor reselects routes.
    return Magi2Int4Expert(
        names,
        *(Int4Linear.from_float(rows[kind].T) for kind in ("gate", "up", "down")),
        rows["gate"], rows["up"], rows["down"],
    )


class RemoteMagi2ExpertLoader:
    """Reusable bounded-range loader that retains only safetensors JSON headers."""
    def __init__(self):
        self._headers_by_url: dict[str, dict[str, dict[str, object]]] = {}

    @property
    def cached_headers(self) -> int:
        return len(self._headers_by_url)

    def __call__(self, urls: dict[str, str], **kwargs) -> Magi2Int4Expert:
        headers = {}
        for kind, url in urls.items():
            if url not in self._headers_by_url:
                self._headers_by_url[url] = remote_safetensors_header(url)
            headers[kind] = self._headers_by_url[url]
        return load_remote_magi2_int4_expert(urls, headers=headers, **kwargs)


class LocalMagi2ExpertLoader:
    """Load one local packed expert row and retain its BF16 source once.

    The returned cache entry owns the BF16 rows plus any lazily derived INT4
    or INT6-g32 variant.  Therefore all precision paths for a streamed layer
    share one disk slice per ``(layer, head, expert)``.
    """
    def __init__(self, reader: LocalShardReader):
        self.reader = reader

    def __call__(self, paths: dict[str, str], *, layer: int, head: int, expert: int,
                 num_heads: int = 12, num_experts: int = 256,
                 head_dim: int = 256, expert_dim: int = 1280) -> Magi2Int4Expert:
        from .int4 import Int4Linear
        names = magi2_expert_names(layer, head, expert, num_experts=num_experts)
        tensor_names = {"gate": names.gate, "up": names.up, "down": names.down}
        # Verify all three index entries and packed dimensions before slicing.
        expected_paths = {kind: str(self.reader.index.shard_path(name)) for kind, name in tensor_names.items()}
        if paths != expected_paths:
            raise ValueError("local expert locations do not match local checkpoint index")
        expected_shapes = {
            "gate": (num_heads * num_experts, head_dim, expert_dim),
            "up": (num_heads * num_experts, head_dim, expert_dim),
            "down": (num_heads * num_experts, expert_dim, head_dim),
        }
        rows = {}
        for kind, name in tensor_names.items():
            _, spec = self.reader._spec(name)
            if spec.get("dtype") != "BF16" or tuple(spec.get("shape", ())) != expected_shapes[kind]:
                raise ValueError(f"unexpected local MAGI-2 packed expert layout for {name}: {spec}")
            rows[kind] = self.reader.load_expert_row(name, names.flattened_expert)
        return Magi2Int4Expert(
            names,
            *(Int4Linear.from_float(rows[kind].T) for kind in ("gate", "up", "down")),
            rows["gate"], rows["up"], rows["down"],
        )
