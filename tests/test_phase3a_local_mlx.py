"""Mac-local checkpoint coverage for Phase 3A-R (opt-in, bounded)."""
from __future__ import annotations

import os
import json
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from magi2_mlx.weights import LocalMagi2CheckpointIndex, LocalShardReader, magi2_expert_names


def _reference_bytes(path, name, row=None):
    with open(path, "rb") as source:
        header_len = int.from_bytes(source.read(8), "little")
        spec = json.loads(source.read(header_len))[name]
        shape, start = tuple(spec["shape"]), 8 + header_len + spec["data_offsets"][0]
        if row is not None:
            row_bytes = int(np.prod(shape[1:])) * 2
            start, size = start + row * row_bytes, row_bytes
        else:
            size = spec["data_offsets"][1] - spec["data_offsets"][0]
        source.seek(start)
        return source.read(size), shape[1:] if row is not None else shape, spec["dtype"]


def _reference_mx(payload, shape, dtype):
    if dtype == "BF16":
        return mx.array(np.frombuffer(payload, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    if dtype == "F32":
        return mx.array(np.frombuffer(payload, dtype=np.float32).reshape(shape))
    raise AssertionError(dtype)


@pytest.mark.integration
def test_local_reader_matches_safe_open_slice_for_layer2_expert_and_dense_tensor():
    path = os.environ.get("MAGI2_LOCAL_CHECKPOINT")
    if not path:
        pytest.skip("set MAGI2_LOCAL_CHECKPOINT on the Mac with the complete Preview checkpoint")
    index = LocalMagi2CheckpointIndex.from_path(path)
    names = magi2_expert_names(2, 0, 0)
    with LocalShardReader(index, max_open_shards=2) as reader:
        row = reader.load_expert_row(names.gate, names.flattened_expert)
        dense = reader.load("block.layers.2.attention.sinks")
    mx.eval(row, dense)
    expected_row = _reference_mx(*_reference_bytes(index.shard_path(names.gate), names.gate, 0))
    expected_dense = _reference_mx(*_reference_bytes(
        index.shard_path("block.layers.2.attention.sinks"), "block.layers.2.attention.sinks"))
    mx.eval(expected_row, expected_dense)
    assert float(mx.max(mx.abs(row.astype(mx.float32) - expected_row.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(dense.astype(mx.float32) - expected_dense.astype(mx.float32)))) == 0.0
