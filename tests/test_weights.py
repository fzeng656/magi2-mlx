from __future__ import annotations

import numpy as np
from safetensors.numpy import save_file

from magi2_mlx.weights import (
    LazyMagi2ExpertCache, LocalMagi2CheckpointIndex, Magi2CheckpointIndex, Magi2Int4Expert,
    inspect_safetensors, magi2_expert_names, validate_magi2_moe_shapes,
)


def test_safetensors_name_shape_mapping(tmp_path):
    path = tmp_path / "one-expert.safetensors"
    save_file({
        "transformer_blocks.2.attn.qkv.weight": np.zeros((64, 32), dtype=np.float16),
        "transformer_blocks.2.ffn.down.weight": np.zeros((32, 64), dtype=np.float16),
    }, str(path))
    mapped = inspect_safetensors(path)
    assert [(item.module_name, item.shape) for item in mapped] == [
        ("blocks.2.attention.qkv.weight", (64, 32)),
        ("blocks.2.mlp.down.weight", (32, 64)),
    ]


def test_official_magi2_packed_expert_names_and_shapes():
    names = magi2_expert_names(layer=2, head=3, expert=7)
    assert names.flattened_expert == 3 * 256 + 7
    assert names.gate == "block.layers.2.mlp.moe_mlp.W_gate"
    validate_magi2_moe_shapes({
        "gate": (3072, 256, 1280), "up": (3072, 256, 1280), "down": (3072, 1280, 256),
    })


def test_index_locator_and_lazy_lru_cache_do_not_preload_experts():
    names = [magi2_expert_names(2, 0, expert) for expert in range(3)]
    index = Magi2CheckpointIndex("https://example.test/preview/model.safetensors.index.json", {
        tensor: "model-packed.safetensors"
        for item in names
        for tensor in (item.gate, item.up, item.down)
    })

    class Array:
        nbytes = 100

    class Linear:
        weight = scales = biases = Array()

    calls = []
    def loader(urls, *, layer, head, expert):
        calls.append((layer, head, expert, urls))
        return Magi2Int4Expert(magi2_expert_names(layer, head, expert), Linear(), Linear(), Linear())

    cache = LazyMagi2ExpertCache(index, max_experts=2, max_bytes=2_000, loader=loader)
    assert cache.stats().resident_experts == 0
    assert cache.get(layer=2, head=0, expert=0).names.flattened_expert == 0
    cache.get(layer=2, head=0, expert=1)
    cache.get(layer=2, head=0, expert=0)  # hit makes expert 1 the LRU entry
    cache.get(layer=2, head=0, expert=2)  # evicts expert 1
    stats = cache.stats()
    assert len(calls) == 3 and stats.hits == 1 and stats.misses == 3
    assert stats.evictions == 1 and stats.resident_experts == 2 and stats.resident_bytes == 1_800
    assert calls[0][3]["gate"] == "https://example.test/preview/model-packed.safetensors"


def test_local_index_resolves_existing_shard_without_http(tmp_path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"small.dense": np.zeros((2, 3), dtype=np.float32)}, str(shard))
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text('{"weight_map":{"small.dense":"model-00001-of-00001.safetensors"}}')
    index = LocalMagi2CheckpointIndex.from_path(index_path)
    assert index.shard_path("small.dense") == shard.resolve()
