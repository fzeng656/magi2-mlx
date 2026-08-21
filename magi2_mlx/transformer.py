"""Streaming MLX forward for the official MAGI-2 Preview transformer only."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import numpy as np

from .layer0 import DenseBoundaryLayer
from .layer2 import HIDDEN, PreviewLayer2, _rmsnorm
from .model import apply_rope
from .phase4_contract import (apply_time_conditioning, elementwise_fourier_rope,
                              pack_preview_tokens, preview_coords, preview_t2v_coords,
                              sinusoidal_time_embedding)
from .weights import (LazyMagi2ExpertCache, LocalMagi2CheckpointIndex,
                      LocalMagi2ExpertLoader, LocalShardReader, LocalTensorLoader)


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None = None) -> mx.array:
    output = x @ weight.T
    return output if bias is None else output + bias


@dataclass(frozen=True)
class StageTelemetry:
    name: str
    elapsed_ms: float
    payload_bytes: int
    expert_loads: int = 0
    expert_resident: int = 0


class PreviewAdapters:
    """Local-safetensors PreAdapter/PostAdapter for silent video-to-text input."""
    PRE = ("pre_adapter.video_embedder.weight", "pre_adapter.video_embedder.bias",
           "pre_adapter.audio_embedder.weight", "pre_adapter.audio_embedder.bias",
           "pre_adapter.text_embedder.weight", "pre_adapter.text_embedder.bias")
    POST = ("post_adapter.final_norm_video.weight", "post_adapter.final_linear_video.weight",
            "post_adapter.final_norm_audio.weight", "post_adapter.final_linear_audio.weight")

    def __init__(self, index: LocalMagi2CheckpointIndex, reader: LocalShardReader):
        loader = LocalTensorLoader(reader)
        self.w = {name: loader.load(name) for name in self.PRE + self.POST}
        self.payload_bytes = loader.stats().payload_bytes
        expected = {
            "pre_adapter.video_embedder.weight": (12288, 48), "pre_adapter.video_embedder.bias": (12288,),
            "pre_adapter.audio_embedder.weight": (12288, 64), "pre_adapter.audio_embedder.bias": (12288,),
            "pre_adapter.text_embedder.weight": (12288, 5120), "pre_adapter.text_embedder.bias": (12288,),
            "post_adapter.final_norm_video.weight": (12288,), "post_adapter.final_linear_video.weight": (48, 12288),
            "post_adapter.final_norm_audio.weight": (12288,), "post_adapter.final_linear_audio.weight": (64, 12288),
        }
        for name, shape in expected.items():
            if self.w[name].shape != shape:
                raise ValueError(f"unexpected Preview adapter tensor {name}: {self.w[name].shape}, expected {shape}")

    def pre(self, video: np.ndarray, text: np.ndarray, timestep: float, video_shape: tuple[int, int, int]) -> tuple[mx.array, mx.array, np.ndarray]:
        if video.ndim != 2 or video.shape[1] != 48 or text.ndim != 2 or text.shape[1] != 5120:
            raise ValueError("silent Preview input requires video=(N,48), Qwen text=(N,5120)")
        # Official token order: video -> (zero-length audio) -> text.
        modalities = np.concatenate((np.zeros(len(video), np.int32), np.full(len(text), 2, np.int32)))
        output = mx.zeros((len(modalities), 12288), dtype=mx.float32)
        video_embed = _linear(mx.array(video), self.w["pre_adapter.video_embedder.weight"], self.w["pre_adapter.video_embedder.bias"])
        text_embed = _linear(mx.array(text), self.w["pre_adapter.text_embedder.weight"], self.w["pre_adapter.text_embedder.bias"])
        output = mx.concatenate((video_embed, text_embed), axis=0)
        time = sinusoidal_time_embedding(np.concatenate((np.full(len(video), timestep, np.float32), np.zeros(len(text), np.float32))))
        conditioned = apply_time_conditioning(np.asarray(output), time)
        coords = preview_coords(video_shape=video_shape, text_tokens=len(text))
        rope = mx.array(elementwise_fourier_rope(coords, np.ones(16, dtype=np.float32)))
        return mx.array(conditioned).astype(mx.bfloat16), rope, modalities

    def post_video(self, hidden: mx.array, video_tokens: int) -> mx.array:
        video = hidden[:video_tokens].astype(mx.float32)
        norm = _rmsnorm(video, self.w["post_adapter.final_norm_video.weight"])
        return _linear(norm, self.w["post_adapter.final_linear_video.weight"])

    def post_audio(self, hidden: mx.array, *, video_tokens: int, audio_tokens: int) -> mx.array:
        audio = hidden[video_tokens:video_tokens + audio_tokens].astype(mx.float32)
        norm = _rmsnorm(audio, self.w["post_adapter.final_norm_audio.weight"])
        return _linear(norm, self.w["post_adapter.final_linear_audio.weight"])

    def pre_t2v(self, video: np.ndarray, audio: np.ndarray, text: np.ndarray, *,
                timestep_normalized: float, video_shape: tuple[int, int, int]) -> tuple[mx.array, mx.array, np.ndarray]:
        """Real no-reference Preview T2V input, retaining silent audio noise."""
        if video.shape != (int(np.prod(video_shape)), 48) or audio.ndim != 2 or audio.shape[1] != 64 or text.ndim != 2 or text.shape[1] != 5120:
            raise ValueError("Preview T2V requires video=(T*H*W,48), audio=(L,64), text=(N,5120)")
        video_embed = _linear(mx.array(video), self.w["pre_adapter.video_embedder.weight"], self.w["pre_adapter.video_embedder.bias"])
        audio_embed = _linear(mx.array(audio), self.w["pre_adapter.audio_embedder.weight"], self.w["pre_adapter.audio_embedder.bias"])
        text_embed = _linear(mx.array(text), self.w["pre_adapter.text_embedder.weight"], self.w["pre_adapter.text_embedder.bias"])
        output = mx.concatenate((video_embed, audio_embed, text_embed), axis=0)
        raw_time = np.concatenate((np.full(len(video), timestep_normalized, np.float32),
                                   np.full(len(audio), timestep_normalized, np.float32),
                                   np.zeros(len(text), np.float32)))
        conditioned = apply_time_conditioning(np.asarray(output), sinusoidal_time_embedding(raw_time))
        rope = mx.array(elementwise_fourier_rope(preview_t2v_coords(video_shape=video_shape,
                                                                       audio_tokens=len(audio), text_tokens=len(text)),
                                                  np.ones(16, dtype=np.float32)))
        modalities = np.concatenate((np.zeros(len(video), np.int32), np.ones(len(audio), np.int32),
                                     np.full(len(text), 2, np.int32)))
        return mx.array(conditioned).astype(mx.bfloat16), rope, modalities


def load_qwen_hidden_minus_3(bundle_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load the pre-captured official Qwen hidden_states[-3], never a mock activation."""
    archive, manifest_path = Path(bundle_path), Path(bundle_path).with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not (manifest.get("real_encoder_derived") and "hidden_states[-3]" in str(manifest.get("provenance", {}).get("official_path", ""))):
        raise ValueError("bundle is not an official Qwen hidden_states[-3] capture")
    with np.load(archive, allow_pickle=False) as values:
        hidden = np.asarray(values["qwen_hidden_states_minus_3"], dtype=np.float32)
    if hidden.ndim != 2 or hidden.shape[1] != 5120:
        raise ValueError(f"unexpected Qwen hidden_states[-3] shape: {hidden.shape}")
    return hidden, manifest


class PreviewTransformer:
    """Sequential local-shard execution of Preview Layers 0..39, no sampler/VAE."""
    def __init__(self, index: LocalMagi2CheckpointIndex, *, expert_modes: dict[int, dict[tuple[int, int], str]]):
        self.index, self.expert_modes = index, expert_modes

    @staticmethod
    def expert_plan(path: str | Path) -> dict[int, dict[tuple[int, int], str]]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        modes: dict[int, dict[tuple[int, int], str]] = {}
        for row in payload["experts"]:
            modes.setdefault(int(row["layer"]), {})[(int(row["head"]), int(row["expert"]))] = row["precision"]
        if set(modes) != set(range(2, 38)):
            raise ValueError("expert precision plan must cover Layers 2..37")
        return modes

    def forward(self, video_latent: np.ndarray, qwen_hidden: np.ndarray, *, timestep: float,
                video_shape: tuple[int, int, int]) -> tuple[mx.array, list[StageTelemetry]]:
        if video_latent.shape != (int(np.prod(video_shape)), 48):
            raise ValueError("video latent count must equal video_shape product")
        telemetry: list[StageTelemetry] = []
        with LocalShardReader(self.index, max_open_shards=3) as reader:
            started = time.perf_counter()
            adapters = PreviewAdapters(self.index, reader)
            state, rope, modalities = adapters.pre(video_latent, qwen_hidden, timestep, video_shape)
            mx.eval(state, rope)
            telemetry.append(StageTelemetry("pre_adapter", (time.perf_counter() - started) * 1000, adapters.payload_bytes))
            # Dense boundary layers share one exact implementation and are released immediately.
            for layer_no in (0, 1):
                started = time.perf_counter(); before_bytes = reader.stats().payload_bytes
                layer = DenseBoundaryLayer.from_local(self.index, reader, layer=layer_no)
                state = layer(state, rope, modalities); mx.eval(state)
                telemetry.append(StageTelemetry(f"layer_{layer_no}", (time.perf_counter() - started) * 1000,
                                                reader.stats().payload_bytes - before_bytes))
                del layer; gc.collect(); mx.clear_cache()
            sin, cos = mx.split(rope.astype(mx.float32), 2, axis=-1)
            for layer_no in range(2, 38):
                started = time.perf_counter(); before_bytes = reader.stats().payload_bytes
                cache = LazyMagi2ExpertCache(self.index, max_experts=512, loader=LocalMagi2ExpertLoader(reader))
                layer = PreviewLayer2.from_local(self.index, reader, cache, layer=layer_no)
                state = layer.forward_trace(state, cos, sin, modalities=modalities, expert_mode="int6_g32",
                                            expert_modes=self.expert_modes[layer_no]).output
                mx.eval(state)
                stats = cache.stats()
                telemetry.append(StageTelemetry(f"layer_{layer_no}", (time.perf_counter() - started) * 1000,
                                                reader.stats().payload_bytes - before_bytes, stats.loads, stats.resident_experts))
                del layer, cache; gc.collect(); mx.clear_cache()
            for layer_no in (38, 39):
                started = time.perf_counter(); before_bytes = reader.stats().payload_bytes
                layer = DenseBoundaryLayer.from_local(self.index, reader, layer=layer_no)
                state = layer(state, rope, modalities); mx.eval(state)
                telemetry.append(StageTelemetry(f"layer_{layer_no}", (time.perf_counter() - started) * 1000,
                                                reader.stats().payload_bytes - before_bytes))
                del layer; gc.collect(); mx.clear_cache()
            started = time.perf_counter()
            velocity = adapters.post_video(state, len(video_latent)); mx.eval(velocity)
            telemetry.append(StageTelemetry("post_adapter", (time.perf_counter() - started) * 1000, 0))
        return velocity, telemetry


def telemetry_json(items: list[StageTelemetry]) -> list[dict[str, Any]]:
    return [asdict(item) for item in items]
