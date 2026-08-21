"""Verified, framework-neutral Preview input/output packing contract.

This module deliberately contains no model approximation.  It represents the
official ``PreviewDataProxy`` layout before the F32 PreAdapter and after the
F32 PostAdapter so the MLX forward can be wired without silently treating a
video-only calibration activation as a text-conditioned request.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


VIDEO, AUDIO, TEXT = 0, 1, 2
VIDEO_CHANNELS, AUDIO_CHANNELS, TEXT_CHANNELS = 48, 64, 5120
PACKED_CHANNELS, TIME_CHANNELS = 5120, 64


def sinusoidal_time_embedding(t: np.ndarray, dim: int = TIME_CHANNELS) -> np.ndarray:
    """Exact Preview 1-D time embedding (official source multiplies by 1000)."""
    if dim < 1:
        raise ValueError("time embedding dimension must be positive")
    position = np.asarray(t, dtype=np.float32).reshape(-1) * 1000.0
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    value = np.concatenate((np.cos(position[:, None] * freqs), np.sin(position[:, None] * freqs)), axis=-1)
    return np.pad(value, ((0, 0), (0, dim % 2))) if dim % 2 else value


@dataclass(frozen=True)
class PackedPreviewInput:
    """One unpadded Preview batch item in official video/audio/text order."""
    tokens: np.ndarray
    modality: np.ndarray
    time: np.ndarray
    video_tokens: int
    audio_tokens: int
    text_tokens: int


def preview_coords(*, video_shape: tuple[int, int, int], text_tokens: int) -> np.ndarray:
    """Official silent-T2V coordinate rows: video grid followed by text rows."""
    t, h, w = video_shape
    if min(t, h, w) < 1 or text_tokens < 0:
        raise ValueError("video grid dimensions must be positive and text length non-negative")
    video = np.stack(np.meshgrid(np.arange(t), np.arange(h), np.arange(w), indexing="ij"), axis=-1).reshape(-1, 3)
    video = np.concatenate((video, np.tile(np.array([t, h, w, t, h, w], np.float32), (len(video), 1))), axis=-1)
    text = np.zeros((text_tokens, 9), dtype=np.float32)
    if text_tokens:
        text[:, 0] = np.arange(-text_tokens, 0)
        text[:, 3:] = 1
    return np.concatenate((video.astype(np.float32), text))


def preview_t2v_coords(*, video_shape: tuple[int, int, int], audio_tokens: int,
                       text_tokens: int) -> np.ndarray:
    """Exact no-reference T2V coordinate concatenation from official ``SingleData``."""
    t, h, w = video_shape
    if min(t, h, w, audio_tokens) < 1 or text_tokens < 0:
        raise ValueError("T2V video/audio dimensions must be positive")

    def grid(shape: tuple[int, int, int], reference: tuple[int, int, int],
             offset: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        tt, hh, ww = shape
        values = np.stack(np.meshgrid(np.arange(tt) + offset[0], np.arange(hh) + offset[1],
                                      np.arange(ww) + offset[2], indexing="ij"), axis=-1).reshape(-1, 3)
        meta = np.tile(np.array([tt, hh, ww, *reference], np.float32), (len(values), 1))
        return np.concatenate((values.astype(np.float32), meta), axis=1)

    video = grid((t, h, w), (t, 32, 32))
    audio_reference_t = (audio_tokens - 1) // 8 + 1
    audio = grid((audio_tokens, 1, 1), (audio_reference_t, 1, 1))
    text = grid((text_tokens, 1, 1), (1, 1, 1), (-text_tokens, 0, 0))
    return np.concatenate((video, audio, text))


def elementwise_fourier_rope(coords: np.ndarray, bands: np.ndarray) -> np.ndarray:
    """Exact ``ElementWiseFourierEmbed`` output `(L,96)`; rotary leaves 32 dims."""
    coords, bands = np.asarray(coords, np.float32), np.asarray(bands, np.float32).reshape(-1)
    if coords.ndim != 2 or coords.shape[1] != 9 or bands.shape != (16,):
        raise ValueError("Preview RoPE requires coords=(L,9) and checkpoint bands=(16,)")
    xyz, sizes, refs = coords[:, :3].copy(), coords[:, 3:6], coords[:, 6:9]
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (refs - 1) / (sizes - 1)
    scale[(refs == 1) & (sizes == 1)] = 1
    if not np.isfinite(scale).all():
        raise ValueError("invalid official RoPE coordinate size/reference pair")
    center = (sizes - 1) / 2
    center[:, 0] = 0
    projected = (xyz - center)[:, :, None] * scale[:, :, None] * bands
    return np.concatenate((np.sin(projected), np.cos(projected)), axis=1).reshape(len(coords), -1).astype(np.float32)


def apply_time_conditioning(preadapter_output: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Official Transformer.forward overwrite of the first 64 PreAdapter channels."""
    output, time = np.asarray(preadapter_output).copy(), np.asarray(time, np.float32)
    if output.ndim != 2 or output.shape[1] != 12288 or time.shape != (output.shape[0], TIME_CHANNELS):
        raise ValueError("time conditioning needs PreAdapter=(T,12288), time=(T,64)")
    output[:, :TIME_CHANNELS] = time.astype(output.dtype)
    return output


def pack_preview_tokens(video: np.ndarray, audio: np.ndarray, text: np.ndarray,
                        video_t: np.ndarray, audio_t: np.ndarray) -> PackedPreviewInput:
    """Pack unbatched T2V tensors exactly as ``SingleData.token_sequence``.

    ``video`` is already the data-proxy's flattened ``(T*H*W,48)`` sequence;
    the caller retains the grid separately for final velocity unpacking.
    """
    video, audio, text = (np.asarray(value, dtype=np.float32) for value in (video, audio, text))
    if video.ndim != 2 or video.shape[1] != VIDEO_CHANNELS:
        raise ValueError("video tokens must be (N,48)")
    if audio.ndim != 2 or audio.shape[1] != AUDIO_CHANNELS:
        raise ValueError("audio tokens must be (N,64)")
    if text.ndim != 2 or text.shape[1] != TEXT_CHANNELS:
        raise ValueError("text tokens must be (N,5120)")
    if np.asarray(video_t).reshape(-1).size != len(video) or np.asarray(audio_t).reshape(-1).size != len(audio):
        raise ValueError("per-token video/audio timesteps must match their token counts")
    tokens = np.zeros((len(video) + len(audio) + len(text), PACKED_CHANNELS), dtype=np.float32)
    tokens[:len(video), :VIDEO_CHANNELS] = video
    tokens[len(video):len(video) + len(audio), :AUDIO_CHANNELS] = audio
    tokens[len(video) + len(audio):, :TEXT_CHANNELS] = text
    modality = np.concatenate((np.full(len(video), VIDEO), np.full(len(audio), AUDIO), np.full(len(text), TEXT))).astype(np.int32)
    raw_t = np.concatenate((np.asarray(video_t).reshape(-1), np.asarray(audio_t).reshape(-1), np.zeros(len(text), dtype=np.float32)))
    return PackedPreviewInput(tokens, modality, sinusoidal_time_embedding(raw_t), len(video), len(audio), len(text))


def unpack_video_velocity(projected: np.ndarray, *, latent_shape: tuple[int, int, int, int]) -> np.ndarray:
    """Return official patch-size-one video velocity ``(48,T,H,W)``."""
    c, t, h, w = latent_shape
    if c != VIDEO_CHANNELS:
        raise ValueError("Preview video latent channels must be 48")
    projected = np.asarray(projected)
    required = t * h * w
    if projected.ndim != 2 or projected.shape[0] < required or projected.shape[1] < c:
        raise ValueError("PostAdapter output cannot contain requested video velocity")
    return projected[:required, :c].reshape(t, h, w, c).transpose(3, 0, 1, 2).copy()
