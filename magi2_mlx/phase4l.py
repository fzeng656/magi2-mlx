"""Source-locked geometry for the first genuine Preview multi-frame gate.

The values here are deliberately small, but they are derived from the pinned
Preview inference engine rather than from the Phase 4K one-frame smoke.
"""
from __future__ import annotations

from dataclasses import dataclass


PREVIEW_FPS = 12.5
PREVIEW_AUDIO_LATENT_FPS = 25.0
PREVIEW_VAE_STRIDE = (8, 16, 16)
PREVIEW_SHIFT = 7.0
PREVIEW_VIDEO_GUIDANCE = 5.0
PREVIEW_AUDIO_GUIDANCE = 7.0


@dataclass(frozen=True)
class PreviewSampleGeometry:
    seconds: float
    video_frame_length: int
    video_latent_t: int
    video_latent_h: int
    video_latent_w: int
    audio_latent_length: int

    @property
    def video_tokens(self) -> int:
        return self.video_latent_t * self.video_latent_h * self.video_latent_w

    @property
    def decoded_frames_expected(self) -> int:
        # TurboVAE's first latent is image-like; a temporal latent sequence T
        # decodes to 1 + temporal_compression_ratio * (T - 1) frames.
        return 1 + 4 * (self.video_latent_t - 1)


def resolve_preview_geometry(seconds: float, *, height: int = 256, width: int = 448) -> PreviewSampleGeometry:
    """Match ``inference_engine._resolve_lengths`` for no-reference Preview."""
    if seconds <= 0 or height % PREVIEW_VAE_STRIDE[1] or width % PREVIEW_VAE_STRIDE[2]:
        raise ValueError("seconds must be positive and output dimensions must match Preview VAE stride")
    video_frame_length = round(seconds * PREVIEW_FPS * 2)
    video_latent_t = (video_frame_length - 1) // PREVIEW_VAE_STRIDE[0] + 1
    return PreviewSampleGeometry(seconds, video_frame_length, video_latent_t,
                                 height // PREVIEW_VAE_STRIDE[1], width // PREVIEW_VAE_STRIDE[2],
                                 round(seconds * PREVIEW_AUDIO_LATENT_FPS))
