"""Bounded, explicitly-labelled MAGI-2 Preview calibration input proxies.

These helpers do *not* claim to reproduce VAE/text-encoder activations.  The
official input projectors and their upstream VAE, audio VAE and Qwen weights
are not present in this bounded checkout.  They preserve only the public
transformer-side contract: packed tokens, the four PreAdapter virtual streams,
and deterministic token/stream correlation for a useful sensitivity probe.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

HIDDEN = 3072
STREAMS = 4
PREADAPTER_WIDTH = HIDDEN * STREAMS


@dataclass(frozen=True)
class CalibrationCase:
    """One repeatable, non-real transformer-input calibration case."""
    name: str
    seed: int
    tokens: int
    input_class: str
    real_encoder_derived: bool
    description: str


def default_cases(tokens: int = 3) -> tuple[CalibrationCase, ...]:
    """Two seeds and two distributions; all are deliberately non-real."""
    if tokens < 1:
        raise ValueError("tokens must be positive")
    return (
        CalibrationCase("random-baseline-s20260812", 20260812, tokens,
                        "synthetic-random-baseline", False,
                        "IID normal proxy at the official PreAdapter output width."),
        CalibrationCase("structured-s20260813", 20260813, tokens,
                        "official-structure/latent-shaped-synthetic", False,
                        "Correlated packed-token/four-stream proxy; shape semantics follow Preview only."),
    )


def preadapter_proxy(case: CalibrationCase) -> np.ndarray:
    """Return a deterministic ``(T, 4*3072)`` float32 proxy.

    ``structured`` makes adjacent packed tokens and virtual streams correlated,
    which is closer to the *structure* of patch/audio/text token runs than IID
    noise.  It has not passed through official VAE/text input projectors and is
    therefore never labelled real latent calibration.
    """
    rng = np.random.default_rng(case.seed)
    if case.input_class == "synthetic-random-baseline":
        return rng.standard_normal((case.tokens, PREADAPTER_WIDTH), dtype=np.float32)
    if case.input_class != "official-structure/latent-shaped-synthetic":
        raise ValueError(f"unknown calibration input class: {case.input_class}")
    innovations = rng.standard_normal((case.tokens, STREAMS, HIDDEN), dtype=np.float32)
    shared = rng.standard_normal((case.tokens, 1, HIDDEN), dtype=np.float32)
    streams = 0.70 * innovations + 0.30 * shared
    for token in range(1, case.tokens):
        streams[token] = 0.65 * streams[token - 1] + 0.35 * streams[token]
    # Keep each token's RMS approximately one, as a bounded numerical probe.
    streams /= np.sqrt(np.mean(streams * streams, axis=(1, 2), keepdims=True) + 1e-6)
    return streams.reshape(case.tokens, PREADAPTER_WIDTH)
