# MAGI-2 MLX

Experimental native MLX / Apple Silicon implementation and weight-conversion tooling for **SandAI MAGI-2 Preview**.

This repository contains **code only**. Original checkpoints, converted weights, activation captures, layer banks, generated videos, and other large artifacts are intentionally not distributed.

## Status

The current implementation covers the MAGI-2 Preview transformer path on MLX, including:

- 40-layer Preview transformer execution
- MAGI-2 multi-head MoE weight inspection and conversion
- mixed low-bit expert precision experiments
- converted-only loading without reopening the original Preview checkpoint
- FlowUniPC sampling
- optional TurboVAE video decode through the pinned upstream MAGI-2 source tree
- bounded tests and profiling utilities for Apple Silicon

The project is experimental research code, not an official SandAI release.

### Reference result

On an Apple M5 Max with 128 GB unified memory, the best retained 8-step experimental run produced:

- 448×256 video
- 13 frames / 1.04 s
- 8 sampling steps
- sampling wall time: ~484.7 s
- TurboVAE decode: ~15.2 s
- converted-loader materialization: ~1.22 s

These numbers use an intentionally reduced-step research configuration and are **not** directly comparable to the official MAGI-2 Preview 100-step quality configuration.

## Repository layout

```text
magi2_mlx/   MLX model, loading, conversion, calibration and scheduler code
scripts/     conversion, calibration, smoke-test and sampling entry points
tests/       unit and bounded integration tests
benchmarks/  sanitized benchmark notes (no model artifacts)
```

Historical research notes in the repository document intermediate phases and may refer to local experiment names.

## Installation

Core MLX tooling:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Video decode paths additionally require the upstream MAGI-2 Preview runtime dependencies, PyTorch, and `ffmpeg`.

## Upstream model

Obtain MAGI-2 Preview separately from SandAI. This project does not redistribute model checkpoints.

The experimental pipeline was developed against:

- Upstream repository: `SandAI-org/MAGI-2-preview`
- Pinned development commit: `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`

Some scripts expect a local upstream checkout at:

```text
.reference/MAGI-2-preview-src
```

That directory is ignored by Git.

## Weight conversion

The full conversion entry point is:

```bash
python scripts/phase4h_full_convert.py \
  --index /path/to/MAGI-2-preview/preview/model.safetensors.index.json \
  --expert-plan /path/to/expert_precision_plan.json \
  --output-dir results/phase4h
```

The precision plan can be regenerated with the calibration / sensitivity tooling in `scripts/`.

Converted tensors can be very large (roughly 100 GB in the development configuration) and are intentionally ignored by Git.

## Sampling

The current experimental sampler is `scripts/phase4l_sample.py`. It expects converted tensors and the required captured text-conditioning bundles produced by the earlier pipeline stages.

Example forward-only validation:

```bash
PYTHONPATH=. python scripts/phase4l_sample.py \
  --steps 2 \
  --forward-only \
  --seconds .4
```

The source is intentionally kept explicit rather than hiding the research pipeline behind a polished high-level API.

## Limitations

- Experimental and not API-stable.
- Current checked-in code is a research pipeline rather than a one-command end-user application.
- Model weights are not included.
- The retained video path uses TurboVAE; synchronized audio output is not packaged as a finished public pipeline.
- Low-step experiments prioritize feasibility and performance investigation, not parity with SandAI's official quality settings.

## License and attribution

Licensed under the Apache License 2.0. See `LICENSE` and `NOTICE`.

MAGI-2 Preview is developed by SandAI. This is an independent MLX / Apple Silicon port and research project and is not affiliated with or endorsed by SandAI.
