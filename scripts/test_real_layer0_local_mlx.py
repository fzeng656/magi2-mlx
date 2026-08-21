#!/usr/bin/env python3
"""Run the real local Preview Layer-0 dense boundary on a tiny silent-T2V sequence."""
from __future__ import annotations

import argparse
import os
import resource
import time
import numpy as np
import mlx.core as mx

from magi2_mlx.layer0 import DenseBoundaryLayer
from magi2_mlx.phase4_contract import elementwise_fourier_rope, preview_coords
from magi2_mlx.weights import LocalMagi2CheckpointIndex, LocalShardReader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=os.environ.get("MAGI2_PREVIEW_INDEX"),
                        help="local preview/model.safetensors.index.json (or MAGI2_PREVIEW_INDEX)")
    args = parser.parse_args()
    if not args.index:
        parser.error("pass --index /path/to/preview/model.safetensors.index.json")
    # Four video cells (1x2x2) plus two text rows; silent T2V intentionally has no audio rows.
    coords = preview_coords(video_shape=(1, 2, 2), text_tokens=2)
    modalities = np.array([0, 0, 0, 0, 2, 2], dtype=np.int32)
    rope = mx.array(elementwise_fourier_rope(coords, np.ones(16, dtype=np.float32)))
    mx.random.seed(20260811)
    x = mx.random.normal((len(modalities), 12288)).astype(mx.bfloat16)
    index = LocalMagi2CheckpointIndex.from_path(args.index)
    started = time.perf_counter()
    with LocalShardReader(index, max_open_shards=3) as reader:
        layer = DenseBoundaryLayer.from_local(index, reader, layer=0)
        y = layer(x, rope, modalities)
        y32 = y.astype(mx.float32)
        finite = mx.all(mx.isfinite(y32))
        mean, minimum, maximum = mx.mean(y32), mx.min(y32), mx.max(y32)
        mx.eval(y, finite, mean, minimum, maximum)
        elapsed_ms = (time.perf_counter() - started) * 1000
        try:
            peak_mlx = mx.get_peak_memory()
        except AttributeError:
            peak_mlx = None
        rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            f"real-layer0 shape={y.shape} dtype={y.dtype} finite={bool(finite)} "
            f"mean={float(mean):.7g} min={float(minimum):.7g} max={float(maximum):.7g} "
            f"elapsed_ms={elapsed_ms:.2f} peak_mlx={peak_mlx} rss_bytes={rss_bytes} "
            f"modalities={modalities.tolist()} telemetry={layer.telemetry} reader={reader.stats()}"
        )
    assert y.shape == (6, 12288)
    assert y.dtype == mx.bfloat16
    assert bool(finite)


if __name__ == "__main__":
    main()
