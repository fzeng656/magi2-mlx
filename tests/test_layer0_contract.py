from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from magi2_mlx.layer0 import (INTERMEDIATE, ROTARY_DIM, SUPPORTED_BOUNDARY_LAYERS,
                              DenseBoundaryLayer, LAYER0_TENSOR_SHAPES)


def test_layer0_dense_suffixes_are_exact_multimodal_dense_contract():
    suffixes = set(DenseBoundaryLayer.DENSE_SUFFIXES)
    assert {"mlp.up_gate_proj.weight", "mlp.down_proj.weight"} <= suffixes
    assert "mlp.moe_mlp.gate" not in suffixes
    assert INTERMEDIATE == 8192 and ROTARY_DIM == 96
    assert SUPPORTED_BOUNDARY_LAYERS == (0, 1, 38, 39)
    assert LAYER0_TENSOR_SHAPES["attention.linear_qkv.weight"] == ("BF16", (27648, 3072))
    assert LAYER0_TENSOR_SHAPES["mlp.up_gate_proj.weight"] == ("BF16", (49152, 3072))


def test_layer0_requires_video_audio_text_ids_per_token():
    with pytest.raises(ValueError, match="modality"):
        DenseBoundaryLayer._modalities(np.array([0, 3]), 2)
    with pytest.raises(ValueError, match="modality"):
        DenseBoundaryLayer._modalities(np.array([0]), 2)
