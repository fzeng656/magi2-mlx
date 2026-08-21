from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx

from magi2_mlx.layer2 import _grouped_linear, _grouped_phi


def _eval(x):
    mx.eval(x)
    return np.asarray(x)


def test_grouped_linear_matches_per_token_reference_for_noncontiguous_modalities():
    rng = np.random.default_rng(41)
    tokens, in_features, out_features = 11, 5, 7
    modalities = np.array([2, 0, 1, 2, 1, 0, 2, 0, 1, 2, 0], dtype=np.int32)
    x = rng.normal(size=(tokens, in_features)).astype(np.float32)
    weight = rng.normal(size=(3 * out_features, in_features)).astype(np.float32)
    actual = _eval(_grouped_linear(mx.array(x), mx.array(weight), modalities, out_features=out_features))
    grouped = weight.reshape(3, out_features, in_features)
    expected = np.stack([x[t] @ grouped[m].T for t, m in enumerate(modalities)])
    assert actual.shape == (tokens, out_features)
    assert actual.dtype == np.float32
    # Metal reduction ordering differs between the former per-token einsum
    # and a batched per-modality matmul, but this is a tight bound for MLX.
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=6e-3)


def test_grouped_phi_matches_per_token_reference_for_noncontiguous_modalities():
    rng = np.random.default_rng(42)
    tokens, in_features, out_features = 10, 6, 9
    modalities = np.array([1, 2, 0, 2, 1, 0, 0, 2, 1, 2], dtype=np.int32)
    x = rng.normal(size=(tokens, in_features)).astype(np.float32)
    phi = rng.normal(size=(3 * in_features, out_features)).astype(np.float32)
    actual = _eval(_grouped_phi(mx.array(x), mx.array(phi), modalities))
    grouped = phi.reshape(3, in_features, out_features)
    expected = np.stack([x[t] @ grouped[m] for t, m in enumerate(modalities)])
    assert actual.shape == (tokens, out_features)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=6e-3)


def test_grouped_kernels_do_not_use_token_expanded_weight_gather():
    import inspect
    from magi2_mlx import layer2

    source = inspect.getsource(layer2._grouped_linear) + inspect.getsource(layer2._grouped_phi)
    assert "grouped[mx.array(modalities)]" not in source
    assert "for modality in range(3)" in source
