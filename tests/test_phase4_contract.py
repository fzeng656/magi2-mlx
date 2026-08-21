from __future__ import annotations

import numpy as np
import pytest

from magi2_mlx.phase4_contract import (apply_time_conditioning, elementwise_fourier_rope,
                                       pack_preview_tokens, preview_coords, preview_t2v_coords,
                                       unpack_video_velocity)


def test_official_preview_packing_is_video_audio_text_and_time_is_per_token():
    packed = pack_preview_tokens(np.ones((2, 48)), np.full((1, 64), 2), np.full((3, 5120), 3), [0.25, 0.5], [0.75])
    assert packed.tokens.shape == (6, 5120)
    assert packed.modality.tolist() == [0, 0, 1, 2, 2, 2]
    assert packed.time.shape == (6, 64)
    np.testing.assert_array_equal(packed.tokens[0, :48], 1)
    np.testing.assert_array_equal(packed.tokens[2, :64], 2)
    np.testing.assert_array_equal(packed.tokens[3], 3)
    assert not np.allclose(packed.time[0], packed.time[1])
    np.testing.assert_allclose(packed.time[3], packed.time[4])


def test_video_velocity_unpacks_t_h_w_order():
    projected = np.arange(48 * 2, dtype=np.float32).reshape(2, 48)
    velocity = unpack_video_velocity(projected, latent_shape=(48, 1, 1, 2))
    assert velocity.shape == (48, 1, 1, 2)
    np.testing.assert_array_equal(velocity[:, 0, 0, 0], projected[0])
    np.testing.assert_array_equal(velocity[:, 0, 0, 1], projected[1])


def test_packing_rejects_non_official_widths():
    with pytest.raises(ValueError, match="video"):
        pack_preview_tokens(np.zeros((1, 47)), np.zeros((0, 64)), np.zeros((1, 5120)), [0], [])


def test_official_video_text_coords_rope_and_time_overwrite_contract():
    coords = preview_coords(video_shape=(1, 1, 2), text_tokens=2)
    assert coords.shape == (4, 9)
    assert coords[:, 0].tolist() == [0, 0, -2, -1]
    rope = elementwise_fourier_rope(coords, np.ones(16, dtype=np.float32))
    # `apply_rotary_emb_torch` rotates this 96-wide prefix and carries the
    # remaining 32 dimensions of every 128-wide head through unchanged.
    assert rope.shape == (4, 96) and np.isfinite(rope).all()
    output = apply_time_conditioning(np.zeros((4, 12288), np.float32), np.ones((4, 64), np.float32))
    assert np.all(output[:, :64] == 1) and np.all(output[:, 64:] == 0)


def test_t2v_coords_retain_audio_and_official_reference_grid():
    coords = preview_t2v_coords(video_shape=(2, 2, 3), audio_tokens=9, text_tokens=2)
    assert coords.shape == (23, 9)
    assert coords[0].tolist() == [0, 0, 0, 2, 2, 3, 2, 32, 32]
    assert coords[12].tolist() == [0, 0, 0, 9, 1, 1, 2, 1, 1]
    assert coords[-2].tolist() == [-2, 0, 0, 2, 1, 1, 1, 1, 1]
