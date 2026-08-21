from magi2_mlx.phase4_contract import elementwise_fourier_rope, preview_t2v_coords
from magi2_mlx.phase4l import (PREVIEW_AUDIO_GUIDANCE, PREVIEW_SHIFT,
                               PREVIEW_VIDEO_GUIDANCE, resolve_preview_geometry)


def test_phase4l_shortest_clean_preview_geometry_is_genuine_multiframe():
    geometry = resolve_preview_geometry(0.4)
    assert geometry.video_frame_length == 10
    assert (geometry.video_latent_t, geometry.video_latent_h, geometry.video_latent_w) == (2, 16, 28)
    assert geometry.video_tokens == 896
    assert geometry.audio_latent_length == 10
    assert geometry.decoded_frames_expected == 5
    assert (PREVIEW_SHIFT, PREVIEW_VIDEO_GUIDANCE, PREVIEW_AUDIO_GUIDANCE) == (7.0, 5.0, 7.0)


def test_phase4m_one_second_geometry_is_t4_with_25_audio_tokens():
    geometry = resolve_preview_geometry(1.0)
    assert geometry.video_frame_length == 25
    assert (geometry.video_latent_t, geometry.video_latent_h, geometry.video_latent_w) == (4, 16, 28)
    assert geometry.video_tokens == 1792 and geometry.audio_latent_length == 25
    assert geometry.decoded_frames_expected == 13


def test_phase4l_t2_rope_has_two_distinct_temporal_video_coordinate_planes():
    geometry = resolve_preview_geometry(0.4)
    coords = preview_t2v_coords(video_shape=(geometry.video_latent_t, geometry.video_latent_h, geometry.video_latent_w),
                                 audio_tokens=geometry.audio_latent_length, text_tokens=3)
    assert coords.shape == (896 + 10 + 3, 9)
    assert coords[0, 0] == 0 and coords[895, 0] == 1
    assert (coords[:896, 3] == 2).all()  # video local temporal size, not T=1 duplication
    rope = elementwise_fourier_rope(coords, bands=[1.0] * 16)
    assert rope.shape == (909, 96)
    assert not (rope[0] == rope[448]).all()
