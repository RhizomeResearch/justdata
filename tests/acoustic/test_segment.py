import numpy as np
import pytest

from justdata.acoustic.configs import SegmentStrategyConfig
from justdata.acoustic.host.segment import (
    SegmentWaveformTransform,
    ast_waveform_buffer_length,
    ensure_min_reflect_length,
    pad_waveform,
    segment_waveform,
)


def _config(**overrides):
    data = {
        "clip_duration": 1.0,
        "train_mode": "random_crop",
        "eval_mode": "center_crop",
        "pad_mode": "zero",
        "pad_position": "right",
    }
    data.update(overrides)
    return SegmentStrategyConfig(**data)


def test_segment_random_crop_same_seed_same_crop():
    audio = np.arange(20, dtype=np.float32).reshape(20, 1)
    config = _config(clip_duration=0.5)

    first = segment_waveform(audio, 10, config, is_training=True, seed=[123, 0])
    second = segment_waveform(audio, 10, config, is_training=True, seed=[123, 0])

    np.testing.assert_allclose(first["audio"], second["audio"])
    assert int(first["waveform_length"]) == 5


def test_segment_random_crop_different_seed_different_crop():
    audio = np.arange(100, dtype=np.float32).reshape(100, 1)
    config = _config(clip_duration=1.0)

    first = segment_waveform(audio, 10, config, is_training=True, seed=[1, 0])
    second = segment_waveform(audio, 10, config, is_training=True, seed=[999, 0])

    assert not np.array_equal(first["audio"], second["audio"])


def test_segment_eval_center_crop_deterministic():
    audio = np.arange(10, dtype=np.float32).reshape(10, 1)
    config = _config(clip_duration=0.4, eval_mode="center_crop")

    first = segment_waveform(audio, 10, config, is_training=False, seed=None)
    second = segment_waveform(audio, 10, config, is_training=False, seed=[99, 1])

    np.testing.assert_allclose(first["audio"], second["audio"])
    np.testing.assert_allclose(first["audio"][:, 0], [3.0, 4.0, 5.0, 6.0])


def test_segment_eval_multi_crop_start_times_evenly_spaced():
    audio = np.zeros((100, 1), dtype=np.float32)
    config = _config(clip_duration=2.0, eval_mode="multi_crop", num_views=5)

    result = segment_waveform(audio, 10, config, is_training=False, seed=None)

    np.testing.assert_allclose(
        result["metadata"]["view_start_time"],
        [0.0, 2.0, 4.0, 6.0, 8.0],
    )
    assert result["audio"].shape == (5, 20, 1)


def test_pad_zero():
    audio = np.array([[1.0], [2.0]], dtype=np.float32)

    result = pad_waveform(audio, 5, "zero")

    np.testing.assert_allclose(result[:, 0], [1.0, 2.0, 0.0, 0.0, 0.0])


def test_pad_repeat():
    audio = np.array([[1.0], [2.0]], dtype=np.float32)

    result = pad_waveform(audio, 5, "repeat")

    np.testing.assert_allclose(result[:, 0], [1.0, 2.0, 1.0, 2.0, 1.0])


def test_pad_reflect():
    audio = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)

    result = pad_waveform(audio, 6, "reflect")

    np.testing.assert_allclose(result[:, 0], [1.0, 2.0, 3.0, 2.0, 1.0, 2.0])


def test_pad_reflect_single_sample_zero_pads():
    audio = np.array([[1.0]], dtype=np.float32)

    result = pad_waveform(audio, 4, "reflect")

    np.testing.assert_allclose(result[:, 0], [1.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ("pad_mode", "pad_position", "expected"),
    [
        ("zero", "right", [1, 2, 0, 0, 0]),
        ("zero", "center", [0, 1, 2, 0, 0]),
        ("repeat", "right", [1, 2, 1, 2, 1]),
        ("repeat", "center", [2, 1, 2, 1, 2]),
        ("reflect", "right", [1, 2, 1, 2, 1]),
        ("reflect", "center", [2, 1, 2, 1, 2]),
    ],
)
def test_pad_position_exact_samples(pad_mode, pad_position, expected):
    audio = np.array([[1.0], [2.0]], dtype=np.float32)

    result = pad_waveform(
        audio,
        5,
        pad_mode,
        pad_position=pad_position,
        seed=[7, 0],
    )

    np.testing.assert_allclose(result[:, 0], expected)


@pytest.mark.parametrize("pad_mode", ["zero", "repeat", "reflect"])
@pytest.mark.parametrize("pad_position", ["right", "center", "random"])
def test_pad_empty_waveform_has_target_shape(pad_mode, pad_position):
    result = pad_waveform(
        np.zeros((0, 1), dtype=np.float32),
        4,
        pad_mode,
        pad_position=pad_position,
        seed=[7, 0],
    )

    assert result.shape == (4, 1)
    np.testing.assert_allclose(result, 0.0)


def test_random_pad_position_is_stateless_and_seeded():
    audio = np.array([[1.0], [2.0]], dtype=np.float32)

    first = pad_waveform(audio, 20, "zero", pad_position="random", seed=[3, 0])
    second = pad_waveform(audio, 20, "zero", pad_position="random", seed=[3, 0])
    different = pad_waveform(audio, 20, "zero", pad_position="random", seed=[4, 0])

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, different)


def test_random_draws_require_rng_or_seed():
    with pytest.raises(ValueError, match="pad_waveform is stochastic"):
        pad_waveform(np.ones((2, 1)), 8, "zero", pad_position="random")
    with pytest.raises(ValueError, match="segment_waveform is stochastic"):
        segment_waveform(
            np.ones((100, 1)), 10, {"clip_duration": 1.0}, is_training=True
        )

    padded = pad_waveform(np.ones((2, 1)), 4, "zero", pad_position="right")
    np.testing.assert_array_equal(padded[:, 0], [1.0, 1.0, 0.0, 0.0])
    cropped = segment_waveform(
        np.arange(100, dtype=np.float32).reshape(100, 1),
        10,
        {"clip_duration": 1.0},
        is_training=False,
    )
    np.testing.assert_array_equal(cropped["audio"][:, 0], np.arange(45, 55))


@pytest.mark.parametrize(
    "overrides,field",
    [({"drop_short": True}, "drop_short"), ({"min_duration": 0.5}, "min_duration")],
)
def test_unsupported_short_clip_controls_fail_fast(overrides, field):
    with pytest.raises(ValueError, match=field):
        _config(**overrides)


def test_dcase_keep_1s_does_not_tile():
    sample_rate = 44100
    audio = np.ones((sample_rate, 1), dtype=np.float32)
    config = _config(
        clip_duration=10.0,
        eval_mode="center_crop",
        pad_mode="repeat",
        duration_policy="keep_1s",
    )

    result = segment_waveform(audio, sample_rate, config, is_training=False, seed=None)

    assert result["audio"].shape == (sample_rate, 1)


def test_dcase_tile_policy_must_be_explicit():
    sample_rate = 4
    audio = np.arange(4, dtype=np.float32).reshape(4, 1)
    implicit = _config(
        clip_duration=2.0,
        eval_mode="center_crop",
        pad_mode="repeat",
        duration_policy="keep_1s",
    )
    explicit = _config(
        clip_duration=2.0,
        eval_mode="center_crop",
        pad_mode="zero",
        duration_policy="tile_to_model_duration",
    )

    kept = segment_waveform(audio, sample_rate, implicit, is_training=False, seed=None)
    tiled = segment_waveform(audio, sample_rate, explicit, is_training=False, seed=None)

    assert kept["audio"].shape == (4, 1)
    np.testing.assert_allclose(tiled["audio"][:, 0], [0, 1, 2, 3, 0, 1, 2, 3])


def test_view_metadata_start_end_times():
    audio = np.arange(10, dtype=np.float32).reshape(10, 1)
    config = _config(clip_duration=2.0, eval_mode="center_crop")

    result = segment_waveform(audio, 2, config, is_training=False, seed=None)

    np.testing.assert_allclose(result["metadata"]["view_start_time"], [1.5])
    np.testing.assert_allclose(result["metadata"]["view_end_time"], [3.5])
    np.testing.assert_array_equal(result["metadata"]["view_index"], [0])


@pytest.mark.parametrize(
    ("eval_mode", "samples", "expected_duration"),
    [
        ("center_crop", 2, 1.0),
        ("center_crop", 8, 1.0),
        ("full", 8, 4.0),
        ("multi_crop", 8, 1.0),
    ],
)
def test_segment_transform_refreshes_duration(eval_mode, samples, expected_duration):
    sample = {
        "waveform": np.ones((samples, 1), dtype=np.float32),
        "sample_rate": np.int32(2),
        "duration": np.float32(samples / 2),
        "metadata": {
            "duration": np.float32(samples / 2),
            "original_duration": np.float32(9.0),
        },
    }
    stage = SegmentWaveformTransform.from_config(
        _config(clip_duration=1.0, eval_mode=eval_mode, num_views=3),
        is_training=False,
    )

    result = stage(sample)

    assert float(result["duration"]) == expected_duration
    assert float(result["metadata"]["duration"]) == expected_duration
    assert float(result["metadata"]["original_duration"]) == 9.0
    assert result["waveform_length"].dtype == np.int32


def test_short_clip_padded_for_center_reflect_stft_and_ast_buffer_sizing():
    short = np.ones((100, 1), dtype=np.float32)
    padded = ensure_min_reflect_length(short, n_fft=512)
    assert padded.shape == (257, 1)

    buf_len = ast_waveform_buffer_length(
        10.0, 16000, target_length=1024, hop_length=160, win_length=400
    )
    assert buf_len == max(160000, 1023 * 160 + 400)

    with pytest.raises(ValueError, match="sliding"):
        SegmentWaveformTransform.from_config(
            _config(eval_mode="sliding"), is_training=False
        )


@pytest.mark.parametrize("train_mode", ["full", "pad_or_crop"])
@pytest.mark.parametrize(
    ("pad_mode", "expected_length"),
    [("zero", 100), ("repeat", 160), ("reflect", 160)],
)
def test_static_length_waveform_length_follows_pad_mode(
    train_mode, pad_mode, expected_length
):
    audio = np.ones((100, 1), dtype=np.float32)
    config = _config(clip_duration=0.16, train_mode=train_mode, pad_mode=pad_mode)

    result = segment_waveform(
        audio, 1000, config, is_training=True, seed=[0, 0], static_length=160
    )

    assert result["audio"].shape == (160, 1)
    assert int(result["waveform_length"]) == expected_length
