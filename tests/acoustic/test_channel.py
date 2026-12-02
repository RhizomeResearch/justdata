import numpy as np

from justdata.acoustic.host.channel import (
    ChannelSelectTransform,
    first,
    index,
    mono_left,
    mono_mean,
    mono_mix,
    mono_right,
)
from justdata.acoustic.host.preprocessing import remove_dc_offset


def test_channel_mono_mean_matches_manual_mean():
    audio = np.array([[1.0, 3.0], [2.0, 6.0]], dtype=np.float32)

    result = mono_mean(audio)

    np.testing.assert_allclose(result, [[2.0], [4.0]])
    np.testing.assert_allclose(mono_mix(audio), result)


def test_channel_mono_left_and_first():
    audio = np.array([[1.0, 3.0], [2.0, 6.0]], dtype=np.float32)

    np.testing.assert_allclose(mono_left(audio), [[1.0], [2.0]])
    np.testing.assert_allclose(first(audio), [[1.0], [2.0]])
    np.testing.assert_allclose(index(audio, 1), [[3.0], [6.0]])


def test_channel_mono_right_falls_back_for_mono():
    audio = np.array([[1.0], [2.0]], dtype=np.float32)

    result = mono_right(audio)

    np.testing.assert_allclose(result, [[1.0], [2.0]])


def test_channel_select_transform_applies_strategy():
    transform = ChannelSelectTransform(strategy="mono_mean")
    sample = {
        "waveform": np.array([[1.0, 3.0], [2.0, 6.0]], dtype=np.float32),
        "sample_rate": np.int32(16000),
    }

    out = transform(sample)

    assert out["waveform"].shape == (2, 1)
    np.testing.assert_allclose(out["waveform"], [[2.0], [4.0]])


def test_remove_dc_offset_zeroes_mean_per_channel():
    audio = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)

    result = remove_dc_offset(audio)

    np.testing.assert_allclose(np.mean(result, axis=0), [0.0, 0.0], atol=1e-6)
