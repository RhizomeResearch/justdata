import numpy as np
import pytest

from justdata.acoustic.host._signal import _convolve_channels, _fit_length


def _mapped_convolution(
    audio: np.ndarray, ir: np.ndarray, compensate_delay: bool
) -> np.ndarray:
    time = audio.shape[0]
    length = ir.shape[0]
    start = int(np.argmax(np.abs(ir))) if compensate_delay else (length - 1) // 2
    channels = []
    for ch in range(audio.shape[1]):
        full = np.convolve(audio[:, ch], ir, mode="full").astype(np.float32)
        channels.append(_fit_length(full[start:, None], time)[:, 0])
    return np.stack(channels, axis=1).astype(np.float32)


@pytest.mark.parametrize("compensate", [False, True])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("time,kernel", [(1, 1), (2, 5), (128, 4), (128, 33)])
def test_convolution_matches_channel_map(compensate, channels, time, kernel):
    rng = np.random.default_rng(12)
    audio = rng.normal(size=(time, channels)).astype(np.float32)
    ir = rng.normal(size=kernel).astype(np.float32)

    actual = _convolve_channels(audio, ir, compensate)
    reference = _mapped_convolution(audio, ir, compensate)

    assert actual.shape == reference.shape
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5)
