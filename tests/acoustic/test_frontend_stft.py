import jax
import jax.numpy as jnp
import numpy as np

from justdata.acoustic.configs import FrontendConfig, STFTConfig
from justdata.acoustic.device.frontends.stft import (
    compute_num_frames,
    raw_waveform,
    stft_magnitude,
)


def _config(*, center=True, window_periodic=True, pad_mode="reflect"):
    return FrontendConfig(
        name="stft_magnitude",
        stft=STFTConfig(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
            center=center,
            pad_mode=pad_mode,
            window_periodic=window_periodic,
            power=1.0,
        ),
    )


def test_stft_shape_onesided():
    features = stft_magnitude(
        jnp.ones((16000, 1), dtype=jnp.float32), _config(center=False)
    )

    assert features.shape == (98, 201, 1)
    assert features.dtype == jnp.float32
    assert (
        compute_num_frames(
            16000, n_fft=400, win_length=400, hop_length=160, center=False
        )
        == 98
    )


def test_stft_center_padding_changes_frame_count():
    waveform = jnp.ones((16000, 1), dtype=jnp.float32)
    centered = stft_magnitude(waveform, _config(center=True))
    uncentered = stft_magnitude(waveform, _config(center=False))

    assert centered.shape[0] == 101
    assert uncentered.shape[0] == 98
    assert (
        compute_num_frames(
            16000, n_fft=400, win_length=400, hop_length=160, center=True
        )
        == 101
    )


def test_stft_hann_window_periodic_false_available():
    features = stft_magnitude(
        jnp.ones((16000, 1), dtype=jnp.float32), _config(window_periodic=False)
    )

    assert features.shape == (101, 201, 1)


def test_stft_short_clip_reflect_padding_falls_back_cleanly():
    # Length 64 is shorter than n_fft // 2 + 1 (201), exercising short-clip edge/constant fallback.
    short = jnp.linspace(-0.5, 0.5, 64, dtype=jnp.float32)[:, None]
    cfg = _config(center=True, pad_mode="reflect")

    features = jax.jit(lambda x: stft_magnitude(x, cfg))(short)

    expected_frames = compute_num_frames(
        64, n_fft=400, win_length=400, hop_length=160, center=True
    )
    assert features.shape == (expected_frames, 201, 1)
    assert np.all(np.isfinite(np.asarray(features)))


def test_stft_jit_matches_eager_and_raw_waveform_passthrough():
    waveform = jnp.linspace(-0.8, 0.8, 16000, dtype=jnp.float32)[:, None]
    cfg = _config(center=True)

    eager = stft_magnitude(waveform, cfg)
    jitted = jax.jit(lambda x: stft_magnitude(x, cfg))(waveform)
    raw = raw_waveform(waveform, FrontendConfig(name="raw_waveform"))

    np.testing.assert_allclose(
        np.asarray(jitted), np.asarray(eager), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(np.asarray(raw), np.asarray(waveform))
