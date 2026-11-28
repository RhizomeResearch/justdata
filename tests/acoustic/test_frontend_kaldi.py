import jax
import jax.numpy as jnp
import numpy as np

from justdata.acoustic.configs import FrontendConfig, MelConfig, STFTConfig
from justdata.acoustic.device.frontends.kaldi import kaldi_fbank


def test_kaldi_fbank_shape_and_finite():
    config = FrontendConfig(
        name="kaldi_fbank",
        stft=STFTConfig(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
        ),
        mel=MelConfig(n_mels=40, filterbank_impl="kaldi_compatible"),
    )
    waveform = jnp.ones((16000, 1), dtype=jnp.float32)

    features = kaldi_fbank(waveform, config)
    jitted = jax.jit(lambda x: kaldi_fbank(x, config))(waveform)

    assert features.shape == (101, 40, 1)
    assert features.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(features)))
    np.testing.assert_allclose(
        np.asarray(jitted), np.asarray(features), rtol=1e-6, atol=1e-6
    )
