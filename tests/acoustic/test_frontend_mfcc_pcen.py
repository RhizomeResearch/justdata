import jax
import jax.numpy as jnp
import numpy as np

from justdata.acoustic.configs import (
    FrontendConfig,
    LogCompressionConfig,
    MelConfig,
    STFTConfig,
)
from justdata.acoustic.device.frontends.mfcc import (
    mfcc,
    mfccs_from_log_mel_spectrograms,
)
from justdata.acoustic.device.frontends.pcen import pcen_mel


def _base(name: str) -> FrontendConfig:
    return FrontendConfig(
        name=name,
        stft=STFTConfig(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
        ),
        mel=MelConfig(n_mels=40, filterbank_impl="kaldi_compatible"),
        log=LogCompressionConfig(kind="pcen" if name == "pcen_mel" else "log"),
        n_mfcc=13,
    )


def test_mfcc_shape():
    cfg = _base("mfcc")
    waveform = jnp.ones((16000, 1), dtype=jnp.float32)
    features = jax.jit(lambda x: mfcc(x, cfg))(waveform)

    assert features.shape == (101, 13, 1)
    assert features.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(features)))


def test_mfcc_dct_ii_matches_float64_formula_including_dc_term():
    rng = np.random.default_rng(7)
    log_mel = rng.normal(size=(17, 40, 2)).astype(np.float32)
    m = np.arange(40, dtype=np.float64)[:, None]
    k = np.arange(13, dtype=np.float64)[None, :]
    basis_f64 = np.sqrt(2.0 / 40.0) * np.cos(np.pi * (m + 0.5) * k / 40.0)
    expected = np.einsum("tmc,mk->tkc", log_mel.astype(np.float64), basis_f64)

    actual = mfccs_from_log_mel_spectrograms(jnp.asarray(log_mel), n_mfcc=13)

    assert actual.shape == (17, 13, 2)
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-5, atol=1e-6)


def test_pcen_shape_and_nonnegative():
    cfg = _base("pcen_mel")
    waveform = jnp.ones((16000, 1), dtype=jnp.float32)
    features = jax.jit(lambda x: pcen_mel(x, cfg))(waveform)

    assert features.shape == (101, 40, 1)
    assert features.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(features)))
    assert float(jnp.min(features)) >= 0.0
