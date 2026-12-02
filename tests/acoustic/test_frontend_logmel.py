import jax
import jax.numpy as jnp
import numpy as np

from justdata.acoustic.configs import (
    FrontendConfig,
    LogCompressionConfig,
    MelConfig,
    STFTConfig,
)
from justdata.acoustic.device.frontends.log import compress_log, logmel


def _config(log_config=None) -> FrontendConfig:
    return FrontendConfig(
        name="logmel",
        stft=STFTConfig(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
        ),
        mel=MelConfig(n_mels=32, filterbank_impl="kaldi_compatible"),
        log=log_config or LogCompressionConfig(kind="log"),
    )


def test_logmel_log_offset():
    result = compress_log(
        jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        LogCompressionConfig(kind="log", amin=1e-10, log_offset=1.0),
    )

    np.testing.assert_allclose(np.asarray(result), np.log([1.0, 2.0]), rtol=1e-6)


def test_logmel_no_nan_on_zero_input():
    cfg = _config()
    zeros = jnp.zeros((16000, 1), dtype=jnp.float32)
    result = logmel(zeros, cfg)
    jitted = jax.jit(lambda x: logmel(x, cfg))(zeros)

    assert result.shape == (101, 32, 1)
    assert np.all(np.isfinite(np.asarray(result)))
    np.testing.assert_allclose(
        np.asarray(jitted), np.asarray(result), rtol=1e-6, atol=1e-6
    )


def test_db_top_db_clamps():
    result = compress_log(
        jnp.asarray([1.0, 1e-6], dtype=jnp.float32),
        LogCompressionConfig(kind="db", ref="max", top_db=20.0),
    )

    assert np.isclose(float(jnp.max(result)), 0.0)
    assert float(jnp.min(result)) >= -20.0
