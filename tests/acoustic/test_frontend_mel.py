import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xylax.acoustic import AudioPreset
from xylax.acoustic.configs import FrontendConfig, MelConfig, STFTConfig
from xylax.acoustic.device.frontends.mel import mel_power, mel_weight_matrix


def _frontend(mel: MelConfig) -> FrontendConfig:
    return FrontendConfig(
        name="mel_power",
        stft=STFTConfig(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
        ),
        mel=mel,
    )


def test_mel_kaldi_matrix_shape():
    matrix = mel_weight_matrix(
        _frontend(MelConfig(n_mels=64, filterbank_impl="kaldi_compatible"))
    )

    assert matrix.shape == (201, 64)
    assert matrix.dtype == jnp.float32


def test_native_dcase_frontend_has_no_empty_frequency_bands():
    frontend = AudioPreset.from_preset("dcase2025_task1_native_44k_1s").frontend
    weights = np.asarray(mel_weight_matrix(frontend))
    assert np.all(weights.max(axis=0) > 0)


def test_efficientat_bank_interpolates_in_kaldi_mel_space():
    frontend = AudioPreset.from_preset("efficientat_32k_10s_logmel128").frontend
    weights = np.asarray(mel_weight_matrix(frontend))
    # torchaudio 2.10 compliance.kaldi.get_mel_banks(128, 1024, 32000, 0, 15000, 100, -500, 1)
    np.testing.assert_allclose(
        weights[[1, 3, 25, 109, 405], [0, 4, 30, 72, 121]],
        [0.18859525, 0.78713024, 0.91222715, 0.62371576, 0.705459],
        atol=2e-5,
    )
    assert not weights[-1].any()


def test_mel_slaney_matrix_shape():
    matrix = mel_weight_matrix(
        _frontend(
            MelConfig(
                n_mels=40,
                mel_scale="slaney",
                mel_norm="slaney",
                filterbank_impl="slaney",
            )
        )
    )

    assert matrix.shape == (201, 40)
    assert matrix.dtype == jnp.float32


@pytest.mark.parametrize(
    ("filterbank_impl", "mel_scale", "mel_norm"),
    [
        ("kaldi_compatible", "htk", "none"),
        ("slaney", "slaney", "slaney"),
        ("htk", "htk", "none"),
        ("torchaudio", "htk", "none"),
        ("efficientat_kaldi", "htk", "none"),
    ],
)
def test_mel_all_filterbank_impls_produce_finite_nonnegative_weights(
    filterbank_impl, mel_scale, mel_norm
):
    cfg = _frontend(
        MelConfig(
            n_mels=40,
            mel_scale=mel_scale,
            mel_norm=mel_norm,
            filterbank_impl=filterbank_impl,
        )
    )
    matrix = np.asarray(mel_weight_matrix(cfg))
    waveform = jnp.linspace(-0.5, 0.5, 16000, dtype=jnp.float32)[:, None]
    spec = jax.jit(lambda x: mel_power(x, cfg))(waveform)

    assert matrix.shape == (201, 40)
    assert np.all(np.isfinite(matrix))
    assert float(matrix.min()) >= 0.0
    assert float(matrix.max()) > 0.0
    assert spec.shape == (101, 40, 1)
    assert np.all(np.isfinite(np.asarray(spec)))


def test_mel_invalid_fmax_above_nyquist_raises():
    with pytest.raises(ValueError, match="Nyquist"):
        mel_weight_matrix(
            _frontend(
                MelConfig(n_mels=64, f_max=9000.0, filterbank_impl="kaldi_compatible")
            )
        )


@pytest.mark.parametrize(
    "retired_impl",
    ["tf", "librosa", "torchaudio_or_kaldi_compatible"],
)
def test_mel_weight_matrix_rejects_retired_legacy_filterbank_impls(retired_impl):
    cfg = {
        "stft": {"sample_rate": 16000, "n_fft": 400},
        "mel": {"n_mels": 40, "filterbank_impl": retired_impl},
    }
    with pytest.raises(ValueError, match="Unknown mel filterbank implementation"):
        mel_weight_matrix(cfg)
