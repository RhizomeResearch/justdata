from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.configs import FrontendConfig
from justdata.acoustic.device.compat.ast import (
    ASTKaldiFbankOp,
    ast_add_noise_and_roll,
    ast_frequency_mask,
    ast_mix_waveforms,
    ast_normalize_fbank,
    ast_pad_or_crop_fbank,
    ast_specaugment,
    ast_time_mask,
    ast_waveform_buffer_length,
)
from justdata.acoustic.device.frontends import AcousticFrontendOp, get_device_frontend
from justdata.acoustic.device.frontends.ast import ast_kaldi_fbank
from justdata.acoustic.device.pipelines import build_acoustic_device_stage
from justdata.acoustic.host.segment import (
    ast_waveform_buffer_length as host_ast_waveform_buffer_length,
)
from justdata.acoustic.presets import ast_esc50_16k_5s_fbank128, ast_frontend


def test_ast_kaldi_fbank_raw_frame_counts():
    frontend = ast_frontend()

    assert ast_kaldi_fbank(
        jnp.zeros((160000, 1), dtype=jnp.float32), frontend
    ).shape == (
        998,
        128,
        1,
    )
    assert ast_kaldi_fbank(
        jnp.zeros((80000, 1), dtype=jnp.float32), frontend
    ).shape == (
        498,
        128,
        1,
    )
    assert ast_kaldi_fbank(
        jnp.zeros((16000, 1), dtype=jnp.float32), frontend
    ).shape == (
        98,
        128,
        1,
    )


def test_ast_kaldi_fbank_waveform_length_masks_dc_and_trailing_frames():
    frontend = ast_frontend()
    rng = np.random.default_rng(17)
    valid_len = 8000
    padded_len = 16000
    short_wf = rng.uniform(-0.5, 0.5, size=(valid_len, 1)).astype(
        np.float32
    ) + np.float32(0.25)
    # Append non-zero garbage in tail past valid_len to prove waveform_length masks DC & frames.
    padded_wf = np.concatenate(
        [short_wf, np.full((padded_len - valid_len, 1), 9.0, dtype=np.float32)], axis=0
    )

    ref = ast_kaldi_fbank(jnp.asarray(short_wf), frontend)
    masked = jax.jit(lambda x, ln: ast_kaldi_fbank(x, frontend, waveform_length=ln))(
        jnp.asarray(padded_wf), jnp.int32(valid_len)
    )

    valid_frames = (valid_len - 400) // 160 + 1
    assert ref.shape == (valid_frames, 128, 1)
    assert masked.shape == (98, 128, 1)
    np.testing.assert_allclose(
        np.asarray(masked[:valid_frames]), np.asarray(ref), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_array_equal(np.asarray(masked[valid_frames:]), 0.0)


def test_ast_kaldi_fbank_rejects_f_max_above_nyquist():
    config = {
        "stft": {
            "sample_rate": 16000,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
        },
        "mel": {"n_mels": 128, "f_max": 9000.0},
    }

    with pytest.raises(ValueError, match="Nyquist"):
        ast_kaldi_fbank(jnp.zeros((16000, 1), dtype=jnp.float32), config)


def _ast_frontend_with_norm() -> dict:
    return {
        **asdict(ast_frontend()),
        "norm": {"kind": "per_clip_mean_std", "axes": ("time", "frequency")},
    }


@pytest.mark.parametrize(
    "build",
    [
        FrontendConfig.from_dict,
        lambda cfg: ast_kaldi_fbank(jnp.zeros((16000, 1), dtype=jnp.float32), cfg),
        lambda cfg: AcousticFrontendOp(cfg, apply_norm=True),
        ASTKaldiFbankOp,
        lambda cfg: build_acoustic_device_stage(
            {**asdict(ast_esc50_16k_5s_fbank128()), "frontend": cfg}, mode="eval"
        ),
    ],
    ids=["config", "fbank", "frontend_op", "fbank_op", "dict_preset_stage"],
)
def test_ast_frontend_rejects_feature_norm_it_never_applies(build):
    with pytest.raises(ValueError, match=r"frontend\.norm.*train_augment\['ast'\]"):
        build(_ast_frontend_with_norm())


def test_ast_kaldi_fbank_ignores_norm_when_apply_norm_is_false():
    waveform = jnp.linspace(-0.5, 0.5, 16000, dtype=jnp.float32)[:, None]
    with_norm = _ast_frontend_with_norm()

    np.testing.assert_array_equal(
        np.asarray(
            get_device_frontend("ast_kaldi_fbank")(
                waveform, with_norm, apply_norm=False
            )
        ),
        np.asarray(ast_kaldi_fbank(waveform, ast_frontend())),
    )
    assert AcousticFrontendOp(with_norm).apply_norm is False


def test_ast_pad_or_crop_fbank_right_pads_and_front_crops():
    fbank = jnp.arange(6, dtype=jnp.float32).reshape((2, 3, 1))

    padded = ast_pad_or_crop_fbank(fbank, 4)
    cropped = ast_pad_or_crop_fbank(fbank, 1)

    assert padded.shape == (4, 3, 1)
    np.testing.assert_array_equal(np.asarray(padded)[:2], np.asarray(fbank))
    np.testing.assert_array_equal(
        np.asarray(padded)[2:], np.zeros((2, 3, 1), dtype=np.float32)
    )
    np.testing.assert_array_equal(np.asarray(cropped), np.asarray(fbank)[:1])


def test_ast_normalization_matches_reference_formula_without_epsilon():
    result = ast_normalize_fbank(
        jnp.zeros((2, 3, 1), dtype=jnp.float32), mean=-4.0, std=2.0
    )

    np.testing.assert_allclose(np.asarray(result), np.ones((2, 3, 1)), rtol=1e-6)


def test_ast_frequency_and_time_masks_apply_requested_spans():
    fbank = jnp.ones((5, 6, 1), dtype=jnp.float32)

    freq_masked = ast_frequency_mask(fbank, max_width=4, start=2, width=3)
    time_masked = ast_time_mask(fbank, max_width=4, start=1, width=2)
    specaug = ast_specaugment(fbank, freqm=3, timem=2, key=jax.random.key(9))

    assert np.all(np.asarray(freq_masked)[:, 2:5, :] == 0.0)
    assert np.all(np.asarray(freq_masked)[:, :2, :] == 1.0)
    assert np.all(np.asarray(time_masked)[1:3, :, :] == 0.0)
    assert np.all(np.asarray(time_masked)[0, :, :] == 1.0)
    assert specaug.shape == fbank.shape


def test_ast_noise_roll_can_be_operation_exact_without_noise():
    fbank = jnp.arange(12, dtype=jnp.float32).reshape((4, 3, 1))

    result = ast_add_noise_and_roll(fbank, noise_scale=0.0, roll_shift=1)

    np.testing.assert_array_equal(
        np.asarray(result), np.roll(np.asarray(fbank), 1, axis=0)
    )


def test_ast_mix_waveforms_matches_reference_length_policy():
    waveform = jnp.asarray([1.0, 3.0, 5.0, 7.0], dtype=jnp.float32).reshape((4, 1))
    shorter_partner = jnp.asarray([2.0, 4.0], dtype=jnp.float32).reshape((2, 1))

    result = ast_mix_waveforms(waveform, shorter_partner, 0.25)

    main = np.asarray(waveform) - np.asarray(waveform).mean()
    partner = np.asarray(shorter_partner) - np.asarray(shorter_partner).mean()
    partner = np.pad(partner, ((0, 2), (0, 0)))
    expected = 0.25 * main + 0.75 * partner
    expected = expected - expected.mean()
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-6)


def test_ast_mix_waveforms_with_static_buffer_lengths_and_buffer_formula():
    wf_a = jnp.asarray([1.0, 3.0, 5.0, 7.0, 99.0, 99.0], dtype=jnp.float32)[:, None]
    wf_b = jnp.asarray([2.0, 4.0, 88.0, 88.0, 88.0, 88.0], dtype=jnp.float32)[:, None]

    mixed = jax.jit(
        lambda a, b: ast_mix_waveforms(a, b, 0.25, waveform_length=4, partner_length=2)
    )(wf_a, wf_b)

    ref = ast_mix_waveforms(wf_a[:4], wf_b[:2], 0.25)
    np.testing.assert_allclose(np.asarray(mixed[:4]), np.asarray(ref), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(mixed[4:]), 0.0)
    assert ast_waveform_buffer_length is host_ast_waveform_buffer_length
    assert ast_waveform_buffer_length(1.0, 16000, 128) == (128 - 1) * 160 + 400
    assert (
        ast_waveform_buffer_length(1.0, 16000, target_length=128)
        == (128 - 1) * 160 + 400
    )
