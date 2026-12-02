import jax
import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.configs import FrontendConfig, MelConfig, STFTConfig
from justdata.acoustic.device.frontends.log import logmel
from justdata.acoustic.device.frontends.stft import raw_waveform
from justdata.acoustic.device.layouts import (
    CastAudioDtypeOp,
    ConvertAudioLayoutOp,
    PadOrCropTimeOp,
    cast_audio_dtype,
    convert_audio_layout,
    pad_or_crop_time,
    pad_time_to_multiple,
    pad_to_patch_multiple,
)


def _logmel_config() -> FrontendConfig:
    return FrontendConfig(
        name="logmel",
        stft=STFTConfig(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
        ),
        mel=MelConfig(n_mels=32, filterbank_impl="kaldi_compatible"),
    )


def test_raw_waveform_layout_bt():
    waveform = raw_waveform(
        jnp.ones((8000, 1), dtype=jnp.float32), FrontendConfig(name="raw_waveform")
    )
    result = convert_audio_layout(waveform, "bt", output_kind="waveform")

    assert result.shape == (8000,)


@pytest.mark.parametrize(
    ("layout", "channels", "expected"),
    [
        ("btf", 1, (101, 32)),
        ("bft", 1, (32, 101)),
        ("bcft", 1, (1, 32, 101)),
        ("btfc", 2, (101, 32, 2)),
    ],
)
def test_logmel_feature_layouts(layout, channels, expected):
    features = logmel(jnp.ones((16000, channels), dtype=jnp.float32), _logmel_config())
    result = convert_audio_layout(features, layout, output_kind="features")

    assert result.shape == expected


def test_pad_or_crop_time_and_patch_multiples():
    x = jnp.arange(5 * 7 * 1, dtype=jnp.float32).reshape((5, 7, 1))

    padded = pad_or_crop_time(x, 8)
    cropped = pad_or_crop_time(x, 3)
    time_mult = pad_time_to_multiple(x, 4)
    patch_mult = pad_to_patch_multiple(x, time_multiple=4, frequency_multiple=4)
    op_out = jax.jit(PadOrCropTimeOp(target_frames=6))({"features": x[None, ...]})[
        "features"
    ]

    assert padded.shape == (8, 7, 1)
    assert cropped.shape == (3, 7, 1)
    np.testing.assert_array_equal(np.asarray(padded[5:]), 0.0)
    np.testing.assert_array_equal(np.asarray(cropped), np.asarray(x[:3]))
    assert time_mult.shape == (8, 7, 1)
    assert patch_mult.shape == (8, 8, 1)
    assert op_out.shape == (1, 6, 7, 1)


def test_convert_audio_layout_op_remaps_output_key_and_handles_multiview():
    op = ConvertAudioLayoutOp(
        layout="bcft",
        output_kind="features",
        input_key="features",
        output_key="inputs",
    )
    batched = {"features": jnp.ones((2, 10, 8, 1), dtype=jnp.float32)}
    multiview = {"features": jnp.ones((2, 3, 10, 8, 1), dtype=jnp.float32)}

    out_batched = jax.jit(op)(batched)
    out_multiview = jax.jit(op)(multiview)

    assert "features" not in out_batched
    assert out_batched["inputs"].shape == (2, 1, 8, 10)
    assert out_multiview["inputs"].shape == (2, 3, 1, 8, 10)


def test_cast_audio_dtype_op():
    x = jnp.ones((2, 4, 3), dtype=jnp.float32)

    assert cast_audio_dtype(x, "bfloat16").dtype == jnp.bfloat16
    out = jax.jit(CastAudioDtypeOp(dtype="float16", keys=("inputs",)))({"inputs": x})
    assert out["inputs"].dtype == jnp.float16
