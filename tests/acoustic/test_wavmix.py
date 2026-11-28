import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    FrontendConfig,
    LabelTransformConfig,
    MelConfig,
    STFTConfig,
    SegmentStrategyConfig,
)
from justdata.acoustic.device.augment.batch import WavMix, audio_wavmix
from justdata.acoustic.device.pipelines import build_acoustic_device_stage


_FORBIDDEN_COLLECTIVES = (
    "all-gather",
    "all-reduce",
    "collective-permute",
    "all-to-all",
)


def test_wavmix_waveform_only():
    spectrogram = jnp.ones((2, 4, 3), dtype=jnp.float32)

    with pytest.raises(ValueError, match="waveform"):
        audio_wavmix(
            spectrogram,
            key=jax.random.key(21),
            alpha=1.0,
            prob=1.0,
            input_kind="spectrogram",
        )


def test_wavmix_preserves_shape_and_updates_waveform_length():
    waveform = jnp.arange(4 * 8 * 1, dtype=jnp.float32).reshape((4, 8, 1))
    lengths = jnp.asarray([4, 6, 8, 2], dtype=jnp.int32)
    labels = jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)
    mask = jnp.asarray([True, True, True, False], dtype=jnp.bool_)

    op = WavMix(alpha=1.0, prob=1.0, label_mode="single_label", num_classes=4)
    out = jax.jit(op)(
        {
            "waveform": waveform,
            "waveform_length": lengths,
            "label": labels,
            "padding_mask": mask,
        },
        jax.random.key(22),
    )

    assert out["waveform"].shape == waveform.shape
    assert np.all(np.isfinite(np.asarray(out["waveform"])))
    # Valid rows' waveform_length must be >= original len_a (maximum(len_a, len_b)).
    out_lens = np.asarray(out["waveform_length"])
    assert np.all(out_lens[:3] >= np.asarray(lengths)[:3])
    # Padded row (index 3) is self-paired and zeroed in prepared labels.
    np.testing.assert_array_equal(
        np.asarray(out["waveform"][3]), np.asarray(waveform[3])
    )
    np.testing.assert_array_equal(
        np.asarray(out["label"][3]), np.zeros((4,), dtype=np.float32)
    )
    assert out_lens[3] == 2


@pytest.mark.parametrize(
    "mask_values",
    [[True, False, False, False], [False, False, False, False]],
    ids=["one-valid", "zero-valid"],
)
def test_wavmix_handles_zero_and_one_valid_rows_without_nan(mask_values):
    waveform = jnp.arange(4 * 8 * 1, dtype=jnp.float32).reshape((4, 8, 1))
    labels = jnp.asarray([1, 0, 0, 0], dtype=jnp.int32)
    mask = jnp.asarray(mask_values, dtype=jnp.bool_)

    mixed_wf, mixed_lbl = audio_wavmix(
        waveform,
        labels,
        key=jax.random.key(23),
        alpha=0.8,
        prob=1.0,
        label_mode="single_label",
        num_classes=3,
        padding_mask=mask,
    )

    assert np.all(np.isfinite(np.asarray(mixed_wf)))
    assert np.all(np.isfinite(np.asarray(mixed_lbl)))
    np.testing.assert_allclose(np.asarray(mixed_wf), np.asarray(waveform), atol=1e-6)


def test_wavmix_runs_pre_frontend_and_marks_prefix_stochastic():
    preset = AudioPreset(
        name="wavmix_pre_stft",
        input_duration=1.0,
        target_sample_rate=16000,
        preprocess=AudioPreprocessConfig(
            target_sample_rate=16000, resampler="identity"
        ),
        segment=SegmentStrategyConfig(
            clip_duration=1.0,
            train_mode="pad_or_crop",
            eval_mode="center_crop",
            pad_mode="zero",
            pad_position="right",
        ),
        frontend=FrontendConfig(
            name="logmel",
            stft=STFTConfig(
                sample_rate=16000, n_fft=400, win_length=400, hop_length=160
            ),
            mel=MelConfig(n_mels=32, filterbank_impl="kaldi_compatible"),
        ),
        label_transform=LabelTransformConfig(mode="index", num_classes=4),
        layout="btf",
        train_augment={"batch": {"wavmix": {"alpha": 0.8, "prob": 1.0}}},
    )

    stage = build_acoustic_device_stage(preset, mode="train")
    prefix = stage.prefix_through("device_frontend")

    assert isinstance(stage.ops[0], WavMix)
    assert prefix.is_stochastic is True


def test_wavmix_per_device_hlo_has_zero_collectives():
    devices = jax.devices()
    data_shards = 4 if len(devices) >= 4 else 2
    op = WavMix(
        alpha=0.8,
        prob=1.0,
        label_mode="single_label",
        num_classes=4,
        mixing_scope="per_device",
        data_shards=data_shards,
    )
    batch = {
        "waveform": jnp.arange(8 * 16 * 1, dtype=jnp.float32).reshape((8, 16, 1)),
        "waveform_length": jnp.full((8,), 16, dtype=jnp.int32),
        "label": jnp.arange(8, dtype=jnp.int32) % 4,
        "padding_mask": jnp.asarray([True] * 7 + [False], dtype=jnp.bool_),
    }
    key = jax.random.key(24)

    if len(devices) >= 4:
        mesh = Mesh(np.asarray(devices[:4]), ("data",))
        sharding = NamedSharding(mesh, P("data"))
        batch_sharded = jax.device_put(batch, sharding)
        compiled = (
            jax.jit(op, in_shardings=(sharding, None), out_shardings=sharding)
            .lower(batch_sharded, key)
            .compile()
        )
    else:
        compiled = jax.jit(op).lower(batch, key).compile()

    hlo = compiled.as_text()
    for collective in _FORBIDDEN_COLLECTIVES:
        assert collective not in hlo
