import jax
import jax.numpy as jnp
import numpy as np
import pytest

from augmentation_harness import assert_device_stage_different_key_changes_output
from xylax.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    FrontendConfig,
    LabelTransformConfig,
    MelConfig,
    SegmentStrategyConfig,
    STFTConfig,
)
from xylax.acoustic.device.augment.batch import (
    AudioMixup,
    frequency_mixstyle,
    mixstyle,
)
from xylax.acoustic.device.augment.patchout import Patchout
from xylax.acoustic.device.augment.spectrogram import (
    FrequencyMaskOp,
    MelBinShiftOp,
    RandomEQOp,
    SpecAugment,
    SpectrogramTimeRollOp,
    TimeFrequencyErasingOp,
    TimeMaskOp,
    frequency_mask,
    mel_bin_shift,
    random_eq,
    spectrogram_time_roll,
    time_frequency_erasing,
    time_mask,
)
from xylax.acoustic.device.pipelines import build_acoustic_device_stage
from xylax.acoustic.schema import FEATURES, LABEL, METADATA
from xylax.jax.stages import DeviceStage


def _masked_output(transform, x):
    for offset in range(16):
        y = transform(x, jax.random.key(37 + offset))
        if np.any(np.asarray(y) != np.asarray(x)):
            return y
    raise AssertionError("transform did not mask any element for the tested seeds")


def test_frequency_mask_masks_only_frequency_axis():
    x = jnp.ones((6, 8), dtype=jnp.float32)
    y = _masked_output(
        lambda value, key: frequency_mask(
            value,
            key=key,
            max_width=3,
            fill_value="zero",
        ),
        x,
    )

    changed = np.asarray(y) != np.asarray(x)
    changed_freq = np.any(changed, axis=0)

    assert changed_freq.any()
    np.testing.assert_array_equal(changed, np.broadcast_to(changed_freq, changed.shape))


def test_time_mask_masks_only_time_axis():
    x = jnp.ones((6, 8), dtype=jnp.float32)
    y = _masked_output(
        lambda value, key: time_mask(
            value,
            key=key,
            max_width=3,
            fill_value="zero",
        ),
        x,
    )

    changed = np.asarray(y) != np.asarray(x)
    changed_time = np.any(changed, axis=1)

    assert changed_time.any()
    np.testing.assert_array_equal(
        changed,
        np.broadcast_to(changed_time[:, np.newaxis], changed.shape),
    )


def test_eval_mode_disables_spectrogram_augmentations():
    preset = AudioPreset(
        name="unit_spec_eval_disabled",
        input_duration=1.0,
        target_sample_rate=16000,
        preprocess=AudioPreprocessConfig(
            target_sample_rate=16000,
            resampler="identity",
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
                sample_rate=16000,
                n_fft=400,
                win_length=400,
                hop_length=160,
            ),
            mel=MelConfig(n_mels=32, filterbank_impl="kaldi_compatible"),
        ),
        label_transform=LabelTransformConfig(mode="index", num_classes=4),
        layout="btf",
        train_augment={
            "spectrogram": {
                "frequency_mask": {"max_width": 8, "fill_value": "zero"},
                "time_mask": {"max_width": 8, "fill_value": "zero"},
            }
        },
    )

    eval_stage = build_acoustic_device_stage(preset, mode="eval")
    train_stage = build_acoustic_device_stage(preset, mode="train")

    assert eval_stage.is_stochastic is False
    assert train_stage.is_stochastic is True

    batch = {"waveform": jnp.ones((2, 16000, 1), dtype=jnp.float32)}
    eval_first = eval_stage(batch)
    eval_second = eval_stage(batch)
    np.testing.assert_array_equal(
        np.asarray(eval_first[FEATURES]), np.asarray(eval_second[FEATURES])
    )


@pytest.mark.parametrize(
    "train_augment",
    [
        {"spectrogram": {"frequency_mask": {"max_width": 8, "fill_value": "zero"}}},
        {"patchout": {"structured_time": 4}},
        {"spec_augment": {"freqm": 4}},
    ],
    ids=["frequency_mask", "patchout", "spec_augment"],
)
def test_raw_waveform_frontend_rejects_spectrogram_augmentations(train_augment):
    preset = AudioPreset(
        name="unit_raw_waveform_spec_aug",
        input_duration=1.0,
        target_sample_rate=16000,
        preprocess=AudioPreprocessConfig(
            target_sample_rate=16000,
            resampler="identity",
        ),
        segment=SegmentStrategyConfig(
            clip_duration=1.0,
            train_mode="pad_or_crop",
            eval_mode="center_crop",
            pad_mode="zero",
            pad_position="right",
        ),
        frontend=FrontendConfig(name="raw_waveform"),
        label_transform=LabelTransformConfig(mode="index", num_classes=4),
        layout="bt",
        train_augment=train_augment,
    )

    for mode in ("train", "eval"):
        with pytest.raises(ValueError, match="spectrogram"):
            build_acoustic_device_stage(preset, mode=mode)
        with pytest.raises(ValueError, match="spectrogram"):
            preset.compile(mode)


def test_time_roll_preserves_values():
    x = jnp.arange(20, dtype=jnp.float32).reshape((4, 5))

    y = spectrogram_time_roll(x, key=jax.random.key(1), shift=2)

    np.testing.assert_array_equal(
        np.sort(np.asarray(y), axis=None), np.sort(np.asarray(x), axis=None)
    )


def test_mel_bin_shift_zero_pads_edges():
    x = jnp.arange(15, dtype=jnp.float32).reshape((3, 5))

    y = mel_bin_shift(x, key=jax.random.key(2), shift=2, zero_pad=True)

    np.testing.assert_array_equal(
        np.asarray(y)[:, :2], np.zeros((3, 2), dtype=np.float32)
    )
    np.testing.assert_array_equal(np.asarray(y)[:, 2:], np.asarray(x)[:, :3])


def test_time_frequency_erasing_shape():
    x = jnp.ones((7, 9, 2), dtype=jnp.float32)

    y = time_frequency_erasing(
        x,
        key=jax.random.key(3),
        max_time_width=3,
        max_freq_width=4,
        fill_value="zero",
    )

    assert y.shape == x.shape


def test_random_eq_adds_db_offsets_to_log_feature_bands():
    x = jnp.asarray(np.random.default_rng(0).standard_normal((5, 12)), jnp.float32)

    y = random_eq(
        x,
        key=jax.random.key(4),
        num_bands=2,
        min_db=6.0,
        max_db=6.0,
        min_band_width=2,
        max_band_width=2,
        units_per_db=0.5,
    )

    offset = np.asarray(y) - np.asarray(x)
    np.testing.assert_allclose(
        offset, np.broadcast_to(offset[:1], offset.shape), atol=1e-6
    )
    # Two 2-bin bands of 6 dB at 0.5 units/dB; overlapping bands stack to 6 units.
    assert set(np.round(offset[0], 4).tolist()) <= {0.0, 3.0, 6.0}
    assert float(offset[0].sum()) == pytest.approx(12.0, abs=1e-4)


def test_random_eq_multiplies_linear_feature_bands_by_db_gain():
    x = jnp.asarray(
        np.random.default_rng(1).uniform(0.5, 2.0, (5, 12)), dtype=jnp.float32
    )

    y = random_eq(
        x,
        key=jax.random.key(4),
        num_bands=1,
        min_db=6.0,
        max_db=6.0,
        min_band_width=3,
        max_band_width=3,
        domain="linear",
        units_per_db=float(np.log(10.0) / 20.0),
    )

    ratio = np.asarray(y) / np.asarray(x)
    boosted = np.isclose(ratio, 10.0 ** (6.0 / 20.0), rtol=1e-5)
    assert np.all(boosted | np.isclose(ratio, 1.0, rtol=1e-6))
    assert boosted.sum(axis=1).tolist() == [3] * 5


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"domain": "db"}, "domain"), ({"units_per_db": 0.0}, "units_per_db")],
)
def test_random_eq_rejects_invalid_gain_scale(kwargs, match):
    with pytest.raises(ValueError, match=match):
        random_eq(jnp.ones((5, 12)), key=jax.random.key(0), **kwargs)


@pytest.mark.parametrize(
    ("layout", "shape"), [("btf", (2, 4, 3)), ("btfc", (4, 6, 5, 2))]
)
def test_mixstyle_preserves_shape(layout, shape):
    x = jax.ShapeDtypeStruct(shape, jnp.float32)

    y = jax.eval_shape(
        lambda value: mixstyle(value, key=jax.random.key(5), alpha=0.4, layout=layout),
        x,
    )

    assert y.shape == shape


def test_frequency_mixstyle_stats_axes():
    x = np.zeros((2, 4, 3, 2), dtype=np.float32)
    for batch in range(2):
        for freq in range(3):
            x[batch, :, freq, :] = batch * 10.0 + freq

    y = frequency_mixstyle(
        jnp.asarray(x), key=jax.random.key(7), alpha=0.4, layout="btfc"
    )
    per_frequency_mean = np.mean(np.asarray(y), axis=(1, 3))

    assert per_frequency_mean.shape == (2, 3)
    assert not np.allclose(per_frequency_mean[:, 0], per_frequency_mean[:, 1])


def test_device_spectrogram_stage_maps_rows_deterministically():
    batch_size = 3
    features = jnp.ones((batch_size, 12, 8), dtype=jnp.float32)
    mask = jnp.asarray([True] * batch_size, dtype=jnp.bool_)
    batch = {
        FEATURES: features,
        LABEL: jnp.arange(batch_size, dtype=jnp.int32),
        "padding_mask": mask,
        METADATA: {"sample_id": jnp.arange(batch_size, dtype=jnp.int32)},
    }
    stage = DeviceStage(
        (
            FrequencyMaskOp(
                max_width=6,
                fill_value="zero",
                layout="tf",
            ),
        )
    )
    key = jax.random.key(41)

    first = jax.jit(stage)(batch, key)
    second = jax.jit(stage)(batch, key)

    np.testing.assert_array_equal(
        np.asarray(first[FEATURES]), np.asarray(second[FEATURES])
    )
    np.testing.assert_array_equal(np.asarray(first[LABEL]), np.asarray(batch[LABEL]))
    np.testing.assert_array_equal(
        np.asarray(first[METADATA]["sample_id"]),
        np.asarray(batch[METADATA]["sample_id"]),
    )
    assert np.any(np.asarray(first[FEATURES]) != np.asarray(features))
    assert not np.array_equal(
        np.asarray(first[FEATURES][0]), np.asarray(first[FEATURES][1])
    )
    assert_device_stage_different_key_changes_output(stage, batch, seed=41)


def test_device_stage_folds_numpy_int64_record_indices_like_jit():
    # Eager calls split 64-bit NumPy record indices on the host; jit sees int32 arrays.
    batch = {
        FEATURES: np.ones((2, 12, 8), dtype=np.float32),
        "epoch": np.int32(1),
        "global_record_index": np.asarray([3, 7], dtype=np.int64),
    }
    stage = DeviceStage((FrequencyMaskOp(max_width=6, fill_value="zero", layout="tf"),))
    key = jax.random.key(43)

    eager = stage(batch, key)
    jitted = jax.jit(stage)(batch, key)

    np.testing.assert_array_equal(
        np.asarray(eager[FEATURES]), np.asarray(jitted[FEATURES])
    )


def test_device_spectrogram_stage_preserves_padded_rows():
    features = jnp.ones((3, 12, 8), dtype=jnp.float32)
    batch = {
        FEATURES: features,
        "padding_mask": jnp.asarray([True, True, False], dtype=jnp.bool_),
    }
    stage = DeviceStage(
        (
            SpecAugment(
                freq_mask_max_width=6,
                time_mask_max_width=6,
                fill_value="zero",
                layout="tf",
            ),
        )
    )

    out = jax.jit(stage)(batch, jax.random.key(19))

    # Padded row (index 2) remains completely unmodified.
    np.testing.assert_array_equal(np.asarray(out[FEATURES][2]), np.asarray(features[2]))


@pytest.mark.parametrize(
    ("layout", "shape"),
    [
        ("tf", (2, 12, 8)),
        ("tfc", (2, 12, 8, 1)),
        ("cft", (2, 1, 8, 12)),
    ],
)
def test_device_spectrogram_stage_supports_layouts(layout, shape):
    batch = {FEATURES: jnp.ones(shape, dtype=jnp.float32)}
    stage = DeviceStage((TimeMaskOp(max_width=4, fill_value="zero", layout=layout),))

    result = jax.jit(stage)(batch, jax.random.key(17))

    assert result[FEATURES].shape == shape


def test_device_spectrogram_stage_rejects_incompatible_layout():
    with pytest.raises(ValueError, match="layout"):
        SpecAugment(freq_mask_max_width=2, layout="bctf")  # type: ignore[arg-type]


def test_device_patchout_preserves_metadata_and_records_per_row_debug_data():
    batch = {
        FEATURES: jnp.ones((3, 1, 8, 12), dtype=jnp.float32),
        METADATA: {"sample_id": jnp.asarray([10, 20, 30], dtype=jnp.int32)},
    }
    stage = DeviceStage(
        (
            Patchout(
                structured_frequency=2,
                structured_time=3,
                layout="cft",
                debug=True,
            ),
        )
    )

    result = jax.jit(stage)(batch, jax.random.key(29))

    assert result[FEATURES].shape == (3, 1, 6, 9)
    np.testing.assert_array_equal(
        np.asarray(result[METADATA]["sample_id"]),
        np.asarray(batch[METADATA]["sample_id"]),
    )
    assert result[METADATA]["patchout"]["structured_frequency"].shape == (3, 2)
    assert result[METADATA]["patchout"]["structured_time"].shape == (3, 3)


@pytest.mark.parametrize(
    ("layout", "shape", "with_patchout"),
    [
        ("tf", (3, 12, 8), False),
        ("cft", (3, 1, 8, 12), True),
    ],
)
def test_device_stage_composes_spec_and_batch_ops_under_jit(
    layout, shape, with_patchout
):
    feature_key = "custom_features"
    ops = [
        TimeMaskOp(
            max_width=5,
            fill_value="zero",
            feature_key=feature_key,
            layout=layout,
        )
    ]
    if with_patchout:
        ops.append(
            Patchout(
                structured_time=2,
                structured_frequency=1,
                feature_key=feature_key,
                layout=layout,
            )
        )
    ops.append(
        AudioMixup(
            alpha=0.4,
            prob=1.0,
            label_mode="single_label",
            num_classes=3,
            input_key=feature_key,
            mixing_scope="global",
        )
    )
    stage = DeviceStage(tuple(ops))
    batch = {
        feature_key: jnp.arange(int(np.prod(shape)), dtype=jnp.float32).reshape(shape),
        "waveform": jnp.arange(3 * 64, dtype=jnp.float32).reshape((3, 64, 1)),
        LABEL: jnp.asarray([0, 2, 1], dtype=jnp.int32),
        METADATA: {
            "sample_id": jnp.asarray([1, 2, 3], dtype=jnp.int32),
            "nested": {"weight": jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float32)},
        },
    }
    key = jax.random.key(31)

    eager = stage(batch, key)
    jit_stage = jax.jit(stage)
    jitted = jit_stage(batch, key)
    jitted_repeat = jit_stage(batch, key)

    np.testing.assert_array_equal(
        np.asarray(jitted[feature_key]), np.asarray(jitted_repeat[feature_key])
    )
    np.testing.assert_allclose(
        np.asarray(jitted[feature_key]),
        np.asarray(eager[feature_key]),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(jitted[LABEL]), np.asarray(eager[LABEL]), rtol=1e-5, atol=1e-5
    )
    assert jitted[LABEL].shape == (3, 3)
    np.testing.assert_array_equal(
        np.asarray(jitted[METADATA]["nested"]["weight"]),
        np.asarray(batch[METADATA]["nested"]["weight"]),
    )


@pytest.mark.parametrize(
    "op",
    [
        SpecAugment(freq_mask_max_width=4, time_mask_max_width=4, prob=0.0),
        FrequencyMaskOp(max_width=4, prob=0.0),
        TimeMaskOp(max_width=4, prob=0.0),
        SpectrogramTimeRollOp(max_shift=4, prob=0.0),
        MelBinShiftOp(max_bins=4, prob=0.0),
        TimeFrequencyErasingOp(max_time_width=4, max_freq_width=4, prob=0.0),
        RandomEQOp(num_bands=2, prob=0.0),
    ],
)
def test_spectrogram_ops_prob_zero_are_non_stochastic_noops(op):
    assert op.is_stochastic is False
    stage = DeviceStage((op,))
    assert stage.is_stochastic is False

    batch = {FEATURES: jnp.arange(2 * 6 * 8, dtype=jnp.float32).reshape((2, 6, 8))}
    out = stage(batch)
    np.testing.assert_array_equal(
        np.asarray(out[FEATURES]), np.asarray(batch[FEATURES])
    )
