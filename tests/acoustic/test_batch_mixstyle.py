import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np

from justdata.acoustic.configs import (
    AudioPreset,
    AudioPreprocessConfig,
    FrontendConfig,
    LabelTransformConfig,
    MelConfig,
    STFTConfig,
    SegmentStrategyConfig,
)
from justdata.acoustic.device.augment.batch import (
    AudioMixup,
    BatchMixStyle,
    audio_batch_mixstyle,
)
from justdata.acoustic.device.pipelines import build_acoustic_device_stage
from justdata.acoustic.schema import FEATURES, LABEL


_FORBIDDEN_COLLECTIVES = (
    "all-gather",
    "all-reduce",
    "collective-permute",
    "all-to-all",
)


def test_batch_mixstyle_preserves_labels():
    x = jnp.arange(3 * 4 * 5, dtype=jnp.float32).reshape((3, 4, 5))
    labels = jnp.asarray([0, 1, 2], dtype=jnp.int32)

    mixed_x, mixed_y = audio_batch_mixstyle(
        x,
        labels,
        key=jax.random.key(31),
        prob=1.0,
        mix="global",
        layout="btf",
    )

    assert mixed_x.shape == x.shape
    np.testing.assert_array_equal(np.asarray(mixed_y), np.asarray(labels))


def test_audio_text_mixup_disabled_by_default():
    preset = AudioPreset(
        name="unit_text_no_mixup",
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
            mel=MelConfig(n_mels=16, filterbank_impl="kaldi_compatible"),
        ),
        label_transform=LabelTransformConfig(mode="text"),
        layout="btf",
        train_augment={"batch": {"mixup": {"alpha": 1.0, "prob": 1.0}}},
    )

    stage = build_acoustic_device_stage(preset, mode="train")

    assert not any(isinstance(op, AudioMixup) for op in stage.ops)
    assert stage.is_stochastic is False

    batch = {
        "waveform": jnp.ones((2, 16000, 1), dtype=jnp.float32),
        LABEL: ["engine idling", "dog bark"],
    }
    first = stage(batch)
    second = stage(batch)
    np.testing.assert_array_equal(
        np.asarray(first[FEATURES]), np.asarray(second[FEATURES])
    )
    assert first[LABEL] == batch[LABEL]


def test_batch_mixstyle_respects_padding_mask_and_has_zero_collectives():
    devices = jax.devices()
    data_shards = 4 if len(devices) >= 4 else 2
    op = BatchMixStyle(
        alpha=0.4,
        prob=1.0,
        mix="frequency",
        layout="btf",
        mixing_scope="per_device",
        data_shards=data_shards,
    )
    batch = {
        FEATURES: jnp.arange(8 * 6 * 5, dtype=jnp.float32).reshape((8, 6, 5)),
        "padding_mask": jnp.asarray([True] * 7 + [False], dtype=jnp.bool_),
    }
    key = jax.random.key(32)

    if len(devices) >= 4:
        mesh = Mesh(np.asarray(devices[:4]), ("data",))
        sharding = NamedSharding(mesh, P("data"))
        batch_sharded = jax.device_put(batch, sharding)
        compiled = (
            jax.jit(op, in_shardings=(sharding, None), out_shardings=sharding)
            .lower(batch_sharded, key)
            .compile()
        )
        out = compiled(batch_sharded, key)
    else:
        compiled = jax.jit(op).lower(batch, key).compile()
        out = compiled(batch, key)

    hlo = compiled.as_text()
    for collective in _FORBIDDEN_COLLECTIVES:
        assert collective not in hlo
    assert np.all(np.isfinite(np.asarray(out[FEATURES])))
    # Padded row (index 7) self-pairs so its values stay unchanged.
    np.testing.assert_allclose(
        np.asarray(out[FEATURES][7]), np.asarray(batch[FEATURES][7]), atol=1e-5
    )
