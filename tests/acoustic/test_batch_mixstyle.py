import jax
import jax.numpy as jnp
import numpy as np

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
    audio_batch_mixstyle,
)
from xylax.acoustic.device.pipelines import build_acoustic_device_stage
from xylax.acoustic.schema import FEATURES, LABEL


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
