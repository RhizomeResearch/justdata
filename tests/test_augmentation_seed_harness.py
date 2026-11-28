import numpy as np
import pytest
import tensorflow as tf

from augmentation_harness import (
    assert_different_seed_can_change_output,
    assert_same_seed_same_output,
)
from justdata.vision.augmentations.auto import (
    rand_augment,
    trivial_augment,
    trivial_augment_wide,
)
from justdata.vision.augmentations.color import color_jitter
from justdata.vision.augmentations.mixing import mixup_cutmix, random_erasing


def _image() -> tf.Tensor:
    rng = np.random.default_rng(0)
    return tf.constant(rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8))


def _batch() -> tf.Tensor:
    values = tf.reshape(tf.range(4 * 16 * 16 * 3, dtype=tf.float32), [4, 16, 16, 3])
    return values / tf.reduce_max(values)


def _labels() -> tf.Tensor:
    return tf.constant([0, 1, 2, 3], dtype=tf.int64)


def _check_seed_contract(augment, input_value):
    """Vision augmentations take no training flag; the harness always trains."""

    def transform(value, seed, is_training):
        del is_training
        return augment(value, seed)

    assert_same_seed_same_output(transform, input_value)
    assert_different_seed_can_change_output(transform, input_value)


@pytest.mark.parametrize(
    ("policy", "kwargs"),
    [
        (rand_augment, {"num_layers": 2, "magnitude": 12.0}),
        (trivial_augment, {}),
        (trivial_augment_wide, {}),
    ],
    ids=["rand_augment", "trivial_augment", "trivial_augment_wide"],
)
def test_automatic_policy_seed_contract(policy, kwargs):
    _check_seed_contract(
        lambda image, seed: policy(image, seed=seed, **kwargs), _image()
    )


def test_color_jitter_seed_contract():
    _check_seed_contract(
        lambda image, seed: color_jitter(
            image,
            seed=seed,
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1,
            p=1.0,
            p_grayscale=0.0,
        ),
        _image(),
    )


def test_random_erasing_seed_contract():
    _check_seed_contract(
        lambda images, seed: random_erasing(
            images,
            seed=seed,
            p=1.0,
            scale=(0.1, 0.2),
            ratio=(0.75, 1.33),
            replace=-1.0,
        ),
        _batch(),
    )


@pytest.mark.parametrize(
    ("mixup_alpha", "cutmix_alpha"), [(0.8, 0.0), (0.0, 1.0)], ids=["mixup", "cutmix"]
)
def test_mixing_seed_contract(mixup_alpha, cutmix_alpha):
    _check_seed_contract(
        lambda value, seed: mixup_cutmix(
            *value,
            seed=seed,
            num_classes=4,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            prob=1.0,
            label_smoothing=0.0,
        ),
        (_batch(), _labels()),
    )


# ---------------------------------------------------------------------------
# v2.0 HostTransform (PCG64) & DeviceStage (coordinate-folded JAX PRNG) tests
# ---------------------------------------------------------------------------


def _v2_sample() -> dict:
    rng = np.random.default_rng(0)
    return {
        "image": rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8),
        "label": np.int64(1),
    }


def _v2_float_batch() -> dict:
    import jax.numpy as jnp

    rng = np.random.default_rng(1)
    images = rng.uniform(0.0, 1.0, size=(4, 16, 16, 3)).astype(np.float32)
    return {
        "image": jnp.asarray(images),
        "label": jnp.asarray([0, 1, 2, 3], dtype=jnp.int32),
        "padding_mask": jnp.asarray([True, True, True, True], dtype=jnp.bool_),
        "global_record_index": jnp.asarray([0, 1, 2, 3], dtype=jnp.int32),
        "epoch": jnp.asarray(0, dtype=jnp.int32),
        "view": jnp.asarray(0, dtype=jnp.int32),
        "batch_index": jnp.asarray(0, dtype=jnp.int32),
    }


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param("rand_augment", id="v2-host-rand-augment"),
        pytest.param("trivial_augment", id="v2-host-trivial-augment"),
        pytest.param("trivial_augment_wide", id="v2-host-trivial-augment-wide"),
        pytest.param("crop_rrc", id="v2-host-random-resized-crop"),
        pytest.param("crop_dinov2", id="v2-host-dinov2-multicrop"),
    ],
)
def test_v2_host_vision_transforms_seed_contract(transform: str):
    from augmentation_harness import (
        assert_host_transform_different_rng_changes_output,
        assert_host_transform_same_rng_same_output,
    )
    from justdata.vision.host.auto_augment import (
        RandAugment,
        TrivialAugment,
        TrivialAugmentWide,
    )
    from justdata.vision.host.crops import (
        ClassificationCropTransform,
        DINOv2MultiCropTransform,
    )

    ops = {
        "rand_augment": RandAugment(num_layers=2, magnitude=12.0),
        "trivial_augment": TrivialAugment(wide=False),
        "trivial_augment_wide": TrivialAugmentWide(),
        "crop_rrc": ClassificationCropTransform(
            image_size=32, crop_type="random_resized"
        ),
        "crop_dinov2": DINOv2MultiCropTransform(
            global_crop_size=32, local_crop_size=16, n_global_crops=2, n_local_crops=2
        ),
    }
    op = ops[transform]
    sample = _v2_sample()
    assert op.is_stochastic is True
    assert_host_transform_same_rng_same_output(op, sample)
    assert_host_transform_different_rng_changes_output(op, sample)


@pytest.mark.parametrize(
    "kind",
    [
        "color_jitter",
        "random_erasing",
        "mixup",
        "cutmix",
        "dinov2_photometric",
    ],
)
def test_v2_device_vision_ops_seed_contract(kind: str):
    import jax.numpy as jnp

    from augmentation_harness import (
        assert_device_stage_different_key_changes_output,
        assert_device_stage_same_key_same_output,
    )
    from justdata.jax.stages import DeviceStage
    from justdata.vision.device.mixing import MixupCutMixOp, RandomErasingOp
    from justdata.vision.device.photometric import ColorJitterOp, DINOv2PhotometricOp

    if kind == "color_jitter":
        stage = DeviceStage(
            (
                ColorJitterOp(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.4,
                    hue=0.1,
                    probability=1.0,
                ),
            )
        )
        batch = _v2_float_batch()
    elif kind == "random_erasing":
        stage = DeviceStage((RandomErasingOp(prob=1.0, replace=-1.0),))
        batch = _v2_float_batch()
    elif kind == "mixup":
        stage = DeviceStage(
            (
                MixupCutMixOp(
                    mixup_alpha=0.8,
                    cutmix_alpha=0.0,
                    mix_prob=1.0,
                    num_classes=4,
                ),
            )
        )
        batch = _v2_float_batch()
    elif kind == "cutmix":
        stage = DeviceStage(
            (
                MixupCutMixOp(
                    mixup_alpha=0.0,
                    cutmix_alpha=1.0,
                    mix_prob=1.0,
                    num_classes=4,
                ),
            )
        )
        batch = _v2_float_batch()
    else:
        rng = np.random.default_rng(2)
        stage = DeviceStage((DINOv2PhotometricOp(),))
        batch = {
            "global_crops": jnp.asarray(
                rng.uniform(0.0, 1.0, size=(2, 2, 16, 16, 3)).astype(np.float32)
            ),
            "local_crops": jnp.asarray(
                rng.uniform(0.0, 1.0, size=(2, 2, 12, 12, 3)).astype(np.float32)
            ),
            "padding_mask": jnp.asarray([True, True], dtype=jnp.bool_),
            "global_record_index": jnp.asarray([0, 1], dtype=jnp.int32),
            "epoch": jnp.asarray(0, dtype=jnp.int32),
            "view": jnp.asarray(0, dtype=jnp.int32),
            "batch_index": jnp.asarray(0, dtype=jnp.int32),
        }

    assert stage.is_stochastic is True
    assert_device_stage_same_key_same_output(stage, batch)
    assert_device_stage_different_key_changes_output(stage, batch)
