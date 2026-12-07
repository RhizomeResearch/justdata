"""Seed determinism contracts for v2 HostTransform (PCG64) and DeviceStage (JAX PRNG)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from augmentation_harness import (
    assert_device_stage_different_key_changes_output,
    assert_device_stage_same_key_same_output,
    assert_host_transform_different_rng_changes_output,
    assert_host_transform_same_rng_same_output,
)
from justdata.jax.stages import DeviceStage
from justdata.vision.device.masking import IBOTBlockMaskOp
from justdata.vision.device.mixing import MixupCutMixOp, RandomErasingOp
from justdata.vision.device.photometric import ColorJitterOp, DINOv2PhotometricOp
from justdata.vision.host.auto_augment import (
    RandAugment,
    TrivialAugment,
    TrivialAugmentWide,
)
from justdata.vision.host.crops import (
    ClassificationCropTransform,
    DINOv2MultiCropTransform,
)


def _v2_sample() -> dict:
    rng = np.random.default_rng(0)
    return {
        "image": rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8),
        "label": np.int64(1),
    }


def _v2_float_batch() -> dict:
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
def test_v2_host_vision_transforms_seed_contract(transform: str) -> None:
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
        "ibot_masking",
    ],
)
def test_v2_device_vision_ops_seed_contract(kind: str) -> None:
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
    elif kind == "dinov2_photometric":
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
    else:
        stage = DeviceStage((IBOTBlockMaskOp(grid_size=(8, 8)),))
        batch = {
            "global_crops": jnp.zeros((4, 2, 3, 32, 32), dtype=jnp.float32),
            "padding_mask": jnp.asarray([True, True, True, True], dtype=jnp.bool_),
            "global_record_index": jnp.asarray([0, 1, 2, 3], dtype=jnp.int32),
            "epoch": jnp.asarray(0, dtype=jnp.int32),
            "view": jnp.asarray(0, dtype=jnp.int32),
            "batch_index": jnp.asarray(0, dtype=jnp.int32),
        }

    assert stage.is_stochastic is True
    assert_device_stage_same_key_same_output(stage, batch)
    assert_device_stage_different_key_changes_output(stage, batch)
