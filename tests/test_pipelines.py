"""Preset pipelines from the augmentation recipe document, run end to end.

Preset values themselves are pinned in test_vision_preset_contracts.py.
"""

import numpy as np
import pytest
import tensorflow as tf

from justdata.core.registry import get_pipeline
from justdata.vision.augmentations import geometric
from justdata.vision.augmentations.auto import RAND_AUGMENT_OPS, rand_augment
from justdata.vision.augmentations.color import color_jitter
from justdata.vision.augmentations.composed import (
    create_global_crops,
    create_local_crops,
)
from justdata.vision.augmentations.registry import (
    get_augment_strategy,
    get_crop_strategy,
    get_crop_strategy_metadata,
    register_augment_strategy,
)
from justdata.vision.presets import get_dataset_presets
from justdata.vision.tasks.classification import (
    make_augmentations,
    make_late_augmentations,
    make_postprocessing,
    make_preprocessing,
)


@pytest.mark.parametrize(
    "strategy", ["rand_augment", "trivial_augment", "trivial_augment_wide"]
)
def test_excluding_operations_outside_fixed_pool_has_no_effect(
    strategy, cifar_image, seed
):
    augment = get_augment_strategy(strategy)
    expected = augment(cifar_image, seed)
    actual = augment(
        cifar_image,
        seed,
        exclude_ops=["Invert", "Cutout", "SolarizeAdd", "Grayscale"],
    )
    np.testing.assert_array_equal(actual, expected)


def test_randaugment_cutout_constant_remains_a_compatibility_noop(cifar_image, seed):
    expected = rand_augment(cifar_image, seed, cutout_const=0.0)
    actual = rand_augment(cifar_image, seed, cutout_const=1000.0)
    np.testing.assert_array_equal(actual, expected)


@pytest.fixture
def imagenet_image():
    """Simulated 480x640x3 uint8 image (larger than 224, like real ImageNet)."""
    np.random.seed(0)
    return tf.constant(np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8))


@pytest.fixture
def cifar_image():
    """32x32x3 uint8 image."""
    np.random.seed(0)
    return tf.constant(np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8))


@pytest.fixture
def cifar_sample(cifar_image):
    return {"image": cifar_image, "label": tf.constant(3, dtype=tf.int64)}


@pytest.fixture
def imagenet_sample(imagenet_image):
    return {"image": imagenet_image, "label": tf.constant(5, dtype=tf.int64)}


# Supervised Training


class TestAutoAugmentStrategies:
    """RandAugment, TrivialAugment, and TrivialAugmentWide contract tests."""

    @pytest.mark.parametrize(
        ("strategy", "image_fixture", "kwargs"),
        [
            ("rand_augment", "cifar_image", {}),
            ("rand_augment", "cifar_image", {"num_layers": 2, "magnitude": 9.0}),
            ("rand_augment", "cifar_image", {"num_layers": 3, "magnitude": 12.0}),
            ("trivial_augment", "cifar_image", {}),
            ("trivial_augment", "cifar_image", {"translate_const": 14.0}),
            # TA-Wide uses a fixed 32 px translate, not an image-proportional one.
            ("trivial_augment_wide", "cifar_image", {}),
            ("trivial_augment_wide", "imagenet_image", {}),
        ],
        ids=[
            "ra-default",
            "ra-n2-m9",
            "ra-n3-m12",
            "ta-default",
            "ta-cifar-translate",
            "taw-cifar",
            "taw-imagenet",
        ],
    )
    def test_policy_preserves_shape_and_uint8(
        self, request, seed, strategy, image_fixture, kwargs
    ):
        image = request.getfixturevalue(image_fixture)
        result = get_augment_strategy(strategy)(image, seed=seed, **kwargs)
        assert result.shape == image.shape
        assert result.dtype == tf.uint8

    @pytest.mark.parametrize(
        "operation",
        ["Rotate", "TranslateX", "TranslateY", "ShearX", "ShearY"],
    )
    def test_randaugment_geometric_ops_use_constant_fill(self, operation):
        image = tf.fill((15, 15, 3), tf.constant(7, dtype=tf.uint8))
        exclude_ops = [op for op in RAND_AUGMENT_OPS if op != operation]

        result = rand_augment(
            image,
            seed=tf.constant([3, 5]),
            num_layers=1,
            magnitude=30.0,
            translate_const=4,
            exclude_ops=exclude_ops,
        )

        assert result.shape == image.shape
        assert result.dtype == image.dtype
        np.testing.assert_array_equal(np.unique(result.numpy()), [7, 128])

    def test_ra_14_op_pool(self):
        """Default RA pool is the strict 14-op RA space (no Invert/Cutout/SolarizeAdd)."""
        ra_14_ops = {
            "Identity",
            "AutoContrast",
            "Equalize",
            "Rotate",
            "TranslateX",
            "TranslateY",
            "ShearX",
            "ShearY",
            "Brightness",
            "Color",
            "Contrast",
            "Sharpness",
            "Posterize",
            "Solarize",
        }
        assert set(RAND_AUGMENT_OPS) == ra_14_ops
        assert {"Invert", "Cutout", "SolarizeAdd", "Grayscale"}.isdisjoint(ra_14_ops)


class TestCIFARTrainingPipeline:
    """CIFAR-10/100: RandomCrop(32, padding=4, zeros) -> HFlip -> TrivialAugment."""

    def test_cifar_full_sl_pipeline(self, cifar_sample, seed):
        presets = get_dataset_presets("cifar10")
        aug = make_augmentations(**presets["aug_kwargs"])
        result = aug(cifar_sample, seed=seed)
        assert result["image"].shape == (32, 32, 3)
        assert "label" in result

    def test_cifar_late_augmentations(self, seed):
        presets = get_dataset_presets("cifar10")
        laug = make_late_augmentations(**presets["laug_kwargs"])

        # Late aug runs after postprocessing, so images are float32
        np.random.seed(0)
        images = tf.constant(np.random.rand(4, 32, 32, 3).astype(np.float32))
        labels = tf.constant([0, 1, 2, 3], dtype=tf.int64)
        batch = {"image": images, "label": labels}

        result = laug(batch, num_classes=10, seed=seed)
        assert result["image"].dtype == tf.float32
        # mixup/cutmix produces soft labels
        assert result["label"].shape == (4, 10)


class TestImageNetModernTrainingPipeline:
    """ViT/ConvNeXt: RandomResizedCrop(224, bicubic) -> HFlip -> RandAugment(n=2, m=9)."""

    def test_imagenet_full_sl_pipeline(self, imagenet_sample, seed):
        presets = get_dataset_presets("imagenet")
        preproc = make_preprocessing()
        aug = make_augmentations(**presets["aug_kwargs"])

        sample = preproc(imagenet_sample)
        result = aug(sample, seed=seed)
        assert result["image"].shape == (224, 224, 3)


class TestRandomResizedHVFlip:
    def test_strategy_metadata_declares_image_only_crop(self):
        metadata = get_crop_strategy_metadata("random_resized_hvflip")
        assert metadata.name == "random_resized_hvflip"
        assert metadata.domain == "image"
        assert metadata.is_training_only is True
        assert metadata.requires_labels is False

    def test_crop_specific_scale_and_ratio_are_forwarded(
        self,
        monkeypatch,
        cifar_image,
        seed,
    ):
        captured = {}

        def capture_crop(
            image,
            size,
            seed,
            scale,
            ratio,
            interpolation,
        ):
            captured.update(
                {
                    "size": size,
                    "seed": seed,
                    "scale": scale,
                    "ratio": ratio,
                    "interpolation": interpolation,
                }
            )
            return tf.image.resize(image, [size, size])

        monkeypatch.setattr(geometric, "random_resized_crop", capture_crop)
        crop = get_crop_strategy("random_resized_hvflip")
        result = crop(
            cifar_image,
            size=16,
            seed=seed,
            scale=(0.85, 1.0),
            ratio=(0.9, 1.1),
            interpolation="bicubic",
            horizontal_flip_probability=0.0,
            vertical_flip_probability=0.0,
        )

        assert result.shape == (16, 16, 3)
        assert captured["size"] == 16
        assert captured["scale"] == (0.85, 1.0)
        assert captured["ratio"] == (0.9, 1.1)
        assert captured["interpolation"] == "bicubic"
        assert captured["seed"].shape == (2,)

    @pytest.mark.parametrize(
        (
            "horizontal_probability",
            "vertical_probability",
            "expected_transform",
        ),
        [
            (0.0, 0.0, lambda image: image),
            (1.0, 0.0, tf.image.flip_left_right),
            (0.0, 1.0, tf.image.flip_up_down),
            (
                1.0,
                1.0,
                lambda image: tf.image.flip_up_down(tf.image.flip_left_right(image)),
            ),
        ],
    )
    def test_flip_probabilities_are_independent_and_forceable(
        self,
        monkeypatch,
        seed,
        horizontal_probability,
        vertical_probability,
        expected_transform,
    ):
        image = tf.reshape(tf.range(2 * 3 * 3), [2, 3, 3])
        monkeypatch.setattr(
            geometric,
            "random_resized_crop",
            lambda image, **_kwargs: image,
        )
        crop = get_crop_strategy("random_resized_hvflip")
        result = crop(
            image,
            size=(2, 3),
            seed=seed,
            horizontal_flip_probability=horizontal_probability,
            vertical_flip_probability=vertical_probability,
        )
        np.testing.assert_array_equal(
            result.numpy(),
            expected_transform(image).numpy(),
        )

    def test_fmow_m1_mapping_builds_and_is_seed_deterministic(
        self,
        imagenet_sample,
        seed,
    ):
        augmentation = make_augmentations(
            image_size=224,
            crop_type="random_resized_hvflip",
            interpolation="bicubic",
            crop_kwargs={
                "scale": (0.85, 1.0),
                "ratio": (0.90, 1.10),
                "horizontal_flip_probability": 0.5,
                "vertical_flip_probability": 0.5,
            },
            augment_type="none",
        )
        sample = {
            **imagenet_sample,
            "metadata": {"wilds_index": tf.constant(7, dtype=tf.int64)},
        }
        first = augmentation(sample, seed=seed)
        second = augmentation(sample, seed=seed)

        assert first["image"].shape == (224, 224, 3)
        np.testing.assert_array_equal(
            first["image"].numpy(),
            second["image"].numpy(),
        )
        assert first["label"].numpy() == imagenet_sample["label"].numpy()
        assert first["metadata"]["wilds_index"].numpy() == 7

    def test_augment_strategy_receives_seed_by_keyword(self, imagenet_sample, seed):
        name = "test_keyword_only_seed_augment"

        @register_augment_strategy(name)
        def keyword_only_seed(image, *, seed, **kwargs):
            return image

        augmentation = make_augmentations(image_size=224, augment_type=name)

        assert augmentation(imagenet_sample, seed=seed)["image"].shape == (224, 224, 3)

    def test_crop_kwargs_reject_legacy_top_level_key_conflicts(self):
        with pytest.raises(ValueError, match="interpolation"):
            make_augmentations(
                image_size=224,
                crop_type="random_resized_hvflip",
                interpolation="bicubic",
                crop_kwargs={"interpolation": "nearest"},
            )

    def test_existing_presets_do_not_gain_crop_kwargs(self):
        for name in (
            "cifar10",
            "imagenet",
            "imagenet_resnet",
            "wilds:fmow",
            "wilds:fmow_strong",
        ):
            assert "crop_kwargs" not in get_dataset_presets(name)["aug_kwargs"]


class TestWILDSCropStrategies:
    def test_wilds_crop_strategies_preserve_expected_shapes(self, imagenet_image, seed):
        hflip = get_crop_strategy("random_hflip")
        first = hflip(imagenet_image, size=224, seed=seed)
        second = hflip(imagenet_image, size=224, seed=seed)
        assert first.shape == imagenet_image.shape
        np.testing.assert_array_equal(first.numpy(), second.numpy())

        resize_hflip = get_crop_strategy("resize_random_hflip")
        resized = resize_hflip(imagenet_image, size=224, seed=seed)
        assert resized.shape == (224, 224, 3)

        rot_hflip = get_crop_strategy("random_rot90_hflip")
        square = imagenet_image[:224, :224]
        rotated = rot_hflip(square, size=224, seed=seed)
        assert rotated.shape == (224, 224, 3)


class TestImageNetLegacyTrainingPipeline:
    """ResNet legacy: RandomResizedCrop(224) -> HFlip -> ColorJitter(0.4,0.4,0.4,0.1)."""

    def test_resnet_full_sl_pipeline(self, imagenet_sample, seed):
        presets = get_dataset_presets("imagenet_resnet")
        preproc = make_preprocessing()
        aug = make_augmentations(**presets["aug_kwargs"])

        sample = preproc(imagenet_sample)
        result = aug(sample, seed=seed)
        assert result["image"].shape == (224, 224, 3)


class TestColorJitterIndependence:
    """color_jitter applies jitter with probability p, then grayscale independently."""

    def test_p_zero_skips_jitter(self, cifar_image, seed):
        result = color_jitter(
            cifar_image,
            seed=seed,
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1,
            p=0.0,
            p_grayscale=0.0,
        )
        # With p=0 and p_grayscale=0, image should be unchanged
        np.testing.assert_array_equal(result.numpy(), cifar_image.numpy())

    def test_zero_magnitudes_are_noops_for_float_images(self, seed):
        image = tf.reshape(tf.linspace(0.0, 255.0, 4 * 4 * 3), [4, 4, 3])

        result = color_jitter(
            image,
            seed=seed,
            brightness=0.0,
            contrast=0.0,
            saturation=0.0,
            hue=0.0,
            p=1.0,
            p_grayscale=0.0,
        )

        assert result.dtype == image.dtype
        np.testing.assert_allclose(result.numpy(), image.numpy())

    def test_brightness_matches_uint8_and_float_255_inputs(self):
        seed = tf.constant([11, 17], dtype=tf.int32)
        image_uint8 = tf.ones((8, 8, 3), dtype=tf.uint8) * 128
        image_float = tf.cast(image_uint8, tf.float32)

        kwargs = {
            "brightness": 0.4,
            "contrast": 0.0,
            "saturation": 0.0,
            "hue": 0.0,
            "p": 1.0,
            "p_grayscale": 0.0,
        }
        out_uint8 = color_jitter(image_uint8, seed=seed, **kwargs)
        out_float = color_jitter(image_float, seed=seed, **kwargs)

        assert out_uint8.dtype == tf.uint8
        assert out_float.dtype == tf.float32
        np.testing.assert_allclose(
            out_float.numpy(), tf.cast(out_uint8, tf.float32).numpy()
        )

    def test_brightness_on_float_255_is_not_pixel_delta_noop(self):
        seed = tf.constant([11, 17], dtype=tf.int32)
        image = tf.ones((8, 8, 3), dtype=tf.float32) * 128.0

        result = color_jitter(
            image,
            seed=seed,
            brightness=0.4,
            contrast=0.0,
            saturation=0.0,
            hue=0.0,
            p=1.0,
            p_grayscale=0.0,
        )

        mean_delta = tf.reduce_mean(tf.abs(result - image))
        assert float(mean_delta) > 1.0

    def test_grayscale_independent_of_jitter(self, cifar_image, seed):
        """p_grayscale should work even when p=0 (no jitter)."""
        result = color_jitter(
            cifar_image,
            seed=seed,
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1,
            p=0.0,
            p_grayscale=1.0,
        )
        # With p=0 (no jitter) and p_grayscale=1.0, all channels should be equal
        r, g, b = result[:, :, 0], result[:, :, 1], result[:, :, 2]
        np.testing.assert_array_equal(r.numpy(), g.numpy())
        np.testing.assert_array_equal(g.numpy(), b.numpy())


# Validation Pipelines


class TestCIFARValidation:
    """CIFAR validation: no resize, no crop, just normalize."""

    def test_cifar_val_pipeline(self, cifar_sample):
        presets = get_dataset_presets("cifar10")
        postproc = make_postprocessing(**presets["postproc_kwargs"], is_training=False)
        result = postproc(cifar_sample)
        # Should stay 32x32 (CHW after permute)
        assert result["image"].shape[1] == 32
        assert result["image"].shape[2] == 32


class TestImageNetValidation:
    """ImageNet validation: Resize(256) -> CenterCrop(224) -> Normalize."""

    def test_default_val_resize_auto_resolves_to_256(self):
        """The default val_resize_size='auto' resolves to int(224 / 0.875)."""
        resolved = get_pipeline(dataset="imagenet").resolve_config(False)
        geometry = resolved["stages"]["postprocess"]["geometry"]
        assert geometry["validation_resize_size"] == 256

    def test_imagenet_val_pipeline_shape(self, imagenet_sample):
        preproc = make_preprocessing()
        postproc = make_postprocessing(
            image_size=224,
            is_training=False,
            normalization_params=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        )
        sample = preproc(imagenet_sample)
        result = postproc(sample)
        # CHW output: (3, 224, 224)
        assert result["image"].shape == (3, 224, 224)
        assert result["image"].dtype == tf.float32


class TestFixResValidation:
    """RSB A3 FixRes: train 160, validate 224 with resize to 236."""

    def test_a3_val_pipeline_shape(self, imagenet_sample):
        presets = get_dataset_presets("imagenet_a3")
        preproc = make_preprocessing()
        postproc = make_postprocessing(**presets["postproc_kwargs"], is_training=False)
        sample = preproc(imagenet_sample)
        result = postproc(sample)
        # CHW output: (3, 224, 224)
        assert result["image"].shape == (3, 224, 224)


# RSB Recipes


class TestRSBRecipes:
    """RSB A1 and A3 presets run through the complete training stages."""

    def test_a1_full_pipeline_runs(self, imagenet_sample, seed):
        presets = get_dataset_presets("imagenet_a1")
        preproc = make_preprocessing()
        aug = make_augmentations(**presets["aug_kwargs"])
        laug = make_late_augmentations(**presets["laug_kwargs"])

        sample = preproc(imagenet_sample)
        sample = aug(sample, seed=seed)
        postproc = make_postprocessing(**presets["postproc_kwargs"], is_training=True)
        sample = postproc(sample)

        # Batch for late aug
        batch = {k: tf.expand_dims(v, 0) for k, v in sample.items()}
        result = laug(batch, num_classes=1000, seed=seed)
        assert result["image"].dtype == tf.float32

    def test_a3_train_resolution(self, imagenet_sample, seed):
        presets = get_dataset_presets("imagenet_a3")
        preproc = make_preprocessing()
        aug = make_augmentations(**presets["aug_kwargs"])

        sample = preproc(imagenet_sample)
        result = aug(sample, seed=seed)
        # Train at 160x160
        assert result["image"].shape == (160, 160, 3)


# DINOv2 SSL


class TestDINOv2Pipeline:
    """DINOv2 self-supervised learning with asymmetric multi-crop."""

    def test_asymmetric_global_crops_run(self, imagenet_image, seed):
        """create_global_crops with per-crop blur/solarize probabilities."""
        crops = create_global_crops(
            imagenet_image,
            crops_number=2,
            size=224,
            scale=(0.32, 1.0),
            seed=seed,
            p_gaussian_blur=(1.0, 0.1),
            p_solarize=(0.0, 0.2),
        )
        assert crops.shape == (2, 224, 224, 3)

    def test_uniform_global_crops_still_work(self, imagenet_image, seed):
        """Scalar blur/solarize probabilities still work (backwards compat)."""
        crops = create_global_crops(
            imagenet_image,
            crops_number=2,
            size=224,
            scale=(0.32, 1.0),
            seed=seed,
            p_gaussian_blur=0.5,
            p_solarize=0.1,
        )
        assert crops.shape == (2, 224, 224, 3)

    def test_local_crops_with_solarize(self, imagenet_image, seed):
        """Local crops accept p_solarize parameter."""
        crops = create_local_crops(
            imagenet_image,
            crops_number=4,
            size=96,
            scale=(0.05, 0.32),
            seed=seed,
            p_gaussian_blur=0.5,
            p_solarize=0.0,
        )
        assert crops.shape == (4, 96, 96, 3)

    def test_dinov2_full_ssl_pipeline(self, imagenet_sample, seed):
        presets = get_dataset_presets("dinov2")
        preproc = make_preprocessing()
        aug = make_augmentations(**presets["aug_kwargs"])
        postproc = make_postprocessing(**presets["postproc_kwargs"], is_training=True)

        sample = preproc(imagenet_sample)
        sample = aug(sample, seed=seed)

        assert "global_crops" in sample
        assert "local_crops" in sample
        assert sample["global_crops"].shape == (2, 224, 224, 3)
        assert sample["local_crops"].shape == (8, 96, 96, 3)

        sample = postproc(sample)
        # After normalization + permute: (2, 3, 224, 224)
        assert sample["global_crops"].shape[1] == 3


# Full Pipeline via Registry


class TestRegistryIntegration:
    """Test pipelines via the registry system."""

    def test_classification_pipeline_for_cifar(self):
        preproc, aug, laug, postproc = get_pipeline(dataset="cifar10").build(
            is_training=True
        )

        np.random.seed(0)
        sample = {
            "image": tf.constant(
                np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
            ),
            "label": tf.constant(1, dtype=tf.int64),
        }
        seed = tf.constant([1, 2], dtype=tf.int32)

        sample = preproc(sample)
        sample = aug(sample, seed=seed)
        sample = postproc(sample, num_classes=10)

        # CIFAR training: 32x32 -> CHW (3, 32, 32)
        assert sample["image"].shape == (3, 32, 32)

    def test_classification_pipeline_for_imagenet_default(self):
        """Default ImageNet pipeline (modern/ViT)."""
        preproc, aug, laug, postproc = get_pipeline(dataset="imagenette").build(
            is_training=True
        )

        np.random.seed(0)
        sample = {
            "image": tf.constant(
                np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
            ),
            "label": tf.constant(0, dtype=tf.int64),
        }
        seed = tf.constant([1, 2], dtype=tf.int32)

        sample = preproc(sample)
        sample = aug(sample, seed=seed)
        assert sample["image"].shape == (224, 224, 3)


# ---------------------------------------------------------------------------
# v2.0 VisionClassificationSpec / VisionDINOv2Spec PipelinePlan, Caching,
# Determinism (num_workers=0 == num_workers=2), and Import Firewall Tests
# ---------------------------------------------------------------------------


def _v2_vision_source(num_examples: int = 8, *, height: int = 40, width: int = 48):
    from loader_harness import InMemoryRecordSource

    records = []
    for idx in range(num_examples):
        rng = np.random.default_rng(idx + 500)
        records.append(
            {
                "image": rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8),
                "label": np.int64(idx % 4),
                "metadata": {
                    "example_id": f"pipe-{idx:03d}",
                    "group_id": np.int32(idx % 2),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="v2-pipelines")


class TestV2VisionPipelines:
    def test_ra_ta_compile_into_host_augment_and_photometrics_into_device(self):
        from justdata.vision.device.mixing import MixupCutMixOp, RandomErasingOp
        from justdata.vision.device.normalize import (
            NormalizeImage,
            PermuteNHWCToNCHW,
            ScaleUint8ToFloat32,
        )
        from justdata.vision.device.photometric import (
            ColorJitterOp,
            DINOv2PhotometricOp,
        )
        from justdata.vision.host.auto_augment import RandAugment, TrivialAugment
        from justdata.vision.specs import VisionClassificationSpec, VisionDINOv2Spec

        # RandAugment compiles into HostStage.augment (never DeviceStage).
        ra_plan = (
            VisionClassificationSpec.from_preset("imagenet")
            .replace(num_classes=10)
            .compile("train")
        )
        assert any(isinstance(op, RandAugment) for op in ra_plan.host.augment)
        device_op_types = [type(op) for op in ra_plan.device.ops]
        assert ScaleUint8ToFloat32 in device_op_types
        assert NormalizeImage in device_op_types
        assert PermuteNHWCToNCHW in device_op_types
        assert RandomErasingOp in device_op_types
        assert MixupCutMixOp in device_op_types

        # TrivialAugmentWide compiles into HostStage.augment.
        ta_plan = (
            VisionClassificationSpec.from_preset("cifar")
            .replace(num_classes=10)
            .compile("train")
        )
        assert any(isinstance(op, TrivialAugment) for op in ta_plan.host.augment)

        # ColorJitter stays in DeviceStage.
        cj_plan = (
            VisionClassificationSpec.from_preset("imagenet_resnet")
            .replace(num_classes=10)
            .compile("train")
        )
        assert not any(
            isinstance(op, (RandAugment, TrivialAugment)) for op in cj_plan.host.augment
        )
        assert any(isinstance(op, ColorJitterOp) for op in cj_plan.device.ops)

        # DINOv2 photometrics (incl. 9x9 separable GaussianBlur) stay in DeviceStage.
        dino_plan = VisionDINOv2Spec.from_preset("dinov2").compile("train")
        assert any(isinstance(op, DINOv2PhotometricOp) for op in dino_plan.device.ops)

    @pytest.mark.parametrize(
        "crop_type",
        [
            "none",
            "random_resized",
            "random_resized_hvflip",
            "random_pad",
            "random_hflip",
            "resize_random_hflip",
            "random_rot90_hflip",
        ],
    )
    def test_all_seven_crop_types_run_end_to_end(self, crop_type: str):
        import justdata
        from justdata.core.specs import LoaderOptions, TopologySpec
        from justdata.vision.specs import VisionClassificationSpec

        source = _v2_vision_source(num_examples=4, height=40, width=48)
        spec = VisionClassificationSpec(
            image_size=32,
            crop_type=crop_type,
            padding=4 if crop_type == "random_pad" else 0,
            augment_type="none",
        )
        plan = spec.compile("train")
        assert plan.host.is_augment_stochastic is (crop_type != "none")
        bundle = justdata.load(
            source,
            None,
            spec,
            loader_options=LoaderOptions(
                global_batch_size=4, mode="train", seed=1, num_workers=0
            ),
            topology=TopologySpec(),
        )
        with bundle.iter_ready() as it:
            batch = next(iter(it))
        assert batch["image"].shape == (4, 3, 32, 32)
        assert batch["image"].dtype == np.float32

    def test_host_preprocessed_and_host_ready_caching(self, tmp_path):
        import justdata
        from justdata.core._cache_v2 import CacheError, CachePolicy
        from justdata.core.specs import LoaderOptions, TopologySpec
        from justdata.vision.specs import VisionClassificationSpec

        source = _v2_vision_source(num_examples=6)
        train_spec = VisionClassificationSpec.from_preset("imagenet").replace(
            image_size=32,
            num_classes=4,
        )
        opts_train = LoaderOptions(
            global_batch_size=4, mode="train", seed=9, num_workers=0
        )

        # Auto cutpoint chooses host_preprocessed for stochastic train pipeline.
        pre_policy = CachePolicy(
            tmp_path / "train_preprocessed",
            cutpoint="auto",
            max_bytes=50_000_000,
            max_examples=100,
        )
        b_uncached = justdata.load(
            source, None, train_spec, loader_options=opts_train, topology=TopologySpec()
        )
        b_cached = justdata.load(
            source,
            None,
            train_spec,
            loader_options=opts_train,
            topology=TopologySpec(),
            cache=pre_policy,
        )
        assert b_cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"
        with b_uncached.iter_ready() as it0, b_cached.iter_ready() as it1:
            u0 = next(iter(it0))
            c0 = next(iter(it1))
        np.testing.assert_allclose(np.asarray(u0["image"]), np.asarray(c0["image"]))
        np.testing.assert_allclose(np.asarray(u0["label"]), np.asarray(c0["label"]))

        # Requesting host_ready on stochastic train rejects unless allow_stochastic_freeze=True.
        with pytest.raises(CacheError) as exc_info:
            justdata.load(
                source,
                None,
                train_spec,
                loader_options=opts_train,
                topology=TopologySpec(),
                cache=CachePolicy(
                    tmp_path / "blocked_ready",
                    cutpoint="host_ready",
                    max_bytes=50_000_000,
                    max_examples=100,
                ),
            )
        assert exc_info.value.code == "stochastic_upstream"

        frozen_bundle = justdata.load(
            source,
            None,
            train_spec,
            loader_options=opts_train,
            topology=TopologySpec(),
            cache=CachePolicy(
                tmp_path / "frozen_ready",
                cutpoint="host_ready",
                max_bytes=50_000_000,
                max_examples=100,
                allow_stochastic_freeze=True,
            ),
        )
        assert frozen_bundle.config.to_dict()["cache"]["cutpoint"] == "host_ready"
        assert frozen_bundle.config.to_dict()["cache"]["froze_stochastic"] is True

        # Deterministic eval and deterministic wilds:fmow train auto-cache at host_ready.
        eval_spec = VisionClassificationSpec.from_preset("wilds:fmow").replace(
            image_size=32
        )
        eval_opts = LoaderOptions(global_batch_size=4, mode="eval", num_workers=0)
        b_eval_raw = justdata.load(
            source, None, eval_spec, loader_options=eval_opts, topology=TopologySpec()
        )
        b_eval_cached = justdata.load(
            source,
            None,
            eval_spec,
            loader_options=eval_opts,
            topology=TopologySpec(),
            cache=CachePolicy(
                tmp_path / "eval_ready",
                cutpoint="auto",
                max_bytes=50_000_000,
                max_examples=100,
            ),
        )
        assert b_eval_cached.config.to_dict()["cache"]["cutpoint"] == "host_ready"
        with b_eval_raw.iter_ready() as it_raw, b_eval_cached.iter_ready() as it_cache:
            for b_r, b_c in zip(it_raw, it_cache, strict=True):
                np.testing.assert_array_equal(
                    np.asarray(b_r["image"]), np.asarray(b_c["image"])
                )

    def test_seeded_determinism_num_workers_zero_matches_two(self):
        import justdata
        from justdata.core.specs import LoaderOptions, TopologySpec
        from justdata.vision.specs import VisionClassificationSpec, VisionDINOv2Spec

        source = _v2_vision_source(num_examples=8)
        cls_spec = VisionClassificationSpec.from_preset("imagenet").replace(
            image_size=32,
            num_classes=4,
            num_repeats=2,
        )

        b0 = justdata.load(
            source,
            None,
            cls_spec,
            loader_options=LoaderOptions(
                global_batch_size=4, mode="train", seed=42, num_workers=0
            ),
            topology=TopologySpec(),
        )
        b2 = justdata.load(
            source,
            None,
            cls_spec,
            loader_options=LoaderOptions(
                global_batch_size=4,
                mode="train",
                seed=42,
                num_workers=2,
                per_worker_buffer_size=1,
            ),
            topology=TopologySpec(),
        )
        with b0.iter_host() as h0, b2.iter_host() as h2:
            for x0, x2 in zip(h0, h2, strict=True):
                np.testing.assert_array_equal(x0["image"], x2["image"])
                np.testing.assert_array_equal(x0["label"], x2["label"])
                np.testing.assert_array_equal(
                    x0["global_record_index"], x2["global_record_index"]
                )
                np.testing.assert_array_equal(
                    x0["repetition_index"], x2["repetition_index"]
                )

        with b0.iter_ready() as r0, b2.iter_ready() as r2:
            for y0, y2 in zip(r0, r2, strict=True):
                np.testing.assert_allclose(
                    np.asarray(y0["image"]), np.asarray(y2["image"]), atol=1e-6
                )
                np.testing.assert_allclose(
                    np.asarray(y0["label"]), np.asarray(y2["label"]), atol=1e-6
                )

        dino_spec = VisionDINOv2Spec.from_preset("dinov2").replace(
            global_crop_size=32, local_crop_size=16, n_local_crops=2
        )
        d0 = justdata.load(
            source,
            None,
            dino_spec,
            loader_options=LoaderOptions(
                global_batch_size=4, mode="train", seed=17, num_workers=0
            ),
            topology=TopologySpec(),
        )
        d2 = justdata.load(
            source,
            None,
            dino_spec,
            loader_options=LoaderOptions(
                global_batch_size=4,
                mode="train",
                seed=17,
                num_workers=2,
                per_worker_buffer_size=1,
            ),
            topology=TopologySpec(),
        )
        with d0.iter_host() as dh0, d2.iter_host() as dh2:
            for x0, x2 in zip(dh0, dh2, strict=True):
                np.testing.assert_array_equal(x0["global_crops"], x2["global_crops"])
                np.testing.assert_array_equal(x0["local_crops"], x2["local_crops"])

    def test_vision_datasets_registry_and_subprocess_import_firewall(self):
        import subprocess
        import sys

        from justdata.core.registry import DATASET_REGISTRY
        from justdata.core.sources import list_record_source_prefixes

        prefixes = set(list_record_source_prefixes())
        assert {"hf:", "zenodo:", "wilds:", "tfds:"}.issubset(prefixes)
        for ds_name in (
            "cifar10",
            "cifar100",
            "imagenet",
            "imagenette",
            "stanford_dogs",
            "kitti_road",
            "zenodo:",
            "wilds:camelyon17",
            "wilds:fmow",
            "wilds:iwildcam",
            "wilds:rxrx1",
        ):
            info = DATASET_REGISTRY.get(ds_name)
            assert info.modality == "vision"

        code = (
            "import sys\n"
            "import justdata.vision\n"
            "leaked = [m for m in ('jax', 'jaxlib', 'scipy', 'grain', 'tensorflow', "
            "'tensorflow_datasets', 'justdata.jax', 'justdata.vision.device', "
            "'justdata.vision.sources') if m in sys.modules]\n"
            "assert not leaked, f'Leaked on import justdata.vision: {leaked}'\n"
            "from justdata.core.registry import PRESET_REGISTRY, DATASET_REGISTRY\n"
            "from justdata.core.sources import get_source_loader, list_record_source_prefixes\n"
            "assert len(PRESET_REGISTRY) >= 16\n"
            "assert len(DATASET_REGISTRY) >= 11\n"
            "assert {'hf:', 'zenodo:', 'wilds:', 'tfds:'}.issubset(set(list_record_source_prefixes()))\n"
            "assert get_source_loader('cifar10').__name__ == 'load_tfds_splits'\n"
            "assert 'justdata.vision.sources' not in sys.modules\n"
            "for uri in ('hf:org/ds', 'zenodo:123?file=a.zip', 'wilds:fmow'):\n"
            "    loader = get_source_loader(uri)\n"
            "    assert loader.__module__ == 'justdata.vision.sources', (uri, loader)\n"
            "import justdata.vision.sources  # direct import afterwards must not duplicate-register\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
