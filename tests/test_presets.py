"""Tests for PRESET_REGISTRY lookups, spec isolation, and dense/classification presets."""

from __future__ import annotations

import pytest

from xylax.core.registry import PRESET_REGISTRY
import xylax.vision  # noqa: F401
from xylax.vision.specs import (
    IMAGENET_NORM,
    VisionClassificationSpec,
    VisionDenseSpec,
    VisionDINOv2Spec,
    VisionPairedSegmentationSpec,
)


class TestPresetRegistryLookupAndIsolation:
    def test_exact_and_alias_match(self) -> None:
        cifar10 = VisionClassificationSpec.from_preset("cifar10")
        cifar = VisionClassificationSpec.from_preset("cifar")
        cifar100 = VisionClassificationSpec.from_preset("cifar100")
        imagenet = VisionClassificationSpec.from_preset("imagenet")
        default = VisionClassificationSpec.from_preset("_default")

        assert cifar10 == cifar
        assert cifar10.image_size == 32
        assert cifar100.image_size == 32
        assert imagenet == default
        assert imagenet.image_size == 224

    def test_replace_returns_isolated_spec_without_mutating_registry(self) -> None:
        base = VisionClassificationSpec.from_preset("cifar10")
        original_hash = base.preset_hash()

        updated = base.replace(image_size=64, label_smoothing=0.0)
        assert updated.image_size == 64
        assert updated.label_smoothing == 0.0
        assert updated.preset_hash() != original_hash
        assert VisionClassificationSpec.from_preset("cifar10").image_size == 32
        assert (
            VisionClassificationSpec.from_preset("cifar10").preset_hash()
            == original_hash
        )

    def test_dinov2_preserves_per_crop_tuple_parameters(self) -> None:
        dino = VisionDINOv2Spec.from_preset("dinov2")
        assert dino.global_blur_probs == (1.0, 0.1)
        assert dino.global_solarize_probs == (0.0, 0.2)
        assert VisionDINOv2Spec.from_json(dino.to_json()) == dino

    def test_unknown_preset_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="not found"):
            PRESET_REGISTRY.get("unknown_preset_xyz")


class TestV2DenseSegmentationPresets:
    @pytest.mark.parametrize(
        ("name", "expected_recorded", "expected_scale", "expected_photo"),
        [
            ("kitti_road", False, None, False),
            ("segmentation_a1", True, (0.1, 2.0), True),
            ("segmentation_a2", True, (0.5, 2.0), True),
            ("segmentation_a3", True, (0.8, 1.25), False),
        ],
    )
    def test_v2_dense_presets_registered_and_serializable(
        self,
        name: str,
        expected_recorded: bool,
        expected_scale: tuple[float, float] | None,
        expected_photo: bool,
    ) -> None:
        assert name in PRESET_REGISTRY
        spec_type = (
            VisionDenseSpec if expected_recorded else VisionPairedSegmentationSpec
        )
        spec = spec_type.from_preset(name)
        assert spec.normalize_image is True
        assert spec.normalization_params == IMAGENET_NORM
        assert spec.permute_image is True

        if isinstance(spec, VisionDenseSpec):
            assert spec.geometry.train_scale_range == expected_scale
            assert spec.geometry.train_resize_range is None
            assert spec.geometry.train_crop_size == 512
            assert spec.geometry.eval_long_side == 1024
            assert spec.geometry.patch_size == 16
            assert spec.geometry.image_pad_mode == "CONSTANT"
            assert spec.geometry.image_pad_value == (0.0, 0.0, 0.0)
            assert spec.geometry.image_antialias is True
            assert (spec.photometric is not None) is expected_photo
            # Dataset-agnostic recipes: users add their own target families.
            assert spec.target_families == ()
            assert spec.keep_original_annotations is False
        else:
            assert spec.image_size == 224
            assert spec.crop_type == "random_resized"
            assert spec.augment_type == "rand_augment"

        digest = spec.preset_hash()
        assert len(digest) == 64
        assert spec_type.from_json(spec.to_json()) == spec
        assert spec_type.from_dict(spec.to_dict()).preset_hash() == digest
