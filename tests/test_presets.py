"""Tests for PRESET_REGISTRY lookups, thread safety, immutability, and dense/classification presets."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

import justdata.vision  # noqa: F401
from justdata.core.registry import PRESET_REGISTRY, Registry
from justdata.vision.specs import (
    IMAGENET_NORM,
    VisionClassificationSpec,
    VisionDINOv2Spec,
    VisionSegmentationSpec,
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

    def test_v2_registry_duplicate_rejection_is_thread_safe(self) -> None:
        reg: Registry[VisionClassificationSpec] = Registry("TestPreset")
        name = f"preset_{uuid4().hex}"
        workers = 8
        barrier = Barrier(workers)

        def register_once(idx: int) -> str | None:
            barrier.wait()
            try:
                reg.register(name, VisionClassificationSpec(image_size=32 + idx))
            except ValueError as exc:
                return str(exc)
            return None

        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(register_once, range(workers)))

        errors = [err for err in results if err is not None]
        assert len(errors) == workers - 1
        assert reg.has(name)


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
        spec = VisionSegmentationSpec.from_preset(name)
        assert spec.recorded_geometry is expected_recorded
        assert spec.normalize_image is True
        assert spec.normalization_params == IMAGENET_NORM
        assert spec.permute_image is True

        if expected_recorded:
            assert spec.geometry is not None
            assert spec.geometry.train_scale_range == expected_scale
            assert spec.geometry.train_resize_range is None
            assert spec.geometry.train_crop_size == 512
            assert spec.geometry.eval_long_side == 1024
            assert spec.geometry.patch_size == 16
            assert spec.geometry.image_pad_mode == "CONSTANT"
            assert spec.geometry.image_pad_value == (0.0, 0.0, 0.0)
            assert spec.geometry.image_antialias is True
            assert (spec.photometric is not None) is expected_photo
            assert spec.emit_semantic_targets is True
            assert spec.keep_original_mask is False
        else:
            assert spec.geometry is None
            assert spec.image_size == 224
            assert spec.crop_type == "random_resized"
            assert spec.augment_type == "rand_augment"
            assert spec.emit_semantic_targets is False

        digest = spec.preset_hash()
        assert len(digest) == 64
        assert VisionSegmentationSpec.from_json(spec.to_json()) == spec
        assert VisionSegmentationSpec.from_dict(spec.to_dict()).preset_hash() == digest
