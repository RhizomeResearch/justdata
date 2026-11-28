from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

from justdata.core.presets import (
    get_dataset_presets as get_core_dataset_presets,
    get_resolved_preset as get_core_resolved_preset,
    register_preset as register_core_preset,
)
from justdata.vision.presets import (
    get_dataset_presets,
    merge_with_presets,
    register_preset,
)


class TestPresetRegistration:
    def test_exact_match(self):
        presets = get_dataset_presets("cifar100")
        assert presets["postproc_kwargs"]["image_size"] == 32

    def test_prefix_match_cifar10(self):
        presets = get_dataset_presets("cifar10")
        # "cifar10" starts with "cifar", so the "cifar" preset matches
        assert presets["postproc_kwargs"]["image_size"] == 32

    def test_unknown_dataset_gets_default(self):
        presets = get_dataset_presets("unknown_dataset_xyz")
        assert presets["postproc_kwargs"]["image_size"] == 224

    def test_register_custom_preset(self):
        register_preset("test_custom_ds", {"postproc_kwargs": {"image_size": 128}})
        presets = get_dataset_presets("test_custom_ds")
        assert presets["postproc_kwargs"]["image_size"] == 128


class TestPresetRegistryIsolation:
    def test_registration_and_lookup_values_are_snapshots(self):
        name = f"unit_preset_{uuid4().hex}"
        config = {"nested": {"values": [1, 2]}}
        register_core_preset(name, config, modality="unit")
        original_hash = get_core_resolved_preset(name, modality="unit").hash()

        config["nested"]["values"].append(3)
        fetched = get_core_dataset_presets(name, modality="unit")
        fetched["nested"]["values"].append(4)
        resolved = get_core_resolved_preset(name, modality="unit")
        resolved.config["nested"]["values"].append(5)

        fresh = get_core_resolved_preset(name, modality="unit")
        assert fresh.config == {"nested": {"values": [1, 2]}}
        assert fresh.hash() == original_hash

    def test_duplicate_normalized_key_is_rejected_per_modality(self):
        name = f"unit_preset_{uuid4().hex}"
        register_core_preset(name.upper(), {"value": 1}, modality="unit")

        with pytest.raises(
            ValueError,
            match=rf"Preset '{name}' already registered for modality 'unit'",
        ):
            register_core_preset(name, {"value": 2}, modality="unit")

        register_core_preset(name, {"value": 3}, modality="other")
        assert get_core_dataset_presets(name, modality="other") == {"value": 3}

    def test_concurrent_duplicate_registration_has_one_winner(self):
        name = f"unit_preset_{uuid4().hex}"
        workers = 8
        barrier = Barrier(workers)

        def register_once(index):
            barrier.wait()
            try:
                register_core_preset(name, {"winner": index}, modality="threaded")
            except ValueError as exc:
                return str(exc)
            return None

        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(register_once, range(workers)))

        errors = [result for result in results if result is not None]
        assert len(errors) == workers - 1
        assert all(name in error and "threaded" in error for error in errors)
        assert get_core_dataset_presets(name, modality="threaded")["winner"] in range(
            workers
        )


class TestMergeWithPresets:
    def test_empty_user_kwargs_returns_presets(self):
        result = merge_with_presets("cifar10", {})
        assert result["postproc_kwargs"]["image_size"] == 32

    def test_user_override_wins_over_preset(self):
        user_kwargs = {"postproc_kwargs": {"image_size": 64}}
        result = merge_with_presets("cifar10", user_kwargs)
        assert result["postproc_kwargs"]["image_size"] == 64

    def test_default_value_does_not_override_preset(self):
        # If user passes ImageNet default image_size=224, the cifar preset (32)
        # should win because 224 matches the _default and is not a conscious override
        user_kwargs = {"postproc_kwargs": {"image_size": 224}}
        result = merge_with_presets("cifar10", user_kwargs)
        assert result["postproc_kwargs"]["image_size"] == 32

    def test_non_default_value_overrides_preset(self):
        # 128 is not the ImageNet default (224), so it's treated as explicit
        user_kwargs = {"postproc_kwargs": {"image_size": 128}}
        result = merge_with_presets("cifar10", user_kwargs)
        assert result["postproc_kwargs"]["image_size"] == 128

    def test_nested_dict_merge(self):
        user_kwargs = {"aug_kwargs": {"ra_kwargs": {"magnitude": 15.0}}}
        result = merge_with_presets("cifar10", user_kwargs)
        # magnitude=15 differs from default magnitude=7, so it should override
        assert result["aug_kwargs"]["ra_kwargs"]["magnitude"] == 15.0
        # Other aug_kwargs from preset should still be present
        assert "crop_type" in result["aug_kwargs"]

    def test_unknown_dataset_uses_default_preset(self):
        result = merge_with_presets("imagenet", {})
        assert result["postproc_kwargs"]["image_size"] == 224

    def test_user_override_wins_over_dataset_preset(self):
        result = merge_with_presets("imagenet_a3", {"aug_kwargs": {"image_size": 128}})
        assert result["aug_kwargs"]["image_size"] == 128

    def test_merge_preserves_per_crop_tuple_parameters(self):
        result = merge_with_presets("dinov2", {})
        gc = result["aug_kwargs"]["gc_kwargs"]
        assert gc["p_gaussian_blur"] == (1.0, 0.1)
        assert gc["p_solarize"] == (0.0, 0.2)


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
        self, name, expected_recorded, expected_scale, expected_photo
    ):
        import justdata.vision  # noqa: F401
        from justdata.core.registry import PRESET_REGISTRY
        from justdata.vision.specs import IMAGENET_NORM, VisionSegmentationSpec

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

    def test_v2_registry_duplicate_rejection_is_thread_safe(self):
        from justdata.core.registry import Registry
        from justdata.vision.specs import VisionClassificationSpec

        reg: Registry[VisionClassificationSpec] = Registry("TestPreset")
        name = f"preset_{uuid4().hex}"
        workers = 8
        barrier = Barrier(workers)

        def register_once(idx):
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
