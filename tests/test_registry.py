from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Barrier

import pytest

from justdata.vision.augmentations.registry import (
    get_augment_strategy,
    get_crop_strategy,
)
from justdata.core.registry import (
    DataPipeline,
    get_dataset_info,
    get_pipeline,
    get_pipeline_for_dataset,
    get_task_for_dataset,
    list_pipelines,
    register_dataset,
    register_pipeline,
)


BUILTIN_VISION_DATASETS = (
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
)


# Dataset -> task mapping
class TestDatasetTaskMapping:
    def test_known_datasets(self):
        assert get_task_for_dataset("cifar10") == "classification"
        assert get_task_for_dataset("cifar100") == "classification"
        assert get_task_for_dataset("imagenette") == "classification"
        assert get_task_for_dataset("kitti_road") == "segmentation"

    def test_unknown_dataset_returns_none(self):
        assert get_task_for_dataset("unknown_ds_xyz") is None

    def test_register_custom_dataset(self):
        register_dataset("my_custom_ds", "classification", modality="vision")
        assert get_task_for_dataset("my_custom_ds") == "classification"
        assert get_dataset_info("my_custom_ds").modality == "vision"

    def test_duplicate_dataset_registration_is_rejected(self):
        name = "test_duplicate_dataset_registration"
        register_dataset(name, "classification", modality="vision")

        with pytest.raises(ValueError, match=f"Dataset '{name}'.*already registered"):
            register_dataset(name, "classification", modality="acoustic")

        assert get_dataset_info(name).modality == "vision"

    def test_duplicate_registration_names_a_partial_owner(self):
        name = "test_duplicate_partial_pipeline_registration"
        register_pipeline(name)(partial(get_pipeline, task="classification"))

        with pytest.raises(
            ValueError,
            match=f"Pipeline '{name}' already registered by functools.partial",
        ):
            register_pipeline(name)(get_pipeline)

    def test_concurrent_duplicate_dataset_registration_has_one_winner(self):
        name = "test_concurrent_duplicate_dataset_registration"
        barrier = Barrier(8)

        def register(index):
            barrier.wait()
            try:
                register_dataset(name, str(index), modality="unit")
            except ValueError as error:
                return error
            return None

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(register, range(8)))

        errors = [result for result in results if result is not None]
        assert len(errors) == 7
        assert all(name in str(error) for error in errors)
        assert get_dataset_info(name).task in {str(index) for index in range(8)}

    def test_prefix_match_imagenet_variant(self):
        """'imagenet_a3' should resolve via 'imagenet' prefix."""
        assert get_task_for_dataset("imagenet_a3") == "classification"

    def test_prefix_match_longest_wins(self):
        """'cifar100_corrupted' must match 'cifar100', not 'cifar10'."""
        assert get_task_for_dataset("cifar100_corrupted") == "classification"
        # Sanity: cifar10_v2 should match cifar10
        assert get_task_for_dataset("cifar10_v2") == "classification"


# get_pipeline — argument resolution
class TestGetPipeline:
    """Comprehensive tests for get_pipeline resolution logic."""

    # Explicit task / pipeline_name

    def test_explicit_task(self):
        p = get_pipeline(task="classification", modality="vision", apply_presets=False)
        assert isinstance(p, DataPipeline)
        assert p.pipeline_name == "vision/classification"

    def test_explicit_pipeline_name(self):
        p = get_pipeline(pipeline_name="vision/segmentation", apply_presets=False)
        assert p.pipeline_name == "vision/segmentation"

    def test_pipeline_name_takes_precedence_over_task(self):
        p = get_pipeline(
            task="classification",
            pipeline_name="vision/segmentation",
            apply_presets=False,
        )
        assert p.pipeline_name == "vision/segmentation"

    # Dataset-driven resolution

    def test_dataset_resolves_task_from_map(self):
        p = get_pipeline(dataset="cifar10", apply_presets=False)
        assert p.pipeline_name == "vision/classification"

    def test_dataset_with_explicit_task_uses_task(self):
        """Explicit task overrides dataset-inferred task."""
        p = get_pipeline(dataset="cifar10", task="segmentation", apply_presets=False)
        assert p.pipeline_name == "vision/segmentation"

    def test_dataset_prefix_resolves(self):
        p = get_pipeline(dataset="imagenet_a3", apply_presets=False)
        assert p.pipeline_name == "vision/classification"

    # Pipeline-name-as-dataset convenience

    def test_pipeline_name_as_first_arg(self):
        """get_pipeline('vision/classification') should work as a convenience."""
        p = get_pipeline("vision/classification", apply_presets=False)
        assert p.pipeline_name == "vision/classification"

    def test_pipeline_name_as_first_arg_no_preset_leak(self):
        """When dataset arg matches a pipeline name (not a real dataset),
        presets must NOT be applied — no ImageNet defaults should leak in."""
        p = get_pipeline("vision/classification")
        # kwargs should be empty (no preset config injected)
        assert "postproc_kwargs" not in p.kwargs
        assert "aug_kwargs" not in p.kwargs

    def test_pipeline_name_as_first_arg_with_explicit_preset(self):
        """An explicit preset= should still be honoured even when dataset
        matches a pipeline name."""
        p = get_pipeline("vision/classification", preset="cifar10")
        # CIFAR presets should be present
        assert p.kwargs.get("postproc_kwargs", {}).get("image_size") == 32

    def test_pipeline_name_as_first_arg_user_kwargs_preserved(self):
        """User kwargs passed alongside a pipeline-name-as-dataset should
        appear in the DataPipeline config without preset merging."""
        p = get_pipeline(
            "vision/classification",
            aug_kwargs={"image_size": 64},
            postproc_kwargs={"image_size": 64},
        )
        assert p.kwargs["aug_kwargs"]["image_size"] == 64
        assert p.kwargs["postproc_kwargs"]["image_size"] == 64
        # No extra keys from ImageNet defaults should appear
        assert "normalization_params" not in p.kwargs.get("postproc_kwargs", {})

    # Preset merging

    def test_dataset_applies_presets(self):
        p = get_pipeline(dataset="cifar10")
        assert p.kwargs["postproc_kwargs"]["image_size"] == 32

    def test_explicit_preset_overrides_dataset(self):
        """preset='imagenet_a1' should use A1 presets even for cifar10."""
        p = get_pipeline(dataset="cifar10", preset="imagenet_a1")
        assert p.kwargs["postproc_kwargs"]["image_size"] == 224

    def test_apply_presets_false_skips_merging(self):
        p = get_pipeline(dataset="cifar10", apply_presets=False)
        assert "postproc_kwargs" not in p.kwargs

    def test_user_kwargs_override_presets(self):
        p = get_pipeline(dataset="cifar10", postproc_kwargs={"image_size": 128})
        # 128 differs from both CIFAR (32) and default (224), so it wins
        assert p.kwargs["postproc_kwargs"]["image_size"] == 128

    # Error cases

    def test_no_args_raises(self):
        with pytest.raises(ValueError, match="Could not resolve"):
            get_pipeline()

    def test_unknown_dataset_no_task_raises(self):
        with pytest.raises(ValueError, match="Could not resolve"):
            get_pipeline(dataset="totally_unknown_xyz")

    @pytest.mark.parametrize(
        "dataset", ("voc", "voc/2007", "voc/2012", "nyu_depth_v2_mini")
    )
    def test_unsupported_vision_dataset_raises_during_resolution(self, dataset):
        with pytest.raises(ValueError, match="Could not resolve pipeline"):
            get_pipeline(dataset=dataset, apply_presets=False)

    def test_unknown_pipeline_name_raises_on_build(self):
        with pytest.raises(ValueError, match="not found"):
            p = get_pipeline(pipeline_name="nonexistent_pipeline_xyz")
            p.build(is_training=True)

    # DataPipeline.build

    @pytest.mark.parametrize("dataset", BUILTIN_VISION_DATASETS)
    def test_builtin_vision_dataset_resolves_to_buildable_pipeline(self, dataset):
        result = get_pipeline(
            dataset=dataset,
            apply_presets=False,
            aug_kwargs={"image_size": 32},
            postproc_kwargs={"image_size": 32},
        ).build(is_training=False)
        assert len(result) == 4
        assert all(callable(fn) for fn in result)

    @pytest.mark.parametrize("is_training", [False, True], ids=["eval", "train"])
    @pytest.mark.parametrize(
        "pipeline_name",
        [name for name in list_pipelines() if name.startswith("vision/")],
    )
    def test_registered_vision_pipeline_builds(self, pipeline_name, is_training):
        options = (
            {
                "geometry_kwargs": {"train_crop_size": 32, "patch_size": 1},
                "panoptic_kwargs": {
                    "class_values": (1, 2),
                    "thing_class_values": (2,),
                    "max_segments": 4,
                },
            }
            if pipeline_name == "vision/panoptic_segmentation"
            else {
                "aug_kwargs": {"image_size": 32},
                "postproc_kwargs": {"image_size": 32},
            }
        )
        result = get_pipeline(
            pipeline_name=pipeline_name,
            apply_presets=False,
            **options,
        ).build(is_training=is_training)
        assert len(result) == 4
        assert all(callable(fn) for fn in result)

    def test_build_does_not_mutate_kwargs(self):
        p = get_pipeline(
            "vision/classification",
            aug_kwargs={"image_size": 32},
            postproc_kwargs={"image_size": 32},
        )
        original_kwargs = {
            k: dict(v) if isinstance(v, dict) else v for k, v in p.kwargs.items()
        }
        p.build(is_training=True)
        p.build(is_training=False)
        for k, v in original_kwargs.items():
            assert p.kwargs[k] == v

    # Legacy unpacking

    def test_legacy_iter_unpacking(self):
        p = get_pipeline(
            "vision/classification",
            aug_kwargs={"image_size": 32},
            postproc_kwargs={"image_size": 32},
        )
        a, b, c, d = p  # uses __iter__ with _is_training_legacy default
        assert callable(a)
        assert callable(d)

    # get_pipeline_for_dataset (legacy wrapper)

    def test_get_pipeline_for_dataset_basic(self):
        p = get_pipeline_for_dataset("cifar10", apply_presets=True)
        assert p.pipeline_name == "vision/classification"
        assert p.kwargs["postproc_kwargs"]["image_size"] == 32

    def test_get_pipeline_for_dataset_is_training_legacy(self):
        p = get_pipeline_for_dataset(
            "cifar10",
            is_training=True,
            apply_presets=True,
        )
        assert p._is_training_legacy is True
        # Legacy unpacking should use is_training=True
        preproc, aug, laug, postproc = p
        assert callable(preproc)

    def test_get_pipeline_for_dataset_explicit_task_type(self):
        p = get_pipeline_for_dataset(
            "cifar10",
            task_type="segmentation",
            apply_presets=False,
            aug_kwargs={"image_size": 32},
            postproc_kwargs={"image_size": 32},
        )
        assert p.pipeline_name == "vision/segmentation"

    # repr

    def test_repr(self):
        p = get_pipeline("vision/classification", apply_presets=False)
        r = repr(p)
        assert "classification" in r
        assert "DataPipeline" in r


# Crop / Augment strategy registries
class TestStrategyRegistries:
    def test_unknown_crop_raises(self):
        with pytest.raises(ValueError, match="not found"):
            get_crop_strategy("unknown_crop_xyz")

    def test_unknown_augment_raises(self):
        with pytest.raises(ValueError, match="not found"):
            get_augment_strategy("unknown_augment_xyz")


class TestV2VisionRegistriesAndLazyExports:
    def test_v2_dataset_and_preset_registries_include_dense_segmentation(self):
        import justdata.vision  # noqa: F401
        from justdata.core.registry import DATASET_REGISTRY, PRESET_REGISTRY
        from justdata.vision.specs import (
            VisionClassificationSpec,
            VisionSegmentationSpec,
        )

        kitti = DATASET_REGISTRY.get("kitti_road")
        assert (kitti.modality, kitti.task_type, kitti.default_preset) == (
            "vision",
            "segmentation",
            "kitti_road",
        )
        for preset_name in (
            "kitti_road",
            "segmentation_a1",
            "segmentation_a2",
            "segmentation_a3",
        ):
            assert PRESET_REGISTRY.has(preset_name)
            assert isinstance(
                VisionSegmentationSpec.from_preset(preset_name),
                VisionSegmentationSpec,
            )

        with pytest.raises(TypeError, match="VisionSegmentationSpec"):
            VisionClassificationSpec.from_preset("segmentation_a2")

    def test_lazy_load_bucketed_eval_export_and_import_firewall(self):
        import subprocess
        import sys

        # Importing justdata.vision must keep jax/jaxlib/scipy/tensorflow/grain out.
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "import justdata.vision as jv\n"
                    "assert 'VisionSegmentationSpec' in jv.__all__\n"
                    "assert 'VisionPanopticSpec' in jv.__all__\n"
                    "assert 'load_bucketed_eval' in jv.__all__\n"
                    "leaked = [m for m in ('jax', 'jaxlib', 'scipy', 'tensorflow', 'grain', "
                    "'justdata.jax', 'justdata.vision.device', 'justdata.vision.eval_buckets') "
                    "if m in sys.modules]\n"
                    "assert not leaked, f'Leaked modules on import justdata.vision: {leaked}'\n"
                    "assert callable(jv.load_bucketed_eval)\n"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
