"""Thread-safe v2 registries: DATASET_REGISTRY, PRESET_REGISTRY, corruption registries, lazy exports."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import subprocess
import sys
from threading import Barrier
from uuid import uuid4

import pytest

from xylax.core.registry import (
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    VISION_CORRUPTION_REGISTRY,
    DatasetInfo,
    Registry,
    get_corruption_registry,
    qualified_name,
)
import xylax.vision  # noqa: F401
from xylax.vision.specs import (
    VisionClassificationSpec,
    VisionDenseSpec,
    VisionPairedSegmentationSpec,
)

BUILTIN_VISION_DATASETS = (
    "cifar10",
    "cifar100",
    "imagenet",
    "imagenette",
    "stanford_dogs",
    "kitti_road",
    "wilds:camelyon17",
    "wilds:fmow",
    "wilds:iwildcam",
    "wilds:rxrx1",
    "shift:front",
    "shift:left_stereo",
    "shift:left_45",
    "shift:left_90",
    "shift:right_45",
    "shift:right_90",
)


class TestGenericRegistryContracts:
    def test_duplicate_registration_names_owner_including_partial(self) -> None:
        reg: Registry[object] = Registry("Unit")
        fn = partial(int, base=16)
        reg.register("item", fn)

        with pytest.raises(ValueError, match="functools.partial"):
            reg.register("item", int)
        assert reg.get("item") is fn
        assert qualified_name(fn).startswith("functools.partial")

    def test_concurrent_duplicate_registration_has_one_winner(self) -> None:
        reg: Registry[DatasetInfo] = Registry("ConcurrentDataset")
        name = f"concurrent_{uuid4().hex}"
        barrier = Barrier(8)

        def register(index: int) -> ValueError | None:
            barrier.wait()
            try:
                reg.register(
                    name,
                    DatasetInfo(
                        name=name,
                        modality="vision",
                        task_type=str(index),
                        default_preset="cifar10",
                    ),
                )
            except ValueError as error:
                return error
            return None

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(register, range(8)))

        errors = [result for result in results if result is not None]
        assert len(errors) == 7
        assert all(name in str(error) for error in errors)
        assert reg.get(name).task_type in {str(index) for index in range(8)}

    def test_explicit_aliases_and_conflict_rejection(self) -> None:
        reg: Registry[str] = Registry("AliasTest")
        reg.register("cifar10", "ten", aliases=("c10",))
        reg.register_alias("cifar_ten", "c10")
        assert reg.has("c10")
        assert reg.has("cifar_ten")
        assert reg.resolve_name("c10") == "cifar10"
        assert reg.resolve_name("cifar_ten") == "cifar10"
        assert reg.get("cifar_ten") == "ten"
        assert reg.aliases() == {"c10": "cifar10", "cifar_ten": "cifar10"}

        with pytest.raises(ValueError, match="already registered"):
            reg.register("c10", "conflict")
        with pytest.raises(ValueError, match="conflicts"):
            reg.register_alias("cifar10", "cifar10")
        with pytest.raises(ValueError, match="not found"):
            reg.resolve_name("unknown_ds")


class TestV2VisionRegistriesAndLazyExports:
    @pytest.mark.parametrize("dataset", BUILTIN_VISION_DATASETS)
    def test_builtin_vision_dataset_registered(self, dataset: str) -> None:
        assert DATASET_REGISTRY.has(dataset)
        info = DATASET_REGISTRY.get(dataset)
        assert info.modality == "vision"
        if info.default_preset is not None:
            assert PRESET_REGISTRY.has(info.default_preset)

    def test_exact_dataset_and_preset_alias_lookup(self) -> None:
        info = DATASET_REGISTRY.get("imagenet")
        assert info.task_type == "classification"
        assert info.default_preset == "_default"
        assert PRESET_REGISTRY.resolve_name("imagenet") == "_default"
        assert PRESET_REGISTRY.resolve_name("cifar10") == "cifar"
        assert PRESET_REGISTRY.has("imagenet_a3")
        assert DATASET_REGISTRY.get("cifar100").default_preset == "cifar100"

    def test_v2_dataset_and_preset_registries_include_dense_segmentation(self) -> None:
        kitti = DATASET_REGISTRY.get("kitti_road")
        assert (kitti.modality, kitti.task_type, kitti.default_preset) == (
            "vision",
            "segmentation",
            "kitti_road",
        )
        for preset_name, spec_type in (
            ("kitti_road", VisionPairedSegmentationSpec),
            ("segmentation_a1", VisionDenseSpec),
            ("segmentation_a2", VisionDenseSpec),
            ("segmentation_a3", VisionDenseSpec),
        ):
            assert PRESET_REGISTRY.has(preset_name)
            assert isinstance(spec_type.from_preset(preset_name), spec_type)

        with pytest.raises(TypeError, match="VisionDenseSpec"):
            VisionClassificationSpec.from_preset("segmentation_a2")
        with pytest.raises(TypeError, match="VisionPairedSegmentationSpec"):
            VisionDenseSpec.from_preset("kitti_road")

    def test_corruption_registry_lookup(self) -> None:
        import xylax.vision.host.corruptions  # noqa: F401

        assert get_corruption_registry("vision") is VISION_CORRUPTION_REGISTRY
        assert VISION_CORRUPTION_REGISTRY.has("gaussian_noise@2.0.0")
        assert VISION_CORRUPTION_REGISTRY.has("blur@2.0.0")
        with pytest.raises(ValueError, match="modality"):
            get_corruption_registry("invalid_modality")

    def test_lazy_load_bucketed_eval_export_and_import_firewall(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "import xylax.vision as jv\n"
                    "assert 'VisionDenseSpec' in jv.__all__\n"
                    "assert 'VisionPairedSegmentationSpec' in jv.__all__\n"
                    "assert 'SemanticTargetConfig' in jv.__all__\n"
                    "assert 'PanopticTargetConfig' in jv.__all__\n"
                    "assert 'load_bucketed_eval' in jv.__all__\n"
                    "leaked = [m for m in ('jax', 'jaxlib', 'scipy', 'tensorflow', 'grain', "
                    "'xylax.jax', 'xylax.vision.device', 'xylax.vision.eval_buckets') "
                    "if m in sys.modules]\n"
                    "assert not leaked, f'Leaked modules on import xylax.vision: {leaked}'\n"
                    "assert callable(jv.load_bucketed_eval)\n"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
