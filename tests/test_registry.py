"""Thread-safe v2 registries: DATASET_REGISTRY, PRESET_REGISTRY, aliases, and lazy exports."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import importlib
import re
import subprocess
import sys
from threading import Barrier
from uuid import uuid4

import pytest

from xylax.core.registry import (
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    DatasetInfo,
    Registry,
    qualified_name,
)
from xylax.core.sources import get_source_loader
import xylax.vision  # noqa: F401
from xylax.vision.specs import (
    VisionClassificationSpec,
    VisionDenseSpec,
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
    def test_builtin_vision_datasets_registered_with_registered_presets(self) -> None:
        for dataset in BUILTIN_VISION_DATASETS:
            assert DATASET_REGISTRY.has(dataset), dataset
            info = DATASET_REGISTRY.get(dataset)
            assert info.modality == "vision", dataset
            if info.default_preset is not None:
                assert PRESET_REGISTRY.has(info.default_preset), dataset

    def test_release_builders_resolve_and_are_named_by_the_uri_lookup_error(
        self,
    ) -> None:
        import xylax.acoustic  # noqa: F401
        import xylax.multimodal  # noqa: F401
        import xylax.text  # noqa: F401

        releases = {
            name: info.builder
            for name in DATASET_REGISTRY.list()
            if (info := DATASET_REGISTRY.get(name)).builder is not None
        }
        assert {"acdc", "cityscapes", "dcase2025_task1", "uk_lex", "mm_imdb"} <= set(
            releases
        )
        for name, builder in releases.items():
            module, _, function = builder.rpartition(".")
            assert callable(getattr(importlib.import_module(module), function)), name
            with pytest.raises(ValueError, match=re.escape(builder)):
                get_source_loader(name)
        assert DATASET_REGISTRY.get("wilds:fmow").builder is None
        assert DATASET_REGISTRY.get("arxivcap").builder is None
        assert DATASET_REGISTRY.get("biomedica").builder is None

    def test_exact_dataset_and_preset_alias_lookup(self) -> None:
        info = DATASET_REGISTRY.get("imagenet")
        assert info.task_type == "classification"
        assert info.default_preset == "_default"
        assert PRESET_REGISTRY.resolve_name("imagenet") == "_default"
        assert PRESET_REGISTRY.resolve_name("cifar10") == "cifar"
        assert PRESET_REGISTRY.has("imagenet_a3")
        assert DATASET_REGISTRY.get("cifar100").default_preset == "cifar100"

    def test_dense_segmentation_dataset_and_cross_family_preset_rejection(self) -> None:
        kitti = DATASET_REGISTRY.get("kitti_road")
        assert (kitti.modality, kitti.task_type, kitti.default_preset) == (
            "vision",
            "segmentation",
            "kitti_road_semantic",
        )
        with pytest.raises(TypeError, match="VisionDenseSpec"):
            VisionClassificationSpec.from_preset("segmentation_a2")
        with pytest.raises(TypeError, match="VisionPairedSegmentationSpec"):
            VisionDenseSpec.from_preset("kitti_road")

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
