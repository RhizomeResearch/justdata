"""VisionClassificationSpec and VisionDINOv2Spec end-to-end pipelines, caching, and determinism."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
import xylax
from xylax.core.cache import CacheError, CachePolicy
from xylax.core.registry import DATASET_REGISTRY
from xylax.core.sources import list_source_prefixes
from xylax.core.specs import LoaderOptions, TopologySpec
import xylax.vision  # noqa: F401
from xylax.vision.device.mixing import MixupCutMixOp, RandomErasingOp
from xylax.vision.device.normalize import (
    NormalizeImage,
    PermuteNHWCToNCHW,
    ScaleUint8ToFloat32,
)
from xylax.vision.device.photometric import ColorJitterOp, DINOv2PhotometricOp
from xylax.vision.host.auto_augment import RandAugment, TrivialAugment
from xylax.vision.specs import VisionClassificationSpec, VisionDINOv2Spec


def _v2_vision_source(
    num_examples: int = 8, *, height: int = 40, width: int = 48
) -> InMemoryRecordSource:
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
    def test_ra_ta_compile_into_host_augment_and_photometrics_into_device(self) -> None:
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

    # Every crop type is pinned at the transform level in test_vision_host_auto_augment;
    # here a deterministic and a stochastic one cover the spec's preprocess/augment split.
    @pytest.mark.parametrize("crop_type", ["none", "random_resized_hvflip"])
    def test_crop_types_run_end_to_end(self, crop_type: str) -> None:
        source = _v2_vision_source(num_examples=4, height=40, width=48)
        spec = VisionClassificationSpec(
            image_size=32,
            crop_type=crop_type,  # type: ignore[arg-type]
            padding=4 if crop_type == "random_pad" else 0,
            augment_type="none",
        )
        plan = spec.compile("train")
        assert plan.host.is_augment_stochastic is (crop_type != "none")
        bundle = xylax.load(
            source,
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

    def test_host_preprocessed_and_host_ready_caching(self, tmp_path: Path) -> None:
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
        b_uncached = xylax.load(
            source, train_spec, loader_options=opts_train, topology=TopologySpec()
        )
        b_cached = xylax.load(
            source,
            train_spec,
            loader_options=opts_train,
            topology=TopologySpec(),
            cache=pre_policy,
        )
        assert b_cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"
        # Caching changes only the host side, so host batches must match exactly.
        with b_uncached.iter_host() as it0, b_cached.iter_host() as it1:
            u0 = next(iter(it0))
            c0 = next(iter(it1))
        np.testing.assert_array_equal(u0["image"], c0["image"])
        np.testing.assert_array_equal(u0["label"], c0["label"])

        # Requesting host_ready on stochastic train rejects unless allow_stochastic_freeze=True.
        with pytest.raises(CacheError) as exc_info:
            xylax.load(
                source,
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

        frozen_bundle = xylax.load(
            source,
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

        # Deterministic eval auto-caches at host_ready.
        eval_spec = VisionClassificationSpec.from_preset("wilds:fmow").replace(
            image_size=32
        )
        eval_opts = LoaderOptions(global_batch_size=4, mode="eval", num_workers=0)
        b_eval_raw = xylax.load(
            source, eval_spec, loader_options=eval_opts, topology=TopologySpec()
        )
        b_eval_cached = xylax.load(
            source,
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
        with b_eval_raw.iter_host() as it_raw, b_eval_cached.iter_host() as it_cache:
            for b_r, b_c in zip(it_raw, it_cache, strict=True):
                np.testing.assert_array_equal(b_r["image"], b_c["image"])

    def test_seeded_determinism_num_workers_zero_matches_two(self) -> None:
        source = _v2_vision_source(num_examples=8)
        cls_spec = VisionClassificationSpec.from_preset("imagenet").replace(
            image_size=32,
            num_classes=4,
            num_repeats=2,
        )

        b0 = xylax.load(
            source,
            cls_spec,
            loader_options=LoaderOptions(
                global_batch_size=4, mode="train", seed=42, num_workers=0
            ),
            topology=TopologySpec(),
        )
        b2 = xylax.load(
            source,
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
        # num_workers=0 runs the device stage eagerly and num_workers=2 under jax.jit, so
        # this pins worker-side host augmentation and eager/jit device parity at once.
        # A one-gray-level host difference moves normalized pixels far beyond atol.
        with b0.iter_ready() as r0, b2.iter_ready() as r2:
            for y0, y2 in zip(r0, r2, strict=True):
                for key in ("global_record_index", "repetition_index"):
                    np.testing.assert_array_equal(
                        np.asarray(y0[key]), np.asarray(y2[key])
                    )
                np.testing.assert_allclose(
                    np.asarray(y0["image"]), np.asarray(y2["image"]), atol=1e-6
                )
                np.testing.assert_allclose(
                    np.asarray(y0["label"]), np.asarray(y2["label"]), atol=1e-6
                )

    def test_vision_datasets_registry_and_subprocess_import_firewall(self) -> None:
        prefixes = set(list_source_prefixes())
        assert {"hf:", "zenodo:", "wilds:", "tfds:"}.issubset(prefixes)
        for ds_name in (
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
        ):
            info = DATASET_REGISTRY.get(ds_name)
            assert info.modality == "vision"

        code = (
            "import sys\n"
            "import xylax.vision\n"
            "leaked = [m for m in ('jax', 'jaxlib', 'scipy', 'grain', 'tensorflow', "
            "'tensorflow_datasets', 'xylax.jax', 'xylax.vision.device') "
            "if m in sys.modules]\n"
            "assert not leaked, f'Leaked on import xylax.vision: {leaked}'\n"
            "from xylax.core.registry import PRESET_REGISTRY, DATASET_REGISTRY\n"
            "from xylax.core.sources import get_source_loader, list_source_prefixes\n"
            "assert len(PRESET_REGISTRY) >= 16\n"
            "assert len(DATASET_REGISTRY) >= 10\n"
            "assert {'hf:', 'zenodo:', 'wilds:', 'tfds:'}.issubset(set(list_source_prefixes()))\n"
            "try:\n"
            "    get_source_loader('cifar10')\n"
            "    raise AssertionError('Expected ValueError for unprefixed URI')\n"
            "except ValueError:\n"
            "    pass\n"
            "for uri in ('hf:org/ds', 'zenodo:123?file=a.zip', 'wilds:fmow', 'tfds:cifar10'):\n"
            "    loader = get_source_loader(uri)\n"
            "    assert callable(loader), (uri, loader)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
