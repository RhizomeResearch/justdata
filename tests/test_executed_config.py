"""Canonical ExecutedConfig v2 snapshots, PipelineSpec override isolation, and preflight validation."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

import justdata.vision  # noqa: F401
from justdata.core.executed_config import ExecutedConfig, build_executed_config_v2
from justdata.core.filters import filter_by_metadata
from justdata.core.metadata import MetadataSidecar
from justdata.core.registry import PRESET_REGISTRY
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import load
from justdata.vision.specs import VisionClassificationSpec
from loader_harness import InMemoryRecordSource, SyntheticV2Spec


def _vision_source(value: int = 255, count: int = 2) -> InMemoryRecordSource:
    records = tuple(
        {
            "image": np.full((12, 16, 3), value, dtype=np.uint8),
            "label": np.int64(idx),
            "metadata": {"example_id": f"img-{idx:03d}", "camera": "cam-0"},
        }
        for idx in range(count)
    )
    return InMemoryRecordSource(records=records, name="vision-exec-cfg")


def test_executed_config_is_canonical_immutable_and_rejects_nonfinite_values() -> None:
    source = {"schema_version": 2, "z": [1, 2], "label": "café"}
    config = ExecutedConfig.from_dict(source)
    source["z"].append(3)
    first = config.to_dict()
    first["z"].append(4)

    assert config.to_dict()["z"] == [1, 2]
    assert config.to_bytes() == config.to_json().encode("utf-8")
    assert config.to_json() == '{"label":"café","schema_version":2,"z":[1,2]}'
    assert json.loads(config.to_bytes()) == config.to_dict()
    reordered = ExecutedConfig.from_dict(
        {"z": (1, 2), "schema_version": 2, "label": "café"}
    )
    round_tripped = ExecutedConfig.from_dict(json.loads(config.to_json()))
    assert reordered.to_bytes() == config.to_bytes()
    assert round_tripped.to_bytes() == config.to_bytes()
    assert len(config.sha256()) == 64

    with pytest.raises(ValueError, match="non-finite"):
        ExecutedConfig.from_dict({"schema_version": 2, "value": float("nan")})
    with pytest.raises(TypeError, match="unsupported"):
        ExecutedConfig.from_dict({"schema_version": 2, "value": object()})


def test_spec_replace_preserves_false_zero_none_and_isolates_registry() -> None:
    base = VisionClassificationSpec.from_preset("cifar10")
    original_hash = base.preset_hash()
    overridden = base.replace(
        image_size=224,
        val_resize_size=None,
        label_smoothing=0.0,
        normalize_image=False,
        normalization_params=None,
    )

    assert overridden.image_size == 224
    assert overridden.val_resize_size is None
    assert overridden.label_smoothing == 0.0
    assert overridden.normalize_image is False
    assert overridden.normalization_params is None
    assert overridden.crop_type == "random_pad"
    # Registered preset remains untouched
    fresh = PRESET_REGISTRY.get("cifar10")
    assert fresh.preset_hash() == original_hash
    assert fresh.image_size == 32


@pytest.mark.parametrize("image_size", [32, 48])
def test_cifar_explicit_size_and_normalization_match_executed_config(
    image_size: int,
) -> None:
    normalization = ((0.4, 0.5, 0.6), (0.2, 0.25, 0.5))
    spec = VisionClassificationSpec.from_preset("cifar10").replace(
        image_size=image_size,
        val_resize_size=None,
        num_classes=10,
        normalization_params=normalization,
        permute_image=True,
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=17, num_workers=0)
    bundle = load(
        _vision_source(), None, spec, loader_options=opts, topology=TopologySpec()
    )
    with bundle.iter_ready(prefetch=0) as it:
        batch = next(it)

    snapshot = bundle.config.to_dict()
    assert bundle.cardinality == 1
    assert batch["image"].shape == (2, 3, image_size, image_size)
    expected = np.asarray([(1.0 - m) / s for m, s in zip(*normalization, strict=True)])
    np.testing.assert_allclose(
        np.asarray(batch["image"])[0, :, 0, 0], expected, rtol=1e-5
    )

    assert snapshot["schema_version"] == 2
    assert snapshot["pipeline"]["preset_hash"] == spec.preset_hash()
    assert snapshot["pipeline"]["spec"]["image_size"] == image_size
    assert snapshot["pipeline"]["spec"]["normalization_params"] == [
        list(normalization[0]),
        list(normalization[1]),
    ]
    assert snapshot["loader_options"]["global_batch_size"] == 2
    assert snapshot["loader_options"]["mode"] == "eval"
    assert snapshot["mixing_scope"] == "per_device"
    assert snapshot["device_schema"]["image"]["shape"] == [
        2,
        3,
        image_size,
        image_size,
    ]
    assert snapshot["device_schema"]["image"]["dtype"] == "float32"


def test_unnormalized_vision_spec_preserves_pixel_range() -> None:
    spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=None,
        num_classes=10,
        normalize_image=False,
        normalization_params=None,
        permute_image=True,
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=17, num_workers=0)
    bundle = load(
        _vision_source(value=255),
        None,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
    )
    with bundle.iter_ready(prefetch=0) as it:
        batch = next(it)

    snapshot = bundle.config.to_dict()
    assert snapshot["pipeline"]["spec"]["normalize_image"] is False
    assert snapshot["pipeline"]["spec"]["normalization_params"] is None
    np.testing.assert_allclose(
        np.asarray(batch["image"])[0, :, 0, 0], [1.0, 1.0, 1.0], atol=1e-6
    )


def test_semantic_or_loader_change_changes_executed_config_sha256() -> None:
    source = _vision_source(count=4)

    def digest(
        size: int, *, batch_size: int = 2, mixing_scope: str = "per_device"
    ) -> str:
        spec = VisionClassificationSpec(
            image_size=size, val_resize_size=None, num_classes=10
        )
        opts = LoaderOptions(
            global_batch_size=batch_size,
            mode="eval",
            seed=17,
            num_workers=0,
            mixing_scope=mixing_scope,  # type: ignore[arg-type]
        )
        bundle = load(source, None, spec, loader_options=opts, topology=TopologySpec())
        return bundle.config.sha256()

    d_base = digest(32)
    assert d_base != digest(48)
    assert d_base != digest(32, batch_size=1)
    assert d_base != digest(32, mixing_scope="global")


def test_build_executed_config_v2_records_prefilter_sidecar_and_validates_inputs() -> (
    None
):
    spec = SyntheticV2Spec()
    opts = LoaderOptions(global_batch_size=4, mode="eval", num_workers=0)
    topo = TopologySpec()
    flt = filter_by_metadata(camera="cam-0")
    sidecar = MetadataSidecar.from_metadata(
        [{"example_id": "img-000", "camera": "cam-0"}]
    )

    cfg = build_executed_config_v2(
        spec=spec,
        source={"name": "unit", "digest": "a" * 64},
        loader_options=opts,
        topology=topo,
        backend_versions={"numpy": np.__version__, "python": "3.12"},
        pre_filter=flt,  # type: ignore[arg-type]
        pre_filter_digest="b" * 64,
        sidecar={"digest": sidecar.digest(), "immutable": True},
    )
    snap = cfg.to_dict()
    assert snap["schema_version"] == 2
    assert snap["pre_filter"]["digest"] == "b" * 64
    assert snap["sidecar"]["digest"] == sidecar.digest()
    assert list(snap["backend_versions"].keys()) == ["numpy", "python"]

    with pytest.raises(ValueError, match="mixing_scope"):
        build_executed_config_v2(
            spec=spec,
            source={"name": "unit"},
            loader_options=opts,
            topology=topo,
            backend_versions={"numpy": "2.0"},
            mixing_scope="invalid",
        )


def test_invalid_loader_or_spec_config_fails_before_reading_records() -> None:
    class _UnreadSource:
        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> dict[str, Any]:
            pytest.fail(
                f"Source record {index} should not be read before config validation"
            )

        def source_digest(self) -> str:
            return "unread"

        def get_record_metadata(self, index: int) -> dict[str, Any]:
            return {"example_id": str(index)}

    with pytest.raises(ValueError, match="image_size"):
        VisionClassificationSpec(image_size=0, num_classes=10)

    with pytest.raises(ValueError, match="metadata_mode"):
        LoaderOptions(global_batch_size=2, metadata_mode="invalid")  # type: ignore[arg-type]

    # Immutable sidecar with metadata_mode="full" fails before any record read.
    sidecar = MetadataSidecar.from_metadata([{"example_id": "0"}])
    with pytest.raises(ValueError, match="numeric_only"):
        load(
            _UnreadSource(),
            None,
            SyntheticV2Spec(),
            loader_options=LoaderOptions(
                global_batch_size=2, mode="eval", num_workers=0, metadata_mode="full"
            ),
            topology=TopologySpec(),
            sidecar=sidecar,
        )
