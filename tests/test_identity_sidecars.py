"""Identity sidecars, provenance, view descriptors, and v2 vision corruption sidecar tracking."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from justdata.core.cache import CachePolicy
from justdata.core.inventory import (
    InventoryAsset,
    InventoryRecord,
    InventorySource,
    admit_inventory,
)
from justdata.core.metadata import MetadataSidecar, derive_row_id, stable_int64_hash
from justdata.core.protocols import ArraySpec
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import load, load_inventory
import justdata.vision  # noqa: F401
from justdata.vision.host.corruptions import (
    corruption_view_descriptor,
    get_corruption_descriptor,
)
from justdata.vision.minic import CorruptedVisionSpec, create_minic_datasets
from justdata.vision.specs import (
    EvalViewConfig,
    RandAugmentConfig,
    VisionClassificationSpec,
)
from loader_harness import InMemoryRecordSource, SyntheticV2Spec


def _source(ids: list[str]) -> InMemoryRecordSource:
    records = tuple(
        {
            "features": np.full((2, 2), float(idx), dtype=np.float32),
            "label": np.int32(idx % 3),
            "metadata": {
                "example_id": rec_id,
                "source_group": "camera-a",
                "payload_identity": "sha256:abc",
                "annotation_coverage": "dense",
                "quality": np.int32(7),
            },
        }
        for idx, rec_id in enumerate(ids)
    )
    return InMemoryRecordSource(records=records, name="sidecar-src")


def test_immutable_mapping_survives_reordering_and_padded_rows() -> None:
    src_ab = _source(["revision-a", "revision-b"])
    sidecar = MetadataSidecar.from_metadata(
        src_ab.get_record_metadata(i) for i in range(len(src_ab))
    )
    original_digest = sidecar.digest()

    bundle = load(
        _source(["revision-b", "revision-a"]),
        SyntheticV2Spec(feature_shape=(2, 2)),
        loader_options=LoaderOptions(
            global_batch_size=3,
            mode="eval",
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
        sidecar=sidecar,
    )
    with bundle.iter_host() as it:
        batch = next(it)

    np.testing.assert_array_equal(batch["padding_mask"], [True, True, False])
    np.testing.assert_array_equal(
        batch["metadata"]["row_id"],
        [stable_int64_hash("revision-b"), stable_int64_hash("revision-a"), 0],
    )
    assert "example_id" not in batch["metadata"]
    assert (
        sidecar.records[stable_int64_hash("revision-a")]["annotation_coverage"]
        == "dense"
    )
    assert sidecar.digest() == original_digest


def test_zero_is_a_valid_real_key_and_padding_is_not_a_mapping() -> None:
    rec = {
        "features": np.ones((2, 2), dtype=np.float32),
        "label": np.int32(0),
        "metadata": {"example_id": np.int64(0), "source": "zero"},
    }
    source = InMemoryRecordSource(records=(rec,), name="zero-id")
    sidecar = MetadataSidecar.from_metadata([{"example_id": 0, "source": "zero"}])
    bundle = load(
        source,
        SyntheticV2Spec(feature_shape=(2, 2)),
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
        sidecar=sidecar,
    )
    with bundle.iter_host() as it:
        batch = next(it)
    np.testing.assert_array_equal(batch["metadata"]["row_id"], [0, 0])
    np.testing.assert_array_equal(batch["padding_mask"], [True, False])


@pytest.mark.parametrize(
    "metadata",
    [
        {"dataset": b"d", "split": "s", "clip_id": "c"},
        {"dataset": np.bytes_(b"d"), "split": "s", "clip_id": "c"},
        {"dataset": "d", "split": "s", "clip_id": (1, 2)},
        {"example_id": np.array(5)},
        {"example_id": np.int64(5)},
        {"example_id": b"abc"},
    ],
)
def test_worker_row_id_matches_sidecar_row_id(metadata: dict) -> None:
    sidecar_row_id, _ = MetadataSidecar().record_metadata(metadata)
    assert derive_row_id(metadata, global_record_index=99) == sidecar_row_id


# The sidecar rejects ``row_id`` as a reserved key, so explicit row IDs are
# checked against the spec directly rather than against a sidecar key.
@pytest.mark.parametrize(
    ("row_id", "expected"),
    [
        (7, 7),
        (np.int64(7), 7),
        (np.array(7), 7),
        (np.bool_(True), 99),
        (True, 99),
    ],
)
def test_derive_row_id_normalizes_explicit_row_id(
    row_id: object, expected: int
) -> None:
    assert derive_row_id({"row_id": row_id}, global_record_index=99) == expected


def test_complete_mapping_rejects_conflicts_and_hash_collisions() -> None:
    record = {"example_id": "a", "coverage": "full", "source_group": "g"}
    sidecar = MetadataSidecar.from_metadata([record, record])
    assert len(sidecar.records) == 1
    with pytest.raises(ValueError, match="Conflicting metadata"):
        MetadataSidecar.from_metadata([record, record | {"coverage": "partial"}])
    with patch("justdata.core.metadata.stable_int64_hash", return_value=5):
        with pytest.raises(ValueError, match="Conflicting"):
            MetadataSidecar.from_metadata([record, record | {"example_id": "b"}])


def test_sidecar_resume_validates_and_atomic_failure_preserves_previous_bytes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metadata.jsonl"
    first = MetadataSidecar.from_metadata([{"example_id": "a", "coverage": "full"}])
    first.write_jsonl(os.fspath(path))
    accepted = path.read_bytes()
    first.write_jsonl(os.fspath(path))
    assert path.read_bytes() == accepted

    conflict = MetadataSidecar.from_metadata(
        [{"example_id": "a", "coverage": "partial"}]
    )
    with pytest.raises(ValueError, match="Conflicting metadata"):
        conflict.write_jsonl(os.fspath(path))
    assert path.read_bytes() == accepted

    second = MetadataSidecar.from_metadata([{"example_id": "b", "coverage": "full"}])
    with patch(
        "justdata.core.metadata.os.replace", side_effect=OSError("write failed")
    ):
        with pytest.raises(OSError, match="write failed"):
            second.write_jsonl(os.fspath(path))
    assert path.read_bytes() == accepted
    assert sorted(tmp_path.iterdir()) == [path]

    second.write_jsonl(os.fspath(path))
    assert len(MetadataSidecar.read_jsonl(os.fspath(path)).records) == 2
    with pytest.raises(FileExistsError):
        second.write_jsonl(os.fspath(path), policy="create")
    second.write_jsonl(os.fspath(path), policy="overwrite")
    assert len(MetadataSidecar.read_jsonl(os.fspath(path)).records) == 1


def test_legacy_sidecar_lacking_identity_evidence_cannot_validate_immutable_rows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "old.jsonl"
    old = MetadataSidecar()
    old.add(7, {"source": "old"})
    old.write_jsonl(os.fspath(path))
    reloaded = MetadataSidecar.read_jsonl(os.fspath(path))
    assert reloaded.records[7] == {"source": "old"}

    reloaded.immutable = True
    with pytest.raises(ValueError, match="full identity evidence"):
        reloaded.record_metadata({"example_id": 7, "source": "old"})

    resumed = MetadataSidecar(path=path, policy="resume")
    with pytest.raises(ValueError, match="rebuild the artifact"):
        resumed.record_metadata({"example_id": 7, "source": "old"})


@pytest.mark.parametrize(
    ("identity_metadata", "row_key"),
    [
        ({"camera": "front"}, "revision/a"),
        (
            {"dataset": "dcase2025", "split": "validation", "clip_id": "clip-a"},
            "dcase2025::validation::clip-a",
        ),
    ],
    ids=["example_id", "composite_identity"],
)
def test_inventory_mapping_carries_source_and_payload_provenance(
    tmp_path: Path, identity_metadata: dict[str, str], row_key: str
) -> None:
    payload = tmp_path / "source.bin"
    payload.write_bytes(b"verified payload")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    source = InventorySource(
        splits={
            "validation": [
                InventoryRecord(
                    "revision/a",
                    assets={"payload": InventoryAsset(payload, digest)},
                    metadata={"coverage": "dense", "quality": 7},
                )
            ]
        },
        reader=lambda _payloads, metadata: {
            "features": np.full((2, 2), float(metadata["quality"]), dtype=np.float32),
            "label": np.int32(0),
            "metadata": dict(identity_metadata),
        },
    )
    admitted = admit_inventory(
        {"camera-a": source},
        {"camera-a": ["validation"]},
        inventory_id="static-inventory",
        snapshot_dir=tmp_path / "inventory",
        output_signature={
            "features": ArraySpec((2, 2), "float32"),
            "label": ArraySpec((), "int32"),
            "metadata": {key: ArraySpec((), "string") for key in identity_metadata},
        },
    )
    sidecar = MetadataSidecar.from_inventory(admitted)
    row_id = stable_int64_hash(row_key)
    provenance = sidecar.records[row_id]["source_record"]
    assert provenance["record_id"] == "revision/a"
    assert provenance["source"] == "camera-a"
    assert provenance["split"] == "validation"
    assert provenance["metadata"]["coverage"] == "dense"
    assert provenance["assets"][0]["role"] == "payload"
    assert provenance["assets"][0]["sha256"] == digest

    bundle = load_inventory(
        admitted,
        SyntheticV2Spec(feature_shape=(2, 2)),
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=0,
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
        sidecar=sidecar,
    )
    with bundle.iter_host() as it:
        batch = next(it)
    np.testing.assert_array_equal(batch["metadata"]["row_id"], [row_id, 0])
    np.testing.assert_array_equal(batch["padding_mask"], [True, False])
    assert bundle.config.to_dict()["sidecar"] == {
        "immutable": True,
        "path": None,
        "policy": "resume",
    }
    admitted.close()


def test_cached_pipeline_rejects_missing_or_conflicting_immutable_sidecar(
    tmp_path: Path,
) -> None:
    cache = CachePolicy(
        tmp_path / "cached_sidecar",
        cutpoint="host_ready",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    source = _source(["revision-a"])
    meta = source.get_record_metadata(0)
    original = MetadataSidecar.from_metadata([meta])
    changed = MetadataSidecar.from_metadata(
        [dict(meta) | {"annotation_coverage": "partial"}]
    )
    missing = MetadataSidecar.from_metadata([dict(meta) | {"example_id": "other"}])
    opts = LoaderOptions(
        global_batch_size=1,
        mode="eval",
        num_workers=0,
        metadata_mode="numeric_only",
    )
    spec = SyntheticV2Spec(feature_shape=(2, 2))

    ok_bundle = load(
        source,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        cache=cache,
        sidecar=original,
    )
    with ok_bundle.iter_device(prefetch=0) as it:
        assert len(list(it)) == 1

    bad_missing = load(
        source,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        cache=cache,
        sidecar=missing,
    )
    with pytest.raises(ValueError, match="Unknown sidecar ID"):
        with bad_missing.iter_device(prefetch=0) as it:
            _ = list(it)

    bad_changed = load(
        source,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        cache=cache,
        sidecar=changed,
    )
    with pytest.raises(ValueError, match="Conflicting metadata"):
        with bad_changed.iter_device(prefetch=0) as it:
            _ = list(it)


def _v2_vision_source(num_examples: int = 5) -> InMemoryRecordSource:
    records = []
    for idx in range(num_examples):
        img = (
            ((np.arange(24 * 24 * 3, dtype=np.int32) + idx * 17) % 256)
            .astype(np.uint8)
            .reshape(24, 24, 3)
        )
        records.append(
            {
                "image": img,
                "label": np.int64(idx % 4),
                "metadata": {
                    "example_id": f"vision-rec-{idx:03d}",
                    "camera": f"cam-{idx % 2}",
                    "quality": np.int32(idx + 1),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="vision_sidecar_test")


def test_v2_vision_corruption_sidecar_records_2_0_0_view_descriptors(
    tmp_path: Path,
) -> None:
    source = _v2_vision_source(5)
    spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=None,
        num_classes=4,
        normalize_image=False,
        permute_image=True,
    )
    opts = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        seed=11,
        num_workers=0,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )
    topo = TopologySpec()
    descriptor = get_corruption_descriptor("noise", "2.0.0")
    expected_view = corruption_view_descriptor(descriptor, severity=2, domain="image")
    expected_view_id = MetadataSidecar.view_key(expected_view)

    # (a) File-backed streaming sidecar on iter_host
    host_path = tmp_path / "host_views.jsonl"
    host_sidecar = MetadataSidecar(path=host_path, policy="create")
    bundle = create_minic_datasets(
        source,
        spec,
        corruption_types="noise",
        severity=2,
        loader_options=opts,
        topology=topo,
        sidecar=host_sidecar,
    )
    with bundle.iter_host() as it:
        batches = list(it)
    assert len(batches) == 2
    assert "camera" not in batches[0]["metadata"]
    np.testing.assert_array_equal(
        batches[1]["padding_mask"], [True, False, False, False]
    )
    np.testing.assert_array_equal(
        batches[1]["metadata"]["view_id"], [expected_view_id, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        batches[1]["metadata"]["row_id"],
        [stable_int64_hash("vision-rec-004"), 0, 0, 0],
    )
    assert host_path.is_file()
    reloaded = MetadataSidecar.read_jsonl(os.fspath(host_path))
    assert len(reloaded.records) == 5
    assert len(reloaded.view_records) == 5
    for idx in range(5):
        rid = stable_int64_hash(f"vision-rec-{idx:03d}")
        assert reloaded.view_records[(rid, expected_view_id)] == expected_view
        assert (
            reloaded.view_records[(rid, expected_view_id)]["corruption_version"]
            == "2.0.0"
        )

    # (b) iter_device and iter_ready populate identical view_records without strings on device
    dev_sidecar = MetadataSidecar()
    dev_bundle = create_minic_datasets(
        source,
        spec,
        corruption_types="noise",
        severity=2,
        loader_options=opts,
        topology=topo,
        sidecar=dev_sidecar,
    )
    with dev_bundle.iter_device(prefetch=1) as dev_it:
        dev_batches = list(dev_it)
    assert len(dev_batches) == 2
    assert len(dev_sidecar.view_records) == 5
    assert all(v == expected_view for v in dev_sidecar.view_records.values())

    ready_sidecar = MetadataSidecar()
    ready_bundle = create_minic_datasets(
        source,
        spec,
        corruption_types="noise",
        severity=2,
        loader_options=opts,
        topology=topo,
        sidecar=ready_sidecar,
    )
    with ready_bundle.iter_ready(prefetch=1) as ready_it:
        ready_batches = list(ready_it)
    assert len(ready_batches) == 2
    assert ready_batches[0]["image"].shape == (4, 3, 16, 16)
    assert len(ready_sidecar.view_records) == 5
    assert all(v == expected_view for v in ready_sidecar.view_records.values())


def test_v2_vision_corruption_immutable_sidecar_validates_views_and_cache(
    tmp_path: Path,
) -> None:
    source = _v2_vision_source(4)
    spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=None,
        num_classes=4,
        normalize_image=False,
    )
    opts = LoaderOptions(
        global_batch_size=2,
        mode="eval",
        seed=5,
        num_workers=0,
        metadata_mode="numeric_only",
    )
    topo = TopologySpec()
    blur_desc = get_corruption_descriptor("blur", "2.0.0")
    blur_view = corruption_view_descriptor(blur_desc, severity=3, domain="image")

    records = [source.get_record_metadata(i) for i in range(len(source))]
    valid_sidecar = MetadataSidecar()
    for rec in records:
        valid_sidecar.record_metadata(rec, view_metadata=blur_view)
    valid_sidecar.immutable = True

    cache = CachePolicy(
        tmp_path / "blur_cache",
        cutpoint="host_preprocessed",
        max_bytes=64 * 1024 * 1024,
        max_examples=100,
    )
    bundle = create_minic_datasets(
        source,
        spec,
        corruption_types="blur",
        severity=3,
        loader_options=opts,
        topology=topo,
        cache=cache,
        sidecar=valid_sidecar,
    )
    with bundle.iter_ready(prefetch=1) as it:
        assert len(list(it)) == 2

    no_view_sidecar = MetadataSidecar.from_metadata(records)
    bad_bundle = create_minic_datasets(
        source,
        spec,
        corruption_types="blur",
        severity=3,
        loader_options=opts,
        topology=topo,
        sidecar=no_view_sidecar,
    )
    with pytest.raises(ValueError, match="Unknown or conflicting sidecar view"):
        with bad_bundle.iter_device(prefetch=1) as bad_it:
            list(bad_it)


def test_v2_executed_config_hashes_2_0_0_corruption_descriptors() -> None:
    source = _v2_vision_source(4)
    spec = VisionClassificationSpec(image_size=16, val_resize_size=None, num_classes=4)
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=0, num_workers=0)
    topo = TopologySpec()

    bundles = create_minic_datasets(
        source,
        spec,
        corruption_types=("blur", "gaussian_noise", "haze"),
        severity=2,
        loader_options=opts,
        topology=topo,
    )
    sev4_haze = create_minic_datasets(
        source,
        spec,
        corruption_types="haze",
        severity=4,
        loader_options=opts,
        topology=topo,
    )

    digests = set()
    preset_hashes = set()
    for name, bundle in zip(("blur", "gaussian_noise", "haze"), bundles, strict=True):
        desc = get_corruption_descriptor(name, "2.0.0")
        cfg = bundle.config.to_dict()
        assert cfg["schema_version"] == 2
        spec_dict = cfg["pipeline"]["spec"]
        assert spec_dict["corruption_name"] == name
        assert spec_dict["corruption_version"] == "2.0.0"
        assert spec_dict["corruption_identity"] == desc.identity
        assert spec_dict["severity"] == 2
        digests.add(bundle.config.sha256())
        preset_hashes.add(bundle.spec.preset_hash())

    digests.add(sev4_haze.config.sha256())
    preset_hashes.add(sev4_haze.spec.preset_hash())
    assert len(digests) == 4
    assert len(preset_hashes) == 4


def test_corrupted_vision_spec_json_and_dict_roundtrip() -> None:
    base = VisionClassificationSpec(
        image_size=32,
        val_resize_size=36,
        num_classes=10,
        ra_config=RandAugmentConfig(num_layers=2, magnitude=7.0),
        eval_view_config=EvalViewConfig(mode="multi_crop", num_crops=5),
    )
    desc = get_corruption_descriptor("haze", "2.0.0")
    spec = CorruptedVisionSpec(
        base_spec=base,
        corruption_name=desc.name,
        corruption_version=desc.version,
        corruption_identity=desc.identity,
        severity=3,
    )

    from_dict = CorruptedVisionSpec.from_dict(spec.to_dict())
    from_json = CorruptedVisionSpec.from_json(spec.to_json())
    assert from_dict == spec
    assert from_json == spec
    assert from_dict.preset_hash() == spec.preset_hash()
    assert from_json.preset_hash() == spec.preset_hash()

    bad_type = spec.to_dict() | {"base_spec_type": "builtins.dict"}
    with pytest.raises((TypeError, ValueError), match="PipelineSpec"):
        CorruptedVisionSpec.from_dict(bad_type)

    missing_type = spec.to_dict()
    missing_type.pop("base_spec_type")
    with pytest.raises(ValueError, match="base_spec_type"):
        CorruptedVisionSpec.from_dict(missing_type)

    non_spec_justdata = spec.to_dict() | {
        "base_spec_type": "justdata.core.specs.LoaderOptions"
    }
    with pytest.raises(TypeError, match="PipelineSpec"):
        CorruptedVisionSpec.from_dict(non_spec_justdata)


def test_immutable_sidecar_rejects_direct_mutation_and_aligns_numeric_views(
    tmp_path: Path,
) -> None:
    # 1. Direct construction with immutable=True rejects add/add_view/add_view_metadata.
    empty_imm = MetadataSidecar(immutable=True)
    with pytest.raises(ValueError, match="immutable"):
        empty_imm.add(1, {"example_id": 1}, identity={"example_id": 1})
    with pytest.raises(ValueError, match="immutable"):
        empty_imm.add_view(1, 2, {"severity": 1})
    with pytest.raises(ValueError, match="immutable"):
        empty_imm.add_view_metadata(1, {"severity": 1})

    # 2. from_metadata finishes populating and locks immutability.
    from_meta = MetadataSidecar.from_metadata([{"example_id": "a", "tag": "x"}])
    assert from_meta.immutable is True
    orig_digest = from_meta.digest()
    with pytest.raises(ValueError, match="immutable"):
        from_meta.add(99, {"example_id": 99}, identity={"example_id": 99})
    with pytest.raises(ValueError, match="immutable"):
        from_meta.add_view(stable_int64_hash("a"), 7, {"severity": 2})
    with pytest.raises(ValueError, match="immutable"):
        from_meta.add_view_metadata(stable_int64_hash("a"), {"severity": 2})
    assert from_meta.digest() == orig_digest

    # 3. from_inventory finishes populating and locks immutability.
    payload = tmp_path / "sample.bin"
    payload.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    inv_src = InventorySource(
        splits={
            "eval": [
                InventoryRecord(
                    "inv-a",
                    assets={"payload": InventoryAsset(payload, digest)},
                    metadata={"quality": 3},
                )
            ]
        },
        reader=lambda _p, _m: {
            "features": np.ones((2, 2), dtype=np.float32),
            "label": np.int32(0),
        },
    )
    admitted = admit_inventory(
        {"src": inv_src},
        {"src": ["eval"]},
        inventory_id="imm-inv",
        snapshot_dir=tmp_path / "imm_inv",
        output_signature={
            "features": ArraySpec((2, 2), "float32"),
            "label": ArraySpec((), "int32"),
        },
    )
    try:
        from_inv = MetadataSidecar.from_inventory(admitted)
        assert from_inv.immutable is True
        inv_digest = from_inv.digest()
        with pytest.raises(ValueError, match="immutable"):
            from_inv.add(10, {"example_id": 10}, identity={"example_id": 10})
        with pytest.raises(ValueError, match="immutable"):
            from_inv.add_view_metadata(stable_int64_hash("inv-a"), {"severity": 1})
        assert from_inv.digest() == inv_digest
    finally:
        admitted.close()

    # 4. record_metadata records and validates numeric-only non-empty views, and ignores {}.
    numeric_view = {"severity": 2, "crop_index": 1}
    expected_vid = MetadataSidecar.view_key(numeric_view)
    sc = MetadataSidecar()
    row_id, vid = sc.record_metadata(
        {"example_id": "rec-0", "score": 1}, view_metadata=numeric_view
    )
    assert vid == expected_vid
    assert sc.view_records[(row_id, expected_vid)] == numeric_view

    row_id_empty, vid_empty = sc.record_metadata(
        {"example_id": "rec-0", "score": 1}, view_metadata={}
    )
    assert row_id_empty == row_id
    assert vid_empty == 0
    assert len(sc.view_records) == 1

    sc.immutable = True
    assert sc.record_metadata(
        {"example_id": "rec-0", "score": 1}, view_metadata=numeric_view
    ) == (row_id, expected_vid)
    with pytest.raises(ValueError, match="Unknown or conflicting sidecar view"):
        sc.record_metadata(
            {"example_id": "rec-0", "score": 1},
            view_metadata={"severity": 3, "crop_index": 1},
        )
