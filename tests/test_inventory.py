"""Strict offline inventory admission, verification, and v2 loading."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import socket
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
import pytest

from justdata.core.filters import filter_by_metadata
from justdata.core.inventory import (
    InventoryAsset,
    InventoryFilter,
    InventoryLoadError,
    InventoryRecord,
    InventorySource,
    admit_inventory,
    open_inventory,
)
from justdata.core.protocols import ArraySpec, BatchSchema
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import load_inventory
from loader_harness import SyntheticV2Spec


def _reader(payloads: dict[str, bytes], metadata: dict[str, Any]) -> dict[str, Any]:
    del metadata
    return {"x": np.int32(int(payloads["value"].decode("utf-8")))}


def _source(
    tmp_path: Path,
    values: tuple[Any, ...] | list[Any] = (7, 3, 9),
    *,
    prefix: str = "row",
    reader: Any = _reader,
) -> InventorySource:
    records = []
    for index, value in enumerate(values):
        path = tmp_path / f"{prefix}-{index}.bin"
        content = str(value).encode("utf-8")
        path.write_bytes(content)
        records.append(
            InventoryRecord(
                f"{prefix}-{index}",
                {"value": InventoryAsset(path, hashlib.sha256(content).hexdigest())},
                {"ordinal": index},
            )
        )
    return InventorySource({"test": records}, reader)


def _admit(tmp_path: Path, source: InventorySource | None = None, **kwargs: Any):
    source = source if source is not None else _source(tmp_path)
    options: dict[str, Any] = {
        "inventory_id": "fixture-revision-1",
        "snapshot_dir": tmp_path / "snapshot",
        "output_signature": {"x": ArraySpec((), "int32")},
    }
    options.update(kwargs)
    return admit_inventory({"local": source}, {"local": ["test"]}, **options)


def _rows(inventory) -> list[dict[str, Any]]:
    return [inventory[i] for i in range(len(inventory))]


def _ids(inventory) -> list[str]:
    return [
        inventory.get_record_metadata(i)["example_id"] for i in range(len(inventory))
    ]


def _png_bytes(width: int = 3, height: int = 2, color: int = 1) -> bytes:
    buf = io.BytesIO()
    arr = np.full((height, width, 3), color, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_offline_ordered_snapshot_survives_source_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(tmp_path)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Local admission attempted networking")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    admitted = _admit(tmp_path, source)
    for record in source.splits["test"]:
        Path(record.assets["value"].path).unlink()

    with open_inventory(admitted.path, verify_sha256=True) as reopened:
        assert _ids(reopened) == ["row-0", "row-1", "row-2"]
        assert [int(row["x"]) for row in _rows(reopened)] == [7, 3, 9]
        assert len(reopened) == 3
        assert reopened.report == admitted.report
        assert reopened.report["complete"] is True
        assert (
            reopened.report["requested_count"] == reopened.report["retained_count"] == 3
        )
        assert reopened.report["excluded_count"] == 0
        assert reopened.report["failures"] == []
        assert reopened.report["splits"][0]["requested_ids"] == _ids(reopened)
    admitted.close()


def test_admitted_inventory_source_hooks_read_manifest_without_opening_files(
    tmp_path: Path,
) -> None:
    """Columnar paths and keys come from the manifest; releasing keeps it readable."""
    from justdata.core.protocols import (
        SourceProvenance,
        describe_source_tree,
        get_source_provenance,
    )

    admitted = _admit(tmp_path)
    try:
        paths = admitted.metadata_column_paths()
        assert list(paths.values()) == [("example_id",)]
        assert admitted.record_keys() == frozenset({"x", "metadata"})
        assert admitted._store is None
        assert get_source_provenance(admitted) == SourceProvenance(
            "verified", admitted.source_digest()
        )
        assert describe_source_tree(admitted) == {
            "kind": "admitted_inventory",
            "inventory_id": "fixture-revision-1",
            "num_examples": 3,
            "provenance": "verified",
        }

        batches = list(admitted.iter_metadata_batches(list(paths)))
        assert [b.column(0).to_pylist() for b in batches] == [
            ["row-0", "row-1", "row-2"]
        ]
        assert int(admitted[1]["x"]) == 3
        admitted.release_handles()
        store = admitted._get_store()
        assert store._records_source is None and store._metadata_source is None
        assert int(admitted[2]["x"]) == 9
    finally:
        admitted.close()


def test_requested_source_split_and_record_order(tmp_path: Path) -> None:
    first = _source(tmp_path, [1, 2], prefix="first")
    second = _source(tmp_path, [3, 4], prefix="second")
    first = replace(
        first, splits={"a": first.splits["test"][:1], "b": first.splits["test"][1:]}
    )
    admitted = admit_inventory(
        {"first": first, "second": second},
        {"second": ["test"], "first": ["b", "a"]},
        inventory_id="ordered",
        snapshot_dir=tmp_path / "snapshot",
        output_signature={"x": ArraySpec((), "int32")},
    )
    assert _ids(admitted) == ["second-0", "second-1", "first-1", "first-0"]
    admitted.close()


def test_two_sources_one_unavailable_fails_before_reading(tmp_path: Path) -> None:
    def unread(*args: Any) -> dict[str, Any]:
        pytest.fail("Preflight must validate all sources before reading")

    source = _source(tmp_path, reader=unread)
    with pytest.raises(InventoryLoadError) as caught:
        admit_inventory(
            {"available": source},
            {"available": ["test"], "unavailable": ["test"]},
            inventory_id="two-sources",
            snapshot_dir=tmp_path / "snapshot",
            output_signature={"x": ArraySpec((), "int32")},
        )
    assert caught.value.issue["code"] == "missing_source"
    assert caught.value.issue["source"] == "unavailable"
    assert caught.value.report["complete"] is False
    assert not (tmp_path / "snapshot").exists()


def test_second_source_failure_never_returns_successful_subset(tmp_path: Path) -> None:
    first = _source(tmp_path, [1], prefix="first")
    second = _source(tmp_path, [2], prefix="second")
    Path(second.splits["test"][0].assets["value"].path).unlink()
    with pytest.raises(InventoryLoadError) as caught:
        admit_inventory(
            {"first": first, "second": second},
            {"first": ["test"], "second": ["test"]},
            inventory_id="two-sources",
            snapshot_dir=tmp_path / "snapshot",
            output_signature={"x": ArraySpec((), "int32")},
        )
    assert caught.value.issue["source"] == "second"
    assert caught.value.issue["record_id"] == "second-0"
    assert caught.value.report["retained_count"] == 1
    assert caught.value.report["requested_count"] == 2
    assert not (tmp_path / "snapshot").exists()


@pytest.mark.parametrize(
    ("splits", "code"),
    [
        ([], "invalid_splits"),
        (["missing"], "missing_split"),
        (["test", "test"], "invalid_splits"),
        ([""], "invalid_splits"),
        ("test", "invalid_splits"),
    ],
)
def test_missing_or_empty_split_declarations_fail(
    tmp_path: Path, splits: Any, code: str
) -> None:
    with pytest.raises(InventoryLoadError) as caught:
        admit_inventory(
            {"local": _source(tmp_path)},
            {"local": splits},
            inventory_id="splits",
            snapshot_dir=tmp_path / "snapshot",
            output_signature={"x": ArraySpec((), "int32")},
        )
    assert caught.value.issue["code"] == code
    assert caught.value.issue["source"] == "local"
    assert not (tmp_path / "snapshot").exists()


def test_explicitly_empty_split_succeeds(tmp_path: Path) -> None:
    source = InventorySource({"test": ()}, lambda *_: pytest.fail("Empty source read"))
    admitted = _admit(
        tmp_path,
        source,
        output_signature={
            "features": ArraySpec((4, 4), "float32"),
            "label": ArraySpec((), "int32"),
        },
    )
    assert _rows(admitted) == []
    with open_inventory(admitted.path) as reopened:
        assert _rows(reopened) == []
    assert admitted.report["complete"] is True
    assert admitted.report["splits"][0]["requested_count"] == 0
    assert len(admitted) == 0

    bundle = load_inventory(
        admitted,
        SyntheticV2Spec(),
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    assert bundle.cardinality == 0
    with bundle.iter_host() as it:
        assert list(it) == []
    admitted.close()


@pytest.mark.parametrize("across_sources", [False, True])
def test_duplicate_ids_rejected_before_payload_io(
    tmp_path: Path, across_sources: bool
) -> None:
    source = _source(tmp_path, [1])
    if across_sources:
        sources, splits = {"a": source, "b": source}, {"a": ["test"], "b": ["test"]}
    else:
        source = replace(source, splits={"test": list(source.splits["test"]) * 2})
        sources, splits = {"a": source}, {"a": ["test"]}
    Path(source.splits["test"][0].assets["value"].path).unlink()
    with pytest.raises(InventoryLoadError) as caught:
        admit_inventory(
            sources,
            splits,
            inventory_id="duplicates",
            snapshot_dir=tmp_path / "snapshot",
            output_signature={"x": ArraySpec((), "int32")},
        )
    assert caught.value.issue["code"] == "duplicate_id"
    assert caught.value.issue["record_id"] == "row-0"
    assert not (tmp_path / "snapshot").exists()


def test_changed_source_bytes_fail_with_expected_actual_digests(tmp_path: Path) -> None:
    source = _source(tmp_path)
    path = Path(source.splits["test"][1].assets["value"].path)
    path.write_bytes(b"different content")
    with pytest.raises(InventoryLoadError) as caught:
        _admit(tmp_path, source)
    issue = caught.value.issue
    assert issue["code"] == "digest_mismatch"
    assert issue["record_id"] == "row-1"
    assert issue["path"] == str(path.absolute())
    assert issue["expected"] == hashlib.sha256(b"3").hexdigest()
    assert issue["actual"] == hashlib.sha256(b"different content").hexdigest()
    assert caught.value.report["retained_count"] == 1
    assert not (tmp_path / "snapshot").exists()


def test_reader_receives_verified_bytes_without_reopening(tmp_path: Path) -> None:
    source = _source(tmp_path, [17])
    path = Path(source.splits["test"][0].assets["value"].path)

    def reader(payloads: dict[str, bytes], metadata: dict[str, Any]) -> dict[str, Any]:
        path.write_bytes(b"99")
        return _reader(payloads, metadata)

    admitted = _admit(tmp_path, replace(source, reader=reader))
    assert int(_rows(admitted)[0]["x"]) == 17
    with pytest.raises(InventoryLoadError, match="digest_mismatch"):
        _admit(tmp_path, source, snapshot_dir=tmp_path / "readmission")
    with open_inventory(admitted.path) as reopened:
        assert int(_rows(reopened)[0]["x"]) == 17
    admitted.close()


def test_decode_failure_is_attributed_and_unpublished(tmp_path: Path) -> None:
    records = []
    for index, content in enumerate([_png_bytes(), b"corrupt png"]):
        path = tmp_path / f"{index}.png"
        path.write_bytes(content)
        records.append(
            InventoryRecord(
                f"image-{index}",
                {"image": InventoryAsset(path, hashlib.sha256(content).hexdigest())},
            )
        )

    def decode(payloads: dict[str, bytes], metadata: dict[str, Any]) -> dict[str, Any]:
        del metadata
        with Image.open(io.BytesIO(payloads["image"])) as img:
            return {"image": np.asarray(img.convert("RGB"), dtype=np.uint8)}

    with pytest.raises(InventoryLoadError) as caught:
        _admit(
            tmp_path,
            InventorySource({"test": records}, decode),
            output_signature={"image": ArraySpec((None, None, 3), "uint8")},
        )
    assert caught.value.issue["code"] == "reader_failed"
    assert caught.value.issue["source"] == "local"
    assert caught.value.issue["split"] == "test"
    assert caught.value.issue["record_id"] == "image-1"
    assert isinstance(caught.value.__cause__, UnidentifiedImageError)
    assert caught.value.report["retained_count"] == 1
    assert caught.value.report["complete"] is False
    json.dumps(caught.value.to_dict(), allow_nan=False)
    assert not (tmp_path / "snapshot").exists()


@pytest.mark.parametrize(
    "reader",
    [
        lambda *_: None,
        lambda *_: {"other": np.int32(1)},
        lambda *_: {"x": np.int64(1)},
        lambda *_: {"x": np.array([1], dtype=np.int32)},
        lambda *_: {"x": np.int32(1), "metadata": {"example_id": "wrong"}},
    ],
)
def test_invalid_records_are_not_coerced_or_dropped(
    tmp_path: Path, reader: Any
) -> None:
    with pytest.raises(InventoryLoadError) as caught:
        _admit(tmp_path, _source(tmp_path, [1], reader=reader))
    assert caught.value.issue["code"] == "invalid_record"
    assert caught.value.issue["record_id"] == "row-0"
    assert not (tmp_path / "snapshot").exists()


def test_callable_adapter_transforms_records_and_noncallable_rejected(
    tmp_path: Path,
) -> None:
    bad_source = replace(_source(tmp_path, [3]), adapter="legacy:name")  # type: ignore[arg-type]
    with pytest.raises(InventoryLoadError) as caught:
        _admit(tmp_path, bad_source)
    assert caught.value.issue["code"] == "invalid_declaration"

    good_source = replace(
        _source(tmp_path, [3]),
        adapter=lambda sample: {"x": np.int32(int(sample["x"]) + 1)},
    )
    admitted = _admit(tmp_path, good_source)
    assert int(_rows(admitted)[0]["x"]) == 4
    assert _ids(admitted) == ["row-0"]
    admitted.close()


@pytest.mark.parametrize("hook", ["adapter", "validate"])
def test_callback_failures_preserve_cause_and_record(tmp_path: Path, hook: str) -> None:
    cause = RuntimeError("domain validation failed")

    def fail(sample: dict[str, Any]) -> Any:
        del sample
        raise cause

    source = replace(_source(tmp_path, [1]), **{hook: fail})
    with pytest.raises(InventoryLoadError) as caught:
        _admit(tmp_path, source)
    assert caught.value.__cause__ is cause
    assert caught.value.issue["code"] == (
        "adapter_failed" if hook == "adapter" else "invalid_record"
    )
    assert caught.value.issue["record_id"] == "row-0"


@pytest.mark.parametrize("keep_none", [False, True])
def test_declared_selection_reconciles_actual_identities(
    tmp_path: Path, keep_none: bool
) -> None:
    selection = InventoryFilter(
        "value-above-five",
        "1.0",
        predicate=lambda sample: bool(int(sample["x"]) > (100 if keep_none else 5)),
    )
    admitted = _admit(tmp_path, selection=selection)
    expected = [] if keep_none else ["row-0", "row-2"]
    group = admitted.report["splits"][0]
    assert group["requested_ids"] == ["row-0", "row-1", "row-2"]
    assert group["retained_ids"] == _ids(admitted) == expected
    assert group["excluded_ids"] == (
        ["row-0", "row-1", "row-2"] if keep_none else ["row-1"]
    )
    assert admitted.report["retained_count"] == len(expected)
    assert admitted.report["excluded_count"] == 3 - len(expected)
    assert admitted.report["selection"] == {
        "inventory_id": "fixture-revision-1",
        "filters": [{"name": "value-above-five", "version": "1.0"}],
    }
    with open_inventory(admitted.path) as reopened:
        assert reopened.report == admitted.report
    admitted.close()


def test_filter_cannot_hide_bad_record_or_mutate_snapshot(tmp_path: Path) -> None:
    source = _source(tmp_path, [1, "invalid"])
    with pytest.raises(InventoryLoadError, match="reader_failed"):
        _admit(
            tmp_path,
            source,
            selection=InventoryFilter("exclude-all", "1.0", predicate=lambda _: False),
        )

    def mutating_filter(sample: dict[str, Any]) -> bool:
        sample["x"] = np.int32(99)
        sample["metadata"]["example_id"] = "wrong"
        return True

    admitted = _admit(
        tmp_path,
        _source(tmp_path, [1]),
        selection=InventoryFilter("keep", "1.0", predicate=mutating_filter),
    )
    assert _ids(admitted) == ["row-0"]
    assert int(_rows(admitted)[0]["x"]) == 1
    admitted.close()


@pytest.mark.parametrize(
    "predicate",
    [
        lambda _: 1,
        lambda _: [True],
        lambda _: (_ for _ in ()).throw(RuntimeError("bad filter")),
    ],
)
def test_filter_failure_is_not_exclusion(tmp_path: Path, predicate: Any) -> None:
    with pytest.raises(InventoryLoadError) as caught:
        _admit(
            tmp_path, selection=InventoryFilter("broken", "1.0", predicate=predicate)
        )
    assert caught.value.issue["code"] == "filter_failed"
    assert caught.value.issue["record_id"] == "row-0"
    assert caught.value.report["excluded_count"] == 0


def test_variable_shapes_and_unicode_ids_roundtrip(tmp_path: Path) -> None:
    records = [
        InventoryRecord(f"échantillon-{i}", metadata={"size": i + 1}) for i in range(3)
    ]
    source = InventorySource(
        {"test": records},
        lambda _, metadata: {"x": np.arange(metadata["size"], dtype=np.int32)},
    )
    admitted = _admit(
        tmp_path, source, output_signature={"x": ArraySpec((None,), "int32")}
    )
    with open_inventory(admitted.path, verify_sha256=True) as reopened:
        assert _ids(reopened) == [r.record_id for r in records]
        assert [row["x"].tolist() for row in _rows(reopened)] == [
            [0],
            [0, 1],
            [0, 1, 2],
        ]
    admitted.close()


@pytest.mark.parametrize("artifact", ["records.arrow", "metadata.arrow", "report.json"])
def test_snapshot_artifact_corruption_is_detected(
    tmp_path: Path, artifact: str
) -> None:
    admitted = _admit(tmp_path)
    admitted.close()
    path = admitted.path / artifact
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(InventoryLoadError) as caught:
        open_inventory(admitted.path, verify_sha256=True)
    assert caught.value.issue["code"] == "snapshot_digest_mismatch"


def test_incomplete_snapshot_and_existing_destination_protection(
    tmp_path: Path,
) -> None:
    pending = tmp_path / "incomplete"
    pending.mkdir()
    (pending / "manifest.pending").write_text("{}", encoding="utf-8")
    with pytest.raises(InventoryLoadError, match="invalid_snapshot"):
        open_inventory(pending)
    assert (pending / "manifest.pending").read_text(encoding="utf-8") == "{}"

    source = _source(tmp_path)
    admitted = _admit(tmp_path, source)
    contents = {p.name: p.read_bytes() for p in admitted.path.iterdir()}
    with pytest.raises(InventoryLoadError, match="snapshot_exists"):
        _admit(tmp_path, source)
    assert contents == {p.name: p.read_bytes() for p in admitted.path.iterdir()}
    admitted.close()


@pytest.mark.parametrize(
    "change", ["disposition", "missing", "count", "selection", "failures"]
)
def test_reopen_rejects_inconsistent_report_even_with_updated_digest(
    tmp_path: Path, change: str
) -> None:
    admitted = _admit(tmp_path)
    admitted.close()
    report = json.loads((admitted.path / "report.json").read_text(encoding="utf-8"))
    if change == "disposition":
        report["records"][0]["disposition"] = "excluded"
    elif change == "missing":
        report["records"].pop()
    elif change == "count":
        report["retained_count"] -= 1
    elif change == "selection":
        report["selection"] = {
            "inventory_id": "wrong",
            "filters": [{"name": "rule", "version": "1.0"}],
        }
    else:
        report["failures"] = "invalid failure list"
    payload = json.dumps(report).encode("utf-8")
    (admitted.path / "report.json").write_bytes(payload)
    manifest_path = admitted.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["fingerprint"] = hashlib.sha256(payload).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(InventoryLoadError, match="invalid_snapshot"):
        open_inventory(admitted.path, verify_sha256=True)


@pytest.mark.parametrize("verify_sha256", [True, False])
def test_reopen_rejects_manifest_without_report_fingerprint(
    tmp_path: Path, verify_sha256: bool
) -> None:
    admitted = _admit(tmp_path)
    admitted.close()
    manifest_path = admitted.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["fingerprint"] = ""
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    with pytest.raises(InventoryLoadError) as caught:
        open_inventory(admitted.path, verify_sha256=verify_sha256)
    assert caught.value.issue["code"] == "invalid_snapshot"
    assert "fingerprint" in caught.value.issue["message"]


@pytest.mark.parametrize("kind", ["digest", "metadata", "identity_schema", "selection"])
def test_invalid_declarations_fail_before_reading(tmp_path: Path, kind: str) -> None:
    def unread(*_: Any) -> dict[str, Any]:
        pytest.fail("Invalid declarations must fail before payload I/O")

    source = _source(tmp_path, [1], reader=unread)
    options: dict[str, Any] = {}
    if kind == "digest":
        record = source.splits["test"][0]
        record = replace(
            record, assets={"value": replace(record.assets["value"], sha256="short")}
        )
        source = replace(source, splits={"test": [record]})
    elif kind == "metadata":
        source = replace(
            source,
            splits={
                "test": [
                    replace(source.splits["test"][0], metadata={"bad": float("nan")})
                ]
            },
        )
    elif kind == "identity_schema":
        options["output_signature"] = BatchSchema(
            {
                "x": ArraySpec((), "int32"),
                "metadata": BatchSchema({"example_id": ArraySpec((), "int64")}),
            }
        )
    else:
        options["selection"] = "not-a-filter"
    with pytest.raises(InventoryLoadError) as caught:
        _admit(tmp_path, source, **options)
    assert caught.value.issue["code"] in {
        "invalid_record",
        "invalid_schema",
        "invalid_declaration",
    }
    assert not (tmp_path / "snapshot").exists()


@pytest.mark.parametrize(
    "metadata_leaf",
    [ArraySpec((2,), "int32"), ArraySpec((), "complex64"), ArraySpec((), "bfloat16")],
)
def test_unstorable_metadata_schema_leaves_are_invalid_schema(
    tmp_path: Path, metadata_leaf: ArraySpec
) -> None:
    def unread(*_: Any) -> dict[str, Any]:
        pytest.fail("Schema errors must fail before payload I/O")

    signature = BatchSchema(
        {
            "x": ArraySpec((), "int32"),
            "metadata": BatchSchema({"score": metadata_leaf}),
        }
    )
    with pytest.raises(InventoryLoadError) as caught:
        _admit(tmp_path, _source(tmp_path, reader=unread), output_signature=signature)
    assert caught.value.issue["code"] == "invalid_schema"
    assert not (tmp_path / "snapshot").exists()


def test_validator_mutations_do_not_change_validated_snapshot(tmp_path: Path) -> None:
    def validate(sample: dict[str, Any]) -> None:
        sample["metadata"]["example_id"] = "wrong"
        sample["x"] = "wrong dtype"

    source = replace(_source(tmp_path, [1]), validate=validate)
    admitted = _admit(tmp_path, source)
    assert _ids(admitted) == ["row-0"]
    assert int(_rows(admitted)[0]["x"]) == 1
    admitted.close()


def test_load_inventory_executes_v2_pipeline_and_exports_config(tmp_path: Path) -> None:
    records = [InventoryRecord(f"inv-{i}", metadata={"ordinal": i}) for i in range(3)]
    source = InventorySource(
        {"test": records},
        lambda _p, m: {
            "features": np.full((4, 4), float(m["ordinal"] + 1), dtype=np.float32),
            "label": np.int32(m["ordinal"] % 2),
        },
    )
    admitted = _admit(
        tmp_path,
        source,
        output_signature={
            "features": ArraySpec((4, 4), "float32"),
            "label": ArraySpec((), "int32"),
        },
    )
    spec = SyntheticV2Spec(host_scale=2.0)
    opts = LoaderOptions(
        global_batch_size=2,
        mode="eval",
        seed=7,
        num_workers=0,
        drop_remainder=False,
        metadata_mode="full",
    )
    bundle = load_inventory(
        admitted, spec, loader_options=opts, topology=TopologySpec()
    )
    assert bundle.cardinality == 2
    with bundle.iter_host() as it:
        batches = list(it)
    assert list(batches[0]["metadata"]["example_id"]) == ["inv-0", "inv-1"]
    assert list(batches[1]["metadata"]["example_id"]) == ["inv-2", ""]
    np.testing.assert_array_equal(batches[1]["padding_mask"], [True, False])

    snap = bundle.config.to_dict()
    assert snap["schema_version"] == 2
    assert snap["loader_options"]["global_batch_size"] == 2

    # AdmittedInventory rejects pre_filter under load()
    from justdata.jax.loader import load

    with pytest.raises(ValueError, match="pre_filter"):
        load(
            admitted,
            None,
            spec,
            loader_options=opts,
            topology=TopologySpec(),
            pre_filter=filter_by_metadata(example_id="inv-0"),
        )
    admitted.close()
