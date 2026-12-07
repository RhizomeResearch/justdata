"""``wrap(...)``, ``project(...)``, and monotonic source provenance."""

from __future__ import annotations

import inspect
from pathlib import Path
import pickle
import struct
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from justdata.core.engine import (
    ConcatRecordSource,
    IndexedRecordSource,
    preflight_worker_source,
)
from justdata.core.filters import filter_by_metadata
from justdata.core.protocols import (
    RecordSource,
    get_record_keys,
    get_source_provenance,
    walk_record_sources,
)
from justdata.sources import (
    ProjectedRecordSource,
    SchemaProjection,
    WrappedRecordSource,
    from_arrow_table,
    from_folder,
    from_records,
    project,
    wrap,
)


class _FakeDevice:
    def __init__(self, kind: str) -> None:
        self.type = kind

    def __str__(self) -> str:
        return self.type


class _FakeTensor:
    """Duck-typed tensor exposing the ``detach().cpu().numpy()`` protocol."""

    def __init__(
        self, data: Any, *, device: str = "cpu", requires_grad: bool = False
    ) -> None:
        self._data = np.asarray(data)
        self.device = _FakeDevice(device)
        self.requires_grad = requires_grad

    def detach(self) -> _FakeTensor:
        return _FakeTensor(self._data, device=self.device.type)

    def cpu(self) -> _FakeTensor:
        return _FakeTensor(self._data)

    def numpy(self) -> np.ndarray:
        return self._data


class _TupleDataset:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> Any:
        return self._items[index]


class _FakeArrayRecordReader:
    """Stands in for Grain ``ArrayRecordDataSource`` / ``bagz.Reader``: raw bytes."""

    def __init__(self, count: int) -> None:
        self._payloads = [struct.pack("<if", i, i / 2) for i in range(count)]

    def __len__(self) -> int:
        return len(self._payloads)

    def __getitem__(self, index: int) -> bytes:
        return self._payloads[index]


def _decode_record(raw: bytes) -> dict[str, Any]:
    label, score = struct.unpack("<if", raw)
    return {"label": label, "score": np.float32(score)}


def _shard_metadata(index: int) -> dict[str, Any]:
    return {"shard": index % 2}


def test_wrap_signature() -> None:
    params = inspect.signature(wrap).parameters
    assert list(params) == [
        "source",
        "keys",
        "adapter",
        "metadata_fn",
        "fingerprint",
        "dataset_name",
        "split",
    ]


def test_wrap_maps_items_and_identity_metadata() -> None:
    dataset = _TupleDataset([(np.zeros(2), 1), (np.ones(2), 0)])
    source = wrap(dataset, keys=("x", "label"), split="train")

    assert isinstance(source, WrappedRecordSource)
    assert isinstance(source, RecordSource)
    assert len(source) == 2
    record = source[1]
    np.testing.assert_array_equal(record["x"], np.ones(2))
    assert record["label"] == 0
    assert record["metadata"] == {
        "dataset": "_TupleDataset",
        "split": "train",
        "example_id": "1",
    }
    assert source.get_record_metadata(-1)["example_id"] == "1"
    assert source.record_keys() == frozenset({"x", "label", "metadata"})

    mappings = wrap([{"a": 1, "metadata": {"speaker": "s"}}], dataset_name="m")
    assert mappings[0] == {
        "a": 1,
        "metadata": {"dataset": "m", "split": "", "example_id": "0", "speaker": "s"},
    }
    assert mappings.record_keys() is None

    with pytest.raises(TypeError, match="not a mapping"):
        wrap([(1, 2)])[0]
    with pytest.raises(ValueError, match="fields"):
        wrap([(1, 2, 3)], keys=("a", "b"))[0]
    with pytest.raises(TypeError, match="expects tuple or list"):
        wrap([{"a": 1}], keys=("a",))[0]


def test_wrap_validates_arguments() -> None:
    with pytest.raises(TypeError, match="__len__ and __getitem__"):
        wrap(iter([1, 2]))
    with pytest.raises(ValueError, match="either keys or adapter"):
        wrap([b""], keys=("a",), adapter=_decode_record)
    with pytest.raises(ValueError, match="'metadata'"):
        wrap([(1,)], keys=("metadata",))
    with pytest.raises(ValueError, match="unique"):
        wrap([(1, 2)], keys=("a", "a"))
    with pytest.raises(TypeError, match="sequence of record key names"):
        wrap([(1,)], keys="a")
    with pytest.raises(TypeError, match="adapter must be callable"):
        wrap([b""], adapter=3)
    with pytest.raises(ValueError):
        wrap([1], fingerprint="")


def test_wrap_adapter_over_byte_readers_and_metadata_fn() -> None:
    reader = _FakeArrayRecordReader(4)
    source = wrap(
        reader,
        adapter=_decode_record,
        metadata_fn=_shard_metadata,
        dataset_name="bags",
    )
    record = source[3]
    assert record["label"] == 3
    assert record["score"] == np.float32(1.5)
    assert record["metadata"] == {
        "dataset": "bags",
        "split": "",
        "example_id": "3",
        "shard": 1,
    }
    assert source.get_record_metadata(2) == {
        "dataset": "bags",
        "split": "",
        "example_id": "2",
        "shard": 0,
    }
    assert filter_by_metadata(shard=1).select_indices(source).tolist() == [1, 3]
    assert source.record_keys() is None

    with pytest.raises(TypeError, match="adapter must return a mapping"):
        wrap(reader, adapter=len)[0]
    with pytest.raises(TypeError, match="metadata_fn must return a mapping"):
        wrap(reader, adapter=_decode_record, metadata_fn=str).get_record_metadata(0)


def test_wrap_metadata_fn_overrides_child_identity_for_samples_and_filters() -> None:
    source = wrap(
        from_records([{"a": 1}, {"a": 2}]),
        metadata_fn=lambda idx: {"example_id": f"x{idx}", "dataset": "renamed"},
    )

    assert source[1]["metadata"] == source.get_record_metadata(1)
    assert source[1]["metadata"]["example_id"] == "x1"
    assert source[1]["metadata"]["dataset"] == "renamed"
    assert filter_by_metadata(example_id="x1").select_indices(source).tolist() == [1]


def test_wrap_converts_nested_cpu_tensors_and_rejects_unsafe_ones() -> None:
    source = wrap(
        [
            {
                "image": _FakeTensor(np.arange(6).reshape(2, 3)),
                "targets": [_FakeTensor([1, 2]), {"mask": _FakeTensor([[True]])}],
                "pair": (_FakeTensor(0.5), "text"),
            }
        ]
    )
    record = source[0]
    assert isinstance(record["image"], np.ndarray)
    assert record["image"].shape == (2, 3)
    assert isinstance(record["targets"][0], np.ndarray)
    assert isinstance(record["targets"][1]["mask"], np.ndarray)
    assert isinstance(record["pair"], tuple)
    assert isinstance(record["pair"][0], np.ndarray)
    assert record["pair"][1] == "text"

    with pytest.raises(ValueError, match="device cuda"):
        wrap([{"x": _FakeTensor([1], device="cuda")}])[0]
    with pytest.raises(ValueError, match="requires_grad"):
        wrap([{"x": {"nested": _FakeTensor([1.0], requires_grad=True)}}])[0]


def test_wrapped_record_source_delegates_metadata_and_keys() -> None:
    inner = from_records([{"x": 1, "speaker": "a"}, {"x": 2, "speaker": "b"}])
    source = wrap(inner, dataset_name="outer")
    assert source.get_record_metadata(1) == {
        "dataset": "records",
        "split": "",
        "example_id": "1",
        "x": 2,
        "speaker": "b",
    }
    assert get_record_keys(source) == frozenset({"x", "speaker", "metadata"})
    assert source.child_sources() == (inner,)
    assert list(walk_record_sources(source)) == [source, inner]


def test_post_hoc_projection_over_wrapped_sources() -> None:
    dataset = _TupleDataset([(np.zeros(1), "cat"), (np.ones(1), "dog")])
    projected = project(
        wrap(dataset, keys=("pixels", "name")),
        columns={"image": "pixels", "label": "name"},
        class_to_index={"cat": 0, "dog": 1},
        drop_unmapped=True,
    )
    assert isinstance(projected, ProjectedRecordSource)
    record = projected[1]
    assert set(record) == {"image", "label", "metadata"}
    assert record["label"] == np.int64(1)
    assert projected.record_keys() == frozenset({"image", "label", "metadata"})

    with pytest.raises(ValueError, match="not emitted"):
        project(wrap(dataset, keys=("pixels", "name")), columns={"image": "missing"})
    with pytest.raises(TypeError, match="wrap"):
        project([1, 2, 3], columns={"a": "b"})


def test_schema_projection_semantics() -> None:
    sample = {"img": 1, "lbl": "b", "other": 2, "metadata": {"m": 1}}
    keep = SchemaProjection(columns={"image": "img", "label": "lbl"})
    assert keep.apply(sample) == {
        "image": 1,
        "label": "b",
        "other": 2,
        "metadata": {"m": 1},
    }
    drop = SchemaProjection(columns={"image": "img"}, drop_unmapped=True)
    assert drop.apply(sample) == {"image": 1, "metadata": {"m": 1}}
    fan_out = SchemaProjection(columns={"a": "img", "b": "img"})
    assert fan_out.apply({"img": 7}) == {"a": 7, "b": 7}

    with pytest.raises(ValueError, match="collide"):
        SchemaProjection(columns={"other": "img"}).validate_input_keys(
            frozenset(sample)
        )
    SchemaProjection(columns={"other": "img"}, drop_unmapped=True).validate_input_keys(
        frozenset(sample)
    )
    with pytest.raises(ValueError, match="'metadata'"):
        SchemaProjection(columns={"metadata": "img"})
    assert pickle.loads(pickle.dumps(keep)) == keep
    assert (
        keep.sha256()
        == SchemaProjection(columns={"label": "lbl", "image": "img"}).sha256()
    )


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("b", np.int64(1)),
        (["a", "b"], np.array([0, 1], np.int64)),
        (("b",), np.array([1], np.int64)),
        (np.array(["b", "a"]), np.array([1, 0], np.int64)),
        (np.array(["a"], dtype=object), np.array([0], np.int64)),
        ([], np.zeros(0, np.int64)),
    ],
)
def test_class_to_index_maps_strings_and_sequences(
    label: Any, expected: np.ndarray
) -> None:
    out = SchemaProjection(class_to_index={"a": 0, "b": 1}).apply({"label": label})
    np.testing.assert_array_equal(out["label"], expected)
    assert np.asarray(out["label"]).dtype == np.int64


@pytest.mark.parametrize(
    ("label", "error", "match"),
    [
        ("z", ValueError, "not in class_to_index"),
        (None, ValueError, "None label"),
        (3, TypeError, "string labels"),
        (np.array([[b"a"]]), TypeError, "1-D string arrays"),
        (np.array([1, 2]), TypeError, "1-D string arrays"),
    ],
)
def test_class_to_index_rejects_invalid_labels(
    label: Any, error: type[Exception], match: str
) -> None:
    projection = SchemaProjection(class_to_index={"a": 0})
    with pytest.raises(error, match=match):
        projection.apply({"label": label})
    assert projection.apply({"x": 1}) == {"x": 1}


@pytest.mark.parametrize(
    ("class_to_index", "error"),
    [
        ({}, ValueError),
        ({"a": -1}, ValueError),
        ({"a": True}, TypeError),
        ({"a": 1.0}, TypeError),
        ({1: 0}, TypeError),
    ],
)
def test_class_to_index_validation(
    class_to_index: dict[Any, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        SchemaProjection(class_to_index=class_to_index)


def test_wrapped_source_provenance_cases() -> None:
    verified_leaf = from_records([{"x": 1}])
    leaf_digest = verified_leaf.source_digest()

    plain = get_source_provenance(wrap([{"x": 1}]))
    assert plain.mode == "unverified" and plain.digest is None

    delegated = get_source_provenance(wrap(verified_leaf))
    assert delegated.mode == "verified"
    assert delegated.digest not in (None, leaf_digest)

    for wrapped in (
        wrap(verified_leaf, adapter=dict),
        wrap(verified_leaf, metadata_fn=_shard_metadata),
        wrap(from_arrow_table(pa.table({"x": [1]}))),
    ):
        assert get_source_provenance(wrapped).mode == "unverified"

    fingerprinted = wrap([{"x": 1}], fingerprint="v1")
    assert get_source_provenance(fingerprinted).mode == "user_fingerprint"
    assert (
        fingerprinted.source_digest()
        != wrap([{"x": 1}], fingerprint="v2").source_digest()
    )
    over_leaf = wrap(verified_leaf, adapter=dict, fingerprint="v1")
    assert get_source_provenance(over_leaf).mode == "user_fingerprint"
    assert over_leaf.source_digest() != fingerprinted.source_digest()
    assert fingerprinted.describe_source()["provenance"] == "user_fingerprint"


def test_provenance_is_monotonic_across_combinators(tmp_path: Path) -> None:
    (tmp_path / "cls").mkdir()
    (tmp_path / "cls" / "a.png").write_bytes(b"x")
    verified = from_folder(tmp_path)
    fingerprinted = from_arrow_table(pa.table({"path": ["p"]}), fingerprint="t1")
    unverified = wrap([{"path": "q"}])

    def mode(source: RecordSource) -> str:
        return get_source_provenance(source).mode

    assert mode(ConcatRecordSource([verified, verified])) == "verified"
    assert mode(ConcatRecordSource([verified, fingerprinted])) == "user_fingerprint"
    assert (
        mode(ConcatRecordSource([verified, fingerprinted, unverified])) == "unverified"
    )
    assert mode(project(fingerprinted, columns={"image": "path"})) == "user_fingerprint"
    assert mode(project(unverified, columns={"image": "path"})) == "unverified"
    assert mode(wrap(fingerprinted)) == "user_fingerprint"

    indices, digest = filter_by_metadata(dataset=tmp_path.name).select_with_digest(
        ConcatRecordSource([verified, fingerprinted])
    )
    indexed = IndexedRecordSource(
        ConcatRecordSource([verified, fingerprinted]), indices, pre_filter_digest=digest
    )
    assert indices.tolist() == [0]
    assert mode(indexed) == "user_fingerprint"


def test_preflight_accepts_picklable_wrapped_sources(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"x")
    source = ConcatRecordSource(
        [
            from_folder(tmp_path),
            wrap(_FakeArrayRecordReader(3), adapter=_decode_record),
            project(from_records([{"x": "a"}]), class_to_index={"a": 0}),
        ]
    )
    preflight_worker_source(source, num_workers=4)
    clone = pickle.loads(pickle.dumps(source, protocol=5))
    assert clone[1]["label"] == 0


def test_preflight_rejects_closures_and_framework_datasets(tmp_path: Path) -> None:
    offset = 3
    closure = wrap(_FakeArrayRecordReader(2), adapter=lambda raw: {"x": offset})
    with pytest.raises(TypeError, match="cannot be pickled"):
        preflight_worker_source(closure, num_workers=2)
    preflight_worker_source(closure, num_workers=0)

    framework_dataset = type(
        "Dataset",
        (_TupleDataset,),
        {"__module__": "torch.utils.data.dataset"},
    )([{"x": 1}])
    (tmp_path / "a.png").write_bytes(b"x")
    mixed = ConcatRecordSource([from_folder(tmp_path), wrap(framework_dataset)])
    with pytest.raises(RuntimeError, match="torch"):
        preflight_worker_source(mixed, num_workers=2)


def test_cache_warmed_without_workers_serves_worker_loads_of_framework_datasets(
    tmp_path: Path,
) -> None:
    """A ``num_workers=0`` cache warm lets a torch-backed dataset train with workers."""
    import justdata
    from justdata.core.cache import CachePolicy
    from justdata.core.specs import LoaderOptions
    import justdata.vision  # noqa: F401
    from justdata.vision.specs import VisionClassificationSpec

    framework_dataset = type(
        "Dataset",
        (_TupleDataset,),
        {"__module__": "torch.utils.data.dataset"},
    )(
        [
            {"image": np.full((8, 8, 3), i * 40, np.uint8), "label": i % 2}
            for i in range(4)
        ]
    )
    source = wrap(framework_dataset, fingerprint="toy-v1")
    spec = VisionClassificationSpec.from_preset("cifar").replace(num_classes=2)
    policy = CachePolicy(
        tmp_path / "cache",
        cutpoint="host_preprocessed",
        max_bytes=16 * 1024**2,
        max_examples=16,
    )

    def options(num_workers: int) -> LoaderOptions:
        return LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=0,
            num_workers=num_workers,
            metadata_mode="numeric_only",
        )

    with pytest.raises(RuntimeError, match="torch"):
        justdata.load(source, spec, loader_options=options(2))
    justdata.load(source, spec, loader_options=options(0), cache=policy)
    bundle = justdata.load(source, spec, loader_options=options(2), cache=policy)
    assert bundle.config.to_dict()["cache"] is not None
    assert type(bundle._source).__name__ == "ArrowRecordStore"


@pytest.mark.parametrize(
    ("image", "match"),
    [
        (np.array([[[0.0, np.nan, 1.0]]], np.float32), "NaN or Inf"),
        (np.array([[[0.0, np.inf, 1.0]]], np.float32), "NaN or Inf"),
        (np.array([[[-0.5, 0.0, 1.0]]], np.float32), r"outside \[0, 255\]"),
        (np.array([[[0.0, 255.5, 1.0]]], np.float32), r"outside \[0, 255\]"),
        (np.array([[[-1, 0, 1]]], np.int16), r"outside \[0, 255\]"),
    ],
)
def test_normalize_rgb_array_rejects_values_it_would_clip(
    image: np.ndarray, match: str
) -> None:
    """Pre-normalized tensors must fail instead of silently clipping to [0, 255]."""
    from justdata.vision.host.decode import normalize_rgb_array

    with pytest.raises(ValueError, match=match):
        normalize_rgb_array(image)


def test_normalize_rgb_array_scales_unit_floats_and_keeps_uint8() -> None:
    from justdata.vision.host.decode import normalize_rgb_array

    unit = normalize_rgb_array(np.array([[[0.0, 0.5, 1.0]]], np.float32))
    np.testing.assert_array_equal(unit, [[[0, 127, 255]]])
    assert unit.dtype == np.uint8
    wide = normalize_rgb_array(np.array([[[0.0, 2.0, 255.0]]], np.float64))
    np.testing.assert_array_equal(wide, [[[0, 2, 255]]])
