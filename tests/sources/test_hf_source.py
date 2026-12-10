"""Direct ``from_hf(...)`` sources over local ``datasets.Dataset`` objects."""

from __future__ import annotations

import importlib
from importlib.metadata import version as package_version
import os
from pathlib import Path
import pickle
import sys
from typing import Any

import pyarrow as pa
import pytest

from xylax.core.filters import filter_by_metadata, groupby_metadata
from xylax.core.protocols import (
    ColumnarMetadataSource,
    RecordSource,
    get_source_provenance,
)
from xylax.sources import HFRecordSource, ProjectedRecordSource, from_hf


def _import_optional(name: str) -> Any:
    # The optional-sources CI job sets this so a missing backend fails instead of skipping.
    if os.environ.get("XYLAX_REQUIRE_OPTIONAL_SOURCES") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


datasets = _import_optional("datasets")


def _image_dataset(num_rows: int = 6) -> Any:
    ds = datasets.Dataset.from_dict(
        {
            "image": [
                {"bytes": f"png-{i}".encode(), "path": f"/data/imgs/{i:03d}.png"}
                for i in range(num_rows)
            ],
            "label": [i % 3 for i in range(num_rows)],
            "example_id": [f"e{i}" for i in range(num_rows)],
            "speaker": [f"s{i % 2}" for i in range(num_rows)],
            "row_id": [f"r{i}" for i in range(num_rows)],
            "tags": [[f"t{i}"] for i in range(num_rows)],
        }
    )
    return ds.cast_column("image", datasets.Image())


def _audio_dataset() -> Any:
    ds = datasets.Dataset.from_dict(
        {
            "audio": [
                {"bytes": b"RIFF-0", "path": "clips\\a.wav"},
                {"bytes": b"RIFF-1", "path": None},
            ],
            "label": ["yes", "no"],
        }
    )
    return ds.cast_column("audio", datasets.Audio(sampling_rate=16_000))


def _multi_chunk(ds: Any) -> Any:
    # Rewriting two rows per Arrow batch exercises chunked lookups and chunk offsets.
    return ds.map(
        None, batched=True, batch_size=2, writer_batch_size=2, keep_in_memory=True
    )


def _metadata_rows(source: Any, columns: list[str]) -> list[dict[str, Any]]:
    batches = list(source.iter_metadata_batches(columns))
    return [row for batch in batches for row in batch.to_pylist()]


def test_from_hf_serves_undecoded_images_with_metadata() -> None:
    original = _image_dataset()
    source = from_hf(original, dataset_name="toy", split="train")

    assert isinstance(source, HFRecordSource)
    assert isinstance(source, RecordSource)
    assert isinstance(source, ColumnarMetadataSource)
    assert original.features["image"].decode is True
    assert source.dataset.features["image"].decode is False
    assert len(source) == 6
    record = source[4]
    assert record["image"] == {"bytes": b"png-4", "path": "/data/imgs/004.png"}
    assert record["label"] == 1
    assert record["tags"] == ["t4"]
    assert record["metadata"] == {
        "dataset": "toy",
        "split": "train",
        "example_id": "e4",
        "filename": "004.png",
        "label": 1,
        "speaker": "s0",
    }
    assert source.record_keys() == frozenset(
        {"image", "label", "example_id", "speaker", "row_id", "tags", "metadata"}
    )


def test_from_hf_defaults_split_and_name_from_the_dataset() -> None:
    source = from_hf(_image_dataset(2))
    meta = source.get_record_metadata(1)
    assert meta["split"] == ""
    assert meta["dataset"]


def test_from_hf_serves_undecoded_audio_without_torchcodec() -> None:
    source = from_hf(_audio_dataset(), dataset_name="kws")
    assert source.dataset.features["audio"].decode is False
    assert source[0]["audio"] == {"bytes": b"RIFF-0", "path": "clips\\a.wav"}
    assert source.get_record_metadata(0)["filename"] == "a.wav"
    assert source.get_record_metadata(1)["filename"] == ""
    assert _metadata_rows(source, ["filename", "label"]) == [
        {"filename": "a.wav", "label": "yes"},
        {"filename": "", "label": "no"},
    ]
    assert "torchcodec" not in sys.modules


def test_from_hf_disables_nested_media_decoding() -> None:
    ds = datasets.Dataset.from_dict(
        {
            "frames": [
                [{"bytes": b"f0", "path": "f0.png"}, {"bytes": b"f1", "path": None}],
                [],
            ],
            "pair": [
                {"left": {"bytes": b"l", "path": "l.png"}, "score": 1.0},
                {"left": {"bytes": b"m", "path": "m.png"}, "score": 2.0},
            ],
        }
    )
    ds = ds.cast_column("frames", datasets.Sequence(datasets.Image()))
    ds = ds.cast_column(
        "pair", {"left": datasets.Image(), "score": datasets.Value("float32")}
    )

    source = from_hf(ds, dataset_name="nested")

    features = source.dataset.features
    assert features["frames"].feature.decode is False
    assert features["pair"]["left"].decode is False
    record = source[0]
    assert record["frames"] == [
        {"bytes": b"f0", "path": "f0.png"},
        {"bytes": b"f1", "path": None},
    ]
    assert record["pair"]["left"] == {"bytes": b"l", "path": "l.png"}
    assert "filename" not in record["metadata"]
    assert source[1]["frames"] == []


def test_from_hf_metadata_columns() -> None:
    from loguru import logger

    messages: list[str] = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        auto = from_hf(_image_dataset(), dataset_name="toy")
    finally:
        logger.remove(handler)
    assert any("'row_id'" in message for message in messages)
    assert "row_id" not in auto.get_record_metadata(0)

    explicit = from_hf(
        _image_dataset(),
        dataset_name="toy",
        metadata_columns={"src_row_id": "row_id", "who": "speaker"},
    )
    assert explicit.get_record_metadata(3) == {
        "dataset": "toy",
        "split": "",
        "example_id": "e3",
        "filename": "003.png",
        "src_row_id": "r3",
        "who": "s1",
    }
    for bad, match in (
        ({"filename": "speaker"}, "derived by the source"),
        (["tags"], "unsupported Arrow type"),
        (["missing"], "not found"),
    ):
        with pytest.raises(ValueError, match=match):
            from_hf(_image_dataset(), metadata_columns=bad)


def test_from_hf_streams_targets_named_like_internal_columns() -> None:
    source = from_hf(
        _image_dataset().select([4, 1]),
        dataset_name="toy",
        metadata_columns={"__example_id": "speaker", "__path": "row_id"},
    )
    columns = ["example_id", "filename", "__example_id", "__path"]
    expected = [
        {
            "example_id": "e4",
            "filename": "004.png",
            "__example_id": "s0",
            "__path": "r4",
        },
        {
            "example_id": "e1",
            "filename": "001.png",
            "__example_id": "s1",
            "__path": "r1",
        },
    ]
    assert [
        {key: source.get_record_metadata(i)[key] for key in columns}
        for i in range(len(source))
    ] == expected
    assert _metadata_rows(source, columns) == expected


def _check_alignment(view: Any) -> None:
    source = from_hf(view, dataset_name="toy", metadata_columns=["speaker", "label"])
    assert len(source) == len(view)
    rows = view.select_columns(["example_id", "speaker", "label"]).to_list()
    expected = [
        {
            "dataset": "toy",
            "split": "" if view.split is None else str(view.split),
            "example_id": row["example_id"],
            "filename": f"{int(row['example_id'][1:]):03d}.png",
            "speaker": row["speaker"],
            "label": row["label"],
        }
        for row in rows
    ]
    assert [source.get_record_metadata(i) for i in range(len(source))] == expected
    columns = ["dataset", "split", "example_id", "filename", "speaker", "label"]
    assert _metadata_rows(source, columns) == expected
    for idx in range(len(source)):
        assert source[idx]["image"]["bytes"] == (
            f"png-{int(rows[idx]['example_id'][1:])}".encode()
        )


@pytest.mark.parametrize(
    "make_view",
    [
        # Filters, strided shards, splits, and shuffles all leave an index mapping
        # like ``select``; contiguous shards and empty selections slice the table.
        lambda ds: ds.select([5, 1, 3]),
        lambda ds: ds.shard(num_shards=2, index=1, contiguous=True),
        lambda ds: ds.select([4, 2]).select([1]),
        lambda ds: ds.select([]),
        lambda ds: _multi_chunk(ds).select([5, 1, 3]),
        lambda ds: _multi_chunk(ds).shard(num_shards=2, index=1, contiguous=True),
    ],
)
def test_metadata_follows_the_active_index_mapping(make_view: Any) -> None:
    _check_alignment(make_view(_image_dataset()))


def test_hf_source_pickles_without_its_column_cache() -> None:
    source = from_hf(
        _image_dataset().select([5, 1, 3]),
        dataset_name="toy",
        metadata_columns=["speaker"],
    )
    before = len(pickle.dumps(source, protocol=5))
    source[0]
    source.get_record_metadata(2)

    assert len(pickle.dumps(source, protocol=5)) == before
    clone = pickle.loads(pickle.dumps(source, protocol=5))
    for idx in range(len(source)):
        assert clone[idx] == source[idx]
        assert clone.get_record_metadata(idx) == source.get_record_metadata(idx)


def test_null_media_struct_has_an_empty_filename() -> None:
    # The null struct keeps a real path in its child, so only a parent-null-aware read
    # yields "" instead of "hidden.png".
    image = pa.StructArray.from_arrays(
        [pa.array([b"png", b"png"]), pa.array(["/data/a.png", "/data/hidden.png"])],
        names=["bytes", "path"],
        mask=pa.array([False, True]),
    )
    ds = datasets.Dataset(pa.table({"image": image, "example_id": ["a", "b"]}))
    source = from_hf(ds.cast_column("image", datasets.Image()), dataset_name="toy")

    assert [source.get_record_metadata(i)["filename"] for i in range(2)] == [
        "a.png",
        "",
    ]
    assert [row["filename"] for row in _metadata_rows(source, ["filename"])] == [
        "a.png",
        "",
    ]


def test_columnar_filters_and_groups_over_hf_metadata() -> None:
    source = from_hf(_image_dataset().select([5, 4, 3, 2]), dataset_name="toy")
    assert filter_by_metadata(speaker="s1").select_indices(source).tolist() == [0, 2]
    assert filter_by_metadata(filename="004.png").select_indices(source).tolist() == [1]
    assert sorted(groupby_metadata(source, "label")) == [0, 1, 2]


def test_from_hf_rejects_custom_formats_and_non_map_datasets() -> None:
    ds = _image_dataset(2)
    for formatted in (
        ds.with_format("numpy"),
        ds.with_transform(lambda batch: batch),
    ):
        with pytest.raises(ValueError, match="reset_format"):
            from_hf(formatted)
    subset = _image_dataset(2)
    subset.set_format(columns=["label"])
    with pytest.raises(ValueError, match="all columns"):
        from_hf(subset)
    subset.reset_format()
    assert len(from_hf(subset)) == 2

    with pytest.raises(TypeError, match="IterableDataset"):
        from_hf(ds.to_iterable_dataset())
    with pytest.raises(TypeError, match="one split"):
        from_hf(datasets.DatasetDict({"train": ds}))
    with pytest.raises(TypeError, match="datasets.Dataset"):
        from_hf(object())
    with pytest.raises(ValueError, match="'metadata' column"):
        from_hf(datasets.Dataset.from_dict({"metadata": [1]}))
    with pytest.raises(ValueError, match="only apply when loading"):
        from_hf(ds, config_name="default")
    with pytest.raises(ValueError, match="only apply when loading"):
        from_hf(ds, data_dir="/tmp/x")


def test_from_hf_repository_names_require_split_and_use_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="requires split"):
        from_hf("org/name")
    with pytest.raises(ValueError, match="non-empty"):
        from_hf("", split="train")

    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _fake_load_dataset(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return _image_dataset(3)

    monkeypatch.setattr(datasets, "load_dataset", _fake_load_dataset)
    source = from_hf(
        "org/name",
        split="validation",
        config_name="small",
        revision="abc123",
        data_dir=tmp_path,
        columns={"pixels": "image"},
    )
    assert calls == [
        (
            ("org/name", "small"),
            {
                "split": "validation",
                "revision": "abc123",
                "cache_dir": os.fspath(tmp_path / "hf"),
            },
        )
    ]
    assert isinstance(source, ProjectedRecordSource)
    leaf = source.source
    assert isinstance(leaf, HFRecordSource)
    assert leaf.get_record_metadata(0)["dataset"] == "org/name"
    assert leaf.get_record_metadata(0)["split"] == "validation"
    assert leaf.describe_source()["config"] == "small"
    assert leaf.describe_source()["revision"] == "abc123"
    assert set(source[0]) == {
        "pixels",
        "label",
        "example_id",
        "speaker",
        "row_id",
        "tags",
        "metadata",
    }


def test_from_hf_provenance_and_backend_versions() -> None:
    source = from_hf(_image_dataset(), dataset_name="toy")
    provenance = get_source_provenance(source)
    assert provenance.mode == "verified"
    same = from_hf(_image_dataset(), dataset_name="toy")
    assert same.source_digest() == source.source_digest()
    subset = from_hf(_image_dataset().select([0, 1]), dataset_name="toy")
    assert subset.source_digest() != source.source_digest()
    assert source.describe_source()["provenance"] == "verified"
    assert source.backend_versions() == {"datasets": package_version("datasets")}

    source.dataset._fingerprint = None
    unverified = get_source_provenance(source)
    assert unverified.mode == "unverified"
    assert unverified.digest is None


def test_from_hf_excludes_text_columns_from_default_metadata() -> None:
    ds = datasets.Dataset.from_dict(
        {
            "text": ["doc a", "doc b"],
            "text_pair": ["pair a", "pair b"],
            "caption": ["cap a", "cap b"],
            "year": [2022, 2023],
        }
    )
    projected = from_hf(ds, columns={"text": "caption"}, drop_unmapped=True)
    meta = projected.get_record_metadata(0)
    assert "text" not in meta
    assert "text_pair" not in meta
    assert "caption" not in meta
    assert meta["year"] == 2022
    assert projected[0]["metadata"] == meta

    opted = from_hf(ds, metadata_columns=["text"])
    assert opted.get_record_metadata(1)["text"] == "doc b"
