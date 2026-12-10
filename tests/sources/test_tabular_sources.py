"""Folder, manifest, and in-memory tabular ``RecordSource`` builders."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import pickle

import numpy as np
import pyarrow as pa
import pytest

from xylax.core.engine import ConcatRecordSource, IndexedRecordSource
from xylax.core.filters import filter_by_metadata, groupby_metadata
from xylax.core.protocols import (
    ColumnarMetadataSource,
    RecordSource,
    get_source_provenance,
)
from xylax.sources import (
    ProjectedRecordSource,
    TabularRecordSource,
    from_arrow_table,
    from_columns,
    from_folder,
    from_manifest,
    from_records,
)
from xylax.sources._types import DEFAULT_MEDIA_EXTENSIONS


def _touch(path: Path, payload: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _capture_warnings() -> tuple[list[str], int]:
    from loguru import logger

    messages: list[str] = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    return messages, handler


def test_from_folder_signature_is_keyword_only_after_root() -> None:
    params = inspect.signature(from_folder).parameters
    assert list(params) == [
        "root",
        "split",
        "layout",
        "classes",
        "extensions",
        "allow_symlinks",
        "stat_assets",
        "dataset_name",
    ]
    assert all(
        p.kind is inspect.Parameter.KEYWORD_ONLY
        for name, p in params.items()
        if name != "root"
    )


def test_from_folder_auto_detects_class_folders(tmp_path: Path) -> None:
    _touch(tmp_path / "cat" / "a.png")
    _touch(tmp_path / "cat" / "b.JPG")
    _touch(tmp_path / "dog" / "c.wav")
    _touch(tmp_path / "dog" / ".hidden.png")
    _touch(tmp_path / ".git" / "x" / "objects.png")

    source = from_folder(tmp_path, dataset_name="pets")

    assert isinstance(source, TabularRecordSource)
    assert isinstance(source, RecordSource)
    assert isinstance(source, ColumnarMetadataSource)
    assert len(source) == 3
    first = source[0]
    assert first["path"] == os.path.join(tmp_path, "cat", "a.png")
    assert first["label"] == 0
    assert first["metadata"] == {
        "dataset": "pets",
        "split": "",
        "example_id": "cat/a.png",
        "filename": "a.png",
        "class_name": "cat",
        "class_index": 0,
    }
    assert [source.get_record_metadata(i)["example_id"] for i in range(3)] == [
        "cat/a.png",
        "cat/b.JPG",
        "dog/c.wav",
    ]
    assert source[2]["label"] == 1
    assert source.record_keys() == frozenset({"path", "label", "metadata"})


def test_from_folder_auto_detects_unlabeled_and_rejects_mixed_depths(
    tmp_path: Path,
) -> None:
    _touch(tmp_path / "flat" / "a.png")
    _touch(tmp_path / "flat" / "b.flac")
    flat = from_folder(tmp_path / "flat")
    assert len(flat) == 2
    assert flat.record_keys() == frozenset({"path", "metadata"})
    assert flat.get_record_metadata(1) == {
        "dataset": "flat",
        "split": "",
        "example_id": "b.flac",
        "filename": "b.flac",
    }

    _touch(tmp_path / "mixed" / "loose.png")
    _touch(tmp_path / "mixed" / "cls" / "a.png")
    with pytest.raises(ValueError, match="Cannot infer the layout"):
        from_folder(tmp_path / "mixed")
    with pytest.raises(ValueError, match="directly inside"):
        from_folder(tmp_path / "mixed", layout="class_folders")
    assert len(from_folder(tmp_path / "mixed", layout="unlabeled")) == 2


def test_from_folder_extension_filters(tmp_path: Path) -> None:
    _touch(tmp_path / "a.png")
    _touch(tmp_path / "notes.txt")
    _touch(tmp_path / "c.NPY")

    assert ".png" in DEFAULT_MEDIA_EXTENSIONS
    assert ".txt" not in DEFAULT_MEDIA_EXTENSIONS
    assert [r["metadata"]["filename"] for r in from_folder(tmp_path)] == ["a.png"]
    assert len(from_folder(tmp_path, extensions="all")) == 3
    for exts in (["npy"], [".NPY"], [" Npy "]):
        source = from_folder(tmp_path, extensions=exts)
        assert [source[0]["metadata"]["filename"]] == ["c.NPY"]
    with pytest.raises(ValueError, match="must not be empty"):
        from_folder(tmp_path, extensions=[])
    with pytest.raises(TypeError, match="'all'"):
        from_folder(tmp_path, extensions="png")
    with pytest.raises(ValueError, match="No matching media files"):
        from_folder(tmp_path, extensions=[".jpg"])


def test_from_folder_split_vocabulary_spans_sibling_splits(tmp_path: Path) -> None:
    _touch(tmp_path / "train" / "ant" / "1.png")
    _touch(tmp_path / "train" / "bee" / "2.png")
    _touch(tmp_path / "train" / "cow" / "3.png")
    _touch(tmp_path / "val" / "bee" / "4.png")
    _touch(tmp_path / "README.md")

    val = from_folder(tmp_path, split="val")

    assert len(val) == 1
    assert val[0]["label"] == 1
    assert val.get_record_metadata(0) == {
        "dataset": tmp_path.name,
        "split": "val",
        "example_id": "val/bee/4.png",
        "filename": "4.png",
        "class_name": "bee",
        "class_index": 1,
    }
    assert from_folder(tmp_path, split="train")[2]["label"] == 2
    with pytest.raises(ValueError, match="plain directory name"):
        from_folder(tmp_path, split="../train")
    with pytest.raises(FileNotFoundError):
        from_folder(tmp_path, split="test")


def test_from_folder_explicit_classes(tmp_path: Path) -> None:
    _touch(tmp_path / "b" / "1.png")
    _touch(tmp_path / "a" / "2.png")

    source = from_folder(tmp_path, classes=["b", "a", "z"])
    assert [source[i]["label"] for i in range(2)] == [1, 0]

    with pytest.raises(ValueError, match="absent from classes"):
        from_folder(tmp_path, classes=["a"])
    with pytest.raises(ValueError, match="unique"):
        from_folder(tmp_path, classes=["a", "a", "b"])

    flat = tmp_path / "flat"
    _touch(flat / "3.png")
    for layout in ("auto", "unlabeled"):
        with pytest.raises(ValueError, match="'unlabeled' layout"):
            from_folder(flat, layout=layout, classes=["a"])


def test_from_folder_symlink_guards(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _touch(root / "cls" / "a.png")
    outside = _touch(tmp_path / "outside.png")
    os.symlink(root / "cls" / "a.png", root / "cls" / "inside_link.png")

    with pytest.raises(ValueError, match="allow_symlinks=True"):
        from_folder(root)
    assert len(from_folder(root, allow_symlinks=True)) == 2

    os.symlink(outside, root / "cls" / "escape.png")
    with pytest.raises(ValueError, match="resolves outside"):
        from_folder(root, allow_symlinks=True)


def test_from_folder_digest_is_portable_and_stat_assets_tracks_files(
    tmp_path: Path,
) -> None:
    for root in (tmp_path / "one", tmp_path / "two"):
        _touch(root / "cls" / "a.png")
    first = from_folder(tmp_path / "one", dataset_name="d")
    second = from_folder(tmp_path / "two", dataset_name="d")
    assert get_source_provenance(first).mode == "verified"
    assert first.source_digest() == second.source_digest()

    stat = from_folder(tmp_path / "one", dataset_name="d", stat_assets=True)
    before = stat.source_digest()
    assert before != first.source_digest()
    _touch(tmp_path / "one" / "cls" / "a.png", b"changed-size")
    assert stat.source_digest() != before
    assert first.source_digest() == second.source_digest()


def test_from_manifest_csv_typing_nulls_and_paths(tmp_path: Path) -> None:
    _touch(tmp_path / "img" / "a.png")
    manifest = tmp_path / "data.csv"
    manifest.write_text(
        "image,id,score,flag,note\n"
        "img/a.png,007,1.5,true,\n"
        "img/b.png,010,,FALSE,hello\n"
    )

    source = from_manifest(manifest)

    assert len(source) == 2
    first = source[0]
    assert first["image"] == os.fspath(tmp_path / "img" / "a.png")
    assert first["id"] == "007"
    assert first["score"] == 1.5
    assert first["flag"] is True
    assert first["note"] is None
    assert source[1]["flag"] is False
    assert source[1]["score"] is None
    meta = source.get_record_metadata(0)
    assert meta["dataset"] == "data"
    assert meta["example_id"] == "0"
    assert meta["id"] == "007"
    assert "image" not in meta


def test_from_manifest_csv_with_utf8_bom_pins_first_column_as_string(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "excel.csv"
    manifest.write_bytes("\ufeffid,value\n007,1\n010,2\n".encode())
    source = from_manifest(manifest)
    assert source.table.schema.names == ["id", "value"]
    assert source.table.schema.field("id").type == pa.string()
    assert [source[i]["id"] for i in range(2)] == ["007", "010"]


def test_from_manifest_tsv_tab_suffix_and_explicit_format(tmp_path: Path) -> None:
    tab = tmp_path / "rows.tab"
    tab.write_text("example_id\tvalue\nx1\t3\nx2\t4\n")
    source = from_manifest(tab)
    assert [source[i]["value"] for i in range(2)] == [3, 4]
    assert source.get_record_metadata(1)["example_id"] == "x2"

    odd = tmp_path / "rows.txt"
    odd.write_text("value\n1\n")
    with pytest.raises(ValueError, match="Cannot infer the manifest format"):
        from_manifest(odd)
    assert from_manifest(odd, format="csv")[0]["value"] == 1


def test_from_manifest_empty_file_vs_header_only_split(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="is empty"):
        from_manifest(empty)

    header_only = tmp_path / "header.csv"
    header_only.write_text("path,split\n")
    source = from_manifest(header_only, split="train")
    assert len(source) == 0
    assert source.split == "train"


def test_from_manifest_split_handling(tmp_path: Path) -> None:
    tagged = tmp_path / "tagged.csv"
    tagged.write_text("value,split\n1,train\n2,val\n3,train\n")
    train = from_manifest(tagged, split="train")
    assert [train[i]["value"] for i in range(len(train))] == [1, 3]
    assert train.get_record_metadata(0)["split"] == "train"
    with pytest.raises(ValueError, match=r"split-tagged .*\['train', 'val'\]"):
        from_manifest(tagged)
    with pytest.raises(
        ValueError, match=r"no rows with 'split' == 'tset' .*\['train', 'val'\]"
    ):
        from_manifest(tagged, split="tset")

    mixed = tmp_path / "mixed.csv"
    mixed.write_text("value,split\n1,train\n2,\n")
    with pytest.raises(ValueError, match="tag every row or none"):
        from_manifest(mixed, split="train")

    untagged = tmp_path / "untagged.csv"
    untagged.write_text("value,split\n1,\n2,\n")
    assert len(from_manifest(untagged)) == 2
    with pytest.raises(ValueError, match="omit split"):
        from_manifest(untagged, split="train")

    no_column = tmp_path / "plain.csv"
    no_column.write_text("value\n1\n")
    with pytest.raises(ValueError, match="no split column"):
        from_manifest(no_column, split="train")
    custom = tmp_path / "fold.csv"
    custom.write_text("value,fold\n1,a\n2,b\n")
    assert len(from_manifest(custom, split="b", split_column="fold")) == 1


def test_from_manifest_jsonl_streaming_and_type_promotion(tmp_path: Path) -> None:
    manifest = tmp_path / "rows.jsonl"
    long_text = "y" * ((1 << 20) + 1)
    rows = [
        {"value": 1, "mixed": 1, "labels": ["a", "b"], "big": long_text, "id": 7},
        {"value": 2.5, "mixed": "two", "labels": [], "flag": True},
        {"value": None, "labels": None},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")

    source = from_manifest(manifest)

    assert len(source) == 3
    assert [source[i]["value"] for i in range(3)] == [1.0, 2.5, None]
    assert isinstance(source[0]["value"], float)
    assert [source[i]["mixed"] for i in range(3)] == ["1", "two", None]
    assert source[0]["labels"] == ["a", "b"]
    assert source[1]["labels"] == []
    assert source[2]["labels"] is None
    assert source[0]["big"] == long_text
    assert source[0]["id"] == "7"
    assert source[2]["flag"] is None


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ('{"x": {"nested": 1}}', "nested objects"),
        ('{"x": [[1]]}', "nested lists"),
        ('{"x": [1, "a"]}', "mixes list element types"),
        ("[1, 2]", "must be objects"),
        ("{not json", "invalid JSON"),
        ("{}", "no columns"),
    ],
)
def test_from_manifest_jsonl_rejects_unsupported_rows(
    tmp_path: Path, line: str, match: str
) -> None:
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text(line + "\n")
    with pytest.raises(ValueError, match=match):
        from_manifest(manifest)


def test_from_manifest_jsonl_numeric_lists_extract_as_numpy(tmp_path: Path) -> None:
    manifest = tmp_path / "vectors.jsonl"
    manifest.write_text('{"vec": [1, 2.5]}\n{"vec": [3]}\n')
    source = from_manifest(manifest)
    vec = source[0]["vec"]
    assert isinstance(vec, np.ndarray)
    np.testing.assert_array_equal(vec, np.array([1.0, 2.5]))


def test_from_manifest_path_columns_guards(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _touch(data / "a.wav")
    manifest = data / "m.csv"
    manifest.write_text("audio,mask_file\na.wav,a.png\n")

    source = from_manifest(manifest)
    assert source[0]["audio"] == os.fspath(data / "a.wav")
    assert source[0]["mask_file"] == "a.png"

    explicit = from_manifest(manifest, path_columns=["mask_file"])
    assert explicit[0]["audio"] == "a.wav"
    assert explicit[0]["mask_file"] == os.fspath(data / "a.png")
    with pytest.raises(ValueError, match="not found in manifest columns"):
        from_manifest(manifest, path_columns=["missing"])

    mapped = from_manifest(manifest, columns={"mask": "mask_file"})
    assert isinstance(mapped, ProjectedRecordSource)
    assert mapped[0]["mask"] == os.fspath(data / "a.png")

    escape = data / "escape.csv"
    escape.write_text("path\n../outside.png\n")
    with pytest.raises(ValueError, match="escapes base_dir"):
        from_manifest(escape)
    assert from_manifest(escape, allow_external_paths=True)[0]["path"] == os.fspath(
        tmp_path / "outside.png"
    )


def test_from_manifest_rejects_symlinked_paths(tmp_path: Path) -> None:
    real = _touch(tmp_path / "real" / "a.png")
    os.symlink(tmp_path / "real", tmp_path / "linkdir")
    os.symlink(real, tmp_path / "leaf.png")
    manifest = tmp_path / "m.csv"
    manifest.write_text("path\nlinkdir/a.png\n")
    with pytest.raises(ValueError, match="symlinked directory"):
        from_manifest(manifest)
    assert from_manifest(manifest, allow_symlinks=True)[0]["path"] == os.fspath(
        tmp_path / "linkdir" / "a.png"
    )

    leaf = tmp_path / "leaf.csv"
    leaf.write_text("path\nleaf.png\n")
    with pytest.raises(ValueError, match="is a symlink"):
        from_manifest(leaf)


def test_from_manifest_class_to_index_keeps_label_strings(tmp_path: Path) -> None:
    manifest = tmp_path / "m.csv"
    manifest.write_text("label\n1\n0\n")
    source = from_manifest(manifest, class_to_index={"0": 5, "1": 6})
    assert [int(source[i]["label"]) for i in range(2)] == [6, 5]
    assert source[0]["label"].dtype == np.int64


def test_from_manifest_digest_tracks_content_not_location(tmp_path: Path) -> None:
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "m.csv").write_text("path,value\nx.png,1\n")
    first = from_manifest(tmp_path / "a" / "m.csv")
    second = from_manifest(tmp_path / "b" / "m.csv")
    assert first.source_digest() == second.source_digest()
    (tmp_path / "b" / "m.csv").write_text("path,value\nx.png,2\n")
    assert from_manifest(tmp_path / "b" / "m.csv").source_digest() != (
        first.source_digest()
    )
    # The same manifest resolved against another base_dir serves other files; the
    # base is hashed relative to the manifest, so it stays mount-independent.
    for name in ("a", "b"):
        (tmp_path / name / "media").mkdir()
    rebased = from_manifest(tmp_path / "a" / "m.csv", base_dir=tmp_path / "a" / "media")
    assert rebased.source_digest() != first.source_digest()
    (tmp_path / "b" / "m.csv").write_text("path,value\nx.png,1\n")
    assert (
        rebased.source_digest()
        == from_manifest(
            tmp_path / "b" / "m.csv", base_dir=tmp_path / "b" / "media"
        ).source_digest()
    )


def test_stat_assets_digest_is_relative_for_base_dir_with_parent_segments(
    tmp_path: Path,
) -> None:
    _touch(tmp_path / "data" / "a.png")
    (tmp_path / "other").mkdir()
    (tmp_path / "data" / "m.csv").write_text("path\na.png\n")
    plain = tmp_path / "data"
    dotted = tmp_path / "other" / ".." / "data"
    records = [{"path": "a.png"}]
    for build in (
        lambda base, stat: from_records(
            records, path_columns=["path"], base_dir=base, stat_assets=stat
        ),
        lambda base, stat: from_manifest(
            dotted / "m.csv", base_dir=base, stat_assets=stat
        ),
    ):
        stat = build(dotted, True)
        assert list(stat._iter_stat_entries())[0][:2] == ["path", "a.png"]
        assert stat.source_digest() == build(plain, True).source_digest()
        assert build(dotted, False).source_digest() == (
            build(plain, False).source_digest()
        )


def test_from_records_fills_missing_keys_and_extracts_cells() -> None:
    source = from_records(
        [
            {"x": [1.0, 2.0], "name": "a", "raw": b"\x00\x01"},
            {"x": [3.0], "extra": 5},
        ],
        dataset_name="demo",
        split="train",
    )
    assert len(source) == 2
    first = source[0]
    assert isinstance(first["x"], np.ndarray)
    assert first["x"].dtype == np.float64
    assert first["raw"] == b"\x00\x01"
    assert first["extra"] is None
    assert source[1]["name"] is None
    assert source[1]["metadata"] == {
        "dataset": "demo",
        "split": "train",
        "example_id": "1",
        "name": None,
        "extra": 5,
    }
    with pytest.raises(TypeError, match="sequence of mappings"):
        from_records({"x": 1})
    with pytest.raises(TypeError, match="wrap"):
        from_records([{"x": object()}])


def test_chunked_tables_locate_rows_and_return_zero_copy_arrays() -> None:
    vec_type = pa.list_(pa.float32())
    grid_type = pa.list_(pa.list_(pa.int16(), 2), 3)
    chunks = [
        pa.table(
            {
                "vec": pa.array(
                    [[float(i), float(i) + 0.5] for i in range(start, start + n)],
                    vec_type,
                ),
                "grid": pa.array(
                    [[[i, i], [i, -i], [0, 1]] for i in range(start, start + n)],
                    grid_type,
                ),
                "tags": pa.array(
                    [[f"t{i}"] for i in range(start, start + n)], pa.list_(pa.string())
                ),
                "row": pa.array(list(range(start, start + n)), pa.int64()),
            }
        )
        for start, n in ((0, 1), (1, 0), (1, 5), (6, 2))
    ]
    table = pa.concat_tables(chunks)
    assert table.column("row").num_chunks == 4
    source = from_arrow_table(table)

    for idx in range(len(source)):
        record = source[idx]
        assert record["row"] == idx
        assert record["vec"].dtype == np.float32
        np.testing.assert_array_equal(record["vec"], [idx, idx + 0.5])
        assert record["grid"].shape == (3, 2)
        np.testing.assert_array_equal(record["grid"][1], [idx, -idx])
        assert record["tags"] == [f"t{idx}"]
    assert source[-1]["row"] == 7
    with pytest.raises(IndexError):
        source[8]


def test_from_columns_validates_lengths_and_types() -> None:
    source = from_columns(
        {"a": np.arange(3), "b": pa.array(["x", "y", "z"]), "c": [True, False, None]}
    )
    assert source[2]["a"] == 2
    assert source[1]["metadata"]["b"] == "y"
    with pytest.raises(ValueError, match="equal lengths"):
        from_columns({"a": [1, 2], "b": [1]})
    with pytest.raises(ValueError, match="At least one column"):
        from_columns({})
    with pytest.raises(TypeError, match="sequence or array"):
        from_columns({"a": "abc"})


def test_python_sources_resolve_paths_with_and_without_base_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _touch(tmp_path / "a.png")
    source = from_records(
        [{"path": "a.png"}, {"path": "../elsewhere.png"}, {"path": None}],
        path_columns=["path"],
    )
    assert source[0]["path"] == os.fspath(tmp_path / "a.png")
    assert source[1]["path"] == os.fspath(tmp_path.parent / "elsewhere.png")
    assert source[2]["path"] is None

    with pytest.raises(ValueError, match="escapes base_dir"):
        from_records(
            [{"path": "../elsewhere.png"}], path_columns=["path"], base_dir=tmp_path
        )
    contained = from_columns(
        {"path": ["a.png"]}, path_columns=["path"], base_dir=tmp_path
    )
    assert contained[0]["path"] == os.fspath(tmp_path / "a.png")

    os.symlink(tmp_path / "a.png", tmp_path / "link.png")
    with pytest.raises(ValueError, match="is a symlink"):
        from_records([{"path": "link.png"}], path_columns=["path"])
    with pytest.raises(TypeError, match="must hold strings"):
        from_records([{"path": 3}], path_columns=["path"])
    with pytest.raises(ValueError, match="not found"):
        from_records([{"path": "a"}], path_columns=["image"])


@pytest.mark.parametrize(
    "ids",
    [
        pa.array([1.0, None, 2.5]),
        pa.array([True, None, False]),
        pa.array([b"a", None, b"b"]),
        pa.array([7, None, 9]),
        pa.array(["x", None, "y"]),
    ],
    ids=["float", "bool", "binary", "int", "string"],
)
def test_streamed_example_id_matches_per_row_example_id(ids: pa.Array) -> None:
    source = from_arrow_table(pa.table({"example_id": ids, "value": [1, 2, 3]}))
    streamed = pa.Table.from_batches(
        list(source.iter_metadata_batches(["example_id"]))
    ).column("example_id")
    assert streamed.to_pylist() == [
        source.get_record_metadata(i)["example_id"] for i in range(3)
    ]


def test_leaf_metadata_columns_auto_explicit_and_binary() -> None:
    table = pa.table(
        {
            "label": pa.array([1, 2], pa.int64()),
            "row_id": pa.array(["r0", "r1"]),
            "speaker": pa.array(["s0", "s1"]).dictionary_encode(),
            "blob": pa.array([b"id-0", b"id-1"]),
            "vec": pa.array([[1.0], [2.0]]),
        }
    )
    messages, handler = _capture_warnings()
    try:
        auto = from_arrow_table(table)
    finally:
        from loguru import logger

        logger.remove(handler)
    assert sum("'row_id'" in m for m in messages) == 1
    assert auto.get_record_metadata(1) == {
        "dataset": "arrow_table",
        "split": "",
        "example_id": "1",
        "label": 2,
        "speaker": "s1",
    }
    assert set(auto.metadata_column_paths()) == {
        "dataset",
        "split",
        "example_id",
        "label",
        "speaker",
    }

    explicit = from_arrow_table(
        table, metadata_columns={"src_row_id": "row_id", "blob_id": "blob"}
    )
    assert explicit.get_record_metadata(0) == {
        "dataset": "arrow_table",
        "split": "",
        "example_id": "0",
        "src_row_id": "r0",
        "blob_id": "id-0",
    }
    batches = list(explicit.iter_metadata_batches(["blob_id", "dataset"]))
    assert pa.Table.from_batches(batches).column("blob_id").to_pylist() == [
        "id-0",
        "id-1",
    ]

    for bad, match in (
        ({"row_id": "row_id"}, "reserved"),
        ({"example_id": "label"}, "derived by the source"),
        ({"x": "missing"}, "not found"),
        ({"x": "vec"}, "unsupported Arrow type"),
    ):
        with pytest.raises(ValueError, match=match):
            from_arrow_table(table, metadata_columns=bad)
    with pytest.raises(TypeError, match="metadata_columns must be"):
        from_arrow_table(table, metadata_columns="label")


@pytest.mark.parametrize(
    ("value", "match"),
    [(b"x" * 257, "257-byte"), (b"\xff\xfe", "not valid UTF-8")],
)
def test_binary_metadata_is_bounded_utf8(value: bytes, match: str) -> None:
    source = from_records([{"blob": value}], metadata_columns=["blob"])
    with pytest.raises(ValueError, match=match):
        source.get_record_metadata(0)
    with pytest.raises(ValueError, match=match):
        list(source.iter_metadata_batches(["blob"]))


def test_binary_view_metadata_streams_as_text() -> None:
    table = pa.table(
        {"x": [1, 2], "tag": pa.array([b"keep", b"drop"], pa.binary_view())}
    )
    source = from_arrow_table(table, metadata_columns=["tag"])

    assert source.get_record_metadata(0)["tag"] == "keep"
    assert filter_by_metadata(tag="keep").select_indices(source).tolist() == [0]


def test_metadata_column_is_reserved() -> None:
    with pytest.raises(ValueError, match="'metadata' column"):
        from_records([{"metadata": 1}])


@pytest.mark.parametrize("metadata_columns", [None, ["a"]])
def test_arrow_table_rejects_duplicate_column_names(
    metadata_columns: list[str] | None,
) -> None:
    table = pa.Table.from_arrays([pa.array([1]), pa.array([2])], names=["a", "a"])
    with pytest.raises(ValueError, match="column names must be unique"):
        from_arrow_table(table, metadata_columns=metadata_columns, fingerprint="v1")


def test_arrow_table_provenance_requires_fingerprint() -> None:
    table = pa.table({"x": [1, 2]})
    unverified = from_arrow_table(table)
    assert get_source_provenance(unverified).mode == "unverified"
    assert unverified.source_digest() is None

    named = from_arrow_table(table, fingerprint="v1")
    renamed = from_arrow_table(table, fingerprint="v2")
    assert get_source_provenance(named).mode == "user_fingerprint"
    assert named.source_digest() != renamed.source_digest()
    with pytest.raises(ValueError):
        from_arrow_table(table, fingerprint="")
    with pytest.raises(TypeError):
        from_arrow_table({"x": [1]})


def test_struct_cells_keep_numeric_field_dtypes_across_sliced_tables() -> None:
    """Struct fields extract like top-level columns, honoring the parent's offset."""
    segments = pa.array(
        [
            {"ids": [0], "crowd": [False]},
            {"ids": [1, 2], "crowd": [True, False]},
            None,
        ],
        pa.struct([("ids", pa.list_(pa.int32())), ("crowd", pa.list_(pa.bool_()))]),
    )
    table = pa.table({"segments": segments, "y": [0, 1, 2]}).slice(1)
    source = from_arrow_table(table, fingerprint="structs-v1")
    cell = source[0]["segments"]
    assert cell["ids"].dtype == np.int32
    np.testing.assert_array_equal(cell["ids"], [1, 2])
    np.testing.assert_array_equal(cell["crowd"], [True, False])
    assert source[1]["segments"] is None


def test_in_memory_builders_reject_zero_column_inputs() -> None:
    with pytest.raises(ValueError, match="At least one column"):
        from_arrow_table(pa.table({}), fingerprint="v1")
    with pytest.raises(ValueError, match="At least one column"):
        from_columns({})


def test_records_digest_is_independent_of_the_mount_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same relative records hash equally wherever the dataset tree is mounted."""
    records = [{"path": "img/a.png", "label": 0}, {"path": "img/b.png", "label": 1}]
    roots = [tmp_path / "host_a" / "data", tmp_path / "host_b" / "mnt" / "data"]
    for root in roots:
        _touch(root / "img" / "a.png")
        _touch(root / "img" / "b.png")

    digests = {
        from_records(records, path_columns=["path"], base_dir=root).source_digest()
        for root in roots
    }
    assert len(digests) == 1

    # Without base_dir, relative cells resolve against the working directory.
    cwd_digests = set()
    for root in roots:
        monkeypatch.chdir(root)
        cwd_digests.add(from_records(records, path_columns=["path"]).source_digest())
    assert len(cwd_digests) == 1

    # Paths still differ by content: another file name changes the digest.
    other = [{"path": "img/b.png", "label": 0}, {"path": "img/b.png", "label": 1}]
    assert (
        from_records(other, path_columns=["path"], base_dir=roots[0]).source_digest()
        not in digests
    )


def test_records_digest_is_memoized_and_content_addressed(tmp_path: Path) -> None:
    path = _touch(tmp_path / "a.png")
    source = from_records([{"path": os.fspath(path), "y": 1}], path_columns=["path"])
    digest = source.source_digest()
    assert get_source_provenance(source).mode == "verified"
    assert source._memo_digest == digest
    assert (
        from_records(
            [{"path": os.fspath(path), "y": 2}], path_columns=["path"]
        ).source_digest()
        != digest
    )

    stat = from_records(
        [{"path": os.fspath(path), "y": 1}], path_columns=["path"], stat_assets=True
    )
    before = stat.source_digest()
    assert stat._memo_digest is None
    path.write_bytes(b"longer payload")
    assert stat.source_digest() != before
    assert source.source_digest() == digest


def test_tabular_source_pickles_without_losing_rows() -> None:
    source = from_records([{"x": [1, 2]}, {"x": [3]}])
    clone = pickle.loads(pickle.dumps(source, protocol=5))
    np.testing.assert_array_equal(clone[1]["x"], [3])
    assert clone.source_digest() == source.source_digest()


@pytest.mark.parametrize(
    ("array", "match", "expected"),
    [
        (pa.array([1, -2, 1], pa.int8()), 1, [0, 2]),
        (pa.array([1, -2, 1], pa.int8()), 300, []),
        (pa.array([1, 2**63, 3], pa.uint64()), 2**63, [1]),
        (pa.array([1, 2, 3], pa.uint64()), -1, []),
        (pa.array(np.array([0.5, 1.5, 0.5], np.float16)), 0.5, [0, 2]),
        (pa.array([0.5, 0.2, 0.5], pa.float32()), 0.5, [0, 2]),
        (pa.array([0.1, 0.2, 0.1], pa.float32()), 0.1, []),
        (pa.array(["a", "b", "a"]).dictionary_encode(), "a", [0, 2]),
        (pa.array(["a", "b", "a"], pa.string_view()), "b", [1]),
        (pa.array([None, None, None], pa.null()), None, [0, 1, 2]),
        (pa.array([True, False, True]), 1, []),
        (pa.array([1, 0, 1], pa.int32()), True, []),
    ],
)
def test_metadata_filters_are_type_safe_over_arrow_columns(
    array: pa.Array, match: object, expected: list[int]
) -> None:
    source = from_arrow_table(pa.table({"col": array}), metadata_columns=["col"])
    selected = filter_by_metadata(col=match).select_indices(source)
    assert selected.tolist() == expected


def test_groupby_metadata_streams_across_combinators(tmp_path: Path) -> None:
    for split, classes in (("train", ("a", "b")), ("val", ("b",))):
        for cls in classes:
            _touch(tmp_path / split / cls / f"{split}-{cls}.png")
    train = from_folder(tmp_path, split="train")
    val = from_folder(tmp_path, split="val")
    concat = ConcatRecordSource([train, val])

    groups = groupby_metadata(concat, "class_name")
    assert sorted(groups) == ["a", "b"]
    assert groups["b"].select_indices(concat).tolist() == [1, 2]

    flt = filter_by_metadata(split="val")
    indices, digest = flt.select_with_digest(concat)
    assert indices.tolist() == [2]
    indexed = IndexedRecordSource(concat, indices, pre_filter_digest=digest)
    assert indexed[0]["metadata"]["example_id"] == "val/b/val-b.png"
    by_class = groupby_metadata(indexed, ["split", "class_index"])
    assert list(by_class) == [("val", 1)]


def test_leaf_text_metadata_exclusion_across_tabular_builders(tmp_path: Path) -> None:
    """Canonical and columns-mapped text keys are excluded from default metadata unless opted in."""
    manifest = tmp_path / "texts.jsonl"
    rows = [
        {
            "text": "long prose",
            "text_pair": "other prose",
            "body": "mapped prose",
            "year": 2024,
        },
        {"text": "more prose", "text_pair": "another", "body": "second", "year": 2025},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    for src in (
        from_manifest(manifest, columns={"text": "body"}, drop_unmapped=True),
        from_records(rows, columns={"text": "body"}, drop_unmapped=True),
        from_columns(
            {
                "text": [r["text"] for r in rows],
                "text_pair": [r["text_pair"] for r in rows],
                "body": [r["body"] for r in rows],
                "year": [r["year"] for r in rows],
            },
            columns={"text": "body"},
            drop_unmapped=True,
        ),
        from_arrow_table(
            pa.table(
                {
                    "text": [r["text"] for r in rows],
                    "text_pair": [r["text_pair"] for r in rows],
                    "body": [r["body"] for r in rows],
                    "year": [r["year"] for r in rows],
                }
            ),
            columns={"text": "body"},
            drop_unmapped=True,
        ),
    ):
        meta = src.get_record_metadata(0)
        assert "text" not in meta
        assert "text_pair" not in meta
        assert "body" not in meta
        assert meta["year"] == 2024
        assert src[0]["metadata"] == meta

    # Explicit metadata_columns opts text / renamed prose back in.
    opted = from_manifest(manifest, metadata_columns=["text"])
    assert opted.get_record_metadata(0)["text"] == "long prose"
    renamed = from_records(rows, metadata_columns={"snippet": "body"})
    assert renamed.get_record_metadata(0)["snippet"] == "mapped prose"


def test_from_manifest_jsonl_multilabel_class_to_index_and_scalar_precedence(
    tmp_path: Path,
) -> None:
    """JSONL class_to_index allows string lists and empty [] splits while rejecting int lists."""
    c2i = {"A": 0, "B": 1}

    # Multi-label string lists across both eager and lazy JSONL.
    multi = tmp_path / "multi.jsonl"
    multi.write_text(
        '{"text": "doc1", "labels": ["A", "B"]}\n{"text": "doc2", "labels": []}\n'
    )
    for mode in (True, False):
        src = from_manifest(
            multi, in_memory=mode, columns={"label": "labels"}, class_to_index=c2i
        )
        np.testing.assert_array_equal(src[0]["label"], np.array([0, 1], dtype=np.int64))
        np.testing.assert_array_equal(src[1]["label"], np.array([], dtype=np.int64))

    # All-empty [] split promotes list<null> to list<string>.
    all_empty = tmp_path / "empty_labels.jsonl"
    all_empty.write_text('{"text": "doc1", "label": []}\n')
    for mode in (True, False):
        src = from_manifest(all_empty, in_memory=mode, class_to_index=c2i)
        assert src.source.table.schema.field("label").type == pa.list_(pa.string())
        np.testing.assert_array_equal(src[0]["label"], np.array([], dtype=np.int64))

    # Non-string list on label column with class_to_index raises TypeError.
    int_lists = tmp_path / "int_labels.jsonl"
    int_lists.write_text('{"text": "doc1", "label": [0, 1]}\n')
    for mode in (True, False):
        with pytest.raises(TypeError, match="class_to_index"):
            from_manifest(int_lists, in_memory=mode, class_to_index=c2i)

    # Scalar-only precedence: explicit string_columns=['label'] still rejects lists with ValueError.
    for mode in (True, False):
        with pytest.raises(ValueError, match="must hold strings, not lists"):
            from_manifest(
                multi,
                in_memory=mode,
                columns={"label": "labels"},
                string_columns=["labels"],
                class_to_index=c2i,
            )

    # Existing scalar JSONL labels keep pinned_string_columns and unchanged digests.
    scalar = tmp_path / "scalar.jsonl"
    scalar.write_text('{"text": "doc1", "label": 1}\n{"text": "doc2", "label": 0}\n')
    s_eager = from_manifest(scalar, in_memory=True, class_to_index={"0": 10, "1": 20})
    s_lazy = from_manifest(scalar, in_memory=False, class_to_index={"0": 10, "1": 20})
    assert s_eager.source_digest() == s_lazy.source_digest()
    assert [int(s_lazy[i]["label"]) for i in range(2)] == [20, 10]


def test_lazy_jsonl_record_source_parity_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LazyJsonlRecordSource matches TabularRecordSource identically and obeys lifecycle contracts."""
    from concurrent.futures import ThreadPoolExecutor

    from xylax.sources import LazyJsonlRecordSource, TabularRecordSource
    import xylax.sources.tabular as tabular_mod

    _touch(tmp_path / "imgs" / "0.jpg", b"img0")
    _touch(tmp_path / "imgs" / "1.jpg", b"img1")
    manifest = tmp_path / "data.jsonl"
    rows = [
        {
            "example_id": "ex0",
            "split": 1,
            "image": "imgs/0.jpg",
            "text": "hello world",
            "num": 1,
            "int_list": [1, 2],
            "null_int_list": [1, None, 3],
            "null_bool_list": [True, None],
            "str_list": ["a", "b"],
            "year": 2023,
        },
        {
            "example_id": "ex1",
            "split": 1,
            "image": "imgs/1.jpg",
            "text": "second doc",
            "num": 2.5,
            "int_list": [3],
            "null_int_list": [4, 5],
            "null_bool_list": [False, True],
            "str_list": [],
            "year": 2024,
        },
        {
            "example_id": "ex2",
            "split": 2,
            "image": "imgs/0.jpg",
            "text": "other split",
            "sparse_other": "only_in_split_2",
        },
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    # CSV/TSV reject in_memory=False.
    csv_path = tmp_path / "m.csv"
    csv_path.write_text("x\n1\n")
    with pytest.raises(ValueError, match="only supported for format='jsonl'"):
        from_manifest(csv_path, in_memory=False)
    with pytest.raises(ValueError, match="in_memory"):
        from_manifest(manifest, split="1", in_memory="invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="in_memory"):
        from_manifest(manifest, split="1", in_memory=123)  # type: ignore[arg-type]

    eager = from_manifest(manifest, split="1", in_memory=True)
    lazy = from_manifest(manifest, split="1", in_memory=False)
    assert isinstance(eager, TabularRecordSource)
    assert isinstance(lazy, LazyJsonlRecordSource)
    assert lazy.source_digest() == eager.source_digest()
    assert lazy.describe_source() == eager.describe_source()
    assert lazy.record_keys() == eager.record_keys()
    assert lazy.metadata_column_paths() == eager.metadata_column_paths()
    assert len(lazy) == len(eager) == 2

    for idx in range(len(eager)):
        er, lr = eager[idx], lazy[idx]
        assert set(er) == set(lr)
        assert lr["metadata"] == er["metadata"] == lazy.get_record_metadata(idx)
        for key in er:
            if isinstance(er[key], np.ndarray):
                assert isinstance(lr[key], np.ndarray)
                assert lr[key].dtype == er[key].dtype
                if er[key].dtype == object:
                    assert lr[key].tolist() == er[key].tolist()
                else:
                    np.testing.assert_array_equal(lr[key], er[key])
            else:
                assert lr[key] == er[key]

    # Auto threshold triggers LazyJsonlRecordSource when file size >= threshold.
    monkeypatch.setattr(tabular_mod, "_LAZY_JSONL_AUTO_THRESHOLD_BYTES", 10)
    auto_lazy = from_manifest(manifest, split="1", in_memory="auto")
    assert isinstance(auto_lazy, LazyJsonlRecordSource)
    assert auto_lazy.source_digest() == eager.source_digest()

    # Pure-text zero-metadata JSONL (0 columns in _meta).
    pure_text = tmp_path / "pure.jsonl"
    pure_text.write_text('{"text": "a"}\n{"text": "b"}\n')
    pt_eager = from_manifest(pure_text, in_memory=True)
    pt_lazy = from_manifest(pure_text, in_memory=False)
    assert pt_lazy.source_digest() == pt_eager.source_digest()
    assert len(pt_lazy) == 2
    assert pt_lazy[1] == pt_eager[1]
    assert pt_lazy.get_record_metadata(0) == pt_eager.get_record_metadata(0)
    assert (
        list(pt_lazy.iter_metadata_batches(["example_id"]))[0].to_pydict()
        == list(pt_eager.iter_metadata_batches(["example_id"]))[0].to_pydict()
    )

    # stat_assets=True matches eager without materializing .table.
    stat_eager = from_manifest(manifest, split="1", in_memory=True, stat_assets=True)
    stat_lazy = from_manifest(manifest, split="1", in_memory=False, stat_assets=True)
    monkeypatch.setattr(
        LazyJsonlRecordSource,
        "table",
        property(
            lambda self: (_ for _ in ()).throw(AssertionError("table materialized"))
        ),
    )
    assert stat_lazy.source_digest() == stat_eager.source_digest()
    monkeypatch.undo()

    # .table materializes on demand without caching on self.
    tbl = lazy.table
    assert tbl.equals(eager.table)
    assert "_table" not in lazy.__dict__

    # Thread safety via concurrent reads.
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: lazy[i % 2]["text"], range(32)))
    assert results == ["hello world" if i % 2 == 0 else "second doc" for i in range(32)]

    # release_handles reopens cleanly; pickle round-trip drops fd; close() raises RuntimeError.
    lazy.release_handles()
    assert lazy._fd_holder[0] is None
    assert lazy[0]["text"] == "hello world"
    cloned = pickle.loads(pickle.dumps(lazy, protocol=5))
    assert cloned[1]["text"] == "second doc"
    cloned.close()
    assert lazy[0]["text"] == "hello world"
    lazy.close()
    for fn in (
        lambda: lazy[0],
        lambda: lazy.get_record_metadata(0),
        lambda: list(lazy.iter_metadata_batches(["dataset"])),
        lambda: lazy.table,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            fn()
    closed_clone = pickle.loads(pickle.dumps(lazy, protocol=5))
    with pytest.raises(RuntimeError, match="closed"):
        _ = closed_clone[0]

    # MAX_JSONL_LINE_BYTES cap and short-read error.
    overlong = tmp_path / "overlong.jsonl"
    overlong.write_text('{"text": "' + ("x" * 128) + '"}\n')
    monkeypatch.setattr(tabular_mod, "MAX_JSONL_LINE_BYTES", 64)
    for mode in (True, False):
        with pytest.raises(ValueError, match="MAX_JSONL_LINE_BYTES"):
            from_manifest(overlong, in_memory=mode)
    monkeypatch.undo()

    trunc = tmp_path / "trunc.jsonl"
    trunc.write_text('{"text": "long enough line"}\n')
    trunc_src = from_manifest(trunc, in_memory=False)
    trunc.write_text('{"text": "hi"}')
    with pytest.raises(RuntimeError, match="Short read"):
        _ = trunc_src[0]
