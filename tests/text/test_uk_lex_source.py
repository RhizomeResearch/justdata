"""Offline tests for ``from_uk_lex`` release builder, lazy JSONL memory scaling, and sidecars."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pytest

import xylax
from xylax.core.cache import CachePolicy
from xylax.core.metadata import MetadataSidecar
from xylax.core.protocols import (
    ColumnarMetadataSource,
    release_source_handles,
    walk_record_sources,
)
from xylax.core.specs import LoaderOptions, TopologySpec
from xylax.sources import LazyJsonlRecordSource, from_manifest
import xylax.sources.tabular as tabular_mod
import xylax.text
from xylax.text.host.sources.uk_lex import (
    UK_LEX_18_LABELS,
    UK_LEX_69_LABELS,
    from_uk_lex,
)
from xylax.text.specs import TextSpec, TokenizerConfig

from ._helpers import build_synthetic_tokenizer_file


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def _sample_uk_lex_rows(subset: str = "uk_lex69") -> list[dict[str, object]]:
    vocab = UK_LEX_69_LABELS if subset == "uk_lex69" else UK_LEX_18_LABELS
    return [
        {
            "id": "ukpga/1998/1",
            "year": "1998",
            "labels": [vocab[0], vocab[2]],
            "title": "Education Reform Act",
            "body": "An act relating to schools and councils.",
            "data_type": "train",
        },
        {
            "id": "ukpga/2004/7",
            "year": "2004",
            "labels": [vocab[1]],
            "title": "",
            "body": "Body only statute text.",
            "data_type": "val",
        },
        {
            "id": "ukpga/2015/9",
            "year": "2015",
            "labels": [vocab[3]],
            "title": "Title only statute.",
            "body": "   ",
            "data_type": "test",
        },
    ]


def test_from_uk_lex_69_and_18_splits_metadata_and_contracts(tmp_path: Path) -> None:
    root69 = tmp_path / "uklex69"
    _write_jsonl(
        root69 / "uklex_v2.0" / "uk-lex69.jsonl", _sample_uk_lex_rows("uk_lex69")
    )

    src_all = from_uk_lex(root69, split="all", subset="uk_lex69")
    assert len(src_all) == 3
    assert isinstance(src_all, ColumnarMetadataSource)
    assert src_all.record_keys() == frozenset({"text", "label", "metadata"})
    assert len(src_all.child_sources()) == 1
    assert src_all.describe_source() == {
        "kind": "uk_lex",
        "subset": "uk_lex69",
        "split": "all",
        "num_examples": 3,
    }
    prov = src_all.provenance()
    assert prov.mode == "verified"
    assert prov.digest is not None

    s0 = src_all[0]
    assert (
        s0["text"] == "Education Reform Act\n\nAn act relating to schools and councils."
    )
    assert s0["label"].tolist() == [0, 2]
    assert s0["metadata"] == src_all.get_record_metadata(0)
    assert s0["metadata"] == {
        "dataset": "uk_lex69",
        "split": "all",
        "example_id": "ukpga/1998/1",
        "year": 1998,
        "data_type": "train",
    }
    assert src_all[1]["text"] == "Body only statute text."
    assert src_all[2]["text"] == "Title only statute."

    # Single split filtering (Zenodo 6355465 uses data_type='val', not 'dev')
    src_val = from_uk_lex(root69, split="val", subset="uk_lex69")
    assert len(src_val) == 1
    assert src_val[0]["metadata"]["example_id"] == "ukpga/2004/7"
    assert src_val[0]["metadata"]["split"] == "val"
    with pytest.raises(ValueError, match="split='val'"):
        from_uk_lex(root69, split="dev", subset="uk_lex69")  # type: ignore[arg-type]

    # Metadata batches contain zero raw text and integer year
    batches = list(
        src_all.iter_metadata_batches(
            ("dataset", "split", "example_id", "year", "data_type")
        )
    )
    table = pa.Table.from_batches(batches)
    assert table.column("year").type == pa.int64()
    assert table.column("year").to_pylist() == [1998, 2004, 2015]
    assert "text" not in src_all.metadata_column_paths()
    assert "body" not in src_all.metadata_column_paths()
    assert "title" not in src_all.metadata_column_paths()

    # uk_lex18 subset under root directly
    root18 = tmp_path / "uklex18"
    _write_jsonl(root18 / "uk-lex18.jsonl", _sample_uk_lex_rows("uk_lex18"))
    src18 = from_uk_lex(root18, split="train", subset="uk_lex18")
    assert len(src18) == 1
    assert src18[0]["label"].tolist() == [0, 2]

    src_all.release_handles()
    src_val.release_handles()
    src18.release_handles()


def test_from_uk_lex_years_filtering_validation_and_zero_grain_import(
    tmp_path: Path,
) -> None:
    root = tmp_path / "uklex"
    _write_jsonl(root / "uk-lex69.jsonl", _sample_uk_lex_rows("uk_lex69"))

    filtered = from_uk_lex(root, split="all", years=[2015, 1998, 2015])
    assert len(filtered) == 2
    assert [filtered[i]["metadata"]["year"] for i in range(len(filtered))] == [
        1998,
        2015,
    ]
    # Canonicalized years produce identical provenance digest regardless of input order/dups
    filtered_sorted = from_uk_lex(root, split="all", years=[1998, 2015])
    assert filtered.provenance().digest == filtered_sorted.provenance().digest

    with pytest.raises(TypeError, match="years"):
        from_uk_lex(root, split="all", years="1998")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        from_uk_lex(root, split="all", years=[])
    with pytest.raises(TypeError, match="integers"):
        from_uk_lex(root, split="all", years=[True])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="no records"):
        from_uk_lex(root, split="all", years=[1900])

    # Verify years filtering never imports grain
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from xylax.text.host.sources.uk_lex import from_uk_lex; "
                f"s = from_uk_lex({str(root)!r}, split='all', years=[1998, 2015]); "
                "assert len(s) == 2; "
                "assert 'grain' not in sys.modules, 'grain leaked!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_from_uk_lex_fail_closed_errors_and_symlinks(tmp_path: Path) -> None:
    # Missing file
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="uk-lex69.jsonl"):
        from_uk_lex(empty_dir)

    # Multiple candidates
    dup_dir = tmp_path / "dup"
    _write_jsonl(dup_dir / "uk-lex69.jsonl", _sample_uk_lex_rows())
    _write_jsonl(dup_dir / "uklex_v2.0" / "uk-lex69.jsonl", _sample_uk_lex_rows())
    with pytest.raises(ValueError, match="multiple"):
        from_uk_lex(dup_dir)

    # Symlink rejected when allow_symlinks=False
    real_file = _write_jsonl(
        tmp_path / "outside" / "uk-lex69.jsonl", _sample_uk_lex_rows()
    )
    sym_dir = tmp_path / "sym"
    sym_dir.mkdir()
    os.symlink(real_file, sym_dir / "uk-lex69.jsonl")
    with pytest.raises(ValueError, match="symlink"):
        from_uk_lex(sym_dir, allow_symlinks=False)

    # Non-integer year rejected
    bad_year_dir = tmp_path / "bad_year"
    rows = _sample_uk_lex_rows()
    rows[0]["year"] = "nineteen-ninety-eight"
    _write_jsonl(bad_year_dir / "uk-lex69.jsonl", rows)
    with pytest.raises(ValueError, match="non-integer year"):
        from_uk_lex(bad_year_dir, split="all")

    # Both title and body blank rejected on __getitem__
    blank_dir = tmp_path / "blank"
    rows_blank = _sample_uk_lex_rows()
    rows_blank[0]["title"] = "   "
    rows_blank[0]["body"] = ""
    _write_jsonl(blank_dir / "uk-lex69.jsonl", rows_blank)
    src_blank = from_uk_lex(blank_dir, split="all")
    with pytest.raises(ValueError, match="empty 'title' and 'body'"):
        _ = src_blank[0]


def test_uk_lex_zero_prose_in_metadata_sidecar_and_lazy_pickle_scaling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # End-to-end cache + MetadataSidecar contains zero raw prose
    root = tmp_path / "uklex"
    _write_jsonl(root / "uk-lex69.jsonl", _sample_uk_lex_rows("uk_lex69"))
    tok_path = build_synthetic_tokenizer_file(tmp_path / "tok")

    src = from_uk_lex(root, split="all", subset="uk_lex69")
    spec = TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_path),
        max_length=16,
        label_mode="multi_label",
        num_classes=len(UK_LEX_69_LABELS),
    )
    cache_dir = tmp_path / "cache"
    sidecar = MetadataSidecar()
    bundle = xylax.load(
        src,
        spec,
        loader_options=LoaderOptions(global_batch_size=3, mode="eval", num_workers=0),
        topology=TopologySpec(data_shards=1),
        cache=CachePolicy(
            path=cache_dir,
            cutpoint="host_preprocessed",
            max_bytes=16 * 1024 * 1024,
            max_examples=100,
        ),
        sidecar=sidecar,
    )
    with bundle.iter_host() as it:
        batch = next(iter(it))
    assert batch["label"].shape == (3, 69)

    meta_files = list(cache_dir.rglob("metadata.arrow"))
    assert len(meta_files) == 1
    with pa.memory_map(str(meta_files[0]), "r") as mm:
        meta_table = pa.ipc.open_file(mm).read_all()
    meta_cols = set(meta_table.column_names)
    assert not (meta_cols & {"text", "body", "title"})
    assert "year" in meta_cols
    assert meta_table.column("example_id").to_pylist()[0] == "ukpga/1998/1"

    assert len(sidecar.records) == 3
    for rec in sidecar.records.values():
        assert not (set(rec.keys()) & {"text", "body", "title"})
        assert "year" in rec

    # Lazy JSONL pickle size stays nearly constant when prose grows 10x
    short_jsonl = _write_jsonl(
        tmp_path / "short.jsonl",
        [
            {
                "id": f"doc-{i}",
                "year": 2000 + i,
                "body": "word " * 100,
                "labels": ["EU"],
            }
            for i in range(40)
        ],
    )
    long_jsonl = _write_jsonl(
        tmp_path / "long.jsonl",
        [
            {
                "id": f"doc-{i}",
                "year": 2000 + i,
                "body": "word " * 1000,
                "labels": ["EU"],
            }
            for i in range(40)
        ],
    )
    short_file_bytes = short_jsonl.stat().st_size
    long_file_bytes = long_jsonl.stat().st_size
    assert long_file_bytes >= 8 * short_file_bytes

    lazy_short = from_manifest(
        short_jsonl, format="jsonl", in_memory=False, metadata_columns=("id", "year")
    )
    lazy_long = from_manifest(
        long_jsonl, format="jsonl", in_memory=False, metadata_columns=("id", "year")
    )
    pickle_short = len(pickle.dumps(lazy_short))
    pickle_long = len(pickle.dumps(lazy_long))
    assert abs(pickle_long - pickle_short) < 512
    assert pickle_long < long_file_bytes // 10
    lazy_short.close()
    lazy_long.close()

    # from_uk_lex itself auto-switches to LazyJsonlRecordSource above the byte threshold
    # while preserving exact source_digest and record parity with the in-memory path.
    monkeypatch.setattr(tabular_mod, "_LAZY_JSONL_AUTO_THRESHOLD_BYTES", 0)
    src_lazy = from_uk_lex(root, split="all", subset="uk_lex69")
    try:
        assert any(
            isinstance(node, LazyJsonlRecordSource)
            for node in walk_record_sources(src_lazy)
        )
        assert src_lazy.source_digest() == src.source_digest()
        for i in range(len(src)):
            rec_lazy = src_lazy[i]
            rec_mem = src[i]
            assert rec_lazy["text"] == rec_mem["text"]
            assert rec_lazy["metadata"] == rec_mem["metadata"]
            assert np.array_equal(rec_lazy["label"], rec_mem["label"])
    finally:
        release_source_handles(src_lazy)
