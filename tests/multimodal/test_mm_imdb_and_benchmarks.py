"""Offline tests for ``from_mm_imdb`` (1.0 & 2.0) and ArxivCap-60k / BIOMEDICA-15k recipes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest

from text._helpers import build_synthetic_tokenizer_file
import xylax
from xylax.core.registry import PRESET_REGISTRY
from xylax.core.specs import LoaderOptions, TopologySpec
import xylax.multimodal
from xylax.multimodal.host.sources.mm_imdb import MM_IMDB_23_GENRES, from_mm_imdb
from xylax.multimodal.specs import VisionTextSpec
from xylax.sources import from_arrow, from_manifest
from xylax.text.specs import TokenizerConfig


def _save_poster(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), color=color).save(path, format="JPEG")


def _write_movie(
    directory: Path,
    imdb_id: str,
    *,
    ext: str,
    payload: dict[str, Any],
    color: tuple[int, int, int] = (50, 100, 150),
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{imdb_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    _save_poster(directory / f"{imdb_id}{ext}", color)


def test_from_mm_imdb_v1_layout_and_contracts(tmp_path: Path) -> None:
    root = tmp_path / "mmimdb_v1"
    data_dir = root / "dataset"
    _write_movie(
        data_dir,
        "0001",
        ext=".jpeg",
        payload={
            "genres": ["Drama", "Action", "Action", "NonCanonicalGenre"],
            "plot": ["  First summary.  ", "   ", "Second summary."],
            "year": 1999,
        },
    )
    _write_movie(
        data_dir,
        "0002",
        ext=".jpeg",
        payload={
            "genres": ["Sci-Fi"],
            "plot": "Single bare plot string",
            "year": "2001",
        },
    )
    _write_movie(
        data_dir,
        "0003",
        ext=".jpeg",
        payload={
            "genres": ["Comedy"],
            "plot": ["Test plot"],
            "year": "unknown",
        },
    )
    (root / "split.json").write_text(
        json.dumps({"train": ["0001"], "dev": ["0002"], "test": ["0003"]}),
        encoding="utf-8",
    )

    src_train = from_mm_imdb(root, split="train", version="auto")
    assert len(src_train) == 1
    s0 = src_train[0]
    assert s0["image"].endswith("0001.jpeg")
    assert s0["text"] == ["First summary.", "Second summary."]
    expected_genres = sorted(
        [MM_IMDB_23_GENRES.index("Action"), MM_IMDB_23_GENRES.index("Drama")]
    )
    assert s0["label"].tolist() == expected_genres
    assert s0["metadata"]["year"] == 1999
    assert s0["metadata"]["imdb_id"] == "0001"
    assert s0["metadata"]["example_id"] == "0001"
    # Plot text is excluded from metadata
    assert "text" not in src_train.metadata_column_paths()

    # split="val" maps to upstream "dev" in 1.0
    src_val = from_mm_imdb(root, split="val", version="1.0")
    assert len(src_val) == 1
    assert src_val[0]["text"] == ["Single bare plot string"]
    assert src_val[0]["metadata"]["year"] == 2001

    # Unparseable year becomes None
    src_test = from_mm_imdb(root, split="test", version="1.0")
    assert src_test[0]["metadata"]["year"] is None

    # split="dev" gives actionable hint pointing to split="val"
    with pytest.raises(ValueError, match="split='val'"):
        from_mm_imdb(root, split="dev")  # type: ignore[arg-type]

    # split.json with both "dev" and "val" fails closed
    ambig_v1 = tmp_path / "ambig_v1"
    ambig_v1.mkdir()
    (ambig_v1 / "split.json").write_text(
        json.dumps(
            {"train": ["0001"], "dev": ["0002"], "val": ["0002"], "test": ["0003"]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="both 'dev' and 'val'"):
        from_mm_imdb(ambig_v1, split="val", version="1.0")


def test_from_mm_imdb_v2_layout_jpg_and_jpeg_fallback(tmp_path: Path) -> None:
    root = tmp_path / "mmimdb_v2"
    (root / "processor").mkdir(parents=True)
    (root / "processor" / "imdbtrain.txt").write_text(
        "tt100\n\ntt101\n", encoding="utf-8"
    )
    (root / "processor" / "imdbdev.txt").write_text("tt102\n", encoding="utf-8")
    (root / "processor" / "imdbtest.txt").write_text("tt103\n", encoding="utf-8")

    imdb_dir = root / "imdb"
    _write_movie(
        imdb_dir,
        "tt100",
        ext=".jpg",
        payload={"genres": ["Horror"], "plot": "Spooky story.", "year": 2020},
    )
    _write_movie(
        imdb_dir,
        "tt101",
        ext=".jpeg",  # fallback
        payload={"genres": ["Thriller"], "plot": ["Tense plot."]},
    )
    _write_movie(
        imdb_dir,
        "tt102",
        ext=".jpg",
        payload={"genres": ["Animation"], "plot": "Animated movie.", "year": 2018},
    )
    _write_movie(
        imdb_dir,
        "tt103",
        ext=".jpg",
        payload={"genres": ["War"], "plot": "Historical film.", "year": 2016},
    )

    src_train = from_mm_imdb(root, split="train", version="auto")
    assert len(src_train) == 2
    assert src_train[0]["image"].endswith("tt100.jpg")
    assert src_train[1]["image"].endswith("tt101.jpeg")
    assert src_train[1]["metadata"]["year"] is None

    # split="val" reads imdbdev.txt
    src_val = from_mm_imdb(root, split="val", version="2.0")
    assert len(src_val) == 1
    assert src_val[0]["metadata"]["imdb_id"] == "tt102"


def test_from_mm_imdb_fail_closed_errors_and_symlinks(tmp_path: Path) -> None:
    # Empty root -> FileNotFoundError
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="MM-IMDb"):
        from_mm_imdb(empty)

    # Ambiguous root containing both 1.0 and 2.0
    both = tmp_path / "both"
    both.mkdir()
    (both / "split.json").write_text(json.dumps({"train": ["0001"]}), encoding="utf-8")
    (both / "imdbtrain.txt").write_text("0001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous"):
        from_mm_imdb(both, version="auto")

    # Path traversal ID rejected
    bad_id = tmp_path / "bad_id"
    bad_id.mkdir()
    (bad_id / "split.json").write_text(
        json.dumps({"train": ["../escape"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="disallowed path characters"):
        from_mm_imdb(bad_id, version="1.0")

    # Missing poster fails closed
    miss_img = tmp_path / "miss_img"
    miss_img.mkdir()
    (miss_img / "split.json").write_text(
        json.dumps({"train": ["0001"]}), encoding="utf-8"
    )
    (miss_img / "0001.json").write_text(
        json.dumps({"genres": ["Drama"], "plot": "Plot."}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="poster image"):
        from_mm_imdb(miss_img, version="1.0")

    # Zero canonical genres fails closed
    zero_g = tmp_path / "zero_g"
    _write_movie(
        zero_g, "0001", ext=".jpeg", payload={"genres": ["Talk-Show"], "plot": "Plot."}
    )
    (zero_g / "split.json").write_text(
        json.dumps({"train": ["0001"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="zero canonical genres"):
        from_mm_imdb(zero_g, version="1.0")

    # Empty-after-stripping plot fails closed
    empty_plot = tmp_path / "empty_plot"
    _write_movie(
        empty_plot, "0001", ext=".jpeg", payload={"genres": ["Drama"], "plot": ["   "]}
    )
    (empty_plot / "split.json").write_text(
        json.dumps({"train": ["0001"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="empty 'plot'"):
        from_mm_imdb(empty_plot, version="1.0")

    # Bool year fails closed
    bool_year = tmp_path / "bool_year"
    _write_movie(
        bool_year,
        "0001",
        ext=".jpeg",
        payload={"genres": ["Drama"], "plot": "Plot.", "year": True},
    )
    (bool_year / "split.json").write_text(
        json.dumps({"train": ["0001"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="bool 'year'"):
        from_mm_imdb(bool_year, version="1.0")

    # Symlink rejected when allow_symlinks=False
    outside = tmp_path / "outside"
    _save_poster(outside / "real.jpeg", (10, 20, 30))
    sym_root = tmp_path / "sym_root"
    sym_root.mkdir()
    (sym_root / "split.json").write_text(
        json.dumps({"train": ["0001"]}), encoding="utf-8"
    )
    (sym_root / "0001.json").write_text(
        json.dumps({"genres": ["Drama"], "plot": "Plot."}), encoding="utf-8"
    )
    os.symlink(outside / "real.jpeg", sym_root / "0001.jpeg")
    with pytest.raises(ValueError, match="symlink"):
        from_mm_imdb(sym_root, version="1.0", allow_symlinks=False)


def test_offline_arxivcap_60k_and_biomedica_15k_recipes(tmp_path: Path) -> None:
    tok_path = build_synthetic_tokenizer_file(tmp_path / "tok")
    biomed_preset = PRESET_REGISTRY.get("biomedclip_224")
    assert isinstance(biomed_preset, VisionTextSpec)

    # 1. ArxivCap-60k recipe (96-class multi-label via from_manifest JSONL + local figures)
    arxiv_dir = tmp_path / "arxivcap"
    arxiv_rows = []
    for i in range(4):
        rel = f"figs/fig_{i}.jpg"
        _save_poster(arxiv_dir / rel, (i * 50, 100, 150))
        arxiv_rows.append(
            {
                "id": f"2401.{i:05d}",
                "figure_path": rel,
                "caption": f"hello world alpha tok{i}",
                "categories": [i, (i + 17) % 96],
                "split": "train",
            }
        )
    manifest = arxiv_dir / "arxivcap.jsonl"
    manifest.write_text(
        "\n".join(json.dumps(r) for r in arxiv_rows) + "\n", encoding="utf-8"
    )

    arxiv_src = from_manifest(
        manifest,
        format="jsonl",
        split="train",
        split_column="split",
        path_columns=("figure_path",),
        base_dir=arxiv_dir,
        dataset_name="arxivcap",
        columns={"image": "figure_path", "text": "caption", "label": "categories"},
    )
    assert "caption" not in arxiv_src.metadata_column_paths()
    arxiv_spec = biomed_preset.with_tokenizer(
        TokenizerConfig.from_file(tok_path)
    ).replace(
        vision=biomed_preset.vision.replace(image_size=32, val_resize_size=32),
        labeled=True,
        label_mode="multi_label",
        num_classes=96,
    )
    arxiv_bundle = xylax.load(
        arxiv_src,
        arxiv_spec,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
        topology=TopologySpec(data_shards=1),
    )
    with arxiv_bundle.iter_ready() as it:
        arxiv_batch = next(iter(it))
    assert arxiv_batch["image"].shape == (2, 3, 32, 32)
    assert arxiv_batch["input_ids"].shape == (2, 256)
    assert arxiv_batch["label"].shape == (2, 96)
    assert float(np.asarray(arxiv_batch["label"]).sum()) == 4.0

    # 2. BIOMEDICA-15k recipe (64-class multi-label via from_arrow IPC + embedded image bytes/paths)
    bio_dir = tmp_path / "biomedica"
    img_paths = []
    for i in range(4):
        p = bio_dir / f"slide_{i}.jpg"
        _save_poster(p, (20, i * 50, 200))
        img_paths.append(str(p))
    arrow_path = bio_dir / "biomedica.arrow"
    table = pa.table(
        {
            "example_id": [f"pmc_{i}" for i in range(4)],
            "image_path": img_paths,
            "caption_text": [f"cat dog beta tok{i}" for i in range(4)],
            "taxonomy_ids": pa.array(
                [[i % 64, (i + 5) % 64] for i in range(4)], pa.list_(pa.int64())
            ),
        }
    )
    with (
        pa.OSFile(str(arrow_path), "wb") as sink,
        pa_ipc.new_file(sink, table.schema) as writer,
    ):
        writer.write_table(table)

    bio_src = from_arrow(
        arrow_path,
        dataset_name="biomedica",
        split="train",
        columns={
            "image": "image_path",
            "text": "caption_text",
            "label": "taxonomy_ids",
        },
    )
    assert "caption_text" not in bio_src.metadata_column_paths()
    bio_spec = biomed_preset.with_tokenizer(
        TokenizerConfig.from_file(tok_path)
    ).replace(
        vision=biomed_preset.vision.replace(image_size=32, val_resize_size=32),
        labeled=True,
        label_mode="multi_label",
        num_classes=64,
    )
    bio_bundle = xylax.load(
        bio_src,
        bio_spec,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
        topology=TopologySpec(data_shards=1),
    )
    with bio_bundle.iter_ready() as it:
        bio_batch = next(iter(it))
    assert bio_batch["image"].shape == (2, 3, 32, 32)
    assert bio_batch["input_ids"].shape == (2, 256)
    assert bio_batch["label"].shape == (2, 64)
    assert float(np.asarray(bio_batch["label"]).sum()) == 4.0
