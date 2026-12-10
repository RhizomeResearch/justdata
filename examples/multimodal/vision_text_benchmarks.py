"""Multimodal vision+text pipelines: MM-IMDb 2.0, ArxivCap-60k, and BIOMEDICA-15k recipes.

Runs offline on synthetic fixtures by default (creating a tiny MM-IMDb 2.0 release, a
JSONL ArxivCap-style manifest, an uncompressed Arrow IPC BIOMEDICA-style shard, and a
local ``tokenizer.json``). Pass ``--mm-imdb-root`` to load a real extracted MM-IMDb 1.0
or 2.0 release.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from PIL import Image
import pyarrow as pa
import pyarrow.ipc as pa_ipc
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

import xylax
from xylax.core import LoaderOptions, TopologySpec
import xylax.multimodal
from xylax.multimodal import VisionTextSpec, from_mm_imdb
from xylax.sources import from_arrow, from_manifest
import xylax.text
from xylax.text import TokenizerConfig


def _write_demo_tokenizer(dest: Path) -> Path:
    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "a",
        "b",
        "hello",
        "world",
        "xylax",
        "probe",
        "123",
        "drama",
        "action",
        "movie",
        "poster",
        "caption",
        "figure",
        "radiograph",
        "curve",
    ]
    vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    tok.enable_padding(pad_id=vocab["[PAD]"], pad_token="[PAD]")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "tokenizer.json"
    tok.save(str(out))
    return out


def _save_jpeg(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path, format="JPEG")


def _write_synthetic_mm_imdb_v2(root: Path) -> None:
    (root / "processor").mkdir(parents=True, exist_ok=True)
    ids = ["tt001", "tt002", "tt003", "tt004"]
    (root / "processor" / "imdbtrain.txt").write_text(
        "\n".join(ids) + "\n", encoding="utf-8"
    )
    (root / "processor" / "imdbdev.txt").write_text("tt001\n", encoding="utf-8")
    (root / "processor" / "imdbtest.txt").write_text("tt002\n", encoding="utf-8")
    genres_list = [["Action", "Drama"], ["Comedy"], ["Sci-Fi", "Thriller"], ["Horror"]]
    for idx, imdb_id in enumerate(ids):
        _save_jpeg(root / "imdb" / f"{imdb_id}.jpg", (40 * idx, 90, 180))
        (root / "imdb" / f"{imdb_id}.json").write_text(
            json.dumps(
                {
                    "genres": genres_list[idx],
                    "plot": [f"movie drama poster {idx}", f"action movie {idx}"],
                    "year": 2010 + idx,
                }
            ),
            encoding="utf-8",
        )


def _write_synthetic_arxivcap(root: Path) -> Path:
    rows = []
    for i in range(4):
        rel = f"figures/fig_{i}.jpg"
        _save_jpeg(root / rel, (20, 60 * i, 140))
        rows.append(
            {
                "id": f"2401.{i:05d}",
                "figure_path": rel,
                "caption": f"figure curve caption {i}",
                "categories": [i, (i + 12) % 96],
                "split": "train",
            }
        )
    manifest = root / "arxivcap.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return manifest


def _write_synthetic_biomedica(root: Path) -> Path:
    img_paths: list[str] = []
    for i in range(4):
        slide_path = root / "slides" / f"slide_{i}.jpg"
        _save_jpeg(slide_path, (30, 80, 50 * i))
        img_paths.append(str(slide_path))
    table = pa.table(
        {
            "example_id": [f"pmc_{i:04d}" for i in range(4)],
            "image_path": img_paths,
            "caption_text": [f"radiograph figure caption {i}" for i in range(4)],
            "taxonomy_ids": pa.array(
                [[i % 64, (i + 9) % 64] for i in range(4)], pa.list_(pa.int64())
            ),
            "year": [2020 + i for i in range(4)],
            "pmc_id": [f"PMC{10000 + i}" for i in range(4)],
        }
    )
    arrow_path = root / "biomedica.arrow"
    with (
        pa.OSFile(str(arrow_path), "wb") as sink,
        pa_ipc.new_file(sink, table.schema) as writer,
    ):
        writer.write_table(table)
    return arrow_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mm-imdb-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tok_cfg = TokenizerConfig.from_file(_write_demo_tokenizer(tmp_path / "tok"))

        # 1. MM-IMDb 2.0 (23-genre multi-label fusion).
        mm_root = args.mm_imdb_root
        if mm_root is None:
            mm_root = tmp_path / "mm_imdb"
            _write_synthetic_mm_imdb_v2(mm_root)
        mm_source = from_mm_imdb(mm_root, split="train", version="auto")
        mm_spec = (
            VisionTextSpec.from_preset("multimodal_fusion_224")
            .with_tokenizer(tok_cfg)
            .replace(label_mode="multi_label", num_classes=23)
        )
        mm_bundle = xylax.load(
            mm_source,
            mm_spec,
            loader_options=LoaderOptions(
                global_batch_size=args.batch_size, mode="eval", num_workers=0
            ),
            topology=TopologySpec(data_shards=1),
        )
        print(mm_bundle.describe())
        with mm_bundle.iter_ready() as batches:
            mm_batch = next(iter(batches))
        print(
            "MM-IMDb batch:",
            "image",
            mm_batch["image"].shape,
            "input_ids",
            mm_batch["input_ids"].shape,
            "label",
            mm_batch["label"].shape,
        )

        # 2. ArxivCap-60k generic-loader recipe (96-class multi-label + BiomedCLIP preset).
        arxiv_dir = tmp_path / "arxivcap"
        manifest = _write_synthetic_arxivcap(arxiv_dir)
        arxiv_source = from_manifest(
            manifest,
            format="jsonl",
            split="train",
            split_column="split",
            path_columns=("figure_path",),
            base_dir=arxiv_dir,
            dataset_name="arxivcap",
            columns={"image": "figure_path", "text": "caption", "label": "categories"},
        )
        arxiv_spec = (
            VisionTextSpec.from_preset("biomedclip_224")
            .with_tokenizer(tok_cfg)
            .replace(labeled=True, label_mode="multi_label", num_classes=96)
        )
        arxiv_bundle = xylax.load(
            arxiv_source,
            arxiv_spec,
            loader_options=LoaderOptions(
                global_batch_size=args.batch_size, mode="eval", num_workers=0
            ),
            topology=TopologySpec(data_shards=1),
        )
        with arxiv_bundle.iter_ready() as batches:
            arxiv_batch = next(iter(batches))
        print(
            "ArxivCap-60k batch:",
            "image",
            arxiv_batch["image"].shape,
            "input_ids",
            arxiv_batch["input_ids"].shape,
            "label",
            arxiv_batch["label"].shape,
        )

        # 3. BIOMEDICA-15k generic-loader recipe (64-class multi-label via from_arrow).
        bio_dir = tmp_path / "biomedica"
        bio_shard = _write_synthetic_biomedica(bio_dir)
        bio_source = from_arrow(
            bio_shard,
            dataset_name="biomedica",
            split="train",
            columns={
                "image": "image_path",
                "text": "caption_text",
                "label": "taxonomy_ids",
            },
            metadata_columns=["year", "pmc_id"],
        )
        bio_spec = (
            VisionTextSpec.from_preset("biomedclip_224")
            .with_tokenizer(tok_cfg)
            .replace(labeled=True, label_mode="multi_label", num_classes=64)
        )
        bio_bundle = xylax.load(
            bio_source,
            bio_spec,
            loader_options=LoaderOptions(
                global_batch_size=args.batch_size, mode="eval", num_workers=0
            ),
            topology=TopologySpec(data_shards=1),
        )
        with bio_bundle.iter_ready() as batches:
            bio_batch = next(iter(batches))
        print(
            "BIOMEDICA-15k batch:",
            "image",
            bio_batch["image"].shape,
            "input_ids",
            bio_batch["input_ids"].shape,
            "label",
            bio_batch["label"].shape,
        )


if __name__ == "__main__":
    main()
