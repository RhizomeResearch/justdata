"""Standalone text pipelines: UK-LEX multi-label, cross-encoder pairs, and pretokenized loading.

Runs offline on synthetic fixtures by default (creating a small local ``tokenizer.json``
and a UK-LEX-layout JSONL release in a temporary directory). Pass ``--root`` pointing to
an extracted Zenodo 6355465 UK-LEX release and ``--hf-tokenizer`` (for example
``answerdotai/ModernBERT-base``) to run against real data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

import xylax
from xylax.core import LoaderOptions, TopologySpec
from xylax.sources import from_records
import xylax.text
from xylax.text import TextSpec, TokenizerConfig, from_uk_lex
from xylax.text.host.sources.uk_lex import UK_LEX_69_LABELS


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
        "statute",
        "education",
        "transport",
        "healthcare",
        "act",
        "section",
        "public",
        "order",
        "environment",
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


def _write_synthetic_uk_lex(root: Path) -> None:
    rows = [
        {
            "id": f"ukpga/{1995 + i}/{i + 1}",
            "year": str(1995 + i),
            "labels": [UK_LEX_69_LABELS[i % 69], UK_LEX_69_LABELS[(i + 7) % 69]],
            "title": f"statute education act {i}",
            "body": "public transport healthcare section environment order",
            "data_type": "train" if i < 6 else "val",
        }
        for i in range(8)
    ]
    out_dir = root / "uklex_v2.0"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "uk-lex69.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", type=Path, default=None, help="Extracted UK-LEX root dir"
    )
    parser.add_argument(
        "--hf-tokenizer",
        type=str,
        default=None,
        help="Optional HF repo ID (e.g. answerdotai/ModernBERT-base)",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        uk_root = args.root
        if uk_root is None:
            uk_root = tmp_path / "uklex"
            _write_synthetic_uk_lex(uk_root)

        if args.hf_tokenizer is not None:
            tok_cfg = TokenizerConfig.from_hf(args.hf_tokenizer)
        else:
            tok_cfg = TokenizerConfig.from_file(_write_demo_tokenizer(tmp_path / "tok"))

        # 1. UK-LEX 69-class multi-label classification with temporal year filter.
        uk_source = from_uk_lex(
            uk_root,
            split="train",
            subset="uk_lex69",
            years=None if args.root is not None else [1995, 1996, 1997, 1998],
        )
        uk_spec = TextSpec.from_preset("modernbert").replace(
            tokenizer=tok_cfg,
            max_length=32,
            label_mode="multi_label",
            num_classes=len(UK_LEX_69_LABELS),
        )
        uk_bundle = xylax.load(
            uk_source,
            uk_spec,
            loader_options=LoaderOptions(
                global_batch_size=args.batch_size, mode="eval", num_workers=0
            ),
            topology=TopologySpec(data_shards=1),
        )
        print(uk_bundle.describe())
        with uk_bundle.iter_ready() as batches:
            batch = next(iter(batches))
        print(
            "UK-LEX batch:",
            "input_ids",
            batch["input_ids"].shape,
            "attention_mask",
            batch["attention_mask"].shape,
            "label",
            batch["label"].shape,
        )

        # 2. Cross-encoder pair classification (text_pair_512 with token_type_ids).
        pair_source = from_records(
            [
                {
                    "sentence1": "statute education act",
                    "sentence2": "public order section",
                    "label": 1,
                },
                {
                    "sentence1": "public transport healthcare",
                    "sentence2": "environment order",
                    "label": 0,
                },
                {
                    "sentence1": "hello world xylax",
                    "sentence2": "probe statute 123",
                    "label": 1,
                },
                {
                    "sentence1": "healthcare section act",
                    "sentence2": "education transport",
                    "label": 0,
                },
            ],
            columns={"text": "sentence1", "text_pair": "sentence2"},
            dataset_name="text_pair_demo",
            split="eval",
        )
        pair_spec = TextSpec.from_preset("text_pair_512").replace(
            tokenizer=tok_cfg,
            max_length=32,
            num_classes=2,
        )
        pair_bundle = xylax.load(
            pair_source,
            pair_spec,
            loader_options=LoaderOptions(
                global_batch_size=args.batch_size, mode="eval", num_workers=0
            ),
            topology=TopologySpec(data_shards=1),
        )
        with pair_bundle.iter_ready() as batches:
            pair_batch = next(iter(batches))
        print(
            "Text-pair batch:",
            "input_ids",
            pair_batch["input_ids"].shape,
            "token_type_ids",
            pair_batch["token_type_ids"].shape,
            "label",
            pair_batch["label"].shape,
        )

        # 3. Zero-dependency pretokenized text pipeline (works without tokenizers installed).
        pre_source = from_records(
            [
                {"input_ids": [2, 10, 11, 12, 3], "label": 0},
                {"input_ids": [2, 14, 15, 3], "label": 1},
                {"input_ids": [2, 8, 9, 13, 3], "label": 0},
                {"input_ids": [2, 16, 17, 18, 3], "label": 1},
            ],
            dataset_name="pretokenized_demo",
            split="eval",
        )
        pre_spec = TextSpec.from_preset("text_classification_512").replace(
            tokenizer=TokenizerConfig.pretokenized(pad_token_id=0),
            max_length=16,
            num_classes=2,
            one_hot_labels=True,
        )
        pre_bundle = xylax.load(
            pre_source,
            pre_spec,
            loader_options=LoaderOptions(
                global_batch_size=args.batch_size, mode="eval", num_workers=0
            ),
            topology=TopologySpec(data_shards=1),
        )
        with pre_bundle.iter_ready() as batches:
            pre_batch = next(iter(batches))
        print(
            "Pretokenized batch:",
            "input_ids",
            pre_batch["input_ids"].shape,
            "label",
            pre_batch["label"].shape,
        )


if __name__ == "__main__":
    main()
