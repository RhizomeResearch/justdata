"""Offline synthetic ``tokenizers.Tokenizer`` helpers for text and multimodal tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_synthetic_tokenizer_file(
    dest_dir: Path,
    *,
    filename: str = "tokenizer.json",
    vocab: dict[str, int] | None = None,
    add_template: bool = True,
    single_template: str = "[CLS] $A [SEP]",
    pair_template: str = "[CLS] $A [SEP] $B:1 [SEP]:1",
    baked_pad_id: int | None = 0,
    baked_truncation: int | None = None,
    tokenizer_config: dict[str, Any] | None = None,
) -> Path:
    """Create a deterministic offline WordLevel tokenizer.json (+ optional config)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    dest_dir.mkdir(parents=True, exist_ok=True)
    if vocab is None:
        base_tokens = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "<bos>",
            "<eos>",
            "a",
            "b",
            "hello",
            "world",
            "xylax",
            "probe",
            "123",
            "Hello",
            "World",
            "cat",
            "dog",
            "statute",
            "uk",
            "lex",
            "movie",
            "plot",
            "alpha",
            "beta",
            "gamma",
            "delta",
            "epsilon",
            "zeta",
            "eta",
            "theta",
            "iota",
            "kappa",
        ] + [f"tok{i}" for i in range(64)]
        vocab = {tok: idx for idx, tok in enumerate(base_tokens)}

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    if add_template:
        specials = [
            (name, vocab[name])
            for name in ("[CLS]", "[SEP]", "<bos>", "<eos>")
            if name in vocab
        ]
        tok.post_processor = TemplateProcessing(
            single=single_template,
            pair=pair_template,
            special_tokens=specials,
        )
    if baked_pad_id is not None:
        pad_tok = next(
            (k for k, v in vocab.items() if v == baked_pad_id),
            "[PAD]",
        )
        tok.enable_padding(pad_id=baked_pad_id, pad_token=pad_tok)
    if baked_truncation is not None:
        tok.enable_truncation(max_length=baked_truncation)

    tok_path = dest_dir / filename
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))

    if tokenizer_config is not None:
        cfg_path = tok_path.parent / "tokenizer_config.json"
        cfg_path.write_text(json.dumps(tokenizer_config), encoding="utf-8")

    return tok_path
