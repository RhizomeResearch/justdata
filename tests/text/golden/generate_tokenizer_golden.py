# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "transformers==4.57.6",
#   "open-clip-torch==3.2.0",
#   "sentencepiece==0.2.1",
#   "protobuf==6.33.4",
#   "torch==2.10.0",
#   "torchvision==0.25.0",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Generate checked-in tokenizer golden fixtures from pinned external reference oracles.

Run in isolation without mutating ``.devenv`` or ``pyproject.toml``:

    UV_CACHE_DIR=artifact-staging/uv-cache uv run --script \
        tests/text/golden/generate_tokenizer_golden.py
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version as package_version
import json
import math
import os
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError
import open_clip
from transformers import AutoTokenizer, CLIPTokenizerFast

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

_ASCII_TEXT = "The quick brown fox jumps over 13 lazy dogs in 2026."
_UNICODE_TEXT = "Café résumé — naïve façade: «alpha», π ≈ 3.14159; Zürich!"
_MIXED_CASE_TEXT = (
    "ModernBERT, CLIP, SigLIP2 & BiomedCLIP Handle Mixed-Case HTTP/2 URLs."
)
_EMPTY_TEXT = ""
_WHITESPACE_TEXT = "   \t\n  "
_PAIR_A = "A radiographic chest scan shows clear lungs without effusion."
_PAIR_B = "No acute cardiopulmonary abnormality is identified in this view."


def _long_text(num_sentences: int) -> str:
    fragments = [
        f"Clause {i}: statutory regulation section {100 + i} governs public transport, "
        f"healthcare funding, environmental compliance, and municipal taxation in district {i % 19}."
        for i in range(num_sentences)
    ]
    return " ".join(fragments)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch_pinned_tokenizer_hashes(
    repo_id: str, revision: str, *, cache_dir: str | None = None
) -> tuple[str, str | None]:
    tok_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="tokenizer.json",
            revision=revision,
            cache_dir=cache_dir,
        )
    )
    tok_sha = _sha256_file(tok_path)
    cfg_sha: str | None = None
    try:
        cfg_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="tokenizer_config.json",
                revision=revision,
                cache_dir=cache_dir,
            )
        )
        cfg_sha = _sha256_file(cfg_path)
    except EntryNotFoundError:
        cfg_sha = None
    return tok_sha, cfg_sha


def _pad_right(
    ids: list[int], max_length: int, pad_token_id: int
) -> tuple[list[int], list[bool]]:
    used = len(ids)
    assert used <= max_length, (
        f"Sequence length {used} exceeded max_length {max_length}"
    )
    padded = ids + [pad_token_id] * (max_length - used)
    mask = [True] * used + [False] * (max_length - used)
    return padded, mask


def _encode_transformers_single(
    tok: Any,
    text: str,
    *,
    max_length: int,
    pad_token_id: int,
    truncation: str = "head",
    head_ratio: float = 0.5,
) -> dict[str, Any]:
    if truncation == "head_tail":
        content = tok.encode(text, add_special_tokens=False)
        full = tok.encode(text, add_special_tokens=True)
        special_count = int(tok.num_special_tokens_to_add(pair=False))
        assert len(full) == len(content) + special_count
        prefix = [int(tok.cls_token_id)] if tok.cls_token_id is not None else []
        suffix = [int(tok.sep_token_id)] if tok.sep_token_id is not None else []
        assert full == prefix + content + suffix
        budget = max_length - special_count
        if len(content) > budget:
            head_len = int(math.floor(budget * head_ratio))
            tail_len = budget - head_len
            sliced = content[:head_len] + (content[-tail_len:] if tail_len > 0 else [])
        else:
            sliced = content
        framed = prefix + sliced + suffix
        ids, mask = _pad_right([int(x) for x in framed], max_length, pad_token_id)
        return {
            "expected_input_ids": ids,
            "expected_attention_mask": mask,
            "expected_token_type_ids": None,
        }

    encoded = tok(
        text,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_attention_mask=True,
        return_token_type_ids=False,
    )
    ids = [int(x) for x in encoded["input_ids"]]
    mask = [bool(x) for x in encoded["attention_mask"]]
    return {
        "expected_input_ids": ids,
        "expected_attention_mask": mask,
        "expected_token_type_ids": None,
    }


def _generate_modernbert(cache_dir: str | None) -> dict[str, Any]:
    repo_id = "answerdotai/ModernBERT-base"
    revision = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
    max_length = 512
    tok_sha, cfg_sha = _fetch_pinned_tokenizer_hashes(
        repo_id, revision, cache_dir=cache_dir
    )
    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, cache_dir=cache_dir)
    pad_id = int(tok.pad_token_id)

    long_doc = _long_text(60)
    pair_enc = tok(
        _PAIR_A,
        _PAIR_B,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_attention_mask=True,
        return_token_type_ids=True,
    )

    cases: list[dict[str, Any]] = [
        {
            "name": "ascii",
            "text": _ASCII_TEXT,
            "text_pair": None,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok, _ASCII_TEXT, max_length=max_length, pad_token_id=pad_id
            ),
        },
        {
            "name": "unicode_punctuation",
            "text": _UNICODE_TEXT,
            "text_pair": None,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok, _UNICODE_TEXT, max_length=max_length, pad_token_id=pad_id
            ),
        },
        {
            "name": "mixed_case",
            "text": _MIXED_CASE_TEXT,
            "text_pair": None,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok, _MIXED_CASE_TEXT, max_length=max_length, pad_token_id=pad_id
            ),
        },
        {
            "name": "empty",
            "text": _EMPTY_TEXT,
            "text_pair": None,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok, _EMPTY_TEXT, max_length=max_length, pad_token_id=pad_id
            ),
        },
        {
            "name": "whitespace",
            "text": _WHITESPACE_TEXT,
            "text_pair": None,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok, _WHITESPACE_TEXT, max_length=max_length, pad_token_id=pad_id
            ),
        },
        {
            "name": "overlength_head",
            "text": long_doc,
            "text_pair": None,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok,
                long_doc,
                max_length=max_length,
                pad_token_id=pad_id,
                truncation="head",
            ),
        },
        {
            "name": "overlength_head_tail",
            "text": long_doc,
            "text_pair": None,
            "truncation": "head_tail",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok,
                long_doc,
                max_length=max_length,
                pad_token_id=pad_id,
                truncation="head_tail",
                head_ratio=0.5,
            ),
        },
        {
            "name": "text_pair",
            "text": _PAIR_A,
            "text_pair": _PAIR_B,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": True,
            "expected_input_ids": [int(x) for x in pair_enc["input_ids"]],
            "expected_attention_mask": [bool(x) for x in pair_enc["attention_mask"]],
            "expected_token_type_ids": [int(x) for x in pair_enc["token_type_ids"]],
        },
    ]

    return {
        "schema_version": 1,
        "certification": "frontend_golden",
        "preset": "modernbert",
        "source": {
            "repository": repo_id,
            "revision": revision,
            "license": "Apache-2.0",
        },
        "oracle": {
            "package": "transformers",
            "version": package_version("transformers"),
        },
        "tokenizer_sha256": tok_sha,
        "tokenizer_config_sha256": cfg_sha,
        "dependency_versions": {
            "huggingface-hub": package_version("huggingface-hub"),
            "tokenizers": package_version("tokenizers"),
            "transformers": package_version("transformers"),
        },
        "tolerance": {
            "type": "exact_int32",
            "rationale": "Token IDs and boolean attention masks are discrete outputs and must match the reference tokenizer bit-for-bit.",
        },
        "cases": cases,
    }


def _generate_clip_224(cache_dir: str | None) -> dict[str, Any]:
    repo_id = "openai/clip-vit-base-patch32"
    revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    max_length = 77
    tok_sha, cfg_sha = _fetch_pinned_tokenizer_hashes(
        repo_id, revision, cache_dir=cache_dir
    )
    tok = CLIPTokenizerFast.from_pretrained(
        repo_id, revision=revision, cache_dir=cache_dir
    )
    pad_id = int(tok.pad_token_id)
    assert pad_id == 49407

    long_doc = _long_text(12)
    single_cases = [
        ("ascii", _ASCII_TEXT),
        ("unicode_punctuation", _UNICODE_TEXT),
        ("mixed_case", _MIXED_CASE_TEXT),
        ("empty", _EMPTY_TEXT),
        ("whitespace", _WHITESPACE_TEXT),
        ("overlength_head", long_doc),
    ]
    cases = [
        {
            "name": name,
            "text": text,
            "text_pair": None,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok, text, max_length=max_length, pad_token_id=pad_id
            ),
        }
        for name, text in single_cases
    ]
    return {
        "schema_version": 1,
        "certification": "frontend_golden",
        "preset": "clip_224",
        "source": {
            "repository": repo_id,
            "revision": revision,
            "license": "MIT",
        },
        "oracle": {
            "package": "transformers",
            "version": package_version("transformers"),
        },
        "tokenizer_sha256": tok_sha,
        "tokenizer_config_sha256": cfg_sha,
        "dependency_versions": {
            "huggingface-hub": package_version("huggingface-hub"),
            "tokenizers": package_version("tokenizers"),
            "transformers": package_version("transformers"),
        },
        "tolerance": {
            "type": "exact_int32",
            "rationale": "Token IDs and boolean attention masks are discrete outputs and must match transformers.CLIPTokenizerFast bit-for-bit.",
        },
        "cases": cases,
    }


def _generate_siglip2_224(cache_dir: str | None) -> dict[str, Any]:
    repo_id = "google/siglip2-base-patch16-224"
    revision = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
    max_length = 64
    tok_sha, cfg_sha = _fetch_pinned_tokenizer_hashes(
        repo_id, revision, cache_dir=cache_dir
    )
    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, cache_dir=cache_dir)
    pad_id = int(tok.pad_token_id)
    assert pad_id == 0

    long_doc = _long_text(10)
    single_cases = [
        ("ascii", _ASCII_TEXT),
        ("unicode_punctuation", _UNICODE_TEXT),
        ("mixed_case", _MIXED_CASE_TEXT),
        ("empty", _EMPTY_TEXT),
        ("whitespace", _WHITESPACE_TEXT),
        ("overlength_head", long_doc),
    ]
    # SigLIP2 checkpoints expect lowercased text (as done by Siglip2Processor);
    # the xylax siglip2_224 preset sets lowercase=True on TokenizerConfig.
    cases = [
        {
            "name": name,
            "text": text,
            "text_pair": None,
            "truncation": "head",
            "head_ratio": 0.5,
            "emit_token_type_ids": False,
            **_encode_transformers_single(
                tok, text.lower(), max_length=max_length, pad_token_id=pad_id
            ),
        }
        for name, text in single_cases
    ]
    return {
        "schema_version": 1,
        "certification": "frontend_golden",
        "preset": "siglip2_224",
        "source": {
            "repository": repo_id,
            "revision": revision,
            "license": "Apache-2.0",
        },
        "oracle": {
            "package": "transformers",
            "version": package_version("transformers"),
        },
        "tokenizer_sha256": tok_sha,
        "tokenizer_config_sha256": cfg_sha,
        "dependency_versions": {
            "huggingface-hub": package_version("huggingface-hub"),
            "tokenizers": package_version("tokenizers"),
            "transformers": package_version("transformers"),
        },
        "tolerance": {
            "type": "exact_int32",
            "rationale": "Token IDs and boolean attention masks are discrete outputs and must match transformers.AutoTokenizer (with lowercase=True and trailing <eos>) bit-for-bit.",
        },
        "cases": cases,
    }


def _generate_biomedclip_224(cache_dir: str | None) -> dict[str, Any]:
    repo_id = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    revision = "9f341de24bfb00180f1b847274256e9b65a3a32e"
    max_length = 256
    tok_sha, cfg_sha = _fetch_pinned_tokenizer_hashes(
        repo_id, revision, cache_dir=cache_dir
    )
    # Construct open_clip HFTokenizer from a pinned local revision snapshot so
    # oracle resolution cannot drift if the upstream default branch updates.
    snapshot_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=["tokenizer*", "vocab*", "special_tokens_map.json"],
    )
    oc_tok = open_clip.tokenizer.HFTokenizer(
        snapshot_dir,
        context_length=max_length,
    )
    pad_id = int(oc_tok.tokenizer.pad_token_id)

    long_doc = _long_text(30)
    single_cases = [
        ("ascii", _ASCII_TEXT),
        ("unicode_punctuation", _UNICODE_TEXT),
        ("mixed_case", _MIXED_CASE_TEXT),
        ("empty", _EMPTY_TEXT),
        ("whitespace", _WHITESPACE_TEXT),
        ("overlength_head", long_doc),
    ]
    cases = []
    for name, text in single_cases:
        tensor = oc_tok([text], context_length=max_length)
        ids = [int(x) for x in tensor[0].tolist()]
        mask = [token_id != pad_id for token_id in ids]
        cases.append(
            {
                "name": name,
                "text": text,
                "text_pair": None,
                "truncation": "head",
                "head_ratio": 0.5,
                "emit_token_type_ids": False,
                "expected_input_ids": ids,
                "expected_attention_mask": mask,
                "expected_token_type_ids": None,
            }
        )
    return {
        "schema_version": 1,
        "certification": "frontend_golden",
        "preset": "biomedclip_224",
        "source": {
            "repository": repo_id,
            "revision": revision,
            "license": "MIT",
        },
        "oracle": {
            "package": "open_clip",
            "version": package_version("open-clip-torch"),
        },
        "tokenizer_sha256": tok_sha,
        "tokenizer_config_sha256": cfg_sha,
        "dependency_versions": {
            "huggingface-hub": package_version("huggingface-hub"),
            "open-clip-torch": package_version("open-clip-torch"),
            "tokenizers": package_version("tokenizers"),
            "transformers": package_version("transformers"),
        },
        "tolerance": {
            "type": "exact_int32",
            "rationale": "Token IDs and derived boolean attention masks are discrete outputs and must match open_clip HFTokenizer bit-for-bit.",
        },
        "cases": cases,
    }


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = os.environ.get("XYLAX_GOLDEN_TOKENIZER_CACHE")
    generators = (
        ("modernbert", _generate_modernbert),
        ("clip_224", _generate_clip_224),
        ("siglip2_224", _generate_siglip2_224),
        ("biomedclip_224", _generate_biomedclip_224),
    )
    for preset_name, fn in generators:
        payload = fn(cache_dir)
        out_path = FIXTURES_DIR / f"{preset_name}.json"
        out_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            f"Wrote {out_path} ({out_path.stat().st_size} bytes, {len(payload['cases'])} cases)"
        )


if __name__ == "__main__":
    main()
