"""Opt-in ``@pytest.mark.golden`` tokenizer policy and token-ID parity tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

import pytest

from xylax.core.registry import PRESET_REGISTRY
import xylax.multimodal  # noqa: F401
from xylax.multimodal.specs import VisionTextSpec
import xylax.text  # noqa: F401
from xylax.text.specs import TextSpec

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
GOLDEN_TOKENIZER_PRESETS: tuple[str, ...] = (
    "modernbert",
    "clip_224",
    "siglip2_224",
    "biomedclip_224",
)
_MAX_FIXTURE_BYTES = 2 * 1024 * 1024
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _load_fixture(preset: str) -> tuple[Path, dict[str, Any]]:
    path = FIXTURES_DIR / f"{preset}.json"
    assert path.is_file(), f"Missing golden tokenizer fixture: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    return path, data


@pytest.mark.golden
@pytest.mark.parametrize("preset", GOLDEN_TOKENIZER_PRESETS)
def test_tokenizer_golden_fixture_policy(preset: str) -> None:
    path, data = _load_fixture(preset)
    assert path.stat().st_size <= _MAX_FIXTURE_BYTES
    assert data["schema_version"] == 1
    assert data["certification"] == "frontend_golden"
    assert data["preset"] == preset
    assert "timestamp" not in data
    assert "generated_at" not in data

    source = data["source"]
    assert isinstance(source["repository"], str) and source["repository"]
    assert _HEX40_RE.match(source["revision"]), (
        f"Invalid 40-hex revision: {source['revision']!r}"
    )
    assert isinstance(source["license"], str) and source["license"]

    oracle = data["oracle"]
    assert isinstance(oracle["package"], str) and oracle["package"]
    assert isinstance(oracle["version"], str) and oracle["version"]
    assert data["tolerance"]["type"] == "exact_int32"
    assert (
        isinstance(data["tolerance"]["rationale"], str)
        and data["tolerance"]["rationale"]
    )
    assert isinstance(data["cases"], list) and len(data["cases"]) >= 6


@pytest.mark.golden
@pytest.mark.parametrize("preset", GOLDEN_TOKENIZER_PRESETS)
def test_tokenizer_golden_parity(preset: str) -> None:
    _, data = _load_fixture(preset)
    raw_spec = PRESET_REGISTRY.get(preset)
    text_spec = raw_spec.text if isinstance(raw_spec, VisionTextSpec) else raw_spec
    assert isinstance(text_spec, TextSpec)
    assert text_spec.tokenizer is not None
    assert text_spec.tokenizer.repo_id == data["source"]["repository"]
    assert text_spec.tokenizer.revision == data["source"]["revision"]

    cache_root = os.environ.get("XYLAX_GOLDEN_TOKENIZER_CACHE")
    base_artifacts = text_spec.resolve_artifacts(data_dir=cache_root)
    prov = base_artifacts.provenance["tokenizer"]
    assert prov["sha256"] == data["tokenizer_sha256"]
    assert prov["config_sha256"] == data["tokenizer_config_sha256"]

    for case in data["cases"]:
        is_pair = case["text_pair"] is not None
        case_spec = text_spec.replace(
            eval_truncation=case["truncation"],
            train_truncation=case["truncation"],
            head_ratio=case["head_ratio"],
            text_pair=is_pair,
            emit_token_type_ids=case["emit_token_type_ids"],
            multi_text_policy="first",
            labeled=False,
        )
        artifacts = (
            case_spec.resolve_artifacts(data_dir=cache_root)
            if is_pair
            else base_artifacts
        )
        plan = case_spec.compile_with_artifacts("eval", artifacts=artifacts)
        tok_op = plan.host.preprocess[1]
        sample: dict[str, Any] = {"text": case["text"]}
        if is_pair:
            sample["text_pair"] = case["text_pair"]
        out = tok_op(sample)

        assert out["input_ids"].tolist() == case["expected_input_ids"], (
            f"{preset}/{case['name']}: input_ids mismatch"
        )
        assert out["attention_mask"].tolist() == case["expected_attention_mask"], (
            f"{preset}/{case['name']}: attention_mask mismatch"
        )
        if case["expected_token_type_ids"] is None:
            assert "token_type_ids" not in out
        else:
            assert out["token_type_ids"].tolist() == case["expected_token_type_ids"], (
                f"{preset}/{case['name']}: token_type_ids mismatch"
            )
