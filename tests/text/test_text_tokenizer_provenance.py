"""Tokenizer resolution, provenance, framing probes, cache, and worker isolation tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import xylax
from xylax.core.cache import CachePolicy
from xylax.core.engine import preflight_worker_transforms
from xylax.core.specs import LoaderOptions, TopologySpec
from xylax.sources import from_records
import xylax.text
from xylax.text.host import tokenizer as tok_mod
from xylax.text.host.transforms import TokenizeAndPackTextOp, TokenizeUnwindowedTextOp
from xylax.text.specs import TextSpec, TokenizerConfig

from ._helpers import build_synthetic_tokenizer_file


def _install_fake_hf_hub(monkeypatch: pytest.MonkeyPatch, fake_mod: Any) -> None:
    monkeypatch.setattr(tok_mod, "_import_huggingface_hub", lambda: fake_mod)


def test_local_tokenizer_resolution_provenance_and_config_parsing(
    tmp_path: Path,
) -> None:
    # Sibling tokenizer_config.json loaded only when basename == "tokenizer.json",
    # supporting AddedToken dict for pad_token and stripping baked truncation/padding.
    tok_path = build_synthetic_tokenizer_file(
        tmp_path / "model_a",
        baked_pad_id=None,
        baked_truncation=2,
        tokenizer_config={
            "pad_token": {"__type": "AddedToken", "content": "[PAD]"},
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "add_bos_token": True,
            "add_eos_token": False,
        },
    )
    spec = TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_path), max_length=12, labeled=False
    )
    artifacts = spec.resolve_artifacts()
    prov = artifacts.provenance["tokenizer"]
    assert prov["kind"] == "file"
    assert prov["source"] == "tokenizer.json"
    assert prov["revision"] is None
    assert prov["pad_token_id"] == 0
    assert prov["config_sha256"] is not None
    # Path-free provenance
    assert str(tmp_path) not in json.dumps(dict(prov))

    runtime = artifacts.runtime["tokenizer"]
    # Template had [CLS] (2) ... [SEP] (3); add_bos_token=True prepended <bos> (4)
    assert runtime.prefix_ids == (4, 2)
    assert runtime.prefix_type_ids == (0, 0)
    assert runtime.suffix_ids == (3,)

    # Baked truncation=2 was stripped so a 5-token sentence encodes all 5 tokens
    plan = spec.compile_with_artifacts("eval", artifacts=artifacts)
    op = plan.host.preprocess[1]
    out = op({"text": "tok0 tok1 tok2 tok3 tok4"})
    assert int(out["attention_mask"].sum()) == 8  # <bos>, [CLS], 5 tokens, [SEP]

    # Custom filename (not tokenizer.json) does not load sibling tokenizer_config.json
    custom_path = build_synthetic_tokenizer_file(
        tmp_path / "model_b",
        filename="custom_tok.json",
        baked_pad_id=0,
        tokenizer_config={"add_bos_token": "not-a-bool"},  # would fail if read
    )
    art_custom = TextSpec(
        tokenizer=TokenizerConfig.from_file(custom_path)
    ).resolve_artifacts()
    assert art_custom.provenance["tokenizer"]["config_sha256"] is None
    assert art_custom.provenance["tokenizer"]["source"] == "custom_tok.json"


def test_tokenizer_config_errors_and_bidirectional_bos_eos(tmp_path: Path) -> None:
    # Corrupt JSON
    p_bad_json = build_synthetic_tokenizer_file(tmp_path / "bad_json", baked_pad_id=0)
    (p_bad_json.parent / "tokenizer_config.json").write_text(
        "{not-json", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Corrupt tokenizer_config.json"):
        TextSpec(tokenizer=TokenizerConfig.from_file(p_bad_json)).resolve_artifacts()

    # Non-bool flag
    p_bad_flag = build_synthetic_tokenizer_file(
        tmp_path / "bad_flag",
        baked_pad_id=0,
        tokenizer_config={"add_eos_token": "yes"},
    )
    with pytest.raises(ValueError, match="add_eos_token"):
        TextSpec(tokenizer=TokenizerConfig.from_file(p_bad_flag)).resolve_artifacts()

    # pad_token_id out of vocab bounds
    p_oob = build_synthetic_tokenizer_file(tmp_path / "oob", baked_pad_id=0)
    with pytest.raises(ValueError, match="vocab_size"):
        TextSpec(
            tokenizer=TokenizerConfig.from_file(p_oob, pad_token_id=99999)
        ).resolve_artifacts()

    # Missing pad_token_id fails naming pad_token_id=...
    p_nopad = build_synthetic_tokenizer_file(tmp_path / "nopad", baked_pad_id=None)
    with pytest.raises(ValueError, match="pad_token_id="):
        TextSpec(tokenizer=TokenizerConfig.from_file(p_nopad)).resolve_artifacts()

    # add_bos_token=False strips leading bos_token; add_eos_token=False with absent eos is no-op
    p_strip = build_synthetic_tokenizer_file(
        tmp_path / "strip",
        single_template="<bos> $A <eos>",
        baked_pad_id=0,
        tokenizer_config={
            "bos_token": "<bos>",
            "eos_token": None,
            "add_bos_token": False,
            "add_eos_token": False,
        },
    )
    rt_strip = (
        TextSpec(tokenizer=TokenizerConfig.from_file(p_strip))
        .resolve_artifacts()
        .runtime["tokenizer"]
    )
    assert rt_strip.prefix_ids == ()
    assert rt_strip.suffix_ids == (5,)  # <eos> untouched because eos_token is None

    # add_eos_token=True appends eos_token when absent; fails when eos_token missing/OOV
    p_add_eos = build_synthetic_tokenizer_file(
        tmp_path / "add_eos",
        add_template=False,
        baked_pad_id=0,
        tokenizer_config={"eos_token": "<eos>", "add_eos_token": True},
    )
    rt_eos = (
        TextSpec(tokenizer=TokenizerConfig.from_file(p_add_eos))
        .resolve_artifacts()
        .runtime["tokenizer"]
    )
    assert rt_eos.prefix_ids == ()
    assert rt_eos.suffix_ids == (5,)
    assert rt_eos.suffix_type_ids == (0,)

    p_oov_eos = build_synthetic_tokenizer_file(
        tmp_path / "oov_eos",
        add_template=False,
        baked_pad_id=0,
        tokenizer_config={"eos_token": "<NOT_IN_VOCAB>", "add_eos_token": True},
    )
    with pytest.raises(ValueError, match="vocabulary"):
        TextSpec(tokenizer=TokenizerConfig.from_file(p_oov_eos)).resolve_artifacts()

    # Pair-mode probe rejects add_bos_token=True mismatch
    p_pair_mismatch = build_synthetic_tokenizer_file(
        tmp_path / "pair_mis",
        baked_pad_id=0,
        tokenizer_config={"bos_token": "<bos>", "add_bos_token": True},
    )
    with pytest.raises(ValueError, match="text_pair"):
        TextSpec(
            tokenizer=TokenizerConfig.from_file(p_pair_mismatch),
            text_pair=True,
        ).resolve_artifacts()


def test_hf_resolution_pinned_cache_and_error_translation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_path = build_synthetic_tokenizer_file(
        tmp_path / "hf_files" / "sub",
        baked_pad_id=0,
        tokenizer_config={"pad_token": "[PAD]"},
    )
    cfg_path = tok_path.parent / "tokenizer_config.json"

    class EntryNotFoundError(Exception):
        pass

    class LocalEntryNotFoundError(FileNotFoundError, EntryNotFoundError):
        pass

    class GatedRepoError(Exception):
        pass

    class HfHubHTTPError(Exception):
        def __init__(self, status_code: int) -> None:
            super().__init__(f"HTTP {status_code}")
            self.response = SimpleNamespace(status_code=status_code)

    errors_ns = SimpleNamespace(
        EntryNotFoundError=EntryNotFoundError,
        LocalEntryNotFoundError=LocalEntryNotFoundError,
        GatedRepoError=GatedRepoError,
        HfHubHTTPError=HfHubHTTPError,
    )
    cached_no_exist = object()
    pinned_sha = "a" * 40

    # 1. Pinned 40-hex SHA hits local cache with zero network calls; _CACHED_NO_EXIST -> None
    download_calls: list[dict[str, object]] = []

    def fake_try_cache(**kwargs: object) -> object:
        if kwargs["filename"] == "sub/tokenizer.json":
            return str(tok_path)
        return cached_no_exist

    def fake_download_fail(**kwargs: object) -> str:
        download_calls.append(kwargs)
        raise AssertionError("Should not download when pinned cache hits")

    _install_fake_hf_hub(
        monkeypatch,
        SimpleNamespace(
            errors=errors_ns,
            _CACHED_NO_EXIST=cached_no_exist,
            constants=SimpleNamespace(HF_HUB_OFFLINE=False),
            try_to_load_from_cache=fake_try_cache,
            hf_hub_download=fake_download_fail,
        ),
    )
    art_pinned = TextSpec(
        tokenizer=TokenizerConfig.from_hf(
            "org/repo", revision=pinned_sha, filename="sub/tokenizer.json"
        )
    ).resolve_artifacts(data_dir=tmp_path / "cache_root")
    assert download_calls == []
    assert art_pinned.provenance["tokenizer"]["config_sha256"] is None
    assert art_pinned.provenance["tokenizer"]["source"] == "org/repo"

    # 2. Pinned cache miss on config falls back to local_files_only=True
    local_only_calls: list[dict[str, object]] = []

    def fake_try_cache_none(**kwargs: object) -> object:
        if kwargs["filename"] == "sub/tokenizer.json":
            return str(tok_path)
        return None

    def fake_download_local_only(**kwargs: object) -> str:
        local_only_calls.append(kwargs)
        assert kwargs.get("local_files_only") is True
        assert kwargs["cache_dir"] == str(tmp_path / "cache_root" / "tokenizers")
        raise LocalEntryNotFoundError("not cached")

    _install_fake_hf_hub(
        monkeypatch,
        SimpleNamespace(
            errors=errors_ns,
            _CACHED_NO_EXIST=cached_no_exist,
            constants=SimpleNamespace(HF_HUB_OFFLINE=False),
            try_to_load_from_cache=fake_try_cache_none,
            hf_hub_download=fake_download_local_only,
        ),
    )
    art_local_miss = TextSpec(
        tokenizer=TokenizerConfig.from_hf(
            "org/repo", revision=pinned_sha, filename="sub/tokenizer.json"
        )
    ).resolve_artifacts(data_dir=tmp_path / "cache_root")
    assert len(local_only_calls) == 1
    assert art_local_miss.provenance["tokenizer"]["config_sha256"] is None

    # 3. Online download resolves companion config relative to filename.parent
    def fake_download_both(**kwargs: object) -> str:
        assert kwargs["cache_dir"] == str(tmp_path / "cache_root" / "tokenizers")
        if kwargs["filename"] == "sub/tokenizer.json":
            return str(tok_path)
        if kwargs["filename"] == "sub/tokenizer_config.json":
            return str(cfg_path)
        raise EntryNotFoundError(str(kwargs["filename"]))

    _install_fake_hf_hub(
        monkeypatch,
        SimpleNamespace(
            errors=errors_ns,
            _CACHED_NO_EXIST=cached_no_exist,
            constants=SimpleNamespace(HF_HUB_OFFLINE=False),
            try_to_load_from_cache=lambda **_: None,
            hf_hub_download=fake_download_both,
        ),
    )
    art_both = TextSpec(
        tokenizer=TokenizerConfig.from_hf("org/repo", filename="sub/tokenizer.json")
    ).resolve_artifacts(data_dir=tmp_path / "cache_root")
    assert art_both.provenance["tokenizer"]["config_sha256"] is not None

    # 4. Online 5xx on optional config is NOT swallowed; LocalEntryNotFoundError only swallowed if offline
    def fake_download_cfg_500(**kwargs: object) -> str:
        if kwargs["filename"] == "tokenizer.json":
            return str(tok_path)
        raise HfHubHTTPError(503)

    _install_fake_hf_hub(
        monkeypatch,
        SimpleNamespace(
            errors=errors_ns,
            _CACHED_NO_EXIST=cached_no_exist,
            constants=SimpleNamespace(HF_HUB_OFFLINE=False),
            try_to_load_from_cache=lambda **_: None,
            hf_hub_download=fake_download_cfg_500,
        ),
    )
    with pytest.raises(HfHubHTTPError):
        TextSpec(tokenizer=TokenizerConfig.from_hf("org/repo")).resolve_artifacts()

    def fake_download_cfg_local_err(**kwargs: object) -> str:
        if kwargs["filename"] == "tokenizer.json":
            return str(tok_path)
        raise LocalEntryNotFoundError("offline miss")

    _install_fake_hf_hub(
        monkeypatch,
        SimpleNamespace(
            errors=errors_ns,
            _CACHED_NO_EXIST=cached_no_exist,
            constants=SimpleNamespace(HF_HUB_OFFLINE=False),
            try_to_load_from_cache=lambda **_: None,
            hf_hub_download=fake_download_cfg_local_err,
        ),
    )
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(LocalEntryNotFoundError):
        TextSpec(tokenizer=TokenizerConfig.from_hf("org/repo")).resolve_artifacts()

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    art_offline = TextSpec(
        tokenizer=TokenizerConfig.from_hf("org/repo")
    ).resolve_artifacts()
    assert art_offline.provenance["tokenizer"]["config_sha256"] is None
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    # 5. 401/403 -> PermissionError naming HF_TOKEN; 404 -> FileNotFoundError naming pretokenized
    _install_fake_hf_hub(
        monkeypatch,
        SimpleNamespace(
            errors=errors_ns,
            _CACHED_NO_EXIST=cached_no_exist,
            constants=SimpleNamespace(HF_HUB_OFFLINE=False),
            try_to_load_from_cache=lambda **_: None,
            hf_hub_download=lambda **_: (_ for _ in ()).throw(HfHubHTTPError(401)),
        ),
    )
    with pytest.raises(PermissionError, match="HF_TOKEN"):
        TextSpec(tokenizer=TokenizerConfig.from_hf("org/gated")).resolve_artifacts()

    _install_fake_hf_hub(
        monkeypatch,
        SimpleNamespace(
            errors=errors_ns,
            _CACHED_NO_EXIST=cached_no_exist,
            constants=SimpleNamespace(HF_HUB_OFFLINE=False),
            try_to_load_from_cache=lambda **_: None,
            hf_hub_download=lambda **_: (_ for _ in ()).throw(
                EntryNotFoundError("missing")
            ),
        ),
    )
    with pytest.raises(FileNotFoundError, match="pretokenized"):
        TextSpec(tokenizer=TokenizerConfig.from_hf("org/sp-only")).resolve_artifacts()


def test_tampered_tokenizer_cache_isolation_and_pickling(tmp_path: Path) -> None:
    tok_path = build_synthetic_tokenizer_file(tmp_path)
    spec_a = TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_path), max_length=12, labeled=False
    )
    spec_pair = TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_path),
        max_length=8,
        text_pair=True,
        labeled=False,
    )
    spec_b = TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_path),
        max_length=12,
        train_truncation="random_window",
        labeled=False,
    )

    plan_a = spec_a.compile("eval")
    plan_pair = spec_pair.compile("eval")
    plan_b = spec_b.compile("train")

    op_a = plan_a.host.preprocess[1]
    op_pair = plan_pair.host.preprocess[1]
    op_b = plan_b.host.preprocess[1]
    assert isinstance(op_a, TokenizeAndPackTextOp)
    assert isinstance(op_pair, TokenizeAndPackTextOp)
    assert isinstance(op_b, TokenizeUnwindowedTextOp)

    # Execute fn(0) on both single-text and pair ops sharing same tokenizer file:
    # module-level cache keeps distinct immutable entries and ops stay cleanly picklable!
    out_pair = op_pair({"text": "hello world", "text_pair": "cat dog"})
    out_single = op_a({"text": "tok0 tok1 tok2 tok3 tok4 tok5 tok6 tok7 tok8 tok9"})
    assert out_pair["input_ids"].shape == (8,)
    assert (
        int(out_single["attention_mask"].sum()) == 12
    )  # not truncated to 8 by pair op

    # Ops remain picklable and pass preflight_worker_transforms AFTER execution
    for op in (op_a, op_b):
        reloaded = pickle.loads(pickle.dumps(op))
        assert reloaded == op
        assert preflight_worker_transforms((op,), num_workers=2) > 0
        assert str(tmp_path) not in json.dumps(op.to_dict())

    # Tampered buffer fails closed with checksum mismatch on cache miss
    tampered_path = build_synthetic_tokenizer_file(
        tmp_path / "tamper",
        vocab={
            "[PAD]": 0,
            "[UNK]": 1,
            "[CLS]": 2,
            "[SEP]": 3,
            "a": 4,
            "hello": 5,
            "world": 6,
            "xylax": 7,
            "probe": 8,
            "123": 9,
            "unique_tamper_token": 10,
        },
    )
    tampered_spec = TextSpec(
        tokenizer=TokenizerConfig.from_file(tampered_path), labeled=False
    )
    tampered_plan = tampered_spec.compile("eval")
    tampered_path.write_bytes(tampered_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        tampered_plan.host.preprocess[1]({"text": "hello"})


def test_loader_single_resolve_describe_artifacts_caching_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_v1 = build_synthetic_tokenizer_file(tmp_path / "tok_v1")
    tok_v2 = build_synthetic_tokenizer_file(
        tmp_path / "tok_v2",
        tokenizer_config={"pad_token": "[PAD]"},
    )
    records = [
        {
            "text": f"tok{i} tok{i + 1} tok{i + 2} tok{i + 3} tok{i + 4} tok{i + 5}",
            "label": i % 3,
        }
        for i in range(6)
    ]
    source = from_records(records, dataset_name="text_demo", split="train")
    spec_v1 = TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_v1),
        max_length=8,
        train_truncation="random_window",
        num_classes=3,
    )

    resolve_calls = 0
    orig_resolve = tok_mod.resolve_tokenizer

    def counted_resolve(*args: object, **kwargs: object):
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(tok_mod, "resolve_tokenizer", counted_resolve)

    cache_policy = CachePolicy(
        path=tmp_path / "cache",
        cutpoint="host_preprocessed",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    bundle_1 = xylax.load(
        source,
        spec_v1,
        loader_options=LoaderOptions(
            global_batch_size=2, mode="train", num_workers=0, seed=7
        ),
        topology=TopologySpec(data_shards=1),
        cache=cache_policy,
    )
    # Single-call artifact resolution across full + cache-hit tail compile
    assert resolve_calls == 1
    desc = bundle_1.describe()
    assert "[Artifacts]" in desc
    assert "tokenizer.sha256" in desc

    # Cache hit on second load still resolves once and produces identical batch stream
    bundle_hit = xylax.load(
        source,
        spec_v1,
        loader_options=LoaderOptions(
            global_batch_size=2, mode="train", num_workers=0, seed=7
        ),
        topology=TopologySpec(data_shards=1),
        cache=cache_policy,
    )
    assert resolve_calls == 2
    with bundle_1.iter_host() as it1:
        b1 = next(iter(it1))
    with bundle_hit.iter_host() as it2:
        b2 = next(iter(it2))
    np.testing.assert_array_equal(b1["input_ids"], b2["input_ids"])

    # Changing tokenizer config invalidates ExecutedConfig SHA-256
    spec_v2 = spec_v1.replace(tokenizer=TokenizerConfig.from_file(tok_v2))
    bundle_v2 = xylax.load(
        source,
        spec_v2,
        loader_options=LoaderOptions(
            global_batch_size=2, mode="train", num_workers=0, seed=7
        ),
        topology=TopologySpec(data_shards=1),
    )
    assert bundle_v2.config.sha256() != bundle_1.config.sha256()


def test_worker_subprocess_clamps_rayon_and_tokenizers_parallelism(
    tmp_path: Path,
) -> None:
    tok_path = build_synthetic_tokenizer_file(tmp_path)
    script = tmp_path / "check_worker_env.py"
    script.write_text(
        f"""
from dataclasses import replace
import os

class RecordWorkerEnvOp:
    is_stochastic = False
    def to_dict(self):
        return {{}}
    def __call__(self, sample, rng=None):
        assert os.environ.get("TOKENIZERS_PARALLELISM") == "false", os.environ.get("TOKENIZERS_PARALLELISM")
        assert os.environ.get("RAYON_NUM_THREADS") == "1", os.environ.get("RAYON_NUM_THREADS")
        return sample

if __name__ == "__main__":
    import xylax.text
    from xylax.core.specs import HostStage, LoaderOptions, TopologySpec
    from xylax.jax.loader import _load_bundles_for_specs
    from xylax.sources import from_records
    from xylax.text.specs import TextSpec, TokenizerConfig

    assert os.environ.get("TOKENIZERS_PARALLELISM") == "true"
    src = from_records(
        [{{"text": "hello world", "label": 0}}, {{"text": "cat dog", "label": 1}}],
        dataset_name="env_probe",
        split="train",
    )
    spec = TextSpec(tokenizer=TokenizerConfig.from_file({str(tok_path)!r}), max_length=8)
    plan = spec.compile("eval")
    plan_with_probe = replace(
        plan,
        host=HostStage(
            preprocess=(RecordWorkerEnvOp(), *plan.host.preprocess),
            augment=plan.host.augment,
            op_index_offset=plan.host.op_index_offset,
            required_input_keys=plan.host.required_input_keys,
        ),
    )
    bundle = _load_bundles_for_specs(
        src,
        [spec],
        plans=[plan_with_probe],
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=1),
        topology=TopologySpec(data_shards=1),
    )[0]
    with bundle.iter_host() as it:
        batch = next(iter(it))
    assert batch["input_ids"].shape == (2, 8)
    print("OK")
""",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["TOKENIZERS_PARALLELISM"] = "true"
    env["RAYON_NUM_THREADS"] = "8"
    proc = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_file_tokenizer_symlink_preserves_sibling_config_and_source_name(
    tmp_path: Path,
) -> None:
    # HF snapshot caches store snapshots/<sha>/tokenizer.json -> ../../blobs/<hash>;
    # resolving symlinks prematurely would lose sibling tokenizer_config.json and
    # record the raw blob hash as provenance["source"].
    blob_dir = tmp_path / "blobs"
    snap_dir = tmp_path / "snapshots" / "abc123"
    blob_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    raw_tok = build_synthetic_tokenizer_file(
        tmp_path / "src_tok",
        add_template=False,
        baked_pad_id=None,
    )
    blob_tok = blob_dir / "deadbeef0123456789"
    blob_tok.write_bytes(raw_tok.read_bytes())
    blob_cfg = blob_dir / "cafebabe9876543210"
    blob_cfg.write_text(
        json.dumps(
            {
                "pad_token": "[PAD]",
                "eos_token": "<eos>",
                "add_eos_token": True,
            }
        ),
        encoding="utf-8",
    )
    os.symlink(blob_tok, snap_dir / "tokenizer.json")
    os.symlink(blob_cfg, snap_dir / "tokenizer_config.json")

    spec = TextSpec(
        tokenizer=TokenizerConfig.from_file(snap_dir / "tokenizer.json"),
        max_length=12,
        labeled=False,
    )
    artifacts = spec.resolve_artifacts()
    prov = artifacts.provenance["tokenizer"]
    assert prov["source"] == "tokenizer.json"
    assert prov["pad_token_id"] == 0
    assert prov["config_sha256"] is not None
    assert artifacts.runtime["tokenizer"].suffix_ids == (5,)

    # Broken sibling tokenizer_config.json symlink fails closed instead of silently dropping config.
    broken_dir = tmp_path / "broken_snap"
    broken_dir.mkdir()
    os.symlink(blob_tok, broken_dir / "tokenizer.json")
    os.symlink(blob_dir / "missing_blob", broken_dir / "tokenizer_config.json")
    with pytest.raises(FileNotFoundError, match="tokenizer_config.json"):
        TextSpec(
            tokenizer=TokenizerConfig.from_file(
                broken_dir / "tokenizer.json", pad_token_id=0
            )
        ).resolve_artifacts()


def test_real_huggingface_hub_first_call_error_translation_in_fresh_process(
    tmp_path: Path,
) -> None:
    """First-call HF resolution translates 401/404 and missing optional config without pre-importing errors."""
    tok_path = build_synthetic_tokenizer_file(tmp_path / "tok", baked_pad_id=0)
    script = tmp_path / "check_real_hf_first_call.py"
    script.write_text(
        f"""
from pathlib import Path
from unittest.mock import patch
try:
    import httpx2 as httpx
except ImportError:
    import httpx

import xylax.text
from xylax.text.host.tokenizer import resolve_tokenizer
from xylax.text.specs import TokenizerConfig

def _run_case(mode: str, cache_root: str) -> None:
    if mode == "404_tok":
        req = httpx.Request("HEAD", "https://huggingface.co/org/sp/resolve/main/tokenizer.json")
        resp = httpx.Response(404, request=req, headers={{"x-error-code": "EntryNotFound", "x-request-id": "r1"}})
        with patch.object(httpx.Client, "send", return_value=resp):
            try:
                resolve_tokenizer(TokenizerConfig.from_hf("org/sp", revision="main"), max_length=16, data_dir=cache_root)
            except FileNotFoundError as exc:
                assert "pretokenized" in str(exc), str(exc)
                return
            raise AssertionError("Expected FileNotFoundError on 404")
    if mode == "401_gated":
        req = httpx.Request("HEAD", "https://huggingface.co/org/gated/resolve/main/tokenizer.json")
        resp = httpx.Response(401, request=req, headers={{"x-error-code": "GatedRepo", "x-request-id": "r2"}})
        with patch.object(httpx.Client, "send", return_value=resp):
            try:
                resolve_tokenizer(TokenizerConfig.from_hf("org/gated", revision="main"), max_length=16, data_dir=cache_root)
            except PermissionError as exc:
                assert "HF_TOKEN" in str(exc), str(exc)
                return
            raise AssertionError("Expected PermissionError on 401")
    if mode == "404_opt_cfg":
        req_cfg = httpx.Request("HEAD", "https://huggingface.co/org/nocfg/resolve/main/tokenizer_config.json")
        resp_cfg_404 = httpx.Response(404, request=req_cfg, headers={{"x-error-code": "EntryNotFound", "x-request-id": "r3"}})
        tok_bytes = Path({str(tok_path)!r}).read_bytes()
        req_tok = httpx.Request("GET", "https://huggingface.co/org/nocfg/resolve/main/tokenizer.json")
        def _send(self, request, *args, **kwargs):
            del self, args, kwargs
            if request.url.path.endswith("tokenizer_config.json"):
                return resp_cfg_404
            if request.method == "HEAD":
                return httpx.Response(
                    200,
                    request=request,
                    headers={{
                        "x-repo-commit": "b" * 40,
                        "etag": '"abc123"',
                        "content-length": str(len(tok_bytes)),
                    }},
                )
            return httpx.Response(200, request=req_tok, content=tok_bytes)
        with patch.object(httpx.Client, "send", _send):
            art = resolve_tokenizer(TokenizerConfig.from_hf("org/nocfg", revision="main"), max_length=16, data_dir=cache_root)
            assert art.provenance["tokenizer"]["config_sha256"] is None
            return
    raise ValueError(mode)

if __name__ == "__main__":
    import sys
    _run_case(sys.argv[1], sys.argv[2])
    print("OK")
""",
        encoding="utf-8",
    )
    for case in ("404_tok", "401_gated", "404_opt_cfg"):
        case_cache = tmp_path / f"cache_{case}"
        env = dict(os.environ)
        env.pop("HF_HUB_OFFLINE", None)
        proc = subprocess.run(
            [sys.executable, str(script), case, str(case_cache)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"case={case} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )
        assert "OK" in proc.stdout
