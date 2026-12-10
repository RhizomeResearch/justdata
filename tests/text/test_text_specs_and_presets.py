"""Offline unit tests for ``TokenizerConfig``, ``TextSpec``, text presets, and text host ops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import xylax
from xylax.core.registry import PRESET_REGISTRY
from xylax.core.specs import (
    LoaderOptions,
    ResolvedArtifacts,
    SelectInputKeys,
    TopologySpec,
)
from xylax.sources import from_records
import xylax.text
from xylax.text.host.transforms import (
    MAX_TEXT_BYTES,
    MAX_TEXT_ITEMS,
    PackPretokenizedTextOp,
    SampleWindowAndFrameOp,
    TokenizeAndPackTextOp,
    TokenizeUnwindowedTextOp,
    _slice_frame_and_pad,
)
from xylax.text.specs import TextSpec, TokenizerConfig

from ._helpers import build_synthetic_tokenizer_file

PINNED_TEXT_PRESET_HASHES: dict[str, str] = {
    "text_classification_512": "5994c93759394786b1f01bafa1814be91b630b7428dc2ae4e9665b032701f728",
    "text_multilabel_512": "b7ca389e3a536c9b5cf2c69305d71cb9f18587b57609d1afa14c482c6f84ebfb",
    "text_pair_512": "ef52d92511ce486045e8be0718f513fa66561038d108d3c3079089df200b9e9f",
    "modernbert": "419d4b11c519fa6fc45ae2d4e73d28638bb0f19e0984fb6172f72cbcef09f2eb",
}


def test_text_presets_registered_pinned_hashes_and_json_roundtrip() -> None:
    registered = {
        name: spec
        for name, spec in PRESET_REGISTRY.items()
        if isinstance(spec, TextSpec)
    }
    assert set(registered) == set(PINNED_TEXT_PRESET_HASHES)
    for name, expected_hash in PINNED_TEXT_PRESET_HASHES.items():
        spec = registered[name]
        assert spec.preset_hash() == expected_hash
        roundtripped = TextSpec.from_json(spec.to_json())
        assert roundtripped == spec
        assert roundtripped.preset_hash() == expected_hash


def test_tokenizer_config_constructors_and_validation(tmp_path: Path) -> None:
    path_cfg = TokenizerConfig.from_file(tmp_path / "tokenizer.json", lowercase=True)
    assert path_cfg.kind == "file"
    assert path_cfg.path == str(tmp_path / "tokenizer.json")
    assert TokenizerConfig.from_json(path_cfg.to_json()) == path_cfg

    hf_cfg = TokenizerConfig.from_hf(
        "org/model", revision="abc123", filename="sub/tokenizer.json"
    )
    assert hf_cfg.kind == "hf"
    assert hf_cfg.filename == "sub/tokenizer.json"

    pre_cfg = TokenizerConfig.pretokenized(pad_token_id=7)
    assert pre_cfg.kind == "pretokenized"
    assert pre_cfg.pad_token_id == 7
    assert pre_cfg.filename is None
    assert pre_cfg.lowercase is False
    assert pre_cfg.add_special_tokens is False

    # pad_token_id bounds
    with pytest.raises(ValueError, match="pad_token_id"):
        TokenizerConfig.pretokenized(pad_token_id=-1)
    with pytest.raises(ValueError, match="pad_token_id"):
        TokenizerConfig.pretokenized(pad_token_id=(1 << 31))
    assert (
        TokenizerConfig.pretokenized(pad_token_id=(1 << 31) - 1).pad_token_id
        == (1 << 31) - 1
    )

    # Invalid HF filenames
    for bad_name in (
        "",
        "/abs/tokenizer.json",
        "../tokenizer.json",
        "a/../b",
        "a\\b.json",
        "a\x00b",
    ):
        with pytest.raises(ValueError, match="filename"):
            TokenizerConfig.from_hf("org/model", filename=bad_name)

    # Mixed-mode rejections
    with pytest.raises(ValueError, match="repo_id"):
        TokenizerConfig(kind="file", path="tok.json", repo_id="org/model")
    with pytest.raises(ValueError, match="filename"):
        TokenizerConfig(kind="file", path="tok.json", filename="tokenizer.json")
    with pytest.raises(ValueError, match="path"):
        TokenizerConfig(
            kind="hf", repo_id="org/model", path="tok.json", filename="tokenizer.json"
        )
    with pytest.raises(ValueError, match="lowercase"):
        TokenizerConfig(
            kind="pretokenized",
            pad_token_id=0,
            lowercase=True,
            add_special_tokens=False,
        )
    with pytest.raises(ValueError, match="add_special_tokens"):
        TokenizerConfig(kind="pretokenized", pad_token_id=0, add_special_tokens=True)
    with pytest.raises(ValueError, match="pad_token_id"):
        TokenizerConfig(
            kind="pretokenized", pad_token_id=None, add_special_tokens=False
        )


def test_text_spec_validation_compile_guards_and_backend_versions(
    tmp_path: Path,
) -> None:
    # Template preset with tokenizer=None fails fast naming .replace(tokenizer=...)
    template = PRESET_REGISTRY.get("text_classification_512")
    assert isinstance(template, TextSpec)
    with pytest.raises(ValueError, match=r"replace\(tokenizer="):
        template.resolve_artifacts()
    with pytest.raises(ValueError, match=r"replace\(tokenizer="):
        template.compile("eval")

    # Multi-label requires num_classes at compile time
    ml_template = PRESET_REGISTRY.get("text_multilabel_512")
    assert isinstance(ml_template, TextSpec)
    ml_pre = ml_template.replace(tokenizer=TokenizerConfig.pretokenized())
    with pytest.raises(ValueError, match="num_classes"):
        ml_pre.compile("eval")

    # label_smoothing > 0 forbidden for multi_label, disabled in eval for single_label
    with pytest.raises(ValueError, match="label_smoothing"):
        TextSpec(label_mode="multi_label", num_classes=4, label_smoothing=0.1)

    smooth_spec = TextSpec(
        tokenizer=TokenizerConfig.pretokenized(),
        num_classes=None,
        label_smoothing=0.1,
    )
    eval_plan = smooth_spec.compile("eval")
    assert len(eval_plan.device) == 0  # smoothing disabled in eval
    with pytest.raises(ValueError, match="num_classes"):
        smooth_spec.compile("train")

    # Cross-field restrictions
    with pytest.raises(ValueError, match="text_pair"):
        TextSpec(text_pair=True, train_truncation="head_tail")
    with pytest.raises(ValueError, match="text_pair"):
        TextSpec(text_pair=True, eval_truncation="head_tail")
    with pytest.raises(ValueError, match="text_pair"):
        TextSpec(text_pair=True, multi_text_policy="join")
    with pytest.raises(ValueError, match="pretokenized"):
        TextSpec(text_pair=True, tokenizer=TokenizerConfig.pretokenized())
    with pytest.raises(ValueError, match="pretokenized"):
        TextSpec(
            tokenizer=TokenizerConfig.pretokenized(),
            multi_text_policy="random_train_first_eval",
        )
    with pytest.raises(ValueError, match="head_ratio"):
        TextSpec(head_ratio=0.0)
    with pytest.raises(ValueError, match="head_ratio"):
        TextSpec(head_ratio=1.0)
    with pytest.raises(ValueError, match="max_length"):
        TextSpec(max_length=3)
    with pytest.raises(ValueError, match="event_frames"):
        TextSpec(label_mode="event_frames")

    # backend_versions per mode
    assert TextSpec().backend_versions() == {}
    assert TextSpec(tokenizer=TokenizerConfig.pretokenized()).backend_versions() == {}
    tok_path = build_synthetic_tokenizer_file(tmp_path)
    file_versions = TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_path)
    ).backend_versions()
    assert "tokenizers" in file_versions
    assert "huggingface_hub" not in file_versions
    hf_versions = TextSpec(
        tokenizer=TokenizerConfig.from_hf("org/model")
    ).backend_versions()
    assert "tokenizers" in hf_versions
    assert "huggingface_hub" in hf_versions

    # SelectInputKeys is sorted and always contains metadata
    plan_tok = TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_path), max_length=16
    ).compile("eval")
    sel_tok = plan_tok.host.preprocess[0]
    assert isinstance(sel_tok, SelectInputKeys)
    assert sel_tok.accepted_keys == ("label", "metadata", "text")

    plan_pre = TextSpec(
        tokenizer=TokenizerConfig.pretokenized(), max_length=16, labeled=False
    ).compile("eval")
    sel_pre = plan_pre.host.preprocess[0]
    assert isinstance(sel_pre, SelectInputKeys)
    assert sel_pre.accepted_keys == (
        "attention_mask",
        "input_ids",
        "metadata",
        "token_type_ids",
    )

    # compile_with_artifacts rejects missing tokenizer runtime when tokenized
    with pytest.raises(ValueError, match="resolve_artifacts"):
        TextSpec(tokenizer=TokenizerConfig.from_file(tok_path)).compile_with_artifacts(
            "eval", artifacts=ResolvedArtifacts()
        )


def test_truncation_framing_and_multi_text_contracts(tmp_path: Path) -> None:
    tok_path = build_synthetic_tokenizer_file(tmp_path)
    tok_cfg = TokenizerConfig.from_file(tok_path)

    # 1. head truncation retains trailing [SEP] (id=3)
    spec_head = TextSpec(
        tokenizer=tok_cfg, max_length=6, eval_truncation="head", labeled=False
    )
    plan_head = spec_head.compile("eval")
    op_head = plan_head.host.preprocess[1]
    assert isinstance(op_head, TokenizeAndPackTextOp)
    long_text = " ".join(f"tok{i}" for i in range(10))
    out_head = op_head({"text": long_text})
    assert out_head["input_ids"].dtype == np.int32
    assert out_head["attention_mask"].dtype == np.bool_
    assert out_head["input_ids"].shape == (6,)
    assert int(out_head["input_ids"][0]) == 2  # [CLS]
    assert int(out_head["input_ids"][-1]) == 3  # [SEP] retained!
    assert bool(np.all(out_head["attention_mask"]))

    # Empty string frames to [CLS], [SEP], padded with 0
    out_empty = op_head({"text": ""})
    assert out_empty["input_ids"].tolist() == [2, 3, 0, 0, 0, 0]
    assert out_empty["attention_mask"].tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]

    # 2. head_tail uses floor(budget * head_ratio) and guards tail_len == 0
    # max_length=7 -> budget=5; head_ratio=0.5 -> head_len=2, tail_len=3
    spec_ht = TextSpec(
        tokenizer=tok_cfg,
        max_length=7,
        eval_truncation="head_tail",
        head_ratio=0.5,
        labeled=False,
    )
    op_ht = spec_ht.compile("eval").host.preprocess[1]
    assert isinstance(op_ht, TokenizeAndPackTextOp)
    out_ht = op_ht({"text": "tok0 tok1 tok2 tok3 tok4 tok5 tok6 tok7"})
    # tok0=32 .. tok7=39 -> head [tok0, tok1], tail [tok5, tok6, tok7]
    expected_mid = [32, 33, 37, 38, 39]
    assert out_ht["input_ids"].tolist() == [2, *expected_mid, 3]

    # Boundary head_tail ratios where tail_len == 0 or head_len == 0.
    ids_tail0, _, _ = _slice_frame_and_pad(
        np.arange(10, 20, dtype=np.int32),
        max_length=5,
        truncation="head_tail",
        head_ratio=1.0,
        pad_token_id=0,
    )
    assert ids_tail0.tolist() == [10, 11, 12, 13, 14]
    ids_head0, _, _ = _slice_frame_and_pad(
        np.arange(10, 20, dtype=np.int32),
        max_length=5,
        truncation="head_tail",
        head_ratio=0.01,
        pad_token_id=0,
    )
    assert ids_head0.tolist() == [15, 16, 17, 18, 19]

    # 3. Path B random_window skips RNG when len <= budget, draws when len > budget
    spec_rw = TextSpec(
        tokenizer=tok_cfg, max_length=6, train_truncation="random_window", labeled=False
    )
    plan_rw = spec_rw.compile("train")
    prep_rw = plan_rw.host.preprocess[1]
    aug_rw = plan_rw.host.augment[0]
    assert isinstance(prep_rw, TokenizeUnwindowedTextOp)
    assert isinstance(aug_rw, SampleWindowAndFrameOp)

    short_unwin = prep_rw({"text": "tok0 tok1"})
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    res_short = aug_rw(short_unwin, rng=rng_a)
    assert res_short["input_ids"].tolist() == [2, 32, 33, 3, 0, 0]
    # RNG state untouched because len(2) <= budget(4)
    assert rng_a.bit_generator.state == rng_b.bit_generator.state

    long_unwin = prep_rw({"text": long_text})
    res_long = aug_rw(long_unwin, rng=rng_a)
    assert rng_a.bit_generator.state != rng_b.bit_generator.state
    assert int(res_long["input_ids"][0]) == 2
    assert int(res_long["input_ids"][-1]) == 3

    # 4. Path B multi_text_policy="random_train_first_eval" with scalar str, tuple[str,...],
    #    truncation="head" and truncation="head_tail"
    for trunc in ("head", "head_tail"):
        spec_mc = TextSpec(
            tokenizer=tok_cfg,
            max_length=6,
            train_truncation=trunc,  # type: ignore[arg-type]
            multi_text_policy="random_train_first_eval",
            labeled=False,
        )
        plan_mc = spec_mc.compile("train")
        prep_mc = plan_mc.host.preprocess[1]
        aug_mc = plan_mc.host.augment[0]
        assert isinstance(prep_mc, TokenizeUnwindowedTextOp)
        assert isinstance(aug_mc, SampleWindowAndFrameOp)
        assert aug_mc.multi_candidate is True

        # Scalar str still emits (_flat_token_ids, _token_offsets) with M=1
        packed_scalar = prep_mc({"text": "tok0 tok1"})
        assert "_flat_token_ids" in packed_scalar
        assert packed_scalar["_token_offsets"].tolist() == [0, 2]
        out_scalar = aug_mc(packed_scalar, rng=np.random.default_rng(0))
        assert "_flat_token_ids" not in out_scalar
        assert "_token_offsets" not in out_scalar
        assert out_scalar["input_ids"].tolist() == [2, 32, 33, 3, 0, 0]

        # tuple[str, ...] emits M candidates
        packed_tuple = prep_mc({"text": ("tok0 tok1 tok2 tok3 tok4 tok5", "tok6 tok7")})
        assert packed_tuple["_token_offsets"].tolist() == [0, 6, 8]
        seen = {
            tuple(
                aug_mc(packed_tuple, rng=np.random.default_rng(seed))[
                    "input_ids"
                ].tolist()
            )
            for seed in range(20)
        }
        assert len(seen) == 2

    # Eval mode for random_train_first_eval uses Path A and deterministically selects first candidate
    plan_mc_eval = TextSpec(
        tokenizer=tok_cfg,
        max_length=6,
        multi_text_policy="random_train_first_eval",
        labeled=False,
    ).compile("eval")
    assert len(plan_mc_eval.host.augment) == 0
    out_first = plan_mc_eval.host.preprocess[1]({"text": ["tok0", "tok9"]})
    assert out_first["input_ids"].tolist() == [2, 32, 3, 0, 0, 0]

    # multi_text_policy="join"
    plan_join = TextSpec(
        tokenizer=tok_cfg,
        max_length=8,
        multi_text_policy="join",
        multi_text_separator=" ",
        labeled=False,
    ).compile("eval")
    out_join = plan_join.host.preprocess[1]({"text": ["tok0", "tok1"]})
    assert out_join["input_ids"].tolist() == [2, 32, 33, 3, 0, 0, 0, 0]


def test_text_pair_lowercasing_and_caps(tmp_path: Path) -> None:
    tok_path = build_synthetic_tokenizer_file(tmp_path)
    tok_cfg = TokenizerConfig.from_file(tok_path, lowercase=True)
    spec = TextSpec(
        tokenizer=tok_cfg,
        max_length=10,
        text_pair=True,
        emit_token_type_ids=True,
        labeled=False,
    )
    plan = spec.compile("eval")
    op = plan.host.preprocess[1]
    assert isinstance(op, TokenizeAndPackTextOp)
    out = op({"text": "Hello", "text_pair": "World"})
    # Lowercased: "hello"=8, "world"=9; [CLS]=2, [SEP]=3
    assert out["input_ids"].tolist() == [2, 8, 3, 9, 3, 0, 0, 0, 0, 0]
    assert out["token_type_ids"].tolist() == [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
    assert out["attention_mask"].tolist() == [True] * 5 + [False] * 5

    # Rejects list[str] or None on text_pair
    with pytest.raises(ValueError, match="text must be str"):
        op({"text": ["Hello"], "text_pair": "World"})
    with pytest.raises(ValueError, match="text_pair must be str"):
        op({"text": "Hello", "text_pair": None})

    # Caps: MAX_TEXT_ITEMS, MAX_TEXT_BYTES (single & post-join), empty list, None element
    single_op = (
        TextSpec(
            tokenizer=tok_cfg,
            max_length=8,
            multi_text_policy="join",
            multi_text_separator="x" * (MAX_TEXT_BYTES // 2),
            labeled=False,
        )
        .compile("eval")
        .host.preprocess[1]
    )
    with pytest.raises(ValueError, match="empty"):
        single_op({"text": []})
    with pytest.raises(ValueError, match="MAX_TEXT_ITEMS"):
        single_op({"text": ["a"] * (MAX_TEXT_ITEMS + 1)})
    with pytest.raises(ValueError, match=r"text\[1\]"):
        single_op({"text": ["a", None]})
    with pytest.raises(ValueError, match="MAX_TEXT_BYTES"):
        single_op({"text": "a" * (MAX_TEXT_BYTES + 1)})
    # Post-join exceeds MAX_TEXT_BYTES even though individual strings are tiny,
    # including worst-case MAX_TEXT_ITEMS without allocating a joined string.
    with pytest.raises(ValueError, match="MAX_TEXT_BYTES"):
        single_op({"text": ["a", "b", "c", "d"]})
    with pytest.raises(ValueError, match="MAX_TEXT_BYTES"):
        single_op({"text": ["a"] * MAX_TEXT_ITEMS})

    # Unicode casefolding expansion ('İ' is 2 UTF-8 bytes -> 'i\u0307' is 3 bytes)
    # must still respect MAX_TEXT_BYTES when lowercase=True.
    lower_cfg = TokenizerConfig.from_file(tok_path, lowercase=True)
    lower_single = (
        TextSpec(tokenizer=lower_cfg, max_length=8, labeled=False)
        .compile("eval")
        .host.preprocess[1]
    )
    lower_pair = (
        TextSpec(tokenizer=lower_cfg, max_length=8, text_pair=True, labeled=False)
        .compile("eval")
        .host.preprocess[1]
    )
    expanding = "\u0130" * (MAX_TEXT_BYTES // 2)  # 4 MiB raw -> 6 MiB lowercased
    assert len(expanding.encode("utf-8")) <= MAX_TEXT_BYTES
    assert len(expanding.lower().encode("utf-8")) > MAX_TEXT_BYTES
    with pytest.raises(ValueError, match="MAX_TEXT_BYTES"):
        lower_single({"text": expanding})
    with pytest.raises(ValueError, match="MAX_TEXT_BYTES"):
        lower_single({"text": [expanding]})
    half_expanding = "\u0130" * (MAX_TEXT_BYTES // 4)
    with pytest.raises(ValueError, match="MAX_TEXT_BYTES"):
        lower_pair({"text": half_expanding, "text_pair": half_expanding})


def test_pretokenized_contracts_and_start_cutpoints() -> None:
    # Path A pretokenized
    spec_a = TextSpec(
        tokenizer=TokenizerConfig.pretokenized(pad_token_id=9),
        max_length=6,
        emit_token_type_ids=True,
        labeled=False,
    )
    plan_a = spec_a.compile("eval")
    pack_a = plan_a.host.preprocess[1]
    assert isinstance(pack_a, PackPretokenizedTextOp)

    # Empty input_ids is valid
    out_empty = pack_a({"input_ids": []})
    assert out_empty["input_ids"].tolist() == [9, 9, 9, 9, 9, 9]
    assert out_empty["attention_mask"].tolist() == [False] * 6
    assert out_empty["token_type_ids"].tolist() == [0] * 6

    # Explicit None for optional keys treated as absent
    out_none = pack_a(
        {"input_ids": [1, 2, 3], "attention_mask": None, "token_type_ids": None}
    )
    assert out_none["input_ids"].tolist() == [1, 2, 3, 9, 9, 9]
    assert out_none["attention_mask"].tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert out_none["token_type_ids"].tolist() == [0] * 6

    # Valid unpadded attention_mask + token_type_ids
    out_valid = pack_a(
        {
            "input_ids": [1, 2, 3],
            "attention_mask": [True, True, True],
            "token_type_ids": [0, 1, 1],
        }
    )
    assert out_valid["token_type_ids"].tolist() == [0, 1, 1, 0, 0, 0]

    # Bounds, bool/binary-buffer rejection, and pre-padded attention_mask rejection
    with pytest.raises(TypeError, match="bool"):
        pack_a({"input_ids": [1, True, 3]})
    for bad_buf in (bytearray(b"\x01\x02"), memoryview(b"\x01\x02")):
        with pytest.raises(TypeError):
            pack_a({"input_ids": bad_buf})
        with pytest.raises(TypeError):
            pack_a({"input_ids": [1, 2], "attention_mask": bad_buf})
        with pytest.raises(TypeError):
            pack_a({"input_ids": [1, 2], "token_type_ids": bad_buf})
    with pytest.raises(ValueError, match="lie in"):
        pack_a({"input_ids": [-1, 2]})
    with pytest.raises(ValueError, match="lie in"):
        pack_a({"input_ids": [1 << 31]})
    with pytest.raises(ValueError, match="Pre-padded"):
        pack_a({"input_ids": [1, 2, 3], "attention_mask": [1, 1, 0]})

    # emit_token_type_ids=False ignores token_type_ids even if malformed
    spec_no_tt = spec_a.replace(emit_token_type_ids=False)
    pack_no_tt = spec_no_tt.compile("eval").host.preprocess[1]
    out_no_tt = pack_no_tt({"input_ids": [1, 2], "token_type_ids": "ignored"})
    assert "token_type_ids" not in out_no_tt

    # Path B pretokenized preserves _token_type_ids and rejects pre-padded attention_mask uniformly
    spec_b = TextSpec(
        tokenizer=TokenizerConfig.pretokenized(pad_token_id=9),
        max_length=4,
        train_truncation="random_window",
        emit_token_type_ids=True,
        labeled=False,
    )
    plan_b = spec_b.compile("train")
    pack_b = plan_b.host.preprocess[1]
    aug_b = plan_b.host.augment[0]
    with pytest.raises(ValueError, match="Pre-padded"):
        pack_b({"input_ids": [1, 2, 3], "attention_mask": [True, False, True]})
    unwin = pack_b(
        {"input_ids": [10, 11, 12, 13, 14, 15], "token_type_ids": [0, 0, 1, 1, 2, 2]}
    )
    assert unwin["_token_ids"].tolist() == [10, 11, 12, 13, 14, 15]
    assert unwin["_token_type_ids"].tolist() == [0, 0, 1, 1, 2, 2]
    framed = aug_b(unwin, rng=np.random.default_rng(0))
    assert "_token_ids" not in framed
    assert "_token_type_ids" not in framed
    # Window and type_ids stayed in lockstep
    start_idx = int(framed["input_ids"][0]) - 10
    expected_types = [0, 0, 1, 1, 2, 2][start_idx : start_idx + 4]
    assert framed["token_type_ids"].tolist() == expected_types

    # start_cutpoint required_input_keys checks
    tail_pre_a = spec_a.compile("eval", start_cutpoint="host_preprocessed")
    assert tail_pre_a.host.preprocess == ()
    assert tail_pre_a.host.augment == ()
    assert tail_pre_a.host.required_input_keys == (
        ("input_ids",),
        ("attention_mask",),
        ("token_type_ids",),
    )

    tail_pre_b = spec_b.compile("train", start_cutpoint="host_preprocessed")
    assert tail_pre_b.host.preprocess == ()
    assert len(tail_pre_b.host.augment) == 1
    assert tail_pre_b.host.required_input_keys == (
        ("_token_ids",),
        ("_token_type_ids",),
    )

    tail_ready = spec_b.compile("train", start_cutpoint="host_ready")
    assert tail_ready.host.preprocess == ()
    assert tail_ready.host.augment == ()
    assert tail_ready.host.required_input_keys == ()


def test_text_end_to_end_multi_label_indices_and_multi_hot(tmp_path: Path) -> None:
    tok_path = build_synthetic_tokenizer_file(tmp_path)
    tok_cfg = TokenizerConfig.from_file(tok_path)

    src_indices = from_records(
        [
            {"text": "hello world", "label": [0, 2]},
            {"text": "cat dog", "label": []},
        ],
        dataset_name="synth_idx",
        split="train",
    )
    spec_idx = TextSpec(
        tokenizer=tok_cfg,
        max_length=8,
        label_mode="multi_label",
        multi_label_encoding="indices",
        num_classes=4,
    )
    bundle_idx = xylax.load(
        src_indices,
        spec_idx,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
        topology=TopologySpec(data_shards=1),
    )
    with bundle_idx.iter_host() as it:
        batch_idx = next(iter(it))
    assert batch_idx["label"].dtype == np.float32
    assert batch_idx["label"].tolist() == [[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]

    src_mh = from_records(
        [
            {"text": "hello world", "label": [1, 0, 1, 0]},
            {"text": "cat dog", "label": [0, 1, 0, 0]},
        ],
        dataset_name="synth_mh",
        split="train",
    )
    spec_mh = spec_idx.replace(multi_label_encoding="multi_hot")
    bundle_mh = xylax.load(
        src_mh,
        spec_mh,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
        topology=TopologySpec(data_shards=1),
    )
    with bundle_mh.iter_host() as it:
        batch_mh = next(iter(it))
    assert batch_mh["label"].dtype == np.float32
    assert batch_mh["label"].tolist() == [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
