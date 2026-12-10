"""JAX-free CPU host text tokenization, pretokenized packing, and window framing ops."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any, get_args

import numpy as np

from xylax.core.labels import _unpack_1d_sequence
from xylax.text.host.tokenizer import _ResolvedTokenizerRuntime, load_cached_tokenizer
from xylax.text.schema import ATTENTION_MASK, INPUT_IDS, TEXT, TEXT_PAIR, TOKEN_TYPE_IDS
from xylax.text.specs import (
    _FLAT_TOKEN_IDS,
    _TOKEN_IDS,
    _TOKEN_OFFSETS,
    _TOKEN_TYPE_IDS,
    MultiTextPolicy,
    TextEvalTruncationMode,
    TextTruncationMode,
)

MAX_TEXT_BYTES = 4 * 1024 * 1024
MAX_TEXT_ITEMS = 64

_MAX_INT32 = (1 << 31) - 1

_VALID_TRUNCATIONS: frozenset[str] = frozenset(get_args(TextTruncationMode))
_VALID_EVAL_TRUNCATIONS: frozenset[str] = frozenset(get_args(TextEvalTruncationMode))
_VALID_MULTI_TEXT_POLICIES: frozenset[str] = frozenset(get_args(MultiTextPolicy))


def _check_utf8_budget(byte_count: int, *, context: str) -> None:
    if byte_count > MAX_TEXT_BYTES:
        raise ValueError(
            f"{context} UTF-8 size ({byte_count} bytes) exceeds MAX_TEXT_BYTES "
            f"({MAX_TEXT_BYTES} bytes)."
        )


def _accumulate_utf8_budget(text: str, *, prior_bytes: int = 0, context: str) -> int:
    """Validate ``text`` against ``MAX_TEXT_BYTES`` without encoding oversize strings."""
    if len(text) > MAX_TEXT_BYTES - prior_bytes:
        raise ValueError(
            f"{context} UTF-8 size (at least {prior_bytes + len(text)} bytes) exceeds "
            f"MAX_TEXT_BYTES ({MAX_TEXT_BYTES} bytes)."
        )
    total_bytes = prior_bytes + len(text.encode("utf-8"))
    _check_utf8_budget(total_bytes, context=context)
    return total_bytes


def _extract_and_validate_strings(
    sample: Mapping[str, Any],
    *,
    text_pair: bool,
    multi_text_policy: MultiTextPolicy,
    multi_text_separator: str,
    lowercase: bool,
    keep_all_candidates: bool = False,
) -> tuple[str, str] | list[str] | str:
    """Validate text payload(s), apply caps and lowercasing, never logging raw prose."""
    if TEXT not in sample:
        raise KeyError(
            f"Sample is missing required key {TEXT!r}; map your text column via "
            "columns={'text': ...}."
        )
    raw_text = sample[TEXT]
    if text_pair:
        if TEXT_PAIR not in sample:
            raise KeyError(
                f"Sample is missing required key {TEXT_PAIR!r} for text_pair=True."
            )
        raw_pair = sample[TEXT_PAIR]
        if not isinstance(raw_text, str):
            raise ValueError(
                f"text must be str when text_pair=True; got {type(raw_text).__name__}."
            )
        if not isinstance(raw_pair, str):
            raise ValueError(
                f"text_pair must be str when text_pair=True; got {type(raw_pair).__name__}."
            )
        raw_bytes = _accumulate_utf8_budget(raw_text, context="text + text_pair")
        _accumulate_utf8_budget(
            raw_pair, prior_bytes=raw_bytes, context="text + text_pair"
        )
        if lowercase:
            low_text = raw_text.lower()
            low_pair = raw_pair.lower()
            low_bytes = _accumulate_utf8_budget(low_text, context="text + text_pair")
            _accumulate_utf8_budget(
                low_pair, prior_bytes=low_bytes, context="text + text_pair"
            )
            return low_text, low_pair
        return raw_text, raw_pair

    if isinstance(raw_text, str):
        _accumulate_utf8_budget(raw_text, context="text")
        if lowercase:
            text_val = raw_text.lower()
            _accumulate_utf8_budget(text_val, context="text")
        else:
            text_val = raw_text
        return [text_val] if keep_all_candidates else text_val

    if isinstance(raw_text, (list, tuple)):
        if len(raw_text) == 0:
            raise ValueError("text sequence must not be empty.")
        if len(raw_text) > MAX_TEXT_ITEMS:
            raise ValueError(
                f"text sequence has {len(raw_text)} items, exceeding MAX_TEXT_ITEMS "
                f"({MAX_TEXT_ITEMS})."
            )
        raw_total_bytes = 0
        post_total_bytes = 0
        items: list[str] = []
        for idx, item in enumerate(raw_text):
            if not isinstance(item, str):
                raise ValueError(f"text[{idx}] must be str; got {type(item).__name__}.")
            raw_total_bytes = _accumulate_utf8_budget(
                item, prior_bytes=raw_total_bytes, context="text sequence"
            )
            if lowercase:
                item = item.lower()
                post_total_bytes = _accumulate_utf8_budget(
                    item, prior_bytes=post_total_bytes, context="text sequence"
                )
            else:
                post_total_bytes = raw_total_bytes
            items.append(item)

        if keep_all_candidates:
            return items
        if multi_text_policy == "join":
            num_seps = len(items) - 1
            if num_seps > 0:
                if (
                    len(multi_text_separator) * num_seps
                    > MAX_TEXT_BYTES - post_total_bytes
                ):
                    raise ValueError(
                        f"joined text UTF-8 size (at least "
                        f"{post_total_bytes + len(multi_text_separator) * num_seps} bytes) "
                        f"exceeds MAX_TEXT_BYTES ({MAX_TEXT_BYTES} bytes)."
                    )
                sep_bytes = len(multi_text_separator.encode("utf-8"))
                _check_utf8_budget(
                    post_total_bytes + sep_bytes * num_seps,
                    context="joined text",
                )
            return multi_text_separator.join(items)
        # Both "first" and eval-side "random_train_first_eval" select the first candidate.
        return items[0]

    raise ValueError(
        f"text must be str or non-empty sequence of str; got {type(raw_text).__name__}."
    )


def _slice_frame_and_pad(
    content_ids: np.ndarray,
    *,
    max_length: int,
    truncation: TextTruncationMode,
    head_ratio: float,
    pad_token_id: int,
    prefix_ids: tuple[int, ...] = (),
    suffix_ids: tuple[int, ...] = (),
    prefix_type_ids: tuple[int, ...] = (),
    suffix_type_ids: tuple[int, ...] = (),
    emit_token_type_ids: bool = False,
    content_type_ids: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Slice content tokens per ``truncation``, frame with special tokens, and right-pad."""
    n_pre = len(prefix_ids)
    n_suf = len(suffix_ids)
    budget = max_length - n_pre - n_suf
    if budget < 1:
        raise ValueError(
            f"max_length ({max_length}) leaves no content budget after "
            f"{n_pre} prefix and {n_suf} suffix tokens."
        )

    n = int(content_ids.shape[0])
    if n <= budget:
        window = content_ids
        window_types = content_type_ids
    elif truncation == "head":
        window = content_ids[:budget]
        window_types = None if content_type_ids is None else content_type_ids[:budget]
    elif truncation == "head_tail":
        head_len = int(math.floor(budget * head_ratio))
        tail_len = budget - head_len
        if tail_len == 0:
            window = content_ids[:head_len]
            window_types = (
                None if content_type_ids is None else content_type_ids[:head_len]
            )
        elif head_len == 0:
            window = content_ids[-tail_len:]
            window_types = (
                None if content_type_ids is None else content_type_ids[-tail_len:]
            )
        else:
            window = np.concatenate((content_ids[:head_len], content_ids[-tail_len:]))
            window_types = (
                None
                if content_type_ids is None
                else np.concatenate(
                    (content_type_ids[:head_len], content_type_ids[-tail_len:])
                )
            )
    elif truncation == "random_window":
        if rng is None:
            raise ValueError("random_window truncation requires a host RNG.")
        start = int(rng.integers(0, n - budget + 1))
        window = content_ids[start : start + budget]
        window_types = (
            None
            if content_type_ids is None
            else content_type_ids[start : start + budget]
        )
    else:
        raise ValueError(f"Unsupported truncation mode: {truncation!r}.")

    w_len = int(window.shape[0])
    used_len = n_pre + w_len + n_suf

    out_ids = np.empty(max_length, dtype=np.int32)
    if n_pre:
        out_ids[:n_pre] = prefix_ids
    if w_len:
        out_ids[n_pre : n_pre + w_len] = window
    if n_suf:
        out_ids[n_pre + w_len : used_len] = suffix_ids
    if used_len < max_length:
        out_ids[used_len:] = pad_token_id

    mask = np.zeros(max_length, dtype=np.bool_)
    if used_len:
        mask[:used_len] = True

    out_types: np.ndarray | None = None
    if emit_token_type_ids:
        out_types = np.zeros(max_length, dtype=np.int32)
        if n_pre:
            out_types[:n_pre] = prefix_type_ids
        if w_len and window_types is not None:
            out_types[n_pre : n_pre + w_len] = window_types
        if n_suf:
            out_types[n_pre + w_len : used_len] = suffix_type_ids

    return out_ids, mask, out_types


def _validate_int32_1d(raw: Any, *, name: str) -> np.ndarray:
    arr, items = _unpack_1d_sequence(
        raw, name=name, expected_desc="a 1-D sequence or array of integers"
    )
    if arr is not None:
        if arr.dtype == np.bool_:
            raise TypeError(f"{name} must contain integers, not bool.")
        if not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"{name} must have integer dtype; got {arr.dtype}.")
        if arr.size == 0:
            return np.empty(0, dtype=np.int32)
        min_val = int(arr.min())
        max_val = int(arr.max())
        if min_val < 0 or max_val > _MAX_INT32:
            raise ValueError(
                f"{name} values [{min_val}, {max_val}] must lie in [0, {_MAX_INT32}]."
            )
        return arr.astype(np.int32, copy=False)

    assert items is not None
    if len(items) == 0:
        return np.empty(0, dtype=np.int32)
    checked: list[int] = []
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError(f"{name} elements must be integers, not bool.")
        if not isinstance(item, (int, np.integer)):
            raise TypeError(
                f"{name} elements must be integers; got {type(item).__name__}."
            )
        ival = int(item)
        if ival < 0 or ival > _MAX_INT32:
            raise ValueError(f"{name} element {ival} must lie in [0, {_MAX_INT32}].")
        checked.append(ival)
    return np.asarray(checked, dtype=np.int32)


def _validate_unpadded_attention_mask(raw: Any, *, expected_len: int) -> None:
    arr, items = _unpack_1d_sequence(
        raw,
        name="attention_mask",
        expected_desc="a 1-D bool or 0/1 integer sequence",
        expected_len=expected_len,
        length_mismatch_msg=(
            "attention_mask length ({actual}) must match input_ids length ({expected})."
        ),
    )
    if arr is not None:
        if arr.dtype == np.bool_:
            if not bool(np.all(arr)):
                raise ValueError(
                    "Pre-padded attention_mask with False/0 entries is not supported; "
                    "pass unpadded input_ids."
                )
            return
        if np.issubdtype(arr.dtype, np.integer):
            if not bool(np.all((arr == 0) | (arr == 1))):
                raise ValueError("Integer attention_mask values must be 0 or 1.")
            if not bool(np.all(arr == 1)):
                raise ValueError(
                    "Pre-padded attention_mask with False/0 entries is not supported; "
                    "pass unpadded input_ids."
                )
            return
        raise TypeError(
            f"attention_mask must have bool or integer dtype; got {arr.dtype}."
        )

    assert items is not None
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            if not bool(item):
                raise ValueError(
                    "Pre-padded attention_mask with False/0 entries is not supported; "
                    "pass unpadded input_ids."
                )
        elif isinstance(item, (int, np.integer)):
            ival = int(item)
            if ival not in (0, 1):
                raise ValueError(
                    f"Integer attention_mask values must be 0 or 1; got {ival}."
                )
            if ival == 0:
                raise ValueError(
                    "Pre-padded attention_mask with False/0 entries is not supported; "
                    "pass unpadded input_ids."
                )
        else:
            raise TypeError(
                f"attention_mask elements must be bool or int; got {type(item).__name__}."
            )


@dataclass(frozen=True)
class TokenizeAndPackTextOp:
    """Deterministic Path A host op: tokenize, frame/truncate, and pack static tensors."""

    runtime: _ResolvedTokenizerRuntime
    max_length: int
    truncation: TextEvalTruncationMode
    head_ratio: float
    text_pair: bool
    multi_text_policy: MultiTextPolicy
    multi_text_separator: str
    emit_token_type_ids: bool

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, _ResolvedTokenizerRuntime):
            raise TypeError("runtime must be a _ResolvedTokenizerRuntime.")
        if self.truncation not in _VALID_EVAL_TRUNCATIONS:
            raise ValueError(
                f"Unsupported deterministic truncation: {self.truncation!r}."
            )
        if self.multi_text_policy not in _VALID_MULTI_TEXT_POLICIES:
            raise ValueError(
                f"Unsupported multi_text_policy: {self.multi_text_policy!r}."
            )

    @property
    def is_stochastic(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        # Omit host-local filesystem path so cache fingerprints stay portable across mounts.
        return {
            "tokenizer_provenance": self.runtime.provenance_dict(),
            "max_length": self.max_length,
            "truncation": self.truncation,
            "head_ratio": self.head_ratio,
            "text_pair": self.text_pair,
            "multi_text_policy": self.multi_text_policy,
            "multi_text_separator": self.multi_text_separator,
            "emit_token_type_ids": self.emit_token_type_ids,
        }

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        out = {k: v for k, v in sample.items() if k not in (TEXT, TEXT_PAIR)}
        if self.text_pair:
            extracted = _extract_and_validate_strings(
                sample,
                text_pair=True,
                multi_text_policy=self.multi_text_policy,
                multi_text_separator=self.multi_text_separator,
                lowercase=self.runtime.lowercase,
            )
            assert isinstance(extracted, tuple)
            t1, t2 = extracted
            tok = load_cached_tokenizer(
                self.runtime.local_path,
                self.runtime.expected_sha256,
                max_length=self.max_length,
                strategy="longest_first",
            )
            enc = tok.encode(t1, t2, add_special_tokens=self.runtime.add_special_tokens)
            ids = enc.ids
            used_len = len(ids)
            out_ids = np.empty(self.max_length, dtype=np.int32)
            if used_len:
                out_ids[:used_len] = ids
            if used_len < self.max_length:
                out_ids[used_len:] = self.runtime.pad_token_id
            mask = np.zeros(self.max_length, dtype=np.bool_)
            if used_len:
                mask[:used_len] = True
            out[INPUT_IDS] = out_ids
            out[ATTENTION_MASK] = mask
            if self.emit_token_type_ids:
                out_types = np.zeros(self.max_length, dtype=np.int32)
                if used_len:
                    out_types[:used_len] = enc.type_ids
                out[TOKEN_TYPE_IDS] = out_types
            return out

        extracted_single = _extract_and_validate_strings(
            sample,
            text_pair=False,
            multi_text_policy=self.multi_text_policy,
            multi_text_separator=self.multi_text_separator,
            lowercase=self.runtime.lowercase,
        )
        assert isinstance(extracted_single, str)
        tok = load_cached_tokenizer(
            self.runtime.local_path,
            self.runtime.expected_sha256,
        )
        bare_ids = np.asarray(
            tok.encode(extracted_single, add_special_tokens=False).ids,
            dtype=np.int32,
        )
        out_ids, mask, out_types = _slice_frame_and_pad(
            bare_ids,
            max_length=self.max_length,
            truncation=self.truncation,
            head_ratio=self.head_ratio,
            pad_token_id=self.runtime.pad_token_id,
            prefix_ids=self.runtime.prefix_ids,
            suffix_ids=self.runtime.suffix_ids,
            prefix_type_ids=self.runtime.prefix_type_ids,
            suffix_type_ids=self.runtime.suffix_type_ids,
            emit_token_type_ids=self.emit_token_type_ids,
        )
        out[INPUT_IDS] = out_ids
        out[ATTENTION_MASK] = mask
        if out_types is not None:
            out[TOKEN_TYPE_IDS] = out_types
        return out


@dataclass(frozen=True)
class TokenizeUnwindowedTextOp:
    """Deterministic Path B host preprocess op emitting numeric-only unwindowed IDs."""

    runtime: _ResolvedTokenizerRuntime
    multi_text_policy: MultiTextPolicy
    multi_text_separator: str

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, _ResolvedTokenizerRuntime):
            raise TypeError("runtime must be a _ResolvedTokenizerRuntime.")
        if self.multi_text_policy not in _VALID_MULTI_TEXT_POLICIES:
            raise ValueError(
                f"Unsupported multi_text_policy: {self.multi_text_policy!r}."
            )

    @property
    def is_stochastic(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokenizer_provenance": self.runtime.provenance_dict(),
            "multi_text_policy": self.multi_text_policy,
            "multi_text_separator": self.multi_text_separator,
        }

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        out = {k: v for k, v in sample.items() if k not in (TEXT, TEXT_PAIR)}
        tok = load_cached_tokenizer(
            self.runtime.local_path,
            self.runtime.expected_sha256,
        )
        if self.multi_text_policy == "random_train_first_eval":
            candidates = _extract_and_validate_strings(
                sample,
                text_pair=False,
                multi_text_policy=self.multi_text_policy,
                multi_text_separator=self.multi_text_separator,
                lowercase=self.runtime.lowercase,
                keep_all_candidates=True,
            )
            assert isinstance(candidates, list)
            encodings = tok.encode_batch_fast(candidates, add_special_tokens=False)
            offsets = np.empty(len(encodings) + 1, dtype=np.int64)
            offsets[0] = 0
            for idx, enc in enumerate(encodings):
                offsets[idx + 1] = offsets[idx] + len(enc.ids)
            total = int(offsets[-1])
            flat = np.empty(total, dtype=np.int32)
            for idx, enc in enumerate(encodings):
                start = int(offsets[idx])
                end = int(offsets[idx + 1])
                if end > start:
                    flat[start:end] = enc.ids
            out[_FLAT_TOKEN_IDS] = flat
            out[_TOKEN_OFFSETS] = offsets
            return out

        text_val = _extract_and_validate_strings(
            sample,
            text_pair=False,
            multi_text_policy=self.multi_text_policy,
            multi_text_separator=self.multi_text_separator,
            lowercase=self.runtime.lowercase,
        )
        assert isinstance(text_val, str)
        out[_TOKEN_IDS] = np.asarray(
            tok.encode(text_val, add_special_tokens=False).ids,
            dtype=np.int32,
        )
        return out


@dataclass(frozen=True)
class PackPretokenizedTextOp:
    """Zero-dependency host preprocess op validating and packing pre-tokenized records."""

    max_length: int
    truncation: TextTruncationMode
    head_ratio: float
    pad_token_id: int
    emit_token_type_ids: bool
    unwindowed: bool

    def __post_init__(self) -> None:
        if self.truncation not in _VALID_TRUNCATIONS:
            raise ValueError(f"Unsupported truncation mode: {self.truncation!r}.")

    @property
    def is_stochastic(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_length": self.max_length,
            "truncation": self.truncation,
            "head_ratio": self.head_ratio,
            "pad_token_id": self.pad_token_id,
            "emit_token_type_ids": self.emit_token_type_ids,
            "unwindowed": self.unwindowed,
        }

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        if INPUT_IDS not in sample:
            raise KeyError(
                f"Sample is missing required key {INPUT_IDS!r} for pretokenized TextSpec."
            )
        ids = _validate_int32_1d(sample[INPUT_IDS], name=INPUT_IDS)
        raw_mask = sample.get(ATTENTION_MASK)
        if raw_mask is not None:
            _validate_unpadded_attention_mask(raw_mask, expected_len=int(ids.shape[0]))

        type_ids: np.ndarray | None = None
        if self.emit_token_type_ids:
            raw_types = sample.get(TOKEN_TYPE_IDS)
            if raw_types is not None:
                type_ids = _validate_int32_1d(raw_types, name=TOKEN_TYPE_IDS)
                if type_ids.shape[0] != ids.shape[0]:
                    raise ValueError(
                        f"token_type_ids length ({type_ids.shape[0]}) must match "
                        f"input_ids length ({ids.shape[0]})."
                    )
            else:
                type_ids = np.zeros(ids.shape[0], dtype=np.int32)

        out = {
            k: v
            for k, v in sample.items()
            if k not in (INPUT_IDS, ATTENTION_MASK, TOKEN_TYPE_IDS)
        }
        if self.unwindowed:
            out[_TOKEN_IDS] = ids
            if self.emit_token_type_ids:
                assert type_ids is not None
                out[_TOKEN_TYPE_IDS] = type_ids
            return out

        out_ids, mask, out_types = _slice_frame_and_pad(
            ids,
            max_length=self.max_length,
            truncation=self.truncation,
            head_ratio=self.head_ratio,
            pad_token_id=self.pad_token_id,
            emit_token_type_ids=self.emit_token_type_ids,
            content_type_ids=type_ids,
        )
        out[INPUT_IDS] = out_ids
        out[ATTENTION_MASK] = mask
        if out_types is not None:
            out[TOKEN_TYPE_IDS] = out_types
        return out


@dataclass(frozen=True)
class SampleWindowAndFrameOp:
    """Stochastic Path B host augment op selecting multi-text candidate and/or random window."""

    max_length: int
    truncation: TextTruncationMode
    head_ratio: float
    pad_token_id: int
    prefix_ids: tuple[int, ...] = ()
    suffix_ids: tuple[int, ...] = ()
    prefix_type_ids: tuple[int, ...] = ()
    suffix_type_ids: tuple[int, ...] = ()
    emit_token_type_ids: bool = False
    multi_candidate: bool = False

    def __post_init__(self) -> None:
        if self.truncation not in _VALID_TRUNCATIONS:
            raise ValueError(f"Unsupported truncation mode: {self.truncation!r}.")

    @property
    def is_stochastic(self) -> bool:
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_length": self.max_length,
            "truncation": self.truncation,
            "head_ratio": self.head_ratio,
            "pad_token_id": self.pad_token_id,
            "prefix_ids": list(self.prefix_ids),
            "suffix_ids": list(self.suffix_ids),
            "prefix_type_ids": list(self.prefix_type_ids),
            "suffix_type_ids": list(self.suffix_type_ids),
            "emit_token_type_ids": self.emit_token_type_ids,
            "multi_candidate": self.multi_candidate,
        }

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if rng is None:
            raise ValueError("SampleWindowAndFrameOp requires a host RNG.")
        if self.multi_candidate:
            flat = np.asarray(sample[_FLAT_TOKEN_IDS], dtype=np.int32)
            offsets = np.asarray(sample[_TOKEN_OFFSETS], dtype=np.int64)
            num_candidates = int(offsets.shape[0]) - 1
            if num_candidates < 1:
                raise ValueError("Packed multi-candidate text record is empty.")
            choice = int(rng.integers(0, num_candidates))
            content_ids = flat[int(offsets[choice]) : int(offsets[choice + 1])]
            content_type_ids: np.ndarray | None = None
        else:
            content_ids = np.asarray(sample[_TOKEN_IDS], dtype=np.int32)
            raw_types = sample.get(_TOKEN_TYPE_IDS)
            content_type_ids = (
                None if raw_types is None else np.asarray(raw_types, dtype=np.int32)
            )

        out_ids, mask, out_types = _slice_frame_and_pad(
            content_ids,
            max_length=self.max_length,
            truncation=self.truncation,
            head_ratio=self.head_ratio,
            pad_token_id=self.pad_token_id,
            prefix_ids=self.prefix_ids,
            suffix_ids=self.suffix_ids,
            prefix_type_ids=self.prefix_type_ids,
            suffix_type_ids=self.suffix_type_ids,
            emit_token_type_ids=self.emit_token_type_ids,
            content_type_ids=content_type_ids,
            rng=rng,
        )
        out = {
            k: v
            for k, v in sample.items()
            if k
            not in (
                _FLAT_TOKEN_IDS,
                _TOKEN_OFFSETS,
                _TOKEN_IDS,
                _TOKEN_TYPE_IDS,
            )
        }
        out[INPUT_IDS] = out_ids
        out[ATTENTION_MASK] = mask
        if out_types is not None:
            out[TOKEN_TYPE_IDS] = out_types
        return out


__all__ = [
    "MAX_TEXT_BYTES",
    "MAX_TEXT_ITEMS",
    "PackPretokenizedTextOp",
    "SampleWindowAndFrameOp",
    "TokenizeAndPackTextOp",
    "TokenizeUnwindowedTextOp",
]
