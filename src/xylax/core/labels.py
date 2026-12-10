"""JAX-free core host label normalization and shared label-spec helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, get_args

import numpy as np

from xylax.core.protocols import (
    ArraySpec,
    LabelMixMode,
    MultiLabelEncoding,
    PipelineMode,
)
from xylax.core.specs import _require_bool, _require_float

_MAX_INT64 = (1 << 63) - 1
_NON_SEQUENCE_TYPES: tuple[type[Any], ...] = (
    bool,
    np.bool_,
    bytes,
    bytearray,
    memoryview,
    Mapping,
)
_SUPPORTED_LABEL_MODES: tuple[str, ...] = tuple(
    m for m in get_args(LabelMixMode) if m != "event_frames"
)
_SUPPORTED_MULTI_LABEL_ENCODINGS: tuple[str, ...] = tuple(get_args(MultiLabelEncoding))


def _unpack_1d_sequence(
    raw: Any,
    *,
    name: str,
    expected_desc: str,
    str_error: str | None = None,
    expected_len: int | None = None,
    length_mismatch_msg: str | None = None,
) -> tuple[np.ndarray | None, Sequence[Any] | None]:
    """Validate a 1-D array/sequence container, rejecting binary buffers and mappings.

    Returns ``(ndarray, None)`` for non-object 1-D NumPy arrays (for vectorized fast
    paths) or ``(None, items)`` for Python sequences and 1-D ``object`` arrays.
    """
    if raw is None or isinstance(raw, _NON_SEQUENCE_TYPES):
        raise TypeError(f"{name} must be {expected_desc}; got {type(raw).__name__}.")
    if isinstance(raw, str):
        raise TypeError(
            str_error
            if str_error is not None
            else f"{name} must be {expected_desc}; got str."
        )
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"{name} must be 1-D; got shape {raw.shape}.")
        actual_len = int(raw.shape[0])
        if expected_len is not None and actual_len != expected_len:
            msg = (
                length_mismatch_msg.format(actual=actual_len, expected=expected_len)
                if length_mismatch_msg is not None
                else f"{name} must have length {expected_len}; got length {actual_len}."
            )
            raise ValueError(msg)
        if raw.dtype == object:
            return None, raw.tolist()
        return raw, None
    if isinstance(raw, Sequence):
        actual_len = len(raw)
        if expected_len is not None and actual_len != expected_len:
            msg = (
                length_mismatch_msg.format(actual=actual_len, expected=expected_len)
                if length_mismatch_msg is not None
                else f"{name} must have length {expected_len}; got length {actual_len}."
            )
            raise ValueError(msg)
        return None, raw
    raise TypeError(f"{name} must be {expected_desc}; got {type(raw).__name__}.")


def _validate_num_classes(num_classes: Any) -> int | None:
    if num_classes is None:
        return None
    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise TypeError(
            f"num_classes must be an integer or None; got {type(num_classes).__name__}."
        )
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1; got {num_classes!r}.")
    return num_classes


def _validate_label_mode(label_mode: Any) -> LabelMixMode:
    if not isinstance(label_mode, str) or label_mode not in get_args(LabelMixMode):
        raise ValueError(
            f"label_mode must be one of {_SUPPORTED_LABEL_MODES}; got {label_mode!r}."
        )
    if label_mode == "event_frames":
        raise ValueError(
            "label_mode='event_frames' is not supported here; "
            f"expected one of {_SUPPORTED_LABEL_MODES}."
        )
    return label_mode  # type: ignore[return-value]


def _validate_multi_label_encoding(
    multi_label_encoding: Any, *, label_mode: str
) -> MultiLabelEncoding:
    if (
        not isinstance(multi_label_encoding, str)
        or multi_label_encoding not in _SUPPORTED_MULTI_LABEL_ENCODINGS
    ):
        raise ValueError(
            f"multi_label_encoding must be one of {_SUPPORTED_MULTI_LABEL_ENCODINGS}; "
            f"got {multi_label_encoding!r}."
        )
    if label_mode == "single_label" and multi_label_encoding != "indices":
        raise ValueError(
            "multi_label_encoding must be 'indices' when label_mode='single_label'; "
            f"got {multi_label_encoding!r}."
        )
    return multi_label_encoding  # type: ignore[return-value]


def _normalize_single_label(raw: Any, *, num_classes: int | None) -> np.int64:
    if raw is None or isinstance(raw, _NON_SEQUENCE_TYPES):
        raise TypeError(
            f"single_label target must be an integer; got {type(raw).__name__}."
        )
    if isinstance(raw, str):
        raise TypeError(
            "single_label target must be an integer, not str; map string labels with "
            "class_to_index on your xylax.sources builder or project(..., class_to_index=...)."
        )
    if isinstance(raw, (int, np.integer)):
        value = int(raw)
    elif isinstance(raw, np.ndarray):
        if raw.ndim == 0:
            if raw.dtype == np.bool_:
                raise TypeError("single_label target must be an integer, not bool.")
            if np.issubdtype(raw.dtype, np.integer):
                value = int(raw.item())
            elif raw.dtype.kind in ("U", "S") or isinstance(raw.item(), str):
                raise TypeError(
                    "single_label target must be an integer, not str; map string labels with "
                    "class_to_index on your xylax.sources builder or project(..., class_to_index=...)."
                )
            else:
                raise TypeError(
                    f"single_label target must be an integer; got ndarray with dtype {raw.dtype}."
                )
        elif raw.ndim == 1:
            raise ValueError(
                f"single_label target received a 1-D array of shape {raw.shape}; "
                "for multi-label targets set .replace(label_mode='multi_label', num_classes=...)."
            )
        else:
            raise ValueError(
                f"single_label target must be a scalar integer; got ndarray with shape {raw.shape}."
            )
    elif isinstance(raw, Sequence):
        raise ValueError(
            f"single_label target received a sequence of length {len(raw)}; "
            "for multi-label targets set .replace(label_mode='multi_label', num_classes=...)."
        )
    else:
        raise TypeError(
            f"single_label target must be an integer; got {type(raw).__name__}."
        )

    if value < 0 or value > _MAX_INT64:
        raise ValueError(
            f"single_label target must be in [0, {_MAX_INT64}]; got {value}."
        )
    if num_classes is not None and value >= num_classes:
        raise ValueError(
            f"single_label target {value} out of range for num_classes={num_classes}."
        )
    return np.int64(value)


def _normalize_multi_label_indices(raw: Any, *, num_classes: int) -> np.ndarray:
    arr, items = _unpack_1d_sequence(
        raw,
        name="multi_label ('indices') target",
        expected_desc="a 1-D sequence or array of integer class indices",
        str_error=(
            "multi_label ('indices') target must be a sequence of integer class indices, "
            "not str; map string labels with class_to_index on your xylax.sources builder "
            "or project(..., class_to_index=...)."
        ),
    )

    out = np.zeros(num_classes, dtype=np.float32)
    if arr is not None:
        if arr.dtype == np.bool_:
            raise TypeError(
                "multi_label ('indices') target must contain integers, not bool."
            )
        if arr.dtype.kind in ("U", "S"):
            raise TypeError(
                "multi_label ('indices') target must contain integer class indices, not strings; "
                "map string labels with class_to_index."
            )
        if not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(
                f"multi_label ('indices') target must have integer dtype; got {arr.dtype}."
            )
        if arr.size == 0:
            return out
        min_val = int(arr.min())
        max_val = int(arr.max())
        if min_val < 0 or max_val >= num_classes:
            raise ValueError(
                f"multi_label ('indices') target values [{min_val}, {max_val}] out of "
                f"range for num_classes={num_classes}."
            )
        idx_arr = arr.astype(np.intp, copy=False)
        out[idx_arr] = 1.0
        if int(np.count_nonzero(out)) != idx_arr.size:
            raise ValueError(
                "multi_label ('indices') target contains duplicate class indices; "
                "if passing dense 0/1 indicator vectors, set multi_label_encoding='multi_hot'."
            )
        return out

    assert items is not None
    if len(items) == 0:
        return out
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError(
                "multi_label ('indices') target elements must be integers, not bool."
            )
        if isinstance(item, str):
            raise TypeError(
                "multi_label ('indices') target elements must be integer class indices, "
                "not strings; map string labels with class_to_index."
            )
        if not isinstance(item, (int, np.integer)):
            raise TypeError(
                "multi_label ('indices') target elements must be integers; "
                f"got {type(item).__name__}."
            )
        idx = int(item)
        if idx < 0 or idx >= num_classes:
            raise ValueError(
                f"multi_label ('indices') target index {idx} out of range for "
                f"num_classes={num_classes}."
            )
        if out[idx] != 0.0:
            raise ValueError(
                f"multi_label ('indices') target contains duplicate class index {idx}; "
                "if passing dense 0/1 indicator vectors, set multi_label_encoding='multi_hot'."
            )
        out[idx] = 1.0
    return out


def _coerce_multi_hot_element(item: Any) -> float:
    if isinstance(item, str):
        raise TypeError(
            "multi_label ('multi_hot') target must contain numeric or bool entries, "
            "not strings; map string labels with class_to_index."
        )
    if isinstance(item, (bool, np.bool_)):
        return 1.0 if item else 0.0
    if isinstance(item, (int, np.integer)):
        ival = int(item)
        if ival not in (0, 1):
            raise ValueError(
                "multi_label ('multi_hot') integer targets must be in {0, 1}."
            )
        return float(ival)
    if isinstance(item, (float, np.floating)):
        fval = float(item)
        if not np.isfinite(fval):
            raise ValueError("multi_label ('multi_hot') float targets must be finite.")
        if not (0.0 <= fval <= 1.0):
            raise ValueError(
                "multi_label ('multi_hot') float targets must lie in [0.0, 1.0]."
            )
        return fval
    raise TypeError(
        "multi_label ('multi_hot') target entries must be bool, int, or float; "
        f"got {type(item).__name__}."
    )


def _normalize_multi_label_multi_hot(raw: Any, *, num_classes: int) -> np.ndarray:
    arr, items = _unpack_1d_sequence(
        raw,
        name="multi_label ('multi_hot') target",
        expected_desc=f"a 1-D vector of length {num_classes}",
        str_error=(
            "multi_label ('multi_hot') target must be a 1-D numeric/bool vector, not str; "
            "map string labels with class_to_index."
        ),
        expected_len=num_classes,
    )
    if arr is not None:
        if arr.dtype == np.bool_:
            return arr.astype(np.float32, copy=True)
        if np.issubdtype(arr.dtype, np.integer):
            if not np.all((arr == 0) | (arr == 1)):
                raise ValueError(
                    "multi_label ('multi_hot') integer targets must be in {0, 1}."
                )
            return arr.astype(np.float32, copy=True)
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    "multi_label ('multi_hot') float targets must be finite."
                )
            if not np.all((arr >= 0.0) & (arr <= 1.0)):
                raise ValueError(
                    "multi_label ('multi_hot') float targets must lie in [0.0, 1.0]."
                )
            return arr.astype(np.float32, copy=True)
        if arr.dtype.kind in ("U", "S"):
            raise TypeError(
                "multi_label ('multi_hot') target must contain numeric or bool entries, "
                "not strings; map string labels with class_to_index."
            )
        raise TypeError(
            "multi_label ('multi_hot') target must have bool, integer, or float dtype; "
            f"got {arr.dtype}."
        )

    assert items is not None
    out = np.empty(num_classes, dtype=np.float32)
    for idx, item in enumerate(items):
        out[idx] = _coerce_multi_hot_element(item)
    return out


@dataclass(frozen=True)
class NormalizeLabelTransform:
    """JAX-free, picklable HostTransform normalizing single- and multi-label targets."""

    label_mode: LabelMixMode
    num_classes: int | None = None
    multi_label_encoding: MultiLabelEncoding = "indices"
    label_key: str = "label"

    def __post_init__(self) -> None:
        if not isinstance(self.label_key, str) or not self.label_key:
            raise ValueError("label_key must be a non-empty string.")
        _validate_label_mode(self.label_mode)
        _validate_multi_label_encoding(
            self.multi_label_encoding, label_mode=self.label_mode
        )
        _validate_num_classes(self.num_classes)
        if self.label_mode == "multi_label" and self.num_classes is None:
            raise ValueError(
                "NormalizeLabelTransform requires num_classes >= 1 when label_mode='multi_label'."
            )

    @property
    def is_stochastic(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_mode": self.label_mode,
            "num_classes": self.num_classes,
            "multi_label_encoding": self.multi_label_encoding,
            "label_key": self.label_key,
        }

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        if self.label_key not in sample:
            raise KeyError(
                f"Sample is missing required label key {self.label_key!r}; pass "
                "labeled=False on the spec for unlabeled data, or remap your label "
                "column via columns={'label': ...}."
            )
        raw = sample[self.label_key]
        if self.label_mode == "single_label":
            normalized: Any = _normalize_single_label(raw, num_classes=self.num_classes)
        else:
            assert self.num_classes is not None
            if self.multi_label_encoding == "indices":
                normalized = _normalize_multi_label_indices(
                    raw, num_classes=self.num_classes
                )
            else:
                normalized = _normalize_multi_label_multi_hot(
                    raw, num_classes=self.num_classes
                )
        return sample | {self.label_key: normalized}


@dataclass(frozen=True)
class CompiledLabelContract:
    """Resolved host/device label transforms, schemas, and PrepareLabelsOp gating."""

    host_transform: NormalizeLabelTransform | None
    host_label_spec: ArraySpec | None
    device_label_spec: ArraySpec | None
    needs_prepare_labels: bool
    effective_smoothing: float
    num_classes: int | None = None
    one_hot_labels: bool = False
    label_mode: LabelMixMode = "single_label"
    keep_hard_label_in_metadata: bool = True
    label_key: str = "label"


def validate_label_spec_fields(
    *,
    labeled: bool,
    label_mode: LabelMixMode,
    multi_label_encoding: MultiLabelEncoding,
    num_classes: int | None,
    one_hot_labels: bool,
    label_smoothing: float,
    keep_hard_label_in_metadata: bool,
) -> float:
    """Validate the shared 7-field label contract and return coerced ``label_smoothing``."""
    _require_bool("labeled", labeled)
    _validate_label_mode(label_mode)
    _validate_multi_label_encoding(multi_label_encoding, label_mode=label_mode)
    _validate_num_classes(num_classes)
    _require_bool("one_hot_labels", one_hot_labels)
    smoothing = _require_float(
        "label_smoothing",
        label_smoothing,
        minimum=0.0,
        maximum=1.0,
        strict_max=True,
    )
    if label_mode == "multi_label" and smoothing > 0.0:
        raise ValueError(
            f"label_smoothing > 0.0 is forbidden when label_mode='multi_label'; got {smoothing}."
        )
    _require_bool("keep_hard_label_in_metadata", keep_hard_label_in_metadata)
    return smoothing


def compile_label_contract(
    *,
    mode: PipelineMode,
    labeled: bool,
    label_mode: LabelMixMode,
    multi_label_encoding: MultiLabelEncoding,
    num_classes: int | None,
    one_hot_labels: bool,
    label_smoothing: float,
    keep_hard_label_in_metadata: bool,
    label_key: str = "label",
) -> CompiledLabelContract:
    """Compile host label normalization, schemas, and device ``PrepareLabelsOp`` gating."""
    smoothing = validate_label_spec_fields(
        labeled=labeled,
        label_mode=label_mode,
        multi_label_encoding=multi_label_encoding,
        num_classes=num_classes,
        one_hot_labels=one_hot_labels,
        label_smoothing=label_smoothing,
        keep_hard_label_in_metadata=keep_hard_label_in_metadata,
    )
    if not labeled:
        return CompiledLabelContract(
            host_transform=None,
            host_label_spec=None,
            device_label_spec=None,
            needs_prepare_labels=False,
            effective_smoothing=0.0,
            num_classes=num_classes,
            one_hot_labels=one_hot_labels,
            label_mode=label_mode,
            keep_hard_label_in_metadata=keep_hard_label_in_metadata,
            label_key=label_key,
        )

    effective_smoothing = smoothing if mode == "train" else 0.0
    if label_mode == "multi_label":
        if num_classes is None:
            raise ValueError(
                "label_mode='multi_label' requires num_classes >= 1 at compile time; "
                "set it via .replace(num_classes=...)."
            )
        label_spec = ArraySpec((None, num_classes), "float32")
        return CompiledLabelContract(
            host_transform=NormalizeLabelTransform(
                label_mode="multi_label",
                num_classes=num_classes,
                multi_label_encoding=multi_label_encoding,
                label_key=label_key,
            ),
            host_label_spec=label_spec,
            device_label_spec=label_spec,
            needs_prepare_labels=False,
            effective_smoothing=0.0,
            num_classes=num_classes,
            one_hot_labels=False,
            label_mode="multi_label",
            keep_hard_label_in_metadata=keep_hard_label_in_metadata,
            label_key=label_key,
        )

    needs_prepare = bool(one_hot_labels or effective_smoothing > 0.0)
    if needs_prepare and num_classes is None:
        raise ValueError(
            "one_hot_labels=True or train label_smoothing > 0.0 requires num_classes >= 1 "
            "at compile time; set it via .replace(num_classes=...)."
        )
    host_spec = ArraySpec((None,), "int64")
    device_spec = (
        ArraySpec((None, num_classes), "float32") if needs_prepare else host_spec
    )
    return CompiledLabelContract(
        host_transform=NormalizeLabelTransform(
            label_mode="single_label",
            num_classes=num_classes,
            multi_label_encoding="indices",
            label_key=label_key,
        ),
        host_label_spec=host_spec,
        device_label_spec=device_spec,
        needs_prepare_labels=needs_prepare,
        effective_smoothing=effective_smoothing,
        num_classes=num_classes,
        one_hot_labels=one_hot_labels,
        label_mode="single_label",
        keep_hard_label_in_metadata=keep_hard_label_in_metadata,
        label_key=label_key,
    )


__all__ = [
    "CompiledLabelContract",
    "NormalizeLabelTransform",
    "_unpack_1d_sequence",
    "compile_label_contract",
    "validate_label_spec_fields",
]
