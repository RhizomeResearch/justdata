"""Serializable pre-index metadata filtering and grouping over RecordSource."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
import sys
from types import MappingProxyType
from typing import Any

import numpy as np

from justdata.core.executed_config import (
    canonical_config_json,
    canonical_config_sha256,
)
from justdata.core.metadata import python_value
from justdata.core.protocols import RecordSource

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_FALLBACK = object()
_ALL_FALSE = object()
_UNSUPPORTED_COLUMN = object()


def _resolve_arrow_store(source: RecordSource) -> Any | None:
    """Return the underlying ``ArrowRecordStore`` for Arrow-backed sources without eager pyarrow imports."""
    storage_mod = sys.modules.get("justdata.core._storage")
    if storage_mod is not None and isinstance(source, storage_mod.ArrowRecordStore):
        return source
    inv_mod = sys.modules.get("justdata.core.inventory")
    if inv_mod is not None and isinstance(source, inv_mod.AdmittedInventory):
        return source._get_store()
    return None


def _resolve_arrow_metadata_column(store: Any, key: str) -> Any:
    """Resolve ``key`` against ``store.metadata_columns`` matching ``_lookup_metadata_key``.

    Returns a ``MetadataColumnSpec`` for a scalar leaf, ``None`` if the key is absent,
    or ``_UNSUPPORTED_COLUMN`` if the key refers to a nested metadata mapping.
    """
    cols = store.metadata_columns
    by_path = {col.path: col for col in cols}
    direct = by_path.get((key,))
    if direct is not None:
        return direct
    if any(len(col.path) > 1 and col.path[0] == key for col in cols):
        return _UNSUPPORTED_COLUMN

    nested = by_path.get(("metadata", key))
    if nested is not None:
        return nested
    if any(
        len(col.path) > 2 and col.path[0] == "metadata" and col.path[1] == key
        for col in cols
    ):
        return _UNSUPPORTED_COLUMN
    return None


def _coerce_arrow_scalar(
    expected: Any,
    col_type: Any,
    pa: Any,
) -> tuple[bool, Any]:
    """Map a non-None Python criterion value to an Arrow-compatible value matching ``_scalar_equal``."""
    if pa.types.is_boolean(col_type):
        if isinstance(expected, bool):
            return True, expected
        return False, None
    if pa.types.is_string(col_type) or pa.types.is_large_string(col_type):
        if isinstance(expected, str):
            return True, expected
        return False, None
    if pa.types.is_integer(col_type):
        if isinstance(expected, bool):
            return False, None
        if isinstance(expected, int):
            if _INT64_MIN <= expected <= _INT64_MAX:
                return True, expected
            return False, None
        if isinstance(expected, float):
            if math.isfinite(expected) and expected.is_integer():
                iv = int(expected)
                if _INT64_MIN <= iv <= _INT64_MAX:
                    return True, iv
            return False, None
        return False, None
    if pa.types.is_floating(col_type):
        if isinstance(expected, bool):
            return False, None
        if isinstance(expected, float):
            if math.isnan(expected):
                return False, None
            return True, expected
        if isinstance(expected, int):
            try:
                fv = float(expected)
            except OverflowError:
                return False, None
            if math.isfinite(fv) and int(fv) == expected:
                return True, fv
            return False, None
        return False, None
    return False, _FALLBACK


def _eval_arrow_criterion(
    store: Any,
    criterion: str,
    expected: Any,
    pa: Any,
    pc: Any,
) -> Any:
    """Evaluate one declarative criterion via PyArrow compute over ``metadata.arrow``."""
    key, membership = _criterion_parts(criterion)
    col_spec = _resolve_arrow_metadata_column(store, key)
    if col_spec is _UNSUPPORTED_COLUMN:
        return _FALLBACK
    if col_spec is None:
        return _ALL_FALSE

    col = store.get_metadata_column(col_spec.path)
    col_type = col.type

    if membership:
        if not expected:
            return _ALL_FALSE
        match_null = False
        typed_values: list[Any] = []
        for opt in expected:
            if opt is None:
                match_null = True
                continue
            ok, coerced = _coerce_arrow_scalar(opt, col_type, pa)
            if coerced is _FALLBACK:
                return _FALLBACK
            if ok:
                typed_values.append(coerced)
        if not typed_values and not match_null:
            return _ALL_FALSE
        mask: Any = None
        if typed_values:
            value_set = pa.array(typed_values, type=col_type)
            mask = pc.fill_null(pc.is_in(col, value_set=value_set), False)
        if match_null:
            null_mask = pc.is_null(col)
            mask = null_mask if mask is None else pc.or_(mask, null_mask)
        return mask

    if expected is None:
        return pc.is_null(col)

    ok, coerced = _coerce_arrow_scalar(expected, col_type, pa)
    if coerced is _FALLBACK:
        return _FALLBACK
    if not ok:
        return _ALL_FALSE
    return pc.fill_null(pc.equal(col, pa.scalar(coerced, type=col_type)), False)


def _eval_arrow_filter_mask(
    flt: MetadataFilter,
    store: Any,
    pa: Any,
    pc: Any,
) -> Any:
    """Return a non-null Arrow bool mask, ``None`` (all true), ``_ALL_FALSE``, or ``_FALLBACK``."""
    if flt.children:
        combined: Any = None
        for child in flt.children:
            child_mask = _eval_arrow_filter_mask(child, store, pa, pc)
            if child_mask is _FALLBACK:
                return _FALLBACK
            if child_mask is _ALL_FALSE:
                return _ALL_FALSE
            if child_mask is not None:
                combined = (
                    child_mask if combined is None else pc.and_(combined, child_mask)
                )
        return combined

    if flt.predicate is not None:
        return _FALLBACK

    if flt.criteria is None:
        return None

    combined = None
    for criterion, expected in flt.criteria.items():
        crit_mask = _eval_arrow_criterion(store, criterion, expected, pa, pc)
        if crit_mask is _FALLBACK:
            return _FALLBACK
        if crit_mask is _ALL_FALSE:
            return _ALL_FALSE
        combined = crit_mask if combined is None else pc.and_(combined, crit_mask)
    return combined


def _select_indices_arrow(flt: MetadataFilter, store: Any) -> np.ndarray | None:
    """Vectorized PyArrow ``select_indices`` over ``metadata.arrow``, or ``None`` to fall back."""
    if flt._has_predicate():
        return None

    n_rows = len(store)
    if n_rows == 0:
        # Ensure closed stores raise consistently with get_record_metadata.
        store.read_metadata_batch()
        return np.empty((0,), dtype=np.int64)

    import pyarrow as pa
    import pyarrow.compute as pc

    # Validate store is open without opening records.arrow.
    store.read_metadata_batch()
    mask = _eval_arrow_filter_mask(flt, store, pa, pc)
    if mask is _FALLBACK:
        return None
    if mask is _ALL_FALSE:
        return np.empty((0,), dtype=np.int64)
    if mask is None:
        return np.arange(n_rows, dtype=np.int64)
    mask_np = mask.to_numpy(zero_copy_only=False)
    return np.flatnonzero(mask_np).astype(np.int64, copy=False)


def _groupby_metadata_arrow(
    store: Any,
    normalized_keys: tuple[str, ...],
) -> dict[Any, MetadataFilter] | None:
    """Columnar PyArrow ``groupby_metadata`` over ``metadata.arrow``, or ``None`` to fall back."""
    n_rows = len(store)
    table = store.read_metadata_table()
    if n_rows == 0:
        return {}

    col_specs: list[Any] = []
    for key in normalized_keys:
        resolved = _resolve_arrow_metadata_column(store, key)
        if resolved is _UNSUPPORTED_COLUMN:
            return None
        if resolved is None:
            # An absent column matches no criterion, so no group could select a record.
            return {}
        col_specs.append(resolved)

    # One Arrow column holds one type, so a boolean never shares a column with a number.
    if len(normalized_keys) == 1:
        key_name = normalized_keys[0]
        unique_vals: list[Any] = table.column(col_specs[0].id).unique().to_pylist()
        filter_groups: dict[Any, MetadataFilter] = {}
        for val in unique_vals:
            if not _is_nan(val) and val not in filter_groups:
                filter_groups[val] = filter_by_metadata(**{key_name: val})
        return filter_groups

    col_lists = [table.column(spec.id).to_pylist() for spec in col_specs]
    filter_groups = {}
    for row_tuple in dict.fromkeys(zip(*col_lists, strict=True)):
        if any(_is_nan(val) for val in row_tuple):
            continue
        criteria = dict(zip(normalized_keys, row_tuple, strict=True))
        filter_groups[row_tuple] = filter_by_metadata(**criteria)
    return filter_groups


def _criterion_parts(name: str) -> tuple[str, bool]:
    if name.endswith("_in"):
        return name[:-3], True
    return name, False


def _scalar_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    return bool(actual == expected)


def _normalize_criteria_value(criterion: str, value: Any) -> Any:
    _key, membership = _criterion_parts(criterion)
    if membership:
        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            raise TypeError(
                f"Membership criterion {criterion!r} expects a non-string iterable; "
                f"got {type(value).__name__}."
            )
        normalized_items = [python_value(item) for item in value]
        if isinstance(value, (set, frozenset)):
            normalized_items.sort(key=lambda item: canonical_config_json({"v": item}))
        return tuple(normalized_items)
    return python_value(value)


def lookup_metadata_key(metadata: Mapping[str, Any], key: str) -> tuple[bool, Any]:
    if key in metadata:
        return True, metadata[key]
    nested = metadata.get("metadata")
    if isinstance(nested, Mapping) and key in nested:
        return True, nested[key]
    return False, None


@dataclass(frozen=True)
class MetadataFilter:
    """Serializable pre-index metadata filter evaluated over ``RecordSource`` metadata."""

    name: str
    version: str
    predicate: Callable[[Mapping[str, Any]], bool] | None = None
    criteria: Mapping[str, Any] | None = None
    children: tuple[MetadataFilter, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("MetadataFilter.name must be a non-empty string.")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("MetadataFilter.version must be a non-empty string.")

        if self.children:
            if isinstance(self.children, (str, bytes)) or not isinstance(
                self.children, Sequence
            ):
                raise TypeError(
                    "MetadataFilter.children must be a sequence of MetadataFilter."
                )
            normalized_children = tuple(self.children)
            for child in normalized_children:
                if not isinstance(child, MetadataFilter):
                    raise TypeError(
                        "MetadataFilter can only compose MetadataFilter instances; "
                        f"got {type(child).__name__}."
                    )
            object.__setattr__(self, "children", normalized_children)
            # Composite evaluation and serialization consult only children, so a
            # predicate or criteria here would be silently ignored.
            if self.predicate is not None or self.criteria is not None:
                raise ValueError(
                    "MetadataFilter.children cannot be combined with predicate or "
                    "criteria; compose filters with `&`."
                )

        if self.predicate is not None and not callable(self.predicate):
            raise TypeError("MetadataFilter.predicate must be callable or None.")

        if self.criteria is not None:
            if not isinstance(self.criteria, Mapping):
                raise TypeError("MetadataFilter.criteria must be a mapping or None.")
            normalized: dict[str, Any] = {}
            for key in sorted(self.criteria):
                if not isinstance(key, str) or not key:
                    raise ValueError(
                        "MetadataFilter criteria keys must be non-empty strings."
                    )
                normalized[key] = _normalize_criteria_value(key, self.criteria[key])
            object.__setattr__(self, "criteria", MappingProxyType(normalized))

        if self.predicate is None and self.criteria is None and not self.children:
            raise ValueError(
                "MetadataFilter requires at least one of predicate, criteria, or children."
            )

        # Validate JSON serializability eagerly so unserializable criteria fail fast.
        canonical_config_json(self.to_dict())

    def __getstate__(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "predicate": self.predicate,
            "criteria": None if self.criteria is None else dict(self.criteria),
            "children": self.children,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "name", state["name"])
        object.__setattr__(self, "version", state["version"])
        object.__setattr__(self, "predicate", state["predicate"])
        raw_criteria = state["criteria"]
        object.__setattr__(
            self,
            "criteria",
            None if raw_criteria is None else MappingProxyType(dict(raw_criteria)),
        )
        object.__setattr__(self, "children", state["children"])

    def __and__(self, other: MetadataFilter) -> MetadataFilter:
        if not isinstance(other, MetadataFilter):
            raise TypeError(
                "MetadataFilter can only be combined with another MetadataFilter; "
                f"raw callables or {type(other).__name__} are not supported."
            )
        left = self.children if self.children else (self,)
        right = other.children if other.children else (other,)
        return MetadataFilter(name="and", version="1", children=(*left, *right))

    def __rand__(self, other: Any) -> MetadataFilter:
        raise TypeError(
            "MetadataFilter can only be combined with another MetadataFilter; "
            f"raw callables or {type(other).__name__} are not supported."
        )

    def to_dict(self) -> dict[str, Any]:
        if self.children:
            return {
                "kind": "and",
                "name": self.name,
                "version": self.version,
                "filters": [child.to_dict() for child in self.children],
            }
        result: dict[str, Any] = {
            "kind": "predicate" if self.predicate is not None else "criteria",
            "name": self.name,
            "version": self.version,
        }
        if self.criteria is not None:
            result["criteria"] = {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in sorted(self.criteria.items())
            }
        return result

    def matches(self, metadata: Mapping[str, Any]) -> bool:
        if self.children:
            return all(child.matches(metadata) for child in self.children)
        if self.criteria is not None:
            for criterion, expected in self.criteria.items():
                key, membership = _criterion_parts(criterion)
                found, raw_val = lookup_metadata_key(metadata, key)
                if not found:
                    return False
                actual = python_value(raw_val)
                if membership:
                    if not expected or not any(
                        _scalar_equal(actual, opt) for opt in expected
                    ):
                        return False
                elif not _scalar_equal(actual, expected):
                    return False
        if self.predicate is not None:
            decision = self.predicate(metadata)
            if not isinstance(decision, (bool, np.bool_)):
                raise TypeError(
                    f"MetadataFilter {self.name!r} predicate must return bool; "
                    f"got {type(decision).__name__}."
                )
            if not bool(decision):
                return False
        return True

    def _has_predicate(self) -> bool:
        if self.children:
            return any(child._has_predicate() for child in self.children)
        return self.predicate is not None

    def select_indices(self, source: RecordSource) -> np.ndarray:
        """Evaluate this filter over ``source`` metadata and return ``int64`` indices.

        Uses vectorized PyArrow compute scans over ``metadata.arrow`` when ``source``
        is backed by an ``ArrowRecordStore`` or ``AdmittedInventory`` and no custom
        ``predicate`` is present, falling back to ``source.get_record_metadata(index)``
        otherwise.
        """
        if not isinstance(source, RecordSource):
            raise TypeError(
                f"select_indices requires a RecordSource; got {type(source).__name__}."
            )
        arrow_store = _resolve_arrow_store(source)
        if arrow_store is not None:
            vectorized = _select_indices_arrow(self, arrow_store)
            if vectorized is not None:
                return vectorized
        selected = [
            index
            for index in range(len(source))
            if self.matches(source.get_record_metadata(index))
        ]
        return np.asarray(selected, dtype=np.int64)

    def digest_for_indices(self, indices: np.ndarray) -> str:
        """Return deterministic SHA-256 hex digest of ``(to_dict(), selected_indices_sha256)``."""
        arr = np.ascontiguousarray(np.asarray(indices, dtype=np.int64)).astype(
            "<i8", copy=False
        )
        selected_indices_sha256 = hashlib.sha256(arr.tobytes()).hexdigest()
        return canonical_config_sha256(
            {
                "filter": self.to_dict(),
                "selected_indices_sha256": selected_indices_sha256,
            }
        )

    def select_with_digest(self, source: RecordSource) -> tuple[np.ndarray, str]:
        """Compute selected ``int64`` indices and their deterministic filter digest together."""
        indices = self.select_indices(source)
        return indices, self.digest_for_indices(indices)

    def digest(self, source: RecordSource) -> str:
        """Evaluate against ``source`` and return the deterministic filter digest."""
        return self.select_with_digest(source)[1]


def validate_metadata_filter(pre_filter: Any) -> MetadataFilter | None:
    """Validate ``pre_filter`` is a ``MetadataFilter`` or ``None``, rejecting raw callables."""
    if pre_filter is None:
        return None
    if not isinstance(pre_filter, MetadataFilter):
        raise TypeError(
            "pre_filter must be a MetadataFilter or None; raw anonymous callables "
            f"are not supported (got {type(pre_filter).__name__})."
        )
    return pre_filter


def filter_by_metadata(**criteria: Any) -> MetadataFilter:
    """Build a serializable ``MetadataFilter`` matching exact or ``*_in`` criteria."""
    return MetadataFilter(
        name="filter_by_metadata",
        version="2.0.0",
        criteria=criteria,
    )


def normalize_group_keys(keys: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(keys, str):
        if not keys:
            raise ValueError("Group key must be a non-empty string.")
        return (keys,)
    if isinstance(keys, bytes) or not isinstance(keys, Iterable):
        raise TypeError("keys must be a string or a sequence of strings.")
    normalized = tuple(keys)
    if not normalized or any(not isinstance(k, str) or not k for k in normalized):
        raise ValueError("keys must be a non-empty sequence of non-empty strings.")
    return normalized


def hashable_metadata_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(hashable_metadata_value(item) for item in value)
    if isinstance(value, Mapping):
        return tuple(sorted((k, hashable_metadata_value(v)) for k, v in value.items()))
    return value


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def groupby_metadata(
    source: RecordSource,
    keys: str | Sequence[str],
) -> dict[Any, MetadataFilter]:
    """Partition ``source`` metadata into per-group ``MetadataFilter`` instances."""
    normalized_keys = normalize_group_keys(keys)
    if not isinstance(source, RecordSource):
        raise TypeError(
            f"groupby_metadata expects a RecordSource; got {type(source).__name__}."
        )

    arrow_store = _resolve_arrow_store(source)
    if arrow_store is not None:
        vectorized = _groupby_metadata_arrow(arrow_store, normalized_keys)
        if vectorized is not None:
            return vectorized

    # Deduplicate with the boolean strictness of ``_scalar_equal`` so ``True`` and ``1``
    # stay separate groups instead of merging under Python equality.
    group_tuples: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for index in range(len(source)):
        metadata = source.get_record_metadata(index)
        raw_values: list[Any] = []
        for key in normalized_keys:
            found, raw_val = lookup_metadata_key(metadata, key)
            if not found:
                # A missing key never matches, so the record belongs to no group.
                break
            value = hashable_metadata_value(python_value(raw_val))
            if _is_nan(value):
                # NaN equals nothing, so no filter could select the record.
                break
            raw_values.append(value)
        else:
            row_tuple = tuple(raw_values)
            strict_key = tuple((isinstance(v, bool), v) for v in row_tuple)
            group_tuples.setdefault(strict_key, row_tuple)

    filter_groups: dict[Any, MetadataFilter] = {}
    for row_tuple in group_tuples.values():
        if len(normalized_keys) == 1:
            group_key = row_tuple[0]
            criteria = {normalized_keys[0]: row_tuple[0]}
        else:
            group_key = row_tuple
            criteria = dict(zip(normalized_keys, row_tuple, strict=True))
        if group_key in filter_groups:
            raise ValueError(
                f"groupby_metadata keys {list(normalized_keys)!r} hold both a boolean and "
                f"an equal number ({group_key!r}); these are separate groups that one "
                "result key cannot represent."
            )
        filter_groups[group_key] = filter_by_metadata(**criteria)
    return filter_groups


__all__ = [
    "MetadataFilter",
    "filter_by_metadata",
    "groupby_metadata",
    "hashable_metadata_value",
    "lookup_metadata_key",
    "normalize_group_keys",
    "validate_metadata_filter",
]
