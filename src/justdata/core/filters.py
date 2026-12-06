"""Serializable pre-index metadata filtering and grouping over RecordSource."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from types import MappingProxyType
from typing import Any

import numpy as np

from justdata.core.executed_config import (
    canonical_config_json,
    canonical_config_sha256,
)
from justdata.core.metadata import python_value
from justdata.core.protocols import (
    ColumnarMetadataSource,
    RecordSource,
    release_source_handles,
)

_FALLBACK = object()
_ALL_FALSE = object()
_MISSING_COLUMN = object()
_UNSUPPORTED_COLUMN = object()
_ROW_CHUNK = 4096


@dataclass(frozen=True)
class _ArrowChunk:
    """Arrow metadata columns for rows ``start .. start + num_rows`` of the filtered source.

    ``columns`` maps each requested key to a ``pyarrow.Array``, ``_MISSING_COLUMN``
    (absent from this leaf's schema), or ``_UNSUPPORTED_COLUMN`` (a nested mapping).
    """

    start: int
    num_rows: int
    columns: Mapping[str, Any]


@dataclass(frozen=True)
class _RowsChunk:
    """Per-record metadata mappings for rows ``start .. start + len(rows)``."""

    start: int
    rows: list[Mapping[str, Any]]


def _resolve_metadata_column(by_path: Mapping[tuple[str, ...], str], key: str) -> Any:
    """Resolve ``key`` to a batch column name exactly like ``lookup_metadata_key``.

    Returns the column name for a scalar leaf, ``_MISSING_COLUMN`` if absent, or
    ``_UNSUPPORTED_COLUMN`` if the key refers to a nested metadata mapping.
    """
    direct = by_path.get((key,))
    if direct is not None:
        return direct
    if any(len(path) > 1 and path[0] == key for path in by_path):
        return _UNSUPPORTED_COLUMN
    nested = by_path.get(("metadata", key))
    if nested is not None:
        return nested
    if any(len(path) > 2 and path[:2] == ("metadata", key) for path in by_path):
        return _UNSUPPORTED_COLUMN
    return _MISSING_COLUMN


def _iter_row_chunks(source: RecordSource, offset: int) -> Iterator[_RowsChunk]:
    num_rows = len(source)
    for chunk_start in range(0, num_rows, _ROW_CHUNK):
        chunk_end = min(num_rows, chunk_start + _ROW_CHUNK)
        yield _RowsChunk(
            offset + chunk_start,
            [source.get_record_metadata(idx) for idx in range(chunk_start, chunk_end)],
        )


def _iter_key_chunks(
    source: RecordSource, keys: Sequence[str], offset: int = 0
) -> Iterator[_ArrowChunk | _RowsChunk]:
    """Stream ``keys`` metadata for every record of ``source`` in record order.

    Concatenations stream each child with a running row offset, monotonic index
    views stream their parent with a cursor, and columnar leaves stream only the
    requested Arrow columns; anything else reads ``get_record_metadata`` per record.
    """
    from justdata.core.engine import ConcatRecordSource, IndexedRecordSource

    if isinstance(source, ConcatRecordSource):
        child_offset = offset
        for child in source.sources:
            yield from _iter_key_chunks(child, keys, child_offset)
            child_offset += len(child)
        return
    if isinstance(source, IndexedRecordSource):
        if source.is_monotonic:
            yield from _iter_indexed_chunks(source, keys, offset)
        else:
            yield from _iter_row_chunks(source, offset)
        return

    if not isinstance(source, ColumnarMetadataSource):
        yield from _iter_row_chunks(source, offset)
        return
    paths = source.metadata_column_paths()
    if paths is None:
        yield from _iter_row_chunks(source, offset)
        return

    by_path = {tuple(path): name for name, path in paths.items()}
    resolved = {key: _resolve_metadata_column(by_path, key) for key in keys}
    names = sorted({name for name in resolved.values() if isinstance(name, str)})
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    position = offset
    for batch in source.iter_metadata_batches(names):
        columns = {
            key: batch.column(name_to_idx[name]) if isinstance(name, str) else name
            for key, name in resolved.items()
        }
        yield _ArrowChunk(position, batch.num_rows, columns)
        position += batch.num_rows


def _streams_columns(source: RecordSource) -> bool:
    """Whether ``_iter_key_chunks`` reads at least part of ``source`` as Arrow columns."""
    from justdata.core.engine import ConcatRecordSource, IndexedRecordSource

    if isinstance(source, ConcatRecordSource):
        return any(_streams_columns(child) for child in source.sources)
    if isinstance(source, IndexedRecordSource):
        return source.is_monotonic and _streams_columns(source.source)
    return (
        isinstance(source, ColumnarMetadataSource)
        and source.metadata_column_paths() is not None
    )


def _iter_indexed_chunks(
    source: Any, keys: Sequence[str], offset: int
) -> Iterator[_ArrowChunk | _RowsChunk]:
    indices: np.ndarray = source.indices
    if indices.size == 0:
        return
    if not _streams_columns(source.source):
        # A per-record parent stream would read every row up to the last selected
        # index; reading only the selected records is cheaper.
        yield from _iter_row_chunks(source, offset)
        return
    for chunk in _iter_key_chunks(source.source, keys):
        chunk_rows = (
            chunk.num_rows if isinstance(chunk, _ArrowChunk) else len(chunk.rows)
        )
        lo = int(np.searchsorted(indices, chunk.start, side="left"))
        hi = int(np.searchsorted(indices, chunk.start + chunk_rows, side="left"))
        if lo == hi:
            continue
        local = indices[lo:hi] - chunk.start
        if isinstance(chunk, _ArrowChunk):
            import pyarrow as pa

            take = pa.array(local, type=pa.int64())
            columns = {
                key: col
                if col is _MISSING_COLUMN or col is _UNSUPPORTED_COLUMN
                else col.take(take)
                for key, col in chunk.columns.items()
            }
            yield _ArrowChunk(offset + lo, hi - lo, columns)
        else:
            yield _RowsChunk(offset + lo, [chunk.rows[int(j)] for j in local])
        if hi == indices.size:
            return


def _normalize_arrow_column(col: Any, pa: Any) -> Any:
    """Decode dictionaries, widen half/single floats, and cast ``string_view``."""
    if pa.types.is_dictionary(col.type):
        col = col.dictionary_decode()
    if pa.types.is_string_view(col.type):
        col = col.cast(pa.large_string())
    # float64 holds every float16/float32 value exactly, matching Python float equality.
    if pa.types.is_float16(col.type) or pa.types.is_float32(col.type):
        col = col.cast(pa.float64())
    return col


def _is_vectorizable_type(col_type: Any, pa: Any) -> bool:
    return (
        pa.types.is_null(col_type)
        or pa.types.is_boolean(col_type)
        or pa.types.is_integer(col_type)
        or pa.types.is_float64(col_type)
        or pa.types.is_string(col_type)
        or pa.types.is_large_string(col_type)
    )


def _integer_bounds(col_type: Any, pa: Any) -> tuple[int, int]:
    bits = col_type.bit_width
    if pa.types.is_signed_integer(col_type):
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return 0, (1 << bits) - 1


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
        if isinstance(expected, float):
            if not (math.isfinite(expected) and expected.is_integer()):
                return False, None
            expected = int(expected)
        if isinstance(expected, int):
            lo, hi = _integer_bounds(col_type, pa)
            if lo <= expected <= hi:
                return True, expected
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
    return False, None


def _membership_value_set(
    expected: Sequence[Any], col_type: Any, pa: Any
) -> tuple[Any, bool]:
    """Return the ``col_type`` Arrow array of matchable values (or ``None``) and ``match_null``."""
    match_null = False
    typed_values: list[Any] = []
    for opt in expected:
        if opt is None:
            match_null = True
            continue
        ok, coerced = _coerce_arrow_scalar(opt, col_type, pa)
        if ok:
            typed_values.append(coerced)
    value_set = pa.array(typed_values, type=col_type) if typed_values else None
    return value_set, match_null


def _eval_arrow_criterion(
    col: Any,
    membership: bool,
    expected: Any,
    pa: Any,
    pc: Any,
    value_sets: dict[Any, tuple[Any, bool]],
) -> Any:
    """Return a non-null Arrow bool mask, ``None`` (all true), ``_ALL_FALSE``, or ``_FALLBACK``.

    ``value_sets`` memoizes membership value arrays by column type for one criterion
    over one filter pass, so large ``*_in`` sets are coerced once rather than per batch.
    """
    if membership and not expected:
        return _ALL_FALSE
    col = _normalize_arrow_column(col, pa)
    col_type = col.type
    if not _is_vectorizable_type(col_type, pa):
        return _FALLBACK
    if pa.types.is_null(col_type):
        matches_null = (
            any(opt is None for opt in expected) if membership else expected is None
        )
        return None if matches_null else _ALL_FALSE

    if membership:
        cached = value_sets.get(col_type)
        if cached is None:
            cached = value_sets[col_type] = _membership_value_set(
                expected, col_type, pa
            )
        value_set, match_null = cached
        if value_set is None and not match_null:
            return _ALL_FALSE
        mask: Any = None
        if value_set is not None:
            mask = pc.fill_null(pc.is_in(col, value_set=value_set), False)
        if match_null:
            null_mask = pc.is_null(col)
            mask = null_mask if mask is None else pc.or_(mask, null_mask)
        return mask

    if expected is None:
        return pc.is_null(col)
    ok, coerced = _coerce_arrow_scalar(expected, col_type, pa)
    if not ok:
        return _ALL_FALSE
    return pc.fill_null(pc.equal(col, pa.scalar(coerced, type=col_type)), False)


def _eval_chunk_mask(
    criteria: Sequence[tuple[str, bool, Any]],
    chunk: _ArrowChunk,
    pa: Any,
    pc: Any,
    value_sets: Sequence[dict[Any, tuple[Any, bool]]],
) -> tuple[Any, bool]:
    """AND vectorizable criteria; report whether others need per-record evaluation."""
    combined: Any = None
    needs_rows = False
    for (key, membership, expected), criterion_value_sets in zip(
        criteria, value_sets, strict=True
    ):
        col = chunk.columns[key]
        if col is _MISSING_COLUMN:
            return _ALL_FALSE, False
        if col is _UNSUPPORTED_COLUMN:
            needs_rows = True
            continue
        mask = _eval_arrow_criterion(
            col, membership, expected, pa, pc, criterion_value_sets
        )
        if mask is _ALL_FALSE:
            return _ALL_FALSE, False
        if mask is _FALLBACK:
            needs_rows = True
        elif mask is not None:
            combined = mask if combined is None else pc.and_(combined, mask)
    return combined, needs_rows


def _select_indices_streaming(flt: MetadataFilter, source: RecordSource) -> np.ndarray:
    criteria = flt._flat_criteria()
    keys = sorted({key for key, _membership, _expected in criteria})
    has_predicate = flt._has_predicate()
    value_sets: list[dict[Any, tuple[Any, bool]]] = [{} for _ in criteria]
    parts: list[np.ndarray] = []
    for chunk in _iter_key_chunks(source, keys):
        if isinstance(chunk, _RowsChunk):
            selected = [
                chunk.start + j
                for j, meta in enumerate(chunk.rows)
                if flt.matches(meta)
            ]
            parts.append(np.asarray(selected, dtype=np.int64))
            continue

        import pyarrow as pa
        import pyarrow.compute as pc

        mask, needs_rows = _eval_chunk_mask(criteria, chunk, pa, pc, value_sets)
        if mask is _ALL_FALSE:
            continue
        local = (
            np.arange(chunk.num_rows, dtype=np.int64)
            if mask is None
            else np.flatnonzero(mask.to_numpy(zero_copy_only=False)).astype(np.int64)
        )
        if needs_rows or has_predicate:
            local = np.asarray(
                [
                    j
                    for j in local.tolist()
                    if flt.matches(source.get_record_metadata(chunk.start + j))
                ],
                dtype=np.int64,
            )
        parts.append(local + chunk.start)
    if not parts:
        return np.empty((0,), dtype=np.int64)
    return np.concatenate(parts).astype(np.int64, copy=False)


def _group_values_from_metadata(
    metadata: Mapping[str, Any], keys: Sequence[str]
) -> tuple[Any, ...] | None:
    values: list[Any] = []
    for key in keys:
        found, raw_val = lookup_metadata_key(metadata, key)
        if not found:
            # A missing key never matches, so the record belongs to no group.
            return None
        value = hashable_metadata_value(python_value(raw_val))
        if _is_nan(value):
            # NaN equals nothing, so no filter could select the record.
            return None
        values.append(value)
    return tuple(values)


def _iter_group_rows(
    chunk: _ArrowChunk | _RowsChunk,
    keys: Sequence[str],
    source: RecordSource,
) -> Iterator[tuple[Any, ...] | None]:
    if isinstance(chunk, _RowsChunk):
        for metadata in chunk.rows:
            yield _group_values_from_metadata(metadata, keys)
        return

    columns = [chunk.columns[key] for key in keys]
    if any(col is _MISSING_COLUMN for col in columns):
        return
    import pyarrow as pa

    normalized = [
        col if col is _UNSUPPORTED_COLUMN else _normalize_arrow_column(col, pa)
        for col in columns
    ]
    if any(
        col is _UNSUPPORTED_COLUMN or not _is_vectorizable_type(col.type, pa)
        for col in normalized
    ):
        for j in range(chunk.num_rows):
            yield _group_values_from_metadata(
                source.get_record_metadata(chunk.start + j), keys
            )
        return

    # One Arrow column holds one type, so in-batch dedup never merges True with 1.
    if len(normalized) == 1:
        rows: Iterable[tuple[Any, ...]] = (
            (val,) for val in normalized[0].unique().to_pylist()
        )
    else:
        rows = dict.fromkeys(zip(*(col.to_pylist() for col in normalized), strict=True))
    for row in rows:
        yield None if any(_is_nan(val) for val in row) else row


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

    def _flat_criteria(self) -> list[tuple[str, bool, Any]]:
        """Return every ANDed ``(key, membership, expected)`` criterion in this tree."""
        if self.children:
            return [item for child in self.children for item in child._flat_criteria()]
        if self.criteria is None:
            return []
        return [
            (*_criterion_parts(criterion), expected)
            for criterion, expected in self.criteria.items()
        ]

    def select_indices(self, source: RecordSource) -> np.ndarray:
        """Evaluate this filter over ``source`` metadata and return ``int64`` indices.

        Columnar leaves (``ColumnarMetadataSource``) are scanned batch by batch with
        type-safe PyArrow comparisons, without reading payloads. Predicates, nested
        mapping keys, and unsupported Arrow types fall back to
        ``source.get_record_metadata(index)`` for the rows still selected, as do
        non-columnar sources. Lazily opened handles are released afterwards.
        """
        if not isinstance(source, RecordSource):
            raise TypeError(
                f"select_indices requires a RecordSource; got {type(source).__name__}."
            )
        try:
            return _select_indices_streaming(self, source)
        finally:
            release_source_handles(source)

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

    # Deduplicate with the boolean strictness of ``_scalar_equal`` so ``True`` and ``1``
    # stay separate groups instead of merging under Python equality.
    group_tuples: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    try:
        for chunk in _iter_key_chunks(source, normalized_keys):
            for row_tuple in _iter_group_rows(chunk, normalized_keys, source):
                if row_tuple is None:
                    continue
                strict_key = tuple((isinstance(v, bool), v) for v in row_tuple)
                group_tuples.setdefault(strict_key, row_tuple)
    finally:
        release_source_handles(source)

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
