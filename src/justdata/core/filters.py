from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from typing import Any, overload

import numpy as np
import tensorflow as tf

from justdata.core.executed_config import canonical_config_json
from justdata.core.metadata import get_metadata_value, python_value
from justdata.core.protocols import RecordSource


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


def _lookup_metadata_key(metadata: Mapping[str, Any], key: str) -> tuple[bool, Any]:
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
                found, raw_val = _lookup_metadata_key(metadata, key)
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

    def select_indices(self, source: RecordSource) -> np.ndarray:
        """Evaluate this filter over ``source.get_record_metadata(i)`` and return ``int64`` indices."""
        if not isinstance(source, RecordSource):
            raise TypeError(
                f"select_indices requires a RecordSource; got {type(source).__name__}."
            )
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
        payload = canonical_config_json(
            {
                "filter": self.to_dict(),
                "selected_indices_sha256": selected_indices_sha256,
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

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


def _as_option_tensor(value: Any, dtype: tf.DType) -> tf.Tensor:
    if dtype == tf.string and not isinstance(value, (bytes, str)):
        value = str(value)
    return tf.convert_to_tensor(value, dtype=dtype)


def _matches(value: Any, expected: Any, *, membership: bool) -> tf.Tensor:
    value = tf.convert_to_tensor(value)
    if membership:
        options = [_as_option_tensor(item, value.dtype) for item in expected]
        if not options:
            return tf.constant(False)
        return tf.reduce_any(tf.equal(value, tf.stack(options)))
    return tf.equal(value, _as_option_tensor(expected, value.dtype))


def metadata_filter_predicate(**criteria: Any):
    def predicate(sample: dict) -> tf.Tensor:
        checks = []
        for criterion, expected in criteria.items():
            key, membership = _criterion_parts(criterion)
            value = get_metadata_value(sample, key)
            if value is None:
                checks.append(tf.constant(False))
            else:
                checks.append(_matches(value, expected, membership=membership))
        if not checks:
            return tf.constant(True)
        return tf.reduce_all(tf.stack([tf.cast(check, tf.bool) for check in checks]))

    return predicate


@overload
def filter_by_metadata(ds: tf.data.Dataset, /, **criteria: Any) -> tf.data.Dataset: ...


@overload
def filter_by_metadata(**criteria: Any) -> MetadataFilter: ...


def filter_by_metadata(
    ds: tf.data.Dataset | None = None,
    /,
    **criteria: Any,
) -> tf.data.Dataset | MetadataFilter:
    if ds is not None:
        if isinstance(ds, tf.data.Dataset):
            return ds.filter(metadata_filter_predicate(**criteria))
        raise TypeError(
            "filter_by_metadata expects keyword criteria (or a legacy tf.data.Dataset); "
            f"raw callables or {type(ds).__name__} are not supported."
        )
    return MetadataFilter(
        name="filter_by_metadata",
        version="2.0.0",
        criteria=criteria,
    )


def _normalize_group_keys(keys: str | Sequence[str]) -> tuple[str, ...]:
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


def _group_value(sample: dict, keys: tuple[str, ...]) -> Any:
    values = tuple(python_value(get_metadata_value(sample, key)) for key in keys)
    return values[0] if len(values) == 1 else values


def _hashable_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_hashable_value(item) for item in value)
    return value


@overload
def groupby_metadata(
    ds: tf.data.Dataset,
    keys: str | Sequence[str],
) -> dict[Any, tf.data.Dataset]: ...


@overload
def groupby_metadata(
    ds: RecordSource,
    keys: str | Sequence[str],
) -> dict[Any, MetadataFilter]: ...


def groupby_metadata(
    ds: tf.data.Dataset | RecordSource,
    keys: str | Sequence[str],
) -> dict[Any, tf.data.Dataset] | dict[Any, MetadataFilter]:
    normalized_keys = _normalize_group_keys(keys)
    if isinstance(ds, tf.data.Dataset):
        values = []
        seen = set()
        for sample in ds:
            value = _group_value(sample, normalized_keys)
            if value not in seen:
                seen.add(value)
                values.append(value)

        groups: dict[Any, tf.data.Dataset] = {}
        for value in values:
            if len(normalized_keys) == 1:
                criteria = {normalized_keys[0]: value}
            else:
                criteria = dict(zip(normalized_keys, value))
            groups[value] = filter_by_metadata(ds, **criteria)
        return groups

    if not isinstance(ds, RecordSource):
        raise TypeError(
            "groupby_metadata expects a RecordSource (or legacy tf.data.Dataset); "
            f"got {type(ds).__name__}."
        )

    group_tuples: list[tuple[Any, ...]] = []
    seen_tuples: set[tuple[Any, ...]] = set()
    for index in range(len(ds)):
        metadata = ds.get_record_metadata(index)
        raw_values: list[Any] = []
        for key in normalized_keys:
            found, raw_val = _lookup_metadata_key(metadata, key)
            raw_values.append(_hashable_value(python_value(raw_val)) if found else None)
        row_tuple = tuple(raw_values)
        if row_tuple not in seen_tuples:
            seen_tuples.add(row_tuple)
            group_tuples.append(row_tuple)

    filter_groups: dict[Any, MetadataFilter] = {}
    for row_tuple in group_tuples:
        if len(normalized_keys) == 1:
            group_key = row_tuple[0]
            criteria = {normalized_keys[0]: row_tuple[0]}
        else:
            group_key = row_tuple
            criteria = dict(zip(normalized_keys, row_tuple, strict=True))
        filter_groups[group_key] = filter_by_metadata(**criteria)
    return filter_groups


__all__ = [
    "MetadataFilter",
    "filter_by_metadata",
    "groupby_metadata",
    "metadata_filter_predicate",
    "validate_metadata_filter",
]
