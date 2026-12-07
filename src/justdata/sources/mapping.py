"""Payload-only schema projection over any ``RecordSource``."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

import numpy as np

from justdata.core.executed_config import canonical_config_sha256
from justdata.core.protocols import (
    ColumnarMetadataSource,
    RecordSource,
    SourceProvenance,
    get_record_keys,
    get_source_provenance,
)
from justdata.sources._types import METADATA_KEY

LABEL_KEY = "label"

# ``drop_unmapped`` value under which builders return their leaf unwrapped.
KeepUnmapped = Literal[False]

_LeafT = TypeVar("_LeafT", bound=RecordSource)


def _validate_columns(columns: Any) -> dict[str, str] | None:
    if columns is None:
        return None
    if not isinstance(columns, Mapping):
        raise TypeError(
            f"columns must be a {{target: source}} mapping; got {type(columns).__name__}."
        )
    normalized: dict[str, str] = {}
    for target, source in columns.items():
        if not isinstance(target, str) or not isinstance(source, str):
            raise TypeError(
                f"columns must map string targets to string sources; got {target!r} -> {source!r}."
            )
        if not target or not source:
            raise ValueError("columns target and source names must be non-empty.")
        if METADATA_KEY in (target, source):
            raise ValueError(
                "columns cannot map 'metadata'; leaf builders own metadata via "
                "metadata_columns."
            )
        normalized[target] = source
    return normalized


def _validate_class_to_index(class_to_index: Any) -> dict[str, int] | None:
    if class_to_index is None:
        return None
    if not isinstance(class_to_index, Mapping):
        raise TypeError(
            f"class_to_index must be a mapping; got {type(class_to_index).__name__}."
        )
    if not class_to_index:
        raise ValueError("class_to_index must not be empty.")
    normalized: dict[str, int] = {}
    for name, index in class_to_index.items():
        if not isinstance(name, str):
            raise TypeError(f"class_to_index keys must be strings; got {name!r}.")
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(
                f"class_to_index[{name!r}] must be an int; got {type(index).__name__}."
            )
        if index < 0:
            raise ValueError(f"class_to_index[{name!r}] must be >= 0; got {index}.")
        normalized[name] = index
    return normalized


@dataclass(frozen=True)
class SchemaProjection:
    """JSON-serializable payload projection: rename columns and map string labels.

    ``columns`` maps target keys to source columns; with ``drop_unmapped=False``
    mapped columns are renamed in place and the rest kept, while
    ``drop_unmapped=True`` keeps only mapped targets (plus ``"metadata"``).
    ``class_to_index`` maps ``sample["label"]`` strings (or 1-D string sequences) to
    ``int64`` indices after renaming.
    """

    columns: Mapping[str, str] | None = None
    class_to_index: Mapping[str, int] | None = None
    drop_unmapped: bool = False
    _sources: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Plain dict copies keep the projection picklable for spawned workers.
        object.__setattr__(self, "columns", _validate_columns(self.columns))
        # Derived once so apply() does not rebuild it per record; outside eq/repr/to_dict.
        object.__setattr__(self, "_sources", frozenset((self.columns or {}).values()))
        object.__setattr__(
            self, "class_to_index", _validate_class_to_index(self.class_to_index)
        )
        if not isinstance(self.drop_unmapped, bool):
            raise TypeError("drop_unmapped must be a bool.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": None
            if self.columns is None
            else dict(sorted(self.columns.items())),
            "class_to_index": None
            if self.class_to_index is None
            else dict(sorted(self.class_to_index.items())),
            "drop_unmapped": self.drop_unmapped,
        }

    def sha256(self) -> str:
        return canonical_config_sha256(self.to_dict())

    def output_keys(self, input_keys: frozenset[str]) -> frozenset[str]:
        """Return the top-level keys produced from records with ``input_keys``."""
        columns = self.columns or {}
        mapped = {target for target, source in columns.items() if source in input_keys}
        if self.drop_unmapped:
            kept = {METADATA_KEY} & input_keys
        else:
            kept = input_keys - self._sources
        return frozenset(kept | mapped)

    def validate_input_keys(self, input_keys: frozenset[str]) -> None:
        columns = self.columns or {}
        missing = sorted(self._sources - input_keys)
        if missing:
            raise ValueError(
                f"Projection source columns {missing} are not emitted by the source "
                f"(available: {sorted(input_keys)})."
            )
        if self.drop_unmapped:
            return
        unmapped = input_keys - self._sources
        collisions = sorted(target for target in columns if target in unmapped)
        if collisions:
            raise ValueError(
                f"Projection targets {collisions} collide with existing unmapped columns; "
                "map those columns too or pass drop_unmapped=True."
            )

    def apply(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        columns = self.columns
        if columns is None:
            out = {} if self.drop_unmapped else dict(sample)
            if self.drop_unmapped and METADATA_KEY in sample:
                out[METADATA_KEY] = sample[METADATA_KEY]
        else:
            sources = self._sources
            if self.drop_unmapped:
                out = (
                    {METADATA_KEY: sample[METADATA_KEY]}
                    if METADATA_KEY in sample
                    else {}
                )
            else:
                out = {k: v for k, v in sample.items() if k not in sources}
            for target, source in columns.items():
                if source not in sample:
                    continue
                if target in out and target not in sources:
                    raise ValueError(
                        f"Projection target {target!r} collides with an existing "
                        "unmapped column."
                    )
                out[target] = sample[source]
        if self.class_to_index is not None and LABEL_KEY in out:
            out[LABEL_KEY] = _map_label(out[LABEL_KEY], self.class_to_index)
        return out


def _lookup_class(name: Any, class_to_index: Mapping[str, int]) -> int:
    if name is None:
        raise ValueError("class_to_index cannot map a None label.")
    if not isinstance(name, str):
        raise TypeError(
            f"class_to_index maps string labels; got {type(name).__name__} {name!r}."
        )
    try:
        return class_to_index[name]
    except KeyError:
        raise ValueError(
            f"Label {name!r} is not in class_to_index ({sorted(class_to_index)})."
        ) from None


def _map_label(value: Any, class_to_index: Mapping[str, int]) -> Any:
    if isinstance(value, str):
        return np.int64(_lookup_class(value, class_to_index))
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.dtype.kind not in {"U", "O"}:
            raise TypeError(
                "class_to_index maps 1-D string arrays; got an array of dtype "
                f"{value.dtype} with shape {value.shape}."
            )
        items: Sequence[Any] = value.tolist()
    elif isinstance(value, (list, tuple)):
        items = value
    elif value is None:
        raise ValueError("class_to_index cannot map a None label.")
    else:
        raise TypeError(
            f"class_to_index maps string labels; got {type(value).__name__} {value!r}."
        )
    return np.ascontiguousarray(
        [_lookup_class(item, class_to_index) for item in items], dtype=np.int64
    ).reshape(-1)


class ProjectedRecordSource:
    """Apply a ``SchemaProjection`` to every record of a child ``RecordSource``.

    Metadata (``get_record_metadata`` and columnar streaming) passes through from the
    child unchanged; only top-level payload keys are renamed, dropped, or mapped.
    """

    def __init__(self, source: RecordSource, projection: SchemaProjection) -> None:
        if not isinstance(source, RecordSource):
            raise TypeError(
                f"project() requires a RecordSource; got {type(source).__name__}. "
                "Wrap Python sequences, Grain sources, or PyTorch datasets with "
                "justdata.sources.wrap(...) first."
            )
        if not isinstance(projection, SchemaProjection):
            raise TypeError("projection must be a SchemaProjection.")
        child_keys = get_record_keys(source)
        if child_keys is not None:
            projection.validate_input_keys(child_keys)
        self._source = source
        self._projection = projection

    @property
    def source(self) -> RecordSource:
        return self._source

    @property
    def projection(self) -> SchemaProjection:
        return self._projection

    def __len__(self) -> int:
        return len(self._source)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._projection.apply(self._source[index])

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        return self._source.get_record_metadata(index)

    def metadata_column_paths(self) -> Mapping[str, tuple[str, ...]] | None:
        if not isinstance(self._source, ColumnarMetadataSource):
            return None
        return self._source.metadata_column_paths()

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[Any]:
        if not isinstance(self._source, ColumnarMetadataSource):
            raise TypeError(
                f"{type(self._source).__name__} does not stream metadata batches."
            )
        return self._source.iter_metadata_batches(columns)

    def child_sources(self) -> tuple[RecordSource, ...]:
        return (self._source,)

    def provenance(self) -> SourceProvenance:
        child = get_source_provenance(self._source)
        if child.digest is None:
            return SourceProvenance("unverified", None)
        return SourceProvenance(
            child.mode,
            canonical_config_sha256(
                {
                    "kind": "projection",
                    "source_digest": child.digest,
                    "projection": self._projection.to_dict(),
                }
            ),
        )

    def source_digest(self) -> str | None:
        return self.provenance().digest

    def record_keys(self) -> frozenset[str] | None:
        child_keys = get_record_keys(self._source)
        if child_keys is None:
            return None
        return self._projection.output_keys(child_keys)

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "projection",
            "num_examples": len(self),
            "provenance": get_source_provenance(self).mode,
            "projection": self._projection.to_dict(),
        }


def project(
    source: RecordSource,
    *,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> ProjectedRecordSource:
    """Rename, prune, or label-map the payload keys of ``source``.

    ``columns`` maps target keys to source columns (validated eagerly against the
    child's ``record_keys()`` when known); ``drop_unmapped=True`` keeps only mapped
    targets plus ``"metadata"``; ``class_to_index`` maps string ``"label"`` values to
    ``int64``. Metadata is never changed.
    """
    return ProjectedRecordSource(
        source,
        SchemaProjection(
            columns=columns, class_to_index=class_to_index, drop_unmapped=drop_unmapped
        ),
    )


def maybe_project(
    leaf: _LeafT,
    *,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> _LeafT | ProjectedRecordSource:
    """Return ``leaf`` unchanged for default kwargs, else ``project(leaf, ...)``."""
    if columns is None and class_to_index is None and drop_unmapped is False:
        return leaf
    return project(
        leaf,
        columns=columns,
        class_to_index=class_to_index,
        drop_unmapped=drop_unmapped,
    )


__all__ = [
    "KeepUnmapped",
    "ProjectedRecordSource",
    "SchemaProjection",
    "maybe_project",
    "project",
]
