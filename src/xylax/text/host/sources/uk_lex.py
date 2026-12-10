"""Local UK-LEX (Zenodo 6355465) release builder over ``xylax.sources.from_manifest``."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import os
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa

from xylax.core.executed_config import canonical_config_sha256
from xylax.core.protocols import (
    ColumnarMetadataSource,
    RecordSource,
    SourceProvenance,
    get_source_provenance,
    release_source_handles,
)
from xylax.core.sources import normalize_record_index
from xylax.sources._types import (
    PathGuard,
    constant_string_column,
    require_bool,
    validate_literal,
)
from xylax.sources.tabular import from_manifest
from xylax.text.schema import LABEL, METADATA, TEXT

UKLexSplit = Literal["train", "val", "test", "all"]
UKLexSubset = Literal["uk_lex69", "uk_lex18"]

UK_LEX_18_LABELS: tuple[str, ...] = (
    "LOCAL GOVERNMENT",
    "HEALTH CARE",
    "EDUCATION",
    "SOCIAL SECURITY",
    "TRANSPORTATION",
    "TAXATION",
    "AGRICULTURE & FOOD",
    "CRIMINAL LAW",
    "CHILDREN",
    "HOUSING",
    "EU",
    "POLITICS",
    "FINANCE",
    "TELECOMMUNICATIONS",
    "PLANNING & DEVELOPMENT",
    "PUBLIC ORDER",
    "IMMIGRATION & CITIZENSHIP",
    "ENVIRONMENT",
)

UK_LEX_69_LABELS: tuple[str, ...] = (
    "AGRICULTURE",
    "AIR TRANSPORT",
    "ANIMAL HEALTH",
    "ANIMALS",
    "ASYLUM",
    "BANKING",
    "BENEFITS",
    "BOATS",
    "BROADCASTING",
    "CANALS",
    "CHILDREN",
    "CITIZENSHIP",
    "COMMUNITY HEALTH SERVICES",
    "COUNCILS",
    "CRIMINAL LAW",
    "CUSTOMS",
    "DEFENCE",
    "DISABLED PERSONS",
    "EDUCATION",
    "ELECTIONS",
    "EMPLOYMENT",
    "ENVIRONMENT",
    "EU",
    "FINANCE",
    "FIRE AND RESCUE SERVICES",
    "FISHERIES",
    "FOOD",
    "HARBOURS",
    "HAZARDOUS SUBSTANCES",
    "HEALTH CARE",
    "HOSPITAL",
    "HOUSING",
    "IMMIGRATION",
    "INCOME SUPPORT",
    "INSURANCE",
    "LAND REGISTRATION",
    "LOCAL GOVERNMENT",
    "LONDON GOVERNMENT",
    "MEDICINES",
    "NHS",
    "PENSIONS",
    "PLANNING",
    "PLANT HEALTH",
    "POLICE",
    "POLITICAL PARTIES",
    "POLLUTION",
    "PORT AUTHORITIES",
    "PUBLIC ORDER",
    "PUBLIC PASSENGER TRANSPORT",
    "RAILWAYS",
    "RATING AND VALUATION",
    "REFERENDUMS",
    "ROAD TRANSPORTATION",
    "ROAD WORKS",
    "SCHOOL",
    "SOCIAL SECURITY",
    "SPEED LIMITS",
    "TAXATION",
    "TAXI AND MINICAB LICENCES",
    "TELECOMMUNICATIONS",
    "TERRORISM",
    "TRAFFIC",
    "TRANSPORT AND WORKS",
    "TRANSPORT FOR DISABLED PEOPLE",
    "UNIVERSITIES",
    "URBAN DEVELOPMENT",
    "VEHICLES",
    "WASTE",
    "WATER",
)

_SUBSET_CONFIG: dict[UKLexSubset, tuple[str, tuple[str, ...]]] = {
    "uk_lex69": ("uk-lex69.jsonl", UK_LEX_69_LABELS),
    "uk_lex18": ("uk-lex18.jsonl", UK_LEX_18_LABELS),
}
_METADATA_KEYS: tuple[str, ...] = (
    "dataset",
    "split",
    "example_id",
    "year",
    "data_type",
)


def _parse_uk_lex_year(raw: Any, *, row_idx: int) -> int:
    if raw is None or isinstance(raw, bool):
        raise ValueError(
            f"UK-LEX record {row_idx} has missing or invalid year: {raw!r}."
        )
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise ValueError(f"UK-LEX record {row_idx} has empty year.")
        try:
            return int(stripped)
        except ValueError as exc:
            raise ValueError(
                f"UK-LEX record {row_idx} has non-integer year {raw!r}."
            ) from exc
    raise ValueError(f"UK-LEX record {row_idx} has non-integer year {raw!r}.")


class _UKLexRecordSource:
    """Compact UK-LEX wrapper streaming metadata and joining ``title``/``body`` lazily."""

    def __init__(
        self,
        source: RecordSource,
        *,
        subset: UKLexSubset,
        split: UKLexSplit,
    ) -> None:
        if not isinstance(source, ColumnarMetadataSource):
            raise TypeError(
                f"Expected ColumnarMetadataSource child; got {type(source).__name__}."
            )
        self._source = source
        self._subset: UKLexSubset = subset
        self._split: UKLexSplit = split

        ids: list[str] = []
        years: list[int] = []
        data_types: list[str] = []
        row_idx = 0
        for batch in source.iter_metadata_batches(("id", "year", "data_type")):
            id_col = batch.column(0).to_pylist()
            year_col = batch.column(1).to_pylist()
            dtype_col = batch.column(2).to_pylist()
            for raw_id, raw_year, raw_dtype in zip(
                id_col, year_col, dtype_col, strict=True
            ):
                if not isinstance(raw_id, str) or not raw_id.strip():
                    raise ValueError(
                        f"UK-LEX record {row_idx} has missing or empty 'id'."
                    )
                if not isinstance(raw_dtype, str) or not raw_dtype.strip():
                    raise ValueError(
                        f"UK-LEX record {row_idx} has missing or empty 'data_type'."
                    )
                ids.append(raw_id)
                years.append(_parse_uk_lex_year(raw_year, row_idx=row_idx))
                data_types.append(raw_dtype)
                row_idx += 1

        self._num_rows = row_idx
        self._meta_table = pa.table(
            {
                "example_id": pa.array(ids, pa.string()),
                "year": pa.array(years, pa.int64()),
                "data_type": pa.array(data_types, pa.string()),
            }
        )
        self._meta_tuple_cache: (
            tuple[tuple[str, ...], tuple[int, ...], tuple[str, ...]] | None
        ) = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_meta_tuple_cache"] = None
        return state

    def _meta_tuples(
        self,
    ) -> tuple[tuple[str, ...], tuple[int, ...], tuple[str, ...]]:
        cache = self._meta_tuple_cache
        if cache is None:
            cache = self._meta_tuple_cache = (
                tuple(self._meta_table.column("example_id").to_pylist()),
                tuple(self._meta_table.column("year").to_pylist()),
                tuple(self._meta_table.column("data_type").to_pylist()),
            )
        return cache

    def __len__(self) -> int:
        return self._num_rows

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx = normalize_record_index(index, self._num_rows)
        ids, years, data_types = self._meta_tuples()
        return {
            "dataset": self._subset,
            "split": self._split,
            "example_id": ids[idx],
            "year": years[idx],
            "data_type": data_types[idx],
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, self._num_rows)
        raw = self._source[idx]
        title = raw.get("title")
        body = raw.get("body")
        if title is not None and not isinstance(title, str):
            raise ValueError(
                f"UK-LEX record {idx} 'title' must be str or None; got {type(title).__name__}."
            )
        if body is not None and not isinstance(body, str):
            raise ValueError(
                f"UK-LEX record {idx} 'body' must be str or None; got {type(body).__name__}."
            )
        parts = [p for p in ((title or "").strip(), (body or "").strip()) if p]
        if not parts:
            raise ValueError(f"UK-LEX record {idx} has empty 'title' and 'body'.")
        return {
            TEXT: "\n\n".join(parts),
            LABEL: raw[LABEL],
            METADATA: self.get_record_metadata(idx),
        }

    def metadata_column_paths(self) -> dict[str, tuple[str, ...]]:
        return {key: (key,) for key in _METADATA_KEYS}

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        requested = list(columns)
        unknown = [name for name in requested if name not in _METADATA_KEYS]
        if unknown:
            raise KeyError(f"Metadata columns {unknown} not found.")
        for batch in self._meta_table.to_batches():
            arrays: list[pa.Array] = []
            for name in requested:
                if name == "dataset":
                    arrays.append(constant_string_column(self._subset, batch.num_rows))
                elif name == "split":
                    arrays.append(constant_string_column(self._split, batch.num_rows))
                else:
                    arrays.append(batch.column(name))
            if arrays:
                yield pa.RecordBatch.from_arrays(arrays, names=requested)
            else:
                yield pa.record_batch({"_": pa.nulls(batch.num_rows)}).select([])

    def record_keys(self) -> frozenset[str]:
        return frozenset({TEXT, LABEL, METADATA})

    def child_sources(self) -> tuple[RecordSource, ...]:
        return (self._source,)

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "uk_lex",
            "subset": self._subset,
            "split": self._split,
            "num_examples": self._num_rows,
        }

    def provenance(self) -> SourceProvenance:
        child = get_source_provenance(self._source)
        if child.digest is None:
            return SourceProvenance("unverified", None)
        return SourceProvenance(
            child.mode,
            canonical_config_sha256(
                {
                    "kind": "uk_lex",
                    "subset": self._subset,
                    "split": self._split,
                    "source_digest": child.digest,
                }
            ),
        )

    def source_digest(self) -> str | None:
        return self.provenance().digest

    def release_handles(self) -> None:
        release_source_handles(self._source)


def _locate_uk_lex_file(root: Path, filename: str, *, allow_symlinks: bool) -> Path:
    guard = PathGuard(root, allow_symlinks=allow_symlinks, allow_external_paths=False)
    search_dirs = (root, root / "uklex_v2.0", root / "uklex_v1.0")
    found: list[Path] = []
    for directory in search_dirs:
        candidate = directory / filename
        if candidate.exists() or candidate.is_symlink():
            resolved = guard.resolve(candidate, column="uk_lex_path")
            assert resolved is not None
            found.append(Path(resolved))
    if len(found) > 1:
        raise ValueError(
            f"Found multiple {filename!r} files under {os.fspath(root)!r}: "
            f"{[os.fspath(p) for p in found]}."
        )
    if not found:
        raise FileNotFoundError(
            f"Could not find {filename!r} under {os.fspath(root)!r} "
            "(searched root, uklex_v2.0/, and uklex_v1.0/). Download the UK-LEX "
            "release from Zenodo record 6355465 first."
        )
    return found[0]


def _normalize_years(years: Sequence[int]) -> list[int]:
    if isinstance(years, (str, bytes)) or not isinstance(years, Sequence):
        raise TypeError("years must be a non-empty sequence of integer years or None.")
    if not years:
        raise ValueError("years must not be empty.")
    parsed: set[int] = set()
    for item in years:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(
                f"years entries must be integers; got {type(item).__name__} ({item!r})."
            )
        parsed.add(item)
    return sorted(parsed)


def from_uk_lex(
    root: str | os.PathLike[str],
    *,
    split: UKLexSplit = "train",
    subset: UKLexSubset = "uk_lex69",
    years: Sequence[int] | None = None,
    allow_symlinks: bool = False,
) -> RecordSource:
    """Load a local UK-LEX (Zenodo 6355465) JSONL release as a random-access ``RecordSource``.

    Delegates JSONL scanning, lazy byte-offset storage (``in_memory="auto"``), split
    filtering on ``data_type``, and canonical 69- or 18-class label mapping to
    ``xylax.sources.from_manifest`` without downloading from Zenodo or putting raw
    statute prose into metadata.
    """
    if split == "dev":
        raise ValueError(
            "Unsupported split 'dev' for from_uk_lex; use split='val' instead "
            "(Zenodo 6355465 uses data_type='val')."
        )
    validate_literal(split, UKLexSplit, name="split")
    validate_literal(subset, UKLexSubset, name="subset")
    require_bool(allow_symlinks, name="allow_symlinks")
    sorted_years = None if years is None else _normalize_years(years)

    root_path = Path(os.fspath(root)).expanduser().absolute()
    if not root_path.is_dir():
        raise FileNotFoundError(
            f"UK-LEX root directory does not exist: {os.fspath(root_path)!r}."
        )
    filename, label_vocab = _SUBSET_CONFIG[subset]
    jsonl_path = _locate_uk_lex_file(root_path, filename, allow_symlinks=allow_symlinks)
    label_to_idx = {label: idx for idx, label in enumerate(label_vocab)}
    manifest_split = None if split == "all" else split
    manifest_split_col = None if split == "all" else "data_type"

    base = from_manifest(
        jsonl_path,
        format="jsonl",
        in_memory="auto",
        split=manifest_split,
        split_column=manifest_split_col,
        allow_symlinks=allow_symlinks,
        dataset_name=subset,
        metadata_columns=("id", "year", "data_type"),
        columns={LABEL: "labels"},
        class_to_index=label_to_idx,
    )
    source: RecordSource = _UKLexRecordSource(base, subset=subset, split=split)
    if sorted_years is not None:
        from xylax.core.engine import IndexedRecordSource
        from xylax.core.filters import filter_by_metadata

        indices, digest = filter_by_metadata(year_in=sorted_years).select_with_digest(
            source
        )
        if len(indices) == 0:
            raise ValueError(
                f"UK-LEX ({subset}, split={split!r}) has no records matching "
                f"years={sorted_years}."
            )
        return IndexedRecordSource(source, indices, pre_filter_digest=digest)
    return source


__all__ = [
    "UKLexSplit",
    "UKLexSubset",
    "UK_LEX_18_LABELS",
    "UK_LEX_69_LABELS",
    "from_uk_lex",
]
