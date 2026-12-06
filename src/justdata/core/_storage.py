"""Internal Arrow IPC v2 record storage, atomic publisher, and manifest verifier.

This module is strictly JAX-, SciPy-, Grain-, and TensorFlow-free and self-contained so
that inventory snapshots (``justdata.inventory.v2``) and stage caches
(``justdata.cache.v2``) can layer directly on top without circular imports.

On-disk layout inside a published store directory:

- ``manifest.json``: canonical JSON manifest with schema version, record count, byte
  sizes, SHA-256 digests, fingerprint, ``metadata_columns``, and positional ``columns``
  with ``list[str]`` PyTree paths (preventing delimiter collisions on nested keys).
- ``metadata.arrow``: single-RecordBatch uncompressed Arrow IPC file storing scalar
  leaves of ``sample.get("metadata", {})`` (``large_utf8``, ``bool``, ``int64``,
  ``float64``) for vectorized PyArrow scans and O(1) ``get_record_metadata(idx)``
  lookups without opening ``records.arrow``.
- ``records.arrow``: uncompressed Arrow IPC file (``record_batch_size=256`` by default)
  storing all non-``metadata`` ndarray leaves under positional column names
  ``"col_0"``, ``"col_1"``, ... with Arrow struct type
  ``struct<data: large_binary, shape: list<item: int64>>`` containing C-contiguous
  little-endian raw ndarray bytes.
- Optional caller-supplied extra JSON files (for example ``report.json`` for
  ``justdata.inventory.v2``) staged and published atomically in the same directory.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any
import uuid

from filelock import BaseFileLock, FileLock, Timeout
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from justdata.core.protocols import SourceProvenance
from justdata.core.sources import normalize_record_index

MANIFEST_FILE = "manifest.json"
METADATA_FILE = "metadata.arrow"
RECORDS_FILE = "records.arrow"
LEGACY_RECORDS_FILE = "records.tfrecord"

INVENTORY_SCHEMA_V2 = "justdata.inventory.v2"
CACHE_SCHEMA_V2 = "justdata.cache.v2"
VALID_SCHEMAS_V2 = frozenset({INVENTORY_SCHEMA_V2, CACHE_SCHEMA_V2})
V1_SCHEMAS = frozenset({"justdata.inventory.v1", "justdata.cache.v1"})

DEFAULT_RECORD_BATCH_SIZE = 256

SUPPORTED_ARRAY_DTYPES = frozenset(
    {
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    }
)

_METADATA_INT_DTYPES = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32"}
)
_METADATA_FLOAT_DTYPES = frozenset({"float16", "float32", "float64"})
SUPPORTED_METADATA_DTYPES = frozenset(
    {"string", "bool"} | _METADATA_INT_DTYPES | _METADATA_FLOAT_DTYPES
)

_ARROW_MAGIC_HEADER = b"ARROW1\x00\x00"
_ARROW_MAGIC_FOOTER = b"ARROW1"
_MIN_ARROW_FILE_BYTES = len(_ARROW_MAGIC_HEADER) + 4 + len(_ARROW_MAGIC_FOOTER)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_RESERVED_FILES = frozenset(
    {MANIFEST_FILE, METADATA_FILE, RECORDS_FILE, LEGACY_RECORDS_FILE}
)
_RECORD_COLUMN_TYPE = pa.struct(
    [("data", pa.large_binary()), ("shape", pa.list_(pa.int64()))]
)
_UNCOMPRESSED_IPC_OPTIONS = ipc.IpcWriteOptions(compression=None)
# Rows per zero-copy metadata slice, so filters convert O(batch) rows at a time.
_METADATA_SLICE_ROWS = 65_536


class StorageError(RuntimeError):
    """Structured error raised by Arrow IPC v2 storage operations.

    Error ``code`` values include ``"unsupported_v1_format"``, ``"concurrent_build"``,
    ``"snapshot_exists"``, ``"corrupt_artifact"``, ``"quota_exceeded"``,
    ``"missing_artifact"``, ``"invalid_path"``, and ``"invalid_schema"``.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        path: str | os.PathLike[str] | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.path = os.fspath(path) if path is not None else None
        self.details: dict[str, Any] = dict(details) if details is not None else {}
        super().__init__(message)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _remove_path(target: Path, *, ignore_errors: bool = False) -> None:
    """Remove a directory tree or file/symlink safely."""
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target, ignore_errors=ignore_errors)
    elif ignore_errors:
        try:
            target.unlink()
        except OSError:
            pass
    else:
        target.unlink()


def _normalize_path_segments(
    path: Sequence[str], *, forbid_metadata_root: bool = False
) -> tuple[str, ...]:
    if isinstance(path, (str, bytes)) or not isinstance(path, Sequence) or not path:
        raise StorageError(
            "invalid_schema", "Column path must be a nonempty sequence of strings."
        )
    segments = tuple(path)
    for seg in segments:
        if not isinstance(seg, str) or not seg:
            raise StorageError(
                "invalid_schema",
                f"Column path segments must be nonempty strings, got {seg!r}.",
            )
    if forbid_metadata_root and segments[0] == "metadata":
        raise StorageError(
            "invalid_schema",
            "Non-metadata record column paths must not start with 'metadata'.",
        )
    return segments


def _validate_leaf_paths(paths: Sequence[tuple[str, ...]]) -> None:
    seen: set[tuple[str, ...]] = set()
    prefixes: set[tuple[str, ...]] = set()
    for path in paths:
        if path in seen:
            raise StorageError("invalid_schema", f"Duplicate leaf path: {path!r}.")
        seen.add(path)
        for depth in range(1, len(path)):
            prefixes.add(path[:depth])
    collisions = seen & prefixes
    if collisions:
        collision = sorted(collisions)[0]
        raise StorageError(
            "invalid_schema",
            f"Leaf path {collision!r} collides with a nested subtree.",
        )


def _normalize_metadata_dtype(dtype: str) -> str:
    if not isinstance(dtype, str):
        raise StorageError(
            "invalid_schema", f"Metadata dtype must be a string, got {dtype!r}."
        )
    normalized = "string" if dtype in {"str", "large_utf8"} else dtype
    if normalized not in SUPPORTED_METADATA_DTYPES:
        raise StorageError("invalid_schema", f"Unsupported metadata dtype: {dtype!r}.")
    return normalized


def _normalize_array_dtype(dtype: Any) -> str:
    if isinstance(dtype, np.dtype):
        name = dtype.newbyteorder("=").name
    elif isinstance(dtype, str):
        name = dtype
    else:
        raise StorageError(
            "invalid_schema",
            f"Array dtype must be a string or numpy dtype, got {dtype!r}.",
        )
    if name not in SUPPORTED_ARRAY_DTYPES:
        raise StorageError("invalid_schema", f"Unsupported array dtype: {dtype!r}.")
    return name


def _normalize_shape(shape: Sequence[int | None]) -> tuple[int | None, ...]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise StorageError(
            "invalid_schema", f"Shape must be a sequence, got {shape!r}."
        )
    dims: list[int | None] = []
    for dim in shape:
        if dim is None:
            dims.append(None)
        elif _is_strict_int(dim) and dim >= 0:
            dims.append(int(dim))
        else:
            raise StorageError(
                "invalid_schema",
                f"Shape dimensions must be non-negative integers or None, got {dim!r}.",
            )
    return tuple(dims)


def metadata_arrow_type(dtype: str) -> pa.DataType:
    """Map a logical metadata scalar dtype name to its Arrow IPC type."""
    normalized = _normalize_metadata_dtype(dtype)
    if normalized == "string":
        return pa.large_utf8()
    if normalized == "bool":
        return pa.bool_()
    if normalized in _METADATA_INT_DTYPES:
        return pa.int64()
    if normalized in _METADATA_FLOAT_DTYPES:
        return pa.float64()
    raise StorageError("invalid_schema", f"Unsupported metadata dtype: {dtype!r}.")


def record_column_arrow_type() -> pa.DataType:
    """Return the Arrow struct type used for every column in ``records.arrow``."""
    return _RECORD_COLUMN_TYPE


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize a JSON-compatible object as canonical UTF-8 bytes."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def file_sha256(path: str | os.PathLike[str]) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _is_v1_schema_name(schema: Any) -> bool:
    return isinstance(schema, str) and (
        schema in V1_SCHEMAS
        or (schema.startswith("justdata.") and schema.endswith(".v1"))
    )


def detect_v1_artifact(path: str | os.PathLike[str]) -> str | None:
    """Return a human-readable reason if ``path`` holds a legacy v1 artifact."""
    root = Path(path)
    if root.is_file() and root.name == LEGACY_RECORDS_FILE:
        return f"Legacy v1 TFRecord file is not supported in v2.0: {root}"
    if not root.is_dir():
        return None
    if (root / LEGACY_RECORDS_FILE).exists():
        return (
            f"Legacy v1 {LEGACY_RECORDS_FILE} artifact is not supported in v2.0: {root}"
        )
    manifest_path = root / MANIFEST_FILE
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_bytes())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if isinstance(raw, Mapping) and _is_v1_schema_name(raw.get("schema")):
            return (
                f"Legacy v1 manifest schema {raw['schema']!r} is not supported in v2.0: "
                f"{root}"
            )
    return None


@dataclass(frozen=True)
class ColumnSpec:
    """Manifest descriptor for one ndarray column in ``records.arrow``."""

    id: str
    path: tuple[str, ...]
    dtype: str
    shape: tuple[int | None, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise StorageError(
                "invalid_schema", "ColumnSpec.id must be a nonempty string."
            )
        object.__setattr__(
            self, "path", _normalize_path_segments(self.path, forbid_metadata_root=True)
        )
        object.__setattr__(self, "dtype", _normalize_array_dtype(self.dtype))
        object.__setattr__(self, "shape", _normalize_shape(self.shape))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": list(self.path),
            "dtype": self.dtype,
            "shape": list(self.shape),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ColumnSpec:
        if not isinstance(data, Mapping):
            raise StorageError(
                "corrupt_artifact", "Column entry must be a JSON object."
            )
        required = {"id", "path", "dtype", "shape"}
        if set(data.keys()) != required:
            raise StorageError(
                "corrupt_artifact",
                f"Column entry keys must be {sorted(required)}, got {sorted(data.keys())}.",
            )
        try:
            return cls(
                id=data["id"],
                path=data["path"],
                dtype=data["dtype"],
                shape=data["shape"],
            )
        except StorageError as exc:
            raise StorageError("corrupt_artifact", exc.message) from exc


@dataclass(frozen=True)
class MetadataColumnSpec:
    """Manifest descriptor for one scalar metadata column in ``metadata.arrow``."""

    id: str
    path: tuple[str, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise StorageError(
                "invalid_schema", "MetadataColumnSpec.id must be a nonempty string."
            )
        object.__setattr__(self, "path", _normalize_path_segments(self.path))
        object.__setattr__(self, "dtype", _normalize_metadata_dtype(self.dtype))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": list(self.path),
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetadataColumnSpec:
        if not isinstance(data, Mapping):
            raise StorageError(
                "corrupt_artifact", "Metadata column entry must be a JSON object."
            )
        required = {"id", "path", "dtype"}
        if set(data.keys()) != required:
            raise StorageError(
                "corrupt_artifact",
                f"Metadata column entry keys must be {sorted(required)}, "
                f"got {sorted(data.keys())}.",
            )
        try:
            return cls(id=data["id"], path=data["path"], dtype=data["dtype"])
        except StorageError as exc:
            raise StorageError("corrupt_artifact", exc.message) from exc


@dataclass(frozen=True)
class StoreManifest:
    """Parsed, picklable representation of ``manifest.json``."""

    schema: str
    count: int
    records_bytes: int
    records_sha256: str
    metadata_bytes: int
    metadata_sha256: str
    fingerprint: str
    metadata_columns: tuple[MetadataColumnSpec, ...]
    columns: tuple[ColumnSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "count": self.count,
            "records_bytes": self.records_bytes,
            "records_sha256": self.records_sha256,
            "metadata_bytes": self.metadata_bytes,
            "metadata_sha256": self.metadata_sha256,
            "fingerprint": self.fingerprint,
            "metadata_columns": [col.to_dict() for col in self.metadata_columns],
            "columns": [col.to_dict() for col in self.columns],
        }

    @classmethod
    def from_dict(
        cls,
        data: Any,
        *,
        path: str | os.PathLike[str] | None = None,
    ) -> StoreManifest:
        if not isinstance(data, Mapping):
            raise StorageError(
                "corrupt_artifact", "Manifest root must be a JSON object.", path=path
            )
        # Check legacy v1 schema before validating v2 key sets.
        schema = data.get("schema")
        if _is_v1_schema_name(schema):
            raise StorageError(
                "unsupported_v1_format",
                f"Legacy v1 manifest schema {schema!r} is not supported in v2.0.",
                path=path,
            )
        expected_keys = {
            "schema",
            "count",
            "records_bytes",
            "records_sha256",
            "metadata_bytes",
            "metadata_sha256",
            "fingerprint",
            "metadata_columns",
            "columns",
        }
        if set(data.keys()) != expected_keys:
            raise StorageError(
                "corrupt_artifact",
                f"Manifest keys mismatch: expected {sorted(expected_keys)}, "
                f"got {sorted(data.keys())}.",
                path=path,
            )
        if not isinstance(schema, str) or schema not in VALID_SCHEMAS_V2:
            raise StorageError(
                "corrupt_artifact",
                f"Unsupported manifest schema: {schema!r}.",
                path=path,
            )
        count = data["count"]
        records_bytes = data["records_bytes"]
        metadata_bytes = data["metadata_bytes"]
        for field_name, value in (
            ("count", count),
            ("records_bytes", records_bytes),
            ("metadata_bytes", metadata_bytes),
        ):
            if not _is_strict_int(value) or value < 0:
                raise StorageError(
                    "corrupt_artifact",
                    f"Manifest field {field_name!r} must be a non-negative integer.",
                    path=path,
                )
        records_sha256 = data["records_sha256"]
        metadata_sha256 = data["metadata_sha256"]
        for field_name, digest in (
            ("records_sha256", records_sha256),
            ("metadata_sha256", metadata_sha256),
        ):
            if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
                raise StorageError(
                    "corrupt_artifact",
                    f"Manifest field {field_name!r} must be a 64-char lowercase SHA-256 hex digest.",
                    path=path,
                )
        fingerprint = data["fingerprint"]
        if not isinstance(fingerprint, str):
            raise StorageError(
                "corrupt_artifact",
                "Manifest field 'fingerprint' must be a string.",
                path=path,
            )
        raw_columns = data["columns"]
        raw_meta_columns = data["metadata_columns"]
        if not isinstance(raw_columns, list) or not isinstance(raw_meta_columns, list):
            raise StorageError(
                "corrupt_artifact",
                "Manifest 'columns' and 'metadata_columns' must be lists.",
                path=path,
            )
        columns = tuple(ColumnSpec.from_dict(entry) for entry in raw_columns)
        for index, col in enumerate(columns):
            expected_id = f"col_{index}"
            if col.id != expected_id:
                raise StorageError(
                    "corrupt_artifact",
                    f"Record column {index} must have id {expected_id!r}, got {col.id!r}.",
                    path=path,
                )
        try:
            _validate_leaf_paths([col.path for col in columns])
        except StorageError as exc:
            raise StorageError("corrupt_artifact", exc.message, path=path) from exc

        metadata_columns = tuple(
            MetadataColumnSpec.from_dict(entry) for entry in raw_meta_columns
        )
        meta_ids = [col.id for col in metadata_columns]
        if len(meta_ids) != len(set(meta_ids)):
            raise StorageError(
                "corrupt_artifact",
                "Duplicate column IDs in manifest 'metadata_columns'.",
                path=path,
            )
        try:
            _validate_leaf_paths([col.path for col in metadata_columns])
        except StorageError as exc:
            raise StorageError("corrupt_artifact", exc.message, path=path) from exc

        return cls(
            schema=schema,
            count=count,
            records_bytes=records_bytes,
            records_sha256=records_sha256,
            metadata_bytes=metadata_bytes,
            metadata_sha256=metadata_sha256,
            fingerprint=fingerprint,
            metadata_columns=metadata_columns,
            columns=columns,
        )


@dataclass(frozen=True)
class StagedRecordsSummary:
    """Exact on-disk statistics for staged ``records.arrow`` and ``metadata.arrow``."""

    count: int
    records_bytes: int
    records_sha256: str
    metadata_bytes: int
    metadata_sha256: str
    columns: tuple[ColumnSpec, ...]
    metadata_columns: tuple[MetadataColumnSpec, ...]

    @property
    def total_bytes(self) -> int:
        return self.records_bytes + self.metadata_bytes


def _assign_metadata_column_specs(
    items: Sequence[tuple[tuple[str, ...], str]],
) -> tuple[MetadataColumnSpec, ...]:
    """Assign deterministic, collision-free Arrow column IDs for metadata leaves.

    Single-segment metadata keys (such as ``"example_id"`` or ``"device"``) retain their
    exact key name in ``metadata.arrow`` for direct vectorized PyArrow scans. Nested
    metadata paths (length > 1) receive synthetic IDs that never collide with flat keys.
    """
    sorted_items = sorted(items, key=lambda pair: pair[0])
    _validate_leaf_paths([path for path, _ in sorted_items])
    used_ids: set[str] = {path[0] for path, _ in sorted_items if len(path) == 1}
    specs: list[MetadataColumnSpec] = []
    nested_counter = 0
    for path, dtype in sorted_items:
        if len(path) == 1:
            col_id = path[0]
        else:
            while True:
                candidate = f"__meta_{nested_counter}"
                nested_counter += 1
                if candidate not in used_ids:
                    col_id = candidate
                    used_ids.add(col_id)
                    break
        specs.append(MetadataColumnSpec(id=col_id, path=path, dtype=dtype))
    return tuple(specs)


def _extract_leaves_from_mapping_or_schema(
    node: Any, prefix: tuple[str, ...]
) -> list[tuple[tuple[str, ...], tuple[int | None, ...], str]]:
    """Walk a duck-typed BatchSchema or nested mapping of ArraySpec-like leaves."""
    if hasattr(node, "fields") and isinstance(node.fields, Mapping):
        mapping: Mapping[str, Any] = node.fields
    elif isinstance(node, Mapping):
        mapping = node
    else:
        raise StorageError(
            "invalid_schema",
            f"Expected a mapping or schema container at {prefix!r}, got {type(node).__name__}.",
        )
    if not mapping:
        # An empty metadata dict is allowed and yields zero metadata leaves.
        if prefix == ("metadata",):
            return []
        raise StorageError(
            "invalid_schema",
            f"Schema container at {prefix!r} must not be empty.",
        )
    leaves: list[tuple[tuple[str, ...], tuple[int | None, ...], str]] = []
    for key in sorted(mapping):
        if not isinstance(key, str) or not key:
            raise StorageError(
                "invalid_schema", f"Schema keys must be nonempty strings, got {key!r}."
            )
        child = mapping[key]
        child_path = (*prefix, key)
        if hasattr(child, "fields") and isinstance(child.fields, Mapping):
            leaves.extend(_extract_leaves_from_mapping_or_schema(child, child_path))
        elif hasattr(child, "dtype") and hasattr(child, "shape"):
            shape = _normalize_shape(child.shape)
            dtype = child.dtype
            if not isinstance(dtype, str):
                dtype = _normalize_array_dtype(dtype)
            leaves.append((child_path, shape, dtype))
        elif isinstance(child, Mapping):
            leaves.extend(_extract_leaves_from_mapping_or_schema(child, child_path))
        else:
            raise StorageError(
                "invalid_schema",
                f"Unsupported schema leaf at {child_path!r}: {child!r}.",
            )
    return leaves


def extract_specs_from_schema(
    schema_spec: Any,
) -> tuple[tuple[ColumnSpec, ...], tuple[MetadataColumnSpec, ...]]:
    """Extract canonical ``(columns, metadata_columns)`` from a duck-typed schema.

    Accepts a ``BatchSchema``-like object (exposing ``.to_leaves()`` or ``.fields``) or
    a nested mapping whose leaves expose ``.shape`` and ``.dtype`` attributes.
    """
    raw_leaves: list[tuple[tuple[str, ...], tuple[int | None, ...], str]] = []
    if hasattr(schema_spec, "to_leaves") and callable(schema_spec.to_leaves):
        for raw_path, leaf_spec in schema_spec.to_leaves():
            path = _normalize_path_segments(raw_path)
            if not (hasattr(leaf_spec, "dtype") and hasattr(leaf_spec, "shape")):
                raise StorageError(
                    "invalid_schema",
                    f"Schema leaf at {path!r} must expose .dtype and .shape attributes.",
                )
            raw_leaves.append(
                (path, _normalize_shape(leaf_spec.shape), leaf_spec.dtype)
            )
    else:
        raw_leaves = _extract_leaves_from_mapping_or_schema(schema_spec, ())

    record_items: list[tuple[tuple[str, ...], str, tuple[int | None, ...]]] = []
    meta_items: list[tuple[tuple[str, ...], str]] = []
    for path, shape, dtype in raw_leaves:
        if path[0] == "metadata":
            if len(path) < 2:
                raise StorageError(
                    "invalid_schema",
                    "Top-level 'metadata' must be a nested mapping of scalar leaves.",
                )
            if shape != ():
                raise StorageError(
                    "invalid_schema",
                    f"Metadata leaf {path!r} must be scalar (shape=()), got {shape!r}.",
                )
            meta_items.append((path[1:], _normalize_metadata_dtype(dtype)))
        else:
            record_items.append((path, _normalize_array_dtype(dtype), shape))

    record_items.sort(key=lambda item: item[0])
    _validate_leaf_paths([item[0] for item in record_items])
    columns = tuple(
        ColumnSpec(id=f"col_{idx}", path=path, dtype=dtype, shape=shape)
        for idx, (path, dtype, shape) in enumerate(record_items)
    )
    metadata_columns = _assign_metadata_column_specs(meta_items)
    return columns, metadata_columns


def _normalize_explicit_columns(
    columns: Sequence[ColumnSpec | Mapping[str, Any] | tuple[Any, ...]],
) -> tuple[ColumnSpec, ...]:
    has_explicit_ids: list[bool] = []
    parsed: list[tuple[str | None, tuple[str, ...], str, tuple[int | None, ...]]] = []
    for entry in columns:
        if isinstance(entry, ColumnSpec):
            has_explicit_ids.append(True)
            parsed.append((entry.id, entry.path, entry.dtype, entry.shape))
        elif isinstance(entry, Mapping):
            col_id = entry.get("id")
            if col_id is not None and (not isinstance(col_id, str) or not col_id):
                raise StorageError(
                    "invalid_schema",
                    f"Column id must be a nonempty string, got {col_id!r}.",
                )
            if "path" not in entry or "dtype" not in entry or "shape" not in entry:
                raise StorageError(
                    "invalid_schema",
                    "Column mapping must contain 'path', 'dtype', and 'shape'.",
                )
            has_explicit_ids.append(col_id is not None)
            parsed.append(
                (
                    col_id,
                    _normalize_path_segments(entry["path"], forbid_metadata_root=True),
                    _normalize_array_dtype(entry["dtype"]),
                    _normalize_shape(entry["shape"]),
                )
            )
        elif isinstance(entry, tuple) and len(entry) == 3:
            raw_path, raw_dtype, raw_shape = entry
            has_explicit_ids.append(False)
            parsed.append(
                (
                    None,
                    _normalize_path_segments(raw_path, forbid_metadata_root=True),
                    _normalize_array_dtype(raw_dtype),
                    _normalize_shape(raw_shape),
                )
            )
        else:
            raise StorageError(
                "invalid_schema",
                f"Unsupported column spec entry: {entry!r}.",
            )

    if any(has_explicit_ids) and not all(has_explicit_ids):
        raise StorageError(
            "invalid_schema",
            "Either all columns must supply explicit positional IDs or none.",
        )
    if all(has_explicit_ids) and parsed:
        result = tuple(
            ColumnSpec(id=col_id or "", path=path, dtype=dtype, shape=shape)
            for col_id, path, dtype, shape in parsed
        )
        for idx, col in enumerate(result):
            if col.id != f"col_{idx}":
                raise StorageError(
                    "invalid_schema",
                    f"Explicit column {idx} must have id 'col_{idx}', got {col.id!r}.",
                )
    else:
        parsed.sort(key=lambda item: item[1])
        result = tuple(
            ColumnSpec(id=f"col_{idx}", path=path, dtype=dtype, shape=shape)
            for idx, (_, path, dtype, shape) in enumerate(parsed)
        )
    _validate_leaf_paths([col.path for col in result])
    return result


def _normalize_explicit_metadata_columns(
    metadata_columns: Sequence[
        MetadataColumnSpec | Mapping[str, Any] | tuple[Any, ...]
    ],
) -> tuple[MetadataColumnSpec, ...]:
    has_explicit_ids: list[bool] = []
    parsed: list[tuple[str | None, tuple[str, ...], str]] = []
    for entry in metadata_columns:
        if isinstance(entry, MetadataColumnSpec):
            has_explicit_ids.append(True)
            parsed.append((entry.id, entry.path, entry.dtype))
        elif isinstance(entry, Mapping):
            col_id = entry.get("id")
            if col_id is not None and (not isinstance(col_id, str) or not col_id):
                raise StorageError(
                    "invalid_schema",
                    f"Metadata column id must be a nonempty string, got {col_id!r}.",
                )
            if "path" not in entry or "dtype" not in entry:
                raise StorageError(
                    "invalid_schema",
                    "Metadata column mapping must contain 'path' and 'dtype'.",
                )
            has_explicit_ids.append(col_id is not None)
            parsed.append(
                (
                    col_id,
                    _normalize_path_segments(entry["path"]),
                    _normalize_metadata_dtype(entry["dtype"]),
                )
            )
        elif isinstance(entry, tuple) and len(entry) == 2:
            raw_path, raw_dtype = entry
            has_explicit_ids.append(False)
            parsed.append(
                (
                    None,
                    _normalize_path_segments(raw_path),
                    _normalize_metadata_dtype(raw_dtype),
                )
            )
        else:
            raise StorageError(
                "invalid_schema",
                f"Unsupported metadata column spec entry: {entry!r}.",
            )

    if any(has_explicit_ids) and not all(has_explicit_ids):
        raise StorageError(
            "invalid_schema",
            "Either all metadata columns must supply explicit IDs or none.",
        )
    if all(has_explicit_ids) and parsed:
        result = tuple(
            MetadataColumnSpec(id=col_id or "", path=path, dtype=dtype)
            for col_id, path, dtype in parsed
        )
        ids = [col.id for col in result]
        if len(ids) != len(set(ids)):
            raise StorageError("invalid_schema", "Duplicate metadata column IDs.")
        _validate_leaf_paths([col.path for col in result])
        return result
    return _assign_metadata_column_specs([(path, dtype) for _, path, dtype in parsed])


def _flatten_record_leaves(
    mapping: Mapping[str, Any],
    prefix: tuple[str, ...],
    out: dict[tuple[str, ...], np.ndarray],
) -> None:
    if not mapping and prefix:
        raise StorageError(
            "invalid_schema", f"Nested record mapping at {prefix!r} must not be empty."
        )
    for key, value in mapping.items():
        if not isinstance(key, str) or not key:
            raise StorageError(
                "invalid_schema", f"Record keys must be nonempty strings, got {key!r}."
            )
        if not prefix and key == "metadata":
            continue
        path = (*prefix, key)
        if isinstance(value, Mapping):
            _flatten_record_leaves(value, path, out)
        else:
            arr = np.asarray(value)
            dtype_name = arr.dtype.newbyteorder("=").name
            if dtype_name not in SUPPORTED_ARRAY_DTYPES:
                raise StorageError(
                    "invalid_schema",
                    f"Unsupported array dtype {arr.dtype!r} at leaf {path!r}.",
                )
            out[path] = arr


def _coerce_metadata_scalar(
    value: Any, path: tuple[str, ...]
) -> tuple[str | None, Any]:
    """Normalize a metadata scalar leaf to ``(inferred_dtype, python_scalar)``."""
    if value is None:
        return None, None
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise StorageError(
                "invalid_schema",
                f"Metadata leaf {path!r} must be a scalar, got ndarray with shape {value.shape}.",
            )
        value = value.item()
        if value is None:
            return None, None
    if isinstance(value, (bool, np.bool_)):
        return "bool", bool(value)
    if isinstance(value, (str, np.str_)):
        return "string", str(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv < _INT64_MIN or iv > _INT64_MAX:
            raise StorageError(
                "invalid_schema",
                f"Metadata integer at {path!r} exceeds signed int64 bounds: {iv}.",
            )
        return "int64", iv
    if isinstance(value, (float, np.floating)):
        return "float64", float(value)
    raise StorageError(
        "invalid_schema",
        f"Unsupported metadata value at {path!r}: {type(value).__name__}.",
    )


def _flatten_metadata_leaves(
    mapping: Mapping[str, Any],
    prefix: tuple[str, ...],
    out: dict[tuple[str, ...], tuple[str | None, Any]],
) -> None:
    for key, value in mapping.items():
        if not isinstance(key, str) or not key:
            raise StorageError(
                "invalid_schema",
                f"Metadata keys must be nonempty strings, got {key!r}.",
            )
        path = (*prefix, key)
        if isinstance(value, Mapping):
            if value:
                _flatten_metadata_leaves(value, path, out)
        else:
            out[path] = _coerce_metadata_scalar(value, path)


def _validate_metadata_value_for_dtype(
    dtype: str, inferred: str | None, value: Any, path: tuple[str, ...]
) -> Any:
    if value is None:
        return None
    if dtype == "string":
        if inferred != "string":
            raise StorageError(
                "invalid_schema",
                f"Metadata leaf {path!r} expects string, got {type(value).__name__}.",
            )
        return value
    if dtype == "bool":
        if inferred != "bool":
            raise StorageError(
                "invalid_schema",
                f"Metadata leaf {path!r} expects bool, got {type(value).__name__}.",
            )
        return value
    if dtype in _METADATA_INT_DTYPES:
        if inferred != "int64":
            raise StorageError(
                "invalid_schema",
                f"Metadata leaf {path!r} expects integer ({dtype}), got {type(value).__name__}.",
            )
        info = np.iinfo(dtype)
        if value < int(info.min) or value > int(info.max):
            raise StorageError(
                "invalid_schema",
                f"Metadata leaf {path!r} value {value} out of range for {dtype}.",
            )
        return value
    if dtype in _METADATA_FLOAT_DTYPES:
        if inferred not in {"float64", "int64"}:
            raise StorageError(
                "invalid_schema",
                f"Metadata leaf {path!r} expects float ({dtype}), got {type(value).__name__}.",
            )
        return float(value)
    raise StorageError("invalid_schema", f"Unsupported metadata dtype: {dtype!r}.")


def _estimate_metadata_value_bytes(value: Any) -> int:
    if value is None:
        return 1
    if isinstance(value, bool):
        return 1
    if isinstance(value, str):
        # UTF-8 payload plus 8-byte large_utf8 offset entry.
        return len(value.encode("utf-8")) + 8
    return 8


def _encode_ndarray_little_endian(
    arr: np.ndarray, expected_dtype: str
) -> tuple[bytes, list[int]]:
    actual_canonical = arr.dtype.newbyteorder("=").name
    if actual_canonical != expected_dtype:
        raise StorageError(
            "invalid_schema",
            f"Expected array dtype {expected_dtype!r}, got {actual_canonical!r}.",
        )
    shape = [int(dim) for dim in arr.shape]
    le_dtype = arr.dtype.newbyteorder("<")
    # Capture shape above before ascontiguousarray, which promotes 0-d arrays to 1-d.
    raw_bytes = np.ascontiguousarray(arr).astype(le_dtype, copy=False).tobytes()
    return raw_bytes, shape


def _set_nested(root: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    node = root
    for segment in path[:-1]:
        child = node.get(segment)
        if child is None:
            child = {}
            node[segment] = child
        node = child
    node[path[-1]] = value


def _validate_extra_json_filename(filename: str) -> str:
    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
        or filename in {".", ".."}
    ):
        raise StorageError(
            "invalid_path",
            f"Extra JSON filename must be a plain relative filename, got {filename!r}.",
        )
    if not filename.endswith(".json"):
        raise StorageError(
            "invalid_path",
            f"Extra staged files must end with '.json', got {filename!r}.",
        )
    if filename in _RESERVED_FILES:
        raise StorageError(
            "invalid_path",
            f"Cannot overwrite reserved storage file {filename!r}.",
        )
    return filename


def _expected_records_arrow_schema(columns: Sequence[ColumnSpec]) -> pa.Schema:
    return pa.schema([(col.id, _RECORD_COLUMN_TYPE) for col in columns])


def _expected_metadata_arrow_schema(
    metadata_columns: Sequence[MetadataColumnSpec],
) -> pa.Schema:
    return pa.schema(
        [(col.id, metadata_arrow_type(col.dtype)) for col in metadata_columns]
    )


def _check_arrow_magic(file_path: Path) -> None:
    try:
        with file_path.open("rb") as handle:
            head = handle.read(len(_ARROW_MAGIC_HEADER))
            if head != _ARROW_MAGIC_HEADER:
                raise StorageError(
                    "corrupt_artifact",
                    f"Invalid Arrow IPC header magic in {file_path.name}.",
                    path=file_path,
                )
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            if size < _MIN_ARROW_FILE_BYTES:
                raise StorageError(
                    "corrupt_artifact",
                    f"Truncated Arrow IPC file {file_path.name} ({size} bytes).",
                    path=file_path,
                )
            handle.seek(-len(_ARROW_MAGIC_FOOTER), os.SEEK_END)
            tail = handle.read(len(_ARROW_MAGIC_FOOTER))
            if tail != _ARROW_MAGIC_FOOTER:
                raise StorageError(
                    "corrupt_artifact",
                    f"Invalid Arrow IPC footer magic in {file_path.name}.",
                    path=file_path,
                )
    except OSError as exc:
        raise StorageError(
            "corrupt_artifact",
            f"Failed reading Arrow IPC magic in {file_path.name}: {exc}",
            path=file_path,
        ) from exc


def _schemas_match(actual: pa.Schema, expected: pa.Schema) -> bool:
    if len(actual) != len(expected):
        return False
    for actual_field, expected_field in zip(actual, expected, strict=True):
        if actual_field.name != expected_field.name:
            return False
        if actual_field.type != expected_field.type:
            return False
    return True


def _validate_arrow_files(
    root: Path,
    manifest: StoreManifest,
    *,
    full_batch_check: bool,
) -> None:
    records_path = root / RECORDS_FILE
    metadata_path = root / METADATA_FILE

    _check_arrow_magic(metadata_path)
    _check_arrow_magic(records_path)

    expected_meta_schema = _expected_metadata_arrow_schema(manifest.metadata_columns)
    try:
        with pa.OSFile(os.fspath(metadata_path), "rb") as meta_src:
            meta_reader = ipc.open_file(meta_src)
            if not _schemas_match(meta_reader.schema, expected_meta_schema):
                raise StorageError(
                    "corrupt_artifact",
                    "metadata.arrow schema does not match manifest.json.",
                    path=metadata_path,
                )
            if meta_reader.num_record_batches != 1:
                raise StorageError(
                    "corrupt_artifact",
                    f"metadata.arrow must contain exactly 1 RecordBatch, found "
                    f"{meta_reader.num_record_batches}.",
                    path=metadata_path,
                )
            meta_batch = meta_reader.get_batch(0)
            expected_meta_rows = manifest.count if manifest.metadata_columns else 0
            if meta_batch.num_rows != expected_meta_rows:
                raise StorageError(
                    "corrupt_artifact",
                    f"metadata.arrow row count {meta_batch.num_rows} does not match "
                    f"expected {expected_meta_rows}.",
                    path=metadata_path,
                )
    except StorageError:
        raise
    except (pa.ArrowException, OSError, ValueError) as exc:
        raise StorageError(
            "corrupt_artifact",
            f"Corrupt metadata.arrow IPC file: {exc}",
            path=metadata_path,
        ) from exc

    expected_rec_schema = _expected_records_arrow_schema(manifest.columns)
    try:
        with pa.OSFile(os.fspath(records_path), "rb") as rec_src:
            rec_reader = ipc.open_file(rec_src)
            if not _schemas_match(rec_reader.schema, expected_rec_schema):
                raise StorageError(
                    "corrupt_artifact",
                    "records.arrow schema does not match manifest.json.",
                    path=records_path,
                )
            num_batches = rec_reader.num_record_batches
            if manifest.count == 0 or not manifest.columns:
                if num_batches != 0:
                    total_rows = sum(
                        rec_reader.get_batch(i).num_rows for i in range(num_batches)
                    )
                    if total_rows != 0:
                        raise StorageError(
                            "corrupt_artifact",
                            f"Expected 0 rows in records.arrow, found {total_rows}.",
                            path=records_path,
                        )
            else:
                if num_batches < 1:
                    raise StorageError(
                        "corrupt_artifact",
                        f"records.arrow has 0 RecordBatches for count={manifest.count}.",
                        path=records_path,
                    )
                first_rows = rec_reader.get_batch(0).num_rows
                if first_rows <= 0:
                    raise StorageError(
                        "corrupt_artifact",
                        "records.arrow first RecordBatch is empty.",
                        path=records_path,
                    )
                if full_batch_check:
                    for batch_idx in range(1, num_batches - 1):
                        rows = rec_reader.get_batch(batch_idx).num_rows
                        if rows != first_rows:
                            raise StorageError(
                                "corrupt_artifact",
                                f"records.arrow non-final batch {batch_idx} has {rows} "
                                f"rows, expected {first_rows}.",
                                path=records_path,
                            )
                last_rows = (
                    first_rows
                    if num_batches == 1
                    else rec_reader.get_batch(num_batches - 1).num_rows
                )
                if last_rows <= 0 or last_rows > first_rows:
                    raise StorageError(
                        "corrupt_artifact",
                        f"records.arrow final batch has invalid row count {last_rows}.",
                        path=records_path,
                    )
                total_rows = (num_batches - 1) * first_rows + last_rows
                if total_rows != manifest.count:
                    raise StorageError(
                        "corrupt_artifact",
                        f"records.arrow row count {total_rows} != manifest count "
                        f"{manifest.count}.",
                        path=records_path,
                    )
    except StorageError:
        raise
    except (pa.ArrowException, OSError, ValueError) as exc:
        raise StorageError(
            "corrupt_artifact",
            f"Corrupt records.arrow IPC file: {exc}",
            path=records_path,
        ) from exc


def verify_store(
    path: str | os.PathLike[str],
    *,
    expected_schema: str | None = None,
    verify_sha256: bool = True,
) -> StoreManifest:
    """Validate an Arrow IPC v2 store directory in the main process.

    - ``verify_sha256=True`` verifies manifest structure, file byte sizes, full SHA-256
      digests of ``records.arrow`` and ``metadata.arrow``, Arrow IPC magic/footers,
      Arrow schemas, and every RecordBatch row count (for ``open_inventory`` and
      ``inspect_cache``).
    - ``verify_sha256=False`` verifies manifest structure, file byte sizes, Arrow IPC
      magic/footers, Arrow schemas, and O(1) boundary RecordBatch counts without
      re-hashing file payloads (for fast ``CachePolicy`` opens).
    """
    if expected_schema is not None and expected_schema not in VALID_SCHEMAS_V2:
        raise ValueError(f"Unknown expected v2 schema: {expected_schema!r}.")

    root = Path(path).absolute()
    if root.is_file() and root.name == LEGACY_RECORDS_FILE:
        raise StorageError(
            "unsupported_v1_format",
            f"Legacy v1 TFRecord file is not supported in v2.0: {root}",
            path=root,
        )
    if not root.exists():
        raise StorageError(
            "missing_artifact",
            f"Artifact directory does not exist: {root}",
            path=root,
        )
    if not root.is_dir():
        raise StorageError(
            "corrupt_artifact",
            f"Artifact path is not a directory: {root}",
            path=root,
        )

    v1_reason = detect_v1_artifact(root)
    if v1_reason is not None:
        raise StorageError("unsupported_v1_format", v1_reason, path=root)

    manifest_path = root / MANIFEST_FILE
    if not manifest_path.is_file():
        raise StorageError(
            "corrupt_artifact",
            f"Missing {MANIFEST_FILE} in artifact directory: {root}",
            path=root,
        )
    try:
        raw_manifest = json.loads(manifest_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StorageError(
            "corrupt_artifact",
            f"Unreadable {MANIFEST_FILE}: {exc}",
            path=manifest_path,
        ) from exc

    manifest = StoreManifest.from_dict(raw_manifest, path=root)
    if expected_schema is not None and manifest.schema != expected_schema:
        raise StorageError(
            "corrupt_artifact",
            f"Expected store schema {expected_schema!r}, found {manifest.schema!r}.",
            path=root,
        )

    records_path = root / RECORDS_FILE
    metadata_path = root / METADATA_FILE
    for file_path, expected_bytes, label in (
        (records_path, manifest.records_bytes, RECORDS_FILE),
        (metadata_path, manifest.metadata_bytes, METADATA_FILE),
    ):
        if not file_path.is_file():
            raise StorageError(
                "corrupt_artifact",
                f"Missing {label} in artifact directory.",
                path=file_path,
            )
        try:
            actual_bytes = file_path.stat().st_size
        except OSError as exc:
            raise StorageError(
                "corrupt_artifact", f"Cannot stat {label}: {exc}", path=file_path
            ) from exc
        if actual_bytes != expected_bytes:
            raise StorageError(
                "corrupt_artifact",
                f"{label} size mismatch: expected {expected_bytes} bytes, found "
                f"{actual_bytes}.",
                path=file_path,
                details={
                    "expected_bytes": expected_bytes,
                    "actual_bytes": actual_bytes,
                },
            )

    if verify_sha256:
        for file_path, expected_digest, label in (
            (records_path, manifest.records_sha256, RECORDS_FILE),
            (metadata_path, manifest.metadata_sha256, METADATA_FILE),
        ):
            try:
                actual_digest = file_sha256(file_path)
            except OSError as exc:
                raise StorageError(
                    "corrupt_artifact", f"Failed hashing {label}: {exc}", path=file_path
                ) from exc
            if actual_digest != expected_digest:
                raise StorageError(
                    "corrupt_artifact",
                    f"{label} SHA-256 mismatch: expected {expected_digest}, "
                    f"found {actual_digest}.",
                    path=file_path,
                    details={
                        "expected_sha256": expected_digest,
                        "actual_sha256": actual_digest,
                    },
                )

    _validate_arrow_files(root, manifest, full_batch_check=verify_sha256)
    return manifest


class ArrowRecordWriter:
    """Streaming, lock-protected, atomic writer for Arrow IPC v2 stores.

    Builds artifacts inside a sibling temp directory ``.<name>.tmp.<pid>`` under a
    non-blocking ``FileLock(f"{path}.lock", timeout=0)`` and publishes atomically via
    ``os.replace`` so in-place mutation of live stores never occurs.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        schema: str,
        fingerprint: str = "",
        schema_spec: Any = None,
        columns: Sequence[ColumnSpec | Mapping[str, Any] | tuple[Any, ...]]
        | None = None,
        metadata_columns: Sequence[
            MetadataColumnSpec | Mapping[str, Any] | tuple[Any, ...]
        ]
        | None = None,
        record_batch_size: int = DEFAULT_RECORD_BATCH_SIZE,
        max_examples: int | None = None,
        max_bytes: int | None = None,
        reject_if_exists: bool = False,
    ) -> None:
        if schema not in VALID_SCHEMAS_V2:
            raise ValueError(
                f"schema must be one of {sorted(VALID_SCHEMAS_V2)}, got {schema!r}."
            )
        if not isinstance(fingerprint, str):
            raise TypeError("fingerprint must be a string.")
        if not _is_strict_int(record_batch_size) or record_batch_size < 1:
            raise ValueError("record_batch_size must be a positive integer.")
        if max_examples is not None and (
            not _is_strict_int(max_examples) or max_examples < 0
        ):
            raise ValueError("max_examples must be a non-negative integer or None.")
        if max_bytes is not None and (not _is_strict_int(max_bytes) or max_bytes < 0):
            raise ValueError("max_bytes must be a non-negative integer or None.")
        if not isinstance(reject_if_exists, bool):
            raise TypeError("reject_if_exists must be a boolean.")
        if schema_spec is not None and (
            columns is not None or metadata_columns is not None
        ):
            raise ValueError(
                "Pass either schema_spec or explicit columns/metadata_columns, not both."
            )

        target = Path(path).absolute()
        if not target.name:
            raise StorageError(
                "invalid_path",
                f"Store path must have a directory name: {target}",
                path=target,
            )
        if not target.parent.is_dir():
            raise StorageError(
                "invalid_path",
                f"Parent directory does not exist: {target.parent}",
                path=target,
            )

        fixed_columns: tuple[ColumnSpec, ...] | None = None
        fixed_meta_columns: tuple[MetadataColumnSpec, ...] | None = None
        if schema_spec is not None:
            fixed_columns, fixed_meta_columns = extract_specs_from_schema(schema_spec)
        else:
            if columns is not None:
                fixed_columns = _normalize_explicit_columns(columns)
            if metadata_columns is not None:
                fixed_meta_columns = _normalize_explicit_metadata_columns(
                    metadata_columns
                )

        self._path = target
        self._schema = schema
        self._fingerprint = fingerprint
        self._record_batch_size = record_batch_size
        self._max_examples = max_examples
        self._max_bytes = max_bytes
        self._reject_if_exists = reject_if_exists

        self._fixed_columns = fixed_columns
        self._fixed_meta_columns = fixed_meta_columns

        # Runtime state initialized in open().
        self._lock: BaseFileLock | None = None
        self._staging_dir: Path | None = None
        self._opened = False
        self._records_finished = False
        self._committed = False
        self._closed = False
        self._summary: StagedRecordsSummary | None = None

        # Active column state (fixed upfront or inferred from first sample).
        self._columns: list[ColumnSpec] | None = (
            list(fixed_columns) if fixed_columns is not None else None
        )
        self._inferred_shapes: list[list[int | None]] | None = None
        self._col_path_to_idx: dict[tuple[str, ...], int] | None = (
            {col.path: idx for idx, col in enumerate(fixed_columns)}
            if fixed_columns is not None
            else None
        )

        # Active metadata state.
        self._meta_fixed = fixed_meta_columns is not None
        self._meta_columns: list[MetadataColumnSpec] = (
            list(fixed_meta_columns) if fixed_meta_columns is not None else []
        )
        self._meta_path_to_idx: dict[tuple[str, ...], int] = {
            col.path: idx for idx, col in enumerate(self._meta_columns)
        }
        self._meta_buffers: list[list[Any]] = [[] for _ in self._meta_columns]
        self._inferred_meta_values: dict[tuple[str, ...], list[Any]] = {}
        self._inferred_meta_dtypes: dict[tuple[str, ...], str | None] = {}

        # Streaming records.arrow writer and buffered batch state.
        self._records_sink: pa.OSFile | None = None
        self._records_writer: ipc.RecordBatchFileWriter | None = None
        self._batch_data: list[list[bytes]] = []
        self._batch_shapes: list[list[list[int]]] = []
        self._batch_rows = 0

        # Incremental quota counters.
        self._count = 0
        self._buffered_records_bytes = 0
        self._flushed_records_bytes = 0
        self._estimated_metadata_bytes = 0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def staging_dir(self) -> Path | None:
        return self._staging_dir

    @property
    def count(self) -> int:
        return self._count

    @property
    def estimated_records_bytes(self) -> int:
        if self._summary is not None:
            return self._summary.records_bytes
        return self._flushed_records_bytes + self._buffered_records_bytes

    @property
    def estimated_metadata_bytes(self) -> int:
        if self._summary is not None:
            return self._summary.metadata_bytes
        return self._estimated_metadata_bytes

    @property
    def estimated_total_bytes(self) -> int:
        return self.estimated_records_bytes + self.estimated_metadata_bytes

    def open(self) -> ArrowRecordWriter:
        """Acquire the non-blocking sibling lock and create the staging directory."""
        if self._closed:
            raise RuntimeError("ArrowRecordWriter is already closed.")
        if self._opened:
            return self

        if self._reject_if_exists and (self._path.exists() or self._path.is_symlink()):
            raise StorageError(
                "snapshot_exists",
                f"Target snapshot directory already exists: {self._path}",
                path=self._path,
            )

        lock_path = Path(f"{self._path}.lock")
        lock = FileLock(os.fspath(lock_path), timeout=0)
        try:
            lock.acquire(timeout=0)
        except Timeout as exc:
            raise StorageError(
                "concurrent_build",
                f"Another writer holds the lock for {self._path}",
                path=self._path,
            ) from exc

        self._lock = lock
        try:
            # Re-check after acquiring the exclusive lock to close TOCTOU races.
            if self._reject_if_exists and (
                self._path.exists() or self._path.is_symlink()
            ):
                raise StorageError(
                    "snapshot_exists",
                    f"Target snapshot directory already exists: {self._path}",
                    path=self._path,
                )
            staging_dir = self._path.with_name(f".{self._path.name}.tmp.{os.getpid()}")
            if staging_dir.exists() or staging_dir.is_symlink():
                _remove_path(staging_dir, ignore_errors=False)
            staging_dir.mkdir(parents=False, exist_ok=False)
            self._staging_dir = staging_dir
            self._opened = True

            if self._columns is not None:
                self._init_records_ipc(self._columns)
        except Exception:
            self.abort()
            raise
        return self

    def __enter__(self) -> ArrowRecordWriter:
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None or not self._committed:
            self.abort()
        else:
            self.close()

    def _init_records_ipc(self, columns: Sequence[ColumnSpec]) -> None:
        assert self._staging_dir is not None
        arrow_schema = _expected_records_arrow_schema(columns)
        records_path = self._staging_dir / RECORDS_FILE
        sink = pa.OSFile(os.fspath(records_path), "wb")
        writer = ipc.new_file(sink, arrow_schema, options=_UNCOMPRESSED_IPC_OPTIONS)
        self._records_sink = sink
        self._records_writer = writer
        self._batch_data = [[] for _ in columns]
        self._batch_shapes = [[] for _ in columns]
        self._batch_rows = 0
        self._flushed_records_bytes = int(sink.tell())

    def _require_writable(self) -> None:
        if self._closed:
            raise RuntimeError("ArrowRecordWriter is closed.")
        if not self._opened:
            raise RuntimeError("ArrowRecordWriter must be opened before writing.")
        if self._records_finished or self._committed:
            raise RuntimeError("Cannot write records after finish_records()/commit().")

    def _check_quotas(self, *, pending_rows: int = 0, pending_bytes: int = 0) -> None:
        if (
            self._max_examples is not None
            and (self._count + pending_rows) > self._max_examples
        ):
            raise StorageError(
                "quota_exceeded",
                f"Record count {self._count + pending_rows} exceeds max_examples "
                f"({self._max_examples}).",
                path=self._path,
                details={
                    "count": self._count + pending_rows,
                    "max_examples": self._max_examples,
                },
            )
        projected_bytes = (
            self._flushed_records_bytes
            + self._buffered_records_bytes
            + self._estimated_metadata_bytes
            + pending_bytes
        )
        if self._max_bytes is not None and projected_bytes > self._max_bytes:
            raise StorageError(
                "quota_exceeded",
                f"Estimated store size {projected_bytes} bytes exceeds max_bytes "
                f"({self._max_bytes}).",
                path=self._path,
                details={
                    "bytes": projected_bytes,
                    "max_bytes": self._max_bytes,
                },
            )

    def _flush_records_batch(self) -> None:
        if self._batch_rows == 0 or not self._columns:
            return
        assert self._records_writer is not None
        assert self._records_sink is not None
        arrow_columns: list[pa.Array] = []
        for col_idx in range(len(self._columns)):
            data_array = pa.array(self._batch_data[col_idx], type=pa.large_binary())
            shape_array = pa.array(
                self._batch_shapes[col_idx], type=pa.list_(pa.int64())
            )
            arrow_columns.append(
                pa.StructArray.from_arrays(
                    [data_array, shape_array], names=["data", "shape"]
                )
            )
        arrow_schema = _expected_records_arrow_schema(self._columns)
        batch = pa.RecordBatch.from_arrays(arrow_columns, schema=arrow_schema)
        self._records_writer.write_batch(batch)
        self._batch_data = [[] for _ in self._columns]
        self._batch_shapes = [[] for _ in self._columns]
        self._batch_rows = 0
        self._buffered_records_bytes = 0
        self._flushed_records_bytes = int(self._records_sink.tell())
        self._check_quotas()

    def _infer_initial_columns(
        self, record_leaves: dict[tuple[str, ...], np.ndarray]
    ) -> None:
        sorted_paths = sorted(record_leaves)
        _validate_leaf_paths(sorted_paths)
        inferred_cols: list[ColumnSpec] = []
        inferred_shapes: list[list[int | None]] = []
        for idx, leaf_path in enumerate(sorted_paths):
            arr = record_leaves[leaf_path]
            dtype_name = arr.dtype.newbyteorder("=").name
            shape = tuple(int(dim) for dim in arr.shape)
            inferred_cols.append(
                ColumnSpec(
                    id=f"col_{idx}", path=leaf_path, dtype=dtype_name, shape=shape
                )
            )
            inferred_shapes.append([int(dim) for dim in arr.shape])
        self._columns = inferred_cols
        self._inferred_shapes = inferred_shapes
        self._col_path_to_idx = {col.path: idx for idx, col in enumerate(inferred_cols)}
        self._init_records_ipc(inferred_cols)

    def _encode_record_row(
        self, record_leaves: dict[tuple[str, ...], np.ndarray]
    ) -> tuple[list[tuple[bytes, list[int]]], int]:
        assert self._columns is not None and self._col_path_to_idx is not None
        if set(record_leaves.keys()) != set(self._col_path_to_idx.keys()):
            expected_paths = sorted(self._col_path_to_idx)
            actual_paths = sorted(record_leaves)
            raise StorageError(
                "invalid_schema",
                f"Sample keys mismatch: expected {expected_paths}, got {actual_paths}.",
            )

        encoded_cols: list[tuple[bytes, list[int]]] = []
        row_record_bytes = 0
        for idx, col in enumerate(self._columns):
            arr = record_leaves[col.path]
            if arr.ndim != len(col.shape):
                raise StorageError(
                    "invalid_schema",
                    f"Leaf {col.path!r} rank mismatch: expected {len(col.shape)}, "
                    f"got {arr.ndim}.",
                )
            if self._inferred_shapes is None:
                for axis, (actual_dim, expected_dim) in enumerate(
                    zip(arr.shape, col.shape, strict=True)
                ):
                    if expected_dim is not None and actual_dim != expected_dim:
                        raise StorageError(
                            "invalid_schema",
                            f"Leaf {col.path!r} axis {axis} size mismatch: expected "
                            f"{expected_dim}, got {actual_dim}.",
                        )
            else:
                tracked = self._inferred_shapes[idx]
                for axis, actual_dim in enumerate(arr.shape):
                    if tracked[axis] is not None and tracked[axis] != actual_dim:
                        tracked[axis] = None
            raw_bytes, shape = _encode_ndarray_little_endian(arr, col.dtype)
            encoded_cols.append((raw_bytes, shape))
            # Raw payload + int64 shape elements + 8-byte large_binary offset + 4-byte list offset.
            row_record_bytes += len(raw_bytes) + 8 * len(shape) + 12
        return encoded_cols, row_record_bytes

    def _validate_metadata_row(
        self, meta_leaves: dict[tuple[str, ...], tuple[str | None, Any]]
    ) -> tuple[list[Any] | None, int]:
        row_meta_bytes = 0
        if self._meta_fixed:
            unexpected = set(meta_leaves.keys()) - set(self._meta_path_to_idx.keys())
            if unexpected:
                raise StorageError(
                    "invalid_schema",
                    f"Unexpected metadata keys not declared in schema: {sorted(unexpected)}.",
                )
            validated_fixed_meta: list[Any] = []
            for col in self._meta_columns:
                inferred, val = meta_leaves.get(col.path, (None, None))
                checked = _validate_metadata_value_for_dtype(
                    col.dtype, inferred, val, col.path
                )
                validated_fixed_meta.append(checked)
                row_meta_bytes += _estimate_metadata_value_bytes(checked)
            return validated_fixed_meta, row_meta_bytes

        new_paths = [p for p in meta_leaves if p not in self._inferred_meta_values]
        if new_paths:
            _validate_leaf_paths([*self._inferred_meta_values.keys(), *new_paths])
        for path, (inferred, val) in meta_leaves.items():
            existing_dtype = self._inferred_meta_dtypes.get(path)
            if (
                existing_dtype is not None
                and inferred is not None
                and inferred != existing_dtype
            ):
                raise StorageError(
                    "invalid_schema",
                    f"Metadata leaf {path!r} changed type from {existing_dtype!r} "
                    f"to {inferred!r}.",
                )
            row_meta_bytes += _estimate_metadata_value_bytes(val)
        missing_known = len(self._inferred_meta_values) - (
            len(meta_leaves) - len(new_paths)
        )
        row_meta_bytes += max(0, missing_known)
        return None, row_meta_bytes

    def write(self, sample: Mapping[str, Any]) -> None:
        """Append one sample dict, enforcing ``max_examples`` and ``max_bytes`` incrementally."""
        self._require_writable()
        if not isinstance(sample, Mapping):
            raise StorageError(
                "invalid_schema",
                f"Each sample must be a mapping, got {type(sample).__name__}.",
            )
        self._check_quotas(pending_rows=1)

        raw_metadata = sample.get("metadata")
        if raw_metadata is not None and not isinstance(raw_metadata, Mapping):
            raise StorageError(
                "invalid_schema",
                f"Sample 'metadata' must be a mapping or None, got {type(raw_metadata).__name__}.",
            )

        record_leaves: dict[tuple[str, ...], np.ndarray] = {}
        _flatten_record_leaves(sample, (), record_leaves)
        if self._columns is None:
            self._infer_initial_columns(record_leaves)
        encoded_cols, row_record_bytes = self._encode_record_row(record_leaves)

        meta_leaves: dict[tuple[str, ...], tuple[str | None, Any]] = {}
        if raw_metadata is not None:
            _flatten_metadata_leaves(raw_metadata, (), meta_leaves)
        validated_fixed_meta, row_meta_bytes = self._validate_metadata_row(meta_leaves)

        # Enforce quota BEFORE mutating buffers so failed writes leave consistent state.
        self._check_quotas(
            pending_rows=1, pending_bytes=row_record_bytes + row_meta_bytes
        )

        # Commit row into buffers.
        for idx, (raw_bytes, shape) in enumerate(encoded_cols):
            self._batch_data[idx].append(raw_bytes)
            self._batch_shapes[idx].append(shape)
        self._batch_rows += 1
        self._buffered_records_bytes += row_record_bytes

        if self._meta_fixed:
            assert validated_fixed_meta is not None
            for idx, checked in enumerate(validated_fixed_meta):
                self._meta_buffers[idx].append(checked)
        else:
            for path in meta_leaves:
                if path not in self._inferred_meta_values:
                    self._inferred_meta_values[path] = [None] * self._count
                    self._inferred_meta_dtypes[path] = None
            for path, values in self._inferred_meta_values.items():
                if path in meta_leaves:
                    inferred, val = meta_leaves[path]
                    if (
                        inferred is not None
                        and self._inferred_meta_dtypes[path] is None
                    ):
                        self._inferred_meta_dtypes[path] = inferred
                    values.append(val)
                else:
                    values.append(None)

        self._estimated_metadata_bytes += row_meta_bytes
        self._count += 1

        if self._columns and self._batch_rows >= self._record_batch_size:
            self._flush_records_batch()

    def write_many(self, samples: Iterable[Mapping[str, Any]]) -> None:
        """Stream an iterable of samples into the staged store."""
        for sample in samples:
            self.write(sample)

    def finish_records(self) -> StagedRecordsSummary:
        """Flush ``records.arrow`` and ``metadata.arrow`` and compute exact sizes/digests.

        Idempotent: calling ``finish_records()`` before ``commit()`` allows callers such
        as ``admit_inventory`` to embed exact ``records_sha256``/``metadata_sha256`` into
        extra staged JSON files (e.g. ``report.json``) prior to atomic publication.
        """
        if self._summary is not None:
            return self._summary
        if self._closed:
            raise RuntimeError("ArrowRecordWriter is closed.")
        if not self._opened or self._staging_dir is None:
            raise RuntimeError(
                "ArrowRecordWriter must be opened before finish_records()."
            )

        # Finalize column specs.
        if self._columns is None:
            final_columns: tuple[ColumnSpec, ...] = ()
            self._columns = []
            self._init_records_ipc(final_columns)
        elif self._inferred_shapes is not None:
            final_columns = tuple(
                ColumnSpec(
                    id=col.id,
                    path=col.path,
                    dtype=col.dtype,
                    shape=tuple(tracked),
                )
                for col, tracked in zip(
                    self._columns, self._inferred_shapes, strict=True
                )
            )
            self._columns = list(final_columns)
        else:
            final_columns = tuple(self._columns)

        # Flush and close records.arrow.
        self._flush_records_batch()
        if self._records_writer is not None:
            self._records_writer.close()
            self._records_writer = None
        if self._records_sink is not None:
            self._records_sink.close()
            self._records_sink = None

        # Finalize metadata columns and write single-RecordBatch metadata.arrow.
        if self._meta_fixed:
            final_meta_columns = tuple(self._meta_columns)
            meta_arrays_by_col = self._meta_buffers
        else:
            inferred_pairs = [
                (path, dtype if dtype is not None else "string")
                for path, dtype in self._inferred_meta_dtypes.items()
            ]
            final_meta_columns = _assign_metadata_column_specs(inferred_pairs)
            meta_arrays_by_col = [
                self._inferred_meta_values[col.path] for col in final_meta_columns
            ]

        meta_schema = _expected_metadata_arrow_schema(final_meta_columns)
        pa_meta_arrays = [
            pa.array(values, type=metadata_arrow_type(col.dtype))
            for col, values in zip(final_meta_columns, meta_arrays_by_col, strict=True)
        ]
        meta_batch = pa.RecordBatch.from_arrays(pa_meta_arrays, schema=meta_schema)
        metadata_path = self._staging_dir / METADATA_FILE
        with pa.OSFile(os.fspath(metadata_path), "wb") as meta_sink:
            with ipc.new_file(
                meta_sink, meta_schema, options=_UNCOMPRESSED_IPC_OPTIONS
            ) as meta_writer:
                meta_writer.write_batch(meta_batch)

        records_path = self._staging_dir / RECORDS_FILE
        records_bytes = records_path.stat().st_size
        metadata_bytes = metadata_path.stat().st_size
        total_bytes = records_bytes + metadata_bytes
        if self._max_bytes is not None and total_bytes > self._max_bytes:
            raise StorageError(
                "quota_exceeded",
                f"Finalized store size {total_bytes} bytes exceeds max_bytes "
                f"({self._max_bytes}).",
                path=self._path,
                details={
                    "records_bytes": records_bytes,
                    "metadata_bytes": metadata_bytes,
                    "bytes": total_bytes,
                    "max_bytes": self._max_bytes,
                },
            )

        self._summary = StagedRecordsSummary(
            count=self._count,
            records_bytes=records_bytes,
            records_sha256=file_sha256(records_path),
            metadata_bytes=metadata_bytes,
            metadata_sha256=file_sha256(metadata_path),
            columns=final_columns,
            metadata_columns=final_meta_columns,
        )
        self._records_finished = True
        return self._summary

    def write_extra_json(self, filename: str, payload: Any) -> str:
        """Write an extra canonical JSON file into the staging directory; return SHA-256."""
        if self._closed or not self._opened or self._staging_dir is None:
            raise RuntimeError(
                "ArrowRecordWriter must be open to write extra JSON files."
            )
        if self._committed:
            raise RuntimeError("Cannot write extra JSON files after commit().")
        clean_name = _validate_extra_json_filename(filename)
        raw = canonical_json_bytes(payload)
        target = self._staging_dir / clean_name
        target.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def commit(
        self,
        *,
        fingerprint: str | None = None,
        extra_json_files: Mapping[str, Any] | None = None,
    ) -> StoreManifest:
        """Write ``manifest.json``, atomically publish the staging directory, and return manifest."""
        if self._closed or not self._opened or self._staging_dir is None:
            raise RuntimeError("ArrowRecordWriter must be open to commit().")
        if self._committed:
            raise RuntimeError("ArrowRecordWriter has already been committed.")

        summary = self.finish_records()
        resolved_fingerprint = self._fingerprint if fingerprint is None else fingerprint
        if not isinstance(resolved_fingerprint, str):
            raise TypeError("fingerprint must be a string.")

        if extra_json_files is not None:
            for filename, payload in extra_json_files.items():
                self.write_extra_json(filename, payload)

        manifest = StoreManifest(
            schema=self._schema,
            count=summary.count,
            records_bytes=summary.records_bytes,
            records_sha256=summary.records_sha256,
            metadata_bytes=summary.metadata_bytes,
            metadata_sha256=summary.metadata_sha256,
            fingerprint=resolved_fingerprint,
            metadata_columns=summary.metadata_columns,
            columns=summary.columns,
        )
        (self._staging_dir / MANIFEST_FILE).write_bytes(
            canonical_json_bytes(manifest.to_dict())
        )

        # Publish atomically via os.replace; never mutate an existing live store in-place.
        if self._reject_if_exists and (self._path.exists() or self._path.is_symlink()):
            raise StorageError(
                "snapshot_exists",
                f"Target snapshot directory already exists: {self._path}",
                path=self._path,
            )

        if not (self._path.exists() or self._path.is_symlink()):
            os.replace(self._staging_dir, self._path)
        else:
            # Replace an existing path without mutating any live files in-place (preserving
            # open mmap inodes on POSIX to prevent SIGBUS).
            backup = self._path.with_name(
                f".{self._path.name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            )
            os.replace(self._path, backup)
            try:
                os.replace(self._staging_dir, self._path)
            except Exception:
                try:
                    os.replace(backup, self._path)
                except OSError:
                    pass
                raise
            _remove_path(backup, ignore_errors=True)

        self._committed = True
        return manifest

    def abort(self) -> None:
        """Close open streams, remove the uncommitted staging directory, and release lock."""
        self._close_record_handles()
        if (
            not self._committed
            and self._staging_dir is not None
            and (self._staging_dir.exists() or self._staging_dir.is_symlink())
        ):
            _remove_path(self._staging_dir, ignore_errors=True)
        self._release_lock()
        self._closed = True

    def close(self) -> None:
        """Release resources; aborts and deletes staging files if not committed."""
        if not self._committed:
            self.abort()
            return
        self._close_record_handles()
        self._release_lock()
        self._closed = True

    def _close_record_handles(self) -> None:
        if self._records_writer is not None:
            try:
                self._records_writer.close()
            except Exception:
                pass
            self._records_writer = None
        if self._records_sink is not None:
            try:
                self._records_sink.close()
            except Exception:
                pass
            self._records_sink = None

    def _release_lock(self) -> None:
        if self._lock is not None:
            try:
                if self._lock.is_locked:
                    self._lock.release()
            except Exception:
                pass
            self._lock = None


def write_arrow_store(
    path: str | os.PathLike[str],
    samples: Iterable[Mapping[str, Any]],
    *,
    schema: str,
    fingerprint: str = "",
    schema_spec: Any = None,
    columns: Sequence[ColumnSpec | Mapping[str, Any] | tuple[Any, ...]] | None = None,
    metadata_columns: Sequence[MetadataColumnSpec | Mapping[str, Any] | tuple[Any, ...]]
    | None = None,
    record_batch_size: int = DEFAULT_RECORD_BATCH_SIZE,
    max_examples: int | None = None,
    max_bytes: int | None = None,
    reject_if_exists: bool = False,
    extra_json_files: Mapping[str, Any] | None = None,
) -> StoreManifest:
    """Write an iterable of samples into an atomically published Arrow IPC v2 store."""
    with ArrowRecordWriter(
        path,
        schema=schema,
        fingerprint=fingerprint,
        schema_spec=schema_spec,
        columns=columns,
        metadata_columns=metadata_columns,
        record_batch_size=record_batch_size,
        max_examples=max_examples,
        max_bytes=max_bytes,
        reject_if_exists=reject_if_exists,
    ) as writer:
        writer.write_many(samples)
        return writer.commit(extra_json_files=extra_json_files)


class ArrowRecordStore:
    """Zero-copy random-access Arrow IPC v2 reader with lazy per-worker ``mmap``.

    ``__getstate__`` pickles ONLY ``(path, manifest_meta, mmap)``, omitting open PyArrow
    file/mmap handles. Spawned workers open their own handles lazily on first access
    without re-hashing the artifact.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        manifest: StoreManifest,
        *,
        mmap: bool = True,
    ) -> None:
        if not isinstance(manifest, StoreManifest):
            raise TypeError("manifest must be a StoreManifest instance.")
        if not isinstance(mmap, bool):
            raise TypeError("mmap must be a boolean.")
        self._init_runtime(Path(path).absolute(), manifest, mmap=mmap)

    def _init_runtime(self, path: Path, manifest: StoreManifest, *, mmap: bool) -> None:
        self._path = path
        self._manifest = manifest
        self._mmap = mmap

        # Precompute little-endian and native dtypes for zero-overhead decoding.
        self._col_decode_specs: tuple[
            tuple[tuple[str, ...], np.dtype[Any], np.dtype[Any]], ...
        ] = tuple(
            (
                col.path,
                np.dtype(col.dtype).newbyteorder("<"),
                np.dtype(col.dtype),
            )
            for col in manifest.columns
        )
        self._meta_paths: tuple[tuple[str, ...], ...] = tuple(
            col.path for col in manifest.metadata_columns
        )
        self._meta_key_to_idx: dict[tuple[str, ...], int] = {
            col.path: idx for idx, col in enumerate(manifest.metadata_columns)
        }
        self._meta_id_to_idx: dict[str, int] = {
            col.id: idx for idx, col in enumerate(manifest.metadata_columns)
        }

        # Lazy handles (omitted from __getstate__).
        self._lock = threading.Lock()
        self._open_pid: int | None = None
        self._closed = False
        self._records_source: pa.NativeFile | None = None
        self._records_reader: ipc.RecordBatchFileReader | None = None
        self._record_batch_size: int | None = None
        self._cached_batch_idx: int = -1
        self._cached_batch_fields: list[tuple[pa.Array, pa.Array]] | None = None
        # Shuffled reads hop between batches; under mmap the extracted fields are
        # zero-copy views, so keeping every visited batch avoids re-reading IPC
        # batch metadata on nearly every record.
        self._mmap_batch_fields: dict[int, list[tuple[pa.Array, pa.Array]]] = {}
        self._metadata_source: pa.NativeFile | None = None
        self._metadata_batch: pa.RecordBatch | None = None
        self._metadata_arrays: list[pa.Array] | None = None

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_schema: str | None = None,
        mmap: bool = True,
        verify_sha256: bool = True,
    ) -> ArrowRecordStore:
        """Verify an Arrow IPC v2 store in the main process and return a lazy reader."""
        root = Path(path).absolute()
        manifest = verify_store(
            root, expected_schema=expected_schema, verify_sha256=verify_sha256
        )
        return cls(root, manifest, mmap=mmap)

    def __getstate__(self) -> tuple[Path, StoreManifest, bool]:
        # Omit all open PyArrow mmap/OSFile/IPC handles and locks.
        return (self._path, self._manifest, self._mmap)

    def __setstate__(self, state: tuple[Path, StoreManifest, bool]) -> None:
        path, manifest, mmap = state
        self._init_runtime(path, manifest, mmap=mmap)

    def __enter__(self) -> ArrowRecordStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def manifest(self) -> StoreManifest:
        return self._manifest

    @property
    def manifest_dict(self) -> dict[str, Any]:
        return self._manifest.to_dict()

    @property
    def mmap(self) -> bool:
        return self._mmap

    @property
    def schema(self) -> str:
        return self._manifest.schema

    @property
    def fingerprint(self) -> str:
        return self._manifest.fingerprint

    @property
    def count(self) -> int:
        return self._manifest.count

    @property
    def columns(self) -> tuple[ColumnSpec, ...]:
        return self._manifest.columns

    @property
    def metadata_columns(self) -> tuple[MetadataColumnSpec, ...]:
        return self._manifest.metadata_columns

    def __len__(self) -> int:
        return self._manifest.count

    def manifest_sha256(self) -> str:
        """Return the SHA-256 hex digest of ``manifest.json``."""
        return file_sha256(self._path / MANIFEST_FILE)

    def source_digest(self) -> str:
        """Return a stable SHA-256 digest identifying this store."""
        if self._manifest.fingerprint:
            return self._manifest.fingerprint
        return self.manifest_sha256()

    def provenance(self) -> SourceProvenance:
        return SourceProvenance("verified", self.source_digest())

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "arrow_record_store",
            "schema": self._manifest.schema,
            "num_examples": self._manifest.count,
            "provenance": "verified",
        }

    def record_keys(self) -> frozenset[str]:
        keys = {col.path[0] for col in self._manifest.columns}
        if self._manifest.metadata_columns:
            keys.add("metadata")
        return frozenset(keys)

    def metadata_column_paths(self) -> dict[str, tuple[str, ...]]:
        """Map ``metadata.arrow`` column IDs to their nested metadata key paths."""
        return {col.id: col.path for col in self._manifest.metadata_columns}

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        """Yield the requested ``metadata.arrow`` columns without opening ``records.arrow``.

        Store state and column names are checked when called, not on first ``next()``.
        Batches are zero-copy slices of at most ``_METADATA_SLICE_ROWS`` rows.
        """
        requested = list(columns)
        with self._lock:
            if self._closed:
                raise RuntimeError("ArrowRecordStore is closed.")
            col_indices: list[int] = []
            for name in requested:
                col_idx = self._meta_id_to_idx.get(name)
                if col_idx is None:
                    raise KeyError(f"Metadata column {name!r} not found.")
                col_indices.append(col_idx)
            if self._manifest.count == 0:
                return iter(())
            if not self._manifest.metadata_columns:
                # No metadata.arrow rows exist; keep the row count on a column-free batch.
                batch = pa.record_batch({"_": pa.nulls(self._manifest.count)}).select(
                    []
                )
            else:
                self._ensure_metadata_open_locked()
                assert self._metadata_batch is not None
                batch = self._metadata_batch.select(col_indices)
        return (
            batch.slice(start, _METADATA_SLICE_ROWS)
            for start in range(0, batch.num_rows, _METADATA_SLICE_ROWS)
        )

    def _reset_if_forked_locked(self) -> None:
        pid = os.getpid()
        if self._open_pid is not None and self._open_pid != pid:
            self._records_source = None
            self._records_reader = None
            self._record_batch_size = None
            self._cached_batch_idx = -1
            self._cached_batch_fields = None
            self._mmap_batch_fields.clear()
            self._metadata_source = None
            self._metadata_batch = None
            self._metadata_arrays = None
            self._open_pid = None

    def _open_native_file(self, file_path: Path) -> pa.NativeFile:
        if self._mmap:
            return pa.memory_map(os.fspath(file_path), "r")
        return pa.OSFile(os.fspath(file_path), "rb")

    def _ensure_records_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("ArrowRecordStore is closed.")
        self._reset_if_forked_locked()
        if self._records_reader is not None:
            return
        records_path = self._path / RECORDS_FILE
        source = self._open_native_file(records_path)
        try:
            reader = ipc.open_file(source)
            if reader.num_record_batches < 1:
                raise StorageError(
                    "corrupt_artifact",
                    f"records.arrow contains 0 RecordBatches for count={self._manifest.count}.",
                    path=records_path,
                )
            first_batch = reader.get_batch(0)
            batch_size = first_batch.num_rows
            if batch_size <= 0:
                raise StorageError(
                    "corrupt_artifact",
                    "records.arrow first RecordBatch is empty.",
                    path=records_path,
                )
        except Exception:
            source.close()
            raise
        self._records_source = source
        self._records_reader = reader
        self._record_batch_size = batch_size
        self._cached_batch_idx = 0
        self._cached_batch_fields = self._extract_batch_fields(first_batch)
        if self._mmap:
            self._mmap_batch_fields[0] = self._cached_batch_fields
        self._open_pid = os.getpid()

    def _extract_batch_fields(
        self, batch: pa.RecordBatch
    ) -> list[tuple[pa.Array, pa.Array]]:
        fields: list[tuple[pa.Array, pa.Array]] = []
        for col_idx in range(len(self._col_decode_specs)):
            col_arr = batch.column(col_idx)
            if not isinstance(col_arr, pa.StructArray):
                raise StorageError(
                    "corrupt_artifact",
                    f"records.arrow column {col_idx} is not a StructArray.",
                    path=self._path / RECORDS_FILE,
                )
            fields.append((col_arr.field("data"), col_arr.field("shape")))
        return fields

    def _ensure_metadata_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("ArrowRecordStore is closed.")
        self._reset_if_forked_locked()
        if self._metadata_batch is not None:
            return
        metadata_path = self._path / METADATA_FILE
        source = self._open_native_file(metadata_path)
        try:
            reader = ipc.open_file(source)
            if reader.num_record_batches != 1:
                raise StorageError(
                    "corrupt_artifact",
                    f"metadata.arrow must contain 1 RecordBatch, found "
                    f"{reader.num_record_batches}.",
                    path=metadata_path,
                )
            batch = reader.get_batch(0)
        except Exception:
            source.close()
            raise
        self._metadata_source = source
        self._metadata_batch = batch
        self._metadata_arrays = [
            batch.column(i) for i in range(len(self._manifest.metadata_columns))
        ]
        self._open_pid = os.getpid()

    def read_metadata_batch(self) -> pa.RecordBatch:
        """Return the single-RecordBatch ``metadata.arrow`` for vectorized PyArrow scans."""
        with self._lock:
            if self._closed:
                raise RuntimeError("ArrowRecordStore is closed.")
            if not self._manifest.metadata_columns:
                return pa.RecordBatch.from_arrays([], schema=pa.schema([]))
            self._ensure_metadata_open_locked()
            assert self._metadata_batch is not None
            return self._metadata_batch

    def read_metadata_table(self) -> pa.Table:
        """Return ``metadata.arrow`` as a zero-copy ``pyarrow.Table``."""
        batch = self.read_metadata_batch()
        if batch.num_columns == 0:
            return pa.table({})
        return pa.Table.from_batches([batch])

    def get_metadata_column(self, key: str | Sequence[str]) -> pa.Array:
        """Return one PyArrow column from ``metadata.arrow`` by key name or nested path."""
        with self._lock:
            if self._closed:
                raise RuntimeError("ArrowRecordStore is closed.")
            if isinstance(key, str):
                col_idx = self._meta_key_to_idx.get((key,))
                if col_idx is None:
                    col_idx = self._meta_id_to_idx.get(key)
            else:
                col_idx = self._meta_key_to_idx.get(tuple(key))
            if col_idx is None:
                raise KeyError(f"Metadata column {key!r} not found.")
            self._ensure_metadata_open_locked()
            assert self._metadata_arrays is not None
            return self._metadata_arrays[col_idx]

    def _read_metadata_row_locked(self, norm_idx: int) -> dict[str, Any]:
        if not self._manifest.metadata_columns:
            return {}
        self._ensure_metadata_open_locked()
        assert self._metadata_arrays is not None
        meta: dict[str, Any] = {}
        for path, array in zip(self._meta_paths, self._metadata_arrays, strict=True):
            _set_nested(meta, path, array[norm_idx].as_py())
        return meta

    def get_record_metadata(self, index: int) -> dict[str, Any]:
        """Return the scalar metadata dict for record ``index`` without opening ``records.arrow``."""
        norm_idx = normalize_record_index(index, self._manifest.count, label="store")
        with self._lock:
            if self._closed:
                raise RuntimeError("ArrowRecordStore is closed.")
            return self._read_metadata_row_locked(norm_idx)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Decode and return record ``index`` as a nested dict of NumPy arrays and metadata."""
        norm_idx = normalize_record_index(index, self._manifest.count, label="store")
        sample: dict[str, Any] = {}
        with self._lock:
            if self._closed:
                raise RuntimeError("ArrowRecordStore is closed.")
            if self._col_decode_specs:
                self._ensure_records_open_locked()
                assert self._records_reader is not None
                assert self._record_batch_size is not None
                batch_idx, local_idx = divmod(norm_idx, self._record_batch_size)
                if (
                    batch_idx != self._cached_batch_idx
                    or self._cached_batch_fields is None
                ):
                    batch_fields = self._mmap_batch_fields.get(batch_idx)
                    if batch_fields is None:
                        if batch_idx >= self._records_reader.num_record_batches:
                            raise StorageError(
                                "corrupt_artifact",
                                f"Record batch {batch_idx} missing from records.arrow.",
                                path=self._path / RECORDS_FILE,
                            )
                        batch = self._records_reader.get_batch(batch_idx)
                        batch_fields = self._extract_batch_fields(batch)
                        if self._mmap:
                            self._mmap_batch_fields[batch_idx] = batch_fields
                    self._cached_batch_idx = batch_idx
                    self._cached_batch_fields = batch_fields
                fields = self._cached_batch_fields
                for (path, le_dtype, native_dtype), (data_arr, shape_arr) in zip(
                    self._col_decode_specs, fields, strict=True
                ):
                    data_buf = data_arr[local_idx].as_buffer()
                    raw_shape = shape_arr[local_idx].as_py()
                    if data_buf is None or raw_shape is None:
                        raise StorageError(
                            "corrupt_artifact",
                            f"Null data/shape entry at record {norm_idx}, leaf {path!r}.",
                            path=self._path / RECORDS_FILE,
                        )
                    shape = tuple(int(dim) for dim in raw_shape)
                    if any(dim < 0 for dim in shape):
                        raise StorageError(
                            "corrupt_artifact",
                            f"Negative shape dimension {shape!r} at record {norm_idx}.",
                            path=self._path / RECORDS_FILE,
                        )
                    expected_nbytes = math.prod(shape) * le_dtype.itemsize
                    if len(data_buf) != expected_nbytes:
                        raise StorageError(
                            "corrupt_artifact",
                            f"Byte length {len(data_buf)} does not match shape {shape} "
                            f"and dtype {le_dtype} ({expected_nbytes} bytes).",
                            path=self._path / RECORDS_FILE,
                        )
                    arr = np.frombuffer(data_buf, dtype=le_dtype).reshape(shape)
                    if arr.dtype != native_dtype:
                        arr = arr.astype(native_dtype, copy=False)
                    _set_nested(sample, path, arr)

            if self._manifest.metadata_columns:
                sample["metadata"] = self._read_metadata_row_locked(norm_idx)
        return sample

    def _release_handles_locked(self) -> None:
        self._cached_batch_idx = -1
        self._cached_batch_fields = None
        self._mmap_batch_fields.clear()
        self._records_reader = None
        self._record_batch_size = None
        self._metadata_batch = None
        self._metadata_arrays = None
        if self._records_source is not None:
            try:
                self._records_source.close()
            except Exception:
                pass
            self._records_source = None
        if self._metadata_source is not None:
            try:
                self._metadata_source.close()
            except Exception:
                pass
            self._metadata_source = None
        self._open_pid = None

    def release_handles(self) -> None:
        """Close cached file handles; the store stays usable and reopens lazily."""
        with self._lock:
            self._release_handles_locked()

    def close(self) -> None:
        """Close any lazily opened PyArrow file/memory-map handles."""
        with self._lock:
            self._release_handles_locked()
            self._closed = True


def open_store(
    path: str | os.PathLike[str],
    *,
    expected_schema: str | None = None,
    mmap: bool = True,
    verify_sha256: bool = True,
) -> ArrowRecordStore:
    """Verify and open an Arrow IPC v2 store directory."""
    return ArrowRecordStore.open(
        path,
        expected_schema=expected_schema,
        mmap=mmap,
        verify_sha256=verify_sha256,
    )


__all__ = [
    "ArrowRecordStore",
    "ArrowRecordWriter",
    "CACHE_SCHEMA_V2",
    "ColumnSpec",
    "DEFAULT_RECORD_BATCH_SIZE",
    "INVENTORY_SCHEMA_V2",
    "LEGACY_RECORDS_FILE",
    "MANIFEST_FILE",
    "METADATA_FILE",
    "MetadataColumnSpec",
    "RECORDS_FILE",
    "SUPPORTED_ARRAY_DTYPES",
    "SUPPORTED_METADATA_DTYPES",
    "StagedRecordsSummary",
    "StorageError",
    "StoreManifest",
    "V1_SCHEMAS",
    "VALID_SCHEMAS_V2",
    "canonical_json_bytes",
    "detect_v1_artifact",
    "extract_specs_from_schema",
    "file_sha256",
    "metadata_arrow_type",
    "open_store",
    "record_column_arrow_type",
    "verify_store",
    "write_arrow_store",
]
