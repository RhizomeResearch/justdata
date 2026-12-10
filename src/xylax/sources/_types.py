"""Shared aliases, path guards, Arrow cell extraction, and metadata-column resolution."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
import os
from typing import Any, Literal, get_args

from loguru import logger
import numpy as np
import pyarrow as pa
import pyarrow.compute as _pc

from xylax.core.metadata import RESERVED_METADATA_KEYS

# Arrow generates most compute kernels at import time, so static checkers cannot see them.
pc: Any = _pc

FolderLayout = Literal["auto", "class_folders", "unlabeled"]
FolderExtensions = Sequence[str] | Literal["all"] | None
ManifestFormat = Literal["auto", "csv", "tsv", "jsonl"]
JsonlStorageMode = bool | Literal["auto"]

TrainValSplit = Literal["train", "val"]
TrainTestSplit = Literal["train", "test"]
TrainValTestSplit = Literal["train", "val", "test"]

# Canonical text payload keys excluded from default metadata_columns=None retention
# across all columnar leaf builders so full prose never bloats metadata.arrow/sidecars.
CANONICAL_TEXT_PAYLOAD_KEYS: frozenset[str] = frozenset({"text", "text_pair"})


def excluded_text_columns(columns: Mapping[str, str] | None = None) -> frozenset[str]:
    """Return canonical and ``columns``-mapped text payload keys to exclude from default metadata."""
    if not isinstance(columns, Mapping):
        return CANONICAL_TEXT_PAYLOAD_KEYS
    mapped = {
        columns[key]
        for key in CANONICAL_TEXT_PAYLOAD_KEYS
        if key in columns and isinstance(columns[key], str)
    }
    return CANONICAL_TEXT_PAYLOAD_KEYS | frozenset(mapped)


DEFAULT_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".bmp",
        ".gif",
        ".jpeg",
        ".jpg",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
        ".aac",
        ".aif",
        ".aifc",
        ".aiff",
        ".au",
        ".caf",
        ".flac",
        ".m4a",
        ".mka",
        ".mkv",
        ".mov",
        ".mp3",
        ".mp4",
        ".oga",
        ".ogg",
        ".opus",
        ".rf64",
        ".w64",
        ".wav",
        ".webm",
        ".wma",
    }
)

# Identity metadata every xylax.sources leaf derives itself; columns never override it.
IDENTITY_METADATA_KEYS: tuple[str, ...] = ("dataset", "split", "example_id")
# Opted-in binary metadata cells must be short UTF-8 identifiers, never payloads.
MAX_METADATA_BINARY_BYTES = 256
# A payload/metadata key the sources emit themselves, so no column may claim it.
METADATA_KEY = "metadata"


def validate_literal(value: Any, alias: Any, *, name: str) -> Any:
    allowed = get_args(alias)
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}; got {value!r}.")
    return value


def require_str(value: Any, *, name: str, allow_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string; got {type(value).__name__}.")
    if not allow_empty and not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def require_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def validate_fingerprint(fingerprint: Any) -> str | None:
    if fingerprint is None:
        return None
    if not isinstance(fingerprint, str):
        raise TypeError(
            f"fingerprint must be a non-empty string or None; got {type(fingerprint).__name__}."
        )
    if not fingerprint:
        raise ValueError(
            "fingerprint must be a non-empty string; an empty fingerprint would let "
            "caches and replays silently reuse stale data."
        )
    return fingerprint


def is_hidden_name(name: str) -> bool:
    """Dotfiles and dot-directories (``.DS_Store``, ``.git``) are never data."""
    return name.startswith(".")


def normalize_extensions(extensions: FolderExtensions) -> frozenset[str] | None:
    """Return lowercase dotted extensions, or ``None`` when ``extensions="all"``."""
    if extensions is None:
        return DEFAULT_MEDIA_EXTENSIONS
    if isinstance(extensions, str):
        if extensions == "all":
            return None
        raise TypeError(
            "extensions must be a sequence of strings, 'all', or None; "
            f"got the string {extensions!r}."
        )
    if not isinstance(extensions, Sequence):
        raise TypeError(
            "extensions must be a sequence of strings, 'all', or None; "
            f"got {type(extensions).__name__}."
        )
    if not extensions:
        raise ValueError(
            "extensions must not be empty; pass 'all' to match every file."
        )
    normalized: set[str] = set()
    for ext in extensions:
        if not isinstance(ext, str):
            raise TypeError(f"extensions entries must be strings; got {ext!r}.")
        stripped = ext.strip().lower()
        if stripped in {"", "."}:
            raise ValueError(f"extensions entries must not be blank; got {ext!r}.")
        normalized.add(stripped if stripped.startswith(".") else f".{stripped}")
    return frozenset(normalized)


def schema_entries(schema: pa.Schema) -> list[list[str]]:
    """Encode an Arrow schema as ``[name, type]`` pairs for source digest headers."""
    return [[field.name, str(field.type)] for field in schema]


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


class PathGuard:
    """Resolve record paths with symlink and containment guards, caching parent checks.

    ``allow_symlinks=False`` rejects symlinked leaves unconditionally and symlinked
    directories below ``base_dir``; ``allow_external_paths=False`` rejects paths that
    escape ``base_dir`` lexically or (when symlinks are allowed) after resolution.
    Containment is only enforced when ``base_dir`` is set.
    """

    def __init__(
        self,
        base_dir: str | os.PathLike[str] | None,
        *,
        allow_symlinks: bool,
        allow_external_paths: bool,
    ) -> None:
        self._base = None if base_dir is None else os.path.abspath(os.fspath(base_dir))
        self._real_base = None if self._base is None else os.path.realpath(self._base)
        self._allow_symlinks = allow_symlinks
        self._allow_external = allow_external_paths
        self._clean_dirs: set[str] = set()

    def resolve(self, value: Any, *, column: str) -> str | None:
        if value is None or value == "":
            return None
        if not isinstance(value, (str, os.PathLike)):
            raise TypeError(
                f"Path column {column!r} must hold strings; got {type(value).__name__}."
            )
        raw = os.fspath(value)
        if not isinstance(raw, str):
            raise TypeError(f"Path column {column!r} must hold text paths; got bytes.")
        joined = (
            raw
            if os.path.isabs(raw) or self._base is None
            else os.path.join(self._base, raw)
        )
        candidate = os.path.abspath(joined)
        inside = self._base is not None and _is_within(candidate, self._base)
        if self._base is not None and not self._allow_external and not inside:
            raise ValueError(
                f"Path {raw!r} in column {column!r} escapes base_dir {self._base!r}; "
                "pass allow_external_paths=True to permit it."
            )
        if not self._allow_symlinks:
            self._reject_symlinks(candidate, raw, column, inside=inside)
        elif self._base is not None and not self._allow_external:
            assert self._real_base is not None
            if not _is_within(os.path.realpath(candidate), self._real_base):
                raise ValueError(
                    f"Path {raw!r} in column {column!r} resolves outside base_dir "
                    f"{self._base!r} through a symlink."
                )
        return candidate

    def _reject_symlinks(
        self, candidate: str, raw: str, column: str, *, inside: bool
    ) -> None:
        if os.path.islink(candidate):
            raise ValueError(
                f"Path {raw!r} in column {column!r} is a symlink; pass "
                "allow_symlinks=True to follow it."
            )
        if not inside:
            return
        assert self._base is not None
        parent = os.path.dirname(candidate)
        pending: list[str] = []
        while parent not in self._clean_dirs and _is_within(parent, self._base):
            if parent == self._base:
                break
            if os.path.islink(parent):
                raise ValueError(
                    f"Path {raw!r} in column {column!r} traverses symlinked directory "
                    f"{parent!r}; pass allow_symlinks=True to follow it."
                )
            pending.append(parent)
            parent = os.path.dirname(parent)
        self._clean_dirs.update(pending)


def _fixed_list_leaf(value_type: pa.DataType) -> tuple[tuple[int, ...], pa.DataType]:
    dims: list[int] = []
    while pa.types.is_fixed_size_list(value_type):
        dims.append(value_type.list_size)
        value_type = value_type.value_type
    return tuple(dims), value_type


def _is_numeric_type(dtype: pa.DataType) -> bool:
    return (
        pa.types.is_integer(dtype)
        or pa.types.is_floating(dtype)
        or pa.types.is_boolean(dtype)
    )


def _is_list_type(dtype: pa.DataType) -> bool:
    return (
        pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or pa.types.is_fixed_size_list(dtype)
    )


CellReader = Callable[[pa.Array, int], Any]


def _read_as_py(column: pa.Array, index: int) -> Any:
    return column[index].as_py()


def cell_reader(dtype: pa.DataType) -> CellReader:
    """Return the ``arrow_cell_value`` reader for cells of ``dtype``.

    Resolving it once per column skips the per-cell type dispatch; readers are
    closures, so callers rebuild them per process instead of pickling them.
    """
    if pa.types.is_struct(dtype):
        fields = [dtype.field(i) for i in range(dtype.num_fields)]
        names = tuple(field.name for field in fields)
        children = tuple(cell_reader(field.type) for field in fields)

        def read_struct(column: pa.Array, index: int) -> Any:
            if not column[index].is_valid:
                return None
            # flatten() applies the parent's offset, unlike field().
            return {
                name: read(child, index)
                for name, read, child in zip(
                    names, children, column.flatten(), strict=True
                )
            }

        return read_struct
    if _is_list_type(dtype):
        inner_dims, leaf = _fixed_list_leaf(dtype.value_type)
        if _is_numeric_type(leaf):
            shape: tuple[int, ...] | None
            if pa.types.is_fixed_size_list(dtype):
                shape = (dtype.list_size, *inner_dims)
            else:
                shape = (-1, *inner_dims) if inner_dims else None

            def read_numeric_list(column: pa.Array, index: int) -> Any:
                scalar = column[index]
                if not scalar.is_valid:
                    return None
                values = scalar.values
                for _ in inner_dims:
                    values = values.flatten()
                array = values.to_numpy(zero_copy_only=False)
                return array if shape is None else array.reshape(shape)

            return read_numeric_list
    return _read_as_py


def arrow_cell_value(column: pa.Array, index: int) -> Any:
    """Extract one cell without boxing numeric list elements into Python objects.

    Numeric/boolean (fixed-size) lists become NumPy arrays (reshaped across
    ``fixed_size_list`` dimensions), structs dicts of their extracted fields (so a
    panoptic ``segments`` table keeps its ``int32``/``bool`` dtypes), binary cells
    ``bytes``, and everything else (strings, string lists, scalars) its ``as_py()``
    value.
    """
    return cell_reader(column.type)(column, index)


def _is_scalar_metadata_type(dtype: pa.DataType) -> bool:
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    return (
        pa.types.is_null(dtype)
        or pa.types.is_boolean(dtype)
        or pa.types.is_integer(dtype)
        or pa.types.is_floating(dtype)
        or pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_string_view(dtype)
    )


def _is_binary_type(dtype: pa.DataType) -> bool:
    return (
        pa.types.is_binary(dtype)
        or pa.types.is_large_binary(dtype)
        or pa.types.is_fixed_size_binary(dtype)
        or pa.types.is_binary_view(dtype)
    )


def parse_metadata_columns_spec(
    metadata_columns: Sequence[str] | Mapping[str, str] | None,
    *,
    label: str,
    identity_keys: Collection[str] = IDENTITY_METADATA_KEYS,
) -> tuple[tuple[str, str], ...] | None:
    """Validate an explicit ``metadata_columns`` sequence/mapping without needing a schema."""
    if metadata_columns is None:
        return None
    if isinstance(metadata_columns, Mapping):
        requested = list(metadata_columns.items())
    elif isinstance(metadata_columns, str) or not isinstance(
        metadata_columns, Sequence
    ):
        raise TypeError(
            "metadata_columns must be a sequence of column names, a {target: source} "
            f"mapping, or None; got {type(metadata_columns).__name__}."
        )
    else:
        requested = [(name, name) for name in metadata_columns]

    parsed: list[tuple[str, str]] = []
    seen_targets: set[str] = set()
    for target, source in requested:
        if not isinstance(target, str) or not isinstance(source, str):
            raise TypeError(
                f"{label}: metadata_columns names must be strings; got {target!r} -> {source!r}."
            )
        if not target or not source:
            raise ValueError(f"{label}: metadata_columns names must be non-empty.")
        if target in seen_targets:
            raise ValueError(
                f"{label}: metadata_columns maps more than one column to {target!r}."
            )
        if target in RESERVED_METADATA_KEYS:
            raise ValueError(
                f"{label}: metadata key {target!r} is reserved for loader-derived identity "
                f"({sorted(RESERVED_METADATA_KEYS)}); map the column to another name."
            )
        if target in identity_keys or target == METADATA_KEY:
            raise ValueError(
                f"{label}: metadata key {target!r} is derived by the source itself; map "
                "the column to another name."
            )
        seen_targets.add(target)
        parsed.append((target, source))
    return tuple(parsed)


def resolve_metadata_columns(
    schema: pa.Schema,
    metadata_columns: Sequence[str] | Mapping[str, str] | None,
    *,
    excluded: Collection[str] = (),
    identity_keys: Collection[str] = IDENTITY_METADATA_KEYS,
    label: str,
) -> tuple[tuple[str, str], ...]:
    """Resolve a leaf's ``metadata_columns`` into ``((target_key, source_column), ...)``.

    ``None`` keeps primitive scalar columns (bool, integer, float, string, null, or a
    dictionary of those) except ``excluded`` media/path/text columns, canonical text
    payload keys, and identity keys, skipping reserved keys with one warning each. An
    explicit sequence or ``{target: source}`` mapping extracts exactly those columns
    (renaming first, so a reserved source column can be kept under another name),
    allowing short binary identifiers that are decoded as UTF-8.
    """
    names = list(schema.names)
    parsed = parse_metadata_columns_spec(
        metadata_columns,
        label=label,
        identity_keys=identity_keys,
    )
    if parsed is None:
        excluded_set = set(excluded) | CANONICAL_TEXT_PAYLOAD_KEYS
        pairs: list[tuple[str, str]] = []
        for field in schema:
            name = field.name
            if (
                name in excluded_set
                or name in identity_keys
                or name == METADATA_KEY
                or not _is_scalar_metadata_type(field.type)
            ):
                continue
            if name in RESERVED_METADATA_KEYS:
                logger.warning(
                    "{}: skipping metadata column {!r}, a key the loader derives itself; "
                    "rename it via metadata_columns={{'src_{}': {!r}}} to keep it.",
                    label,
                    name,
                    name,
                    name,
                )
                continue
            pairs.append((name, name))
        return tuple(pairs)

    resolved: list[tuple[str, str]] = []
    for target, source in parsed:
        if source not in names:
            raise ValueError(
                f"{label}: metadata column {source!r} not found (columns: {names})."
            )
        dtype = schema.field(source).type
        if not (_is_scalar_metadata_type(dtype) or _is_binary_type(dtype)):
            raise ValueError(
                f"{label}: metadata column {source!r} has unsupported Arrow type {dtype}; "
                "metadata columns must be scalar (bool, integer, float, string, or short "
                "binary identifiers)."
            )
        resolved.append((target, source))
    return tuple(resolved)


def decode_metadata_binary(value: bytes, *, column: str) -> str:
    if len(value) > MAX_METADATA_BINARY_BYTES:
        raise ValueError(
            f"Binary metadata column {column!r} holds a {len(value)}-byte value; only "
            f"identifiers up to {MAX_METADATA_BINARY_BYTES} bytes are allowed."
        )
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Binary metadata column {column!r} holds a value that is not valid UTF-8."
        ) from exc


def metadata_cell_value(
    column: pa.Array | pa.ChunkedArray, index: int, *, name: str
) -> Any:
    value = column[index].as_py()
    if isinstance(value, bytes):
        return decode_metadata_binary(value, column=name)
    return value


def metadata_batch_column(column: pa.Array, *, name: str) -> pa.Array:
    """Return ``column`` as streamed metadata, decoding opted-in binary as UTF-8."""
    if not _is_binary_type(column.type):
        return column
    if pa.types.is_binary_view(column.type):
        # binary_length has no binary_view kernel.
        column = column.cast(pa.large_binary())
    lengths = pc.binary_length(column)
    longest = pc.max(lengths).as_py()
    if longest is not None and longest > MAX_METADATA_BINARY_BYTES:
        raise ValueError(
            f"Binary metadata column {name!r} holds a {longest}-byte value; only "
            f"identifiers up to {MAX_METADATA_BINARY_BYTES} bytes are allowed."
        )
    try:
        return pc.cast(column, pa.large_string())
    except pa.ArrowInvalid as exc:
        raise ValueError(
            f"Binary metadata column {name!r} holds a value that is not valid UTF-8."
        ) from exc


def constant_string_column(value: str, num_rows: int) -> pa.Array:
    """Return ``num_rows`` copies of ``value`` as a dictionary column without a Python loop."""
    indices = pa.array(np.zeros(num_rows, dtype=np.int32))
    return pa.DictionaryArray.from_arrays(indices, pa.array([value], pa.large_string()))


def _record_index_strings(start: int, num_rows: int) -> pa.Array:
    return pc.cast(
        pa.array(np.arange(start, start + num_rows, dtype=np.int64)), pa.large_string()
    )


def example_id_column(start: int, num_rows: int, ids: pa.Array | None) -> pa.Array:
    """Return row identifiers: non-null ``ids`` stringified, else the record index."""
    if ids is None:
        return _record_index_strings(start, num_rows)
    if (
        pa.types.is_integer(ids.type)
        or pa.types.is_string(ids.type)
        or pa.types.is_large_string(ids.type)
    ):
        as_text = pc.cast(ids, pa.large_string())
    else:
        # Arrow and Python stringify floats, bools, and binary differently; match the
        # per-row example_id_value(str(cell.as_py())) exactly.
        as_text = pa.array(
            [None if value is None else str(value) for value in ids.to_pylist()],
            type=pa.large_string(),
        )
    if as_text.null_count == 0:
        return as_text
    positions = _record_index_strings(start, num_rows)
    return pc.if_else(pc.is_null(as_text), positions, as_text)


def example_id_value(index: int, raw: Any) -> str:
    return str(index) if raw is None else str(raw)


def validate_split_name(split: Any) -> str:
    """Reject split names that could escape a dataset root when joined as a path."""
    require_str(split, name="split", allow_empty=False)
    if "/" in split or "\\" in split or split in {".", ".."}:
        raise ValueError(f"split must be a plain directory name; got {split!r}.")
    return split


__all__ = [
    "CANONICAL_TEXT_PAYLOAD_KEYS",
    "DEFAULT_MEDIA_EXTENSIONS",
    "FolderExtensions",
    "FolderLayout",
    "IDENTITY_METADATA_KEYS",
    "JsonlStorageMode",
    "MAX_METADATA_BINARY_BYTES",
    "ManifestFormat",
    "PathGuard",
    "RESERVED_METADATA_KEYS",
    "TrainTestSplit",
    "TrainValSplit",
    "TrainValTestSplit",
    "arrow_cell_value",
    "cell_reader",
    "constant_string_column",
    "decode_metadata_binary",
    "example_id_column",
    "example_id_value",
    "excluded_text_columns",
    "is_hidden_name",
    "metadata_batch_column",
    "metadata_cell_value",
    "normalize_extensions",
    "parse_metadata_columns_spec",
    "require_bool",
    "require_str",
    "resolve_metadata_columns",
    "schema_entries",
    "validate_fingerprint",
    "validate_literal",
    "validate_split_name",
]
