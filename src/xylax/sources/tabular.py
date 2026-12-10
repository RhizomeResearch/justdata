"""Immutable ``pyarrow.Table``-backed sources: folders, manifests, records, and tables."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Literal, get_args, overload
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as _pc
import pyarrow.csv as pa_csv

from xylax.core._storage import file_sha256
from xylax.core.protocols import ProvenanceMode, SourceProvenance
from xylax.core.sources import (
    normalize_record_index,
    root_relative_stat_entry,
    stream_sha256_entries,
)
from xylax.sources._types import (
    IDENTITY_METADATA_KEYS,
    METADATA_KEY,
    RESERVED_METADATA_KEYS,
    CellReader,
    FolderExtensions,
    FolderLayout,
    JsonlStorageMode,
    ManifestFormat,
    PathGuard,
    _is_within,
    arrow_cell_value,
    cell_reader,
    constant_string_column,
    example_id_column,
    example_id_value,
    excluded_text_columns,
    is_hidden_name,
    metadata_batch_column,
    metadata_cell_value,
    normalize_extensions,
    parse_metadata_columns_spec,
    require_bool,
    require_str,
    resolve_metadata_columns,
    schema_entries,
    validate_fingerprint,
    validate_literal,
    validate_split_name,
)
from xylax.sources.mapping import (
    KeepUnmapped,
    ProjectedRecordSource,
    maybe_project,
)

# Arrow generates most compute kernels at import time, so static checkers cannot see them.
pc: Any = _pc

TabularSourceKind = Literal["folder", "manifest", "records", "columns", "arrow_table"]

_EXAMPLE_ID = "example_id"
_DIGEST_ROW_CHUNK = 4096
MAX_JSONL_LINE_BYTES = 16 * 1024 * 1024
_LAZY_JSONL_AUTO_THRESHOLD_BYTES = 16 * 1024 * 1024
_STANDARD_SPLIT_NAMES = ("train", "val", "test", "dev", "eval")
_CANONICAL_PATH_KEYS = ("path", "image", "mask", "panoptic_mask", "audio")
_DEFAULT_STRING_COLUMNS = ("id", "example_id", "clip_id", "source_id", "filename")
_MANIFEST_SUFFIX_FORMATS: dict[str, ManifestFormat] = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".jsonl": "jsonl",
}


def _digest_value(value: Any) -> Any:
    """Map an Arrow ``to_pylist`` cell onto canonical-JSON-safe digest content."""
    if isinstance(value, (bytes, bytearray)):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": repr(value)}
    if isinstance(value, Mapping):
        return {str(k): _digest_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_digest_value(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return {"repr": f"{type(value).__name__}:{value!s}"}


def _digest_path(path: Any, root: str) -> Any:
    """Hash a resolved path cell relative to ``root`` so the digest survives remounts."""
    if not isinstance(path, str):
        return path
    if _is_within(path, root):
        return Path(os.path.relpath(path, root)).as_posix()
    return path


def _require_unique_column_names(names: Sequence[str]) -> None:
    if len(set(names)) != len(names):
        raise ValueError(f"Table column names must be unique; got {list(names)}.")


def _stat_entry(path: str, root: str | None) -> list[Any]:
    if root is not None:
        try:
            rel, size, mtime_ns = root_relative_stat_entry(Path(path), Path(root))
            return [rel, size, mtime_ns]
        except ValueError:
            pass
    st = os.stat(path)
    return [path, int(st.st_size), int(st.st_mtime_ns)]


def _tabular_digest_header_payload(
    *,
    kind: TabularSourceKind,
    dataset_name: str,
    split: str,
    num_rows: int,
    schema: pa.Schema,
    payload_columns: Sequence[str],
    metadata_pairs: Sequence[tuple[str, str]],
    digest_header: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "kind": f"tabular_{kind}",
        "dataset": dataset_name,
        "split": split,
        "num_rows": num_rows,
        "schema": schema_entries(schema),
        "payload_columns": list(payload_columns),
        "metadata_columns": [list(pair) for pair in metadata_pairs],
        "config": dict(digest_header),
    }


def _compute_tabular_provenance(
    *,
    mode: ProvenanceMode,
    header_payload: dict[str, Any],
    stat_assets: bool,
    fingerprint: str | None,
    memo_digest: str | None,
    iter_digest_rows: Iterable[Any],
    iter_stat_entries: Iterable[Any],
) -> tuple[SourceProvenance, str | None]:
    if mode == "unverified":
        return SourceProvenance("unverified", None), memo_digest
    if stat_assets:
        header = {**header_payload, "stat_assets": True}
        rows = itertools.chain(iter_digest_rows, iter_stat_entries)
        return SourceProvenance(mode, stream_sha256_entries(header, rows)), memo_digest
    if memo_digest is None:
        header = dict(header_payload)
        if fingerprint is not None:
            header["fingerprint"] = fingerprint
        memo_digest = stream_sha256_entries(header, iter_digest_rows)
    return SourceProvenance(mode, memo_digest), memo_digest


def _close_fd_holder(holder: list[int | None]) -> None:
    fd = holder[0]
    if fd is not None:
        holder[0] = None
        try:
            os.close(fd)
        except OSError:
            pass


class TabularRecordSource:
    """Random-access ``RecordSource`` over an immutable in-memory ``pyarrow.Table``.

    Cells are read zero-copy per record batch in ``O(log num_batches)``; metadata
    columns stream as Arrow batches for ``MetadataFilter``. Every record carries
    ``metadata`` with ``dataset``, ``split``, ``example_id`` (the non-null
    ``example_id`` column, else the row index), and the resolved metadata columns.
    The structural digest is memoized; ``stat_assets=True`` also stats every path
    cell on each call.
    """

    def __init__(
        self,
        table: pa.Table,
        *,
        kind: TabularSourceKind,
        dataset_name: str,
        split: str,
        payload_columns: Sequence[str] | None = None,
        metadata_pairs: Sequence[tuple[str, str]] = (),
        path_columns: Sequence[str] = (),
        stat_root: str | None = None,
        stat_assets: bool = False,
        digest_header: Mapping[str, Any] | None = None,
        digest_row_columns: Sequence[str] = (),
        digest_path_root: str | None = None,
        fingerprint: str | None = None,
    ) -> None:
        if not isinstance(table, pa.Table):
            raise TypeError(
                f"table must be a pyarrow.Table; got {type(table).__name__}."
            )
        validate_literal(kind, TabularSourceKind, name="kind")
        names = list(table.schema.names)
        _require_unique_column_names(names)
        if METADATA_KEY in names:
            raise ValueError(
                "A 'metadata' column would be overwritten by source metadata; rename it "
                "or select metadata via metadata_columns."
            )
        payload = tuple(names if payload_columns is None else payload_columns)
        referenced = {
            *payload,
            *path_columns,
            *digest_row_columns,
            *(source for _, source in metadata_pairs),
        }
        unknown = sorted(referenced - set(names))
        if unknown:
            raise ValueError(f"Columns {unknown} are not in the table ({names}).")

        self._schema = table.schema
        self._batches: tuple[pa.RecordBatch, ...] = tuple(
            batch for batch in table.to_batches() if batch.num_rows > 0
        )
        offsets = [0]
        for batch in self._batches:
            offsets.append(offsets[-1] + batch.num_rows)
        self._offsets = tuple(offsets)
        self._num_rows = table.num_rows
        self._positions = {name: idx for idx, name in enumerate(names)}
        self._kind: TabularSourceKind = kind
        self._dataset_name = require_str(dataset_name, name="dataset_name")
        self._split = require_str(split, name="split")
        self._payload = payload
        self._metadata_pairs = tuple(metadata_pairs)
        self._path_columns = tuple(path_columns)
        self._stat_root = stat_root
        self._stat_assets = require_bool(stat_assets, name="stat_assets")
        self._digest_header = dict(digest_header or {})
        self._digest_rows = tuple(digest_row_columns)
        self._digest_path_root = digest_path_root
        self._fingerprint = fingerprint
        self._has_example_id = _EXAMPLE_ID in self._positions
        self._payload_positions = tuple(
            (name, self._positions[name]) for name in payload
        )
        self._metadata_positions = tuple(
            (target, source, self._positions[source])
            for target, source in self._metadata_pairs
        )
        self._memo_digest: str | None = None
        # Built per process on first read: batch.column() wrappers cost far more than a
        # cell read, and cell readers are closures that cannot be pickled.
        self._column_cache: tuple[tuple[pa.Array, ...], ...] | None = None
        self._payload_readers: tuple[CellReader, ...] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Cached Arrays share the batches' buffers; pickling them would ship data twice.
        state = self.__dict__.copy()
        state["_column_cache"] = None
        state["_payload_readers"] = None
        return state

    @property
    def table(self) -> pa.Table:
        return pa.Table.from_batches(self._batches, schema=self._schema)

    @property
    def kind(self) -> TabularSourceKind:
        return self._kind

    @property
    def dataset_name(self) -> str:
        return self._dataset_name

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return self._num_rows

    def _locate(self, index: int) -> tuple[int, tuple[pa.Array, ...], int]:
        idx = normalize_record_index(index, self._num_rows)
        batch_idx = bisect_right(self._offsets, idx) - 1
        cache = self._column_cache
        if cache is None:
            self._payload_readers = tuple(
                cell_reader(self._schema.field(position).type)
                for _, position in self._payload_positions
            )
            cache = self._column_cache = tuple(
                tuple(batch.columns) for batch in self._batches
            )
        return idx, cache[batch_idx], idx - self._offsets[batch_idx]

    def _metadata_row(
        self, columns: tuple[pa.Array, ...], local: int, idx: int
    ) -> dict[str, Any]:
        raw_id = (
            columns[self._positions[_EXAMPLE_ID]][local].as_py()
            if self._has_example_id
            else None
        )
        meta: dict[str, Any] = {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": example_id_value(idx, raw_id),
        }
        for target, source, position in self._metadata_positions:
            meta[target] = metadata_cell_value(columns[position], local, name=source)
        return meta

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx, columns, local = self._locate(index)
        readers = self._payload_readers
        assert readers is not None
        record = {
            name: read(columns[position], local)
            for (name, position), read in zip(
                self._payload_positions, readers, strict=True
            )
        }
        record[METADATA_KEY] = self._metadata_row(columns, local, idx)
        return record

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx, columns, local = self._locate(index)
        return self._metadata_row(columns, local, idx)

    def _metadata_keys(self) -> tuple[str, ...]:
        return (
            *IDENTITY_METADATA_KEYS,
            *(target for target, _ in self._metadata_pairs),
        )

    def metadata_column_paths(self) -> dict[str, tuple[str, ...]]:
        return {key: (key,) for key in self._metadata_keys()}

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        requested = list(columns)
        sources = dict(self._metadata_pairs)
        unknown = [name for name in requested if name not in self._metadata_keys()]
        if unknown:
            raise KeyError(f"Metadata columns {unknown} not found.")
        for batch_idx, batch in enumerate(self._batches):
            start = self._offsets[batch_idx]
            arrays: list[pa.Array] = []
            for name in requested:
                if name == "dataset":
                    arrays.append(
                        constant_string_column(self._dataset_name, batch.num_rows)
                    )
                elif name == "split":
                    arrays.append(constant_string_column(self._split, batch.num_rows))
                elif name == _EXAMPLE_ID:
                    ids = (
                        batch.column(self._positions[_EXAMPLE_ID])
                        if self._has_example_id
                        else None
                    )
                    arrays.append(example_id_column(start, batch.num_rows, ids))
                else:
                    source = sources[name]
                    arrays.append(
                        metadata_batch_column(
                            batch.column(self._positions[source]), name=source
                        )
                    )
            if arrays:
                yield pa.RecordBatch.from_arrays(arrays, names=requested)
            else:
                yield pa.record_batch({"_": pa.nulls(batch.num_rows)}).select([])

    def record_keys(self) -> frozenset[str]:
        return frozenset(self._payload) | {METADATA_KEY}

    def _iter_digest_rows(self) -> Iterable[Any]:
        if not self._digest_rows:
            return
        root = self._digest_path_root
        relative = (
            frozenset()
            if root is None
            else frozenset(self._path_columns) & frozenset(self._digest_rows)
        )
        table = self.table.select(list(self._digest_rows))
        for batch in table.to_batches(max_chunksize=_DIGEST_ROW_CHUNK):
            for row in batch.to_pylist():
                yield [
                    _digest_value(
                        _digest_path(row[name], root)
                        if root is not None and name in relative
                        else row[name]
                    )
                    for name in self._digest_rows
                ]

    def _iter_stat_entries(self) -> Iterable[Any]:
        for name in self._path_columns:
            column = self.table.select([name])
            for batch in column.to_batches(max_chunksize=_DIGEST_ROW_CHUNK):
                for path in batch.column(0).to_pylist():
                    if path is not None:
                        yield [name, *_stat_entry(path, self._stat_root)]

    def _digest_header_payload(self) -> dict[str, Any]:
        return _tabular_digest_header_payload(
            kind=self._kind,
            dataset_name=self._dataset_name,
            split=self._split,
            num_rows=self._num_rows,
            schema=self._schema,
            payload_columns=self._payload,
            metadata_pairs=self._metadata_pairs,
            digest_header=self._digest_header,
        )

    def _provenance_mode(self) -> ProvenanceMode:
        if self._kind != "arrow_table":
            return "verified"
        return "unverified" if self._fingerprint is None else "user_fingerprint"

    def provenance(self) -> SourceProvenance:
        prov, self._memo_digest = _compute_tabular_provenance(
            mode=self._provenance_mode(),
            header_payload=self._digest_header_payload(),
            stat_assets=self._stat_assets,
            fingerprint=self._fingerprint,
            memo_digest=self._memo_digest,
            iter_digest_rows=self._iter_digest_rows(),
            iter_stat_entries=self._iter_stat_entries(),
        )
        return prov

    def source_digest(self) -> str | None:
        return self.provenance().digest

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "tabular",
            "source_kind": self._kind,
            "dataset": self._dataset_name,
            "split": self._split,
            "num_examples": self._num_rows,
            "provenance": self._provenance_mode(),
            "columns": list(self._payload),
        }


def _make_leaf(
    table: pa.Table,
    *,
    kind: TabularSourceKind,
    dataset_name: str,
    split: str,
    metadata_columns: Sequence[str] | Mapping[str, str] | None,
    path_columns: Sequence[str] = (),
    excluded_metadata_columns: Collection[str] = (),
    stat_root: str | None = None,
    stat_assets: bool = False,
    digest_header: Mapping[str, Any] | None = None,
    digest_row_columns: Sequence[str] = (),
    digest_path_root: str | None = None,
    fingerprint: str | None = None,
    payload_columns: Sequence[str] | None = None,
) -> TabularRecordSource:
    # Name lookups below are ambiguous on duplicate columns, so reject them first.
    _require_unique_column_names(table.schema.names)
    pairs = resolve_metadata_columns(
        table.schema,
        metadata_columns,
        excluded=(*path_columns, *excluded_metadata_columns),
        label=f"{kind} source {dataset_name!r}",
    )
    return TabularRecordSource(
        table,
        kind=kind,
        dataset_name=dataset_name,
        split=split,
        payload_columns=payload_columns,
        metadata_pairs=pairs,
        path_columns=path_columns,
        stat_root=stat_root,
        stat_assets=stat_assets,
        digest_header=digest_header,
        digest_row_columns=digest_row_columns,
        digest_path_root=digest_path_root,
        fingerprint=fingerprint,
    )


class _FolderScanner:
    """Walk a dataset tree skipping dotfiles, with symlink and containment guards."""

    def __init__(
        self, root: Path, extensions: frozenset[str] | None, allow_symlinks: bool
    ) -> None:
        self._root = root
        self._real_root = os.path.realpath(root)
        self._extensions = extensions
        self._allow_symlinks = allow_symlinks

    def _matches(self, name: str) -> bool:
        if self._extensions is None:
            return True
        return os.path.splitext(name)[1].lower() in self._extensions

    def _classify(self, entry: os.DirEntry[str]) -> str:
        if entry.is_symlink():
            if not self._allow_symlinks:
                raise ValueError(
                    f"Found symlink {entry.path!r} under {os.fspath(self._root)!r}; pass "
                    "allow_symlinks=True to follow symlinks that stay inside the root."
                )
            real = os.path.realpath(entry.path)
            if not _is_within(real, self._real_root):
                raise ValueError(
                    f"Symlink {entry.path!r} resolves outside {os.fspath(self._root)!r}."
                )
            if os.path.isdir(real):
                return "dir"
            return "file" if os.path.isfile(real) else "other"
        if entry.is_dir(follow_symlinks=False):
            return "dir"
        return "file" if entry.is_file(follow_symlinks=False) else "other"

    def _entries(self, directory: str) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        with os.scandir(directory) as it:
            for entry in it:
                if is_hidden_name(entry.name):
                    continue
                out.append((entry.name, entry.path, self._classify(entry)))
        out.sort()
        return out

    def scan(self, directory: Path) -> list[tuple[str, ...]]:
        """Return matching file paths relative to ``directory`` as part tuples."""
        found: list[tuple[str, ...]] = []
        visited: set[str] = set()

        def _walk(path: str, prefix: tuple[str, ...]) -> None:
            real = os.path.realpath(path)
            if real in visited:
                return
            visited.add(real)
            for name, child, kind in self._entries(path):
                if kind == "dir":
                    _walk(child, (*prefix, name))
                elif kind == "file" and self._matches(name):
                    found.append((*prefix, name))

        _walk(os.fspath(directory), ())
        return found

    def direct_files(self, directory: Path) -> list[str]:
        return [
            name
            for name, _, kind in self._entries(os.fspath(directory))
            if kind == "file" and self._matches(name)
        ]

    def subdirs(self, directory: Path) -> list[str]:
        return [
            name
            for name, _, kind in self._entries(os.fspath(directory))
            if kind == "dir"
        ]

    def has_media(self, directory: Path) -> bool:
        visited: set[str] = set()

        def _search(path: str) -> bool:
            real = os.path.realpath(path)
            if real in visited:
                return False
            visited.add(real)
            for name, child, kind in self._entries(path):
                if kind == "file" and self._matches(name):
                    return True
                if kind == "dir" and _search(child):
                    return True
            return False

        return _search(os.fspath(directory))


def _validate_classes(classes: Any) -> tuple[str, ...] | None:
    if classes is None:
        return None
    if isinstance(classes, str) or not isinstance(classes, Sequence):
        raise TypeError("classes must be a sequence of class directory names.")
    values = tuple(classes)
    if not values:
        raise ValueError("classes must not be empty.")
    for name in values:
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"classes entries must be non-empty strings; got {name!r}."
            )
    if len(set(values)) != len(values):
        raise ValueError("classes entries must be unique.")
    return values


def _sibling_vocabulary(
    scanner: _FolderScanner, root: Path, split: str, split_classes: set[str]
) -> list[str]:
    """Union class names across sibling split directories that look like splits."""
    vocabulary = set(split_classes)
    for name in scanner.subdirs(root):
        if name == split:
            continue
        sibling = root / name
        if scanner.direct_files(sibling):
            continue
        classes = {
            c for c in scanner.subdirs(sibling) if scanner.has_media(sibling / c)
        }
        if classes and (name in _STANDARD_SPLIT_NAMES or classes & split_classes):
            vocabulary |= classes
    return sorted(vocabulary)


def from_folder(
    root: str | os.PathLike[str],
    *,
    split: str | None = None,
    layout: FolderLayout = "auto",
    classes: Sequence[str] | None = None,
    extensions: FolderExtensions = None,
    allow_symlinks: bool = False,
    stat_assets: bool = False,
    dataset_name: str | None = None,
) -> TabularRecordSource:
    """Index media files under ``root`` (or ``root/split``) as ``path`` records.

    ``layout="class_folders"`` emits ``label`` from ``<class>/<file>`` trees (class
    indices from explicit ``classes``, or the sorted union of class directories across
    sibling split directories when ``split`` is set); ``"unlabeled"`` emits paths only;
    ``"auto"`` picks one from the file depth and rejects ambiguous trees. Dotfiles are
    ignored, symlinks rejected unless ``allow_symlinks=True`` (and then confined to
    ``root``), and ``example_id`` is the POSIX path relative to ``root``.
    """
    validate_literal(layout, FolderLayout, name="layout")
    require_bool(allow_symlinks, name="allow_symlinks")
    require_bool(stat_assets, name="stat_assets")
    root_path = Path(os.fspath(root)).expanduser().absolute()
    if split is not None:
        validate_split_name(split)
    scan_root = root_path / split if split is not None else root_path
    if not scan_root.exists():
        raise FileNotFoundError(f"Folder {os.fspath(scan_root)!r} does not exist.")
    if not scan_root.is_dir():
        raise NotADirectoryError(f"{os.fspath(scan_root)!r} is not a directory.")
    exts = normalize_extensions(extensions)
    class_list = _validate_classes(classes)
    name = dataset_name if dataset_name is not None else root_path.name
    require_str(name, name="dataset_name")

    scanner = _FolderScanner(root_path, exts, allow_symlinks)
    files = scanner.scan(scan_root)
    if not files:
        raise ValueError(
            f"No matching media files found under {os.fspath(scan_root)!r}."
        )
    depths = {len(parts) for parts in files}
    resolved_layout: FolderLayout = layout
    if layout == "auto":
        if depths == {1}:
            resolved_layout = "unlabeled"
        elif depths == {2}:
            resolved_layout = "class_folders"
        else:
            raise ValueError(
                f"Cannot infer the layout of {os.fspath(scan_root)!r}: media files sit at "
                f"depths {sorted(depths)}. Pass split=... for <split>/<class>/<file> "
                "trees, or layout='class_folders' / 'unlabeled' explicitly."
            )
    elif layout == "class_folders" and 1 in depths:
        loose = sorted("/".join(p) for p in files if len(p) == 1)[:3]
        raise ValueError(
            f"layout='class_folders' found files directly inside "
            f"{os.fspath(scan_root)!r} (e.g. {loose}); every file must sit in a class "
            "directory."
        )

    labeled = resolved_layout == "class_folders"
    if class_list is not None and not labeled:
        raise ValueError(
            f"classes was given but {os.fspath(scan_root)!r} resolved to the "
            "'unlabeled' layout; drop classes or use layout='class_folders'."
        )
    class_to_index: dict[str, int] = {}
    if labeled:
        found_classes = {parts[0] for parts in files}
        if class_list is not None:
            outside = sorted(found_classes - set(class_list))
            if outside:
                raise ValueError(
                    f"Folder {os.fspath(scan_root)!r} contains class directories "
                    f"{outside} absent from classes."
                )
            vocabulary = list(class_list)
        elif split is not None:
            vocabulary = _sibling_vocabulary(scanner, root_path, split, found_classes)
        else:
            vocabulary = sorted(found_classes)
        class_to_index = {cls: idx for idx, cls in enumerate(vocabulary)}

    prefix = (split,) if split is not None else ()
    rows = sorted(("/".join((*prefix, *parts)), parts) for parts in files)
    data: dict[str, Any] = {
        "path": [
            os.path.join(root_path, *example_id.split("/")) for example_id, _ in rows
        ],
        _EXAMPLE_ID: [example_id for example_id, _ in rows],
        "filename": [parts[-1] for _, parts in rows],
    }
    payload = ["path"]
    metadata_columns: list[str] = ["filename"]
    if labeled:
        labels = [class_to_index[parts[0]] for _, parts in rows]
        data["label"] = pa.array(labels, pa.int64())
        data["class_name"] = [parts[0] for _, parts in rows]
        data["class_index"] = pa.array(labels, pa.int64())
        payload.append("label")
        metadata_columns += ["class_name", "class_index"]

    return _make_leaf(
        pa.table(data),
        kind="folder",
        dataset_name=name,
        split=split if split is not None else "",
        metadata_columns=metadata_columns,
        path_columns=("path",),
        stat_root=os.fspath(root_path),
        stat_assets=stat_assets,
        digest_header={
            "layout": resolved_layout,
            "classes": list(class_to_index) if labeled else None,
            "extensions": "all" if exts is None else sorted(exts),
            "allow_symlinks": allow_symlinks,
        },
        digest_row_columns=(_EXAMPLE_ID, "label") if labeled else (_EXAMPLE_ID,),
        payload_columns=payload,
    )


def _jsonl_scalar_kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    raise ValueError(f"unsupported JSONL value {value!r}")


def _promote_scalar(a: str, b: str) -> str:
    if a == "null":
        return b
    if b == "null" or a == b:
        return a
    if {a, b} == {"int", "float"}:
        return "float"
    return "str"


def _promote_list(a: str, b: str, column: str) -> str:
    if a == "null":
        return b
    if b == "null" or a == b:
        return a
    if {a, b} == {"int", "float"}:
        return "float"
    raise ValueError(
        f"JSONL column {column!r} mixes list element types {a!r} and {b!r}."
    )


_JSONL_ARROW_TYPES: dict[str, pa.DataType] = {
    "null": pa.null(),
    "bool": pa.bool_(),
    "int": pa.int64(),
    "float": pa.float64(),
    "str": pa.string(),
}

_JSONL_LIST_NUMPY_DTYPES: dict[str, Any] = {
    "bool": np.bool_,
    "int": np.int64,
    "float": np.float64,
}


def _jsonl_text(value: Any) -> Any:
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value)


class _JsonlSchemaTracker:
    """Single-pass JSONL column type-promotion lattice shared by eager and lazy readers."""

    def __init__(self) -> None:
        self.kinds: dict[str, tuple[bool, str]] = {}

    def observe_row(
        self, row: Mapping[str, Any], *, path: Path, line_no: int
    ) -> list[str]:
        """Observe one decoded JSONL row and return any keys promoted to lists on this row."""
        promoted_to_list: list[str] = []
        for key, value in row.items():
            if key not in self.kinds:
                self.kinds[key] = (False, "null")
            is_list, kind = self.kinds[key]
            try:
                if isinstance(value, list):
                    if not is_list and kind != "null":
                        raise ValueError("mixes scalars and lists")
                    elem = "null"
                    for item in value:
                        if isinstance(item, (list, dict)):
                            raise ValueError("holds nested lists or objects")
                        elem = _promote_list(elem, _jsonl_scalar_kind(item), key)
                    if not is_list:
                        promoted_to_list.append(key)
                    self.kinds[key] = (True, _promote_list(kind, elem, key))
                elif isinstance(value, dict):
                    raise ValueError("holds nested objects")
                else:
                    value_kind = _jsonl_scalar_kind(value)
                    if is_list and value_kind != "null":
                        raise ValueError("mixes scalars and lists")
                    if not is_list:
                        self.kinds[key] = (False, _promote_scalar(kind, value_kind))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: column {key!r} {exc}.") from None
        return promoted_to_list

    def resolve_columns(
        self,
        *,
        scalar_pinned: set[str],
        list_string_allowed: set[str],
    ) -> tuple[pa.Schema, tuple[tuple[str, bool, str, bool], ...]]:
        """Resolve Arrow schema and per-column coercion specs ``(name, is_list, kind, pin_text)``."""
        fields: list[pa.Field] = []
        specs: list[tuple[str, bool, str, bool]] = []
        for key, (is_list, kind) in self.kinds.items():
            if is_list:
                if key in scalar_pinned:
                    raise ValueError(
                        f"JSONL column {key!r} must hold strings, not lists."
                    )
                if key in list_string_allowed:
                    if kind not in ("str", "null"):
                        raise TypeError(
                            f"JSONL column {key!r} with class_to_index must hold strings "
                            f"or string lists; got list of {kind}."
                        )
                    # Promote all-empty [] splits (list<null>) to list<string>.
                    resolved_kind = "str"
                    fields.append(pa.field(key, pa.list_(pa.string())))
                    specs.append((key, True, resolved_kind, False))
                else:
                    fields.append(pa.field(key, pa.list_(_JSONL_ARROW_TYPES[kind])))
                    specs.append((key, True, kind, False))
            elif key in scalar_pinned or key in list_string_allowed or kind == "str":
                fields.append(pa.field(key, pa.string()))
                specs.append((key, False, "str", True))
            elif kind == "float":
                fields.append(pa.field(key, pa.float64()))
                specs.append((key, False, "float", False))
            else:
                fields.append(pa.field(key, _JSONL_ARROW_TYPES[kind]))
                specs.append((key, False, kind, False))
        return pa.schema(fields), tuple(specs)


def _coerce_jsonl_column(
    values: Sequence[Any],
    *,
    is_list: bool,
    kind: str,
    pin_text: bool,
) -> pa.Array:
    if is_list:
        return pa.array(values, pa.list_(_JSONL_ARROW_TYPES[kind]))
    if pin_text:
        return pa.array([_jsonl_text(v) for v in values], pa.string())
    if kind == "float":
        return pa.array([None if v is None else float(v) for v in values], pa.float64())
    return pa.array(values, _JSONL_ARROW_TYPES[kind])


def _coerce_jsonl_cell(
    value: Any,
    *,
    is_list: bool,
    kind: str,
    pin_text: bool,
    field_type: pa.DataType,
) -> Any:
    if value is None:
        return None
    if is_list:
        np_dtype = _JSONL_LIST_NUMPY_DTYPES.get(kind)
        if np_dtype is not None:
            if None not in value:
                return np.asarray(value, dtype=np_dtype)
            return arrow_cell_value(pa.array([value], field_type), 0)
        return list(value)
    if pin_text:
        return _jsonl_text(value)
    if kind == "float":
        return float(value)
    return value


def _iter_jsonl_rows(
    path: Path,
    hasher: Any,
) -> Iterator[tuple[int, int, int, dict[str, Any]]]:
    """Stream ``(line_no, byte_offset, byte_length, decoded_dict)`` with bounded line reads."""
    offset = 0
    line_no = 0
    with path.open("rb") as handle:
        while True:
            raw_line = handle.readline(MAX_JSONL_LINE_BYTES + 1)
            if not raw_line:
                break
            line_no += 1
            if len(raw_line) > MAX_JSONL_LINE_BYTES:
                raise ValueError(
                    f"{path}:{line_no}: JSONL line exceeds MAX_JSONL_LINE_BYTES "
                    f"({MAX_JSONL_LINE_BYTES} bytes)."
                )
            hasher.update(raw_line)
            line_offset = offset
            line_length = len(raw_line)
            offset += line_length
            if not raw_line.strip():
                continue
            try:
                text = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid UTF-8 ({exc}).") from exc
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc}).") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: JSONL lines must be objects.")
            yield line_no, line_offset, line_length, row


def _read_jsonl(
    path: Path,
    scalar_pinned: set[str],
    list_string_allowed: set[str],
) -> tuple[pa.Table, str]:
    values: dict[str, list[Any]] = {}
    tracker = _JsonlSchemaTracker()
    hasher = hashlib.sha256()
    num_rows = 0
    for line_no, _offset, _length, row in _iter_jsonl_rows(path, hasher):
        tracker.observe_row(row, path=path, line_no=line_no)
        for key, value in row.items():
            if key not in values:
                values[key] = [None] * num_rows
            values[key].append(value)
        num_rows += 1
        for column in values.values():
            if len(column) < num_rows:
                column.append(None)
    if num_rows == 0:
        raise ValueError(f"JSONL manifest {os.fspath(path)!r} has no rows.")
    if not values:
        raise ValueError(f"JSONL manifest {os.fspath(path)!r} has no columns.")

    _schema, col_specs = tracker.resolve_columns(
        scalar_pinned=scalar_pinned,
        list_string_allowed=list_string_allowed,
    )
    arrays = {
        key: _coerce_jsonl_column(
            values[key], is_list=is_list, kind=kind, pin_text=pin_text
        )
        for key, is_list, kind, pin_text in col_specs
    }
    return pa.table(arrays), hasher.hexdigest()


class LazyJsonlRecordSource:
    """Random-access ``RecordSource`` reading JSONL payloads lazily via byte-offset spans.

    Holds only compact ``(byte_offset: int64, byte_length: int32)`` row spans plus a
    minimal in-memory ``TabularRecordSource`` for resolved metadata, ``example_id``, and
    ``path_columns``. Emits bit-identical ``source_digest()``, ``describe_source()``,
    ``record_keys()``, and record values to in-memory ``TabularRecordSource``.
    """

    def __init__(
        self,
        manifest_path: str | os.PathLike[str],
        *,
        offsets: np.ndarray,
        lengths: np.ndarray,
        schema: pa.Schema,
        col_specs: tuple[tuple[str, bool, str, bool], ...],
        meta: TabularRecordSource,
        dataset_name: str,
        split: str,
        metadata_pairs: Sequence[tuple[str, str]],
        path_columns: Sequence[str],
        digest_header: Mapping[str, Any],
        stat_assets: bool = False,
    ) -> None:
        self._manifest_path = os.fspath(manifest_path)
        off_arr = np.array(offsets, dtype=np.int64, copy=True)
        len_arr = np.array(lengths, dtype=np.int32, copy=True)
        off_arr.setflags(write=False)
        len_arr.setflags(write=False)
        self._offsets = off_arr
        self._lengths = len_arr
        self._num_rows = int(off_arr.shape[0])
        self._schema = schema
        self._col_specs = col_specs
        self._meta = meta
        self._kind: TabularSourceKind = "manifest"
        self._dataset_name = require_str(dataset_name, name="dataset_name")
        self._split = require_str(split, name="split")
        self._payload = tuple(schema.names)
        self._metadata_pairs = tuple(metadata_pairs)
        self._path_columns = tuple(path_columns)
        self._path_col_set = frozenset(self._path_columns)
        self._col_spec_map = {
            name: (is_list, kind, pin_text, schema.field(name).type)
            for name, is_list, kind, pin_text in col_specs
        }
        self._digest_header = dict(digest_header)
        self._stat_assets = require_bool(stat_assets, name="stat_assets")
        self._memo_digest: str | None = None
        self._init_runtime()

    def _init_runtime(self) -> None:
        self._lock = threading.Lock()
        self._fd_holder: list[int | None] = [None]
        self._fd_pid: int | None = None
        self._closed = False
        self._finalizer = weakref.finalize(self, _close_fd_holder, self._fd_holder)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        for key in ("_lock", "_fd_holder", "_fd_pid", "_finalizer"):
            state.pop(key, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        closed = bool(state.pop("_closed", False))
        self.__dict__.update(state)
        self._init_runtime()
        self._closed = closed

    def __enter__(self) -> LazyJsonlRecordSource:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("LazyJsonlRecordSource is closed.")

    def _get_fd_locked(self) -> int:
        self._require_open()
        pid = os.getpid()
        fd = self._fd_holder[0]
        if fd is not None and self._fd_pid == pid:
            return fd
        if fd is not None:
            _close_fd_holder(self._fd_holder)
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        new_fd = os.open(self._manifest_path, flags)
        self._fd_holder[0] = new_fd
        self._fd_pid = pid
        return new_fd

    def _get_fd(self) -> int:
        self._require_open()
        pid = os.getpid()
        fd = self._fd_holder[0]
        if fd is not None and self._fd_pid == pid:
            return fd
        with self._lock:
            return self._get_fd_locked()

    def release_handles(self) -> None:
        """Close the per-process file descriptor without marking the source closed."""
        with self._lock:
            _close_fd_holder(self._fd_holder)
            self._fd_pid = None

    def close(self) -> None:
        """Close the file descriptor permanently (post-close reads raise ``RuntimeError``)."""
        with self._lock:
            self._closed = True
            _close_fd_holder(self._fd_holder)
            self._fd_pid = None
        self._finalizer.detach()

    def _read_line_bytes(self, idx: int) -> bytes:
        offset = int(self._offsets[idx])
        length = int(self._lengths[idx])
        if hasattr(os, "pread"):
            fd = self._get_fd()
            chunks: list[bytes] = []
            remaining = length
            pos = offset
            while remaining > 0:
                chunk = os.pread(fd, remaining, pos)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
                pos += len(chunk)
            raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        else:
            with self._lock:
                fd = self._get_fd_locked()
                os.lseek(fd, offset, os.SEEK_SET)
                chunks = []
                remaining = length
                while remaining > 0:
                    chunk = os.read(fd, remaining)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
                raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        if len(raw) != length:
            raise RuntimeError(
                f"Short read on JSONL manifest {self._manifest_path!r} at offset "
                f"{offset}: expected {length} bytes, got {len(raw)}."
            )
        return raw

    @property
    def kind(self) -> TabularSourceKind:
        return self._kind

    @property
    def dataset_name(self) -> str:
        return self._dataset_name

    @property
    def split(self) -> str:
        return self._split

    @property
    def schema(self) -> pa.Schema:
        return self._schema

    @property
    def table(self) -> pa.Table:
        """Materialize the full ``pyarrow.Table`` on demand without caching it on ``self``."""
        self._require_open()
        meta_table = self._meta.table
        lazy_names = [name for name in self._payload if name not in self._path_col_set]
        buffered: dict[str, list[Any]] = {name: [] for name in lazy_names}
        for idx in range(self._num_rows):
            row = json.loads(self._read_line_bytes(idx).decode("utf-8"))
            for name in lazy_names:
                buffered[name].append(row.get(name))
        arrays: dict[str, pa.Array | pa.ChunkedArray] = {}
        for name in self._payload:
            if name in self._path_col_set:
                arrays[name] = meta_table.column(name)
            else:
                is_list, kind, pin_text, _field_type = self._col_spec_map[name]
                arrays[name] = _coerce_jsonl_column(
                    buffered[name], is_list=is_list, kind=kind, pin_text=pin_text
                )
        return pa.table(arrays)

    def __len__(self) -> int:
        return self._num_rows

    def __getitem__(self, index: int) -> dict[str, Any]:
        self._require_open()
        idx = normalize_record_index(index, self._num_rows)
        raw = self._read_line_bytes(idx)
        row = json.loads(raw.decode("utf-8"))
        meta_row = self._meta[idx]
        record: dict[str, Any] = {}
        for name in self._payload:
            if name in self._path_col_set:
                record[name] = meta_row[name]
            else:
                is_list, kind, pin_text, field_type = self._col_spec_map[name]
                record[name] = _coerce_jsonl_cell(
                    row.get(name),
                    is_list=is_list,
                    kind=kind,
                    pin_text=pin_text,
                    field_type=field_type,
                )
        record[METADATA_KEY] = meta_row[METADATA_KEY]
        return record

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        self._require_open()
        return self._meta.get_record_metadata(index)

    def metadata_column_paths(self) -> dict[str, tuple[str, ...]]:
        return self._meta.metadata_column_paths()

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        self._require_open()
        return self._meta.iter_metadata_batches(columns)

    def record_keys(self) -> frozenset[str]:
        return frozenset(self._payload) | {METADATA_KEY}

    def _iter_stat_entries(self) -> Iterable[Any]:
        return self._meta._iter_stat_entries()

    def _digest_header_payload(self) -> dict[str, Any]:
        return _tabular_digest_header_payload(
            kind=self._kind,
            dataset_name=self._dataset_name,
            split=self._split,
            num_rows=self._num_rows,
            schema=self._schema,
            payload_columns=self._payload,
            metadata_pairs=self._metadata_pairs,
            digest_header=self._digest_header,
        )

    def provenance(self) -> SourceProvenance:
        prov, self._memo_digest = _compute_tabular_provenance(
            mode="verified",
            header_payload=self._digest_header_payload(),
            stat_assets=self._stat_assets,
            fingerprint=None,
            memo_digest=self._memo_digest,
            iter_digest_rows=(),
            iter_stat_entries=self._iter_stat_entries(),
        )
        return prov

    def source_digest(self) -> str:
        digest = self.provenance().digest
        assert digest is not None
        return digest

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "tabular",
            "source_kind": self._kind,
            "dataset": self._dataset_name,
            "split": self._split,
            "num_examples": self._num_rows,
            "provenance": "verified",
            "columns": list(self._payload),
        }


def _validate_and_resolve_manifest_paths(
    schema: pa.Schema,
    *,
    explicit_paths: tuple[str, ...] | None,
    explicit_strings: tuple[str, ...] | None,
    candidates: set[str],
) -> list[str]:
    """Validate requested path/string columns exist and resolve effective path columns."""
    names = set(schema.names)
    for col_label, requested in (
        ("path_columns", explicit_paths),
        ("string_columns", explicit_strings),
    ):
        missing = sorted(set(requested or ()) - names)
        if missing:
            raise ValueError(
                f"{col_label} {missing} not found in manifest columns {sorted(names)}."
            )
    if explicit_paths is not None:
        return list(explicit_paths)
    return [
        col_name
        for col_name in schema.names
        if col_name in candidates
        and (
            pa.types.is_string(schema.field(col_name).type)
            or pa.types.is_null(schema.field(col_name).type)
        )
    ]


def _resolve_manifest_split_label(
    manifest_path: Path,
    *,
    split: str | None,
    split_column: str | None,
    has_split_col: bool,
    total_rows: int,
    has_null: bool,
    has_nonnull: bool,
    available: Sequence[str],
    matched_rows: int,
) -> str:
    """Validate manifest split tagging parity across eager and lazy JSONL loaders."""
    if not has_split_col:
        if split is not None:
            raise ValueError(
                f"Manifest {os.fspath(manifest_path)!r} has no split column; omit split."
            )
        return ""
    if has_null and has_nonnull:
        raise ValueError(
            f"Manifest {os.fspath(manifest_path)!r} mixes rows with and without a "
            f"{split_column!r} value; tag every row or none."
        )
    if total_rows == 0:
        return split or ""
    if has_nonnull:
        if split is None:
            raise ValueError(
                f"Manifest {os.fspath(manifest_path)!r} is split-tagged "
                f"({split_column!r}: {list(available)}); pass split=..."
            )
        if matched_rows == 0:
            raise ValueError(
                f"Manifest {os.fspath(manifest_path)!r} has no rows with "
                f"{split_column!r} == {split!r} (available: {list(available)})."
            )
        return split
    if split is not None:
        raise ValueError(
            f"Manifest {os.fspath(manifest_path)!r} has no {split_column!r} values; "
            "omit split."
        )
    return ""


def _build_manifest_digest_header(
    *,
    manifest_sha256: str,
    base: Path,
    manifest_path: Path,
    fmt: ManifestFormat,
    split_column: str | None,
    resolved_paths: list[str],
    pinned: set[str],
    names: set[str],
    allow_symlinks: bool,
    allow_external_paths: bool,
) -> dict[str, Any]:
    return {
        "manifest_sha256": manifest_sha256,
        "base_dir": _manifest_relative_base(base, manifest_path),
        "format": fmt,
        "split_column": split_column,
        "path_columns": resolved_paths,
        "pinned_string_columns": sorted(pinned & names),
        "allow_symlinks": allow_symlinks,
        "allow_external_paths": allow_external_paths,
    }


def _index_lazy_jsonl(
    manifest_path: Path,
    *,
    dataset_name: str,
    split: str | None,
    split_column: str | None,
    explicit_paths: tuple[str, ...] | None,
    explicit_strings: tuple[str, ...] | None,
    candidates: set[str],
    scalar_pinned: set[str],
    list_string_allowed: set[str],
    pinned: set[str],
    base: Path,
    allow_symlinks: bool,
    allow_external_paths: bool,
    stat_assets: bool,
    metadata_columns: Sequence[str] | Mapping[str, str] | None,
    excluded_text: frozenset[str],
) -> LazyJsonlRecordSource:
    label = f"manifest source {dataset_name!r}"
    requested_meta = parse_metadata_columns_spec(
        metadata_columns,
        label=label,
        identity_keys=IDENTITY_METADATA_KEYS,
    )
    always_keep = {_EXAMPLE_ID} | candidates
    if requested_meta is not None:
        explicit_keep: set[str] | None = {
            src for _, src in requested_meta
        } | always_keep
        skip_cols: set[str] = set()
    else:
        explicit_keep = None
        skip_cols = (
            set(excluded_text) | set(RESERVED_METADATA_KEYS) | {METADATA_KEY}
        ) - always_keep

    tracker = _JsonlSchemaTracker()
    hasher = hashlib.sha256()
    row_offsets: list[int] = []
    row_lengths: list[int] = []
    buffered: dict[str, list[Any]] = {}
    total_rows = 0
    matched_rows = 0
    split_seen_null = False
    split_seen_nonnull = False
    available_splits: set[str] = set()

    for line_no, line_offset, line_length, row in _iter_jsonl_rows(
        manifest_path, hasher
    ):
        promoted_lists = tracker.observe_row(row, path=manifest_path, line_no=line_no)
        if explicit_keep is None:
            for col in promoted_lists:
                if col not in always_keep:
                    buffered.pop(col, None)
                    skip_cols.add(col)

        total_rows += 1
        row_matches = True
        if split_column is not None:
            split_raw = row.get(split_column)
            if split_raw is None:
                split_seen_null = True
                if split is not None:
                    row_matches = False
            elif not isinstance(split_raw, list):
                split_val = _jsonl_text(split_raw)
                split_seen_nonnull = True
                available_splits.add(split_val)
                if split is not None and split_val != split:
                    row_matches = False

        if row_matches:
            row_offsets.append(line_offset)
            row_lengths.append(line_length)
            for key, value in row.items():
                if explicit_keep is not None:
                    if key not in explicit_keep:
                        continue
                elif key in skip_cols:
                    continue
                if key not in buffered:
                    buffered[key] = [None] * matched_rows
                buffered[key].append(value)
            matched_rows += 1
            for col_vals in buffered.values():
                if len(col_vals) < matched_rows:
                    col_vals.append(None)

    if total_rows == 0:
        raise ValueError(f"JSONL manifest {os.fspath(manifest_path)!r} has no rows.")
    if not tracker.kinds:
        raise ValueError(f"JSONL manifest {os.fspath(manifest_path)!r} has no columns.")

    manifest_sha256 = hasher.hexdigest()
    full_schema, col_specs = tracker.resolve_columns(
        scalar_pinned=scalar_pinned,
        list_string_allowed=list_string_allowed,
    )
    names = set(full_schema.names)
    if METADATA_KEY in names:
        raise ValueError(
            "A 'metadata' column would be overwritten by source metadata; rename it "
            "or select metadata via metadata_columns."
        )
    resolved_paths = _validate_and_resolve_manifest_paths(
        full_schema,
        explicit_paths=explicit_paths,
        explicit_strings=explicit_strings,
        candidates=candidates,
    )
    split_label = _resolve_manifest_split_label(
        manifest_path,
        split=split,
        split_column=split_column,
        has_split_col=(split_column is not None and split_column in names),
        total_rows=total_rows,
        has_null=split_seen_null,
        has_nonnull=split_seen_nonnull,
        available=sorted(available_splits),
        matched_rows=matched_rows,
    )

    # Promote resolved path columns to pa.string() in full_schema to match _resolve_path_columns.
    resolved_path_set = set(resolved_paths)
    schema_fields = [
        pa.field(field.name, pa.string()) if field.name in resolved_path_set else field
        for field in full_schema
    ]
    full_schema = pa.schema(schema_fields)

    pairs = resolve_metadata_columns(
        full_schema,
        metadata_columns,
        excluded=(*resolved_paths, *excluded_text),
        label=label,
    )

    col_spec_lookup = {
        name: (is_list, kind, pin_text) for name, is_list, kind, pin_text in col_specs
    }
    meta_keep_set = (
        {src for _, src in pairs} | ({_EXAMPLE_ID} & names) | resolved_path_set
    )
    meta_cols = [name for name in full_schema.names if name in meta_keep_set]
    if meta_cols:
        meta_arrays: dict[str, pa.Array] = {}
        for name in meta_cols:
            is_list, kind, pin_text = col_spec_lookup[name]
            if name in buffered:
                meta_arrays[name] = _coerce_jsonl_column(
                    buffered[name], is_list=is_list, kind=kind, pin_text=pin_text
                )
            else:
                meta_arrays[name] = pa.nulls(
                    matched_rows, type=full_schema.field(name).type
                )
        meta_table = pa.table(meta_arrays)
    else:
        meta_table = pa.Table.from_batches(
            [pa.record_batch({"_": pa.nulls(matched_rows)}).select([])]
        )

    guard = PathGuard(
        base, allow_symlinks=allow_symlinks, allow_external_paths=allow_external_paths
    )
    meta_table = _resolve_path_columns(meta_table, resolved_paths, guard)
    meta_source = TabularRecordSource(
        meta_table,
        kind="manifest",
        dataset_name=dataset_name,
        split=split_label,
        payload_columns=tuple(resolved_paths),
        metadata_pairs=pairs,
        path_columns=resolved_paths,
        stat_root=os.path.abspath(base),
        stat_assets=stat_assets,
    )
    return LazyJsonlRecordSource(
        manifest_path,
        offsets=np.asarray(row_offsets, dtype=np.int64),
        lengths=np.asarray(row_lengths, dtype=np.int32),
        schema=full_schema,
        col_specs=col_specs,
        meta=meta_source,
        dataset_name=dataset_name,
        split=split_label,
        metadata_pairs=pairs,
        path_columns=resolved_paths,
        stat_assets=stat_assets,
        digest_header=_build_manifest_digest_header(
            manifest_sha256=manifest_sha256,
            base=base,
            manifest_path=manifest_path,
            fmt="jsonl",
            split_column=split_column,
            resolved_paths=resolved_paths,
            pinned=pinned,
            names=names,
            allow_symlinks=allow_symlinks,
            allow_external_paths=allow_external_paths,
        ),
    )


def _read_delimited(path: Path, fmt: ManifestFormat, pinned: set[str]) -> pa.Table:
    delimiter = "\t" if fmt == "tsv" else ","
    # pyarrow.csv drops a leading UTF-8 BOM from the first column name; utf-8-sig
    # matches it so the pinned-string lookup sees the same header names.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle, delimiter=delimiter), None)
    if not header:
        raise ValueError(f"Manifest {os.fspath(path)!r} has no header row.")
    if len(set(header)) != len(header):
        raise ValueError(
            f"Manifest {os.fspath(path)!r} repeats header names: {header}."
        )
    return pa_csv.read_csv(
        path,
        parse_options=pa_csv.ParseOptions(delimiter=delimiter),
        convert_options=pa_csv.ConvertOptions(
            column_types={name: pa.string() for name in pinned if name in header},
            null_values=[""],
            strings_can_be_null=True,
            true_values=["true", "True", "TRUE"],
            false_values=["false", "False", "FALSE"],
            timestamp_parsers=[],
        ),
    )


def _validate_name_tuple(value: Any, *, name: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of column names or None.")
    names = tuple(value)
    for item in names:
        if not isinstance(item, str) or not item:
            raise ValueError(f"{name} entries must be non-empty strings; got {item!r}.")
    return names


def _resolve_path_columns(
    table: pa.Table,
    path_columns: Sequence[str],
    guard: PathGuard,
) -> pa.Table:
    for name in path_columns:
        idx = table.schema.get_field_index(name)
        column = table.column(idx)
        if not (
            pa.types.is_string(column.type)
            or pa.types.is_large_string(column.type)
            or pa.types.is_null(column.type)
        ):
            raise TypeError(
                f"Path column {name!r} must hold strings; got Arrow type {column.type}."
            )
        resolved = [guard.resolve(value, column=name) for value in column.to_pylist()]
        table = table.set_column(idx, name, pa.array(resolved, pa.string()))
    return table


@overload
def from_manifest(
    path: str | os.PathLike[str],
    *,
    split: str | None = None,
    base_dir: str | os.PathLike[str] | None = None,
    format: ManifestFormat = "auto",
    in_memory: JsonlStorageMode = "auto",
    split_column: str | None = "split",
    path_columns: Sequence[str] | None = None,
    string_columns: Sequence[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str | None = None,
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: None = None,
    class_to_index: None = None,
    drop_unmapped: KeepUnmapped = False,
) -> TabularRecordSource | LazyJsonlRecordSource: ...


@overload
def from_manifest(
    path: str | os.PathLike[str],
    *,
    split: str | None = None,
    base_dir: str | os.PathLike[str] | None = None,
    format: ManifestFormat = "auto",
    in_memory: JsonlStorageMode = "auto",
    split_column: str | None = "split",
    path_columns: Sequence[str] | None = None,
    string_columns: Sequence[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str | None = None,
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> TabularRecordSource | LazyJsonlRecordSource | ProjectedRecordSource: ...


def from_manifest(
    path: str | os.PathLike[str],
    *,
    split: str | None = None,
    base_dir: str | os.PathLike[str] | None = None,
    format: ManifestFormat = "auto",
    in_memory: JsonlStorageMode = "auto",
    split_column: str | None = "split",
    path_columns: Sequence[str] | None = None,
    string_columns: Sequence[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str | None = None,
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> TabularRecordSource | LazyJsonlRecordSource | ProjectedRecordSource:
    """Load a CSV, TSV (``.tsv``/``.tab``), or JSONL manifest as a tabular or lazy JSONL source.

    Relative paths in ``path_columns`` (inferred from columns named or mapped to
    ``path``, ``image``, ``mask``, ``panoptic_mask``, or ``audio``) resolve against
    ``base_dir`` (default: the manifest's directory) and may not escape it or traverse
    symlinks unless allowed. Split-tagged manifests require ``split``; manifests mixing
    tagged and untagged rows are rejected. ID-like columns stay strings. For JSONL,
    ``in_memory="auto"`` switches to byte-offset ``LazyJsonlRecordSource`` at >= 16 MiB
    (explicit ``in_memory=False`` is supported only for JSONL). Returns the leaf, or
    ``project(leaf, ...)`` when projection kwargs are given.
    """
    validate_literal(format, ManifestFormat, name="format")
    if isinstance(in_memory, bool):
        resolved_in_memory: bool | None = in_memory
    elif isinstance(in_memory, str):
        if in_memory != "auto":
            raise ValueError(
                f"in_memory must be True, False, or 'auto'; got {in_memory!r}."
            )
        resolved_in_memory = None
    else:
        raise TypeError(
            f"in_memory must be a bool or 'auto'; got {type(in_memory).__name__}."
        )
    for flag, label in (
        (allow_symlinks, "allow_symlinks"),
        (allow_external_paths, "allow_external_paths"),
        (stat_assets, "stat_assets"),
    ):
        require_bool(flag, name=label)
    manifest_path = Path(os.fspath(path)).expanduser().absolute()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest {os.fspath(manifest_path)!r} does not exist."
        )
    fmt: ManifestFormat = format
    if fmt == "auto":
        suffix_fmt = _MANIFEST_SUFFIX_FORMATS.get(manifest_path.suffix.lower())
        if suffix_fmt is None:
            raise ValueError(
                f"Cannot infer the manifest format of {manifest_path.name!r}; pass "
                f"format= one of {[f for f in get_args(ManifestFormat) if f != 'auto']}."
            )
        fmt = suffix_fmt
    if resolved_in_memory is False and fmt != "jsonl":
        raise ValueError(
            f"in_memory=False is only supported for format='jsonl'; got format={fmt!r}."
        )
    manifest_size = manifest_path.stat().st_size
    if manifest_size == 0:
        raise ValueError(f"Manifest {os.fspath(manifest_path)!r} is empty.")
    use_in_memory = (
        True
        if fmt != "jsonl"
        else (
            manifest_size < _LAZY_JSONL_AUTO_THRESHOLD_BYTES
            if resolved_in_memory is None
            else resolved_in_memory
        )
    )
    if split is not None:
        require_str(split, name="split", allow_empty=False)
    if split_column is not None:
        require_str(split_column, name="split_column", allow_empty=False)
    explicit_paths = _validate_name_tuple(path_columns, name="path_columns")
    explicit_strings = _validate_name_tuple(string_columns, name="string_columns")
    mapping = dict(columns) if isinstance(columns, Mapping) else {}
    excluded_text = excluded_text_columns(columns)

    if explicit_paths is None:
        candidates = {mapping[key] for key in _CANONICAL_PATH_KEYS if key in mapping}
        candidates |= {
            key for key in _CANONICAL_PATH_KEYS if key not in mapping.values()
        }
    else:
        candidates = set(explicit_paths)
    scalar_pinned = set(candidates)
    scalar_pinned |= set(
        explicit_strings if explicit_strings is not None else _DEFAULT_STRING_COLUMNS
    )
    if split_column is not None:
        scalar_pinned.add(split_column)
    label_column = mapping.get("label", "label") if class_to_index is not None else None
    list_string_allowed = (
        {label_column}
        if label_column is not None and label_column not in scalar_pinned
        else set()
    )
    pinned = scalar_pinned | ({label_column} if label_column is not None else set())

    base = (
        Path(os.fspath(base_dir)).expanduser().absolute()
        if base_dir is not None
        else manifest_path.parent
    )
    name = dataset_name if dataset_name is not None else manifest_path.stem
    require_str(name, name="dataset_name")

    if fmt == "jsonl" and not use_in_memory:
        lazy_leaf = _index_lazy_jsonl(
            manifest_path,
            dataset_name=name,
            split=split,
            split_column=split_column,
            explicit_paths=explicit_paths,
            explicit_strings=explicit_strings,
            candidates=candidates,
            scalar_pinned=scalar_pinned,
            list_string_allowed=list_string_allowed,
            pinned=pinned,
            base=base,
            allow_symlinks=allow_symlinks,
            allow_external_paths=allow_external_paths,
            stat_assets=stat_assets,
            metadata_columns=metadata_columns,
            excluded_text=excluded_text,
        )
        return maybe_project(
            lazy_leaf,
            columns=columns,
            class_to_index=class_to_index,
            drop_unmapped=drop_unmapped,
        )

    if fmt == "jsonl":
        table, manifest_sha256 = _read_jsonl(
            manifest_path, scalar_pinned, list_string_allowed
        )
    else:
        table = _read_delimited(manifest_path, fmt, pinned)
        manifest_sha256 = file_sha256(manifest_path)
    names = set(table.schema.names)
    resolved_paths = _validate_and_resolve_manifest_paths(
        table.schema,
        explicit_paths=explicit_paths,
        explicit_strings=explicit_strings,
        candidates=candidates,
    )

    has_split_col = split_column is not None and split_column in names
    total_rows = table.num_rows
    has_null = False
    has_nonnull = False
    available_splits: list[str] = []
    if has_split_col:
        assert split_column is not None
        split_values = table.column(split_column)
        null_count = split_values.null_count
        has_null = null_count > 0
        has_nonnull = null_count < total_rows
        if total_rows > 0 and null_count == 0:
            available_splits = sorted(set(pc.unique(split_values).to_pylist()))
            if split is not None:
                table = table.filter(pc.equal(split_values, split))
    split_label = _resolve_manifest_split_label(
        manifest_path,
        split=split,
        split_column=split_column,
        has_split_col=has_split_col,
        total_rows=total_rows,
        has_null=has_null,
        has_nonnull=has_nonnull,
        available=available_splits,
        matched_rows=table.num_rows,
    )

    guard = PathGuard(
        base, allow_symlinks=allow_symlinks, allow_external_paths=allow_external_paths
    )
    table = _resolve_path_columns(table, resolved_paths, guard)
    leaf = _make_leaf(
        table,
        kind="manifest",
        dataset_name=name,
        split=split_label,
        metadata_columns=metadata_columns,
        path_columns=resolved_paths,
        excluded_metadata_columns=excluded_text,
        # PathGuard normalizes cells with abspath; a root keeping ".." segments would
        # never prefix them and stat entries would fall back to host-absolute paths.
        stat_root=os.path.abspath(base),
        stat_assets=stat_assets,
        digest_header=_build_manifest_digest_header(
            manifest_sha256=manifest_sha256,
            base=base,
            manifest_path=manifest_path,
            fmt=fmt,
            split_column=split_column,
            resolved_paths=resolved_paths,
            pinned=pinned,
            names=names,
            allow_symlinks=allow_symlinks,
            allow_external_paths=allow_external_paths,
        ),
    )
    return maybe_project(
        leaf,
        columns=columns,
        class_to_index=class_to_index,
        drop_unmapped=drop_unmapped,
    )


def _manifest_relative_base(base: Path, manifest_path: Path) -> str:
    """``base`` relative to the manifest directory, so the digest is mount-independent."""
    try:
        return Path(os.path.relpath(base, manifest_path.parent)).as_posix()
    except ValueError:
        # Windows paths on different drives have no relative form.
        return base.as_posix()


def _arrow_column(name: str, values: Any) -> pa.Array | pa.ChunkedArray:
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        return values
    if isinstance(values, (str, bytes)) or not isinstance(
        values, (Sequence, np.ndarray)
    ):
        raise TypeError(
            f"Column {name!r} must be a sequence or array of values; got "
            f"{type(values).__name__}."
        )
    try:
        return pa.array(values)
    except (pa.ArrowException, TypeError, ValueError) as exc:
        raise TypeError(
            f"Column {name!r} cannot be stored as an Arrow column ({exc}). Use "
            "xylax.sources.wrap(...) for Python objects such as decoded arrays."
        ) from exc


def _table_from_columns(columns_map: Mapping[str, Any]) -> pa.Table:
    if not columns_map:
        raise ValueError("At least one column is required.")
    arrays: dict[str, pa.Array | pa.ChunkedArray] = {}
    for name, values in columns_map.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"Column names must be non-empty strings; got {name!r}.")
        arrays[name] = _arrow_column(name, values)
    lengths = {name: len(array) for name, array in arrays.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Columns must have equal lengths; got {lengths}.")
    return pa.table(arrays)


def _python_table_source(
    table: pa.Table,
    *,
    kind: TabularSourceKind,
    path_columns: Sequence[str],
    base_dir: str | os.PathLike[str] | None,
    allow_symlinks: bool,
    allow_external_paths: bool,
    stat_assets: bool,
    dataset_name: str,
    split: str,
    metadata_columns: Sequence[str] | Mapping[str, str] | None,
    excluded_metadata_columns: Collection[str] = (),
) -> TabularRecordSource:
    for flag, label in (
        (allow_symlinks, "allow_symlinks"),
        (allow_external_paths, "allow_external_paths"),
        (stat_assets, "stat_assets"),
    ):
        require_bool(flag, name=label)
    require_str(dataset_name, name="dataset_name")
    require_str(split, name="split")
    paths = _validate_name_tuple(path_columns, name="path_columns") or ()
    missing = sorted(set(paths) - set(table.schema.names))
    if missing:
        raise ValueError(
            f"path_columns {missing} not found in columns {table.schema.names}."
        )
    base = (
        None if base_dir is None else Path(os.fspath(base_dir)).expanduser().absolute()
    )
    guard = PathGuard(
        base, allow_symlinks=allow_symlinks, allow_external_paths=allow_external_paths
    )
    table = _resolve_path_columns(table, paths, guard)
    return _make_leaf(
        table,
        kind=kind,
        dataset_name=dataset_name,
        split=split,
        metadata_columns=metadata_columns,
        path_columns=paths,
        excluded_metadata_columns=excluded_metadata_columns,
        stat_root=None if base is None else os.path.abspath(base),
        stat_assets=stat_assets,
        digest_header={
            "path_columns": list(paths),
            "allow_symlinks": allow_symlinks,
            "allow_external_paths": allow_external_paths,
        },
        digest_row_columns=tuple(table.schema.names),
        # Relative cells resolve against base_dir (else the working directory), so
        # hashing them relative to that root keeps the digest mount-independent.
        digest_path_root=os.path.abspath(base) if base is not None else os.getcwd(),
    )


@overload
def from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    path_columns: Sequence[str] = (),
    base_dir: str | os.PathLike[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str = "records",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: None = None,
    class_to_index: None = None,
    drop_unmapped: KeepUnmapped = False,
) -> TabularRecordSource: ...


@overload
def from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    path_columns: Sequence[str] = (),
    base_dir: str | os.PathLike[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str = "records",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> TabularRecordSource | ProjectedRecordSource: ...


def from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    path_columns: Sequence[str] = (),
    base_dir: str | os.PathLike[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str = "records",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> TabularRecordSource | ProjectedRecordSource:
    """Build a ``TabularRecordSource`` from record dicts (missing keys become ``None``).

    Values must be Arrow-representable (scalars, strings, bytes, flat lists); use
    ``wrap(...)`` for arbitrary Python objects. ``path_columns`` are resolved against
    ``base_dir`` when set (which may not be escaped unless ``allow_external_paths``)
    and never follow symlinks unless ``allow_symlinks``.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings.")
    keys: dict[str, None] = {}
    for idx, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"records[{idx}] must be a mapping; got {type(record).__name__}."
            )
        keys.update(dict.fromkeys(record))
    columns_map = {key: [record.get(key) for record in records] for key in keys}
    leaf = _python_table_source(
        _table_from_columns(columns_map),
        kind="records",
        path_columns=path_columns,
        base_dir=base_dir,
        allow_symlinks=allow_symlinks,
        allow_external_paths=allow_external_paths,
        stat_assets=stat_assets,
        dataset_name=dataset_name,
        split=split,
        metadata_columns=metadata_columns,
        excluded_metadata_columns=excluded_text_columns(columns),
    )
    return maybe_project(
        leaf,
        columns=columns,
        class_to_index=class_to_index,
        drop_unmapped=drop_unmapped,
    )


@overload
def from_columns(
    columns_map: Mapping[str, Any],
    *,
    path_columns: Sequence[str] = (),
    base_dir: str | os.PathLike[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str = "columns",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: None = None,
    class_to_index: None = None,
    drop_unmapped: KeepUnmapped = False,
) -> TabularRecordSource: ...


@overload
def from_columns(
    columns_map: Mapping[str, Any],
    *,
    path_columns: Sequence[str] = (),
    base_dir: str | os.PathLike[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str = "columns",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> TabularRecordSource | ProjectedRecordSource: ...


def from_columns(
    columns_map: Mapping[str, Any],
    *,
    path_columns: Sequence[str] = (),
    base_dir: str | os.PathLike[str] | None = None,
    allow_symlinks: bool = False,
    allow_external_paths: bool = False,
    stat_assets: bool = False,
    dataset_name: str = "columns",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> TabularRecordSource | ProjectedRecordSource:
    """Build a ``TabularRecordSource`` from equal-length columns (lists, arrays, Arrow)."""
    if not isinstance(columns_map, Mapping):
        raise TypeError(
            f"columns_map must be a mapping of column names to values; got "
            f"{type(columns_map).__name__}."
        )
    leaf = _python_table_source(
        _table_from_columns(columns_map),
        kind="columns",
        path_columns=path_columns,
        base_dir=base_dir,
        allow_symlinks=allow_symlinks,
        allow_external_paths=allow_external_paths,
        stat_assets=stat_assets,
        dataset_name=dataset_name,
        split=split,
        metadata_columns=metadata_columns,
        excluded_metadata_columns=excluded_text_columns(columns),
    )
    return maybe_project(
        leaf,
        columns=columns,
        class_to_index=class_to_index,
        drop_unmapped=drop_unmapped,
    )


@overload
def from_arrow_table(
    table: pa.Table,
    *,
    fingerprint: str | None = None,
    dataset_name: str = "arrow_table",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: None = None,
    class_to_index: None = None,
    drop_unmapped: KeepUnmapped = False,
) -> TabularRecordSource: ...


@overload
def from_arrow_table(
    table: pa.Table,
    *,
    fingerprint: str | None = None,
    dataset_name: str = "arrow_table",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> TabularRecordSource | ProjectedRecordSource: ...


def from_arrow_table(
    table: pa.Table,
    *,
    fingerprint: str | None = None,
    dataset_name: str = "arrow_table",
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> TabularRecordSource | ProjectedRecordSource:
    """Serve a caller-owned ``pyarrow.Table`` (e.g. ``pq.read_table(...)``) as records.

    The table is not hashed: a non-empty ``fingerprint`` names its content
    (``"user_fingerprint"`` provenance) and must change whenever the data does;
    without one the source is ``"unverified"`` and cannot back caches or replay.
    """
    if not isinstance(table, pa.Table):
        raise TypeError(
            f"from_arrow_table requires a pyarrow.Table; got {type(table).__name__}."
        )
    if table.num_columns == 0:
        raise ValueError("At least one column is required.")
    fingerprint = validate_fingerprint(fingerprint)
    require_str(dataset_name, name="dataset_name")
    require_str(split, name="split")
    leaf = _make_leaf(
        table,
        kind="arrow_table",
        dataset_name=dataset_name,
        split=split,
        metadata_columns=metadata_columns,
        excluded_metadata_columns=excluded_text_columns(columns),
        fingerprint=fingerprint,
    )
    return maybe_project(
        leaf,
        columns=columns,
        class_to_index=class_to_index,
        drop_unmapped=drop_unmapped,
    )


__all__ = [
    "LazyJsonlRecordSource",
    "MAX_JSONL_LINE_BYTES",
    "TabularRecordSource",
    "TabularSourceKind",
    "from_arrow_table",
    "from_columns",
    "from_folder",
    "from_manifest",
    "from_records",
]
