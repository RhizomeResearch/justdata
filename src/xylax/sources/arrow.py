"""Sharded uncompressed Arrow IPC file source with a bounded per-process handle pool."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Collection, Iterator, Mapping, Sequence
import copy
import glob
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, overload
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from xylax.core._storage import (
    MANIFEST_FILE,
    METADATA_FILE,
    RECORDS_FILE,
    VALID_SCHEMAS,
)
from xylax.core.protocols import SourceProvenance
from xylax.core.sources import (
    normalize_record_index,
    root_relative_posix_path,
    stream_sha256_entries,
)
from xylax.sources._types import (
    IDENTITY_METADATA_KEYS,
    METADATA_KEY,
    CellReader,
    cell_reader,
    constant_string_column,
    example_id_column,
    example_id_value,
    excluded_text_columns,
    metadata_batch_column,
    metadata_cell_value,
    require_bool,
    require_str,
    resolve_metadata_columns,
    schema_entries,
)
from xylax.sources.mapping import (
    KeepUnmapped,
    ProjectedRecordSource,
    maybe_project,
)

_ARROW_MAGIC = b"ARROW1"
_STREAM_CONTINUATION = b"\xff\xff\xff\xff"
# Header magic (6) + padding (2) + footer length (4) + trailing magic (6).
_MIN_FILE_BYTES = 18
_EXAMPLE_ID = "example_id"
_GLOB_CHARS = frozenset("*?[")
_SHARD_IDENTITY_KEYS = (*IDENTITY_METADATA_KEYS, "path")
# Batches that are zero-copy views of a memory-mapped shard cost no heap, so caching
# several spares shuffled reads a batch decode per record. Heap-backed batches (OSFile
# reads, decompressed LZ4/ZSTD shards) evict every other cached batch, so at most one
# is ever held.
_MMAP_CACHED_BATCHES = 32


def _close_pool(pool: OrderedDict[Any, tuple[Any, Any]]) -> None:
    while pool:
        _, (native, _reader) = pool.popitem(last=False)
        native.close()


def _reject_store_path(path: Path) -> None:
    store_dir = (
        path
        if path.is_dir()
        else path.parent
        if path.name in {RECORDS_FILE, METADATA_FILE}
        else None
    )
    if store_dir is not None and (store_dir / MANIFEST_FILE).is_file():
        try:
            schema = json.loads((store_dir / MANIFEST_FILE).read_bytes()).get("schema")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            schema = None
        if schema in VALID_SCHEMAS:
            raise ValueError(
                f"{os.fspath(path)!r} belongs to a {schema} store; open inventories with "
                "xylax.open_inventory(...) or caches through CachePolicy instead of "
                "from_arrow(...)."
            )
    if path.is_dir():
        raise ValueError(
            f"{os.fspath(path)!r} is a directory; pass Arrow IPC file paths or a glob such "
            "as 'shards/*.arrow'."
        )


def _resolve_shard_paths(paths: Any) -> list[Path]:
    if isinstance(paths, (str, os.PathLike)):
        raw = os.path.expanduser(os.fspath(paths))
        if not isinstance(raw, str):
            raise TypeError("paths must be text paths, not bytes.")
        candidate = Path(raw)
        if candidate.exists():
            resolved = [candidate]
        elif isinstance(paths, str) and _GLOB_CHARS & set(raw):
            resolved = [Path(match) for match in sorted(glob.glob(raw))]
            if not resolved:
                raise FileNotFoundError(f"Glob {raw!r} matched no Arrow IPC files.")
        else:
            raise FileNotFoundError(f"Arrow IPC file {raw!r} does not exist.")
    elif isinstance(paths, Sequence) and not isinstance(paths, bytes):
        if not paths:
            raise ValueError("paths must not be empty.")
        resolved = []
        for item in paths:
            if not isinstance(item, (str, os.PathLike)):
                raise TypeError(
                    f"paths entries must be filesystem paths; got {type(item).__name__}."
                )
            candidate = Path(os.path.expanduser(os.fspath(item)))
            if not candidate.exists():
                raise FileNotFoundError(
                    f"Arrow IPC file {os.fspath(candidate)!r} does not exist."
                )
            resolved.append(candidate)
    else:
        raise TypeError(
            "paths must be a path, a glob string, or a sequence of paths; got "
            f"{type(paths).__name__}."
        )
    out: list[Path] = []
    files: set[tuple[int, int]] = set()
    for path in resolved:
        _reject_store_path(path)
        out.append(path.absolute())
        # File identity, not spelling: ``..`` segments and symlinks name the same shard.
        st = path.stat()
        files.add((st.st_dev, st.st_ino))
    if len(files) != len(out):
        raise ValueError("paths must not repeat a shard.")
    return out


def _footer_digest(path: Path) -> tuple[int, str]:
    """Validate Arrow IPC file framing and hash the footer (schema + batch blocks)."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(8)
        if head[:6] != _ARROW_MAGIC:
            found = (
                "an Arrow IPC stream"
                if head[:4] == _STREAM_CONTINUATION
                else "not an Arrow IPC file"
            )
            raise ValueError(
                f"{os.fspath(path)!r} is {found}; from_arrow reads the random-access IPC "
                "file format, so rewrite it with pyarrow.ipc.new_file(...)."
            )
        if size < _MIN_FILE_BYTES:
            raise ValueError(
                f"{os.fspath(path)!r} is too small to be an Arrow IPC file."
            )
        handle.seek(size - 10)
        tail = handle.read(10)
        if tail[4:] != _ARROW_MAGIC:
            raise ValueError(
                f"{os.fspath(path)!r} is missing the Arrow IPC file footer."
            )
        footer_len = int.from_bytes(tail[:4], "little", signed=True)
        if footer_len <= 0 or footer_len > size - _MIN_FILE_BYTES:
            raise ValueError(
                f"{os.fspath(path)!r} has a corrupt Arrow IPC footer length."
            )
        handle.seek(size - 10 - footer_len)
        footer = handle.read(footer_len + 10)
    return size, hashlib.sha256(footer).hexdigest()


def _smallest_scalar_field(schema: pa.Schema) -> int | None:
    """Pick the cheapest column to read when counting rows without ``mmap``."""
    best: tuple[int, int] | None = None
    for idx, field in enumerate(schema):
        dtype = field.type
        if pa.types.is_primitive(dtype):
            cost = dtype.bit_width
        elif pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
            cost = 1 << 20
        else:
            continue
        if best is None or cost < best[0]:
            best = (cost, idx)
    return None if best is None else best[1]


def _open_native(path: str, mmap: bool) -> pa.NativeFile:
    return pa.memory_map(path, "r") if mmap else pa.OSFile(path, "rb")


def _owns_heap(batch: pa.RecordBatch) -> bool:
    # Views into a read-only memory map are immutable; decompressed or realigned buffers
    # are mutable heap allocations.
    return any(
        buf is not None and buf.size and buf.is_mutable
        for column in batch.columns
        for buf in column.buffers()
    )


def _read_options(fields: Sequence[int] | None) -> ipc.IpcReadOptions | None:
    # An empty included_fields list would read every column, so it is never passed.
    if not fields:
        return None
    return ipc.IpcReadOptions(included_fields=list(fields))


def _index_shard(path: Path, mmap: bool) -> tuple[pa.Schema, list[int]]:
    native = _open_native(os.fspath(path), mmap)
    try:
        reader = ipc.open_file(native)
        schema = reader.schema
        if not mmap:
            scalar = _smallest_scalar_field(schema)
            if scalar is not None:
                reader = ipc.open_file(native, options=_read_options([scalar]))
        counts = [
            reader.get_batch(i).num_rows for i in range(reader.num_record_batches)
        ]
    except pa.ArrowInvalid as exc:
        raise ValueError(
            f"{os.fspath(path)!r} is not a readable Arrow IPC file: {exc}"
        ) from exc
    finally:
        native.close()
    return schema, counts


def _without_nested_field_flags(data_type: pa.DataType) -> pa.DataType:
    """Rebuild nested types with nullable, metadata-free child fields."""
    if pa.types.is_struct(data_type):
        return pa.struct(
            [
                pa.field(child.name, _without_nested_field_flags(child.type))
                for child in (data_type.field(i) for i in range(data_type.num_fields))
            ]
        )
    if pa.types.is_map(data_type):
        return pa.map_(
            _without_nested_field_flags(data_type.key_type),
            _without_nested_field_flags(data_type.item_type),
            data_type.keys_sorted,
        )
    if pa.types.is_fixed_size_list(data_type):
        return pa.list_(
            _without_nested_field_flags(data_type.value_type), data_type.list_size
        )
    if pa.types.is_large_list(data_type):
        return pa.large_list(_without_nested_field_flags(data_type.value_type))
    if pa.types.is_list(data_type):
        return pa.list_(_without_nested_field_flags(data_type.value_type))
    return data_type


def _first_undecodable_row(column: pa.Array, *, name: str) -> int:
    """Locate the row a whole-column metadata decode rejected (error path only)."""
    for row in range(len(column)):
        try:
            metadata_cell_value(column, row, name=name)
        except ValueError:
            return row
    return 0


def _schema_signature(schema: pa.Schema) -> list[tuple[str, pa.DataType]]:
    # Nullability and field metadata are ignored at every depth, not just top level.
    return [(field.name, _without_nested_field_flags(field.type)) for field in schema]


class ArrowIPCRecordSource:
    """Random-access ``RecordSource`` over uncompressed Arrow IPC files.

    Row offsets of every (possibly non-uniform) record batch are indexed once at
    construction with all handles closed afterwards. Records are read through a
    per-process LRU pool of at most ``max_open_shards`` reopened handles
    (``pyarrow.memory_map`` by default, ``OSFile`` with ``mmap=False``); metadata
    streams one shard at a time. The digest hashes shard size, row count, and footer
    per root-relative key (plus ``mtime_ns`` with ``stat_assets=True``).
    """

    def __init__(
        self,
        paths: Sequence[str | os.PathLike[str]],
        *,
        base_dir: str | os.PathLike[str] | None = None,
        mmap: bool = True,
        max_open_shards: int = 16,
        stat_assets: bool = False,
        dataset_name: str | None = None,
        split: str = "",
        metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
        excluded_metadata_columns: Collection[str] = (),
        _included_fields: tuple[int, ...] | None = None,
    ) -> None:
        require_bool(mmap, name="mmap")
        require_bool(stat_assets, name="stat_assets")
        if isinstance(max_open_shards, bool) or not isinstance(max_open_shards, int):
            raise TypeError("max_open_shards must be an int.")
        if max_open_shards < 1:
            raise ValueError(f"max_open_shards must be >= 1; got {max_open_shards}.")
        require_str(split, name="split")
        shard_paths = [Path(os.fspath(p)).absolute() for p in paths]
        if not shard_paths:
            raise ValueError("ArrowIPCRecordSource requires at least one shard.")

        schema: pa.Schema | None = None
        sizes: list[int] = []
        footers: list[str] = []
        shard_rows: list[int] = []
        batch_starts: list[int] = []
        batch_shards: list[int] = []
        batch_indices: list[int] = []
        total = 0
        for shard_idx, path in enumerate(shard_paths):
            size, footer = _footer_digest(path)
            shard_schema, counts = _index_shard(path, mmap)
            if schema is None:
                schema = shard_schema
            elif _schema_signature(shard_schema) != _schema_signature(schema):
                raise ValueError(
                    f"Shard {os.fspath(path)!r} schema {shard_schema} differs from the "
                    f"first shard's schema {schema}."
                )
            sizes.append(size)
            footers.append(footer)
            shard_rows.append(sum(counts))
            for batch_idx, count in enumerate(counts):
                if count == 0:
                    continue
                batch_starts.append(total)
                batch_shards.append(shard_idx)
                batch_indices.append(batch_idx)
                total += count
        assert schema is not None
        schema = schema.remove_metadata()
        if METADATA_KEY in schema.names:
            raise ValueError(
                "Arrow IPC shards hold a 'metadata' column, which source metadata would "
                "overwrite; rename it or select metadata via metadata_columns."
            )
        if len(set(schema.names)) != len(schema.names):
            raise ValueError(
                f"Arrow IPC column names must be unique; got {schema.names}."
            )

        if base_dir is not None:
            root = Path(os.fspath(base_dir)).expanduser().absolute()
            rel_keys = [root_relative_posix_path(p, root) for p in shard_paths]
        elif len(shard_paths) == 1:
            rel_keys = [shard_paths[0].name]
        else:
            common = Path(os.path.commonpath([os.fspath(p) for p in shard_paths]))
            rel_keys = [root_relative_posix_path(p, common) for p in shard_paths]
        if dataset_name is None:
            dataset_name = (
                shard_paths[0].stem
                if len(shard_paths) == 1
                else Path(os.path.commonpath([os.fspath(p) for p in shard_paths])).name
            )
        require_str(dataset_name, name="dataset_name")

        self._paths = tuple(os.fspath(p) for p in shard_paths)
        self._rel_keys = tuple(rel_keys)
        self._sizes = tuple(sizes)
        self._footers = tuple(footers)
        self._shard_rows = tuple(shard_rows)
        self._shard_starts = tuple(np.cumsum([0, *shard_rows[:-1]]).tolist())
        self._batch_starts = (*batch_starts, total)
        self._batch_shards = tuple(batch_shards)
        self._batch_indices = tuple(batch_indices)
        self._num_rows = total
        self._schema = schema
        self._mmap = mmap
        self._max_open_shards = max_open_shards
        self._stat_assets = stat_assets
        self._dataset_name = dataset_name
        self._split = split
        self._metadata_pairs = resolve_metadata_columns(
            schema,
            metadata_columns,
            excluded=excluded_metadata_columns,
            identity_keys=_SHARD_IDENTITY_KEYS,
            label=f"from_arrow source {dataset_name!r}",
        )
        self._example_id_field = (
            schema.get_field_index(_EXAMPLE_ID) if _EXAMPLE_ID in schema.names else None
        )
        self._metadata_fields = tuple(
            sorted(
                {schema.get_field_index(source) for _, source in self._metadata_pairs}
                | (
                    {self._example_id_field}
                    if self._example_id_field is not None
                    else set()
                )
            )
        )
        self._included_fields = _included_fields
        self._payload_columns = self._payload_names()
        self._memo_digest: str | None = None
        self._init_runtime()

    def _init_runtime(self) -> None:
        self._lock = threading.Lock()
        self._pool: OrderedDict[
            Any, tuple[pa.NativeFile, ipc.RecordBatchFileReader]
        ] = OrderedDict()
        self._pool_pid: int | None = None
        # Cached batches are kept as name -> Array maps: batch.column(name) builds a new
        # wrapper per call, which costs more than reading the cell itself.
        self._batches: OrderedDict[tuple[int, int, bool], dict[str, pa.Array]] = (
            OrderedDict()
        )
        # Closures, so rebuilt per process (and per pruned clone) on first read.
        self._payload_readers: tuple[CellReader, ...] | None = None
        self._closed = False
        self._finalizer = weakref.finalize(self, _close_pool, self._pool)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        for key in (
            "_lock",
            "_pool",
            "_pool_pid",
            "_batches",
            "_payload_readers",
            "_finalizer",
        ):
            state.pop(key, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # close() is final, so a pickled or copied closed source stays closed.
        closed = bool(state.pop("_closed", False))
        self.__dict__.update(state)
        self._init_runtime()
        self._closed = closed

    def _with_included_fields(self, fields: tuple[int, ...]) -> ArrowIPCRecordSource:
        # copy.copy round-trips __getstate__/__setstate__, so the clone gets fresh handles.
        clone = copy.copy(self)
        clone._included_fields = fields
        clone._payload_columns = clone._payload_names()
        return clone

    @property
    def paths(self) -> tuple[str, ...]:
        return self._paths

    @property
    def schema(self) -> pa.Schema:
        return self._schema

    def __len__(self) -> int:
        return self._num_rows

    def _payload_names(self) -> tuple[str, ...]:
        names = self._schema.names
        if self._included_fields is None:
            return tuple(names)
        return tuple(names[i] for i in self._included_fields)

    def _locate(self, index: int) -> tuple[int, int, int, int]:
        idx = normalize_record_index(index, self._num_rows)
        pos = bisect_right(self._batch_starts, idx) - 1
        return (
            idx,
            self._batch_shards[pos],
            self._batch_indices[pos],
            idx - self._batch_starts[pos],
        )

    def _reader(self, shard: int, metadata_only: bool) -> ipc.RecordBatchFileReader:
        pid = os.getpid()
        if self._pool_pid != pid:
            # Handles inherited through fork belong to the parent; drop without closing.
            self._pool.clear()
            self._batches.clear()
            self._pool_pid = pid
        key: Any = shard if self._mmap else (shard, metadata_only)
        entry = self._pool.get(key)
        if entry is not None:
            self._pool.move_to_end(key)
            return entry[1]
        fields: Sequence[int] | None = None
        if not self._mmap:
            fields = self._metadata_fields if metadata_only else self._included_fields
        native = _open_native(self._paths[shard], self._mmap)
        try:
            reader = ipc.open_file(native, options=_read_options(fields))
        except Exception:
            native.close()
            raise
        self._pool[key] = (native, reader)
        while len(self._pool) > self._max_open_shards:
            evicted_key, (evicted, _) = self._pool.popitem(last=False)
            evicted_shard = evicted_key if self._mmap else evicted_key[0]
            for cached in [k for k in self._batches if k[0] == evicted_shard]:
                del self._batches[cached]
            evicted.close()
        return reader

    def _check_open(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("ArrowIPCRecordSource is closed.")

    def _batch(
        self, shard: int, batch_idx: int, metadata_only: bool
    ) -> dict[str, pa.Array]:
        effective = metadata_only and not self._mmap
        key = (shard, batch_idx, effective)
        with self._lock:
            if self._closed:
                raise RuntimeError("ArrowIPCRecordSource is closed.")
            columns = self._batches.get(key)
            if columns is not None:
                self._batches.move_to_end(key)
                return columns
            batch = self._reader(shard, effective).get_batch(batch_idx)
            columns = dict(zip(batch.schema.names, batch.columns, strict=True))
            self._batches[key] = columns
            limit = _MMAP_CACHED_BATCHES if self._mmap and not _owns_heap(batch) else 1
            while len(self._batches) > limit:
                self._batches.popitem(last=False)
            return columns

    def _read_error(self, exc: Exception, shard: int, idx: int) -> RuntimeError:
        local = idx - self._shard_starts[shard]
        return RuntimeError(
            f"Failed to read Arrow IPC shard {self._paths[shard]!r} (shard {shard}, "
            f"local row {local}): {exc}"
        )

    def _metadata_from_batch(
        self, columns: dict[str, pa.Array] | None, local: int, idx: int, shard: int
    ) -> dict[str, Any]:
        raw_id = None
        if columns is not None and self._example_id_field is not None:
            raw_id = columns[_EXAMPLE_ID][local].as_py()
        meta: dict[str, Any] = {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": example_id_value(idx, raw_id),
            "path": self._paths[shard],
        }
        for target, source in self._metadata_pairs:
            assert columns is not None
            meta[target] = metadata_cell_value(columns[source], local, name=source)
        return meta

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx, shard, batch_idx, local = self._locate(index)
        if not self._metadata_fields:
            self._check_open()
            return self._metadata_from_batch(None, local, idx, shard)
        try:
            columns = self._batch(shard, batch_idx, metadata_only=True)
            return self._metadata_from_batch(columns, local, idx, shard)
        except (pa.ArrowException, OSError, ValueError) as exc:
            raise self._read_error(exc, shard, idx) from exc

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx, shard, batch_idx, local = self._locate(index)
        if self._included_fields == ():
            return {METADATA_KEY: dict(self.get_record_metadata(idx))}
        readers = self._payload_readers
        if readers is None:
            readers = self._payload_readers = tuple(
                cell_reader(self._schema.field(name).type)
                for name in self._payload_columns
            )
        try:
            columns = self._batch(shard, batch_idx, metadata_only=False)
            record = {
                name: read(columns[name], local)
                for name, read in zip(self._payload_columns, readers, strict=True)
            }
            # Payload batches always carry the metadata columns (pruned reads include them).
            record[METADATA_KEY] = self._metadata_from_batch(columns, local, idx, shard)
        except (pa.ArrowException, OSError, ValueError) as exc:
            raise self._read_error(exc, shard, idx) from exc
        return record

    def _metadata_keys(self) -> tuple[str, ...]:
        return (*_SHARD_IDENTITY_KEYS, *(target for target, _ in self._metadata_pairs))

    def metadata_column_paths(self) -> dict[str, tuple[str, ...]]:
        return {key: (key,) for key in self._metadata_keys()}

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        requested = list(columns)
        unknown = [name for name in requested if name not in self._metadata_keys()]
        if unknown:
            raise KeyError(f"Metadata columns {unknown} not found.")
        with self._lock:
            if self._closed:
                raise RuntimeError("ArrowIPCRecordSource is closed.")
        sources = dict(self._metadata_pairs)
        needed = sorted(
            {
                self._schema.get_field_index(sources[name])
                for name in requested
                if name in sources
            }
            | (
                {self._example_id_field}
                if _EXAMPLE_ID in requested and self._example_id_field is not None
                else set()
            )
        )
        start = 0
        for shard, rows in enumerate(self._shard_rows):
            if rows == 0:
                continue
            if needed:
                yield from self._shard_metadata_batches(shard, start, requested, needed)
            else:
                yield self._metadata_arrays(None, shard, start, rows, requested)
            start += rows

    def _shard_metadata_batches(
        self, shard: int, start: int, requested: list[str], needed: list[int]
    ) -> Iterator[pa.RecordBatch]:
        try:
            native = _open_native(self._paths[shard], self._mmap)
        except (pa.ArrowException, OSError) as exc:
            raise self._read_error(exc, shard, start) from exc
        try:
            try:
                reader = ipc.open_file(
                    native, options=None if self._mmap else _read_options(needed)
                )
            except (pa.ArrowException, OSError) as exc:
                raise self._read_error(exc, shard, start) from exc
            for batch_idx in range(reader.num_record_batches):
                try:
                    batch = reader.get_batch(batch_idx)
                except (pa.ArrowException, OSError) as exc:
                    raise self._read_error(exc, shard, start) from exc
                if batch.num_rows == 0:
                    continue
                yield self._metadata_arrays(
                    batch, shard, start, batch.num_rows, requested
                )
                start += batch.num_rows
        finally:
            native.close()

    def _metadata_arrays(
        self,
        batch: pa.RecordBatch | None,
        shard: int,
        start: int,
        num_rows: int,
        requested: list[str],
    ) -> pa.RecordBatch:
        sources = dict(self._metadata_pairs)
        arrays: list[pa.Array] = []
        for name in requested:
            if name == "dataset":
                arrays.append(constant_string_column(self._dataset_name, num_rows))
            elif name == "split":
                arrays.append(constant_string_column(self._split, num_rows))
            elif name == "path":
                arrays.append(constant_string_column(self._paths[shard], num_rows))
            elif name == _EXAMPLE_ID:
                ids = (
                    batch.column(_EXAMPLE_ID)
                    if batch is not None and self._example_id_field is not None
                    else None
                )
                arrays.append(example_id_column(start, num_rows, ids))
            else:
                assert batch is not None
                column = batch.column(sources[name])
                try:
                    arrays.append(metadata_batch_column(column, name=sources[name]))
                except ValueError as exc:
                    row = _first_undecodable_row(column, name=sources[name])
                    raise self._read_error(exc, shard, start + row) from exc
        if not arrays:
            return pa.record_batch({"_": pa.nulls(num_rows)}).select([])
        return pa.RecordBatch.from_arrays(arrays, names=requested)

    def record_keys(self) -> frozenset[str]:
        return frozenset(self._payload_columns) | {METADATA_KEY}

    def release_handles(self) -> None:
        """Close pooled handles; the source stays usable and reopens lazily."""
        with self._lock:
            self._batches.clear()
            _close_pool(self._pool)

    def close(self) -> None:
        """Close pooled handles and reject further reads."""
        with self._lock:
            self._batches.clear()
            _close_pool(self._pool)
            self._closed = True

    def _digest_header(self) -> dict[str, Any]:
        return {
            "kind": "arrow_ipc",
            "dataset": self._dataset_name,
            "split": self._split,
            "num_rows": self._num_rows,
            "schema": schema_entries(self._schema),
            "metadata_columns": [list(pair) for pair in self._metadata_pairs],
        }

    def provenance(self) -> SourceProvenance:
        if self._stat_assets:
            entries = []
            for path, rel, rows, footer in zip(
                self._paths,
                self._rel_keys,
                self._shard_rows,
                self._footers,
                strict=True,
            ):
                st = os.stat(path)
                entries.append(
                    [rel, int(st.st_size), rows, footer, int(st.st_mtime_ns)]
                )
            header = {**self._digest_header(), "stat_assets": True}
            return SourceProvenance("verified", stream_sha256_entries(header, entries))
        if self._memo_digest is None:
            entries = [
                [rel, size, rows, footer]
                for rel, size, rows, footer in zip(
                    self._rel_keys,
                    self._sizes,
                    self._shard_rows,
                    self._footers,
                    strict=True,
                )
            ]
            self._memo_digest = stream_sha256_entries(self._digest_header(), entries)
        return SourceProvenance("verified", self._memo_digest)

    def source_digest(self) -> str:
        digest = self.provenance().digest
        assert digest is not None
        return digest

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "arrow_ipc",
            "dataset": self._dataset_name,
            "split": self._split,
            "num_examples": self._num_rows,
            "num_shards": len(self._paths),
            "mmap": self._mmap,
            "provenance": "verified",
        }


@overload
def from_arrow(
    paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    base_dir: str | os.PathLike[str] | None = None,
    mmap: bool = True,
    max_open_shards: int = 16,
    stat_assets: bool = False,
    dataset_name: str | None = None,
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: None = None,
    class_to_index: None = None,
    drop_unmapped: KeepUnmapped = False,
) -> ArrowIPCRecordSource: ...


@overload
def from_arrow(
    paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    base_dir: str | os.PathLike[str] | None = None,
    mmap: bool = True,
    max_open_shards: int = 16,
    stat_assets: bool = False,
    dataset_name: str | None = None,
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> ArrowIPCRecordSource | ProjectedRecordSource: ...


def from_arrow(
    paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    base_dir: str | os.PathLike[str] | None = None,
    mmap: bool = True,
    max_open_shards: int = 16,
    stat_assets: bool = False,
    dataset_name: str | None = None,
    split: str = "",
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> ArrowIPCRecordSource | ProjectedRecordSource:
    """Open one or more uncompressed Arrow IPC files (a path, sorted glob, or sequence).

    IPC streams and ``xylax`` inventory/cache store directories are rejected with
    guidance; shard schemas must match exactly. Use ``mmap=False`` on network mounts:
    combined with ``drop_unmapped=True`` it reads only mapped payload and metadata
    columns. Returns the leaf, or ``project(leaf, ...)`` when projection kwargs are given.
    """
    leaf = ArrowIPCRecordSource(
        _resolve_shard_paths(paths),
        base_dir=base_dir,
        mmap=mmap,
        max_open_shards=max_open_shards,
        stat_assets=stat_assets,
        dataset_name=dataset_name,
        split=split,
        metadata_columns=metadata_columns,
        excluded_metadata_columns=excluded_text_columns(columns),
    )
    if not mmap and drop_unmapped:
        names = leaf.schema.names
        mapped = {
            names.index(source)
            for source in (columns or {}).values()
            if source in names
        }
        leaf = leaf._with_included_fields(
            tuple(sorted(mapped | set(leaf._metadata_fields)))
        )
    return maybe_project(
        leaf,
        columns=columns,
        class_to_index=class_to_index,
        drop_unmapped=drop_unmapped,
    )


__all__ = ["ArrowIPCRecordSource", "from_arrow"]
