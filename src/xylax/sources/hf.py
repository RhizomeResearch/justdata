"""Hugging Face ``datasets.Dataset`` source serving undecoded media (``[hf]`` extra).

``datasets`` is imported lazily inside builders so importing this module needs only
the default dependencies.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
import dataclasses
from importlib.metadata import version as package_version
import os
from typing import Any, overload

import pyarrow as pa
import pyarrow.compute as _pc

from xylax.core.executed_config import canonical_config_sha256
from xylax.core.protocols import SourceProvenance, get_source_provenance
from xylax.core.sources import normalize_record_index, source_cache_dir
from xylax.sources._types import (
    IDENTITY_METADATA_KEYS,
    METADATA_KEY,
    constant_string_column,
    example_id_column,
    example_id_value,
    excluded_text_columns,
    metadata_batch_column,
    metadata_cell_value,
    require_str,
    resolve_metadata_columns,
)
from xylax.sources.mapping import (
    KeepUnmapped,
    ProjectedRecordSource,
    maybe_project,
)

# Arrow generates most compute kernels at import time, so static checkers cannot see them.
pc: Any = _pc

_EXAMPLE_ID = "example_id"
_FILENAME = "filename"
_METADATA_CHUNK_ROWS = 65_536


def _import_datasets() -> Any:
    try:
        import datasets
    except ImportError as exc:
        raise ImportError(
            "from_hf requires the 'datasets' package; install it with "
            "pip install 'xylax[hf]'."
        ) from exc
    return datasets


def _undecoded(feature: Any) -> tuple[Any, bool]:
    """Return ``feature`` with every decodable media feature set to ``decode=False``."""
    if isinstance(feature, dict):
        changed = False
        out = {}
        for key, child in feature.items():
            out[key], child_changed = _undecoded(child)
            changed |= child_changed
        return (out if changed else feature), changed
    if isinstance(feature, list) and len(feature) == 1:
        inner, changed = _undecoded(feature[0])
        return ([inner] if changed else feature), changed
    if dataclasses.is_dataclass(feature) and not isinstance(feature, type):
        names = {field.name for field in dataclasses.fields(feature)}
        if "decode" in names and getattr(feature, "decode"):
            return dataclasses.replace(feature, decode=False), True
        if "feature" in names:
            inner, changed = _undecoded(getattr(feature, "feature"))
            if changed:
                return dataclasses.replace(feature, feature=inner), True
    return feature, False


def _is_media_feature(feature: Any) -> bool:
    return (
        dataclasses.is_dataclass(feature)
        and not isinstance(feature, type)
        and "decode" in {field.name for field in dataclasses.fields(feature)}
    )


def _basename(path: str | None) -> str:
    if not path:
        return ""
    return path.replace("\\", "/").rsplit("/", 1)[-1]


# Per-process lookup columns: (indices, example_id, media path, metadata columns).
_ColumnCache = tuple[
    pa.ChunkedArray | None,
    pa.ChunkedArray | None,
    pa.ChunkedArray | None,
    tuple[pa.ChunkedArray, ...],
]


class HFRecordSource:
    """Random-access ``RecordSource`` over a Hugging Face ``datasets.Dataset``.

    Media features are cast to ``decode=False`` so records carry raw
    ``{"bytes", "path"}`` payloads for ``HostStage.preprocess`` decoders. Metadata is
    read from the Arrow table through the dataset's active index mapping (from
    ``select``/``filter``/``shard``/``train_test_split``) without decoding media.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        dataset_name: str,
        split: str,
        metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
        excluded_metadata_columns: Collection[str] = (),
        config_name: str | None = None,
        revision: str | None = None,
    ) -> None:
        names = list(dataset.column_names)
        if METADATA_KEY in names:
            raise ValueError(
                "Hugging Face dataset has a 'metadata' column, which source metadata "
                "would overwrite; rename it with dataset.rename_column(...)."
            )
        self._dataset = dataset
        self._dataset_name = require_str(dataset_name, name="dataset_name")
        self._split = require_str(split, name="split", allow_empty=True)
        self._config_name = config_name
        self._revision = revision
        self._length = len(dataset)
        self._columns = tuple(names)
        schema = self._table().schema
        self._media_column = next(
            (
                name
                for name in names
                if _is_media_feature(dataset.features[name])
                and pa.types.is_struct(schema.field(name).type)
                and schema.field(name).type.get_field_index("path") >= 0
            ),
            None,
        )
        identity = (
            *IDENTITY_METADATA_KEYS,
            *((_FILENAME,) if self._media_column else ()),
        )
        self._identity_keys = identity
        self._metadata_pairs = resolve_metadata_columns(
            schema,
            metadata_columns,
            excluded=excluded_metadata_columns,
            identity_keys=identity,
            label=f"from_hf source {dataset_name!r}",
        )
        self._has_example_id = _EXAMPLE_ID in names
        # Built per process on first read: column wrappers cost more than a cell read,
        # and pickling them would ship column data to every worker. `datasets`
        # transforms return new Datasets rather than mutating this one's table/indices.
        self._column_cache: _ColumnCache | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_column_cache"] = None
        return state

    @property
    def dataset(self) -> Any:
        return self._dataset

    def __len__(self) -> int:
        return self._length

    def _table(self) -> pa.Table:
        return self._dataset.data.table

    def _indices(self) -> pa.ChunkedArray | None:
        indices = self._dataset._indices
        return None if indices is None else indices.column(0)

    def _cached_columns(self) -> _ColumnCache:
        cache = self._column_cache
        if cache is None:
            table = self._table()
            cache = self._column_cache = (
                self._indices(),
                table.column(_EXAMPLE_ID) if self._has_example_id else None,
                None
                if self._media_column is None
                # struct_field folds parent nulls into the child: null media reads as None.
                else pc.struct_field(table.column(self._media_column), "path"),
                tuple(table.column(source) for _, source in self._metadata_pairs),
            )
        return cache

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        return self._metadata_row(normalize_record_index(index, self._length))

    def _metadata_row(self, idx: int) -> dict[str, Any]:
        indices, ids, paths, columns = self._cached_columns()
        row = idx if indices is None else int(indices[idx].as_py())
        raw_id = None if ids is None else ids[row].as_py()
        meta: dict[str, Any] = {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": example_id_value(idx, raw_id),
        }
        if paths is not None:
            meta[_FILENAME] = _basename(paths[row].as_py())
        for (target, source), column in zip(self._metadata_pairs, columns, strict=True):
            meta[target] = metadata_cell_value(column, row, name=source)
        return meta

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, self._length)
        record = dict(self._dataset[idx])
        record[METADATA_KEY] = self._metadata_row(idx)
        return record

    def _metadata_keys(self) -> tuple[str, ...]:
        return (*self._identity_keys, *(target for target, _ in self._metadata_pairs))

    def metadata_column_paths(self) -> dict[str, tuple[str, ...]]:
        return {key: (key,) for key in self._metadata_keys()}

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        requested = list(columns)
        unknown = [name for name in requested if name not in self._metadata_keys()]
        if unknown:
            raise KeyError(f"Metadata columns {unknown} not found.")
        table = self._table()
        sources = dict(self._metadata_pairs)
        selected: dict[str, pa.ChunkedArray] = {
            name: table.column(sources[name]) for name in requested if name in sources
        }
        # Kept apart from ``selected``: user targets may take any non-reserved name.
        helpers: dict[str, pa.ChunkedArray] = {}
        if _EXAMPLE_ID in requested and self._has_example_id:
            helpers[_EXAMPLE_ID] = table.column(_EXAMPLE_ID)
        if _FILENAME in requested and self._media_column is not None:
            # Project the struct's path child first so batches never touch media bytes.
            helpers[_FILENAME] = pc.struct_field(
                table.column(self._media_column), "path"
            )
        position = {name: i for i, name in enumerate(selected)}
        helper_position = {name: len(selected) + i for i, name in enumerate(helpers)}
        narrow_columns = [*selected.values(), *helpers.values()]
        narrow = (
            pa.table(narrow_columns, names=[str(i) for i in range(len(narrow_columns))])
            if narrow_columns
            else None
        )
        indices = self._indices()
        for start in range(0, self._length, _METADATA_CHUNK_ROWS):
            count = min(_METADATA_CHUNK_ROWS, self._length - start)
            part: pa.Table | None = None
            if narrow is not None:
                part = (
                    narrow.slice(start, count)
                    if indices is None
                    else narrow.take(indices.slice(start, count))
                )
            arrays: list[pa.Array] = []
            for name in requested:
                if name == "dataset":
                    arrays.append(constant_string_column(self._dataset_name, count))
                elif name == "split":
                    arrays.append(constant_string_column(self._split, count))
                elif name == _EXAMPLE_ID:
                    ids = (
                        part.column(helper_position[_EXAMPLE_ID]).combine_chunks()
                        if part is not None and self._has_example_id
                        else None
                    )
                    arrays.append(example_id_column(start, count, ids))
                elif name == _FILENAME and name not in sources:
                    assert part is not None
                    paths = part.column(helper_position[_FILENAME]).combine_chunks()
                    arrays.append(
                        pc.fill_null(
                            pc.replace_substring_regex(paths, r"^.*[/\\]", ""), ""
                        )
                    )
                else:
                    assert part is not None
                    arrays.append(
                        metadata_batch_column(
                            part.column(position[name]).combine_chunks(),
                            name=sources[name],
                        )
                    )
            if arrays:
                yield pa.RecordBatch.from_arrays(arrays, names=requested)
            else:
                yield pa.record_batch({"_": pa.nulls(count)}).select([])

    def record_keys(self) -> frozenset[str]:
        return frozenset(self._columns) | {METADATA_KEY}

    def provenance(self) -> SourceProvenance:
        fingerprint = getattr(self._dataset, "_fingerprint", None)
        if fingerprint is None:
            return SourceProvenance("unverified", None)
        return SourceProvenance(
            "verified",
            canonical_config_sha256(
                {
                    "kind": "hf",
                    "dataset": self._dataset_name,
                    "split": self._split,
                    "config": self._config_name,
                    "revision": self._revision,
                    "fingerprint": str(fingerprint),
                    "length": self._length,
                    "columns": list(self._columns),
                    "metadata_columns": [list(pair) for pair in self._metadata_pairs],
                }
            ),
        )

    def source_digest(self) -> str | None:
        return self.provenance().digest

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "hf",
            "dataset": self._dataset_name,
            "split": self._split,
            "config": self._config_name,
            "revision": self._revision,
            "num_examples": self._length,
            "provenance": get_source_provenance(self).mode,
        }

    def backend_versions(self) -> dict[str, str]:
        return {"datasets": package_version("datasets")}


def _validate_dataset(ds: Any, datasets_mod: Any) -> None:
    if isinstance(ds, datasets_mod.IterableDataset):
        raise TypeError(
            "from_hf requires a map-style datasets.Dataset; IterableDataset has no random "
            "access. Load it without streaming=True."
        )
    if isinstance(ds, datasets_mod.DatasetDict):
        raise TypeError("from_hf requires one split; pass dataset_dict[split] instead.")
    if not isinstance(ds, datasets_mod.Dataset):
        raise TypeError(
            f"from_hf requires a datasets.Dataset or a repository name; got "
            f"{type(ds).__name__}."
        )
    fmt = ds.format
    if fmt.get("type") is not None:
        raise ValueError(
            f"from_hf requires the default Python format; the dataset uses format "
            f"{fmt['type']!r} (set_format/with_format/with_transform). Call "
            "dataset.reset_format() first."
        )
    if list(fmt.get("columns") or ()) != list(ds.column_names):
        raise ValueError(
            "from_hf requires all columns to be formatted; call dataset.reset_format() "
            "or select columns with dataset.select_columns(...) instead."
        )


@overload
def from_hf(
    dataset_or_name: Any,
    *,
    split: str | None = None,
    config_name: str | None = None,
    revision: str | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    dataset_name: str | None = None,
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: None = None,
    class_to_index: None = None,
    drop_unmapped: KeepUnmapped = False,
) -> HFRecordSource: ...


@overload
def from_hf(
    dataset_or_name: Any,
    *,
    split: str | None = None,
    config_name: str | None = None,
    revision: str | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    dataset_name: str | None = None,
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> HFRecordSource | ProjectedRecordSource: ...


def from_hf(
    dataset_or_name: Any,
    *,
    split: str | None = None,
    config_name: str | None = None,
    revision: str | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    dataset_name: str | None = None,
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> HFRecordSource | ProjectedRecordSource:
    """Serve a Hugging Face dataset split with undecoded ``Image``/``Audio`` features.

    A repository name loads ``split`` (required) into ``<data_dir>/hf``; an open
    ``datasets.Dataset`` defaults ``split`` and ``dataset_name`` from its info.
    Streaming, custom-formatted, and transform-wrapped datasets are rejected. Returns
    the leaf, or ``project(leaf, ...)`` when projection kwargs are given.
    """
    if split is not None:
        require_str(split, name="split", allow_empty=False)
    datasets_mod = _import_datasets()
    if isinstance(dataset_or_name, str):
        if not dataset_or_name:
            raise ValueError("Hugging Face dataset name must be non-empty.")
        if split is None:
            raise ValueError(
                f"from_hf({dataset_or_name!r}) requires split=..., e.g. split='train'."
            )
        ds = datasets_mod.load_dataset(
            dataset_or_name,
            config_name,
            split=split,
            revision=revision,
            cache_dir=os.fspath(source_cache_dir(data_dir, "hf")),
        )
        _validate_dataset(ds, datasets_mod)
        resolved_name = dataset_or_name if dataset_name is None else dataset_name
        resolved_split = split
    else:
        if config_name is not None or revision is not None or data_dir is not None:
            raise ValueError(
                "config_name, revision, and data_dir only apply when loading a "
                "repository by name."
            )
        ds = dataset_or_name
        _validate_dataset(ds, datasets_mod)
        resolved_split = (
            split if split is not None else ("" if ds.split is None else str(ds.split))
        )
        info = ds.info
        resolved_name = (
            dataset_name
            if dataset_name is not None
            else (
                getattr(info, "dataset_name", None)
                or getattr(info, "builder_name", None)
                or "hf"
            )
        )
    for name in ds.column_names:
        feature, changed = _undecoded(ds.features[name])
        if changed:
            ds = ds.cast_column(name, feature)
    leaf = HFRecordSource(
        ds,
        dataset_name=resolved_name,
        split=resolved_split,
        metadata_columns=metadata_columns,
        excluded_metadata_columns=excluded_text_columns(columns),
        config_name=config_name,
        revision=revision,
    )
    return maybe_project(
        leaf,
        columns=columns,
        class_to_index=class_to_index,
        drop_unmapped=drop_unmapped,
    )


__all__ = ["HFRecordSource", "from_hf"]
