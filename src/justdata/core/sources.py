from __future__ import annotations

import importlib
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Protocol, Union

import numpy as np

from justdata.core.protocols import RecordSource

if TYPE_CHECKING:
    import tensorflow as tf


class SourceLoader(Protocol):
    """v2 URI prefix loader returning indexed ``RecordSource`` instances per split."""

    def __call__(
        self,
        dataset_name: str,
        splits: Sequence[str],
        *,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> list[RecordSource]: ...


class _LegacySourceLoader(Protocol):
    def __call__(
        self,
        dataset_name: str,
        splits: list[str],
        data_dir: Union[None, str, os.PathLike] = None,
    ) -> list[tf.data.Dataset]: ...


_SOURCE_LOCK = threading.Lock()
_PREFIX_LOADERS: dict[str, _LegacySourceLoader] = {}
_LAZY_SOURCE_LOADER_MODULES: dict[str, str] = {}
_DEFAULT_LOADER: Optional[_LegacySourceLoader] = None

_RECORD_SOURCE_LOCK = threading.Lock()
_RECORD_SOURCE_LOADERS: dict[str, SourceLoader] = {}


def _dataset_from_materialized_records(
    generator: Callable[[], Iterator[dict]],
    *,
    output_signature: dict,
) -> tf.data.Dataset:
    """Tensorize an existing finite snapshot of scalar records, without media I/O."""
    import tensorflow as tf

    specs = tf.nest.flatten(output_signature)
    columns = [[] for _ in specs]
    try:
        for record in generator():
            tf.nest.assert_same_structure(output_signature, record)
            for column, value in zip(columns, tf.nest.flatten(record)):
                column.append(value)
        tensors = []
        for column, spec in zip(columns, specs):
            values = np.asarray(column, dtype=spec.dtype.as_numpy_dtype)
            tensor = tf.convert_to_tensor(values, dtype=spec.dtype)
            tensor.set_shape([None, *spec.shape.as_list()])
            tensors.append(tensor)
    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        tf.errors.InvalidArgumentError,
    ):
        # Preserve the generator's iteration-time errors for malformed records.
        return tf.data.Dataset.from_generator(
            generator, output_signature=output_signature
        )
    return tf.data.Dataset.from_tensor_slices(
        tf.nest.pack_sequence_as(output_signature, tensors)
    )


def source_cache_dir(
    data_dir: Union[None, str, os.PathLike],
    *parts: str,
) -> Path:
    root = (
        Path(data_dir).expanduser()
        if data_dir is not None
        else Path.home() / ".cache" / "justdata"
    )
    return root.joinpath(*parts)


def register_record_source_loader(prefix: str):
    """Register a v2 ``RecordSource`` URI prefix loader (isolated from legacy v1 loaders)."""
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Record source loader prefix must be a non-empty string.")

    def decorator(fn: SourceLoader) -> SourceLoader:
        with _RECORD_SOURCE_LOCK:
            if prefix in _RECORD_SOURCE_LOADERS:
                raise ValueError(
                    f"Record source loader for prefix '{prefix}' already exists."
                )
            _RECORD_SOURCE_LOADERS[prefix] = fn
        return fn

    return decorator


def get_record_source_loader(dataset_name: str) -> SourceLoader:
    """Resolve a v2 ``RecordSource`` URI loader by longest matching registered prefix."""
    if not isinstance(dataset_name, str) or not dataset_name:
        raise ValueError("dataset_name must be a non-empty string.")

    with _RECORD_SOURCE_LOCK:
        prefix_loaders = tuple(_RECORD_SOURCE_LOADERS.items())

    for prefix, loader in sorted(
        prefix_loaders, key=lambda kv: len(kv[0]), reverse=True
    ):
        if dataset_name.startswith(prefix):
            return loader

    available = sorted(prefix for prefix, _ in prefix_loaders)
    raise ValueError(
        f"No record source loader registered for '{dataset_name}'. "
        f"Registered prefixes: {available}"
    )


def list_record_source_prefixes() -> tuple[str, ...]:
    """Return sorted registered v2 ``RecordSource`` URI prefixes."""
    with _RECORD_SOURCE_LOCK:
        return tuple(sorted(_RECORD_SOURCE_LOADERS))


def register_source_loader(prefix: str):
    def decorator(fn: _LegacySourceLoader) -> _LegacySourceLoader:
        with _SOURCE_LOCK:
            if prefix in _PREFIX_LOADERS:
                raise ValueError(f"Source loader for prefix '{prefix}' already exists.")
            _PREFIX_LOADERS[prefix] = fn
        return fn

    return decorator


def register_default_source_loader(fn: _LegacySourceLoader) -> _LegacySourceLoader:
    global _DEFAULT_LOADER
    with _SOURCE_LOCK:
        if _DEFAULT_LOADER is not None:
            raise ValueError("Default source loader already exists.")
        _DEFAULT_LOADER = fn
    return fn


def register_lazy_source_loader_module(prefix: str, module_name: str) -> None:
    """Register a module to import lazily when ``get_source_loader`` matches ``prefix``."""
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Source loader prefix must be a non-empty string.")
    if not isinstance(module_name, str) or not module_name:
        raise ValueError("Lazy source loader module_name must be a non-empty string.")
    with _SOURCE_LOCK:
        existing = _LAZY_SOURCE_LOADER_MODULES.get(prefix)
        if existing is not None and existing != module_name:
            raise ValueError(
                f"Lazy source loader for prefix '{prefix}' already points to '{existing}'."
            )
        _LAZY_SOURCE_LOADER_MODULES[prefix] = module_name


def get_source_loader(dataset_name: str) -> _LegacySourceLoader:
    with _SOURCE_LOCK:
        prefix_loaders = tuple(_PREFIX_LOADERS.items())
        lazy_modules = tuple(_LAZY_SOURCE_LOADER_MODULES.items())
        default_loader = _DEFAULT_LOADER

    eager_match_len = max(
        (
            len(prefix)
            for prefix, _ in prefix_loaders
            if dataset_name.startswith(prefix)
        ),
        default=-1,
    )
    modules_to_import: list[str] = []
    for prefix, module_name in sorted(
        lazy_modules, key=lambda kv: len(kv[0]), reverse=True
    ):
        if (
            dataset_name.startswith(prefix)
            and len(prefix) > eager_match_len
            and module_name not in modules_to_import
        ):
            modules_to_import.append(module_name)

    if modules_to_import:
        for module_name in modules_to_import:
            importlib.import_module(module_name)
        with _SOURCE_LOCK:
            prefix_loaders = tuple(_PREFIX_LOADERS.items())
            default_loader = _DEFAULT_LOADER

    for prefix, loader in sorted(
        prefix_loaders, key=lambda kv: len(kv[0]), reverse=True
    ):
        if dataset_name.startswith(prefix):
            return loader

    if default_loader is None:
        raise ValueError("No default source loader registered.")
    return default_loader


@register_default_source_loader
def load_tfds_splits(
    dataset_name: str,
    splits: list[str],
    data_dir: Union[None, str, os.PathLike] = None,
) -> list[tf.data.Dataset]:
    import tensorflow_datasets as tfds

    return [
        tfds.load(
            dataset_name,
            split=s,
            as_supervised=False,
            shuffle_files=False,
            data_dir=os.fspath(source_cache_dir(data_dir, "tfds")),
        )
        for s in splits
    ]
