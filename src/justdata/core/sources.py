"""URI-prefixed RecordSource loader registry and source cache path helpers."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import threading
from typing import Protocol

from justdata.core.protocols import RecordSource


class SourceLoader(Protocol):
    """URI prefix loader returning indexed ``RecordSource`` instances per split."""

    def __call__(
        self,
        dataset_name: str,
        splits: Sequence[str],
        *,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> list[RecordSource]: ...


_SOURCE_LOCK = threading.Lock()
_SOURCE_LOADERS: dict[str, SourceLoader] = {}


def source_cache_dir(
    data_dir: str | os.PathLike[str] | None,
    *parts: str,
) -> Path:
    root = (
        Path(data_dir).expanduser()
        if data_dir is not None
        else Path.home() / ".cache" / "justdata"
    )
    return root.joinpath(*parts)


def register_source_loader(prefix: str):
    """Register a ``RecordSource`` URI prefix loader (thread-safe, duplicate-rejecting)."""
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Source loader prefix must be a non-empty string.")

    def decorator(fn: SourceLoader) -> SourceLoader:
        with _SOURCE_LOCK:
            if prefix in _SOURCE_LOADERS:
                raise ValueError(f"Source loader for prefix '{prefix}' already exists.")
            _SOURCE_LOADERS[prefix] = fn
        return fn

    return decorator


def get_source_loader(dataset_name: str) -> SourceLoader:
    """Resolve a ``RecordSource`` URI loader by longest matching registered prefix."""
    if not isinstance(dataset_name, str) or not dataset_name:
        raise ValueError("dataset_name must be a non-empty string.")

    with _SOURCE_LOCK:
        prefix_loaders = tuple(_SOURCE_LOADERS.items())

    for prefix, loader in sorted(
        prefix_loaders, key=lambda kv: len(kv[0]), reverse=True
    ):
        if dataset_name.startswith(prefix):
            return loader

    available = sorted(prefix for prefix, _ in prefix_loaders)
    raise ValueError(
        f"No source loader registered for '{dataset_name}'. "
        f"Use an explicit URI prefix (registered prefixes: {available})."
    )


def list_source_prefixes() -> tuple[str, ...]:
    """Return sorted registered ``RecordSource`` URI prefixes."""
    with _SOURCE_LOCK:
        return tuple(sorted(_SOURCE_LOADERS))


__all__ = [
    "SourceLoader",
    "get_source_loader",
    "list_source_prefixes",
    "register_source_loader",
    "source_cache_dir",
]
