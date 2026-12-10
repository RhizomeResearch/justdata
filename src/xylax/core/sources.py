"""URI-prefixed RecordSource loader registry and source cache path helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import hashlib
import operator
import os
from pathlib import Path
import threading
from typing import Any, Protocol
from urllib.parse import parse_qsl

import numpy as np

from xylax.core.executed_config import canonical_config_json
from xylax.core.protocols import RecordSource
from xylax.core.registry import DATASET_REGISTRY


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
        else Path.home() / ".cache" / "xylax"
    )
    return root.joinpath(*parts)


def register_source_loader(prefix: str, *, exist_ok: bool = False):
    """Register a ``RecordSource`` URI prefix loader (thread-safe).

    A duplicate ``prefix`` raises ``ValueError`` unless ``exist_ok=True``, which keeps
    the first registration so idempotent registration helpers can run repeatedly.
    """
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Source loader prefix must be a non-empty string.")
    if not isinstance(exist_ok, bool):
        raise TypeError("exist_ok must be a bool.")

    def decorator(fn: SourceLoader) -> SourceLoader:
        with _SOURCE_LOCK:
            if prefix in _SOURCE_LOADERS:
                if exist_ok:
                    return fn
                raise ValueError(f"Source loader for prefix '{prefix}' already exists.")
            _SOURCE_LOADERS[prefix] = fn
        return fn

    return decorator


# Pre-2.0 prefixes, named in the lookup error to point callers at their replacements.
_REMOVED_PREFIXES: tuple[str, ...] = ("hf_audio:", "local_audio:")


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

    if DATASET_REGISTRY.has(dataset_name):
        builder = DATASET_REGISTRY.get(dataset_name).builder
        if builder is not None:
            raise ValueError(
                f"'{dataset_name}' is read from a release you downloaded, not by URI: "
                f"build a source with {builder}(root, ...) and pass it to load() "
                "without split."
            )

    available = sorted(prefix for prefix, _ in prefix_loaders)
    removed = next(
        (prefix for prefix in _REMOVED_PREFIXES if dataset_name.startswith(prefix)),
        None,
    )
    hint = (
        f"The {removed!r} prefix was removed; use 'hf:' for Hugging Face audio or a "
        "xylax.sources builder (from_manifest, from_folder, ...) for local files."
        if removed is not None
        else "URIs name catalog datasets only; build local data with xylax.sources "
        "builders (from_folder, from_manifest, from_records, from_arrow, ...)."
    )
    raise ValueError(
        f"No source loader registered for '{dataset_name}' (active catalog prefixes: "
        f"{available}; importing xylax.vision, xylax.acoustic, xylax.text, or "
        f"xylax.multimodal registers their domain catalogs). {hint}"
    )


def normalize_record_index(index: Any, length: int, *, label: str = "source") -> int:
    """Validate and normalize a possibly negative integer index against ``length``."""
    if isinstance(index, (bool, np.bool_)):
        raise TypeError("Record index must be an integer, not bool.")
    try:
        idx = operator.index(index)
    except TypeError as exc:
        raise TypeError(
            f"Record index must be an integer; got {type(index).__name__}."
        ) from exc
    if idx < 0:
        idx += length
    if idx < 0 or idx >= length:
        raise IndexError(
            f"Record index {index} out of range for {label} of length {length}."
        )
    return idx


def stream_sha256_entries(header: Mapping[str, Any], entries: Iterable[Any]) -> str:
    """Hash ``header`` then each entry as length-prefixed canonical JSON in O(1) RAM."""
    hasher = hashlib.sha256()
    _update_length_prefixed(hasher, header)
    for entry in entries:
        _update_length_prefixed(hasher, entry)
    return hasher.hexdigest()


def _update_length_prefixed(hasher: Any, value: Any) -> None:
    # A length prefix keeps entry boundaries unambiguous across concatenated JSON.
    payload = canonical_config_json(value).encode("utf-8")
    hasher.update(len(payload).to_bytes(8, "little"))
    hasher.update(payload)


def root_relative_posix_path(path: Path, root: Path) -> str:
    """Return ``path`` relative to ``root`` as POSIX text; ``ValueError`` outside ``root``."""
    try:
        return Path(path).relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"Path {os.fspath(path)!r} is outside root {os.fspath(root)!r}."
        ) from exc


def root_relative_stat_entry(path: Path, root: Path) -> tuple[str, int, int]:
    """Return ``(root-relative POSIX path, size, mtime_ns)``; stat errors propagate."""
    st = Path(path).stat()
    return root_relative_posix_path(path, root), int(st.st_size), int(st.st_mtime_ns)


def strip_uri_prefix(uri: str, prefix: str, *, allow_empty: bool = False) -> str:
    """Strip a required URI ``prefix`` from ``uri``."""
    if not uri.startswith(prefix):
        raise ValueError(
            f"Expected dataset name to start with {prefix!r}; got {uri!r}."
        )
    rest = uri[len(prefix) :]
    if not allow_empty and not rest:
        raise ValueError(f"Expected a non-empty dataset name after {prefix!r}.")
    return rest


def split_uri_options(
    uri: str, prefix: str, *, allowed: Sequence[str]
) -> tuple[str, dict[str, str]]:
    """Split ``<prefix><name>?key=value&...`` into the bare name and its options.

    Unknown, duplicate, or empty-valued options raise ``ValueError`` so a typo
    never silently falls back to a default column or setting.
    """
    name, sep, query = strip_uri_prefix(uri, prefix, allow_empty=True).partition("?")
    options: dict[str, str] = {}
    for key, value in parse_qsl(query if sep else "", keep_blank_values=True):
        if key not in allowed:
            raise ValueError(
                f"Unsupported {prefix} option {key!r}. Supported options: "
                f"{', '.join(sorted(allowed))}."
            )
        if key in options:
            raise ValueError(f"Duplicate {prefix} option {key!r}.")
        if not value:
            raise ValueError(f"{prefix} option {key!r} requires a non-empty value.")
        options[key] = value
    return name, options


def parse_uri_bool(value: str, *, key: str) -> bool:
    """Parse a URI option as a boolean (``1/true/yes/y`` or ``0/false/no/n``, any case)."""
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"{key} must be a boolean value; got {value!r}.")


def parse_uri_list(value: str, *, key: str) -> tuple[str, ...]:
    """Parse a comma-separated URI option into stripped names, in the given order.

    Empty or repeated names raise ``ValueError`` naming the key; callers check the
    names themselves against their own vocabulary.
    """
    names = tuple(name.strip() for name in value.split(","))
    if not all(names):
        raise ValueError(
            f"URI option {key!r} must be a comma-separated list of non-empty names; "
            f"got {value!r}."
        )
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"Duplicate entries in URI option {key!r}: {', '.join(duplicates)}."
        )
    return names


def list_source_prefixes() -> tuple[str, ...]:
    """Return sorted registered ``RecordSource`` URI prefixes."""
    with _SOURCE_LOCK:
        return tuple(sorted(_SOURCE_LOADERS))


__all__ = [
    "SourceLoader",
    "get_source_loader",
    "list_source_prefixes",
    "normalize_record_index",
    "parse_uri_bool",
    "parse_uri_list",
    "register_source_loader",
    "root_relative_posix_path",
    "root_relative_stat_entry",
    "source_cache_dir",
    "split_uri_options",
    "stream_sha256_entries",
    "strip_uri_prefix",
]
