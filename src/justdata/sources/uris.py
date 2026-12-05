"""Catalog URI loaders (``hf:`` and ``tfds:``) for ``justdata.sources``.

Registration touches only ``justdata.core.sources``; each loader imports its backend
module when a URI is resolved.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from typing import Any

from justdata.core.sources import (
    register_source_loader,
    source_cache_dir,
    split_uri_options,
    strip_uri_prefix,
)

HF_PREFIX = "hf:"
TFDS_PREFIX = "tfds:"
_HF_OPTIONS = ("config", "revision")


def _load_hf_uri(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[Any]:
    from justdata.sources.hf import from_hf

    try:
        name, options = split_uri_options(dataset_name, HF_PREFIX, allowed=_HF_OPTIONS)
    except ValueError as exc:
        raise ValueError(
            f"{exc} Rename columns in Python instead of URI query options, e.g. "
            "justdata.sources.from_hf('<repo>', split=..., "
            "columns={'image': '<column>'})."
        ) from exc
    if not name:
        raise ValueError(f"{HF_PREFIX} URIs require a dataset repository name.")
    return [
        from_hf(
            name,
            split=split,
            config_name=options.get("config"),
            revision=options.get("revision"),
            data_dir=data_dir,
        )
        for split in splits
    ]


def _load_tfds_uri(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[Any]:
    from justdata.sources.tfds import _open_tfds_leaf

    name = strip_uri_prefix(dataset_name, TFDS_PREFIX)
    tfds_dir = os.fspath(source_cache_dir(data_dir, "tfds"))
    return [
        _open_tfds_leaf(name, split=split, data_dir=tfds_dir, by_name=True)
        for split in splits
    ]


def register_builtin_uri_loaders() -> None:
    """Register the ``hf:`` and ``tfds:`` catalog loaders; repeated calls are no-ops."""
    register_source_loader(HF_PREFIX, exist_ok=True)(_load_hf_uri)
    register_source_loader(TFDS_PREFIX, exist_ok=True)(_load_tfds_uri)


__all__ = ["HF_PREFIX", "TFDS_PREFIX", "register_builtin_uri_loaders"]
