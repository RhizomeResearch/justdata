"""Modality-neutral random-access ``RecordSource`` builders with PEP 562 lazy exports.

Importing ``xylax.sources`` registers the ``hf:`` and ``tfds:`` catalog URI
loaders and loads no backend (``pyarrow``, ``datasets``, ``tensorflow_datasets``,
``grain``, ``jax``, or ``torch``); each export imports its module on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports
from xylax.sources.uris import register_builtin_uri_loaders

if TYPE_CHECKING:
    from xylax.sources._types import (
        FolderExtensions,
        FolderLayout,
        JsonlStorageMode,
        ManifestFormat,
    )
    from xylax.sources.arrow import ArrowIPCRecordSource, from_arrow
    from xylax.sources.hf import HFRecordSource, from_hf
    from xylax.sources.mapping import (
        ProjectedRecordSource,
        SchemaProjection,
        project,
    )
    from xylax.sources.tabular import (
        LazyJsonlRecordSource,
        TabularRecordSource,
        from_arrow_table,
        from_columns,
        from_folder,
        from_manifest,
        from_records,
    )
    from xylax.sources.tfds import TFDSRecordSource, from_tfds
    from xylax.sources.wrapping import WrappedRecordSource, wrap

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "_types": (
        "FolderExtensions",
        "FolderLayout",
        "JsonlStorageMode",
        "ManifestFormat",
    ),
    "arrow": ("ArrowIPCRecordSource", "from_arrow"),
    "hf": ("HFRecordSource", "from_hf"),
    "mapping": ("ProjectedRecordSource", "SchemaProjection", "project"),
    "tabular": (
        "LazyJsonlRecordSource",
        "TabularRecordSource",
        "from_arrow_table",
        "from_columns",
        "from_folder",
        "from_manifest",
        "from_records",
    ),
    "tfds": ("TFDSRecordSource", "from_tfds"),
    "wrapping": ("WrappedRecordSource", "wrap"),
}

__all__ = [
    "ArrowIPCRecordSource",
    "FolderExtensions",
    "FolderLayout",
    "HFRecordSource",
    "JsonlStorageMode",
    "LazyJsonlRecordSource",
    "ManifestFormat",
    "ProjectedRecordSource",
    "SchemaProjection",
    "TFDSRecordSource",
    "TabularRecordSource",
    "WrappedRecordSource",
    "from_arrow",
    "from_arrow_table",
    "from_columns",
    "from_folder",
    "from_hf",
    "from_manifest",
    "from_records",
    "from_tfds",
    "project",
    "wrap",
]

register_builtin_uri_loaders()

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
