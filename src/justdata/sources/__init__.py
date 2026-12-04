"""Modality-neutral random-access ``RecordSource`` builders with PEP 562 lazy exports.

Importing ``justdata.sources`` registers the ``hf:`` and ``tfds:`` catalog URI
loaders and loads no backend (``pyarrow``, ``datasets``, ``tensorflow_datasets``,
``grain``, ``jax``, or ``torch``); each export imports its module on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from justdata._lazy import bind_lazy_exports
from justdata.sources.uris import register_builtin_uri_loaders

if TYPE_CHECKING:
    from justdata.sources._types import FolderExtensions, FolderLayout, ManifestFormat
    from justdata.sources.arrow import ArrowIPCRecordSource, from_arrow
    from justdata.sources.hf import HFRecordSource, from_hf
    from justdata.sources.mapping import (
        ProjectedRecordSource,
        SchemaProjection,
        project,
    )
    from justdata.sources.tabular import (
        TabularRecordSource,
        from_arrow_table,
        from_columns,
        from_folder,
        from_manifest,
        from_records,
    )
    from justdata.sources.tfds import TFDSRecordSource, from_tfds
    from justdata.sources.wrapping import WrappedRecordSource, wrap

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "_types": ("FolderExtensions", "FolderLayout", "ManifestFormat"),
    "arrow": ("ArrowIPCRecordSource", "from_arrow"),
    "hf": ("HFRecordSource", "from_hf"),
    "mapping": ("ProjectedRecordSource", "SchemaProjection", "project"),
    "tabular": (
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
