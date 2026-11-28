"""JAX-, TensorFlow-, and SciPy-free vision RecordSource adapters.

Uses PEP 562 lazy attribute loading so importing one catalog adapter (for example
``justdata.vision.host.sources.hf``) never pulls optional extras (Pillow, OpenCV,
``tensorflow-datasets``, ``wilds``, or ``torch``) into ``sys.modules``.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from justdata.vision.host.sources.files import FilePairRecordSource
    from justdata.vision.host.sources.hf import (
        HFVisionRecordSource,
        load_huggingface_vision_splits,
    )
    from justdata.vision.host.sources.tfds import (
        TFDSRecordSource,
        load_tfds_vision_splits,
    )
    from justdata.vision.host.sources.wilds import (
        WILDSVisionRecordSource,
        load_wilds_vision_splits,
    )
    from justdata.vision.host.sources.zenodo import (
        ZenodoImageFolderRecordSource,
        load_zenodo_imagefolder_splits,
    )


def source_cache_dir(
    data_dir: str | os.PathLike[str] | None,
    *parts: str,
) -> Path:
    """Resolve the uniform per-source cache directory under ``data_dir`` or ``~/.cache/justdata``."""
    root = (
        Path(data_dir).expanduser()
        if data_dir is not None
        else Path.home() / ".cache" / "justdata"
    )
    return root.joinpath(*parts)


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FilePairRecordSource": (
        "justdata.vision.host.sources.files",
        "FilePairRecordSource",
    ),
    "HFVisionRecordSource": (
        "justdata.vision.host.sources.hf",
        "HFVisionRecordSource",
    ),
    "TFDSRecordSource": ("justdata.vision.host.sources.tfds", "TFDSRecordSource"),
    "WILDSVisionRecordSource": (
        "justdata.vision.host.sources.wilds",
        "WILDSVisionRecordSource",
    ),
    "ZenodoImageFolderRecordSource": (
        "justdata.vision.host.sources.zenodo",
        "ZenodoImageFolderRecordSource",
    ),
    "load_huggingface_vision_splits": (
        "justdata.vision.host.sources.hf",
        "load_huggingface_vision_splits",
    ),
    "load_tfds_vision_splits": (
        "justdata.vision.host.sources.tfds",
        "load_tfds_vision_splits",
    ),
    "load_wilds_vision_splits": (
        "justdata.vision.host.sources.wilds",
        "load_wilds_vision_splits",
    ),
    "load_zenodo_imagefolder_splits": (
        "justdata.vision.host.sources.zenodo",
        "load_zenodo_imagefolder_splits",
    ),
}

__all__ = [
    "FilePairRecordSource",
    "HFVisionRecordSource",
    "TFDSRecordSource",
    "WILDSVisionRecordSource",
    "ZenodoImageFolderRecordSource",
    "load_huggingface_vision_splits",
    "load_tfds_vision_splits",
    "load_wilds_vision_splits",
    "load_zenodo_imagefolder_splits",
    "source_cache_dir",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
