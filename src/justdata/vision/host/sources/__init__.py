"""JAX-, TensorFlow-, and SciPy-free vision RecordSource adapters.

Uses PEP 562 lazy attribute loading so importing one catalog adapter (for example
``justdata.vision.host.sources.hf``) never pulls optional extras (Pillow, OpenCV,
``tensorflow-datasets``, ``wilds``, or ``torch``) into ``sys.modules``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from justdata._lazy import bind_lazy_exports
from justdata.core.sources import source_cache_dir


def _normalize_scalar_int_label(raw_label: Any) -> Any:
    label_arr = np.asarray(raw_label)
    if label_arr.ndim == 0 and np.issubdtype(label_arr.dtype, np.integer):
        return np.int64(label_arr.item())
    return label_arr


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

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "files": ("FilePairRecordSource",),
    "hf": ("HFVisionRecordSource", "load_huggingface_vision_splits"),
    "tfds": ("TFDSRecordSource", "load_tfds_vision_splits"),
    "wilds": ("WILDSVisionRecordSource", "load_wilds_vision_splits"),
    "zenodo": ("ZenodoImageFolderRecordSource", "load_zenodo_imagefolder_splits"),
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

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
