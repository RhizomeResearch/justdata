"""JAX-, TensorFlow-, and SciPy-free vision benchmark RecordSource adapters.

Uses PEP 562 lazy attribute loading so importing one catalog adapter (for example
``justdata.vision.host.sources.zenodo``) never pulls optional extras (Pillow, OpenCV,
``wilds``, or ``torch``) into ``sys.modules``. Generic local, Hugging Face, and TFDS
sources live in ``justdata.sources``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from justdata._lazy import bind_lazy_exports

if TYPE_CHECKING:
    from justdata.vision.host.sources.wilds import (
        WILDSVisionRecordSource,
        load_wilds_vision_splits,
    )
    from justdata.vision.host.sources.zenodo import (
        ZenodoImageFolderRecordSource,
        load_zenodo_imagefolder_splits,
    )

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "wilds": ("WILDSVisionRecordSource", "load_wilds_vision_splits"),
    "zenodo": ("ZenodoImageFolderRecordSource", "load_zenodo_imagefolder_splits"),
}

__all__ = [
    "WILDSVisionRecordSource",
    "ZenodoImageFolderRecordSource",
    "load_wilds_vision_splits",
    "load_zenodo_imagefolder_splits",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
