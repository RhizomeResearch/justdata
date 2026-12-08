"""JAX-, TensorFlow-, and SciPy-free vision benchmark RecordSource adapters.

Uses PEP 562 lazy attribute loading so importing one catalog adapter (for example
``xylax.vision.host.sources.zenodo``) never pulls optional extras (Pillow, OpenCV,
``wilds``, ``torch``, or ``huggingface_hub``) into ``sys.modules``. Generic local,
Hugging Face, and TFDS sources live in ``xylax.sources``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports

if TYPE_CHECKING:
    from xylax.vision.host.sources.shift import (
        SHIFT_INSTANCE_CLASS_NAMES,
        SHIFT_INSTANCE_CLASS_VALUES,
        SHIFT_SEMANTIC_CLASS_NAMES,
        SHIFT_SEMANTIC_CLASS_VALUES,
        ShiftAnnotation,
        ShiftRecordSource,
        ShiftSplit,
        ShiftView,
        load_shift_splits,
    )
    from xylax.vision.host.sources.wilds import (
        WILDSVisionRecordSource,
        load_wilds_vision_splits,
    )
    from xylax.vision.host.sources.zenodo import (
        ZenodoImageFolderRecordSource,
        load_zenodo_imagefolder_splits,
    )

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "shift": (
        "SHIFT_INSTANCE_CLASS_NAMES",
        "SHIFT_INSTANCE_CLASS_VALUES",
        "SHIFT_SEMANTIC_CLASS_NAMES",
        "SHIFT_SEMANTIC_CLASS_VALUES",
        "ShiftAnnotation",
        "ShiftRecordSource",
        "ShiftSplit",
        "ShiftView",
        "load_shift_splits",
    ),
    "wilds": ("WILDSVisionRecordSource", "load_wilds_vision_splits"),
    "zenodo": ("ZenodoImageFolderRecordSource", "load_zenodo_imagefolder_splits"),
}

__all__ = [
    "SHIFT_INSTANCE_CLASS_NAMES",
    "SHIFT_INSTANCE_CLASS_VALUES",
    "SHIFT_SEMANTIC_CLASS_NAMES",
    "SHIFT_SEMANTIC_CLASS_VALUES",
    "ShiftAnnotation",
    "ShiftRecordSource",
    "ShiftSplit",
    "ShiftView",
    "WILDSVisionRecordSource",
    "ZenodoImageFolderRecordSource",
    "load_shift_splits",
    "load_wilds_vision_splits",
    "load_zenodo_imagefolder_splits",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
