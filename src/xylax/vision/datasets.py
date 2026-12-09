"""Vision dataset metadata and RecordSource URI loader registrations (JAX-free).

Registers the domain ``zenodo:``, ``wilds:``, and ``shift:`` catalogs plus the
modality-neutral ``hf:`` and ``tfds:`` catalogs from ``xylax.sources.uris``.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from typing import TYPE_CHECKING, get_args

from xylax._lazy import bind_lazy_exports
from xylax.core.protocols import RecordSource
from xylax.core.registry import DATASET_REGISTRY, DatasetInfo
from xylax.core.sources import register_source_loader
from xylax.sources.uris import register_builtin_uri_loaders
from xylax.vision.host.sources._catalog import ShiftView

if TYPE_CHECKING:
    from xylax.vision.host.sources.adverse_driving import from_acdc, from_muses
    from xylax.vision.host.sources.dense_files import (
        from_ade20k,
        from_cityscapes,
        from_coco_panoptic,
        from_kitti_road,
    )
    from xylax.vision.host.sources.inspection import from_polypgen, from_real_iad
    from xylax.vision.host.sources.wild_time import from_wild_time_fmow

_BUILDERS = {
    "host.sources.dense_files": (
        "from_ade20k",
        "from_cityscapes",
        "from_coco_panoptic",
        "from_kitti_road",
    ),
    "host.sources.adverse_driving": ("from_acdc", "from_muses"),
    "host.sources.inspection": ("from_polypgen", "from_real_iad"),
    "host.sources.wild_time": ("from_wild_time_fmow",),
}
__all__ = [
    "from_acdc",
    "from_ade20k",
    "from_cityscapes",
    "from_coco_panoptic",
    "from_kitti_road",
    "from_muses",
    "from_polypgen",
    "from_real_iad",
    "from_wild_time_fmow",
]
__getattr__, __dir__ = bind_lazy_exports(
    "xylax.vision",
    globals(),
    submodule_exports=_BUILDERS,
)


def _release(name: str, task_type: str, default_preset: str) -> DatasetInfo:
    """A release the user downloads, read by the ``from_<name>`` builder."""
    return DatasetInfo(
        name, "vision", task_type, default_preset, builder=f"{__name__}.from_{name}"
    )


_VISION_DATASETS: tuple[DatasetInfo, ...] = (
    DatasetInfo("cifar10", "vision", "classification", "cifar"),
    DatasetInfo("cifar100", "vision", "classification", "cifar100"),
    DatasetInfo("imagenet", "vision", "classification", "_default"),
    DatasetInfo("imagenette", "vision", "classification", "transfer_224"),
    DatasetInfo("stanford_dogs", "vision", "classification", "transfer_224"),
    _release("kitti_road", "segmentation", "kitti_road_semantic"),
    _release("cityscapes", "segmentation", "cityscapes_semantic"),
    _release("ade20k", "segmentation", "ade20k_semantic"),
    _release("coco_panoptic", "panoptic", "coco_panoptic_lsj"),
    _release("acdc", "segmentation", "acdc_semantic"),
    _release("muses", "segmentation", "muses_semantic"),
    _release("polypgen", "segmentation", "polypgen_semantic"),
    _release("real_iad", "segmentation", "real_iad_anomaly"),
    _release("wild_time_fmow", "classification", "wilds:fmow"),
    DatasetInfo("wilds:camelyon17", "vision", "classification", "wilds:camelyon17"),
    DatasetInfo("wilds:fmow", "vision", "classification", "wilds:fmow"),
    DatasetInfo("wilds:iwildcam", "vision", "classification", "wilds:iwildcam"),
    DatasetInfo("wilds:rxrx1", "vision", "classification", "wilds:rxrx1"),
    *(
        DatasetInfo(f"shift:{view}", "vision", "dense", "shift_detection")
        for view in get_args(ShiftView)
    ),
)

for _info in _VISION_DATASETS:
    DATASET_REGISTRY.register(_info.name, _info)


register_builtin_uri_loaders()


@register_source_loader("zenodo:")
def _load_zenodo_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from xylax.vision.host.sources.zenodo import load_zenodo_imagefolder_splits

    return list(load_zenodo_imagefolder_splits(dataset_name, splits, data_dir=data_dir))


@register_source_loader("wilds:")
def _load_wilds_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from xylax.vision.host.sources.wilds import load_wilds_vision_splits

    return list(load_wilds_vision_splits(dataset_name, splits, data_dir=data_dir))


@register_source_loader("shift:")
def _load_shift_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from xylax.vision.host.sources.shift import load_shift_uri

    return load_shift_uri(dataset_name, splits, data_dir=data_dir)
