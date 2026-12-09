"""Vision dataset metadata and RecordSource URI loader registrations (JAX-free).

Registers the domain ``zenodo:``, ``wilds:``, and ``shift:`` catalogs plus the
modality-neutral ``hf:`` and ``tfds:`` catalogs from ``xylax.sources.uris``.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from typing import get_args

from xylax.core.protocols import RecordSource
from xylax.core.registry import DATASET_REGISTRY, DatasetInfo
from xylax.core.sources import register_source_loader
from xylax.sources.uris import register_builtin_uri_loaders
from xylax.vision.host.sources._shift_views import ShiftView

_VISION_DATASETS: tuple[DatasetInfo, ...] = (
    DatasetInfo("cifar10", "vision", "classification", "cifar"),
    DatasetInfo("cifar100", "vision", "classification", "cifar100"),
    DatasetInfo("imagenet", "vision", "classification", "_default"),
    DatasetInfo("imagenette", "vision", "classification", "_default"),
    DatasetInfo("stanford_dogs", "vision", "classification", "_default"),
    DatasetInfo("kitti_road", "vision", "segmentation", "kitti_road"),
    DatasetInfo("wilds:camelyon17", "vision", "classification", "wilds:camelyon17"),
    DatasetInfo("wilds:fmow", "vision", "classification", "wilds:fmow"),
    DatasetInfo("wilds:iwildcam", "vision", "classification", "wilds:iwildcam"),
    DatasetInfo("wilds:rxrx1", "vision", "classification", "wilds:rxrx1"),
    *(
        DatasetInfo(f"shift:{view}", "vision", "dense", "segmentation_a2")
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
