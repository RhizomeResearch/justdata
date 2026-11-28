"""Vision dataset metadata and v2 RecordSource URI loader registrations (JAX-free)."""

from __future__ import annotations

from collections.abc import Sequence
import os

from justdata.core.protocols import RecordSource
from justdata.core.registry import DATASET_REGISTRY, DatasetInfo, register_dataset
from justdata.core.sources import (
    register_lazy_source_loader_module,
    register_record_source_loader,
)

# Legacy v1 dataset metadata registrations (kept while v1 callers coexist).
register_dataset("cifar10", "classification", modality="vision")
register_dataset("cifar100", "classification", modality="vision")
register_dataset("imagenet", "classification", modality="vision")
register_dataset("imagenette", "classification", modality="vision")
register_dataset("stanford_dogs", "classification", modality="vision")
register_dataset("kitti_road", "segmentation", modality="vision")
register_dataset("zenodo:", "classification", modality="vision")

for _legacy_prefix in ("hf:", "zenodo:", "wilds:"):
    register_lazy_source_loader_module(_legacy_prefix, "justdata.vision.sources")

register_dataset(
    "wilds:camelyon17",
    "classification",
    modality="vision",
    preset="wilds:camelyon17",
)
register_dataset(
    "wilds:fmow",
    "classification",
    modality="vision",
    preset="wilds:fmow",
)
register_dataset(
    "wilds:iwildcam",
    "classification",
    modality="vision",
    preset="wilds:iwildcam",
)
register_dataset(
    "wilds:rxrx1",
    "classification",
    modality="vision",
    preset="wilds:rxrx1",
)

# v2.0 DATASET_REGISTRY registrations.
_V2_VISION_DATASETS: tuple[DatasetInfo, ...] = (
    DatasetInfo("cifar10", "vision", "classification", "cifar"),
    DatasetInfo("cifar100", "vision", "classification", "cifar100"),
    DatasetInfo("imagenet", "vision", "classification", "_default"),
    DatasetInfo("imagenette", "vision", "classification", "_default"),
    DatasetInfo("stanford_dogs", "vision", "classification", "_default"),
    DatasetInfo("kitti_road", "vision", "segmentation", "kitti_road"),
    DatasetInfo("zenodo:", "vision", "classification", "_default"),
    DatasetInfo("wilds:camelyon17", "vision", "classification", "wilds:camelyon17"),
    DatasetInfo("wilds:fmow", "vision", "classification", "wilds:fmow"),
    DatasetInfo("wilds:iwildcam", "vision", "classification", "wilds:iwildcam"),
    DatasetInfo("wilds:rxrx1", "vision", "classification", "wilds:rxrx1"),
)

for _info in _V2_VISION_DATASETS:
    DATASET_REGISTRY.register(_info.name, _info)


@register_record_source_loader("hf:")
def _load_hf_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.vision.host.sources.hf import load_huggingface_vision_splits

    return list(load_huggingface_vision_splits(dataset_name, splits, data_dir=data_dir))


@register_record_source_loader("zenodo:")
def _load_zenodo_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.vision.host.sources.zenodo import load_zenodo_imagefolder_splits

    return list(load_zenodo_imagefolder_splits(dataset_name, splits, data_dir=data_dir))


@register_record_source_loader("wilds:")
def _load_wilds_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.vision.host.sources.wilds import load_wilds_vision_splits

    return list(load_wilds_vision_splits(dataset_name, splits, data_dir=data_dir))


@register_record_source_loader("tfds:")
def _load_tfds_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.vision.host.sources.tfds import load_tfds_vision_splits

    return list(load_tfds_vision_splits(dataset_name, splits, data_dir=data_dir))
