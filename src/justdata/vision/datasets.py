"""Vision dataset metadata and RecordSource URI loader registrations (JAX-free)."""

from __future__ import annotations

from collections.abc import Sequence
import os

from justdata.core.protocols import RecordSource
from justdata.core.registry import DATASET_REGISTRY, DatasetInfo
from justdata.core.sources import register_source_loader, split_uri_options

_VISION_DATASETS: tuple[DatasetInfo, ...] = (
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

for _info in _VISION_DATASETS:
    DATASET_REGISTRY.register(_info.name, _info)


_HF_VISION_URI_OPTIONS = ("image_column", "label_column", "mask_column")


@register_source_loader("hf:")
def _load_hf_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.vision.host.sources.hf import load_huggingface_vision_splits

    name, options = split_uri_options(
        dataset_name, "hf:", allowed=_HF_VISION_URI_OPTIONS
    )
    # Label-free splits serve self-supervised specs; load() rejects a spec whose
    # host_schema needs ``label`` over them.
    return list(
        load_huggingface_vision_splits(
            f"hf:{name}",
            splits,
            data_dir=data_dir,
            image_column=options.get("image_column", "image"),
            label_column=options.get("label_column", "label"),
            mask_column=options.get("mask_column"),
            require_label=False,
        )
    )


@register_source_loader("zenodo:")
def _load_zenodo_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.vision.host.sources.zenodo import load_zenodo_imagefolder_splits

    return list(load_zenodo_imagefolder_splits(dataset_name, splits, data_dir=data_dir))


@register_source_loader("wilds:")
def _load_wilds_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.vision.host.sources.wilds import load_wilds_vision_splits

    return list(load_wilds_vision_splits(dataset_name, splits, data_dir=data_dir))


@register_source_loader("tfds:")
def _load_tfds_vision_record_sources(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    from justdata.vision.host.sources.tfds import load_tfds_vision_splits

    return list(load_tfds_vision_splits(dataset_name, splits, data_dir=data_dir))
