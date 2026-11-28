"""Cross-modal corruption dataset builder (v2 vision + transitional v1 coexistence)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from typing import TYPE_CHECKING, Any, Literal, overload

from justdata.core.specs import LoaderOptions, PipelineSpec, TopologySpec

if TYPE_CHECKING:
    from justdata.core._cache_v2 import CachePolicy
    from justdata.core.filters import MetadataFilter
    from justdata.core.metadata import MetadataSidecar
    from justdata.core.protocols import RecordSource
    from justdata.jax.loader import PipelineBundle


@overload
def create_corruption_datasets(
    modality: Literal["vision", "acoustic"],
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    corruption_types: str,
    severity: int = 3,
    loader_options: LoaderOptions,
    corruption_versions: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
    **kwargs: Any,
) -> PipelineBundle: ...


@overload
def create_corruption_datasets(
    modality: Literal["vision", "acoustic"],
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    corruption_types: Sequence[str],
    severity: int = 3,
    loader_options: LoaderOptions,
    corruption_versions: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
    **kwargs: Any,
) -> list[PipelineBundle]: ...


@overload
def create_corruption_datasets(
    modality: Literal["vision", "acoustic"],
    *args: Any,
    **kwargs: Any,
) -> Any: ...


def create_corruption_datasets(
    modality: Literal["vision", "acoustic"],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Dispatch corruption dataset creation for ``modality`` (``'vision'`` or ``'acoustic'``).

    For ``modality='vision'`` with a v2 ``PipelineSpec``, delegates to
    ``justdata.vision.minic.create_minic_datasets`` returning a ``PipelineBundle``
    or ``list[PipelineBundle]``. Retains transitional v1 TensorFlow dispatch when
    ``not isinstance(spec, PipelineSpec)`` (and for ``modality='acoustic'``).
    """
    if modality == "vision":
        import justdata.vision  # noqa: F401
        from justdata.vision.minic import create_minic_datasets

        has_v2_spec = (
            len(args) >= 3 and isinstance(args[2], PipelineSpec)
        ) or isinstance(kwargs.get("spec"), PipelineSpec)
        has_v2_options = kwargs.get("loader_options") is not None

        if has_v2_spec or has_v2_options:
            return create_minic_datasets(*args, **kwargs)

        return _create_vision_corruptions_v1(*args, **kwargs)

    if modality == "acoustic":
        import justdata.acoustic  # noqa: F401
        from justdata.acoustic.corruptions import create_audio_corruption_datasets

        return _create_acoustic_corruptions_v1(
            create_audio_corruption_datasets, *args, **kwargs
        )

    raise ValueError("modality must be 'vision' or 'acoustic'.")


def _create_vision_corruptions_v1(
    corruption_types: list[str] | str,
    severity: int,
    base_dataset: str,
    preset: str | None,
    *,
    split: str = "validation",
    seed: int = 0,
    **load_kwargs: Any,
) -> Any:
    from justdata.core.registry import get_pipeline
    from justdata.vision.minic import create_minic_datasets

    kwargs = dict(load_kwargs)
    kwargs.setdefault("dataset_names_arg", base_dataset)
    kwargs.setdefault("splits_arg", split)
    kwargs.setdefault("dataset_type", "train" if split == "train" else "validation")
    kwargs.setdefault("seed", seed)
    if "pipeline" not in kwargs and "postprocess_fn" not in kwargs:
        kwargs["pipeline"] = get_pipeline(dataset=base_dataset, preset=preset)
    return create_minic_datasets(
        corruption_types=corruption_types,
        severity=severity,
        **kwargs,
    )


def _create_acoustic_corruptions_v1(
    builder: Any,
    corruption_types: list[str] | str,
    severity: int,
    base_dataset: str,
    preset: str | None,
    *,
    split: str = "validation",
    seed: int = 0,
    **load_kwargs: Any,
) -> Any:
    return builder(
        corruption_types=corruption_types,
        severity=severity,
        base_dataset=base_dataset,
        preset=preset,
        split=split,
        seed=seed,
        **load_kwargs,
    )


__all__ = ["create_corruption_datasets"]
