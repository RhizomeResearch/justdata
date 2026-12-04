"""Cross-modal corruption dataset builder dispatching to vision and acoustic modalities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from typing import TYPE_CHECKING, Any, overload

from justdata.core.registry import Modality
from justdata.core.specs import LoaderOptions, PipelineSpec, TopologySpec

if TYPE_CHECKING:
    from justdata.core.cache import CachePolicy
    from justdata.core.filters import MetadataFilter
    from justdata.core.metadata import MetadataSidecar
    from justdata.core.protocols import RecordSource
    from justdata.jax.loader import PipelineBundle


@overload
def create_corruption_datasets(
    modality: Modality,
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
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
    modality: Modality,
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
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


def create_corruption_datasets(
    modality: Modality,
    *args: Any,
    **kwargs: Any,
) -> PipelineBundle | list[PipelineBundle]:
    """Dispatch corruption dataset creation for ``modality`` (``'vision'`` or ``'acoustic'``).

    Delegates to ``justdata.vision.minic.create_minic_datasets`` for vision and
    ``justdata.acoustic.corruptions.create_audio_corruption_datasets`` for acoustic.
    """
    if modality == "vision":
        import justdata.vision  # noqa: F401
        from justdata.vision.minic import create_minic_datasets

        return create_minic_datasets(*args, **kwargs)

    if modality == "acoustic":
        import justdata.acoustic  # noqa: F401
        from justdata.acoustic.corruptions import create_audio_corruption_datasets

        return create_audio_corruption_datasets(*args, **kwargs)

    raise ValueError("modality must be 'vision' or 'acoustic'.")


__all__ = ["create_corruption_datasets"]
