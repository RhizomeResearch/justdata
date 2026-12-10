"""Cross-modal corruption dataset builder dispatching to vision and acoustic modalities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from typing import TYPE_CHECKING, Any, get_args, overload

from xylax.core.registry import CorruptionModality
from xylax.core.specs import LoaderOptions, PipelineSpec, TopologySpec

if TYPE_CHECKING:
    from xylax.core.cache import CachePolicy
    from xylax.core.filters import MetadataFilter
    from xylax.core.metadata import MetadataSidecar
    from xylax.core.protocols import RecordSource
    from xylax.jax.loader import PipelineBundle


@overload
def create_corruption_datasets(
    modality: CorruptionModality,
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
    modality: CorruptionModality,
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
    modality: CorruptionModality,
    *args: Any,
    **kwargs: Any,
) -> PipelineBundle | list[PipelineBundle]:
    """Dispatch corruption dataset creation for ``modality`` (``'vision'`` or ``'acoustic'``).

    Delegates to ``xylax.vision.minic.create_minic_datasets`` for vision and
    ``xylax.acoustic.corruptions.create_audio_corruption_datasets`` for acoustic.
    """
    if modality not in get_args(CorruptionModality):
        raise ValueError(
            f"Unsupported corruption modality {modality!r}; "
            f"supported corruption modalities: {get_args(CorruptionModality)}."
        )

    if modality == "vision":
        from xylax.vision.minic import create_minic_datasets

        return create_minic_datasets(*args, **kwargs)

    from xylax.acoustic.corruptions import create_audio_corruption_datasets

    return create_audio_corruption_datasets(*args, **kwargs)


__all__ = ["create_corruption_datasets"]
