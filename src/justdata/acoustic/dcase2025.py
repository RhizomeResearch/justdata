"""DCASE 2025 Task 1 public helpers, split-safety guards, and JAX bundle builders."""

from __future__ import annotations

from collections.abc import Mapping
import os
from typing import TYPE_CHECKING, Any

from justdata.acoustic.configs import AudioPreset
from justdata.acoustic.host.sources.dcase2025 import (
    DCASE_CLASSES,
    DCASE2025RecordSource,
    DCASE2025Task1Adapter,
    SplitLeakageError,
    allow_stats_on_split,
    assert_stats_allowed,
    dcase2025_task1_adapter,
    known_train_devices,
    load_dcase2025_task1_splits,
    parse_city_from_row,
    parse_device_from_row,
    parse_scene_from_row,
    parse_source_recording_id,
    real_devices,
    simulated_devices,
)
from justdata.core.filters import MetadataFilter, filter_by_metadata
from justdata.core.protocols import PipelineMode
from justdata.core.specs import LoaderOptions, TopologySpec

if TYPE_CHECKING:
    from justdata.core.cache import CachePolicy
    from justdata.core.metadata import MetadataSidecar
    from justdata.jax.loader import PipelineBundle


def _resolve_audio_spec(spec: AudioPreset | str) -> AudioPreset:
    if isinstance(spec, AudioPreset):
        return spec
    if isinstance(spec, str):
        import justdata.acoustic.presets  # noqa: F401

        return AudioPreset.from_preset(spec)
    raise TypeError(
        f"`spec` must be an AudioPreset or registered preset name; got {type(spec).__name__}."
    )


def _default_mode_for_split(split: str, *, source: bool) -> PipelineMode:
    if source and split == "dev_train_25":
        return "train"
    return "eval"


def _compose_domain_filter(
    domain: Mapping[str, Any] | None,
    pre_filter: MetadataFilter | None,
) -> MetadataFilter | None:
    if not domain:
        return pre_filter
    domain_filter = filter_by_metadata(**dict(domain))
    if pre_filter is None:
        return domain_filter
    return domain_filter & pre_filter


def _make_dcase_bundle(
    *,
    dataset: str,
    split: str,
    domain: Mapping[str, Any] | None,
    spec: AudioPreset | str,
    global_batch_size: int,
    loader_options: LoaderOptions | None,
    allow_stats: bool,
    allow_override: bool,
    data_dir: str | os.PathLike[str] | None,
    topology: TopologySpec | None,
    cache: CachePolicy | None,
    sidecar: MetadataSidecar | None,
    pre_filter: MetadataFilter | None,
    source: bool,
) -> PipelineBundle:
    import justdata.acoustic.datasets  # noqa: F401
    from justdata.jax.loader import load

    if allow_stats:
        assert_stats_allowed(split, allow_override=allow_override)

    resolved_spec = _resolve_audio_spec(spec)
    if loader_options is None:
        resolved_options = LoaderOptions(
            global_batch_size=global_batch_size,
            mode=_default_mode_for_split(split, source=source),
        )
    else:
        if not isinstance(loader_options, LoaderOptions):
            raise TypeError(
                f"`loader_options` must be a LoaderOptions or None; "
                f"got {type(loader_options).__name__}."
            )
        resolved_options = loader_options

    combined_filter = _compose_domain_filter(domain, pre_filter)
    return load(
        dataset,
        resolved_spec,
        split=split,
        loader_options=resolved_options,
        data_dir=data_dir,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=combined_filter,
    )


def make_source_dataset(
    dataset: str = "dcase2025_task1",
    split: str = "dev_train_25",
    source_domain: Mapping[str, Any] | None = None,
    spec: AudioPreset | str = "dcase2025_task1_efficientat_32k_1s",
    *,
    global_batch_size: int = 32,
    loader_options: LoaderOptions | None = None,
    allow_stats: bool = True,
    allow_override: bool = False,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle:
    """Build a split-safe DCASE 2025 Task 1 source-domain ``PipelineBundle``."""
    return _make_dcase_bundle(
        dataset=dataset,
        split=split,
        domain=source_domain,
        spec=spec,
        global_batch_size=global_batch_size,
        loader_options=loader_options,
        allow_stats=allow_stats,
        allow_override=allow_override,
        data_dir=data_dir,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=pre_filter,
        source=True,
    )


def make_target_dataset(
    dataset: str = "dcase2025_task1",
    split: str = "dev_test",
    target_domain: Mapping[str, Any] | None = None,
    spec: AudioPreset | str = "dcase2025_task1_efficientat_32k_1s",
    *,
    global_batch_size: int = 32,
    loader_options: LoaderOptions | None = None,
    allow_stats: bool = False,
    allow_override: bool = False,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle:
    """Build a split-safe DCASE 2025 Task 1 target-domain ``PipelineBundle``."""
    return _make_dcase_bundle(
        dataset=dataset,
        split=split,
        domain=target_domain,
        spec=spec,
        global_batch_size=global_batch_size,
        loader_options=loader_options,
        allow_stats=allow_stats,
        allow_override=allow_override,
        data_dir=data_dir,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=pre_filter,
        source=False,
    )


__all__ = [
    "DCASE_CLASSES",
    "DCASE2025RecordSource",
    "DCASE2025Task1Adapter",
    "SplitLeakageError",
    "allow_stats_on_split",
    "assert_stats_allowed",
    "dcase2025_task1_adapter",
    "known_train_devices",
    "load_dcase2025_task1_splits",
    "make_source_dataset",
    "make_target_dataset",
    "parse_city_from_row",
    "parse_device_from_row",
    "parse_scene_from_row",
    "parse_source_recording_id",
    "real_devices",
    "simulated_devices",
]
