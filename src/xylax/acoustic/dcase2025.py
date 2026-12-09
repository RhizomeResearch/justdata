"""DCASE 2025 Task 1 public helpers, split-safety guards, and JAX bundle builders."""

from __future__ import annotations

from collections.abc import Mapping
import os
from typing import TYPE_CHECKING, Any

from xylax.acoustic.configs import AudioPreset
from xylax.acoustic.host.sources.dcase2025 import (
    DCASE_CLASSES,
    DCASE2025RecordSource,
    DCASE2025Task1Adapter,
    SplitLeakageError,
    allow_stats_on_split,
    assert_stats_allowed,
    dcase2025_task1_adapter,
    from_dcase2025,
    known_train_devices,
    parse_city_from_row,
    parse_device_from_row,
    parse_scene_from_row,
    parse_source_recording_id,
    real_devices,
    simulated_devices,
)
from xylax.core.filters import MetadataFilter, filter_by_metadata
from xylax.core.protocols import (
    PipelineMode,
    RecordSource,
    describe_source_tree,
    descriptor_splits,
    memoize_source_provenance,
)
from xylax.core.specs import LoaderOptions, TopologySpec

if TYPE_CHECKING:
    from xylax.core.cache import CachePolicy
    from xylax.core.metadata import MetadataSidecar
    from xylax.jax.loader import PipelineBundle


def _resolve_audio_spec(spec: AudioPreset | str) -> AudioPreset:
    if isinstance(spec, AudioPreset):
        return spec
    if isinstance(spec, str):
        import xylax.acoustic.presets  # noqa: F401

        return AudioPreset.from_preset(spec)
    raise TypeError(
        f"`spec` must be an AudioPreset or registered preset name; got {type(spec).__name__}."
    )


def _default_mode_for_split(split: str, *, is_source_domain: bool) -> PipelineMode:
    if is_source_domain and split == "dev_train_25":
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


def _resolve_dcase_source(
    source: str | os.PathLike[str] | RecordSource,
    *,
    split: str,
    manifest: str | os.PathLike[str] | None,
) -> RecordSource:
    """Build the DCASE source for ``split``, or check that a given source is that split."""
    if isinstance(source, (str, os.PathLike)):
        return from_dcase2025(source, split=split, manifest=manifest)
    if not isinstance(source, RecordSource):
        raise TypeError(
            "`source` must be the DCASE dataset directory or a RecordSource; "
            f"got {type(source).__name__}."
        )
    if manifest is not None:
        raise ValueError(
            "`manifest` locates the manifest under a DCASE dataset directory; it "
            "cannot be combined with a RecordSource."
        )
    # The split-leakage guard checks `split`, so it must be the data's own split.
    reported = descriptor_splits(describe_source_tree(source))
    if reported != (split,):
        found = ", ".join(map(repr, reported)) or "no split"
        raise ValueError(
            f"split={split!r} must be the one split the source reports; it reports "
            f"{found}. Build the source for that split (for example "
            "from_hf(..., split=...)) and pass the same name as `split`."
        )
    return source


def _make_dcase_bundle(
    *,
    source: str | os.PathLike[str] | RecordSource,
    manifest: str | os.PathLike[str] | None,
    split: str,
    domain: Mapping[str, Any] | None,
    spec: AudioPreset | str,
    global_batch_size: int,
    loader_options: LoaderOptions | None,
    allow_stats: bool,
    allow_override: bool,
    topology: TopologySpec | None,
    cache: CachePolicy | None,
    sidecar: MetadataSidecar | None,
    pre_filter: MetadataFilter | None,
    is_source_domain: bool,
) -> PipelineBundle:
    from xylax.jax.loader import load

    if allow_stats:
        assert_stats_allowed(split, allow_override=allow_override)

    resolved_spec = _resolve_audio_spec(spec)
    if loader_options is None:
        resolved_options = LoaderOptions(
            global_batch_size=global_batch_size,
            mode=_default_mode_for_split(split, is_source_domain=is_source_domain),
        )
    else:
        if not isinstance(loader_options, LoaderOptions):
            raise TypeError(
                f"`loader_options` must be a LoaderOptions or None; "
                f"got {type(loader_options).__name__}."
            )
        resolved_options = loader_options

    combined_filter = _compose_domain_filter(domain, pre_filter)
    # One provenance scope, so checking a given source's split and loading it digest
    # each node once.
    with memoize_source_provenance():
        return load(
            _resolve_dcase_source(source, split=split, manifest=manifest),
            resolved_spec,
            loader_options=resolved_options,
            topology=topology,
            cache=cache,
            sidecar=sidecar,
            pre_filter=combined_filter,
        )


def make_source_dataset(
    source: str | os.PathLike[str] | RecordSource,
    split: str = "dev_train_25",
    source_domain: Mapping[str, Any] | None = None,
    spec: AudioPreset | str = "dcase2025_task1_efficientat_32k_1s",
    *,
    manifest: str | os.PathLike[str] | None = None,
    global_batch_size: int = 32,
    loader_options: LoaderOptions | None = None,
    allow_stats: bool = True,
    allow_override: bool = False,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle:
    """Build a split-safe DCASE 2025 Task 1 source-domain ``PipelineBundle``.

    ``source`` is the DCASE dataset directory (read with ``manifest`` as in
    ``from_dcase2025``) or a ``RecordSource`` that reports exactly ``split``.
    """
    return _make_dcase_bundle(
        source=source,
        manifest=manifest,
        split=split,
        domain=source_domain,
        spec=spec,
        global_batch_size=global_batch_size,
        loader_options=loader_options,
        allow_stats=allow_stats,
        allow_override=allow_override,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=pre_filter,
        is_source_domain=True,
    )


def make_target_dataset(
    source: str | os.PathLike[str] | RecordSource,
    split: str = "dev_test",
    target_domain: Mapping[str, Any] | None = None,
    spec: AudioPreset | str = "dcase2025_task1_efficientat_32k_1s",
    *,
    manifest: str | os.PathLike[str] | None = None,
    global_batch_size: int = 32,
    loader_options: LoaderOptions | None = None,
    allow_stats: bool = False,
    allow_override: bool = False,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle:
    """Build a split-safe DCASE 2025 Task 1 target-domain ``PipelineBundle``.

    ``source`` is the DCASE dataset directory (read with ``manifest`` as in
    ``from_dcase2025``) or a ``RecordSource`` that reports exactly ``split``.
    """
    return _make_dcase_bundle(
        source=source,
        manifest=manifest,
        split=split,
        domain=target_domain,
        spec=spec,
        global_batch_size=global_batch_size,
        loader_options=loader_options,
        allow_stats=allow_stats,
        allow_override=allow_override,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=pre_filter,
        is_source_domain=False,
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
    "from_dcase2025",
    "make_source_dataset",
    "make_target_dataset",
    "parse_city_from_row",
    "parse_device_from_row",
    "parse_scene_from_row",
    "parse_source_recording_id",
    "real_devices",
    "simulated_devices",
]
