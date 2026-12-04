"""Split-safe acoustic feature statistics wrapper over ``justdata.jax.stats``."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from justdata.acoustic.host.sources.dcase2025 import (
    DCASE2025RecordSource,
    allow_stats_on_split,
    assert_stats_allowed,
)
from justdata.core.protocols import walk_record_sources


def _iter_descriptor_nodes(node: Any) -> Iterator[Mapping[str, Any]]:
    if not isinstance(node, Mapping):
        return
    yield node
    children = node.get("children", ())
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from _iter_descriptor_nodes(child)


def _validate_bundle_splits(bundle: Any, *, allow_override: bool) -> None:
    """Apply DCASE split guards from recorded splits, live sources, and descriptors.

    Descriptors are recorded from the pre-cache source, so a cached bundle whose live
    source is an ``ArrowRecordStore`` still carries its DCASE splits.
    """
    config = getattr(bundle, "config", None)
    source_desc: Mapping[str, Any] = {}
    if config is not None and hasattr(config, "to_dict"):
        cfg_dict = config.to_dict()
        if isinstance(cfg_dict, Mapping):
            raw_source = cfg_dict.get("source")
            if isinstance(raw_source, Mapping):
                source_desc = raw_source

    raw_splits = source_desc.get("splits", ())
    splits = [str(s) for s in raw_splits if isinstance(s, str) and s]
    raw_sources = source_desc.get("sources", ())
    is_dcase_source = any("dcase2025" in str(src).lower() for src in raw_sources)

    live_source = getattr(bundle, "_source", None)
    dcase_splits = [
        node.split
        for node in (
            walk_record_sources(live_source) if live_source is not None else ()
        )
        if isinstance(node, DCASE2025RecordSource) and node.split
    ]
    raw_descriptors = source_desc.get("descriptors", ())
    if isinstance(raw_descriptors, (list, tuple)):
        for descriptor in raw_descriptors:
            dcase_splits.extend(
                str(node["split"])
                for node in _iter_descriptor_nodes(descriptor)
                if node.get("kind") == "dcase2025_task1" and node.get("split")
            )
    if dcase_splits:
        is_dcase_source = True

    for split in splits:
        if split in allow_stats_on_split or is_dcase_source:
            assert_stats_allowed(split, allow_override=allow_override)
    for split in dict.fromkeys(dcase_splits):
        assert_stats_allowed(split, allow_override=allow_override)


def compute_feature_stats(
    bundle: Any,
    *,
    feature_key: str = "features",
    axes: Sequence[str | int] = ("time",),
    groupby: str | Sequence[str] | None = "device",
    cutpoint: str | None = "device_frontend",
    allow_override: bool = False,
) -> dict[Any, dict[str, Any]]:
    """Compute split-safe ``float64`` Welford acoustic feature statistics over an eval bundle.

    Validates split(s) recorded in ``bundle.config`` against DCASE 2025 Task 1 split-safety
    rules via ``assert_stats_allowed(split, allow_override=allow_override)`` before
    delegating to ``justdata.jax.stats.compute_feature_stats``. Defaults to
    ``feature_key="features"`` and ``cutpoint="device_frontend"`` because every acoustic
    frontend emits canonical ``"features"`` at ``device_frontend`` prior to final layout
    remapping.
    """
    from justdata.jax.stats import compute_feature_stats as jax_compute_feature_stats

    _validate_bundle_splits(bundle, allow_override=allow_override)
    return jax_compute_feature_stats(
        bundle,
        feature_key=feature_key,
        axes=axes,
        groupby=groupby,
        cutpoint=cutpoint,
    )


__all__ = ["compute_feature_stats"]
