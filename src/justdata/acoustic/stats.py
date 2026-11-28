"""Split-safe acoustic feature statistics wrapper over ``justdata.jax.stats``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from justdata.acoustic.host.sources.dcase2025 import (
    DCASE2025RecordSource,
    allow_stats_on_split,
    assert_stats_allowed,
)


def _iter_underlying_sources(source: Any) -> list[Any]:
    found: list[Any] = []
    stack = [source]
    while stack:
        current = stack.pop()
        if current is None:
            continue
        found.append(current)
        nested = getattr(current, "_source", None)
        if nested is not None:
            stack.append(nested)
        children = getattr(current, "sources", None)
        if isinstance(children, (tuple, list)):
            stack.extend(children)
    return found


def _validate_bundle_splits(bundle: Any, *, allow_override: bool) -> None:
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

    underlying = _iter_underlying_sources(getattr(bundle, "_source", None))
    dcase_sources = [s for s in underlying if isinstance(s, DCASE2025RecordSource)]
    if dcase_sources:
        is_dcase_source = True

    if splits:
        for split in splits:
            if split in allow_stats_on_split or is_dcase_source:
                assert_stats_allowed(split, allow_override=allow_override)
        return

    for dcase_src in dcase_sources:
        if dcase_src.split:
            assert_stats_allowed(dcase_src.split, allow_override=allow_override)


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
