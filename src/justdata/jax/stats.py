"""Modality-neutral JAX feature statistics streaming over valid eval batches."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from justdata.core.filters import (
    hashable_metadata_value,
    lookup_metadata_key,
    normalize_group_keys,
)
from justdata.core.metadata import python_value
from justdata.core.protocols import release_source_handles
from justdata.core.stats import WelfordAccumulator
from justdata.jax.etl import iter_valid_device_batches

if TYPE_CHECKING:
    from justdata.jax.loader import PipelineBundle


def _normalize_axes(axes: Sequence[str | int]) -> tuple[str | int, ...]:
    if isinstance(axes, (str, bytes)) or not isinstance(axes, Iterable):
        raise TypeError(
            "`axes` must be a non-empty sequence of axis names or integers."
        )
    normalized = tuple(axes)
    if not normalized:
        raise ValueError("`axes` must not be empty.")
    return normalized


def _lookup_groupby_value(metadata: Mapping[str, Any], key: str) -> Any:
    found, raw_val = lookup_metadata_key(metadata, key)
    if not found:
        raise KeyError(f"Groupby metadata key {key!r} not found in record metadata.")
    return hashable_metadata_value(python_value(raw_val))


def compute_feature_stats(
    bundle: PipelineBundle,
    *,
    feature_key: str,
    axes: Sequence[str | int],
    groupby: str | Sequence[str] | None = None,
    cutpoint: str | None = None,
) -> dict[Any, dict[str, Any]]:
    """Compute exact ``float64`` Welford feature statistics over a single-host eval bundle.

    Streams valid (``padding_mask == True``) rows through ``justdata.jax.etl`` into
    ``justdata.core.stats.WelfordAccumulator``, joining string ``groupby`` keys in the
    main process via ``source.get_record_metadata(idx)`` and preserving rank ``[N_g, ...]``.
    """
    if getattr(bundle, "mode", None) != "eval":
        raise ValueError(
            "compute_feature_stats requires `bundle.mode == 'eval'`. "
            "Build a single-host LoaderOptions(..., mode='eval') bundle over the training split."
        )
    topology = getattr(bundle, "topology", None)
    if topology is None or topology.process_count != 1:
        process_count = None if topology is None else topology.process_count
        raise ValueError(
            "compute_feature_stats requires a single-host bundle "
            f"(`bundle.topology.process_count == 1`), got process_count={process_count!r}. "
            "Build a single-host LoaderOptions(..., mode='eval') bundle over the training split."
        )
    if not isinstance(feature_key, str) or not feature_key:
        raise ValueError("`feature_key` must be a non-empty string.")

    norm_axes = _normalize_axes(axes)
    group_keys = None if groupby is None else normalize_group_keys(groupby)
    plan = bundle._plan
    source = bundle._source
    loader_options = bundle._loader_options

    # At `cutpoint="device_frontend"`, acoustic frontends emit canonical rank-4
    # [B, T, F, C] spectrograms, or rank-3 [B, T, C] for `raw_waveform`, before
    # layout remapping; `layout=None` resolves named axes across both.
    layout = None if cutpoint == "device_frontend" else plan.layout
    accumulators: dict[Any, WelfordAccumulator] = {}

    def _get_accumulator(group_key: Any) -> WelfordAccumulator:
        acc = accumulators.get(group_key)
        if acc is None:
            acc = WelfordAccumulator(
                axes=norm_axes,
                feature_key=feature_key,
                layout=layout,
            )
            accumulators[group_key] = acc
        return acc

    try:
        for valid_batch, valid_indices in iter_valid_device_batches(
            source,
            plan,
            loader_options=loader_options,
            topology=topology,
            cutpoint=cutpoint,
            epoch=0,
            key=None,
            canonical_order=False,
            source_name=getattr(bundle, "_source_name", ""),
            split_name=getattr(bundle, "_split_name", ""),
            # The bundle ran the worker preflight on this source when it was built.
            skip_worker_preflight=True,
        ):
            if feature_key not in valid_batch:
                raise KeyError(
                    f"Feature key {feature_key!r} not found in device batch; "
                    f"available keys: {sorted(valid_batch.keys())}."
                )
            features = np.asarray(valid_batch[feature_key])
            if features.shape[0] == 0:
                continue

            if group_keys is None:
                _get_accumulator("all").update(features)
                continue

            rows_by_group: dict[Any, list[int]] = {}
            for row_pos, raw_idx in enumerate(valid_indices):
                metadata = source.get_record_metadata(int(raw_idx))
                values = tuple(
                    _lookup_groupby_value(metadata, key) for key in group_keys
                )
                group_val = values[0] if len(values) == 1 else values
                rows_by_group.setdefault(group_val, []).append(row_pos)

            for group_val, row_positions in rows_by_group.items():
                sub_batch = features[np.asarray(row_positions, dtype=np.intp)]
                _get_accumulator(group_val).update(sub_batch)
    finally:
        # Metadata joins reopen source handles in this process.
        release_source_handles(source)

    return {group_key: acc.finalize() for group_key, acc in accumulators.items()}


__all__ = ["compute_feature_stats"]
