"""Opt-in multi-aspect bucketed dense evaluation helper (outside vision/host/)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import hashlib
import math
import operator
import os
from typing import Any

import numpy as np

from justdata.core.engine import IndexedRecordSource, preflight_worker_source
from justdata.core.executed_config import canonical_config_sha256
from justdata.core.protocols import RecordSource, release_source_handles
from justdata.core.specs import LoaderOptions, PipelineSpec, TopologySpec
from justdata.jax.loader import (
    PipelineBundle,
    _bundle_from_setup,
    _compile_full_plan,
    _merge_backend_versions,
    _prepare_source,
    _SourceSetup,
    _validate_load_args,
)
from justdata.jax.prng import make_run_key
from justdata.vision.host.geometry import eval_resized_size
from justdata.vision.specs import VisionPanopticSpec, VisionSegmentationSpec

MAX_EVAL_BUCKETS: int = 6


def _require_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer, got bool {value!r}.")
    try:
        ival = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.") from exc
    if ival <= 0:
        raise ValueError(f"{name} must be a positive integer, got {ival}.")
    return int(ival)


def _normalize_buckets(
    buckets: Sequence[tuple[int, int]],
    *,
    patch_size: int | None = None,
) -> tuple[tuple[int, int], ...]:
    if isinstance(buckets, (str, bytes)) or not isinstance(buckets, Sequence):
        raise TypeError("`buckets` must be a sequence of (height, width) pairs.")
    if not buckets or len(buckets) > MAX_EVAL_BUCKETS:
        raise ValueError(
            f"`buckets` must contain between 1 and {MAX_EVAL_BUCKETS} (height, width) "
            f"canvases; got {len(buckets)}."
        )

    parsed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for idx, entry in enumerate(buckets):
        if (
            isinstance(entry, (str, bytes))
            or not isinstance(entry, Sequence)
            or len(entry) != 2
        ):
            raise ValueError(
                f"`buckets[{idx}]` must be a (height, width) pair, got {entry!r}."
            )
        height = _require_positive_int(entry[0], name=f"buckets[{idx}][0]")
        width = _require_positive_int(entry[1], name=f"buckets[{idx}][1]")
        if patch_size is not None and (
            height % patch_size != 0 or width % patch_size != 0
        ):
            raise ValueError(
                f"`buckets[{idx}]` ({height}, {width}) must be divisible by "
                f"patch_size={patch_size}."
            )
        canvas = (height, width)
        if canvas in seen:
            raise ValueError(f"Duplicate bucket canvas {canvas} in `buckets`.")
        seen.add(canvas)
        parsed.append(canvas)
    return tuple(parsed)


def _extract_record_hw(meta: Mapping[str, Any], index: int) -> tuple[int, int]:
    if "height" in meta and "width" in meta:
        return (
            _require_positive_int(meta["height"], name=f"metadata[{index}].height"),
            _require_positive_int(meta["width"], name=f"metadata[{index}].width"),
        )
    if "image_height" in meta and "image_width" in meta:
        return (
            _require_positive_int(
                meta["image_height"], name=f"metadata[{index}].image_height"
            ),
            _require_positive_int(
                meta["image_width"], name=f"metadata[{index}].image_width"
            ),
        )
    for key in ("original_size", "image_shape", "image_size", "shape"):
        raw = meta.get(key)
        if (
            raw is not None
            and not isinstance(raw, (str, bytes))
            and isinstance(raw, Sequence)
            and len(raw) >= 2
        ):
            return (
                _require_positive_int(raw[0], name=f"metadata[{index}].{key}[0]"),
                _require_positive_int(raw[1], name=f"metadata[{index}].{key}[1]"),
            )
    raise ValueError(
        f"Record {index} metadata is missing manifest (H, W) dimensions required by "
        "`load_bucketed_eval` (expected 'height'/'width', 'image_height'/'image_width', "
        "or 'original_size')."
    )


def _assign_bucket(
    height: int,
    width: int,
    buckets: tuple[tuple[int, int], ...],
    *,
    eval_long_side: int,
    eval_upscale: bool,
) -> int:
    """Deterministically map a record ``(H, W)`` to its best-fitting canvas bucket index."""
    resized_h, resized_w = eval_resized_size(
        height,
        width,
        eval_long_side=eval_long_side,
        eval_upscale=eval_upscale,
    )
    src_ratio = float(height) / float(width)

    fitting: list[tuple[int, float, int]] = []
    fallback: list[tuple[float, float, int]] = []
    for idx, (bh, bw) in enumerate(buckets):
        aspect_dist = abs(math.log(src_ratio / (float(bh) / float(bw))))
        if resized_h <= bh and resized_w <= bw:
            waste = (bh * bw) - (resized_h * resized_w)
            fitting.append((waste, aspect_dist, idx))
        else:
            fit_scale = min(float(bh) / float(height), float(bw) / float(width))
            if not eval_upscale:
                fit_scale = min(fit_scale, 1.0)
            fallback.append((aspect_dist, -fit_scale, idx))

    if fitting:
        fitting.sort()
        return fitting[0][2]
    fallback.sort()
    return fallback[0][2]


def load_bucketed_eval(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
    loader_options: LoaderOptions,
    buckets: Sequence[tuple[int, int]],
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
) -> list[tuple[tuple[int, int], PipelineBundle]]:
    """Partition dense evaluation records into ``<= 6`` fixed-canvas ``PipelineBundle``s.

    Uses manifest ``(H, W)`` dimensions from ``source.get_record_metadata(idx)`` to assign
    every record deterministically across hosts without decoding pixels, omits empty buckets
    consistently across hosts, and preserves caller bucket order so all hosts iterate
    ``[(canvas, bundle), ...]`` in lockstep. The source is resolved, key-checked, and
    provenance-checked once; each bundle records it with its ``eval_bucket_digest``.
    """
    if not isinstance(spec, PipelineSpec):
        raise TypeError(f"`spec` must be a PipelineSpec, got {type(spec).__name__}.")
    if not isinstance(loader_options, LoaderOptions):
        raise TypeError(
            f"`loader_options` must be a LoaderOptions, got {type(loader_options).__name__}."
        )
    if loader_options.mode != "eval":
        raise ValueError(
            f"`load_bucketed_eval` requires loader_options.mode == 'eval', "
            f"got {loader_options.mode!r}."
        )

    if not isinstance(spec, (VisionSegmentationSpec, VisionPanopticSpec)):
        raise ValueError(
            "`load_bucketed_eval` requires a dense recorded-geometry spec "
            "(VisionSegmentationSpec(recorded_geometry=True) or VisionPanopticSpec)."
        )
    if isinstance(spec, VisionSegmentationSpec) and (
        not spec.recorded_geometry or spec.geometry is None
    ):
        raise ValueError(
            "`load_bucketed_eval` requires a dense recorded-geometry spec "
            "(VisionSegmentationSpec(recorded_geometry=True) or VisionPanopticSpec)."
        )
    geometry = spec.geometry
    assert geometry is not None

    patch_size = int(getattr(geometry, "patch_size", 1))
    eval_long_side = int(getattr(geometry, "eval_long_side", 1024))
    eval_upscale = bool(getattr(geometry, "eval_upscale", False))
    normalized_buckets = _normalize_buckets(buckets, patch_size=patch_size)

    # Canvases change geometry only, so any bucket's plan carries the spec's input keys.
    probe_spec = spec.replace(eval_canvas=normalized_buckets[0])
    probe_plan = _compile_full_plan(
        probe_spec,
        loader_options,
        _validate_load_args(
            probe_spec, loader_options=loader_options, topology=topology, sidecar=None
        ),
    )
    setup = _prepare_source(
        source,
        (probe_plan,),
        split=split,
        data_dir=data_dir,
        pre_filter=None,
        cache=None,
    )
    try:
        if loader_options.num_workers > 0:
            preflight_worker_source(setup.raw_source, loader_options.num_workers)
        return _load_buckets(
            setup,
            spec,
            normalized_buckets,
            loader_options=loader_options,
            topology=topology,
            eval_long_side=eval_long_side,
            eval_upscale=eval_upscale,
        )
    finally:
        release_source_handles(setup.raw_source)


def _load_buckets(
    setup: _SourceSetup,
    spec: VisionSegmentationSpec | VisionPanopticSpec,
    normalized_buckets: tuple[tuple[int, int], ...],
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec | None,
    eval_long_side: int,
    eval_upscale: bool,
) -> list[tuple[tuple[int, int], PipelineBundle]]:
    raw_source = setup.raw_source
    run_key = make_run_key(loader_options.seed, loader_options.view)
    bucket_indices: list[list[int]] = [[] for _ in normalized_buckets]
    for idx in range(len(raw_source)):
        meta = raw_source.get_record_metadata(idx)
        if not isinstance(meta, Mapping):
            raise ValueError(
                f"Record {idx} get_record_metadata() must return a mapping, "
                f"got {type(meta).__name__}."
            )
        height, width = _extract_record_hw(meta, idx)
        bucket_idx = _assign_bucket(
            height,
            width,
            normalized_buckets,
            eval_long_side=eval_long_side,
            eval_upscale=eval_upscale,
        )
        bucket_indices[bucket_idx].append(idx)

    result: list[tuple[tuple[int, int], PipelineBundle]] = []
    for canvas, indices in zip(normalized_buckets, bucket_indices, strict=True):
        if not indices:
            continue
        idx_arr = np.asarray(indices, dtype=np.int64)
        indices_sha = hashlib.sha256(idx_arr.tobytes()).hexdigest()
        bucket_digest = canonical_config_sha256(
            {
                "kind": "eval_bucket",
                "canvas": list(canvas),
                "buckets": [list(b) for b in normalized_buckets],
                "indices_sha256": indices_sha,
            }
        )
        bucket_source = IndexedRecordSource(
            raw_source,
            idx_arr,
            pre_filter_digest=bucket_digest,
        )
        bucket_spec = spec.replace(eval_canvas=canvas)
        resolved_topology = _validate_load_args(
            bucket_spec, loader_options=loader_options, topology=topology, sidecar=None
        )
        bundle = _bundle_from_setup(
            replace(setup, active_source=bucket_source),
            bucket_spec,
            _compile_full_plan(bucket_spec, loader_options, resolved_topology),
            active_source=bucket_source,
            resolution=None,
            cache=None,
            loader_options=loader_options,
            topology=resolved_topology,
            sidecar=None,
            run_key=run_key,
            backend_versions=_merge_backend_versions(
                bucket_spec, setup.source_backend_versions
            ),
            extra_source_fields={"eval_bucket_digest": bucket_digest},
        )
        result.append((canvas, bundle))
    return result


__all__ = [
    "MAX_EVAL_BUCKETS",
    "load_bucketed_eval",
]
