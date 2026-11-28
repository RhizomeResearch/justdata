"""Vision pipeline bundle helpers (lazy JAX imports preserve host isolation)."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    import os

    import numpy as np

    from justdata.core.cache import CachePolicy
    from justdata.core.metadata import MetadataSidecar
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.jax.loader import PipelineBundle
    from justdata.vision.host.geometry import DenseGeometryConfig
    from justdata.vision.specs import (
        ColorJitterConfig,
        PhotometricDistortionConfig,
        VisionSegmentationSpec,
    )


def load_dense_from_files(
    image_paths: Sequence[str | os.PathLike[str]],
    config: DenseGeometryConfig | VisionSegmentationSpec,
    *,
    mask_paths: Sequence[str | os.PathLike[str]] | None = None,
    mask_dtype: np.dtype[Any] | type[np.unsignedinteger[Any]] | str | None = None,
    seeds: Sequence[Any] | np.ndarray | None = None,
    loader_options: LoaderOptions | None = None,
    eval_canvas: tuple[int, int] | None = None,
    photometric: PhotometricDistortionConfig | None = None,
    color_jitter: ColorJitterConfig | None = None,
    emit_semantic_targets: bool = False,
    keep_original_mask: bool = False,
    normalize_image: bool = True,
    normalization_params: (
        tuple[tuple[float, float, float], tuple[float, float, float]] | None
    ) = None,
    permute_image: bool = True,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
) -> PipelineBundle:
    """Wrap ``justdata.vision.host.geometry.dense_views_from_files`` in a ``PipelineBundle``.

    Accepts either a ``DenseGeometryConfig`` or a ``VisionSegmentationSpec(recorded_geometry=True)``.
    All JAX / device imports stay strictly lazy inside this function so importing
    ``justdata.vision.pipelines`` preserves host firewall isolation.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from justdata.core.engine import compute_epoch_cardinality
    from justdata.core.executed_config import ExecutedConfig
    from justdata.core.metadata import validate_sidecar_usage
    from justdata.core.protocols import HostTransform
    from justdata.core.replay import collect_backend_versions
    from justdata.core.specs import HostStage, LoaderOptions, PipelinePlan, TopologySpec
    from justdata.jax.loader import PipelineBundle, _specialize_schema, load
    from justdata.jax.topology import topology_from_jax
    from justdata.vision.host.geometry import (
        DenseGeometryConfig,
        ValidateDenseSample,
        dense_views_from_files,
    )
    from justdata.vision.host.semantic_targets import SemanticTargetsTransform
    from justdata.vision.specs import IMAGENET_NORM, VisionSegmentationSpec

    resolved_mask_dtype = np.uint8 if mask_dtype is None else mask_dtype
    if isinstance(config, VisionSegmentationSpec):
        if not config.recorded_geometry or config.geometry is None:
            raise ValueError(
                "load_dense_from_files requires recorded_geometry=True with a DenseGeometryConfig."
            )
        spec = (
            config.replace(eval_canvas=eval_canvas)
            if eval_canvas is not None
            else config
        )
        geometry_config = spec.geometry
    elif isinstance(config, DenseGeometryConfig):
        geometry_config = config
        spec = VisionSegmentationSpec(
            recorded_geometry=True,
            geometry=config,
            eval_canvas=eval_canvas,
            photometric=photometric,
            color_jitter=color_jitter,
            emit_semantic_targets=emit_semantic_targets,
            keep_original_mask=keep_original_mask,
            normalize_image=normalize_image,
            normalization_params=(
                IMAGENET_NORM if normalization_params is None else normalization_params
            ),
            permute_image=permute_image,
        )
    else:
        raise TypeError(
            "config must be a DenseGeometryConfig or VisionSegmentationSpec; "
            f"got {type(config).__name__}."
        )

    assert geometry_config is not None
    if not geometry_config.class_values:
        raise ValueError(
            "load_dense_from_files requires non-empty geometry.class_values."
        )

    source, view_transform = dense_views_from_files(
        image_paths,
        geometry_config,
        mask_paths=mask_paths,
        mask_dtype=resolved_mask_dtype,
        seeds=seeds,
        eval_canvas=spec.eval_canvas,
        fixed_eval_canvas=True,
    )

    if seeds is None:
        resolved_options = (
            LoaderOptions(global_batch_size=1, mode="eval", num_workers=0)
            if loader_options is None
            else loader_options
        )
        return load(
            source,
            None,
            spec,
            loader_options=resolved_options,
            topology=topology,
            cache=cache,
            sidecar=sidecar,
        )

    # Explicit per-file seeds replay deterministic training geometry in input order
    # (or under caller-supplied LoaderOptions).
    resolved_options = (
        LoaderOptions(global_batch_size=1, mode="eval", num_workers=0)
        if loader_options is None
        else loader_options
    )
    if not isinstance(resolved_options, LoaderOptions):
        raise TypeError(
            f"loader_options must be LoaderOptions or None; got {type(resolved_options).__name__}."
        )
    if cache is not None:
        raise ValueError(
            "load_dense_from_files with explicit per-file `seeds` does not support `cache`; "
            "omit `seeds` and pass `loader_options=LoaderOptions(mode='train', seed=...)`."
        )

    resolved_topology = topology_from_jax() if topology is None else topology
    if not isinstance(resolved_topology, TopologySpec):
        raise TypeError(
            f"topology must be TopologySpec or None; got {type(resolved_topology).__name__}."
        )
    resolved_topology.validate_global_batch_size(resolved_options.global_batch_size)
    validate_sidecar_usage(
        sidecar,
        metadata_mode=resolved_options.metadata_mode,
        process_count=resolved_topology.process_count,
    )

    # Per-file seeded views produce training-crop spatial shapes on host.
    train_plan = spec.compile(
        "train",
        start_cutpoint=None,
        mixing_scope=resolved_options.mixing_scope,
        data_shards=resolved_topology.effective_data_shards,
    )
    device_stage = (
        train_plan.device
        if resolved_options.mode == "train"
        else spec.compile(
            "eval",
            start_cutpoint=None,
            mixing_scope=resolved_options.mixing_scope,
            data_shards=resolved_topology.effective_data_shards,
        ).device
    )

    preprocess_ops: list[HostTransform] = [
        ValidateDenseSample(
            class_values=geometry_config.class_values,
            ignore_value=geometry_config.ignore_value,
            keep_original_mask=spec.keep_original_mask,
        ),
        view_transform,
    ]
    if spec.emit_semantic_targets:
        preprocess_ops.append(
            SemanticTargetsTransform(
                class_values=geometry_config.class_values,
                ignore_value=geometry_config.ignore_value,
            )
        )

    seeded_plan = PipelinePlan(
        host=HostStage(preprocess=tuple(preprocess_ops), augment=()),
        device=device_stage,
        host_schema=train_plan.host_schema,
        device_schema=train_plan.device_schema,
        num_repeats=1,
        supported_cutpoints=train_plan.supported_cutpoints,
        view_descriptors=(),
        layout=train_plan.layout,
    )

    cardinality = compute_epoch_cardinality(
        len(source),
        global_batch_size=resolved_options.global_batch_size,
        drop_remainder=resolved_options.effective_drop_remainder,
        num_repeats=1,
    )
    host_batch_size = resolved_topology.host_batch_size(
        resolved_options.global_batch_size
    )
    host_schema = _specialize_schema(seeded_plan.host_schema, host_batch_size)
    device_schema = _specialize_schema(
        seeded_plan.device_schema, resolved_options.global_batch_size
    )
    backend_versions = collect_backend_versions(spec.backend_versions())
    run_key = jax.random.fold_in(
        jax.random.key(resolved_options.seed),
        jnp.uint32(resolved_options.view),
    )

    source_descriptor = {
        "sources": [type(source).__name__],
        "splits": [],
        "source_digest": source.source_digest(),
        "num_examples": len(source),
        "is_admitted_inventory": False,
        "record_seeds_sha256": hashlib.sha256(
            json.dumps(
                view_transform.record_seeds,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
    }
    sidecar_descriptor = (
        None
        if sidecar is None
        else {
            "immutable": sidecar.immutable,
            "path": None if sidecar.path is None else str(sidecar.path),
            "policy": sidecar.policy,
        }
    )
    executed_config = ExecutedConfig.from_v2(
        spec=spec,
        source=source_descriptor,
        loader_options=resolved_options,
        topology=resolved_topology,
        backend_versions=backend_versions,
        pre_filter=None,
        pre_filter_digest=None,
        mixing_scope=resolved_options.mixing_scope,
        cache=None,
        sidecar=sidecar_descriptor,
        host_schema=host_schema,
        device_schema=device_schema,
    )
    return PipelineBundle(
        mode=resolved_options.mode,
        spec=spec,
        topology=resolved_topology,
        config=executed_config,
        cardinality=cardinality,
        run_key=run_key,
        host_schema=host_schema,
        device_schema=device_schema,
        device_transform=seeded_plan.device,
        _source=source,
        _plan=seeded_plan,
        _loader_options=resolved_options,
        _sidecar=sidecar,
        _bound_epoch=None,
        _bound_epoch_is_replay=False,
        _start_batch=0,
        _source_name=type(source).__name__,
        _split_name="",
    )


__all__ = ["load_dense_from_files"]
