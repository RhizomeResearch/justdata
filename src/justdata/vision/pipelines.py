"""Vision pipeline bundle helpers (lazy JAX imports preserve host isolation)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    import os

    import numpy as np

    from justdata.core.cache import CachePolicy
    from justdata.core.metadata import MetadataSidecar
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.jax.loader import PipelineBundle
    from justdata.vision.host.decode import PngMaskDecodeMode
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
    mask_dtype: PngMaskDecodeMode
    | np.dtype[Any]
    | type[np.unsignedinteger[Any]]
    | None = "auto",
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
    allow_symlinks: bool = False,
) -> PipelineBundle:
    """Load local image (and mask) files into a dense ``PipelineBundle``.

    Accepts either a ``DenseGeometryConfig`` or a ``VisionSegmentationSpec(recorded_geometry=True)``.
    Files are decoded once, inside ``HostStage.preprocess``; ``mask_dtype`` (``"auto"``
    by default, ``None`` meaning ``"auto"``) selects the mask decoder and is hashed into
    cache fingerprints. Explicit per-file ``seeds`` replay deterministic training geometry
    in input order and do not support ``cache``. Symlinked files are rejected unless
    ``allow_symlinks=True``. All JAX / device imports stay strictly
    lazy inside this function so importing ``justdata.vision.pipelines`` preserves host
    firewall isolation.
    """
    from dataclasses import replace

    from justdata.core.executed_config import canonical_config_sha256
    from justdata.core.protocols import HostTransform
    from justdata.core.specs import (
        HostStage,
        LoaderOptions,
        PipelinePlan,
        SelectInputKeys,
        TopologySpec,
    )
    from justdata.jax.loader import _build_bundle
    from justdata.jax.topology import topology_from_jax
    from justdata.vision.host.decode import DecodeVisionImage, _normalize_mask_dtype
    from justdata.vision.host.geometry import (
        DenseGeometryConfig,
        ValidateDenseSample,
        dense_views_from_files,
    )
    from justdata.vision.host.semantic_targets import SemanticTargetsTransform
    from justdata.vision.specs import IMAGENET_NORM, VisionSegmentationSpec

    requested_mask_dtype = "auto" if mask_dtype is None else mask_dtype
    mask_mode = _normalize_mask_dtype(requested_mask_dtype, allow_panoptic=False)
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
        mask_dtype=requested_mask_dtype,
        seeds=seeds,
        eval_canvas=spec.eval_canvas,
        fixed_eval_canvas=True,
        allow_symlinks=allow_symlinks,
    )
    resolved_options = (
        LoaderOptions(global_batch_size=1, mode="eval", num_workers=0)
        if loader_options is None
        else loader_options
    )
    if not isinstance(resolved_options, LoaderOptions):
        raise TypeError(
            f"loader_options must be LoaderOptions or None; got {type(resolved_options).__name__}."
        )
    resolved_topology = topology_from_jax() if topology is None else topology
    if not isinstance(resolved_topology, TopologySpec):
        raise TypeError(
            f"topology must be TopologySpec or None; got {type(resolved_topology).__name__}."
        )

    if seeds is None:
        custom_plan: PipelinePlan | None = None
        if mask_mode != "auto":
            # The spec decodes masks with "auto"; swap in the requested decoder so the
            # plan (and any cache fingerprint) carries it.
            plan = spec.compile(
                resolved_options.mode,
                start_cutpoint=None,
                mixing_scope=resolved_options.mixing_scope,
                data_shards=resolved_topology.effective_data_shards,
            )
            preprocess = tuple(
                view_transform.decode_op if isinstance(op, DecodeVisionImage) else op
                for op in plan.host.preprocess
            )
            custom_plan = replace(plan, host=replace(plan.host, preprocess=preprocess))
        bundle, *_ = _build_bundle(
            source,
            spec,
            loader_options=resolved_options,
            topology=resolved_topology,
            cache=cache,
            sidecar=sidecar,
            _compiled_plan=custom_plan,
        )
        return bundle

    if cache is not None:
        raise ValueError(
            "load_dense_from_files with explicit per-file `seeds` does not support `cache`; "
            "omit `seeds` and pass `loader_options=LoaderOptions(mode='train', seed=...)`."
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
    select_op = train_plan.host.preprocess[0]
    assert isinstance(select_op, SelectInputKeys)
    preprocess_ops: list[HostTransform] = [
        select_op,
        view_transform.decode_op,
        ValidateDenseSample(
            class_values=geometry_config.class_values,
            ignore_value=geometry_config.ignore_value,
            keep_original_mask=spec.keep_original_mask,
        ),
        view_transform.geometry_op,
    ]
    if spec.emit_semantic_targets:
        preprocess_ops.append(
            SemanticTargetsTransform(
                class_values=geometry_config.class_values,
                ignore_value=geometry_config.ignore_value,
            )
        )

    seeded_plan = PipelinePlan(
        host=HostStage(
            preprocess=tuple(preprocess_ops),
            augment=(),
            required_input_keys=train_plan.host.required_input_keys,
        ),
        device=device_stage,
        host_schema=train_plan.host_schema,
        device_schema=train_plan.device_schema,
        num_repeats=1,
        supported_cutpoints=train_plan.supported_cutpoints,
        view_descriptors=(),
        layout=train_plan.layout,
    )
    bundle, *_ = _build_bundle(
        source,
        spec,
        loader_options=resolved_options,
        topology=resolved_topology,
        sidecar=sidecar,
        _compiled_plan=seeded_plan,
        _extra_source_fields={
            "record_seeds_sha256": canonical_config_sha256(view_transform.record_seeds)
        },
    )
    return bundle


__all__ = ["load_dense_from_files"]
