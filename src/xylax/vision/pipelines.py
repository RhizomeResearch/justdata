"""Vision pipeline bundle helpers (lazy JAX imports preserve host isolation)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    import os

    import numpy as np

    from xylax.core.cache import CachePolicy
    from xylax.core.metadata import MetadataSidecar
    from xylax.core.specs import LoaderOptions, TopologySpec
    from xylax.jax.loader import PipelineBundle
    from xylax.vision.host.geometry import DenseGeometryConfig
    from xylax.vision.host.semantic_targets import SemanticTargetConfig
    from xylax.vision.specs import (
        ColorJitterConfig,
        PhotometricDistortionConfig,
        VisionDenseSpec,
    )


def load_dense_from_files(
    image_paths: Sequence[str | os.PathLike[str]],
    config: DenseGeometryConfig | VisionDenseSpec,
    *,
    mask_paths: Sequence[str | os.PathLike[str]] | None = None,
    semantic: SemanticTargetConfig | None = None,
    seeds: Sequence[Any] | np.ndarray | None = None,
    loader_options: LoaderOptions | None = None,
    eval_canvas: tuple[int, int] | None = None,
    photometric: PhotometricDistortionConfig | None = None,
    color_jitter: ColorJitterConfig | None = None,
    keep_original_annotations: bool = False,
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
    """Load local image (and semantic mask) files into a dense ``PipelineBundle``.

    Accepts either a ``DenseGeometryConfig``, combined with ``semantic`` and the other
    keyword spec fields into a ``VisionDenseSpec``, or a ``VisionDenseSpec`` (whose
    ``eval_canvas`` an explicit ``eval_canvas`` overrides; the other keyword spec
    fields then do not apply, and ``semantic`` raises: set it on the spec instead).
    ``mask_paths`` requires a semantic family, whose
    ``mask_dtype`` selects the mask decoder and is hashed into cache fingerprints.
    Files are decoded once, inside ``HostStage.preprocess``. Explicit per-file
    ``seeds`` replay deterministic training geometry in input order and do not
    support ``cache``. Symlinked files are rejected unless ``allow_symlinks=True``.
    All JAX / device imports stay strictly lazy inside this function so importing
    ``xylax.vision.pipelines`` preserves host firewall isolation.
    """
    from dataclasses import replace

    from xylax.core.executed_config import canonical_config_sha256
    from xylax.core.specs import (
        LoaderOptions,
        SelectInputKeys,
        TopologySpec,
    )
    from xylax.jax.loader import _build_bundle
    from xylax.jax.topology import topology_from_jax
    from xylax.vision.host.decode import DecodeVisionImage
    from xylax.vision.host.geometry import (
        DenseGeometryConfig,
        DenseGeometryTransform,
        ValidateDenseSample,
        dense_views_from_files,
    )
    from xylax.vision.specs import IMAGENET_NORM, VisionDenseSpec

    if isinstance(config, VisionDenseSpec):
        if semantic is not None:
            raise ValueError(
                "semantic= applies only with a DenseGeometryConfig; pass "
                "config.replace(semantic=...) for a VisionDenseSpec."
            )
        spec = (
            config.replace(eval_canvas=eval_canvas)
            if eval_canvas is not None
            else config
        )
    elif isinstance(config, DenseGeometryConfig):
        spec = VisionDenseSpec(
            geometry=config,
            semantic=semantic,
            eval_canvas=eval_canvas,
            photometric=photometric,
            color_jitter=color_jitter,
            keep_original_annotations=keep_original_annotations,
            normalize_image=normalize_image,
            normalization_params=(
                IMAGENET_NORM if normalization_params is None else normalization_params
            ),
            permute_image=permute_image,
        )
    else:
        raise TypeError(
            "config must be a DenseGeometryConfig or VisionDenseSpec; "
            f"got {type(config).__name__}."
        )

    source, view_transform = dense_views_from_files(
        image_paths,
        spec.geometry,
        mask_paths=mask_paths,
        targets=spec.target_families,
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
        return _build_bundle(
            source,
            spec,
            loader_options=resolved_options,
            topology=resolved_topology,
            cache=cache,
            sidecar=sidecar,
        )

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
    # Seeded replay runs the training geometry deterministically from per-file
    # seeds, so the train plan's geometry op moves into preprocess, replaced by the
    # seeded one.
    select_op, decode_op, validate_op = train_plan.host.preprocess
    (geometry_op,) = train_plan.host.augment
    # Positional unpacking alone would accept a same-length reorder of the train plan.
    assert isinstance(select_op, SelectInputKeys)
    assert isinstance(decode_op, DecodeVisionImage)
    assert isinstance(validate_op, ValidateDenseSample)
    assert isinstance(geometry_op, DenseGeometryTransform)
    seeded_plan = replace(
        train_plan,
        host=replace(
            train_plan.host,
            preprocess=(
                select_op,
                decode_op,
                validate_op,
                view_transform.geometry_op,
            ),
            augment=(),
            op_index_offset=0,
        ),
        device=device_stage,
        num_repeats=1,
        view_descriptors=(),
    )
    return _build_bundle(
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


__all__ = ["load_dense_from_files"]
