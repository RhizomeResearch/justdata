"""Dense vision segmentation & panoptic specs, device ops, bucketed eval, and file bundles."""

from __future__ import annotations

import numpy as np
import pytest


def _v2_semantic_records(
    shapes=((24, 32), (24, 32), (24, 32)),
    *,
    mask_dtype=np.uint8,
):
    records = []
    for idx, (h, w) in enumerate(shapes):
        rng = np.random.default_rng(idx + 500)
        image = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=mask_dtype)
        mask[:, w // 3 : (2 * w) // 3] = 1
        mask[:, (2 * w) // 3 :] = 2
        mask[0, 0] = 255
        records.append(
            {
                "image": image,
                "mask": mask,
                "metadata": {
                    "example_id": f"dense-{idx}",
                    "height": np.int32(h),
                    "width": np.int32(w),
                },
            }
        )
    return tuple(records)


def _v2_panoptic_records(shapes=((24, 32), (24, 32), (24, 32))):
    records = []
    for idx, (h, w) in enumerate(shapes):
        rng = np.random.default_rng(idx + 600)
        image = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        pmask = np.ones((h, w), dtype=np.int64)
        pmask[:, w // 3 : (2 * w) // 3] = 3
        pmask[:, (2 * w) // 3 : -2] = 65547
        pmask[:, -2:] = 0
        segments = {
            "segment_ids": np.asarray([1, 3, 65547], dtype=np.int64),
            "category_ids": np.asarray([1, 3, 11], dtype=np.int32),
            "is_crowd": np.asarray([False, False, False], dtype=np.bool_),
            "valid_mask": np.asarray([True, True, True], dtype=np.bool_),
        }
        records.append(
            {
                "image": image,
                "panoptic_mask": pmask,
                "segments": segments,
                "metadata": {
                    "example_id": f"pan-{idx}",
                    "height": np.int32(h),
                    "width": np.int32(w),
                },
            }
        )
    return tuple(records)


def test_v2_segmentation_and_panoptic_spec_validation_invariants():
    from justdata.vision.host.geometry import (
        DenseGeometryConfig,
        PanopticGeometryConfig,
    )
    from justdata.vision.specs import (
        ColorJitterConfig,
        PhotometricDistortionConfig,
        RandAugmentConfig,
        TrivialAugmentConfig,
        VisionPanopticSpec,
        VisionSegmentationSpec,
    )

    geom = DenseGeometryConfig(
        class_values=(0, 1, 2), train_crop_size=32, patch_size=16
    )

    # Simultaneous photometric and color_jitter forbidden on both specs.
    with pytest.raises(ValueError, match="mutually exclusive"):
        VisionSegmentationSpec(
            recorded_geometry=True,
            geometry=geom,
            photometric=PhotometricDistortionConfig(),
            color_jitter=ColorJitterConfig(brightness=0.2),
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        VisionPanopticSpec(
            geometry=PanopticGeometryConfig(train_crop_size=32, patch_size=16),
            class_values=(1, 2),
            thing_class_values=(2,),
            photometric=PhotometricDistortionConfig(),
            color_jitter=ColorJitterConfig(brightness=0.2),
        )

    # recorded_geometry=True invariants.
    with pytest.raises(ValueError, match="requires geometry"):
        VisionSegmentationSpec(recorded_geometry=True, geometry=None)
    with pytest.raises(ValueError, match="forbids augment_type"):
        VisionSegmentationSpec(
            recorded_geometry=True, geometry=geom, augment_type="rand_augment"
        )
    with pytest.raises(ValueError, match="forbids ra_config"):
        VisionSegmentationSpec(
            recorded_geometry=True, geometry=geom, ra_config=RandAugmentConfig()
        )
    with pytest.raises(ValueError, match="forbids ta_config"):
        VisionSegmentationSpec(
            recorded_geometry=True, geometry=geom, ta_config=TrivialAugmentConfig()
        )
    with pytest.raises(ValueError, match="divisible by patch_size"):
        VisionSegmentationSpec(
            recorded_geometry=True, geometry=geom, eval_canvas=(30, 32)
        )

    # recorded_geometry=False invariants.
    with pytest.raises(ValueError, match="forbids geometry"):
        VisionSegmentationSpec(
            recorded_geometry=False,
            geometry=geom,
            emit_semantic_targets=False,
        )
    with pytest.raises(ValueError, match="forbids photometric"):
        VisionSegmentationSpec(
            recorded_geometry=False,
            photometric=PhotometricDistortionConfig(),
            emit_semantic_targets=False,
        )
    with pytest.raises(ValueError, match="forbids color_jitter"):
        VisionSegmentationSpec(
            recorded_geometry=False,
            color_jitter=ColorJitterConfig(brightness=0.2),
            emit_semantic_targets=False,
        )
    with pytest.raises(ValueError, match="forbids augment_type='color_jitter'"):
        VisionSegmentationSpec(
            recorded_geometry=False,
            augment_type="color_jitter",
            emit_semantic_targets=False,
        )
    with pytest.raises(ValueError, match="conflicts with ta_config.wide=True"):
        VisionSegmentationSpec(
            recorded_geometry=False,
            augment_type="trivial_augment",
            ta_config=TrivialAugmentConfig(),
            emit_semantic_targets=False,
        )
    with pytest.raises(ValueError, match="conflicts with ta_config.wide=False"):
        VisionSegmentationSpec(
            recorded_geometry=False,
            augment_type="trivial_augment_wide",
            ta_config=TrivialAugmentConfig(wide=False),
            emit_semantic_targets=False,
        )
    with pytest.raises(ValueError, match="forbids emit_semantic_targets"):
        VisionSegmentationSpec(recorded_geometry=False, emit_semantic_targets=True)
    with pytest.raises(ValueError, match="forbids keep_original_mask"):
        VisionSegmentationSpec(
            recorded_geometry=False,
            emit_semantic_targets=False,
            keep_original_mask=True,
        )

    # Panoptic invariants.
    with pytest.raises(ValueError, match="subset"):
        VisionPanopticSpec(
            geometry=PanopticGeometryConfig(train_crop_size=32, patch_size=16),
            class_values=(1, 2),
            thing_class_values=(3,),
        )
    with pytest.raises(ValueError, match="overflow_policy"):
        VisionPanopticSpec(
            geometry=PanopticGeometryConfig(train_crop_size=32, patch_size=16),
            class_values=(1, 2),
            thing_class_values=(2,),
            overflow_policy="drop_all",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("option", ["photometric", "color_jitter"])
def test_v2_non_recorded_segmentation_device_builder_rejects_device_color_ops(option):
    from justdata.vision.device import build_segmentation_device_stage
    from justdata.vision.specs import ColorJitterConfig, PhotometricDistortionConfig

    configs = {
        "photometric": PhotometricDistortionConfig(),
        "color_jitter": ColorJitterConfig(brightness=0.4),
    }
    with pytest.raises(ValueError, match=rf"recorded_geometry=False.*{option}"):
        build_segmentation_device_stage(
            None, recorded_geometry=False, **{option: configs[option]}
        )


@pytest.mark.parametrize(
    "augment_type", ["rand_augment", "trivial_augment", "trivial_augment_wide"]
)
def test_v2_non_recorded_segmentation_mask_synced_cpu_ra_ta_end_to_end(augment_type):
    import justdata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.host.auto_augment import RAND_AUGMENT_OPS
    from justdata.vision.specs import (
        RandAugmentConfig,
        TrivialAugmentConfig,
        VisionSegmentationSpec,
    )
    from loader_harness import InMemoryRecordSource

    exclude = tuple(op for op in RAND_AUGMENT_OPS if op != "TranslateX")
    source = InMemoryRecordSource(
        records=_v2_semantic_records(((32, 32), (32, 32), (32, 32))),
        name=f"v2-nonrec-{augment_type}",
    )
    spec = VisionSegmentationSpec(
        recorded_geometry=False,
        emit_semantic_targets=False,
        image_size=32,
        crop_type="none",
        augment_type=augment_type,
        ra_config=(
            RandAugmentConfig(
                num_layers=1, magnitude=20.0, translate_const=6.0, exclude_ops=exclude
            )
            if augment_type == "rand_augment"
            else None
        ),
        ta_config=(
            TrivialAugmentConfig(
                wide=(augment_type == "trivial_augment_wide"),
                translate_const=6.0,
                exclude_ops=exclude,
            )
            if augment_type != "rand_augment"
            else None
        ),
        mask_fill_value=99,
    )
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2, mode="train", seed=13, num_workers=0
        ),
        topology=TopologySpec(),
    )
    assert VisionSegmentationSpec.from_json(spec.to_json()) == spec
    with bundle.iter_ready() as it:
        batch = next(iter(it))
    assert batch["image"].shape == (2, 3, 32, 32)
    masks = np.asarray(batch["mask"])
    assert masks.shape == (2, 32, 32)
    assert set(np.unique(masks)) <= {0, 1, 2, 99, 255}


@pytest.mark.parametrize(
    ("eval_canvas", "expected_canvas", "valid_extents"),
    [
        # Default: the 42x42 square (32 rounded up to a multiple of 14). Short-side
        # resizes to 32x47 and 47x32 overflow it and shrink to 29x42 and 42x29.
        (None, (42, 42), ((29, 42), (42, 29))),
        # Explicit canvas: 32x47 and 47x32 shrink to 28x41 and 28x19.
        ((28, 56), (28, 56), ((28, 41), (28, 19))),
    ],
)
def test_v2_non_recorded_segmentation_patch_align_eval_uses_one_static_canvas(
    eval_canvas, expected_canvas, valid_extents
):
    import justdata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionSegmentationSpec
    from loader_harness import InMemoryRecordSource

    source = InMemoryRecordSource(
        records=_v2_semantic_records(((30, 44), (44, 30), (30, 44), (44, 30))),
        name=f"v2-patch-align-{eval_canvas}",
    )
    spec = VisionSegmentationSpec(
        recorded_geometry=False,
        emit_semantic_targets=False,
        image_size=32,
        patch_align=True,
        patch_size=14,
        eval_canvas=eval_canvas,
        mask_fill_value=77,
    )
    canvas_h, canvas_w = expected_canvas
    plan = spec.compile("eval")
    assert plan.host_schema["image"].shape == (None, canvas_h, canvas_w, 3)
    assert plan.device_schema["image"].shape == (None, 3, canvas_h, canvas_w)

    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=1),
        topology=TopologySpec(),
    )
    with bundle.iter_ready(prefetch=1, epoch=0) as ready_it:
        assert ready_it.is_jitted is True
        batches = list(ready_it)
        compiled_fn = (
            ready_it._compiled_with_key
            if ready_it._key is not None
            else ready_it._compiled
        )
        assert compiled_fn._cache_size() == 1
    assert len(batches) == 2
    for batch in batches:
        assert batch["image"].shape == (2, 3, canvas_h, canvas_w)
        masks = np.asarray(batch["mask"])
        assert masks.shape == (2, canvas_h, canvas_w)
        for mask, (valid_h, valid_w) in zip(masks, valid_extents, strict=True):
            assert not np.any(mask[:valid_h, :valid_w] == 77)
            assert np.all(mask[valid_h:] == 77)
            assert np.all(mask[:, valid_w:] == 77)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_v2_recorded_segmentation_and_panoptic_device_stage_and_workers(num_workers):
    import justdata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.device.targets import ExpandTargetIndexMapOp
    from justdata.vision.host.geometry import (
        DenseGeometryConfig,
        PanopticGeometryConfig,
        read_original_mask,
        restore_dense_scores,
    )
    from justdata.vision.specs import (
        PhotometricDistortionConfig,
        VisionPanopticSpec,
        VisionSegmentationSpec,
    )
    from loader_harness import InMemoryRecordSource

    sem_source = InMemoryRecordSource(
        records=_v2_semantic_records(
            ((24, 36), (24, 36), (24, 36)), mask_dtype=np.int32
        ),
        name=f"v2-rec-sem-w{num_workers}",
    )
    sem_spec = VisionSegmentationSpec(
        recorded_geometry=True,
        geometry=DenseGeometryConfig(
            class_values=(0, 1, 2),
            ignore_value=255,
            train_crop_size=32,
            train_resize_range=(24, 36),
            eval_long_side=36,
            patch_size=16,
            image_pad_mode="CONSTANT",
            image_pad_value=(123.675, 116.28, 103.53),
        ),
        eval_canvas=(32, 48),
        photometric=PhotometricDistortionConfig(),
        emit_semantic_targets=True,
    )
    assert VisionSegmentationSpec.from_json(sem_spec.to_json()) == sem_spec

    train_plan = sem_spec.compile("train")
    assert isinstance(train_plan.device.ops[-1], ExpandTargetIndexMapOp)

    eval_bundle = justdata.load(
        sem_source,
        sem_spec,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=7,
            num_workers=num_workers,
            per_worker_buffer_size=1,
        ),
        topology=TopologySpec(),
    )
    with eval_bundle.iter_ready() as it:
        batches = list(it)
    assert len(batches) == 2
    assert batches[0]["image"].shape == (2, 3, 32, 48)
    assert batches[0]["targets"]["target_index_map"].shape == (2, 32, 48)
    assert batches[0]["targets"]["masks"].shape == (2, 3, 32, 48)
    # Restore logits on host and verify original mask lookup via read_original_mask.
    rec_geom = {k: np.asarray(v[0]) for k, v in batches[0]["geometry"].items()}
    logits_grid = np.ones((2, 3, 3), dtype=np.float32)
    restored = restore_dense_scores(logits_grid, rec_geom)
    orig_mask = read_original_mask(
        sem_source, int(batches[0]["global_record_index"][0])
    )
    assert restored.shape[:2] == orig_mask.shape == (24, 36)

    # Partial eval batch sentinel row must not fabricate slot-0 masks.
    np.testing.assert_array_equal(np.asarray(batches[1]["padding_mask"]), [True, False])
    assert np.all(np.asarray(batches[1]["targets"]["target_index_map"][1]) == -1)
    assert not np.any(np.asarray(batches[1]["targets"]["masks"][1]))

    # Panoptic end-to-end with ExpandTargetIndexMapOp as final DeviceOp.
    pan_source = InMemoryRecordSource(
        records=_v2_panoptic_records(((24, 36), (24, 36), (24, 36))),
        name=f"v2-rec-pan-w{num_workers}",
    )
    pan_spec = VisionPanopticSpec(
        geometry=PanopticGeometryConfig(
            train_crop_size=32,
            train_resize_range=(24, 36),
            eval_long_side=36,
            patch_size=16,
        ),
        class_values=(1, 3, 11),
        thing_class_values=(11,),
        void_value=0,
        max_segments=6,
        max_targets=5,
        eval_canvas=(32, 48),
        photometric=PhotometricDistortionConfig(),
    )
    assert VisionPanopticSpec.from_json(pan_spec.to_json()) == pan_spec
    pan_plan = pan_spec.compile("train")
    assert isinstance(pan_plan.device.ops[-1], ExpandTargetIndexMapOp)
    assert pan_plan.device.ops[-1].max_targets == 5

    pan_bundle = justdata.load(
        pan_source,
        pan_spec,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=9,
            num_workers=num_workers,
            per_worker_buffer_size=1,
        ),
        topology=TopologySpec(),
    )
    with pan_bundle.iter_ready() as it:
        pan_batches = list(it)
    assert pan_batches[0]["targets"]["masks"].shape == (2, 5, 32, 48)
    assert np.all(np.asarray(pan_batches[1]["targets"]["target_index_map"][1]) == -1)
    assert not np.any(np.asarray(pan_batches[1]["targets"]["masks"][1]))


def test_v2_device_pad_restoration_masked_contrast_and_upsample_logits():
    import cv2
    import jax
    import jax.numpy as jnp

    from justdata.vision.device import (
        ColorJitterOp,
        PhotometricDistortionOp,
        ScaleUint8ToFloat32,
        adjust_contrast,
        upsample_logits_to_canvas,
    )

    # 1. Fractional pad value restored by ScaleUint8ToFloat32 even when photometric is off.
    pad_val = (123.675, 116.28, 103.53)
    img_u8 = np.full((2, 6, 8, 3), 124, dtype=np.uint8)
    svm = np.zeros((2, 6, 8), dtype=np.bool_)
    svm[:, :4, :5] = True
    scaled = ScaleUint8ToFloat32(image_pad_mode="CONSTANT", image_pad_value=pad_val)(
        {"image": jnp.asarray(img_u8), "source_valid_mask": jnp.asarray(svm)}
    )["image"]
    expected_pad = np.asarray(pad_val, dtype=np.float32) / 255.0
    np.testing.assert_allclose(np.asarray(scaled[0, 5, 7]), expected_pad, atol=1e-7)
    np.testing.assert_allclose(np.asarray(scaled[0, 0, 0]), 124.0 / 255.0, atol=1e-7)

    # 2. PhotometricDistortionOp masked contrast commutes with REFLECT/SYMMETRIC borders.
    valid_patch = np.linspace(0.05, 0.95, 4 * 5 * 3, dtype=np.float32).reshape(4, 5, 3)
    for mode in ("reflect", "symmetric"):
        padded = np.pad(valid_patch, ((0, 3), (0, 3), (0, 0)), mode=mode)
        valid_mask = np.zeros((7, 8), dtype=np.bool_)
        valid_mask[:4, :5] = True
        c_valid = np.asarray(adjust_contrast(jnp.asarray(valid_patch), 1.35))
        c_padded = np.asarray(
            adjust_contrast(
                jnp.asarray(padded), 1.35, source_valid_mask=jnp.asarray(valid_mask)
            )
        )
        np.testing.assert_allclose(
            c_padded,
            np.pad(c_valid, ((0, 3), (0, 3), (0, 0)), mode=mode),
            atol=1e-6,
        )

    # Empty-mask guard leaves image unchanged.
    c_empty = adjust_contrast(
        jnp.asarray(valid_patch),
        1.5,
        source_valid_mask=jnp.zeros((4, 5), dtype=jnp.bool_),
    )
    np.testing.assert_array_equal(np.asarray(c_empty), valid_patch)

    # CONSTANT border restoration at end of PhotometricDistortionOp vs unmasked ColorJitterOp.
    photo_op = PhotometricDistortionOp(
        brightness=0.3,
        contrast=0.5,
        saturation=0.5,
        hue=0.1,
        probability=1.0,
        image_pad_mode="CONSTANT",
        image_pad_value=pad_val,
    )
    photo_out = photo_op(
        {"image": scaled, "source_valid_mask": jnp.asarray(svm)}, jax.random.key(42)
    )["image"]
    np.testing.assert_allclose(np.asarray(photo_out[0, 5, 7]), expected_pad, atol=1e-7)

    cj_op = ColorJitterOp(
        brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, probability=1.0
    )
    cj_out = cj_op(
        {"image": scaled, "source_valid_mask": jnp.asarray(svm)}, jax.random.key(42)
    )["image"]
    assert not np.allclose(np.asarray(cj_out[0, 5, 7]), expected_pad, atol=1e-4)

    # 3. upsample_logits_to_canvas parity with cv2.INTER_LINEAR and static JIT.
    logits = np.arange(4 * 6 * 3, dtype=np.float32).reshape(4, 6, 3) / 17.0
    cv2_ref = cv2.resize(logits, (24, 16), interpolation=cv2.INTER_LINEAR)
    jitted = jax.jit(lambda x: upsample_logits_to_canvas(x, (16, 24)))
    np.testing.assert_allclose(
        np.asarray(jitted(jnp.asarray(logits))), cv2_ref, atol=1e-5
    )

    logits_nchw = np.moveaxis(logits, -1, 0)[None]
    up_nchw = np.asarray(
        upsample_logits_to_canvas(
            jnp.asarray(logits_nchw), (16, 24), channels_first=True
        )
    )
    np.testing.assert_allclose(np.moveaxis(up_nchw[0], 0, -1), cv2_ref, atol=1e-5)

    with pytest.raises(TypeError, match="floating-point"):
        upsample_logits_to_canvas(jnp.zeros((4, 4, 3), dtype=jnp.int32), (8, 8))


def test_v2_load_bucketed_eval_partitions_and_omits_empty_buckets():
    from justdata.core.specs import LoaderOptions, TopologySpec
    import justdata.vision as jv
    from justdata.vision.host.geometry import DenseGeometryConfig
    from justdata.vision.specs import VisionSegmentationSpec
    from loader_harness import InMemoryRecordSource

    # 2 landscape (16x48), 1 portrait (48x16), 0 square records.
    source = InMemoryRecordSource(
        records=_v2_semantic_records(((16, 48), (48, 16), (16, 48))),
        name="v2-bucketed-eval",
    )
    spec = VisionSegmentationSpec(
        recorded_geometry=True,
        geometry=DenseGeometryConfig(
            class_values=(0, 1, 2),
            ignore_value=255,
            train_crop_size=32,
            train_resize_range=(32, 32),
            eval_long_side=48,
            patch_size=16,
        ),
        emit_semantic_targets=True,
    )
    opts = LoaderOptions(global_batch_size=1, mode="eval", num_workers=0)
    bundles = jv.load_bucketed_eval(
        source,
        spec,
        loader_options=opts,
        buckets=[(16, 48), (32, 32), (48, 16)],
        topology=TopologySpec(),
    )
    # Empty (32, 32) bucket omitted; order of non-empty buckets preserved.
    assert [canvas for canvas, _ in bundles] == [(16, 48), (48, 16)]
    seen_ids: list[str] = []
    for canvas, bundle in bundles:
        assert bundle.host_schema["image"].shape == (1, canvas[0], canvas[1], 3)
        assert bundle.device_schema["image"].shape == (1, 3, canvas[0], canvas[1])
        with bundle.iter_host(metadata_mode="full") as it:
            for batch in it:
                seen_ids.extend(batch["metadata"]["example_id"])
    assert seen_ids == ["dense-0", "dense-2", "dense-1"]
    # Every bundle records the caller's source plus its own bucket identity.
    configs = [bundle.config.to_dict()["source"] for _, bundle in bundles]
    assert [c["sources"] for c in configs] == [["InMemoryRecordSource"]] * 2
    assert configs[0]["source_digest"] == source.source_digest()
    assert configs[0]["eval_bucket_digest"] != configs[1]["eval_bucket_digest"]

    # Missing required inputs fail before any record metadata is scanned.
    class _NoImage(InMemoryRecordSource):
        def record_keys(self) -> frozenset[str]:
            return frozenset({"mask", "metadata"})

        def get_record_metadata(self, index: int) -> dict[str, object]:
            raise AssertionError("metadata scanned before input-key preflight")

    with pytest.raises(ValueError, match=r"requires one of \['image', 'path'\]"):
        jv.load_bucketed_eval(
            _NoImage(records=source.records, name="no-image"),
            spec,
            loader_options=opts,
            buckets=[(16, 48)],
            topology=TopologySpec(),
        )

    # Reject > 6 buckets, non-eval mode, and non-recorded spec.
    with pytest.raises(ValueError, match="between 1 and 6"):
        jv.load_bucketed_eval(
            source,
            spec,
            loader_options=opts,
            buckets=[(16 * i, 16 * i) for i in range(1, 8)],
            topology=TopologySpec(),
        )
    with pytest.raises(ValueError, match="mode == 'eval'"):
        jv.load_bucketed_eval(
            source,
            spec,
            loader_options=LoaderOptions(
                global_batch_size=1, mode="train", num_workers=0
            ),
            buckets=[(16, 48)],
            topology=TopologySpec(),
        )
    with pytest.raises(ValueError, match="recorded-geometry"):
        jv.load_bucketed_eval(
            source,
            VisionSegmentationSpec.from_preset("kitti_road"),
            loader_options=opts,
            buckets=[(16, 48)],
            topology=TopologySpec(),
        )


def test_v2_load_dense_from_files_and_cutpoint_cache(tmp_path):
    from PIL import Image

    import justdata
    from justdata.core.cache import CachePolicy
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.host.geometry import DenseGeometryConfig
    from justdata.vision.pipelines import load_dense_from_files
    from justdata.vision.specs import VisionSegmentationSpec

    img_paths = []
    mask_paths = []
    for idx in range(3):
        img = np.full((24, 32, 3), idx * 40 + 10, dtype=np.uint8)
        mask = np.zeros((24, 32), dtype=np.uint8)
        mask[:, 16:] = 1
        img_p = tmp_path / f"img_{idx}.png"
        mask_p = tmp_path / f"mask_{idx}.png"
        Image.fromarray(img, mode="RGB").save(img_p)
        Image.fromarray(mask, mode="L").save(mask_p)
        img_paths.append(img_p)
        mask_paths.append(mask_p)

    cfg = DenseGeometryConfig(
        class_values=(0, 1),
        ignore_value=255,
        train_crop_size=32,
        train_resize_range=(24, 32),
        eval_long_side=32,
        patch_size=16,
    )

    # Eval bundle with masks and targets.
    eval_bundle = load_dense_from_files(
        img_paths,
        cfg,
        mask_paths=mask_paths,
        eval_canvas=(32, 32),
        emit_semantic_targets=True,
        topology=TopologySpec(),
    )
    with eval_bundle.iter_ready() as it:
        eval_batches = list(it)
    assert len(eval_batches) == 3
    assert eval_batches[0]["image"].shape == (1, 3, 32, 32)
    assert eval_batches[0]["targets"]["masks"].shape == (1, 2, 32, 32)

    # Mask-free inference bundle works cleanly without host_schema errors.
    infer_bundle = load_dense_from_files(
        img_paths,
        cfg,
        eval_canvas=(32, 32),
        emit_semantic_targets=False,
        topology=TopologySpec(),
    )
    with infer_bundle.iter_ready() as it:
        infer_batches = list(it)
    assert len(infer_batches) == 3
    assert "mask" not in infer_batches[0]

    # Explicit per-file seeds replay deterministic training crops in input order.
    seeds = np.asarray([[1, 2], [3, 4], [5, 6]], dtype=np.int32)
    other_seeds = np.asarray([[7, 8], [9, 10], [11, 12]], dtype=np.int32)
    seeded_a = load_dense_from_files(
        img_paths, cfg, mask_paths=mask_paths, seeds=seeds, topology=TopologySpec()
    )
    seeded_b = load_dense_from_files(
        img_paths, cfg, mask_paths=mask_paths, seeds=seeds, topology=TopologySpec()
    )
    seeded_c = load_dense_from_files(
        img_paths,
        cfg,
        mask_paths=mask_paths,
        seeds=other_seeds,
        topology=TopologySpec(),
    )
    # SHA-256 of the compact sorted-key JSON '[[1,2],[3,4],[5,6]]'.
    assert seeded_a.config.to_dict()["source"]["record_seeds_sha256"] == (
        "2bce069c4c2636c49eb4fe3c7b4a61c7ba7ced1b0930668505f4df68de55e208"
    )
    assert seeded_a.config.sha256() == seeded_b.config.sha256()
    assert seeded_c.config.sha256() != seeded_a.config.sha256()
    with seeded_a.iter_ready() as ita, seeded_b.iter_ready() as itb:
        batches_a = list(ita)
        batches_b = list(itb)
    for ba, bb in zip(batches_a, batches_b, strict=True):
        np.testing.assert_array_equal(np.asarray(ba["image"]), np.asarray(bb["image"]))
        np.testing.assert_array_equal(np.asarray(ba["mask"]), np.asarray(bb["mask"]))

    # Cutpoint cache round-trip on VisionSegmentationSpec.
    from justdata.sources import from_columns

    file_src = from_columns(
        {"path": [str(p) for p in img_paths], "mask": [str(p) for p in mask_paths]},
        path_columns=("path", "mask"),
    )
    spec = VisionSegmentationSpec(
        recorded_geometry=True,
        geometry=cfg,
        eval_canvas=(32, 32),
        emit_semantic_targets=True,
    )
    cache_policy = CachePolicy(
        path=tmp_path / "seg-cache",
        cutpoint="host_preprocessed",
        max_bytes=64 * 1024 * 1024,
        max_examples=100,
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=5, num_workers=0)
    cached_1 = justdata.load(
        file_src,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        cache=cache_policy,
    )
    cached_2 = justdata.load(
        file_src,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        cache=cache_policy,
    )
    with cached_1.iter_ready() as it1, cached_2.iter_ready() as it2:
        for b1, b2 in zip(it1, it2, strict=True):
            np.testing.assert_array_equal(
                np.asarray(b1["image"]), np.asarray(b2["image"])
            )
            np.testing.assert_array_equal(
                np.asarray(b1["targets"]["masks"]), np.asarray(b2["targets"]["masks"])
            )


def test_v2_expand_target_index_map_host_device_signature_and_parity():
    import jax.numpy as jnp

    from justdata.vision.device.targets import (
        expand_target_index_map as device_expand_target_index_map,
    )
    from justdata.vision.host.semantic_targets import (
        expand_target_index_map as host_expand_target_index_map,
    )

    idx_2d = np.array([[-1, 0, 2], [1, 2, -1]], dtype=np.int16)
    valid_2d = np.array([True, False, True], dtype=np.bool_)
    host_2d = host_expand_target_index_map(
        idx_2d, max_targets=3, target_valid_mask=valid_2d
    )
    dev_2d = np.asarray(
        device_expand_target_index_map(
            jnp.asarray(idx_2d), max_targets=3, target_valid_mask=jnp.asarray(valid_2d)
        )
    )
    np.testing.assert_array_equal(host_2d, dev_2d)
    assert not dev_2d[1].any()

    idx_3d = np.stack([idx_2d, np.full_like(idx_2d, -1)], axis=0)
    valid_3d = np.array([[True, True, False], [True, True, True]], dtype=np.bool_)
    host_3d = host_expand_target_index_map(
        idx_3d, max_targets=3, target_valid_mask=valid_3d
    )
    dev_3d = np.asarray(
        device_expand_target_index_map(
            jnp.asarray(idx_3d), max_targets=3, target_valid_mask=jnp.asarray(valid_3d)
        )
    )
    np.testing.assert_array_equal(host_3d, dev_3d)
    assert not dev_3d[0, 2].any()
    assert not dev_3d[1].any()
