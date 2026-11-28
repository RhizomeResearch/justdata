import numpy as np
import pytest
import tensorflow as tf

from justdata.vision.augmentations.auto import RAND_AUGMENT_OPS, rand_augment
from justdata.vision.tasks.segmentation import (
    make_augmentations,
    make_late_augmentations,
    make_postprocessing,
    make_preprocessing,
)


def _coordinate_sample(mask_rank):
    mask = tf.reshape(tf.range(64, dtype=tf.int32), (8, 8))
    image = tf.repeat(tf.cast(mask[..., None], tf.uint8), repeats=3, axis=-1)
    if mask_rank == 3:
        mask = mask[..., None]
    return {"image": image, "mask": mask}


def _binary_segmentation_sample(mask_rank, size=9):
    start = (size - 3) // 2
    mask = np.zeros((size, size), dtype=np.int32)
    mask[start : start + 3, start : start + 3] = 1
    image = np.repeat((mask[..., None] * 255).astype(np.uint8), repeats=3, axis=-1)
    if mask_rank == 3:
        mask = mask[..., None]
    return {"image": tf.constant(image), "mask": tf.constant(mask)}


@pytest.mark.parametrize("mask_rank", [2, 3])
@pytest.mark.parametrize(
    ("crop_type", "image_size"),
    [
        ("none", 8),
        ("random_hflip", 8),
        ("random_rot90_hflip", 8),
        ("random_pad", 6),
    ],
)
def test_segmentation_paired_crops_preserve_coordinate_alignment(
    mask_rank, crop_type, image_size
):
    augment = make_augmentations(
        image_size=image_size,
        crop_type=crop_type,
        augment_type="none",
    )
    sample = _coordinate_sample(mask_rank)
    seed = tf.constant([7, 11], dtype=tf.int32)

    result = augment(sample, seed)
    repeated = augment(sample, seed)
    result_mask = result["mask"] if mask_rank == 2 else result["mask"][..., 0]

    np.testing.assert_array_equal(result["image"][..., 0], result_mask)
    assert set(np.unique(result_mask.numpy())) <= set(range(64))
    assert result["mask"].dtype == tf.int32
    assert result["mask"].shape.rank == mask_rank
    np.testing.assert_array_equal(result["image"], repeated["image"])
    np.testing.assert_array_equal(result["mask"], repeated["mask"])


@pytest.mark.parametrize("mask_rank", [2, 3])
@pytest.mark.parametrize(
    "operation", ["Rotate", "ShearX", "ShearY", "TranslateX", "TranslateY"]
)
def test_segmentation_rand_augment_applies_geometric_ops_to_image_and_mask(
    mask_rank, operation
):
    exclude_ops = [op for op in RAND_AUGMENT_OPS if op != operation]
    ra_kwargs = {
        "exclude_ops": exclude_ops.copy(),
        "magnitude": 20.0,
        "num_layers": 1,
        "translate_const": 3.0,
    }
    augment = make_augmentations(
        image_size=9,
        crop_type="none",
        ra_kwargs=ra_kwargs,
        mask_fill_value=99,
    )
    sample = _binary_segmentation_sample(mask_rank)
    seed = tf.constant([3, 5])

    result = augment(sample, seed)
    repeated = augment(sample, seed)
    result_mask = result["mask"] if mask_rank == 2 else result["mask"][..., 0]
    valid = result_mask.numpy() != 99

    assert ra_kwargs["exclude_ops"] == exclude_ops
    assert set(np.unique(result_mask.numpy())) <= {0, 1, 99}
    assert result["mask"].dtype == tf.int32
    assert result["mask"].shape.rank == mask_rank
    assert not np.array_equal(result["mask"].numpy(), sample["mask"].numpy())
    np.testing.assert_array_equal(
        (result["image"][..., 0].numpy() >= 128)[valid],
        (result_mask.numpy() == 1)[valid],
    )
    np.testing.assert_array_equal(result["image"], repeated["image"])
    np.testing.assert_array_equal(result["mask"], repeated["mask"])


@pytest.mark.parametrize(
    ("augment_type", "policy_kwargs"),
    [
        (
            "rand_augment",
            {"magnitude": 20.0, "num_layers": 1, "translate_const": 3.0},
        ),
        ("trivial_augment", {"translate_const": 3.0}),
        ("trivial_augment_wide", {}),
    ],
)
def test_segmentation_builtin_auto_policies_return_paired_targets(
    augment_type, policy_kwargs
):
    exclude_ops = [op for op in RAND_AUGMENT_OPS if op != "TranslateX"]
    policy_kwargs = policy_kwargs | {"exclude_ops": exclude_ops}
    kwargs = {
        "ra_kwargs" if augment_type == "rand_augment" else "ta_kwargs": policy_kwargs
    }
    augment = make_augmentations(
        image_size=65,
        crop_type="none",
        augment_type=augment_type,
        **kwargs,
    )
    sample = _binary_segmentation_sample(mask_rank=2, size=65)

    result = augment(sample, tf.constant([1, 2]))

    assert result["image"].shape == sample["image"].shape
    assert result["mask"].shape == sample["mask"].shape
    assert result["mask"].dtype == sample["mask"].dtype
    assert set(np.unique(result["mask"].numpy())) <= {0, 1, 255}
    assert not np.array_equal(result["mask"].numpy(), sample["mask"].numpy())


def test_rand_augment_rejects_combined_bbox_and_segmentation_targets():
    sample = _binary_segmentation_sample(mask_rank=2)

    with pytest.raises(ValueError, match="cannot transform bboxes and a mask together"):
        rand_augment(
            sample["image"],
            tf.constant([3, 5]),
            bboxes=tf.constant([[0.0, 0.0, 1.0, 1.0]]),
            segmentation_mask=sample["mask"],
        )


def test_segmentation_paired_rand_augment_honors_probability_across_layers():
    exclude_ops = [op for op in RAND_AUGMENT_OPS if op != "TranslateY"]
    sample = _binary_segmentation_sample(mask_rank=2)
    common_kwargs = {
        "exclude_ops": exclude_ops,
        "magnitude": 20.0,
        "num_layers": 2,
        "translate_const": 2.0,
    }
    disabled = make_augmentations(
        image_size=9,
        crop_type="none",
        ra_kwargs=common_kwargs | {"prob_to_apply": 0.0},
    )
    enabled = make_augmentations(
        image_size=9,
        crop_type="none",
        ra_kwargs=common_kwargs | {"prob_to_apply": 1.0},
    )
    seed = tf.constant([19, 23])

    disabled_result = disabled(sample, seed)
    enabled_result = enabled(sample, seed)

    np.testing.assert_array_equal(disabled_result["image"], sample["image"])
    np.testing.assert_array_equal(disabled_result["mask"], sample["mask"])
    assert not np.array_equal(enabled_result["mask"].numpy(), sample["mask"].numpy())


def test_segmentation_rand_augment_is_photometric_and_does_not_mutate_kwargs():
    exclude_ops = [op for op in RAND_AUGMENT_OPS if op != "Brightness"]
    ra_kwargs = {
        "exclude_ops": exclude_ops.copy(),
        "magnitude": 30.0,
        "num_layers": 1,
    }
    augment = make_augmentations(
        image_size=8,
        crop_type="none",
        ra_kwargs=ra_kwargs,
    )
    sample = _coordinate_sample(mask_rank=3)
    seed = tf.constant([13, 17], dtype=tf.int32)

    result = augment(sample, seed)
    repeated = augment(sample, seed)

    assert ra_kwargs["exclude_ops"] == exclude_ops
    assert not np.array_equal(result["image"].numpy(), sample["image"].numpy())
    np.testing.assert_array_equal(result["mask"], sample["mask"])
    np.testing.assert_array_equal(result["image"], repeated["image"])
    np.testing.assert_array_equal(result["mask"], repeated["mask"])


def test_segmentation_pipeline():
    preproc = make_preprocessing()
    aug = make_augmentations(image_size=32, enable=True)
    laug = make_late_augmentations()
    postproc = make_postprocessing(image_size=32, is_training=True)

    image = tf.random.uniform((64, 64, 3), minval=0, maxval=255, dtype=tf.float32)
    mask = tf.random.uniform((64, 64, 1), minval=0, maxval=21, dtype=tf.int32)
    sample = {"image": image, "mask": mask}

    # Preprocess
    sample = preproc(sample)
    assert "image" in sample
    assert "mask" in sample

    # Augment
    seed = tf.constant([1, 2], dtype=tf.int32)
    sample = aug(sample, seed=seed)
    assert "image" in sample
    assert "mask" in sample

    # Check same spatial size
    assert sample["image"].shape[:2] == sample["mask"].shape[:2]

    # Postprocess
    sample = postproc(sample)
    assert "image" in sample
    assert "mask" in sample

    # Check mask rank (should be 2 according to postprocessing squeezed output if last dim is 1)
    assert len(sample["mask"].shape) == 2
    assert sample["mask"].shape == (32, 32)

    # Late Augment (no-op in segmentation currently)
    batch = {
        "image": tf.expand_dims(sample["image"], 0),
        "mask": tf.expand_dims(sample["mask"], 0),
    }

    batch = laug(batch)
    assert "image" in batch
    assert "mask" in batch


def _large_sample(height, width):
    np.random.seed(0)
    return {
        "image": tf.constant(
            np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        ),
        "mask": tf.constant(np.random.randint(0, 5, (height, width), dtype=np.int32)),
    }


def test_patch_aligned_evaluation_pads_image_and_mask_to_patch_multiple():
    postproc = make_postprocessing(
        image_size=224,
        is_training=False,
        patch_align=True,
        patch_size=14,
    )
    result = postproc(_large_sample(480, 640))
    # Image should be CHW and patch-aligned
    assert result["image"].shape[0] == 3
    assert result["image"].shape[1] % 14 == 0
    assert result["image"].shape[2] % 14 == 0
    # Mask should also be aligned
    assert result["mask"].shape[0] % 14 == 0
    assert result["mask"].shape[1] % 14 == 0


def test_standard_evaluation_resizes_to_fixed_square():
    postproc = make_postprocessing(
        image_size=224,
        is_training=False,
        patch_align=False,
    )
    result = postproc(_large_sample(480, 640))
    assert result["image"].shape == (3, 224, 224)


def test_training_ignores_patch_align():
    postproc = make_postprocessing(
        image_size=32,
        is_training=True,
        patch_align=True,
        patch_size=14,
    )
    result = postproc(_large_sample(32, 32))
    # Standard resize, not patch-aligned
    assert result["image"].shape == (3, 32, 32)


# ---------------------------------------------------------------------------
# v2.0 Dense Vision Specs, Device Ops, Bucketed Eval & File Bundle Tests
# ---------------------------------------------------------------------------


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
        None,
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


def test_v2_non_recorded_segmentation_patch_align_eval():
    import justdata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionSegmentationSpec
    from loader_harness import InMemoryRecordSource

    source = InMemoryRecordSource(
        records=_v2_semantic_records(((30, 44),)),
        name="v2-patch-align",
    )
    spec = VisionSegmentationSpec(
        recorded_geometry=False,
        emit_semantic_targets=False,
        image_size=32,
        patch_align=True,
        patch_size=14,
    )
    bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    with bundle.iter_ready() as it:
        batch = next(iter(it))
    assert batch["image"].shape[1] == 3
    assert batch["image"].shape[2] % 14 == 0
    assert batch["image"].shape[3] % 14 == 0
    assert batch["mask"].shape[1] % 14 == 0
    assert batch["mask"].shape[2] % 14 == 0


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
        None,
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
        None,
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
    import justdata.vision as jv
    from justdata.core.specs import LoaderOptions, TopologySpec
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
        None,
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

    # Reject > 6 buckets, non-eval mode, and non-recorded spec.
    with pytest.raises(ValueError, match="between 1 and 6"):
        jv.load_bucketed_eval(
            source,
            None,
            spec,
            loader_options=opts,
            buckets=[(16 * i, 16 * i) for i in range(1, 8)],
            topology=TopologySpec(),
        )
    with pytest.raises(ValueError, match="mode == 'eval'"):
        jv.load_bucketed_eval(
            source,
            None,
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
            None,
            VisionSegmentationSpec.from_preset("kitti_road"),
            loader_options=opts,
            buckets=[(16, 48)],
            topology=TopologySpec(),
        )


def test_v2_load_dense_from_files_and_cutpoint_cache(tmp_path):
    from PIL import Image
    import justdata
    from justdata.core._cache_v2 import CachePolicy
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
    assert "record_seeds_sha256" in seeded_a.config.to_dict()["source"]
    assert seeded_a.config.sha256() == seeded_b.config.sha256()
    assert seeded_c.config.sha256() != seeded_a.config.sha256()
    with seeded_a.iter_ready() as ita, seeded_b.iter_ready() as itb:
        batches_a = list(ita)
        batches_b = list(itb)
    for ba, bb in zip(batches_a, batches_b, strict=True):
        np.testing.assert_array_equal(np.asarray(ba["image"]), np.asarray(bb["image"]))
        np.testing.assert_array_equal(np.asarray(ba["mask"]), np.asarray(bb["mask"]))

    # Cutpoint cache round-trip on VisionSegmentationSpec.
    from justdata.vision.host.sources.files import FilePairRecordSource

    file_src = FilePairRecordSource(img_paths, mask_paths=mask_paths)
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
        None,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        cache=cache_policy,
    )
    cached_2 = justdata.load(
        file_src,
        None,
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
