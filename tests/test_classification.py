import tensorflow as tf

from justdata.vision.tasks.classification import (
    make_augmentations,
    make_postprocessing,
    make_preprocessing,
)


def test_classification_pipeline_ssl():
    preproc = make_preprocessing()
    aug = make_augmentations(image_size=32, enable=True, mode="ssl")
    postproc = make_postprocessing(image_size=32, is_training=True)

    image = tf.random.uniform((64, 64, 3), minval=0, maxval=255, dtype=tf.float32)
    sample = {"image": image}

    sample = preproc(sample)
    seed = tf.constant([1, 2], dtype=tf.int32)
    sample = aug(sample, seed=seed)

    assert "global_crops" in sample
    assert "local_crops" in sample

    sample = postproc(sample)
    assert "global_crops" in sample
    assert "local_crops" in sample


def test_classification_eval_view_metadata():
    postproc = make_postprocessing(
        image_size=32,
        is_training=False,
        normalize_image=False,
        permute_image=False,
        eval_view_config={
            "image_size": 32,
            "mode": "center_crop",
            "include_flip": True,
        },
    )
    image = tf.zeros((64, 64, 3), dtype=tf.uint8)
    sample = {"image": image, "label": tf.constant(1, dtype=tf.int64)}

    result = postproc(sample)

    assert result["image"].shape == (2, 32, 32, 3)
    assert "view_metadata" in result
    assert result["view_metadata"]["flip"].numpy().tolist() == [False, True]


# ---------------------------------------------------------------------------
# v2.0 VisionClassificationSpec & VisionDINOv2Spec end-to-end tests
# ---------------------------------------------------------------------------


def _make_v2_vision_source(
    num_examples: int = 6,
    *,
    height: int = 40,
    width: int = 48,
    num_classes: int = 5,
    num_frames: int = 5,
    include_label: bool = True,
    label_mode: str = "single_label",
):
    import numpy as np
    from loader_harness import InMemoryRecordSource

    records = []
    for idx in range(num_examples):
        rng = np.random.default_rng(idx + 100)
        rec = {
            "image": rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8),
            "metadata": {
                "example_id": f"img-{idx:03d}",
                "camera": f"cam-{idx % 2}",
                "camera_id": np.int32(idx % 2),
            },
        }
        if include_label:
            if label_mode == "multi_label":
                vec = np.zeros((num_classes,), dtype=np.float32)
                vec[idx % num_classes] = 1.0
                vec[(idx + 1) % num_classes] = 1.0
                rec["label"] = vec
            elif label_mode == "event_frames":
                frames = np.zeros((num_frames, num_classes), dtype=np.float32)
                for frame_idx in range(num_frames):
                    frames[frame_idx, (idx + frame_idx) % num_classes] = 1.0
                rec["label"] = frames
            else:
                rec["label"] = np.int64(idx % num_classes)
        records.append(rec)
    return InMemoryRecordSource(records=tuple(records), name="v2-vision-cls")


def test_v2_classification_spec_train_and_eval_end_to_end():
    import numpy as np
    import justdata
    import justdata.vision  # noqa: F401
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(num_examples=6, num_classes=5)
    spec = VisionClassificationSpec.from_preset("imagenet").replace(
        image_size=32,
        num_classes=5,
    )

    train_bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="train", seed=11, num_workers=0
        ),
        topology=TopologySpec(),
    )
    assert train_bundle.cardinality == 1
    assert train_bundle.host_schema["image"].shape == (4, 32, 32, 3)
    assert train_bundle.host_schema["image"].dtype == "uint8"
    assert train_bundle.device_schema["image"].shape == (4, 3, 32, 32)
    assert train_bundle.device_schema["image"].dtype == "float32"
    assert train_bundle.device_schema["label"].shape == (4, 5)
    assert train_bundle.device_schema["label"].dtype == "float32"

    with train_bundle.iter_ready() as it:
        train_batches = list(it)
    assert len(train_batches) == 1
    assert train_batches[0]["image"].shape == (4, 3, 32, 32)
    assert train_batches[0]["label"].shape == (4, 5)
    assert np.all(np.isfinite(np.asarray(train_batches[0]["image"])))

    eval_bundle = justdata.load(
        source,
        None,
        spec.replace(num_classes=None),
        loader_options=LoaderOptions(
            global_batch_size=4, mode="eval", seed=0, num_workers=0
        ),
        topology=TopologySpec(),
    )
    assert eval_bundle.cardinality == 2
    assert eval_bundle.device_transform.is_stochastic is False
    with eval_bundle.iter_ready() as it:
        eval_batches = list(it)
    assert len(eval_batches) == 2
    assert eval_batches[0]["image"].shape == (4, 3, 32, 32)
    assert eval_batches[0]["label"].shape == (4,)
    assert eval_batches[0]["metadata"]["hard_label"].shape == (4,)
    np.testing.assert_array_equal(
        np.asarray(eval_batches[1]["padding_mask"]), [True, True, False, False]
    )


def test_v2_classification_eval_view_configs_and_metadata():
    import numpy as np
    import pytest
    import justdata
    import justdata.vision  # noqa: F401
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import EvalViewConfig, VisionClassificationSpec

    source = _make_v2_vision_source(num_examples=5, height=48, width=56, num_classes=4)

    cases = [
        (
            EvalViewConfig(mode="center_crop", num_crops=1, include_flip=False),
            1,
            (4, 3, 32, 32),
        ),
        (
            EvalViewConfig(mode="resize_crop", resize_size=40, include_flip=False),
            1,
            (4, 3, 32, 32),
        ),
        (
            EvalViewConfig(mode="center_crop", num_crops=1, include_flip=True),
            2,
            (4, 2, 3, 32, 32),
        ),
        (
            EvalViewConfig(
                mode="multi_crop", resize_size=40, num_crops=5, include_flip=False
            ),
            5,
            (4, 5, 3, 32, 32),
        ),
        (
            EvalViewConfig(
                mode="multi_crop", resize_size=40, num_crops=5, include_flip=True
            ),
            10,
            (4, 10, 3, 32, 32),
        ),
    ]
    for eval_cfg, expected_views, expected_img_shape in cases:
        spec = VisionClassificationSpec(
            image_size=32,
            val_resize_size=40,
            eval_view_config=eval_cfg,
            augment_type="none",
        )
        plan = spec.compile("eval")
        assert len(plan.view_descriptors) == expected_views
        assert plan.layout == "bchw"
        bundle = justdata.load(
            source,
            None,
            spec,
            loader_options=LoaderOptions(
                global_batch_size=4, mode="eval", num_workers=0
            ),
            topology=TopologySpec(),
        )
        with bundle.iter_ready() as it:
            batches = list(it)
        assert len(batches) == 2
        assert batches[0]["image"].shape == expected_img_shape
        assert batches[0]["view_metadata"]["crop_box"].shape == (4, expected_views, 4)
        assert batches[0]["view_metadata"]["view_index"].shape == (4, expected_views)
        assert batches[0]["view_metadata"]["flip"].shape == (4, expected_views)
        np.testing.assert_array_equal(
            np.asarray(batches[0]["view_metadata"]["view_index"][0]),
            np.arange(expected_views, dtype=np.int32),
        )
        if eval_cfg.include_flip:
            half = expected_views // 2
            expected_flips = [False] * half + [True] * half
            assert (
                np.asarray(batches[0]["view_metadata"]["flip"][0]).tolist()
                == expected_flips
            )
        np.testing.assert_array_equal(
            np.asarray(batches[1]["padding_mask"]), [True, False, False, False]
        )

    # Confirm invalid resize_size < image_size fails cleanly.
    with pytest.raises(ValueError, match="resize_size"):
        VisionClassificationSpec(
            image_size=32,
            eval_view_config=EvalViewConfig(mode="resize_crop", resize_size=16),
        ).compile("eval")


def test_v2_classification_repeated_augmentation_and_eval_disables_repeats():
    import numpy as np
    import justdata
    import justdata.vision  # noqa: F401
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(num_examples=12, num_classes=4)
    spec = VisionClassificationSpec.from_preset("cifar").replace(
        num_classes=4,
        num_repeats=3,
        mixup_alpha=0.0,
        cutmix_alpha=0.0,
        label_smoothing=0.0,
    )

    train_plan = spec.compile("train")
    assert train_plan.num_repeats == 3
    assert "repetition_index" in train_plan.host_schema
    assert "repetition_index" in train_plan.device_schema

    train_bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=6, mode="train", seed=5, num_workers=0
        ),
        topology=TopologySpec(),
    )
    with train_bundle.iter_ready() as it:
        batches = list(it)
    assert len(batches) == 2
    reps = np.concatenate([np.asarray(b["repetition_index"]) for b in batches])
    rec_ids = np.concatenate([np.asarray(b["global_record_index"]) for b in batches])
    assert set(reps.tolist()) == {0, 1, 2}
    # Repeated copies of the same record receive distinct stochastic crops/augmentations.
    same_rec_imgs = [
        np.asarray(batches[0]["image"][idx])
        for idx in range(6)
        if int(batches[0]["global_record_index"][idx])
        == int(batches[0]["global_record_index"][0])
    ]
    assert len(same_rec_imgs) >= 2
    assert not np.array_equal(same_rec_imgs[0], same_rec_imgs[1])
    assert rec_ids.shape == (12,)

    # Eval disables Repeated Augmentation automatically.
    eval_plan = spec.compile("eval")
    assert eval_plan.num_repeats == 1
    assert "repetition_index" not in eval_plan.host_schema
    assert "repetition_index" not in eval_plan.device_schema


def test_v2_wilds_rxrx1_per_image_normalization_end_to_end():
    import numpy as np
    import justdata
    import justdata.vision  # noqa: F401
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(num_examples=4, height=32, width=32, num_classes=4)
    spec = VisionClassificationSpec.from_preset("wilds:rxrx1").replace(
        image_size=32,
        permute_image=False,
    )
    assert spec.normalization_mode == "per_image"
    assert spec.normalization_params is None

    bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    with bundle.iter_ready() as it:
        batch = next(iter(it))
    images = np.asarray(batch["image"])
    assert images.shape == (4, 32, 32, 3)
    means = images.mean(axis=(1, 2))
    stds = images.std(axis=(1, 2))
    np.testing.assert_allclose(means, np.zeros_like(means), atol=1e-5)
    np.testing.assert_allclose(stds, np.ones_like(stds), atol=1e-3)


def test_v2_dinov2_spec_train_eval_and_zero_local_crops():
    import numpy as np
    import justdata
    import justdata.vision  # noqa: F401
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionDINOv2Spec

    labeled_source = _make_v2_vision_source(num_examples=5, height=48, width=48)
    unlabeled_source = _make_v2_vision_source(
        num_examples=5, height=48, width=48, include_label=False
    )

    spec = VisionDINOv2Spec.from_preset("dinov2").replace(
        global_crop_size=32,
        local_crop_size=16,
        n_global_crops=2,
        n_local_crops=4,
    )
    for src in (labeled_source, unlabeled_source):
        bundle = justdata.load(
            src,
            None,
            spec,
            loader_options=LoaderOptions(
                global_batch_size=4,
                mode="train",
                seed=7,
                num_workers=0,
                drop_remainder=False,
            ),
            topology=TopologySpec(),
        )
        with bundle.iter_ready() as it:
            batches = list(it)
        assert len(batches) == 2
        assert batches[0]["global_crops"].shape == (4, 2, 3, 32, 32)
        assert batches[0]["local_crops"].shape == (4, 4, 3, 16, 16)
        assert "image" not in batches[0]
        assert "label" not in batches[0]
        np.testing.assert_array_equal(
            np.asarray(batches[1]["padding_mask"]), [True, False, False, False]
        )

    # n_local_crops=0 omits local_crops cleanly.
    no_local = spec.replace(n_local_crops=0)
    plan_no_local = no_local.compile("train")
    assert "local_crops" not in plan_no_local.host_schema
    assert "local_crops" not in plan_no_local.device_schema

    # Eval emits deterministic single image.
    eval_bundle = justdata.load(
        labeled_source,
        None,
        spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    assert eval_bundle.device_transform.is_stochastic is False
    with eval_bundle.iter_ready() as it:
        eval_batches = list(it)
    assert len(eval_batches) == 2
    assert eval_batches[0]["image"].shape == (4, 3, 32, 32)


def test_v2_classification_augment_eval_multi_label_and_backend_versions():
    import numpy as np
    import justdata
    import justdata.vision  # noqa: F401
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionClassificationSpec, VisionDINOv2Spec

    cls_versions = VisionClassificationSpec().backend_versions()
    dino_versions = VisionDINOv2Spec().backend_versions()
    assert cls_versions == dino_versions
    assert "pillow" in cls_versions and "opencv" in cls_versions

    # Multi-label + augment_eval=True + BHWC layout.
    source = _make_v2_vision_source(
        num_examples=4, num_classes=3, label_mode="multi_label"
    )
    spec = VisionClassificationSpec(
        image_size=32,
        crop_type="random_hflip",
        augment_type="none",
        mixup_alpha=0.4,
        cutmix_alpha=0.0,
        label_mode="multi_label",
        num_classes=3,
        permute_image=False,
        augment_eval=True,
    )
    plan = spec.compile("eval")
    assert plan.layout == "bhwc"
    assert plan.host.is_augment_stochastic is True
    assert plan.device.is_stochastic is True

    bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="eval", seed=3, num_workers=0
        ),
        topology=TopologySpec(),
    )
    with bundle.iter_ready() as it:
        batch = next(iter(it))
    assert batch["image"].shape == (4, 32, 32, 3)
    assert batch["label"].shape == (4, 3)
    assert np.asarray(batch["label"]).dtype == np.float32


def test_v2_event_frames_train_and_partial_eval_end_to_end():
    import numpy as np
    import justdata
    import justdata.vision  # noqa: F401
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(
        num_examples=5, num_classes=3, num_frames=5, label_mode="event_frames"
    )
    spec = VisionClassificationSpec(
        image_size=32,
        crop_type="random_hflip",
        augment_type="none",
        mixup_alpha=0.4,
        cutmix_alpha=0.0,
        label_mode="event_frames",
        num_classes=3,
    )

    train_bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="train", seed=5, num_workers=0
        ),
        topology=TopologySpec(),
    )
    assert train_bundle.host_schema["label"].shape == (4, None, 3)
    assert train_bundle.host_schema["label"].dtype == "float32"
    assert train_bundle.device_schema["label"].shape == (4, None, 3)
    assert train_bundle.device_schema["label"].dtype == "float32"
    with train_bundle.iter_ready() as it:
        train_batches = list(it)
    assert len(train_batches) == 1
    assert train_batches[0]["image"].shape == (4, 3, 32, 32)
    assert train_batches[0]["label"].shape == (4, 5, 3)
    assert np.asarray(train_batches[0]["label"]).dtype == np.float32

    for num_workers in (0, 2):
        eval_bundle = justdata.load(
            source,
            None,
            spec,
            loader_options=LoaderOptions(
                global_batch_size=4,
                mode="eval",
                num_workers=num_workers,
                per_worker_buffer_size=1,
            ),
            topology=TopologySpec(),
        )
        with eval_bundle.iter_ready() as it:
            eval_batches = list(it)
        assert len(eval_batches) == 2
        assert eval_batches[0]["label"].shape == (4, 5, 3)
        assert eval_batches[1]["label"].shape == (4, 5, 3)
        np.testing.assert_array_equal(
            np.asarray(eval_batches[1]["padding_mask"]), [True, False, False, False]
        )
        np.testing.assert_array_equal(
            np.asarray(eval_batches[1]["label"][0]), source[4]["label"]
        )
        np.testing.assert_array_equal(
            np.asarray(eval_batches[1]["label"][1:]),
            np.zeros((3, 5, 3), dtype=np.float32),
        )


def test_v2_multi_label_dynamic_num_classes_partial_eval_and_all_padding_batch():
    import numpy as np
    import justdata
    import justdata.vision  # noqa: F401
    from justdata.core.engine import _batch_samples_with_sentinel_reconciliation
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(
        num_examples=5, num_classes=3, label_mode="multi_label"
    )
    spec = VisionClassificationSpec(
        image_size=32,
        augment_type="none",
        label_mode="multi_label",
        num_classes=None,
    )
    for num_workers in (0, 2):
        bundle = justdata.load(
            source,
            None,
            spec,
            loader_options=LoaderOptions(
                global_batch_size=4,
                mode="eval",
                num_workers=num_workers,
                per_worker_buffer_size=1,
            ),
            topology=TopologySpec(),
        )
        assert bundle.host_schema["label"].shape == (4, None)
        assert bundle.device_schema["label"].shape == (4, None)
        with bundle.iter_ready() as it:
            batches = list(it)
        assert len(batches) == 2
        assert batches[0]["label"].shape == (4, 3)
        assert batches[1]["label"].shape == (4, 3)
        np.testing.assert_array_equal(
            np.asarray(batches[1]["padding_mask"]), [True, False, False, False]
        )
        np.testing.assert_array_equal(
            np.asarray(batches[1]["label"][0]), source[4]["label"]
        )
        np.testing.assert_array_equal(
            np.asarray(batches[1]["label"][1:]),
            np.zeros((3, 3), dtype=np.float32),
        )

    # All-padding batches stack cleanly without crashing.
    all_pad = _batch_samples_with_sentinel_reconciliation(
        [
            {
                "label": np.zeros((0,), dtype=np.float32),
                "padding_mask": np.bool_(False),
                "global_record_index": np.int64(-1),
            },
            {
                "label": np.zeros((0,), dtype=np.float32),
                "padding_mask": np.bool_(False),
                "global_record_index": np.int64(-1),
            },
        ]
    )
    assert all_pad["label"].shape == (2, 0)
    np.testing.assert_array_equal(all_pad["padding_mask"], [False, False])
    np.testing.assert_array_equal(all_pad["global_record_index"], [-1, -1])
