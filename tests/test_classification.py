"""VisionClassificationSpec and VisionDINOv2Spec end-to-end tests."""

from __future__ import annotations

import pytest

from loader_harness import jitted_ready_batches
import xylax.vision  # noqa: F401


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

    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(num_examples=6, num_classes=5)
    spec = VisionClassificationSpec.from_preset("imagenet").replace(
        image_size=32,
        num_classes=5,
    )

    train_bundle = xylax.load(
        source,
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

    train_batches = jitted_ready_batches(train_bundle)
    assert len(train_batches) == 1
    assert train_batches[0]["image"].shape == (4, 3, 32, 32)
    assert train_batches[0]["label"].shape == (4, 5)
    assert np.all(np.isfinite(np.asarray(train_batches[0]["image"])))

    eval_bundle = xylax.load(
        source,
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

    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import EvalViewConfig, VisionClassificationSpec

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
        bundle = xylax.load(
            source,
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

    # mode="resize_crop" with resize_size=None and val_resize_size=None resolves to int(image_size / 0.875)
    # consistently across resolved_val_resize_size(), view_descriptors, and runtime resizing.
    from xylax.vision.host.crops import EvalViewTransform

    expected_auto_resize = int(32 / 0.875)
    resize_crop_cfg = EvalViewConfig(mode="resize_crop", resize_size=None)
    resize_crop_spec = VisionClassificationSpec(
        image_size=32,
        val_resize_size=None,
        eval_view_config=resize_crop_cfg,
        augment_type="none",
    )
    assert resize_crop_spec.resolved_val_resize_size() == expected_auto_resize
    resize_crop_plan = resize_crop_spec.compile("eval")
    assert resize_crop_plan.view_descriptors[0]["resize_size"] == expected_auto_resize
    resize_crop_transform = EvalViewTransform.from_config(
        resize_crop_cfg, image_size=32, val_resize_size=None
    )
    assert (
        resize_crop_transform.view_descriptors[0]["resize_size"] == expected_auto_resize
    )
    resize_crop_bundle = xylax.load(
        source,
        resize_crop_spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    with resize_crop_bundle.iter_ready() as it:
        rc_batch = next(iter(it))
    np.testing.assert_allclose(
        np.asarray(rc_batch["view_metadata"]["scale"]),
        np.full((4, 1), expected_auto_resize / 48.0, dtype=np.float32),
        rtol=1e-6,
    )

    # By contrast, mode="center_crop" with both resize sizes None keeps resize_size=None and scale=1.0.
    center_crop_spec = VisionClassificationSpec(
        image_size=32,
        val_resize_size=None,
        eval_view_config=EvalViewConfig(mode="center_crop", resize_size=None),
        augment_type="none",
    )
    assert center_crop_spec.resolved_val_resize_size() is None
    assert center_crop_spec.compile("eval").view_descriptors[0]["resize_size"] is None
    center_crop_bundle = xylax.load(
        source,
        center_crop_spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    with center_crop_bundle.iter_ready() as it:
        cc_batch = next(iter(it))
    np.testing.assert_allclose(
        np.asarray(cc_batch["view_metadata"]["scale"]),
        np.ones((4, 1), dtype=np.float32),
        rtol=1e-6,
    )


def test_v2_classification_repeated_augmentation_and_eval_disables_repeats():
    import numpy as np

    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionClassificationSpec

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

    train_bundle = xylax.load(
        source,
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

    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(num_examples=4, height=32, width=32, num_classes=4)
    spec = VisionClassificationSpec.from_preset("wilds:rxrx1").replace(
        image_size=32,
        permute_image=False,
    )
    assert spec.normalization_mode == "sample_std"
    assert spec.normalization_params is None

    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    with bundle.iter_ready() as it:
        batch = next(iter(it))
    images = np.asarray(batch["image"])
    assert images.shape == (4, 32, 32, 3)
    means = images.mean(axis=(1, 2))
    stds = images.std(axis=(1, 2), ddof=1)
    np.testing.assert_allclose(means, np.zeros_like(means), atol=1e-5)
    np.testing.assert_allclose(stds, np.ones_like(stds), atol=1e-3)


def test_rxrx1_preserves_contrast_in_low_variance_channels():
    import jax
    import numpy as np

    from xylax.vision.device.normalize import NormalizeImage

    image = np.full((1, 2, 2, 3), 0.5, dtype=np.float32)
    image[0, 0, 0, 0] += 1 / 256
    # Three low pixels and one high pixel: sample std = half the difference.
    actual = jax.jit(NormalizeImage(normalization_mode="sample_std"))({"image": image})
    np.testing.assert_allclose(actual["image"][0, :, :, 0], [[1.5, -0.5], [-0.5, -0.5]])
    np.testing.assert_array_equal(actual["image"][..., 1:], 0)


def test_v2_dinov2_spec_train_eval_and_zero_local_crops():
    import numpy as np

    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionDINOv2Spec

    labeled_source = _make_v2_vision_source(num_examples=5, height=48, width=48)
    unlabeled_source = _make_v2_vision_source(
        num_examples=5, height=48, width=48, include_label=False
    )

    spec = VisionDINOv2Spec.from_preset("dinov2").replace(
        global_crop_size=56,
        local_crop_size=28,
        n_global_crops=2,
        n_local_crops=4,
    )
    train_options = LoaderOptions(
        global_batch_size=4,
        mode="train",
        seed=7,
        num_workers=0,
        drop_remainder=False,
    )
    # A labeled source runs through the device stage: its label never reaches the batch.
    bundle = xylax.load(
        labeled_source, spec, loader_options=train_options, topology=TopologySpec()
    )
    batches = jitted_ready_batches(bundle)
    assert len(batches) == 2
    assert batches[0]["global_crops"].shape == (4, 2, 3, 56, 56)
    assert batches[0]["local_crops"].shape == (4, 4, 3, 28, 28)
    assert batches[0]["ibot_masks"].shape == (4, 2, 4, 4)
    assert batches[0]["ibot_mask_weights"].shape == (4, 2, 4, 4)
    assert "image" not in batches[0]
    assert "label" not in batches[0]
    np.testing.assert_array_equal(
        np.asarray(batches[1]["padding_mask"]), [True, False, False, False]
    )
    assert not np.asarray(batches[1]["ibot_masks"][1:]).any()

    # Label-free records yield the same host crops (the device stage is label-agnostic).
    unlabeled_bundle = xylax.load(
        unlabeled_source, spec, loader_options=train_options, topology=TopologySpec()
    )
    with unlabeled_bundle.iter_host() as it:
        host_batches = list(it)
    assert len(host_batches) == 2
    assert host_batches[0]["global_crops"].shape == (4, 2, 56, 56, 3)
    assert host_batches[0]["local_crops"].shape == (4, 4, 28, 28, 3)
    assert "label" not in host_batches[0]
    np.testing.assert_array_equal(
        host_batches[1]["padding_mask"], [True, False, False, False]
    )

    # n_local_crops=0 omits local_crops cleanly; ibot_masking=None omits iBOT masks.
    no_local = spec.replace(n_local_crops=0, ibot_masking=None)
    plan_no_local = no_local.compile("train")
    assert "local_crops" not in plan_no_local.host_schema
    assert "local_crops" not in plan_no_local.device_schema
    assert "ibot_masks" not in plan_no_local.device_schema
    assert "ibot_mask_weights" not in plan_no_local.device_schema

    # Eval emits deterministic single image and no iBOT masks.
    eval_bundle = xylax.load(
        labeled_source,
        spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    assert eval_bundle.device_transform.is_stochastic is False
    with eval_bundle.iter_ready() as it:
        eval_batches = list(it)
    assert len(eval_batches) == 2
    assert eval_batches[0]["image"].shape == (4, 3, 56, 56)
    assert "ibot_masks" not in eval_batches[0]


def test_v2_classification_unlabeled_eval_reuses_preset_preprocessing():
    import numpy as np

    import xylax
    from xylax.core.specs import LoaderOptions, SelectInputKeys, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.device.mixing import MixupCutMixOp, PrepareLabelsOp
    from xylax.vision.specs import (
        EvalViewConfig,
        VisionClassificationSpec,
        _NormalizeClassificationLabel,
    )

    # imagenet_a1 trains with Mixup/CutMix and smoothing; eval needs no other replace.
    labeled_spec = VisionClassificationSpec.from_preset("imagenet_a1").replace(
        image_size=32, num_classes=5
    )
    spec = labeled_spec.replace(labeled=False)

    labeled_plan = labeled_spec.compile("eval")
    plan = spec.compile("eval")
    assert "label" in labeled_plan.host_schema.fields
    assert "label" not in plan.host_schema.fields
    assert "label" not in plan.device_schema.fields
    assert plan.host.required_input_keys == (("image", "path"),)
    select = plan.host.preprocess[0]
    assert isinstance(select, SelectInputKeys)
    assert select.accepted_keys == ("image", "metadata", "path")
    assert not any(
        isinstance(op, _NormalizeClassificationLabel) for op in plan.host.preprocess
    )
    assert not any(
        isinstance(op, (PrepareLabelsOp, MixupCutMixOp)) for op in plan.device.ops
    )
    assert [type(op) for op in plan.host.augment] == [
        type(op) for op in labeled_plan.host.augment
    ]

    options = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        seed=0,
        num_workers=0,
        drop_remainder=False,
    )
    unlabeled_source = _make_v2_vision_source(num_examples=5, include_label=False)
    labeled_source = _make_v2_vision_source(num_examples=5)
    for src in (unlabeled_source, labeled_source):
        bundle = xylax.load(src, spec, loader_options=options, topology=TopologySpec())
        with bundle.iter_ready() as it:
            batches = list(it)
        assert len(batches) == 2
        assert batches[0]["image"].shape == (4, 3, 32, 32)
        assert "label" not in batches[0]
        assert "label" not in batches[1]
        np.testing.assert_array_equal(
            np.asarray(batches[1]["padding_mask"]), [True, False, False, False]
        )

    flip_views = spec.replace(
        eval_view_config=EvalViewConfig(
            mode="center_crop", num_crops=1, include_flip=True
        )
    )
    bundle = xylax.load(
        unlabeled_source, flip_views, loader_options=options, topology=TopologySpec()
    )
    with bundle.iter_ready() as it:
        batch = next(iter(it))
    assert batch["image"].shape == (4, 2, 3, 32, 32)
    assert "label" not in batch
    assert np.asarray(batch["view_metadata"]["flip"]).shape == (4, 2)


def test_v2_classification_unlabeled_rejects_label_mixing():
    import pytest

    from xylax.vision.device.pipelines import build_classification_device_stage
    from xylax.vision.specs import VisionClassificationSpec

    spec = VisionClassificationSpec.from_preset("imagenet_a1").replace(
        num_classes=5, labeled=False
    )
    for compile_spec, mode in (
        (spec, "train"),
        (spec.replace(augment_eval=True), "eval"),
    ):
        with pytest.raises(ValueError, match="Mixup/CutMix .* needs labeled=True"):
            compile_spec.compile(mode)
    with pytest.raises(ValueError, match="needs labeled=True"):
        build_classification_device_stage(mixup_alpha=0.2, labeled=False)

    # Without mixing, unlabeled train keeps image augmentation and drops label ops.
    plan = spec.replace(mixup_alpha=0.0, cutmix_alpha=0.0).compile("train")
    assert "label" not in plan.host_schema.fields
    assert plan.host.augment


def test_v2_classification_augment_eval_multi_label_and_backend_versions():
    import numpy as np

    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionClassificationSpec, VisionDINOv2Spec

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

    bundle = xylax.load(
        source,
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

    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionClassificationSpec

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

    train_bundle = xylax.load(
        source,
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
    train_batches = jitted_ready_batches(train_bundle)
    assert len(train_batches) == 1
    assert train_batches[0]["image"].shape == (4, 3, 32, 32)
    assert train_batches[0]["label"].shape == (4, 5, 3)
    assert np.asarray(train_batches[0]["label"]).dtype == np.float32

    for num_workers in (0, 2):
        eval_bundle = xylax.load(
            source,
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

    import xylax
    from xylax.core.engine import _batch_samples_with_sentinel_reconciliation
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(
        num_examples=5, num_classes=3, label_mode="multi_label"
    )
    spec = VisionClassificationSpec(
        image_size=32,
        augment_type="none",
        label_mode="multi_label",
        num_classes=None,
    )
    # Worker-side padding of dynamic labels is pinned by the event-frames test.
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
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


@pytest.mark.parametrize("augment_type", ["rand_augment", "trivial_augment", "none"])
def test_v2_classification_rejects_color_jitter_it_would_ignore(augment_type):
    from xylax.vision.device.pipelines import build_classification_device_stage
    from xylax.vision.specs import ColorJitterConfig, VisionClassificationSpec

    jitter = ColorJitterConfig(0.4, 0.4, 0.4, 0.1, 0.8)
    match = "color_jitter is applied only when augment_type='color_jitter'"
    with pytest.raises(ValueError, match=match):
        VisionClassificationSpec(augment_type=augment_type, color_jitter=jitter)
    with pytest.raises(ValueError, match=match):
        build_classification_device_stage(
            augment_type=augment_type, color_jitter=jitter
        )

    plan = VisionClassificationSpec(
        augment_type="color_jitter", color_jitter=jitter
    ).compile("train")
    assert any(type(op).__name__ == "ColorJitterOp" for op in plan.device.ops)


def test_v2_classification_rejects_conflicting_trivial_augment_wide_flag():
    import pytest

    from xylax.vision.host.auto_augment import TrivialAugment
    from xylax.vision.specs import TrivialAugmentConfig, VisionClassificationSpec

    with pytest.raises(ValueError, match="conflicts with ta_config.wide=True"):
        VisionClassificationSpec(
            augment_type="trivial_augment",
            ta_config=TrivialAugmentConfig(),
        )
    with pytest.raises(ValueError, match="conflicts with ta_config.wide=False"):
        VisionClassificationSpec(
            augment_type="trivial_augment_wide",
            ta_config=TrivialAugmentConfig(wide=False),
        )

    std_plan = VisionClassificationSpec(
        augment_type="trivial_augment",
        ta_config=TrivialAugmentConfig(wide=False),
    ).compile("train")
    ta_ops = [op for op in std_plan.host.augment if isinstance(op, TrivialAugment)]
    assert len(ta_ops) == 1
    assert ta_ops[0].wide is False


def test_v2_classification_train_keep_hard_label_in_metadata_with_mixing_and_smoothing():
    import numpy as np

    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionClassificationSpec

    source = _make_v2_vision_source(num_examples=4, num_classes=5)

    # Mixup/CutMix training preserves original integer labels in metadata["hard_label"].
    mix_spec = VisionClassificationSpec(
        image_size=32,
        augment_type="none",
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        num_classes=5,
        keep_hard_label_in_metadata=True,
    )
    mix_bundle = xylax.load(
        source,
        mix_spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="train", seed=11, num_workers=0
        ),
        topology=TopologySpec(),
    )
    with mix_bundle.iter_ready() as it:
        mix_batch = next(iter(it))
    assert mix_batch["label"].shape == (4, 5)
    assert mix_batch["label"].dtype == np.float32
    hard_labels = np.asarray(mix_batch["metadata"]["hard_label"])
    expected_hard = np.asarray(
        [source[int(i)]["label"] for i in np.asarray(mix_batch["global_record_index"])],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(hard_labels, expected_hard)

    # keep_hard_label_in_metadata=False omits metadata["hard_label"] during mixing.
    no_hard_bundle = xylax.load(
        source,
        mix_spec.replace(keep_hard_label_in_metadata=False),
        loader_options=LoaderOptions(
            global_batch_size=4, mode="train", seed=11, num_workers=0
        ),
        topology=TopologySpec(),
    )
    with no_hard_bundle.iter_ready() as it:
        no_hard_batch = next(iter(it))
    assert "hard_label" not in no_hard_batch.get("metadata", {})

    # Non-mixing training with label smoothing also preserves metadata["hard_label"].
    smooth_spec = VisionClassificationSpec(
        image_size=32,
        augment_type="none",
        mixup_alpha=0.0,
        cutmix_alpha=0.0,
        label_smoothing=0.1,
        num_classes=5,
        keep_hard_label_in_metadata=True,
    )
    smooth_bundle = xylax.load(
        source,
        smooth_spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="train", seed=11, num_workers=0
        ),
        topology=TopologySpec(),
    )
    with smooth_bundle.iter_ready() as it:
        smooth_batch = next(iter(it))
    assert smooth_batch["label"].shape == (4, 5)
    expected_smooth_hard = np.asarray(
        [
            source[int(i)]["label"]
            for i in np.asarray(smooth_batch["global_record_index"])
        ],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(
        np.asarray(smooth_batch["metadata"]["hard_label"]),
        expected_smooth_hard,
    )
