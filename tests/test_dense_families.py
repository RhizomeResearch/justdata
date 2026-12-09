"""Instance, depth, flow, and camera target families of ``VisionDenseSpec``."""

from __future__ import annotations

from collections import Counter
import dataclasses
import math
from typing import get_args, get_type_hints

import numpy as np
import pytest

from loader_harness import (
    InMemoryRecordSource,
    assert_matches_schema,
    preprocessed_plan_json,
)
import xylax
from xylax.core.specs import LoaderOptions, TopologySpec
import xylax.vision as jv
from xylax.vision.host.geometry import (
    DenseGeometryTransform,
    SpatialView,
    ValidateDenseSample,
    replay_dense_geometry,
    restore_boxes,
    restore_boxes_3d,
    restore_flow,
    restore_intrinsics,
    sample_dense_geometry,
    validate_dense_sample,
)
from xylax.vision.specs import (
    CameraTargetConfig,
    DenseGeometryConfig,
    DepthTargetConfig,
    FlowTargetConfig,
    InstanceTargetConfig,
    PanopticTargetConfig,
    SemanticTargetConfig,
    UncertaintyTargetConfig,
    VisionDenseSpec,
)

_HALF = math.sqrt(0.5)


def _hand_record():
    """Original 4x8 resized to 8x16, pre-padded to 10x18, cropped at (2, 6) to 8x12,
    flipped, then post-padded right by 4 to 8x16.

    Hence x' = 18 - 2x and y' = 2y - 2; the crop spans model-input columns [0, 12).
    """
    sampled = sample_dense_geometry(
        (4, 8),
        DenseGeometryConfig(train_crop_size=8, train_resize_range=(8, 8), patch_size=4),
        is_training=True,
        seed=0,
    )
    return sampled | {
        "resized_size": np.int32([8, 16]),
        "crop_box": np.int32([2, 6, 8, 12]),
        "pre_padding": np.int32([0, 2, 0, 2]),
        "post_padding": np.int32([0, 0, 0, 4]),
        "horizontal_flip": np.asarray(True),
        "model_input_size": np.int32([8, 16]),
        "grid_size": np.int32([2, 4]),
    }


def _hand_source_pixels():
    """Original ``(row, col)`` under each model-input pixel center, and whether it exists."""
    rows, cols = np.indices((8, 16)) + 0.5
    x, y = (18.0 - cols) / 2.0, (rows + 2.0) / 2.0
    inside = (x < 8) & (y < 4) & (cols < 12)
    return np.floor(y).astype(int), np.floor(x).astype(int), inside, x


def _hand_image():
    return np.zeros((4, 8, 3), np.uint8)


# Rows 0 to 6, hand-mapped through x' = 18 - 2x, y' = 2y - 2 and clipped to
# x' in [2, 12), y' in [0, 6): row 1 is half visible, row 3 is 0.5 px wide, row 6
# is 0.5 px tall, row 4 owns no mask pixel, and rows 0 and 5 tie on clipped area 8
# below row 2's 16 although row 5's mapped box [8, 4, 13, 6.5] is larger (64% visible).
_INSTANCE_BOXES = np.float32(
    [
        [6, 2, 7, 4],
        [2, 1, 4, 3],
        [3, 1, 5, 3],
        [7, 1, 7.25, 3],
        [5, 1, 6, 3],
        [2.5, 3, 5, 4.25],
        [7, 2.25, 8, 2.5],
    ]
)
_MAPPED_BOXES = np.float32(
    [
        [4, 2, 6, 6],
        [10, 0, 12, 4],
        [8, 0, 12, 4],
        [3.5, 0, 4, 4],
        [6, 0, 8, 4],
        [8, 4, 12, 6],
        [2, 2.5, 4, 3],
    ]
)


def _hand_instances():
    index_map = np.full((4, 8), -1, np.int16)
    index_map[2:4, 6] = 0
    index_map[3, 3] = 1
    index_map[1:3, 3:5] = 2
    index_map[1, 7] = 3
    index_map[3, 4:6] = 5
    index_map[2, 7] = 6
    boxes_3d = np.zeros((7, 10), np.float32)
    boxes_3d[:, 0] = np.arange(1, 8)
    boxes_3d[:, 1:6] = [0.5, 10.0, 4.0, 1.5, 2.0]
    boxes_3d[:, 6] = 1.0
    boxes_3d[2, 6:] = [_HALF, 0.0, _HALF, 0.0]
    return {
        "boxes": _INSTANCE_BOXES,
        "class_ids": np.int32([10, 10, 30, 20, 20, 20, 20]),
        "track_ids": np.int64([100, 101, 102, 103, 104, 105, 106]),
        "boxes_3d": boxes_3d,
        "mask_index_map": index_map,
    }


@pytest.mark.parametrize(
    ("policy", "capacity", "kept", "overflow"),
    [("keep_largest", 2, [0, 2], 1), ("error", 3, [0, 2, 5], 0)],
)
def test_instance_targets_follow_a_hand_computed_flipped_padded_crop(
    policy, capacity, kept, overflow
):
    record = _hand_record()
    view = SpatialView(record)
    assert (view.ax, view.bx, view.ay, view.by) == (-2.0, 18.0, 2.0, -2.0)
    family = InstanceTargetConfig(
        class_values=(10, 20, 30),
        max_instances=capacity,
        overflow_policy=policy,
        track_ids=True,
        masks=True,
        boxes_3d=True,
        min_visible_fraction=0.6,
    )
    sample = {"image": _hand_image(), "instances": _hand_instances()}
    out = replay_dense_geometry(sample, record, targets=(family,))["instances"]

    pad = capacity - len(kept)
    np.testing.assert_array_equal(
        out["boxes"], np.pad(_MAPPED_BOXES[kept], ((0, pad), (0, 0)))
    )
    class_ids = sample["instances"]["class_ids"][kept]
    np.testing.assert_array_equal(out["class_ids"], np.pad(class_ids, (0, pad)))
    np.testing.assert_array_equal(
        out["class_indices"], np.pad((class_ids // 10) - 1, (0, pad))
    )
    np.testing.assert_array_equal(out["valid_mask"], np.arange(capacity) < len(kept))
    assert int(out["num_instances"]) == len(kept)
    assert int(out["num_overflow"]) == overflow
    np.testing.assert_array_equal(
        out["track_ids"], np.pad(np.int64(kept) + 100, (0, pad))
    )
    # Mirroring negates the center x and maps the identity quaternion to a half
    # turn about y, while a quarter turn about y is its own mirror image.
    mirrored = sample["instances"]["boxes_3d"][kept].copy()
    mirrored[:, 0] *= -1
    mirrored[mirrored[:, 6] == 1.0, 6:] = [0.0, 0.0, 1.0, 0.0]
    np.testing.assert_allclose(
        out["boxes_3d"], np.pad(mirrored, ((0, pad), (0, 0))), atol=1e-6
    )

    rows, cols, inside, _ = _hand_source_pixels()
    renumber = {row: index for index, row in enumerate(kept)}
    source = sample["instances"]["mask_index_map"][
        np.clip(rows, 0, 3), np.clip(cols, 0, 7)
    ]
    expected = np.vectorize(lambda row: renumber.get(int(row), -1))(source)
    np.testing.assert_array_equal(out["mask_index_map"], np.where(inside, expected, -1))

    with pytest.raises(ValueError, match="3 instances exceed max_instances=2"):
        replay_dense_geometry(
            sample,
            record,
            targets=(family.replace(max_instances=2, overflow_policy="error"),),
        )


def test_depth_flow_and_camera_follow_a_hand_computed_flipped_padded_crop():
    record = _hand_record()
    depth = np.tile(np.arange(8, dtype=np.float32) + 1.5, (4, 1))
    invalid_depth = depth.copy()
    invalid_depth[1, 4], invalid_depth[1, 6] = np.nan, np.inf
    invalid_depth[2, 3], invalid_depth[3, 5] = 0.0, 50.0
    # min_depth is exclusive (column 3 holds 4.5) and max_depth inclusive.
    invalid_depth[2, 5] = 40.0
    flow = np.tile(np.float32([1.5, -2.0]), (4, 8, 1))
    # Either non-finite channel invalidates its pixel.
    flow[2, 4, 0], flow[1, 6, 1] = np.nan, np.inf
    intrinsics = np.float32([[10, 0.5, 4], [0, 12, 2], [0, 0, 1]])
    extrinsics = np.float32([[0, -1, 0, 3], [1, 0, 0, -1], [0, 0, 1, 2], [0, 0, 0, 1]])
    sample = {
        "image": _hand_image(),
        "depth": invalid_depth,
        "flow": flow,
        "camera": {"intrinsics": intrinsics, "extrinsics": extrinsics},
    }
    families = (
        DepthTargetConfig(min_depth=4.5, max_depth=40.0),
        FlowTargetConfig(),
        CameraTargetConfig(extrinsics=True),
    )
    out = replay_dense_geometry(sample, record, targets=families)

    rows, cols, inside, x = _hand_source_pixels()
    rows, cols = np.clip(rows, 0, 3), np.clip(cols, 0, 7)
    depth_valid = (
        inside & (invalid_depth[rows, cols] > 4.5) & (invalid_depth[rows, cols] <= 40)
    )
    np.testing.assert_array_equal(out["depth"]["valid_mask"], depth_valid)
    np.testing.assert_array_equal(
        out["depth"]["map"], np.where(depth_valid, invalid_depth[rows, cols], 0.0)
    )
    flow_valid = inside & ~((rows == 2) & (cols == 4)) & ~((rows == 1) & (cols == 6))
    np.testing.assert_array_equal(out["flow"]["valid_mask"], flow_valid)
    # Displacements scale by (ax, ay) = (-2, 2).
    np.testing.assert_array_equal(
        out["flow"]["map"], np.where(flow_valid[..., None], [-3.0, -4.0], 0.0)
    )

    camera = out["camera"]
    np.testing.assert_array_equal(
        camera["intrinsics"], [[20, -1, 10], [0, 24, 2], [0, 0, 1]]
    )
    np.testing.assert_array_equal(camera["extrinsics"], extrinsics * [-1, 1, 1, 1])
    # (1, 0.5, 4) projects to (6.5625, 3.5), mapped to (4.875, 5); its x-mirrored
    # point lands there through the replayed intrinsics.
    projected = camera["intrinsics"] @ np.float32([-1.0, 0.5, 4.0])
    np.testing.assert_allclose(projected[:2] / projected[2], [4.875, 5.0])

    # Bilinear depth reproduces the linear ramp depth(x) = x + 1 wherever the
    # source position needs no border clamping, and bilinear flow the same ramp
    # in dx scaled by ax = -2. Without max_depth, +inf at source (2, 5) still
    # invalidates every output that weights it: source positions
    # (x - 0.5, y - 0.5) within one pixel of that tap.
    ramp = depth.copy()
    ramp[2, 5] = np.inf
    ramp_flow = np.stack([ramp, np.full_like(ramp, -2.0)], axis=-1)
    bilinear = replay_dense_geometry(
        sample | {"depth": ramp, "flow": ramp_flow},
        record,
        targets=(
            DepthTargetConfig(interpolation="bilinear"),
            FlowTargetConfig(interpolation="bilinear"),
        ),
    )
    y = (np.arange(8)[:, None] + 2.5) / 2.0
    ramp_valid = inside & ~((np.abs(x - 5.5) < 1) & (np.abs(y - 2.5) < 1))
    interior = ramp_valid & (x >= 0.5) & (x <= 7.5)
    for name, ramp_values in (
        ("depth", x[interior] + 1.0),
        (
            "flow",
            np.stack(
                [-2.0 * (x[interior] + 1.0), np.full_like(x[interior], -4.0)], axis=-1
            ),
        ),
    ):
        np.testing.assert_array_equal(bilinear[name]["valid_mask"], ramp_valid)
        assert np.all(bilinear[name]["map"][~ramp_valid] == 0.0)
        np.testing.assert_allclose(
            bilinear[name]["map"][interior], ramp_values, atol=1e-5
        )


def _all_families_spec(**overrides):
    return VisionDenseSpec(
        geometry=DenseGeometryConfig(
            train_crop_size=8,
            train_resize_range=(8, 12),
            eval_long_side=18,
            eval_upscale=True,
            patch_size=4,
        ),
        semantic=SemanticTargetConfig(class_values=(1, 2)),
        panoptic=PanopticTargetConfig(
            class_values=(1, 2), thing_class_values=(2,), max_segments=4
        ),
        instances=InstanceTargetConfig(
            class_values=(0, 1),
            max_instances=3,
            track_ids=True,
            masks=True,
            boxes_3d=True,
        ),
        depth=DepthTargetConfig(max_depth=40.0, interpolation="bilinear"),
        flow=FlowTargetConfig(),
        camera=CameraTargetConfig(extrinsics=True),
        uncertainty=UncertaintyTargetConfig(levels=(0, 1)),
        eval_canvas=(12, 20),
        **overrides,
    )


_INTRINSICS = np.float32([[10, 0, 6], [0, 10, 4], [0, 0, 1]])
_EXTRINSICS = np.float32([[1, 0, 0, 2], [0, 1, 0, -1], [0, 0, 1, 3], [0, 0, 0, 1]])
_FLOW = np.float32([1.5, -2.0])


def _boxes_3d(index):
    angle = 0.3 * index + 0.2
    quaternion = [math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0]
    return np.float32(
        [[1, 0.5, 8, 4, 1.5, 2, *quaternion], [-2, 0.5, 12, 4, 1.5, 2, *quaternion]]
    )


_EMPTY_INSTANCES_RECORD = 1


def _record(index, height, width):
    rng = np.random.default_rng(index)
    semantic = np.ones((height, width), np.uint8)
    semantic[:, width // 2 :] = 2
    semantic[:, -1] = 255
    panoptic = np.ones((height, width), np.int64)
    panoptic[1:4, 2:6] = 7
    instance_map = np.full((height, width), -1, np.int16)
    instances = {
        "boxes": np.float32([[2, 1, 6, 4], [5, 4, 7, 7]]),
        "class_ids": np.int32([0, 1]),
        "track_ids": np.int64([10 * index, 10 * index + 1]),
        "boxes_3d": _boxes_3d(index),
        "mask_index_map": instance_map,
    }
    if index == _EMPTY_INSTANCES_RECORD:
        # Frames without objects arrive as empty sequences, batched beside full ones.
        instances |= {"boxes": [], "class_ids": [], "track_ids": [], "boxes_3d": []}
    else:
        instance_map[1:4, 2:6] = 0
        instance_map[4:7, 5:7] = 1
    return {
        "image": rng.integers(0, 256, (height, width, 3), dtype=np.uint8),
        "mask": semantic,
        "panoptic_mask": panoptic,
        "segments": {
            "segment_ids": np.int64([1, 7]),
            "category_ids": np.int32([1, 2]),
            "is_crowd": np.zeros(2, np.bool_),
            "valid_mask": np.ones(2, np.bool_),
        },
        "instances": instances,
        "depth": 5.0 + np.indices((height, width)).sum(axis=0, dtype=np.float32),
        "flow": np.tile(_FLOW, (height, width, 1)),
        "camera": {"intrinsics": _INTRINSICS, "extrinsics": _EXTRINSICS},
        "metadata": {
            "example_id": f"rec-{index}",
            "record": np.int32(index),
            "height": np.int32(height),
            "width": np.int32(width),
        },
    }


def _source(shapes, name):
    records = tuple(_record(i, h, w) for i, (h, w) in enumerate(shapes))
    return InMemoryRecordSource(records=records, name=name)


def _row(tree, index):
    return {key: np.asarray(value)[index] for key, value in tree.items()}


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_all_families_batch_expand_and_restore_through_iter_ready(mode):
    import jax

    from xylax.vision.device import ExpandTargetIndexMapOp

    spec = _all_families_spec()
    plan = spec.compile(mode)
    assert [
        (op.targets_key, op.index_map_key, op.max_targets)
        for op in plan.device.ops
        if isinstance(op, ExpandTargetIndexMapOp)
    ] == [
        ("semantic", "target_index_map", 2),
        ("panoptic", "target_index_map", 4),
        ("instances", "mask_index_map", 3),
    ]
    bundle = xylax.load(
        _source(((8, 12),) * 3, f"all-families-{mode}"),
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2, mode=mode, seed=5, num_workers=0, drop_remainder=False
        ),
        topology=TopologySpec(),
    )
    with bundle.iter_host() as it:
        host_batches = list(it)
    with bundle.iter_ready() as it:
        ready_batches = list(it)
    assert len(host_batches) == len(ready_batches) == 2

    for host, ready in zip(host_batches, ready_batches, strict=True):
        assert_matches_schema(host, bundle.host_schema)
        assert_matches_schema(
            ready, bundle.device_schema, jax.dtypes.canonicalize_dtype
        )
        instances = _row(ready["instances"], slice(None))
        np.testing.assert_array_equal(
            instances["masks"],
            instances["mask_index_map"][:, None] == np.arange(3)[None, :, None, None],
        )
        for b, valid_row in enumerate(np.asarray(ready["padding_mask"])):
            if not valid_row:
                for family, leaf in (
                    ("semantic", "target_valid_mask"),
                    ("panoptic", "target_valid_mask"),
                    ("instances", "valid_mask"),
                    ("depth", "valid_mask"),
                    ("flow", "valid_mask"),
                ):
                    assert not np.asarray(ready[family][leaf])[b].any(), family
                for family, leaf in (
                    ("semantic", "target_index_map"),
                    ("panoptic", "target_index_map"),
                    ("instances", "mask_index_map"),
                ):
                    assert np.all(np.asarray(ready[family][leaf])[b] == -1), family
                    assert not np.asarray(ready[family]["masks"])[b].any(), family
                continue
            np.testing.assert_array_equal(
                instances["mask_index_map"][b],
                np.asarray(host["instances"]["mask_index_map"])[b],
            )
            record = _row(ready["geometry"], b)
            index = int(np.asarray(ready["metadata"]["record"])[b])
            source = _record(index, 8, 12)
            count = int(instances["num_instances"][b])
            rows = instances["track_ids"][b, :count] - 10 * index
            original = np.reshape(source["instances"]["boxes"], (-1, 4))[rows]
            restored = restore_boxes(instances["boxes"][b, :count], record)
            if mode == "eval":
                np.testing.assert_allclose(restored, original, atol=1e-5)
            else:
                # Training boxes are clipped to the crop, so they restore inside
                # their original box.
                assert np.all(restored[:, :2] >= original[:, :2] - 1e-5)
                assert np.all(restored[:, 2:] <= original[:, 2:] + 1e-5)
            np.testing.assert_allclose(
                restore_boxes_3d(instances["boxes_3d"][b, :count], record),
                np.reshape(source["instances"]["boxes_3d"], (-1, 10))[rows],
                atol=1e-6,
            )
            camera = _row(ready["camera"], b)
            np.testing.assert_allclose(
                restore_intrinsics(camera["intrinsics"], record), _INTRINSICS, atol=1e-5
            )
            sign = -1.0 if bool(record["horizontal_flip"]) else 1.0
            np.testing.assert_array_equal(
                camera["extrinsics"] * [sign, 1, 1, 1], _EXTRINSICS
            )
            if mode == "eval":
                np.testing.assert_allclose(
                    restore_flow(
                        np.asarray(ready["flow"]["map"])[b],
                        record,
                        from_model_input=True,
                    ),
                    np.broadcast_to(_FLOW, (8, 12, 2)),
                    atol=1e-5,
                )


@pytest.mark.parametrize("expand", [True, False], ids=["masks", "no-masks"])
def test_device_masks_leaves_follow_the_families_that_request_them(expand):
    from xylax.vision.device import ExpandTargetIndexMapOp

    spec = _all_families_spec()
    spec = spec.replace(
        semantic=dataclasses.replace(spec.semantic, expand_masks=expand),
        panoptic=dataclasses.replace(spec.panoptic, emit_targets=expand),
        instances=dataclasses.replace(spec.instances, masks=expand),
    )
    # One slot per semantic class, per panoptic segment (max_targets defaults to
    # max_segments), and per instance row.
    capacities = {"semantic": 2, "panoptic": 4, "instances": 3} if expand else {}
    plan = spec.compile("eval")
    height, width = spec.eval_canvas
    for name in ("semantic", "panoptic", "instances", "depth", "flow", "camera"):
        assert "masks" not in plan.host_schema[name].fields, name
        masks = plan.device_schema[name].fields.get("masks")
        if name in capacities:
            assert masks.shape == (None, capacities[name], height, width), name
            assert masks.dtype == "bool", name
        else:
            assert masks is None, name
    expanded = {
        op.targets_key: op.max_targets
        for op in plan.device.ops
        if isinstance(op, ExpandTargetIndexMapOp)
    }
    assert expanded == capacities


def test_all_families_bucketed_eval_and_descriptors_are_keyed_by_family():
    spec = _all_families_spec()
    buckets = jv.load_bucketed_eval(
        _source(((8, 12), (12, 8), (8, 12)), "all-families-buckets"),
        spec,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
        buckets=[(12, 20), (20, 12)],
        topology=TopologySpec(),
    )
    assert [canvas for canvas, _ in buckets] == [(12, 20), (20, 12)]
    for (height, width), bundle in buckets:
        with bundle.iter_host() as it:
            for batch in it:
                assert_matches_schema(batch, bundle.host_schema)
                assert batch["depth"]["map"].shape == (2, height, width)
                assert batch["flow"]["map"].shape == (2, height, width, 2)
                assert batch["instances"]["mask_index_map"].shape == (2, height, width)

    names = [
        "semantic",
        "panoptic",
        "instances",
        "depth",
        "flow",
        "camera",
        "uncertainty",
    ]
    assert [family.name for family in spec.target_families] == names
    # Every family-typed spec field is a configured family, so none is ignored.
    hints = get_type_hints(VisionDenseSpec)
    assert [
        field.name
        for field in dataclasses.fields(VisionDenseSpec)
        if any(hasattr(arg, "index_map") for arg in get_args(hints[field.name]))
    ] == names
    for op in (
        ValidateDenseSample(targets=spec.target_families),
        DenseGeometryTransform(spec.geometry, targets=spec.target_families),
    ):
        assert list(op.to_dict()["targets"]) == names
    rebuilt = VisionDenseSpec.from_json(spec.to_json())
    assert rebuilt == spec
    assert (
        VisionDenseSpec(
            geometry=spec.geometry.to_dict(),  # type: ignore[arg-type]
            **{name: getattr(spec, name).to_dict() for name in names},  # type: ignore[arg-type]
            eval_canvas=(12, 20),
        )
        == spec
    )
    assert preprocessed_plan_json(rebuilt) == preprocessed_plan_json(spec)
    for name, change in (
        ("instances", {"min_box_size": 2.0}),
        ("depth", {"max_depth": 30.0}),
        ("flow", {"interpolation": "bilinear"}),
        ("camera", {"extrinsics": False}),
    ):
        changed = spec.replace(**{name: getattr(spec, name).replace(**change)})
        assert preprocessed_plan_json(changed) != preprocessed_plan_json(spec), name


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_each_family_prepares_each_sample_once_per_pass(mode, monkeypatch):
    spec = _all_families_spec()
    calls: Counter[str] = Counter()
    for family in spec.target_families:
        config = type(family)

        def counting_prepare(self, sample, image_hw, _prepare=config.prepare):
            calls[self.name] += 1
            return _prepare(self, sample, image_hw)

        monkeypatch.setattr(config, "prepare", counting_prepare)
    shapes = ((8, 12), (12, 8), (8, 12))
    bundle = xylax.load(
        _source(shapes, f"prepare-once-{mode}"),
        spec,
        loader_options=LoaderOptions(
            global_batch_size=3, mode=mode, seed=5, num_workers=0
        ),
        topology=TopologySpec(),
    )
    with bundle.iter_host() as it:
        assert len(list(it)) == 1
    assert calls == {family.name: len(shapes) for family in spec.target_families}


def test_instance_overflow_error_names_the_example_through_the_loader():
    bundle = xylax.load(
        _source(((8, 12),), "instance-overflow"),
        VisionDenseSpec(
            geometry=_all_families_spec().geometry,
            instances=InstanceTargetConfig(class_values=(0, 1), max_instances=1),
        ),
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
        topology=TopologySpec(),
    )
    with pytest.raises(Exception, match=r"'rec-0'.*2 instances exceed max_instances=1"):
        with bundle.iter_host() as it:
            list(it)


_TRACKED = InstanceTargetConfig(class_values=(0, 1), track_ids=True)


def _without_track_ids(sample):
    instances = {k: v for k, v in sample["instances"].items() if k != "track_ids"}
    return sample | {"instances": instances}


def _replay_over_semantic(sample):
    record = sample_dense_geometry(
        (8, 12), _all_families_spec().geometry, is_training=False
    )
    replay_dense_geometry(
        sample | {"semantic": 1},
        record,
        targets=(SemanticTargetConfig(class_values=(1, 2)),),
    )


@pytest.mark.parametrize(
    ("fail", "match"),
    [
        pytest.param(
            lambda s: validate_dense_sample(
                s | {"depth": None}, (DepthTargetConfig(),)
            ),
            "'depth' target family requires sample input 'depth'",
            id="missing-input",
        ),
        pytest.param(
            lambda s: validate_dense_sample(s, (_TRACKED.replace(class_values=(0,)),)),
            "instance class id 1 is not in class_values",
            id="undeclared-class",
        ),
        pytest.param(
            lambda s: validate_dense_sample(_without_track_ids(s), (_TRACKED,)),
            "instances.track_ids is required",
            id="missing-track-ids",
        ),
        pytest.param(
            lambda s: validate_dense_sample(
                s | {"instances": s["instances"] | {"trackids": [1, 2]}}, (_TRACKED,)
            ),
            "unsupported fields",
            id="unsupported-field",
        ),
        pytest.param(
            _replay_over_semantic,
            "'semantic' would be overwritten",
            id="overwritten-output",
        ),
    ],
)
def test_family_inputs_and_outputs_fail_loudly(fail, match):
    with pytest.raises(ValueError, match=match):
        fail(_record(0, 8, 12))
