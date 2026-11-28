"""Tests for host panoptic instances, crowd validity, geometry, and compact targets."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from justdata.core._inventory_v2 import (
    InventoryRecord,
    InventorySource,
    admit_inventory,
    open_inventory,
)
from justdata.core.protocols import ArraySpec, BatchSchema
from justdata.vision.host.geometry import (
    DenseGeometryConfig,
    PanopticGeometryConfig,
    PanopticGeometryTransform,
    ValidatePanopticSample,
    replay_dense_geometry,
    replay_panoptic_geometry,
    restore_dense_scores,
    sample_dense_geometry,
    sample_panoptic_geometry,
)
from justdata.vision.host.panoptic_targets import (
    PanopticTargetsTransform,
    decode_panoptic_rgb,
    panoptic_map_to_semantic,
    panoptic_map_to_targets,
    validate_panoptic_sample,
    with_panoptic_targets,
)
from justdata.vision.host.semantic_targets import expand_target_index_map

CONFIG = dict(
    class_values=(1, 3, 5, 11),
    thing_class_values=(11,),
    void_value=0,
    max_segments=6,
)
CROWDED = dict(class_values=(1, 11, 12), thing_class_values=(11, 12), void_value=0)


def _sample(*, crowd=False):
    mask = np.array(
        [
            [1, 3, 5, 11, 16777217],
            [1, 3, 5, 11, 16777217],
            [1, 3, 5, 0, 1],
            [1, 3, 5, 0, 1],
        ],
        dtype=np.int64,
    )
    segments = {
        "segment_ids": np.array([16777217, 5, 11, 3, 1], dtype=np.int64),
        "category_ids": np.array([11, 5, 11, 3, 1], dtype=np.int32),
        "is_crowd": np.array([crowd, False, False, False, False], dtype=bool),
        "valid_mask": np.array([True] * 5, dtype=bool),
    }
    return {
        "image": np.zeros((4, 5, 3), dtype=np.uint8),
        "panoptic_mask": mask,
        "segments": segments,
    }


def _crowded():
    mask = np.ones((6, 10), np.int64)
    for row, segment in enumerate((101, 102, 103, 104)):
        mask[row, : 10 - row] = segment
    mask[5, 9] = 201
    segments = {
        "segment_ids": np.array([1, 101, 102, 103, 104, 201], dtype=np.int64),
        "category_ids": np.array([1, 11, 11, 11, 11, 12], dtype=np.int32),
        "is_crowd": np.zeros((6,), dtype=bool),
        "valid_mask": np.ones((6,), dtype=bool),
    }
    return mask, segments


def _crowded_targets(max_segments, overflow_policy):
    mask, segments = _crowded()
    return panoptic_map_to_targets(
        mask,
        segments,
        max_segments=max_segments,
        pixel_valid_mask=np.ones((6, 10), bool),
        overflow_policy=overflow_policy,
        **CROWDED,
    )


def test_rgb_decode_and_distinct_same_class_instances():
    rgb = np.array([[[11, 0, 0], [1, 0, 1]]], dtype=np.uint8)
    decoded = decode_panoptic_rgb(rgb)
    assert decoded.dtype == np.int64
    np.testing.assert_array_equal(decoded, [[11, 65537]])

    sample = validate_panoptic_sample(_sample(), **CONFIG)
    record = sample_panoptic_geometry(
        [4, 5],
        PanopticGeometryConfig(eval_long_side=5, patch_size=1),
        void_value=0,
        is_training=False,
    )
    view = replay_panoptic_geometry(sample, record, **CONFIG)
    targets = panoptic_map_to_targets(
        view["panoptic_mask"],
        view["segments"],
        pixel_valid_mask=view["pixel_valid_mask"],
        **CONFIG,
    )
    assert "masks" not in targets
    assert targets["target_index_map"].dtype == np.int16
    assert int(targets["num_targets"]) == 5
    np.testing.assert_array_equal(targets["class_ids"][:5], [1, 3, 5, 11, 11])
    np.testing.assert_array_equal(targets["segment_ids"][3:5], [11, 16777217])
    masks = expand_target_index_map(targets["target_index_map"], 6)
    assert np.logical_and(masks[3], masks[4]).sum() == 0
    assert int(view["segments"]["area"][0]) == 6
    np.testing.assert_array_equal(view["segments"]["bbox"][0], [0, 0, 5, 4])
    restored = restore_dense_scores(
        np.ones((4, 5, 2), np.float32), record, from_model_input=True
    )
    assert restored.shape == (4, 5, 2)


def test_geometry_records_reject_the_wrong_label_contract():
    sample = _sample()
    panoptic_record = sample_panoptic_geometry(
        [4, 5],
        PanopticGeometryConfig(eval_long_side=5, patch_size=1),
        void_value=0,
        is_training=False,
    )
    semantic_record = sample_dense_geometry(
        [4, 5],
        DenseGeometryConfig(class_values=(1,), eval_long_side=5, patch_size=1),
        is_training=False,
    )
    with pytest.raises(ValueError, match="semantic geometry requires"):
        replay_dense_geometry({"image": sample["image"]}, panoptic_record)
    with pytest.raises(ValueError, match="panoptic geometry must not"):
        replay_panoptic_geometry(sample, semantic_record, **CONFIG)
    with pytest.raises(ValueError, match="void value mismatch"):
        replay_panoptic_geometry(
            sample,
            panoptic_record | {"mask_fill_value": np.asarray(1, dtype=np.int64)},
            **CONFIG,
        )
    with pytest.raises(ValueError, match="unsupported geometry version"):
        replay_panoptic_geometry(
            sample,
            panoptic_record | {"version": np.asarray(3, dtype=np.int32)},
            **CONFIG,
        )


def test_crop_removes_instance_and_preserves_remaining_ids():
    sample = validate_panoptic_sample(_sample(), **CONFIG)
    geometry = PanopticGeometryConfig(
        train_crop_size=4,
        train_resize_range=(4, 4),
        horizontal_flip_probability=0.0,
        patch_size=1,
    )
    record = sample_panoptic_geometry(
        [4, 5], geometry, void_value=0, is_training=True, seed=[4, 5]
    )
    record["crop_box"] = np.array([0, 0, 4, 4], dtype=np.int32)
    view = replay_panoptic_geometry(sample, record, **CONFIG)
    np.testing.assert_array_equal(
        view["segments"]["segment_ids"][view["segments"]["valid_mask"]],
        [1, 3, 5, 11],
    )
    assert int(view["segments"]["area"][3]) == 2
    np.testing.assert_array_equal(view["segments"]["bbox"][3], [3, 0, 1, 2])


def test_panoptic_replay_carries_categorical_fields_and_commutes_with_projection():
    sample = validate_panoptic_sample(_sample(), **CONFIG)
    projection = dict(semantic_values=(0, 1, 2, 0), **CONFIG)
    semantic = panoptic_map_to_semantic(
        sample["panoptic_mask"], sample["segments"], **projection
    )
    spatial = dict(train_crop_size=4, train_resize_range=(6, 6), patch_size=1)
    for seed in range(4):
        panoptic_record = sample_panoptic_geometry(
            [4, 5],
            PanopticGeometryConfig(**spatial),
            void_value=0,
            is_training=True,
            seed=[seed, 1],
        )
        view = replay_panoptic_geometry(
            sample | {"semantic": semantic},
            panoptic_record,
            categorical_fields={"semantic": 255},
            **CONFIG,
        )
        dense = replay_dense_geometry(
            {"image": sample["image"], "mask": semantic},
            sample_dense_geometry(
                [4, 5],
                DenseGeometryConfig(class_values=(0, 1, 2), **spatial),
                is_training=True,
                seed=[seed, 1],
            ),
        )
        np.testing.assert_array_equal(view["semantic"], dense["mask"])
        np.testing.assert_array_equal(
            panoptic_map_to_semantic(
                view["panoptic_mask"], view["segments"], **projection
            ),
            dense["mask"],
        )


def test_crowd_excluded_from_panoptic_supervision_but_semantic_projection_keeps_it():
    sample = validate_panoptic_sample(_sample(crowd=True), **CONFIG)
    geometry = PanopticGeometryConfig(eval_long_side=5, patch_size=1)
    record = sample_panoptic_geometry([4, 5], geometry, void_value=0, is_training=False)
    view = replay_panoptic_geometry(sample, record, **CONFIG)
    assert not view["pixel_valid_mask"][:, 4].all()
    targets = panoptic_map_to_targets(
        view["panoptic_mask"],
        view["segments"],
        pixel_valid_mask=view["pixel_valid_mask"],
        **CONFIG,
    )
    assert int(targets["num_targets"]) == 4
    assert 16777217 not in targets["segment_ids"]
    projected = panoptic_map_to_semantic(
        sample["panoptic_mask"],
        sample["segments"],
        semantic_values=(0, 1, 2, 0),
        **CONFIG,
    )
    assert int(projected[0, 4]) == 0
    excluded = panoptic_map_to_semantic(
        sample["panoptic_mask"],
        sample["segments"],
        semantic_values=(0, 1, 2, 0),
        include_crowd=False,
        **CONFIG,
    )
    assert int(excluded[0, 4]) == 255


def test_direct_targets_enforce_crowd_and_void_even_with_full_input_validity():
    sample = validate_panoptic_sample(_sample(crowd=True), **CONFIG)
    targets = panoptic_map_to_targets(
        sample["panoptic_mask"],
        sample["segments"],
        pixel_valid_mask=np.ones((4, 5), bool),
        **CONFIG,
    )
    assert int(targets["num_targets"]) == 4
    assert not bool(targets["pixel_valid_mask"][0, 4])
    assert not bool(targets["pixel_valid_mask"][2, 3])
    assert int(targets["target_index_map"][0, 4]) == -1
    assert int(targets["target_index_map"][2, 3]) == -1
    assert 16777217 not in targets["segment_ids"]


@pytest.mark.parametrize("policy", ["exclude_supervision", "merge_by_category"])
def test_overflow_policies_leave_views_within_capacity_unchanged(policy):
    expected = _crowded_targets(6, "error")
    result = _crowded_targets(6, policy)
    assert result.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(result[key], expected[key])
    assert int(result["num_overflow_things"]) == 0
    with pytest.raises(ValueError, match="panoptic target capacity exceeded"):
        _crowded_targets(5, "error")


def test_excluding_overflow_keeps_the_largest_things_and_drops_the_rest_from_validity():
    targets = _crowded_targets(5, "exclude_supervision")
    assert int(targets["num_targets"]) == 5
    np.testing.assert_array_equal(targets["segment_ids"], [0, 101, 102, 103, 104])
    assert int(targets["num_overflow_things"]) == 1
    valid = targets["pixel_valid_mask"]
    assert not valid[5, 9]
    assert int(targets["target_index_map"][5, 9]) == -1
    assert valid.sum() == 59


def test_merging_overflow_keeps_the_most_instances_and_every_class_mask():
    mask, segments = _crowded()
    targets = _crowded_targets(5, "merge_by_category")
    assert int(targets["num_targets"]) == 5
    np.testing.assert_array_equal(targets["class_ids"], [1, 11, 11, 12, 11])
    np.testing.assert_array_equal(targets["segment_ids"], [0, 101, 102, 201, 0])
    np.testing.assert_array_equal(targets["is_thing"], [False, True, True, True, False])
    assert int(targets["num_overflow_things"]) == 2
    masks = expand_target_index_map(targets["target_index_map"], 5)
    np.testing.assert_array_equal(masks[4], np.isin(mask, [103, 104]))
    assert targets["pixel_valid_mask"].all()
    semantic = panoptic_map_to_semantic(
        mask, segments, semantic_values=(1, 11, 12), max_segments=6, **CROWDED
    )
    for value in (1, 11, 12):
        of_class = targets["class_ids"] == value
        np.testing.assert_array_equal(masks[of_class].any(axis=0), semantic == value)
    with pytest.raises(ValueError, match="panoptic target capacity exceeded"):
        _crowded_targets(2, "merge_by_category")


def test_target_capacity_ignores_crowd_rows_and_ties_keep_the_lower_segment_id():
    capacity = CONFIG | {"max_segments": 4}
    crowd = validate_panoptic_sample(_sample(crowd=True), **CONFIG)
    targets = panoptic_map_to_targets(
        crowd["panoptic_mask"],
        crowd["segments"],
        pixel_valid_mask=np.ones((4, 5), bool),
        **capacity,
    )
    assert int(targets["num_targets"]) == 4

    sample = validate_panoptic_sample(_sample(), **CONFIG)
    targets = panoptic_map_to_targets(
        sample["panoptic_mask"],
        sample["segments"],
        pixel_valid_mask=np.ones((4, 5), bool),
        overflow_policy="exclude_supervision",
        **capacity,
    )
    np.testing.assert_array_equal(targets["segment_ids"], [0, 0, 0, 11])
    assert not targets["pixel_valid_mask"][:2, 4].any()
    with pytest.raises(ValueError, match="overflow_policy"):
        panoptic_map_to_targets(
            sample["panoptic_mask"],
            sample["segments"],
            pixel_valid_mask=np.ones((4, 5), bool),
            overflow_policy="drop",  # type: ignore[arg-type]
            **capacity,
        )


@pytest.mark.parametrize("mode", ["all_void", "all_crowd", "stuff_only"])
def test_supervision_state(mode):
    original = _sample(crowd=True)
    if mode == "all_void":
        original["panoptic_mask"] = np.zeros((4, 5), np.int64)
        original["segments"] = {
            "segment_ids": np.array([], np.int64),
            "category_ids": np.array([], np.int32),
            "is_crowd": np.array([], bool),
            "valid_mask": np.array([], bool),
        }
    elif mode == "all_crowd":
        original["panoptic_mask"] = np.full((4, 5), 11, np.int64)
        original["segments"] = {
            "segment_ids": np.array([11], np.int64),
            "category_ids": np.array([11], np.int32),
            "is_crowd": np.array([True], bool),
            "valid_mask": np.array([True], bool),
        }
    else:
        original["panoptic_mask"] = np.full((4, 5), 3, np.int64)
        original["segments"] = {
            "segment_ids": np.array([3], np.int64),
            "category_ids": np.array([3], np.int32),
            "is_crowd": np.array([False], bool),
            "valid_mask": np.array([True], bool),
        }
    geo_tx = PanopticGeometryTransform(
        PanopticGeometryConfig(eval_long_side=5, patch_size=1),
        is_training=False,
        fixed_eval_canvas=False,
        **CONFIG,
    )
    target_tx = PanopticTargetsTransform(**CONFIG)
    result = target_tx(geo_tx(original, None), None)
    targets = result["targets"]
    expected = int(mode == "stuff_only")
    assert int(targets["num_targets"]) == expected
    assert bool(targets["supervision_valid"]) == bool(expected)


@pytest.mark.parametrize("problem", ["missing", "duplicate", "category", "capacity"])
def test_invalid_annotations_are_rejected(problem):
    sample = _sample()
    segments = dict(sample["segments"])
    if problem == "missing":
        sample["panoptic_mask"] = sample["panoptic_mask"].copy()
        sample["panoptic_mask"][0, 0] = 99
    elif problem == "duplicate":
        segments["segment_ids"] = np.array([11, 5, 11, 3, 1], np.int64)
    elif problem == "category":
        segments["category_ids"] = np.array([12, 5, 11, 3, 1], np.int32)
    else:
        segments["segment_ids"] = np.concatenate([segments["segment_ids"], [25, 26]])
        segments["category_ids"] = np.concatenate(
            [segments["category_ids"], np.array([11, 11], np.int32)]
        )
        segments["is_crowd"] = np.concatenate([segments["is_crowd"], [False, False]])
        segments["valid_mask"] = np.concatenate([segments["valid_mask"], [True, True]])
    sample["segments"] = segments
    with pytest.raises(ValueError):
        validate_panoptic_sample(sample, **CONFIG)


def test_panoptic_transforms_picklable_and_inventory_roundtrip(tmp_path):
    def reader(_payloads, metadata):
        return _sample(crowd=bool(metadata["index"] % 2))

    schema = BatchSchema(
        {
            "image": ArraySpec((4, 5, 3), "uint8"),
            "panoptic_mask": ArraySpec((4, 5), "int64"),
            "segments": BatchSchema(
                {
                    "segment_ids": ArraySpec((5,), "int64"),
                    "category_ids": ArraySpec((5,), "int32"),
                    "is_crowd": ArraySpec((5,), "bool"),
                    "valid_mask": ArraySpec((5,), "bool"),
                }
            ),
        }
    )
    admitted = admit_inventory(
        {
            "local": InventorySource(
                {
                    "train": [
                        InventoryRecord(f"sample-{index}", metadata={"index": index})
                        for index in range(3)
                    ]
                },
                reader,
            )
        },
        {"local": ["train"]},
        inventory_id="panoptic-fixture",
        snapshot_dir=tmp_path / "snapshot",
        output_signature=schema,
    )
    reopened = open_inventory(admitted.path)

    val_tx = pickle.loads(
        pickle.dumps(ValidatePanopticSample(keep_original_annotations=True, **CONFIG))
    )
    geo_tx = pickle.loads(
        pickle.dumps(
            PanopticGeometryTransform(
                PanopticGeometryConfig(
                    train_crop_size=4,
                    train_resize_range=(4, 4),
                    horizontal_flip_probability=0.0,
                    eval_long_side=8,
                    eval_canvas=(8, 8),
                    patch_size=4,
                ),
                is_training=False,
                **CONFIG,
            )
        )
    )
    target_tx = pickle.loads(
        pickle.dumps(
            PanopticTargetsTransform(
                class_values=CONFIG["class_values"],
                thing_class_values=CONFIG["thing_class_values"],
                void_value=CONFIG["void_value"],
                max_segments=4,
                overflow_policy="exclude_supervision",
            )
        )
    )
    assert geo_tx.output_size == (8, 8)
    for idx in range(len(reopened)):
        rec = val_tx(reopened[idx], None)
        assert "original_panoptic_mask" in rec
        view = target_tx(geo_tx(rec, None), None)
        assert view["image"].shape == (8, 8, 3)
        assert view["targets"]["target_index_map"].shape == (8, 8)
        assert int(view["targets"]["num_targets"]) == 4
        assert int(view["targets"]["num_overflow_things"]) == (0 if idx % 2 else 1)

    with pytest.raises(ValueError, match="already contains targets"):
        with_panoptic_targets(view, **CONFIG)
    reopened.close()
    admitted.close()
