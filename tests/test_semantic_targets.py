"""Tests for host compact semantic target encoding and Arrow inventory transport."""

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
    DenseGeometryTransform,
    replay_dense_geometry,
    sample_dense_geometry,
)
from justdata.vision.host.semantic_targets import (
    SemanticTargetsTransform,
    expand_target_index_map,
    semantic_map_to_targets,
    with_semantic_targets,
)


def _inventory(tmp_path):
    masks = (
        np.array([[0, 255, 2, 0], [2, 1, 0, 1]], dtype=np.int32),
        np.array([[255, 255, 255, 255], [255, 255, 255, 255]], dtype=np.int32),
        np.array([[0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int32),
    )

    def reader(_payloads, metadata):
        index = metadata["index"]
        return {
            "image": np.full((2, 4, 3), index * 30, dtype=np.uint8),
            "mask": masks[index],
            "annotation_valid_mask": np.array(
                [[True, True, True, True], [True, True, index != 0, True]], dtype=bool
            ),
            "metadata": {"instance_ref": np.int32(index + 10)},
        }

    schema = BatchSchema(
        {
            "image": ArraySpec((2, 4, 3), "uint8"),
            "mask": ArraySpec((2, 4), "int32"),
            "annotation_valid_mask": ArraySpec((2, 4), "bool"),
            "metadata": BatchSchema({"instance_ref": ArraySpec((), "int32")}),
        }
    )
    return admit_inventory(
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
        inventory_id="semantic-target-fixture",
        snapshot_dir=tmp_path / "snapshot",
        output_signature=schema,
    )


def test_compact_slots_round_trip_noncontiguous_classes_and_disconnected_pixels():
    labels = np.array(
        [[20, 255, 10, 20], [10, 20, 255, 10], [20, 20, 20, 20]],
        np.int32,
    )
    available = np.ones(labels.shape, bool)
    available[2, 2] = False
    result = semantic_map_to_targets(
        labels,
        class_values=(20, 10, 30),
        ignore_value=255,
        pixel_valid_mask=available,
    )
    assert "masks" not in result
    assert result["target_index_map"].dtype == np.int16
    assert result["target_index_map"].shape == labels.shape
    np.testing.assert_array_equal(result["class_ids"], [20, 10, 30])
    np.testing.assert_array_equal(result["class_indices"], [0, 1, 2])
    np.testing.assert_array_equal(result["target_valid_mask"], [True, True, False])
    assert int(result["num_targets"]) == 2
    assert bool(result["supervision_valid"])

    valid = available & (labels != 255)
    np.testing.assert_array_equal(result["pixel_valid_mask"], valid)
    assert np.all(result["target_index_map"][~valid] == -1)

    masks = expand_target_index_map(result["target_index_map"], 3)
    np.testing.assert_array_equal(masks[0], (labels == 20) & valid)
    np.testing.assert_array_equal(masks[1], (labels == 10) & valid)
    assert masks[0, 0, 0] and masks[0, 2, 3]
    assert not masks[2].any()
    reconstructed = np.full(labels.shape, 255, np.int32)
    for slot, class_id in enumerate(result["class_ids"]):
        reconstructed[masks[slot]] = class_id
    np.testing.assert_array_equal(reconstructed[valid], labels[valid])
    assert not masks[:, ~valid].any()


@pytest.mark.parametrize("example_valid", [True, False])
def test_all_ignore_or_padded_examples_have_no_supervision(example_valid):
    labels = np.array([[255, 255], [255, 255]], np.uint8)
    targets = semantic_map_to_targets(
        labels,
        class_values=(0, 1, 2),
        ignore_value=255,
        pixel_valid_mask=np.ones((2, 2), bool),
        example_valid=example_valid,
    )
    assert int(targets["num_targets"]) == 0
    assert not bool(targets["supervision_valid"])
    assert not targets["pixel_valid_mask"].any()
    assert np.all(targets["target_index_map"] == -1)
    assert not expand_target_index_map(targets["target_index_map"], 3).any()


def test_missing_mask_and_explicit_row_validity():
    empty = semantic_map_to_targets(
        None,
        class_values=(0, 1, 2),
        ignore_value=255,
        pixel_valid_mask=np.zeros((2, 3), bool),
    )
    assert empty["target_index_map"].shape == (2, 3)
    assert np.all(empty["target_index_map"] == -1)
    assert not bool(empty["supervision_valid"])
    with pytest.raises(ValueError, match="missing mask"):
        semantic_map_to_targets(
            None,
            class_values=(0,),
            ignore_value=255,
            pixel_valid_mask=np.ones((2, 3), bool),
        )
    padded = semantic_map_to_targets(
        np.zeros((2, 3), np.int32),
        class_values=(0,),
        ignore_value=255,
        pixel_valid_mask=np.ones((2, 3), bool),
        example_valid=False,
    )
    assert not bool(padded["supervision_valid"])
    assert not padded["pixel_valid_mask"].any()
    assert np.all(padded["target_index_map"] == -1)


def test_converter_rejects_invalid_mapping_labels_and_validity():
    for values, ignore in [((0, 0), 255), ((0, 255), 255), ((0,), 2**31), ((), 255)]:
        with pytest.raises(ValueError):
            semantic_map_to_targets(
                np.zeros((2, 2), np.int32),
                class_values=values,
                ignore_value=ignore,
                pixel_valid_mask=np.ones((2, 2), bool),
            )
    with pytest.raises(TypeError, match="boolean"):
        semantic_map_to_targets(
            np.zeros((2, 2), np.int32),
            class_values=(0,),
            ignore_value=255,
            pixel_valid_mask=np.ones((2, 2), np.int32),
        )
    with pytest.raises(ValueError, match="undeclared"):
        semantic_map_to_targets(
            np.array([[0, 7]], np.int32),
            class_values=(0,),
            ignore_value=255,
            pixel_valid_mask=np.array([[True, False]]),
        )
    with pytest.raises(ValueError, match="size mismatch"):
        semantic_map_to_targets(
            np.zeros((2, 2), np.int32),
            class_values=(0,),
            ignore_value=255,
            pixel_valid_mask=np.ones((3, 2), bool),
        )


def test_hw1_conversion_and_sample_wrapper_preserve_identity_and_geometry():
    result = semantic_map_to_targets(
        np.array([[[0], [16777217]]], np.int64),
        class_values=(0, 16777217, 2),
        ignore_value=255,
        pixel_valid_mask=np.ones((1, 2), bool),
    )
    assert result["target_index_map"].shape == (1, 2)
    np.testing.assert_array_equal(result["target_index_map"], [[0, 1]])
    np.testing.assert_array_equal(result["target_valid_mask"], [True, True, False])

    sample = {
        "mask": np.array([[0, 2]], dtype=np.int32),
        "pixel_valid_mask": np.array([[True, True]], dtype=bool),
        "metadata": {"example_id": "sample-a"},
        "geometry": {"original_size": np.array([1, 2], dtype=np.int32)},
        "instance_ref": np.int32(17),
    }
    wrapped = with_semantic_targets(sample, class_values=(0, 1, 2), ignore_value=255)
    assert wrapped["metadata"] == sample["metadata"]
    np.testing.assert_array_equal(
        wrapped["geometry"]["original_size"], sample["geometry"]["original_size"]
    )
    assert wrapped["instance_ref"] == 17
    assert int(wrapped["targets"]["num_targets"]) == 2
    with pytest.raises(ValueError, match="already contains targets"):
        with_semantic_targets(wrapped, class_values=(0, 1, 2), ignore_value=255)
    with pytest.raises(ValueError, match="pixel_valid_mask"):
        with_semantic_targets(
            {"mask": sample["mask"]}, class_values=(0, 1, 2), ignore_value=255
        )


def test_targets_transform_after_geometry_and_crop_removes_class():
    cfg = DenseGeometryConfig(
        class_values=(0, 1, 2),
        ignore_value=255,
        train_crop_size=4,
        train_resize_range=(2, 2),
        horizontal_flip_probability=0.5,
        eval_long_side=4,
        patch_size=2,
    )
    target_tx = pickle.loads(pickle.dumps(SemanticTargetsTransform((0, 1, 2), 255)))
    assert not target_tx.is_stochastic

    source = {
        "image": np.zeros((2, 8, 3), np.uint8),
        "mask": np.array([[0, 0, 0, 0, 0, 0, 0, 2]] * 2, np.int32),
    }
    for index in range(12):
        rec = sample_dense_geometry((2, 8), cfg, is_training=True, seed=(index, 7))
        cropped = replay_dense_geometry(source, rec)
        if int(cropped["geometry"]["crop_box"][1]) < 4:
            result = target_tx(cropped, None)
            np.testing.assert_array_equal(
                result["targets"]["target_valid_mask"], [True, False, False]
            )
            assert int(result["targets"]["num_targets"]) == 1
            assert not np.any(result["mask"] == 2)
            break
    else:
        pytest.fail("fixture did not produce a crop excluding the right edge")


def test_inventory_roundtrip_with_host_transforms(tmp_path):
    admitted = _inventory(tmp_path)
    reopened = open_inventory(admitted.path)
    cfg = DenseGeometryConfig(
        class_values=(0, 1, 2),
        ignore_value=255,
        train_crop_size=4,
        train_resize_range=(2, 2),
        eval_long_side=4,
        patch_size=2,
    )
    geo_tx = DenseGeometryTransform(cfg, is_training=False)
    target_tx = SemanticTargetsTransform((0, 1, 2), 255)

    supervision = {}
    for idx in range(len(reopened)):
        rec = reopened[idx]
        view = target_tx(geo_tx(rec, None), None)
        supervision[rec["metadata"]["example_id"]] = bool(
            view["targets"]["supervision_valid"]
        )
        assert view["targets"]["target_index_map"].dtype == np.int16
        assert view["targets"]["class_ids"].dtype == np.int32
    assert supervision == {"sample-0": True, "sample-1": False, "sample-2": True}
    reopened.close()
    admitted.close()
