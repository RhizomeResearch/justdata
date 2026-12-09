"""Official annotation files through the public source builders and dense presets."""

import json
import os

import numpy as np
from PIL import Image
import pytest

import xylax
from xylax.core import LoaderOptions
from xylax.vision import VisionDenseSpec
from xylax.vision.datasets import (
    from_ade20k,
    from_cityscapes,
    from_coco_panoptic,
    from_kitti_road,
)


def _write(root, path, pixels):
    dest = root / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(dest)


def _batch(source, preset):
    base = VisionDenseSpec.from_preset(preset)
    spec = base.replace(
        geometry=base.geometry.replace(
            eval_long_side=4, eval_canvas=(2, 4), patch_size=1
        )
    )
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
    )
    with bundle.iter_ready() as it:
        return next(it)


@pytest.mark.parametrize(
    ("name", "builder", "kwargs", "image_path", "mask_path", "pixels", "expected"),
    [
        (
            "cityscapes_semantic",
            from_cityscapes,
            {"split": "val"},
            "leftImg8bit/val/city/f_leftImg8bit.png",
            "gtFine/val/city/f_gtFine_labelIds.png",
            [7, 33, 0, 26],
            [0, 18, -1, 13],
        ),
        (
            "ade20k_semantic",
            from_ade20k,
            {"split": "validation"},
            "images/validation/a.jpg",
            "annotations/validation/a.png",
            [0, 1, 150, 2],
            [-1, 0, 149, 1],
        ),
        (
            "kitti_road_semantic",
            from_kitti_road,
            {},
            "training/image_2/um_000001.png",
            "training/gt_image_2/um_road_000001.png",
            [[0, 0, 0], [255, 0, 255], [255, 0, 0], [0, 0, 255]],
            [-1, 1, 0, -1],
        ),
    ],
)
def test_official_semantic_masks(
    tmp_path, name, builder, kwargs, image_path, mask_path, pixels, expected
):
    _write(tmp_path, image_path, np.zeros((2, 4, 3)))
    _write(tmp_path, mask_path, [pixels, pixels])
    batch = _batch(builder(tmp_path, **kwargs), name)
    np.testing.assert_array_equal(
        batch["semantic"]["target_index_map"][0], [expected, expected]
    )
    assert "masks" not in batch["semantic"]


def test_release_digest_is_portable_across_copies_and_mtimes(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        _write(root, "leftImg8bit/val/city/f_leftImg8bit.png", np.zeros((2, 4, 3)))
        _write(root, "gtFine/val/city/f_gtFine_labelIds.png", np.zeros((2, 4)))
    mask = second / "gtFine/val/city/f_gtFine_labelIds.png"
    os.utime(mask, ns=(1, 1))

    assert (
        from_cityscapes(first, split="val").source_digest()
        == from_cityscapes(second, split="val").source_digest()
    )


def test_official_panoptic_joins_images_and_decodes_rgb_and_crowd(tmp_path):
    _write(tmp_path, "val2017/a.jpg", np.zeros((2, 4, 3)))
    colors = [[1, 1, 0], [3, 0, 0], [0, 0, 0], [0, 2, 0]]
    _write(tmp_path, "annotations/panoptic_val2017/a.png", [colors, colors])
    info = [
        {"id": 257, "category_id": 1, "iscrowd": 0},
        {"id": 3, "category_id": 200, "iscrowd": 0},
        {"id": 512, "category_id": 1, "iscrowd": 1},
    ]
    annotation = {"image_id": 42, "file_name": "a.png", "segments_info": info}
    path = tmp_path / "annotations/panoptic_val2017.json"
    path.write_text(
        json.dumps(
            {"images": [{"id": 42, "file_name": "a.jpg"}], "annotations": [annotation]}
        )
    )
    source = from_coco_panoptic(tmp_path, split="val2017")
    assert source.get_record_metadata(0)["image_id"] == 42
    pan = _batch(source, "coco_panoptic_lsj")["panoptic"]
    np.testing.assert_array_equal(pan["mask"][0, 0], [257, 3, 0, 512])
    np.testing.assert_array_equal(
        pan["target_index_map"][0, 0] >= 0, [True, True, False, False]
    )
