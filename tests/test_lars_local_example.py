"""Real-format archive fixtures for the local LaRS inventory example."""

from __future__ import annotations

import io
import json
from pathlib import Path
import runpy
import stat
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image
import pytest

from loader_harness import encode_jpeg_bytes
from xylax import open_inventory
from xylax.core.metadata import MetadataSidecar

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "vision"
INVENTORY_EXAMPLE = EXAMPLES / "lars_local_inventory.py"
_INVENTORY_EXAMPLE = runpy.run_path(str(INVENTORY_EXAMPLE))
build_inventory = _INVENTORY_EXAMPLE["build_inventory"]


def _plot_module():
    """Load the plotting example lazily; it imports matplotlib."""
    return runpy.run_path(str(EXAMPLES / "lars_segmentation_presets_plot.py"))


def _encode_png(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    if array.ndim == 2:
        Image.fromarray(array, mode="L").save(buf, format="PNG")
    else:
        Image.fromarray(array, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _run_example(monkeypatch, capsys, images, annotations, output, *arguments):
    """Run the example's command-line entry point and parse the JSON it prints."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(INVENTORY_EXAMPLE),
            "--images-archive",
            str(images),
            "--annotations-archive",
            str(annotations),
            "--split",
            "val",
            *arguments,
            "--output-dir",
            str(output),
        ],
    )
    capsys.readouterr()
    _INVENTORY_EXAMPLE["main"]()
    return json.loads(capsys.readouterr().out)


def _archives(
    tmp_path,
    *,
    missing=None,
    invalid_mask=None,
    bad_size=False,
    rgb_mask=False,
    train_count=2,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    images_path = tmp_path / "images.zip"
    annotations_path = tmp_path / "annotations.zip"
    with (
        ZipFile(images_path, "w") as images,
        ZipFile(annotations_path, "w") as annotations,
    ):
        for split, stems in (
            ("train", tuple(f"train_{i:04d}" for i in range(1, train_count + 1))),
            ("val", ("val_0001",)),
        ):
            images.writestr(f"{split}/image_list.txt", "\n".join(stems) + "\n")
            scene = []
            panoptic_images = []
            panoptic_annotations = []
            for image_id, stem in enumerate(stems, 1):
                image = np.full((4, 6, 3), (image_id * 30) % 256, dtype=np.uint8)
                mask = np.asarray(
                    [[0, 1, 2, 255, 0, 1]] * 4,
                    dtype=np.uint8,
                )
                panoptic_ids = np.asarray(
                    [[65547, 3, 5, 0, 131083, 3]] + [[1, 3, 5, 0, 1, 3]] * 3,
                    dtype=np.int32,
                )
                panoptic_rgb = np.stack(
                    [
                        (panoptic_ids % 256).astype(np.uint8),
                        ((panoptic_ids // 256) % 256).astype(np.uint8),
                        ((panoptic_ids // 65536) % 256).astype(np.uint8),
                    ],
                    axis=-1,
                )
                if invalid_mask == stem:
                    mask[0, 0] = 7
                encoded_mask = (
                    np.repeat(mask[..., None], 3, axis=-1)
                    if rgb_mask and stem == "val_0001"
                    else mask
                )
                image_name = f"{stem}.jpg"
                images.writestr(
                    f"{split}/images/{image_name}", encode_jpeg_bytes(image, quality=95)
                )
                for folder, content in (
                    ("semantic_masks", _encode_png(encoded_mask)),
                    ("panoptic_masks", _encode_png(panoptic_rgb)),
                ):
                    name = f"{split}/{folder}/{stem}.png"
                    if name != missing:
                        annotations.writestr(name, content)
                scene.append(
                    {
                        "file_name": image_name,
                        "labels": {"scene_type": "river_like", "fog": False},
                    }
                )
                panoptic_images.append(
                    {
                        "id": image_id,
                        "file_name": image_name,
                        "height": 5 if bad_size and stem == "val_0001" else 4,
                        "width": 6,
                    }
                )
                panoptic_annotations.append(
                    {
                        "image_id": image_id,
                        "file_name": f"{stem}.png",
                        "segments_info": [
                            {"id": 1, "category_id": 1, "iscrowd": 0},
                            {"id": 3, "category_id": 3, "iscrowd": 0},
                            {"id": 5, "category_id": 5, "iscrowd": 0},
                            {"id": 65547, "category_id": 11, "iscrowd": 0},
                            {
                                "id": 131083,
                                "category_id": 11,
                                "iscrowd": int(split == "val"),
                            },
                        ],
                    }
                )
            annotations.writestr(
                f"{split}/image_annotations.json",
                json.dumps({"annotations": scene}),
            )
            annotations.writestr(
                f"{split}/panoptic_annotations.json",
                json.dumps(
                    {
                        "images": panoptic_images,
                        "annotations": panoptic_annotations,
                        "categories": [
                            {
                                "id": 1,
                                "name": "static obstacle",
                                "supercategory": "obstacle",
                                "isthing": 0,
                            },
                            {
                                "id": 3,
                                "name": "water",
                                "supercategory": "water",
                                "isthing": 0,
                            },
                            {
                                "id": 5,
                                "name": "sky",
                                "supercategory": "sky",
                                "isthing": 0,
                            },
                            {
                                "id": 11,
                                "name": "boat",
                                "supercategory": "obstacle",
                                "isthing": 1,
                            },
                        ],
                    }
                ),
            )
    return images_path, annotations_path


def test_example_admits_only_requested_split_and_preserves_annotations(tmp_path):
    images, annotations = _archives(tmp_path)
    output = tmp_path / "admitted"
    admitted = build_inventory(images, annotations, "val", output)
    assert admitted.report["requested_count"] == 1
    with open_inventory(output / "snapshot") as reopened:
        sample = reopened[0]
        assert sample["metadata"]["example_id"] == "lars/v1.0.0/val/val_0001"
        assert sample["image"].shape == (4, 6, 3)
        np.testing.assert_array_equal(sample["mask"][0], [0, 1, 2, 255, 0, 1])
        meta = reopened.get_record_metadata(0)
        assert (meta["height"], meta["width"]) == (4, 6)

    sidecar = MetadataSidecar.read_jsonl(str(output / "metadata.jsonl"))
    source = next(iter(sidecar.records.values()))["source_record"]
    assert source["split"] == "val"
    assert source["metadata"]["scene_attributes"]["scene_type"] == "river_like"
    assert len(source["metadata"]["panoptic_segments"]) == 5
    assert {asset["role"] for asset in source["assets"]} == {
        "image",
        "semantic",
        "panoptic",
    }
    summary = json.loads((output / "source.json").read_text())
    assert summary["split"] == "val"
    assert summary["selected_count"] == 1
    assert summary["available_count"] == 1
    assert len(summary["images_archive_sha256"]) == 64
    assert stat.S_IMODE(output.stat().st_mode) & 0o077 == 0


def test_example_limit_follows_author_list_order(tmp_path):
    images, annotations = _archives(tmp_path)
    admitted = build_inventory(
        images, annotations, "train", tmp_path / "admitted", limit=1
    )
    assert admitted.report["retained_count"] == 1
    assert admitted.report["splits"][0]["retained_ids"] == [
        "lars/v1.0.0/train/train_0001"
    ]


def test_seeded_selection_pairs_random_source_ids_across_label_modes(tmp_path):
    images, annotations = _archives(tmp_path / "archives", train_count=12)
    semantic_dir = tmp_path / "semantic"
    panoptic_dir = tmp_path / "panoptic"
    semantic = build_inventory(
        images, annotations, "train", semantic_dir, limit=5, sample_seed=2025
    )
    panoptic = build_inventory(
        images,
        annotations,
        "train",
        panoptic_dir,
        limit=5,
        labels="panoptic",
        sample_seed=2025,
    )
    semantic_ids = semantic.report["splits"][0]["retained_ids"]
    panoptic_ids = panoptic.report["splits"][0]["retained_ids"]
    assert semantic_ids == panoptic_ids
    assert len(semantic_ids) == 5
    assert semantic_ids != [f"lars/v1.0.0/train/train_{i:04d}" for i in range(1, 6)]
    semantic_source = json.loads((semantic_dir / "source.json").read_text())
    panoptic_source = json.loads((panoptic_dir / "source.json").read_text())
    assert semantic_source["sample_seed"] == panoptic_source["sample_seed"] == 2025
    assert (
        semantic_source["selected_ids_sha256"] == panoptic_source["selected_ids_sha256"]
    )


def test_sample_seed_requires_a_positive_limit(tmp_path):
    images, annotations = _archives(tmp_path / "archives")
    with pytest.raises(ValueError, match="sample_seed requires a limit"):
        build_inventory(
            images, annotations, "train", tmp_path / "missing-limit", sample_seed=17
        )


def test_plot_shows_five_paired_views_for_each_preset(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    plot_example = _plot_module()
    images, annotations = _archives(tmp_path / "archives", train_count=8)
    semantic_dir = tmp_path / "semantic"
    panoptic_dir = tmp_path / "panoptic"
    build_inventory(
        images, annotations, "train", semantic_dir, limit=5, sample_seed=2025
    )
    build_inventory(
        images,
        annotations,
        "train",
        panoptic_dir,
        limit=5,
        labels="panoptic",
        sample_seed=2025,
    )
    output = tmp_path / "presets.png"
    plot_example["plot"](semantic_dir, panoptic_dir, output, seed=17)
    image = matplotlib.image.imread(output)
    assert image.shape[0] > 1000
    assert image.shape[1] > 1000
    # Count distinct RGBA colors via packed 8-bit channels; row-wise unique is very slow.
    channels = np.rint(image * 255.0).astype(np.uint32)
    packed = (
        (channels[..., 0] << 24)
        | (channels[..., 1] << 16)
        | (channels[..., 2] << 8)
        | channels[..., 3]
    )
    assert len(np.unique(packed)) > 10


def test_panoptic_plot_distinguishes_same_class_instances_without_black_edges():
    pytest.importorskip("matplotlib")
    plot_example = _plot_module()
    mask = np.tile(np.asarray([11, 11, 22, 22, 0, 0]), (4, 1))
    segments = {
        "segment_ids": np.asarray([11, 22], dtype=np.int64),
        "category_ids": np.asarray([7, 7], dtype=np.int32),
        "valid_mask": np.asarray([True, True], dtype=np.bool_),
    }
    rgb = plot_example["_panoptic_rgb"](mask, segments, {7: (100, 120, 180)})
    assert not np.array_equal(rgb[0, 0], rgb[0, 2])
    assert np.all(np.any(rgb[mask != 0] != 0, axis=-1))
    np.testing.assert_array_equal(rgb[mask == 0], 0)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"missing": "val/semantic_masks/val_0001.png"}, "semantic_masks disagree"),
        ({"invalid_mask": "val_0001"}, "unknown class"),
        ({"bad_size": True}, "dimensions disagree"),
        ({"rgb_mask": True}, "8-bit grayscale"),
    ],
)
def test_example_rejects_invalid_pairs_without_publishing(tmp_path, change, expected):
    images, annotations = _archives(tmp_path, **change)
    output = tmp_path / "admitted"
    with pytest.raises(ValueError, match=expected):
        build_inventory(images, annotations, "val", output)
    assert not output.exists()


def test_example_rejects_duplicate_and_link_members(tmp_path):
    images, annotations = _archives(tmp_path)
    with pytest.warns(UserWarning, match="Duplicate name"):
        with ZipFile(images, "a") as archive:
            archive.writestr("val/images/val_0001.jpg", b"duplicate")
    with pytest.raises(ValueError, match="duplicate ZIP member"):
        build_inventory(images, annotations, "val", tmp_path / "duplicate")

    images, annotations = _archives(tmp_path / "other")
    with ZipFile(images, "a") as archive:
        link = ZipInfo("val/images/link.jpg")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(link, b"target")
    with pytest.raises(ValueError, match="Unsafe or duplicate ZIP member"):
        build_inventory(images, annotations, "val", tmp_path / "link")

    images, annotations = _archives(tmp_path / "traversal")
    with ZipFile(images, "a") as archive:
        archive.writestr("val/../unexpected.jpg", b"unexpected")
    with pytest.raises(ValueError, match="Unsafe or duplicate ZIP member"):
        build_inventory(images, annotations, "val", tmp_path / "unsafe")


def test_example_rejects_test_targets_and_existing_output(tmp_path):
    images, annotations = _archives(tmp_path)
    with pytest.raises(ValueError, match="train and val"):
        build_inventory(images, annotations, "test", tmp_path / "test")
    output = tmp_path / "present"
    output.mkdir()
    with pytest.raises(FileExistsError):
        build_inventory(images, annotations, "val", output)


def test_example_command_loads_a_realistic_validation_view(
    tmp_path, monkeypatch, capsys
):
    images, annotations = _archives(tmp_path)
    output = tmp_path / "command-output"
    printed = _run_example(monkeypatch, capsys, images, annotations, output)
    assert printed["retained"] == 1
    assert printed["first_batch_ids"] == ["lars/v1.0.0/val/val_0001"]
    assert printed["target_shape"][1] == 3
    assert printed["original_sizes"] == [[4, 6]]
    assert printed["valid_pixels"] == [20]
    assert (output / "executed_config.json").is_file()


def test_example_panoptic_command_preserves_instances_and_crowd(
    tmp_path, monkeypatch, capsys
):
    images, annotations = _archives(tmp_path)
    output = tmp_path / "panoptic-output"
    printed = _run_example(
        monkeypatch, capsys, images, annotations, output, "--labels", "panoptic"
    )
    assert printed["labels"] == "panoptic"
    assert printed["present_targets"] == [4]
    assert printed["category_ids"] == [1, 3, 5, 11]
    assert printed["valid_pixels"] == [19]
    assert json.loads((output / "source.json").read_text())["max_segments"] == 5
    with open_inventory(output / "snapshot") as reopened:
        sample = reopened[0]
        assert sorted(np.unique(sample["panoptic_mask"]).tolist()) == [
            0,
            1,
            3,
            5,
            65547,
            131083,
        ]


def test_lars_admitted_inventory_works_with_load_bucketed_eval(tmp_path):
    from xylax.core.specs import LoaderOptions, TopologySpec
    import xylax.vision as jv
    from xylax.vision.specs import SemanticTargetConfig, VisionDenseSpec

    images, annotations = _archives(tmp_path / "bucket-archives")
    output = tmp_path / "bucket-admitted"
    admitted = build_inventory(images, annotations, "val", output)
    preset = VisionDenseSpec.from_preset("segmentation_a2")
    spec = preset.replace(
        geometry=preset.geometry.replace(eval_long_side=32, patch_size=16),
        semantic=SemanticTargetConfig(class_values=(0, 1, 2), ignore_value=255),
    )
    bundles = jv.load_bucketed_eval(
        admitted,
        spec,
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
        buckets=[(16, 32), (32, 16)],
        topology=TopologySpec(),
    )
    assert [canvas for canvas, _ in bundles] == [(16, 32)]
    _, bundle = bundles[0]
    with bundle.iter_ready() as it:
        batch = next(iter(it))
    assert batch["image"].shape == (1, 3, 16, 32)
    assert batch["semantic"]["masks"].shape == (1, 3, 16, 32)
    assert int(np.sum(np.asarray(batch["semantic"]["target_index_map"]) >= 0)) == 20
