"""Plot paired image/label views from the semantic and panoptic segmentation presets.

The photo and its hand-built labels (``scene_semantic.png``: 0 sky, 1 town, 2 water,
3 quay, 4 bollard; ``scene_instances.png``: one ID per bollard) are repeated as identical
records and loaded with ``justdata.load``:

- semantic rows use ``from_records`` with image and mask *paths*, decoded on the host;
- the panoptic row uses ``wrap`` over in-memory arrays, because a 2-D ``panoptic_mask``
  and nested ``segments`` cannot be stored as Arrow columns.

Each record shows one draw of the recorded dense geometry (scale, crop, flip, pad), which
moves image and labels together, plus the masked photometric distortion of A2/A1.
Writes ``vision-segmentation.jpg`` to ``--output-dir`` (default ``docs/assets``).
Needs ``matplotlib``.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import jax
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import justdata
from justdata.core import LoaderOptions
from justdata.sources import from_records, wrap
import justdata.vision  # noqa: F401 - registers vision presets
from justdata.vision import (
    PanopticGeometryConfig,
    VisionPanopticSpec,
    VisionSegmentationSpec,
)

REPO = Path(__file__).resolve().parents[2]
INPUTS = REPO / "docs/assets/inputs"
CLASSES = {
    0: ("sky", (120, 180, 240)),
    1: ("town", (220, 120, 70)),
    2: ("water", (30, 80, 190)),
    3: ("quay", (225, 205, 120)),
    4: ("bollard", (230, 40, 180)),
}
BOLLARD = 4
IGNORE = 255
SEGMENT_COLORS = (
    (60, 60, 60),
    (70, 200, 220),
    (180, 90, 200),
    (40, 120, 90),
    (240, 230, 140),
    (120, 120, 120),
    (255, 40, 40),
    (255, 200, 0),
)
DISPLAY = {"normalize_image": False, "permute_image": False}


def save_figure(fig: Any, output: Path) -> None:
    """Save ``fig`` as a quality-90 JPEG: photo grids stay small without palette banding."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80)
    plt.close(fig)
    Image.open(buffer).convert("RGB").save(output, quality=90, optimize=True)


def draw_batch(source: Any, spec: Any, batch_size: int, seed: int) -> dict[str, Any]:
    """Draw the first training batch of ``spec`` over ``source``."""
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=batch_size, mode="train", seed=seed, num_workers=0
        ),
    )
    step = jax.jit(bundle.device_transform)
    with bundle.iter_device() as batches:
        batch = step(next(iter(batches)), bundle.run_key)
    return jax.tree.map(np.asarray, batch)


def semantic_spec(preset: str) -> VisionSegmentationSpec:
    base = VisionSegmentationSpec.from_preset(preset)
    assert base.geometry is not None
    return base.replace(
        geometry=base.geometry.replace(
            class_values=tuple(CLASSES), ignore_value=IGNORE
        ),
        emit_semantic_targets=False,
        **DISPLAY,
    )


def panoptic_spec(preset: str, num_segments: int) -> VisionPanopticSpec:
    base = VisionSegmentationSpec.from_preset(preset)
    geometry = base.geometry
    assert geometry is not None
    return VisionPanopticSpec(
        geometry=PanopticGeometryConfig(
            train_crop_size=geometry.train_crop_size,
            train_resize_range=geometry.train_resize_range,
            train_scale_range=geometry.train_scale_range,
            horizontal_flip_probability=geometry.horizontal_flip_probability,
            eval_long_side=geometry.eval_long_side,
            patch_size=geometry.patch_size,
        ),
        # Category IDs are class + 1 so that 0 stays the void label.
        class_values=tuple(c + 1 for c in CLASSES),
        thing_class_values=(BOLLARD + 1,),
        void_value=0,
        max_segments=num_segments,
        photometric=base.photometric,
        emit_panoptic_targets=False,
        **DISPLAY,
    )


def panoptic_record(
    image: np.ndarray, semantic: np.ndarray, instances: np.ndarray
) -> dict[str, Any]:
    """Build a panoptic record: one segment per stuff class, one per bollard."""
    panoptic = semantic.astype(np.int64) + 1
    segment_ids = [c + 1 for c in CLASSES if c != BOLLARD]
    category_ids = list(segment_ids)
    for instance in np.unique(instances[instances > 0]):
        segment_id = len(CLASSES) + int(instance)
        panoptic[instances == instance] = segment_id
        segment_ids.append(segment_id)
        category_ids.append(BOLLARD + 1)
    count = len(segment_ids)
    return {
        "image": image,
        "panoptic_mask": panoptic,
        "segments": {
            "segment_ids": np.asarray(segment_ids, np.int64),
            "category_ids": np.asarray(category_ids, np.int32),
            "is_crowd": np.zeros(count, np.bool_),
            "valid_mask": np.ones(count, np.bool_),
        },
    }


def semantic_rgb(mask: np.ndarray) -> np.ndarray:
    rgb = np.full((*mask.shape, 3), 40, np.uint8)
    for value, (_, color) in CLASSES.items():
        rgb[mask == value] = color
    return rgb


def panoptic_rgb(mask: np.ndarray, segments: dict[str, np.ndarray]) -> np.ndarray:
    """Color every segment by its ID, so the two bollard instances differ."""
    rgb = np.full((*mask.shape, 3), 40, np.uint8)
    for segment_id, valid in zip(
        segments["segment_ids"], segments["valid_mask"], strict=True
    ):
        if valid:
            rgb[mask == segment_id] = SEGMENT_COLORS[
                int(segment_id) % len(SEGMENT_COLORS)
            ]
    return rgb


def overlay(image: np.ndarray, labels: np.ndarray, valid: np.ndarray) -> np.ndarray:
    blended = 0.45 * np.clip(image, 0.0, 1.0) + 0.55 * labels / 255.0
    return np.where(valid[..., None], blended, 0.0)


def plot(image_path: Path, output: Path, samples: int, seed: int) -> None:
    image = np.asarray(Image.open(image_path).convert("RGB"))
    semantic = np.asarray(Image.open(INPUTS / "scene_semantic.png"))
    instances = np.asarray(Image.open(INPUTS / "scene_instances.png"))

    semantic_source = from_records(
        [{"image": str(image_path), "mask": str(INPUTS / "scene_semantic.png")}]
        * samples,
        path_columns=("image", "mask"),
        dataset_name="scene_semantic",
    )
    record = panoptic_record(image, semantic, instances)
    panoptic_source = wrap(
        [record] * samples, dataset_name="scene_panoptic", fingerprint="scene-v1"
    )

    rows: list[tuple[str, list[np.ndarray]]] = []
    for offset, preset in enumerate(
        ("segmentation_a3", "segmentation_a2", "segmentation_a1")
    ):
        batch = draw_batch(
            semantic_source, semantic_spec(preset), samples, seed + offset
        )
        rows.append(
            (
                f"{preset}\nsemantic",
                [
                    overlay(img, semantic_rgb(mask), valid)
                    for img, mask, valid in zip(
                        batch["image"],
                        batch["mask"],
                        batch["source_valid_mask"],
                        strict=True,
                    )
                ],
            )
        )
    num_segments = len(record["segments"]["segment_ids"])
    batch = draw_batch(
        panoptic_source,
        panoptic_spec("segmentation_a3", num_segments),
        samples,
        seed + 3,
    )
    panoptic_views = []
    for index in range(samples):
        segments = {key: value[index] for key, value in batch["segments"].items()}
        panoptic_views.append(
            overlay(
                batch["image"][index],
                panoptic_rgb(batch["panoptic_mask"][index], segments),
                batch["source_valid_mask"][index],
            )
        )
    rows.append(("segmentation_a3\npanoptic", panoptic_views))

    fig, axes = plt.subplots(
        len(rows) + 1, samples, figsize=(2.3 * samples, 2.3 * (len(rows) + 1))
    )
    references = (
        ("input", image),
        ("semantic labels", semantic_rgb(semantic)),
        ("panoptic labels", panoptic_rgb(record["panoptic_mask"], record["segments"])),
    )
    for ax, (title, picture) in zip(axes[0], references, strict=False):
        ax.imshow(picture)
        ax.set_title(title, fontsize=9)
    for ax in axes[0, len(references) :]:
        ax.axis("off")
    axes[0, -1].legend(
        handles=[
            Patch(color=np.asarray(color) / 255, label=name)
            for name, color in CLASSES.values()
        ],
        loc="center",
        fontsize=8,
        frameon=False,
    )
    for row, (title, views) in enumerate(rows, start=1):
        axes[row, 0].set_ylabel(title, fontsize=8)
        for col, view in enumerate(views):
            axes[row, col].imshow(view)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save_figure(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs/assets")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "vision-segmentation.jpg"
    plot(INPUTS / "scene.jpg", output, args.samples, args.seed)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
