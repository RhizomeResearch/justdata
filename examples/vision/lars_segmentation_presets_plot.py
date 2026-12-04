"""Render five LaRS training samples under all three segmentation presets.

Matplotlib is only needed to run this example; it is not a JustData dependency.
First create matching semantic and panoptic train inventories with --limit 5
using lars_local_inventory.py, then pass their output directories here.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import colorsys
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from justdata import open_inventory
from justdata.core.engine import make_host_rng
import justdata.vision  # noqa: F401 - register vision presets
from justdata.vision.host.geometry import PanopticGeometryConfig
from justdata.vision.specs import VisionPanopticSpec, VisionSegmentationSpec

PRESETS = ("segmentation_a1", "segmentation_a2", "segmentation_a3")
SEMANTIC_COLORS = {
    0: (210, 70, 65),  # obstacle
    1: (45, 115, 210),  # water
    2: (105, 205, 225),  # sky
    255: (30, 30, 30),  # ignore
}


def _source(directory: Path, labels: str):
    info = json.loads((directory / "source.json").read_text(encoding="utf-8"))
    if info["split"] != "train" or info["labels"] != labels:
        raise ValueError(f"{directory} must contain a {labels} train inventory")
    if info["selected_count"] < 5:
        raise ValueError(f"{directory} needs at least five selected samples")
    return info, open_inventory(directory / "snapshot")


def _batch_single_sample(sample: dict[str, Any], row_index: int) -> dict[str, Any]:
    batched: dict[str, Any] = {}
    for key, value in sample.items():
        if key == "metadata":
            continue
        if isinstance(value, dict):
            batched[key] = {
                sub_k: jnp.asarray(sub_v)[None] for sub_k, sub_v in value.items()
            }
        else:
            batched[key] = jnp.asarray(value)[None]
    batched["padding_mask"] = jnp.array([True], dtype=jnp.bool_)
    batched["global_record_index"] = np.array([row_index], dtype=np.int64)
    batched["epoch"] = jnp.asarray(0, dtype=jnp.int32)
    batched["view"] = jnp.asarray(0, dtype=jnp.int32)
    batched["batch_index"] = np.asarray(row_index, dtype=np.int64)
    return batched


def _pipeline(kind: str, preset_name: str, panoptic_info: dict[str, Any]):
    base = VisionSegmentationSpec.from_preset(preset_name)
    assert base.geometry is not None
    if kind == "semantic":
        spec: VisionSegmentationSpec | VisionPanopticSpec = base.replace(
            geometry=base.geometry.replace(class_values=(0, 1, 2), ignore_value=255),
            emit_semantic_targets=False,
            normalize_image=False,
            permute_image=False,
        )
    else:
        geom = base.geometry
        panoptic_geom = PanopticGeometryConfig(
            train_crop_size=geom.train_crop_size,
            train_resize_range=geom.train_resize_range,
            train_scale_range=geom.train_scale_range,
            horizontal_flip_probability=geom.horizontal_flip_probability,
            eval_long_side=geom.eval_long_side,
            eval_upscale=geom.eval_upscale,
            eval_canvas=geom.eval_canvas,
            patch_size=geom.patch_size,
            image_pad_mode=geom.image_pad_mode,
            image_pad_value=geom.image_pad_value,
            image_antialias=geom.image_antialias,
        )
        spec = VisionPanopticSpec(
            geometry=panoptic_geom,
            class_values=tuple(
                sorted(category["id"] for category in panoptic_info["categories"])
            ),
            thing_class_values=tuple(
                sorted(
                    category["id"]
                    for category in panoptic_info["categories"]
                    if category["isthing"]
                )
            ),
            void_value=0,
            max_segments=panoptic_info["max_segments"],
            photometric=base.photometric,
            emit_panoptic_targets=False,
            normalize_image=False,
            permute_image=False,
        )

    plan = spec.compile("train")
    # Compile once per preset like a training loop; eager calls dispatch op by op.
    device = jax.jit(plan.device)

    def run_view(
        sample: dict[str, Any], *, seed: int, row_index: int
    ) -> dict[str, Any]:
        current = dict(sample)
        op_idx = 0
        for op in (*plan.host.preprocess, *plan.host.augment):
            if op.is_stochastic:
                rng: np.random.Generator | None = make_host_rng(
                    run_seed=seed,
                    epoch=0,
                    view=0,
                    global_record_index=row_index,
                    op_index=op_idx,
                )
                op_idx += 1
            else:
                rng = None
            current = op(current, rng)

        batch = _batch_single_sample(current, row_index)
        key = jax.random.key(seed) if plan.device.is_stochastic else None
        ready = device(batch, key)
        unbatched: dict[str, Any] = {}
        for k, v in ready.items():
            if k in ("epoch", "view", "batch_index"):
                continue
            if isinstance(v, dict):
                unbatched[k] = {sk: np.asarray(sv[0]) for sk, sv in v.items()}
            else:
                unbatched[k] = np.asarray(v[0])
        return unbatched

    return run_view


def _semantic_rgb(mask: np.ndarray) -> np.ndarray:
    rgb = np.empty((*mask.shape, 3), dtype=np.uint8)
    for label, color in SEMANTIC_COLORS.items():
        rgb[mask == label] = color
    return rgb


def _panoptic_rgb(
    mask: np.ndarray,
    segments: dict[str, Any],
    category_colors: dict[int, tuple[float, float, float]],
) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    by_category: dict[int, list[int]] = defaultdict(list)
    for segment_id, category_id, valid in zip(
        np.asarray(segments["segment_ids"]),
        np.asarray(segments["category_ids"]),
        np.asarray(segments["valid_mask"]),
        strict=True,
    ):
        if valid:
            by_category[int(category_id)].append(int(segment_id))
    for category_id, ids in by_category.items():
        base = np.asarray(category_colors[category_id]) / 255
        hue, _, saturation = colorsys.rgb_to_hls(*base)
        for index, segment_id in enumerate(sorted(ids)):
            if len(ids) == 1:
                color = category_colors[category_id]
            else:
                # Keep a category's hue; vary lightness per segment ID.
                lightness = (0.36, 0.68, 0.50, 0.80)[index % 4]
                shifted_hue = (hue + 0.06 * (index // 4)) % 1
                color = np.rint(
                    np.asarray(
                        colorsys.hls_to_rgb(
                            shifted_hue, lightness, max(saturation, 0.55)
                        )
                    )
                    * 255
                )
            rgb[mask == segment_id] = color
    return rgb


def plot(semantic_dir: Path, panoptic_dir: Path, output: Path, seed: int) -> None:
    if output.suffix.lower() != ".png":
        raise ValueError("output must be a .png file")
    if output.exists():
        raise FileExistsError(output)
    semantic_info, semantic_inv = _source(semantic_dir, "semantic")
    panoptic_info, panoptic_inv = _source(panoptic_dir, "panoptic")
    if semantic_info["selected_ids_sha256"] != panoptic_info["selected_ids_sha256"]:
        raise ValueError("Semantic and panoptic inventories select different images")
    categories = sorted(panoptic_info["categories"], key=lambda row: row["id"])
    palette = plt.get_cmap("tab20")(np.linspace(0, 1, len(categories)))
    category_colors = {
        row["id"]: tuple(np.asarray(color[:3]) * 255)
        for row, color in zip(categories, palette, strict=True)
    }
    pipelines = {
        preset: (
            _pipeline("semantic", preset, panoptic_info),
            _pipeline("panoptic", preset, panoptic_info),
        )
        for preset in PRESETS
    }
    fig, axes = plt.subplots(5, 9, figsize=(25, 15), squeeze=False)
    fig.suptitle("LaRS training views: RGB, semantic labels, panoptic labels")
    try:
        for row_index in range(5):
            semantic_row = semantic_inv[row_index]
            panoptic_row = panoptic_inv[row_index]
            example_id = str(semantic_row["metadata"]["example_id"])
            if example_id != str(panoptic_row["metadata"]["example_id"]):
                raise ValueError("Semantic and panoptic rows have different image IDs")
            for preset_index, preset in enumerate(PRESETS):
                semantic_view = pipelines[preset][0](
                    semantic_row, seed=seed, row_index=row_index
                )
                panoptic_view = pipelines[preset][1](
                    panoptic_row, seed=seed, row_index=row_index
                )
                image = semantic_view["image"]
                if not np.array_equal(image, panoptic_view["image"]):
                    raise ValueError("Semantic and panoptic views are not aligned")
                panels = (
                    np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8),
                    _semantic_rgb(semantic_view["mask"]),
                    _panoptic_rgb(
                        panoptic_view["panoptic_mask"],
                        panoptic_view["segments"],
                        category_colors,
                    ),
                )
                for panel_index, panel in enumerate(panels):
                    ax = axes[row_index, 3 * preset_index + panel_index]
                    ax.imshow(panel, interpolation="nearest")
                    ax.set_axis_off()
                    if row_index == 0:
                        ax.set_title(
                            f"{preset.upper()}\n"
                            + ("RGB", "semantic", "panoptic")[panel_index]
                        )
                    if preset_index == panel_index == 0:
                        ax.text(
                            -0.08,
                            0.5,
                            example_id.rsplit("/", 1)[-1],
                            rotation=90,
                            va="center",
                            ha="right",
                            transform=ax.transAxes,
                        )
    finally:
        semantic_inv.close()
        panoptic_inv.close()

    handles = [
        Patch(facecolor=np.asarray(color) / 255, label=f"semantic: {name}")
        for name, color in zip(
            ("obstacle", "water", "sky", "ignore"),
            SEMANTIC_COLORS.values(),
            strict=True,
        )
    ]
    handles.extend(
        Patch(
            facecolor=np.asarray(category_colors[row["id"]]) / 255,
            label=f"panoptic: {row['name']}",
        )
        for row in categories
    )
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    fig.savefig(output, dpi=90, bbox_inches="tight", format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-inventory", type=Path, required=True)
    parser.add_argument("--panoptic-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    plot(args.semantic_inventory, args.panoptic_inventory, args.output, args.seed)
