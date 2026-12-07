"""Plot classification and DINOv2 training augmentations of one photo.

Every view comes out of the real pipeline: the photo is repeated as identical records,
``justdata.load`` builds each preset's bundle, and one training batch is drawn per preset,
so each record shows an independent draw of host (CPU) and device (JAX) augmentations.
Normalization and the NCHW permute are turned off so the batch stays displayable;
Mixup/CutMix are off because mixing identical records shows nothing.

Writes ``vision-augmentations.jpg`` and ``vision-dinov2-crops.jpg`` to ``--output-dir``
(default ``docs/assets``). Needs ``matplotlib``.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import jax
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import justdata
from justdata.core import LoaderOptions
from justdata.sources import from_records
import justdata.vision  # noqa: F401 - registers vision presets
from justdata.vision import VisionClassificationSpec, VisionDINOv2Spec

REPO = Path(__file__).resolve().parents[2]
DISPLAY = {"normalize_image": False, "permute_image": False}
# (row title, preset, spec overrides)
CLASSIFICATION_ROWS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("imagenet_resnet\nresized crop + color jitter", "imagenet_resnet", {}),
    ("_default\nRandAugment m=9 + erasing", "_default", {}),
    (
        "TrivialAugmentWide",
        "_default",
        {"augment_type": "trivial_augment_wide", "random_erasing_prob": 0.0},
    ),
    ("imagenet_a3 (RSB A3)\n160 px, RandAugment m=6", "imagenet_a3", {}),
    ("wilds:rxrx1_strong\nrot90 + flip + erasing", "wilds:rxrx1_strong", {}),
)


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
    # Compile the device stage once instead of dispatching every op eagerly.
    step = jax.jit(bundle.device_transform)
    with bundle.iter_device() as batches:
        batch = step(next(iter(batches)), bundle.run_key)
    return jax.tree.map(np.asarray, batch)


def plot_classification(image: Path, output: Path, samples: int, seed: int) -> None:
    source = from_records(
        [{"image": str(image), "label": 0}] * samples,
        path_columns=("image",),
        dataset_name="scene",
    )
    original = np.asarray(Image.open(image).convert("RGB"))
    fig, axes = plt.subplots(
        len(CLASSIFICATION_ROWS),
        samples + 1,
        figsize=(1.9 * (samples + 1), 1.9 * len(CLASSIFICATION_ROWS)),
        squeeze=False,
    )
    for row, (title, preset, overrides) in enumerate(CLASSIFICATION_ROWS):
        spec = VisionClassificationSpec.from_preset(preset).replace(
            num_classes=2, mixup_alpha=0.0, cutmix_alpha=0.0, **DISPLAY, **overrides
        )
        # A per-row seed keeps presets with the same op layout from drawing alike.
        views = draw_batch(source, spec, samples, seed + row)["image"]
        axes[row, 0].imshow(original)
        axes[row, 0].set_ylabel(title, fontsize=8)
        for col, view in enumerate(views, start=1):
            axes[row, col].imshow(np.clip(view, 0.0, 1.0))
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_title("input", fontsize=9)
    for col in range(1, samples + 1):
        axes[0, col].set_title(f"record {col - 1}", fontsize=9)
    fig.tight_layout()
    save_figure(fig, output)


def plot_dinov2(image: Path, output: Path, seed: int) -> None:
    source = from_records(
        [{"image": str(image)}], path_columns=("image",), dataset_name="scene"
    )
    spec = VisionDINOv2Spec.from_preset("dinov2").replace(**DISPLAY)
    batch = draw_batch(source, spec, 1, seed)
    global_crops = batch["global_crops"][0]
    local_crops = batch["local_crops"][0]

    fig = plt.figure(figsize=(12, 5.2))
    top, bottom = fig.subfigures(2, 1, height_ratios=(2.2, 1.0))
    top_axes = top.subplots(1, 1 + len(global_crops))
    top_axes[0].imshow(np.asarray(Image.open(image).convert("RGB")))
    top_axes[0].set_title("input", fontsize=9)
    for index, (ax, crop) in enumerate(zip(top_axes[1:], global_crops, strict=True)):
        ax.imshow(np.clip(crop, 0.0, 1.0))
        ax.set_title(f"global crop {index} ({crop.shape[0]} px)", fontsize=9)
    bottom_axes = bottom.subplots(1, len(local_crops))
    for index, (ax, crop) in enumerate(zip(bottom_axes, local_crops, strict=True)):
        ax.imshow(np.clip(crop, 0.0, 1.0))
        ax.set_title(f"local {index} ({crop.shape[0]} px)", fontsize=8)
    for ax in (*top_axes, *bottom_axes):
        ax.set_xticks([])
        ax.set_yticks([])
    save_figure(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--image", type=Path, default=REPO / "docs/assets/inputs/scene.jpg"
    )
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs/assets")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    classification = args.output_dir / "vision-augmentations.jpg"
    dinov2 = args.output_dir / "vision-dinov2-crops.jpg"
    plot_classification(args.image, classification, args.samples, args.seed)
    plot_dinov2(args.image, dinov2, args.seed)
    print(f"wrote {classification} and {dinov2}")


if __name__ == "__main__":
    main()
