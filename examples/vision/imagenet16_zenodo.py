"""Load ImageNet-16 from Zenodo and plot validation samples with class names."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

import justdata
from justdata.core.specs import LoaderOptions
import justdata.vision  # noqa: F401
from justdata.vision.specs import VisionClassificationSpec

if TYPE_CHECKING:
    from justdata import PipelineBundle

DATASET = "zenodo:8027520?file=imagenet16.zip"
NUM_CLASSES = 16
PLOT_SAMPLES = 16
PLOT_PATH = Path("imagenet16_samples.png")


def _decode(value: object) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def plot_samples(
    bundle: PipelineBundle,
    *,
    output_path: Path = PLOT_PATH,
    n: int = PLOT_SAMPLES,
    show: bool = True,
) -> None:
    """Plot up to ``n`` decoded validation images alongside their string class names."""
    images: list[np.ndarray] = []
    class_names: list[str] = []
    # iter_host(metadata_mode="full") joins string metadata on the main process while
    # yielding uint8 [B, H, W, 3] host images directly suitable for visualization.
    with bundle.iter_host(metadata_mode="full") as batches:
        for batch in batches:
            valid = np.asarray(batch["padding_mask"], dtype=bool)
            batch_images = np.asarray(batch["image"])
            batch_classes = batch["metadata"]["class_name"]
            for idx, is_valid in enumerate(valid):
                if not is_valid:
                    continue
                images.append(batch_images[idx])
                class_names.append(_decode(batch_classes[idx]))
                if len(images) >= n:
                    break
            if len(images) >= n:
                break

    cols = 4
    rows = max(1, (len(images) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(8, 8), squeeze=False)
    flat_axes = axes.reshape(-1)

    for ax, image, class_name in zip(flat_axes, images, class_names, strict=False):
        ax.imshow(image)
        ax.set_title(class_name, fontsize=9)
        ax.axis("off")

    for ax in flat_axes[len(images) :]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PLOT_PATH)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    spec = VisionClassificationSpec.from_preset("zenodo").replace(
        num_classes=NUM_CLASSES
    )
    train_bundle = justdata.load(
        DATASET,
        spec,
        split="train",
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="train",
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
    )
    val_bundle = justdata.load(
        DATASET,
        spec,
        split="val",
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="eval",
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
    )
    print(
        f"train_batches={train_bundle.cardinality} val_batches={val_bundle.cardinality}"
    )
    plot_samples(val_bundle, output_path=args.output, show=not args.no_show)


if __name__ == "__main__":
    main()
