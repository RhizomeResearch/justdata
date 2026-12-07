"""Compute exact float64 Welford per-channel mean and std over CIFAR-10."""

from __future__ import annotations

import argparse

import xylax
from xylax.core.specs import LoaderOptions
from xylax.sources import from_hf
import xylax.vision  # noqa: F401
from xylax.vision.specs import VisionClassificationSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    # Disable dataset normalization so statistics are measured on raw [0, 1] RGB images.
    spec = VisionClassificationSpec.from_preset("cifar10").replace(
        num_classes=10,
        normalize_image=False,
    )
    # The Hub CIFAR-10 stores images under "img"; project it onto the canonical "image" key.
    cifar10 = from_hf("uoft-cs/cifar10", split="train", columns={"image": "img"})
    bundle = xylax.load(
        cifar10,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="eval",
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
    )
    stats = xylax.compute_feature_stats(
        bundle,
        feature_key="image",
        axes=(0, 2, 3),
        groupby=None,
    )
    summary = stats["all"]
    print(
        f"count={summary['count']} mean={summary['mean'].tolist()} "
        f"std={summary['std'].tolist()}"
    )


if __name__ == "__main__":
    main()
