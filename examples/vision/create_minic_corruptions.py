"""Build corrupted CIFAR-10 evaluation bundles with Mini-C corruptions."""

from __future__ import annotations

import argparse

from justdata.core.specs import LoaderOptions
from justdata.sources import from_hf
import justdata.vision  # noqa: F401
from justdata.vision.minic import create_minic_datasets
from justdata.vision.specs import VisionClassificationSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--severity", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
    corruption_types = ["noise", "blur"]
    # The Hub CIFAR-10 stores images under "img"; project it onto the canonical "image" key.
    cifar10 = from_hf("uoft-cs/cifar10", split="test", columns={"image": "img"})
    corrupted_bundles = create_minic_datasets(
        cifar10,
        spec,
        corruption_types=corruption_types,
        severity=args.severity,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="eval",
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
    )
    for name, bundle in zip(corruption_types, corrupted_bundles, strict=True):
        with bundle.iter_ready() as batches:
            first = next(iter(batches))
        print(
            f"corruption={name} batches={bundle.cardinality} "
            f"image={tuple(first['image'].shape)}"
        )


if __name__ == "__main__":
    main()
