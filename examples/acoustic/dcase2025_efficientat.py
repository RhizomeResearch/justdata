"""Load DCASE 2025 Task 1 with the EfficientAT 32 kHz 1 s preset."""

from __future__ import annotations

import argparse
from pathlib import Path

import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic.configs import AudioPreset
from xylax.acoustic.datasets import from_dcase2025
from xylax.core.specs import LoaderOptions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/path/to/dcase"),
        help="DCASE 2025 Task 1 dataset directory containing the manifest.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
    bundle = xylax.load(
        from_dcase2025(args.root, split="dev_train_25"),
        spec,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="train",
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
    )
    print(bundle.describe())
    with bundle.iter_ready() as batches:
        first = next(iter(batches))
    feature_key = spec.output_key or "features"
    print(
        f"batches={bundle.cardinality} {feature_key}={tuple(first[feature_key].shape)} "
        f"label={tuple(first['label'].shape)}"
    )


if __name__ == "__main__":
    main()
