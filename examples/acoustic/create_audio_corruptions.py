"""Build corrupted DCASE 2025 Task 1 evaluation bundles."""

from __future__ import annotations

import argparse
from pathlib import Path

import xylax.acoustic  # noqa: F401
from xylax.acoustic.configs import AudioPreset
from xylax.acoustic.corruptions import create_audio_corruption_datasets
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
    parser.add_argument("--severity", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--domain",
        choices=("waveform", "spectrogram"),
        default="waveform",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Required cache directory when --domain=spectrogram.",
    )
    args = parser.parse_args()
    if args.cache_dir is not None:
        # The library never creates cache parents (a typo must not silently
        # build a cache in a new tree); this CLI owns its --cache-dir.
        args.cache_dir.mkdir(parents=True, exist_ok=True)

    spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
    corruption_types = ["additive_white_noise", "clipping"]
    corrupted_bundles = create_audio_corruption_datasets(
        from_dcase2025(args.root, split="dev_test"),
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
        corruption_domain=args.domain,
        cache_dir=args.cache_dir,
    )
    for name, bundle in zip(corruption_types, corrupted_bundles, strict=True):
        with bundle.iter_ready() as batches:
            first = next(iter(batches))
        feature_key = spec.output_key or "features"
        print(
            f"corruption={name} batches={bundle.cardinality} "
            f"{feature_key}={tuple(first[feature_key].shape)}"
        )


if __name__ == "__main__":
    main()
