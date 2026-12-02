"""Compute split-safe per-device feature statistics on DCASE 2025 Task 1 dev_train_25."""

from __future__ import annotations

import argparse
from pathlib import Path

import justdata.acoustic  # noqa: F401
from justdata.acoustic.configs import AudioPreset
from justdata.acoustic.dcase2025 import make_source_dataset
from justdata.acoustic.stats import compute_feature_stats
from justdata.core.specs import LoaderOptions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/path/to/dcase"),
        help="Path to the local DCASE 2025 Task 1 dataset directory.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s").replace(
        output_key="inputs"
    )
    # make_source_dataset defaults to mode="train" on "dev_train_25", so pass an explicit
    # eval-mode LoaderOptions to build a deterministic stats bundle without tail drops.
    stats_bundle = make_source_dataset(
        split="dev_train_25",
        source_domain={"device": "A"},
        spec=spec,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="eval",
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
        data_dir=args.data_dir,
    )
    # compute_feature_stats defaults to feature_key="features" and cutpoint="device_frontend",
    # capturing canonical frontend outputs before final output_key layout remapping.
    stats = compute_feature_stats(
        stats_bundle,
        axes=("time",),
        groupby="device",
    )
    for device, summary in sorted(stats.items()):
        print(
            f"device={device} count={summary['count']} "
            f"mean_shape={tuple(summary['mean'].shape)} "
            f"std_shape={tuple(summary['std'].shape)}"
        )


if __name__ == "__main__":
    main()
