"""Load ESC-50 from its CSV manifest and Speech Commands from the Hugging Face Hub.

ESC-50 (``ESC-50-master/``) ships ``audio/*.wav`` clips and ``meta/esc50.csv`` with
``filename``, ``fold``, ``target``, and ``category`` columns; ``fold`` serves as the
split column, so folds 1-4 train and fold 5 evaluates. Speech Commands v0.02 loads
through ``from_hf`` with its audio kept undecoded until the host pipeline decodes it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import justdata
import justdata.acoustic  # noqa: F401
from justdata.acoustic.presets import (
    ast_esc50_16k_5s_fbank128,
    ast_speechcommands_16k_1s_fbank128,
)
from justdata.core.specs import LoaderOptions
from justdata.sources import from_hf, from_manifest


def esc50_sources(root: Path, folds: list[str]) -> list[Any]:
    return [
        from_manifest(
            root / "meta" / "esc50.csv",
            base_dir=root / "audio",
            split_column="fold",
            split=fold,
            columns={"path": "filename", "label": "target"},
            metadata_columns=["category"],
            dataset_name="esc50",
        )
        for fold in folds
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=("esc50", "speech_commands"), default="esc50"
    )
    parser.add_argument(
        "--esc50-root",
        type=Path,
        default=Path("ESC-50-master"),
        help="Extracted ESC-50 repository holding audio/ and meta/.",
    )
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    if args.dataset == "esc50":
        folds = ["1", "2", "3", "4"] if args.mode == "train" else ["5"]
        source: Any = esc50_sources(args.esc50_root, folds)
        spec = ast_esc50_16k_5s_fbank128()
    else:
        split = "train" if args.mode == "train" else "validation"
        source = from_hf("google/speech_commands", config_name="v0.02", split=split)
        spec = ast_speechcommands_16k_1s_fbank128()
        num_classes = source.dataset.features["label"].num_classes
        spec = spec.replace(
            label_transform=spec.label_transform.replace(num_classes=num_classes),
        )

    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode=args.mode,
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
    )
    print(bundle.describe())
    with bundle.iter_ready() as batches:
        first = next(iter(batches))
    print(
        f"dataset={args.dataset} batches={bundle.cardinality} "
        f"features={tuple(first['features'].shape)} label={tuple(first['label'].shape)}"
    )


if __name__ == "__main__":
    main()
