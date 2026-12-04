"""Load a Hugging Face audio dataset using the hf: catalog URI."""

from __future__ import annotations

import argparse

import justdata
import justdata.acoustic  # noqa: F401
from justdata.acoustic.configs import AudioPreset
from justdata.core.specs import LoaderOptions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    spec = AudioPreset.from_preset("audio_default_16k_waveform")
    spec = spec.replace(
        label_transform=spec.label_transform.replace(num_classes=35),
    )
    bundle = justdata.load(
        "hf:google/speech_commands?config=v0.02",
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
    print(bundle.describe())
    with bundle.iter_ready() as batches:
        first = next(iter(batches))
    print(
        f"batches={bundle.cardinality} waveform={tuple(first['waveform'].shape)} "
        f"label={tuple(first['label'].shape)}"
    )


if __name__ == "__main__":
    main()
