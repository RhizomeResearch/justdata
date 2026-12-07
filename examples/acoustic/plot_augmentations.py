"""Plot acoustic training augmentations of one clip, configured through ``train_augment``.

Each row loads the clip as identical records under ``audio_default_32k_logmel128``
(kept at 5 s) with a different ``train_augment`` mapping, and plots one training batch:
every record is an independent draw. Waveform augmentations run on the host before the
frontend; spectrogram augmentations run on the device after it. Batch mixers (Mixup,
WavMix, CutMix, MixStyle) are left out because mixing identical records shows nothing.

Writes ``acoustic-augmentations.jpg`` to ``--output-dir`` (default ``docs/assets``).
Needs ``matplotlib`` and the ``[acoustic]`` extra.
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
import justdata.acoustic  # noqa: F401 - registers acoustic presets
from justdata.acoustic import AudioPreset
from justdata.core import LoaderOptions
from justdata.sources import from_records

REPO = Path(__file__).resolve().parents[2]
ROWS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("no augmentation", {}),
    (
        "host waveform:\ngain, shift, noise",
        {
            "random_gain": {"prob": 1.0, "min_db": -12.0, "max_db": 6.0},
            "time_shift": {"prob": 1.0, "max_shift_seconds": 1.5},
            "additive_noise": {
                "prob": 1.0,
                "snr_db_min": 0.0,
                "snr_db_max": 10.0,
                "noise_kind": "pink",
            },
        },
    ),
    (
        "device:\nspec_augment",
        {
            "spec_augment": {
                "freq_mask_max_width": 24,
                "time_mask_max_width": 60,
                "num_freq_masks": 2,
                "num_time_masks": 2,
            }
        },
    ),
    (
        "device: time roll,\nmel-bin shift",
        {
            "spectrogram_time_roll": {"max_shift": 150},
            "mel_bin_shift": {"max_bins": 10},
        },
    ),
    (
        "device: time-frequency\nerasing",
        {"time_frequency_erasing": {"max_time_width": 120, "max_freq_width": 40}},
    ),
    (
        "device: random EQ,\n3 bands of ±12 dB",
        {
            "random_eq": {
                "num_bands": 3,
                "min_db": -12.0,
                "max_db": 12.0,
                "min_band_width": 8,
                "max_band_width": 32,
            }
        },
    ),
)


def save_figure(fig: Any, output: Path) -> None:
    """Save ``fig`` as a quality-80 JPEG: spectrogram noise compresses poorly."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80)
    plt.close(fig)
    Image.open(buffer).convert("RGB").save(output, quality=80, optimize=True)


def draw_features(
    source: Any, spec: AudioPreset, batch_size: int, seed: int
) -> np.ndarray:
    """Return the first training batch's features as ``[batch, time, frequency]``."""
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=batch_size, mode="train", seed=seed, num_workers=0
        ),
    )
    step = jax.jit(bundle.device_transform)
    with bundle.iter_device() as batches:
        batch = step(next(iter(batches)), bundle.run_key)
    return np.asarray(batch["features"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--audio", type=Path, default=REPO / "docs/assets/inputs/clip.flac"
    )
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs/assets")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    source = from_records(
        [{"path": str(args.audio), "label": 0}] * args.samples,
        path_columns=("path",),
        dataset_name="clip",
    )
    base = AudioPreset.from_preset("audio_default_32k_logmel128")
    assert base.layout == "btf"
    base = base.replace(
        input_duration=5.0, segment=base.segment.replace(clip_duration=5.0)
    )

    fig, axes = plt.subplots(
        len(ROWS),
        args.samples,
        figsize=(4.2 * args.samples, 1.9 * len(ROWS)),
        squeeze=False,
    )
    color_range: tuple[float, float] | None = None
    for row, (title, train_augment) in enumerate(ROWS):
        spec = base.replace(train_augment=train_augment)
        features = draw_features(source, spec, args.samples, args.seed + row)
        if color_range is None:
            # One color scale for every panel, taken from the unaugmented row.
            low, high = np.percentile(features, (1.0, 99.5))
            color_range = (float(low), float(high))
        for col, example in enumerate(features):
            axes[row, col].imshow(
                example.T,
                origin="lower",
                aspect="auto",
                cmap="magma",
                vmin=color_range[0],
                vmax=color_range[1],
            )
        axes[row, 0].set_ylabel(title, fontsize=8)
    for col in range(args.samples):
        axes[0, col].set_title(f"record {col}", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "acoustic-augmentations.jpg"
    save_figure(fig, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
