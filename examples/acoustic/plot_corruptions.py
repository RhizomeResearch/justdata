"""Plot audio corruptions at severities 1-5 as log-mel spectrograms of one clip.

``apply_audio_corruption`` renders each (corruption, severity) waveform on the host in
pure NumPy. The waveforms are then served from memory with ``wrap`` and turned into
features by ``justdata.load`` under ``audio_default_32k_logmel128`` (kept at 5 s), so the
spectrograms are what a model would see. The figure shows 11 of the 18 built-in
corruptions; ``list_audio_corruptions()`` lists them all.

Writes ``acoustic-corruptions.jpg`` to ``--output-dir`` (default ``docs/assets``). Needs
``matplotlib`` and the ``[acoustic]`` extra.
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
import soundfile as sf

import justdata
from justdata.acoustic import AudioPreset
from justdata.acoustic.corruptions import apply_audio_corruption
from justdata.core import LoaderOptions
from justdata.sources import wrap

REPO = Path(__file__).resolve().parents[2]
SEVERITIES = (1, 2, 3, 4, 5)
CORRUPTIONS = (
    "additive_pink_noise",
    "background_noise",
    "reverb_rir",
    "device_ir",
    "low_pass",
    "band_pass",
    "codec_compression",
    "clipping",
    "packet_dropout_gaps",
    "pitch_shift",
    "time_stretch",
)


def save_figure(fig: Any, output: Path) -> None:
    """Save ``fig`` as a quality-80 JPEG: spectrogram noise compresses poorly."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80)
    plt.close(fig)
    Image.open(buffer).convert("RGB").save(output, quality=80, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--audio", type=Path, default=REPO / "docs/assets/inputs/clip.flac"
    )
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs/assets")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    clean, sample_rate = sf.read(args.audio, dtype="float32")
    if clean.ndim != 1:
        clean = clean.mean(axis=1)
    records = []
    for index, name in enumerate(CORRUPTIONS):
        records.append(clean)
        for severity in SEVERITIES:
            records.append(
                apply_audio_corruption(
                    clean,
                    name,
                    severity,
                    seed=(args.seed, index),
                    config={"sample_rate": sample_rate},
                )
            )
    source = wrap(
        records,
        adapter=lambda waveform: {"waveform": waveform, "sample_rate": sample_rate},
        dataset_name="clip_corruptions",
        fingerprint=f"clip-corruptions-seed{args.seed}",
    )
    spec = AudioPreset.from_preset("audio_default_32k_logmel128")
    assert spec.layout == "btf"
    spec = spec.replace(
        input_duration=5.0, segment=spec.segment.replace(clip_duration=5.0)
    )
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=len(records), mode="eval", num_workers=0
        ),
    )
    step = jax.jit(bundle.device_transform)
    with bundle.iter_device() as batches:
        features = np.asarray(step(next(iter(batches)), bundle.run_key)["features"])
    features = features.reshape(
        len(CORRUPTIONS), len(SEVERITIES) + 1, *features.shape[1:]
    )
    low, high = np.percentile(features[0, 0], (1.0, 99.5))

    fig, axes = plt.subplots(
        len(CORRUPTIONS),
        len(SEVERITIES) + 1,
        figsize=(11, 1.0 * len(CORRUPTIONS)),
        squeeze=False,
    )
    for row, name in enumerate(CORRUPTIONS):
        for col in range(len(SEVERITIES) + 1):
            axes[row, col].imshow(
                features[row, col].T,
                origin="lower",
                aspect="auto",
                cmap="magma",
                vmin=low,
                vmax=high,
            )
        axes[row, 0].set_ylabel(name, fontsize=7)
    axes[0, 0].set_title("clean", fontsize=9)
    for col, severity in enumerate(SEVERITIES, start=1):
        axes[0, col].set_title(f"severity {severity}", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "acoustic-corruptions.jpg"
    save_figure(fig, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
