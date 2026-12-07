"""Plot one clip through every model family's acoustic frontend.

Each row loads the same clip with ``justdata.load`` under a built-in preset (EfficientAT,
AST, CED, PANNs) or a generic preset whose ``FrontendConfig`` is swapped for MFCC or PCEN,
and draws the device features of one eval batch. Presets keep their own sample rate,
clip length (5 s clips are zero-padded to 10 s), mel scale, and normalization, which is
why the rows differ in size, range, and padding.

Writes ``acoustic-frontends.jpg`` to ``--output-dir`` (default ``docs/assets``). Needs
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
import justdata.acoustic  # noqa: F401 - registers acoustic presets
from justdata.acoustic import AudioPreset, FrontendConfig, LogCompressionConfig
from justdata.core import LoaderOptions
from justdata.sources import from_records

REPO = Path(__file__).resolve().parents[2]
PRESETS = (
    "efficientat_32k_10s_logmel128",
    "ast_esc50_16k_5s_fbank128",
    "ced_base_16k_logmel64",
    "panns_cnn14_32k_10s_logmel64",
)


def save_figure(fig: Any, output: Path) -> None:
    """Save ``fig`` as a quality-80 JPEG: spectrogram noise compresses poorly."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80)
    plt.close(fig)
    Image.open(buffer).convert("RGB").save(output, quality=80, optimize=True)


def to_freq_time(features: np.ndarray, layout: str) -> np.ndarray:
    """Return one example's features as ``[frequency, time]`` for ``imshow``."""
    if layout == "btf":
        return features.T
    if layout == "bft":
        return features
    if layout == "bcft":
        return features[0]
    if layout == "btfc":
        return features[..., 0].T
    raise ValueError(f"{layout!r} is not a feature layout")


def first_features(source: Any, spec: AudioPreset) -> np.ndarray:
    """Load ``source`` with ``spec`` in eval mode and return the first example's features."""
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
    )
    step = jax.jit(bundle.device_transform)
    with bundle.iter_device() as batches:
        batch = step(next(iter(batches)), bundle.run_key)
    return to_freq_time(np.asarray(batch["features"][0]), spec.layout)


def generic_spec(frontend_name: str) -> tuple[str, AudioPreset]:
    """Swap the frontend of the generic 32 kHz preset, kept at 5 s."""
    base = AudioPreset.from_preset("audio_default_32k_logmel64")
    if frontend_name == "mfcc":
        frontend = FrontendConfig(
            name="mfcc",
            stft=base.frontend.stft,
            mel=base.frontend.mel,
            log=LogCompressionConfig(kind="log", amin=1e-6),
            n_mfcc=20,
        )
    else:
        frontend = FrontendConfig(
            name="pcen_mel",
            stft=base.frontend.stft,
            mel=base.frontend.mel,
            log=LogCompressionConfig(kind="pcen"),
        )
    spec = base.replace(
        frontend=frontend,
        input_duration=5.0,
        segment=base.segment.replace(clip_duration=5.0),
    )
    return f"audio_default_32k + {frontend_name}", spec


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--audio", type=Path, default=REPO / "docs/assets/inputs/clip.flac"
    )
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs/assets")
    args = parser.parse_args()

    source = from_records(
        [{"path": str(args.audio), "label": 0}],
        path_columns=("path",),
        dataset_name="clip",
    )
    rows = [(name, AudioPreset.from_preset(name)) for name in PRESETS]
    rows += [generic_spec("mfcc"), generic_spec("pcen_mel")]

    waveform, sample_rate = sf.read(args.audio, dtype="float32", always_2d=True)
    fig, axes = plt.subplots(
        len(rows) + 1,
        1,
        figsize=(9, 1.9 * (len(rows) + 1)),
        gridspec_kw={"height_ratios": (0.7, *([1.0] * len(rows)))},
    )
    time = np.arange(len(waveform)) / sample_rate
    axes[0].plot(time, waveform.mean(axis=1), linewidth=0.4, color="#2a6fbb")
    axes[0].set_xlim(0, time[-1])
    axes[0].set_title(f"input waveform ({sample_rate} Hz)", fontsize=9)
    axes[0].set_xlabel("seconds", fontsize=8)
    for ax, (title, spec) in zip(axes[1:], rows, strict=True):
        features = first_features(source, spec)
        image = ax.imshow(features, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(
            f"{title} ({spec.frontend.name}, {features.shape[0]} x {features.shape[1]})",
            fontsize=9,
        )
        ax.set_ylabel("bin", fontsize=8)
        fig.colorbar(image, ax=ax, pad=0.01)
    axes[-1].set_xlabel("frame", fontsize=8)
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "acoustic-frontends.jpg"
    save_figure(fig, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
