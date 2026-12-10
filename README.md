# xylax

A JAX- and Grain-native multimodal data pipeline library with a modality-neutral core and first-class computer vision,
acoustic, text, and vision+text recipes. `xylax` separates **JAX-free Grain + NumPy host ingestion** (`xylax.core`,
`xylax.vision.host`, `xylax.acoustic.host`, `xylax.text.host`, `xylax.multimodal.host`) from **pure-JAX device
execution** (`xylax.jax`, `xylax.vision.device`, `xylax.acoustic.device`) across CPU, single-GPU, multi-GPU, and
multi-host GPU/TPU topologies — with **zero `tensorflow`, `torch`, or `torchcodec`** in runtime dependencies.

**Why xylax?** The name comes from the *xylem*, the vascular tissue that draws raw water and minerals up from a plant's
roots and delivers them to every leaf. `xylax` plays the same role for training: it draws raw records from the soil of
your datasets (local files, Arrow snapshots, Hugging Face, TFDS), decodes and conditions them on the host, and delivers
ready batches to each accelerator, at a steady flow that keeps the device fed.

______________________________________________________________________

## Installation

**Requirements:** Python 3.11–3.13. Install platform-neutral base `xylax` alongside your preferred JAX accelerator
plugin (`jax[cuda12]`, `jax[tpu]`, or CPU `jax`), plus the extras you need:

```bash
pip install "xylax[vision,hf]"
# or for audio workloads:
pip install "xylax[acoustic,hf]"
# or for standalone text / multimodal vision+text:
pip install "xylax[text]"
pip install "xylax[vision,text]"
```

| Extra / Layer       | Packages                                                                                                                     | Purpose                                                                                                                                                                      |
| :------------------ | :--------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base (`xylax`)      | `grain`, `numpy`, `pyarrow`, `jax`, `loguru`, `filelock`, `threadpoolctl`                                                    | Modality-neutral core, Grain host engine, Arrow IPC storage/cache/replay, zero-dependency pretokenized text, and pure-JAX runtime. Zero `tensorflow`, `torch`, `torchcodec`. |
| `[vision]`          | `pillow`, `opencv-python-headless`                                                                                           | `uint8` image decode with header guards, `timm`-parity crops, host CPU Pillow RA/TA, recorded dense geometry, OpenCV `restore_dense_scores`, and `2.0.0` vision corruptions. |
| `[acoustic]`        | `soundfile`, `soxr`                                                                                                          | Torch-free WAV/FLAC/OGG decoding (with 256 MiB / 67M-sample guard) and GIL-releasing `soxr` resampling.                                                                      |
| `[acoustic-ffmpeg]` | `av` (PyAV)                                                                                                                  | Optional torch-free demuxer for MP4/M4A/AAC/WebM/Opus audio containers.                                                                                                      |
| `[text]`            | `tokenizers`, `huggingface-hub`                                                                                              | Standalone Rust tokenization with cryptographic SHA-256 provenance, Rayon worker clamping, and zero `transformers`/`torch`/`PIL` dependencies.                               |
| `[hf]`              | `datasets`, `huggingface-hub`                                                                                                | Memory-mapped Hugging Face sources (`xylax.sources.from_hf` and `hf:` URIs, vision/audio/text/multimodal) with `Image`/`Audio` cast to `decode=False`; `shift:` downloads.   |
| `[tfds]`            | `tensorflow-datasets`, `array-record`                                                                                        | Optional `xylax.sources.from_tfds` / `tfds:` reader for prepared ArrayRecord TFDS splits (no runtime TensorFlow; `array-record` is skipped on Windows).                      |
| `[tfds-audio]`      | `[tfds]`, `tensorflow-cpu` (x86_64 Linux) or `tensorflow` (arm64)                                                            | TFDS `Audio` datasets (TFDS restores them only with TensorFlow): imported once in the main process, runs no TF op, sees no accelerator; workers stay TF-free.                |
| `[wilds]`           | `wilds`                                                                                                                      | Optional `wilds:` image classification sources (Camelyon17, FMoW, iWildCam, RxRx1); keeps `torch` confined to main-process manifest construction.                            |
| `[golden]`          | `torch`, `torchaudio`, `torchlibrosa`, `opencv-python-headless`                                                              | Opt-in external-oracle certification suite only. Declared conflicting with `[wilds]` in `[tool.uv] conflicts` so `uv sync --extra golden` uses `pytorch-cpu` wheels cleanly. |
| `[dev]`             | `pytest`, `datasets`, `huggingface-hub`, `tokenizers`, `pillow`, `opencv-python-headless`, `soundfile`, `soxr`, `matplotlib` | Test and example convenience extra mirroring the `dev` dependency group (without the lint tools) for `pip` users running the test suite or `examples/`.                      |

> Downstream `pip` users installing `xylax[golden]` should pass `--extra-index-url https://download.pytorch.org/whl/cpu`
> if CPU-only PyTorch wheels are desired, since `pip` does not read `[tool.uv.sources]`.

______________________________________________________________________

## Quickstart

A pipeline combines a **source** (a catalog URI or a Python builder such as `xylax.sources.from_folder`), a **spec**
(usually a built-in preset tuned with `.replace(...)`), and **`LoaderOptions`** (batch size, mode, seed, workers).
`xylax.load` compiles them into a `PipelineBundle` whose iterators yield JAX batches:

```python
import xylax
import xylax.vision  # registers vision presets and URI source loaders
from xylax.core import LoaderOptions
from xylax.sources import from_hf
from xylax.vision import VisionClassificationSpec


def main() -> None:
    bundle = xylax.load(
        # CIFAR-10 on the Hugging Face Hub names its image column "img".
        from_hf("uoft-cs/cifar10", split="train", columns={"image": "img"}),
        VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10),
        loader_options=LoaderOptions(global_batch_size=128, mode="train", seed=42),
    )
    print(bundle.describe())
    with bundle.iter_ready(epoch=0) as batches:
        for batch in batches:
            images = batch["image"]  # float32 [128, 3, 32, 32] on the JAX device
            labels = batch["label"]  # float32 [128, 10]: Mixup/CutMix + label smoothing
            break


if __name__ == "__main__":
    main()  # host transforms run in spawned workers, which re-import this script
```

Switch to `mode="eval"` for deterministic evaluation that keeps every example (the last batch is padded and flagged by
`batch["padding_mask"]`). [docs/getting_started.md](docs/getting_started.md) explains the pieces, the fused `jax.jit`
training loop, sharding, and mid-epoch resume.

______________________________________________________________________

## Gallery

The figures below are rendered by the scripts in [examples/](examples/README.md#figures) from one CC0 photo and one CC0
audio clip, through the same `xylax.load` pipelines you train with.

|                         Training augmentations (five presets)                         |                   Segmentation views (semantic and panoptic)                   |
| :-----------------------------------------------------------------------------------: | :----------------------------------------------------------------------------: |
|    ![Image augmentations under five presets](docs/assets/vision-augmentations.jpg)    |       ![Segmentation preset views](docs/assets/vision-segmentation.jpg)        |
|                            **Scene condition corruptions**                            |                  **Acoustic frontends of every model family**                  |
| ![Scene condition corruptions at strengths 1 to 5](docs/assets/vision-conditions.jpg) | ![One clip through six acoustic frontends](docs/assets/acoustic-frontends.jpg) |

More in [vision.md](docs/vision.md) (DINOv2 crops, image corruptions) and [acoustic.md](docs/acoustic.md) (spectrogram
augmentations, audio corruptions).

______________________________________________________________________

## What's inside

| Feature                                                                                                             | Docs                                                                                                                            | Examples                                                                                                                 |
| :------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------- |
| Sources: folders, CSV/TSV/JSONL manifests, in-memory data, Arrow/Parquet, Hugging Face, TFDS, any Python sequence   | [sources.md](docs/sources.md)                                                                                                   | [examples/sources/](examples/README.md#sources)                                                                          |
| Ready-made recipes for CIFAR, ImageNet, WILDS, SHIFT, Speech Commands, ESC-50, AudioSet, DCASE, ...                 | [datasets.md](docs/datasets.md)                                                                                                 | [`popular_datasets.py`](examples/README.md#popular-datasets), [`shift_multitask.py`](examples/vision/shift_multitask.py) |
| Image classification, DINOv2, dense targets (semantic, panoptic, instances, depth, flow, camera), 40 vision presets | [vision.md](docs/vision.md)                                                                                                     | [`plot_augmentations.py`](examples/vision/plot_augmentations.py)                                                         |
| Audio decoding, pure-JAX frontends certified against reference models, 34 acoustic presets                          | [acoustic.md](docs/acoustic.md)                                                                                                 | [`plot_frontends.py`](examples/acoustic/plot_frontends.py)                                                               |
| Standalone text tokenization, long-doc windowing, UK-LEX builder, 4 text presets                                    | [text.md](docs/text.md)                                                                                                         | [`uk_lex_and_text_classification.py`](examples/text/uk_lex_and_text_classification.py)                                   |
| Multimodal vision+text composition (`VisionTextSpec`), CLIP/SigLIP 2/BiomedCLIP, MM-IMDb, 4 multimodal presets      | [multimodal.md](docs/multimodal.md)                                                                                             | [`vision_text_benchmarks.py`](examples/multimodal/vision_text_benchmarks.py)                                             |
| Versioned image and audio corruption benchmarks                                                                     | [vision.md §10](docs/vision.md#10-versioned-image-corruptions), [acoustic.md §8](docs/acoustic.md#8-audio-corruption-benchmark) | [`plot_corruptions.py`](examples/vision/plot_corruptions.py)                                                             |
| JAX training loops, multi-device sharding, deterministic mid-epoch resume                                           | [getting_started.md](docs/getting_started.md)                                                                                   | [`equinox_training_loop.py`](examples/vision/equinox_training_loop.py)                                                   |
| Content-pinned inventories, stage caches, metadata sidecars                                                         | [inventory.md](docs/inventory.md)                                                                                               | [`lars_local_inventory.py`](examples/vision/lars_local_inventory.py)                                                     |
| Preset catalog, preset hashes, executed-config records                                                              | [presets.md](docs/presets.md)                                                                                                   |                                                                                                                          |
| DCASE 2025 Task 1 with split-leakage guards                                                                         | [dcase2025.md](docs/dcase2025.md)                                                                                               | [`dcase2025_efficientat.py`](examples/acoustic/dcase2025_efficientat.py)                                                 |
| Custom URI schemes, corruptions, frontends; dataset statistics                                                      | [extending.md](docs/extending.md)                                                                                               | [`custom_uri_scheme.py`](examples/sources/custom_uri_scheme.py)                                                          |

The full documentation index is [docs/README.md](docs/README.md), and [docs/api.md](docs/api.md) maps every public
module. Benchmarks are in [benchmarks/README.md](benchmarks/README.md).

______________________________________________________________________

## Development and Releases

This project uses [devenv](https://devenv.sh/) (Nix-based, pinning Python 3.12) with `uv` for dependency management:

```bash
devenv shell                                  # enter the development environment
direnv allow                                  # approve automatic devenv activation once
uv sync                                       # install/update development dependencies
uv run pytest                                 # run default test suite (excludes golden)
XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest \
    tests/test_device_prefetch_sharding.py    # 4-device sharding & 2-process multi-host tests
sh tests/doctor/test_lint.sh                  # Ruff (incl. TID251), mdformat, and strict ty check
sh tests/doctor/test_package_support.sh       # build & verify zero-TF/torch extras
```

`tests/test_examples.py` (part of the default suite) runs every example's `--help` and every offline example. After
changing something a docs figure shows, regenerate the figures with the `plot_*.py` scripts listed in
[examples/README.md](examples/README.md#figures).

CI runs `lint` (`sh tests/doctor/test_lint.sh`), `test` (the default `devenv test` suite, offline, plus the 4-device
sharding tests), Python 3.11–3.13 `package-support` checks, `sources-optional` (the Hugging Face and TFDS backends on
local fixtures), `sources-tfds-audio` (TFDS `Audio` datasets with TensorFlow), the scheduled or manual non-blocking
`live-sources` smoke tests against upstream catalogs, and the manual 38-test `golden` job
(`check_report.py --expected 38`). Tag pipelines publish wheels and sdists to [PyPI](https://pypi.org/project/xylax/)
via GitLab trusted publishing after `build:distribution` and `golden` pass. Before tagging, update `pyproject.toml`,
`src/xylax/__init__.py`, and `CHANGELOG.md`, and relock `uv.lock` with the CI-pinned `uv@0.11.16`.
