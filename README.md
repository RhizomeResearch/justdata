# justdata

A JAX- and Grain-native multimodal data pipeline library with a modality-neutral core and first-class computer vision
and acoustic recipes. `justdata` separates **JAX-free Grain + NumPy host ingestion** (`justdata.core`,
`justdata.vision.host`, `justdata.acoustic.host`) from **pure-JAX device execution** (`justdata.jax`,
`justdata.vision.device`, `justdata.acoustic.device`) across CPU, single-GPU, multi-GPU, and multi-host GPU/TPU
topologies — with **zero `tensorflow`, `torch`, or `torchcodec`** in runtime dependencies.

> Upgrading from v1.x? See the [v2.0 Migration Guide](docs/migration_v2.md). Users requiring TensorFlow or v1 APIs
> should pin `justdata>=1.7,<2.0`.

______________________________________________________________________

## Table of Contents

1. [Installation](#installation)
1. [Architecture](#architecture)
1. [Core Public API](#core-public-api)
1. [Quickstarts](#quickstarts)
   - [Vision Classification](#vision-classification)
   - [Equinox and JAX Training Loop with Mid-Epoch Replay](#equinox-and-jax-training-loop-with-mid-epoch-replay)
   - [Dense Semantic and Panoptic Segmentation](#dense-semantic-and-panoptic-segmentation)
   - [Self-Supervised Learning (DINOv2)](#self-supervised-learning-dinov2)
   - [Acoustic and DCASE 2025 Pipelines](#acoustic-and-dcase-2025-pipelines)
   - [Corruption Benchmarks](#corruption-benchmarks)
1. [Sources, Caching, Metadata, and Debugging](#sources-caching-metadata-and-debugging)
1. [Documentation](#documentation)
1. [Development and Releases](#development-and-releases)

______________________________________________________________________

## Installation

**Requirements:** Python 3.11–3.13. Install platform-neutral base `justdata` alongside your preferred JAX accelerator
plugin (`jax[cuda12]`, `jax[tpu]`, or CPU `jax`), plus the extras you need:

```bash
pip install "justdata[vision,hf]"
# or for audio workloads:
pip install "justdata[acoustic,hf]"
```

| Extra / Layer       | Packages                                                                  | Purpose                                                                                                                                                                      |
| :------------------ | :------------------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base (`justdata`)   | `grain`, `numpy`, `pyarrow`, `jax`, `loguru`, `filelock`, `threadpoolctl` | Modality-neutral core, Grain host engine, Arrow IPC v2 storage/cache/replay, and pure-JAX runtime. Zero `tensorflow`, `torch`, `torchcodec`, or `scipy`.                     |
| `[vision]`          | `pillow`, `opencv-python-headless`                                        | `uint8` image decode with header guards, `timm`-parity crops, host CPU Pillow RA/TA, recorded dense geometry, OpenCV `restore_dense_scores`, and `2.0.0` vision corruptions. |
| `[acoustic]`        | `soundfile`, `soxr`                                                       | Torch-free WAV/FLAC/OGG decoding (with 256 MiB / 67M-sample guard) and GIL-releasing `soxr` resampling.                                                                      |
| `[acoustic-ffmpeg]` | `av` (PyAV)                                                               | Optional torch-free demuxer for MP4/M4A/AAC/WebM/Opus audio containers.                                                                                                      |
| `[hf]`              | `datasets`                                                                | Memory-mapped Hugging Face catalog sources (`hf:` and `hf_audio:`), forcing `Image(decode=False)` and `Audio(decode=False)`.                                                 |
| `[tfds]`            | `tensorflow-datasets`, `array-record`                                     | Optional `tfds:` wrapper for pre-built ArrayRecord TFDS splits (no runtime TensorFlow required for pre-built ArrayRecord).                                                   |
| `[wilds]`           | `wilds`                                                                   | Optional `wilds:` image classification sources (Camelyon17, FMoW, iWildCam, RxRx1); keeps `torch` confined to main-process manifest construction.                            |
| `[golden]`          | `torch`, `torchaudio`, `torchlibrosa`, `opencv-python-headless`           | Opt-in external-oracle certification suite only. Declared conflicting with `[wilds]` in `[tool.uv] conflicts` so `uv sync --extra golden` uses `pytorch-cpu` wheels cleanly. |

> Downstream `pip` users installing `justdata[golden]` should pass
> `--extra-index-url https://download.pytorch.org/whl/cpu` if CPU-only PyTorch wheels are desired, since `pip` does not
> read `[tool.uv.sources]`.

______________________________________________________________________

## Architecture

Every `justdata` v2.0 pipeline crosses a strict **one-way Host-to-Device (H2D) boundary**:

```text
[RecordSource: Arrow IPC / mmap HF Arrow / Local Files & Manifests / Zenodo / WILDS / ArrayRecord]
   |  (Grain MapDataset + stateless O(1) Feistel shuffle + sentinel -1 tail pad
   |   + block-interleaved global-batch sharding; spawned workers with threadpool clamping)
   v
[HostStage (JAX-free: justdata.core, vision.host, acoustic.host)]
   |  1. host_preprocess (deterministic: decode, header/byte guards, format norm, soxr resample, vision eval
   |                      views/crops, non-stochastic crops, eval-mode dense geometry and compact int16 targets)
   |  2. host_augment    (stochastic crops, CPU Pillow RA/TA, train-mode recorded dense geometry and compact int16
   |                      targets, vision corruptions, waveform augmentations/corruptions -> audio segmentation +
   |                      waveform_length)
   v
[Worker Batching & Selective SharedMemoryArray (>= 64 KiB leaves; zero strings over IPC)]
   |
   |  === SINGLE ASYNC ONE-WAY H2D (Double-Buffered DevicePrefetcher) ===>
   |      Per-leaf NamedSharding ([B, ...] sharded; rank-0 scalars replicated)
   v
[DeviceStage (Pure JAX: justdata.jax, vision.device, acoustic.device)]
   |  - Vision:   uint8 -> float32 / 255.0 -> photometrics / DINOv2 (9x9 separable GaussianBlur)
   |              -> normalize -> optional NHWC->NCHW -> RandomErasing -> zero-collective [D, B_local]
   |              padding_mask-aware Mixup/CutMix (or PrepareLabelsOp) -> late ExpandTargetIndexMapOp
   |  - Acoustic: optional pre-STFT WavMix / AST waveform mix -> Precision.HIGHEST STFT/Mel/LogMel/
   |              MFCC/PCEN/Kaldi/EfficientAT/AST (valid_frames zero-mask; cutpoint="device_frontend")
   |              -> norm -> SpecAugment -> layout -> Patchout (AST: SpecAugment -> norm -> noise/roll -> layout)
   |              -> AudioMixup / CutMix / MixStyle -> dtype cast -> labels
   v
[JAX / Equinox Model Forward + Backward Step]
   (Dense eval only: compact logits D2H -> host OpenCV restore_dense_scores / restore_dense_predictions)
```

Key architectural guarantees:

- **Acyclic host-worker firewall:** `justdata.core`, `justdata.vision.host`, and `justdata.acoustic.host` contain zero
  `jax`, `jaxlib`, or `scipy` imports (enforced by Ruff `TID251` and subprocess tests). Spawned Grain workers lock JAX
  to CPU and assert zero GPU/TPU XLA backends are initialized.
- **4× smaller image PCIe traffic & compact dense targets:** Images cross H2D as `uint8`, scaling and normalizing on
  device. Dense panoptic/semantic masks cross as 2D `int16` `target_index_map` and expand into 4D boolean masks at the
  end of `DeviceStage`.
- **Locked CPU Pillow RA/TA backend:** `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` run on host CPU Pillow
  inside Grain workers (`justdata.vision.host.auto_augment`), eliminating GPU/TPU step-time overhead while running
  pointwise photometrics, DINOv2 9×9 separable blur, normalization, `RandomErasing`, and batch mixing fused on device.
- **Zero-collective GSPMD mixing:** Under default `mixing_scope="per_device"`, all mixers (`MixupCutMixOp`, `WavMix`,
  `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`, `BatchMixStyle`) `vmap` over `[D, B_local, ...]` using fixed-step
  log-space Marsaglia-Tsang `sample_beta` — emitting **zero cross-device HLO collectives** under `NamedSharding`.
- **Topology-agnostic determinism:** Host transforms derive `PCG64` RNGs from
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)` and device ops fold coordinates into
  `bundle.run_key`, so `num_workers=0`, multiprocess workers, multi-GPU, and mid-epoch `ReplayState` v2 resumes produce
  identical streams.

______________________________________________________________________

## Core Public API

All primary entrypoints are lazily re-exported from top-level `justdata` (preserving host isolation until JAX runtime
functions are accessed):

| Symbol                                     | Module                             | Description                                                                                                                   |
| :----------------------------------------- | :--------------------------------- | :---------------------------------------------------------------------------------------------------------------------------- |
| `justdata.load(...)`                       | `justdata.jax.loader`              | Compile a source, split, `PipelineSpec`, and `LoaderOptions` into an immutable `PipelineBundle`.                              |
| `justdata.load_inventory(...)`             | `justdata.jax.loader`              | Load an `AdmittedInventory` into a `PipelineBundle` (post-admission `pre_filter` is forbidden).                               |
| `justdata.load_replay_epoch(...)`          | `justdata.jax.loader`              | Build or resume a committed-batch `ReplayEpoch(bundle, state, remaining_batches, remaining_examples)` in $O(1)$.              |
| `justdata.admit_inventory(...)`            | `justdata.core.inventory`          | Offline SHA-256 asset verification, schema/domain validation, and atomic Arrow IPC v2 snapshot creation.                      |
| `justdata.open_inventory(...)`             | `justdata.core.inventory`          | Verify and lazily open a completed `justdata.inventory.v2` snapshot without original sources.                                 |
| `justdata.compute_feature_stats(...)`      | `justdata.jax.stats`               | Single-host eval-mode `float64` Welford statistics with main-process `groupby` metadata joins.                                |
| `justdata.create_corruption_datasets(...)` | `justdata.corruptions`             | Cross-modal corruption benchmark builder dispatching to vision Mini-C or acoustic waveform/spectrogram datasets.              |
| `PipelineBundle`                           | `justdata.jax.loader`              | Immutable descriptor exposing `iter_host()`, `iter_device()`, `iter_ready()`, `device_transform`, `config`, `describe()`.     |
| `LoaderOptions` / `TopologySpec`           | `justdata.core.specs`              | Single owner of runtime batching/seed/worker options and host/device shard topology (`topology_from_jax()`).                  |
| `CachePolicy` / `inspect_cache`            | `justdata.core.cache`              | Eager, quota-bounded, auto-gated stage-typed Arrow IPC v2 disk caches (`host_preprocessed`, `host_ready`, `device_frontend`). |
| `MetadataFilter` / `MetadataSidecar`       | `justdata.core.{filters,metadata}` | Serializable pre-index metadata filtering (`filter_by_metadata`, `groupby_metadata`) and main-process JSONL sidecars.         |

Import `justdata.vision` or `justdata.acoustic` before resolving built-in presets or URI source loaders (`hf:`,
`hf_audio:`, `zenodo:`, `local_audio:`, `dcase2025:`, `dcase2025_task1`, `wilds:`, `tfds:`).

______________________________________________________________________

## Quickstarts

### Vision Classification

Presets are frozen `PipelineSpec` dataclasses customized cleanly with `.replace(...)`:

```python
import justdata
import justdata.vision  # registers vision presets and URI source loaders
from justdata.core import LoaderOptions
from justdata.vision import VisionClassificationSpec

spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)

train_bundle = justdata.load(
    "hf:cifar10",
    "train",
    spec,
    loader_options=LoaderOptions(global_batch_size=128, mode="train", seed=42),
)
print(train_bundle.describe())

with train_bundle.iter_ready(epoch=0) as batches:
    for batch in batches:
        images = batch["image"]  # float32 [128, 3, 32, 32] on JAX device
        labels = batch["label"]  # float32 [128, 10] (Mixup/CutMix + label smoothing)
        padding_mask = batch["padding_mask"]  # bool [128]
        break
```

The same `spec` drives deterministic evaluation by switching `mode="eval"` (which defaults `drop_remainder=False` and
retains every real example with `padding_mask=True`):

```python
val_bundle = justdata.load(
    "hf:cifar10",
    "test",
    spec,
    loader_options=LoaderOptions(global_batch_size=256, mode="eval", seed=0),
)
```

### Equinox and JAX Training Loop with Mid-Epoch Replay

For maximum throughput, stream compact `uint8` batches with `iter_device(sharding=...)` and fuse
`bundle.device_transform(batch, bundle.run_key)` inside `@eqx.filter_jit` (or `jax.jit`), committing steps via
`ReplayState` v2:

```python
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

import justdata
import justdata.vision
from justdata.core import LoaderOptions, ReplayState, count_real_examples
from justdata.jax import topology_from_jax
from justdata.vision import VisionClassificationSpec

mesh = Mesh(np.array(jax.devices()), axis_names=("data",))
sharding = NamedSharding(mesh, P("data"))
topology = topology_from_jax(mesh, data_axis="data")

spec = VisionClassificationSpec.from_preset("imagenet_a2").replace(
    num_classes=1000,
    num_repeats=3,  # Repeated Augmentation across shards
)
options = LoaderOptions(global_batch_size=256, mode="train", seed=17)

saved_state: ReplayState | None = None  # or ReplayState.from_json(ckpt["data_state"])
replay = justdata.load_replay_epoch(
    "hf:imagenet-1k",
    "train",
    spec,
    loader_options=options,
    epoch=0,
    state=saved_state,
    topology=topology,
)
bundle = replay.bundle
state = replay.state


@jax.jit
def train_step(params, raw_batch, run_key):
    batch = bundle.device_transform(raw_batch, run_key)
    # Run model forward/backward using batch["image"], batch["label"], batch["padding_mask"]
    return params, batch["image"].shape


with bundle.iter_device(sharding=sharding) as batches:
    for raw_batch in batches:
        params, _ = train_step(params, raw_batch, bundle.run_key)
        real_rows = count_real_examples(raw_batch)
        state = state.with_next_batch(state.next_batch + 1)
        # Persist state.to_json() atomically alongside model & optimizer checkpoints
```

### Dense Semantic and Panoptic Segmentation

Dense segmentation uses recorded `np.float64` host geometry (`DenseGeometryConfig` / `PanopticGeometryConfig`), compact
`int16` `target_index_map` transport expanded on device at the end of `DeviceStage`, static patch-aligned `eval_canvas`
(or opt-in `justdata.vision.load_bucketed_eval`), and host OpenCV score restoration:

```python
import numpy as np

import justdata
import justdata.vision
from justdata.core import LoaderOptions
from justdata.vision import VisionSegmentationSpec
from justdata.vision.host.geometry import (
    read_original_mask,
    restore_dense_predictions,
)

base = VisionSegmentationSpec.from_preset("segmentation_a2")
assert base.geometry is not None
spec = base.replace(
    geometry=base.geometry.replace(class_values=(0, 1, 2), ignore_value=255),
    eval_canvas=(576, 1024),  # static patch-aligned rectangular canvas (1 XLA compile)
)

admitted = justdata.open_inventory("/path/to/lars-val/snapshot")
bundle = justdata.load_inventory(
    admitted,
    spec,
    loader_options=LoaderOptions(global_batch_size=4, mode="eval"),
)

with bundle.iter_ready() as batches:
    batch = next(iter(batches))
    # After running model on batch["image"] and transferring compact logits D2H:
    # preds = restore_dense_predictions(logits_hwc, row_geometry)
    # gt = read_original_mask(admitted, int(batch["global_record_index"][0]))
```

### Self-Supervised Learning (DINOv2)

```python
import justdata
import justdata.vision
from justdata.core import LoaderOptions
from justdata.vision import VisionDINOv2Spec

spec = VisionDINOv2Spec.from_preset("dinov2")  # 2 global (224px) + 8 local (96px) crops
bundle = justdata.load(
    "hf:imagenet-1k",
    "train",
    spec,
    loader_options=LoaderOptions(global_batch_size=64, mode="train", seed=0),
)
# Host emits stacked uint8 global_crops [B, 2, 224, 224, 3] & local_crops [B, 8, 96, 96, 3];
# DeviceStage runs ColorJitter, RandomGrayscale, 9x9 separable GaussianBlur, Solarize, Normalize.
```

### Acoustic and DCASE 2025 Pipelines

Acoustic pipelines decode audio on host via `soundfile` (plus optional `av`) and resample with `soxr`, then compute
golden-certified frontends on JAX device with `Precision.HIGHEST`:

```python
import justdata
import justdata.acoustic  # registers all 27 acoustic presets and URI source loaders
from justdata.acoustic import AudioPreset
from justdata.acoustic.dcase2025 import make_source_dataset
from justdata.acoustic.stats import compute_feature_stats
from justdata.core import LoaderOptions

spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
train_bundle = justdata.load(
    "dcase2025_task1",
    "dev_train_25",
    spec,
    loader_options=LoaderOptions(global_batch_size=64, mode="train", seed=0),
    data_dir="/path/to/dcase",
)

# Split-safe training feature statistics require a single-host eval-mode bundle:
stats_bundle = make_source_dataset(
    split="dev_train_25",
    source_domain={"device": "A"},
    spec=spec,
    loader_options=LoaderOptions(global_batch_size=64, mode="eval"),
    data_dir="/path/to/dcase",
)
stats = compute_feature_stats(stats_bundle, axes=("time",), groupby="device")
```

### Corruption Benchmarks

`justdata.create_corruption_datasets` dispatches uniformly to vision (`justdata.vision.minic.create_minic_datasets`, all
19 vision operators at version `2.0.0`) and acoustic (`justdata.acoustic.corruptions.create_audio_corruption_datasets`,
waveform or cached-eval spectrogram domains):

```python
import justdata
import justdata.vision
from justdata.core import LoaderOptions
from justdata.vision import VisionClassificationSpec

spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
bundles = justdata.create_corruption_datasets(
    "vision",
    "hf:cifar10",
    "test",
    spec,
    corruption_types=["gaussian_noise", "jpeg_compression", "haze"],
    severity=3,
    loader_options=LoaderOptions(global_batch_size=128, mode="eval", seed=0),
)
```

For per-frame continuous-strength scene conditions (`haze`, `low_light`, `sun_glitter`, `lens_droplets`, `rain`,
`motion_blur`, `overexposure`, `white_balance_warm`, `white_balance_cool`, `shot_noise`), call `apply_corruption_at` and
`apply_corruption_stack` from `justdata.vision.host.corruptions`.

______________________________________________________________________

## Sources, Caching, Metadata, and Debugging

- **Built-in URI prefixes:** `hf:` (vision Hugging Face), `hf_audio:` (acoustic Hugging Face), `zenodo:` (untrusted
  archive validation), `wilds:` (Camelyon17, FMoW, iWildCam, RxRx1), `tfds:` (pre-built ArrayRecord), `local_audio:`,
  and `dcase2025:` / `dcase2025_task1`. Remote source download caches live under `data_dir` (default
  `~/.cache/justdata`) in namespaced subdirectories (`hf/vision/`, `hf/acoustic/`, `wilds/`, `zenodo/`, `tfds/`).
- **Stage-typed Arrow IPC v2 caches (`CachePolicy`):** Pass `cache=CachePolicy(path, max_bytes=..., max_examples=...)`
  to `load`, `load_inventory`, or `load_replay_epoch`. With `cutpoint="auto"`, deterministic upstream stages cache
  eagerly in canonical `0..N-1` order at `"host_preprocessed"`, `"host_ready"`, or `"device_frontend"` without silently
  freezing stochastic training augmentations. See [docs/inventory.md](docs/inventory.md#stage-typed-arrow-ipc-caches).
- **Metadata & sidecars:** `LoaderOptions.metadata_mode` defaults to `"numeric_only"` (dropping strings while keeping
  numeric metadata plus `row_id` and `view_id`). Pass `sidecar=MetadataSidecar.from_inventory(admitted)` or
  `MetadataSidecar(path="metadata.jsonl")` for main-process JSONL joins; use `bundle.iter_host(metadata_mode="full")` to
  inspect original strings on host.
- **Worker and memory tuning:** `LoaderOptions` defaults to `num_workers=4` and `per_worker_buffer_size=2`, so host
  shared memory holds up to `num_workers * per_worker_buffer_size` in-flight batches (only leaves `>= 64 KiB` travel
  through `/dev/shm`). On Linux a `/dev/shm` free-space preflight fails fast before workers start when the estimated
  in-flight bytes do not fit; lower `num_workers`, `per_worker_buffer_size`, or `global_batch_size`, or enlarge
  `/dev/shm` (e.g. Docker `--shm-size`). `iter_device()` / `iter_ready()` keep up to `prefetch` (default `2` when
  `num_workers > 0`) batches staged on device; pass `prefetch=1` for large DINOv2 or 1024 px batches to cap accelerator
  memory.
- **Synchronous eager debugging:** Setting `LoaderOptions(global_batch_size=..., num_workers=0)` alone runs host
  transforms synchronously on the calling thread (`prefetch` defaults to `0`) and runs `iter_ready()` without JIT
  compilation, so standard Python tracebacks and `breakpoint()` work directly while preserving identical RNG outputs.
  Pass an explicit `prefetch=N` to `iter_device()` / `iter_ready()` to enable background H2D overlap.

______________________________________________________________________

## Documentation

- [docs/migration_v2.md](docs/migration_v2.md) — Complete v1.7.0 -> v2.0.0 migration guide and breaking changes.
- [docs/vision.md](docs/vision.md) — Vision host/device stages, 20 presets + 5 aliases, CPU Pillow RA/TA, recorded dense
  geometry, compact `int16` targets, `eval_canvas` & `load_bucketed_eval`, compositing, and `2.0.0` corruptions.
- [docs/acoustic.md](docs/acoustic.md) — Acoustic host/device stages, `AudioDecoder`, `soxr`, `WAVEFORM_LENGTH`, AST
  masking, `Precision.HIGHEST` frontends, 27 presets, `WavMix`, and audio corruptions.
- [docs/dcase2025.md](docs/dcase2025.md) — DCASE 2025 Task 1 builders, split-safety guards, and `MetadataFilter`.
- [docs/inventory.md](docs/inventory.md) — Arrow IPC v2 offline inventory admission, `CachePolicy` v2, and `ReplayState`
  v2.
- [docs/presets.md](docs/presets.md) — All 47 presets + 5 aliases, `justdata.preset.v2:` SHA-256 contract, and
  `ExecutedConfig` v2.
- [docs/golden_tests.md](docs/golden_tests.md) — Opt-in 26-test external-oracle certification workflow.
- [benchmarks/README.md](benchmarks/README.md) — Reproducible throughput, memory, and step-time benchmarks.

Runnable examples live under `examples/vision/` and `examples/acoustic/`.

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

CI runs `sh tests/doctor/test_lint.sh`, the default `devenv test` suite plus 4-device sharding tests, Python 3.11–3.13
`package-support` checks, and the manual 26-test `golden` job (`check_report.py --expected 26`). Tag pipelines publish
wheels and sdists to [PyPI](https://pypi.org/project/justdata/) via GitLab trusted publishing after `build:distribution`
and `golden` pass. Before tagging, update `pyproject.toml`, `src/justdata/__init__.py`, and `CHANGELOG.md`, and relock
`uv.lock` with the CI-pinned `uv@0.11.16`.
