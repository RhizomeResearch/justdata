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

| Extra / Layer       | Packages                                                                                    | Purpose                                                                                                                                                                      |
| :------------------ | :------------------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base (`justdata`)   | `grain`, `numpy`, `pyarrow`, `jax`, `loguru`, `filelock`, `threadpoolctl`                   | Modality-neutral core, Grain host engine, Arrow IPC v2 storage/cache/replay, and pure-JAX runtime. Zero `tensorflow`, `torch`, `torchcodec`; `scipy` only via `jax`.         |
| `[vision]`          | `pillow`, `opencv-python-headless`                                                          | `uint8` image decode with header guards, `timm`-parity crops, host CPU Pillow RA/TA, recorded dense geometry, OpenCV `restore_dense_scores`, and `2.0.0` vision corruptions. |
| `[acoustic]`        | `soundfile`, `soxr`                                                                         | Torch-free WAV/FLAC/OGG decoding (with 256 MiB / 67M-sample guard) and GIL-releasing `soxr` resampling.                                                                      |
| `[acoustic-ffmpeg]` | `av` (PyAV)                                                                                 | Optional torch-free demuxer for MP4/M4A/AAC/WebM/Opus audio containers.                                                                                                      |
| `[hf]`              | `datasets`                                                                                  | Memory-mapped Hugging Face sources (`justdata.sources.from_hf` and `hf:` URIs, vision and audio) with every `Image`/`Audio` feature cast to `decode=False`.                  |
| `[tfds]`            | `tensorflow-datasets`, `array-record`                                                       | Optional `justdata.sources.from_tfds` / `tfds:` reader for prepared ArrayRecord TFDS splits (no runtime TensorFlow; `array-record` is skipped on Windows).                   |
| `[tfds-audio]`      | `[tfds]`, `tensorflow-cpu` (x86_64 Linux) or `tensorflow` (arm64)                           | TFDS `Audio` datasets (TFDS restores them only with TensorFlow): imported once in the main process, runs no TF op, sees no accelerator; workers stay TF-free.                |
| `[wilds]`           | `wilds`                                                                                     | Optional `wilds:` image classification sources (Camelyon17, FMoW, iWildCam, RxRx1); keeps `torch` confined to main-process manifest construction.                            |
| `[golden]`          | `torch`, `torchaudio`, `torchlibrosa`, `opencv-python-headless`                             | Opt-in external-oracle certification suite only. Declared conflicting with `[wilds]` in `[tool.uv] conflicts` so `uv sync --extra golden` uses `pytorch-cpu` wheels cleanly. |
| `[dev]`             | `pytest`, `datasets`, `pillow`, `opencv-python-headless`, `soundfile`, `soxr`, `matplotlib` | Test and example convenience extra mirroring the `dev` dependency group (without the lint tools) for `pip` users running the test suite or `examples/`.                      |

> Downstream `pip` users installing `justdata[golden]` should pass
> `--extra-index-url https://download.pytorch.org/whl/cpu` if CPU-only PyTorch wheels are desired, since `pip` does not
> read `[tool.uv.sources]`.

______________________________________________________________________

## Architecture

Every `justdata` v2.0 pipeline crosses a strict **one-way Host-to-Device (H2D) boundary**:

```mermaid
flowchart TD
    subgraph Host["Host: spawned Grain workers (JAX-free)"]
        Source["RecordSource<br/>Arrow IPC, mmap HF Arrow, local files and manifests,<br/>Zenodo, WILDS, ArrayRecord"]
        Index["Grain MapDataset<br/>Feistel shuffle, sentinel -1 tail pad,<br/>block-interleaved global-batch sharding"]
        Preprocess["host_preprocess<br/>(deterministic)"]
        Augment["host_augment<br/>(stochastic)"]
        Batch["Worker batching<br/>SharedMemoryArray leaves >= 64 KiB"]
        Source --> Index --> Preprocess --> Augment --> Batch
    end

    subgraph Device["Device: pure JAX"]
        DeviceStage["DeviceStage<br/>vision or acoustic op chain"]
        Model["JAX / Equinox model<br/>forward + backward step"]
        DeviceStage --> Model
    end

    Batch -- "single async one-way H2D<br/>(double-buffered DevicePrefetcher)" --> DeviceStage
    Model -. "dense eval only: compact logits D2H" .-> Restore["Host OpenCV restore_dense_scores /<br/>restore_dense_predictions"]
```

- **Host stages** (`justdata.core`, `justdata.vision.host`, `justdata.acoustic.host`): workers are spawned with
  threadpool clamping, and the shuffle is a stateless $O(1)$ Feistel permutation.
  - `host_preprocess` is deterministic: decode, header/byte guards, format normalization, `soxr` resampling, vision eval
    views and non-stochastic crops, eval-mode dense geometry, and compact `int16` targets.
  - `host_augment` is stochastic: random crops, CPU Pillow RA/TA, train-mode recorded dense geometry and compact `int16`
    targets, vision corruptions, waveform augmentations/corruptions, then audio segmentation plus `waveform_length`.
- **H2D transfer:** no strings cross worker IPC or H2D. Each leaf gets a `NamedSharding`: `[B, ...]` leaves are sharded
  and rank-0 scalars are replicated.
- **Vision device order** (`justdata.vision.device`): `uint8` -> `float32 / 255.0` -> photometrics / DINOv2 (9×9
  separable GaussianBlur) -> normalize -> optional NHWC->NCHW -> `RandomErasing` -> zero-collective `[D, B_local]`
  `padding_mask`-aware Mixup/CutMix (or `PrepareLabelsOp`) -> late `ExpandTargetIndexMapOp`.
- **Acoustic device order** (`justdata.acoustic.device`): optional pre-STFT `WavMix` / AST waveform mix ->
  `Precision.HIGHEST` STFT/Mel/LogMel/MFCC/PCEN/Kaldi/EfficientAT/AST frontend (`valid_frames` zero-mask;
  `cutpoint="device_frontend"`) -> norm -> SpecAugment -> layout -> Patchout -> `AudioMixup` / `AudioCutMix` /
  `BatchMixStyle` -> dtype cast -> labels. AST presets instead run SpecAugment -> norm -> noise/roll -> layout.
- **Dense evaluation:** only compact logits travel back D2H; host OpenCV `restore_dense_scores` /
  `restore_dense_predictions` map them to original resolution.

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

Top-level `justdata` lazily re-exports `load`, `load_inventory`, `load_replay_epoch`, `admit_inventory`,
`open_inventory`, `compute_feature_stats`, `create_corruption_datasets`, `PipelineBundle`, and `ReplayEpoch`, so
`import justdata` loads no JAX until a runtime function is accessed. Import option and spec types (`LoaderOptions`,
`TopologySpec`, `CachePolicy`, `inspect_cache`, `MetadataFilter`, `MetadataSidecar`, `ReplayState`) from
`justdata.core`, and `topology_from_jax` from `justdata.jax`:

| Symbol                                     | Module                             | Description                                                                                                                      |
| :----------------------------------------- | :--------------------------------- | :------------------------------------------------------------------------------------------------------------------------------- |
| `justdata.load(...)`                       | `justdata.jax.loader`              | Compile a source (URI with `split=`, or `RecordSource`), `PipelineSpec`, and `LoaderOptions` into an immutable `PipelineBundle`. |
| `justdata.load_inventory(...)`             | `justdata.jax.loader`              | Load an `AdmittedInventory` into a `PipelineBundle` (post-admission `pre_filter` is forbidden).                                  |
| `justdata.load_replay_epoch(...)`          | `justdata.jax.loader`              | Build or resume a committed-batch `ReplayEpoch(bundle, state, remaining_batches, remaining_examples)` in $O(1)$.                 |
| `justdata.admit_inventory(...)`            | `justdata.core.inventory`          | Offline SHA-256 asset verification, schema/domain validation, and atomic Arrow IPC v2 snapshot creation.                         |
| `justdata.open_inventory(...)`             | `justdata.core.inventory`          | Verify and lazily open a completed `justdata.inventory.v2` snapshot without original sources.                                    |
| `justdata.compute_feature_stats(...)`      | `justdata.jax.stats`               | Single-host eval-mode `float64` Welford statistics with main-process `groupby` metadata joins.                                   |
| `justdata.create_corruption_datasets(...)` | `justdata.corruptions`             | Cross-modal corruption benchmark builder dispatching to vision Mini-C or acoustic waveform/spectrogram datasets.                 |
| `PipelineBundle`                           | `justdata.jax.loader`              | Immutable compiled pipeline (holds no OS resources); its iterators and attributes are listed below the table.                    |
| `LoaderOptions` / `TopologySpec`           | `justdata.core.specs`              | Single owner of runtime batching/seed/worker options and host/device shard topology.                                             |
| `topology_from_jax(...)`                   | `justdata.jax.topology`            | Derive a `TopologySpec` from the active JAX processes/devices and an optional `Mesh` data axis.                                  |
| `CachePolicy` / `inspect_cache`            | `justdata.core.cache`              | Eager, quota-bounded, auto-gated stage-typed Arrow IPC v2 disk caches (`host_preprocessed`, `host_ready`, `device_frontend`).    |
| `MetadataFilter` / `MetadataSidecar`       | `justdata.core.{filters,metadata}` | Serializable pre-index metadata filtering (`filter_by_metadata`, `groupby_metadata`) and main-process JSONL sidecars.            |

A `PipelineBundle` exposes:

- the context-managed iterators `iter_host()`, `iter_device()`, and `iter_ready()`;
- `describe()`, which summarizes the host and device stages, schemas, and topology;
- `device_transform`, the pure-JAX `DeviceStage` callable `(batch, key)`;
- `run_key`, the device RNG root key;
- `cardinality`, the number of global batches per epoch;
- `host_schema` / `device_schema`, the batch `BatchSchema` before and after `device_transform`;
- `mode`, `spec`, and `topology`;
- `config`, the `ExecutedConfig`.

`source` is a catalog URI string with a keyword-only `split=`, a `RecordSource` (which selects its own split, so `split`
must stay `None`), or a homogeneous sequence of either. Build `RecordSource`s for local folders, CSV/JSONL manifests,
in-memory records, Arrow IPC shards, Hugging Face and TFDS datasets, or existing map-style datasets with the
modality-neutral `justdata.sources` builders (see [docs/sources.md](docs/sources.md)). Import `justdata.vision` or
`justdata.acoustic` before resolving built-in presets or their domain catalog URIs (`zenodo:`, `wilds:`, `dcase2025:`,
`dcase2025_task1`); the `hf:` and `tfds:` catalogs are always registered.

______________________________________________________________________

## Quickstarts

### Vision Classification

Presets are frozen `PipelineSpec` dataclasses customized cleanly with `.replace(...)`. The Hugging Face CIFAR-10 dataset
names its image column `img`, so `justdata.sources.from_hf` projects it onto the canonical `image` key:

```python
import justdata
import justdata.vision  # registers vision presets and URI source loaders
from justdata.core import LoaderOptions
from justdata.sources import from_hf
from justdata.vision import VisionClassificationSpec


def main() -> None:
    spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)

    train_bundle = justdata.load(
        from_hf("uoft-cs/cifar10", split="train", columns={"image": "img"}),
        spec,
        loader_options=LoaderOptions(global_batch_size=128, mode="train", seed=42),
    )
    print(train_bundle.describe())

    with train_bundle.iter_ready(epoch=0) as batches:
        for batch in batches:
            images = batch["image"]  # float32 [128, 3, 32, 32] on JAX device
            labels = batch[
                "label"
            ]  # float32 [128, 10] (Mixup/CutMix + label smoothing)
            padding_mask = batch["padding_mask"]  # bool [128]
            break


if __name__ == "__main__":
    main()
```

> With `num_workers > 0` (the default is `4`), host transforms run in spawned Grain worker processes that re-import your
> script, so scripts must keep loader construction and iteration under an `if __name__ == "__main__":` guard. The
> remaining snippets omit the guard for brevity.

The same `spec` drives deterministic evaluation by switching `mode="eval"` (which defaults `drop_remainder=False` and
retains every real example with `padding_mask=True`):

```python
val_bundle = justdata.load(
    from_hf("uoft-cs/cifar10", split="test", columns={"image": "img"}),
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
    spec,
    split="train",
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


params = {}  # replace with your initialized model/optimizer pytree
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
    spec,
    split="train",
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
    spec,
    split="dev_train_25",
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
from justdata.sources import from_hf
from justdata.vision import VisionClassificationSpec

spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
bundles = justdata.create_corruption_datasets(
    "vision",
    from_hf("uoft-cs/cifar10", split="test", columns={"image": "img"}),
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

- **`RecordSource` builders (`justdata.sources`):** `from_folder`, `from_manifest` (CSV/TSV/JSONL), `from_records`,
  `from_columns`, `from_arrow_table`, `from_arrow` (sharded uncompressed Arrow IPC), `from_hf` (`[hf]`), `from_tfds`
  (`[tfds]`), and `wrap` (Python sequences, Grain `RandomAccessDataSource`s, or PyTorch map-style datasets; sources that
  import `torch` must run with `num_workers=0`). Sources emit undecoded payloads (paths, media bytes) that the modality
  host stages decode. Every builder accepts `columns={target: source}`, `class_to_index`, and `drop_unmapped` (or wrap
  any source in `project(...)`) to map dataset columns onto spec keys such as `image`, `mask`, `audio`, and `label`.
  Sources without a verifiable digest (for example `from_arrow_table`, or `wrap` over a non-`RecordSource`, without
  `fingerprint=`) are rejected by `CachePolicy` and `load_replay_epoch`. `bundle.config` records the source provenance
  and `bundle.describe()` prints a `[Source]` section. See [docs/sources.md](docs/sources.md).

- **Catalog URI prefixes:** URIs name catalog datasets only: `hf:<repo>` (optional `?config=` and `?revision=`; rename
  columns with `from_hf(..., columns=...)` instead), `tfds:<name>` (prepared ArrayRecord), `zenodo:` (untrusted archive
  validation), `wilds:` (Camelyon17, FMoW, iWildCam, RxRx1), and `dcase2025:` / `dcase2025_task1`. Remote source
  download caches live under `data_dir` (default `~/.cache/justdata`) in namespaced subdirectories (`hf/`, `wilds/`,
  `zenodo/`, `tfds/`). See [docs/vision.md](docs/vision.md) and [docs/acoustic.md](docs/acoustic.md).

- **Topology:** `topology=None` resolves to `justdata.jax.topology_from_jax()`. That covers all active processes and
  local devices, with one data shard per device. Pass `topology_from_jax(mesh, data_axis="data")` to follow a `Mesh`, or
  build `TopologySpec(...)` manually, for example in host-only tests or custom launchers. Its fields are:

  - `process_index` / `process_count`: this host's JAX process index and the number of processes (defaults `0` / `1`).
  - `local_device_count`: devices on this host (default `1`).
  - `data_shards`: global data-parallel shard count (default `process_count * local_device_count`).
  - `dp_process_index` / `dp_process_count`: this host's data-parallel group and the number of groups (default
    `process_index` / `process_count`). Hosts that share the same data shards, such as model-parallel peers, share an
    index.

  For example, use `TopologySpec(process_index=1, process_count=2, local_device_count=4)` on the second of two 4-GPU
  hosts. Multi-process iteration requires an explicit `NamedSharding` in `iter_device()` / `iter_ready()`.

- **Device iteration options:** `iter_device(sharding=None, prefetch=None, epoch=None, validate_every_batch=False)`
  checks the first host batch against `host_schema`, including the no-strings rule. Pass `validate_every_batch=True` to
  check every batch. `sharding=None` picks a single-device or 1D data sharding on one host. `iter_ready()` takes the
  same options plus `key=None`, which defaults to `bundle.run_key` when `device_transform` is stochastic. Pass an
  explicit key to override the device RNG stream.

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
  `/dev/shm` (e.g. Docker `--shm-size`). `LoaderOptions.intra_op_threads` (an `int >= 1`, default `None`) caps the
  BLAS/OpenMP, OpenCV, and PyArrow thread pools inside each spawned worker. `None` gives each worker
  `max(1, available_cpus // num_workers)` threads. `iter_device()` / `iter_ready()` keep up to `prefetch` (default `2`
  when `num_workers > 0`) batches staged on device; pass `prefetch=1` for large DINOv2 or 1024 px batches to cap
  accelerator memory.

- **Synchronous eager debugging:** Setting `LoaderOptions(global_batch_size=..., num_workers=0)` alone runs host
  transforms synchronously on the calling thread (`prefetch` defaults to `0`) and runs `iter_ready()` without JIT
  compilation, so standard Python tracebacks and `breakpoint()` work directly while preserving identical RNG outputs.
  Pass an explicit `prefetch=N` to `iter_device()` / `iter_ready()` to enable background H2D overlap.

______________________________________________________________________

## Documentation

- [docs/migration_v2.md](docs/migration_v2.md) — Complete v1.7.0 -> v2.0.0 migration guide and breaking changes.
- [docs/sources.md](docs/sources.md) — `justdata.sources` builders, schema projection, catalog URIs, and provenance.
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
