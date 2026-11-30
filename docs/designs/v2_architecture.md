# `justdata` v2.0: Grain + NumPy Host and Pure-JAX Device Architecture

- **Author:** clementpoiret
- **Status:** Implemented (v2.0.0)
- **Date:** 2026-11-26 (reconciled 2026-11-29)

______________________________________________________________________

## Overview

`justdata` is a multimodal data pipeline library used primarily to feed JAX and Equinox training loops—such as `Equimo`
(a JAX/Equinox vision model library) with `rollfast` (a JAX optimizer and learning-rate schedule library)—covering
computer vision (classification, DINOv2 self-supervised learning, recorded-geometry semantic and panoptic segmentation,
continuous-strength corruptions) and acoustics (five external-oracle-certified audio frontends, audio corruptions, and
DCASE 2025 split-safe workflows).

In v1.7.0, the library is built on TensorFlow, `tf.data`, and `tensorflow-datasets` (~30,000 lines across 91
TensorFlow-importing modules) and pins `torch` and `torchcodec` directly in its `acoustic` extra alongside
`datasets[audio]>=4.5`. This design specifies a breaking **v2.0** major release that removes TensorFlow, `tf.data`,
`torch`, and `torchcodec` from runtime dependencies across `core`, `vision`, and `acoustic`, preserving v1.7 task,
modality, preset, corruption, inventory, replay, metadata, and split-safety parity (excluding the retired v1 APIs and
formats listed in `Non-Goals`) while maintaining numerical similarity, input throughput equal to or greater than v1.7.0
TensorFlow, and host-wait, Host-to-Device (H2D)-wait, and training step latencies equal to or lower than v1.7.0
TensorFlow.

The v2.0 architecture splits every pipeline at a one-way H2D boundary backed by **Google Grain** (`grain`), NumPy, and
pure JAX:

1. **JAX-free Host Layer (`justdata.core`, `justdata.vision.host`, `justdata.acoustic.host`):** Runs host-side ingestion
   and transforms inside spawned Google Grain worker processes with zero `jax`, `jaxlib`, or `scipy` imports in host
   packages (enforced statically by `ruff` `TID251` and at runtime by worker guards). Handles indexed random-access
   source ingestion, deterministic shuffling, block-interleaved multi-host sharding, media decoding, resampling,
   pure-Pillow CPU `RandAugment` / `TrivialAugment` / `TrivialAugmentWide`
   ([`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)), variable-shape
   geometry, compact panoptic/semantic target indexing, variable-resolution corruptions, and worker-side batch collation
   into compact static-shaped numeric payloads; post-inference `restore_dense_scores` runs on the main host process
   after Device-to-Host (D2H) transfer.
1. **Pure-JAX Device Layer (`justdata.jax`, `justdata.vision.device`, `justdata.acoustic.device`):** Owns runtime
   orchestration (`PipelineBundle`, `justdata.load`), async double-buffered H2D transfer, and an ordered tuple of
   pure-JAX `DeviceOp`s (`(batch, key=None) -> batch`) starting on vision with `ScaleUint8ToFloat32`
   (`uint8 -> float32 / 255.0`), followed by pointwise photometric policies and DINOv2 (fused `DINOv2PhotometricOp`
   calling the same color-jitter, grayscale, `9×9` separable Gaussian-blur, and solarize kernels as the standalone
   `ColorJitterOp`, `RandomGrayscaleOp`, `GaussianBlur9x9Op`, and `SolarizeOp`), normalization, `RandomErasing`,
   golden-certified acoustic frontends, acoustic augmentations, `padding_mask`-aware batch mixing via mesh-agnostic
   `[D, B_local, ...]` `jax.vmap` with fixed-step log-space Marsaglia-Tsang `sample_beta` (zero cross-device HLO
   collectives), and late 4D boolean target mask expansion (`ExpandTargetIndexMapOp`). Callers can execute
   `bundle.device_transform` standalone under `jax.jit` (for evaluation, offline caching/stats, or avoiding full model
   recompiles) or fuse it directly inside `@eqx.filter_jit` / `jax.jit` training steps across CPU, single-GPU,
   multi-GPU, and multi-host GPU/TPU topologies.

## The Problem

Keeping TensorFlow, `tf.data`, and PyTorch underneath a JAX-first data library creates five structural limitations for
users and maintainers:

1. **Dependency collisions and GPU resource contention:** Installing `tensorflow` alongside `jax` (and `torch` +
   `torchcodec` in `[acoustic]`) creates recurring CUDA, cuDNN, and protobuf version conflicts, inflates environment and
   CI build times, and forces defensive workarounds (such as `configure_tensorflow_cpu`) to stop TensorFlow from
   claiming GPU memory needed by JAX.
1. **TensorFlow graph, RNG, and static-typing friction:** Multiple v1.7 subsystems exist solely to work around `tf.data`
   and TensorFlow runtime quirks—per-stage stateful `tf.random.Generator` locks (`num_parallel_calls=1` under
   determinism), Grappler constant-folding pixel flips between eager and `tf.function` modes, `tf.control_dependencies`
   workarounds, sequential `TFRecord` replay skips (`batches.skip(cursor)` in $O(\text{cursor})$ time), and disabling
   static type inference for all TensorFlow imports (`replace-imports-with-any = ["tensorflow.**"]` in the v1.7.0
   `pyproject.toml`; v2.0 removes it, and `ty check src/` runs with zero `Any` import shims).
1. **Unnecessary H2D bandwidth and unfused math:** v1.7 converts images to `float32`, normalizes them, and computes
   audio spectrograms on the CPU host before handing arrays to JAX. Shipping `float32` images instead of `uint8`
   consumes 4× more PCIe bandwidth, and running post-crop photometric, mixing, and spectral math outside XLA prevents
   kernel fusion with the first layer of JAX/Equinox models.
1. **Weak multi-host scaling and resumability:** `tf.data` lacks lightweight, index-addressable mid-epoch checkpointing
   and native multi-host process sharding. Scaling across multi-GPU and multi-host TPU/GPU topologies requires custom
   caller glue and risks silent collective deadlocks on non-divisible evaluation splits.
1. **Accumulated v1 API and structural debt:** v1.7 carries 18 mutable global registries, a 35-parameter `load_ds`
   entrypoint with polymorphic return tuples, `inspect.signature` config resolvers, legacy `smart_merge` alongside
   strict overrides, silent source skipping in `fetch_ds`, and a `sys.modules`-mutating `justdata.audio` v1
   compatibility alias for `justdata.acoustic`. These increase cognitive load and complicate extending the library for
   new JAX workloads.

**Proposed Solution:** Replace the TensorFlow and `torchcodec` runtime substrate with a breaking v2.0 library built on
Google Grain + NumPy on the host and pure JAX on the device. Make platform-neutral `jax` a standard base dependency
(never pinning CUDA/TPU `jaxlib` plugins) while forbidding `jax`, `jaxlib`, and `scipy` imports across `justdata.core`,
`justdata.vision.host`, and `justdata.acoustic.host`. Isolate catalog loaders (`hf`, `tfds`, `wilds`) and
external-oracle certification (`golden`) behind optional extras, and retire v1 structural debt.

## Goals

1. **Zero TensorFlow and PyTorch in runtime packages:** Base `justdata`, `justdata[vision]`, and `justdata[acoustic]`
   install and pass import probes across Python 3.11–3.13 and the full test suite on the pinned devenv Python 3.12
   (including NixOS/`devenv`) with zero runtime imports of `tensorflow`, `torch`, or `torchcodec`. `torch` is excluded
   from `justdata`, `justdata[vision]`, `justdata[acoustic]`, `justdata[hf]`, and `justdata[tfds]`, remaining confined
   to the opt-in `[golden]` (`torchaudio`/`torchlibrosa` oracle tests) and `[wilds]` extras.
1. **Task, modality, and contract parity with v1.7:** Preserve v1.7 task, modality, preset, corruption, inventory,
   replay, metadata, and split-safety parity (excluding the retired v1 APIs and formats listed in `Non-Goals`): vision
   (classification, ImageNet ResNet Strikes Back (RSB) A1/A2/A3, Repeated Augmentation, DINOv2 multi-crop
   self-supervised learning (SSL), recorded-geometry semantic and panoptic segmentation, vision corruptions, Poisson
   seamless cloning), acoustics (five certified frontends, audio corruptions, DCASE 2025 `SplitLeakageError` /
   `assert_stats_allowed` split-safety guards), and shared core capabilities (offline inventories, deterministic stage
   caching—upgraded in v2.0 to auto-gated stage-typed Arrow IPC caches—committed-batch replay, metadata sidecars, and
   cross-modal parity).
1. **Speed and scalability equal to or better than v1.7 TensorFlow:** Achieve input throughput (samples/sec)
   **`>= v1.7.0 TensorFlow`** and host-wait, H2D-wait, and Equinox training step latencies **`<= v1.7.0 TensorFlow`**
   across ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz workloads, with `>= 90%` per-host multi-host input scaling
   efficiency and published v1.7-vs-v2.0 benchmark comparisons. Reduce image H2D payload volume by 4× (`uint8` vs.
   `float32`) and panoptic/semantic mask IPC/PCIe volume by `(T / 2)×` (Section 6.1, e.g., Lakes, Rivers, and Seas
   (LaRS) semantic and panoptic segmentation), reclaim `/dev/shm` segments on normal exit and Python exceptions, and
   prevent C threadpool oversubscription in multiprocessing workers.
1. **Acyclic Host-Worker import firewall and single-backend ownership:** Enforce statically and via subprocess/worker
   checks that zero modules under `src/justdata/core/`, `src/justdata/vision/host/`, `src/justdata/acoustic/host/`, or
   eager modality registration/spec modules import `jax`, `jaxlib`, or `scipy`, and ensure spawned Grain workers never
   initialize GPU/TPU JAX backends. Assign each transform one authoritative backend (no duplicate NumPy and JAX
   implementations), keep pointwise photometrics and DINOv2 on JAX device, and lock `RandAugment`/`TrivialAugment`
   (RA/TA) permanently to pure-Pillow host CPU execution
   ([`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)) per Stage 0 empirical
   GPU/TPU benchmarks.
1. **Topology-agnostic JAX/Equinox ergonomics:** Support CPU, single-GPU, multi-GPU (`NamedSharding`), and multi-host
   GPU/TPU (`TopologySpec` + block-interleaved global-batch sharding) through one typed `PipelineBundle` API with
   required `global_batch_size`, `bundle.run_key`, shard-balanced evaluation (`padding_mask`), mesh-agnostic
   `padding_mask`-aware batch mixing, coordinate-addressed deterministic host and device PRNG, $O(1)$ committed-batch
   `ReplayState` v2 resume across built-in sources, and synchronous debugging (`num_workers=0` with `prefetch=0`).
1. **Numerical similarity to v1.7, external-oracle certification, and security preservation:** Stay within documented
   per-op numerical tolerance budgets against v1.7.0 across deterministic vision and acoustic transforms (matching
   physical parameter formulas and distributions for stochastic augmentations). Pass all 26 golden tests — 23 acoustic
   golden tests (17 frontend tests across `tests/acoustic/test_golden_{ast,ced,efficientat,panns,passt}_frontend.py`
   plus 6 fixture-policy tests in
   [`tests/acoustic/test_golden_fixture_policy.py`](../../tests/acoustic/test_golden_fixture_policy.py)) against the
   unmodified external-oracle fixtures and tolerances in `tests/acoustic/golden/`
   ([docs/golden_tests.md](../golden_tests.md)) plus 3 vision Poisson cloning golden tests in
   [`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py) — while preserving all v1.7 untrusted-media
   limits (including Zenodo—an open scientific archive hosting dataset tar/zip artifacts) and DCASE 2025 split-leakage
   guards.
1. **Codebase simplification and full static typing:** `ty check src/` passes with zero type errors across the source
   tree and no `replace-imports-with-any` entries. Retire `justdata.audio` (v1 compatibility alias), `smart_merge`,
   `core/presets.py`, `core/adapters.py`, 35-parameter `load_ds`, closure factories, and the 18 mutable global
   registries in favor of frozen `_SerializableConfig` specs and minimal registries.

## Non-Goals

- **v1.x backward compatibility:** Preserving `tf.data.Dataset` return values, 4-tuple stage factories, v1 preset
  hashes, v1 in-graph lazy cache materialization (`CachePolicy` v2 is eager-only), or v1 `records.tfrecord` /
  `justdata.inventory.v1` / `justdata.replay.v1` compatibility (existing v1 users pin `justdata>=1.7,<2.0`, whose last
  release is the `v1.7.0` tag; opening v1 artifacts fails fast with `"unsupported_v1_format"` per Section 7).
- **Dual-backend op duplication:** Maintaining parallel NumPy and JAX implementations of the same photometric,
  corruption, or acoustic frontend operation.
- **Vendor-locked GPU decoding:** Integrating NVIDIA-only decoding stacks (`DALI`, `nvJPEG`, `nvImageCodec`) in core or
  default extras.
- **Heavy or redundant augmentation wrappers:** Adding `albumentations`, `dm-pix`, `optax`, or a direct `scipy` runtime
  dependency (host packages also forbid importing `jax`'s transitive `scipy`).
- **Bidirectional online Host \<-> Device round-trips:** Returning tensors from GPU to CPU mid-step during online
  training (or calling `jax.pure_callback` inside `DeviceStage`).
- **Uncached remote streaming sources:** Supporting remote uncached compressed Parquet or tar-stream sources in v2.0;
  all built-in sources are random-access `RecordSource`s.
- **Training loop or checkpoint manager ownership:** Owning optimizers, model definitions, training loops, or
  distributed checkpoint storage (owned by callers such as Equinox/`Equimo`, `rollfast`, and Orbax; `justdata` exposes
  serializable state only).
- **New ML tasks:** Adding object detection, depth estimation, video pipelines, or text tokenization in v2.0.
- **Legacy Python or unconverted TFRecord TFDS support:** Supporting Python \<3.11 or reading TFRecord-only TFDS
  datasets without offline preparation to ArrayRecord.

## Open Questions (Resolved in Stage 0)

- **Question 1 — Resolved (Pure-Pillow Host CPU `RandAugment`/`TrivialAugment` Permanently Locked):** Stage 0 empirical
  GPU (Tesla T4) and TPU (v5e1) benchmarks showed that the unconditional loop-free dense 4-family pure-JAX RA/TA
  prototype (using scatter-free 256-bin tiled equality-sum `Equalize`) exceeded the `<= 3%` end-to-end training
  step-time gate on Tesla T4 and degraded TPU v5e1 throughput, whereas host CPU Pillow RA/TA executes in parallel Grain
  workers at ~0% accelerator step overhead and ~3× v1.7.0 throughput. `RandAugment`, `TrivialAugment`, and
  `TrivialAugmentWide` are therefore **permanently locked to pure-Pillow host CPU execution** in
  [`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py) (`PIL.Image`,
  `ImageEnhance`, `ImageOps`; zero OpenCV `cv2` imports or calls; `vision/device/auto_augment.py` was never created).
  Pointwise photometrics, DINOv2's unconditional 2-pass separable `9×9` `GaussianBlur`, `ScaleUint8ToFloat32`,
  normalization, `RandomErasing`, `Mixup`/`CutMix`, and late `ExpandTargetIndexMapOp` remain on JAX device.
- **Question 2 — Resolved (Packaging, `array-record` Marker & `grain==0.2.19` `tree_lib` Isolation):** All v2.0
  dependencies (`grain>=0.2,<0.3`, `numpy`, `pyarrow`, `jax`, `loguru>=0.7.3`, `filelock>=3.20`, `threadpoolctl`,
  `soxr>=0.5`, `soundfile>=0.12`, `pillow>=12.2.0`, `opencv-python-headless`, optional `av`, and
  `array-record>=0.8.1; sys_platform != 'win32'` in `[tfds]`) resolved cleanly across Python 3.11–3.13 under
  [`devenv.nix`](../../devenv.nix) and the pinned `uv@0.11.16` lock workflow in [AGENTS.md](../../AGENTS.md), with
  `[tool.uv] conflicts = [[{"extra": "golden"}, {"extra": "wilds"}]]` scoping `pytorch-cpu` to `[golden]` in
  [`pyproject.toml`](../../pyproject.toml). Runtime inspection confirmed that `grain==0.2.19`
  (`grain._src.core.tree_lib`) unconditionally imports `jax.tree_util` inside spawned `mp_prefetch` workers *before*
  `worker_init_fn` executes, so `os.environ.setdefault("JAX_PLATFORMS", "cpu")` alone is ignored;
  [`assert_worker_isolation()`](../../src/justdata/core/engine.py) therefore additionally calls
  `jax_config.update("jax_platforms", "cpu")` via `sys.modules.get("jax")` (staying Ruff `TID251`-clean) and verifies
  zero non-CPU XLA backends by reading the private `jax._src.xla_bridge._backends` cache (never calling the public
  `jax.extend.backend.backends()`, which initializes XLA clients when none exist).

## Critical User Journeys (CUJs)

### CUJ 1: Online JAX/Equinox Vision Training & Deterministic Mid-Epoch Resume Across Topologies

- **Given:** An Equinox training script (e.g., `Equimo` + `rollfast`) running on 1 GPU, 8 GPUs (`NamedSharding`), or a
  multi-host TPU/GPU slice, using an ImageNet RSB (`imagenet_a2`) or DINOv2 preset over a Hugging Face dataset (`hf:`)
  or local Arrow IPC inventory, with `tensorflow` and `torch` absent from the environment.
- **When:** The user builds a `ReplayEpoch` via
  `justdata.load_replay_epoch(..., epoch=epoch_idx, state=saved_state, loader_options=LoaderOptions(global_batch_size=..., seed=..., mode="train"))`,
  iterates sharded `uint8` device batches via `epoch.bundle.iter_device(sharding=...)`, applies
  `epoch.bundle.device_transform(batch, epoch.bundle.run_key)` inside `@eqx.filter_jit def train_step(...)`, commits
  each completed step via `state = state.with_next_batch(state.next_batch + 1)`, and later resumes after preemption.
- **Then:** Host workers execute pure-Pillow RA/TA (when enabled, e.g., `imagenet_a2`) without initializing JAX GPU/TPU
  backends or oversubscribing CPU threads, and PCIe transfers compact `uint8` batches within `/dev/shm` budgets. On
  device, `ScaleUint8ToFloat32`, pointwise photometrics / DINOv2 (`9×9` separable `GaussianBlur`), normalization,
  `RandomErasing`, and zero-collective `[D, B_local]` `per_device` Mixup/CutMix (via fixed-step Marsaglia-Tsang
  `sample_beta`) execute fused inside XLA with 1 compilation, throughput `>= v1.7.0`, and step time `<= v1.7.0`.
  Resuming from `ReplayState` v2 seeks in $O(1)$ via block-interleaved global-batch sharding and reproduces identical
  host and device streams without external JAX key checkpointing.

### CUJ 2: Dense Semantic & Panoptic Segmentation Training and Variable-Shape Evaluation

- **Given:** A local LaRS archive admitted via `admit_inventory`, an ordered local image/mask file list
  (`dense_views_from_files`), or a custom `RecordSource` with arbitrary rectangular image resolutions and strict integer
  class/segment PNG masks.
- **When:** During training, host workers validate raw PNG IHDR headers, apply paired recorded geometry and compact
  panoptic/semantic target encoding (`target_index_map: int16[H, W]` plus 1D target tables), and pass batches to
  `DeviceStage` (running either masked-luminance `PhotometricDistortionOp`
  (`photometric=PhotometricDistortionConfig(...)`) with `CONSTANT` border restoration via `source_valid_mask` or,
  mutually exclusively, unmasked `ColorJitterOp` (`color_jitter=...`), followed by late `targets["masks"]` expansion).
  During batched or multi-host evaluation (`eval_long_side=1024`, `patch_size=16`, `drop_remainder=False`), host workers
  pad images onto a fixed patch-aligned `eval_canvas` (or the caller uses `justdata.vision.load_bucketed_eval` to run
  $K \le 6$ fixed single-shape bundles in lockstep) with sentinel-padded tail batches (`padding_mask=False`), then
  transfer compact logits D2H for host OpenCV `restore_dense_scores` / `restore_dense_predictions`.
- **Then:** Corrupt or paletted PNG masks fail fast with record-attributed errors, and mask IPC/PCIe volume drops by
  `(T / 2)×` (Section 6.1). Each bundle compiles 1 XLA graph, multi-host evaluation yields identical batch counts on
  every host (zero collective deadlocks), and host score restoration operates on compact logits (Section 6.1) with zero
  XLA recompilations.

### CUJ 3: Torch-Free Acoustic Training, DCASE 2025 Split-Safe Stats, and Golden Verification

- **Given:** A Hugging Face audio dataset (`hf_audio:`) or local DCASE 2025 audio directory containing WAV/FLAC/OGG (and
  optionally MP4/M4A/AAC when `[acoustic-ffmpeg]` is installed) in a runtime training environment with zero
  `tensorflow`, `torch`, or `torchcodec`.
- **When:** In the zero-`torch` runtime environment, the user builds a single-host eval-mode `stats_bundle` over the
  `"dev_train_25"` training split
  (`make_source_dataset(split="dev_train_25", ..., loader_options=LoaderOptions(global_batch_size=..., mode="eval"))`)
  and computes training-only feature statistics via
  `justdata.acoustic.stats.compute_feature_stats(stats_bundle, groupby="device")` (enforcing DCASE 2025 split-leakage
  checks), caches deterministic preprocessing or frontends via `CachePolicy`, trains with host `soundfile`/`soxr`
  decode+resample+segmentation feeding pure-JAX STFT, Mel, Kaldi, PCEN, or Audio Spectrogram Transformer (AST) frontends
  (with pre-STFT `WavMix` when enabled) and per-epoch `SpecAugment`/`Patchout`, and runs spectrogram-domain corruption
  benchmarks via `create_audio_corruption_datasets`. Separately, in an isolated opt-in CI/verification environment
  (`uv sync --extra golden`), the user executes the `[golden]` verification suite.
- **Then:** `Audio(decode=False)` streams raw bytes without TorchCodec through `soundfile` (or optional `av`), while
  main-process manifest joins supply string `"device"` group keys without sending strings over worker IPC. AST masked DC
  removal and `valid_frames` zero-masking prevent host padding from shifting frame energies or emitting `log(eps)`, and
  `Precision.HIGHEST` prevents Ampere/TPU TF32 drift. Offline stats, caches, and spectrogram corruptions reuse the same
  JAX frontend in a main-process batched driver, and all 23 acoustic golden tests pass against the unmodified
  external-oracle fixtures and tolerances in `tests/acoustic/golden/` (26 total golden tests with 3 vision Poisson
  cloning tests).

### CUJ 4: Offline Inventory Admission, Stage-Typed Caching, Corruptions, and Synchronous Debugging

- **Given:** A researcher developing a custom `RecordSource`, running a continuous-strength vision/audio corruption or
  Poisson cloning benchmark, or admitting an untrusted local/Zenodo archive into a reproducible disk snapshot.
- **When:** The user calls `admit_inventory` (writing a SHA-256-verified uncompressed Arrow IPC `justdata.inventory.v2`
  snapshot with declared `InventoryFilter` reporting), attaches an ephemeral local-SSD `CachePolicy`
  (`justdata.cache.v2`) and a `MetadataSidecar`, evaluates corruption/Poisson transforms, inspects a failing record
  using `num_workers=0` (eager `bundle.device_transform`) and `bundle.describe()`, or opens a v1 TFRecord snapshot.
- **Then:** Untrusted archives enforce all path-traversal, symlink, and media byte/pixel budgets, and host `np.float64`
  preserves Poisson/geometry precision. Deterministic vision caches stay 4× smaller as `uint8` at `"host_ready"` while
  stochastic training caches stop safely at `"host_preprocessed"`. Synchronous `num_workers=0` produces identical RNG
  outputs with standard Python stack traces and structured `(source, split, record_id, path, worker_pid, stage)` errors
  (with `worker_pid == os.getpid()`), main-process `MetadataSidecar` updates never race across worker processes, and
  opening a v1 snapshot fails immediately with `"unsupported_v1_format"`.

______________________________________________________________________

## Technical Plan (Architecture)

### 1. Package Layout & Acyclic Host-Worker Import Firewall

`justdata` v2.0 makes platform-neutral `jax` a standard base dependency (matching Equinox, Optax, and Orbax—never
pinning CUDA or TPU `jaxlib` wheels) while enforcing an **acyclic one-way package firewall**:
`justdata.jax -> justdata.core` (never `core -> jax`).

Under `spawn` multiprocessing—required alongside JAX/CUDA because `fork` deadlocks C++/CUDA threads—initializing
`jaxlib`/CUDA inside CPU workers causes VRAM exhaustion and hangs. The firewall therefore separates three verification
layers:

1. **Static & host-module isolation:** Zero `jax`, `jaxlib`, or `scipy` imports exist anywhere under
   `src/justdata/core/`, `src/justdata/vision/host/`, `src/justdata/acoustic/host/`, or eager modality registration/spec
   modules (`src/justdata/vision/{specs,presets,datasets}.py`,
   `src/justdata/acoustic/{configs,presets,datasets,schema,evals}.py`). Enforced statically via `ruff` `TID251` and
   verified in standalone subprocess import tests
   ([`tests/test_import_firewall.py`](../../tests/test_import_firewall.py)) asserting `"jax"`, `"jaxlib"`, and `"scipy"`
   never enter `sys.modules` when importing host packages.
1. **Spawned-worker device-package guard:** Inside Grain `mp_prefetch` workers, `_WorkerInitFn` and post-unpickle checks
   (`__setstate__`, active once `_WorkerInitFn` has set `_IN_GRAIN_WORKER`) assert `"justdata.jax"`,
   `"justdata.vision.device"`, and `"justdata.acoustic.device"` are absent from `sys.modules` (catching custom user
   `__main__` scripts leaking device objects).
1. **Grain `tree_lib` GPU-context guard:** Because `grain==0.2.19` (`grain._src.core.tree_lib`) unconditionally imports
   `jax.tree_util` inside spawned workers before `worker_init_fn` executes,
   [`assert_worker_isolation()`](../../src/justdata/core/engine.py) calls
   `os.environ.setdefault("JAX_PLATFORMS", "cpu")` plus `jax_config.update("jax_platforms", "cpu")` via
   `sys.modules.get("jax")` (remaining Ruff `TID251`-clean) and asserts zero non-CPU XLA backends are initialized by
   reading `jax._src.xla_bridge._backends` (never the initializing `jax.extend.backend.backends()`).

Top-level [`src/justdata/__init__.py`](../../src/justdata/__init__.py),
[`src/justdata/core/__init__.py`](../../src/justdata/core/__init__.py),
[`src/justdata/vision/__init__.py`](../../src/justdata/vision/__init__.py),
[`src/justdata/acoustic/__init__.py`](../../src/justdata/acoustic/__init__.py), and host subpackages
([`src/justdata/vision/host/__init__.py`](../../src/justdata/vision/host/__init__.py),
[`src/justdata/vision/host/sources/__init__.py`](../../src/justdata/vision/host/sources/__init__.py),
[`src/justdata/vision/host/geometry.py`](../../src/justdata/vision/host/geometry.py),
[`src/justdata/acoustic/host/__init__.py`](../../src/justdata/acoustic/host/__init__.py),
[`src/justdata/acoustic/host/sources/__init__.py`](../../src/justdata/acoustic/host/sources/__init__.py)) use PEP 562
lazy `__getattr__` exports:

- Top-level [`src/justdata/__init__.py`](../../src/justdata/__init__.py) exposes `__version__` and **exactly 9 lazy
  public symbols**: JAX-free inventory entrypoints (`admit_inventory`, `open_inventory` from
  [`src/justdata/core/inventory.py`](../../src/justdata/core/inventory.py)), JAX-bound orchestration (`PipelineBundle`,
  `ReplayEpoch`, `load`, `load_inventory`, `load_replay_epoch` from
  [`src/justdata/jax/loader.py`](../../src/justdata/jax/loader.py) and `compute_feature_stats` from
  [`src/justdata/jax/stats.py`](../../src/justdata/jax/stats.py)), and `create_corruption_datasets` from
  [`src/justdata/corruptions.py`](../../src/justdata/corruptions.py). Lower-level JAX runtime primitives (`DeviceStage`,
  `DevicePrefetcher`, `etl`, `topology_from_jax`, `sample_beta`, `apply_scoped_batch_mix`, etc.) live in
  [`src/justdata/jax/__init__.py`](../../src/justdata/jax/__init__.py) and are **not** re-exported at top-level
  `justdata`; `justdata.jax` injects `jax.profiler.TraceAnnotation` as the
  `trace_span: Callable[[str], AbstractContextManager]` callback into
  [`src/justdata/core/engine.py`](../../src/justdata/core/engine.py).
- [`src/justdata/core/__init__.py`](../../src/justdata/core/__init__.py) keeps the 11 Arrow-backed `cache` / `inventory`
  exports lazy behind PEP 562 `__getattr__` so importing `justdata.core` does not eagerly load `pyarrow`, while host
  subpackage PEP 562 loaders ensure importing
  [`justdata.vision.host.sources.hf`](../../src/justdata/vision/host/sources/hf.py) or
  [`justdata.acoustic.host.sources.hf`](../../src/justdata/acoustic/host/sources/hf.py) in an `[hf]`-only environment
  never requires Pillow, OpenCV, `soundfile`, or `soxr` at package import time.
- Modality bundle/stats orchestrators ([`src/justdata/corruptions.py`](../../src/justdata/corruptions.py),
  [`src/justdata/vision/minic.py`](../../src/justdata/vision/minic.py),
  [`src/justdata/vision/eval_buckets.py`](../../src/justdata/vision/eval_buckets.py) re-exported at
  `justdata.vision.load_bucketed_eval`, [`src/justdata/vision/pipelines.py`](../../src/justdata/vision/pipelines.py),
  [`src/justdata/acoustic/corruptions.py`](../../src/justdata/acoustic/corruptions.py),
  [`src/justdata/acoustic/dcase2025.py`](../../src/justdata/acoustic/dcase2025.py),
  [`src/justdata/acoustic/stats.py`](../../src/justdata/acoustic/stats.py)) live outside `*.host.*`.
- **Lazy-safe registration lifecycle:** Modality registration modules (`vision/{presets,datasets,specs}.py` and
  `acoustic/{presets,datasets,configs,schema,evals}.py`) register JAX-free frozen `PipelineSpec` dataclasses and
  `RecordSource` URI factories on `import justdata.vision` / `import justdata.acoustic` without importing `*.device.*`
  (note [`src/justdata/vision/specs.py`](../../src/justdata/vision/specs.py) eagerly imports `DenseGeometryConfig`,
  `PanopticGeometryConfig`, and the `CropType` / `InterpolationMode` / `PadMode` aliases from
  [`src/justdata/vision/host/geometry.py`](../../src/justdata/vision/host/geometry.py), `OverflowPolicy` from
  [`src/justdata/vision/host/panoptic_targets.py`](../../src/justdata/vision/host/panoptic_targets.py), and the
  `_MAX_INT16_TARGETS` bound from
  [`src/justdata/vision/host/semantic_targets.py`](../../src/justdata/vision/host/semantic_targets.py), all of which
  keep Pillow/OpenCV lazy and import zero JAX/SciPy); device modules (`vision/device/*`, `acoustic/device/*`) are
  imported lazily only inside `spec.compile()` in the main process.

```text
+---------------------------------------------------------------------------------+
|                              OPTIONAL EXTRAS                                    |
|  [hf]: datasets>=4.5.0    [tfds]: tensorflow-datasets, array-record>=0.8.1      |
|                                   (array-record: non-win32)                     |
|  [wilds]: wilds>=2.0.0    [acoustic-ffmpeg]: av (PyAV)                          |
|  [golden]: torch, torchaudio, torchlibrosa, opencv-python-headless (CI only)    |
+---------------------------------------------------------------------------------+
           |  (RecordSource / AudioDecoder;            |  (verify acoustic.device
           v   golden verifies vision.host.poisson)    v   frontends)
+-----------------------------------------+    +----------------------------------+
|    HOST PACKAGES (0% JAX/scipy;         |    |    DEVICE & RUNTIME PACKAGES     |
|    statically enforced via ruff TID251) |    |    (PURE JAX; <- imports core)   |
|                                         |    |                                  |
|  justdata.core (modality-neutral)       |    |  justdata.jax                    |
|   - engine.py (Grain + block-interleave)|<---|   - loader.py (load,             |
|   - _storage.py (Arrow IPC + manifest)  |    |     load_inventory,              |
|   - protocols.py (RecordSource,         |    |     load_replay_epoch,           |
|     HostTransform, DeviceOp,            |    |     PipelineBundle)              |
|     DeviceTransform, BatchSchema)       |    |   - stages.py (DeviceStage)      |
|   - specs.py (_SerializableConfig,      |    |   - topology.py                  |
|     PipelineSpec, TopologySpec,         |    |     (topology_from_jax)          |
|     LoaderOptions, HostStage,           |    |   - prefetch.py (per-leaf H2D)   |
|     PipelinePlan)                       |    |   - prng.py (3-word coord fold)  |
|   - executed_config.py, filters.py      |    |   - mixing.py ([D, B_local] vmap |
|   - registry.py, sources.py, replay.py  |    |     + 16-step sample_beta)       |
|   - metadata.py, stats.py (np.float64)  |    |   - etl.py (main-proc batched    |
|   - inventory.py (admit/open_inventory) |    |     JIT driver), stats.py        |
|   - cache.py                            |    |  justdata.corruptions            |
|                                         |    |                                  |
|  justdata.vision.host                   |    |  justdata.vision.device          |
|   - decode.py (Pillow + header guards)  |    |   - ScaleUint8ToFloat32,         |
|   - crops.py, auto_augment.py           |    |     photometrics, 9x9 blur,      |
|     (pure-Pillow CPU RA/TA, zero cv2)   |    |     normalize, RandomErasing,    |
|   - OpenCV restore_dense_scores &       |    |     Mixup/CutMix, late mask      |
|     filters/corruptions (per-sample)    |    |     expansion, upsample helper   |
|   - geometry.py, panoptic_targets.py,   |    |  justdata.vision.{minic,         |
|     semantic_targets.py (int16 map)     |    |    eval_buckets, pipelines}      |
|   - poisson.py (np.float64 FFT DST-I)   |    |                                  |
|   - sources/{files,hf,zenodo,tfds,wilds}|    |                                  |
|                                         |    |  justdata.acoustic.device        |
|  justdata.acoustic.host                 |    |   - WavMix (pre-STFT),           |
|   - decoding.py (soundfile + opt. av)   |    |     STFT/Mel/LogMel/MFCC/PCEN/   |
|   - resampling.py (soxr), segment.py    |    |     Kaldi/AST (Precision.HIGHEST)|
|   - corruptions/ (pure-NumPy ops),      |    |   - FeatureNorm, SpecAugment+,   |
|     eval_views.py                       |    |     ConvertLayout, Patchout,     |
|   - sources/{hf,local,dcase2025}.py     |    |     AudioMixup/CutMix/MixStyle   |
|                                         |    |  justdata.acoustic.{corruptions, |
|                                         |    |    dcase2025, stats}             |
+-------------------+---------------------+    +-----------------+----------------+
                    |  Static compact NumPy batch + masks        ^
                    +---- ONE-WAY H2D (async double-buffered) ---+
                          per-leaf device_put / local-data
```

Dependency allocation in [`pyproject.toml`](../../pyproject.toml):

| Extra / Layer                                     | Packages                                                                                                                                                            | Notes                                                                                                                                                                                                                                                                                                               |
| :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Core (`justdata`)                                 | `grain>=0.2,<0.3`, `numpy`, `pyarrow`, `jax`, `loguru>=0.7.3`, `filelock>=3.20`, `threadpoolctl`                                                                    | Zero `tensorflow`, zero `torch`, zero direct `scipy`. Platform-neutral `jax` (never pins CUDA/TPU `jaxlib` plugins); `ruff` `TID251` bans `jax`, `jaxlib`, and `scipy` in `core/`, `vision/host/`, `acoustic/host/`, and eager modality spec/registration modules.                                                  |
| Vision (`justdata[vision]`)                       | `pillow>=12.2.0`, `opencv-python-headless`                                                                                                                          | Functional specialization: Pillow for `uint8` decode, `timm`-parity bicubic/bilinear crops, and pure-Pillow host CPU RA/TA; OpenCV for multi-channel `float32` `restore_dense_scores`, spatial filters, and corruptions.                                                                                            |
| Acoustic (`justdata[acoustic]`)                   | `soundfile>=0.12`, `soxr>=0.5`                                                                                                                                      | Zero `torch`, zero `torchcodec`, zero direct `scipy` dependency or host-worker `scipy` imports (pure NumPy covers all host audio filters and corruptions).                                                                                                                                                          |
| Acoustic Containers (`justdata[acoustic-ffmpeg]`) | `av` (PyAV)                                                                                                                                                         | Optional torch-free demuxer for MP4/M4A/AAC/WebM HF audio datasets.                                                                                                                                                                                                                                                 |
| Catalog Extras                                    | `[hf]` (`datasets>=4.5.0`, no `[audio]` extra); `[tfds]` (`tensorflow-datasets>=4.9.9`, `array-record>=0.8.1; sys_platform != 'win32'`); `[wilds]` (`wilds>=2.0.0`) | Catalog loaders stay isolated; optional `[wilds]` resolves standard PyPI `torch` wheels when opted into.                                                                                                                                                                                                            |
| Golden CI (`justdata[golden]`)                    | `torch==2.10.0`, `torchaudio==2.10.0`, `torchlibrosa==0.1.0`, `opencv-python-headless==5.0.0.93`                                                                    | Opt-in external-oracle test suite only; `[tool.uv] conflicts = [[{"extra": "golden"}, {"extra": "wilds"}]]` scopes `[tool.uv.sources]` `pytorch-cpu` to `[golden]` in `uv@0.11.16`. Downstream `pip` users pass `--extra-index-url https://download.pytorch.org/whl/cpu` because `pip` ignores `[tool.uv.sources]`. |
| Dev (`justdata[dev]`)                             | `datasets>=4.5.0`, `matplotlib>=3.10.8`, `opencv-python-headless`, `pillow>=12.2.0`, `pytest>=9.0.2`, `soundfile>=0.12`, `soxr>=0.5`                                | Public test/example convenience extra, separate from the `[dependency-groups].dev` development group.                                                                                                                                                                                                               |

### 2. Core Data Flow (Online Training/Eval & Stage-Typed Offline ETL)

Online training and evaluation enforce a strict one-way H2D crossing. Both `HostStage` (segmented into `preprocess` and
`augment` per-sample `HostTransform` tuples, the `host_preprocess` and `host_augment` segments below; preprocess is
deterministic by convention, not by validation: a stochastic preprocess op runs with record-addressed RNG and makes an
`"auto"` `CachePolicy` raise `stochastic_upstream` unless `allow_stochastic_freeze=True`) and `DeviceStage` (an ordered
tuple of typed `DeviceOp`s carrying `scope`, `is_stochastic`, and optional named `cutpoint` tags) declare exact
stochastic boundaries so `CachePolicy` v2 auto-caches at the latest deterministic cutpoint without silently freezing
training augmentations.

```text
ONLINE TRAINING / EVALUATION (Strict One-Way H2D)
=================================================
[RecordSource: Arrow IPC / mmap HF Arrow / Local Files & Manifests / ArrayRecord]
   |
   |  (Grain MapDataset + stateless O(1) Feistel index shuffle + sentinel -1 tail pad
   |   + block-interleaved global-batch sharding; spawn workers, threadpoolctl clamp)
   v
[HostStage (all HostTransforms run inside one _SlotExecuteTransform, wrapped by the _SlotMapAdapter
            grain.transforms.Map in core.engine;
            bypassed for sentinel -1 pad slots)]
   |  1. host_preprocess (HostStage.preprocess, deterministic by convention: decode, header/byte guards, format norm, soxr resample,
   |                      audio channel selection & conditioning)
   |  2. host_augment    (HostStage.augment: spatial crops/geometry, pure-Pillow CPU RA/TA, fixed eval_canvas,
   |                      compact int16 target_index_map, audio waveform_augment -> segment /
   |                      multi_crop [B, V, T, C])
   v
[Engine Collation: worker-side .batch(host_batch_size) + sentinel dynamic-dim reconciliation]
   |  (Compact static NumPy batch over Grain WithOptionsIterDataset(DatasetOptions(min_shm_size=65_536));
   |   _PostBatchTransform always attaches rank-0 epoch/view/batch_index and, only when
   |   num_workers > 0, makes >= 64 KiB numeric leaves C-contiguous; zero strings in IPC; main process retains host
   |   (global_record_index, view_id, padding_mask) and joins string metadata via
   |   source.get_record_metadata(idx) + PipelinePlan descriptors)
   v
[Boundary Schema Validator (shapes, dtypes, no string leaves)]
   |
   |  === SINGLE ASYNC ONE-WAY H2D (Double-Buffered DevicePrefetcher; sync at prefetch=0) ===>
   |      Per-leaf sharding: shard [B, ...] leaves; replicate rank-0 scalars
   |      Single-host: per-leaf device placement / Multi-host: process-local global array assembly
   v
[DeviceStage: ordered tuple of DeviceOp -> pure (batch, key=None) -> batch]
   |  - Acoustic (non-AST): optional pre-STFT WavMix -> STFT/Mel/Kaldi/EfficientAT
   |                        (cutpoint="device_frontend", canonical [B, T, F, C] or [B, T, C])
   |                        -> optional FeatureNormalizationOp -> per-sample spectrogram augs (SpecAugment+)
   |                        -> ConvertAudioLayoutOp (layout + output_key) -> Patchout
   |                        -> AudioMixup/AudioCutMix/BatchMixStyle (0-collective sample_beta)
   |                        -> optional CastAudioDtypeOp -> optional PrepareAudioLabelsOp
   |  - Acoustic (AST):     optional ASTMixWaveformsOp -> ASTKaldiFbankOp (valid_frames zero-mask)
   |                        -> ASTPadOrCropFbankOp (cutpoint="device_frontend")
   |                        -> optional ASTSpecAugmentOp -> ASTNormalizeFbankOp
   |                        -> optional ASTAddNoiseAndRollOp -> ConvertAudioLayoutOp
   |                        -> optional CastAudioDtypeOp -> optional PrepareAudioLabelsOp
   |  - Vision order:       ScaleUint8ToFloat32 (uint8->f32/255.0, restoring float32 CONSTANT
   |                        spec.geometry.image_pad_value/255.0 on ~source_valid_mask)
   |                        -> [0, 1] photometrics (source_valid_mask contrast + CONSTANT restore)
   |                           / DINOv2PhotometricOp (fused jitter, grayscale,
   |                           9x9 blur, solarize@0.5 kernels) -> NormalizeImage
   |                        -> optional PermuteNHWCToNCHW -> RandomErasingOp
   |                        -> [D, B_local] vmap padding_mask-aware MixupCutMixOp
   |                           (0-collective sample_beta + justdata.jax.mixing.smooth_labels;
   |                            or PrepareLabelsOp when mixing inactive)
   |                        -> late ExpandTargetIndexMapOp -> 4D bool masks
   |  (Executed standalone via jax.jit OR fused inside @eqx.filter_jit train_step)
   v
[Equinox / JAX Model Forward + Backward + rollfast Optimizer Step]
   |  (Dense eval only: compact patch-grid/canvas logits D2H -> host OpenCV
   |   restore_dense_scores / restore_dense_predictions with zero XLA recompiles)


STAGE-TYPED OFFLINE CACHE & STATS CUTPOINTS (Eager Per-Sample Arrow IPC; Auto-Gated by is_stochastic)
=====================================================================================================
  cutpoint="host_preprocessed"  : [host_preprocess] -> per-sample Arrow IPC cache v2
                                  (auto-default when host_augment is stochastic: caching decoded RGB
                                   images or resampled waveforms prior to stochastic crops/host augs)
  cutpoint="host_ready"         : [host_preprocess + host_augment] -> per-sample Arrow IPC cache v2
                                  (vision deterministic default; acoustic deterministic-host with
                                   pre-STFT WavMix or AST ASTMixWaveformsOp; reloads into DeviceStage)
  cutpoint="device_frontend"    : [HostStage] -> [Main-Process jax.jit(DeviceStage prefix) -> unbatch,
                                  strip padding_mask==False] -> per-sample Arrow IPC / np.float64 stats
                                  (acoustic deterministic-host default without pre-STFT WavMix or AST
                                   ASTMixWaveformsOp; reloads into post-cutpoint DeviceStage tail)
```

All three cache cutpoints materialize eagerly in canonical `0..N-1` record order and persist **unbatched per-sample
records** (for `"device_frontend"`, [`justdata.jax.etl`](../../src/justdata/jax/etl.py) unbatches each local JIT output
and drops `padding_mask == False` tail rows before writing Arrow IPC). Reloading any cache still executes shuffling,
block-interleaved sharding, engine batching, and tail padding dynamically.

### 3. Declarative Specs, `PipelineBundle` & Minimal Registries

v1's 4-tuple `(preprocess_fn, augment_fn, late_augment_fn, postprocess_fn)`, 35-parameter `load_ds`, `smart_merge`,
closure factories, `inspect.signature` config resolvers, `core/presets.py`, `core/adapters.py`, and 18 global registries
are retired and consolidated onto existing TF-free primitives:

1. **Unified Frozen Specs (`_SerializableConfig` & `PipelineSpec`):** Promote `_SerializableConfig` (exposing `to_dict`,
   `to_json`, `from_dict`, `from_json`, `replace`, `hash`, and `validate`) from
   [`src/justdata/acoustic/configs.py`](../../src/justdata/acoustic/configs.py) into
   [`justdata.core.specs`](../../src/justdata/core/specs.py), backed exclusively by the canonical serializer
   `canonical_config_json` in [`justdata.core.executed_config`](../../src/justdata/core/executed_config.py) (retiring
   duplicate spec/config JSON serializers and retiring `core/presets.py` / `ResolvedPreset`). Module-local identity
   digests outside `_SerializableConfig` keep their own compact `json.dumps(..., separators=(",", ":"))` encodings,
   because changing them would change persisted digests: corruption descriptor `to_json`,
   `CompositeDescriptor.identity`, `corruption_stack_identity` (which sorts keys like the others and keeps stack steps
   in order as a JSON list), the dense-loader `record_seeds_sha256` digest in
   [`vision/pipelines.py`](../../src/justdata/vision/pipelines.py), and the acoustic frontend and AST op digests. Reuse
   `AudioPreset` and its nested configs (`STFTConfig`, `MelConfig`, etc.) in
   [`acoustic/configs.py`](../../src/justdata/acoustic/configs.py) and `DenseGeometryConfig` / `PanopticGeometryConfig`
   in [`vision/host/geometry.py`](../../src/justdata/vision/host/geometry.py), mirroring that frozen dataclass pattern
   for vision (`VisionClassificationSpec` with `num_repeats: int = 1` for Repeated Augmentation, `VisionDINOv2Spec`,
   `VisionSegmentationSpec` and `VisionPanopticSpec` with `eval_canvas: tuple[int, int] | None = None`). Presets live
   directly in `Registry[PipelineSpec]` (with explicit aliases such as `"cifar10"` -> `"cifar"` where v1 relied on
   prefix fallback) and construct via `Spec.from_preset(...).replace(...)`.
1. **Modality-Neutral Compilation (`spec.compile`) without `core -> modality` Imports:** Each modality's `PipelineSpec`
   subclass implements an abstract method
   `spec.compile(mode: PipelineMode, *, start_cutpoint: str | None = None, mixing_scope: MixingScope = "per_device", data_shards: int = 1) -> PipelinePlan`
   returning:
   - `HostStage(preprocess: tuple[HostTransform, ...] = (), augment: tuple[HostTransform, ...] = (), op_index_offset: int = 0)`
     (in [`justdata.core.specs`](../../src/justdata/core/specs.py), exposing `is_preprocess_stochastic`,
     `is_augment_stochastic`, and `is_stochastic` properties): Grain-independent picklable `HostTransform` callables
     (frozen `@dataclass`es for every built-in op except the plain-class `DCASE2025Task1Adapter`;
     `__call__(self, sample: dict[str, Any], rng: np.random.Generator | None) -> dict[str, Any]` with
     `is_stochastic: bool`), executed inside [`justdata.core.engine`](../../src/justdata/core/engine.py) by
     `_SlotExecuteTransform` for training/eval batches and by `_CanonicalRecordTransform` for the per-record stream
     `iter_canonical_records` feeds to cache materialization (both call `_apply_host_transforms` with their own
     `op_index_offset`; the canonical stream runs inline when `num_workers == 0`). The `grain.transforms.Map` adapters
     (`_SlotMapAdapter`, `_PostBatchMapAdapter`, and the canonical-record `_CanonicalMapAdapter`) are defined inside the
     engine's builder functions so `grain` stays a lazy import; they hold only picklable module-level transforms (zero
     captured user closures, zero worker-side registry lookups, zero `grain` imports outside
     [`engine.py`](../../src/justdata/core/engine.py)). `op_index_offset` counts stochastic upstream ops already
     applied, so a tail plan keeps full-pipeline host `op_index` values.
   - `DeviceStage(ops: tuple[DeviceOp, ...] = (), op_index_offset: int = 0)` (in
     [`justdata.jax.stages`](../../src/justdata/jax/stages.py), implementing the JAX-free `DeviceTransform` protocol in
     [`justdata.core.protocols`](../../src/justdata/core/protocols.py), which also exports `CANONICAL_ARRAY_DTYPES` and
     `ALLOWED_ARRAY_DTYPES`): a pure callable `(batch, key: jax.Array | None = None) -> batch` wrapping an ordered tuple
     of pure batch-level `DeviceOp`s where each declares `scope: OpScope` (`"per_sample"` or `"per_batch"`),
     `is_stochastic: bool`, and an optional `cutpoint: str | None` tag. `DeviceStage` exposes aggregate
     `is_stochastic: bool` and passes each stochastic `DeviceOp` its own `(op_index)`-folded key stream (`Key[B]` via
     `fold_sample_keys` for `"per_sample"` or shard/batch keys via `fold_batch_key` for `"per_batch"`), preventing
     correlated draws across multiple stochastic ops in one stage. Unlike the host stage, device `op_index` is
     positional over *all* ops: `op_index = op_index_offset + local_idx` counts deterministic ops too, and
     `suffix_after(cutpoint)` advances `op_index_offset` by the tag's position plus one, so a device tail keeps the
     full-stage indices.
   - Tail-plan support: Vision supports `start_cutpoint` in `("host_preprocessed", "host_ready")`; Acoustic supports
     `("host_preprocessed", "host_ready", "device_frontend")`. `"host_preprocessed"` skips `host_preprocess` and runs
     `host_augment` + full `DeviceStage`, with `load()` setting `HostStage.op_index_offset` to the number of stochastic
     `host_preprocess` ops so `host_augment` draws keep their full-pipeline `op_index`; `"host_ready"` skips all of
     `HostStage` and runs full `DeviceStage`; `"device_frontend"` skips `HostStage` and runs `DeviceStage` ops strictly
     after the `"device_frontend"` tag.
1. **Single Ownership of Runtime Options & Public Loading Entrypoints
   ([`justdata.core.inventory`](../../src/justdata/core/inventory.py),
   [`justdata.jax.loader`](../../src/justdata/jax/loader.py), and
   [`justdata.jax.stats`](../../src/justdata/jax/stats.py), lazily re-exported at `justdata`):** `LoaderOptions` is the
   single owner of runtime execution parameters (keeping `PipelineSpec` presets seed- and mode-agnostic).
   `global_batch_size: int` is **required** with no default; all other fields carry explicit defaults:
   `mode: PipelineMode = "train"`, `seed: int = 0`, `view: int = 0` (independent deterministic stream selector for
   multi-view or parallel evaluation streams), `num_workers: int = 4`, `per_worker_buffer_size: int = 2`,
   `intra_op_threads: int | None = None`, `drop_remainder: bool | None = None` (resolved via the
   `effective_drop_remainder` property to `True` in `"train"` and `False` in `"eval"`),
   `mixing_scope: MixingScope = "per_device"`, and `metadata_mode: MetadataMode = "numeric_only"` (`"none"`,
   `"numeric_only"`, or `"full"`). `AdmittedInventory` implements `RecordSource`; passing `pre_filter is not None`
   whenever any input `source` is an `AdmittedInventory` raises `ValueError` across `load` and `load_replay_epoch`,
   while `load_inventory` omits the `pre_filter` parameter altogether (so passing `pre_filter=...` raises `TypeError`).

```python
# In justdata.core.inventory (JAX-free; re-exported at top-level justdata):
def open_inventory(
    snapshot_dir: str | os.PathLike[str], *, mmap: bool = True, verify_sha256: bool = True
) -> AdmittedInventory: ...

# In justdata.jax.loader and justdata.jax.stats (lazily re-exported at top-level justdata):
def load(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,      # None defaults to topology_from_jax()
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,  # rejects raw callables & AdmittedInventory inputs
) -> PipelineBundle: ...

def load_inventory(
    admitted: AdmittedInventory,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec | None = None,      # None defaults to topology_from_jax()
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
) -> PipelineBundle: ...                       # no pre_filter param (passing pre_filter raises TypeError)

def load_replay_epoch(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    epoch: int = 0,
    state: ReplayState | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,          # unconditionally rejects allow_stochastic_freeze=True
    sidecar: MetadataSidecar | None = None,    # immutable only; mutable raises "streaming_sidecar"
    pre_filter: MetadataFilter | None = None,  # rejects AdmittedInventory inputs
) -> ReplayEpoch: ...
# ReplayEpoch(bundle: PipelineBundle, state: ReplayState, remaining_batches: int, remaining_examples: int)

def compute_feature_stats(
    bundle: PipelineBundle,             # requires mode="eval" and bundle.topology.process_count == 1
    *,
    feature_key: str,
    axes: Sequence[str | int],
    groupby: str | Sequence[str] | None = None,
    cutpoint: str | None = None,        # None runs full eval DeviceStage; masks padding_mask == False
) -> dict[Any, dict[str, Any]]: ...

@dataclass(frozen=True)
class PipelineBundle:
    mode: PipelineMode
    spec: PipelineSpec
    topology: TopologySpec              # resolved host/device sharding & DP process topology
    config: ExecutedConfig              # schema_version=2 canonical JSON + sha256
    cardinality: int                    # exact total global batch count for the epoch
    run_key: jax.Array                  # fold_in(jax.random.key(loader_options.seed), loader_options.view)
    host_schema: BatchSchema            # leading dim host_batch_size (global_batch_size // effective_dp_process_count)
    device_schema: BatchSchema          # leading dim global_batch_size after H2D + DeviceStage
    device_transform: DeviceTransform   # pure un-jitted (batch, key: jax.Array | None = None) -> batch (DeviceStage)

    def iter_host(
        self,
        *,
        epoch: int | None = None,       # None -> 0 (or bound state.epoch on ReplayEpoch); stochastic-freeze caches accept only 0
        metadata_mode: MetadataMode | None = None,
    ) -> HostBatchIterator: ...         # context-managed iterator with .close()
    def iter_device(
        self,
        *,
        sharding: jax.sharding.Sharding | None = None,
        prefetch: int = 2,
        epoch: int | None = None,
        validate_every_batch: bool = False,
    ) -> DeviceBatchIterator: ...       # context-managed async H2D prefetcher with .close()
    def iter_ready(
        self,
        *,
        key: jax.Array | None = None,   # defaults to self.run_key if device_transform.is_stochastic
        sharding: jax.sharding.Sharding | None = None,
        prefetch: int = 2,
        epoch: int | None = None,
        validate_every_batch: bool = False,
    ) -> ReadyBatchIterator: ...        # JIT-compiles device_transform when num_workers > 0; eager at 0
    def describe(self) -> str: ...      # returns [Host/Grain] vs [Device/JAX] stages, dtypes, shapes
```

Key ergonomics and safety rules:

- **Immutable descriptor vs. iterator lifecycles:** `PipelineBundle` holds zero OS resources (no `.close()` method);
  `HostBatchIterator`, `DeviceBatchIterator`, and `ReadyBatchIterator` are context managers with `.close()`;
  `HostBatchIterator` and `ReadyBatchIterator` register `weakref.finalize` teardown, while `DeviceBatchIterator` relies
  on the finalizer of the `DevicePrefetcher` it wraps.
- **PRNG key safety:** Calling `bundle.device_transform(batch, key=None)` directly raises `ValueError` naming active
  stochastic ops when `is_stochastic` is `True` (deterministic `eval` transforms accept `key=None`). In
  `bundle.iter_ready(key=None)`, `key=None` defaults to `self.run_key` when stochastic so notebooks and eval loops work
  with one call.
- **Fusion flexibility & eager debug mode:** Because `bundle.device_transform` is a plain un-jitted Python/JAX function
  until the caller wraps it in `jax.jit` or `@eqx.filter_jit` (and `iter_ready` skips JIT compilation when
  `num_workers == 0`), setting `LoaderOptions(global_batch_size=..., num_workers=0)` and passing `prefetch=0` to
  `iter_device` / `iter_ready` runs host and device synchronously on the consumer thread and eagerly with standard stack
  traces and `breakpoint()` (with the default `prefetch=2`, `RecordSource` and `HostTransform` code runs on the
  `justdata-device-prefetch` thread). Callers can fuse `bundle.device_transform` inside
  `@eqx.filter_jit def train_step(...)` or wrap `jax.jit(bundle.device_transform)` standalone when iterating on
  augmentation parameters or FixRes (train-test resolution adjustment) sizes without recompiling the model and
  optimizer.
- **Minimal registries:** Generic `Registry[T]` in
  [`src/justdata/core/registry.py`](../../src/justdata/core/registry.py) (which also exports `qualified_name`) handles
  thread-safe exact-key lookups and explicit aliases (`PRESET_REGISTRY`, `DATASET_REGISTRY`, and plain `Registry[Any]`
  modality registries `VISION_CORRUPTION_REGISTRY` / `ACOUSTIC_CORRUPTION_REGISTRY` via `CORRUPTION_REGISTRIES` /
  `get_corruption_registry`, while corruption version contracts live in the modality corruption registries).
  [`src/justdata/core/sources.py`](../../src/justdata/core/sources.py) retains the longest-prefix URI resolver (8
  registered prefixes: `"hf:"`, `"hf_audio:"`, `"zenodo:"`, `"local_audio:"`, `"dcase2025:"`, `"dcase2025_task1"`,
  `"wilds:"`, `"tfds:"`) and exports `list_source_prefixes`. Global string adapter registration (`core/adapters.py`) is
  retired; `InventorySource.adapter` accepts `Callable[[dict], dict] | None` only, and each `RecordSource` emits
  canonical records directly.

### 4. Unified Random-Access Host Engine ([`justdata.core.engine`](../../src/justdata/core/engine.py)) & Metadata Contracts

Google Grain is isolated behind [`justdata.core.engine`](../../src/justdata/core/engine.py) so public APIs expose
`justdata`'s modality-neutral `RecordSource` and `HostTransform` protocols rather than pre-1.0 Grain types.

#### 4.1 Unified Random-Access Execution, Multi-Split Composition & Deterministic Host RNG

Every built-in v2.0 source is $O(1)$ random-access indexable: Hugging Face `datasets.load_dataset(..., cache_dir=...)`
caches locally as uncompressed memory-mapped Arrow IPC (`ds_hf[i]` does not decompress Parquet row groups), while
`zenodo:`, `wilds:`, `local_audio:`, `dcase2025:`, and local vision file lists build deterministic local path tables at
startup, and `AdmittedInventory` v2 / `CachePolicy` v2 / `ArrayRecord` are natively indexed. Arrow-backed
`RecordSource`s omit open `pyarrow.memory_map` handles in `__getstate__`—`ArrowRecordStore.__getstate__` pickles a
3-tuple `(path, manifest, mmap)` and `AdmittedInventory.__getstate__` pickles a 5-tuple
`(path, report, manifest, schema.to_dict(), mmap)` (reconstructing `BatchSchema` via `BatchSchema.from_dict` in
`__setstate__`)—and open per-worker memory-mapped readers lazily on first worker `__getitem__` (with fork-PID reset)
without re-hashing the file (verification runs once in the main process prior to spawning workers).

- **Single `RecordSource` protocol:** Every source implements `__len__`, `__getitem__(index)`, `source_digest() -> str`
  (SHA-256 manifest digest for `AdmittedInventory`/local manifests, Arrow cache fingerprint for `hf:`/`hf_audio:`), and
  main-process-only `get_record_metadata(index) -> Mapping[str, Any]`. Multi-split or multi-source calls
  (`split: str | Sequence[str]` or a sequence of sources) compose via an index-offset `ConcatRecordSource`, while
  filtered views wrap an index map in `IndexedRecordSource`.
- **Two distinct filter contracts (zero post-index `filter_fn`):** Dynamic post-index `filter_fn` is removed across
  *all* topologies. Filtering splits into two explicit contracts:
  - **Admission-time filtering (`admit_inventory`):** `admit_inventory(..., selection=...)` runs named
    `InventoryFilter(name, version, predicate)` post-decode and post-validation, logging excluded counts and
    `(source, split, record_id, excluded_by)` entries in `report.json`. Passing `pre_filter` on any `AdmittedInventory`
    (including inside `ConcatRecordSource` / `IndexedRecordSource`) raises `ValueError` in `load` and
    `load_replay_epoch`, while `load_inventory` does not declare a `pre_filter` parameter (raising `TypeError` if
    passed).
  - **Load-time metadata filtering (`load` / `load_replay_epoch`):** `pre_filter` accepts only serializable
    [`MetadataFilter`](../../src/justdata/core/filters.py) objects (`filter_by_metadata` declarative column predicates
    with canonical JSON-sorted `set`/`frozenset` values for `*_in` criteria, or named
    `MetadataFilter(name, version, predicate)`, composable via `&` into `children: tuple[MetadataFilter, ...] = ()` and
    serializing `to_dict()` with `kind` in `{"and", "predicate", "criteria"}`), evaluated upfront via vectorized PyArrow
    columnar reads over `metadata.arrow` on Arrow-backed sources (falling back to `get_record_metadata(i)` for arbitrary
    `RecordSource`s or custom predicates; `groupby_metadata` similarly accelerates over `metadata.arrow` via
    `_groupby_metadata_arrow`) to build an exact index map. `(filter.to_dict(), selected_indices_sha256)` is hashed into
    `ExecutedConfig`, `CachePolicy` fingerprints, and `ReplayState.source_digest`; raw anonymous callables raise
    `TypeError`. Silent source skipping in v1 `fetch_ds` is removed—unreadable sources fail loudly via picklable
    `HostWorkerError` exposing direct attributes (`.source`, `.split`, `.record_id`, `.path`, `.worker_pid`, `.stage`)
    alongside its `.attribution` dict keyed by the same six fields.
- **Record & view identifier definitions:** `global_record_index` (`int64`) is the `0..N-1` post-filter slot inside the
  active `RecordSource` (or `-1` for sentinel pad rows); `record_id` (`str`) is the stable source/manifest identity;
  `row_id` (`int64`) is derived by `_derive_row_id` from integer `metadata["row_id"]` if present, else a 63-bit
  `stable_int64_hash` of composite `(dataset, split, clip_id)`, else `metadata["example_id"]` (integer or
  `stable_int64_hash`), falling back to `global_record_index`; `MetadataSidecar` keys rows separately via
  `_sidecar_example_id` in [`src/justdata/core/metadata.py`](../../src/justdata/core/metadata.py) (the composite
  `(dataset, split, clip_id)` hash, else an integer `example_id` in `[0, 2**63)` or a hashed string `example_id`) and
  raises `ValueError` for records with neither; and `view_id` (`int64`) identifies a derived view matching static view
  descriptors on `PipelinePlan` (distinct from `LoaderOptions.view`, which selects an independent deterministic
  epoch/RNG stream).
- **Record-addressed host RNG (resume- and worker-count-invariant):** Let `run_seed = loader_options.seed`. Stochastic
  `HostTransform`s run inside the picklable `_SlotExecuteTransform` (or, for cache materialization,
  `_CanonicalRecordTransform`) in [`src/justdata/core/engine.py`](../../src/justdata/core/engine.py); worker execution
  wraps them in the builder-local `_SlotMapAdapter` / `_CanonicalMapAdapter` `grain.transforms.Map` subclasses, while
  `iter_canonical_records` calls `_CanonicalRecordTransform` directly when `num_workers == 0`. Both call the
  module-level `_apply_host_transforms`, which derives per-record `PCG64` NumPy generators (`make_host_rng`) seeded from
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)`—where `op_index` starts at
  `HostStage.op_index_offset` and increments strictly on `op.is_stochastic == True` transforms—rather than Grain's
  positional `RandomMap` counter, guaranteeing identical host augmentations across mid-epoch slice resumes,
  `num_workers=0` vs. `N`, and any host count. Epoch shuffling uses 4-round Feistel permutation (`_FEISTEL_ROUNDS = 4`)
  seeded from `SHA-256("justdata.feistel.v2:<run_seed>:<epoch>:<view>")`.

#### 4.2 IPC, Worker Threadpool Auto-Budgeting, `/dev/shm` Preflight & Metadata/Sidecar Semantics

- **Native Grain `MapDataset` collation & selective `SharedMemoryArray`:**
  [`src/justdata/core/engine.py`](../../src/justdata/core/engine.py) composes Grain `MapDataset` -> a single
  `.map(_SlotMapAdapter(slot_fn))` mapping `slot_k -> (b, u)`, checking `u >= N` for sentinel `-1`, computing
  `perm_pos = u // R`, skipping `grain.experimental.index_shuffle` in `mode="eval"` (`not self._shuffle`), and calling
  lazy $O(1)$-memory stateless 4-round Feistel `index_shuffle(index=perm_pos, max_index=N - 1, ...)` in `mode="train"`
  (never materializing an $O(N)$ `int64` index array) before invoking `source[global_record_index]` + `HostStage` ->
  worker-side batching with dynamic-dim sentinel reconciliation (`_batch_samples_with_sentinel_reconciliation` +
  `_build_sentinel_metadata_template`) -> `_PostBatchTransform` (attaching rank-0 `epoch`/`view`/`batch_index` and
  ensuring C-contiguity for `>= 64 KiB` arrays) ->
  `.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))` ->
  `grain.experimental.WithOptionsIterDataset(..., grain.experimental.DatasetOptions(min_shm_size=65_536))` ->
  `.mp_prefetch(...)` (default `num_workers=4`, `per_worker_buffer_size=2`). Keeping
  `min_shm_size = SHM_MIN_NBYTES = 65_536` ensures only large array leaves cross POSIX shared memory while scalar/1D
  leaves stay inline—capping shared-memory file descriptors (FDs) to 2–6 per in-flight batch (even for ~35–45-leaf
  panoptic batches, well below `ulimit -n = 1024`). On normal close or early abort, `_finalize_raw_iterator` drains and
  shuts down Grain private iterator internals (`_prefetch_ds_iter`, `_buffer`, `_executor`, `_iterators_in_use`,
  `_exhausted_iterators`, `_maybe_nonnative_parent`, and `SharedMemoryArray._del_thread_pool`) to stop shard workers
  promptly and unlink all buffered `/dev/shm` segments.
- **Auto-budgeted C-library thread clamping (`spawn`-safe, per-OS-thread `libgomp` safety):** When `num_workers > 0`,
  each worker derives its intra-op thread budget (`compute_worker_intra_op_threads`) from the process CPU affinity
  divided by `num_workers` (unclamped when `num_workers == 0`, overridable via `LoaderOptions.intra_op_threads`). Rather
  than mutating main-process `os.environ` (which races with concurrent C++ `getenv` threads and misses Grain's lazy
  `__iter__()` spawn), `_WorkerInitFn`, `_SlotExecuteTransform.__setstate__` / `_CanonicalRecordTransform.__setstate__`,
  and per-OS-thread `_ensure_current_worker_thread_clamped()` clamp optional OpenCV (`cv2.setNumThreads`, imported
  *before* the `threadpoolctl.threadpool_limits` call so OpenCV's BLAS/OpenMP DSOs are already loaded), BLAS/OpenMP
  (`threadpoolctl.threadpool_limits`, retaining limiter handles because GNU OpenMP `libgomp` tracks `num_threads` in
  thread-local storage), and PyArrow (`pa.set_cpu_count`, `pa.set_io_thread_count(1)`). Workers also verify
  `assert_worker_isolation()` both at startup and after unpickling the user's `RecordSource`/`HostTransform` graph.
- **`/dev/shm` preflight, canonical streaming & profiling hooks:** On Linux, before spawning workers in both
  `build_host_iterator` and `iter_canonical_records`, `check_dev_shm_preflight` checks estimated
  `num_workers * per_worker_buffer_size * estimated_shm_batch_bytes` (`estimated_shm_record_bytes` for
  `iter_canonical_records`) against available `/dev/shm` free space and fails fast with remediation guidance instead of
  crashing with `SIGBUS`/`ENOSPC`. `estimate_shm_batch_bytes` counts only static-shape numeric leaves at or above
  `SHM_MIN_NBYTES`, skipping leaves with a dynamic (`None`) inner dimension, so variable-length payloads are not
  budgeted; when `iter_canonical_records` receives no `estimated_shm_record_bytes`, it runs the full transform chain on
  record 0 in the main process to measure one record. `build_host_iterator` accepts an optional `trace_span`
  context-manager callback injected by `justdata.jax` (`jax.profiler.TraceAnnotation`), wrapping batch fetches in the
  `"justdata.host.next"` trace span so `justdata.core` never imports `jax`.
- **`metadata_mode` and `MetadataSidecar` contracts
  ([`src/justdata/core/metadata.py`](../../src/justdata/core/metadata.py)):**
  - **`metadata_mode`:** `"none"` omits `batch["metadata"]`; `"numeric_only"` (default on `LoaderOptions`) preserves
    v1's string-stripping contract—omitting UTF-8 string leaves rather than auto-hashing them—while in
    [`engine.py`](../../src/justdata/core/engine.py), whenever a record carries a non-empty `metadata` mapping (even if
    all keys are strings), workers still inject `row_id: int64` and `view_id: int64` and emit
    `batch["metadata"] = {"row_id": int64[B], "view_id": int64[B]}` alongside any numeric leaves (`batch["metadata"]` is
    omitted only when raw metadata is absent/`{}`, `host_schema` declares no numeric `metadata.*` leaves, and no sidecar
    is attached; the main process decides this once per source by probing `source.get_record_metadata(0)` to build the
    sentinel metadata template, and batch collation requires every valid row to share the first valid row's keys,
    raising `ValueError` when a later row adds or drops a key, so sources must carry metadata uniformly; standalone
    `apply_metadata_mode` in [`metadata.py`](../../src/justdata/core/metadata.py) pops empty `metadata` without
    injecting `row_id`/`view_id`; `stable_int64_hash`, used for `row_id`, `view_id`, and `corruption_identity_hash`,
    derives a non-negative 63-bit signed `int64` from SHA-256); `"full"` (supported on `iter_host` only; raises
    `ValueError` on `iter_device` or `iter_ready`) replaces `batch["metadata"]` with the original Python values joined
    in $O(B)$ in the main process via `source.get_record_metadata(idx)`, laid out column-wise as nested dicts of
    per-path Python lists padded with type defaults (`""`, `0`, `False`, or `None`) for sentinel and missing rows.
    Workers send zero strings over IPC. Worker-side `row_id` takes an explicit integer `row_id` from the record
    metadata, else the `stable_int64_hash` of `"dataset::split::clip_id"`, else an integer `example_id` in `[0, 2**63)`
    as-is or any other `example_id` hashed, else `global_record_index`; a numeric `view_id` already in the record
    metadata is kept instead of the static plan view id. [`metadata.py`](../../src/justdata/core/metadata.py) also
    exports `python_value`, `get_metadata_value`, `json_value`, `validate_sidecar_usage`, the `MetadataMode` alias with
    its `VALID_METADATA_MODES` set, and the `SidecarPolicy` alias (`"resume"`, `"create"`, `"overwrite"`);
    [`engine.py`](../../src/justdata/core/engine.py) imports `json_value`, `numeric_metadata`, and `stable_int64_hash`
    from it for worker-side `row_id`/`view_id` derivation, keeping `_view_key`, `_derive_row_id`,
    `_combined_view_metadata`, and `_derive_static_view_id` engine-private (the `justdata.jax.loader` sidecar tracking
    handler imports `_combined_view_metadata` so `iter_device` and `iter_host` combine view descriptors identically).
  - **`MetadataSidecar`:** Preserves v1's precomputed immutable constructors (`MetadataSidecar.from_metadata`,
    `from_inventory`, locking `immutable=True` after populating so direct `add()`/`add_view()`/`add_view_metadata()`
    mutation raises `ValueError`), `record_metadata`, `flush`, `close`, `read_jsonl`, `digest`, and
    `write_jsonl(path, *, policy="resume"|"create"|"overwrite")` (with keyword-only `policy` and `os.fsync` durability
    on both the temp file and parent directory `O_DIRECTORY` across atomic `os.replace`), adding keyword-only
    `immutable: bool = False` on `__init__`. Reserved `_TRANSPORT_FIELDS` (`row_id`, `row_fingerprint`, `view_id`,
    `view_fingerprint`) remain rejected as input keys; immutable verification compares full in-memory
    `identities[row_id]` and `view_records[(row_id, view_id)]` dicts directly while using per-key subset matching on
    `records[row_id]` (`self.records[row_id].get(name) != value`) so extra provenance fields such as `"source_record"`
    from `from_inventory()` do not fail verification. Sidecars map `row_id -> record_metadata` (from
    `source.get_record_metadata(idx)`) and `(row_id, view_id) -> view_metadata` (any non-empty `view_descriptors` dict
    on `PipelinePlan`—including numeric-only descriptors—hashes via `view_key` into `view_records`, while empty
    descriptors map to `view_id == 0`). Incremental updates during single-host iteration buffer in main-process RAM and
    flush once atomically on iterator `.close()` (preventing $O(N^2)$ disk rewrites). Whenever
    `topology.process_count > 1`, `validate_sidecar_usage` rejects *all* mutable sidecars (`not sidecar.immutable`,
    including in-memory `MetadataSidecar(path=None)`) with `ValueError` in favor of precomputed immutable sidecars
    (`MetadataSidecar.from_inventory` / `from_metadata`); `load_replay_epoch` rejects every mutable sidecar on any
    topology (`ReplayError("unsupported_replay", "streaming_sidecar", ...)`), and any attached sidecar requires
    `metadata_mode="numeric_only"` (so `iter_host(metadata_mode="full" | "none")` with a sidecar raises `ValueError`).
    During `iter_device`, `DevicePrefetcher` retains a small host-side `(global_record_index, view_id, padding_mask)`
    tuple alongside each prefetched device batch so sidecar updates never force a D2H sync stall. `iter_device` builds
    its host iterator without the sidecar, so device batches carry worker-derived `row_id`/`view_id`, while `iter_host`
    overwrites them with the IDs `record_metadata` returns. The two agree for every record a sidecar accepts: the
    sidecar rejects the reserved `row_id`/`view_id` input keys, derives the same composite or `example_id` identity, and
    raises `ValueError` for an integer `example_id` outside `[0, 2**63)` or a record with no identity, where the worker
    would hash it or fall back to `global_record_index`.

### 5. Multi-Topology Sharding, Mesh-Agnostic Mixing, PRNG & `ReplayState` v2

- **`TopologySpec` & block-interleaved global-batch sharding:**
  - `TopologySpec(process_index: int = 0, process_count: int = 1, local_device_count: int = 1, data_shards: int | None = None, dp_process_index: int | None = None, dp_process_count: int | None = None)`
    is a JAX-free frozen dataclass in [`src/justdata/core/specs.py`](../../src/justdata/core/specs.py) with derived
    properties `effective_data_shards = (process_count * local_device_count) if data_shards is None else data_shards`,
    `effective_dp_process_index = process_index if dp_process_index is None else dp_process_index`,
    `effective_dp_process_count = process_count if dp_process_count is None else dp_process_count`, and
    `local_data_shards = effective_data_shards // effective_dp_process_count`, plus methods
    `validate_global_batch_size(global_batch_size)`,
    `host_batch_size(global_batch_size) -> global_batch_size // effective_dp_process_count`, and
    `local_batch_size(global_batch_size) -> global_batch_size // effective_data_shards` (`B_local`), enforcing strict
    non-bool integer validation alongside `0 <= process_index < process_count`, `process_count >= 1`,
    `local_device_count >= 1`, `dp_process_index >= 0`, `dp_process_count >= 1`, `effective_data_shards >= 1`,
    `0 <= effective_dp_process_index < effective_dp_process_count <= process_count`, and
    `effective_data_shards % effective_dp_process_count == 0`.
    [`topology_from_jax(mesh=None, data_axis=None, *, global_batch_size=None)`](../../src/justdata/jax/topology.py)
    populates it in the main process (with `_resolve_mesh_data_axis` defaulting multi-axis meshes to `"data"` when
    present and raising `ValueError` for a multi-axis mesh with neither a `"data"` axis nor an explicit `data_axis`, and
    `batch_axis_shard_count` supporting tuple `PartitionSpec` batch axes by multiplying axis sizes), deriving
    `(dp_process_index, dp_process_count)` directly from local `data_axis` device coordinates on 2D `(dp, mp)` meshes
    (raising `ValueError` if a host's `data_axis` coordinates are non-contiguous, uneven across hosts, or do not
    partition `0..D-1` into equal non-overlapping intervals, or if `global_batch_size` is not divisible by
    `effective_data_shards` and `effective_dp_process_count`). `dp_process_count` is the number of distinct host
    intervals, which is smaller than `process_count` when several hosts share one data-parallel slice. Passing
    `topology=None` to `load`, `load_inventory`, or `load_replay_epoch` defaults to `topology_from_jax()`.
  - **Block-interleaved global-batch sharding with pre-stride sentinel padding & Repeated Augmentation (`R >= 1`):**
    Rather than contiguous $1/P$ slicing (which couples global batch membership to host count and makes post-shard
    seeking overshoot), [`src/justdata/core/engine.py`](../../src/justdata/core/engine.py) computes
    `global_batches = ceil(N / global_batch_size)` (`N // global_batch_size` when `drop_remainder=True`) over the
    epoch's stateless Feistel permutation of `0..N-1`. Within each global batch, a bijective
    `(batch, shard, local_slot)` schedule maps virtual slots across data shards: shard-major `u = b*G + d*B_local + i`
    when `num_repeats = 1` (each shard reads a contiguous block of the global batch), and transposed `u = b*G + i*D + d`
    when `num_repeats = R > 1` (matching `timm` `RASampler`'s `N`-view truncation), emitting sentinel `-1` beyond `N`
    under `drop_remainder=False` in both layouts. Each data-parallel host rank (`effective_dp_process_index`) reads its
    slice of every global batch before worker-side `.batch(host_batch_size)`. Sentinel `-1` slots short-circuit around
    `RecordSource.__getitem__` and `HostStage` to emit a zeroed schema-template row (`padding_mask=False`,
    `supervision_valid=False` when present, `global_record_index=-1`). Because both mappings are bijections over each
    global batch, every host yields the exact same `global_batches` count (preventing multi-host tail-batch collective
    deadlocks), global batch `b` contains the identical multiset of `(global_record_index, repetition_index)` pairs
    across all topologies `D` (exact same ordered rows when `R == 1`), consecutive repeats `0..R-1` land on `R` distinct
    shards whenever `D >= R` (wrapping safely when `D < R`), `next_batch` seeking stays $O(1)$, and
    `count_real_examples` remains exact.
  - **Per-leaf [`DevicePrefetcher`](../../src/justdata/jax/prefetch.py) sharding, defaults & teardown:** When
    `sharding=None`, `iter_device` / `iter_ready` defaults to single-device placement via JAX 0.12+-compatible
    `make_single_device_sharding(local_devices[0])` when `effective_data_shards == 1`, a 1D data-axis `NamedSharding`
    over `Mesh(np.array(local_devices[:topology.effective_data_shards]), ("data",))` on single-host multi-device runs
    (raising `ValueError` when fewer local devices exist than `effective_data_shards`), or raises `ValueError` requiring
    an explicit `NamedSharding` when `process_count > 1`; whenever `sharding` is supplied, startup asserts its
    batch-axis shard count equals `topology.effective_data_shards` (and requires `NamedSharding` when
    `process_count > 1`). `DevicePrefetcher` constructs per-leaf shardings that shard rank `>= 1` `[B, ...]` leaves
    (including `sample_rate: int32[B]`, `waveform_length: int32[B]`, `padding_mask: bool[B]`) across the batch axis
    while replicating rank-0 scalars (`epoch`, `view`, `batch_index`); `DevicePrefetcher`, `DeviceBatchIterator`, and
    `ReadyBatchIterator` expose `.sharding` (plus `.is_jitted` on `ReadyBatchIterator`). A background thread
    (`prefetch=2` default, staging at most `prefetch` device batches ahead of the consumer by reserving a slot before
    each H2D transfer; `prefetch=0` runs synchronously on the consumer thread with no background thread) performs async
    per-leaf device placement on single-host runs and process-local global array assembly with explicit global shapes on
    multi-host runs (`process_count > 1`), emitting `"justdata.h2d"`, `"justdata.prefetch_wait"`, and
    `"justdata.device_transform"` `TraceAnnotation` spans. `DevicePrefetcher.__init__` asserts equal cross-host
    `cardinality` once on the caller's thread via `multihost_utils.assert_equal` (`jnp.int32`) whenever `cardinality` is
    known, `process_count > 1`, and `jax.distributed.is_initialized()`. Shutdown sets a stop event, drains the queue of
    prefetched device batches (shared memory was already copied and unlinked by `HostBatchIterator`), joins the producer
    thread with a 5-second timeout (`suppress_clean_callbacks` on error exit), and propagates worker or H2D exceptions
    onto the consumer thread without deadlocking. The producer thread holds only a weak reference to its
    `DevicePrefetcher`, so an abandoned, unclosed iterator is still finalized.
- **Mesh-agnostic `per_device` batch mixing (`[D, B_local, ...]` `vmap`), fixed-step `sample_beta` & coordinate-folded
  PRNG:**
  - Every host batch carries rank-0 `epoch: int32[]`, `view: int32[]`, `batch_index: int64[]` and rank-1
    `global_record_index: int64[B]` (plus `repetition_index: int32[B]` when Repeated Augmentation is active).
  - [`src/justdata/jax/prng.py`](../../src/justdata/jax/prng.py) encodes every integer coordinate into collision-free
    3-word `(is_neg, hi, lo)` `uint32` tuples under disjoint domain tags (`_SAMPLE_KEY_DOMAIN = 0x53414D50`,
    `_BATCH_KEY_DOMAIN = 0x42415443`) so negative sentinel indices (`-1`) never collide and `int32`/`int64`/Python `int`
    fold identically regardless of `jax_enable_x64`.
  - `DeviceStage` ([`src/justdata/jax/stages.py`](../../src/justdata/jax/stages.py), carrying `ops=()`,
    `op_index_offset: int = 0`, standalone missing-coordinate fallbacks `epoch=0`, `view=0`, `batch_index=0`, and
    `global_record_index=jnp.arange(B, int32)`, and slicing helpers `cutpoint_index`, `prefix_through`, `suffix_after`,
    `stochastic_op_names`, `cutpoints`) never calls `shard_map` or `jax.lax.axis_index` and requires no `Mesh` or
    `PartitionSpec` at compile time:
    - `per_sample` ops call `fold_sample_keys(key, epoch, view, global_record_index, repetition_index, op_index)`, which
      folds a sample-domain tag, `epoch`, `view`, and `op_index` into a base key and then folds each element's
      `global_record_index` and `repetition_index` as `(is_neg, hi, lo)` words — bit-identical across any GPU or host
      count and independent across stacked stochastic ops.
    - `mixing_scope="per_device"` (default) reshapes `[B_global, ...] -> [D, B_local, ...]`
      (`D = topology.effective_data_shards`) and `jax.vmap`s the `padding_mask`-aware local mixer over shard indices
      `0..D-1` via `apply_scoped_batch_mix` (using `jax.eval_shape` to infer rank-0 `out_axes=None` leaves and
      `_invoke_local_with_mask_guard` to preserve padded/degenerate rows) before reshaping back to `[B_global, ...]`.
      Because `jax.random.beta` lowers through `jax.random.gamma`'s rejection `while_loop` and inserts cross-device
      `all-reduce` collectives under GSPMD `NamedSharding`,
      [`src/justdata/jax/mixing.py`](../../src/justdata/jax/mixing.py) implements a 16-step `jax.lax.scan` log-space
      Marsaglia-Tsang `_sample_log_gamma_fixed` (with Ahrens-Dieter boost for `alpha < 1`, per-element rejection
      `< 2e-21`) and `sample_beta` (`b=None` defaulting to symmetric `a`) used by every vision and acoustic mixer—plus
      `smooth_labels` (passing sparse integer indices through unchanged when `label_smoothing == 0.0`, `one_hot=False`,
      and `bce_target=False`)—so XLA compiles `per_device` mixing to shard-local SPMD code with **zero collectives**
      (enforced by compiled HLO tests) across 1 CPU, 1D DDP, and 2D FSDP/TP meshes.
    - For standalone safety, `DeviceStage` first isolates each `per_batch` op via
      `fold_batch_key(base_key, epoch, view, batch_index, shard_id=0, op_index=op_index)`, and `apply_scoped_batch_mix`
      then folds `(epoch, view, batch_index, shard_id, op_index=0)` per shard (or `shard_id=0` under
      `mixing_scope="global"`) so mixers remain coordinate-deterministic both inside `DeviceStage` and when invoked
      directly outside `DeviceStage`. The one mixer path outside `apply_scoped_batch_mix` is `ASTMixWaveformsOp` with an
      explicit partner (`AST_MIX_WAVEFORM` in the batch and no `AST_MIX_LAMBDA`), which draws its `[B]` lambdas with
      `sample_beta` directly from the op key and pairs each row with its precomputed partner instead of sampling
      shard-local partners.
    - Every mixer (`MixupCutMixOp`, `WavMix`, `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`, `BatchMixStyle`) honors
      `padding_mask`. `sample_valid_partner_indices` draws partners strictly from `padding_mask == True` rows as a
      uniform random permutation of the packed valid indices (an `argsort` over uniform noise with padded rows keyed
      past every valid row), applying a cyclic shift only when the draw is the full identity, so individual rows may
      still pair with themselves. Padded rows stay zeroed/unchanged, with exact identity fallback and empty-shard guards
      when `<= 1` valid row exists.
  - Callers pass constant `bundle.run_key` (derived from `run_seed` and `loader_options.view`); `DeviceStage` folds
    batch, sample, shard, and op coordinates into `bundle.run_key`, keeping `ReplayState` v2 self-contained without
    checkpointing running JAX keys.
- **Committed-batch `ReplayState` v2 (`REPLAY_SCHEMA_V2 = "justdata.replay.v2"`):**
  - Returned and resumed via
    `justdata.load_replay_epoch(..., epoch=epoch_idx, state=saved_state) -> ReplayEpoch(bundle, state, remaining_batches, remaining_examples)`.
    The returned `bundle` is bound to `(state.epoch, start_batch=state.next_batch)`: `bundle.cardinality` stays
    `total_batches`, resumed `batch["batch_index"]` starts at `state.next_batch`, and `iter_*(epoch=None)` defaults to
    `state.epoch` (raising `ReplayError(status="invalid_replay_cursor", reason="epoch_mismatch")` from
    `PipelineBundle._resolve_epoch` in [`src/justdata/jax/loader.py`](../../src/justdata/jax/loader.py) if a mismatched
    `epoch != state.epoch` is passed). Callers commit completed steps explicitly via
    `state = state.with_next_batch(state.next_batch + 1)` and persist `state.to_json()`. Passing a `CachePolicy` with
    `allow_stochastic_freeze=True` to `load_replay_epoch` is rejected unconditionally with
    `ReplayError(status="unsupported_replay", reason="stochastic_cache_freeze")`.
  - Records `source_digest` (canonicalized via `canonical_source_digest`; `AdmittedInventory.source_digest()` provides
    cryptographic content verification while unadmitted `hf:`/file `source_digest()` verifies metadata/cache
    fingerprints only), `config_digest`, `run_seed`, `epoch`, `view`, `global_batch_size`, `drop_remainder`,
    `total_batches`, `next_batch`, `mixing_scope`, `data_shards`, and generic `backend_versions: Mapping[str, str]`
    collected without importing JAX/Grain by [`collect_backend_versions`](../../src/justdata/core/replay.py) (core
    versions `python`/`grain`/`numpy`/`jax`/`pyarrow`/`justdata` plus installed library versions declared by the active
    modality spec—keeping [`justdata.core.replay`](../../src/justdata/core/replay.py) modality-neutral).
    `ReplayState.validate_compatible()` checks exact equality on all fields except `next_batch`, raising
    `ReplayError(status="incompatible_replay", reason="state_mismatch")` on mismatch (alongside `"schema"`,
    `"state_format"`, `"batch_position"`, and `"unsupported_v1_format"` error reasons).

### 6. Modality Architectures

#### 6.1 Vision (`justdata.vision.host` & `justdata.vision.device`)

- **Host decode, resize, `EvalViewConfig`, pure-Pillow RA/TA, recorded geometry, compact targets, corruptions &
  restoration:**
  - Functional specialization by primitive (no swappable `ImageBackend` registry): **Pillow** for `uint8` image
    decoding, antialiased `timm`-parity bicubic/bilinear `box` crops/resizing, and permanent host CPU `RandAugment` /
    `TrivialAugment` / `TrivialAugmentWide`
    ([`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py), zero OpenCV);
    **OpenCV (`cv2`)** for multi-channel `float32 [H, W, C]` `restore_dense_scores` / `restore_dense_predictions`
    (`cv2.INTER_LINEAR`, matching TensorFlow's non-antialiased `half_pixel_centers=True` bilinear grid, chunking
    channels above `_CV2_MAX_CHANNELS = 512`), full-window non-antialiased dense image resizing in
    [`geometry.py`](../../src/justdata/vision/host/geometry.py) (`image_antialias=False` records resize the `uint8`
    image as `float32` with `cv2.INTER_LINEAR` and round back to `uint8` in `_bilinear_window_no_antialias`; partial
    windows use the same half-pixel grid in NumPy), spatial filters, morphological erosion, and float warps in
    `corruptions`; **pure NumPy (`np.float64`, `np.fft`)** for
    [`src/justdata/vision/host/poisson.py`](../../src/justdata/vision/host/poisson.py) (Poisson seamless region cloning
    via FFT DST-I).
  - Shared [`src/justdata/vision/host/decode.py`](../../src/justdata/vision/host/decode.py) enforces the 256 MiB
    raw-byte, 32,768 px dimension, and 64M-pixel Pillow header guards across *all* vision sources (`zenodo:`, `hf:`,
    [`files.py`](../../src/justdata/vision/host/sources/files.py), `wilds:`, `tfds:`), and `decode_mask_png` (accepting
    `bytes | bytearray | memoryview`, `dtype` `uint8` or `uint16`, and optional `max_bytes`, `max_dim`, `max_pixels`
    overrides) retains raw PNG IHDR header validation ahead of Pillow to reject paletted/RGB masks before decoding.
    [`src/justdata/vision/host/sources/hf.py`](../../src/justdata/vision/host/sources/hf.py) casts image and mask
    columns (auto-detecting `"mask"` and `"panoptic_mask"` when `mask_column=None`) with `Image(decode=False)` so raw
    `{bytes, path}` payloads always pass through
    [`justdata.vision.host.decode`](../../src/justdata/vision/host/decode.py) and `decode_mask_png` before Pillow
    decoding.
  - **Classification `EvalViewConfig` & `wilds:rxrx1` parity:** `VisionClassificationSpec` supports `EvalViewConfig`
    (`center_crop`, `resize_crop`, and `multi_crop`—keying 5D `[B, V, H, W, 3]` output on `num_views > 1` so any `V=1`
    configuration, including `mode="multi_crop"` with `num_crops=1, include_flip=False`, emits 4D `[B, H, W, 3]`, while
    any mode with `V > 1` emits 5D `[B, V, H, W, 3]` with `DeviceStage` `vmap`-ing over `V`, using 4 corners + center at
    `num_crops=5` and evenly spaced 2D grid crops otherwise; emitting `view_metadata` (`crop_box`, `scale`, `flip`,
    `view_index`) across *all* `EvalViewConfig` modes; and resolving the eval short-side resize across both runtime
    resizing and `view_descriptors` as `EvalViewConfig.resize_size` when set, else `int(image_size / 0.875)` under the
    default `VisionClassificationSpec.val_resize_size="auto"` for every mode including `center_crop`; with an explicit
    `val_resize_size=None`, only `mode="resize_crop"` still resolves to `int(image_size / 0.875)` while
    `mode="center_crop"` keeps `resize_size=None` (with `scale=1.0` unless the short side is below `image_size`, which
    is upsampled to `image_size` and recorded in `scale`)), `random_rot90_hflip`, and
    `normalization_mode: Literal["mean_std", "per_image"]` (for `wilds:rxrx1` per-image per-channel standardization,
    where `normalize_per_image` applies a `1 / sqrt(H * W)` std floor and maps constant images to `0.0`).
  - **Permanent pure-Pillow host CPU RA/TA:** `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` run permanently
    in Grain workers via [`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)
    (compiled into `HostStage.augment` by [`src/justdata/vision/specs.py`](../../src/justdata/vision/specs.py); zero
    OpenCV imports; no `vision/device/auto_augment.py`). It preserves v1's canonical 14-op `RAND_AUGMENT_OPS` pool and
    **31-bin magnitude scale** (discrete magnitude indices `0..30`, matching `torchvision` parameterization) in
    `[0, 255]` `uint8` image space between sequential layers so `Equalize`, `Posterize`, and `Solarize` preserve exact
    integer semantics regardless of layer order. RA/TA is forbidden entirely (any `augment_type != "none"`, `ra_config`,
    or `ta_config`, photometric ops included) on recorded-geometry (`VisionSegmentationSpec(recorded_geometry=True)`)
    and panoptic (`VisionPanopticSpec`) pipelines so `target_index_map` never desynchronizes from host-built 1D target
    tables; nearest-neighbor mask-synced affine RA/TA applies only to `VisionSegmentationSpec(recorded_geometry=False)`
    raw `mask` tensors (filling vacated pixels with `mask_fill_value`).
  - **Recorded geometry ("replayable dense segmentation") & valid masks:** `DenseGeometryConfig` (13 fields:
    `class_values=()` so presets stay dataset-agnostic until specialized, `ignore_value=255`, `train_crop_size=512`,
    `train_resize_range=(512, 1024)`, `train_scale_range=None`, `horizontal_flip_probability=0.5`,
    `eval_long_side=1024`, `eval_upscale=False`, `eval_canvas=None`, `patch_size=16`, `image_pad_mode="CONSTANT"`,
    `image_pad_value=(0.0, 0.0, 0.0)`, `image_antialias=True`) and `PanopticGeometryConfig` (the same 11 spatial fields,
    omitting `class_values` and `ignore_value`) execute coordinate sampling math in host `np.float64` while emitting the
    19-field v2 `sample["geometry"]` record (`version`, `original_size`, `resized_size`, `model_input_size`,
    `grid_size`, `crop_box`, `pre_padding`, `post_padding`, `horizontal_flip`, `is_training`, `image_antialias`,
    `image_interpolation`, `mask_interpolation`, `alignment`, `image_pad_mode`, `image_pad_value`, `mask_fill_value`,
    `class_values`, `patch_size`; `replay_dense_geometry` and `replay_panoptic_geometry` support both `version=1` and
    `version=2` geometry records) so identical warps replay across paired masks/modalities and `restore_dense_scores`
    (with keyword-only `from_model_input: bool = False` on both `restore_dense_scores` and `restore_dense_predictions`)
    first bilinearly resizes `scores` up to `model_input_size` when `from_model_input=False` (skipping that initial
    resize when `from_model_input=True`), slices off `post_padding` to `resized_size`, and bilinearly upsamples logits
    back to `original_size` (spatial coordinate replay is distinct from `ReplayState` v2 mid-epoch cursor replay).
    Geometry emits two distinct masks:
    - `source_valid_mask: bool[H, W]`: `True` on pixels coming from the resized source image (excluding synthetic border
      padding, *including* annotation-ignore pixels—used for masked contrast statistics and `CONSTANT` border
      restoration).
    - `pixel_valid_mask: bool[H, W]`: stricter supervision mask (`source_valid_mask == True`, non-ignore label, and
      annotation available, also excluding void/crowd/overflow pixels in panoptic—used for loss computation and mask
      matching).
  - **Dense evaluation canvas, `original_mask` lookup & opt-in bucketed helper:** `VisionSegmentationSpec` and
    `VisionPanopticSpec` expose `eval_canvas: tuple[int, int] | None = None`: on recorded-geometry
    `VisionSegmentationSpec` and `VisionPanopticSpec`, `spec.eval_canvas=None` falls back to `spec.geometry.eval_canvas`
    first before defaulting to the patch-aligned square derived from `eval_long_side` (callers may pass an explicit
    `(H, W)` rectangle such as `(576, 1024)` for 16:9 LaRS), while on `VisionSegmentationSpec(recorded_geometry=False)`
    (which forbids `geometry`), `eval_canvas=None` resolves to `(None, None)` when `patch_align=True` and
    `(image_size, image_size)` when `patch_align=False`. Every fixed canvas gives 1 static `host_schema` and 1 XLA
    compilation per `PipelineBundle`; the `(None, None)` case declares dynamic eval `H`/`W`, so it compiles once per
    distinct eval shape. Every `PipelineBundle` keeps a single-cursor $O(1)$ `ReplayState`. Batched dense evaluation
    omits variable-shape `original_mask` from static device batches; callers retrieve original-resolution ground-truth
    masks on host via the modality-scoped helper
    `justdata.vision.host.geometry.read_original_mask(source: RecordSource, index: int, *, key: str = "mask") -> np.ndarray`
    (returning materialized 2D integer ndarrays directly and, when unmaterialized PNG bytes/paths are stored, decoding
    `"mask"` via single-channel `decode_mask_png` and `"panoptic_mask"` via RGB or grayscale panoptic PNG decoding,
    working uniformly across `AdmittedInventory`, `FilePairRecordSource`, `ConcatRecordSource`, `hf:`, and custom
    `RecordSource`s; or `iter_host` at `global_batch_size=1` when `keep_original_mask=True`). Opt-in multi-aspect
    bucketing is implemented outside `host/` in
    [`src/justdata/vision/eval_buckets.py`](../../src/justdata/vision/eval_buckets.py) (exporting `MAX_EVAL_BUCKETS = 6`
    and `load_bucketed_eval`, lazily re-exported at `justdata.vision.load_bucketed_eval`) with signature
    `load_bucketed_eval(source, split, spec, *, loader_options, buckets, data_dir=None, topology=None) -> list[tuple[tuple[int, int], PipelineBundle]]`
    (a subset of `justdata.load`'s keywords: no `cache`, `sidecar`, or `pre_filter`; it raises `ValueError` unless the
    spec is a dense recorded-geometry spec and `loader_options.mode == "eval"`), partitioning records using manifest
    `(H, W)` dimensions from `get_record_metadata` (accepting `height`/`width`, `image_height`/`image_width`, or
    2+-element `original_size`/`image_shape`/`image_size`/`shape`, assigning each record to the fitting bucket with
    minimum pixel padding waste and aspect-ratio log-distance tie-break, or closest aspect-ratio / largest fit-scale
    fallback, and omitting empty buckets consistently across hosts) into $K \le 6$ fixed-canvas bundles iterated in
    lockstep.
  - **Compact panoptic & semantic targets:**
    [`src/justdata/vision/host/panoptic_targets.py`](../../src/justdata/vision/host/panoptic_targets.py) and
    [`src/justdata/vision/host/semantic_targets.py`](../../src/justdata/vision/host/semantic_targets.py) (bounding
    classes to `_MAX_INT16_TARGETS = 32767`) run all dynamic segment validation, sorting, overflow ranking, and merging
    on host NumPy, emitting a single 2D `target_index_map: int16[H, W]` (`-1` for void/unassigned) plus 1D target
    tables—cutting mask IPC and PCIe volume by `(T / 2)×` (`32×–64×` for panoptic `max_targets=64–128`; `1.5×` for
    3-class LaRS semantic masks):
    - [`panoptic_targets.py`](../../src/justdata/vision/host/panoptic_targets.py) packs active targets contiguously into
      `0..count-1` and emits **10 keys** (`class_ids`, `class_indices`, `segment_ids`, `is_thing`, `target_index_map`,
      `target_valid_mask`, `pixel_valid_mask`, `num_targets`, `num_overflow_things`, `supervision_valid`).
    - [`semantic_targets.py`](../../src/justdata/vision/host/semantic_targets.py) stores sparse `class_values` slot
      indices `0..len(class_values)-1` and emits **7 keys** (`class_ids`, `class_indices`, `target_index_map`,
      `target_valid_mask`, `pixel_valid_mask`, `num_targets`, `supervision_valid`, omitting `segment_ids`, `is_thing`,
      and `num_overflow_things`). `VisionSegmentationSpec._build_schemas` intentionally omits `"mask"` from static
      `host_schema`/`device_schema` so mask-free inference
      (`load_dense_from_files(..., mask_paths=None, emit_semantic_targets=False)`) and varying integer mask dtypes
      (`uint8`/`uint16`/`int32`) work cleanly (`targets` defines the canonical supervision schema when
      `emit_semantic_targets=True`). Aligned
      `expand_target_index_map(target_index_map, max_targets: int, *, target_valid_mask=None)` helpers live in both
      [`vision/host/semantic_targets.py`](../../src/justdata/vision/host/semantic_targets.py) (JAX-free NumPy helper for
      host utilities/tests) and [`vision/device/targets.py`](../../src/justdata/vision/device/targets.py) (pure-JAX
      kernel backing `ExpandTargetIndexMapOp`).
  - **Host-side original-coordinate restoration:** `restore_dense_scores` and `restore_dense_predictions` live in
    [`src/justdata/vision/host/geometry.py`](../../src/justdata/vision/host/geometry.py) using OpenCV `cv2.INTER_LINEAR`
    (chunked at `_CV2_MAX_CHANNELS = 512`), transferring compact logits D2H (up to `256×` smaller from a `patch_size=16`
    grid than canvas-resolution logits) with zero XLA recompilations; `vision.device` exposes only an optional
    static-shape
    `upsample_logits_to_canvas(logits, canvas_size, *, channels_first=False, method="bilinear", antialias=False)` helper
    in [`src/justdata/vision/device/geometry.py`](../../src/justdata/vision/device/geometry.py).
  - **Host corruptions, compositing, auxiliary vision modules & bundle builders:** Per-sample vision corruptions live in
    [`justdata.vision.host.corruptions`](../../src/justdata/vision/host/corruptions/__init__.py)—comprising all **19**
    built-in `2.0.0`-versioned operators (`blur`, `digital`, `noise`, `weather`, `gaussian_blur`, `gaussian_noise`,
    `jpeg_compression`, `contrast_reduction`, `brightness_reduction`, `haze`, `low_light`, `overexposure`,
    `white_balance_warm`, `white_balance_cool`, `shot_noise`, `lens_droplets`, `motion_blur`, `rain`, `sun_glitter`)
    across legacy Mini-C, standard severity, and continuous-strength condition families plus the continuous-strength /
    stack / registry API (`apply_corruption_at`, `apply_corruption_stack`, `VisionCorruptionTransform`,
    `VisionCorruptionStackTransform`, `CorruptionDescriptor`, `CorruptionRecord`, `CorruptionResult`, `StackStep`, plus
    the registry-module constants `AUXILIARY_INPUTS = ("depth_m", "horizon", "region")`,
    `INTERPOLATION_RULES = ("linear", "log", "nearest")`,
    `SPATIAL_SCALE_POLICIES = ("absolute_pixels", "relative_to_width")`, and `EPISODE_SEED_SALT = 0x45504953`,
    importable from `justdata.vision.host.corruptions.registry` but not re-exported by the package)—alongside
    [`src/justdata/vision/host/colorspace.py`](../../src/justdata/vision/host/colorspace.py),
    [`src/justdata/vision/host/compositing.py`](../../src/justdata/vision/host/compositing.py)
    (`COMPOSITE_VERSION = "2.1.0"`, using Pillow `'F'` float resizing),
    [`src/justdata/vision/host/horizon.py`](../../src/justdata/vision/host/horizon.py), and
    [`src/justdata/vision/host/heatmaps.py`](../../src/justdata/vision/host/heatmaps.py). All three vision corruption
    families bump their descriptor version hashed into `ExecutedConfig` to `2.0.0` because their underlying kernels
    change from TensorFlow to NumPy/OpenCV. JAX-bound `PipelineBundle` builders live outside `host/` at
    [`src/justdata/vision/minic.py`](../../src/justdata/vision/minic.py) (frozen
    `CorruptedVisionSpec(base_spec, corruption_name, corruption_version, corruption_identity, severity, corruption_domain="image")`
    with `to_dict`/`from_dict` serialization and `create_minic_datasets`) and
    [`src/justdata/corruptions.py`](../../src/justdata/corruptions.py) (`create_corruption_datasets`, defaulting
    `severity: int = 3`). Local vision datasets enter through `admit_inventory`,
    [`src/justdata/vision/host/sources/files.py`](../../src/justdata/vision/host/sources/files.py)
    (`FilePairRecordSource`; [`geometry.py`](../../src/justdata/vision/host/geometry.py) provides
    `dense_views_from_files(..., eval_canvas=None, fixed_eval_canvas=False)` returning JAX-free source + `HostTransform`
    components and the fully typed **17-parameter** `load_dense_from_files(...) -> PipelineBundle` in
    [`src/justdata/vision/pipelines.py`](../../src/justdata/vision/pipelines.py), accepting either `DenseGeometryConfig`
    or `VisionSegmentationSpec` (a spec is used as-is apart from `eval_canvas`, so the `photometric`, `color_jitter`,
    `emit_semantic_targets`, `keep_original_mask`, `normalize_image`, `normalization_params`, and `permute_image`
    keywords apply only to `DenseGeometryConfig` inputs), defaulting `emit_semantic_targets=False`, and exposing a
    `seeds`-bound direct-bundle path recording `record_seeds_sha256` that rejects `cache`), or any custom
    `RecordSource`. Remote/catalog sources decompose into
    [`sources/hf.py`](../../src/justdata/vision/host/sources/hf.py) (with forced `Image(decode=False)` and automatic
    `"mask"` / `"panoptic_mask"` detection), [`sources/zenodo.py`](../../src/justdata/vision/host/sources/zenodo.py)
    (preserving all v1.7.0 untrusted-archive thresholds—20 GiB archive cap, 100 GiB extracted cap, 100,000 member cap,
    60s metadata / 3600s download timeouts, `?file=` selector—validation rules, and error types unchanged),
    [`sources/tfds.py`](../../src/justdata/vision/host/sources/tfds.py) (`[tfds]` `tfds.data_source()` wrapper, with
    `"tfds:"` URI registration in [`src/justdata/vision/datasets.py`](../../src/justdata/vision/datasets.py)), and
    [`sources/wilds.py`](../../src/justdata/vision/host/sources/wilds.py) (supporting URI query params `download`,
    `source_metadata`, `split_scheme`, `unlabeled`, `version`, an FMoW `pd.to_datetime` pandas compatibility shim, and
    building path/metadata tables in the main process so `torch` is never imported in workers).
- **Device pure-JAX scaling, photometrics, DINOv2, mixing & late mask expansion:**
  - `DeviceStage` ([`src/justdata/vision/device/pipelines.py`](../../src/justdata/vision/device/pipelines.py), exporting
    `build_classification_device_stage`, `build_dinov2_device_stage`, `build_segmentation_device_stage`, and
    `build_panoptic_device_stage`; vision specs report `"pillow"` and `"opencv"` via `backend_versions()`) always begins
    with `ScaleUint8ToFloat32` (`uint8 -> float32 / 255.0`), followed by device photometrics (`PhotometricDistortionOp`,
    `ColorJitterOp`), DINOv2 asymmetric multi-crop PyTree transforms (consuming stacked `uint8` `global_crops` and
    `local_crops` in `"train"`, or a single `"image"` in `"eval"`, with `build_dinov2_device_stage` compiling a single
    fused `DINOv2PhotometricOp`—with configurable `solarize_threshold: float = 0.5`—alongside standalone exported
    `ColorJitterOp`, `RandomGrayscaleOp`, `GaussianBlur9x9Op`, and `SolarizeOp`), `NormalizeImage` (`mean_std` or
    `per_image`), optional `PermuteNHWCToNCHW`, `RandomErasingOp` (backed by `random_erasing_batch`), zero-collective
    `[D, B_local]` `MixupCutMixOp` (or `PrepareLabelsOp` in
    [`src/justdata/vision/device/mixing.py`](../../src/justdata/vision/device/mixing.py) when mixing is inactive, which
    also records `metadata["hard_label"]`; `smooth_labels` lives in
    [`src/justdata/jax/mixing.py`](../../src/justdata/jax/mixing.py)), and late `ExpandTargetIndexMapOp`.
  - Dense recorded-geometry pipelines treat `photometric` (`PhotometricDistortionConfig`) and `color_jitter`
    (`ColorJitterConfig`) as mutually exclusive `DeviceStage` options (setting both raises `ValueError`, and
    `recorded_geometry=False` forbids both): in `PhotometricDistortionOp`, `adjust_contrast` computes its grayscale
    luminance mean strictly over `source_valid_mask` pixels with an empty-mask guard across *all* `image_pad_mode`
    settings—making contrast a pixelwise affine map conditioned solely on valid-region luminance that commutes with
    `"REFLECT"` and `"SYMMETRIC"` borders—and restores `spec.geometry.image_pad_value / 255.0` on `~source_valid_mask`
    when `spec.geometry.image_pad_mode == "CONSTANT"`. `ColorJitterOp` remains unmasked post-geometry (matching v1). In
    addition, dense `ScaleUint8ToFloat32` restores exact `float32` `spec.geometry.image_pad_value / 255.0` on
    `~source_valid_mask` whenever `spec.geometry.image_pad_mode == "CONSTANT"` even when `photometric` is off,
    preventing `0.5/255` `uint8` quantization drift on fractional pad values.
  - `ExpandTargetIndexMapOp` ([`src/justdata/vision/device/targets.py`](../../src/justdata/vision/device/targets.py))
    executes at the **end** of `DeviceStage` (after all `per_sample` ops so 4D boolean masks never inflate intermediate
    HBM), masking sentinel `padding_mask == False` rows to `-1` (void) before expanding
    `target_index_map: int16[B, H, W]` into `targets["masks"]` while keeping `target_index_map` available for
    index-aware losses.

#### 6.2 Acoustic (`justdata.acoustic.host` & `justdata.acoustic.device`)

- **Host decoding, resampling, segmentation, `eval_views` & pure-NumPy corruptions:**
  - `hf_audio:` loads plain `datasets` with forced `Audio(decode=False)` (zero `torch`/`torchcodec`).
  - `AudioDecoder` (scoped to [`src/justdata/acoustic/host/decoding.py`](../../src/justdata/acoustic/host/decoding.py))
    sniffs container magic bytes (`RIFF`/`RF64` WAVE, `fLaC`, `OggS`, `ftyp` MP4, EBML WebM, ADTS AAC), routes
    WAV/FLAC/OGG through GIL-releasing `soundfile` (`libsndfile`) with `LibsndfileError` fallback to optional `av`
    (`[acoustic-ffmpeg]`) for MP4/M4A/AAC/WebM when `allow_ffmpeg=True`, and enforces a 256 MiB / 67,108,864-sample
    decoded audio budget via header inspection and bounded chunk reads before truncation.
    `AudioPreset.backend_versions()` reports installed `"soundfile"`, `"soxr"`, and `"av"` (whenever `"av"` is
    installed, via import-free `importlib.metadata`).
  - `PreprocessWaveformTransform` (in `HostStage.preprocess`) performs channel selection (supporting all 7 strategies in
    [`src/justdata/acoustic/host/channel.py`](../../src/justdata/acoustic/host/channel.py): `mono_mean`, `mono_mix`,
    `mono_left`, `mono_right`, `first`, `index`, `keep`; `AudioPreset` exposes only `mono_mean`, `mono_left`,
    `mono_right`, and `keep` through `AudioPreprocessConfig.channel_strategy`, so `mono_mix`, `first`, and `index` with
    `channel_index` are reachable only from a hand-built `PreprocessWaveformTransform` or `ChannelSelectTransform`),
    `soxr` resampling (`quality="HQ"`, GIL-releasing; TF resampler removed), and waveform conditioning
    (`remove_dc_offset`, `normalize_waveform`, `clip_value`). `HostStage.augment` runs variable-length waveform
    augmentations **before** `SegmentWaveformTransform` (`augment=(*wf_aug_ops, segment_op)`), targeting
    `segment.clip_duration * target_sample_rate` on non-AST presets (zero-padding short clips below the minimum
    center-reflect STFT length so center-reflect framing never fails; `AudioPreset.input_duration` is consulted only for
    AST buffer sizing and `expected_audio_static_shape`) and emitting static-shaped `float32` waveforms `[B, T, C]` plus
    `waveform_length: int32[B]`. For AST presets, host framing sizes the static waveform buffer to cover the full sample
    span of `target_length` Kaldi frames (clamping `waveform_length` to the buffer length), ensuring all `target_length`
    fbank frames survive H2D intact without truncating AudioSet, ESC-50, or SpeechCommands spectrograms.
  - **`eval_views` parity:** `multi_crop` runs per-sample inside `host_augment` emitting rank-4 `[B, V, T, C]` (plus
    runtime `"view_metadata"`; preserving v1.7's `[B, V, ...]` per-clip grouping with `DeviceStage` `vmap`-ing over `V`,
    zero startup scan). Matching v1.7's contract, `sliding` is rejected unconditionally in static batched
    `PipelineBundle`s (deferring manifest-indexed pre-shard window expansion to `Future Improvements`), while exposed at
    host level via `generate_eval_views`, `segment_waveform`, `make_eval_views(..., allow_sliding=True)`, and
    `SegmentWaveformTransform(..., allow_sliding=True)`. `AudioPreset` also exposes `augment_eval: bool = False`.
  - **Pure-NumPy audio corruptions (`waveform` vs. `spectrogram`):** All **18** built-in per-sample audio corruption
    operators (`identity`, `codec_compression`, `resampling_degradation`, `device_ir`, `clipping`,
    `dynamic_range_compression`, `low_pass`, `high_pass`, `band_pass`, `equalization_tilt`, `additive_white_noise`,
    `additive_pink_noise`, `additive_brown_noise`, `background_noise`, `reverb_rir`, `time_stretch`, `pitch_shift`,
    `packet_dropout_gaps` with 5-level severity tables defined as module constants in each operator module
    (`CODEC_BITRATE_KBPS`, `CODEC_MULAW_LEVELS`, and `RESAMPLING_INTERMEDIATE_HZ_32K` in `codec.py`; `DEVICE_IR_SET` in
    `device.py`; `CLIPPING_THRESHOLD`, `DRC_THRESHOLD_DB`, and `DRC_RATIO` in `dynamics.py`; `LOWPASS_HZ_32K`,
    `HIGHPASS_HZ_32K`, `BANDPASS_HZ_32K`, and `EQUALIZATION_TILT_DB_PER_OCTAVE` in `filters.py`; `WHITE_NOISE_SNR_DB`,
    `PINK_NOISE_SNR_DB`, `BROWN_NOISE_SNR_DB`, and `BACKGROUND_NOISE_SNR_DB` in `noise.py`; `REVERB_RT60_SECONDS` in
    `reverb.py`; `TIME_STRETCH_FACTOR`, `PITCH_SHIFT_SEMITONES`, `PACKET_DROPOUT_PROBABILITY`, and
    `PACKET_DROPOUT_GAP_MS` in `timefreq.py`), which are the source of truth for version `2.0.0` outputs) live once in
    pure NumPy inside [`justdata.acoustic.host.corruptions`](../../src/justdata/acoustic/host/corruptions/__init__.py)
    (zero `scipy`, zero JAX duplication; exporting `DEFAULT_AUDIO_CORRUPTION_VERSION = "2.0.0"`,
    `resolve_audio_corruption_version`, and `corruption_uses_randomness`; registered via
    `register_audio_corruption(..., version="2.0.0")` under `f"{name}@{version}"` in `ACOUSTIC_CORRUPTION_REGISTRY` with
    unversioned alias `name`, `list_audio_corruption_versions`, and `"version"` recorded in
    `AudioCorruptionTransform.view_descriptor()`). The evaluation/benchmark builder `create_audio_corruption_datasets`
    (validating optional `corruption_versions`, defaulting to `"2.0.0"`) lives outside `host/` at
    [`src/justdata/acoustic/corruptions.py`](../../src/justdata/acoustic/corruptions.py) alongside `CorruptedAudioSpec`
    (whose `corruption_domain: AudioDomain = "waveform"` (`"waveform"` or `"spectrogram"`) raises `ValueError` for
    `"spectrogram"`, pointing callers at the builder) and `CorruptedSpectrogramSpec` (both carrying
    `corruption_version`; `CorruptedSpectrogramSpec.compile` accepts only `mode="eval"` and `start_cutpoint` `None` or
    `"host_ready"`, raising `ValueError` for any other cutpoint). `create_audio_corruption_datasets` wraps the spec in
    `CorruptedAudioSpec` for `corruption_domain="waveform"`, which prepends the corruption before `host.augment` (and
    the builder rejects `cache_dir`). With `corruption_domain="spectrogram"`, the builder enforces the `raw_waveform`
    rejection and `spec.output_key or default_output_key(spec.frontend)` lookup when `isinstance(spec, AudioPreset)`
    (falling back unconditionally to `output_key = "features"` for non-`AudioPreset` `PipelineSpec` subclasses),
    materializes the full deterministic eval `DeviceStage` once via
    [`src/justdata/jax/etl.py`](../../src/justdata/jax/etl.py) into a caller-supplied `cache: CachePolicy` (or a
    quota-bounded `CachePolicy` at `<cache_dir>/spectrogram_base` with a 32 GiB / 1,000,000-example default quota for
    `cache_dir: str | os.PathLike[str] | None`, never unmanaged temporary files, matching v1 post-postprocess
    semantics), applies host NumPy `apply_audio_corruption` via `CorruptedSpectrogramSpec` to that resolved `output_key`
    (e.g., `"inputs"` for `dcase2025_task1_native_44k_1s` or `"features"` otherwise), and attaches an empty
    `DeviceStage(())` to each returned `PipelineBundle`—zero `jax.pure_callback`.
  - [`src/justdata/acoustic/host/sources/dcase2025.py`](../../src/justdata/acoustic/host/sources/dcase2025.py) keeps
    DCASE 2025 record sources, manifest parsers, `SplitLeakageError`, and `assert_stats_allowed` strictly JAX-free,
    while [`src/justdata/acoustic/dcase2025.py`](../../src/justdata/acoustic/dcase2025.py) outside `host/` re-exports
    those symbols (alongside `DCASE2025Task1Adapter`, `dcase2025_task1_adapter`, and `load_dcase2025_task1_splits`) and
    exposes `make_source_dataset` and `make_target_dataset` via
    [`justdata.jax.loader.load`](../../src/justdata/jax/loader.py) (preserving all v1.7.0 source/target split-safety
    rules and error types unchanged). In [`src/justdata/acoustic/configs.py`](../../src/justdata/acoustic/configs.py),
    `AudioPreprocessConfig.normalize_waveform` retains `"lufs"` in config validation and rejects it at runtime in
    `PreprocessWaveformTransform` / `normalize_waveform`, while
    `AudioPreprocessConfig.cache_after_resample: bool = True` and `STFTConfig.periodic: bool | None = None` (normalized
    into `window_periodic`) are retained so the hashes of all 27 built-in acoustic presets do not change (their `hash()`
    and `preset_hash()` values are pinned in
    [`tests/acoustic/test_model_presets.py`](../../tests/acoustic/test_model_presets.py)).
- **Device ordered `DeviceOp` acoustic pipelines & golden-certified frontends:**
  - Static STFT windows (all 4 windows: `hann`, `hamming`, `povey`, `rectangular`, constructed in `np.float64` on host
    before casting to `float32`) and all 5 mel filterbanks (`kaldi_compatible`, `slaney`, `htk`, `torchaudio`,
    `efficientat_kaldi`) are precomputed once at compile time as frozen constants (`DEVICE_FRONTENDS` and
    `AcousticFrontendOp` in
    [`src/justdata/acoustic/device/frontends/__init__.py`](../../src/justdata/acoustic/device/frontends/__init__.py),
    plus `EfficientATLogMelOp` in
    [`src/justdata/acoustic/device/compat/efficientat.py`](../../src/justdata/acoustic/device/compat/efficientat.py)
    applying `preemphasis=0.97` and `frame_length=n_fft`; the `efficientat_kaldi` filterbank's Nyquist bin zero-padding
    lives in `mel_weight_matrix` in
    [`src/justdata/acoustic/device/frontends/mel.py`](../../src/justdata/acoustic/device/frontends/mel.py), and the
    matching `eff_samples = max(host_time_samples - 1, 0)` frame-count schema accounting in `AudioPreset._build_schemas`
    in [`src/justdata/acoustic/configs.py`](../../src/justdata/acoustic/configs.py)).
  - Because `DeviceStage` is an ordered tuple of typed `DeviceOp`s, pre-STFT `WavMix` (updating `waveform_length` to the
    maximum of the two mixed clip lengths) and AST `ASTMixWaveformsOp` / `ast_mix_waveforms` (subtracting each clip's
    *own* valid-span mean via `_masked_zero_mean(wf, len_a)` and `_masked_zero_mean(pt, len_b)` before aligning/masking
    the centered partner to primary `len_a`, mixing, and finally zero-meaning over `len_a`) execute *before* nonlinear
    STFT/fbank and automatically reject `device_frontend` caching via `is_stochastic` prefix checks.
  - Non-AST pipelines compiled by [`build_acoustic_device_stage`](../../src/justdata/acoustic/device/pipelines.py)
    execute in order: optional pre-STFT `WavMix` -> frontend emitting canonical rank-4 `[B, T_frames, F, C]` (`"btfc"`)
    or rank-3 `[B, T, C]` (`"btc"` for `raw_waveform`) at `cutpoint="device_frontend"` -> `FeatureNormalizationOp` ->
    per-sample spectrogram augmentations (`SpecAugment`, plus `FrequencyMaskOp`, `TimeMaskOp`, `SpectrogramTimeRollOp`,
    `MelBinShiftOp`, `TimeFrequencyErasingOp`, `RandomEQOp` in
    [`src/justdata/acoustic/device/augment/spectrogram.py`](../../src/justdata/acoustic/device/augment/spectrogram.py))
    -> `ConvertAudioLayoutOp` (layout permutation + `output_key` remapping;
    [`layouts.py`](../../src/justdata/acoustic/device/layouts.py) also provides `PadOrCropTimeOp`) -> `Patchout` ->
    post-frontend batch mixers (`AudioMixup`, `AudioCutMix`, `BatchMixStyle`, promoting
    `"mixstyle"`/`"frequency_mixstyle"` and defaulting `keep_max_lambda=True` on `WavMix`/`AudioMixup`/`AudioCutMix`) ->
    optional `CastAudioDtypeOp` -> optional `PrepareAudioLabelsOp`
    ([`labels.py`](../../src/justdata/acoustic/device/labels.py)). AST compiles `AST*Op` classes in exact sequence:
    optional `ASTMixWaveformsOp` -> `ASTKaldiFbankOp` (computing `waveform_length`-masked DC removal over valid samples
    and zero-masking frames past `waveform_length`'s valid `pad_end=False` frame count to `0.0` instead of `log(eps)`)
    -> `ASTPadOrCropFbankOp` (`cutpoint="device_frontend"`) -> optional `ASTSpecAugmentOp` -> `ASTNormalizeFbankOp` ->
    optional `ASTAddNoiseAndRollOp` -> `ConvertAudioLayoutOp` -> optional `CastAudioDtypeOp` -> optional
    `PrepareAudioLabelsOp`.
  - All five golden-certified frontend families (`AST`, `EfficientAT/DyMN`, `PaSST`, `CED HF`, `PANNs Cnn14`) plus
    `STFT`, `Mel`, `LogMel`, `MFCC`, `PCEN` (`jax.lax.scan`), and `Kaldi fbank` enforce
    `precision=jax.lax.Precision.HIGHEST` on spectrum-by-mel and DCT matmuls. Modality-neutral
    [`justdata.jax.stats.compute_feature_stats(bundle, *, feature_key, axes, groupby=None, cutpoint=None)`](../../src/justdata/jax/stats.py)
    requires `bundle.mode == "eval"` and `bundle.topology.process_count == 1` (failing fast with `ValueError` otherwise
    so `HostStage` and `DeviceStage` are deterministic and `drop_remainder=False` retains tail examples), drives
    `HostStage` followed by `jax.jit` (eager at `num_workers == 0`) over the `DeviceStage` prefix through `cutpoint` via
    [`justdata.jax.etl.iter_valid_device_batches`](../../src/justdata/jax/etl.py) (setting `layout = None` at
    `cutpoint="device_frontend"` so named axes resolve cleanly across rank-4 `[B, T, F, C]` and rank-3 `[B, T, F]` /
    `[B, T, C]` tensors, and running the full eval `DeviceStage` when `cutpoint=None`), joins string `groupby` keys
    (converting multi-key sequences to hashable tuple group keys) in the main process via `get_record_metadata`, and
    feeds [`justdata.core.stats`](../../src/justdata/core/stats.py)'s pure-NumPy `np.float64` Welford/Chan consumer
    (returning `np.float32` `mean`/`std` dicts).
    [`justdata.acoustic.stats.compute_feature_stats(bundle, *, feature_key="features", axes=("time",), groupby="device", cutpoint="device_frontend", allow_override=False)`](../../src/justdata/acoustic/stats.py)
    is a split-guarded wrapper (accepting `axes: Sequence[str | int] = ("time",)` and defaulting
    `feature_key="features"` because every acoustic frontend emits `"features"` at `cutpoint="device_frontend"` before
    final `output_key` layout remapping) that enforces `assert_stats_allowed(split, allow_override=allow_override)` on
    known DCASE splits or `DCASE2025RecordSource` instances before delegating.

### 7. Storage Format ([`justdata.core._storage`](../../src/justdata/core/_storage.py)), Inventory vs. Cache Boundary & Numerical Similarity Contract

- **Inventory vs. Cache conceptual boundary:**
  - `AdmittedInventory` (`admit_inventory`, `justdata.inventory.v2`) is an **immutable, standalone source-of-truth
    dataset snapshot** that validates expected SHA-256 asset digests, preserves stable `record_id` provenance after
    original upstream archives are removed, runs post-decode/post-validation
    `selection: InventoryFilter | Sequence[InventoryFilter] | None = None`, and emits **declared filter reporting** in
    `report.json` (while `load` and `load_replay_epoch` raise `ValueError` on `pre_filter` for admitted inventories, and
    `load_inventory` omits the `pre_filter` parameter so passing it raises `TypeError`).
  - `CachePolicy` (`justdata.cache.v2`) is an **ephemeral, stage-keyed acceleration cache** on local SSD that skips
    repeated decode/resample/frontend work and is keyed by an upstream fingerprint: when upstream inputs or stages
    change, opening the existing cache raises `CacheError(code="incompatible")` and it must be removed or relocated
    before rebuilding.
- **Arrow IPC v2 schema ([`src/justdata/core/_storage.py`](../../src/justdata/core/_storage.py)):**
  - Defines a single uncompressed Arrow IPC layout (optional LZ4/Zstd compression is deferred to `Future Improvements`),
    exporting schema/file constants (`INVENTORY_SCHEMA_V2`, `CACHE_SCHEMA_V2`, `VALID_SCHEMAS_V2`, `V1_SCHEMAS`,
    `MANIFEST_FILE`, `METADATA_FILE`, `RECORDS_FILE`, `LEGACY_RECORDS_FILE`, `DEFAULT_RECORD_BATCH_SIZE = 256`,
    `SUPPORTED_ARRAY_DTYPES`, `SUPPORTED_METADATA_DTYPES`), `StorageError` (exposing `.code`, `.message`, `.path`,
    `.details` across 8 error codes: `concurrent_build`, `corrupt_artifact`, `invalid_path`, `invalid_schema`,
    `missing_artifact`, `quota_exceeded`, `snapshot_exists`, `unsupported_v1_format`), `ColumnSpec`,
    `MetadataColumnSpec`, `StoreManifest`, `StagedRecordsSummary` (with `total_bytes`), `ArrowRecordWriter` (`write`,
    `write_many`, `finish_records`, `write_extra_json`, `commit`, `abort`, `close`, and the `staging_dir`,
    `estimated_records_bytes`, `estimated_metadata_bytes`, and `estimated_total_bytes` properties), `ArrowRecordStore`
    (with fork-PID reset, single-RecordBatch caching, `read_metadata_batch`, `read_metadata_table`,
    `get_metadata_column`, `manifest_dict`, and `manifest_sha256`), and helpers (`canonical_json_bytes`,
    `detect_v1_artifact`, `extract_specs_from_schema`, `file_sha256`, `metadata_arrow_type`, `record_column_arrow_type`,
    `open_store`, `verify_store`, `write_arrow_store`). Scalar/metadata columns (`SUPPORTED_METADATA_DTYPES`, excluding
    `uint64`) live in a separated `metadata.arrow` file (using synthetic `"__meta_0"`, `"__meta_1"`, ... IDs for nested
    metadata paths, enabling fast vectorized PyArrow `pre_filter` scans and main-process `get_record_metadata(idx)`
    joins for `groupby`, `MetadataSidecar`, and `iter_host(metadata_mode="full")` on cache hits), while variable-shape
    ndarrays (`image`, `mask`, `waveform`, with `SUPPORTED_ARRAY_DTYPES` also covering `"int8"`, `"uint32"`, and
    `"uint64"` beyond `ArraySpec`'s 11 canonical dtypes) live in binary `records.arrow` with dtypes and nested PyTree
    key paths in `manifest.json`, opened via memory-mapped Arrow IPC for zero-copy $O(1)$ reads (`mmap: bool = True` may
    be set to `False` on network filesystems).
  - In-place mutation of `records.arrow` is forbidden: builds write to a sibling temp directory under non-blocking
    `filelock` and publish via `os.replace(staging, path)` for new directories or a two-step backup rename
    (`os.replace(path, backup)` then `os.replace(staging, path)` with rollback on failure) when replacing an existing
    cache (`reject_if_exists=False`), preserving open POSIX mmap inodes. Verification runs once in the **main process**
    before spawning workers (workers skip re-hashing on lazy `mmap` open): `open_inventory` (default
    `verify_sha256=True`, also verifying `report.json` SHA-256 and `metadata.arrow` `example_id` ordering) and
    `inspect_cache` perform full byte-size + SHA-256 verification, while `CachePolicy` open runs fast $O(1)$ manifest,
    byte-size, and Arrow magic/footer checks (and re-validates `max_examples`/`max_bytes` on cache hits).
  - **Exception attribute contract:** Preserving existing v1 exception attributes
    ([`src/justdata/core/cache.py`](../../src/justdata/core/cache.py),
    [`src/justdata/core/inventory.py`](../../src/justdata/core/inventory.py),
    [`src/justdata/core/replay.py`](../../src/justdata/core/replay.py)), `CacheError` reports machine-readable errors on
    `.code` (`"unsupported_v1_format"`, `"stochastic_upstream"`, `"incompatible"`, `"quota_exceeded"`,
    `"concurrent_multihost_build"`, `"invalid_cutpoint"`, `"invalid_path"`, `"corrupt"`), `InventoryLoadError` reports
    17 structured codes on `.issue["code"]` (including `"unsupported_v1_format"`, `"snapshot_exists"`, and
    `"snapshot_digest_mismatch"`), and `ReplayError` reports on `.reason` (`"unsupported_v1_format"`,
    `"state_mismatch"`, `"stochastic_cache_freeze"`, `"streaming_sidecar"`, `"schema"`, `"state_format"`,
    `"batch_position"`, `"epoch_mismatch"`). Opening v1 `records.tfrecord` / `justdata.inventory.v1` /
    `justdata.cache.v1` / `justdata.replay.v1` artifacts fails immediately with `"unsupported_v1_format"` on the
    respective exception attribute, while `inspect_cache` returns structured state dicts (`"missing"`, `"incomplete"`,
    `"complete"`, `"corrupt"`, or `"unsupported_v1_format"`).
- **Eager auto-gated stage-typed `CachePolicy` cutpoints & multi-host behavior:**
  - `CachePolicy(path: Path | str, *, cutpoint: Literal["auto", "host_preprocessed", "host_ready", "device_frontend"] = "auto", max_bytes: int, max_examples: int, mmap: bool = True, allow_stochastic_freeze: bool = False)`.
    All Arrow IPC caches materialize **eagerly** in canonical `0..N-1` record order prior to shuffled/sharded iteration
    ([`justdata.core.cache`](../../src/justdata/core/cache.py) streaming `0..N-1` through Grain workers for host
    cutpoints; [`justdata.jax.etl`](../../src/justdata/jax/etl.py) driving `HostStage` followed by local `jax.jit`—or
    eager at `num_workers == 0`—over the `DeviceStage` prefix through `cutpoint` directly into
    [`justdata.core._storage`](../../src/justdata/core/_storage.py) for `"device_frontend"`), raising
    `CacheError(code="quota_exceeded")` if `max_bytes` or `max_examples` is exceeded (and checking quotas on cache hits
    too). [`src/justdata/core/cache.py`](../../src/justdata/core/cache.py) also exports `CacheCutpoint`,
    `ResolvedCutpoint`, `resolve_cache_cutpoint` (returning `(resolved_cutpoint, froze_stochastic)`),
    `describe_upstream_host_plan`, `compute_cache_fingerprint`, `open_cached_store`, `inspect_cache`, and
    `materialize_host_cache`.
  - Cache fingerprints hash `"schema": "justdata.cache.v2"`, `"cutpoint"` (when supplied: `load()` passes
    `resolved_cutpoint`, the acoustic spectrogram-corruption base passes `"spectrogram_eval_full"`, and
    `compute_cache_fingerprint(cutpoint=None)` omits the key), and the upstream inputs and stage plan through `cutpoint`
    (`source_digest`, `pre_filter_digest`, `upstream_stage_plan_json`, and `upstream_backend_versions`, excluding
    `"jax"` for host-only cutpoints) so changing training seed, worker count, batch size, device count, or downstream
    augmentations (`Mixup`, `SpecAugment`) never changes the fingerprint of an upstream deterministic cache. Whenever
    `allow_stochastic_freeze=True` freezes one or more `is_stochastic=True` upstream ops, eager materialization in
    `load()` binds to `epoch = 0`, hashes `"stochastic_freeze": {"run_seed": run_seed, "epoch": 0, "view": view}` into
    the fingerprint, and rejects `iter_*(epoch != 0)` with `ValueError`.
  - `"auto"` selects the latest deterministic boundary: a stochastic `host_preprocess` raises
    `CacheError(code="stochastic_upstream")` unless `allow_stochastic_freeze=True` (which freezes epoch 0 at
    `"host_preprocessed"`, or at the plan's first supported cutpoint when `"host_preprocessed"` is unsupported);
    otherwise `"host_preprocessed"` when `host_augment` contains any `is_stochastic=True` op (caching decoded RGB images
    or resampled waveforms prior to stochastic crops and host augmentations); `"host_ready"` for deterministic vision
    pipelines (preserving 4× `uint8` compactness) and for deterministic-host pipelines with any `is_stochastic=True`
    device op before the `device_frontend` cutpoint (for the built-in acoustic presets, pre-STFT `WavMix` or AST
    `ASTMixWaveformsOp` with `mixup > 0`); `"device_frontend"` for deterministic-host pipelines that declare it and have
    no such op. Requesting a cutpoint downstream of any `is_stochastic=True` op fails fast with
    `CacheError(code="stochastic_upstream")` unless `allow_stochastic_freeze=True`.
  - For `"device_frontend"`, [`src/justdata/jax/etl.py`](../../src/justdata/jax/etl.py) requires
    `topology.process_count == 1` (raising `ValueError` on multi-host cache misses; multi-host clusters reuse
    pre-materialized `"device_frontend"` caches via `open_cached_store`), executes single-host local `jax.jit` over
    `jax.local_devices()` (falling back to `local_devices[0]` when `batch_size < len(local_devices)` or not divisible,
    and skipping `jax.jit` when `num_workers == 0`), pads canonical tail rows via `_zero_template_like`, unbatches
    outputs, strips `_RUNTIME_BATCH_KEYS` and `padding_mask == False` tail rows, and merges host/device metadata before
    writing per-record Arrow IPC. Host-cutpoint `CachePolicy` builds (`"host_preprocessed"` / `"host_ready"`) are scoped
    to node-local SSD under non-blocking `filelock`: on multi-host clusters (`process_count > 1`), hosts reuse an
    already-materialized shared cache directly or build host cutpoints independently on node-local SSD paths, and any
    lock contention (`StorageError("concurrent_build")`, whether multi-host in
    [`core/cache.py`](../../src/justdata/core/cache.py) or single-host in
    [`core/cache.py`](../../src/justdata/core/cache.py) / [`jax/etl.py`](../../src/justdata/jax/etl.py)) fails fast with
    `CacheError(code="concurrent_multihost_build")` and tailored diagnostic messages.
- **Numerical similarity & certification tolerances (v2.0 vs. v1.7.0 & external oracles):**

| Component / Family                                                | Reference Oracle                                                                                    | Verification Contract                                                                                                                                                                                                                                                                                                                          |
| :---------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 5 acoustic frontend families (23 tests: 17 frontend + 6 policy)   | Unmodified `tests/acoustic/golden/` external oracles                                                | Pass 23/23 acoustic golden tests (26/26 total golden tests with 3 vision Poisson tests via [`check_report.py`](../../tests/acoustic/golden/check_report.py) `--expected 26`, zero skips) at certified tolerances with `jax.lax.Precision.HIGHEST`.                                                                                             |
| Poisson seamless cloning (3 tests)                                | OpenCV 5 `cv2.seamlessClone` ([`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py)) | Pass all 3 golden tests at existing tolerance in host `np.float64` (`np.fft`, passing `mask.copy()` because OpenCV 5 mutates masks in-place).                                                                                                                                                                                                  |
| Deterministic cast, scale, channel norm, layout                   | v1.7.0 TensorFlow reference & exact `float64`                                                       | `atol <= 1e-6` (`float32`) vs. v1.7.0 TF for cast, scale, `mean_std`, layout, and 16×16 `per_image`; for 64×64 `per_image`, `atol <= 1e-6` vs. exact `float64` and `atol <= 5e-6` vs. v1.7.0 TF sequential float32 sum (~4.3e-6 TF drift; [`tests/test_v1_numerical_parity.py`](../../tests/test_v1_numerical_parity.py)).                     |
| Geometry coordinates & Welford accumulation                       | v1.7.0 `float64` reference                                                                          | `atol <= 1e-12` for geometry coordinates and `WelfordAccumulator` / `accumulate_batch_stats` `float64` internals; `atol <= 1e-6` for the finalized `float32` mean/std that `compute_feature_stats` returns.                                                                                                                                    |
| Vision resizers, dense replay/restoration, continuous corruptions | v1.7.0 reference snapshots (Pillow/OpenCV vs. TF)                                                   | `0` `uint8` diff vs. frozen pinned-Pillow bicubic/bilinear `center_crop` and direct-resize references; `PSNR >= 45 dB` for RGB `replay_dense_geometry`; `atol <= 1e-4` (`float32`) for OpenCV `restore_dense_scores` logits vs. v1.7 TF eager `tf.image.resize`; `PSNR >= 35 dB` and exact severity-curve monotonicity for v2.0.0 corruptions. |
| Stochastic augmentations (`RA`/`TA`/`Mixup`/DINOv2/`SpecAugment`) | v1.7.0 physical bounds & statistical distributions                                                  | Identical 31-bin (`0..30`) physical parameter formulas and empirical distribution parity (RNG changes from TF Philox to PCG64/JAX Threefry; `photometric_distortion` computes contrast mean on post-crop `source_valid_mask` pixels rather than pre-crop full-image pixels).                                                                   |

______________________________________________________________________

## Alternatives Considered

### Alternative A: Keep `tf.data` on CPU + Pure-JAX Device Stage

- **Pros:** Smaller initial code diff; preserves existing `core/` orchestration, `records.tfrecord`, and v1.7 TFDS
  wrappers without rewriting host ingestion.
- **Cons:** Leaves `tensorflow` in core runtime dependencies, preserving CUDA/cuDNN/protobuf wheel conflicts, GPU
  memory-allocation workarounds (`configure_tensorflow_cpu`), stateful `tf.random.Generator` concurrency constraints,
  Grappler constant-folding drift, $O(\text{cursor})$ `batches.skip()` replay, missing native multi-host JAX
  checkpointing, and `replace-imports-with-any = ["tensorflow.**"]` disabling `ty` type inference.
- **Reason for Rejection:** Leaves TensorFlow dependency conflicts, GPU resource contention, and TensorFlow runtime
  maintenance overhead unresolved for JAX/Equinox workflows.

### Alternative B: Pure-JAX for Everything (Host + Device)

- **Pros:** Single array backend (`jax.numpy`) across the entire library with no host/device conceptual boundary.
- **Cons:** JAX cannot decode JPEG, PNG, WebP, FLAC, WAV, or MP4/AAC containers; cannot process variable-resolution
  images or variable-length waveforms without per-shape XLA recompilations; and lacks a multi-process I/O and shuffling
  engine on CPU.
- **Reason for Rejection:** Unsuited to irregular media decoding and variable-shape host ingestion.

### Alternative C: PyTorch `DataLoader` or NVIDIA DALI

- **Pros:** Mature data-loading ecosystems; NVIDIA DALI adds hardware-accelerated GPU JPEG decoding (`nvJPEG`) and
  dynamic C++/CUDA batch-splitting conditional execution for `RandAugment`/`TrivialAugment`.
- **Cons:** PyTorch `DataLoader` reintroduces transitive PyTorch dependencies and wheel conflicts while lacking Grain's
  native multi-host JAX deterministic checkpointing. NVIDIA DALI is NVIDIA CUDA-only, breaking CPU, TPU, AMD GPU, and
  macOS portability while reintroducing CUDA-version-coupled binary dependencies.
- **Reason for Rejection:** Violates both the isolated runtime dependency graph and the requirement to support arbitrary
  hardware topologies (CPU, GPU, multi-host GPU/TPU).

### Alternative D: Naive 14-Branch GPU `RandAugment`/`TrivialAugment` via `vmap(lax.switch)` (and 4-Family Pure-JAX GPU RA/TA)

- **Pros:** Direct 1:1 port (or 4-family fused kernel) of v1.7's 14 augmentation primitives into JAX on accelerator.
- **Cons:** Under `jax.vmap`, `jax.lax.switch` over 14 heterogeneous ops lowers into evaluating all 14 branches for
  every sample in the batch and masking the output—14× wasted compute per layer (~28× for 2-layer `RandAugment`) plus
  large XLA compile times. Even the Stage 0 loop-free dense 4-family pure-JAX RA/TA prototype with scatter-free 256-bin
  tiled equality-sum `Equalize` exceeded the `<= 3%` end-to-end training step-time increase gate on Tesla T4 and
  regressed TPU v5e1 throughput.
- **Reason for Rejection:** Permanently replaced by pure-Pillow host CPU RA/TA in
  [`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py), which runs inside
  parallel Grain workers at ~0% accelerator step overhead and ~3× v1.7.0 throughput.

### Alternative E: Keep All Per-Sample Image Auto-Augmentation and Photometrics on CPU (`RandAugment` + DINOv2 on CPU)

- **Pros:** Avoids GPU compute overhead for `Equalize` histograms and `GaussianBlur` masking, keeps Pillow image-domain
  semantics, and keeps the JAX device stage minimal (`cast/normalize`, `Mixup`/`CutMix`, `RandomErasing`, acoustic
  frontends).
- **Cons:** Leaves pointwise photometric and DINOv2 blur math on CPU Grain workers (bottlenecking throughput on
  CPU-starved GPU/TPU nodes) and forfeits XLA kernel fusion with post-H2D `uint8 -> float32` scaling and normalization.
- **Reason for Rejection:** Pointwise photometrics and DINOv2 (`9×9` separable `GaussianBlur`) therefore remain fused on
  JAX device, while **pure-Pillow host CPU RA/TA**
  ([`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)) was permanently locked
  for `RandAugment`/`TrivialAugment`/`TrivialAugmentWide` based on Stage 0 empirical GPU/TPU benchmarks.

### Alternative F: Leaner v2.0 Core MVP Deferring Corruptions, Panoptic, DCASE, and WILDS to v2.1+

- **Pros:** Shorter path to an initial v2.0 release for standard classification and DINOv2 training loops in
  `Equimo`/`rollfast`.
- **Cons:** Forces concurrent maintenance of two incompatible runtime stacks (`1.x` TensorFlow for dense, panoptic,
  corruption, and DCASE/acoustic users alongside `2.0` Grain/JAX), fragments downstream upgrades, and prevents
  validating shared `justdata.core` cross-modal contracts until both modalities are migrated.
- **Reason for Rejection:** Dual-stack maintenance cost and deferred cross-modal validation outweigh the shorter initial
  MVP path; vertical-slice delivery while v1 users stay on the `v1.7.0` release achieves full parity incrementally.

### Alternative G: Third-Party Augmentation Wrappers (`albumentations`, `dm-pix`, `optax`)

- **Pros:** Offloads primitive implementation code for standard vision augmentations and label smoothing to external
  packages.
- **Cons:** Under this v2.0 design's dependency policy—reusing third-party packages only for complex,
  performance-critical C/SIMD media, DSP, or columnar I/O primitives—none qualify: `albumentations` pulls a large
  transitive dependency tree for CPU augmentations superseded by pure-Pillow host CPU RA/TA
  ([`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)) and pure-JAX device
  photometrics; `dm-pix` adds dependencies while lacking `source_valid_mask`-aware dense photometrics; and `optax` is
  unnecessary for a few lines of `jax.numpy` label smoothing.
- **Reason for Rejection:** Fails this design's dependency policy and adds unneeded runtime packages; external reuse is
  reserved for C/SIMD media, DSP, and columnar I/O libraries (`pillow`, `opencv-python-headless`, `soundfile`, `soxr`,
  `pyarrow`, optional `av`).

### Alternative H: Keep `tensorflow-datasets` as a Core Dependency

- **Pros:** Preserves v1.7's default TFDS dataset catalog without requiring an extra install flag.
- **Cons:** Although `tensorflow-datasets==4.9.9` omits `tensorflow` from its pip dependency list,
  `download_and_prepare()` and most TFDS dataset builders import `tensorflow` at runtime to build or read TFRecord
  files; `tfds.data_source()` only runs without TensorFlow on pre-built `ArrayRecord` datasets. Keeping `tfds` in core
  either breaks on first download or pulls TensorFlow back into training environments.
- **Reason for Rejection:** Moving TFDS to an optional `[tfds]` extra strictly for pre-built ArrayRecord sources keeps
  default installs free of TensorFlow while `[hf]` (plain `datasets` without `torch`) and local Arrow IPC inventories
  cover zero-TF workflows.

### Alternative I: Use `ArrayRecord` as the Sole Core Snapshot and Cache Format

- **Pros:** Native Google Grain $O(1)$ random-access container designed alongside `grain` and `tfds.data_source()`.
- **Cons:** `array_record` relies on C++ binary wheels with narrow platform coverage that has lagged on macOS, NixOS,
  and new Python minor releases (such as Python 3.13), and lacks native columnar metadata filtering without decoding
  full record blobs.
- **Reason for Rejection:** Uncompressed `pyarrow` Arrow IPC provides broad Python 3.11–3.13 and NixOS wheel coverage,
  zero-copy memory-mapped $O(1)$ random access, and columnar metadata filtering for `AdmittedInventory` and
  `CachePolicy` v2, while callers can still wrap `grain.sources.ArrayRecordDataSource` in their own thin `RecordSource`
  adapter adding `source_digest()` and `get_record_metadata(index)`. `justdata` ships no generic ArrayRecord adapter;
  its only ArrayRecord-backed source is `TFDSRecordSource` over `tfds.data_source()`.

### Alternative J: Ray Data, WebDataset, or a Separate Sequential `IterDataset` Streaming Engine

- **Pros:** Ray Data scales distributed streaming across clusters; WebDataset streams tar shards; a separate sequential
  `IterDataset` streaming engine could handle uncached remote Parquet shards.
- **Cons:** Ray introduces cluster-daemon and dependency overhead unnecessary for single-workstation and CI runs.
  Stateful local shuffle buffers in `IterDataset` break $O(1)$ `ReplayState` resume and `num_workers` order invariance,
  and every built-in v2.0 source (including HF `datasets`, which caches locally as memory-mapped Arrow IPC) is already
  $O(1)$ random-access indexable.
- **Reason for Rejection:** Unifying all built-in v2.0 sources onto `RecordSource` + Grain `MapDataset` avoids a second
  stateful engine and preserves $O(1)$ replay, deferring stateless super-block remote Parquet streaming to
  `Future Improvements`.

### Alternative K: Custom IPC / Custom Single-Slab SHM Runtime Wrapping Grain

- **Pros:** Full control over shared-memory ring buffers and FD counts.
- **Cons:** Duplicates functionality `google/grain` already implements (`.batch()`, `SharedMemoryArray`,
  `.mp_prefetch()`, `ReadOptions(num_threads=...)`), and wrapping only large array leaves (`>= 64 KiB`) in
  `SharedMemoryArray` keeps SHM FDs to 2–6 per in-flight batch (even for ~35–45-leaf panoptic batches), making custom
  H2D-synchronized `shm_unlink` unnecessary maintenance risk.
- **Reason for Rejection:** Native Grain `SharedMemoryArray` behind
  [`justdata.core.engine`](../../src/justdata/core/engine.py) meets FD and throughput budgets without maintaining custom
  IPC lifecycle code.

______________________________________________________________________

## Risks & Mitigations

| Risk / Architectural Limit                                                         | Impact                                                                                                                                                                | Mitigation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| :--------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Pre-1.0 Google Grain API & multiprocessing churn**                               | Breaking `grain` API or SHM/worker changes could destabilize host execution across upgrades.                                                                          | Isolate all `grain` imports inside [`justdata.core.engine`](../../src/justdata/core/engine.py) and pin a `<major>.<minor>` upper bound in [`pyproject.toml`](../../pyproject.toml).                                                                                                                                                                                                                                                                                                                                                                                          |
| **`pyarrow.memory_map` `SIGBUS`, startup hash cost & multi-host cache collisions** | Truncating a mapped `records.arrow` kills workers with `SIGBUS`; per-open SHA-256 stalls multi-hundred-GB caches; concurrent multi-host builds on a shared path race. | Forbid in-place mutation (sibling temp dir + atomic `os.replace`), verify once in the main process (full SHA-256 on `open_inventory` / `inspect_cache`; fast $O(1)$ manifest/size/footer checks on `CachePolicy` open), expose `mmap=False` for network filesystems, and scope host-cutpoint `CachePolicy` builds to node-local SSD under non-blocking `filelock` (multi-host clusters reuse pre-materialized shared caches—including `"device_frontend"`—directly, or fail fast with `CacheError(code="concurrent_multihost_build")` on simultaneous host-cutpoint misses). |
| **Untrusted media decode bombs across all vision & audio sources**                 | Decompression bombs in `hf:`, local files, `wilds:`, or WAV/FLAC/MP4 streams could OOM workers before truncation.                                                     | Force `Image(decode=False)` in [`vision.host.sources.hf`](../../src/justdata/vision/host/sources/hf.py) and `Audio(decode=False)` in [`acoustic.host.sources.hf`](../../src/justdata/acoustic/host/sources/hf.py), enforce 256 MiB / 32,768 px / 64M-pixel Pillow guards in shared [`justdata.vision.host.decode`](../../src/justdata/vision/host/decode.py), and enforce a 256 MiB / max-sample decoded audio budget via header inspection + bounded chunk reads in [`justdata.acoustic.host.decoding`](../../src/justdata/acoustic/host/decoding.py).                      |
| **`/dev/shm` leaks on `SIGKILL` & `DevicePrefetcher` teardown deadlocks**          | `weakref.finalize` cannot run on `SIGKILL` or C segfaults; consumer exceptions can block background prefetch enqueues indefinitely.                                   | Reclaim segments on normal/exception exit via `.close()` + `weakref.finalize`, enforce Linux `/dev/shm` preflight caps before worker launch, and tear down `DevicePrefetcher` with an event-driven non-blocking drain loop that re-raises worker/H2D exceptions on the consumer thread.                                                                                                                                                                                                                                                                                      |
| **Spawned-worker JAX imports (`__main__` scripts or Grain `tree_lib`)**            | Custom host classes in a JAX-importing `__main__` script or `grain==0.2.19`'s `tree_lib` could load `jax` and initialize CUDA inside workers.                         | Enforce static `ruff TID251` + subprocess import tests on host and eager spec/registration modules, assert device packages (`justdata.jax`, `*.device`) stay absent after worker unpickle, and call `os.environ.setdefault("JAX_PLATFORMS", "cpu")` + `jax_config.update("jax_platforms", "cpu")` via `sys.modules.get("jax")` in `assert_worker_isolation()`, verifying zero non-CPU XLA backends by reading `jax._src.xla_bridge._backends` (never the initializing `jax.extend.backend.backends()`).                                                                      |
| **HBM OOM under `prefetch=2` & worker-side batching latency/RAM**                  | Large DINOv2/1024px batches inflate HBM with 2 in-flight buffers; worker-side `.batch(host_batch_size)` serializes first-batch decode on one worker.                  | Expose `prefetch=1` (and synchronous `prefetch=0`) escape hatches on `iter_device()`, wrap only `>= 64 KiB` leaves via `WithOptionsIterDataset(DatasetOptions(min_shm_size=65_536))` (capping SHM FDs to 2–6/batch), and document `num_workers=4, per_worker_buffer_size=2` defaults and memory tuning.                                                                                                                                                                                                                                                                      |
| **Removal of post-index dynamic `filter_fn` & lazy cache mode**                    | Pipelines filtering on decoded tensor values or relying on v1 in-graph lazy caching require migration.                                                                | Provide load-time serializable `MetadataFilter` (`pre_filter`), admission-time post-decode `InventoryFilter`, and eager canonical Arrow IPC `CachePolicy` builds, preserving exact cardinality and $O(1)$ seeking.                                                                                                                                                                                                                                                                                                                                                           |
| **TFDS `ArrayRecord`-only scope & Python 3.13/NixOS `array-record` wheel lag**     | TFRecord-only TFDS datasets do not load without conversion; `array-record` wheels are unavailable on Windows (`sys_platform != 'win32'`).                             | Keep `[tfds]` strictly optional (`array-record>=0.8.1; sys_platform != 'win32'`); document `[hf]` and `admit_inventory` Arrow IPC as primary zero-TF paths when `array-record` is unavailable on a target platform.                                                                                                                                                                                                                                                                                                                                                          |
| **GPU RA/TA performance regression & multi-host tail stalls**                      | Deterministic GPU ops added >3% step overhead on sparse RA/TA ops on Tesla T4 and regressed TPU v5e1; uneven tail batches deadlock multi-host collectives.            | Stage 0 permanently locked pure-Pillow host CPU RA/TA ([`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)), eliminating accelerator RA/TA step overhead; pre-stride sentinel `-1` padding guarantees identical batch counts across all hosts.                                                                                                                                                                                                                                                                                      |

______________________________________________________________________

## Non-Functional Requirements

### Performance & Scalability

- **Non-regression bar (hard gate & verified v2.0.0 evidence):** Evaluated via a fixed benchmark matrix across
  warm-cache and cold-disk reads at matched `global_batch_size` and worker/CPU budgets on ImageNet-224 (classification +
  RSB A2), DINOv2 10-crop SSL, and DCASE 32 kHz acoustic benchmarks (including lightweight EfficientAT/MobileNet step
  time to account for GPU STFT compute). The hard pass/fail gate compares always-deterministic v2.0 against
  **unthrottled `v1.7.0 (deterministic=False)`** (the faster v1.7 mode), while `v1.7.0 (deterministic=True)` is
  additionally measured and reported to quantify determinism speedup:
  - Input throughput (samples/sec) must be **`>= v1.7.0 (deterministic=False)`**.
  - Host-wait latency, H2D-wait latency, and end-to-end Equinox training step time must be
    **`<= v1.7.0 (deterministic=False)`**.
  - Multi-host input throughput (samples/sec per host) must retain **`>= 90%`** per-host scaling efficiency from 1 to
    $P$ hosts at constant `host_batch_size`, with zero cross-device collectives in default `per_device` mixing (enforced
    by compiled HLO tests).
  - **Implemented v2.0.0 verification evidence ([`benchmarks/README.md`](../../benchmarks/README.md)):** Single-GPU
    NVIDIA Tesla T4 benchmarks (`B = 64`, `fp16`, 8/8 workload cells PASS via
    [`benchmarks/compare_v1_vs_v2.py`](../../benchmarks/compare_v1_vs_v2.py)) achieved **2.19×–21.13×** higher input
    throughput and **1.08×–10.24×** faster end-to-end Equinox training steps vs. `v1.7.0 (deterministic=False)` with 0
    leaked `/dev/shm` segments; CPU simulated `jax.distributed` multi-host scaling (`P = 1, 2, 4` at `B_host = 32` via
    [`benchmarks/benchmark_input_resources.py`](../../benchmarks/benchmark_input_resources.py)) achieved **99.0%**
    (`P=2`) and **99.7%** (`P=4`) per-host efficiency with 0 leaked `/dev/shm` segments. Multi-GPU hardware benchmark
    runs remain a follow-up measurement item when multi-GPU nodes are provisioned.
- **Bandwidth and memory bounds:** Image batches cross IPC and PCIe as `uint8` (4× smaller than `float32`); panoptic and
  semantic batches cross as 2D `int16` `target_index_map` (`(T / 2)×` smaller than 4D boolean masks per Section 6.1) and
  expand at the end of `DeviceStage`; dense evaluation transfers compact logits D2H (Section 6.1) for host restoration.
  A Linux `/dev/shm` free-space preflight check bounds host shared memory, and `DevicePrefetcher` caps H2D-staged HBM
  batches awaiting the consumer at `prefetch` (default `2`, configurable to `1` for large DINOv2/1024px batches).
- **Bounded XLA compilations:** Every `PipelineBundle` has one immutable `host_schema` and `device_schema` and triggers
  1 XLA compilation for `DeviceStage` when `num_workers > 0` (at `num_workers == 0` the stage runs eagerly; opt-in
  `load_bucketed_eval` runs $K \le 6$ independent single-shape bundles).

### Security & Data Integrity

- **Untrusted media & storage protections:** Preserve all v1.7.0 thresholds, validation rules, and error types unchanged
  for Zenodo origin pinning, HTTP timeouts, archive and extracted-size caps, member-count limits, path-traversal and
  symlink rejection, raw PNG IHDR mask validation, SHA-256 manifest digests, and atomic temp-directory renames. Force
  `Image(decode=False)` on `hf:` and `Audio(decode=False)` on `hf_audio:`, extend the 256 MiB / 32,768 px / 64M-pixel
  Pillow header guards to all vision sources, enforce 256 MiB / max-sample audio decode budgets in
  [`justdata.acoustic.host.decoding`](../../src/justdata/acoustic/host/decoding.py), and verify Arrow IPC integrity in
  the main process prior to `pyarrow.memory_map` (`verify_sha256=True` default on `open_inventory`).
- **Experimental split safety:** Preserve DCASE 2025 `SplitLeakageError` and `assert_stats_allowed` checks unchanged so
  evaluation/test splits and overlapping source-recording IDs cannot leak into training runs or feature statistics.

### Observability & Operational Debuggability

- **Standard JAX profiling & diagnostics:** Wrap host-wait (via injected `trace_span` callback) and H2D transfer waits
  in `jax.profiler.TraceAnnotation` spans, and rely on `JAX_EXPLAIN_CACHE_MISSES=1` plus unit-test compilation count
  assertions for XLA cache checks.
- **Startup & boundary guards:** Linux `/dev/shm` free-space preflight check before spawning workers, cross-host
  equal-batch-count assertion when `topology.process_count > 1`, strict first-batch (and opt-in per-batch) H2D
  PyTree/shape/dtype validator reporting exact offending key paths (e.g., leaked string metadata), `bundle.describe()`,
  and structured worker error enrichment carrying `(source, split, record_id, path, worker_pid, stage)`.

### Rollout & Rollback

- **Rollout:** v1 receives no maintenance branch; `v1.7.0` is the final v1 release tag. Build v2.0 via
  pre-implementation validation gates followed by six vertical slices (`Slice 0` Build/CI -> `Slice 1` Core & JAX ->
  `Slice 2` Vision Classification & DINOv2 SSL -> `Slice 3` Vision Dense Semantic/Panoptic Segmentation & Vision
  Corruptions -> `Slice 4` Acoustic Host, Acoustic Device & Zero-TensorFlow Packaging, including cross-modal parity ->
  `Slice 5` Benchmarks, Examples, Architecture Blueprints & Documentation), with each slice passing its own unit tests
  and static checks before moving to the next.
- **Backward incompatibility handling:** v2.0 bumps all persisted schema identifiers (`justdata.inventory.v2`,
  `justdata.cache.v2`, `justdata.replay.v2`, `ExecutedConfig` `schema_version=2`, corruption descriptors `2.0.0`) and
  namespaces v2 preset hashes so v1 and v2 experiments never collide. Opening v1 artifacts fails immediately with
  `"unsupported_v1_format"` (Section 7).
- **Rollback:** Downstream users requiring TensorFlow or v1 APIs pin `justdata>=1.7,<2.0` (the `v1.7.0` release); there
  is no v1 maintenance branch.

______________________________________________________________________

## Additional Resources

- [AGENTS.md](../../AGENTS.md) — Repository invariants, pinned `uv@0.11.16` lockfile procedure (prevents unrelated
  marker churn), and `devenv` CLI/lock alignment rules (prevents CI Nix store lock hangs).
- [README.md](../../README.md), [migration_v2.md](../migration_v2.md), [vision.md](../vision.md),
  [acoustic.md](../acoustic.md), [dcase2025.md](../dcase2025.md), [inventory.md](../inventory.md),
  [presets.md](../presets.md), [golden_tests.md](../golden_tests.md), and
  [benchmarks/README.md](../../benchmarks/README.md) — Implemented v2.0.0 public API, modality contracts, security
  limits, migration guide, benchmark evidence, and certification specifications.

## Future Improvements

- **Footer-indexed stateless super-block Parquet streaming:** If uncached remote `hf://` Parquet shards or tar streams
  are added post-v2.0, cache Parquet file footers once, permute row groups into fixed-row-count super-blocks, and apply
  stateless Feistel permutation per super-block so sequential I/O retains exact sharding and $O(1)$ `ReplayState`
  resume.
- **Optional Arrow IPC cache compression (LZ4/Zstd):** If post-v2.0 profiling identifies disk capacity bottlenecks on
  large audio or feature caches, add opt-in per-record LZ4/Zstd Arrow IPC compression alongside the uncompressed
  zero-copy default.
- **Manifest-indexed batched `sliding` acoustic `eval_views`:** Extend `sliding` evaluation views beyond the host
  helpers (`generate_eval_views`, `segment_waveform`, `make_eval_views(..., allow_sliding=True)`, and
  `SegmentWaveformTransform(..., allow_sliding=True)`) to static batched `PipelineBundle`s via a pre-shard window index
  table built from manifest sample counts with deterministic `row_id`/`view_id` mapping and `ReplayState` tracking.
- **Custom sparse/Pallas GPU/TPU kernels for `Equalize` or tiled vision ops:** RA/TA currently executes permanently on
  host CPU Pillow ([`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)); if
  post-v2.0 profiling on high-accelerator-to-CPU nodes identifies host CPU RA/TA as a bottleneck, custom sparse or
  Pallas device kernels for `Equalize` and affine warps can be evaluated as an opt-in device backend.
- **Multi-GPU hardware benchmark runs:** Extend the verified single-GPU Tesla T4 + CPU multi-host benchmark matrix in
  [`benchmarks/README.md`](../../benchmarks/README.md) with native multi-GPU hardware measurements.
- **Pure-Python WILDS CSV/archive adapter:** Replacing the `wilds` package wrapper for the four supported WILDS vision
  datasets (`camelyon17`, `fmow`, `iwildcam`, `rxrx1`) would remove the last optional runtime `torch` dependency even
  for WILDS users.
- **Free-threaded Python (3.13t/3.14t) evaluation:** Once `grain`, `pyarrow`, `jax`, and media wheels support no-GIL
  Python builds, in-process multi-threaded host execution may eliminate worker multiprocessing overhead for Python-heavy
  custom transforms as well.
- **New modality tasks (v2.x+):** Object detection (fixed-max boxes + validity masks), depth estimation, and sequence
  packing (NaViT-style host packing) fit directly into the `HostStage` -> `DeviceStage` contract.

______________________________________________________________________

## Detailed Implementation Plan

Implementation proceeds from the `v1.7.0` tag with no v1 maintenance branch. Every file touched across build/CI, `src/`,
`tests/`, `benchmarks/`, `examples/`, and `docs/` is enumerated below in vertical-slice order (Slice 0 through Slice 5),
and every slice keeps `uv run ty check src/` and the full `uv run pytest` suite passing.

- `EGM.md` files under `src/justdata/**/` are per-directory Elephant-Goldfish Model (EGM) architecture blueprints
  documenting each package's exported interface, invariants, side effects, and subdirectory boundaries.

### Stage 0 Pre-Implementation Validation Gates (Completed — Empirical Outcomes)

All four Stage 0 validation gates passed prior to Slice 0 and locked the v2.0.0 runtime choices below:

1. **Packaging, NixOS Wheel & Grain Worker Isolation Gate — Passed:**
   - Verified `grain>=0.2,<0.3`, `numpy`, `pyarrow`, `jax`, `loguru>=0.7.3`, `filelock>=3.20`, `threadpoolctl`,
     `pillow>=12.2.0`, `opencv-python-headless`, `soundfile>=0.12`, `soxr>=0.5`, optional `av`, and
     `array-record>=0.8.1; sys_platform != 'win32'` resolve cleanly under [`devenv.nix`](../../devenv.nix) and
     `uv@0.11.16` across Python 3.11–3.13 (including `[tool.uv] conflicts = [[{"extra": "golden"}, {"extra": "wilds"}]]`
     scoping `pytorch-cpu` to `[golden]`) with zero `tensorflow`, `torch`, or `torchcodec` transitive dependencies in
     base, `[vision]`, `[acoustic]`, or `[hf]`.
   - Confirmed `grain==0.2.19` (`grain._src.core.tree_lib`) unconditionally imports `jax.tree_util` inside spawned
     `mp_prefetch` workers before `worker_init_fn` executes; therefore
     [`assert_worker_isolation()`](../../src/justdata/core/engine.py) calls
     `os.environ.setdefault("JAX_PLATFORMS", "cpu")` plus `jax_config.update("jax_platforms", "cpu")` via
     `sys.modules.get("jax")` and verifies zero non-CPU XLA backends by reading `jax._src.xla_bridge._backends` (never
     the initializing `jax.extend.backend.backends()`).
1. **Hugging Face PyTorch-Free Audio Decode Gate — Passed:** Confirmed `datasets` `Audio(decode=False)` -> `soundfile`
   (WAV/FLAC/OGG) and optional `av` (MP4/M4A/AAC/WebM) execute inside spawned Grain workers with zero `torch` imports.
1. **Acoustic Golden Parity Gate — Passed:** Verified all 5 pure-JAX acoustic frontends (`jax.lax.Precision.HIGHEST`,
   host `np.float64` precomputed windows and mel filterbanks, AST static waveform buffer sizing,
   `waveform_length`-masked AST DC removal, and `valid_frames` zero-masking) pass **all 23 acoustic golden tests** (17
   frontend tests across `tests/acoustic/test_golden_{ast,ced,efficientat,panns,passt}_frontend.py` plus 6
   fixture-policy tests in
   [`tests/acoustic/test_golden_fixture_policy.py`](../../tests/acoustic/test_golden_fixture_policy.py)) against the
   unmodified external-oracle fixtures in `tests/acoustic/golden/`.
1. **Throughput & Pure-JAX vs. Host Pillow RA/TA Gate — Passed (Locked Pure-Pillow Host CPU RA/TA):**
   - Benchmarked **(a) unconditional loop-free dense 4-family pure-JAX RA/TA** (scatter-free 256-bin tiled equality-sum
     `Equalize`) against **(b) host CPU Pillow RA/TA** on Tesla T4 and TPU v5e1 (including
     `--xla_gpu_deterministic_ops=true`).
   - Unconditional 4-family pure-JAX RA/TA exceeded the `<= 3%` end-to-end training step-time gate on Tesla T4 and
     regressed TPU v5e1 throughput, whereas pure-Pillow host CPU RA/TA executed in parallel Grain workers at ~0%
     accelerator step overhead and ~3× v1.7.0 throughput.
   - **Decision locked permanently for v2.0.0:** `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` live
     exclusively on host CPU Pillow in
     [`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py) (zero OpenCV;
     `src/justdata/vision/device/auto_augment.py` was not created). Pointwise photometric transforms, DINOv2's dense
     2-pass separable `9×9` `GaussianBlur`, `ScaleUint8ToFloat32`, normalization, `RandomErasing`, `Mixup`/`CutMix`, and
     late `ExpandTargetIndexMapOp` remain on JAX device.

### Target Files to Create, Modify, or Delete

#### Retired v1 Files [Delete]

Slices 1–4 delete every v1.7.0 module below. Modules whose logic survives are `[Create]`d at their new `core/`, `jax/`,
`*/host/`, or `*/device/` paths in the slice that owns them; the rest are retired outright (`Non-Goals`):

- **Slice 1 (`src/justdata/core/`, [Delete]):** `_records.py`, `adapters.py`, `augmentations.py`,
  `config_resolution.py`, `execution.py`, `finalization.py`, `label_mixing.py`, `loader.py`, `presets.py`; tests:
  `tests/test_adapters.py`.
- **Slices 2–3 (`src/justdata/vision/`, [Delete]):** `colorspace.py`, `compositing.py`, `filters.py`, `geometry.py`,
  `horizon.py`, `poisson.py`, `sources.py`, `stages.py`, `transforms.py`, `utils.py`;
  `augmentations/{__init__,auto,color,composed,geometric,mixing,registry}.py`;
  `corruptions/{__init__,_conditions,atmosphere,blur,continuous,digital,exposure,lens,motion,noise,precipitation,registry,standard,water,weather}.py`;
  `encodings/{__init__,heatmaps,panoptic_targets,semantic_targets}.py`;
  `tasks/{__init__,classification,depth,panoptic,segmentation}.py`.
- **Slice 4 (`src/justdata/acoustic/` and `src/justdata/audio/`, [Delete]):** `_dcase.py`, `_manifests.py`,
  `_random.py`, `_signal.py`, `adapters.py`, `batching.py`, `channel.py`, `decoding.py`, `eval_views.py`, `filters.py`,
  `jax.py`, `labels.py`, `layouts.py`, `metadata.py`, `normalization.py`, `pipelines.py`, `postprocessing.py`,
  `preprocessing.py`, `registry.py`, `resampling.py`, `segment.py`, `sources.py`, `stages.py`, `tasks.py`;
  `augment/{__init__,_common,batch,configs,patchout,spectrogram,waveform}.py`;
  `compat/{__init__,ast,ced,efficientat,panns,passt}.py`;
  `corruptions/{__init__,codec,datasets,device,dynamics,filters,noise,registry,reverb,timefreq}.py`;
  `frontends/{__init__,ast,kaldi,log,mel,mfcc,pcen,stft}.py`; the `src/justdata/audio/__init__.py` v1 alias; tests:
  `tests/acoustic/test_audio_alias.py`.

#### Slice 0 — Build & Environment Setup

1. **[`pyproject.toml`](../../pyproject.toml) [Modify] and [`src/justdata/__init__.py`](../../src/justdata/__init__.py)
   [Modify]**
   - **Type / Scope:** Package metadata, dependency extras, dev dependency group, Ruff `TID251`, and `ty` config.
   - **Proposed Changes:**
     - **Version sync:** Set both [`pyproject.toml`](../../pyproject.toml) `version` and top-level
       [`src/justdata/__init__.py`](../../src/justdata/__init__.py) `__version__ = "2.0.0"` (preserving a top-level
       string literal compatible with `runpy.run_path` in
       [`tests/doctor/check_release_version.py`](../../tests/doctor/check_release_version.py)).
     - **Core dependencies:** `filelock>=3.20`, `grain>=0.2,<0.3`, `jax` (platform-neutral), `loguru>=0.7.3`, `numpy`,
       `pyarrow`, and `threadpoolctl`, with no `tensorflow`, `tensorflow-datasets`, `torch`, or `torchcodec`.
     - **Optional extras & dev dependencies:** `[vision] = ["pillow>=12.2.0", "opencv-python-headless"]`,
       `[acoustic] = ["soundfile>=0.12", "soxr>=0.5"]`, `[acoustic-ffmpeg] = ["av"]`, `[hf] = ["datasets>=4.5.0"]`,
       `[tfds] = ["tensorflow-datasets>=4.9.9", "array-record>=0.8.1; sys_platform != 'win32'"]`, `[wilds]`
       (`wilds>=2.0.0`, resolving standard PyPI `torch` wheels), and `[golden]` with exact oracle pins
       (`opencv-python-headless==5.0.0.93`, `torch==2.10.0`, `torchaudio==2.10.0`, `torchlibrosa==0.1.0`). Both
       `[project.optional-dependencies].dev` and `[dependency-groups].dev` (the latter also including
       `{ include-group = "lint" }`) are
       `["datasets>=4.5.0", "matplotlib>=3.10.8", "opencv-python-headless", "pillow>=12.2.0", "pytest>=9.0.2", "soundfile>=0.12", "soxr>=0.5"]`.
       `[tool.uv] conflicts = [[{"extra": "golden"}, {"extra": "wilds"}]]` scopes the `pytorch-cpu` index to `[golden]`
       through `[tool.uv.sources]` `torch = { index = "pytorch-cpu", extra = "golden" }` and
       `torchaudio = { index = "pytorch-cpu", extra = "golden" }`.
     - **Ruff `TID251` host import firewall:** Set `[tool.ruff.lint] select = ["E4", "E7", "E9", "F", "I", "TID251"]`
       (`I` is isort, configured by `[tool.ruff.lint.isort]` `force-sort-within-sections = true` and
       `combine-as-imports = true`, with `[tool.ruff] src = ["src", "tests", "benchmarks"]` so test and benchmark
       helpers sort as first-party), ban `"jax"`, `"jaxlib"`, and `"scipy"` in
       `[tool.ruff.lint.flake8-tidy-imports.banned-api]`, and configure `[tool.ruff.lint.per-file-ignores]` to exempt
       `"TID251"` only on `"src/justdata/jax/**"`, `"src/justdata/vision/device/**"`,
       `"src/justdata/acoustic/device/**"`, `"src/justdata/__init__.py"`, `"src/justdata/corruptions.py"`,
       `"src/justdata/vision/__init__.py"`, `"src/justdata/vision/minic.py"`, `"src/justdata/vision/eval_buckets.py"`,
       `"src/justdata/vision/pipelines.py"`, `"src/justdata/acoustic/__init__.py"`,
       `"src/justdata/acoustic/corruptions.py"`, `"src/justdata/acoustic/dcase2025.py"`,
       `"src/justdata/acoustic/stats.py"`, `"tests/**"`, `"benchmarks/**"`, and `"examples/**"`. (Because
       `per-file-ignores` suppresses `TID251` per file, root `TID251` stays dedicated to the host `jax`/`jaxlib`/`scipy`
       ban, while the unconditional `src/justdata/**`-wide `tensorflow`/`torch`/`torchcodec` static AST ban lives in
       [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py).)
     - **`ty` analysis config:** Set
       `[tool.ty.analysis] allowed-unresolved-imports = ["av", "array_record", "array_record.**", "datasets", "tensorflow_datasets", "wilds"]`
       with no `replace-imports-with-any` entries.
1. **[`uv.lock`](../../uv.lock) [Modify]**
   - **Type / Scope:** Dependency lockfile.
   - **Proposed Changes:** Regenerate via the pinned `uv@0.11.16 lock` procedure in [AGENTS.md](../../AGENTS.md)
     (preventing unrelated marker churn) after [`pyproject.toml`](../../pyproject.toml) updates.
1. **[`devenv.nix`](../../devenv.nix) [Verified unchanged], [`devenv.lock`](../../devenv.lock) [Verified unchanged],
   [`.gitlab-ci.yml`](../../.gitlab-ci.yml) [Verified unchanged in Slice 0], and [`.gitignore`](../../.gitignore)
   [Modify]**
   - **Type / Scope:** Nix/devenv development environment verification, CI `devenv` CLI alignment, and local ignore
     rules.
   - **Proposed Changes:** Verify existing `ffmpeg`, `zlib`, `stdenv.cc.cc`, and `libuv` in
     [`devenv.nix`](../../devenv.nix) satisfy `soundfile`, `soxr`, and `av` wheels without modifying
     [`devenv.nix`](../../devenv.nix), [`devenv.lock`](../../devenv.lock), or [`.gitlab-ci.yml`](../../.gitlab-ci.yml)
     (if [`devenv.lock`](../../devenv.lock) is later updated, keep the `nix profile install` `devenv` commit SHA in
     [`.gitlab-ci.yml`](../../.gitlab-ci.yml) aligned per [AGENTS.md](../../AGENTS.md) to prevent CI Nix store lock
     hangs). Update [`.gitignore`](../../.gitignore) to ignore generated drift reports.
1. **Slice 0 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && sh tests/doctor/test_lint.sh && uv run pytest`.

#### Slice 1 — Modality-Neutral Core (`src/justdata/core/`) and Pure-JAX Runtime (`src/justdata/jax/`)

1. **[`src/justdata/__init__.py`](../../src/justdata/__init__.py) [Modify]**
   - **Type / Scope:** Top-level package entrypoints (PEP 562 lazy `__getattr__`).
   - **Proposed Changes:** Lazily expose `admit_inventory`, `open_inventory` (from
     [`justdata.core.inventory`](../../src/justdata/core/inventory.py)), `load`, `load_inventory`, `load_replay_epoch`,
     `compute_feature_stats`, `PipelineBundle`, `ReplayEpoch`, and `create_corruption_datasets` without pulling `jax`
     into spawned host workers.
1. **[`src/justdata/core/protocols.py`](../../src/justdata/core/protocols.py) [Create]**
   - **Type / Scope:** Modality-neutral core typing contracts (JAX-, `scipy`-, and `grain`-free).
   - **Proposed Changes:**
     - Define `RecordSource` (`__len__`, `__getitem__`, `source_digest() -> str`,
       `get_record_metadata(index) -> Mapping[str, Any]`).
     - Define Grain-independent `HostTransform` (picklable frozen callable `__call__(self, sample, rng) -> sample` with
       `is_stochastic: bool`), `DeviceOp` (pure batch-level callable declaring `scope: OpScope`, `is_stochastic: bool`,
       and optional `cutpoint: str | None`), and JAX-free `DeviceTransform` (`__call__(self, batch, key=None) -> batch`,
       `is_stochastic: bool`, implemented by `justdata.jax.stages.DeviceStage`).
     - Define frozen `ArraySpec(shape: tuple[int | None, ...], dtype: str)` (exporting `CANONICAL_ARRAY_DTYPES` for the
       11 canonical NumPy dtype names `bool`, `uint8`, `uint16`, `int16`, `int32`, `int64`, `float16`, `float32`,
       `float64`, `complex64`, `complex128`, plus `ALLOWED_ARRAY_DTYPES` adding `"string"` restricted to scalar
       `shape=()` metadata leaves) and `BatchSchema(fields: Mapping[str, ArraySpec | "BatchSchema"])` with `to_leaves()`
       and `from_leaves()` over sorted dictionary keys.
     - Define the runtime `Literal` aliases shared by core, `justdata.jax`, and both modalities: `MixingScope`
       (`"per_device"`, `"global"`), `LabelMixMode` (`"single_label"`, `"multi_label"`, `"event_frames"`),
       `ResolvedCutpoint` (`"host_preprocessed"`, `"host_ready"`, `"device_frontend"`), `PipelineMode` (`"train"`,
       `"eval"`), and `OpScope` (`"per_sample"`, `"per_batch"`); `justdata.jax.mixing` re-exports `MixingScope` and
       `LabelMixMode`, `justdata.core.cache` re-exports `ResolvedCutpoint`, and `justdata.core.specs` uses `MixingScope`
       and `PipelineMode` without re-exporting them. A repository-wide test in
       [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py) rejects any second alias, inline
       `Literal[...]`, or string set/tuple that repeats an alias's values, and any un-aliased `Literal[...]` value set
       (two or more members) that appears more than once as an inline `Literal[...]` or string set/tuple; code uses the
       alias or `typing.get_args(alias)`, deriving subsets such as host-only cutpoints from the alias.
1. **[`src/justdata/core/registry.py`](../../src/justdata/core/registry.py) [Modify]**
   - **Type / Scope:** Core exact-key extension registries (JAX-free).
   - **Proposed Changes:** Add a thread-safe, duplicate-rejecting generic `Registry[T]` (and `qualified_name` helper)
     for exact-key lookups and explicit aliases (`register`, `register_alias`, `resolve_name`, `get`, `has`, `list`,
     `aliases`, `items`), instantiating `PRESET_REGISTRY: Registry[PipelineSpec]`,
     `DATASET_REGISTRY: Registry[DatasetInfo]` (frozen
     `DatasetInfo(name: str, modality: Modality, task_type: str, default_preset: str)`, with
     `Modality = Literal["vision", "acoustic"]` defined in this module), and plain `Registry[Any]` modality corruption
     registries (`VISION_CORRUPTION_REGISTRY`, `ACOUSTIC_CORRUPTION_REGISTRY`, `CORRUPTION_REGISTRIES`,
     `get_corruption_registry`; descriptor versioning lives in the modality corruption registries).
1. **[`src/justdata/core/specs.py`](../../src/justdata/core/specs.py) [Create]**
   - **Type / Scope:** JAX-free declarative specs, `TopologySpec`, `LoaderOptions`, `HostStage`, and `PipelinePlan`.
   - **Proposed Changes:**
     - `_SerializableConfig`: Promote from [`src/justdata/acoustic/configs.py`](../../src/justdata/acoustic/configs.py),
       exposing `to_dict`, `to_json`, `from_dict`, `from_json`, `replace`, `hash` (16-char SHA-256 prefix), and
       `validate`, backed by `justdata.core.executed_config.canonical_config_json`.
     - `PipelineSpec(_SerializableConfig, ABC)`: Define classmethod `from_preset(cls, name: str) -> Self` (looking up
       `PRESET_REGISTRY.get(name)` and raising `TypeError` when `not isinstance(preset, cls)`),
       `replace(self, **changes) -> Self`, `preset_hash(self) -> str` (SHA-256 hex digest of
       `"justdata.preset.v2:" + canonical_config_json(self.to_dict())`), `backend_versions(self) -> dict[str, str]`, and
       abstract
       `compile(self, mode: PipelineMode, *, start_cutpoint: str | None = None, mixing_scope: MixingScope = "per_device", data_shards: int = 1) -> PipelinePlan`.
     - `TopologySpec`: Define frozen dataclass
       `TopologySpec(process_index=0, process_count=1, local_device_count=1, data_shards=None, dp_process_index=None, dp_process_count=None)`
       with derived properties
       `effective_data_shards = (process_count * local_device_count) if data_shards is None else data_shards`,
       `effective_dp_process_index = process_index if dp_process_index is None else dp_process_index`,
       `effective_dp_process_count = process_count if dp_process_count is None else dp_process_count`, and
       `local_data_shards = effective_data_shards // effective_dp_process_count`, plus methods
       `validate_global_batch_size(global_batch_size)`, `host_batch_size(global_batch_size)`, and
       `local_batch_size(global_batch_size)`. Enforce strict non-bool integer validation alongside
       `0 <= process_index < process_count`, `process_count >= 1`, `local_device_count >= 1`, `dp_process_index >= 0`,
       `dp_process_count >= 1`, `effective_data_shards >= 1`,
       `0 <= effective_dp_process_index < effective_dp_process_count <= process_count`, and
       `effective_data_shards % effective_dp_process_count == 0` (so `data_shards=0` raises `ValueError`).
     - `LoaderOptions`: Define frozen `LoaderOptions` with required `global_batch_size: int`, explicit defaults for
       `mode="train"`, `seed=0`, `view=0`, `num_workers=4`, `per_worker_buffer_size=2`, `intra_op_threads=None`,
       `drop_remainder=None`, `mixing_scope="per_device"`, and `metadata_mode="numeric_only"`, and the
       `effective_drop_remainder` property.
     - `HostStage` & `PipelinePlan`: Define `HostStage(preprocess=(), augment=(), op_index_offset=0)` (with
       `is_preprocess_stochastic`, `is_augment_stochastic`, and `is_stochastic` properties) and
       `PipelinePlan(host: HostStage, device: DeviceTransform, host_schema: BatchSchema, device_schema: BatchSchema, num_repeats: int = 1, supported_cutpoints: tuple[str, ...] = ("host_preprocessed", "host_ready"), view_descriptors: tuple[Mapping[str, Any], ...] = (), layout: str | None = None)`.
1. **[`src/justdata/core/engine.py`](../../src/justdata/core/engine.py) [Create]**
   - **Type / Scope:** Internal Grain execution facade (sole module importing `grain`; JAX- and `scipy`-free).
   - **Proposed Changes:**
     - **Grain pipeline & selective `SharedMemoryArray`:** Wrap Grain `MapDataset`, a single
       `.map(_SlotMapAdapter(slot_fn))` executing stateless $O(1)$-memory 4-round Feistel index mapping
       (`grain.experimental.index_shuffle` on `perm_pos = u // R` in `mode="train"`, skipped in `mode="eval"`,
       `_FEISTEL_ROUNDS = 4`, seeded from `SHA-256("justdata.feistel.v2:<run_seed>:<epoch>:<view>")`) and
       `HostTransform` execution, worker-side batching with dynamic-dim sentinel reconciliation
       (`_batch_samples_with_sentinel_reconciliation` + `_build_sentinel_metadata_template`), `_PostBatchTransform`
       (attaching rank-0 `epoch`/`view`/`batch_index` and ensuring C-contiguity on `>= 64 KiB` arrays),
       `.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))`,
       `grain.experimental.WithOptionsIterDataset(..., grain.experimental.DatasetOptions(min_shm_size=65_536))`, and
       `.mp_prefetch()`. Selective SHM caps shared-memory file descriptors to 2–6 per batch; `_unwrap_shm_tree` unwraps
       and unlinks handles in `HostBatchIterator.__next__`, and `_finalize_raw_iterator` drains Grain private internals
       (`_prefetch_ds_iter`, `_buffer`, `_executor`, `_iterators_in_use`, `_exhausted_iterators`,
       `_maybe_nonnative_parent`, `SharedMemoryArray._del_thread_pool`) on `.close()` / early abort.
     - **Indexing, Repeated Augmentation, sentinel tail padding & sharding:** Implement `ConcatRecordSource` (with
       `split_names`, `locate`, and `split_for_index` mapping a global index to its member source and split),
       `IndexedRecordSource`, and block-interleaved global-batch sharding with `G = global_batch_size`,
       `D = effective_data_shards`, `P_dp = effective_dp_process_count`, `B_local = G // D`, `local_shards = D // P_dp`,
       and `host_batch_size = G // P_dp`. For global batch `b` and host-local slot `s in [0, host_batch_size)`, compute
       `local_d = s // B_local`, `i = s % B_local`, and `d = effective_dp_process_index * local_shards + local_d`. Set
       `u = b * G + d * B_local + i` when `R == 1` (preserving exact ordered rows across all `D`) and
       `u = b * G + i * D + d` when `R > 1` (placing consecutive repeats across distinct shards when `D >= R`). Emit
       sentinel `-1` if `u >= N` under `drop_remainder=False`; otherwise compute `perm_pos = u // R` and
       `repetition_index = u % R`, with `global_record_index = perm_pos` in `mode="eval"` (`not self._shuffle`) and
       `global_record_index = index_shuffle(index=perm_pos, max_index=N - 1, ...)` in `mode="train"`. Handle `N == 0`
       (`global_batches = 0`, empty iterator) and `N == 1` (returning `0`). Short-circuit sentinel `-1` slots around
       `RecordSource.__getitem__` and `HostStage`, constructing zeroed per-sample rows from `PipelinePlan.host_schema`
       over batched leaves (`len(spec.shape) >= 1` using `spec.shape[1:]`, skipping rank-0 `len(spec.shape) == 0`
       batch-level scalars and overriding `padding_mask=np.bool_(False)`, `global_record_index=np.int64(-1)`, and
       `supervision_valid=np.bool_(False)` when present), reconciling dynamic `None` dimensions against valid rows in
       the batch.
     - **PRNG coordinates & host RNG:** Attach rank-0 scalars `epoch: int32[]`, `view: int32[]`, and
       `batch_index: int64[]` after `.batch(host_batch_size)` alongside batched
       `global_record_index: int64[host_batch_size]`. Derive `row_id` via `_derive_row_id` (`row_id` /
       `(dataset, split, clip_id)` / `example_id` / `global_record_index`), emit `row_id`/`view_id` under
       `metadata_mode="numeric_only"` whenever non-empty record metadata exists (omitting `batch["metadata"]` only when
       raw metadata is absent/`{}`, `host_schema` declares no numeric `metadata.*` leaves, and no sidecar is attached),
       and derive per-record host RNG via `make_host_rng`
       (`np.random.Generator(np.random.PCG64(np.random.SeedSequence([run_seed, epoch, view, global_record_index, repetition_index, op_index])))`,
       incrementing `op_index` strictly on `op.is_stochastic == True` transforms).
     - **Worker isolation & per-OS-thread clamping:** In `_WorkerInitFn` and post-unpickle `__setstate__`, call
       `assert_worker_isolation()` (asserting `"justdata.jax"`, `"justdata.vision.device"`, and
       `"justdata.acoustic.device"` are absent from `sys.modules`, calling
       `os.environ.setdefault("JAX_PLATFORMS", "cpu")` plus `jax_config.update("jax_platforms", "cpu")` via
       `sys.modules.get("jax")`, and reading `jax._src.xla_bridge._backends` without calling the initializing
       `jax.extend.backend.backends()`). Compute `cpu_budget = len(os.sched_getaffinity(0))` (falling back to
       `os.cpu_count() or 1`) and
       `intra = compute_worker_intra_op_threads(num_workers, loader_options.intra_op_threads)` (validating `>= 1`),
       clamping optional `cv2.setNumThreads(intra)` *before* `threadpoolctl.threadpool_limits(limits=intra)` (retaining
       limiter handles for GNU OpenMP `libgomp` TLS), `pyarrow.set_cpu_count(intra)`, and
       `pyarrow.set_io_thread_count(1)` without mutating main-process `os.environ`.
     - **Lifecycle, canonical streaming & diagnostics:** Enforce `check_dev_shm_preflight` on Linux before spawning
       workers in both `build_host_iterator` and `iter_canonical_records` (accepting optional
       `estimated_shm_record_bytes: int | None = None` and estimating large `>= 64 KiB` leaves from sample 0 when
       `None`), invoke the injected `trace_span` callback (`"justdata.host.next"`), attach structured picklable
       `HostWorkerError` direct attributes (`.source`, `.split`, `.record_id`, `.path`, `.worker_pid`, `.stage`) and
       `.attribution`, export public helpers in `engine.__all__` (`ConcatRecordSource`, `HostBatchIterator`,
       `HostWorkerError`, `IndexedRecordSource`, `SHM_MIN_NBYTES`, `assert_worker_isolation`, `build_host_iterator`,
       `check_dev_shm_preflight`, `compute_epoch_cardinality`, `compute_worker_intra_op_threads`,
       `estimate_shm_batch_bytes`, `iter_canonical_records`, `make_host_rng`), and return context-managed
       `HostBatchIterator` with `.close()` and `weakref.finalize`.
1. **[`src/justdata/core/_storage.py`](../../src/justdata/core/_storage.py) [Create]**
   - **Type / Scope:** Internal Arrow IPC v2 reader/writer and manifest verification (JAX-free).
   - **Proposed Changes:**
     - **Partitioning & wire schema:** Write `sample.get("metadata", {})` scalar leaves (`SUPPORTED_METADATA_DTYPES`:
       `string`, `bool`, integer excluding `uint64`, float) into single-RecordBatch uncompressed `metadata.arrow` (using
       synthetic `"__meta_0"`, `"__meta_1"`, ... IDs for nested metadata paths and preserving `example_id: large_utf8`)
       for vectorized PyArrow `pre_filter` scans and `get_record_metadata(idx)` joins. Store all non-`metadata` leaves
       (`SUPPORTED_ARRAY_DTYPES` adding `"int8"`, `"uint32"`, `"uint64"` beyond `ArraySpec`'s 11 canonical dtypes) in
       uncompressed `records.arrow` (`DEFAULT_RECORD_BATCH_SIZE = 256`) under positional column names `"col_0"`,
       `"col_1"`, ... with Arrow schema `pa.struct([("data", pa.large_binary()), ("shape", pa.list_(pa.int64()))])`
       holding C-contiguous little-endian raw ndarray bytes
       (`np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()`). Export all 27 public
       symbols: constants (`CACHE_SCHEMA_V2`, `INVENTORY_SCHEMA_V2`, `VALID_SCHEMAS_V2`, `V1_SCHEMAS`, `MANIFEST_FILE`,
       `METADATA_FILE`, `RECORDS_FILE`, `LEGACY_RECORDS_FILE`, `DEFAULT_RECORD_BATCH_SIZE`, `SUPPORTED_ARRAY_DTYPES`,
       `SUPPORTED_METADATA_DTYPES`), `StorageError` (with `.code`, `.message`, `.path`, `.details` across 8 codes:
       `concurrent_build`, `corrupt_artifact`, `invalid_path`, `invalid_schema`, `missing_artifact`, `quota_exceeded`,
       `snapshot_exists`, `unsupported_v1_format`), `ColumnSpec`, `MetadataColumnSpec`, `StoreManifest`,
       `StagedRecordsSummary` (with `total_bytes`), `ArrowRecordWriter` (`write`, `write_many`, `finish_records`,
       `write_extra_json`, `commit`, `abort`, `close`, and the `staging_dir`, `estimated_records_bytes`,
       `estimated_metadata_bytes`, and `estimated_total_bytes` properties), `ArrowRecordStore` (with fork-PID reset,
       single-RecordBatch caching, `open`, the `path`, `manifest`, `manifest_dict`, `mmap`, `schema`, `fingerprint`,
       `count`, `columns`, and `metadata_columns` properties, and `manifest_sha256`, `source_digest`,
       `read_metadata_batch`, `read_metadata_table`, `get_metadata_column`, and `get_record_metadata`), and helpers
       (`canonical_json_bytes`, `detect_v1_artifact`, `extract_specs_from_schema`, `file_sha256`, `metadata_arrow_type`,
       `record_column_arrow_type`, `open_store`, `verify_store`, `write_arrow_store`).
     - **Manifest & on-disk files:** Write `manifest.json` with keys `schema` (`"justdata.inventory.v2"` or
       `"justdata.cache.v2"`), `count`, `records_bytes`, `records_sha256`, `metadata_bytes`, `metadata_sha256`,
       `fingerprint`, `metadata_columns`, and `columns`
       (`[{"id": "col_0", "path": list[str], "dtype": str, "shape": list[int | None]}]`), avoiding delimiter collisions
       on nested PyTree keys. On-disk files are `manifest.json`, `metadata.arrow`, and `records.arrow` (plus
       `report.json` for `justdata.inventory.v2`).
     - **Mmap, atomic publish & v1 rejection:** Open via lazy per-worker `pyarrow.memory_map`
       (`ArrowRecordStore.__getstate__` pickles 3-tuple `(path, manifest, mmap)`). Forbid in-place mutation by building
       in sibling temporary directory `path.with_name(f".{path.name}.tmp.{pid}")` under non-blocking
       `FileLock(f"{path}.lock", timeout=0)` + `os.replace(staging, path)` (or two-step backup rename
       `os.replace(path, backup)` -> `os.replace(staging, path)` with rollback when replacing an existing directory at
       `reject_if_exists=False`). Verify once in the main process (full byte-size + SHA-256 on `open_inventory` and
       `inspect_cache`; $O(1)$ manifest/size/footer check on `CachePolicy` open). On v1 `records.tfrecord` snapshots,
       raise `CacheError(code="unsupported_v1_format")` or `InventoryLoadError`
       (`issue["code"] == "unsupported_v1_format"`), while diagnostic `inspect_cache` returns
       `{"state": "unsupported_v1_format", "path": os.fspath(root)}` without raising.
1. **[`src/justdata/core/executed_config.py`](../../src/justdata/core/executed_config.py) [Modify]**
   - **Type / Scope:** Canonical configuration JSON serializer and execution snapshot (JAX-free).
   - **Proposed Changes:** Reuse `canonical_config_json` across `_SerializableConfig` and `ExecutedConfig` (other
     digests keep their own encoders: vision `CorruptionDescriptor.to_json` and `corruption_stack_identity` call
     `json.dumps(sort_keys=True, separators=(",", ":"))` for the corruption `identity` SHA-256,
     `_storage.canonical_json_bytes` encodes `AdmittedInventory.source_digest`, and `MetadataSidecar.view_key` /
     `digest` call `json.dumps` directly); export `build_executed_config_v2` and
     `ExecutedConfig.{from_dict, from_v2, to_dict, to_json, to_bytes, sha256}` (permanently retaining
     `ExecutedConfig.from_dict` in v2.0.0 as the constructor invoked by `build_executed_config_v2`). Produce the
     canonical v2 payload schema: `schema_version: 2`, `pipeline: {"spec_type", "preset_hash", "spec"}`, `source`,
     `pre_filter` (`None` or `{"filter", "digest"}`), `loader_options` (including `effective_drop_remainder`),
     `topology` (including `effective_data_shards`, `effective_dp_process_index`, `effective_dp_process_count`),
     `mixing_scope`, `backend_versions`, plus optional `cache`, `sidecar`, `replay`, `host_schema`, and `device_schema`
     keys when present.
1. **[`src/justdata/core/replay.py`](../../src/justdata/core/replay.py) [Modify]**
   - **Type / Scope:** Modality-neutral committed-batch replay state (JAX-free).
   - **Proposed Changes:**
     - Bump schema to `REPLAY_SCHEMA_V2 = "justdata.replay.v2"` and define `ReplayEpoch` exclusively in
       [`justdata.jax.loader`](../../src/justdata/jax/loader.py) (not in `core`).
     - Check `value.get("schema") == "justdata.replay.v1"` **before** key-set validation in `ReplayState.from_dict`,
       raising
       `ReplayError("incompatible_replay", "unsupported_v1_format", "v1 replay state is not supported in v2.0.")`.
     - Canonicalize `source_digest` via exported `canonical_source_digest` as a 64-char lowercase SHA-256 hex digest of
       `canonical_config_json({"source": source.source_digest(), "pre_filter": pre_filter_digest})`.
     - Replace hardcoded framework/media fields with `backend_versions: Mapping[str, str]` (collected via
       `collect_backend_versions`, including `"pyarrow"` alongside `"python"`, `"grain"`, `"numpy"`, `"jax"`,
       `"justdata"`) coerced in `__post_init__` to `MappingProxyType(dict(sorted(backend_versions.items())))`
       (serialized as a sorted JSON object in `to_dict()`), add `mixing_scope`, `data_shards`, and
       `validate_compatible()`, and validate exact equality on all fields except `next_batch`
       (`ReplayError("incompatible_replay", "state_mismatch", ...)`, plus `"schema"`, `"state_format"`, and
       `"batch_position"` error reasons; `"epoch_mismatch"` is raised in `PipelineBundle._resolve_epoch` in
       [`src/justdata/jax/loader.py`](../../src/justdata/jax/loader.py)).
     - Retain `ReplayError`, `with_next_batch`, `to_json`, `from_json`, and pure-NumPy
       `count_real_examples(batch) -> int` (`int(np.asarray(batch["padding_mask"], dtype=np.bool_).sum())`).
1. **[`src/justdata/core/metadata.py`](../../src/justdata/core/metadata.py) [Modify]**
   - **Type / Scope:** Metadata projection and main-process sidecars (JAX-free).
   - **Proposed Changes:**
     - Update
       `MetadataSidecar.__init__(self, *, path: str | os.PathLike[str] | None = None, policy: SidecarPolicy = "resume", immutable: bool = False)`
       (`SidecarPolicy = Literal["resume", "create", "overwrite"]`, also used by `write_jsonl`; `immutable=True` locked
       after `from_metadata` and `from_inventory` finish populating, rejecting direct
       `add()`/`add_view()`/`add_view_metadata()` mutation with `ValueError`; zero-arg `MetadataSidecar()` remains
       valid; immutable verification compares full in-memory `identities[row_id]` and `view_records[(row_id, view_id)]`
       dicts directly while using per-key subset matching on `records[row_id]` so extra provenance fields such as
       `"source_record"` from `from_inventory()` pass verification; `_TRANSPORT_FIELDS` rejects reserved
       `row_id`/`row_fingerprint`/`view_id`/`view_fingerprint` input keys, and any non-empty
       `view_metadata`/`view_descriptors` dict hashes via `view_key` into `view_records`). Export `python_value`,
       `get_metadata_value`, `json_value`, and `validate_sidecar_usage` alongside
       `MetadataSidecar.{record_metadata, flush, close, read_jsonl, digest}` and
       `write_jsonl(path, *, policy="resume")`. Under `"resume"`, load existing JSONL records at construction
       (`"create"` raises `FileExistsError` if `path` exists; `"overwrite"` starts empty).
     - Preserve `metadata_mode="numeric_only"` string stripping (`row_id: int64`, `view_id: int64`, `stable_int64_hash`
       computing SHA-256 first 8 bytes masked with `(1 << 63) - 1`), support `"full"` on `iter_host` only (`ValueError`
       on `iter_device`/`iter_ready`), and raise `ValueError` via `validate_sidecar_usage` if a sidecar is supplied with
       `metadata_mode != "numeric_only"` or if any mutable sidecar (`not sidecar.immutable`, including `path=None`) is
       used when `topology.process_count > 1`.
     - Buffer incremental updates in main-process RAM and flush atomically (`temporary file + os.fsync + os.replace`
       plus parent `O_DIRECTORY` `os.fsync`) on normal exhaustion or explicit `.close()`, skipping disk flush when
       exiting a `with` block via an unhandled exception. Update `MetadataSidecar.from_inventory(admitted)` to read
       `metadata.arrow` directly for v2 `AdmittedInventory` without decoding `records.arrow`.
1. **[`src/justdata/core/filters.py`](../../src/justdata/core/filters.py) [Modify],
   [`src/justdata/core/sources.py`](../../src/justdata/core/sources.py) [Modify], and
   [`src/justdata/core/stats.py`](../../src/justdata/core/stats.py) [Modify]**
   - **Type / Scope:** Serializable pre-index metadata filters, longest-prefix URI source resolver, and `np.float64`
     Welford statistics (JAX-free).
   - **Proposed Changes:**
     - [`justdata.core.filters`](../../src/justdata/core/filters.py): Define
       `MetadataFilter(name: str, version: str, predicate: Callable[[Mapping[str, Any]], bool] | None = None, criteria: Mapping[str, Any] | None = None, children: tuple[MetadataFilter, ...] = ())`
       with `__and__`, `matches`, `to_dict()` (wire format with `kind` in `{"and", "predicate", "criteria"}`),
       `select_indices(source: RecordSource) -> np.ndarray`, `digest_for_indices`, `select_with_digest`, `digest`, and
       `validate_metadata_filter` (running vectorized PyArrow columnar scans over `metadata.arrow` on
       `ArrowRecordStore`/`AdmittedInventory` without opening `records.arrow`, falling back to `get_record_metadata(i)`
       for arbitrary sources, nested mapping criteria, or custom predicates; hashing
       `(to_dict(), selected_indices_sha256)` and rejecting anonymous callables with `TypeError`). Define
       `filter_by_metadata(**criteria: Any) -> MetadataFilter` (equality and `<key>_in` membership predicates, sorting
       `set`/`frozenset` values canonically via `canonical_config_json`) and
       `groupby_metadata(source: RecordSource, keys: str | Sequence[str]) -> dict[Any, MetadataFilter]` (accelerated via
       columnar PyArrow `_groupby_metadata_arrow` over `metadata.arrow`) returning per-group `MetadataFilter`s usable
       directly as `pre_filter=` in `load(...)`.
     - [`justdata.core.sources`](../../src/justdata/core/sources.py): Retain
       `source_cache_dir(data_dir, *parts) -> Path`, `list_source_prefixes`, and longest-prefix URI resolution; define
       the `SourceLoader` protocol
       `(dataset_name: str, splits: Sequence[str], *, data_dir: str | os.PathLike[str] | None = None) -> list[RecordSource]`
       with `register_source_loader` / `get_source_loader` (unprefixed URI strings raise `ValueError`).
     - [`justdata.core.stats`](../../src/justdata/core/stats.py): Export pure-NumPy `np.float64` `WelfordAccumulator`
       (with `merge()`) and `accumulate_batch_stats` / `resolve_batch_axes` supporting layouts `"bt"`, `"btc"`, `"btf"`,
       `"bft"`, `"bcft"`, `"btfc"`, `"bhwc"`, `"bchw"` (plus named axes `"batch"`, `"height"`, `"width"`, `"time"`,
       `"frequency"`/`"freq"`, `"channel"`, requiring explicit `"bhwc"`/`"bchw"` layout for `"height"`/`"width"` while
       providing `layout=None` fallbacks for `"time"`, `"frequency"`, and `"channel"`) over rank-preserving `[N_g, ...]`
       valid-row batch arrays returning
       `{"mean": np.asarray(mean, dtype=np.float32), "std": np.asarray(np.sqrt(variance), dtype=np.float32), "count": int, "axes": axes, "feature_key": feature_key}`
       with no `batch_transform` callback.
1. **[`src/justdata/core/inventory.py`](../../src/justdata/core/inventory.py) [Modify] and
   [`src/justdata/core/cache.py`](../../src/justdata/core/cache.py) [Modify]**
   - **Type / Scope:** Strict offline inventories and eager auto-gated stage-typed disk caches (JAX-free).
   - **Proposed Changes:**
     - [`justdata.core.inventory`](../../src/justdata/core/inventory.py): Implement
       `admit_inventory(sources: Mapping[str, InventorySource], splits_info: Mapping[str, Sequence[str]], *, inventory_id: str, snapshot_dir: str | os.PathLike[str], output_signature: Mapping[str, Any] | BatchSchema, selection: InventoryFilter | Sequence[InventoryFilter] | None = None) -> AdmittedInventory`,
       `open_inventory(snapshot_dir, *, mmap=True, verify_sha256=True) -> AdmittedInventory` (verifying `report.json`
       SHA-256 via `"snapshot_digest_mismatch"` and `metadata.arrow` `example_id` ordering), and the module function
       `manifest_digest(admitted: AdmittedInventory) -> str` (the `file_sha256` of `manifest.json`'s bytes, distinct
       from `AdmittedInventory.source_digest()`, which hashes `canonical_json_bytes(manifest)`), onto
       [`justdata.core._storage`](../../src/justdata/core/_storage.py), preserving `InventoryAsset`, `InventoryRecord`,
       `InventorySource` (narrowing `adapter` to `Callable[[dict], dict] | None` and adding an optional post-adapter
       `validate: Callable[[dict], None] | None` callback that raises on invalid records), `InventoryLoadError` (17
       structured `.issue["code"]` values), multi-source `splits_info` ordering, `inventory_id` validation,
       `missing_source`/`missing_split`/`invalid_splits` preflight checks, pre-publish
       `InventoryLoadError(issue["code"] == "snapshot_exists")` rejection if `snapshot_dir` already exists before atomic
       `os.replace`, `metadata.example_id: ArraySpec((), "string")` injection, and SHA-256 verification. Define
       `InventoryFilter(name: str, version: str, predicate: Callable[[dict[str, Any]], bool])`
       (`to_dict() -> {"name": name, "version": version}`), evaluate normalized `selection` filters in order with
       short-circuit exclusion, and record `"selection"`, per-filter `"excluded_counts"`, and per-record `"excluded"`
       (`source`, `split`, `record_id`, `excluded_by`) in `report.json`. Define
       `AdmittedInventory(path: Path, report: dict[str, Any], manifest: dict[str, Any], schema: BatchSchema, mmap: bool = True)`
       implementing `RecordSource` plus context manager `.close()`/`__enter__`/`__exit__` and 5-tuple `__getstate__`
       `(path, report, manifest, schema.to_dict(), mmap)`.
     - [`justdata.core.cache`](../../src/justdata/core/cache.py): Implement eager-only
       `CachePolicy(path: Path | str, *, cutpoint="auto", max_bytes, max_examples, mmap=True, allow_stochastic_freeze=False)`,
       `CacheCutpoint`, `ResolvedCutpoint`, `CacheError` (`"unsupported_v1_format"`, `"stochastic_upstream"`,
       `"incompatible"`, `"quota_exceeded"`, `"concurrent_multihost_build"`, `"invalid_cutpoint"`, `"invalid_path"`,
       `"corrupt"`), `materialize_host_cache` (validating `froze_stochastic: bool = False` and passing schema-derived
       `estimated_shm_record_bytes` to `iter_canonical_records` only for `resolved_cutpoint == "host_ready"` with fully
       concrete inner leaf shapes, passing `None` for `"host_preprocessed"` or any dynamic inner dimension so
       [`engine.py`](../../src/justdata/core/engine.py) falls back to sample-0 estimation), `resolve_cache_cutpoint`,
       `describe_upstream_host_plan(plan, resolved_cutpoint, *, device_ops=())` (the single builder of the
       `upstream_stage_plan_json` that `load()` fingerprints; `"device_frontend"` requires `device_ops`, the
       `DeviceStage.prefix_through("device_frontend").ops` that JAX-free core cannot slice itself, and other cutpoints
       reject them), `compute_cache_fingerprint`, `open_cached_store`, and `inspect_cache` (full SHA-256 verification
       returning `"missing"`, `"incomplete"`, `"complete"`, `"corrupt"`, or `"unsupported_v1_format"`) onto
       [`justdata.core._storage`](../../src/justdata/core/_storage.py), supporting `"host_preprocessed"`,
       `"host_ready"`, and `"device_frontend"` with no `batch_transform` callback. Write `manifest.json`,
       `metadata.arrow`, and `records.arrow` directly inside `path` (raising `CacheError(code="incompatible", ...)` if
       `path` holds a completed v2 cache with a different fingerprint, and re-checking `max_examples`/`max_bytes` on
       cache hits). Hash `"schema": "justdata.cache.v2"`, `"cutpoint"` (when supplied; `load()` passes
       `resolved_cutpoint`), `"source_digest"`, `"pre_filter_digest"`, `"upstream_stage_plan_json"`, and
       `"upstream_backend_versions"` (excluding `"jax"` for host-only cutpoints), plus
       `"stochastic_freeze": {"run_seed": run_seed, "epoch": 0, "view": view}` when `allow_stochastic_freeze=True`
       freezes stochastic ops. Raise `CacheError(code="stochastic_upstream")`, `CacheError(code="quota_exceeded")`, or
       `CacheError(code="concurrent_multihost_build")` under non-blocking `FileLock(f"{path}.lock", timeout=0)` on lock
       contention (both multi-host and single-host, with tailored messages).
1. **[`src/justdata/core/__init__.py`](../../src/justdata/core/__init__.py) [Modify]**
   - **Type / Scope:** JAX-free core exports (with PEP 562 lazy `__getattr__` for the 11 Arrow-backed `cache` /
     `inventory` exports).
   - **Proposed Changes:** Export `ArraySpec`, `BatchSchema`, `RecordSource`, `HostTransform`, `DeviceOp`,
     `DeviceTransform`, `_SerializableConfig`, `PipelineSpec`, `TopologySpec`, `LoaderOptions`, `HostStage`,
     `PipelinePlan`, `Registry`, `DatasetInfo`, `PRESET_REGISTRY`, `DATASET_REGISTRY`, `VISION_CORRUPTION_REGISTRY`,
     `ACOUSTIC_CORRUPTION_REGISTRY`, `CORRUPTION_REGISTRIES`, `get_corruption_registry`, `MetadataFilter`,
     `apply_metadata_mode`, `numeric_metadata`, `WelfordAccumulator`, `accumulate_batch_stats`, `source_cache_dir`,
     `CacheError`, `CachePolicy`, `inspect_cache`, `AdmittedInventory`, `InventoryAsset`, `InventoryFilter`,
     `InventoryLoadError`, `InventoryRecord`, `InventorySource`, `admit_inventory`, `open_inventory`, `ReplayError`,
     `ReplayState`, `count_real_examples`, `filter_by_metadata`, `groupby_metadata`, `MetadataSidecar`,
     `stable_int64_hash`, `ExecutedConfig`, `canonical_config_json`, `get_source_loader`, and `register_source_loader`,
     keeping the 11 Arrow-backed cache/inventory exports lazy behind PEP 562 `__getattr__`.
1. **[`src/justdata/jax/__init__.py`](../../src/justdata/jax/__init__.py) [Create],
   [`src/justdata/jax/stages.py`](../../src/justdata/jax/stages.py) [Create],
   [`src/justdata/jax/topology.py`](../../src/justdata/jax/topology.py) [Create],
   [`src/justdata/jax/prefetch.py`](../../src/justdata/jax/prefetch.py) [Create],
   [`src/justdata/jax/prng.py`](../../src/justdata/jax/prng.py) [Create],
   [`src/justdata/jax/mixing.py`](../../src/justdata/jax/mixing.py) [Create],
   [`src/justdata/jax/etl.py`](../../src/justdata/jax/etl.py) [Create],
   [`src/justdata/jax/stats.py`](../../src/justdata/jax/stats.py) [Create], and
   [`src/justdata/jax/loader.py`](../../src/justdata/jax/loader.py) [Create]**
   - **Type / Scope:** Pure-JAX runtime and orchestration layer (`justdata.jax -> justdata.core` acyclic;
     `justdata.jax.__all__` exports 25 public symbols including `MixingScope`, `apply_scoped_batch_mix`, `sample_beta`,
     `sample_valid_partner_indices`, `build_leaf_shardings`, `resolve_device_sharding`,
     `validate_host_batch_for_device`, `batch_axis_shard_count`, and `validate_sharding_for_topology`).
   - **Proposed Changes:**
     - [`justdata.jax.stages`](../../src/justdata/jax/stages.py): Implement
       `DeviceStage(ops: tuple[DeviceOp, ...] = (), op_index_offset: int = 0)` satisfying
       `justdata.core.protocols.DeviceTransform`, exposing aggregate `is_stochastic`, `stochastic_op_names`,
       `cutpoints`, `cutpoint_index()`, `prefix_through()`, and `suffix_after()`, providing standalone
       missing-coordinate fallbacks (`epoch=0`, `view=0`, `batch_index=0`, `global_record_index=jnp.arange(B, int32)`),
       and folding per-op `op_index` PRNG streams via [`justdata.jax.prng`](../../src/justdata/jax/prng.py).
     - [`justdata.jax.topology`](../../src/justdata/jax/topology.py): Implement `make_single_device_sharding`,
       `is_single_device_sharding`, `batch_axis_shard_count` (supporting tuple `PartitionSpec` batch axes by multiplying
       axis sizes), `validate_sharding_for_topology`, and
       `topology_from_jax(mesh=None, data_axis=None, *, global_batch_size=None)` (with `_resolve_mesh_data_axis`
       defaulting multi-axis meshes to `"data"` when present), deriving `(dp_process_index, dp_process_count)` from
       local `data_axis` coordinates (raising `ValueError` on non-contiguous or uneven host shards) and validating
       `global_batch_size` divisibility by `effective_data_shards` and `effective_dp_process_count`.
     - [`justdata.jax.prefetch`](../../src/justdata/jax/prefetch.py):
       - Build context-managed async double-buffered
         `DevicePrefetcher(host_iterator, *, topology, global_batch_size, sharding=None, prefetch=2, expected_schema=None, metadata_mode="numeric_only", validate_every_batch=False, cardinality=None, expect_tracking=False, on_consume_tracking=None, on_clean_close=None)`,
         where `expect_tracking`/`on_consume_tracking` carry the host `(global_record_index, view_id, padding_mask)`
         tracking that `PipelineBundle.iter_device` forwards to `MetadataSidecar`, and `on_clean_close` runs on a
         `.close()` that follows no producer error and is not called with `suppress_clean_callbacks=True`—normal
         exhaustion, an explicit early `.close()`, or a `with` block exiting without an exception (exposing `.sharding`
         alongside `DeviceBatchIterator.sharding` and `ReadyBatchIterator.{sharding, is_jitted}`, synchronous
         `prefetch=0` mode, and `suppress_clean_callbacks` on `.close()`) with JAX 0.7+/0.12+-compatible per-leaf
         sharding: `make_single_device_sharding(local_devices[0])` when `topology.effective_data_shards == 1`,
         `NamedSharding(Mesh(np.array(local_devices[:topology.effective_data_shards]), ("data",)), PartitionSpec("data"))`
         on single-host multi-GPU, explicit `NamedSharding` required on multi-host, and
         `NamedSharding(sharding.mesh, PartitionSpec())` for rank-0 scalars `epoch`, `view`, and `batch_index`.
       - Transfer via `jax.device_put(batch, leaf_shardings)` on single-host and `jax.tree_util.tree_map` calling
         `jax.make_array_from_process_local_data(leaf_sharding, local_leaf, global_shape=(global_batch_size, *local_leaf.shape[1:]) if local_leaf.ndim >= 1 else ())`
         on multi-host.
       - Implement teardown via `threading.Event` `stop_event` + timed `Queue.put(..., timeout=0.05)` drain loop, retain
         host-side `(global_record_index, view_id, padding_mask)` for sidecars without D2H stalls, run the first-batch
         (and opt-in `validate_every_batch=True`) boundary schema validator, assert cross-host equal `cardinality` via
         `jax.experimental.multihost_utils.assert_equal(jnp.asarray(cardinality, dtype=jnp.int32), ...)` when
         `topology.process_count > 1` and `jax.distributed.is_initialized()`, and emit `jax.profiler.TraceAnnotation`
         spans (`"justdata.h2d"`, `"justdata.prefetch_wait"`, `"justdata.device_transform"`).
     - [`justdata.jax.prng`](../../src/justdata/jax/prng.py): Implement 3-word `(is_neg, hi, lo)` `uint32` encoding of
       `IntLike` (`int | np.integer | np.ndarray | jax.Array`) coordinates under disjoint domain tags
       `_SAMPLE_KEY_DOMAIN`/`_BATCH_KEY_DOMAIN`,
       `fold_sample_keys(key, epoch, view, global_record_index, repetition_index=None, op_index=0)`,
       `fold_batch_key(key, epoch, view, batch_index, shard_id=0, op_index=0)`, and `require_key(key, op_names)`.
     - [`justdata.jax.mixing`](../../src/justdata/jax/mixing.py): Implement fixed-step 16-iteration log-space
       Marsaglia-Tsang `_sample_log_gamma_fixed` / `sample_beta` (`b=None` defaulting to symmetric `a`, zero
       `while_loop` / zero GSPMD collectives), `sample_valid_partner_indices` (cyclic-shift non-identity guarantee over
       packed valid indices), standalone-safe `apply_scoped_batch_mix` over `[B_global, ...] -> [D, B_local, ...]`
       `jax.vmap` (`mixing_scope="per_device"` default, `"global"` opt-in; using `jax.eval_shape` for rank-0 `out_axes`
       inference and `_invoke_local_with_mask_guard`, which restores original rows through `_apply_row_mask` for exact
       identity fallback when `valid_count <= 1`; the `jnp.maximum(valid_count, 1)` guard lives in
       `sample_valid_partner_indices`), and pure-JAX `smooth_labels` (passing sparse integer indices through unchanged
       when `label_smoothing == 0.0`, `one_hot=False`, and `bce_target=False`), and re-export the `MixingScope` and
       `LabelMixMode` aliases from `justdata.core.protocols` for the vision and acoustic batch mixers.
     - [`justdata.jax.etl`](../../src/justdata/jax/etl.py): Implement the main-process single-host local `jax.jit`
       driver (skipping `jax.jit` when `num_workers == 0`, falling back to `local_devices[0]` when
       `batch_size < len(local_devices)` or not divisible, and padding canonical tail rows via `_zero_template_like`)
       executing `HostStage` followed by the `DeviceStage` prefix through `cutpoint`. Expose public
       `iter_valid_device_batches(source, plan, *, loader_options, topology=None, cutpoint=None, epoch=0, key=None, canonical_order=False, source_name="", split_name="")`
       and
       `materialize_device_cache(source, plan, policy, *, resolved_cutpoint, fingerprint, loader_options, topology, froze_stochastic=False, run_key=None, source_name="", split_name="")`
       (enforcing `topology.process_count == 1`, translating `StorageError("concurrent_build")` ->
       `CacheError("concurrent_multihost_build", path, f"Another writer currently holds the cache lock for {path}.")`
       and `StorageError("invalid_path")` -> `CacheError("invalid_path")`, performing pre-/post-lock cache-hit checks,
       stripping `_RUNTIME_BATCH_KEYS` (`batch_index`, `epoch`, `global_record_index`, `padding_mask`,
       `repetition_index`, `view`), and merging host/device metadata per record) slicing each local batch to valid rows
       (`valid = np.asarray(batch["padding_mask"], dtype=bool)`) before writing directly to
       [`justdata.core._storage`](../../src/justdata/core/_storage.py) or streaming valid group-partitioned batches
       directly into [`justdata.core.stats`](../../src/justdata/core/stats.py).
     - [`justdata.jax.stats`](../../src/justdata/jax/stats.py):
       - Define
         `compute_feature_stats(bundle: PipelineBundle, *, feature_key: str, axes: Sequence[str | int], groupby: str | Sequence[str] | None = None, cutpoint: str | None = None) -> dict[Any, dict[str, Any]]`,
         requiring `bundle.mode == "eval"` and `bundle.topology.process_count == 1` at entry (raising `ValueError`
         otherwise and directing callers to build a single-host `LoaderOptions(..., mode="eval")` bundle over the target
         split).
       - Stream valid rows via `justdata.jax.etl.iter_valid_device_batches` into
         [`justdata.core.stats`](../../src/justdata/core/stats.py), joining per-row group keys (converting multi-key
         sequences into hashable tuple keys) in the main process via `source.get_record_metadata(int(idx))` when
         `groupby is not None` and partitioning `features` into rank-preserving `[N_g, ...]` sub-batches per unique
         group (`[N_valid, ...]` under `"all"` when `groupby is None`).
       - Treat integer `axes` as indices into `[B, ...]` directly with batch axis `0` always included (so Vision
         `axes=(0, 2, 3)` on `[B, C, H, W]` reduces `(0, 2, 3)` to shape `(C,)`). Set `layout = None` at
         `cutpoint="device_frontend"` so named axes (`"time"`, `"frequency"`/`"freq"`, `"channel"`) resolve across
         rank-4 `[B, T, F, C]` spectrograms and rank-3 `[B, T, F]`/`[B, T, C]` frontends; use `PipelinePlan.layout` at
         `cutpoint=None` (`"bt"`, `"btc"`, `"btf"`, `"bft"`, `"bcft"`, `"btfc"`, `"bhwc"`, `"bchw"`) combined with batch
         axis `0`.
     - [`justdata.jax.loader`](../../src/justdata/jax/loader.py):
       - Define `PipelineBundle` (including `topology: TopologySpec`, `host_schema` leading dim `host_batch_size`,
         `device_schema` leading dim `global_batch_size`, `iter_device(..., validate_every_batch=False)`, and
         `iter_ready(..., prefetch=2, validate_every_batch=False)`) and exclusive
         `ReplayEpoch(bundle: PipelineBundle, state: ReplayState, remaining_batches: int, remaining_examples: int)`
         where
         `remaining_examples = (total_batches - cursor) * global_batch_size if drop_remainder else max(0, N - cursor * global_batch_size)`.
       - Implement `load(..., data_dir=None)`, `load_inventory(...)` (without a `pre_filter` parameter, so passing
         `pre_filter=...` raises `TypeError`), and `load_replay_epoch(..., epoch=0, state=None, data_dir=None)`, passing
         `mixing_scope` and `data_shards` into `spec.compile(...)` and injecting
         `trace_span=jax.profiler.TraceAnnotation` into [`justdata.core.engine`](../../src/justdata/core/engine.py).
       - Raise `ReplayError("invalid_replay_cursor", "epoch_mismatch", ...)` in `PipelineBundle._resolve_epoch` on
         mismatched replay `epoch`, reject `pre_filter` on `AdmittedInventory` (`ValueError` in `load` /
         `load_replay_epoch`), reject `allow_stochastic_freeze=True` on replay
         (`ReplayError("unsupported_replay", "stochastic_cache_freeze", ...)`), and reject mutable sidecars
         (`not sidecar.immutable`) on replay (`ReplayError("unsupported_replay", "streaming_sidecar", ...)`).
       - Bind stochastic-freeze caches in `load()` to `epoch = 0` (raising `ValueError` on `iter_*(epoch != 0)`), and
         dispatch host cutpoints to `materialize_host_cache` and `"device_frontend"` to
         `justdata.jax.etl.materialize_device_cache` before recompiling the tail `PipelinePlan` with
         `start_cutpoint=resolved_cutpoint`.
1. **[`.gitlab-ci.yml`](../../.gitlab-ci.yml) [Modify]**
   - **Type / Scope:** CI multi-device and multi-process test coverage.
   - **Proposed Changes:** Add the simulated 4-device CPU test step
     (`XLA_FLAGS="--xla_force_host_platform_device_count=4"`) plus the 2-process local `jax.distributed.initialize`
     subprocess test running [`tests/test_device_prefetch_sharding.py`](../../tests/test_device_prefetch_sharding.py).
1. **Slice 1 Tests**
   - **`[Create]`:**
     - [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py): Static `TID251` check, standalone
       subprocess host-package import check, and spawned-worker device-package / no-GPU-backend check.
     - [`tests/test_device_prefetch_sharding.py`](../../tests/test_device_prefetch_sharding.py):
       - Verify 4-device single-process `NamedSharding` under `--xla_force_host_platform_device_count=4`, 4-device 2D
         `Mesh(devices.reshape(2, 2), ("dp", "mp"))` sharding via `topology_from_jax(mesh, data_axis="dp")`,
         `TopologySpec` `None` defaults and `data_shards=0` rejection, and rank-0 scalar replication via
         `PartitionSpec()`.
       - Verify `R == 1` row-order invariance and transposed `num_repeats=3` placement on `D=1, 2, 4, 8`, compiled-HLO
         zero-collective `[D, B_local]` `per_device` mixing, 0/1-valid-row shard fallback, and pre-stride sentinel tail
         padding across hosts.
       - Run a 2-process local `jax.distributed.initialize` test spawning 2 child subprocesses bound to
         `127.0.0.1:<ephemeral_free_port>` with `JAX_PLATFORMS=cpu` and
         `XLA_FLAGS="--xla_force_host_platform_device_count=2"` per process (`D = 4` total shards), plus
         `DevicePrefetcher` exception teardown.
     - [`tests/test_grain_engine_resources.py`](../../tests/test_grain_engine_resources.py):
       `threadpoolctl`/optional-`cv2`/Arrow `worker_init_fn` clamping and `intra_op_threads` override, Linux `/dev/shm`
       preflight, `>= 65_536`-byte selective `SharedMemoryArray` file-descriptor cap, `num_workers=0 == 4` order and
       host `PCG64` RNG parity, lazy per-worker `mmap` pickling, and buffered main-process `MetadataSidecar` flush,
       exception-exit non-flush, and `topology.process_count > 1` rejection.
     - [`tests/test_arrow_storage_v2.py`](../../tests/test_arrow_storage_v2.py): Uncompressed `metadata.arrow` +
       `records.arrow` (`record_batch_size=256`, little-endian `{data, shape}`) round-trips, main-process-only
       `open_inventory`/`inspect_cache` SHA-256 vs. `CachePolicy` $O(1)$ open validation, multi-source `splits_info`
       ordering and `snapshot_exists` rejection, narrow cache keys + stochastic-freeze `(run_seed, 0, view)` key (the
       `epoch != 0` rejection is covered by [`tests/test_cache_execution.py`](../../tests/test_cache_execution.py) and
       [`tests/test_device_prefetch_sharding.py`](../../tests/test_device_prefetch_sharding.py)), `CacheError.code`
       (`"incompatible"`, `"quota_exceeded"`, `"stochastic_upstream"`, `"concurrent_multihost_build"`,
       `"unsupported_v1_format"`), `inspect_cache` returning `{"state": "unsupported_v1_format", ...}`,
       `InventoryLoadError.issue["code"] == "unsupported_v1_format"`, and auto-gated 3-cutpoint selection.
   - **`[Modify]`:** [`tests/conftest.py`](../../tests/conftest.py),
     [`tests/loader_harness.py`](../../tests/loader_harness.py), and the existing
     [`tests/test_replay.py`](../../tests/test_replay.py), rewritten for `ReplayState` v2 (`justdata.replay.v2`)
     round-trips, `justdata.replay.v1` `"unsupported_v1_format"` rejection prior to key-set validation,
     `load_replay_epoch` $O(1)$ cursor resume, `remaining_examples` under `drop_remainder=True`/`False`, and
     stochastic-freeze / mutable-sidecar replay rejection.
1. **Slice 1 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest tests/test_import_firewall.py tests/test_grain_engine_resources.py tests/test_arrow_storage_v2.py tests/test_replay.py && XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py && uv run pytest`.

#### Slice 2 — Vision Classification & DINOv2 SSL (`src/justdata/vision/`)

1. **[`src/justdata/vision/specs.py`](../../src/justdata/vision/specs.py) [Create]**
   - **Type / Scope:** JAX-free vision classification and SSL specs and compilation entrypoints.
   - **Proposed Changes:**
     - Define nested frozen `_SerializableConfig` configs:
       - `RandAugmentConfig(num_layers: int = 2, magnitude: float = 9.0, magnitude_std: float = 0.0, prob_to_apply: float | None = None, cutout_const: float = 40.0, translate_const: float = 100.0, rotate_max: float = 30.0, shear_max: float = 0.3, enhance_max: float = 0.9, posterize_max_bits: int = 4, exclude_ops: tuple[str, ...] = ())`
       - `TrivialAugmentConfig(wide: bool = True, cutout_const: float = 40.0, translate_const: float | None = None, exclude_ops: tuple[str, ...] = ())`
         (where `translate_const=None` resolves to `32.0` when `wide=True` and `(150.0 / 331.0) * image_width` when
         `wide=False`; on both configs `cutout_const` is retained for config and preset-hash parity but has no effect,
         because Cutout is outside the 14-op RA/TA pool)
       - `ColorJitterConfig(brightness: float = 0.0, contrast: float = 0.0, saturation: float = 0.0, hue: float = 0.0, probability: float = 1.0)`
       - `PhotometricDistortionConfig(brightness: float = 32.0 / 255.0, contrast: float = 0.5, saturation: float = 0.5, hue: float = 0.05, probability: float = 0.5)`
       - `EvalViewConfig(mode: Literal["center_crop", "resize_crop", "multi_crop"] = "center_crop", resize_size: int | None = None, num_crops: int = 1, include_flip: bool = False, interpolation: Literal["bilinear", "bicubic"] = "bilinear")`
         (inheriting target `image_size` from `VisionClassificationSpec.image_size`; using `EvalViewConfig.resize_size`
         when set else `VisionClassificationSpec.val_resize_size` with `"auto"` resolving to `int(image_size / 0.875)`,
         and under `mode="resize_crop"` resolving to `int(image_size / 0.875)` across both runtime resizing and
         `view_descriptors` when both are `None` while `mode="center_crop"` keeps `resize_size=None` (with `scale=1.0`
         unless the short side is below `image_size`, which is upsampled to `image_size` and recorded in `scale`);
         keying 5D `[B, V, H, W, 3]` output on `num_views > 1` so any `V=1` configuration—including `mode="multi_crop"`
         with `num_crops=1, include_flip=False`—emits 4D `[B, H, W, 3]`, while any `V > 1` emits 5D `[B, V, H, W, 3]`
         with 4 corners + center at `num_crops=5`, evenly spaced 2D grid crops otherwise, and
         `V = (num_crops if mode == "multi_crop" else 1) * (2 if include_flip else 1)`; and emitting `view_metadata`
         (`crop_box`, `scale`, `flip`, `view_index`) across *all* modes)
     - Define `VisionClassificationSpec(PipelineSpec)` with fields `image_size: int = 224`,
       `train_image_size: int | None = None`, `val_resize_size: int | Literal["auto"] | None = "auto"`,
       `crop_type: CropType = "random_resized"` (`CropType`: `"none"`, `"random_resized"`, `"random_resized_hvflip"`,
       `"random_pad"`, `"random_hflip"`, `"resize_random_hflip"`, `"random_rot90_hflip"`),
       `crop_scale: tuple[float, float] = (0.08, 1.0)`, `crop_ratio: tuple[float, float] = (0.75, 4.0 / 3.0)`,
       `padding: int = 0`, `pad_mode: PadMode = "CONSTANT"` (`"CONSTANT"`, `"REFLECT"`, `"SYMMETRIC"`),
       `interpolation: InterpolationMode = "bicubic"` (`"bilinear"`, `"bicubic"`),
       `augment_type: AugmentType = "rand_augment"` (`AugmentType`: `"none"`, `"rand_augment"`, `"trivial_augment"`,
       `"trivial_augment_wide"`, `"color_jitter"`), `ra_config: RandAugmentConfig | None = None`,
       `ta_config: TrivialAugmentConfig | None = None`, `color_jitter: ColorJitterConfig | None = None`,
       `num_repeats: int = 1`, `mixup_alpha: float = 0.0`, `cutmix_alpha: float = 0.0`, `mix_prob: float = 1.0`,
       `switch_prob: float = 0.5`, `label_smoothing: float = 0.0`, `bce_target: bool = False`,
       `label_mode: Literal["single_label", "multi_label", "event_frames"] = "single_label"`,
       `num_classes: int | None = None`, `one_hot_labels: bool = False`, `keep_hard_label_in_metadata: bool = True`,
       `random_erasing_prob: float = 0.0`, `normalize_image: bool = True`,
       `normalization_mode: Literal["mean_std", "per_image"] = "mean_std"`,
       `normalization_params: tuple[tuple[float, float, float], tuple[float, float, float]] | None = IMAGENET_NORM`,
       `permute_image: bool = True`, `eval_view_config: EvalViewConfig | None = None`, and `augment_eval: bool = False`.
     - Define `VisionDINOv2Spec(PipelineSpec)` with fields `global_crop_size: int = 224`, `local_crop_size: int = 96`,
       `n_global_crops: int = 2`, `n_local_crops: int = 8`, `global_crop_scale: tuple[float, float] = (0.32, 1.0)`,
       `local_crop_scale: tuple[float, float] = (0.05, 0.32)`,
       `interpolation: Literal["bilinear", "bicubic"] = "bicubic"`,
       `color_jitter: ColorJitterConfig = ColorJitterConfig(0.4, 0.4, 0.2, 0.1, 0.8)`, `grayscale_prob: float = 0.2`,
       `global_blur_probs: tuple[float, ...] = (1.0, 0.1)`, `local_blur_prob: float = 0.5`,
       `global_solarize_probs: tuple[float, ...] = (0.0, 0.2)`, `local_solarize_prob: float = 0.0` (both global prob
       tuples validated against `n_global_crops`), `blur_sigma_range: tuple[float, float] = (0.1, 2.0)`,
       `normalize_image: bool = True`,
       `normalization_params: tuple[tuple[float, float, float], tuple[float, float, float]] = IMAGENET_NORM`, and
       `permute_image: bool = True` (emitting stacked `global_crops`/`local_crops` in `"train"` and a single `"image"`
       tensor of size `global_crop_size` in `"eval"`).
     - Implement `compile(mode, *, start_cutpoint=None, mixing_scope="per_device", data_shards=1)` supporting
       `"host_preprocessed"` and `"host_ready"` (importing `justdata.vision.device` lazily inside `compile()`), and
       `backend_versions()` (reporting installed `"pillow"` and `"opencv"` versions via import-free
       `importlib.metadata`). Export the public `Literal` aliases `CropType`, `PadMode`, `InterpolationMode`,
       `AugmentType`, `LabelMode`, `NormalizationMode`, `EvalViewMode`, and `OverflowPolicy`. `CropType`, `PadMode`, and
       `InterpolationMode` are defined in [`justdata.vision.host.geometry`](../../src/justdata/vision/host/geometry.py)
       and `OverflowPolicy` in
       [`justdata.vision.host.panoptic_targets`](../../src/justdata/vision/host/panoptic_targets.py) (both imported
       eagerly by `specs.py`, which also imports `_MAX_INT16_TARGETS` from `host.semantic_targets`), and `LabelMode`
       re-exports `justdata.core.protocols.LabelMixMode`. Host and device modules import these aliases instead of
       redefining them and derive their validation sets with `typing.get_args` (`crops.VALID_CROP_TYPES`,
       `VALID_PAD_MODES`, `VALID_INTERPOLATIONS`, and `VALID_EVAL_VIEW_MODES`); `geometry._PAD_MODE_CODES` pins the
       persisted `image_pad_mode` integer codes (`CONSTANT=0`, `REFLECT=1`, `SYMMETRIC=2`). (`VisionSegmentationSpec`
       and `VisionPanopticSpec` are added in Slice 3.)
1. **[`src/justdata/vision/__init__.py`](../../src/justdata/vision/__init__.py) [Modify],
   [`src/justdata/vision/datasets.py`](../../src/justdata/vision/datasets.py) [Modify], and
   [`src/justdata/vision/presets.py`](../../src/justdata/vision/presets.py) [Modify]**
   - **Type / Scope:** Eager JAX-free registration and lazy PEP 562 vision exports.
   - **Proposed Changes:**
     - On `import justdata.vision`, eagerly import JAX-free
       [`justdata.vision.datasets`](../../src/justdata/vision/datasets.py),
       [`justdata.vision.presets`](../../src/justdata/vision/presets.py), and
       [`justdata.vision.specs`](../../src/justdata/vision/specs.py) and eagerly re-export 14 spec/config symbols
       (`IMAGENET_MEAN`, `IMAGENET_STD`, `IMAGENET_NORM`, `ColorJitterConfig`, `DenseGeometryConfig`, `EvalViewConfig`,
       `PanopticGeometryConfig`, `PhotometricDistortionConfig`, `RandAugmentConfig`, `TrivialAugmentConfig`,
       `VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionPanopticSpec`, `VisionSegmentationSpec`), while keeping
       `"device"` and the JAX bundle orchestrators (`minic`, `eval_buckets`, `pipelines`, plus `load_bucketed_eval`)
       lazy behind PEP 562 `__getattr__`. The `justdata.vision.host` package is bound eagerly, because `specs.py`
       imports `host.geometry`, `host.panoptic_targets`, and `host.semantic_targets`; its own PEP 562 `__getattr__`
       keeps the Pillow/OpenCV leaf modules lazy, and the `"host"` entry in `vision.__getattr__` only matters if those
       imports go away.
     - Register all 16 Slice 2 built-in classification and SSL presets in `PRESET_REGISTRY` without importing
       `justdata.vision.device`: `_default`, `cifar`, `cifar100`, `imagenet_resnet`, `imagenet_a1`, `imagenet_a2`,
       `imagenet_a3`, `dinov2`, `wilds:camelyon17`, `wilds:fmow`, `wilds:iwildcam`, `wilds:rxrx1`,
       `wilds:camelyon17_strong`, `wilds:fmow_strong`, `wilds:iwildcam_strong`, and `wilds:rxrx1_strong`.
     - Register 5 explicit exact-key aliases: `"cifar10" -> "cifar"`, `"imagenet" -> "_default"`,
       `"imagenette" -> "_default"`, `"stanford_dogs" -> "_default"`, and `"zenodo" -> "_default"`.
     - Register all 11 vision `DatasetInfo` records (`cifar10`, `cifar100`, `imagenet`, `imagenette`, `stanford_dogs`,
       `kitti_road`, `zenodo:`, `wilds:camelyon17`, `wilds:fmow`, `wilds:iwildcam`, `wilds:rxrx1`) in `DATASET_REGISTRY`
       and all 4 `RecordSource` URI loaders (`"hf:"`, `"zenodo:"`, `"wilds:"`, `"tfds:"`) in
       [`justdata.vision.datasets`](../../src/justdata/vision/datasets.py).
1. **[`src/justdata/vision/host/__init__.py`](../../src/justdata/vision/host/__init__.py) [Create],
   [`src/justdata/vision/host/decode.py`](../../src/justdata/vision/host/decode.py) [Create],
   [`src/justdata/vision/host/crops.py`](../../src/justdata/vision/host/crops.py) [Create],
   [`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py) [Create],
   [`src/justdata/vision/host/filters.py`](../../src/justdata/vision/host/filters.py) [Create],
   [`src/justdata/vision/host/sources/__init__.py`](../../src/justdata/vision/host/sources/__init__.py) [Create],
   [`src/justdata/vision/host/sources/files.py`](../../src/justdata/vision/host/sources/files.py) [Create],
   [`src/justdata/vision/host/sources/hf.py`](../../src/justdata/vision/host/sources/hf.py) [Create],
   [`src/justdata/vision/host/sources/zenodo.py`](../../src/justdata/vision/host/sources/zenodo.py) [Create],
   [`src/justdata/vision/host/sources/tfds.py`](../../src/justdata/vision/host/sources/tfds.py) [Create], and
   [`src/justdata/vision/host/sources/wilds.py`](../../src/justdata/vision/host/sources/wilds.py) [Create]**
   - **Type / Scope:** JAX- and `scipy`-free vision host decoding, cropping, permanent pure-Pillow CPU RA/TA, and
     `RecordSource` adapters (with PEP 562 lazy loaders in
     [`vision/host/__init__.py`](../../src/justdata/vision/host/__init__.py) exporting all 102 host helpers/transforms
     and [`vision/host/sources/__init__.py`](../../src/justdata/vision/host/sources/__init__.py) exporting
     `FilePairRecordSource`, `HFVisionRecordSource`, `TFDSRecordSource`, `WILDSVisionRecordSource`,
     `ZenodoImageFolderRecordSource`, `load_{huggingface,tfds,wilds,zenodo}_*_splits`, and `source_cache_dir`).
   - **Proposed Changes:**
     - [`justdata.vision.host.decode`](../../src/justdata/vision/host/decode.py): Implement Pillow `uint8` decoding
       (`DecodeVisionImage`, `NormalizeVisionRecord`, `decode_rgb_{bytes,file,payload}`, `decode_mask_payload`,
       `normalize_rgb_array`, `validate_image_{bytes,dimensions,file}`) enforcing shared `MAX_IMAGE_BYTES = 256 MiB`,
       `MAX_IMAGE_DIM = 32_768`, and `MAX_IMAGE_PIXELS = 64_000_000` header guards across all vision sources, plus
       canonical
       `decode_mask_png(contents: bytes | bytearray | memoryview, *, dtype=np.uint8, max_bytes=None, max_dim=None, max_pixels=None) -> np.ndarray`
       (returning `HW1` `uint8` or `uint16` after 16-byte PNG signature and single-channel 8-bit/16-bit grayscale IHDR
       validation).
     - [`justdata.vision.host.crops`](../../src/justdata/vision/host/crops.py) &
       [`justdata.vision.host.filters`](../../src/justdata/vision/host/filters.py): Implement all 7 `crop_type` modes
       (`none` plus the 6 spatial crop strategies `random_resized`, `random_resized_hvflip`, `random_pad`,
       `random_hflip`, `resize_random_hflip`, `random_rot90_hflip`), `ClassificationCropTransform`, `EvalCropTransform`,
       `EvalViewTransform`, `eval_view_count`, `eval_view_descriptors`, `resolve_eval_resize_size`, the `uint8` crop
       primitives (`resize_rgb_uint8`, `resize_short_side_uint8`, `center_crop_uint8`, `sample_random_resized_crop_box`,
       `random_resized_crop_uint8`, `random_crop_with_pad_uint8`), `DINOv2MultiCropTransform` stacked
       `global_crops`/`local_crops` `uint8` extraction with record-addressed `PCG64` RNG, and host OpenCV/NumPy 2D
       spatial filters (`gaussian_blur_hwc`, `gaussian_filter2d`, `gaussian_kernel_1d`, `correlate_hwc`,
       `depthwise_hwc`, `reflect_indices`, `reflect_pad_hwc`).
     - [`justdata.vision.host.auto_augment`](../../src/justdata/vision/host/auto_augment.py) (permanently locked Stage 0
       RA/TA backend): Implement pure-Pillow (`PIL.Image`, `ImageEnhance`, `ImageOps`, zero OpenCV) `RandAugment`,
       `TrivialAugment`, `TrivialAugmentWide`, `apply_pil_op`, `apply_rand_augment`, and `apply_trivial_augment` over
       the canonical 14-op `RAND_AUGMENT_OPS` pool (`RAND_AUGMENT_SPATIAL_OPS` subset) on the 31-bin `0..30` scale in
       `[0, 255]` `uint8` space, compiled into `HostStage.augment` with record-addressed `PCG64` RNG.
     - `justdata.vision.host.sources`: Implement `FilePairRecordSource`
       ([`files.py`](../../src/justdata/vision/host/sources/files.py)), lazy-mmap Arrow
       [`hf.py`](../../src/justdata/vision/host/sources/hf.py) (`HFVisionRecordSource`,
       `load_huggingface_vision_splits`) forcing `Image(decode=False)` on image and auto-detected
       `"mask"`/`"panoptic_mask"` columns (deferring `PIL`/`cv2` imports to record-decode calls so importing
       [`justdata.vision.host.sources.hf`](../../src/justdata/vision/host/sources/hf.py) in an `[hf]`-only venv requires
       only `datasets`), [`zenodo.py`](../../src/justdata/vision/host/sources/zenodo.py)
       (`ZenodoImageFolderRecordSource`, `load_zenodo_imagefolder_splits`, preserving all v1.7.0 untrusted-archive
       caps—20 GiB archive, 100 GiB extracted, 100,000 members, 60s/3600s timeouts—`?file=` selector, and validation
       rules), [`tfds.py`](../../src/justdata/vision/host/sources/tfds.py) (`TFDSRecordSource`,
       `load_tfds_vision_splits`, wrapping `tfds.data_source()` with `"tfds:"` URI registration in
       [`justdata.vision.datasets`](../../src/justdata/vision/datasets.py)), and
       [`wilds.py`](../../src/justdata/vision/host/sources/wilds.py) (`WILDSVisionRecordSource`,
       `load_wilds_vision_splits`, supporting URI query params `download`, `source_metadata`, `split_scheme`,
       `unlabeled`, `version`, an FMoW `pd.to_datetime` pandas compatibility shim, and building its manifest in the main
       process to keep `torch` out of workers).
1. **[`src/justdata/vision/device/__init__.py`](../../src/justdata/vision/device/__init__.py) [Create],
   [`src/justdata/vision/device/normalize.py`](../../src/justdata/vision/device/normalize.py) [Create],
   [`src/justdata/vision/device/photometric.py`](../../src/justdata/vision/device/photometric.py) [Create],
   [`src/justdata/vision/device/mixing.py`](../../src/justdata/vision/device/mixing.py) [Create], and
   [`src/justdata/vision/device/pipelines.py`](../../src/justdata/vision/device/pipelines.py) [Create]** *(no
   `vision/device/auto_augment.py`)*
   - **Type / Scope:** Pure-JAX vision classification and SSL `DeviceOp`s (39 total `__all__` exports in
     [`vision/device/__init__.py`](../../src/justdata/vision/device/__init__.py), including functional kernels
     `scale_uint8_to_float32`, `normalize_mean_std`, `normalize_per_image`, `permute_nhwc_to_nchw`,
     `adjust_{brightness,contrast,hue,saturation}`, `rgb_to_hsv`, `hsv_to_rgb`, `rgb_to_grayscale_3ch`,
     `gaussian_blur_9x9`, `solarize_image`, `random_erasing_batch`, `expand_target_index_map`,
     `upsample_logits_to_canvas`, and all 4 `build_*_device_stage` builders).
   - **Proposed Changes:**
     - [`justdata.vision.device.normalize`](../../src/justdata/vision/device/normalize.py) &
       [`justdata.vision.device.photometric`](../../src/justdata/vision/device/photometric.py): Always start
       `DeviceStage` with `ScaleUint8ToFloat32` (`uint8 -> float32 / 255.0`), followed in `[0, 1]` `float32` domain by
       `PhotometricDistortionOp`, `ColorJitterOp`, and DINOv2 asymmetric multi-crop PyTree ops (standalone
       `ColorJitterOp`, `RandomGrayscaleOp`, unconditional dense 2-pass separable `9×9` `GaussianBlur9x9Op`, and
       `SolarizeOp`, compiled into a single fused `DINOv2PhotometricOp` with configurable
       `solarize_threshold: float = 0.5` by `build_dinov2_device_stage`), then `NormalizeImage` (`mean_std` or
       `per_image`, where `normalize_per_image` applies a `1 / sqrt(H * W)` std floor and maps constant images to `0.0`)
       (whose kernels `jax.vmap` over `V` for `multi_crop` / flipped eval views) and optional `PermuteNHWCToNCHW` (a
       plain `jnp.transpose` over any leading dimensions).
     - [`justdata.vision.device.mixing`](../../src/justdata/vision/device/mixing.py) &
       [`justdata.vision.device.pipelines`](../../src/justdata/vision/device/pipelines.py): Implement `RandomErasingOp`
       (`random_erasing_batch`), `[D, B_local]` `padding_mask`-aware `MixupCutMixOp` (using fixed-step Marsaglia-Tsang
       `sample_beta` and `smooth_labels` imported internally from
       [`justdata.jax.mixing`](../../src/justdata/jax/mixing.py), supporting `bce_target` and `label_mode` in
       `("single_label", "multi_label", "event_frames")`), `PrepareLabelsOp` (used by
       `build_classification_device_stage` when mixing is inactive, also recording `metadata["hard_label"]`), and the 4
       `build_*_device_stage` builders (`build_classification_device_stage`, `build_dinov2_device_stage`, plus
       `build_segmentation_device_stage` and `build_panoptic_device_stage` in Slice 3).
1. **Slice 2 Tests**
   - **`[Create]`:** [`tests/test_vision_host_auto_augment.py`](../../tests/test_vision_host_auto_augment.py)
     (validating pure-Pillow multi-layer `[0, 255]` RA/TA semantics, nearest-neighbor mask sync for non-recorded
     segmentation, and seeded distributional bounds on RA/TA outputs (no v1.7.0 reference comparison);
     recorded-geometry/panoptic sample-level rejection is tested in
     [`tests/test_dense_geometry.py`](../../tests/test_dense_geometry.py) and spec-level rejection in
     [`tests/test_segmentation.py`](../../tests/test_segmentation.py)) and
     [`tests/test_vision_hf_sources.py`](../../tests/test_vision_hf_sources.py) (verifying `HFVisionRecordSource`
     `Image(decode=False)` casting and auto-detected mask columns; `[hf]`-only lazy import isolation is tested in
     [`tests/test_source_cache_paths.py`](../../tests/test_source_cache_paths.py) and
     [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py)).
   - **`[Modify]`:** [`tests/augmentation_harness.py`](../../tests/augmentation_harness.py),
     [`tests/test_augmentation_seed_harness.py`](../../tests/test_augmentation_seed_harness.py),
     [`tests/test_classification.py`](../../tests/test_classification.py),
     [`tests/test_gaussian_filter.py`](../../tests/test_gaussian_filter.py) (retargeted onto
     [`justdata.vision.host.filters`](../../src/justdata/vision/host/filters.py) and
     [`justdata.vision.device.photometric`](../../src/justdata/vision/device/photometric.py)),
     [`tests/test_pipelines.py`](../../tests/test_pipelines.py),
     [`tests/test_source_cache_paths.py`](../../tests/test_source_cache_paths.py),
     [`tests/test_stages.py`](../../tests/test_stages.py), [`tests/test_transforms.py`](../../tests/test_transforms.py),
     [`tests/test_vision_mixing.py`](../../tests/test_vision_mixing.py),
     [`tests/test_vision_preset_contracts.py`](../../tests/test_vision_preset_contracts.py),
     [`tests/test_vision_wilds_sources.py`](../../tests/test_vision_wilds_sources.py),
     [`tests/test_vision_zenodo_sources.py`](../../tests/test_vision_zenodo_sources.py).
1. **Slice 2 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest`.

#### Slice 3 — Vision Dense Semantic/Panoptic Segmentation & Vision Corruptions

1. **[`src/justdata/vision/specs.py`](../../src/justdata/vision/specs.py) [Modify],
   [`src/justdata/vision/presets.py`](../../src/justdata/vision/presets.py) [Modify],
   [`src/justdata/vision/__init__.py`](../../src/justdata/vision/__init__.py) [Modify],
   [`src/justdata/vision/pipelines.py`](../../src/justdata/vision/pipelines.py) [Modify],
   [`src/justdata/vision/minic.py`](../../src/justdata/vision/minic.py) [Modify], and
   [`src/justdata/corruptions.py`](../../src/justdata/corruptions.py) [Modify]**
   - **Type / Scope:** Dense segmentation/panoptic specs and presets, lazy `load_bucketed_eval` export, and vision
     corruption bundle builders.
   - **Proposed Changes:**
     - [`justdata.vision.specs`](../../src/justdata/vision/specs.py):
       - Define `VisionSegmentationSpec(PipelineSpec)` with fields `recorded_geometry: bool = True`,
         `geometry: DenseGeometryConfig | None = None`, `eval_canvas: tuple[int, int] | None = None`,
         `photometric: PhotometricDistortionConfig | None = None`, `color_jitter: ColorJitterConfig | None = None`,
         `emit_semantic_targets: bool = True`, `keep_original_mask: bool = False`, `image_size: int = 224`,
         `crop_type: CropType = "random_resized"`, `augment_type: AugmentType = "none"`,
         `ra_config: RandAugmentConfig | None = None`, `ta_config: TrivialAugmentConfig | None = None`,
         `mask_fill_value: int = 255`, `patch_align: bool = False`, `patch_size: int = 16`,
         `normalize_image: bool = True`,
         `normalization_params: tuple[tuple[float, float, float], tuple[float, float, float]] = IMAGENET_NORM`, and
         `permute_image: bool = True`.
       - Define `VisionPanopticSpec(PipelineSpec)` with fields `geometry: PanopticGeometryConfig`,
         `class_values: tuple[int, ...]`, `thing_class_values: tuple[int, ...]`, `void_value: int = 0`,
         `max_segments: int = 128`, `max_targets: int | None = None`,
         `overflow_policy: Literal["error", "exclude_supervision", "merge_by_category"] = "error"`,
         `eval_canvas: tuple[int, int] | None = None`, `photometric: PhotometricDistortionConfig | None = None`,
         `color_jitter: ColorJitterConfig | None = None`, `emit_panoptic_targets: bool = True`,
         `keep_original_annotations: bool = False`, `normalize_image: bool = True`,
         `normalization_params: tuple[tuple[float, float, float], tuple[float, float, float]] = IMAGENET_NORM`, and
         `permute_image: bool = True`.
       - Enforce `validate()` invariants: both `VisionSegmentationSpec` and `VisionPanopticSpec` reject simultaneous
         non-`None` `photometric` and `color_jitter` (`ValueError`), while `_validate_trivial_augment_consistency`
         (rejecting `augment_type="trivial_augment"` + `ta_config.wide=True` or `"trivial_augment_wide"` + `wide=False`)
         runs on `VisionClassificationSpec.validate()` and `VisionSegmentationSpec.validate()` (`VisionPanopticSpec` has
         neither `augment_type` nor `ta_config`); on `VisionSegmentationSpec` with `recorded_geometry=True`, require
         `geometry is not None` and reject `augment_type != "none"`, `ra_config is not None`, or
         `ta_config is not None`; on `VisionSegmentationSpec` with `recorded_geometry=False`, reject
         `geometry is not None`, `augment_type == "color_jitter"`, `photometric is not None`,
         `color_jitter is not None`, `emit_semantic_targets=True`, or `keep_original_mask=True` (because
         `emit_semantic_targets` defaults to `True`, non-recorded callers must pass `emit_semantic_targets=False`).
     - [`justdata.vision.presets`](../../src/justdata/vision/presets.py) &
       [`justdata.vision.__init__`](../../src/justdata/vision/__init__.py): Register the 4 built-in dense segmentation
       presets (`kitti_road`, `segmentation_a1`, `segmentation_a2`, `segmentation_a3`) in `PRESET_REGISTRY` and lazily
       re-export `load_bucketed_eval` in [`justdata.vision.__init__`](../../src/justdata/vision/__init__.py).
     - [`justdata.vision.pipelines`](../../src/justdata/vision/pipelines.py): Add fully typed **17-parameter**
       `load_dense_from_files(...) -> PipelineBundle` (using `TYPE_CHECKING` imports to preserve host firewall
       isolation, accepting either `DenseGeometryConfig` or a `VisionSegmentationSpec` with `recorded_geometry=True` and
       a set `geometry` (both inputs need a non-empty `geometry.class_values`, else `ValueError`; a spec is used as-is
       apart from `eval_canvas`, so the `photometric`, `color_jitter`, `emit_semantic_targets`, `keep_original_mask`,
       `normalize_image`, `normalization_params`, and `permute_image` keywords apply only to `DenseGeometryConfig`
       inputs), defaulting `emit_semantic_targets=False`, with a `seeds`-bound direct-bundle path recording
       `record_seeds_sha256` that rejects `cache`) wrapping `justdata.vision.host.geometry.dense_views_from_files`.
     - [`justdata.vision.minic`](../../src/justdata/vision/minic.py) &
       [`justdata.corruptions`](../../src/justdata/corruptions.py) (vision branch): Implement frozen
       `CorruptedVisionSpec(base_spec, corruption_name, corruption_version, corruption_identity, severity, corruption_domain="image")`
       (with `to_dict`/`from_dict` serialization),
       `create_minic_datasets(source, split, spec: PipelineSpec, *, corruption_types: str | Sequence[str], severity: int = 3, loader_options: LoaderOptions, corruption_versions: Mapping[str, str] | None = None, data_dir: str | os.PathLike[str] | None = None, topology: TopologySpec | None = None, cache: CachePolicy | None = None, sidecar: MetadataSidecar | None = None, pre_filter: MetadataFilter | None = None) -> PipelineBundle | list[PipelineBundle]`
       (returning a single `PipelineBundle` for `str` and `list[PipelineBundle]` for sequences, bumping default
       `_LEGACY_MINIC_VERSIONS` to `{"blur": "2.0.0", "digital": "2.0.0", "noise": "2.0.0", "weather": "2.0.0"}`) and
       the `modality="vision"` branch of
       `create_corruption_datasets(modality: Modality, source, split, spec: PipelineSpec, *, corruption_types: str | Sequence[str], severity: int = 3, loader_options: LoaderOptions, **kwargs) -> PipelineBundle | list[PipelineBundle]`
       (implemented via `(*args, **kwargs)` runtime dispatch behind typed `@overload`s).
1. **[`src/justdata/vision/host/geometry.py`](../../src/justdata/vision/host/geometry.py) [Create],
   [`src/justdata/vision/host/panoptic_targets.py`](../../src/justdata/vision/host/panoptic_targets.py) [Create],
   [`src/justdata/vision/host/semantic_targets.py`](../../src/justdata/vision/host/semantic_targets.py) [Create],
   [`src/justdata/vision/host/heatmaps.py`](../../src/justdata/vision/host/heatmaps.py) [Create],
   [`src/justdata/vision/host/colorspace.py`](../../src/justdata/vision/host/colorspace.py) [Create],
   [`src/justdata/vision/host/compositing.py`](../../src/justdata/vision/host/compositing.py) [Create],
   [`src/justdata/vision/host/horizon.py`](../../src/justdata/vision/host/horizon.py) [Create],
   [`src/justdata/vision/host/poisson.py`](../../src/justdata/vision/host/poisson.py) [Create],
   [`src/justdata/vision/host/corruptions/__init__.py`](../../src/justdata/vision/host/corruptions/__init__.py)
   [Create],
   [`src/justdata/vision/host/corruptions/registry.py`](../../src/justdata/vision/host/corruptions/registry.py)
   [Create],
   [`src/justdata/vision/host/corruptions/continuous.py`](../../src/justdata/vision/host/corruptions/continuous.py)
   [Create],
   [`src/justdata/vision/host/corruptions/standard.py`](../../src/justdata/vision/host/corruptions/standard.py)
   [Create],
   [`src/justdata/vision/host/corruptions/_conditions.py`](../../src/justdata/vision/host/corruptions/_conditions.py)
   [Create],
   [`src/justdata/vision/host/corruptions/atmosphere.py`](../../src/justdata/vision/host/corruptions/atmosphere.py)
   [Create], [`src/justdata/vision/host/corruptions/blur.py`](../../src/justdata/vision/host/corruptions/blur.py)
   [Create], [`src/justdata/vision/host/corruptions/digital.py`](../../src/justdata/vision/host/corruptions/digital.py)
   [Create],
   [`src/justdata/vision/host/corruptions/exposure.py`](../../src/justdata/vision/host/corruptions/exposure.py)
   [Create], [`src/justdata/vision/host/corruptions/lens.py`](../../src/justdata/vision/host/corruptions/lens.py)
   [Create], [`src/justdata/vision/host/corruptions/motion.py`](../../src/justdata/vision/host/corruptions/motion.py)
   [Create], [`src/justdata/vision/host/corruptions/noise.py`](../../src/justdata/vision/host/corruptions/noise.py)
   [Create],
   [`src/justdata/vision/host/corruptions/precipitation.py`](../../src/justdata/vision/host/corruptions/precipitation.py)
   [Create], [`src/justdata/vision/host/corruptions/water.py`](../../src/justdata/vision/host/corruptions/water.py)
   [Create], and
   [`src/justdata/vision/host/corruptions/weather.py`](../../src/justdata/vision/host/corruptions/weather.py) [Create]**
   - **Type / Scope:** JAX- and `scipy`-free dense geometry, compact targets, host restoration, and per-sample vision
     corruptions.
   - **Proposed Changes:**
     - [`justdata.vision.host.geometry`](../../src/justdata/vision/host/geometry.py): Reuse frozen `DenseGeometryConfig`
       (13 fields, defaulting `class_values=()` and accepting optional `eval_canvas`) and `PanopticGeometryConfig` (11
       spatial fields, accepting optional `eval_canvas`) with host `np.float64` coordinate math, 19-field v2
       `sample["geometry"]`, `version=1`/`2` geometry replay (`replay_dense_geometry`, `replay_panoptic_geometry`),
       `source_valid_mask`, `pixel_valid_mask`, `DenseGeometryTransform`, `PanopticGeometryTransform`,
       `PairedSegmentationCropTransform`, `PairedSegmentationEvalTransform`, `ValidateDenseSample`,
       `ValidatePanopticSample`, the functional helpers `sample_dense_geometry`, `sample_panoptic_geometry`,
       `center_dense_crop`, `validate_dense_sample`, `resolve_eval_canvas`, and `train_input_size` (the patch-aligned
       square training crop size for a `DenseGeometryConfig` or `PanopticGeometryConfig`; eval sizes come from
       `resolve_eval_canvas`), and PEP 562 lazy re-export of `decode_mask_png` from
       [`justdata.vision.host.decode`](../../src/justdata/vision/host/decode.py). Implement
       `dense_views_from_files(image_paths, config: DenseGeometryConfig, *, mask_paths=None, mask_dtype=np.uint8, seeds=None, eval_canvas=None, fixed_eval_canvas=False) -> tuple[FilePairRecordSource, DenseGeometryTransform]`
       and OpenCV `cv2.INTER_LINEAR` `restore_dense_scores(..., *, from_model_input=False)` /
       `restore_dense_predictions(..., *, from_model_input=False)` (chunked at `_CV2_MAX_CHANNELS = 512`). Implement
       `read_original_mask(source: RecordSource, index: int, *, key: str = "mask") -> np.ndarray`: return materialized
       2D integer ndarrays directly; for unmaterialized PNG bytes or paths, auto-detect 8-bit vs. 16-bit grayscale IHDR
       via `decode_mask_png` and squeeze `HW1 -> HW` for `"mask"`, or decode `"panoptic_mask"` via RGB PNG +
       `decode_panoptic_rgb` (`R + 256*G + 65536*B -> int64[H, W]`) or single-channel integer PNG when grayscale.
     - [`justdata.vision.host.panoptic_targets`](../../src/justdata/vision/host/panoptic_targets.py) &
       [`justdata.vision.host.semantic_targets`](../../src/justdata/vision/host/semantic_targets.py): Emit compact
       `target_index_map: int16[H, W]` (bounded by `_MAX_INT16_TARGETS = 32767`) and 1D target tables (panoptic packs
       active targets contiguously into `0..count-1` with 10 keys; semantic uses sparse `0..len(class_values)-1` slots
       with 7 keys) through `SemanticTargetsTransform` / `semantic_map_to_targets` / `with_semantic_targets` and
       `PanopticTargetsTransform` / `panoptic_map_to_targets` / `with_panoptic_targets`, plus
       `panoptic_map_to_semantic`, `validate_panoptic_sample`, and `decode_panoptic_rgb`
       (`R + 256*G + 65536*B -> int64[H, W]`) in `panoptic_targets.py`; `semantic_targets.py` also exports a NumPy
       `expand_target_index_map` mirroring the device op.
     - `justdata.vision.host` image helpers &
       [`justdata.vision.host.corruptions`](../../src/justdata/vision/host/corruptions/__init__.py): Port
       [`heatmaps.py`](../../src/justdata/vision/host/heatmaps.py) (`bboxes_to_heatmaps`, `bboxes_to_gaussian_heatmaps`;
       `splat_points` lives in [`filters.py`](../../src/justdata/vision/host/filters.py)),
       [`colorspace.py`](../../src/justdata/vision/host/colorspace.py) (`srgb_to_linear`, `linear_to_srgb`,
       `rgb_to_lab`, `lab_to_rgb`, `estimate_illuminant`, `MINKOWSKI_ORDER`, `GREY_EDGE_SIGMA_PER_1024_PX`),
       [`compositing.py`](../../src/justdata/vision/host/compositing.py) (`COMPOSITE_VERSION = "2.1.0"`,
       `BLENDING_MODES`, `PLACEMENT_SCALES`, `REFERENCE_WIDTH`, `LABEL_ALPHA_THRESHOLD`, `composite_instances`,
       `BlendingRule`, `PlacementRule`, `Instance`, `CompositeDescriptor`, `CompositeResult`, `PasteRecord`, Pillow
       `'F'` resizing), [`horizon.py`](../../src/justdata/vision/host/horizon.py) (`Horizon`, `horizon_coordinates`,
       `horizon_pixel_coordinates`), pure-NumPy `np.float64` [`poisson.py`](../../src/justdata/vision/host/poisson.py)
       (`seamless_clone`, `clone_region`, `clone_bounds`, `solve_poisson_dirichlet`, `ERODE_ITERATIONS`), and all **19**
       `2.0.0`-versioned vision corruption operators plus the continuous-strength / stack / registry API
       (`apply_corruption_at`, `apply_corruption_stack`, `VisionCorruptionTransform`, `VisionCorruptionStackTransform`,
       `CorruptionDescriptor`, `CorruptionRecord`, `CorruptionResult`, `StackStep`; registry functions
       `register_corruption`, `list_corruptions`, `list_corruption_versions`, `list_corruption_descriptors`,
       `get_corruption_descriptor`, `apply_corruption`, `apply_minic_corruption`, `corruption_view_descriptor`,
       `severity_table`, and `RegisteredVisionCorruption`; stack helpers `CorruptionStackRecord`,
       `CorruptionStackResult`, `corruption_stack_identity`, and `resolve_parameters`; plus the registry-module
       constants `AUXILIARY_INPUTS`, `INTERPOLATION_RULES`, `SPATIAL_SCALE_POLICIES`, and `EPISODE_SEED_SALT`, which
       `corruptions/__init__.py` does not re-export, and the operator-authoring helpers `draw_seed`, `rng_from_seed`,
       `unit_image`, `severity_row_parameters`, `select_mode`, and `render_unit_image`; registry type aliases
       `PlainValue`, `SeverityParameters`, `SeedKey`, `SeedLike`, and `CorruptionFn`; operator functions whose names
       differ from their registered names (`blur` -> `blur.defocus_blur`, `digital` -> `digital.pixelate`, `noise` ->
       `noise.gaussian_noise`, `weather` -> `weather.snow`, and `white_balance_warm`/`white_balance_cool` -> the private
       `exposure._white_balance`) and public kernels `motion.motion_kernel`, `atmosphere.estimate_airlight`,
       `atmosphere.plasma_field`, and the descriptor factory `_conditions.photometric_condition` (returning the
       `CorruptionDescriptor` shared by the continuous-strength photometric conditions in atmosphere, exposure, lens,
       motion, precipitation, and water); `corruptions/__init__.py` additionally re-exports `stable_int64_hash` and
       `Horizon`) to NumPy, OpenCV, and Pillow. Each operator module also exports its severity tables, frozen
       calibration constants (for example `GLITTER_*`, `DROPLET_*`, `RAIN_*`, `BLACKBODY_*`, `JPEG_QUALITY`,
       `DEFOCUS_ALIAS`, and `SNOW_PARAMS`), and `*_DESCRIPTOR` constants; these module constants are the source of truth
       for version `2.0.0` outputs.
1. **[`src/justdata/vision/device/targets.py`](../../src/justdata/vision/device/targets.py) [Create],
   [`src/justdata/vision/device/geometry.py`](../../src/justdata/vision/device/geometry.py) [Create],
   [`src/justdata/vision/eval_buckets.py`](../../src/justdata/vision/eval_buckets.py) [Create],
   [`src/justdata/vision/device/normalize.py`](../../src/justdata/vision/device/normalize.py) [Modify],
   [`src/justdata/vision/device/photometric.py`](../../src/justdata/vision/device/photometric.py) [Modify], and
   [`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py) [Modify]**
   - **Type / Scope:** Late device mask expansion, dense photometric/padding restoration, optional static upsampling,
     and bucketed evaluation builder (outside `src/justdata/vision/host/`).
   - **Proposed Changes:**
     - [`justdata.vision.device.targets`](../../src/justdata/vision/device/targets.py): Expand `target_index_map` to 4D
       `targets["masks"]` as the final `DeviceOp` (`ExpandTargetIndexMapOp`), masking sentinel `padding_mask == False`
       rows to `-1` (void) prior to expansion.
     - [`justdata.vision.device.normalize`](../../src/justdata/vision/device/normalize.py) &
       [`justdata.vision.device.photometric`](../../src/justdata/vision/device/photometric.py): Implement
       `source_valid_mask`-masked `adjust_contrast`
       (`jnp.sum(jnp.where(source_valid_mask, gray, 0.0)) / jnp.maximum(jnp.sum(source_valid_mask), 1.0)`) in
       `PhotometricDistortionOp` vs. unmasked `ColorJitterOp`; restore
       `(jnp.asarray(image_pad_value, dtype=jnp.float32) / 255.0)` on `~source_valid_mask[..., None]` whenever
       `spec.geometry.image_pad_mode == "CONSTANT"` both at `ScaleUint8ToFloat32` and at the end of
       `PhotometricDistortionOp` prior to `(x - mean) / std` channel normalization.
     - [`justdata.vision.host.auto_augment`](../../src/justdata/vision/host/auto_augment.py): Enforce non-recorded-only
       mask-synced affine RA/TA (forbidding affine RA/TA on recorded-geometry and panoptic specs).
     - [`justdata.vision.device.geometry`](../../src/justdata/vision/device/geometry.py): Add static-shape
       `upsample_logits_to_canvas(logits, canvas_size, *, channels_first=False, method="bilinear", antialias=False)`.
     - [`justdata.vision.eval_buckets`](../../src/justdata/vision/eval_buckets.py): Export `MAX_EVAL_BUCKETS = 6` and
       implement
       `load_bucketed_eval(source, split, spec, *, loader_options, buckets, data_dir=None, topology=None) -> list[tuple[tuple[int, int], PipelineBundle]]`
       (accepting manifest `height`/`width`, `image_height`/`image_width`, or 2+-element
       `original_size`/`image_shape`/`image_size`/`shape` keys and assigning records by minimum padding waste with
       aspect-ratio log-distance tie-break or closest aspect-ratio / largest fit-scale fallback).
1. **Slice 3 Tests & LaRS Examples [Modify]**
   - **Examples:** [`examples/vision/lars_local_inventory.py`](../../examples/vision/lars_local_inventory.py),
     [`examples/vision/lars_segmentation_presets_plot.py`](../../examples/vision/lars_segmentation_presets_plot.py)
     (executed by [`tests/test_lars_local_example.py`](../../tests/test_lars_local_example.py), importing
     `admit_inventory` and `open_inventory` from top-level `justdata`).
   - **Tests:** [`tests/test_compositing.py`](../../tests/test_compositing.py),
     [`tests/test_condition_corruptions.py`](../../tests/test_condition_corruptions.py),
     [`tests/test_corruptions.py`](../../tests/test_corruptions.py),
     [`tests/test_dense_geometry.py`](../../tests/test_dense_geometry.py),
     [`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py) (retaining the OpenCV 5 `mask.copy()` oracle
     and existing tolerance while replacing `tf.image.resize` in `_smooth()` with
     `cv2.resize(..., interpolation=cv2.INTER_LINEAR)`),
     [`tests/test_identity_sidecars.py`](../../tests/test_identity_sidecars.py),
     [`tests/test_lars_local_example.py`](../../tests/test_lars_local_example.py),
     [`tests/test_loader.py`](../../tests/test_loader.py),
     [`tests/test_panoptic_targets.py`](../../tests/test_panoptic_targets.py),
     [`tests/test_pipeline_contracts.py`](../../tests/test_pipeline_contracts.py),
     [`tests/test_presets.py`](../../tests/test_presets.py), [`tests/test_registry.py`](../../tests/test_registry.py),
     [`tests/test_segmentation.py`](../../tests/test_segmentation.py),
     [`tests/test_segmentation_presets.py`](../../tests/test_segmentation_presets.py),
     [`tests/test_semantic_targets.py`](../../tests/test_semantic_targets.py).
1. **Slice 3 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest`.

#### Slice 4 — Acoustic Host, Acoustic Device & Zero-TensorFlow Packaging

The deterministic [`tests/fixtures/v1_7_reference.npz`](../../tests/fixtures/v1_7_reference.npz) (`< 2 MiB`, generated
from the `v1.7.0` tag) captures fixed seed-`0` synthetic inputs and v1.7.0 outputs over a `64` × `64` × `3` `uint8` RGB
image, `64` × `64` `uint8` class mask, `32` × `32` × `4` `float32` dense score tensor, `4` × `16` × `8` `float64`
Welford feature batch, and severity `1..5` reference corruptions, so
[`tests/test_v1_numerical_parity.py`](../../tests/test_v1_numerical_parity.py) verifies v1.7.0-vs-v2.0 deterministic
parity without TensorFlow installed.

1. **[`src/justdata/acoustic/__init__.py`](../../src/justdata/acoustic/__init__.py) [Modify],
   [`src/justdata/acoustic/configs.py`](../../src/justdata/acoustic/configs.py) [Modify],
   [`src/justdata/acoustic/datasets.py`](../../src/justdata/acoustic/datasets.py) [Modify],
   [`src/justdata/acoustic/presets.py`](../../src/justdata/acoustic/presets.py) [Modify],
   [`src/justdata/acoustic/dcase2025.py`](../../src/justdata/acoustic/dcase2025.py) [Modify],
   [`src/justdata/acoustic/schema.py`](../../src/justdata/acoustic/schema.py) [Modify],
   [`src/justdata/acoustic/evals.py`](../../src/justdata/acoustic/evals.py) [Modify],
   [`src/justdata/acoustic/stats.py`](../../src/justdata/acoustic/stats.py) [Modify], and
   [`src/justdata/corruptions.py`](../../src/justdata/corruptions.py) [Modify]**
   - **Type / Scope:** Eager JAX-free acoustic registration, lazy PEP 562 acoustic API, non-`host/` DCASE/stats
     orchestrators, and acoustic corruption dispatch.
   - **Proposed Changes:**
     - [`justdata.acoustic.__init__`](../../src/justdata/acoustic/__init__.py): On `import justdata.acoustic`, eagerly
       import JAX-free [`justdata.acoustic.configs`](../../src/justdata/acoustic/configs.py),
       [`justdata.acoustic.datasets`](../../src/justdata/acoustic/datasets.py),
       [`justdata.acoustic.presets`](../../src/justdata/acoustic/presets.py),
       [`justdata.acoustic.schema`](../../src/justdata/acoustic/schema.py), and
       [`justdata.acoustic.evals`](../../src/justdata/acoustic/evals.py) (satisfying the [`AGENTS.md`](../../AGENTS.md)
       registration contract without importing `jax`), while keeping `"host"`, `"device"`, and JAX bundle orchestrators
       (`corruptions`, `dcase2025`, `stats`) lazy behind PEP 562 `__getattr__` (`DCASE_CLASSES` lives in
       [`justdata.acoustic.presets`](../../src/justdata/acoustic/presets.py) and is re-exported by
       [`_dcase.py`](../../src/justdata/acoustic/host/sources/_dcase.py) so `import justdata.acoustic` keeps
       `justdata.acoustic.host`, `justdata.acoustic.host.sources`, `justdata.acoustic.device`, `jax`, `jaxlib`, `scipy`,
       and `grain` absent from `sys.modules` until accessed). Re-export `MetadataFilter`, `filter_by_metadata`, and
       `groupby_metadata` from [`justdata.core.filters`](../../src/justdata/core/filters.py), the 12 augmentation
       `*Config` dataclasses from [`justdata.acoustic.configs`](../../src/justdata/acoustic/configs.py), and all 25
       JAX-free model-family builders (20 `AudioPreset` builders + 5 `FrontendConfig` builders) and shared constants
       (`AST_REFERENCE_COMMIT`, `AST_RECIPE_CONFIGS`, `AST_MIX_LABEL`, `AST_MIX_LAMBDA`, `AST_MIX_WAVEFORM`,
       `PATCH_GRID`, `PATCHOUT`, `DCASE_CLASSES`) from
       [`justdata.acoustic.presets`](../../src/justdata/acoustic/presets.py), the single definition of the `AST_MIX_*`
       keys that `justdata.acoustic.device.compat.ast` imports.
     - [`justdata.acoustic.configs`](../../src/justdata/acoustic/configs.py): Inherit `AudioPreset` (15 fields: `name`,
       `input_duration`, `target_sample_rate`, `preprocess`, `segment`, `frontend`, `label_transform`, `layout`,
       `output_key=None`, `static_shape=None`, `dtype="float32"`, `train_augment={}`, `eval_views={}`, `metadata={}`,
       `augment_eval=False`, removing runtime-owned `metadata_mode` now owned solely by `LoaderOptions`) from
       `justdata.core.specs.PipelineSpec` alongside frozen config dataclasses `AudioPreprocessConfig` (9 fields),
       `SegmentStrategyConfig` (11 fields), `STFTConfig` (13 fields, with `window: WindowKind = "hann"`), `MelConfig` (6
       fields), `LogCompressionConfig` (10 fields), `FeatureNormConfig` (7 fields), `FrontendConfig` (6 fields), and
       `LabelTransformConfig` (9 fields), and implement
       `compile(mode, *, start_cutpoint=None, mixing_scope="per_device", data_shards=1) -> PipelinePlan` (supporting
       pre-STFT `WavMix`/`ASTMixWaveformsOp`, exact AST ordering, canonical rank-4 `[B, T, F, C]` / rank-3 `[B, T, C]`
       `device_frontend` and `[B, V, T, C]` `multi_crop` schemas, `efficientat_logmel` `eff_samples = max(T - 1, 0)`
       frame-count accounting, and `"host_preprocessed"`, `"host_ready"`, and `"device_frontend"`) plus
       `backend_versions()` (reporting installed `"soundfile"`, `"soxr"`, and `"av"` via `importlib.metadata`). Relocate
       all 12 frozen augmentation `*Config` dataclasses (`RandomGainConfig(prob, min_db, max_db)`,
       `RandomTimeShiftConfig(prob, max_shift_seconds, mode)`,
       `AdditiveNoiseConfig(prob, snr_db_min, snr_db_max, noise_kind)`,
       `RandomClippingConfig(prob, min_threshold, max_threshold)`,
       `DynamicRangeCompressionConfig(prob, threshold_db_min, threshold_db_max, ratio_min, ratio_max)`,
       `RIRConvolutionConfig(prob, rir_dataset, normalize_ir, compensate_delay)`, `SpeedPerturbConfig(prob, rates)`,
       `CodecSimulationConfig(prob, codec, bitrate)`, `AudioMixupConfig(alpha, prob, label_mode)`,
       `AudioWavMixConfig(alpha, prob)`, `AudioCutMixSpecConfig(alpha, prob, axes)`,
       `AudioBatchMixStyleConfig(prob, mix)`) and `expected_audio_static_shape` here, alongside the shape and key
       helpers `compute_num_frames` (the single definition, re-exported by
       [`justdata.acoustic.device.frontends.stft`](../../src/justdata/acoustic/device/frontends/stft.py)),
       `unbatched_shape_for_layout`, `frontend_output_kind`, and `default_output_key`, and the public `Literal` aliases
       `AudioLayout`, `OutputKind`, `AudioDtype`, `SegmentPadMode`, `DurationPolicy`, `LabelTransformMode`,
       `ResamplerMode`, `FilterbankImpl`, `AudioDomain`, `ShiftMode`, `NoiseKind`, `CodecKind`, `CutMixAxes`,
       `MixStyleMode`, `TrainSegmentMode`, `EvalSegmentMode`, `PadPosition`, `FeatureNormKind`, `PresetChannelStrategy`
       (the 4 channel strategies `AudioPreprocessConfig` exposes), `WaveformNormalization`, `WindowKind`, `STFTPadMode`,
       `MelScale`, `MelNorm`, `LogKind`, and `FrontendName`, which the config fields use and the host and device modules
       (`segment`, `waveform_augment`, `resampling` as `ResampleMethod`, `labels` as `AudioLabelMode`, `normalization`,
       `augment.batch`, and `layouts`, which also re-exports `unbatched_shape_for_layout`) import instead of redefining.
       Change `AudioPreprocessConfig.resampler` to `Literal["soxr", "identity"] = "soxr"` across all 27 built-in
       acoustic presets (including `dcase2025_task1_native_44k_1s`). Change `MelConfig.filterbank_impl` to
       `Literal["kaldi_compatible", "slaney", "htk", "torchaudio", "efficientat_kaldi"] = "kaldi_compatible"` (updating
       `panns_frontend()` from `"librosa"` to `"slaney"`).
     - [`justdata.acoustic.presets`](../../src/justdata/acoustic/presets.py) &
       [`justdata.acoustic.datasets`](../../src/justdata/acoustic/datasets.py): Consolidate all 27 built-in presets—7
       generic presets (`audio_default_16k_waveform`, `audio_default_32k_logmel64`, `audio_default_32k_logmel128`,
       `audioset_32k_10s_logmel128`, `audioset_32k_10s_logmel64`, `audioset_16k_10s_logmel64`,
       `dcase2025_task1_native_44k_1s`) plus 20 model-family `AudioPreset` builders (`ast_audioset_16k_10s_fbank128`,
       `ast_esc50_16k_5s_fbank128`, `ast_speechcommands_16k_1s_fbank128`, `ced_{tiny,mini,small,base}_16k_logmel64`,
       `dcase2025_task1_ced_16k_1s`, `efficientat_32k_10s_logmel128`, `dymn_32k_10s_logmel128`,
       `dcase2025_task1_{efficientat,dymn}_32k_1s`, `dcase2025_task1_efficientat_32k_1s_{zero_pad,repeat}_to_10s`,
       `passt_32k_10s_logmel128`, `dcase2025_task1_passt_32k_1s`,
       `dcase2025_task1_passt_32k_1s_{zero_pad,repeat}_to_10s`, `panns_cnn14_{16k,32k}_10s_logmel64`)—and all 5
       `FrontendConfig` builders (`ast_frontend`, `ced_frontend`, `efficientat_frontend`, `panns_frontend`,
       `passt_frontend`) plus shared model-family constants directly into JAX-free
       [`justdata.acoustic.presets`](../../src/justdata/acoustic/presets.py) (retiring v1 `ast_pipeline` with v1
       `DataPipeline` factories); export all 6 task constants (`AUDIO_CLASSIFICATION_SINGLE_LABEL`,
       `AUDIO_CLASSIFICATION_MULTI_LABEL`, `AUDIO_EVENT_DETECTION`, `AUDIO_RETRIEVAL`, `AUDIO_SELF_SUPERVISED`,
       `AUDIO_TEXT_PAIR`) and register all 4 acoustic `DatasetInfo` records (`esc50`, `speech_commands`, `audioset`,
       `dcase2025_task1`) plus URI loaders (`"hf_audio:"`, `"local_audio:"`, `"dcase2025:"` / `"dcase2025_task1"`) in
       [`justdata.acoustic.datasets`](../../src/justdata/acoustic/datasets.py).
     - [`justdata.acoustic.schema`](../../src/justdata/acoustic/schema.py) &
       [`justdata.acoustic.evals`](../../src/justdata/acoustic/evals.py): Export all 18 canonical schema constants
       (`AUDIO`, `CLIP_ID`, `DATASET`, `DURATION`, `END_TIME`, `EXAMPLE_ID`, `FEATURES`, `FILENAME`, `LABEL`,
       `METADATA`, `ORIGINAL_SAMPLE_RATE`, `PATH`, `SAMPLE_RATE`, `SOURCE_ID`, `SPLIT`, `START_TIME`, `WAVEFORM`,
       `WAVEFORM_LENGTH`) and `AudioSample` (adding `waveform_length: NotRequired[Any]`) in
       [`schema.py`](../../src/justdata/acoustic/schema.py) with no `jax` import
       ([`host/adapters.py`](../../src/justdata/acoustic/host/adapters.py) imports and re-exports these constants);
       retain all 4 pure-NumPy metrics (`confusion_matrix`, `macro_classwise_accuracy`, `per_device_accuracy`,
       `per_scene_accuracy`) in [`evals.py`](../../src/justdata/acoustic/evals.py).
     - [`justdata.acoustic.dcase2025`](../../src/justdata/acoustic/dcase2025.py): Re-export the JAX-free split-safety,
       adapter, and parser symbols (`DCASE2025RecordSource`, `DCASE2025Task1Adapter`, `dcase2025_task1_adapter`,
       `load_dcase2025_task1_splits`, `SplitLeakageError`, `allow_stats_on_split`, `assert_stats_allowed`, etc.) from
       [`justdata.acoustic.host.sources.dcase2025`](../../src/justdata/acoustic/host/sources/dcase2025.py), and
       implement
       `make_source_dataset(dataset: str = "dcase2025_task1", split: str = "dev_train_25", source_domain: Mapping[str, Any] | None = None, spec: AudioPreset | str = "dcase2025_task1_efficientat_32k_1s", *, global_batch_size: int = 32, loader_options: LoaderOptions | None = None, allow_stats: bool = True, allow_override: bool = False, data_dir: str | os.PathLike[str] | None = None, topology: TopologySpec | None = None, cache: CachePolicy | None = None, sidecar: MetadataSidecar | None = None, pre_filter: MetadataFilter | None = None) -> PipelineBundle`
       (and symmetric `make_target_dataset` defaulting `split="dev_test"`, `target_domain=None`, `allow_stats=False`).
       When `loader_options is None`, default `mode="train"` on source `"dev_train_25"` and `mode="eval"` otherwise;
       honor `loader_options.mode` verbatim when supplied; enforce
       `assert_stats_allowed(split, allow_override=allow_override)` when `allow_stats=True`; compose `source_domain` (or
       `target_domain`) with `pre_filter` via `filter_by_metadata(**source_domain) & pre_filter` (or
       `filter_by_metadata(**target_domain) & pre_filter`) when both are provided.
     - [`justdata.acoustic.stats`](../../src/justdata/acoustic/stats.py) &
       [`justdata.corruptions`](../../src/justdata/corruptions.py) (acoustic branch): Implement
       `compute_feature_stats(bundle, *, feature_key="features", axes: Sequence[str | int] = ("time",), groupby="device", cutpoint="device_frontend", allow_override=False)`
       (defaulting `feature_key="features"` because all acoustic frontends emit `"features"` at
       `cutpoint="device_frontend"` prior to final `output_key` layout remapping) enforcing
       `assert_stats_allowed(split, allow_override=allow_override)` on known DCASE splits or `DCASE2025RecordSource`
       instances before delegating to `justdata.jax.stats.compute_feature_stats`; wire
       `create_corruption_datasets(modality="acoustic", ...)` to
       `justdata.acoustic.corruptions.create_audio_corruption_datasets`.
1. **[`src/justdata/acoustic/corruptions.py`](../../src/justdata/acoustic/corruptions.py) [Create]**
   - **Type / Scope:** Non-`host/` acoustic corruption bundle builder, frozen corruption specs, and public re-exports.
   - **Proposed Changes:**
     - Define `CorruptedAudioSpec` (`corruption_domain: AudioDomain = "waveform"`, rejecting `"spectrogram"` with a
       `ValueError` that points to `create_audio_corruption_datasets`) and `CorruptedSpectrogramSpec`, and export
       `apply_audio_corruption`, `create_audio_corruption_datasets`, `get_audio_corruption`, `has_audio_corruption`,
       `list_audio_corruption_versions`, `list_audio_corruptions`, and `register_audio_corruption` via `__all__`
       (re-exporting JAX-free `"2.0.0"`-versioned operators and registry helpers from
       `justdata.acoustic.host.corruptions`).
     - Implement `create_audio_corruption_datasets` with keyword parameters `corruption_types`, `severity=3`,
       `loader_options`, `corruption_domain: AudioDomain = "waveform"`, `corruption_configs=None`,
       `corruption_versions=None`, `data_dir: str | os.PathLike[str] | None = None`, `topology=None`, `cache=None`,
       `cache_dir: str | os.PathLike[str] | None = None`, `sidecar=None`, and `pre_filter=None` (prepending waveform
       corruptions before `host.augment` via `CorruptedAudioSpec` and rejecting `cache_dir` on waveform domain).
     - For `corruption_domain == "spectrogram"`, require `loader_options.mode == "eval"` and
       `topology.process_count == 1`, raise `ValueError` if both `cache` and `cache_dir` are `None` or both are
       supplied, default `cache_dir` to
       `CachePolicy(Path(cache_dir) / "spectrogram_base", max_bytes=32 * 1024**3, max_examples=1_000_000)`, enforce
       `raw_waveform` rejection and `spec.output_key or default_output_key(spec.frontend)` lookup when
       `isinstance(spec, AudioPreset)` (falling back unconditionally to `output_key = "features"` for non-`AudioPreset`
       `PipelineSpec` subclasses), materialize the full deterministic eval `DeviceStage` once via
       [`justdata.jax.etl`](../../src/justdata/jax/etl.py), apply host NumPy `apply_audio_corruption` via
       `CorruptedSpectrogramSpec` to that `output_key`, and attach an empty `DeviceStage(())` to each returned
       `PipelineBundle`.
1. **[`src/justdata/acoustic/host/__init__.py`](../../src/justdata/acoustic/host/__init__.py) [Create],
   [`src/justdata/acoustic/host/adapters.py`](../../src/justdata/acoustic/host/adapters.py) [Create],
   [`src/justdata/acoustic/host/decoding.py`](../../src/justdata/acoustic/host/decoding.py) [Create],
   [`src/justdata/acoustic/host/resampling.py`](../../src/justdata/acoustic/host/resampling.py) [Create],
   [`src/justdata/acoustic/host/channel.py`](../../src/justdata/acoustic/host/channel.py) [Create],
   [`src/justdata/acoustic/host/preprocessing.py`](../../src/justdata/acoustic/host/preprocessing.py) [Create],
   [`src/justdata/acoustic/host/_signal.py`](../../src/justdata/acoustic/host/_signal.py) [Create],
   [`src/justdata/acoustic/host/segment.py`](../../src/justdata/acoustic/host/segment.py) [Create],
   [`src/justdata/acoustic/host/eval_views.py`](../../src/justdata/acoustic/host/eval_views.py) [Create],
   [`src/justdata/acoustic/host/metadata.py`](../../src/justdata/acoustic/host/metadata.py) [Create],
   [`src/justdata/acoustic/host/waveform_augment.py`](../../src/justdata/acoustic/host/waveform_augment.py) [Create],
   [`src/justdata/acoustic/host/corruptions/__init__.py`](../../src/justdata/acoustic/host/corruptions/__init__.py)
   [Create], [`src/justdata/acoustic/host/corruptions/codec.py`](../../src/justdata/acoustic/host/corruptions/codec.py)
   [Create],
   [`src/justdata/acoustic/host/corruptions/device.py`](../../src/justdata/acoustic/host/corruptions/device.py)
   [Create],
   [`src/justdata/acoustic/host/corruptions/dynamics.py`](../../src/justdata/acoustic/host/corruptions/dynamics.py)
   [Create],
   [`src/justdata/acoustic/host/corruptions/filters.py`](../../src/justdata/acoustic/host/corruptions/filters.py)
   [Create], [`src/justdata/acoustic/host/corruptions/noise.py`](../../src/justdata/acoustic/host/corruptions/noise.py)
   [Create],
   [`src/justdata/acoustic/host/corruptions/registry.py`](../../src/justdata/acoustic/host/corruptions/registry.py)
   [Create],
   [`src/justdata/acoustic/host/corruptions/reverb.py`](../../src/justdata/acoustic/host/corruptions/reverb.py)
   [Create],
   [`src/justdata/acoustic/host/corruptions/timefreq.py`](../../src/justdata/acoustic/host/corruptions/timefreq.py)
   [Create], [`src/justdata/acoustic/host/sources/__init__.py`](../../src/justdata/acoustic/host/sources/__init__.py)
   [Create], [`src/justdata/acoustic/host/sources/hf.py`](../../src/justdata/acoustic/host/sources/hf.py) [Create],
   [`src/justdata/acoustic/host/sources/local.py`](../../src/justdata/acoustic/host/sources/local.py) [Create],
   [`src/justdata/acoustic/host/sources/_manifests.py`](../../src/justdata/acoustic/host/sources/_manifests.py)
   [Create], [`src/justdata/acoustic/host/sources/dcase2025.py`](../../src/justdata/acoustic/host/sources/dcase2025.py)
   [Create], and [`src/justdata/acoustic/host/sources/_dcase.py`](../../src/justdata/acoustic/host/sources/_dcase.py)
   [Create]**
   - **Type / Scope:** JAX- and `scipy`-free acoustic host modules.
   - **Proposed Changes:**
     - [`justdata.acoustic.host.adapters`](../../src/justdata/acoustic/host/adapters.py): Provide canonical waveform and
       metadata normalization (`AcousticAdapter`, `AdaptAcousticRecordTransform`, `NormalizeAcousticRecord`,
       `adapt_acoustic_sample`, `acoustic_source_adapter`, `esc50_adapter`, `speech_commands_adapter`,
       `audioset_adapter`, `ensure_audio_rank`, `to_float32_waveform`, `standardize_waveform_layout`, `infer_duration`,
       `make_audio_metadata`, `slice_waveform_window`) and the `LayoutHint` alias (`"tc"`, `"ct"`, `"t"`, `"auto"`).
     - [`justdata.acoustic.host.decoding`](../../src/justdata/acoustic/host/decoding.py) &
       [`justdata.acoustic.host.resampling`](../../src/justdata/acoustic/host/resampling.py): Scope `AudioDecoder` to
       [`decoding.py`](../../src/justdata/acoustic/host/decoding.py) (sniffing magic bytes for
       WAVE/FLAC/OGG/MP4/WebM/AAC, using GIL-releasing `soundfile` with `LibsndfileError` fallback to optional
       `[acoustic-ffmpeg]` `av` demuxer, and enforcing a 256 MiB / 67,108,864 total `float32` sample budget,
       `_MAX_DECODED_AUDIO_SAMPLES = 67_108_864`, via header inspection and bounded chunk reads); implement direct
       `soxr` (`quality="HQ"`) resampling in [`resampling.py`](../../src/justdata/acoustic/host/resampling.py). The two
       modules also export the `DecodeAudioTransform` / `ResampleAudioTransform` host transforms, the functional
       `decode_audio_{bytes,file,payload}`, `decode_wav_{bytes,file}`, and `resample_{waveform,sample}` helpers, and the
       `MAX_DECODED_AUDIO_{BYTES,SAMPLES}`, `SOUNDFILE_EXTENSIONS`, `AV_EXTENSIONS`, and `VALID_RESAMPLE_METHODS`
       constants.
     - [`justdata.acoustic.host.channel`](../../src/justdata/acoustic/host/channel.py),
       [`justdata.acoustic.host.preprocessing`](../../src/justdata/acoustic/host/preprocessing.py),
       [`justdata.acoustic.host._signal`](../../src/justdata/acoustic/host/_signal.py) &
       [`justdata.acoustic.host.segment`](../../src/justdata/acoustic/host/segment.py): Implement the 7 pure-NumPy
       channel-strategy names (`mono_mean`, `mono_mix`, `mono_left`, `mono_right`, `first`, `index`, `keep`; 5
       implementations, with `mono_mean` aliasing `mono_mix` and `mono_left` aliasing `first`; declared by the
       `ChannelStrategy` alias and its `VALID_CHANNEL_STRATEGIES` set), plus `ChannelSelectTransform`;
       `AudioPreprocessConfig.channel_strategy` exposes only `mono_mean`, `mono_left`, `mono_right`, and `keep` to
       presets), `PreprocessWaveformTransform` (built by `make_preprocessing`; combining channel selection via
       `apply_channel_strategy`, `soxr` resampling, `remove_dc_offset`, `normalize_waveform` `"none"`/`"peak"`/`"rms"`
       (the `WaveformNormMode` alias) rejecting `"lufs"` with `ValueError`, and `clip_value` inside
       `HostStage.preprocess` in [`preprocessing.py`](../../src/justdata/acoustic/host/preprocessing.py)), shared DSP
       helpers `_fit_length`, `_convolve_channels` (`np.fft.rfft`/`irfft`), `_normalize_noise`, `_add_at_snr`,
       `_pink_noise`, and `_resize_time` ([`_signal.py`](../../src/justdata/acoustic/host/_signal.py)), and
       [`segment.py`](../../src/justdata/acoustic/host/segment.py) (`segment_waveform`, `SegmentWaveformTransform`,
       running *after* waveform augmentations in `HostStage.augment`, targeting `segment.clip_duration * sr` for non-AST
       presets, emitting `waveform_length: int32`, zero-padding short clips `<= n_fft // 2` up to `n_fft // 2 + 1`
       before reflect STFT framing, and sizing AST static waveform buffers to
       `T = max(int(round(input_duration * sr)), (target_length - 1) * hop_length + win_length)` with
       `waveform_length = min(raw_len, T)`; the reflect-length guard is exposed as `min_reflect_stft_length` /
       `ensure_min_reflect_length` alongside `pad_waveform` and the `VALID_PAD_MODES`, `VALID_PAD_POSITIONS`,
       `VALID_TRAIN_MODES`, `VALID_EVAL_MODES`, and `VALID_DURATION_POLICIES` constants).
     - [`justdata.acoustic.host.eval_views`](../../src/justdata/acoustic/host/eval_views.py) &
       [`justdata.acoustic.host.metadata`](../../src/justdata/acoustic/host/metadata.py): Emit rank-4 `[B, V, T, C]`
       (plus `"view_metadata"`) for `multi_crop` inside static batched `PipelineBundle`s while rejecting `sliding` in
       static batched `PipelineBundle`s and exposing host-level `sliding` via `generate_eval_views`, `segment_waveform`,
       `make_eval_views(..., allow_sliding=True)`, and `SegmentWaveformTransform(..., allow_sliding=True)`; export
       `AudioEvalViewsTransform` (aliased as `EvalViewsTransform` and `MultiCropEvalViewsTransform`, with fields typed
       by the `StaticEvalMode` and `StaticPadPosition` aliases) and `validate_static_eval_views`; port
       `MetadataEncoder`, `EncodeAcousticMetadataTransform`, and `project_acoustic_metadata` to pure NumPy in
       [`metadata.py`](../../src/justdata/acoustic/host/metadata.py), which re-exports `python_value`,
       `stable_int64_hash`, `numeric_metadata`, `MetadataMode`, and `VALID_METADATA_MODES` from
       [`justdata.core.metadata`](../../src/justdata/core/metadata.py) and wraps the core `apply_metadata_mode` with
       mode validation and a copy of the input sample; keep
       [`acoustic/host/__init__.py`](../../src/justdata/acoustic/host/__init__.py) and
       [`acoustic/host/sources/__init__.py`](../../src/justdata/acoustic/host/sources/__init__.py) lazy behind PEP 562
       `__getattr__`.
     - [`justdata.acoustic.host.waveform_augment`](../../src/justdata/acoustic/host/waveform_augment.py) &
       [`justdata.acoustic.host.corruptions`](../../src/justdata/acoustic/host/corruptions/__init__.py): Port all 28
       waveform-augmentation exports (transforms `RandomGain`, `RandomTimeShift`, `AdditiveNoise`, `RandomClipping`,
       `DynamicRangeCompression`, `RIRConvolution`, `SpeedPerturb`, `CodecSimulation`, `PolarityInversion`, `RandomCrop`
       plus functional/builder helpers `apply_waveform_augmentations`, `build_waveform_augment_transforms`,
       `normalize_waveform_augment_specs`, `colored_noise`, `make_colored_noise`, and the functional forms
       `random_gain`, `time_shift`, `additive_noise`, `random_clipping`, `rir_convolution`, `speed_perturb`,
       `codec_simulation`, `polarity_inversion`, `random_crop`, and `dynamic_range_compression`, plus the `NoiseKind`,
       `ShiftMode`, and `CodecKind` aliases re-exported from `configs.py`; the corruption registry also exports
       `RegisteredAudioCorruption`, `SeverityTable`, `CorruptionDomain` (the `configs.AudioDomain` alias, also used by
       the batch mixers' `input_kind`), `AudioCorruptionFn`, and `identity_corruption`, and each operator module its
       severity constants) and all **18** `2.0.0`-versioned audio corruption operators (`identity`, `codec_compression`,
       `resampling_degradation`, `device_ir`, `clipping`, `dynamic_range_compression`, `low_pass`, `high_pass`,
       `band_pass`, `equalization_tilt`, `additive_white_noise`, `additive_pink_noise`, `additive_brown_noise`,
       `background_noise`, `reverb_rir`, `time_stretch`, `pitch_shift`, `packet_dropout_gaps`, plus
       `DEFAULT_AUDIO_CORRUPTION_VERSION`, `resolve_audio_corruption_version`, `corruption_uses_randomness`) to pure
       NumPy with no `justdata.jax` imports.
     - `justdata.acoustic.host.sources`: Implement [`hf.py`](../../src/justdata/acoustic/host/sources/hf.py)
       (`HFAudioRecordSource`, `load_huggingface_audio_splits`, forcing `Audio(decode=False)` and deferring
       `soundfile`/`soxr` imports to record-decode calls so importing
       [`justdata.acoustic.host.sources.hf`](../../src/justdata/acoustic/host/sources/hf.py) in an `[hf]`-only venv
       requires only `datasets`), [`local.py`](../../src/justdata/acoustic/host/sources/local.py)
       (`LocalAudioRecordSource`, `load_local_audio_manifest_splits`, resolving directory `manifest.{csv,jsonl}` /
       `metadata.{csv,jsonl}` and coalescing split/path/label/clip_id/source_id/start_time/end_time columns via
       [`_manifests.py`](../../src/justdata/acoustic/host/sources/_manifests.py) supporting CSV/TSV/TAB/JSONL), and
       JAX-free [`dcase2025.py`](../../src/justdata/acoustic/host/sources/dcase2025.py) (with
       [`_dcase.py`](../../src/justdata/acoustic/host/sources/_dcase.py) re-exporting `DCASE_CLASSES` from
       [`presets.py`](../../src/justdata/acoustic/presets.py)) providing `DCASE2025RecordSource`,
       `DCASE2025Task1Adapter`, `dcase2025_task1_adapter`, `load_dcase2025_task1_splits`, manifest/row parsers
       `parse_scene_from_row`, `parse_device_from_row`, `parse_city_from_row`, and `parse_source_recording_id`,
       device/split tables `known_train_devices`, `real_devices`, `simulated_devices`, and `allow_stats_on_split`,
       `SplitLeakageError`, and `assert_stats_allowed`; the package also re-exports `source_cache_dir` from
       [`justdata.core.sources`](../../src/justdata/core/sources.py).
1. **[`src/justdata/acoustic/device/__init__.py`](../../src/justdata/acoustic/device/__init__.py) [Create],
   [`src/justdata/acoustic/device/frontends/__init__.py`](../../src/justdata/acoustic/device/frontends/__init__.py)
   [Create], [`src/justdata/acoustic/device/frontends/stft.py`](../../src/justdata/acoustic/device/frontends/stft.py)
   [Create], [`src/justdata/acoustic/device/frontends/mel.py`](../../src/justdata/acoustic/device/frontends/mel.py)
   [Create], [`src/justdata/acoustic/device/frontends/log.py`](../../src/justdata/acoustic/device/frontends/log.py)
   [Create], [`src/justdata/acoustic/device/frontends/mfcc.py`](../../src/justdata/acoustic/device/frontends/mfcc.py)
   [Create], [`src/justdata/acoustic/device/frontends/pcen.py`](../../src/justdata/acoustic/device/frontends/pcen.py)
   [Create], [`src/justdata/acoustic/device/frontends/kaldi.py`](../../src/justdata/acoustic/device/frontends/kaldi.py)
   [Create], [`src/justdata/acoustic/device/frontends/ast.py`](../../src/justdata/acoustic/device/frontends/ast.py)
   [Create], [`src/justdata/acoustic/device/compat/__init__.py`](../../src/justdata/acoustic/device/compat/__init__.py)
   [Create], [`src/justdata/acoustic/device/compat/ast.py`](../../src/justdata/acoustic/device/compat/ast.py) [Create],
   [`src/justdata/acoustic/device/compat/efficientat.py`](../../src/justdata/acoustic/device/compat/efficientat.py)
   [Create],
   [`src/justdata/acoustic/device/augment/__init__.py`](../../src/justdata/acoustic/device/augment/__init__.py)
   [Create],
   [`src/justdata/acoustic/device/augment/spectrogram.py`](../../src/justdata/acoustic/device/augment/spectrogram.py)
   [Create],
   [`src/justdata/acoustic/device/augment/patchout.py`](../../src/justdata/acoustic/device/augment/patchout.py)
   [Create], [`src/justdata/acoustic/device/augment/batch.py`](../../src/justdata/acoustic/device/augment/batch.py)
   [Create], [`src/justdata/acoustic/device/normalization.py`](../../src/justdata/acoustic/device/normalization.py)
   [Create], [`src/justdata/acoustic/device/layouts.py`](../../src/justdata/acoustic/device/layouts.py) [Create],
   [`src/justdata/acoustic/device/labels.py`](../../src/justdata/acoustic/device/labels.py) [Create], and
   [`src/justdata/acoustic/device/pipelines.py`](../../src/justdata/acoustic/device/pipelines.py) [Create]**
   - **Type / Scope:** Pure-JAX acoustic `DeviceOp`s (omitting empty `src/justdata/acoustic/device/compat/ced.py`,
     `src/justdata/acoustic/device/compat/panns.py`, and `src/justdata/acoustic/device/compat/passt.py` since their
     builders are JAX-free in [`justdata.acoustic.presets`](../../src/justdata/acoustic/presets.py)).
   - **Proposed Changes:**
     - [`justdata.acoustic.device.frontends`](../../src/justdata/acoustic/device/frontends/__init__.py): Export
       `DEVICE_FRONTENDS`, `get_device_frontend`, and `AcousticFrontendOp`. Precompute all 4 STFT windows (`hann`,
       `hamming`, `povey`, `rectangular`) and all 5 mel filterbanks (`kaldi_compatible`, `slaney`, `htk`, `torchaudio`,
       `efficientat_kaldi`) in host `np.float64` before casting to `jnp.float32`. For `"slaney"`, compute piecewise
       linear-below-`1000.0 Hz` (`f_sp = 200.0 / 3.0`) and log-above-`1000.0 Hz` (`logstep = np.log(6.4) / 27.0`) bin
       edges over `np.linspace(0.0, sr / 2.0, 1 + n_fft // 2, dtype=np.float64)` in `[num_bins, n_mels]` layout with
       Slaney area normalization `enorm = 2.0 / (upper - lower)` broadcast as `enorm[None, :]` (`slaney_norm=True`
       regardless of `MelConfig.mel_norm`). For MFCC
       ([`mfcc.py`](../../src/justdata/acoustic/device/frontends/mfcc.py)), precompute the `M` × `n_mfcc` DCT-II basis
       in host `np.float64` as `W[m, k] = np.sqrt(2.0 / M) * np.cos(np.pi * (m + 0.5) * k / M)` and contract with
       `precision=jax.lax.Precision.HIGHEST` (matching `tf.signal.mfccs_from_log_mel_spectrograms` on all bins including
       `k=0` within `atol <= 1e-6`). Implement all 5 certified frontend families (AST, EfficientAT/DyMN, PaSST, CED,
       PANNs Cnn14) plus STFT, Mel, LogMel, MFCC, PCEN (`jax.lax.scan`), and Kaldi fbank with
       `precision=jax.lax.Precision.HIGHEST`, `waveform_length`-masked AST DC removal, and `valid_frames` zero-masking
       (`valid_frames = jnp.where(waveform_length >= win_length, (waveform_length - win_length) // hop_length + 1, 0)`,
       masking `frame_idx >= valid_frames` to `0.0`). The frontend modules also export their functional kernels
       (`frame_signal`, `precomputed_window`, `reflect_or_constant_pad`, `ensure_waveform_tc`, `stft_magnitude`,
       `stft_power_spectrogram`, `mel_weight_matrix`, `apply_mel_filterbank`, `mel_power`, `mel_spectrogram`,
       `compress_log`, `logmel`, `mfcc`, `mfccs_from_log_mel_spectrograms`, `pcen_compression`, `pcen_mel`,
       `kaldi_fbank`, and the identity `raw_waveform`).
     - [`justdata.acoustic.device.compat`](../../src/justdata/acoustic/device/compat/__init__.py): Implement all 6
       `AST*Op` classes (`ASTMixWaveformsOp`, `ASTKaldiFbankOp`, `ASTPadOrCropFbankOp`, `ASTSpecAugmentOp`,
       `ASTNormalizeFbankOp`, `ASTAddNoiseAndRollOp`) and kernels `ast_pad_or_crop_fbank`, `ast_specaugment`,
       `ast_normalize_fbank`, `ast_add_noise_and_roll`, `ast_frequency_mask`, `ast_time_mask`, and `ast_mix_waveforms`
       (re-exporting `ast_kaldi_fbank` and `ast_waveform_buffer_length`) (subtracting each clip's own valid-span mean
       before aligning/masking the centered partner to primary `len_a`, mixing, and finally zero-meaning over `len_a`)
       in [`src/justdata/acoustic/device/compat/ast.py`](../../src/justdata/acoustic/device/compat/ast.py), and
       `EfficientATLogMelOp` / `efficientat_logmel` (`preemphasis=0.97`, `frame_length=n_fft`, Nyquist bin zero-padding
       in `efficientat_kaldi`) in
       [`src/justdata/acoustic/device/compat/efficientat.py`](../../src/justdata/acoustic/device/compat/efficientat.py).
     - [`justdata.acoustic.device.augment`](../../src/justdata/acoustic/device/augment/__init__.py),
       [`justdata.acoustic.device.normalization`](../../src/justdata/acoustic/device/normalization.py),
       [`justdata.acoustic.device.layouts`](../../src/justdata/acoustic/device/layouts.py),
       [`justdata.acoustic.device.labels`](../../src/justdata/acoustic/device/labels.py) &
       [`justdata.acoustic.device.pipelines`](../../src/justdata/acoustic/device/pipelines.py): Implement `SpecAugment`
       plus 6 additional per-sample spectrogram ops (`FrequencyMaskOp`, `TimeMaskOp`, `SpectrogramTimeRollOp`,
       `MelBinShiftOp`, `TimeFrequencyErasingOp`, `RandomEQOp`), `Patchout`, `FeatureNormalizationOp` (running before
       `SpecAugment` on non-AST pipelines, with `Patchout` running after `ConvertAudioLayoutOp`),
       [`layouts.py`](../../src/justdata/acoustic/device/layouts.py) (`ConvertAudioLayoutOp`, `CastAudioDtypeOp`,
       `PadOrCropTimeOp`, `pad_or_crop_time`, `pad_time_to_multiple`, `pad_to_patch_multiple`, `cast_audio_dtype`),
       [`labels.py`](../../src/justdata/acoustic/device/labels.py) (`PrepareAudioLabelsOp` and all 11 label helpers
       `AudioLabelMode` (re-exported `configs.LabelTransformMode`), `LabelMixMode` (re-exported from
       `justdata.jax.mixing`), `blend_prepared_labels`, `broadcast_mix_coefficient`, `is_sparse_int_labels`,
       `label_mode_from_transform`, `mix_labels`, `num_classes_from_transform`, `prepare_labels_for_mixing`,
       `smooth_labels` (re-exported from `justdata.jax.mixing`), `transform_audio_labels`), pre-STFT `WavMix`
       (`waveform_length = jnp.maximum(len_a, len_b)`), and `[D, B_local]` `padding_mask`-aware `AudioMixup`,
       `AudioCutMix`, and `BatchMixStyle` (promoting `"mixstyle"`/`"frequency_mixstyle"` and defaulting
       `keep_max_lambda=True` on `WavMix`/`AudioMixup`/`AudioCutMix`), all using fixed-step Marsaglia-Tsang
       `sample_beta`. These classes are also exported under `*Op` aliases (`SpecAugmentOp`, `PatchoutOp`, `WavMixOp`,
       `AudioMixupOp`, `AudioCutMixOp`, `AudioCutMixSpecOp`, `BatchMixStyleOp`) alongside functional forms
       (`spec_augment`, `frequency_mask`, `time_mask`, `spectrogram_time_roll`, `mel_bin_shift`,
       `time_frequency_erasing`, `random_eq`, `passt_patchout`, `structured_patchout_{time,frequency}`,
       `unstructured_patchout`, `wavmix`, `audio_wavmix`, `audio_mixup` (aliased `mixup`), `cutmix_spec`,
       `audio_cutmix_spec`, `batch_mixstyle`, `audio_batch_mixstyle`, `mixstyle`, `frequency_mixstyle`), the type
       aliases `SpectrogramLayout`, `BatchSpectrogramLayout`, and `FillValue`, `apply_feature_normalization` with
       `normalize_{none,affine,per_clip_mean_std,per_frequency_mean_std,dataset_mean_std,checkpoint_mean_std,kaldi_cmvn}`,
       and `convert_audio_layout` / `unbatched_shape_for_layout`.
1. **Zero-TensorFlow Package Support & GPU Preflight
   ([`tests/doctor/test_package_support.sh`](../../tests/doctor/test_package_support.sh) [Modify] and
   [`benchmarks/gpu_preflight.py`](../../benchmarks/gpu_preflight.py) [Modify])**
   - **Proposed Changes:**
     - [`tests/doctor/test_package_support.sh`](../../tests/doctor/test_package_support.sh): Loop over
       `for extra in base vision acoustic hf;`, assert `importlib.util.find_spec(pkg) is None` for
       `("tensorflow", "torch", "torchcodec")` in every venv, and run extra-scoped fresh-subprocess `sys.modules`
       assertions confirming `"jax"`, `"jaxlib"`, and `"scipy"` stay absent (`import justdata; import justdata.core` in
       `base`; `import justdata.vision; import justdata.vision.host` in `vision`;
       `import justdata.acoustic; import justdata.acoustic.host` in `acoustic`; and
       `import datasets; import justdata.vision.host.sources.hf; import justdata.acoustic.host.sources.hf` in `hf`). CI
       `package-support` runs this script across Python 3.11–3.13.
     - [`benchmarks/gpu_preflight.py`](../../benchmarks/gpu_preflight.py): Initialize JAX in the main process, iterate 2
       batches through a `num_workers=2` `DevicePrefetcher` + `jax.jit(bundle.device_transform)`, assert spawned worker
       PIDs report no non-CPU XLA backends and no `justdata.jax` imports, and verify finite output parity against a
       `num_workers=0` CPU reference pass pinned via `make_single_device_sharding(cpu_device)` (enforcing
       `expected_device=cpu_device` on the reference pass and `active_gpu` on `num_workers=2`, skipping GPU placement
       assertions when no GPU is present). Verified on a real Colab NVIDIA Tesla T4 GPU (`cuda:0` main, `cpu:0`
       reference, `0` worker non-CPU backends, `worker_justdata_jax_loaded=false`, `max_abs_diff_vs_cpu=4.77e-7`).
1. **Slice 4 Tests**
   - **`[Create]`:** [`tests/fixtures/v1_7_reference.npz`](../../tests/fixtures/v1_7_reference.npz) (generated from the
     `v1.7.0` tag) and [`tests/test_v1_numerical_parity.py`](../../tests/test_v1_numerical_parity.py) (validating v2.0
     deterministic numerical tolerance contracts against
     [`tests/fixtures/v1_7_reference.npz`](../../tests/fixtures/v1_7_reference.npz)).
   - **`[Modify]` (harnesses, cross-modal, and root suites):** [`tests/conftest.py`](../../tests/conftest.py),
     [`tests/loader_harness.py`](../../tests/loader_harness.py),
     [`tests/augmentation_harness.py`](../../tests/augmentation_harness.py),
     [`tests/test_arrow_storage_v2.py`](../../tests/test_arrow_storage_v2.py),
     [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py) (adding the unconditional
     `src/justdata/**`-wide static AST ban on `tensorflow`, `torch`, and `torchcodec` with zero file exemptions inside
     `src/justdata/`), [`tests/test_cache_execution.py`](../../tests/test_cache_execution.py),
     [`tests/test_cross_modal_parity.py`](../../tests/test_cross_modal_parity.py) (extending parity with acyclic
     `justdata.jax -> justdata.core` firewall, `padding_mask` `[D, B_local]` mixing, auto-gated stage-typed cache
     cutpoints, `MetadataSidecar` `view_records`, and `ReplayState` v2),
     [`tests/test_executed_config.py`](../../tests/test_executed_config.py),
     [`tests/test_finalization.py`](../../tests/test_finalization.py),
     [`tests/test_gpu_preflight.py`](../../tests/test_gpu_preflight.py) (verifying the v2
     [`benchmarks/gpu_preflight.py`](../../benchmarks/gpu_preflight.py) contract),
     [`tests/test_inventory.py`](../../tests/test_inventory.py),
     [`tests/test_loader_nested_metadata.py`](../../tests/test_loader_nested_metadata.py),
     [`tests/test_materialized_sources.py`](../../tests/test_materialized_sources.py),
     [`tests/test_modalities.py`](../../tests/test_modalities.py),
     [`tests/test_release_version.py`](../../tests/test_release_version.py) (updating its `"1.7.0"` fixture literal to
     `"2.0.0"`).
   - **`[Modify]` (acoustic suites — `conftest.py` and 50 of the 52 `tests/acoustic/test_*.py` files;
     [`tests/acoustic/test_dcase_metrics.py`](../../tests/acoustic/test_dcase_metrics.py) remains unchanged, and
     [`tests/acoustic/test_golden_fixture_policy.py`](../../tests/acoustic/test_golden_fixture_policy.py) keeps its
     behavior with isort-only formatting):** [`tests/acoustic/conftest.py`](../../tests/acoustic/conftest.py),
     [`tests/acoustic/test_acoustic_presets.py`](../../tests/acoustic/test_acoustic_presets.py),
     [`tests/acoustic/test_acoustic_registry.py`](../../tests/acoustic/test_acoustic_registry.py),
     [`tests/acoustic/test_adapters_acoustic.py`](../../tests/acoustic/test_adapters_acoustic.py),
     [`tests/acoustic/test_ast_frontend.py`](../../tests/acoustic/test_ast_frontend.py),
     [`tests/acoustic/test_ast_pipeline.py`](../../tests/acoustic/test_ast_pipeline.py),
     [`tests/acoustic/test_audio_corruption_datasets.py`](../../tests/acoustic/test_audio_corruption_datasets.py),
     [`tests/acoustic/test_audio_corruption_registry.py`](../../tests/acoustic/test_audio_corruption_registry.py),
     [`tests/acoustic/test_audio_corruptions.py`](../../tests/acoustic/test_audio_corruptions.py),
     [`tests/acoustic/test_augment_specs.py`](../../tests/acoustic/test_augment_specs.py),
     [`tests/acoustic/test_batch_cutmix_spec.py`](../../tests/acoustic/test_batch_cutmix_spec.py),
     [`tests/acoustic/test_batch_mixstyle.py`](../../tests/acoustic/test_batch_mixstyle.py),
     [`tests/acoustic/test_batch_mixup.py`](../../tests/acoustic/test_batch_mixup.py),
     [`tests/acoustic/test_batching.py`](../../tests/acoustic/test_batching.py),
     [`tests/acoustic/test_channel.py`](../../tests/acoustic/test_channel.py),
     [`tests/acoustic/test_configs.py`](../../tests/acoustic/test_configs.py),
     [`tests/acoustic/test_dcase2025_adapter.py`](../../tests/acoustic/test_dcase2025_adapter.py),
     [`tests/acoustic/test_dcase2025_filters.py`](../../tests/acoustic/test_dcase2025_filters.py) (importing filter
     helpers from [`justdata.core.filters`](../../src/justdata/core/filters.py) / `justdata.acoustic`),
     [`tests/acoustic/test_dcase2025_splits.py`](../../tests/acoustic/test_dcase2025_splits.py),
     [`tests/acoustic/test_decoding.py`](../../tests/acoustic/test_decoding.py),
     [`tests/acoustic/test_eval_views.py`](../../tests/acoustic/test_eval_views.py),
     [`tests/acoustic/test_feature_stats.py`](../../tests/acoustic/test_feature_stats.py),
     [`tests/acoustic/test_frontend_kaldi.py`](../../tests/acoustic/test_frontend_kaldi.py),
     [`tests/acoustic/test_frontend_logmel.py`](../../tests/acoustic/test_frontend_logmel.py),
     [`tests/acoustic/test_frontend_mel.py`](../../tests/acoustic/test_frontend_mel.py),
     [`tests/acoustic/test_frontend_mfcc_pcen.py`](../../tests/acoustic/test_frontend_mfcc_pcen.py),
     [`tests/acoustic/test_frontend_stft.py`](../../tests/acoustic/test_frontend_stft.py),
     [`tests/acoustic/test_golden_ast_frontend.py`](../../tests/acoustic/test_golden_ast_frontend.py),
     [`tests/acoustic/test_golden_ced_frontend.py`](../../tests/acoustic/test_golden_ced_frontend.py),
     [`tests/acoustic/test_golden_efficientat_frontend.py`](../../tests/acoustic/test_golden_efficientat_frontend.py),
     [`tests/acoustic/test_golden_panns_frontend.py`](../../tests/acoustic/test_golden_panns_frontend.py),
     [`tests/acoustic/test_golden_passt_frontend.py`](../../tests/acoustic/test_golden_passt_frontend.py) (updating
     these 5 golden test runners to invoke v2 pure-JAX frontends while leaving the `.npz`/`.json` external-oracle
     fixtures and tolerances under `tests/acoustic/golden/` untouched; those fixtures come from
     `tests/acoustic/golden/generate_corpus.py` with the shared `corpus.py` and the per-family
     `tests/acoustic/golden/{ast,ced,efficientat,panns,passt}/generate_*_golden.py` scripts, which receive isort-only
     import-order formatting), [`tests/acoustic/test_labels.py`](../../tests/acoustic/test_labels.py),
     [`tests/acoustic/test_layouts.py`](../../tests/acoustic/test_layouts.py),
     [`tests/acoustic/test_manifest_formats.py`](../../tests/acoustic/test_manifest_formats.py),
     [`tests/acoustic/test_metadata.py`](../../tests/acoustic/test_metadata.py),
     [`tests/acoustic/test_model_presets.py`](../../tests/acoustic/test_model_presets.py),
     [`tests/acoustic/test_normalization.py`](../../tests/acoustic/test_normalization.py),
     [`tests/acoustic/test_patchout.py`](../../tests/acoustic/test_patchout.py),
     [`tests/acoustic/test_pipeline_contracts.py`](../../tests/acoustic/test_pipeline_contracts.py),
     [`tests/acoustic/test_preprocessing.py`](../../tests/acoustic/test_preprocessing.py),
     [`tests/acoustic/test_resampling.py`](../../tests/acoustic/test_resampling.py),
     [`tests/acoustic/test_segment.py`](../../tests/acoustic/test_segment.py),
     [`tests/acoustic/test_signal.py`](../../tests/acoustic/test_signal.py),
     [`tests/acoustic/test_source_target_builders.py`](../../tests/acoustic/test_source_target_builders.py),
     [`tests/acoustic/test_sources_hf.py`](../../tests/acoustic/test_sources_hf.py),
     [`tests/acoustic/test_sources_local.py`](../../tests/acoustic/test_sources_local.py),
     [`tests/acoustic/test_spectrogram_augmentations.py`](../../tests/acoustic/test_spectrogram_augmentations.py),
     [`tests/acoustic/test_static_shapes.py`](../../tests/acoustic/test_static_shapes.py),
     [`tests/acoustic/test_waveform_augmentations.py`](../../tests/acoustic/test_waveform_augmentations.py),
     [`tests/acoustic/test_wavmix.py`](../../tests/acoustic/test_wavmix.py).
1. **Slice 4 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest && sh tests/doctor/test_package_support.sh && uv sync --extra golden && uv run pytest -o addopts= -m golden --junitxml=golden.xml && uv run python tests/acoustic/golden/check_report.py golden.xml --expected 26 && uv sync`.

#### Slice 5 — Benchmarks, Examples, Architecture Blueprints & Documentation

1. **Benchmarks**
   - **`[Modify]`:** [`benchmarks/benchmark_input_resources.py`](../../benchmarks/benchmark_input_resources.py),
     [`benchmarks/benchmark_performance.py`](../../benchmarks/benchmark_performance.py),
     [`benchmarks/benchmark_training.py`](../../benchmarks/benchmark_training.py),
     [`benchmarks/README.md`](../../benchmarks/README.md).
   - **`[Create]`:** [`benchmarks/compare_v1_vs_v2.py`](../../benchmarks/compare_v1_vs_v2.py).
   - **Proposed Changes:** Update benchmarks for Grain, NumPy, and JAX (ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz
     including EfficientAT/MobileNet step time, warm-cache and cold-disk reads, v1.7.0 `deterministic=False` hard gate
     plus `deterministic=True` reference against v2.0, host-wait latency, H2D-wait latency, `/dev/shm` peak, and Equinox
     step time; no GPU RA/TA benchmark since Stage 0 permanently locked host CPU Pillow RA/TA). Implement
     `benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json> [--resources-json <resources.json>] [--require-multihost] [--min-scaling-efficiency 0.90] [--tolerance 0.0] [--markdown-out <report.md>]`
     comparing JSON reports generated separately in a `justdata==1.7.0` TensorFlow venv and the v2.0 zero-TensorFlow
     venv to verify input throughput `>= v1.7.0` (`deterministic=False`), host-wait latency, H2D-wait latency, and step
     time `<= v1.7.0` (`deterministic=False`), and `>= 90%` per-host input scaling efficiency across hosts (printing an
     explicit `SKIPPED` verdict when `multihost_scaling` is absent by default, and failing when `--require-multihost` is
     set without at least one `P > 1` run). `--min-scaling-efficiency` sets the scaling threshold, `--markdown-out` also
     writes the report to a file, and `--tolerance` (default `0.0`, the hard gate) is a fractional allowance that
     relaxes every throughput and latency comparison; release gating keeps it at `0.0`.
1. **Runnable Examples**
   - **`[Modify]`:** [`examples/vision/cifar10_classification.py`](../../examples/vision/cifar10_classification.py),
     [`examples/vision/compute_cifar_channel_stats.py`](../../examples/vision/compute_cifar_channel_stats.py),
     [`examples/vision/create_minic_corruptions.py`](../../examples/vision/create_minic_corruptions.py),
     [`examples/vision/hf_vision_dataset.py`](../../examples/vision/hf_vision_dataset.py),
     [`examples/vision/imagenet16_zenodo.py`](../../examples/vision/imagenet16_zenodo.py),
     [`examples/vision/maritime_conditions.py`](../../examples/vision/maritime_conditions.py),
     [`examples/vision/semantic_targets.py`](../../examples/vision/semantic_targets.py),
     [`examples/vision/wilds_fmow.py`](../../examples/vision/wilds_fmow.py),
     [`examples/acoustic/compute_dcase_source_stats.py`](../../examples/acoustic/compute_dcase_source_stats.py),
     [`examples/acoustic/create_audio_corruptions.py`](../../examples/acoustic/create_audio_corruptions.py),
     [`examples/acoustic/dcase2025_efficientat.py`](../../examples/acoustic/dcase2025_efficientat.py),
     [`examples/acoustic/hf_audio_dataset.py`](../../examples/acoustic/hf_audio_dataset.py) *(with
     [`examples/vision/lars_local_inventory.py`](../../examples/vision/lars_local_inventory.py) and
     [`examples/vision/lars_segmentation_presets_plot.py`](../../examples/vision/lars_segmentation_presets_plot.py)
     already migrated in Slice 3)*.
   - **`[Create]`:** [`examples/vision/equinox_training_loop.py`](../../examples/vision/equinox_training_loop.py).
   - **Proposed Changes:** Migrate 11 of the remaining 12 examples to `PipelineBundle` (updating
     [`examples/acoustic/compute_dcase_source_stats.py`](../../examples/acoustic/compute_dcase_source_stats.py) to pass
     an eval-mode `stats_bundle` built on `"dev_train_25"` via
     `make_source_dataset(split="dev_train_25", ..., loader_options=LoaderOptions(global_batch_size=..., mode="eval"))`
     with default `feature_key="features"` since `make_source_dataset` defaults to `mode="train"` on `"dev_train_25"`),
     migrate [`examples/vision/maritime_conditions.py`](../../examples/vision/maritime_conditions.py) to call host
     `decode_rgb_file` and `apply_corruption_at(..., version="2.0.0")` directly (without `PipelineBundle` /
     `justdata.load`), and create
     [`examples/vision/equinox_training_loop.py`](../../examples/vision/equinox_training_loop.py) demonstrating
     `@eqx.filter_jit`, `NamedSharding`, `iter_device`, `bundle.device_transform(batch, bundle.run_key)`,
     `padding_mask`, and `ReplayEpoch` / `ReplayState` v2 resume (`state.with_next_batch(state.next_batch + 1)`).
1. **Documentation, Repository Governance & Architecture Blueprints**
   - **`[Modify]`:** [`AGENTS.md`](../../AGENTS.md), [`CHANGELOG.md`](../../CHANGELOG.md),
     [`README.md`](../../README.md), [`docs/vision.md`](../vision.md), [`docs/acoustic.md`](../acoustic.md),
     [`docs/dcase2025.md`](../dcase2025.md), [`docs/inventory.md`](../inventory.md), [`docs/presets.md`](../presets.md),
     [`docs/golden_tests.md`](../golden_tests.md), [`src/justdata/EGM.md`](../../src/justdata/EGM.md),
     [`src/justdata/core/EGM.md`](../../src/justdata/core/EGM.md),
     [`src/justdata/vision/EGM.md`](../../src/justdata/vision/EGM.md),
     [`src/justdata/acoustic/EGM.md`](../../src/justdata/acoustic/EGM.md).
   - **`[Create]`:** [`docs/migration_v2.md`](../migration_v2.md),
     [`src/justdata/jax/EGM.md`](../../src/justdata/jax/EGM.md),
     [`src/justdata/vision/host/EGM.md`](../../src/justdata/vision/host/EGM.md),
     [`src/justdata/vision/device/EGM.md`](../../src/justdata/vision/device/EGM.md),
     [`src/justdata/vision/host/corruptions/EGM.md`](../../src/justdata/vision/host/corruptions/EGM.md),
     [`src/justdata/vision/host/sources/EGM.md`](../../src/justdata/vision/host/sources/EGM.md),
     [`src/justdata/acoustic/host/EGM.md`](../../src/justdata/acoustic/host/EGM.md),
     [`src/justdata/acoustic/device/EGM.md`](../../src/justdata/acoustic/device/EGM.md),
     [`src/justdata/acoustic/host/corruptions/EGM.md`](../../src/justdata/acoustic/host/corruptions/EGM.md),
     [`src/justdata/acoustic/host/sources/EGM.md`](../../src/justdata/acoustic/host/sources/EGM.md),
     [`src/justdata/acoustic/device/frontends/EGM.md`](../../src/justdata/acoustic/device/frontends/EGM.md),
     [`src/justdata/acoustic/device/compat/EGM.md`](../../src/justdata/acoustic/device/compat/EGM.md),
     [`src/justdata/acoustic/device/augment/EGM.md`](../../src/justdata/acoustic/device/augment/EGM.md).
   - **Proposed Changes:**
     - Update [`AGENTS.md`](../../AGENTS.md) (repository map, acyclic `justdata.jax -> justdata.core` firewall, Ruff
       `TID251`, Grain engine, Arrow IPC [`_storage.py`](../../src/justdata/core/_storage.py), `PipelineBundle`
       contract, and verification commands) and add v2.0 breaking release notes to [`CHANGELOG.md`](../../CHANGELOG.md).
     - Update [`README.md`](../../README.md), [`docs/vision.md`](../vision.md), [`docs/acoustic.md`](../acoustic.md),
       [`docs/dcase2025.md`](../dcase2025.md), [`docs/inventory.md`](../inventory.md),
       [`docs/presets.md`](../presets.md), [`docs/golden_tests.md`](../golden_tests.md), and existing/new `EGM.md`
       blueprints for the v2.0 `host/` and `device/` layout.
     - Create [`docs/migration_v2.md`](../migration_v2.md) mapping every v1.7.0 API, schema, and behavioral change to
       v2.0, including `ArraySpec`, `InventoryFilter`, `MetadataFilter`/`groupby_metadata`, `EvalViewConfig` (inheriting
       `image_size` from `VisionClassificationSpec`), `AudioPreprocessConfig.resampler`, `MelConfig.filterbank_impl`,
       `acoustic.stats.compute_feature_stats` (`feature_key` default `"inputs" -> "features"`), and removal of
       `justdata.audio`, `ast_pipeline`, post-index `filter_fn`, v1 lazy cache materialization, and
       `make_stats_iterator`.
1. **Slice 5 Exit Gate:**
   `sh tests/doctor/test_lint.sh && uv run pytest && uv run python benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json>`.

### Verification Plan

- **Build & Packaging Matrix:**
  - `sh tests/doctor/test_package_support.sh` (which runs `uv build`) across Python 3.11, 3.12, and 3.13, plus one
    `uv build --clear --no-sources` distribution build on Python 3.12, confirming no `tensorflow`, `torch`, or
    `torchcodec` packages are installed in base, `[vision]`, `[acoustic]`, or `[hf]`, and confirming extra-scoped
    host/HF imports keep `"jax"`, `"jaxlib"`, and `"scipy"` absent from `sys.modules`.
  - `devenv shell -- uv lock --check` (following the pinned `uv@0.11.16 lock` workflow in [AGENTS.md](../../AGENTS.md))
    and `devenv test` on NixOS.
- **Static Analysis & Linting:**
  - `uv run ruff check .` (including `TID251` banning `jax`, `jaxlib`, and `scipy` across host, spec, config, preset,
    dataset, schema, and eval modules).
  - `uv run ruff format --check .`.
  - `uv run ty check src/` (with zero `replace-imports-with-any` exemptions).
  - `sh tests/doctor/test_lint.sh` (including `mdformat --wrap 120` on all Markdown docs).
- **Unit, Contract, Multi-Device & Multi-Process Suites:**
  - `uv run pytest tests/test_import_firewall.py tests/test_grain_engine_resources.py tests/test_arrow_storage_v2.py tests/test_vision_host_auto_augment.py`
    (verifying static AST absence of `tensorflow`, `torch`, and `torchcodec` across all files in `src/justdata/**`, host
    and eager spec/registration `TID251` firewall, host subprocess isolation, spawned-worker isolation, and pure-Pillow
    host CPU RA/TA).
  - `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py tests/test_cross_modal_parity.py`
    (verifying compiled-HLO zero-collective `[D, B_local]` mixing, rank-0 scalar replication, 2D `(dp=2, mp=2)` mesh
    sharding, pre-stride sentinel tail padding, a single XLA compilation across batches with zero recompilations, and
    2-process local `jax.distributed.initialize` child-subprocess multi-host handoff).
  - Full default suite: `uv run pytest` (all core, vision, acoustic, corruption, inventory, replay, and parity tests).
- **Numerical Similarity & External-Oracle Golden Certification:**
  - `uv sync --extra golden && uv run pytest -o addopts= -m golden --junitxml=golden.xml && uv run python tests/acoustic/golden/check_report.py golden.xml --expected 26 && uv sync`
    (all 26 golden tests passing with zero skips: 23 acoustic golden tests — 17 frontend tests across
    `tests/acoustic/test_golden_{ast,ced,efficientat,panns,passt}_frontend.py` plus 6 fixture-policy tests in
    [`tests/acoustic/test_golden_fixture_policy.py`](../../tests/acoustic/test_golden_fixture_policy.py) — against the
    unmodified external-oracle fixtures and tolerances in `tests/acoustic/golden/`, plus 3 vision Poisson tests in
    [`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py); re-running `uv sync` removes `torch` from
    `.venv`).
  - `uv run pytest tests/test_v1_numerical_parity.py` (validating against
    [`tests/fixtures/v1_7_reference.npz`](../../tests/fixtures/v1_7_reference.npz): `atol <= 1e-6` for `float32`
    scaling, `mean_std` normalization, layout, and 16×16 `per_image`; for 64×64 `per_image`, `atol <= 1e-6` vs. exact
    `float64` and `atol <= 5e-6` vs. v1.7.0 TensorFlow sequential `float32` sum; `atol <= 1e-12` for `float64` geometry
    coordinates and Welford stats; exact `uint8` match with 0 pixel difference on pinned Pillow `center_crop`;
    `PSNR >= 45 dB` for RGB `replay_dense_geometry`; `atol <= 1e-4` in `float32` for OpenCV `restore_dense_scores`
    outputs vs. v1.7.0 TensorFlow eager `tf.image.resize`; and `PSNR >= 35 dB` with exact severity-curve monotonicity
    for `2.0.0` corruptions).
- **Performance Non-Regression Benchmark Gate:**
  - Run `uv run python benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json>` (passing
    `--resources-json <resources.json> --require-multihost` to enforce at least one `P > 1` multi-host scaling run;
    omitting `--require-multihost` without `multihost_scaling` data prints an explicit `SKIPPED` section) across the
    fixed benchmark matrix (warm-cache and cold-disk reads on ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz including
    EfficientAT/MobileNet step time), comparing JSON reports generated in a `justdata==1.7.0` TensorFlow venv and the
    v2.0 zero-TensorFlow venv.
  - Enforce the hard non-regression gate against unthrottled v1.7.0 (`deterministic=False`): input throughput
    `>= v1.7.0` (`deterministic=False`), and host-wait latency, H2D-wait latency, and end-to-end training step time
    `<= v1.7.0` (`deterministic=False`), while additionally reporting v1.7.0 (`deterministic=True`) for determinism
    speedup comparison.
  - Verified on single-GPU NVIDIA Tesla T4 (8/8 cells PASS: 2.19×–21.13× input throughput, 1.08×–10.24× faster training
    steps, 0 leaked `/dev/shm`; plus [`benchmarks/gpu_preflight.py`](../../benchmarks/gpu_preflight.py) on Colab Tesla
    T4: `cuda:0` main, `cpu:0` ref, `0` worker non-CPU backends, `worker_justdata_jax_loaded=false`,
    `max_abs_diff_vs_cpu=4.77e-7`) and CPU simulated multi-host scaling (`P=1,2,4`: 99.0%–99.7% per-host efficiency,
    `>= 90%` gate passed, 0 leaked `/dev/shm`) in [`benchmarks/README.md`](../../benchmarks/README.md).

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
