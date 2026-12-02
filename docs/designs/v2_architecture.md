# `justdata` v2.0: Grain + NumPy Host and Pure-JAX Device Architecture

- **Author:** clementpoiret
- **Status:** Implemented (v2.0.0, plus the fixes listed under `Unreleased` in [`CHANGELOG.md`](../../CHANGELOG.md),
  including `HostStage.op_index_offset` and `describe_upstream_host_plan(..., device_ops=)`)
- **Date:** 2026-11-26 (reconciled 2026-12-02)

______________________________________________________________________

## Overview

`justdata` is a multimodal data pipeline library used primarily to feed JAX and Equinox training loops—such as `Equimo`
(a JAX/Equinox vision model library) with `rollfast` (a JAX optimizer and learning-rate schedule library)—covering
computer vision (classification, DINOv2 self-supervised learning, recorded-geometry semantic and panoptic segmentation,
continuous-strength corruptions) and acoustics (five external-oracle-certified audio frontends, audio corruptions, and
DCASE 2025 split-safe workflows).

In v1.7.0, the library is built on TensorFlow, `tf.data`, and `tensorflow-datasets` (~30,200 lines across 131 modules,
91 of which import TensorFlow and hold ~24,200 lines) and pins `torch` and `torchcodec` directly in its `acoustic` extra
alongside `datasets[audio]>=4.5`. This design specifies a breaking **v2.0** major release that removes TensorFlow,
`tf.data`, `torch`, and `torchcodec` from runtime dependencies across `core`, `vision`, and `acoustic`, preserving v1.7
task, modality, preset, corruption, inventory, replay, metadata, and split-safety parity (excluding the retired v1 APIs
and formats listed in `Non-Goals`) while maintaining numerical similarity, input throughput equal to or greater than
v1.7.0 TensorFlow, and host-wait, Host-to-Device (H2D)-wait, and training step latencies equal to or lower than v1.7.0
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
1. **Accumulated v1 API and structural debt:** v1.7 carries 27 module-level mutable registry dicts (five of them
   augmentation-metadata side tables), a 34-parameter `load_ds` entrypoint with polymorphic return tuples,
   `inspect.signature` config resolvers, legacy `smart_merge` alongside strict overrides, silent source skipping in
   `fetch_ds`, and a `sys.modules`-mutating `justdata.audio` v1 compatibility alias for `justdata.acoustic`. These
   increase cognitive load and complicate extending the library for new JAX workloads.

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
   to the opt-in `[golden]` (`torch`/`torchaudio`/`torchlibrosa` for the `tests/acoustic/golden/*/generate_*_golden.py`
   fixture generators; the golden tests themselves compare against checked-in `.npz` fixtures and the pinned
   `opencv-python-headless`) and `[wilds]` extras.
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
   `ReplayState` v2 resume across built-in sources, and one-switch synchronous debugging (`num_workers=0`).
1. **Numerical similarity to v1.7, external-oracle certification, and security preservation:** Stay within documented
   per-op numerical tolerance budgets against v1.7.0 across deterministic vision and acoustic transforms (stochastic
   augmentations draw from PCG64/JAX Threefry instead of TF Philox and are checked against seeded statistical bounds,
   not v1.7.0 outputs). Pass all 26 golden tests — 23 acoustic golden tests (17 frontend tests across
   `tests/acoustic/test_golden_{ast,ced,efficientat,panns,passt}_frontend.py` plus 6 fixture-policy tests in
   [`tests/acoustic/test_golden_fixture_policy.py`](../../tests/acoustic/test_golden_fixture_policy.py)) against the
   unmodified external-oracle fixtures and tolerances in `tests/acoustic/golden/`
   ([docs/golden_tests.md](../golden_tests.md)) plus 3 vision Poisson cloning golden tests in
   [`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py) — while preserving all v1.7 untrusted-media
   limits (including Zenodo—an open scientific archive hosting dataset tar/zip artifacts) and DCASE 2025 split-leakage
   guards.
1. **Codebase simplification and full static typing:** `ty check src/` passes with zero type errors across the source
   tree and no `replace-imports-with-any` entries. Retire `justdata.audio` (v1 compatibility alias), `smart_merge`,
   `core/presets.py`, `core/adapters.py`, 34-parameter `load_ds`, closure factories, and the 27 module-level mutable
   registry dicts in favor of frozen `_SerializableConfig` specs and minimal registries.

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

- **Question 1 — Resolved (Pure-Pillow Host CPU `RandAugment`/`TrivialAugment` Permanently Locked):** Stage 0 GPU (Tesla
  T4) and TPU (v5e1) benchmarks, whose prototype, scripts, and raw results are not checked into the repository, showed
  that the unconditional loop-free dense 4-family pure-JAX RA/TA prototype (using scatter-free 256-bin tiled
  equality-sum `Equalize`) exceeded the `<= 3%` end-to-end training step-time gate on Tesla T4 and degraded TPU v5e1
  throughput, whereas host CPU Pillow RA/TA executes in parallel Grain workers at ~0% accelerator step overhead and ~3×
  v1.7.0 throughput. `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` are therefore **permanently locked to
  pure-Pillow host CPU execution** in
  [`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py) (`PIL.Image`,
  `ImageEnhance`, `ImageOps`; zero OpenCV `cv2` imports or calls; `vision/device/auto_augment.py` was never created).
  Pointwise photometrics, DINOv2's unconditional 2-pass separable `9×9` `GaussianBlur`, `ScaleUint8ToFloat32`,
  normalization, `RandomErasing`, `Mixup`/`CutMix`, and late `ExpandTargetIndexMapOp` remain on JAX device.
- **Question 2 — Resolved (Packaging, `array-record` Marker & `grain==0.2.19` `tree_lib` Isolation):** All v2.0
  dependencies (`grain>=0.2,<0.3`, `numpy`, `pyarrow`, `jax`, `loguru>=0.7.3`, `filelock>=3.20`, `threadpoolctl`,
  `soxr>=0.5`, `soundfile>=0.12`, `pillow>=12.2.0`, `opencv-python-headless`, optional `av`, and
  `array-record>=0.8.1; sys_platform != 'win32'` in `[tfds]`) resolved cleanly across Python 3.11–3.13 under
  [`devenv.nix`](../../devenv.nix) and the pinned `uv@0.11.16` lock workflow in [AGENTS.md](../../AGENTS.md), with
  `[tool.uv] conflicts = [[{ extra = "golden" }, { extra = "wilds" }]]` scoping `pytorch-cpu` to `[golden]` in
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
[`src/justdata/acoustic/__init__.py`](../../src/justdata/acoustic/__init__.py), and the four host subpackages
([`src/justdata/vision/host/__init__.py`](../../src/justdata/vision/host/__init__.py),
[`src/justdata/vision/host/sources/__init__.py`](../../src/justdata/vision/host/sources/__init__.py),
[`src/justdata/acoustic/host/__init__.py`](../../src/justdata/acoustic/host/__init__.py),
[`src/justdata/acoustic/host/sources/__init__.py`](../../src/justdata/acoustic/host/sources/__init__.py)) delegate PEP
562 lazy `__getattr__` and `__dir__` hooks to `bind_lazy_exports` in
[`src/justdata/_lazy.py`](../../src/justdata/_lazy.py) (which caches every resolved submodule or attribute in the
package globals), while [`src/justdata/vision/host/geometry.py`](../../src/justdata/vision/host/geometry.py) keeps its
own single-export `__getattr__` for `decode_mask_png`:

- Top-level [`src/justdata/__init__.py`](../../src/justdata/__init__.py) exposes `__version__` and **exactly 9 lazy
  public symbols**: JAX-free inventory entrypoints (`admit_inventory`, `open_inventory` from
  [`src/justdata/core/inventory.py`](../../src/justdata/core/inventory.py)), JAX-bound orchestration (`PipelineBundle`,
  `ReplayEpoch`, `load`, `load_inventory`, `load_replay_epoch` from
  [`src/justdata/jax/loader.py`](../../src/justdata/jax/loader.py) and `compute_feature_stats` from
  [`src/justdata/jax/stats.py`](../../src/justdata/jax/stats.py)), and `create_corruption_datasets` from
  [`src/justdata/corruptions.py`](../../src/justdata/corruptions.py). Lower-level JAX runtime primitives (`DeviceStage`,
  `DevicePrefetcher`, `etl`, `topology_from_jax`, `sample_beta`, `apply_scoped_batch_mix`, etc.) live in
  [`src/justdata/jax/__init__.py`](../../src/justdata/jax/__init__.py) and are **not** re-exported at top-level
  `justdata`; `justdata.jax` injects `jax.profiler.TraceAnnotation` as the optional
  `trace_span: Callable[[str], AbstractContextManager[Any]] | None` callback (the engine opens no span when it is
  `None`) into [`src/justdata/core/engine.py`](../../src/justdata/core/engine.py).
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
|   - compositing.py, horizon.py,         |    |                                  |
|     colorspace.py, heatmaps.py          |    |                                  |
|   - sources/{files,hf,zenodo,tfds,wilds}|    |                                  |
|                                         |    |                                  |
|  justdata.acoustic.host                 |    |  justdata.acoustic.device        |
|   - decoding.py (soundfile + opt. av)   |    |   - WavMix (pre-STFT),           |
|   - resampling.py (soxr), segment.py    |    |     STFT/Mel/LogMel/MFCC/PCEN/   |
|   - channel.py, preprocessing.py,       |    |     Kaldi/AST (Precision.HIGHEST)|
|     waveform_augment.py, _signal.py     |    |   - FeatureNorm, SpecAugment+,   |
|   - adapters.py, metadata.py            |    |     ConvertLayout, Patchout,     |
|   - corruptions/ (pure-NumPy ops),      |    |     AudioMixup/CutMix/MixStyle   |
|     eval_views.py                       |    |  justdata.acoustic.{corruptions, |
|   - sources/{hf,local,dcase2025}.py     |    |    dcase2025, stats}             |
|     + _dcase.py, _manifests.py          |    |                                  |
|                                         |    |                                  |
+-------------------+---------------------+    +-----------------+----------------+
                    |  Static compact NumPy batch + masks        ^
                    +---- ONE-WAY H2D (async double-buffered) ---+
                          per-leaf device_put / local-data
```

Dependency allocation in [`pyproject.toml`](../../pyproject.toml):

| Extra / Layer                                     | Packages                                                                                                                                                            | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Core (`justdata`)                                 | `grain>=0.2,<0.3`, `numpy`, `pyarrow`, `jax`, `loguru>=0.7.3`, `filelock>=3.20`, `threadpoolctl`                                                                    | Zero `tensorflow`, zero `torch`, zero direct `scipy`. Platform-neutral `jax` (never pins CUDA/TPU `jaxlib` plugins); `ruff` `TID251` bans `jax`, `jaxlib`, and `scipy` in `core/`, `vision/host/`, `acoustic/host/`, and eager modality spec/registration modules.                                                                                                                                                                                                                                                                                             |
| Vision (`justdata[vision]`)                       | `pillow>=12.2.0`, `opencv-python-headless`                                                                                                                          | Functional specialization: Pillow for `uint8` decode, `timm`-parity bicubic/bilinear crops, and pure-Pillow host CPU RA/TA; OpenCV for multi-channel `float32` `restore_dense_scores`, spatial filters, and corruptions.                                                                                                                                                                                                                                                                                                                                       |
| Acoustic (`justdata[acoustic]`)                   | `soundfile>=0.12`, `soxr>=0.5`                                                                                                                                      | Zero `torch`, zero `torchcodec`, zero direct `scipy` dependency or host-worker `scipy` imports (pure NumPy covers all host audio filters and corruptions).                                                                                                                                                                                                                                                                                                                                                                                                     |
| Acoustic Containers (`justdata[acoustic-ffmpeg]`) | `av` (PyAV)                                                                                                                                                         | Optional torch-free demuxer for MP4/M4A/AAC/WebM HF audio datasets.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Catalog Extras                                    | `[hf]` (`datasets>=4.5.0`, no `[audio]` extra); `[tfds]` (`tensorflow-datasets>=4.9.9`, `array-record>=0.8.1; sys_platform != 'win32'`); `[wilds]` (`wilds>=2.0.0`) | Catalog loaders stay isolated; optional `[wilds]` resolves standard PyPI `torch` wheels when opted into.                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Golden CI (`justdata[golden]`)                    | `torch==2.10.0`, `torchaudio==2.10.0`, `torchlibrosa==0.1.0`, `opencv-python-headless==5.0.0.93`                                                                    | Opt-in golden suite environment: `opencv-python-headless` is the Poisson oracle, the acoustic golden tests compare against checked-in `.npz` fixtures, and `torch`/`torchaudio`/`torchlibrosa` serve only the `tests/acoustic/golden/*/generate_*_golden.py` fixture generators; `[tool.uv] conflicts = [[{ extra = "golden" }, { extra = "wilds" }]]` scopes `[tool.uv.sources]` `pytorch-cpu` to `[golden]` in `uv@0.11.16`. Downstream `pip` users pass `--extra-index-url https://download.pytorch.org/whl/cpu` because `pip` ignores `[tool.uv.sources]`. |
| Dev (`justdata[dev]`)                             | `datasets>=4.5.0`, `matplotlib>=3.10.8`, `opencv-python-headless`, `pillow>=12.2.0`, `pytest>=9.0.2`, `soundfile>=0.12`, `soxr>=0.5`                                | Public test/example convenience extra, separate from the `[dependency-groups].dev` development group.                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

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
[HostStage (all HostTransforms run inside one _SlotExecuteTransform, wrapped by _grain_map's
            _CallableMap grain.transforms.Map in core.engine;
            bypassed for sentinel -1 pad slots)]
   |  1. host_preprocess (HostStage.preprocess, deterministic by convention: decode, header/byte guards, format norm, soxr resample,
   |                      audio channel selection & conditioning; vision eval views and eval crops, eval-mode
   |                      dense/panoptic geometry on the fixed eval_canvas and eval-mode targets incl. compact int16
   |                      target_index_map, and non-stochastic train crops)
   |  2. host_augment    (HostStage.augment: stochastic vision crops, train-mode recorded dense/panoptic geometry and
   |                      targets, DINOv2 multi-crop, pure-Pillow CPU RA/TA, audio waveform_augment -> segment /
   |                      multi_crop [B, V, T, C], with segment placed here in every mode)
   v
[Engine Collation: worker-side .batch(host_batch_size) + sentinel dynamic-dim reconciliation]
   |  (Compact static NumPy batch over Grain WithOptionsIterDataset(DatasetOptions(min_shm_size=65_536));
   |   _PostBatchTransform always attaches rank-0 epoch/view/batch_index and, only when
   |   num_workers > 0, makes >= 64 KiB numeric leaves C-contiguous; zero strings in IPC; main process retains host
   |   (global_record_index, view_id, padding_mask) and joins string metadata via
   |   source.get_record_metadata(idx) + PipelinePlan descriptors)
   v
[Boundary Schema Validator (no string/bytes/object leaves; presence, rank, sized axes, and dtype of each declared
 non-string host_schema leaf; undeclared leaves pass)]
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
   |                        (both chains: augmentations and mixers only when apply_aug = mode == "train" or
   |                         augment_eval and no multi_crop view axis; label mixers with prob <= 0.0 are not
   |                         compiled; PrepareAudioLabelsOp only for a non-text label_transform with no label mixer)
   |  - Vision order:       ScaleUint8ToFloat32 (uint8->f32/255.0, restoring float32 CONSTANT
   |                        spec.geometry.image_pad_value/255.0 on ~source_valid_mask)
   |                        -> [0, 1] photometrics (source_valid_mask contrast + CONSTANT restore)
   |                           / DINOv2PhotometricOp (fused jitter, grayscale,
   |                           9x9 blur, solarize@0.5 kernels)
   |                        -> optional NormalizeImage (normalize_image=True, the default)
   |                        -> optional PermuteNHWCToNCHW
   |                        -> classification only: optional RandomErasingOp (train or augment_eval,
   |                           random_erasing_prob > 0.0) -> [D, B_local] vmap padding_mask-aware MixupCutMixOp
   |                           (0-collective sample_beta + justdata.jax.mixing.smooth_labels;
   |                            or optional PrepareLabelsOp when mixing inactive)
   |                        -> dense only (when targets are emitted): late ExpandTargetIndexMapOp -> 4D bool masks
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
  cutpoint="device_frontend"    : [HostStage] -> [Main-Process DeviceStage prefix (jax.jit when num_workers > 0,
                                  eager at 0) -> unbatch,
                                  strip padding_mask==False] -> per-sample Arrow IPC / np.float64 stats
                                  (acoustic deterministic-host default without pre-STFT WavMix or AST
                                   ASTMixWaveformsOp; reloads into post-cutpoint DeviceStage tail)
```

All three cache cutpoints materialize eagerly in canonical `0..N-1` record order and persist **unbatched per-sample
records** (for `"device_frontend"`, [`justdata.jax.etl`](../../src/justdata/jax/etl.py) unbatches each local prefix
output (jitted when `num_workers > 0`, eager at `num_workers == 0`) and drops `padding_mask == False` tail rows before
writing Arrow IPC). Reloading any cache still executes shuffling, block-interleaved sharding, engine batching, and tail
padding dynamically.

### 3. Declarative Specs, `PipelineBundle` & Minimal Registries

v1's 4-tuple `(preprocess_fn, augment_fn, late_augment_fn, postprocess_fn)`, 34-parameter `load_ds`, `smart_merge`,
closure factories, `inspect.signature` config resolvers, `core/presets.py`, `core/adapters.py`, and 27 module-level
registry dicts are retired and consolidated onto existing TF-free primitives:

1. **Unified Frozen Specs (`_SerializableConfig` & `PipelineSpec`):** Promote `_SerializableConfig` (v1.7.0 exposes
   `to_dict`, `to_json`, `from_dict`, `from_json`, `hash`, and `validate`; v2 adds `replace`, and its `to_dict` recurses
   through `_serialize_config_value` (nested `_SerializableConfig` values via their own `to_dict`, other dataclasses
   field by field) where v1.7.0 called `dataclasses.asdict`, feeding `to_json`, `hash`, and `preset_hash()`) from
   [`src/justdata/acoustic/configs.py`](../../src/justdata/acoustic/configs.py) into
   [`justdata.core.specs`](../../src/justdata/core/specs.py), backed exclusively by the canonical serializer
   `canonical_config_json` in [`justdata.core.executed_config`](../../src/justdata/core/executed_config.py) (retiring
   duplicate JSON serializers and retiring `core/presets.py` / `ResolvedPreset`). Module-local identity digests encode
   through the same serializer: corruption descriptor `to_json` / `identity`, `CompositeDescriptor.identity`,
   `corruption_stack_identity` (a top-level JSON list keeping stack steps in order), the dense-loader
   `record_seeds_sha256` digest in [`vision/pipelines.py`](../../src/justdata/vision/pipelines.py), and the acoustic
   frontend, AST, and EfficientAT op `__hash__` methods, so a non-finite value in any of them raises `ValueError`. Reuse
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
     (frozen `@dataclass`es for every built-in op except the plain-class `DCASE2025Task1Adapter`, a public standalone
     adapter that no built-in spec places in a `HostStage` because `DCASE2025RecordSource` decodes audio and attaches
     DCASE metadata and labels itself;
     `__call__(self, sample: dict[str, Any], rng: np.random.Generator | None) -> dict[str, Any]` with
     `is_stochastic: bool`), executed inside [`justdata.core.engine`](../../src/justdata/core/engine.py) by
     `_SlotExecuteTransform` for training/eval batches and by `_CanonicalRecordTransform` for the per-record stream
     `iter_canonical_records` feeds to cache materialization (both inherit `_WorkerTransformBase` for worker unpickling
     isolation, thread clamping, and attributed source reads, and call `_apply_host_transforms` with their own
     `op_index_offset`; the canonical stream runs inline when `num_workers == 0`). Shared helpers `_grain_map` (which
     defines a local `_CallableMap` `grain.transforms.Map` subclass) and `_start_grain_mp_iterator` keep `grain` a lazy
     import; they hold only picklable module-level transforms (zero captured user closures, zero worker-side registry
     lookups, zero `grain` imports outside [`engine.py`](../../src/justdata/core/engine.py)). `op_index_offset` counts
     stochastic upstream ops already applied, so a tail plan keeps full-pipeline host `op_index` values.
   - `DeviceStage(ops: tuple[DeviceOp, ...] = (), op_index_offset: int = 0)` (in
     [`justdata.jax.stages`](../../src/justdata/jax/stages.py), implementing the JAX-free `DeviceTransform` protocol in
     [`justdata.core.protocols`](../../src/justdata/core/protocols.py), which also exports `CANONICAL_ARRAY_DTYPES` and
     `ALLOWED_ARRAY_DTYPES`): a pure callable `(batch, key: jax.Array | None = None) -> batch` wrapping an ordered tuple
     of pure batch-level `DeviceOp`s where each declares `scope: OpScope` (`"per_sample"` or `"per_batch"`),
     `is_stochastic: bool`, and an optional `cutpoint: str | None` tag. `DeviceStage` exposes aggregate
     `is_stochastic: bool` and passes each stochastic `DeviceOp` its own `(op_index)`-folded key stream (`Key[B]` via
     `fold_sample_keys` for `"per_sample"`, or for `"per_batch"` one batch key from `fold_batch_key` with `shard_id=0`,
     from which the batch mixers' `apply_scoped_batch_mix` folds per-shard keys with `fold_batch_key`, using each data
     shard's `shard_id` under `mixing_scope="per_device"` and `0` under `"global"`), preventing correlated draws across
     multiple stochastic ops in one stage. Unlike the host stage, device `op_index` is positional over *all* ops:
     `op_index = op_index_offset + local_idx` counts deterministic ops too, and `suffix_after(cutpoint)` advances
     `op_index_offset` by the tag's position plus one, so a device tail keeps the full-stage indices.
   - Tail-plan support: Vision supports `start_cutpoint` in `("host_preprocessed", "host_ready")`; Acoustic supports
     `("host_preprocessed", "host_ready", "device_frontend")`, except `CorruptedSpectrogramSpec`, whose `compile`
     accepts only `mode="eval"` with `start_cutpoint` `None` or `"host_ready"` and declares
     `supported_cutpoints=("host_ready",)`. `"host_preprocessed"` skips `host_preprocess` and runs `host_augment` + full
     `DeviceStage`, with `load()` setting `HostStage.op_index_offset` to the number of stochastic `host_preprocess` ops
     so `host_augment` draws keep their full-pipeline `op_index`; `"host_ready"` skips all of `HostStage` and runs full
     `DeviceStage`; `"device_frontend"` skips `HostStage` and runs `DeviceStage` ops strictly after the
     `"device_frontend"` tag.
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
        prefetch: int | None = None,    # 0 when num_workers == 0, else 2
        epoch: int | None = None,
        validate_every_batch: bool = False,
    ) -> DeviceBatchIterator: ...       # context-managed H2D iterator with .close() (synchronous at prefetch=0)
    def iter_ready(
        self,
        *,
        key: jax.Array | None = None,   # defaults to self.run_key if device_transform.is_stochastic
        sharding: jax.sharding.Sharding | None = None,
        prefetch: int | None = None,    # 0 when num_workers == 0, else 2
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
  `num_workers == 0` and `prefetch=None` resolves to `0` there), setting
  `LoaderOptions(global_batch_size=..., num_workers=0)` alone runs host and device synchronously on the consumer thread
  and eagerly with standard stack traces and `breakpoint()` (an explicit `prefetch>0` puts `RecordSource` and
  `HostTransform` code back on the `justdata-device-prefetch` thread for H2D overlap). Callers can fuse
  `bundle.device_transform` inside `@eqx.filter_jit def train_step(...)` or wrap `jax.jit(bundle.device_transform)`
  standalone when iterating on augmentation parameters or FixRes (train-test resolution adjustment) sizes without
  recompiling the model and optimizer.
- **Minimal registries:** Generic `Registry[T]` in
  [`src/justdata/core/registry.py`](../../src/justdata/core/registry.py) (which also exports `qualified_name`) handles
  thread-safe exact-key lookups and explicit aliases (`PRESET_REGISTRY`, `DATASET_REGISTRY`, and plain `Registry[Any]`
  modality registries `VISION_CORRUPTION_REGISTRY` / `ACOUSTIC_CORRUPTION_REGISTRY`, which the modality corruption
  registry modules import directly and the public `CORRUPTION_REGISTRIES` mapping / `get_corruption_registry(modality)`
  (raising `ValueError` for an unknown modality) expose by `Modality`, while corruption version contracts live in the
  modality corruption registries). [`src/justdata/core/sources.py`](../../src/justdata/core/sources.py) retains the
  longest-prefix URI resolver (8 registered prefixes: `"hf:"`, `"hf_audio:"`, `"zenodo:"`, `"local_audio:"`,
  `"dcase2025:"`, `"dcase2025_task1"`, `"wilds:"`, `"tfds:"`) and exports `list_source_prefixes`. Global string adapter
  registration (`core/adapters.py`) is retired; `InventorySource.adapter` accepts `Callable[[dict], dict] | None` only,
  and each `RecordSource` emits canonical records directly.

### 4. Unified Random-Access Host Engine ([`justdata.core.engine`](../../src/justdata/core/engine.py)) & Metadata Contracts

Google Grain is isolated behind [`justdata.core.engine`](../../src/justdata/core/engine.py) so public APIs expose
`justdata`'s modality-neutral `RecordSource` and `HostTransform` protocols rather than pre-1.0 Grain types.

#### 4.1 Unified Random-Access Execution, Multi-Split Composition & Deterministic Host RNG

Every built-in v2.0 source is $O(1)$ random-access indexable: Hugging Face `datasets.load_dataset(..., cache_dir=...)`
caches locally as uncompressed memory-mapped Arrow IPC (`ds_hf[i]` does not decompress Parquet row groups), while
`zenodo:`, `wilds:` (for datasets exposing on-disk image paths), `local_audio:`, `dcase2025:`, and local vision file
lists build deterministic local path tables at startup, and `AdmittedInventory` v2 / `CachePolicy` v2 / `ArrayRecord`
are natively indexed. Arrow-backed `RecordSource`s omit open `pyarrow.memory_map` handles in
`__getstate__`—`ArrowRecordStore.__getstate__` pickles a 3-tuple `(path, manifest, mmap)` and
`AdmittedInventory.__getstate__` pickles a 5-tuple `(path, report, manifest, schema.to_dict(), mmap)` (reconstructing
`BatchSchema` via `BatchSchema.from_dict` in `__setstate__`)—and open per-worker memory-mapped readers lazily on first
worker `__getitem__` (with fork-PID reset) without re-hashing the file (verification runs once in the main process prior
to spawning workers).

- **Single `RecordSource` protocol:** Every source implements `__len__`, `__getitem__(index)`, `source_digest() -> str`
  (the SHA-256 hex digest of the canonical snapshot manifest for `AdmittedInventory`; the manifest `fingerprint` of an
  `ArrowRecordStore`, or the SHA-256 of its `manifest.json` when that is empty; otherwise the SHA-256 hex digest of
  `canonical_config_json` over a per-source descriptor, such as per-record file stat entries (`{path, size, mtime_ns}`,
  or `{path, exists: false}` for a missing file) with labels or record identifiers for local vision file lists,
  `local_audio:`, and `dcase2025:` (the latter two adding the resolved manifest path), the Hugging Face Arrow
  `_fingerprint` with dataset, split, length, and column names for `hf:` / `hf_audio:`, and child digests for
  `ConcatRecordSource` / `IndexedRecordSource`), and main-process-only
  `get_record_metadata(index) -> Mapping[str, Any]`. Multi-split or multi-source calls (`split: str | Sequence[str]` or
  a sequence of sources) compose via an index-offset `ConcatRecordSource`, while filtered views wrap an index map in
  `IndexedRecordSource`. `ConcatRecordSource.source_digest()` is the SHA-256 of
  `canonical_config_json({"kind": "concat", "sources": [{"digest", "length", "split"?}, ...]})` (`split` only when
  `split_names` is set), and `IndexedRecordSource.source_digest()` is the SHA-256 of
  `canonical_config_json({"kind": "indexed", "source_digest", "pre_filter_digest", "count"})`.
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
  `row_id` (`int64`) is derived by `derive_row_id` in
  [`src/justdata/core/metadata.py`](../../src/justdata/core/metadata.py) from integer `metadata["row_id"]` if present,
  else a 63-bit `stable_int64_hash` of composite `(dataset, split, clip_id)`, else `metadata["example_id"]` (integer or
  `stable_int64_hash`), falling back to `global_record_index`; `MetadataSidecar` keys rows separately via
  `_sidecar_example_id` in [`src/justdata/core/metadata.py`](../../src/justdata/core/metadata.py) (the composite
  `(dataset, split, clip_id)` hash, else an integer `example_id` in `[0, 2**63)` or a hashed string `example_id`) and
  raises `ValueError` for records with neither; and `view_id` (`int64`) identifies a derived view matching static view
  descriptors on `PipelinePlan` (distinct from `LoaderOptions.view`, which selects an independent deterministic
  epoch/RNG stream).
- **Record-addressed host RNG (resume- and worker-count-invariant):** Let `run_seed = loader_options.seed`. Stochastic
  `HostTransform`s run inside the picklable `_SlotExecuteTransform` (or, for cache materialization,
  `_CanonicalRecordTransform`) in [`src/justdata/core/engine.py`](../../src/justdata/core/engine.py); worker execution
  wraps them through `_grain_map` (using a local `_CallableMap` `grain.transforms.Map` subclass), while
  `iter_canonical_records` calls `_CanonicalRecordTransform` directly when `num_workers == 0`. Both call the
  module-level `_apply_host_transforms`, which derives per-record `PCG64` NumPy generators (`make_host_rng`) seeded from
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)`—where `op_index` starts at
  `HostStage.op_index_offset` and increments strictly on `op.is_stochastic == True` transforms—rather than Grain's
  positional `RandomMap` counter, guaranteeing identical host augmentations across mid-epoch slice resumes,
  `num_workers=0` vs. `N`, and any host count. Epoch shuffling in `mode="train"` uses 4-round Feistel permutation
  (`_FEISTEL_ROUNDS = 4`) seeded with the first four bytes, read little-endian as an unsigned 32-bit integer, of
  `SHA-256("justdata.feistel.v2:<run_seed>:<epoch>:<view>")`. `mode="eval"` deliberately skips the permutation and reads
  records in identity order (`global_record_index = perm_pos`), so eval order is stable across seeds and epochs, eval
  batches are easy to trace back to records, and saved eval `ReplayState` positions stay valid.

#### 4.2 IPC, Worker Threadpool Auto-Budgeting, `/dev/shm` Preflight & Metadata/Sidecar Semantics

- **Native Grain `MapDataset` collation & selective `SharedMemoryArray`:**
  [`src/justdata/core/engine.py`](../../src/justdata/core/engine.py) composes Grain `MapDataset` -> a single
  `_grain_map(..., slot_fn)` mapping `slot_k -> (b, u)`, checking `u >= N` for sentinel `-1`, computing
  `perm_pos = u // R`, skipping `grain.experimental.index_shuffle` in `mode="eval"` (`not self._shuffle`) and when
  `N == 1` (mapping every slot to record `0`), and calling lazy $O(1)$-memory stateless 4-round Feistel
  `index_shuffle(index=perm_pos, max_index=N - 1, ...)` in `mode="train"` (never materializing an $O(N)$ `int64` index
  array) before invoking `source[global_record_index]` + `HostStage` -> worker-side batching with dynamic-dim sentinel
  reconciliation (`_batch_samples_with_sentinel_reconciliation` + `_build_sentinel_metadata_template`) ->
  `_PostBatchTransform` (attaching rank-0 `epoch`/`view`/`batch_index` and, when `num_workers > 0`, making non-object
  `>= 64 KiB` arrays C-contiguous) -> `.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))` ->
  `grain.experimental.WithOptionsIterDataset(..., grain.experimental.DatasetOptions(min_shm_size=65_536))` ->
  `.mp_prefetch(...)` (default `num_workers=4`, `per_worker_buffer_size=2`). Keeping
  `min_shm_size = SHM_MIN_NBYTES = 65_536` ensures only non-empty, non-object NumPy array leaves of at least 64 KiB
  cross POSIX shared memory (one `SharedMemoryArray` segment each) while smaller leaves stay inline in the pickled
  batch, so shared-memory file descriptors per in-flight batch scale with the number of such large leaves rather than
  the total leaf count. On normal close or early abort, `_finalize_raw_iterator` drains and shuts down Grain private
  iterator internals (taking the shard-future queue `_prefetch_ds_iter._buffer` under `_prefetch_ds_iter._lock`,
  cancelling its pending futures, shutting down `_prefetch_ds_iter._executor`, closing completed shard iterators,
  `_iterators_in_use`, `_exhausted_iterators`, and their `_maybe_nonnative_parent` chains, draining each iterator's
  `_buffer` via `get_nowait()` and releasing drained leaves through `SharedMemoryArray.unlink_on_del()` or
  `close_and_unlink_shm()`, and flushing `SharedMemoryArray._del_thread_pool`) to stop shard workers promptly and unlink
  all buffered `/dev/shm` segments.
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
  crashing with `SIGBUS`/`ENOSPC`.
  `check_dev_shm_preflight(*, num_workers, per_worker_buffer_size, estimated_shm_batch_bytes, shm_path="/dev/shm")`
  compares against `statvfs` `f_bavail * f_frsize` and raises `RuntimeError`; it is a no-op off Linux, when
  `num_workers <= 0` or the estimate is `<= 0`, or when `shm_path` does not exist.
  `estimate_shm_batch_bytes(host_schema, host_batch_size, *, record=None)` counts every numeric leaf whose per-batch
  size is at or above `SHM_MIN_NBYTES`, sizing leaves with a dynamic (`None`) inner dimension from `record` (a
  `ValueError` without one), so variable-length payloads give a best-effort estimate rather than a hard upper bound;
  `build_host_iterator` measures its first host slot in the main process as that record when the host schema has a
  dynamic leaf, `num_workers > 0`, and `/dev/shm` exists on Linux; when `iter_canonical_records` runs with
  `num_workers > 0` and receives no `estimated_shm_record_bytes`, it runs the full transform chain on record 0 in the
  main process to measure one record when `/dev/shm` exists on Linux (elsewhere the estimate is 0, which skips the
  preflight); with `num_workers == 0` it yields records synchronously without a preflight. `build_host_iterator` accepts
  an optional `trace_span` context-manager callback injected by `justdata.jax` (`jax.profiler.TraceAnnotation`),
  wrapping batch fetches in the `"justdata.host.next"` trace span so `justdata.core` never imports `jax`.
- **`metadata_mode` and `MetadataSidecar` contracts
  ([`src/justdata/core/metadata.py`](../../src/justdata/core/metadata.py)):**
  - **`metadata_mode`:** `"none"` omits `batch["metadata"]`; `"numeric_only"` (default on `LoaderOptions`) keeps, via
    `numeric_metadata`, only leaves with a NumPy bool/integer/float/complex dtype kind or a Python
    `bool`/`int`/`float`/`complex` value, recursing into nested mappings and dropping those left empty, so strings
    (stripped as in v1, never auto-hashed), bytes, `None`, Python lists/tuples, and object arrays are omitted—while in
    [`engine.py`](../../src/justdata/core/engine.py), whenever a record carries a non-empty `metadata` mapping (even if
    all keys are strings), workers still inject `row_id: int64` and `view_id: int64` and emit
    `batch["metadata"] = {"row_id": int64[B], "view_id": int64[B]}` alongside any numeric leaves (`batch["metadata"]` is
    omitted only when raw metadata is absent/`{}`, `host_schema` declares no numeric `metadata.*` leaves, and no sidecar
    is attached; the main process decides this once per source by probing `source.get_record_metadata(0)`, whose
    exception propagates from `build_host_iterator`, to build the sentinel metadata template (built only under
    `"numeric_only"` from the `host_schema`'s batched non-string `metadata.*` leaves with dynamic dimensions as `0`,
    plus record 0's numeric metadata leaves and `int64` `row_id`/`view_id` scalars whenever any metadata or a sidecar is
    present), and batch collation requires every valid row to share the first valid row's keys, raising `ValueError`
    when a later row adds or drops a key or a valid row's leaf shape differs (sentinel rows missing a key or mismatching
    a leaf's shape or dtype are zero-filled from the first valid row), so sources must carry metadata uniformly;
    standalone `apply_metadata_mode` in [`metadata.py`](../../src/justdata/core/metadata.py) pops empty `metadata`
    without injecting `row_id`/`view_id`; `stable_int64_hash`, used for `row_id`, `view_id`, sidecar example keys, the
    acoustic `MetadataEncoder` `source_id_hash`/`example_id` fields, `corruption_identity_hash`, and the corruption RNG
    salts (the vision and acoustic `identity_salt` and the vision per-step stack salt), derives a non-negative 63-bit
    signed `int64` from the first eight big-endian bytes of SHA-256); `"full"` (supported on `iter_host` only; raises
    `ValueError` on `iter_device` or `iter_ready`) replaces `batch["metadata"]` with the original Python values joined
    in $O(B)$ in the main process via `source.get_record_metadata(idx)`, laid out column-wise as nested dicts of
    per-path Python lists padded for sentinel and missing rows with a default chosen from the first non-`None` value of
    each path (`False`, `0`, `0.0`, `""`, `b""`, else `None`). On the batched `iter_host`/`iter_device`/`iter_ready`
    path workers send zero strings over IPC; the unbatched canonical stream (`iter_canonical_records`, feeding host
    cache materialization and the `device_frontend` ETL) returns whole transformed records, string metadata included,
    from workers when `num_workers > 0`, and the ETL strips string metadata in the main process before the device prefix
    runs. Worker-side `row_id` takes an explicit integer `row_id` from the record metadata, else the `stable_int64_hash`
    of `"dataset::split::clip_id"`, else an integer `example_id` in `[0, 2**63)` as-is or any other `example_id` hashed,
    else `global_record_index`; `view_id` is always the static plan view id, and record metadata carrying a `view_id`
    key raises `ValueError` under `metadata_mode="numeric_only"` (checked on record 0 in the main process before workers
    start, then on each record in the worker), with or without a sidecar.
    [`metadata.py`](../../src/justdata/core/metadata.py) also exports `python_value`, `get_metadata_value`,
    `json_value`, `validate_sidecar_usage`, `derive_row_id`, `combined_view_metadata`, the `MetadataMode` alias with its
    `VALID_METADATA_MODES` set, and the `SidecarPolicy` alias (`"resume"`, `"create"`, `"overwrite"`);
    [`engine.py`](../../src/justdata/core/engine.py) imports `MetadataSidecar`, `combined_view_metadata`,
    `derive_row_id`, `numeric_metadata`, and `validate_sidecar_usage` from it for worker-side `row_id`/`view_id`
    derivation (using `MetadataSidecar.view_key` and keeping only `_derive_static_view_id` engine-private), and
    `justdata.jax.loader` imports `combined_view_metadata` from `metadata.py` so `iter_device` and `iter_host` combine
    view descriptors identically.
  - **`MetadataSidecar`:** Keeps v1's precomputed constructors `MetadataSidecar.from_metadata` and `from_inventory`,
    `read_jsonl`, `digest`, and `write_jsonl(path, *, policy="resume"|"create"|"overwrite")` (keyword-only `policy`,
    `os.fsync` on both the temp file and parent directory `O_DIRECTORY` across atomic `os.replace`). v2 adds
    keyword-only `path`, `policy`, and `immutable: bool = False` to the parameterless v1 `__init__`, adds the
    main-process `record_metadata`, `record_batch` (called by `HostBatchIterator.__next__` and
    `justdata.jax.loader._make_sidecar_tracking_handler`), `flush`, and `close` methods, and locks `immutable=True` once
    `from_metadata` or `from_inventory` finishes populating, so direct `add()`/`add_view()`/`add_view_metadata()`
    mutation raises `ValueError`. `from_inventory` reads `metadata.arrow` via `ArrowRecordStore` (without opening
    `records.arrow`) and keys each retained row with `_sidecar_example_id` over all of its metadata fields and
    `_identity(metadata)` (the composite `(dataset, split, clip_id)` when present, else `example_id`), as
    `record_metadata` does, where v1 keyed every row by its `example_id` (the inventory `record_id`) alone with identity
    `{"example_id": record_id}`. Reserved `_TRANSPORT_FIELDS` (`row_id`, `row_fingerprint`, `view_id`,
    `view_fingerprint`) remain rejected as input keys; immutable verification compares full in-memory
    `identities[row_id]` and `view_records[(row_id, view_id)]` dicts directly while using per-key subset matching on
    `records[row_id]` (`self.records[row_id].get(name) != value`) so extra provenance fields such as `"source_record"`
    from `from_inventory()` do not fail verification. Sidecars map `row_id -> record_metadata` (from
    `source.get_record_metadata(idx)`) and `(row_id, view_id) -> view_metadata` (`combined_view_metadata` passes a
    single mapping in `PipelinePlan.view_descriptors` through and wraps two or more as `{"views": [...]}`; a non-empty
    result—including numeric-only descriptors—hashes via `view_key` into `view_records`, so one `view_id` covers all of
    a plan's descriptors, while no descriptors or a single empty one map to `view_id == 0`). Incremental updates during
    single-host iteration buffer in main-process RAM and flush once atomically on iterator `.close()` (preventing
    $O(N^2)$ disk rewrites). Whenever `topology.process_count > 1`, `validate_sidecar_usage` rejects *all* mutable
    sidecars (`not sidecar.immutable`, including in-memory `MetadataSidecar(path=None)`) with `ValueError` in favor of
    precomputed immutable sidecars (`MetadataSidecar.from_inventory` / `from_metadata`); `load_replay_epoch` rejects
    every mutable sidecar on any topology (`ReplayError("unsupported_replay", "streaming_sidecar", ...)`), and any
    attached sidecar requires `metadata_mode="numeric_only"` (so `iter_host(metadata_mode="full" | "none")` with a
    sidecar raises `ValueError`). During `iter_device`, `DevicePrefetcher` retains a small host-side
    `(global_record_index, view_id, padding_mask)` tuple alongside each prefetched device batch so sidecar updates never
    force a D2H sync stall. `iter_device` builds its host iterator without the sidecar, so device batches carry
    worker-derived `row_id`/`view_id`, while `iter_host` overwrites them with the IDs `record_metadata` returns. The two
    agree for every record a sidecar accepts: the sidecar rejects the reserved `row_id`/`view_id` input keys, derives
    the same composite or `example_id` identity, and raises `ValueError` for an integer `example_id` outside
    `[0, 2**63)`, an `example_id` that is neither an integer nor a string (such as a `bool` or `float`), or a record
    with no identity, where the worker would hash it or fall back to `global_record_index`.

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
    epoch's stateless Feistel permutation of `0..N-1` in `mode="train"`, or over `0..N-1` in identity order in
    `mode="eval"` (a deliberate choice for stable, traceable eval order). Within each global batch, a bijective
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
    (`iter_device` / `iter_ready` default `prefetch` to `2` when `num_workers > 0` and to `0` when `num_workers == 0`,
    staging at most `prefetch` device batches ahead of the consumer by reserving a slot before each H2D transfer;
    `prefetch=0` runs synchronously on the consumer thread with no background thread) performs async per-leaf device
    placement on single-host runs and process-local global array assembly with explicit global shapes on multi-host runs
    (`process_count > 1`), emitting `"justdata.h2d"`, `"justdata.prefetch_wait"`, and `"justdata.device_transform"`
    `TraceAnnotation` spans. `DevicePrefetcher.__init__` asserts equal cross-host `cardinality` once on the caller's
    thread via `multihost_utils.assert_equal` (`jnp.int32`) whenever `cardinality` is known, `process_count > 1`, and
    `jax.distributed.is_initialized()`. Shutdown sets a stop event, drains the queue of prefetched device batches
    (shared memory was already copied and unlinked by `HostBatchIterator`), joins the producer thread with a 5-second
    timeout (`suppress_clean_callbacks` on error exit), and propagates worker or H2D exceptions onto the consumer thread
    without deadlocking. The producer thread holds only a weak reference to its `DevicePrefetcher`, so an abandoned,
    unclosed iterator is still finalized.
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
      `_invoke_local_with_mask_guard`, which, when the batch carries `padding_mask`, restores padded rows and every row
      of a shard with `<= 1` valid row to their input values on each leaf whose shape and dtype the mixer keeps, while
      leaves the mixer converts or adds, such as sparse labels turned into soft labels, come from the mixer output)
      before reshaping back to `[B_global, ...]`. Because `jax.random.beta` lowers through `jax.random.gamma`'s
      rejection `while_loop` and inserts cross-device `all-reduce` collectives under GSPMD `NamedSharding`,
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
      explicit partner (`AST_MIX_WAVEFORM` in the batch, written by a caller's host transform; nothing in `justdata`
      writes it), which mixes every unpadded row with its precomputed partner using `AST_MIX_LAMBDA` when present, else
      `[B]` lambdas drawn with `sample_beta(alpha)` directly from the op key, and ignores `mixup_prob`, `mixing_scope`,
      and `data_shards`, matching v1.7.0, which mixed whenever `AST_MIX_WAVEFORM` was present.
    - Every mixer (`MixupCutMixOp`, `WavMix`, `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`, `BatchMixStyle`) honors
      `padding_mask`. `sample_valid_partner_indices` draws partners strictly from `padding_mask == True` rows as a
      uniform random permutation of the packed valid indices (an `argsort` over uniform noise with padded rows keyed
      past every valid row), applying a cyclic shift only when the draw is the full identity, so individual rows may
      still pair with themselves. Padded rows pair with themselves, and shards with `<= 1` valid row get identity
      partners behind empty-shard guards; for mixers run through `apply_scoped_batch_mix`, its mask guard then restores
      those rows exactly on shape- and dtype-preserving leaves.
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
    cryptographic content verification while the `hf:`, `hf_audio:`, `tfds:`, `wilds:`, `zenodo:`, file-pair,
    local-audio, and DCASE sources' `source_digest()` verifies dataset fingerprints, configuration, or file
    path/size/`mtime_ns` stats only), `config_digest`, `run_seed`, `epoch`, `view`, `global_batch_size`,
    `drop_remainder`, `total_batches`, `next_batch`, `mixing_scope`, `data_shards`, and generic
    `backend_versions: Mapping[str, str]` collected without importing JAX/Grain by
    [`collect_backend_versions`](../../src/justdata/core/replay.py) (core versions
    `python`/`grain`/`numpy`/`jax`/`pyarrow`/`justdata`, always present, plus installed library versions declared by the
    active modality spec, whose keys may not shadow a core key (`ValueError`)—keeping
    [`justdata.core.replay`](../../src/justdata/core/replay.py) modality-neutral). `ReplayState.validate_compatible()`
    checks exact equality on all fields except `next_batch`, raising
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
    windows use the same half-pixel grid in NumPy), and, in `corruptions`, the `cv2.filter2D` kernels behind the
    [`filters.py`](../../src/justdata/vision/host/filters.py) `depthwise_hwc`, `gaussian_blur_hwc`, and
    `gaussian_filter2d` helpers, `cv2.erode`, `float32` `cv2.warpAffine` warps, and the `cv2.resize` of the
    `plasma_field` map, while `motion_blur` and `rain` correlate through the `np.fft.rfft2`/`irfft2` `correlate_hwc` in
    `filters.py` and `jpeg_compression` is a Pillow JPEG encode/decode round trip; **pure NumPy (`np.float64`,
    `np.fft`)** for [`src/justdata/vision/host/poisson.py`](../../src/justdata/vision/host/poisson.py) (Poisson seamless
    region cloning via FFT DST-I).
  - Shared [`src/justdata/vision/host/decode.py`](../../src/justdata/vision/host/decode.py) enforces the 256 MiB
    raw-byte budget and Pillow header check on encoded payloads (bytes, paths, `{bytes, path}` mappings) and the 32,768
    px dimension and 64M-pixel caps on every payload across *all* vision sources (`zenodo:`, `hf:`,
    [`files.py`](../../src/justdata/vision/host/sources/files.py), `wilds:`, `tfds:`); already-decoded payloads (PIL
    images, checked before `convert`, and arrays such as the `wilds:` in-memory path and `tfds:` decoded images) get
    only the dimension and pixel caps; an in-memory `WILDSVisionRecordSource` checks its arrays once, in its
    constructor. These limits are defaults: every decode/validate helper, `DecodeVisionImage`, `NormalizeVisionRecord`,
    and the `HFVisionRecordSource`, `FilePairRecordSource`, `WILDSVisionRecordSource`, and `TFDSRecordSource`
    constructors accept optional positive `max_bytes` (where encoded bytes exist), `max_dim`, and `max_pixels` overrides
    that replace them as given (`None` keeps the default), while the URI loaders (`hf:`, `tfds:`, `wilds:`, `zenodo:`)
    always validate at the defaults. `decode_mask_png` (accepting `bytes | bytearray | memoryview` and `dtype` `uint8`
    or `uint16`) retains raw PNG IHDR header validation ahead of Pillow to reject paletted/RGB masks before decoding.
    [`src/justdata/vision/host/sources/hf.py`](../../src/justdata/vision/host/sources/hf.py) casts every image and mask
    column (auto-detecting `"mask"` and `"panoptic_mask"` when `mask_column=None`) whose feature is a decoding
    `datasets.Image` to `Image(decode=False)` (non-`Image` columns and objects without `cast_column` or `features` stay
    as they are, and their already-decoded PIL or array payloads get only the dimension and pixel caps) so raw
    `{bytes, path}` payloads always pass through
    [`justdata.vision.host.decode`](../../src/justdata/vision/host/decode.py) and `decode_mask_png` before Pillow
    decoding. The registered `hf:` URI loader passes only `data_dir` and `require_label=False` to
    `load_huggingface_vision_splits`, so label-free and image-and-mask-only splits load through `hf:` (records then omit
    `label`, which the DINOv2 `_DropKeysTransform` drops only when present) and only a missing `image` column raises
    `ValueError`; called directly, `load_huggingface_vision_splits` keeps `require_label=True` by default and then also
    requires the label column. `HFVisionRecordSource.missing_record_keys()` maps `"label"` to a reason naming the absent
    label column (an empty mapping when the column exists), so `load()` rejects a spec whose `host_schema` needs
    `label`, such as classification, over a label-free split before iteration.
  - **Classification `EvalViewConfig` & `wilds:rxrx1` parity:** `VisionClassificationSpec` supports `EvalViewConfig`
    (`center_crop`, `resize_crop`, and `multi_crop`—keying 5D `[B, V, H, W, 3]` output on `num_views > 1` so any `V=1`
    configuration, including `mode="multi_crop"` with `num_crops=1, include_flip=False`, emits 4D `[B, H, W, 3]`, while
    any mode with `V > 1` emits 5D `[B, V, H, W, 3]` with each `DeviceOp` handling the view axis itself (rank-generic
    broadcasting, nested `jax.vmap`, or axis-aware transposes; `DeviceStage` adds no `vmap`), using a single center crop
    at `num_crops=1`, 4 corners + center at `num_crops=5`, and otherwise `np.linspace`-spaced crops in one row (or
    column) when only `W` (or `H`) exceeds the crop size, else a `ceil(sqrt(num_crops))`-column grid read row-major and
    truncated to `num_crops`; emitting `view_metadata` (`crop_box`, `scale`, `flip`, `view_index`) across *all*
    `EvalViewConfig` modes; and resolving the eval short-side resize across both runtime resizing and `view_descriptors`
    as `EvalViewConfig.resize_size` when set, else `int(image_size / 0.875)` under the default
    `VisionClassificationSpec.val_resize_size="auto"` for every mode including `center_crop`; with an explicit
    `val_resize_size=None`, only `mode="resize_crop"` still resolves to `int(image_size / 0.875)` while
    `mode="center_crop"` keeps `resize_size=None` (with `scale=1.0` unless the short side is below `image_size`, which
    is upsampled to `image_size` and recorded in `scale`)), `random_rot90_hflip`, and
    `normalization_mode: NormalizationMode` (`"mean_std"` or `"per_image"`; for `wilds:rxrx1` per-image per-channel
    standardization, where `normalize_per_image` applies a `1 / sqrt(H * W)` std floor and maps constant images to
    `0.0`).
  - **Permanent pure-Pillow host CPU RA/TA:** `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` run permanently
    in Grain workers via [`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)
    (compiled into `HostStage.augment` by [`src/justdata/vision/specs.py`](../../src/justdata/vision/specs.py); zero
    OpenCV imports; no `vision/device/auto_augment.py`). It preserves v1's canonical 14-op `RAND_AUGMENT_OPS` pool and
    **31-bin magnitude scale** (`B = 30`, matching `torchvision` parameterization: `RandAugment` takes a continuous
    `magnitude` in `[0, 30]` plus optional Gaussian `magnitude_std` noise clipped to `[0, 30]`, while `TrivialAugment`
    and `TrivialAugmentWide` draw an integer bin `m ~ U{0..30}`) in `[0, 255]` `uint8` image space between sequential
    layers so `Equalize`, `Posterize`, and `Solarize` preserve exact integer semantics regardless of layer order. RA/TA
    is forbidden entirely (any `augment_type != "none"`, `ra_config`, or `ta_config`, photometric ops included) on
    recorded-geometry (`VisionSegmentationSpec(recorded_geometry=True)`) and panoptic (`VisionPanopticSpec`) pipelines
    so `target_index_map` never desynchronizes from host-built 1D target tables
    (`VisionSegmentationSpec(recorded_geometry=True)` validation raises `ValueError`, and `VisionPanopticSpec` declares
    no RA/TA fields); nearest-neighbor mask-synced affine RA/TA applies only to
    `VisionSegmentationSpec(recorded_geometry=False)` raw `mask` tensors (the spec builds `RandAugment`/`TrivialAugment`
    with `apply_to_mask=True`, whose host default is `False`, filling vacated pixels with `mask_fill_value`).
  - **Recorded geometry ("replayable dense segmentation") & valid masks:** `DenseGeometryConfig` (13 fields:
    `class_values=()` so presets stay dataset-agnostic until specialized, `ignore_value=255`, `train_crop_size=512`,
    `train_resize_range=(512, 1024)`, `train_scale_range=None`, `horizontal_flip_probability=0.5`,
    `eval_long_side=1024`, `eval_upscale=False`, `eval_canvas=None`, `patch_size=16`, `image_pad_mode="CONSTANT"`,
    `image_pad_value=(0.0, 0.0, 0.0)`, `image_antialias=True`) and `PanopticGeometryConfig` (the same 11 spatial fields,
    omitting `class_values` and `ignore_value`; both `validate()` methods require exactly one of `train_resize_range`
    (two ordered positive integers) and `train_scale_range` (two ordered positive finite numbers), positive integer
    `train_crop_size`, `eval_long_side`, and `patch_size`, `horizontal_flip_probability` in `[0, 1]`, boolean
    `eval_upscale` and `image_antialias`, an `eval_canvas`, when set, of two positive integers divisible by
    `patch_size`, an `image_pad_mode` in `PadMode`, and three finite `image_pad_value` entries in `[0, 255]`, while
    `DenseGeometryConfig.validate()` also applies the semantic class contract below to a non-empty `class_values` and
    otherwise requires an `int32` `ignore_value`) execute coordinate sampling math in host `np.float64` while emitting
    the 19-field v2 `sample["geometry"]` record (`version`, `original_size`, `resized_size`, `model_input_size`,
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
      annotation available, also excluding void and crowd pixels in panoptic—used for loss computation and mask
      matching); panoptic `targets["pixel_valid_mask"]` additionally drops overflow thing pixels under
      `overflow_policy="exclude_supervision"`.
  - **Recorded-geometry seeds, sample checks, replay, restoration & host transforms** (in
    [`geometry.py`](../../src/justdata/vision/host/geometry.py)):
    - Training `sample_dense_geometry` / `sample_panoptic_geometry` take at most one of `seed` and `rng` (both, or
      neither in training, raise `ValueError`; evaluation ignores them): `seed` is an `np.random.Generator`, an `int`,
      or a shape-`[2]` integer array whose values must fit `int64` and are masked to `uint64` before `SeedSequence`, so
      equal `int32` and `int64` values give identical views (boolean or non-integer seeds raise `TypeError`), and `rng`
      must be an `np.random.Generator` (else `TypeError`).
    - `validate_dense_sample(sample, class_values, ignore_value)` requires a positive `[H, W, 3]` image, an optional
      `uint8`/`uint16`/`int16`/`int32`/`int64` `[H, W]` or `[H, W, 1]` mask (squeezed to `[H, W]`) of the image size
      whose values all lie in `class_values` plus `ignore_value` (else
      `ValueError("mask contains undeclared class/ignore values")`; an `ignore_value` outside the mask dtype range also
      raises), and an optional boolean `annotation_valid_mask` of the image size.
      `center_dense_crop(record, center, *, offset=(0, 0))` recenters a training record's crop (an evaluation record
      raises `ValueError`): `center` is a continuous original-frame `[row, column]` (pixel `(r, c)` covers
      `[r, r + 1) x [c, c + 1)`) scaled in `float64` to the resized frame and shifted by `pre_padding`; the crop corner
      is that point minus half the crop size, rounded half up, shifted by the integer `offset` in resized pixels, and
      clipped to valid corners.
    - `replay_dense_geometry(sample, record, *, categorical_fields=None)` requires non-empty record `class_values` and a
      sample at `original_size`, replays `mask` with fill `mask_fill_value`, and emits an all-`False` `pixel_valid_mask`
      when the sample has no mask.
      `replay_panoptic_geometry(sample, record, *, class_values, thing_class_values, void_value, max_segments, categorical_fields=None)`
      rejects a record with non-empty `class_values` or a `mask_fill_value` other than `void_value` (`ValueError`) or
      not `int64` (`TypeError`), validates the sample with `validate_panoptic_sample`, fills the replayed
      `panoptic_mask` with `void_value`, rebuilds `segments` from the valid rows still visible in the view with
      recomputed `int32` `area` (pixel count) and `bbox = [left, top, width, height]` padded to `max_segments`, and
      drops void, crowd, and annotation-invalid pixels from `pixel_valid_mask`.
    - `restore_dense_scores` accepts only floating, finite, positive-size `[H, W, C]` scores and evaluation records with
      no flip, zero `pre_padding`, and `crop_box == [0, 0, *resized_size]` (training, flipped, pre-padded, or cropped
      records raise `ValueError`); with `from_model_input=True` the scores must already match `model_input_size`.
      `restore_dense_predictions` returns `int32` argmax channel indices, not `class_values` IDs.
    - `ValidateDenseSample(class_values, ignore_value=255, keep_original_mask=False)` (checking the class contract at
      construction) and
      `ValidatePanopticSample(class_values, thing_class_values, void_value=0, max_segments=128, keep_original_annotations=False)`
      are deterministic wrappers of `validate_dense_sample` and `validate_panoptic_sample`.
      `DenseGeometryTransform(config, is_training=True, eval_canvas=None, fixed_eval_canvas=True, categorical_fields=(), record_seeds=None)`
      and
      `PanopticGeometryTransform(config, class_values, thing_class_values, void_value=0, max_segments=128, is_training=True, eval_canvas=None, fixed_eval_canvas=True, categorical_fields=())`
      evaluate on `resolve_eval_canvas` when `fixed_eval_canvas=True`, else on `eval_canvas` or `config.eval_canvas`
      when set and on the tight patch multiple (dynamic shape) otherwise. `PanopticGeometryTransform` has no
      `record_seeds`, so its `is_stochastic` is `is_training`, while `DenseGeometryTransform.is_stochastic` is
      `is_training and record_seeds is None`; a seeded training call draws from
      `record_seeds[int(metadata["example_id"])]` (else `record_seeds[global_record_index]`, else `ValueError`), so it
      requires positional record IDs such as the `str(index)` `example_id` of a `FilePairRecordSource` built without
      per-record `metadata`; engine-applied host transforms see no `global_record_index`, which is attached only after
      them. `dense_views_from_files` builds a training transform exactly when `seeds` is passed (its length must match
      `image_paths`) and defaults `fixed_eval_canvas=False`; spec-compiled stages and `load_dense_from_files` pass
      `fixed_eval_canvas=True`.
    - Non-recorded
      `PairedSegmentationCropTransform(image_size, crop_type="random_resized", crop_scale=(0.08, 1.0), crop_ratio=(0.75, 4 / 3), padding=4, pad_mode="REFLECT", interpolation="bicubic", horizontal_flip_probability=0.5, vertical_flip_probability=0.5, mask_fill_value=255, image_key="image", mask_key="mask")`
      draws randomness in the same order as `ClassificationCropTransform` and mirrors each image warp on the mask by
      nearest neighbor (a missing or `None` mask is skipped): `"none"` resizes to the `image_size` square without RNG,
      `random_resized` and `random_resized_hvflip` crop one shared box, `random_pad` first resizes to the square when
      either padded side is shorter than `image_size` and pads the image with `pad_mode` and the mask with
      `mask_fill_value`, `random_hflip` and `resize_random_hflip` both resize to the square and flip, and
      `random_rot90_hflip` rotates by `k` quarter turns and flips before the square resize.
      `PairedSegmentationEvalTransform(image_size, patch_align=False, patch_size=16, eval_canvas=None, mask_fill_value=255, interpolation="bilinear", image_key="image", mask_key="mask")`
      with `patch_align=True` resizes the short side to `image_size`, shrinks to fit the canvas, and pads bottom/right
      (image `0`, mask `mask_fill_value`) onto `eval_canvas` or, when it is `None`, the square of side `image_size`
      rounded up to a `patch_size` multiple (stored back into `eval_canvas`); with `patch_align=False` it resizes
      directly to `eval_canvas` or `(image_size, image_size)`. `eval_canvas` must be divisible by `patch_size` only when
      `patch_align=True`.
  - **Dense evaluation canvas, `original_mask` lookup & opt-in bucketed helper:** `VisionSegmentationSpec` and
    `VisionPanopticSpec` expose `eval_canvas: tuple[int, int] | None = None`: on recorded-geometry
    `VisionSegmentationSpec` and `VisionPanopticSpec`, `spec.eval_canvas=None` falls back to `spec.geometry.eval_canvas`
    first before defaulting to the patch-aligned square derived from `eval_long_side` (callers may pass an explicit
    `(H, W)` rectangle such as `(576, 1024)` for 16:9 LaRS), while on `VisionSegmentationSpec(recorded_geometry=False)`
    (which forbids `geometry`), `eval_canvas=None` resolves to the square of side `image_size` rounded up to a
    `patch_size` multiple when `patch_align=True` (the spec has no `eval_long_side`, so a non-square frame whose
    short-side resize overflows that square shrinks to fit it; pass an explicit patch-aligned `eval_canvas`, or switch
    to `recorded_geometry=True` and `load_bucketed_eval`, which rejects non-recorded specs, to keep the short side at
    `image_size`) and `(image_size, image_size)` when `patch_align=False`. Every dense eval path gives 1 static
    `host_schema` and 1 XLA compilation per `PipelineBundle`. Every `PipelineBundle` keeps a single-cursor $O(1)$
    `ReplayState`. Batched dense evaluation omits variable-shape `original_mask` from static device batches; callers
    retrieve original-resolution ground-truth masks on host via the modality-scoped helper
    `justdata.vision.host.geometry.read_original_mask(source: RecordSource, index: int, *, key: str = "mask") -> np.ndarray`
    (reading `source[index][key]` from any `RecordSource`, including `AdmittedInventory`, `FilePairRecordSource`,
    `ConcatRecordSource`, and `hf:`, and raising `KeyError` when `key` is absent: integer `[H, W]` or `[H, W, 1]`
    ndarrays and nested lists return squeezed to 2D with their dtype kept, and bool or non-integer ndarrays or nested
    lists raise `TypeError`; a `"mask"` PIL image must have a grayscale `L` / `I;16` / `I;16B` / `I;16L` / `I` mode and
    returns as an array, while a `"panoptic_mask"` PIL image in any 2D integer mode (`P` included) returns cast to
    `int64`, and any other PIL mode raises `ValueError`; a `"panoptic_mask"` given as a `uint8[H, W, 3]` array or
    RGB/RGBA PIL image decodes via `decode_panoptic_rgb`; PNG bytes, paths, and `{bytes, path}` mappings decode `"mask"`
    via single-channel `decode_mask_png` and `"panoptic_mask"` via 8-bit RGB/RGBA or grayscale (cast to `int64`) PNG
    decoding, which only custom `RecordSource`s returning raw payloads reach (`AdmittedInventory` records are always
    numeric ndarrays), since `FilePairRecordSource` emits only an already-decoded `"mask"` and `hf:` decodes both mask
    columns through grayscale-only `decode_mask_payload`, rejecting RGB panoptic PNGs; or `iter_host` at
    `global_batch_size=1` when `keep_original_mask=True`). Opt-in multi-aspect bucketing is implemented outside `host/`
    in [`src/justdata/vision/eval_buckets.py`](../../src/justdata/vision/eval_buckets.py) (exporting
    `MAX_EVAL_BUCKETS = 6` and `load_bucketed_eval`, lazily re-exported at `justdata.vision.load_bucketed_eval`) with
    signature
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
    semantic `len(class_values)` and panoptic `max_segments`, plus `VisionPanopticSpec.max_targets`, to
    `_MAX_INT16_TARGETS = 32767`, defined in `semantic_targets.py`) run all dynamic segment validation, sorting,
    overflow ranking, and merging on host NumPy, emitting a single 2D `target_index_map: int16[H, W]` (`-1` for
    void/unassigned) plus 1D target tables—cutting mask IPC and PCIe volume by `(T / 2)×` (`32×–64×` for panoptic
    `max_targets=64–128`; `1.5×` for 3-class LaRS semantic masks):
    - [`panoptic_targets.py`](../../src/justdata/vision/host/panoptic_targets.py) packs active targets contiguously into
      `0..count-1` and emits **10 keys** (`class_ids`, `class_indices`, `segment_ids`, `is_thing`, `target_index_map`,
      `target_valid_mask`, `pixel_valid_mask`, `num_targets`, `num_overflow_things`, `supervision_valid`).
      `validate_panoptic_sample(sample, *, class_values, thing_class_values, void_value=0, max_segments)` requires
      non-empty unique non-negative `int32` `class_values`, `thing_class_values` a unique subset of them, a non-negative
      `int64` `void_value`, `0 < max_segments <= 32767`, a positive `[H, W, 3]` image, a non-negative
      `uint8`/`uint16`/`int16`/`int32`/`int64` `[H, W]` `panoptic_mask` of the image size (returned as `int64`), an
      optional boolean `annotation_valid_mask` of that size, and `segments` with exactly the keys `segment_ids: int64`,
      `category_ids: int32`, `is_crowd: bool`, and `valid_mask: bool` (or those plus both `area` and `bbox`) as
      equal-length 1D arrays; among valid rows it rejects more than `max_segments` rows (`"segment capacity exceeded"`),
      negative IDs, IDs equal to `void_value`, duplicate IDs, categories outside `class_values`, and any disagreement
      between the map's non-void IDs and the table, then returns the valid rows sorted by segment ID and zero-padded to
      `max_segments` (dropping `area` and `bbox`).
      `panoptic_map_to_targets(mask, segments, *, class_values, thing_class_values, void_value=0, max_segments, pixel_valid_mask, example_valid=True, overflow_policy="error")`
      treats `max_segments` as the target capacity (the table may hold more rows), drops void, crowd, and invalid
      (`~pixel_valid_mask` or `example_valid=False`) pixels, and orders targets as present stuff classes in
      `class_values` order, then non-crowd things with valid pixels by category order and segment ID, then merged
      overflow targets. When stuff and thing targets exceed `max_segments`, `"error"` raises
      `ValueError("panoptic target capacity exceeded")`; the other policies rank things by valid area (descending, ties
      in target order) and keep the largest that fit as their own targets: `"exclude_supervision"` removes the remaining
      things' pixels from `pixel_valid_mask`, and `"merge_by_category"` reserves one merged target per category with
      leftover things (in category order, with `segment_ids` set to `void_value` and `is_thing=False`), keeping a
      category's single leftover thing as its own instance; both raise the same error when the stuff targets plus any
      required merged targets alone do not fit. `num_overflow_things` counts things without their own target,
      `num_targets` the active targets, and `supervision_valid` whether any pixel stays valid.
      `panoptic_map_to_semantic(mask, segments, *, class_values, thing_class_values, semantic_values, ignore_value=255, void_value=0, max_segments, annotation_valid_mask=None, include_crowd=True)`
      maps each category to the `semantic_values` entry at its `class_values` position as `int32[H, W]`, writing
      `ignore_value` on void, annotation-invalid, and (with `include_crowd=False`) crowd pixels. `with_panoptic_targets`
      / `PanopticTargetsTransform` and `with_semantic_targets` / `SemanticTargetsTransform` nest the tables under
      `sample["targets"]`, require `pixel_valid_mask`, raise `ValueError("sample already contains targets")` on a second
      call, and pass `padding_mask` (default `True`) as `example_valid`.
    - [`semantic_targets.py`](../../src/justdata/vision/host/semantic_targets.py) stores sparse `class_values` slot
      indices `0..len(class_values)-1` and emits **7 keys** (`class_ids`, `class_indices`, `target_index_map`,
      `target_valid_mask`, `pixel_valid_mask`, `num_targets`, `supervision_valid`, omitting `segment_ids`, `is_thing`,
      and `num_overflow_things`). `VisionSegmentationSpec._build_schemas` intentionally omits `"mask"` from static
      `host_schema`/`device_schema` so mask-free inference
      (`load_dense_from_files(..., mask_paths=None, emit_semantic_targets=False)`) and varying integer mask dtypes
      (recorded-geometry validation and semantic-target encoding accept the `_CATEGORICAL_DTYPES` members
      `uint8`/`uint16`/`int16`/`int32`/`int64`, the tuple that also gates `panoptic_mask` and non-boolean
      `categorical_fields`; non-recorded RA/TA accepts any integer dtype) work cleanly (`targets` defines the canonical
      supervision schema when `emit_semantic_targets=True`). Aligned
      `expand_target_index_map(target_index_map, max_targets: int, *, target_valid_mask=None)` helpers live in both
      [`vision/host/semantic_targets.py`](../../src/justdata/vision/host/semantic_targets.py) (JAX-free NumPy helper for
      host utilities/tests) and [`vision/device/targets.py`](../../src/justdata/vision/device/targets.py) (pure-JAX
      kernel backing `ExpandTargetIndexMapOp`).
      `semantic_map_to_targets(mask, *, class_values, ignore_value, pixel_valid_mask, example_valid=True)` applies the
      semantic class contract (non-empty unique `int` `class_values`, at most `32767` of them, and an `int`
      `ignore_value` outside them, all in `int32` range; shared by `DenseGeometryConfig.validate()`,
      `ValidateDenseSample`, and `SemanticTargetsTransform`) and emits `class_ids` (`class_values` as `int32`),
      `class_indices` (`0..T-1`), `target_index_map` (the slot of each valid labeled pixel, else `-1`),
      `target_valid_mask` (classes present among valid pixels), the refined `pixel_valid_mask`
      (`pixel_valid_mask & (mask != ignore_value) & example_valid`), `num_targets` (the number of present classes), and
      `supervision_valid` (any class present); a `None` mask requires an all-`False` `pixel_valid_mask` and yields no
      targets. The host `expand_target_index_map` requires a positive `int` `max_targets` and an integer rank-2
      (`[H, W] -> [T, H, W]`) or rank-3 (`[B, H, W] -> [B, T, H, W]`) map, else `ValueError` or `TypeError`.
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
    (`COMPOSITE_VERSION = "2.1.0"`, the v1.7.0 version string, while `CompositeDescriptor.identity` differs from v1.7.0
    because its hashed `draws` entry names the `PCG64` stream instead of Philox; using Pillow `'F'` float resizing),
    [`src/justdata/vision/host/horizon.py`](../../src/justdata/vision/host/horizon.py), and
    [`src/justdata/vision/host/heatmaps.py`](../../src/justdata/vision/host/heatmaps.py). All three vision corruption
    families bump their descriptor version hashed into `ExecutedConfig` to `2.0.0` because their underlying kernels
    change from TensorFlow to NumPy/OpenCV/Pillow; every descriptor also renames its `implementation` (`tensorflow` to
    `numpy`, or `pillow` for `jpeg_compression`, and `_v1` to `_v2`) and rewrites its `seed_contract` for `PCG64` seeds,
    and `gaussian_blur`, `gaussian_noise`, `jpeg_compression`, and `shot_noise` update their `implementation_parameters`
    (OpenCV `filter2d` convolution, `pcg64` draws, Pillow `subsampling` instead of TensorFlow decode options), while
    severity tables, `identity_parameters`, `interpolation`, domains, dtypes, and rounding/clipping policies match
    v1.7.0. JAX-bound `PipelineBundle` builders live outside `host/` at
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
    building path/metadata tables in the main process for datasets exposing on-disk paths (`image_paths`, `_data_dir`,
    FMoW `root`, or path-valued `_input_array`), raising `FileNotFoundError`/`ValueError` when a path, `metadata_array`,
    or required `y_array` is missing, and decoding images into in-memory `uint8` arrays in the main process only for
    datasets that expose no on-disk paths, so `torch` is never imported in workers). Catalog sources cache under
    `source_cache_dir(data_dir, ...)` (rooted at `~/.cache/justdata` when `data_dir=None`): `hf/vision` (the `datasets`
    cache), `tfds`, `wilds` (the WILDS `root_dir`), and `zenodo/<record_id>`. `FilePairRecordSource`,
    `HFVisionRecordSource`, `TFDSRecordSource`, `WILDSVisionRecordSource`, and `ZenodoImageFolderRecordSource` share the
    core engine's index contract in `__getitem__` and `get_record_metadata`: a `bool` or non-integer index raises
    `TypeError`, a negative index wraps once by the length, and an index still out of range raises `IndexError`.
    Read-only properties expose `FilePairRecordSource.image_paths` / `mask_paths`, `HFVisionRecordSource.dataset` (the
    `datasets.Dataset` with its image and mask columns cast to `Image(decode=False)`), and
    `WILDSVisionRecordSource.is_path_backed` (whether images are read from paths rather than in-memory arrays).
  - **Local, `hf:`, and `tfds:` source contracts:** `FilePairRecordSource` takes keyword-only `labels`, `mask_paths`,
    `metadata` (each length-checked against `image_paths`, else `ValueError`), `dataset_name="files"`, `split=""`, and
    `validate_headers=False` (when true, header-validates every image, not mask, at construction); it emits `label` as
    `np.int64` and metadata `dataset`, `split`, `example_id` (`str(index)`), `filename`, `path`, and `mask_path` (with
    masks), with the per-record `metadata` mapping merged over those keys. `load_huggingface_vision_splits` passes the
    name after `hf:` verbatim to `datasets.load_dataset(name, split=split, cache_dir=...)`; `hf:` and `tfds:` records
    emit a scalar integer label as `np.int64`, any other non-null label as `np.asarray(label)`, and no `label` key for a
    label field that is absent or null; an explicit `mask_column` keyword of `load_huggingface_vision_splits` or
    `HFVisionRecordSource` is cast to `Image(decode=False)` like the detected columns, emitted as `"mask"`, and disables
    the `"mask"`/`"panoptic_mask"` auto-detection. `load_tfds_vision_splits` strips an optional `tfds:` prefix (an empty
    name raises `ValueError`); `TFDSRecordSource` drops its `tfds.data_source()` handle when pickled and reopens it
    lazily in the worker when `reopen_on_unpickle=True` (default) and `data_dir` is set (always set by
    `load_tfds_vision_splits`), and routes `image_key` through `decode_rgb_payload`, `bytes` features into metadata as
    UTF-8 (`errors="replace"`), `str`/`int`/`float`/`bool` features into metadata, and every other feature value to a
    top-level record key.
  - **`wilds:` source contract:** URIs read `wilds:<name>[?key=value&...]` over the options `download` and `unlabeled`
    (booleans accepting `1`/`true`/`yes`/`y` and `0`/`false`/`no`/`n`, default `false`), `split_scheme` (default
    `"official"`), `version` (omitted from `wilds.get_dataset` when empty), and `source_metadata`; unknown or duplicate
    options raise `ValueError`. `amazon`, `civilcomments` (text), `globalwheat` (object detection), `ogb-molpcba`
    (graph), `poverty` (regression), and `py150` (code/text) are rejected naming their task type, and any other name
    outside the four supported datasets lists them. Splits ending in `_unlabeled` are unlabeled: labeled and unlabeled
    splits cannot share one call, `?unlabeled=true` requires unlabeled splits, and any unlabeled split opens the dataset
    with `unlabeled=True` and emits no `label`. FMoW-only `source_metadata` takes a comma-separated subset of
    `location_id` (the parent directory of the raw `img_path`) and `timestamp` (ISO-8601 with an explicit UTC designator
    or offset), rejects empty, duplicate, unknown, and target-equivalent (`category`, `y`) fields, aligns rows through a
    one-to-one in-range `dataset.full_idxs`, and stores the strings in canonical field order under
    `metadata["wilds_source"]`. Record metadata holds `dataset`, `split`, `example_id` (`str(wilds_index)`),
    `wilds_index` (`np.int64`), `split_scheme` and `version` read from the dataset (else the URI values), `wilds` (each
    `metadata_fields` entry as `np.int64`), and `path`/`filename` for path-backed sources. Image paths resolve to the
    first existing file among `dataset.image_paths[i]`, then for FMoW `<root>/rgb_img_<r>.png` or
    `<_data_dir>/images/rgb_img_<r>.png` with `r = dataset.full_idxs[i]` (`r = i` without `full_idxs`), then
    `_input_array[i]` as given or relative to `_data_dir` (iWildCam tries `<_data_dir>/train/` and then
    `<_data_dir>/images/` first). A dataset exposing any of `image_paths`, `_data_dir`, FMoW `root`, or a path-valued
    `_input_array` is path-backed: a record with no existing candidate raises `FileNotFoundError` naming the dataset,
    split, WILDS index, and candidates tried, and a missing or non-2-D `metadata_array`, or a missing `y_array` for a
    labeled split, raises `ValueError`; only a dataset exposing none of them iterates its subset and decodes every image
    into an in-memory `uint8` array. The FMoW `pd.to_datetime` shim rebinds the process-wide `pandas.to_datetime`
    attribute for the duration of `wilds.get_dataset` (retrying a `timestamp`-named argument without an explicit
    `format` with `format="ISO8601"` after a "match format" `ValueError`) and restores it on exit.
  - **`zenodo:` source contract:** URIs read `zenodo:<record_id>?file=<archive>` with `record_id` matching
    `[1-9][0-9]*`, a required basename-only `file` (no separators, drive, NUL, `.`, or `..`), and no other or duplicate
    option. The archive entry is matched by `key` or `filename` in `https://zenodo.org/api/records/<record_id>` and
    downloads from `links.content`, `links.download`, `links.self` ending in `/content`, or
    `https://zenodo.org/records/<record_id>/files/<file>?download=1`, in that order, each pinned to `https` host
    `zenodo.org` on port 443 without credentials. A declared `size` must be a non-negative integer of at most 20 GiB;
    the stream is capped at the declared size (else 20 GiB) and must match a declared size exactly, a `checksum`
    (`<algorithm>:<hex>` over any `hashlib` algorithm, bare hex meaning MD5) is verified while streaming, and the
    temporary file is `fsync`ed and published with `os.replace`. Under `source_cache_dir(data_dir, "zenodo", record_id)`
    the cache holds `files/<file>`, `extracted/<stem>` (stripping `.tar.gz`/`.tar.bz2`/`.tar.xz` as one suffix), and
    `locks/<file>.lock`, a blocking `filelock.FileLock` serializing download and extraction; a cached archive is
    re-hashed on every load (re-downloaded and re-extracted on mismatch) and is reused unverified when the record
    declares no checksum. Extraction detects ZIP then TAR by content, preflights every member (unsafe or escaping paths,
    duplicate normalized paths, links, special files, the member and expanded-byte caps, and free disk space), uses
    `tarfile` `filter="data"` when available, and swaps a sibling temporary directory in with `os.replace`. The
    ImageFolder root is the extracted directory when it holds every requested split, else its unique child that does
    (several raise `ValueError`); the class vocabulary is the sorted union of non-hidden class directories across every
    split directory in the root, not only the requested splits, so separately loaded splits share label indices. Images
    are files under a class directory (recursively) with a case-insensitive `.bmp`, `.gif`, `.jpeg`, `.jpg`, `.png`, or
    `.webp` suffix, header-validated against the shared Pillow limits in the main process at load, and a split without
    images raises `ValueError`. Records carry `image`, `label` (`np.int64`), and metadata `dataset` (the full `zenodo:`
    URI), `record_id`, `archive`, `split`, `class_name`, `class_index`, `filename`, `path`, and `example_id` (the
    root-relative POSIX path).
- **Device pure-JAX scaling, photometrics, DINOv2, mixing & late mask expansion:**
  - `DeviceStage` ([`src/justdata/vision/device/pipelines.py`](../../src/justdata/vision/device/pipelines.py), exporting
    `build_classification_device_stage`, `build_dinov2_device_stage`, `build_segmentation_device_stage`, and
    `build_panoptic_device_stage`; vision specs report `"pillow"` and `"opencv"` via `backend_versions()`) always begins
    with `ScaleUint8ToFloat32` (`uint8 -> float32 / 255.0`), followed by device photometrics (`PhotometricDistortionOp`,
    `ColorJitterOp`; `VisionClassificationSpec` declares no `photometric`, `image_pad_mode`, or `image_pad_value` field,
    so classification stages add `PhotometricDistortionOp` only through those `build_classification_device_stage`
    keywords, while `spec.compile()` reaches it through the segmentation and panoptic `photometric` configs), DINOv2
    asymmetric multi-crop PyTree transforms (consuming stacked `uint8` `global_crops` and `local_crops` in `"train"`,
    whose scaling, normalization, and permutation cover `global_crops` and `local_crops` whenever a batch carries them,
    independent of `n_local_crops`, or a single `"image"` in `"eval"`, whose scaling, normalization, and permutation
    also cover `global_crops` / `local_crops` when an eval batch carries them, with `build_dinov2_device_stage`
    compiling a single fused `DINOv2PhotometricOp`—with `solarize_threshold: float = 0.5` configurable only through the
    builder keyword, since `VisionDINOv2Spec` declares no such field—alongside standalone exported `ColorJitterOp`,
    `RandomGrayscaleOp`, `GaussianBlur9x9Op`, and `SolarizeOp`), `NormalizeImage` (`mean_std` or `per_image`; only when
    `normalize_image=True`, the default), optional `PermuteNHWCToNCHW`, `RandomErasingOp` (backed by
    `random_erasing_batch`; added only by `build_classification_device_stage` when `mode == "train"` or `augment_eval`
    and `random_erasing_prob > 0.0`), classification-only zero-collective `[D, B_local]` `MixupCutMixOp` (or
    `PrepareLabelsOp` in [`src/justdata/vision/device/mixing.py`](../../src/justdata/vision/device/mixing.py) when
    mixing is inactive and `one_hot_labels`, `keep_hard_label_in_metadata`, or, when augmentation applies, positive
    `label_smoothing` or `bce_target` is set; both ops record `metadata["hard_label"]` only when
    `keep_hard_label_in_metadata=True` (the default), `label_mode == "single_label"`, and labels are sparse integer
    `[B]` / `[B, 1]`, a leaf `device_schema` does not declare; `smooth_labels` lives in
    [`src/justdata/jax/mixing.py`](../../src/justdata/jax/mixing.py)), and late `ExpandTargetIndexMapOp`.
  - Dense recorded-geometry pipelines treat `photometric` (`PhotometricDistortionConfig`) and `color_jitter`
    (`ColorJitterConfig`) as mutually exclusive `DeviceStage` options (setting both raises `ValueError`, and
    `recorded_geometry=False` forbids both, in `VisionSegmentationSpec` and in `build_segmentation_device_stage`): in
    `PhotometricDistortionOp`, `adjust_contrast` computes its grayscale luminance mean strictly over `source_valid_mask`
    pixels with an empty-mask guard across *all* `image_pad_mode` settings—making contrast a pixelwise affine map
    conditioned solely on valid-region luminance that commutes with `"REFLECT"` and `"SYMMETRIC"` borders—and restores
    `spec.geometry.image_pad_value / 255.0` on `~source_valid_mask` when `spec.geometry.image_pad_mode == "CONSTANT"`.
    `ColorJitterOp` remains unmasked post-geometry (matching v1). In addition, dense `ScaleUint8ToFloat32` restores
    exact `float32` `spec.geometry.image_pad_value / 255.0` on `~source_valid_mask` whenever
    `spec.geometry.image_pad_mode == "CONSTANT"` even when `photometric` is off, preventing `0.5/255` `uint8`
    quantization drift on fractional pad values.
  - `ExpandTargetIndexMapOp` ([`src/justdata/vision/device/targets.py`](../../src/justdata/vision/device/targets.py))
    executes at the **end** of `DeviceStage` (after all `per_sample` ops so 4D boolean masks never inflate intermediate
    HBM), masking sentinel `padding_mask == False` rows to `-1` (void) before expanding
    `target_index_map: int16[B, H, W]` into `targets["masks"]` while keeping `target_index_map` available for
    index-aware losses. It reads `target_index_map` from the `targets_key` (`"targets"`) mapping when that mapping holds
    `index_map_key` (`"target_index_map"`), else from the top-level batch, and returns the batch unchanged when neither
    holds it; masking applies when `padding_mask` is a `[B]` vector matching the map's batch dimension. It writes the
    `-1`-masked map back to each place that held it (the targets mapping, the top-level batch, or both) and stores the
    masks under `masks_key` (`"masks"`) in a copy of the targets mapping, creating `{masks_key: masks}` when
    `batch[targets_key]` is not a mapping. It never passes `target_valid_mask` to the kernel, because host-built maps
    only hold active slot indices. The pure-JAX `expand_target_index_map` maps `-1` and out-of-range indices to
    all-`False` and raises `ValueError` for a non-positive or non-`int` `max_targets` or a map of rank other than 2 or
    3, and `TypeError` for a non-integer dtype. `upsample_logits_to_canvas` raises `ValueError` unless `canvas_size` is
    a pair of positive `int`s and `method` is a non-empty string, `TypeError` for non-`bool` `channels_first` /
    `antialias` or non-floating logits, and `ValueError` unless the logits are 3D or 4D with positive dimensions; it
    returns its input unchanged when that already has the canvas shape and otherwise calls `jax.image.resize`.

#### 6.2 Acoustic (`justdata.acoustic.host` & `justdata.acoustic.device`)

- **Host decoding, resampling, segmentation, `eval_views` & pure-NumPy corruptions:**
  - `hf_audio:` loads plain `datasets` and casts the audio column to `Audio(decode=False)` when its feature is a
    decoding `datasets.Audio` (or, when `features` is missing, whenever the column exists) (zero `torch`/`torchcodec`);
    bytes and paths decode through `AudioDecoder`, while already-decoded array cells in a column left uncast are only
    checked against the `max_samples` budget (default 67,108,864).
  - `AudioDecoder` (scoped to [`src/justdata/acoustic/host/decoding.py`](../../src/justdata/acoustic/host/decoding.py))
    takes the format from `format_hint` (which overrides a file's suffix) and sniffs container magic bytes
    (`RIFF`/`RF64` WAVE, `fLaC`, `OggS`, `ftyp` MP4, EBML WebM, ADTS AAC) on every byte payload, but on a file only when
    that format is missing or outside `SOUNDFILE_EXTENSIONS` (`.wav`, `.flac`, `.ogg`, `.oga`, `.aif`, `.aiff`, `.aifc`,
    `.au`, `.caf`, `.rf64`, `.w64`). Input whose format or sniffed magic is in `AV_EXTENSIONS` (`.mp4`, `.m4a`, `.aac`,
    `.webm`, `.opus`, `.mkv`, `.mka`, `.wma`, `.mov`) goes straight to optional `av` (`[acoustic-ffmpeg]`; `ValueError`
    when `allow_ffmpeg=False`, `ImportError` when `av` is not installed); everything else goes through GIL-releasing
    `soundfile` (`libsndfile`), falling back to `av` on `LibsndfileError` when `allow_ffmpeg=True` (`ValueError` when
    `av` is disabled or not installed). It enforces a 256 MiB / 67,108,864-sample decoded audio budget
    (`MAX_DECODED_AUDIO_SAMPLES` `float32` samples, the 256 MiB `MAX_DECODED_AUDIO_BYTES` expressed in samples; only the
    sample count is compared; callers may lower it through `max_samples` on `AudioDecoder`, `DecodeAudioTransform`,
    `PreprocessWaveformTransform`, `AdaptAcousticRecordTransform`, the `decode_audio_*` / `decode_wav_*` helpers, and
    the `hf_audio:`, `local_audio:`, and `dcase2025:` sources, never raise it) by raising `ValueError` instead of
    truncating, at three points: the header (`soundfile` `frames × channels` when `frames > 0`; for `av`, an estimate
    from stream duration × sample rate when the stream exposes a duration, time base, sample rate, and channel count),
    the running total of bounded chunk reads, and the element count of already-decoded array payloads.
    `AudioPreset.backend_versions()` reports installed `"soundfile"`, `"soxr"`, and `"av"` (whenever `"av"` is
    installed, via import-free `importlib.metadata`).
  - `PreprocessWaveformTransform` (in `HostStage.preprocess`) performs `soxr` resampling of every channel
    (GIL-releasing; TF resampler removed; `soxr` quality is the `ResampleQuality` alias `"QQ"`, `"LQ"`, `"MQ"`, `"HQ"`,
    `"VHQ"`, default `"HQ"`, validated eagerly by `resample_waveform`, `resample_sample`, and `ResampleAudioTransform`
    construction with `ValueError`), then channel selection (supporting all 7 strategies in
    [`src/justdata/acoustic/host/channel.py`](../../src/justdata/acoustic/host/channel.py): `mono_mean`, `mono_mix`,
    `mono_left`, `mono_right`, `first`, `index`, `keep`; `AudioPreset` exposes only `mono_mean`, `mono_left`,
    `mono_right`, and `keep` through `AudioPreprocessConfig.channel_strategy`, so `mono_mix`, `first`, and `index` with
    `channel_index` are reachable only outside presets: a hand-built `PreprocessWaveformTransform`,
    `PreprocessWaveformTransform.from_config` or `make_preprocessing` over a mapping or attribute object, or
    `ChannelSelectTransform`), and then waveform conditioning (`remove_dc_offset`, `normalize_waveform`, `clip_value`).
    `HostStage.augment` runs variable-length waveform augmentations **before** `SegmentWaveformTransform`
    (`augment=(*wf_aug_ops, segment_op)`), targeting `segment.clip_duration * target_sample_rate` on non-AST presets
    unless the effective segment mode is `"full"` (`duration_policy="keep_1s"`, or `train_mode`/`eval_mode` `"full"`
    with `duration_policy="none"`), which passes the waveform through at native length with a dynamic host time
    dimension, as in the four `keep_1s` presets `dcase2025_task1_ced_16k_1s`, `dcase2025_task1_efficientat_32k_1s`,
    `dcase2025_task1_dymn_32k_1s`, and `dcase2025_task1_passt_32k_1s` (in every segment mode, zero-padding short clips
    and views below the minimum center-reflect STFT length `n_fft // 2 + 1` so the device pads with reflection, and
    raising the static host `T` of fixed-length modes to `max(target_samples, n_fft // 2 + 1)`; `efficientat_logmel`
    drops one sample for its `0.97` pre-emphasis before centring, so a waveform of exactly that length reaches the pad
    with `n_fft // 2` samples and [`reflect_or_constant_pad`](../../src/justdata/acoustic/device/frontends/stft.py) pads
    with zeros instead, as it does for any input with `T <= n_fft // 2`; `AudioPreset.input_duration` is consulted only
    for AST buffer sizing and `expected_audio_static_shape`) and emitting `float32` waveforms `[B, T, C]` (static `T`
    except on non-AST presets whose effective segment mode is `"full"`; `C = 1` unless `channel_strategy == "keep"`,
    which leaves `C` dynamic) plus `waveform_length: int32[B]`, `sample_rate: int32[B]`, and `duration: float32[B]`.
    When the time axis is dynamic, `device_schema` also declares the frontend output time axis as `None` unless
    `AudioPreset.static_shape` is set (which it copies verbatim), while `expected_audio_static_shape` still returns
    `static_shape` when set, else the nominal shape for a clip of exactly `input_duration` (else
    `segment.clip_duration`) seconds, e.g. `(101, 64)` for `dcase2025_task1_ced_16k_1s`, whose compiled `features` spec
    is `(None, None, 64)`; with `duration_policy="none"` and `eval_mode="multi_crop"` it prepends the `num_views` view
    axis to either shape, and it raises `ValueError` for `duration_policy="sliding_windows"` or `eval_mode="sliding"`.
    For AST presets, host framing sizes the static waveform buffer to cover the full sample span of `target_length`
    Kaldi frames (clamping `waveform_length` to the buffer length), ensuring all `target_length` fbank frames survive
    H2D intact without truncating AudioSet, ESC-50, or SpeechCommands spectrograms.
  - **`eval_views` parity:** `multi_crop` runs per-sample inside `host_augment` emitting rank-4 `[B, V, T, C]` (plus
    runtime `"view_metadata"`; preserving v1.7's `[B, V, ...]` per-clip grouping with each device op mapping over `V`
    itself: `AcousticFrontendOp`, `ASTKaldiFbankOp`, and `EfficientATLogMelOp` key on `has_view_axis` or a rank-4
    waveform, `ConvertAudioLayoutOp`, `FeatureNormalizationOp`, and `ASTPadOrCropFbankOp` on input rank, and device
    augmentations and batch mixers are omitted under `has_view_axis`; zero startup scan). Matching v1.7's contract,
    `AudioPreset.compile` rejects sliding segmentation with `ValueError` in static batched `PipelineBundle`s whenever it
    is effective (`duration_policy="sliding_windows"` in either mode, or `duration_policy="none"` with
    `train_mode="sliding"` in train or `eval_mode="sliding"` in eval) (deferring manifest-indexed pre-shard window
    expansion to `Future Improvements`), while exposed at host level via `generate_eval_views`, `segment_waveform`,
    `make_eval_views(..., allow_sliding=True)`, and `SegmentWaveformTransform(..., allow_sliding=True)`. `AudioPreset`
    also exposes `augment_eval: bool = False`.
  - **Pure-NumPy audio corruptions (`waveform` vs. `spectrogram`):** All **18** built-in per-sample audio corruption
    operators (`identity`, `codec_compression`, `resampling_degradation`, `device_ir`, `clipping`,
    `dynamic_range_compression`, `low_pass`, `high_pass`, `band_pass`, `equalization_tilt`, `additive_white_noise`,
    `additive_pink_noise`, `additive_brown_noise`, `background_noise`, `reverb_rir`, `time_stretch`, `pitch_shift`,
    `packet_dropout_gaps`; the parameter-free `identity` is defined in `registry.py`, and the other 17 read 5-level
    severity tables defined as module constants in each operator module (`CODEC_MULAW_LEVELS` and
    `RESAMPLING_INTERMEDIATE_HZ_32K` in `codec.py`, which also exports the v1.7.0 `CODEC_BITRATE_KBPS` table that no
    operator reads; `DEVICE_IR_SET` in `device.py`; `CLIPPING_THRESHOLD`, `DRC_THRESHOLD_DB`, and `DRC_RATIO` in
    `dynamics.py`; `LOWPASS_HZ_32K`, `HIGHPASS_HZ_32K`, `BANDPASS_HZ_32K`, and `EQUALIZATION_TILT_DB_PER_OCTAVE` in
    `filters.py`; `WHITE_NOISE_SNR_DB`, `PINK_NOISE_SNR_DB`, `BROWN_NOISE_SNR_DB`, and `BACKGROUND_NOISE_SNR_DB` in
    `noise.py`; `REVERB_RT60_SECONDS` in `reverb.py`; `TIME_STRETCH_FACTOR`, `PITCH_SHIFT_SEMITONES`,
    `PACKET_DROPOUT_PROBABILITY`, and `PACKET_DROPOUT_GAP_MS` in `timefreq.py`); version `2.0.0` outputs are fixed by
    these tables together with per-call `config` overrides (`levels`, `intermediate_sample_rate`, `ir`, `background`,
    `rir`, `max_ir_samples`, `reference_hz`, `factor`, `semitones`, `probability`, `gap_ms`, and `sample_rate`, which
    `AudioCorruptionTransform` fills from the record's `sample_rate` in the waveform domain and which defaults to
    `32000` for direct callers) and in-module constants (the `equalization_tilt` gain clip `[0.125, 4.0]` around a
    default `reference_hz` of 1000, the `reverb_rir` synthetic tail `normal(0, 0.05)` truncated to `max_ir_samples`
    (default 4096), and the `background_noise` synthetic hum amplitude `0.25`)) live once in pure NumPy inside
    [`justdata.acoustic.host.corruptions`](../../src/justdata/acoustic/host/corruptions/__init__.py) (zero `scipy`, zero
    JAX duplication; exporting `DEFAULT_AUDIO_CORRUPTION_VERSION = "2.0.0"`, `resolve_audio_corruption_version`,
    `corruption_uses_randomness`, and `corruption_max_input_rank`; registered via
    `register_audio_corruption(..., version="2.0.0")` under `f"{name}@{version}"` in `ACOUSTIC_CORRUPTION_REGISTRY` with
    unversioned alias `name`, `list_audio_corruption_versions`, and `"version"` recorded in
    `AudioCorruptionTransform.view_descriptor()`).
    `register_audio_corruption(name, *, version="2.0.0", uses_randomness=True, max_input_rank=2)` rejects a
    `max_input_rank` that is neither a positive int nor `None` (any per-example rank), empty names, and names containing
    `"@"`, requires `X.Y.Z` versions, raises `ValueError` on a duplicate `name@version`, and attaches the unversioned
    alias only to the first registered version of a name; unversioned lookups (`get_audio_corruption`,
    `resolve_audio_corruption_version`, `corruption_uses_randomness`, `corruption_max_input_rank`) resolve to `"2.0.0"`
    when registered, else to the only registered version, and raise `ValueError` when several versions exist without
    `"2.0.0"`. The built-ins register as an import side effect of `justdata.acoustic.host.corruptions` (`identity` in
    `registry.py`, the rest in the operator modules it imports), and six of them use randomness: `additive_white_noise`,
    `additive_pink_noise`, `additive_brown_noise`, `background_noise`, `reverb_rir`, and `packet_dropout_gaps`.
    `AudioCorruptionTransform(name, severity, domain="waveform", input_key=None, config=None, salt=0, version=None)`
    resolves `version` to the registered one, caching the registry entry in the instance `__dict__` at construction so
    pickled copies run in spawned workers that lack the registration (the registered function must still pickle by
    reference), validates `severity` as an integer `1..5` (rejecting `bool` and non-scalar or non-integer arrays and
    coercing other values with `int()`), and defaults `input_key` to `"waveform"` or `"features"` by domain. A
    stochastic operator requires the record-addressed rng (`ValueError` otherwise), from which the transform draws two
    `rng.integers(0, 2**31 - 1)` seed words `w0, w1` and seeds the operator with
    `(w0, w1, (stable_int64_hash(f"{name}@{version}") + salt) % (2**31 - 1))`, mirroring `VisionCorruptionTransform`, so
    different corruptions of one record draw independent noise; deterministic operators receive the seed `(0, 0)`. A
    rank-3 `[V, T, C]` waveform is corrupted per view with the view index appended to the seed. The waveform domain
    requires `sample_rate` and injects it into the operator `config` with `setdefault`; the spectrogram domain does not,
    so the Hz-based operators (`resampling_degradation`, the four filters, synthetic `reverb_rir`, and
    `packet_dropout_gaps`) read `config["sample_rate"]` or fall back to `32000`, as v1.7.0 does. The transform writes
    `metadata` keys `corruption`, `corruption_version`, `severity` (`np.int32`), and `corruption_domain`, whereas
    `view_descriptor()` records the version under `"version"`.
    `apply_audio_corruption(audio_or_features, corruption, severity, seed=None, config=None, *, version=None)` validates
    `severity`, normalizes `seed` (`None` becomes `(0, 0)`), and returns contiguous `float32`. Operator algorithms:
    `codec_compression` clips its input to `[-1, 1]` (in the spectrogram domain too) and round-trips μ-law with
    `μ = levels - 1` over `CODEC_MULAW_LEVELS[severity]` quantization levels, clipping the output to `[-1, 1]` (config
    `levels`; `CODEC_BITRATE_KBPS` is exported but not read), `resampling_degradation` resizes to
    `round(T * intermediate_hz / sample_rate)` samples and back with `_resize_time` (config `intermediate_sample_rate`),
    `device_ir` convolves with the 5-tap `DEVICE_IR_SET` FIR (or config `ir`) at a centered `(len(ir) - 1) // 2` offset,
    `clipping` hard-clips at `±CLIPPING_THRESHOLD`, and `dynamic_range_compression` applies a static per-sample gain
    curve above the threshold without attack or release; `low_pass`, `high_pass`, and `band_pass` multiply the
    full-length rFFT by a brick-wall 0/1 mask over bins spanning `0..sample_rate / 2`, and `equalization_tilt` by
    `10^(tilt * log2(max(f, 20) / reference_hz) / 20)` clipped to `[0.125, 4.0]` (config `reference_hz`, default
    `1000`); white, pink (`1/sqrt(f)`-shaped), and brown (cumulative-sum) noise is unit-RMS and mixed at the table SNR
    over the clip's global power, and `background_noise` mixes pink noise plus a `0.25`-amplitude sine hum of
    `uniform(1, 8)` cycles per clip (or config `background`); `reverb_rir` builds a unit impulse followed by an
    `N(0, 0.05)` tail under `10^(-3 t / RT60)` decay with `min(max(round(RT60 * sample_rate), 2), max_ir_samples)` taps
    (`max_ir_samples` default `4096`; or config `rir`), L2-normalizes it, and convolves with peak-delay compensation;
    `time_stretch` and `pitch_shift` resize to `round(T * factor)` or `round(T / 2^(semitones / 12))` samples with
    `_resize_time` and trim or zero-pad back to `T` (config `factor`, `semitones`); and `packet_dropout_gaps` zeroes
    `gap_ms`-long segments, each dropped with `PACKET_DROPOUT_PROBABILITY` (config `probability`, `gap_ms`), forcing one
    randomly chosen segment to drop when none is drawn. The evaluation/benchmark builder
    `create_audio_corruption_datasets` (validating optional `corruption_versions`, defaulting to `"2.0.0"`) lives
    outside `host/` at [`src/justdata/acoustic/corruptions.py`](../../src/justdata/acoustic/corruptions.py) alongside
    `CorruptedAudioSpec` (whose `corruption_domain: AudioDomain = "waveform"` (`"waveform"` or `"spectrogram"`) raises
    `ValueError` for `"spectrogram"`, pointing callers at the builder) and `CorruptedSpectrogramSpec` (both carrying
    `corruption_version`; `CorruptedSpectrogramSpec.compile` accepts only `mode="eval"` and `start_cutpoint` `None` or
    `"host_ready"`, raising `ValueError` for any other cutpoint). `create_audio_corruption_datasets` wraps the spec in
    `CorruptedAudioSpec` for `corruption_domain="waveform"`, which prepends the corruption before `host.augment` (and
    the builder rejects `cache_dir`). With `corruption_domain="spectrogram"`, the builder enforces the `raw_waveform`
    rejection and `spec.output_key or default_output_key(spec.frontend)` lookup when `isinstance(spec, AudioPreset)`
    (falling back unconditionally to `output_key = "features"` for non-`AudioPreset` `PipelineSpec` subclasses),
    materializes the full deterministic eval `DeviceStage` once via
    [`src/justdata/jax/etl.py`](../../src/justdata/jax/etl.py) into a caller-supplied `cache: CachePolicy` restricted to
    `cutpoint="auto"` (`ValueError` otherwise; or a quota-bounded `CachePolicy` at `<cache_dir>/spectrogram_base` with a
    32 GiB / 1,000,000-example default quota for `cache_dir: str | os.PathLike[str] | None`, never unmanaged temporary
    files, matching v1 post-postprocess semantics), applies host NumPy `apply_audio_corruption` via
    `CorruptedSpectrogramSpec` to that resolved `output_key` (e.g., `"inputs"` for `dcase2025_task1_native_44k_1s` or
    `"features"` otherwise), and attaches an empty `DeviceStage(())` to each returned `PipelineBundle`—zero
    `jax.pure_callback`. Each example's `output_key` array reaches the operator in its compiled layout (with a leading
    view axis under eval `multi_crop`): `identity`, `clipping`, `dynamic_range_compression`, `codec_compression`, and
    `additive_white_noise` act on any shape, while the other 13 built-in operators accept only `[T]` or `[T, C]` (axis 0
    is treated as time, which is the frequency axis under `bft`) and raise `ValueError` for examples of rank 3 or more
    (`bcft` and `btfc` layouts, or `btf`/`bft` with a view axis). Those five register `max_input_rank=None` and the
    other 13 the default `2`, so `create_audio_corruption_datasets` (before materializing the base cache) and
    `CorruptedSpectrogramSpec.compile` compare each operator's `corruption_max_input_rank` with the per-example rank of
    the compiled eval `device_schema.fields[output_key]` (its rank minus the batch axis) and raise `ValueError` naming
    the operator, its maximum rank, `output_key`, and the example rank, or naming `output_key` when that field is absent
    or not an `ArraySpec`.
  - [`src/justdata/acoustic/host/sources/dcase2025.py`](../../src/justdata/acoustic/host/sources/dcase2025.py) keeps
    DCASE 2025 record sources, manifest parsers, `SplitLeakageError`, and `assert_stats_allowed` strictly JAX-free,
    while [`src/justdata/acoustic/dcase2025.py`](../../src/justdata/acoustic/dcase2025.py) outside `host/` re-exports
    those symbols (alongside `DCASE2025Task1Adapter`, `dcase2025_task1_adapter`, and `load_dcase2025_task1_splits`) and
    exposes `make_source_dataset` and `make_target_dataset` via
    [`justdata.jax.loader.load`](../../src/justdata/jax/loader.py) (preserving all v1.7.0 source/target split-safety
    rules and error types unchanged). In [`src/justdata/acoustic/configs.py`](../../src/justdata/acoustic/configs.py),
    `AudioPreprocessConfig.normalize_waveform` retains `"lufs"` in config validation and rejects it with `ValueError` in
    `PreprocessWaveformTransform.__post_init__` (so `AudioPreset.compile()` fails before any record is read) and in each
    call of the functional `normalize_waveform`, while `AudioPreprocessConfig.cache_after_resample: bool = True`, the
    fixed-value `AudioPreprocessConfig.dtype` (`"float32"`) and `waveform_range` (`"[-1,1]"`) markers, the
    `LabelTransformConfig` fields `class_names`, `num_frames`, `frame_hop_seconds`, `hop_length`, and `sample_rate`
    (hashed but read by no transform; `num_frames`, `frame_hop_seconds`, `hop_length`, and `sample_rate` must stay
    `None` and raise `ValueError` otherwise, because event lists are not rasterized and `event_frames` labels arrive as
    dense `[T_frames, C]` arrays), and `STFTConfig.periodic: bool | None = None` (normalized into `window_periodic`) are
    retained because `_SerializableConfig.to_dict()` serializes every field into `hash()` and `preset_hash()`: removing
    `cache_after_resample` would change the v2 hashes of all 27 built-in acoustic presets and removing `periodic` those
    of the 26 with an STFT config (the v2 `hash()` and `preset_hash()` values are pinned in
    [`tests/acoustic/test_model_presets.py`](../../tests/acoustic/test_model_presets.py); every v2 `hash()` pin differs
    from its v1.7.0 pin).
- **Device ordered `DeviceOp` acoustic pipelines & golden-certified frontends:**
  - Static STFT windows (all 4 windows: `hann`, `hamming`, `povey`, `rectangular`, constructed in `np.float64` on host
    before casting to `float32`) and all 5 mel filterbanks (`kaldi_compatible`, `slaney`, `htk`, `torchaudio`,
    `efficientat_kaldi`) are built on first use by module-level `@lru_cache(maxsize=64)` NumPy helpers
    (`_precomputed_window_np` in [`stft.py`](../../src/justdata/acoustic/device/frontends/stft.py) and
    `_mel_weight_matrix_np` in [`mel.py`](../../src/justdata/acoustic/device/frontends/mel.py), alongside the DCT-II
    basis `_dct_ii_basis_np` in [`mfcc.py`](../../src/justdata/acoustic/device/frontends/mfcc.py) and the AST mel banks
    `_ast_mel_banks_np` in [`ast.py`](../../src/justdata/acoustic/device/frontends/ast.py)) and wrapped with
    `jnp.asarray` on each call, so they become XLA constants when the `DeviceStage` is traced under `jax.jit` (consumed
    by `AcousticFrontendOp`, which dispatches through `DEVICE_FRONTENDS`, in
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
    *own* valid-span mean via `_masked_zero_mean(wf, len_a)` and `_masked_zero_mean(pt, len_b)`, where `len_a` / `len_b`
    are the primary and partner `waveform_length` values (the buffer length when the batch has none) except that an
    explicit `AST_MIX_WAVEFORM` partner, which carries no length, is centered over its whole buffer, before
    aligning/masking the centered partner to primary `len_a`, mixing, and finally zero-meaning over `len_a`) execute
    *before* nonlinear STFT/fbank and automatically reject `device_frontend` caching via `is_stochastic` prefix checks.
  - Non-AST pipelines compiled by [`build_acoustic_device_stage`](../../src/justdata/acoustic/device/pipelines.py)
    execute in order: optional pre-STFT `WavMix` -> frontend emitting canonical rank-4 `[B, T_frames, F, C]` (`"btfc"`)
    or rank-3 `[B, T, C]` (`"btc"` for `raw_waveform`) at `cutpoint="device_frontend"` -> `FeatureNormalizationOp` (when
    `frontend.norm.kind != "none"`) -> per-sample spectrogram augmentations (`SpecAugment`, plus `FrequencyMaskOp`,
    `TimeMaskOp`, `SpectrogramTimeRollOp`, `MelBinShiftOp`, `TimeFrequencyErasingOp`, `RandomEQOp` in
    [`src/justdata/acoustic/device/augment/spectrogram.py`](../../src/justdata/acoustic/device/augment/spectrogram.py))
    -> `ConvertAudioLayoutOp` (layout permutation + `output_key` remapping;
    [`layouts.py`](../../src/justdata/acoustic/device/layouts.py) also provides `PadOrCropTimeOp`) -> `Patchout` ->
    post-frontend batch mixers (`AudioMixup`, `AudioCutMix`, `BatchMixStyle`, promoting
    `"mixstyle"`/`"frequency_mixstyle"` and defaulting `keep_max_lambda=True` on `WavMix`/`AudioMixup`/`AudioCutMix`) ->
    optional `CastAudioDtypeOp` (when `dtype != "float32"`) -> optional `PrepareAudioLabelsOp`
    ([`labels.py`](../../src/justdata/acoustic/device/labels.py)). `WavMix`, the spectrogram augmentations, `Patchout`,
    and the batch mixers compile only when `apply_aug` holds (`mode == "train"`, or `AudioPreset.augment_eval=True`,
    which also applies the host waveform augmentations in `"eval"` mode) and no `multi_crop` eval view axis is present
    (`AudioPreset.compile` likewise omits the host waveform augmentations under that view axis); spectrogram
    augmentation specs (including `Patchout`) on `raw_waveform` raise `ValueError` in every mode, and under that gate a
    `cutmix_spec` spec (any `prob`, non-`"text"` label transform) or a `batch_mixstyle`/`frequency_mixstyle` spec on
    `raw_waveform` raises `ValueError`. A `wavmix`, `mixup`, or `cutmix_spec` spec with `prob <= 0.0`, or any of them
    under a `"text"` label transform, compiles no op. Each compiled label mixer emits final labels; its
    `label_smoothing` defaults to the `label_transform` smoothing for the first one and to `0.0` for later ones.
    `PrepareAudioLabelsOp` (smoothing applied only under `apply_aug`) is appended only when a non-`"text"`
    `label_transform` is set and no label mixer is compiled; the AST chain applies the same rule with
    `ASTMixWaveformsOp` (compiled when `apply_aug`, no view axis, a `mixup` probability `> 0.0` in the `"ast"` entry of
    `metadata` or `train_augment`, and a non-`"text"` label mode) as its only label mixer. AST compiles `AST*Op` classes
    in exact sequence: optional `ASTMixWaveformsOp` -> `ASTKaldiFbankOp` (computing `waveform_length`-masked DC removal
    over valid samples and zero-masking frames past `waveform_length`'s valid `pad_end=False` frame count to `0.0`
    instead of `log(eps)`) -> `ASTPadOrCropFbankOp` (`cutpoint="device_frontend"`) -> optional `ASTSpecAugmentOp` ->
    `ASTNormalizeFbankOp` -> optional `ASTAddNoiseAndRollOp` -> `ConvertAudioLayoutOp` -> optional `CastAudioDtypeOp` ->
    optional `PrepareAudioLabelsOp`.
  - Per-sample spectrogram ops in [`spectrogram.py`](../../src/justdata/acoustic/device/augment/spectrogram.py) default
    `feature_key="features"` and `prob=1.0` and run under `jax.vmap` on unbatched samples: `SpecAugment`
    (`freq_mask_max_width=0`, `time_mask_max_width=0`, `num_freq_masks=1`, `num_time_masks=1`, `fill_value="zero"`),
    `FrequencyMaskOp` / `TimeMaskOp` (`max_width=0`), `SpectrogramTimeRollOp` (`max_shift=0`, optional fixed `shift`),
    `MelBinShiftOp` (`max_bins=0`, optional fixed `shift`, `zero_pad=True`), `TimeFrequencyErasingOp`
    (`max_time_width=None`, `max_freq_width=None`, `None` meaning the full axis), and `RandomEQOp` (`num_bands=1`,
    `min_db=-6.0`, `max_db=6.0`, `min_band_width=1`, `max_band_width=None`). Each mask draws its width uniformly from
    the integers in `[0, min(max_width, size)]` (the full axis for a `None` width) and its start uniformly from
    `[0, size - width]`, filling with `FillValue` `"zero"` or the per-sample `"mean"` / `"min"` over the whole sample.
    Roll and shift use the fixed `shift` when given and otherwise draw an integer offset uniformly from
    `[-min(limit, size), min(limit, size)]`; `MelBinShiftOp` rolls the frequency axis and, with `zero_pad`, zeroes the
    wrapped-in bins. `RandomEQOp` multiplies `num_bands` random bands (width uniform in `[min(min_band_width, W), W]`
    with `W` the frequency size or `min(max_band_width, F)`, gain uniform in `[min_db, max_db]` dB applied as
    `10 ** (dB / 20)`, overlapping bands compounding) in `float32` and casts back to the input dtype. `prob` gates each
    sample with its own draw (`prob >= 1.0` always applies, `prob <= 0.0` returns the input), and `is_stochastic` is
    `prob > 0.0` on these ops and on the batch mixers. Sample layouts are `SpectrogramLayout` (`"tf"`, `"ft"`, `"tfc"`,
    `"cft"`; `None` resolves rank 2 to `"tf"` and rank 3 to `"tfc"`), and the batch mixers take `BatchSpectrogramLayout`
    (those four plus `"btf"`, `"bft"`, `"btfc"`, `"bcft"`; `None` resolves rank 2, 3, and 4 to `"tf"`, `"btf"`, and
    `"btfc"`). Rows with `padding_mask == False` keep their input values. `justdata.jax.prng.resolve_sample_keys` splits
    a scalar typed key or a raw `(2,)` key into `B` keys, uses a typed `Key[B]` or raw `(B, 2)` key array as is, and
    raises `ValueError` for any other shape.
  - [`Patchout`](../../src/justdata/acoustic/device/augment/patchout.py) (`structured_frequency=0`, `structured_time=0`,
    `unstructured=0`, `feature_key="features"`, `layout=None`, `debug=False`) drops `min(count, size)` frequency rows
    and then time slices per sample, chosen by an `argsort` of uniform noise and kept in order via `jnp.take`, so each
    sample has the static shape `[T - n_t, F - n_f, ...]` in its layout; `unstructured > 0` then flattens the remaining
    time-frequency grid into tokens and drops `unstructured` of them, giving `[N]` for rank-2 samples and channel-last
    `[N, C]` for rank-3 samples. Rows with `padding_mask == False` keep their leading indices instead of a random subset
    and record `-1` dropped indices. `debug=True` stores the dropped indices under `metadata["patchout"]`
    (`structured_frequency`, `structured_time`, `unstructured`). `passt_patchout` takes the counts as
    `structured_frequency` / `structured_time` / `unstructured` or the aliases `n_freq_patches` / `n_time_patches` /
    `n_patches` (which win when both are given, as in the builder) and returns `(patched, dropped)` when `debug=True`.
    `Patchout.is_stochastic` is the constant field `True`, even when every count is `0`. `AudioPreset._build_schemas`
    takes Patchout from the same spec extraction as the builder and reports the device output's time and frequency
    dimensions as `None` whenever Patchout is added, with the token shape `[N]` / `[N, C]` when `unstructured > 0`.
  - Batch mixers in [`batch.py`](../../src/justdata/acoustic/device/augment/batch.py) default `prob=1.0`,
    `mixing_scope="per_device"`, and `data_shards=1`; the label mixers also default `label_mode="single_label"`,
    `num_classes=None`, `label_smoothing=0.0`, `bce_target=False`, `keep_max_lambda=True`, and `label_key="label"`.
    `WavMix` (`alpha=0.8`, `input_key="waveform"`, `waveform_length_key="waveform_length"`) accepts `[B, T]` or
    `[B, T, C]` (else `ValueError`); `AudioMixup` (`alpha=0.8`), `AudioCutMix` (`alpha=1.0`, `axes="time_frequency"`),
    and `BatchMixStyle` (`alpha=0.1`, `mix="global"`, `eps=1e-6`) default `input_key="features"`. `prob <= 0.0` returns
    the batch untouched, labels included. Otherwise, within each shard of `apply_scoped_batch_mix`, one uniform draw
    against `prob` decides whether the whole shard mixes, and `prepare_batch_labels_for_mixing` (in
    [`labels.py`](../../src/justdata/acoustic/device/labels.py)) prepares labels even when it does not:
    `prepare_labels_for_mixing` produces dense `float32` targets (smoothing only in `"single_label"` mode), padded rows
    get zero targets when the labels were sparse class indices, and keep their raw values when preparation left shape
    and dtype unchanged. `AudioCutMix` replaces from the partner a box of `round(T * (1 - lam))` time bins over all
    frequencies (`axes="time"`), the frequency analogue (`"frequency"`), or `round(size * sqrt(1 - lam))` on both axes
    (`"time_frequency"`), each width clamped to `[1, size]` with a uniform start, and blends labels with the
    unreplaced-area weight `1 - (w_t * w_f) / (T * F)`. With `label_mode="event_frames"` it requires `[B, T_frames, C]`
    labels whose `T_frames` matches the spectrogram time bins (`ValueError` otherwise) and, when `axes="time"`, splices
    the partner's frame labels inside the cut instead. `BatchMixStyle` standardizes each sample with its mean and
    `sqrt(var + eps)` over `(T, F, C)` (`"global"`), `(T, C)` (`"frequency"`), or `(T, F)` (`"channel"`), rescales with
    `lam`-mixed partner statistics, leaves labels untouched, and returns a shard of `<= 1` rows unchanged. The
    functional wrappers default to `mixing_scope="global"`; `audio_wavmix` raises `ValueError` unless
    `input_kind="waveform"`, `audio_cutmix_spec` and `audio_batch_mixstyle` unless `input_kind="spectrogram"`, and
    `mixstyle` / `frequency_mixstyle` expose no `mixing_scope` or `data_shards`, so they always mix globally.
  - `build_acoustic_device_stage(preset, *, mode="train", start_cutpoint=None, mixing_scope="per_device", data_shards=1)`
    reads a duck-typed preset (mapping or attributes) and raises `ValueError` for a `mode` outside `PipelineMode`, a
    `start_cutpoint` other than `None`, `"host_preprocessed"`, `"host_ready"`, or `"device_frontend"`, a `mixing_scope`
    outside `MixingScope`, a `data_shards` that is not a positive `int`, a missing `preset.frontend`, or sliding
    segmentation that is effective in `mode` (the same rule as `AudioPreset.compile`); only `"device_frontend"` trims
    the stage (`suffix_after("device_frontend")`). Augmentations apply when `mode == "train"` or `preset.augment_eval`,
    and never with a `multi_crop` view axis. The non-AST branch defaults `layout` / `output_key` to `"bt"` /
    `"waveform"` for `raw_waveform` and `"btf"` / `"features"` otherwise, selects `EfficientATLogMelOp` when
    `frontend.name == "efficientat_logmel"` (else `AcousticFrontendOp`), and raises `ValueError` for spectrogram specs
    (including `Patchout`) on `raw_waveform` in every mode, and for `cutmix_spec` (unless the label transform mode is
    `"text"`, which skips it), `batch_mixstyle`, or `frequency_mixstyle` on `raw_waveform` and for unknown names among
    the batch specs or the spectrogram specs it builds when augmentations apply. Specs come from duck-typed
    `preset.spectrogram_augmentations` / `preset.batch_augmentations` (`AudioPreset` has neither), else
    `train_augment["spectrogram"]` / `train_augment["batch"]`, else the top-level `train_augment` keys naming a
    spectrogram op (`spec_augment`, `specaugment`, `frequency_mask`, `time_mask`, `spectrogram_time_roll`,
    `mel_bin_shift`, `time_frequency_erasing`, `random_eq`, `patchout`, `passt_patchout`) or a batch op (`wavmix`,
    `mixup`, `cutmix`, `cutmix_spec`, `batch_mixstyle`, `mixstyle`, `frequency_mixstyle`). `_normalize_aug_specs` maps
    `None` / `False` to no spec, a string to `{"name": s}`, a mapping with `"name"` to one spec, a name-keyed mapping to
    one spec per key (skipping `None` / `False`, `True` meaning defaults, merging a mapping or dataclass value, and
    storing any other value under `"config"`), and a sequence to the concatenation, raising `TypeError` for other types;
    `_unwrap_spec_kwargs` expands a nested `"config"` dataclass or mapping and overlays the non-`None` top-level keys.
    `patchout` maps to `passt_patchout`, `cutmix` to `cutmix_spec`, and batch-level `mixstyle` to `batch_mixstyle`; a
    spectrogram-level `mixstyle` / `frequency_mixstyle` is promoted to `batch_mixstyle` with `mix` defaulting to
    `"global"` / `"frequency"`, specs named `"none"` are dropped, and `spec_augment` accepts `freqm` / `timem` for
    `freq_mask_max_width` / `time_mask_max_width`.
  - Label mixers (`WavMix`, `AudioMixup` from `mixup`, `AudioCutMix` from `cutmix_spec`) take `label_mode` from the
    spec, else `label_mode_from_transform(preset.label_transform)` when it is a `LabelMixMode`, else `"single_label"`,
    and `num_classes` from the spec or the label transform. `label_transform.smoothing` goes to the first label mixer
    the builder appends (later ones get `0.0` unless their spec sets `label_smoothing`), and `PrepareAudioLabelsOp` is
    appended only when no label mixer is. With `label_transform.mode == "text"` the builder skips label mixers and
    `PrepareAudioLabelsOp` (`BatchMixStyle` still applies). Spec values default to the op defaults above, except that
    `input_key` defaults to the resolved `output_key` for post-frontend mixers and `AudioCutMix` / `BatchMixStyle`
    `layout` defaults to the preset's resolved `layout` (the ops' rank-based inference would read a `bcft` batch as
    `btfc`), and `Patchout` defaults `feature_key` to the resolved `output_key` and `layout` to the per-sample form of
    the preset layout.
  - The AST branch takes its options only from `preset.metadata["ast"]` updated by `train_augment["ast"]`:
    `target_length` (else the time dimension of `static_shape` for layout `btf`, `bft`, `bcft`, or `btfc`, else
    `ValueError`), `mean` (default `-4.2677393`), `std` (default `4.5689974`), and, when augmentations apply, `freqm` /
    `timem` (an `ASTSpecAugmentOp` when either is positive), `noise` (`ASTAddNoiseAndRollOp` when true), and `mixup` (an
    `ASTMixWaveformsOp` with `alpha=10.0` when positive and the label mode is not `"text"`, falling back to
    `label_mode="multi_label"` when the label transform yields no `LabelMixMode`). `build_acoustic_device_stage` raises
    `ValueError` in every mode when an AST preset carries generic spectrogram or batch augmentation specs.
  - All five golden-certified frontend families (`AST`, `EfficientAT/DyMN`, `PaSST`, `CED HF`, `PANNs Cnn14`) plus
    `Mel`, `LogMel`, `MFCC`, `PCEN` (`jax.lax.scan`), and `Kaldi fbank` run every spectrum-by-mel and DCT matmul at
    `precision=jax.lax.Precision.HIGHEST` through three sites (`apply_mel_filterbank` in
    [`mel.py`](../../src/justdata/acoustic/device/frontends/mel.py), `mfccs_from_log_mel_spectrograms` in
    [`mfcc.py`](../../src/justdata/acoustic/device/frontends/mfcc.py), and `ast_kaldi_fbank` in
    [`ast.py`](../../src/justdata/acoustic/device/frontends/ast.py)); `STFT` is a `jnp.fft.rfft` with no matmul.
    Modality-neutral
    [`justdata.jax.stats.compute_feature_stats(bundle, *, feature_key, axes, groupby=None, cutpoint=None)`](../../src/justdata/jax/stats.py)
    requires `bundle.mode == "eval"` and `bundle.topology.process_count == 1` (failing fast with `ValueError` otherwise
    so `HostStage` and `DeviceStage` are deterministic and `drop_remainder=False` retains tail examples), drives
    `HostStage` followed by `jax.jit` (eager at `num_workers == 0`) over the `DeviceStage` prefix through `cutpoint` via
    [`justdata.jax.etl.iter_valid_device_batches`](../../src/justdata/jax/etl.py) (setting `layout = None` at
    `cutpoint="device_frontend"` so named axes resolve cleanly across rank-4 `[B, T, F, C]` spectrograms and the rank-3
    `[B, T, C]` `raw_waveform` output, and running the full eval `DeviceStage` when `cutpoint=None`), joins string
    `groupby` keys (grouping by the bare metadata value for a string or one-element sequence and by a tuple of values
    for a longer sequence, with `bytes` decoded to `str` and list or array values converted to nested tuples) in the
    main process via `get_record_metadata`, and feeds [`justdata.core.stats`](../../src/justdata/core/stats.py)'s
    pure-NumPy `np.float64` Welford/Chan consumer (returning `np.float32` `mean`/`std` dicts).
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
    `MetadataColumnSpec`, `StoreManifest`, `StagedRecordsSummary` (with `total_bytes`), `ArrowRecordWriter` (`open`,
    `write`, `write_many`, `finish_records`, `write_extra_json`, `commit`, `abort`, `close`, and the `path`,
    `staging_dir`, `count`, `estimated_records_bytes`, `estimated_metadata_bytes`, and `estimated_total_bytes`
    properties), `ArrowRecordStore` (with fork-PID reset, single-RecordBatch caching, `open`, `close`,
    `read_metadata_batch`, `read_metadata_table`, `get_metadata_column`, `get_record_metadata`, `manifest_sha256`,
    `source_digest`, and the `path`, `manifest`, `manifest_dict`, `mmap`, `schema`, `fingerprint`, `count`, `columns`,
    and `metadata_columns` properties), and helpers (`canonical_json_bytes`, `detect_v1_artifact`,
    `extract_specs_from_schema`, `file_sha256`, `metadata_arrow_type`, `record_column_arrow_type`, `open_store`,
    `verify_store`, `write_arrow_store`). Scalar/metadata columns (`SUPPORTED_METADATA_DTYPES`, excluding `uint64`) live
    in a separated `metadata.arrow` file (using synthetic `"__meta_0"`, `"__meta_1"`, ... IDs for nested metadata paths,
    enabling fast vectorized PyArrow `pre_filter` scans and main-process `get_record_metadata(idx)` joins for `groupby`,
    `MetadataSidecar`, and `iter_host(metadata_mode="full")` on cache hits), while variable-shape ndarrays (`image`,
    `mask`, `waveform`, with `SUPPORTED_ARRAY_DTYPES` also covering `"int8"`, `"uint32"`, and `"uint64"` beyond
    `ArraySpec`'s canonical dtypes other than device-only `bfloat16`) live in binary `records.arrow` with dtypes and
    nested PyTree key paths in `manifest.json`, opened via memory-mapped Arrow IPC for zero-copy $O(1)$ reads
    (`mmap: bool = True` may be set to `False` on network filesystems).
  - In-place mutation of `records.arrow` is forbidden: builds write to a sibling temp directory under non-blocking
    `filelock` and publish via `os.replace(staging, path)` for new directories or a two-step backup rename
    (`os.replace(path, backup)` then `os.replace(staging, path)` with rollback on failure) when `ArrowRecordWriter` /
    `write_arrow_store` (default `reject_if_exists=False`) publishes over an existing path, preserving open POSIX mmap
    inodes. The `CachePolicy` builders in [`cache.py`](../../src/justdata/core/cache.py) and
    [`etl.py`](../../src/justdata/jax/etl.py) open an existing target before and again under the build lock, returning a
    compatible cache or raising `CacheError`, so they never replace an existing cache. Verification runs once in the
    **main process** before spawning workers (workers skip re-hashing on lazy `mmap` open): `open_inventory` (default
    `verify_sha256=True`, which also compares the `report.json` SHA-256 with the `manifest.json` `fingerprint` that
    `admit_inventory` commits; the `report.json` snapshot digests, a non-empty `manifest.json` `fingerprint` (an empty
    one raises `"invalid_snapshot"`), and `metadata.arrow` `example_id` ordering are checked regardless of
    `verify_sha256`) and `inspect_cache` perform full byte-size + SHA-256 verification and check every `records.arrow`
    `RecordBatch` row count, while `CachePolicy` open runs fast manifest, byte-size, and Arrow magic/footer checks and
    reconciles only the first and last `records.arrow` `RecordBatch` row counts with the manifest `count`, without
    re-hashing payloads; both paths also require the manifest-derived Arrow schemas and a single `metadata.arrow`
    `RecordBatch` of `count` rows (0 rows when the manifest declares no metadata columns) (and re-validates
    `max_examples`/`max_bytes` on cache hits).
  - **Exception attribute contract:** Preserving existing v1 exception attributes
    ([`src/justdata/core/cache.py`](../../src/justdata/core/cache.py),
    [`src/justdata/core/inventory.py`](../../src/justdata/core/inventory.py),
    [`src/justdata/core/replay.py`](../../src/justdata/core/replay.py)), `CacheError` reports machine-readable errors on
    `.code` (`"unsupported_v1_format"`, `"stochastic_upstream"`, `"incompatible"`, `"quota_exceeded"`,
    `"concurrent_multihost_build"`, `"invalid_cutpoint"`, `"invalid_path"`, `"corrupt"`), `InventoryLoadError` reports
    17 structured codes on `.issue["code"]` (including `"unsupported_v1_format"`, `"snapshot_exists"`, and
    `"snapshot_digest_mismatch"`), and `ReplayError` (a `ValueError`) reports a coarse `.status` with a specific
    `.reason`: `"incompatible_replay"` with `"unsupported_v1_format"`, `"schema"`, `"state_mismatch"`, or
    `"state_format"` (malformed digests, `mixing_scope`, `data_shards`, `backend_versions`, fields, or JSON);
    `"invalid_replay_cursor"` with `"state_format"` (malformed `run_seed`/`epoch`/`view`/`total_batches`/`next_batch` or
    batch position, or a negative `load_replay_epoch` epoch), `"batch_position"`, or `"epoch_mismatch"`; and
    `"unsupported_replay"` with `"stochastic_cache_freeze"` or `"streaming_sidecar"`. Opening a v1 artifact (a
    `records.tfrecord` file, a directory holding `records.tfrecord`, a directory whose `manifest.json` `schema` is
    `justdata.inventory.v1`, `justdata.cache.v1`, or any other `justdata.*.v1` name, or a `justdata.replay.v1`
    `ReplayState`) fails immediately with `"unsupported_v1_format"` on the respective exception attribute, while
    `inspect_cache` returns structured state dicts (`"missing"`, `"incomplete"`, `"complete"`, `"corrupt"`, or
    `"unsupported_v1_format"`).
- **Eager auto-gated stage-typed `CachePolicy` cutpoints & multi-host behavior:**
  - `CachePolicy(path: Path | str, *, cutpoint: CacheCutpoint = "auto", max_bytes: int, max_examples: int, mmap: bool = True, allow_stochastic_freeze: bool = False)`.
    All Arrow IPC caches materialize **eagerly** in canonical `0..N-1` record order prior to shuffled/sharded iteration
    ([`justdata.core.cache`](../../src/justdata/core/cache.py) streaming `0..N-1` through Grain workers for host
    cutpoints; [`justdata.jax.etl`](../../src/justdata/jax/etl.py) driving `HostStage` followed by local `jax.jit`—or
    eager at `num_workers == 0`—over the `DeviceStage` prefix through `cutpoint` directly into
    [`justdata.core._storage`](../../src/justdata/core/_storage.py) for `"device_frontend"`), raising
    `CacheError(code="quota_exceeded")` if `max_bytes` or `max_examples` is exceeded (and checking quotas on cache hits
    too). [`src/justdata/core/cache.py`](../../src/justdata/core/cache.py) also exports `CacheCutpoint`
    (`Literal["auto", "host_preprocessed", "host_ready", "device_frontend"]`), `ResolvedCutpoint`,
    `resolve_cache_cutpoint` (returning `(resolved_cutpoint, froze_stochastic)`), `describe_upstream_host_plan`,
    `compute_cache_fingerprint`, `open_cached_store`, `inspect_cache`, and `materialize_host_cache`.
  - Cache fingerprints hash `"schema": "justdata.cache.v2"`, `"cutpoint"` (when supplied: `load()` passes
    `resolved_cutpoint`, the acoustic spectrogram-corruption base passes `"spectrogram_eval_full"`, and
    `compute_cache_fingerprint(cutpoint=None)` omits the key), and the upstream inputs and stage plan through `cutpoint`
    (`source_digest`, `pre_filter_digest`, `upstream_stage_plan_json`, and `upstream_backend_versions`, excluding
    `"jax"` for host-only cutpoints) so changing training seed, worker count, batch size, device count, or downstream
    augmentations (`Mixup`, `SpecAugment`) never changes the fingerprint of an upstream deterministic cache. Whenever
    `allow_stochastic_freeze=True` freezes one or more `is_stochastic=True` upstream ops, eager materialization in
    `load()` binds to `epoch = 0`, hashes `"stochastic_freeze": {"run_seed": run_seed, "epoch": 0, "view": view}` into
    the fingerprint, and rejects `iter_*(epoch != 0)` with `ValueError`.
  - `"auto"` selects the latest deterministic boundary among the plan's `supported_cutpoints`: a stochastic
    `host_preprocess` raises `CacheError(code="stochastic_upstream")` unless `allow_stochastic_freeze=True` (which
    freezes epoch 0 at `"host_preprocessed"`, or at the plan's first supported cutpoint when `"host_preprocessed"` is
    unsupported, and raises `CacheError(code="invalid_cutpoint")` when the plan declares none); otherwise a
    `host_augment` containing any `is_stochastic=True` op resolves to `"host_preprocessed"` (caching decoded RGB images
    or resampled waveforms prior to stochastic crops and host augmentations) or raises
    `CacheError(code="invalid_cutpoint")` when `"host_preprocessed"` is unsupported; a deterministic host resolves to
    `"device_frontend"` when the plan declares it and no `is_stochastic=True` device op precedes or carries the
    `device_frontend` tag, else to `"host_ready"` (deterministic vision pipelines, whose plans declare only
    `"host_preprocessed"` and `"host_ready"`, preserving 4× `uint8` compactness, and acoustic pipelines with such a
    pre-frontend stochastic device op, which among built-in presets is the AST `ASTMixWaveformsOp` of the AudioSet and
    Speech Commands recipes with `mixup > 0`, or a user-added pre-STFT `WavMix`), else to `"host_preprocessed"`, and
    raises `CacheError(code="invalid_cutpoint")` when none of these is declared. An explicit cutpoint missing from
    `supported_cutpoints` raises `CacheError(code="invalid_cutpoint")`, and requesting a cutpoint downstream of any
    `is_stochastic=True` op fails fast with `CacheError(code="stochastic_upstream")` unless
    `allow_stochastic_freeze=True`.
  - For `"device_frontend"`, [`src/justdata/jax/etl.py`](../../src/justdata/jax/etl.py) builds the full canonical
    `0..N-1` cache on each host, executes host-local `jax.jit` over `jax.local_devices()` (falling back to
    `local_devices[0]` when `batch_size < len(local_devices)` or not divisible, and skipping `jax.jit` when
    `num_workers == 0`), pads canonical tail rows via `_zero_template_like`, unbatches outputs, strips
    `_RUNTIME_BATCH_KEYS` and `padding_mask == False` tail rows, and merges host/device metadata before writing
    per-record Arrow IPC. `CachePolicy` builds at every cutpoint, `"device_frontend"` included, are scoped to node-local
    SSD under non-blocking `filelock`: on multi-host clusters (`process_count > 1`), hosts reuse an already-materialized
    shared cache directly or build independently on node-local SSD paths, and any lock contention
    (`StorageError("concurrent_build")` in [`core/cache.py`](../../src/justdata/core/cache.py) or
    [`jax/etl.py`](../../src/justdata/jax/etl.py)) fails fast with `CacheError(code="concurrent_multihost_build")`,
    whose message names the shared path when `process_count > 1` and the other writer on a single host.
    `compute_feature_stats` and spectrogram-domain corruption ETL still require `topology.process_count == 1`.
- **Numerical similarity & certification tolerances (v2.0 vs. v1.7.0 & external oracles):**

| Component / Family                                                | Reference Oracle                                                                                    | Verification Contract                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| :---------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 5 acoustic frontend families (23 tests: 17 frontend + 6 policy)   | Unmodified `tests/acoustic/golden/` external oracles                                                | Pass 23/23 acoustic golden tests (26/26 total golden tests with 3 vision Poisson tests via [`check_report.py`](../../tests/acoustic/golden/check_report.py) `--expected 26`, zero skips) at certified tolerances with `jax.lax.Precision.HIGHEST`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Poisson seamless cloning (3 tests)                                | OpenCV 5 `cv2.seamlessClone` ([`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py)) | Pass all 3 golden tests at existing tolerance in host `np.float64` (`np.fft`, passing `mask.copy()` because OpenCV 5 mutates masks in-place).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Deterministic cast, scale, channel norm, layout                   | v1.7.0 TensorFlow reference & exact `float64`                                                       | `atol <= 1e-6` (`float32`) vs. v1.7.0 TF for cast, scale, `mean_std`, layout, and 16×16 `per_image`; for 64×64 `per_image`, `atol <= 1e-6` vs. exact `float64` and `atol <= 5e-6` vs. v1.7.0 TF sequential float32 sum (~4.3e-6 TF drift; [`tests/test_v1_numerical_parity.py`](../../tests/test_v1_numerical_parity.py)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Geometry coordinates & Welford accumulation                       | v1.7.0 `float64` reference                                                                          | Exact equality for every eval `sample_dense_geometry` record field and for `center_dense_crop` `crop_box` on the frozen v1.7.0 training record; `atol <= 1e-12` for single-batch, Chan-merged, and per-group `WelfordAccumulator` `float64` internals; `atol <= 1e-6` for the finalized `float32` mean/std of `WelfordAccumulator.finalize()` and `accumulate_batch_stats`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Vision resizers, dense replay/restoration, corruptions            | v1.7.0 reference snapshots (Pillow/OpenCV vs. TF)                                                   | `0` `uint8` diff vs. frozen pinned-Pillow bicubic/bilinear `center_crop` and direct-resize references; `PSNR >= 45 dB` for RGB `replay_dense_geometry`; `atol <= 1e-4` (`float32`) for OpenCV `restore_dense_scores` logits vs. v1.7 TF eager `tf.image.resize`; `PSNR >= 35 dB` vs. v1.7.0 and strictly monotonic severity `1..5` curves for the 10 fixture-captured v2.0.0 corruptions (`blur`, `digital`, `gaussian_blur`, `jpeg_compression`, `contrast_reduction`, `brightness_reduction`, `overexposure`, `white_balance_warm`, `white_balance_cool`, `haze`), plus strength-`0` identity and integer-strength `apply_corruption_at` / `apply_corruption` equality for the continuous `overexposure`, `white_balance_warm`, `white_balance_cool`, and `haze`; the other 9 corruptions (`noise`, `weather`, `gaussian_noise`, `low_light`, `shot_noise`, `lens_droplets`, `motion_blur`, `rain`, `sun_glitter`) draw randomness and have no v1.7.0 fixture outputs.                                                                                                                                                                                                                                                                                              |
| Stochastic augmentations (`RA`/`TA`/`Mixup`/DINOv2/`SpecAugment`) | Seeded statistical bounds (no v1.7.0 reference outputs)                                             | RA/TA ([`tests/test_vision_host_auto_augment.py`](../../tests/test_vision_host_auto_augment.py)): the canonical 14-op pool and 5-op spatial subset, `uint8` shape-preserving outputs for every op, level-`0` identity, `Posterize` / `Solarize` bounds on the 31-bin `0..30` scale (4 vs. 6 cleared bits for standard vs. wide `Posterize`), `128` translate fill, `TrivialAugment` vs. `TrivialAugmentWide` translate and posterize bounds, PCG64 determinism and pickling, and 160 seeded draws per `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` whose per-draw mean intensities average within `25` of the input mean and vary with a standard deviation above `2`; no test compares RA/TA outputs or distributions with v1.7.0. Every stochastic op draws from PCG64/JAX Threefry instead of TF Philox (`WavMix`, `AudioMixup`, and `AudioCutMix` draw one λ per row where v1.7.0 `audio_wavmix`, `audio_mixup`, and `audio_cutmix_spec` drew one scalar λ per batch; `SpecAugment` and `spec_augment` are new, while v1.7.0 masked spectrograms only through `frequency_mask`, `time_mask`, and `ast_specaugment`; `photometric_distortion` computes contrast mean on post-crop `source_valid_mask` pixels rather than pre-crop full-image pixels). |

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
  `SharedMemoryArray` limits SHM FDs per in-flight batch to the number of such large leaves, making custom
  H2D-synchronized `shm_unlink` unnecessary maintenance risk.
- **Reason for Rejection:** Native Grain `SharedMemoryArray` behind
  [`justdata.core.engine`](../../src/justdata/core/engine.py) meets FD and throughput budgets without maintaining custom
  IPC lifecycle code.

______________________________________________________________________

## Risks & Mitigations

| Risk / Architectural Limit                                                                    | Impact                                                                                                                                                                                                                                                                                | Mitigation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| :-------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Pre-1.0 Google Grain API & multiprocessing churn**                                          | Breaking `grain` API or SHM/worker changes could destabilize host execution across upgrades.                                                                                                                                                                                          | Isolate all `grain` imports inside [`justdata.core.engine`](../../src/justdata/core/engine.py) and pin a `<major>.<minor>` upper bound in [`pyproject.toml`](../../pyproject.toml).                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| **`pyarrow.memory_map` `SIGBUS`, startup hash cost & multi-host cache collisions**            | Truncating a mapped `records.arrow` kills workers with `SIGBUS`; per-open SHA-256 stalls multi-hundred-GB caches; concurrent multi-host builds on a shared path race.                                                                                                                 | Forbid in-place mutation (sibling temp dir + atomic `os.replace`), verify once in the main process (full SHA-256 on `open_inventory` / `inspect_cache`; fast manifest/size/footer/schema and boundary-batch row-count checks without re-hashing on `CachePolicy` open), expose `mmap=False` for network filesystems, and scope `CachePolicy` builds at every cutpoint, `"device_frontend"` included, to node-local SSD under non-blocking `filelock` (reusing pre-materialized shared caches directly, or failing fast with `CacheError(code="concurrent_multihost_build")` on simultaneous multi-host misses).                |
| **Untrusted media decode bombs across all vision & audio sources**                            | Decompression bombs in `hf:`, local files, `wilds:`, or WAV/FLAC/MP4 streams could OOM workers before any budget check.                                                                                                                                                               | Force `Image(decode=False)` in [`vision.host.sources.hf`](../../src/justdata/vision/host/sources/hf.py) and `Audio(decode=False)` in [`acoustic.host.sources.hf`](../../src/justdata/acoustic/host/sources/hf.py), enforce 256 MiB / 32,768 px / 64M-pixel Pillow guards in shared [`justdata.vision.host.decode`](../../src/justdata/vision/host/decode.py), and enforce a 256 MiB / max-sample decoded audio budget via header inspection, bounded chunk reads, and array-payload size checks (raising `ValueError`, never truncating) in [`justdata.acoustic.host.decoding`](../../src/justdata/acoustic/host/decoding.py). |
| **`/dev/shm` leaks on `SIGKILL` & `DevicePrefetcher` teardown deadlocks**                     | `weakref.finalize` cannot run on `SIGKILL` or C segfaults; consumer exceptions can block background prefetch enqueues indefinitely.                                                                                                                                                   | Reclaim segments on normal/exception exit via `.close()` + `weakref.finalize`, enforce Linux `/dev/shm` preflight caps before worker launch, and tear down `DevicePrefetcher` with an event-driven non-blocking drain loop that re-raises worker/H2D exceptions on the consumer thread.                                                                                                                                                                                                                                                                                                                                        |
| **Spawned-worker JAX imports (`__main__` scripts or Grain `tree_lib`)**                       | Custom host classes in a JAX-importing `__main__` script or `grain==0.2.19`'s `tree_lib` could load `jax` and initialize CUDA inside workers.                                                                                                                                         | Enforce static `ruff TID251` + subprocess import tests on host and eager spec/registration modules, assert device packages (`justdata.jax`, `*.device`) stay absent after worker unpickle, and call `os.environ.setdefault("JAX_PLATFORMS", "cpu")` + `jax_config.update("jax_platforms", "cpu")` via `sys.modules.get("jax")` in `assert_worker_isolation()`, verifying zero non-CPU XLA backends by reading `jax._src.xla_bridge._backends` (never the initializing `jax.extend.backend.backends()`).                                                                                                                        |
| **HBM OOM under default `prefetch=2` (`num_workers > 0`) & worker-side batching latency/RAM** | Large DINOv2/1024px batches inflate HBM with 2 in-flight buffers; worker-side `.batch(host_batch_size)` serializes first-batch decode on one worker.                                                                                                                                  | Expose `prefetch=1` (and synchronous `prefetch=0`) escape hatches on `iter_device()`, wrap only `>= 64 KiB` leaves via `WithOptionsIterDataset(DatasetOptions(min_shm_size=65_536))` (one SHM segment per such leaf), and document `num_workers=4, per_worker_buffer_size=2` defaults and memory tuning.                                                                                                                                                                                                                                                                                                                       |
| **Removal of post-index dynamic `filter_fn` & lazy cache mode**                               | Pipelines filtering on decoded tensor values or relying on v1 in-graph lazy caching require migration.                                                                                                                                                                                | Provide load-time serializable `MetadataFilter` (`pre_filter`), admission-time post-decode `InventoryFilter`, and eager canonical Arrow IPC `CachePolicy` builds, preserving exact cardinality and $O(1)$ seeking.                                                                                                                                                                                                                                                                                                                                                                                                             |
| **TFDS `ArrayRecord`-only scope & `array-record` platform wheel coverage**                    | TFRecord-only TFDS datasets do not load without conversion; the locked `array-record` `0.8.3` ships no sdist and CPython 3.11–3.13 wheels only for Linux x86_64/aarch64 and macOS arm64, so Windows is excluded (`sys_platform != 'win32'`) and Intel macOS has no installable wheel. | Keep `[tfds]` strictly optional (`array-record>=0.8.1; sys_platform != 'win32'`); document `[hf]` and `admit_inventory` Arrow IPC as primary zero-TF paths when `array-record` is unavailable on a target platform.                                                                                                                                                                                                                                                                                                                                                                                                            |
| **GPU RA/TA performance regression & multi-host tail stalls**                                 | The loop-free dense 4-family pure-JAX RA/TA prototype exceeded the 3% step-time gate on Tesla T4 (benchmarked including `--xla_gpu_deterministic_ops=true`) and regressed TPU v5e1 in unpublished Stage 0 measurements; uneven tail batches deadlock multi-host collectives.          | Stage 0 permanently locked pure-Pillow host CPU RA/TA ([`src/justdata/vision/host/auto_augment.py`](../../src/justdata/vision/host/auto_augment.py)), eliminating accelerator RA/TA step overhead; pre-stride sentinel `-1` padding guarantees identical batch counts across all hosts.                                                                                                                                                                                                                                                                                                                                        |

______________________________________________________________________

## Non-Functional Requirements

### Performance & Scalability

- **Non-regression bar (hard gate & v2.0.0 evidence):** Evaluated via a fixed benchmark matrix across warm-cache and
  cold-disk reads at matched `global_batch_size` and worker/CPU budgets on ImageNet-224 (classification + RSB A2),
  DINOv2 10-crop SSL, and DCASE 32 kHz acoustic benchmarks (including lightweight EfficientAT/MobileNet step time to
  account for GPU STFT compute) on single-GPU and multi-GPU setups across `B_local` in `(64, 128, 256)`. The hard
  pass/fail gate compares always-deterministic v2.0 against **unthrottled `v1.7.0 (deterministic=False)`** (the faster
  v1.7 mode), while `v1.7.0 (deterministic=True)` is additionally measured and reported to quantify determinism speedup:
  - Input throughput (samples/sec) must be **`>= v1.7.0 (deterministic=False)`**.
  - Host-wait latency, H2D-wait latency, and end-to-end Equinox training step time must be
    **`<= v1.7.0 (deterministic=False)`**. Every matched `(workload, read_mode, batch_size)` cell reports host-wait and
    H2D-wait latency (and step time when the v1.7.0 cell has one) under the same metric key on both sides; a missing
    metric fails the gate, and cells present only in the v2.0 report are not compared.
  - Multi-host input throughput (samples/sec per host) must retain **`>= 90%`** per-host scaling efficiency from 1 to
    $P$ hosts at constant `host_batch_size`, with zero cross-device collectives in default `per_device` mixing (enforced
    by compiled HLO tests). The gate fails when no `P > 1` multi-host run is present; `--allow-missing-multihost` only
    prints a diagnostic `SKIPPED` verdict that does not pass the release gate.
  - Every benchmark cell and resource audit must leak zero `/dev/shm` segments, and peak `/dev/shm` must stay within the
    `dev_shm_budget_mib` recorded for each dense-input resource cell, the cache check, and each multi-host run (a
    missing budget, or a report without `dense_profiles` cells or a `cache_check`, fails the gate).
  - **Gate status ([`benchmarks/README.md`](../../benchmarks/README.md)):** Only the single-GPU `B_local = 64` cells are
    measured; the multi-GPU cells (every `B_local`) and the single-GPU `B_local = 128` and `256` cells are not yet run,
    so the hard gate is open until they pass. The recorded 2026-11-28 resource and multi-host runs predate the recorded
    `dev_shm_budget_mib` and the mandatory multi-host check, and their `PASS` verdicts come from the earlier gate, so
    the peak-`/dev/shm`-within-budget check also stays open until `benchmark_input_resources.py` and the comparison are
    rerun. Measured: single-GPU NVIDIA Tesla T4 benchmarks (`B = 64`, `fp16`, 512 synthetic images and 256 clips, 10
    warmup and 40 timed steps; 8/8 workload cells PASS via
    [`benchmarks/compare_v1_vs_v2.py`](../../benchmarks/compare_v1_vs_v2.py)) achieved **2.19×–21.13×** higher input
    throughput and **1.08×–10.24×** faster end-to-end Equinox training steps vs. `v1.7.0 (deterministic=False)` with 0
    leaked `/dev/shm` segments; CPU simulated `jax.distributed` multi-host scaling (`P = 1, 2, 4` at `B_host = 32` via
    [`benchmarks/benchmark_input_resources.py`](../../benchmarks/benchmark_input_resources.py)) achieved **99.0%**
    (`P=2`) and **99.7%** (`P=4`) per-host efficiency with 0 leaked `/dev/shm` segments.
- **Bandwidth and memory bounds:** Image batches cross IPC and PCIe as `uint8` (4× smaller than `float32`); panoptic and
  semantic batches cross as 2D `int16` `target_index_map` (`(T / 2)×` smaller than 4D boolean masks per Section 6.1) and
  expand at the end of `DeviceStage`; dense evaluation transfers compact logits D2H (Section 6.1) for host restoration.
  A Linux `/dev/shm` free-space preflight check bounds host shared memory, and `DevicePrefetcher` caps H2D-staged HBM
  batches awaiting the consumer at `prefetch` (default `2` when `num_workers > 0`, configurable to `1` for large
  DINOv2/1024px batches).
- **Bounded XLA compilations:** Every `PipelineBundle` has one immutable `host_schema` and `device_schema` and triggers
  1 XLA compilation for `DeviceStage` when `num_workers > 0` (at `num_workers == 0` the stage runs eagerly; opt-in
  `load_bucketed_eval` runs $K \le 6$ independent single-shape bundles).

### Security & Data Integrity

- **Untrusted media & storage protections:** Preserve all v1.7.0 thresholds, validation rules, and error types unchanged
  for Zenodo origin pinning, HTTP timeouts, archive and extracted-size caps, member-count limits, path-traversal and
  symlink rejection, raw PNG IHDR mask validation, SHA-256 manifest digests, and atomic temp-directory renames. Force
  `Image(decode=False)` on `hf:` and `Audio(decode=False)` on `hf_audio:`, apply the default 256 MiB raw-byte budget and
  Pillow header check to every encoded vision payload and the 32,768 px / 64M-pixel caps to every vision payload
  (already-decoded PIL images and arrays included) across all vision sources, enforce 256 MiB / max-sample audio decode
  budgets in [`justdata.acoustic.host.decoding`](../../src/justdata/acoustic/host/decoding.py), and verify Arrow IPC
  integrity in the main process prior to `pyarrow.memory_map` (`verify_sha256=True` default on `open_inventory`).
- **Experimental split safety:** Preserve DCASE 2025 `SplitLeakageError` and `assert_stats_allowed` checks unchanged so
  `dev_test` and `eval` cannot feed feature statistics: `assert_stats_allowed` (run by the acoustic
  `compute_feature_stats` and by `make_source_dataset` / `make_target_dataset` when `allow_stats=True`) checks the split
  name only, raises `ValueError` for an unknown split, and raises `SplitLeakageError` for `dev_test` or `eval` unless
  `allow_override=True`, which warns instead. `parse_source_recording_id` only fills the `source_recording_id` metadata
  field; no recording-ID comparison runs across splits.

### Observability & Operational Debuggability

- **Standard JAX profiling & diagnostics:** Wrap host-wait (via injected `trace_span` callback) and H2D transfer waits
  in `jax.profiler.TraceAnnotation` spans, and rely on `JAX_EXPLAIN_CACHE_MISSES=1` plus unit-test compilation count
  assertions for XLA cache checks.
- **Startup & boundary guards:** Linux `/dev/shm` free-space preflight check before spawning workers, cross-host
  equal-batch-count assertion when `topology.process_count > 1`, first-batch (and opt-in per-batch via
  `validate_every_batch=True`) H2D validator (`validate_host_batch_for_device`) that rejects string/bytes/object leaves
  anywhere in the batch and checks the presence, rank, sized axes, and dtype of every leaf the bundle's `host_schema`
  declares (undeclared extra leaves pass; `string` schema leaves and, under `metadata_mode="none"`, `metadata.*` leaves
  are skipped; called with `expected_schema=None` it runs only the string/object check), reporting exact offending key
  paths (e.g., leaked string metadata), `bundle.describe()`, and structured worker error enrichment carrying
  `(source, split, record_id, path, worker_pid, stage)`.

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

Implementation proceeds from the `v1.7.0` tag plus the initial `EGM.md` blueprints, with no v1 maintenance branch. Every
file touched across build/CI, `src/`, `tests/`, `benchmarks/`, `examples/`, and `docs/` is enumerated below in
vertical-slice order (Slice 0 through Slice 5), and every slice keeps `uv run ty check src/` and the full
`uv run pytest` suite passing. Slice 0 through Slice 3 follow an additive coexistence contract ahead of a single cutover
in Slice 4:

- Slice 0 adds the v2 runtime dependencies and Ruff `TID251` while keeping the transitional `tensorflow`,
  `tensorflow-datasets`, `librosa`, `torch`, and `torchcodec` dependencies and
  `replace-imports-with-any = ["tensorflow.**"]`.

- Slices 1–3 add v2 modules next to the legacy modules listed under "Retired v1 Files", leaving those unchanged and
  deleting nothing. The breaking same-name core replacements stage in `src/justdata/core/_inventory_v2.py`,
  `src/justdata/core/_cache_v2.py`, and `src/justdata/core/_replay_v2.py` (tested by `tests/test_replay_v2.py`), so v1
  callers and tests keep running without symbol collisions.

- Slice 4 promotes the staged modules into `src/justdata/core/inventory.py`, `cache.py`, and `replay.py` and deletes, in
  one change, every legacy file listed under "Retired v1 Files" together with the three `_*_v2.py` staging modules and
  `tests/test_replay_v2.py`.

- `EGM.md` files under `src/justdata/**/` are per-directory Elephant-Goldfish Model (EGM) architecture blueprints with
  `Overview`, `Interface`, `Invariants`, `Side Effects`, and `Verification` (test commands) sections; the root
  [`src/justdata/EGM.md`](../../src/justdata/EGM.md) instead has `System Overview`, `Local Interface & Invariants`,
  `Subdirectories & System Boundaries`, `Global Invariants`, `Global Side Effects`, and `System Verification`.

### Stage 0 Pre-Implementation Validation Gates (Outcomes and Open Cells)

Gates 1–3 pass, and gate 4 locks the RA/TA backend; together they fix the v2.0.0 runtime choices below. Gate 4's
v1.7.0-vs-v2.0 throughput matrix is measured only in its single-GPU `B_local = 64` cells; its multi-GPU and `B_local`
128 / 256 cells are not yet run:

1. **Packaging, NixOS Wheel & Grain Worker Isolation Gate — Passed:**
   - Verified `grain>=0.2,<0.3`, `numpy`, `pyarrow`, `jax`, `loguru>=0.7.3`, `filelock>=3.20`, `threadpoolctl`,
     `pillow>=12.2.0`, `opencv-python-headless`, `soundfile>=0.12`, `soxr>=0.5`, optional `av`, and
     `array-record>=0.8.1; sys_platform != 'win32'` resolve cleanly under [`devenv.nix`](../../devenv.nix) and
     `uv@0.11.16` across Python 3.11–3.13 (including
     `[tool.uv] conflicts = [[{ extra = "golden" }, { extra = "wilds" }]]` scoping `pytorch-cpu` to `[golden]`) with
     zero `tensorflow`, `torch`, or `torchcodec` transitive dependencies in base, `[vision]`, `[acoustic]`, or `[hf]`.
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
1. **Throughput & Pure-JAX vs. Host Pillow RA/TA Gate — RA/TA Backend Decision Passed (Locked Pure-Pillow Host CPU
   RA/TA); Throughput Matrix Partially Measured:**
   - Scope: v1.7.0 TensorFlow (`deterministic=False` hard gate plus `deterministic=True` reference) against v2.0 on
     ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz (including EfficientAT/MobileNet step time) on single-GPU and
     multi-GPU hardware (TPU optional) across `B_local` in `(64, 128, 256)`. Measured cells: single-GPU Tesla T4 at
     `B_local = 64` (8/8 PASS under the earlier gate, [`benchmarks/README.md`](../../benchmarks/README.md)). Not yet
     run: every multi-GPU cell, the single-GPU `B_local = 128` and `256` cells, and the peak-`/dev/shm`-within-budget
     check (see the Verification Plan).
   - Benchmarked **(a) unconditional loop-free dense 4-family pure-JAX RA/TA** (scatter-free 256-bin tiled equality-sum
     `Equalize`) against **(b) host CPU Pillow RA/TA** on Tesla T4 and TPU v5e1 (including
     `--xla_gpu_deterministic_ops=true`). [`benchmarks/README.md`](../../benchmarks/README.md) publishes no pure-JAX
     RA/TA measurement; its v1.7.0-vs-v2.0.0 results back only the host Pillow side (`imagenet_rsb_a2_resnet50`, ~3×
     v1.7.0 throughput, 0 ms host wait).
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

Slice 4 deletes every legacy module below in a single change (121 files, counting the staging modules, the three tests,
and the `EGM.md` blueprints of deleted directories: 12 under `core/`, 45 under `vision/`, 59 under `acoustic/`, 2 under
`audio/`, and 3 tests). Modules whose logic survives are `[Create]`d at their new `core/`, `jax/`, `*/host/`, or
`*/device/` paths in the slice that owns them; the rest are retired outright (`Non-Goals`):

- **`src/justdata/core/` ([Delete]):** `_records.py`, `adapters.py`, `augmentations.py`, `config_resolution.py`,
  `execution.py`, `finalization.py`, `label_mixing.py`, `loader.py`, `presets.py`; tests: `tests/test_adapters.py`.
- **`src/justdata/vision/` ([Delete]):** `colorspace.py`, `compositing.py`, `filters.py`, `geometry.py`, `horizon.py`,
  `poisson.py`, `sources.py`, `stages.py`, `transforms.py`, `utils.py`;
  `augmentations/{__init__,auto,color,composed,geometric,mixing,registry}.py`;
  `corruptions/{__init__,_conditions,atmosphere,blur,continuous,digital,exposure,lens,motion,noise,precipitation,registry,standard,water,weather}.py`;
  `encodings/{__init__,heatmaps,panoptic_targets,semantic_targets}.py`;
  `tasks/{__init__,classification,depth,panoptic,segmentation}.py`.
- **`src/justdata/acoustic/` and `src/justdata/audio/` ([Delete]):** `_dcase.py`, `_manifests.py`, `_random.py`,
  `_signal.py`, `adapters.py`, `batching.py`, `channel.py`, `decoding.py`, `eval_views.py`, `filters.py`, `jax.py`,
  `labels.py`, `layouts.py`, `metadata.py`, `normalization.py`, `pipelines.py`, `postprocessing.py`, `preprocessing.py`,
  `registry.py`, `resampling.py`, `segment.py`, `sources.py`, `stages.py`, `tasks.py`;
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
     - **Package description:** Rewrite `[project].description` from "A TensorFlow-native data pipeline library" to "A
       JAX- and Grain-native data pipeline library", keeping the rest of the sentence ("with a modality-neutral core and
       first-class computer vision and acoustic recipes") unchanged.
     - **Version sync:** Set both [`pyproject.toml`](../../pyproject.toml) `version` and top-level
       [`src/justdata/__init__.py`](../../src/justdata/__init__.py) `__version__ = "2.0.0"` (preserving a top-level
       string literal compatible with `runpy.run_path` in
       [`tests/doctor/check_release_version.py`](../../tests/doctor/check_release_version.py), which the tag-only CI
       `publish` job runs before `uv publish` and which fails when `CI_COMMIT_TAG` is unset or empty or, with a leading
       `v` removed, differs from either version).
     - **Core dependencies:** Add the v2 runtime dependencies `filelock>=3.20`, `grain>=0.2,<0.3`, `jax`
       (platform-neutral), `loguru>=0.7.3`, `numpy`, `pyarrow`, and `threadpoolctl`, keeping the transitional
       `tensorflow>=2.18.1` and `tensorflow-datasets>=4.9.9` until the Slice 4 cutover.
     - **Optional extras & dev dependencies:** `[vision]`, `[acoustic]`, and both dev lists keep their transitional
       v1.7.0 entries (including `datasets[audio]`, `librosa`, `torch==2.10.0`, and `torchcodec==0.10.0`) and the
       unscoped `pytorch-cpu` sources until Slice 4, which sets the final lists:
       `[vision] = ["pillow>=12.2.0", "opencv-python-headless"]`, `[acoustic] = ["soundfile>=0.12", "soxr>=0.5"]`,
       `[acoustic-ffmpeg] = ["av"]`, `[hf] = ["datasets>=4.5.0"]`,
       `[tfds] = ["tensorflow-datasets>=4.9.9", "array-record>=0.8.1; sys_platform != 'win32'"]`, `[wilds]`
       (`wilds>=2.0.0`, resolving standard PyPI `torch` wheels), and `[golden]` with exact oracle pins
       (`opencv-python-headless==5.0.0.93`, `torch==2.10.0`, `torchaudio==2.10.0`, `torchlibrosa==0.1.0`). Both
       `[project.optional-dependencies].dev` and `[dependency-groups].dev` (the latter also including
       `{ include-group = "lint" }`) are
       `["datasets>=4.5.0", "matplotlib>=3.10.8", "opencv-python-headless", "pillow>=12.2.0", "pytest>=9.0.2", "soundfile>=0.12", "soxr>=0.5"]`.
       `[tool.uv] conflicts = [[{ extra = "golden" }, { extra = "wilds" }]]` scopes the `pytorch-cpu` index to
       `[golden]` through `[tool.uv.sources]` `torch = { index = "pytorch-cpu", extra = "golden" }` and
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
       `[tool.ty.analysis] allowed-unresolved-imports = ["av", "array_record", "array_record.**", "datasets", "tensorflow_datasets", "wilds"]`,
       keeping the transitional `replace-imports-with-any = ["tensorflow.**"]` until Slice 4.
     - **Build, lint, and test config:** `[build-system]` uses `uv_build>=0.11.0,<0.12.0`; `[dependency-groups].lint`
       pins `mdformat==1.0.0`, `mdformat-footnote==0.1.3`, `mdformat-gfm==1.0.0`, `mdformat-myst==0.3.0`,
       `ruff==0.15.20`, and `ty==0.0.83`; `[tool.ruff]` sets `target-version = "py311"`; and `[tool.pytest.ini_options]`
       sets `addopts = ["-m", "not golden"]` with the `acoustic` marker (added to every `tests/acoustic/` item by its
       `conftest.py`) and the opt-in `golden` marker.
1. **[`uv.lock`](../../uv.lock) [Modify]**
   - **Type / Scope:** Dependency lockfile.
   - **Proposed Changes:** Regenerate via the pinned `uv@0.11.16 lock` procedure in [AGENTS.md](../../AGENTS.md)
     (preventing unrelated marker churn) after [`pyproject.toml`](../../pyproject.toml) updates.
1. **[`devenv.nix`](../../devenv.nix) [Verified unchanged], [`devenv.lock`](../../devenv.lock) [Verified unchanged], and
   [`.gitlab-ci.yml`](../../.gitlab-ci.yml) [Verified unchanged in Slice 0]**
   - **Type / Scope:** Nix/devenv development environment verification and CI `devenv` CLI alignment.
   - **Proposed Changes:** Verify existing `ffmpeg`, `zlib`, `stdenv.cc.cc`, and `libuv` in
     [`devenv.nix`](../../devenv.nix) satisfy `soundfile`, `soxr`, and `av` wheels without modifying
     [`devenv.nix`](../../devenv.nix), [`devenv.lock`](../../devenv.lock), or [`.gitlab-ci.yml`](../../.gitlab-ci.yml)
     (the `nix profile install` `devenv` CLI commit in [`.gitlab-ci.yml`](../../.gitlab-ci.yml) and the locked `devenv`
     input in [`devenv.lock`](../../devenv.lock) are distinct commits; if [`devenv.lock`](../../devenv.lock) is later
     updated, move the CLI to the matching `devenv` release per [AGENTS.md](../../AGENTS.md) to prevent CI Nix store
     lock hangs). [`devenv.nix`](../../devenv.nix) exports `LD_LIBRARY_PATH` over those libraries plus
     `/run/opengl-driver/lib` and `/run/opengl-driver-32/lib`, pins `python312` with `uv.enable` and `uv.sync.enable`
     (entering the shell runs `uv sync`), and sets `enterTest` to `uv run pytest`, so `devenv test` runs the default
     suite.
1. **Slice 0 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && sh tests/doctor/test_lint.sh && uv run pytest`.

#### Slice 1 — Modality-Neutral Core (`src/justdata/core/`) and Pure-JAX Runtime (`src/justdata/jax/`)

1. **[`src/justdata/_lazy.py`](../../src/justdata/_lazy.py) [Create] and
   [`src/justdata/__init__.py`](../../src/justdata/__init__.py) [Modify]**
   - **Type / Scope:** Shared stdlib-only PEP 562 lazy-export helper and top-level package entrypoints.
   - **Proposed Changes:** Implement
     `bind_lazy_exports(package_name, package_globals, *, exports=None, submodule_exports=None, submodules=())` in
     [`justdata._lazy`](../../src/justdata/_lazy.py) returning cached `(__getattr__, __dir__)` hooks shared across all 8
     lazy package facades (`justdata`, `justdata.core`, `justdata.vision`, `justdata.vision.host`,
     `justdata.vision.host.sources`, `justdata.acoustic`, `justdata.acoustic.host`, and
     `justdata.acoustic.host.sources`): `__getattr__` resolves each lazy submodule or attribute through
     `importlib.import_module`, caches the resolved value in `package_globals[name]`, and raises `AttributeError` for
     unknown names, while `__dir__` returns the sorted union of `package_globals`, registered lazy names/submodules, and
     `__all__`. In [`src/justdata/__init__.py`](../../src/justdata/__init__.py), lazily expose `admit_inventory`,
     `open_inventory` (from [`justdata.core.inventory`](../../src/justdata/core/inventory.py)), `load`,
     `load_inventory`, `load_replay_epoch`, `compute_feature_stats`, `PipelineBundle`, `ReplayEpoch`, and
     `create_corruption_datasets` via `_LAZY_SUBMODULE_EXPORTS` and `bind_lazy_exports` without pulling `jax` into
     spawned host workers.
1. **[`src/justdata/core/protocols.py`](../../src/justdata/core/protocols.py) [Create]**
   - **Type / Scope:** Modality-neutral core typing contracts (JAX-, `scipy`-, and `grain`-free).
   - **Proposed Changes:**
     - Define `RecordSource` (`__len__`, `__getitem__`, `source_digest() -> str`,
       `get_record_metadata(index) -> Mapping[str, Any]`).
     - Define Grain-independent `HostTransform` (picklable frozen callable `__call__(self, sample, rng) -> sample` with
       `is_stochastic: bool`), `DeviceOp` (pure batch-level callable declaring `scope: OpScope`, `is_stochastic: bool`,
       and optional `cutpoint: str | None`), and JAX-free `DeviceTransform` (`__call__(self, batch, key=None) -> batch`,
       `is_stochastic: bool`, implemented by `justdata.jax.stages.DeviceStage`). All four protocols are
       `@runtime_checkable`, so `isinstance` checks only that the members exist.
     - Define frozen `ArraySpec(shape: tuple[int | None, ...], dtype: str)` (exporting `CANONICAL_ARRAY_DTYPES` for the
       12 canonical dtype names `bool`, `uint8`, `uint16`, `int16`, `int32`, `int64`, `float16`, `float32`, `float64`,
       `complex64`, `complex128`, and `bfloat16` (the JAX/`ml_dtypes` name, allowed only in device schemas;
       `PipelinePlan` rejects it in `host_schema`), plus `ALLOWED_ARRAY_DTYPES` adding `"string"` restricted to scalar
       `shape=()` metadata leaves) and `BatchSchema(fields: Mapping[str, ArraySpec | "BatchSchema"])` with `to_leaves()`
       and `from_leaves()` over sorted dictionary keys. `ArraySpec.__post_init__` raises `TypeError` for a non-tuple
       `shape` and `ValueError` for a dimension that is neither a non-negative non-bool `int` nor `None`, a dtype
       outside `ALLOWED_ARRAY_DTYPES`, or `"string"` with `shape != ()`; `ArraySpec.to_dict()` is
       `{"shape": list, "dtype": str}`, and `ArraySpec.from_dict` requires exactly those two keys.
       `BatchSchema.__post_init__` requires non-empty string keys (`ValueError`) and `ArraySpec` or non-empty nested
       `BatchSchema` values (`TypeError` / `ValueError`) and freezes the key-sorted fields into a `MappingProxyType`; a
       schema supports `schema[key]`, `key in schema`, and `len(schema)`, pickles its fields as a plain `dict` restored
       without re-validation, and round-trips through nested `to_dict()` / `from_dict()` (a mapping with exactly a
       string `dtype` and a list or tuple `shape` parses as an `ArraySpec`, any other mapping as a nested
       `BatchSchema`). `from_leaves` raises `ValueError` for an empty path or path component, a duplicate path, or a
       leaf colliding with a subtree, and `TypeError` for a leaf that is not an `ArraySpec`. Schemas are not exhaustive:
       beyond rejecting any string/bytes/object leaf, `validate_host_batch_for_device` checks only the leaves
       `host_schema` declares (presence, rank, sized axes, and dtype) and accepts undeclared extra leaves, and
       `device_schema` is recorded in `ExecutedConfig` but never checked against `DeviceStage` output.
     - Define the runtime `Literal` aliases shared by core, `justdata.jax`, and both modalities: `MixingScope`
       (`"per_device"`, `"global"`), `LabelMixMode` (`"single_label"`, `"multi_label"`, `"event_frames"`),
       `ResolvedCutpoint` (`"host_preprocessed"`, `"host_ready"`, `"device_frontend"`), `PipelineMode` (`"train"`,
       `"eval"`), and `OpScope` (`"per_sample"`, `"per_batch"`), plus `HOST_CUTPOINTS` (the `ResolvedCutpoint` values
       without `"device_frontend"`, in alias order so `"host_preprocessed"` stays first), which `justdata.core.cache`,
       `justdata.core.specs`, `justdata.vision.specs`, and `justdata.jax.loader` use instead of naming the host-only
       cutpoints inline; `justdata.jax.mixing` re-exports `MixingScope` and `LabelMixMode`, `justdata.core.cache`
       re-exports `ResolvedCutpoint`, and `justdata.core.specs` uses `MixingScope` and `PipelineMode` without
       re-exporting them. A test in [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py) scans every
       module under `src/justdata/` and rejects any second alias, inline `Literal[...]`, or string set/tuple/list that
       repeats the values of an alias with two or more members, and any un-aliased `Literal[...]` value set (two or more
       members) that appears more than once as an inline `Literal[...]` or string set/tuple/list (a set/tuple/list
       member that is `None` is ignored, so an optional value set such as `ResolvedCutpoint` plus `None` still counts as
       a repeat); code uses the alias or `typing.get_args(alias)` and `HOST_CUTPOINTS` for the host-only cutpoint
       subset, while other membership tests may name a subset of an alias's values inline.
1. **[`src/justdata/core/registry.py`](../../src/justdata/core/registry.py) [Modify]**
   - **Type / Scope:** Core exact-key extension registries (JAX-free).
   - **Proposed Changes:** Add a thread-safe, duplicate-rejecting generic `Registry[T]` (keeping the v1.7.0
     `qualified_name` helper, exported and used to name the owner of a duplicate callable entry) for exact-key lookups
     and explicit aliases (`Registry(name)` with a public `name` attribute used in error messages, `register`,
     `register_alias`, `resolve_name`, `get`, `has`, `__contains__` (keys or aliases; `False` for non-`str` keys),
     `__len__` (canonical entries only), `list`, `aliases`, `items`), instantiating
     `PRESET_REGISTRY: Registry[PipelineSpec]`, `DATASET_REGISTRY: Registry[DatasetInfo]` (frozen
     `DatasetInfo(name: str, modality: Modality, task_type: str, default_preset: str)`, with
     `Modality = Literal["vision", "acoustic"]` defined in this module), and plain `Registry[Any]` modality corruption
     registries (`VISION_CORRUPTION_REGISTRY`, `ACOUSTIC_CORRUPTION_REGISTRY`, `CORRUPTION_REGISTRIES`,
     `get_corruption_registry`; descriptor versioning lives in the modality corruption registries). `get` (returning the
     entry) and `resolve_name` (returning the canonical key) resolve aliases and raise `ValueError` listing the
     available keys; `list()`, `aliases()`, and `items()` return key-sorted snapshots, `len()` counts canonical entries
     only, and `register` rejects empty, self-referential, or repeated aliases. `DatasetInfo.__post_init__` requires
     non-empty `name`, `task_type`, and `default_preset` strings and a `modality` in `Modality` (`ValueError`), and
     `get_corruption_registry` raises `ValueError` for an unknown modality.
1. **[`src/justdata/core/specs.py`](../../src/justdata/core/specs.py) [Create]**
   - **Type / Scope:** JAX-free declarative specs, `TopologySpec`, `LoaderOptions`, `HostStage`, and `PipelinePlan`.
   - **Proposed Changes:**
     - `_SerializableConfig`: Promote from [`src/justdata/acoustic/configs.py`](../../src/justdata/acoustic/configs.py),
       exposing `to_dict` (built with `_serialize_config_value` instead of v1.7.0's `dataclasses.asdict`), `to_json`,
       `from_dict`, `from_json`, `replace` (absent from the v1.7.0 class), `hash` (16-char SHA-256 prefix), and
       `validate` (called from `__post_init__`; the base implementation returns `self`), backed by
       `justdata.core.executed_config.canonical_config_json`; `from_dict` calls `cls(**data)`.
     - `PipelineSpec(_SerializableConfig, ABC)`: Define classmethod `from_preset(cls, name: str) -> Self` (looking up
       `PRESET_REGISTRY.get(name)` and raising `TypeError` when `not isinstance(preset, cls)`),
       `replace(self, **changes) -> Self`, `preset_hash(self) -> str` (SHA-256 hex digest of
       `"justdata.preset.v2:" + canonical_config_json(self.to_dict())`), `backend_versions(self) -> dict[str, str]`
       (default `{}`), and abstract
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
       `effective_drop_remainder` property (`drop_remainder` when set, else `mode == "train"`). `validate()` requires
       non-bool integers with `global_batch_size >= 1`, `seed >= 0`, `view >= 0`, `num_workers >= 0`,
       `per_worker_buffer_size >= 1`, and `intra_op_threads >= 1` when set (`ValueError`), raises `TypeError` for a
       `drop_remainder` that is neither a `bool` nor `None`, and raises `ValueError` for a `mode`, `mixing_scope`, or
       `metadata_mode` outside its alias.
     - Shared spec helpers & wrapper mixin: Export `get_config_field(obj, key, default=None)` (reading `key` from a
       mapping or attribute-bearing config object), `coordinate_schema_fields(*, include_repetition_index=False)`
       (returning the standard v2 batch coordinate `ArraySpec` leaves shared by vision and acoustic schemas),
       `resolve_pipeline_spec_class(qualified_type)` (resolving concrete loaded or `justdata.`-prefixed `PipelineSpec`
       subclasses by module-qualified name, raising `ValueError` for invalid/disallowed names or missing modules and
       `TypeError` when the resolved attribute is not a concrete `PipelineSpec` subclass), and zero-field
       `_WrappedPipelineSpecMixin(PipelineSpec)` (implementing shared `base_spec` / `base_spec_type` `to_dict`,
       `from_dict`, and `backend_versions()` delegation inherited by `CorruptedVisionSpec`, `CorruptedAudioSpec`, and
       `CorruptedSpectrogramSpec`).
     - `HostStage` & `PipelinePlan`: Define `HostStage(preprocess=(), augment=(), op_index_offset=0)` (with
       `is_preprocess_stochastic`, `is_augment_stochastic`, and `is_stochastic` properties) and
       `PipelinePlan(host: HostStage, device: DeviceTransform, host_schema: BatchSchema, device_schema: BatchSchema, num_repeats: int = 1, supported_cutpoints: tuple[str, ...] = HOST_CUTPOINTS, view_descriptors: tuple[Mapping[str, Any], ...] = (), layout: str | None = None)`,
       where `HOST_CUTPOINTS` is `("host_preprocessed", "host_ready")`. `HostStage.__post_init__` requires a
       non-negative non-bool `int` `op_index_offset` (`ValueError`) and coerces `preprocess` / `augment` to tuples of
       callables with a boolean `is_stochastic` (`TypeError` otherwise). `PipelinePlan.__post_init__` type-checks
       `host`, `device` (a callable with a boolean `is_stochastic`), and both schemas (`TypeError`), rejects a
       `bfloat16` `host_schema` leaf (`ValueError`), requires an integer `num_repeats >= 1`, unique non-empty
       `supported_cutpoints` (stored as a tuple), mapping `view_descriptors` (frozen into `MappingProxyType`s), and a
       non-empty `layout` or `None`; its `__getstate__` / `__setstate__` pickle `view_descriptors` as plain dicts and
       restore without re-validation.
1. **[`src/justdata/core/engine.py`](../../src/justdata/core/engine.py) [Create]**
   - **Type / Scope:** Internal Grain execution facade (sole module importing `grain`; JAX- and `scipy`-free).
   - **Proposed Changes:**
     - **Grain pipeline & selective `SharedMemoryArray`:** Wrap Grain `MapDataset`, a single `_grain_map(..., slot_fn)`
       (defining a local `_CallableMap` `grain.transforms.Map` subclass) executing stateless $O(1)$-memory 4-round
       Feistel index mapping (`grain.experimental.index_shuffle` on `perm_pos = u // R` in `mode="train"` when `N > 1`,
       skipped in `mode="eval"`, `_FEISTEL_ROUNDS = 4`, seeded with the first four bytes, read little-endian as an
       unsigned 32-bit integer, of `SHA-256("justdata.feistel.v2:<run_seed>:<epoch>:<view>")`) and `HostTransform`
       execution (with `_SlotExecuteTransform` and `_CanonicalRecordTransform` inheriting `_WorkerTransformBase`),
       worker-side batching with dynamic-dim sentinel reconciliation (`_batch_samples_with_sentinel_reconciliation` +
       `_build_sentinel_metadata_template`), `_PostBatchTransform` (attaching rank-0 `epoch`/`view`/`batch_index` and,
       when `num_workers > 0`, making non-object `>= 64 KiB` arrays C-contiguous), and `_start_grain_mp_iterator`
       wrapping `.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))`,
       `grain.experimental.WithOptionsIterDataset(..., grain.experimental.DatasetOptions(min_shm_size=65_536))`, and
       `.mp_prefetch()`. Selective SHM allocates one shared-memory segment per `>= 64 KiB` leaf; `_unwrap_shm_tree`
       copies each `SharedMemoryArray`, clears its private `_unlink_on_del`, and unlinks its segment in
       `HostBatchIterator.__next__`, and `_finalize_raw_iterator` drains Grain private internals
       (`_prefetch_ds_iter._buffer` under `_prefetch_ds_iter._lock`, `_prefetch_ds_iter._executor`, `_iterators_in_use`,
       `_exhausted_iterators`, `_maybe_nonnative_parent`, per-iterator `_buffer.get_nowait()`,
       `SharedMemoryArray.unlink_on_del()` / `close_and_unlink_shm()`, `SharedMemoryArray._del_thread_pool`) on
       `.close()` / early abort.
     - **Indexing, Repeated Augmentation, sentinel tail padding & sharding:** Implement `ConcatRecordSource` (with
       `split_names`, `locate`, and `split_for_index` mapping a global index to its member source and split; `TypeError`
       for a member that is not a `RecordSource` or a non-string split name, `ValueError` for a `split_names` length
       mismatch), `IndexedRecordSource(source, indices, *, pre_filter_digest)` (holding a read-only `int64` copy of 1-D
       `indices`; `ValueError` for an empty `pre_filter_digest` or non-1-D `indices`, `IndexError` for an out-of-range
       index), and block-interleaved global-batch sharding with `G = global_batch_size`, `D = effective_data_shards`,
       `P_dp = effective_dp_process_count`, `B_local = G // D`, `local_shards = D // P_dp`, and
       `host_batch_size = G // P_dp`. For global batch `b` and host-local slot `s in [0, host_batch_size)`, compute
       `local_d = s // B_local`, `i = s % B_local`, and `d = effective_dp_process_index * local_shards + local_d`. Set
       `u = b * G + d * B_local + i` when `R == 1` (preserving exact ordered rows across all `D`) and
       `u = b * G + i * D + d` when `R > 1` (placing consecutive repeats across distinct shards when `D >= R`). Emit
       sentinel `-1` if `u >= N` under `drop_remainder=False`; otherwise compute `perm_pos = u // R` and
       `repetition_index = u % R`, with `global_record_index = index_shuffle(index=perm_pos, max_index=N - 1, ...)` in
       `mode="train"` and, deliberately, `global_record_index = perm_pos` (identity order, `not self._shuffle`) in
       `mode="eval"`, keeping eval order stable and saved eval `ReplayState` positions valid. Handle `N == 0`
       (`global_batches = 0`, empty iterator) and `N == 1` (returning `0`). Short-circuit sentinel `-1` slots around
       `RecordSource.__getitem__` and `HostStage`, constructing zeroed per-sample rows from `PipelinePlan.host_schema`
       over batched leaves (`len(spec.shape) >= 1` using `spec.shape[1:]` with `None` dimensions as length 0, skipping
       rank-0 `len(spec.shape) == 0` batch-level scalars, `"string"` leaves, and `metadata.*` leaves, and setting
       `padding_mask=np.bool_(False)`, `global_record_index=np.int64(-1)`, `repetition_index=np.int32(0)` when
       `num_repeats > 1`, and `supervision_valid=np.bool_(False)` when present). Under `metadata_mode="numeric_only"`,
       when the host schema, record 0, or a `MetadataSidecar` supplies metadata, a sentinel row's `metadata` is
       zero-filled from a leaf template (non-`"string"` batched `metadata.*` host-schema leaves plus the numeric
       metadata of record 0) with `row_id = 0` and `view_id = 0`. Batching
       (`_batch_samples_with_sentinel_reconciliation`) fills a sentinel leaf whose shape or dtype differs from the first
       valid row's, or that the sentinel lacks, with zeros like that row's leaf.
     - **PRNG coordinates & host RNG:** Attach rank-0 scalars `epoch: int32[]`, `view: int32[]`, and
       `batch_index: int64[]` after `.batch(host_batch_size)` alongside batched
       `global_record_index: int64[host_batch_size]`. Derive `row_id` via `derive_row_id` (imported from
       [`justdata.core.metadata`](../../src/justdata/core/metadata.py): `row_id` / `(dataset, split, clip_id)` /
       `example_id` / `global_record_index`), emit `row_id`/`view_id` (the static `view_id` is
       `MetadataSidecar.view_key`'s `stable_int64_hash` of `combined_view_metadata(view_descriptors)` encoded by
       sorted-key compact `json.dumps`, remapped from `0` to `1` so `0` means no descriptors) under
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
       workers in both `build_host_iterator` (sizing dynamic-shape leaves from its first host slot, measured in the main
       process) and `iter_canonical_records` (accepting optional `estimated_shm_record_bytes: int | None = None` and
       estimating large `>= 64 KiB` leaves from sample 0 when `None`, `num_workers > 0`, and `/dev/shm` exists on
       Linux), invoke the injected `trace_span` callback (`"justdata.host.next"`), attach structured picklable
       `HostWorkerError` direct attributes (`.source`, `.split`, `.record_id`, `.path`, `.worker_pid`, `.stage`) and
       `.attribution`, export public helpers in `engine.__all__` (`ConcatRecordSource`, `HostBatchIterator`,
       `HostWorkerError`, `IndexedRecordSource`, `SHM_MIN_NBYTES`, `assert_worker_isolation`, `build_host_iterator`,
       `check_dev_shm_preflight`, `compute_epoch_cardinality`, `compute_worker_intra_op_threads`,
       `estimate_shm_batch_bytes`, `iter_canonical_records`, `make_host_rng`), and return context-managed
       `HostBatchIterator` with `.close()` and `weakref.finalize`.
       `compute_epoch_cardinality(num_examples, *, global_batch_size, drop_remainder)` returns
       `num_examples // global_batch_size` (`drop_remainder=True`) or `ceil(num_examples / global_batch_size)` (`0` for
       an empty source) independent of `num_repeats`, since Repeated Augmentation keeps the `N`-slot epoch.
       `build_host_iterator(source, plan, *, loader_options, topology, epoch=0, start_batch=0, metadata_mode=None, sidecar=None, trace_span=None, return_host_tracking=False, source_name="", split_name="")`
       raises `TypeError` for a wrongly typed `source`, `plan`, `loader_options`, or `topology` and `ValueError` for a
       negative or non-integer `epoch` / `start_batch`, a `metadata_mode` override outside `MetadataMode` (`None` uses
       `loader_options.metadata_mode`), or a `start_batch` above the epoch cardinality, and returns an empty iterator
       without building Grain stages when `start_batch` equals it. `return_host_tracking=True` (set by `iter_device`
       when a sidecar is attached) makes each item `(batch, (global_record_index, view_ids, padding_mask))`. At
       `num_workers == 0` the iterator indexes the batched `MapDataset` directly (`map_ds[rel_b]`) in the main process,
       with no `mp_prefetch`, worker processes, or shared memory.
       `iter_canonical_records(source, transforms, *, num_workers=0, per_worker_buffer_size=2, intra_op_threads=None, run_seed=0, epoch=0, view=0, op_index_offset=0, source_name="", split_name="", estimated_shm_record_bytes=None)`
       validates every argument (`TypeError` / `ValueError`), yields nothing for an empty source, maps records
       synchronously at `num_workers == 0`, otherwise budgets `/dev/shm` from `estimated_shm_record_bytes` when given,
       else by measuring record 0 only on Linux with `/dev/shm` present (`0` otherwise), and tears down Grain workers
       and buffered shared memory in its generator's `finally` block. `HostWorkerError` uses `stage` `"source_getitem"`
       for `RecordSource.__getitem__` failures and `"host_preprocess[i]:Class"` / `"host_augment[i]:Class"` for
       transform failures; it takes `record_id` from the `metadata` `example_id`, `record_id`, or `clip_id` of the
       sample entering the failing transform (else, and for `__getitem__` failures, `str(global_record_index)`), `path`
       from metadata `path`, `file_path`, `audio_path`, or `image_path`, then the sample's `path` / `file_path`, then
       the source's `path` attribute, and `source` from `source_name` (the comma-joined source labels `load()` passes)
       else the source class name, `split` from `ConcatRecordSource.split_for_index` (through an `IndexedRecordSource`
       index map when present), else `split_name`, else metadata `split`, and `__reduce__` rebuilds it with all six
       fields across process boundaries.
1. **[`src/justdata/core/_storage.py`](../../src/justdata/core/_storage.py) [Create]**
   - **Type / Scope:** Internal Arrow IPC v2 reader/writer and manifest verification (JAX-free).
   - **Proposed Changes:**
     - **Partitioning & wire schema:** Write `sample.get("metadata", {})` scalar leaves (`SUPPORTED_METADATA_DTYPES`:
       `string`, `bool`, integer excluding `uint64`, float) into single-RecordBatch uncompressed `metadata.arrow` (using
       synthetic `"__meta_0"`, `"__meta_1"`, ... IDs for nested metadata paths and preserving `example_id: large_utf8`)
       for vectorized PyArrow `pre_filter` scans and `get_record_metadata(idx)` joins. Store all non-`metadata` leaves
       (`SUPPORTED_ARRAY_DTYPES` adding `"int8"`, `"uint32"`, `"uint64"` beyond `ArraySpec`'s canonical dtypes other
       than device-only `bfloat16`) in uncompressed `records.arrow` (`DEFAULT_RECORD_BATCH_SIZE = 256`) under positional
       column names `"col_0"`, `"col_1"`, ... with Arrow schema
       `pa.struct([("data", pa.large_binary()), ("shape", pa.list_(pa.int64()))])` holding C-contiguous little-endian
       raw ndarray bytes (`np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()`). Export
       all 27 public symbols: constants (`CACHE_SCHEMA_V2`, `INVENTORY_SCHEMA_V2`, `VALID_SCHEMAS_V2`, `V1_SCHEMAS`,
       `MANIFEST_FILE`, `METADATA_FILE`, `RECORDS_FILE`, `LEGACY_RECORDS_FILE`, `DEFAULT_RECORD_BATCH_SIZE`,
       `SUPPORTED_ARRAY_DTYPES`, `SUPPORTED_METADATA_DTYPES`), `StorageError` (with `.code`, `.message`, `.path`,
       `.details` across 8 codes: `concurrent_build`, `corrupt_artifact`, `invalid_path`, `invalid_schema`,
       `missing_artifact`, `quota_exceeded`, `snapshot_exists`, `unsupported_v1_format`), `ColumnSpec`,
       `MetadataColumnSpec`, `StoreManifest`, `StagedRecordsSummary` (with `total_bytes`), `ArrowRecordWriter` (`open`,
       `write`, `write_many`, `finish_records`, `write_extra_json`, `commit`, `abort`, `close`, and the `path`,
       `staging_dir`, `count`, `estimated_records_bytes`, `estimated_metadata_bytes`, and `estimated_total_bytes`
       properties), `ArrowRecordStore` (with fork-PID reset, single-RecordBatch caching, `open`, the `path`, `manifest`,
       `manifest_dict`, `mmap`, `schema`, `fingerprint`, `count`, `columns`, and `metadata_columns` properties, and
       `manifest_sha256`, `source_digest`, `read_metadata_batch`, `read_metadata_table`, `get_metadata_column`,
       `get_record_metadata`, and `close`), and helpers (`canonical_json_bytes`, `detect_v1_artifact`,
       `extract_specs_from_schema`, `file_sha256`, `metadata_arrow_type`, `record_column_arrow_type`, `open_store`,
       `verify_store`, `write_arrow_store`).
     - **Manifest & on-disk files:** Write `manifest.json` with keys `schema` (`"justdata.inventory.v2"` or
       `"justdata.cache.v2"`), `count`, `records_bytes`, `records_sha256`, `metadata_bytes`, `metadata_sha256`,
       `fingerprint`, `metadata_columns` (`[{"id": str, "path": list[str], "dtype": str}]`, where a single-segment path
       keeps its key as the Arrow column id and a nested path gets a synthetic `__meta_{n}` id), and `columns`
       (`[{"id": "col_0", "path": list[str], "dtype": str, "shape": list[int | None]}]`), avoiding delimiter collisions
       on nested PyTree keys. Besides field type, digest, and schema-name checks, `StoreManifest.from_dict` raises
       `StorageError("corrupt_artifact")` on any other manifest or column-entry key set, a record column id other than
       its positional `col_{i}`, a duplicate metadata column id, or a duplicate or prefix-colliding leaf path (and
       `"unsupported_v1_format"` on a v1 schema name). On-disk files are `manifest.json`, `metadata.arrow`, and
       `records.arrow` (plus `report.json` for `justdata.inventory.v2`).
     - **Mmap, atomic publish & v1 rejection:** Open via lazy per-worker `pyarrow.memory_map`
       (`ArrowRecordStore.__getstate__` pickles 3-tuple `(path, manifest, mmap)`). Forbid in-place mutation by building
       in sibling temporary directory `path.with_name(f".{path.name}.tmp.{pid}")` under non-blocking
       `FileLock(f"{path}.lock", timeout=0)` + `os.replace(staging, path)` (or two-step backup rename
       `os.replace(path, backup)` -> `os.replace(staging, path)` with rollback when replacing an existing directory at
       `reject_if_exists=False`, which the `CachePolicy` builders never reach because they open an existing target
       first). Verify once in the main process (full byte-size + SHA-256 on `open_inventory` and `inspect_cache`;
       manifest/size/footer/schema and boundary-batch row-count check without re-hashing on `CachePolicy` open). On v1
       `records.tfrecord` snapshots, raise `CacheError(code="unsupported_v1_format")` or `InventoryLoadError`
       (`issue["code"] == "unsupported_v1_format"`), while diagnostic `inspect_cache` returns
       `{"state": "unsupported_v1_format", "path": os.fspath(root)}` without raising.
     - **Writer & reader rules:**
       `ArrowRecordWriter(path, *, schema, fingerprint="", schema_spec=None, columns=None, metadata_columns=None, record_batch_size=256, max_examples=None, max_bytes=None, reject_if_exists=False)`
       fixes its record and metadata columns from `schema_spec` (through `extract_specs_from_schema`, which accepts a
       `to_leaves()` schema or a nested mapping of `.shape`/`.dtype` leaves, requires `metadata.*` leaves to be nested
       scalars, and sorts record leaves by path), or independently from explicit `columns` and `metadata_columns`
       (either all or none carrying ids; explicit record column ids must be `col_<i>` in order, id-less ones are sorted
       by path), checking each record's rank and static dimensions against fixed record columns; without fixed record
       columns it infers them from the first record, sorted by path, and records a dimension as `None` once it varies,
       and without fixed metadata columns it infers those from the rows. Record leaves are supported-dtype arrays under
       non-empty string keys with no empty nested mapping and no leaf colliding with a subtree, and every record must
       carry the same leaf paths. `metadata_arrow_type` maps every metadata integer dtype to `int64`, every float dtype
       to `float64`, `bool` to `bool_`, and `string` (aliases `str`, `large_utf8`) to `large_utf8`. Metadata values are
       `None` (stored as null), 0-d NumPy arrays, or scalars; integers must fit signed `int64` (and the declared dtype
       in fixed mode, where float columns also accept integers and undeclared keys are rejected), an inferred key may
       not change type, keys missing from a record become nulls, empty nested mappings are skipped, and an all-null
       inferred column is typed `string`. Quotas are checked against an estimate before each row is buffered and after
       each flushed record batch, then exactly against the finished file sizes in `finish_records()`.
       `commit(*, fingerprint=None, extra_json_files=None)` overrides the constructor fingerprint and writes extra
       canonical JSON files, and `write_extra_json` accepts only a plain `*.json` filename other than the reserved store
       files (`StorageError("invalid_path")`). `open()` removes a stale staging directory left by the same PID,
       replacing an existing directory moves it to `.{name}.old.{pid}.{uuid8}` before deleting it, and the `{path}.lock`
       file is never removed. `ArrowRecordStore` accepts negative indices (`IndexError` when out of range, `TypeError`
       for a bool or non-integer), `__getitem__` omits `metadata` when the store has no metadata columns and returns
       `None` for null metadata values, `get_metadata_column` resolves a string as a top-level key and then as a
       synthetic column id and a sequence as a nested path (`KeyError` otherwise), and `source_digest()` returns the
       manifest fingerprint, falling back to the `manifest.json` SHA-256 when the fingerprint is empty.
1. **[`src/justdata/core/executed_config.py`](../../src/justdata/core/executed_config.py) [Modify]**
   - **Type / Scope:** Canonical configuration JSON serializer and execution snapshot (JAX-free).
   - **Proposed Changes:** Reuse `canonical_config_json` (expanding dataclasses to field dicts and tuples to lists,
     raising `TypeError` for a non-string mapping key or an unsupported value type and `ValueError` for a non-finite
     float, and encoding with `sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=False`, and `allow_nan=False`)
     across `_SerializableConfig`, `ExecutedConfig`, and corruption descriptors (including `CompositeDescriptor` and
     `corruption_stack_identity`, whose top-level JSON list the serializer accepts; other digests keep their own
     encoders: `_storage.canonical_json_bytes` encodes `AdmittedInventory.source_digest`, and `MetadataSidecar.view_key`
     / `digest` call `json.dumps` directly, with `MetadataSidecar.view_key` also computing the engine's static `view_id`
     as the `stable_int64_hash` of a sorted-key compact `json.dumps` of `json_value(metadata)`); export
     `canonical_config_sha256`, `normalize_backend_versions`, `build_executed_config_v2`, and
     `ExecutedConfig.{from_dict, from_v2, to_dict, to_json, to_bytes, sha256}` (permanently retaining
     `ExecutedConfig.from_dict` in v2.0.0 as the constructor invoked by `build_executed_config_v2`). Produce the
     canonical v2 payload schema: `schema_version: 2`, `pipeline: {"spec_type", "preset_hash", "spec"}` (`spec_type` as
     `"<module>.<qualname>"`, `preset_hash` `None` for a spec without `preset_hash()`), `source`, `pre_filter` (`None`
     or `{"filter", "digest"}`), `loader_options` (including `effective_drop_remainder`), `topology` (including
     `effective_data_shards`, `effective_dp_process_index`, `effective_dp_process_count`), `mixing_scope`,
     `backend_versions`, plus optional `cache`, `sidecar`, `replay`, `host_schema`, and `device_schema` keys when
     present.
1. **[`src/justdata/core/replay.py`](../../src/justdata/core/replay.py) [Modify]**
   - **Type / Scope:** Modality-neutral committed-batch replay state (JAX-free), staged in
     `src/justdata/core/_replay_v2.py` until Slice 4 promotes it into `replay.py`.
   - **Proposed Changes:**
     - Bump schema to `REPLAY_SCHEMA_V2 = "justdata.replay.v2"` and define `ReplayEpoch` exclusively in
       [`justdata.jax.loader`](../../src/justdata/jax/loader.py) (not in `core`).
     - Check `value.get("schema") == "justdata.replay.v1"` **before** key-set validation in `ReplayState.from_dict`,
       raising
       `ReplayError("incompatible_replay", "unsupported_v1_format", "v1 replay state is not supported in v2.0.")`.
     - Rename `inventory_digest` to `source_digest` and `batch_size` to `global_batch_size`.
     - Canonicalize `source_digest` via exported `canonical_source_digest` as a 64-char lowercase SHA-256 hex digest of
       `canonical_config_json({"source": source.source_digest(), "pre_filter": pre_filter_digest})`.
     - Replace v1.7.0's hardcoded `python_version`, `tensorflow_version`, and `justdata_version` fields with
       `backend_versions: Mapping[str, str]` (collected via `collect_backend_versions`, including `"pyarrow"` alongside
       `"python"`, `"grain"`, `"numpy"`, `"jax"`, `"justdata"`) coerced in `__post_init__` to
       `MappingProxyType(dict(sorted(backend_versions.items())))` (serialized as a sorted JSON object in `to_dict()`),
       add `mixing_scope`, `data_shards`, and `validate_compatible()`, and validate exact equality on all fields except
       `next_batch` (`ReplayError("incompatible_replay", "state_mismatch", ...)`, plus `"schema"`, `"state_format"`, and
       `"batch_position"` error reasons; `"epoch_mismatch"` is raised in `PipelineBundle._resolve_epoch` in
       [`src/justdata/jax/loader.py`](../../src/justdata/jax/loader.py)).
     - Retain `ReplayError`, `with_next_batch`, `to_json`, and `from_json`, and reimplement
       `count_real_examples(batch) -> int` in pure NumPy as
       `int(np.asarray(batch["padding_mask"], dtype=np.bool_).sum())` (v1.7.0 returns a `tf.Tensor` via
       `tf.reduce_sum`), raising `KeyError` when `padding_mask` is missing.
     - `ReplayState.__post_init__` raises `ReplayError` with reason `"unsupported_v1_format"` for the v1 schema,
       `"schema"` for any other unknown schema, and `"state_format"` for a `source_digest` / `config_digest` that is not
       64 lowercase hex characters, a negative or non-integer `run_seed` / `epoch` / `view` / `total_batches` /
       `next_batch`, a non-positive `global_batch_size`, a non-bool `drop_remainder`, `next_batch > total_batches`, a
       `mixing_scope` outside `MixingScope`, a non-positive `data_shards`, or an empty `backend_versions` or one with an
       empty or non-string name or version (status `"invalid_replay_cursor"` for `run_seed`, `epoch`, `view`,
       `total_batches`, `next_batch`, `global_batch_size`, and `drop_remainder`, `"incompatible_replay"` otherwise).
       `from_dict` requires exactly the 13 state keys (`"state_format"` otherwise), pickling goes through `to_dict()`
       with `__setstate__` restoring without re-validation, and `with_next_batch(index)` requires an integer
       `next_batch <= index <= total_batches` (`ReplayError("invalid_replay_cursor", "batch_position", ...)`).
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
       `get_metadata_value`, `json_value`, `derive_row_id`, `combined_view_metadata`, and `validate_sidecar_usage`
       alongside `MetadataSidecar.{record_metadata, record_batch, flush, close, read_jsonl, digest}` and
       `write_jsonl(path, *, policy="resume")`. Under `"resume"`, load existing JSONL records at construction
       (`"create"` raises `FileExistsError` if `path` exists; `"overwrite"` starts empty). `write_jsonl` holds a
       per-resolved-path `threading.Lock`, merges into the existing file under `"resume"` through the same `add` /
       `add_view` conflict checks (skipping the rewrite when the merge adds nothing), rejects a view whose source row is
       unknown, and writes one `{"example_id", "metadata", "identity"}` line per row (sorted by `example_id`, `identity`
       omitted when absent) followed by one `{"example_id", "view_id", "metadata"}` line per view (sorted by
       `(example_id, view_id)`), each via `json.dumps(sort_keys=True, allow_nan=False)`; `read_jsonl` skips blank lines,
       treats lines carrying `view_id` as views, and rejects views of unknown rows. `flush()` writes when the sidecar is
       dirty or, under `"create"` / `"overwrite"`, on the first flush even when empty, and every later flush uses
       `"resume"`; `close()` is idempotent. `add()` requires an integer key in `[0, 2**63)` and a mapping, normalizes
       through `json_value`, and raises `ValueError` on conflicting metadata or identity for an existing key or when
       identity evidence arrives for a row stored without it; `add_view()` requires `0 < view_id < 2**63`, so `view_key`
       (the `stable_int64_hash` of compact sorted `json.dumps` view metadata) maps a zero hash to `1` and `view_id == 0`
       always means no view metadata. `digest()` is the SHA-256 of compact sorted JSON
       `{"sources": [[row_id, identity, metadata], ...], "views": [[row_id, view_id, metadata], ...]}`. `from_inventory`
       reads `metadata.arrow` via `ArrowRecordStore(root, parsed_manifest, mmap=False)` (without opening
       `records.arrow`), rejects rows that already carry `source_record`, attaches
       `source_record = {source, split, record_id, assets, metadata}` from the retained `report.json` records, and
       requires the sidecar row count to equal `retained_count`. `stable_int64_hash` hashes `str(python_value(value))`
       (`None` as `""`), so `5` and `"5"` hash identically; an integer `example_id` is used directly as `row_id`, and a
       composite `(dataset, split, clip_id)` collision between such values raises a conflicting-metadata or
       conflicting-identity `ValueError` instead of merging the rows.
     - Preserve `metadata_mode="numeric_only"` string stripping (`row_id: int64`, `view_id: int64`, `stable_int64_hash`
       computing SHA-256 first 8 bytes masked with `(1 << 63) - 1`), support `"full"` on `iter_host` only (`ValueError`
       on `iter_device`/`iter_ready`), and raise `ValueError` via `validate_sidecar_usage` if a sidecar is supplied with
       `metadata_mode != "numeric_only"` or if any mutable sidecar (`not sidecar.immutable`, including `path=None`) is
       used when `topology.process_count > 1`.
     - Buffer incremental updates in main-process RAM and flush atomically (`temporary file + os.fsync + os.replace`
       plus parent `O_DIRECTORY` `os.fsync`) on normal exhaustion or explicit `.close()`, skipping disk flush when
       exiting a `with` block via an unhandled exception, when the host iterator's `next()` raises, or when an unclosed
       iterator is only torn down by `weakref.finalize`. Update `MetadataSidecar.from_inventory(admitted)` to read
       `metadata.arrow` via `ArrowRecordStore` for v2 `AdmittedInventory` without decoding `records.arrow`.
     - Remove v1.7.0's `tf.data` sidecar wrappers `attach_sidecar_writer`, `attach_sidecar_mapping`,
       `attach_sidecar_views`, and `verify_sidecar_keys`; `PipelineBundle` iterators pass each consumed batch to
       `MetadataSidecar.record_batch` (which delegates each non-padded row to `record_metadata`) in the main process,
       buffering it into a mutable sidecar and verifying it against an immutable one.
1. **[`src/justdata/core/filters.py`](../../src/justdata/core/filters.py) [Modify],
   [`src/justdata/core/sources.py`](../../src/justdata/core/sources.py) [Modify], and
   [`src/justdata/core/stats.py`](../../src/justdata/core/stats.py) [Modify]**
   - **Type / Scope:** Serializable pre-index metadata filters, longest-prefix URI source resolver, and `np.float64`
     Welford statistics (JAX-free).
   - **Proposed Changes:**
     - [`justdata.core.filters`](../../src/justdata/core/filters.py): Define
       `MetadataFilter(name: str, version: str, predicate: Callable[[Mapping[str, Any]], bool] | None = None, criteria: Mapping[str, Any] | None = None, children: tuple[MetadataFilter, ...] = ())`
       with `__and__` (flattening both operands' children into `MetadataFilter(name="and", version="1", children=...)`;
       non-empty `children` excludes `predicate` and `criteria` with `ValueError`), `matches`, `to_dict()` (wire format
       `{"kind", "name", "version"}` with `kind` in `{"and", "predicate", "criteria"}`, plus the children's dicts under
       `"filters"` for `"and"` and the key-sorted `"criteria"` when set),
       `select_indices(source: RecordSource) -> np.ndarray`, `digest_for_indices`, `select_with_digest`, `digest`, and
       `validate_metadata_filter` (running vectorized PyArrow columnar scans over `metadata.arrow` on
       `ArrowRecordStore`/`AdmittedInventory` without opening `records.arrow`, falling back to `get_record_metadata(i)`
       for arbitrary sources, nested mapping criteria, or custom predicates; hashing
       `(to_dict(), selected_indices_sha256)` and rejecting anonymous callables with `TypeError`). Define
       `filter_by_metadata(**criteria: Any) -> MetadataFilter` (named `"filter_by_metadata"` at version `"2.0.0"`;
       equality and `<key>_in` membership predicates, sorting `set`/`frozenset` values canonically via
       `canonical_config_json`) and
       `groupby_metadata(source: RecordSource, keys: str | Sequence[str]) -> dict[Any, MetadataFilter]` (accelerated via
       columnar PyArrow `_groupby_metadata_arrow` over `metadata.arrow`) returning per-group `MetadataFilter`s usable
       directly as `pre_filter=` in `load(...)`. Criteria look up each key in the `get_record_metadata(i)` mapping and
       then under its nested `metadata` mapping: a missing key never matches, equality treats booleans strictly (`True`
       never equals `1`), a `None` criterion matches only an explicit null, and a `<key>_in` value must be a non-string
       iterable (`TypeError`), an empty one matching nothing. The PyArrow path applies only to a bare `ArrowRecordStore`
       or `AdmittedInventory` (not one wrapped in `ConcatRecordSource` or `IndexedRecordSource`) without predicates,
       maps an absent column to no match, coerces each criterion to the column type with the same semantics as `matches`
       (booleans match only boolean columns, strings only string columns, integral finite floats match integer columns,
       exactly representable integers match float columns, `NaN` matches nothing), and falls back to per-record
       `matches` when a key names a nested mapping or the column type is unsupported. `MetadataFilter.__post_init__`
       requires a nonempty `name` and `version`, `MetadataFilter` children, a callable or `None` predicate, nonempty
       string criteria keys (stored sorted in a `MappingProxyType`), at least one of predicate, criteria, or children,
       and a `canonical_config_json`-serializable `to_dict()`; `__getstate__` / `__setstate__` pickle criteria as a
       plain dict, `&` splices the children of any operand that has children into one
       `MetadataFilter(name="and", version="1", children=...)`, and `__rand__` raises `TypeError` so a raw callable on
       the left cannot compose. The digest is the SHA-256 of
       `canonical_config_json({"filter": to_dict(), "selected_indices_sha256": ...})`, where the inner digest hashes the
       indices as little-endian `"<i8"` bytes. `groupby_metadata` keys its result by the value for one key and by the
       value tuple for several keys (list values become tuples), in first-seen order, each mapped to
       `filter_by_metadata(**criteria)`, and returns `{}` for an empty source. A record lacking any group key or holding
       a `NaN` group value belongs to no group (an explicit null forms the `None` group), and grouping compares booleans
       strictly like `filter_by_metadata`, raising `ValueError` when a boolean and an equal number (`True` / `1`,
       `False` / `0`) would need the same result key, so every returned filter selects exactly its group's records.
       Remove v1.7.0's `tf.data` predicate builder `metadata_filter_predicate`; `filter_by_metadata` drops its
       `tf.data.Dataset` argument and `groupby_metadata` takes a `RecordSource` in its place, and both return
       `MetadataFilter`s instead of filtered datasets. Also export shared metadata-grouping helpers
       `lookup_metadata_key`, `normalize_group_keys`, and `hashable_metadata_value` (used by `justdata.jax.stats`).
     - [`justdata.core.sources`](../../src/justdata/core/sources.py): Retain
       `source_cache_dir(data_dir, *parts) -> Path`, longest-prefix URI resolution, thread-safe duplicate-rejecting
       `register_source_loader` / `get_source_loader`, and the `SourceLoader` protocol, changing it to
       `(dataset_name: str, splits: Sequence[str], *, data_dir: str | os.PathLike[str] | None = None) -> list[RecordSource]`
       (keyword-only `data_dir`, `RecordSource` instead of `tf.data.Dataset`; `register_source_loader` rejects an empty
       prefix). Remove v1.7.0's `register_default_source_loader` and its implicit TFDS default loader
       `load_tfds_splits`, so `get_source_loader` raises `ValueError` naming the registered prefixes for a URI that
       matches none, and add `list_source_prefixes() -> tuple[str, ...]` returning the sorted registered prefixes, plus
       shared `RecordSource` helpers `normalize_record_index`, `file_stat_entry`, and `strip_uri_prefix` (reused across
       `_storage.py`, `engine.py`, and vision/acoustic sources). `get_source_loader` tries registered prefixes longest
       first with plain `str.startswith`, so no delimiter is implied (`hf:` carries its colon, while `dcase2025_task1`
       matches as a bare prefix); `source_cache_dir` defaults to `~/.cache/justdata` and expands `~` in `data_dir`; and
       `justdata.core` re-exports neither `SourceLoader`, `list_source_prefixes`, nor those three source helpers.
     - [`justdata.core.stats`](../../src/justdata/core/stats.py): Export pure-NumPy `np.float64` `WelfordAccumulator`
       (with `merge()`; population moments with `ddof=0` merged by Chan's parallel update, finalizing to `float32` zeros
       with `count == 0` when nothing was accumulated) and `accumulate_batch_stats` / `resolve_batch_axes` supporting
       layouts `"bt"`, `"btc"`, `"btf"`, `"bft"`, `"bcft"`, `"btfc"`, `"bhwc"`, `"bchw"` (plus named axes `"batch"`,
       `"height"`, `"width"`, `"time"`, `"frequency"`/`"freq"`, `"channel"`, requiring explicit `"bhwc"`/`"bchw"` layout
       for `"height"`/`"width"` while providing `layout=None` fallbacks (`"batch"` -> `0`, `"time"` -> `1`,
       `"frequency"`/`"freq"` -> `2` when `ndim > 2` else `1`, `"channel"` -> `ndim - 1`, each but `"batch"` requiring
       `ndim >= 2`; a named `layout` must match `ndim`, integer axes may be negative, and batch axis `0` is always
       reduced) for `"time"`, `"frequency"`, and `"channel"`) over rank-preserving `[N_g, ...]` valid-row batch arrays
       with no `batch_transform` callback. `WelfordAccumulator(axes=(0,), *, feature_key="features", layout=None)`
       exposes `update(batch)` (raising `ValueError` when the reduced shape differs from earlier batches),
       `merge(other)`, a `count` property, and `finalize()` returning
       `{"mean": np.asarray(mean, dtype=np.float32), "std": np.asarray(np.sqrt(variance), dtype=np.float32), "count": int, "axes": axes, "feature_key": feature_key}`
       (population variance `M2 / count`; zeros when `count == 0`).
       `accumulate_batch_stats(batches, *, axes=(0,), feature_key="features", layout=None) -> dict[Any, dict[str, Any]]`
       accepts one array or an iterable of `{group_key: array}` mappings, `(group_key, array)` pairs, or bare arrays
       (grouped under `"all"`), and returns one `finalize()` dict per group key.
1. **[`src/justdata/core/inventory.py`](../../src/justdata/core/inventory.py) [Modify] and
   [`src/justdata/core/cache.py`](../../src/justdata/core/cache.py) [Modify]**
   - **Type / Scope:** Strict offline inventories and eager auto-gated stage-typed disk caches (JAX-free), staged in
     `src/justdata/core/_inventory_v2.py` and `src/justdata/core/_cache_v2.py` until Slice 4 promotes them.
   - **Proposed Changes:**
     - [`justdata.core.inventory`](../../src/justdata/core/inventory.py): Implement
       `admit_inventory(sources: Mapping[str, InventorySource], splits_info: Mapping[str, Sequence[str]], *, inventory_id: str, snapshot_dir: str | os.PathLike[str], output_signature: Mapping[str, Any] | BatchSchema, selection: InventoryFilter | Sequence[InventoryFilter] | None = None) -> AdmittedInventory`,
       `open_inventory(snapshot_dir, *, mmap=True, verify_sha256=True) -> AdmittedInventory` (verifying the
       `report.json` SHA-256 against the manifest `fingerprint` via `"snapshot_digest_mismatch"` when
       `verify_sha256=True`, and `metadata.arrow` `example_id` ordering), and the module function
       `manifest_digest(admitted: AdmittedInventory) -> str` (the `file_sha256` of `manifest.json`'s bytes; because the
       writer stores `manifest.json` as `canonical_json_bytes(manifest.to_dict())`, it equals
       `AdmittedInventory.source_digest()`, which hashes `canonical_json_bytes(manifest)` of the parsed in-memory
       manifest, for every snapshot the writer publishes), onto
       [`justdata.core._storage`](../../src/justdata/core/_storage.py), preserving `InventoryAsset(path, sha256)`,
       `InventoryRecord(record_id: str, assets: Mapping[str, InventoryAsset] = {}, metadata: Mapping[str, Any] = {})`,
       `InventorySource(splits: Mapping[str, Sequence[InventoryRecord]], reader, adapter=None, validate=None)` (`reader`
       receives the SHA-256-verified asset bytes keyed by asset role plus a deep copy of `record.metadata` and returns
       one record dict; `adapter` narrows from v1.7.0's `str | DatasetAdapter | None` to
       `Callable[[dict], dict] | None`, dropping registered adapter names; the retained optional
       `validate: Callable[[dict], None] | None` runs on a deep copy of the schema-validated post-adapter record, must
       return `None`, and raises on invalid records), `InventoryLoadError` (17 structured `.issue["code"]` values:
       `adapter_failed`, `asset_read`, `digest_mismatch`, `duplicate_id`, `filter_failed`, `invalid_declaration`,
       `invalid_record`, `invalid_schema`, `invalid_snapshot`, `invalid_splits`, `missing_source`, `missing_split`,
       `reader_failed`, `snapshot_digest_mismatch`, `snapshot_exists`, `snapshot_io`, and `unsupported_v1_format`, which
       replaces v1.7.0's `unknown_adapter`; `.report` is a deep-copied partial report marked `"complete": False` with
       the issue appended to `"failures"`, and `to_dict()` returns `{"issue", "report"}`), multi-source `splits_info`
       ordering, `inventory_id` validation, `missing_source`/`missing_split`/`invalid_splits` preflight checks,
       pre-publish `InventoryLoadError(issue["code"] == "snapshot_exists")` rejection if `snapshot_dir` already exists
       before atomic `os.replace`, `metadata.example_id: ArraySpec((), "string")` injection, and SHA-256 verification.
       Define `InventoryFilter(name: str, version: str, predicate: Callable[[dict[str, Any]], bool])`
       (`to_dict() -> {"name": name, "version": version}`), replacing v1.7.0's single-filter
       `InventoryFilter(transformation_id, predicate)`; accept `selection` as one filter or a sequence of uniquely named
       filters, evaluate them in order with short-circuit exclusion (each predicate returning a scalar boolean), and
       write `report.json` with `"schema"`, `"inventory_id"`, `"complete"`, `"selection"` (`None`, or
       `{"inventory_id", "filters": [{"name", "version"}, ...]}` in place of v1.7.0's
       `{"inventory_id", "transformation_id"}`), per-filter `"excluded_counts"`, per-record `"excluded"` (`source`,
       `split`, `record_id`, `excluded_by`), `"requested_count"`, `"retained_count"`, `"excluded_count"`, `"splits"`,
       `"records"`, `"failures"`, and `"snapshot"` (the `records.arrow` and `metadata.arrow` SHA-256 digests).
       `output_signature` (a non-empty mapping or a `BatchSchema`, else `"invalid_schema"`) must nest `metadata` as a
       `BatchSchema` of `shape=()` leaves, receives `metadata.example_id: ArraySpec((), "string")` (any other
       `example_id` spec is rejected), and forbids `dtype="string"` outside `metadata`. Preflight requires `splits_info`
       values to be non-empty lists or tuples of unique non-empty split names (`"invalid_splits"`) and per-split record
       collections to be a `list` or `tuple` (`"invalid_declaration"`), record IDs to be non-empty strings unique across
       the whole requested inventory (`"duplicate_id"`), and freezes each record's metadata through
       `canonical_json_bytes` and each asset to an absolute path with a lowercase 64-hex digest (`"invalid_record"`
       otherwise). An `example_id` returned by the reader or adapter that differs from `record_id` raises
       `"invalid_record"`; every record must carry exactly the schema's keys, metadata scalars are typed strictly
       (`bool` never satisfies an integer or float leaf, an `int` never satisfies a float leaf, NumPy scalars must carry
       the declared dtype, integers must fit its range), and array leaves must match dtype, rank, and every non-`None`
       dimension. `validate` receives a deep copy and must return `None`, and each `InventoryFilter.predicate` (whose
       `__post_init__` requires a non-empty `name` and `version` and a callable `predicate`; `selection` rejects
       duplicate filter names) receives a deep copy and must return a scalar boolean, else `"filter_failed"` with the
       filter name under `issue["filter"]`. Each `issue` carries the known `source`, `split`, and `record_id` (plus
       `asset` and `path` for asset failures, and `expected` / `actual` for digest mismatches). `_check_report`
       reconciles per-split requested/retained/excluded IDs, counts, and order, per-record evidence, and
       `excluded_counts` against the declared `selection`, both before publication and on every `open_inventory`, which
       also requires `report["snapshot"]` to equal the manifest's `records.arrow` / `metadata.arrow` SHA-256 digests and
       the manifest record count and the `metadata.arrow` `example_id` column to equal the retained IDs
       (`"invalid_snapshot"` for these and for every other snapshot open failure not reported as
       `"unsupported_v1_format"` or `"snapshot_digest_mismatch"`; before any snapshot check, `open_inventory` raises
       `TypeError` for a non-`bool` `mmap` or `verify_sha256`). Writer `StorageError`s other than `snapshot_exists`, and
       any unexpected exception while writing, raise `"snapshot_io"`; `admit_inventory` returns
       `open_inventory(path, mmap=True, verify_sha256=True)` on the published snapshot. Define
       `AdmittedInventory(path: Path, report: dict[str, Any], manifest: dict[str, Any], schema: BatchSchema, mmap: bool = True)`
       implementing `RecordSource` plus context manager `.close()`/`__enter__`/`__exit__` and 5-tuple `__getstate__`
       `(path, report, manifest, schema.to_dict(), mmap)`.
     - [`justdata.core.cache`](../../src/justdata/core/cache.py): Implement eager-only
       `CachePolicy(path: Path | str, *, cutpoint="auto", max_bytes, max_examples, mmap=True, allow_stochastic_freeze=False)`,
       `CacheCutpoint`, `ResolvedCutpoint`, `CacheError` (`"unsupported_v1_format"`, `"stochastic_upstream"`,
       `"incompatible"`, `"quota_exceeded"`, `"concurrent_multihost_build"`, `"invalid_cutpoint"`, `"invalid_path"`,
       `"corrupt"`), `materialize_host_cache` (validating `froze_stochastic: bool = False`, delegating schema-derived
       `estimated_shm_record_bytes` to `core.engine.estimate_shm_batch_bytes` and `_has_dynamic_shm_leaf` only for
       `resolved_cutpoint == "host_ready"` with fully concrete inner leaf shapes, passing `None` for
       `"host_preprocessed"` or any dynamic inner dimension so [`engine.py`](../../src/justdata/core/engine.py) falls
       back to sample-0 estimation, and sharing `_materialize_cache_store` and `translate_cache_storage_error` with
       [`justdata.jax.etl`](../../src/justdata/jax/etl.py)), `resolve_cache_cutpoint`,
       `describe_upstream_host_plan(plan, resolved_cutpoint, *, device_ops=())` (the single builder of the
       `upstream_stage_plan_json` that `load()` and acoustic spectrogram corruptions fingerprint; `"device_frontend"`
       requires non-empty `device_ops`, `"spectrogram_eval_full"` accepts `device_ops`, and host-only cutpoints reject
       them), `compute_cache_fingerprint`, `open_cached_store`, and `inspect_cache` (full SHA-256 verification returning
       `"missing"`, `"incomplete"`, `"complete"`, `"corrupt"`, or `"unsupported_v1_format"`) onto
       [`justdata.core._storage`](../../src/justdata/core/_storage.py), supporting `"host_preprocessed"`,
       `"host_ready"`, and `"device_frontend"` with no `batch_transform` callback. Write `manifest.json`,
       `metadata.arrow`, and `records.arrow` directly inside `path` (raising `CacheError(code="incompatible", ...)` if
       `path` holds a completed v2 cache with a different fingerprint, and re-checking `max_examples`/`max_bytes` on
       cache hits). Hash `"schema": "justdata.cache.v2"`, `"cutpoint"` (when supplied; `load()` passes
       `resolved_cutpoint`), `"source_digest"`, `"pre_filter_digest"`, `"upstream_stage_plan_json"`, and
       `"upstream_backend_versions"` (`load()` drops `"jax"` for host-only cutpoints before calling
       `compute_cache_fingerprint`), plus `"stochastic_freeze": {"run_seed": run_seed, "epoch": 0, "view": view}` when
       `allow_stochastic_freeze=True` freezes stochastic ops. Raise `CacheError(code="stochastic_upstream")`,
       `CacheError(code="quota_exceeded")`, or `CacheError(code="concurrent_multihost_build")` under non-blocking
       `FileLock(f"{path}.lock", timeout=0)` on lock contention (both multi-host and single-host, with tailored
       messages). `CachePolicy.__post_init__` coerces `path` to a non-empty `Path` (`TypeError` for other types,
       `ValueError` when empty) and requires a `CacheCutpoint` value and positive non-bool integer `max_bytes` /
       `max_examples` (`ValueError`) and boolean `mmap` / `allow_stochastic_freeze` (`TypeError`).
       `CacheError(code, path, message)` exposes `.code` and `.path` (`os.fspath`).
       `resolve_cache_cutpoint(plan, policy, *, has_pre_frontend_stochastic_device_op=False)` ORs that optional flag
       with its own `_detect_pre_frontend_stochastic_device_op(plan)` scan of `plan.device.ops`, when present, through
       the first op whose `cutpoint` is `"device_frontend"` (`load()` calls `resolve_cache_cutpoint(full_plan, cache)`
       directly, relying on that internal scan). `describe_upstream_host_plan` encodes
       `{"cutpoint", "host_ops", "device_ops"?}` with one
       `{"type": "<module>.<qualname>", "is_stochastic", "scope"?, "cutpoint"?, "config"?}` entry per op (`config` from
       `to_dict()`, else the dataclass fields), covering `"host_preprocessed"`, `"host_ready"`, `"device_frontend"`, and
       the acoustic spectrogram-corruption base's `"spectrogram_eval_full"` descriptor. `compute_cache_fingerprint`
       requires a non-empty `source_digest`, a non-empty or `None` `pre_filter_digest`, a non-empty JSON string or
       mapping plan, non-empty string backend names and versions, and non-negative integer `run_seed` / `view` when
       `froze_stochastic=True`. `open_cached_store(policy, *, expected_fingerprint)` returns `None` only when `path`
       does not exist, raises `"unsupported_v1_format"` for v1 artifacts, and maps every other `StorageError` (including
       a directory without `manifest.json`) to `"corrupt"`; `materialize_host_cache` raises `CacheError("invalid_path")`
       when the cache's parent directory is missing. `inspect_cache` returns `{"state", "path"}`, adding `"reason"` for
       `"corrupt"` and `"schema"`, `"fingerprint"`, `"count"`, `"records_bytes"`, `"metadata_bytes"`, and `"bytes"` for
       `"complete"`.
1. **[`src/justdata/core/__init__.py`](../../src/justdata/core/__init__.py) [Modify]**
   - **Type / Scope:** JAX-free core exports (using `bind_lazy_exports` over `_LAZY_SUBMODULE_EXPORTS` for the 11
     Arrow-backed `cache` / `inventory` exports).
   - **Proposed Changes:** Export `ArraySpec`, `BatchSchema`, `RecordSource`, `HostTransform`, `DeviceOp`,
     `DeviceTransform`, `_SerializableConfig`, `PipelineSpec`, `TopologySpec`, `LoaderOptions`, `HostStage`,
     `PipelinePlan`, `Registry`, `DatasetInfo`, `PRESET_REGISTRY`, `DATASET_REGISTRY`, `VISION_CORRUPTION_REGISTRY`,
     `ACOUSTIC_CORRUPTION_REGISTRY`, `CORRUPTION_REGISTRIES`, `get_corruption_registry`, `MetadataFilter`,
     `apply_metadata_mode`, `numeric_metadata`, `WelfordAccumulator`, `accumulate_batch_stats`, `source_cache_dir`,
     `CacheError`, `CachePolicy`, `inspect_cache`, `AdmittedInventory`, `InventoryAsset`, `InventoryFilter`,
     `InventoryLoadError`, `InventoryRecord`, `InventorySource`, `admit_inventory`, `open_inventory`, `ReplayError`,
     `ReplayState`, `count_real_examples`, `filter_by_metadata`, `groupby_metadata`, `MetadataSidecar`,
     `stable_int64_hash`, `ExecutedConfig`, `canonical_config_json`, `get_source_loader`, and `register_source_loader`,
     keeping the 11 Arrow-backed cache/inventory exports lazy behind `bind_lazy_exports`.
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
     `validate_host_batch_for_device`, `batch_axis_shard_count`, and `validate_sharding_for_topology`;
     `make_single_device_sharding`, `is_single_device_sharding`, `compile_device_runner`, `LabelMixMode`,
     `validate_num_classes`, `is_sparse_int_labels`, `broadcast_mix_coefficient`, `blend_prepared_labels`,
     `mask_prepared_labels`, `record_hard_label_metadata`, `IntLike`, `make_run_key`, `resolve_sample_keys`,
     `iter_valid_device_batches`, and `materialize_device_cache` stay out of the package `__all__` and are imported from
     [`topology.py`](../../src/justdata/jax/topology.py), [`prefetch.py`](../../src/justdata/jax/prefetch.py),
     [`mixing.py`](../../src/justdata/jax/mixing.py), [`prng.py`](../../src/justdata/jax/prng.py), and the exported
     `etl` submodule).
   - **Proposed Changes:**
     - [`justdata.jax.stages`](../../src/justdata/jax/stages.py): Implement
       `DeviceStage(ops: tuple[DeviceOp, ...] = (), op_index_offset: int = 0)` satisfying
       `justdata.core.protocols.DeviceTransform`, exposing aggregate `is_stochastic`, `stochastic_op_names`,
       `cutpoints`, `cutpoint_index()`, `prefix_through()`, and `suffix_after()`, providing standalone
       missing-coordinate fallbacks (`epoch=0`, `view=0`, `batch_index=0`, `global_record_index=jnp.arange(B, int32)`),
       and folding per-op `op_index` PRNG streams via [`justdata.jax.prng`](../../src/justdata/jax/prng.py).
       `__post_init__` normalizes `ops` to a tuple, raising `TypeError` for a string or non-sequence `ops`, a
       non-callable op, a `scope` outside `OpScope`, or a non-boolean `is_stochastic`, and `ValueError` for a negative,
       boolean, or non-integer `op_index_offset`, an empty or non-string `cutpoint`, or a repeated tag
       (`"Duplicate DeviceStage cutpoint tag"`). `__len__` / `__iter__` delegate to `ops`, `stochastic_op_names` uses
       each op's non-empty `name` attribute or else its class name, `cutpoint_index` raises `ValueError` for an empty or
       unknown tag (listing the available cutpoints), and `prefix_through(None)` / `suffix_after(None)` return the stage
       itself. `__call__` requires a key through `require_key` only when an op is stochastic, always calls deterministic
       ops with `key=None`, and, for a `per_sample` op without `global_record_index`, infers `B` from the first rank
       `>= 1` leaf (`ValueError` when none exists).
     - [`justdata.jax.topology`](../../src/justdata/jax/topology.py): Implement `make_single_device_sharding`,
       `is_single_device_sharding`, `batch_axis_shard_count` (supporting tuple `PartitionSpec` batch axes by multiplying
       axis sizes), `validate_sharding_for_topology`, and
       `topology_from_jax(mesh=None, data_axis=None, *, global_batch_size=None)` (with `_resolve_mesh_data_axis`
       defaulting multi-axis meshes to `"data"` when present), deriving `(dp_process_index, dp_process_count)` from
       local `data_axis` coordinates (raising `ValueError` on non-contiguous or uneven host shards) and validating
       `global_batch_size` divisibility by `effective_data_shards` and `effective_dp_process_count`. Without a mesh,
       `topology_from_jax` raises `ValueError` when `data_axis` is set and returns the process and local device counts
       with no `data_shards` override; a non-`Mesh` `mesh` raises `TypeError`, a `data_axis` missing from the mesh
       raises `ValueError`, a single-axis mesh uses its only axis, and a mesh holding no device of the current process
       raises `ValueError` (`"has no devices in the provided mesh"`). `batch_axis_shard_count` returns `1` for a
       single-device sharding and for a `NamedSharding` whose `PartitionSpec` is empty or leaves axis 0 `None`, the mesh
       axis size for a string entry, the product of axis sizes for a tuple entry, and otherwise probes
       `sharding.shard_shape((max(1, len(sharding.device_set)),))` for custom `Sharding` subclasses (`ValueError` when
       the probed shard size does not divide it); `validate_sharding_for_topology` raises `ValueError` when that count
       differs from `topology.effective_data_shards` and returns the count.
     - [`justdata.jax.prefetch`](../../src/justdata/jax/prefetch.py):
       - Build context-managed async double-buffered
         `DevicePrefetcher(host_iterator, *, topology, global_batch_size, sharding=None, prefetch=2, expected_schema=None, metadata_mode="numeric_only", validate_every_batch=False, cardinality=None, expect_tracking=False, on_consume_tracking=None, on_clean_close=None)`,
         where `expect_tracking`/`on_consume_tracking` carry the host `(global_record_index, view_id, padding_mask)`
         tracking that `PipelineBundle.iter_device` forwards to `MetadataSidecar`, and `on_clean_close` runs on a
         `.close()` that follows no producer error and is not called with `suppress_clean_callbacks=True`—normal
         exhaustion, an explicit early `.close()`, or a `with` block exiting without an exception; a garbage-collected,
         unclosed `DevicePrefetcher`, `DeviceBatchIterator`, or `ReadyBatchIterator` stops its producer thread and
         closes the host iterator without running `on_clean_close`, so an abandoned iterator never flushes a mutable
         `MetadataSidecar` (exposing `.sharding` alongside `DeviceBatchIterator.sharding` and
         `ReadyBatchIterator.{sharding, is_jitted}`, with
         `ReadyBatchIterator(device_iterator, device_transform, *, key=None, run_key=None, jit_compile=True)` using
         `run_key` when `key is None` and the transform is stochastic, and `iter_ready` passing
         `jit_compile=num_workers > 0`, synchronous `prefetch=0` mode, and `suppress_clean_callbacks` on `.close()`)
         with JAX 0.7+/0.12+-compatible per-leaf sharding: `make_single_device_sharding(local_devices[0])` when
         `topology.effective_data_shards == 1`,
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
       - Reject a negative, boolean, or non-integer `prefetch` with `ValueError`.
         `validate_host_batch_for_device(batch, *, expected_schema=None, metadata_mode="numeric_only")` raises
         `TypeError` for a non-mapping batch and `ValueError` for a `str` / `bytes` leaf or a NumPy `U` / `S` / `O`
         dtype at any depth, then, when `expected_schema` is given, requires every schema leaf except `dtype="string"`
         leaves (and every `metadata` leaf under `metadata_mode="none"`) with matching rank, non-`None` dimensions, and
         dtype name. The work queue and the H2D slot semaphore both hold `max(prefetch, 1)` entries, and the producer
         pulls the next host batch before reserving a slot, so one extra host batch can wait on the producer thread
         while `prefetch` device batches are staged. The cross-host cardinality check fails with
         `fail_message="justdata hosts disagree on epoch batch cardinality."`. `DevicePrefetcher.close`,
         `DeviceBatchIterator.close`, and `ReadyBatchIterator.close` take keyword-only `suppress_clean_callbacks=False`,
         and each `with` exit passes `True` on an exception.
         `ReadyBatchIterator(device_iterator, device_transform, *, key=None, run_key=None, jit_compile=True)` uses
         `key`, else `run_key` when `device_transform.is_stochastic`, else `None` (calling
         `device_transform(batch, None)`), and closes its device iterator with `suppress_clean_callbacks=True` when the
         transform or the upstream iterator raises; export
         `compile_device_runner(device_transform, *, key, jit_compile)` (shared with
         [`justdata.jax.etl`](../../src/justdata/jax/etl.py)) to bind `key` and optionally JIT-compile a single-argument
         device runner.
     - [`justdata.jax.prng`](../../src/justdata/jax/prng.py): Implement 3-word `(is_neg, hi, lo)` `uint32` encoding of
       `IntLike` (`int | np.integer | np.ndarray | jax.Array`) coordinates under disjoint domain tags
       `_SAMPLE_KEY_DOMAIN`/`_BATCH_KEY_DOMAIN`,
       `fold_sample_keys(key, epoch, view, global_record_index, repetition_index=None, op_index=0)`,
       `fold_batch_key(key, epoch, view, batch_index, shard_id=0, op_index=0)`, `make_run_key(seed, view=0)`
       (`jax.random.fold_in(jax.random.key(seed), jnp.uint32(view))`), `resolve_sample_keys(key, batch_size, op_name)`
       (accepting a scalar typed key or raw `(2,)` key to split into `batch_size` keys, or a `Key[batch_size]` /
       `(batch_size, 2)` array unchanged, raising `ValueError` otherwise; shared across vision and acoustic per-sample
       device ops), and `require_key(key, op_names)`. A boolean or non-integer coordinate raises `TypeError`, and a
       scalar coordinate (`epoch`, `view`, `op_index`, `batch_index`, `shard_id`) of rank `!= 0` or a `repetition_index`
       whose shape differs from `global_record_index` raises `ValueError`. Python and NumPy integer scalars are masked
       to 64 bits (`value & 0xFFFFFFFFFFFFFFFF`), 64-bit arrays split directly into `hi` / `lo`, narrower signed arrays
       sign-extend (`hi = 0xFFFFFFFF` for negatives), and narrower unsigned arrays use `hi = 0`; `repetition_index=None`
       folds three zero words, matching an explicit all-zero `repetition_index`, and `fold_sample_keys` `vmap`s over
       every axis of `global_record_index`. `require_key` returns a given key and otherwise raises `ValueError` naming
       the ops (or `"stochastic device op(s)"` when none are named) and suggesting `key=bundle.run_key`.
     - [`justdata.jax.mixing`](../../src/justdata/jax/mixing.py): Implement fixed-step 16-iteration log-space
       Marsaglia-Tsang `_sample_log_gamma_fixed` / `sample_beta(key, a, b=None, *, shape=(), dtype=jnp.float32)`
       (`b=None` defaulting to symmetric `a`, zero `while_loop` / zero GSPMD collectives; raising `ValueError` for a
       `None` key or a Python scalar `a <= 0` or `b <= 0`; every log-Gamma draw starts at `d = alpha_eff - 1/3` and
       keeps it when all 16 trials reject, clamps uniforms and `log` arguments at `float32` `tiny`, and the result is
       `sigmoid(log_g1 - log_g2)` cast to `dtype`), `sample_valid_partner_indices` (cyclic-shift non-identity guarantee
       over packed valid indices), standalone-safe
       `apply_scoped_batch_mix(batch, key, *, op_index=0, mixing_scope="per_device", data_shards=1, mix_local_fn)`
       (raising `ValueError` for a `None` key, an unknown `mixing_scope`, a `data_shards` that is not a positive
       non-`bool` `int`, a `padding_mask` that is not rank 1, and, under `"per_device"`, batched leaves with different
       leading dimensions or a leading dimension not divisible by `data_shards`) over
       `[B_global, ...] -> [D, B_local, ...]` `jax.vmap` (`mixing_scope="per_device"` default, `"global"` opt-in; using
       `jax.eval_shape` for rank-0 `out_axes` inference and `_invoke_local_with_mask_guard`, which, when `padding_mask`
       is present, restores padded rows and shards with `valid_count <= 1` through `_apply_row_mask` on shape- and
       dtype-preserving leaves; the `jnp.maximum(valid_count, 1)` guard lives in `sample_valid_partner_indices`),
       pure-JAX `smooth_labels` (passing sparse integer indices through unchanged when `label_smoothing == 0.0`,
       `one_hot=False`, and `bce_target=False`; otherwise converting sparse `[...]` or `[B, 1]` (when `num_classes > 1`)
       integer/bool indices to `float32` one-hot `[..., num_classes]`, casting floating `[..., num_classes]` and rank
       `>= 2` integer/bool targets with trailing dimension `num_classes` to `float32`, and applying
       `targets * (1 - eps) + eps / num_classes` when `label_smoothing > 0.0`; raising `ValueError` for a `num_classes`
       that is not a positive non-`bool` `int`, `label_smoothing` outside `[0.0, 1.0]`, floating labels whose trailing
       dimension is not `num_classes`, or rank `>= 2` integer/bool labels that are neither `[B, 1]` nor trailing
       `num_classes`, and `TypeError` for any other dtype), shared label-mixing helpers `validate_num_classes`,
       `is_sparse_int_labels`, `broadcast_mix_coefficient`, `blend_prepared_labels`, `mask_prepared_labels`, and
       `record_hard_label_metadata` (reused by vision and acoustic device label/batch mixers), and re-export the
       `MixingScope` and `LabelMixMode` aliases from `justdata.core.protocols` for the vision and acoustic batch mixers.
     - [`justdata.jax.etl`](../../src/justdata/jax/etl.py): Implement the main-process host-local `jax.jit` driver
       (compiling device prefixes via `justdata.jax.prefetch.compile_device_runner`, skipping `jax.jit` when
       `num_workers == 0`, falling back to `local_devices[0]` when `batch_size < len(local_devices)` or not divisible,
       and padding canonical tail rows via `_zero_template_like`; canonical batches carry `padding_mask`, `int64`
       `global_record_index` with `-1` on padded rows, `int32` `epoch`/`view`, and `int64` `batch_index`, with no
       `repetition_index`, `row_id`, or `view_id`, and the canonical path's `_strip_string_metadata` sends only
       `numeric_metadata` to the device via `apply_metadata_mode`, dropping `metadata` when no numeric value remains,
       while keeping each row's full host metadata) executing `HostStage` followed by the `DeviceStage` prefix through
       `cutpoint`. Expose public
       `iter_valid_device_batches(source, plan, *, loader_options, topology=None, cutpoint=None, epoch=0, key=None, canonical_order=False, source_name="", split_name="")`
       (raising `ValueError` when a given `topology` has `process_count != 1` and yielding
       `(valid_batch, valid_indices)`; with `canonical_order=False` it runs `build_host_iterator` under `mode="eval"`,
       `drop_remainder=False`, and `metadata_mode="numeric_only"` over a local single-process topology and skips batches
       with no valid rows) and
       `materialize_device_cache(source, plan, policy, *, resolved_cutpoint, fingerprint, loader_options, topology, froze_stochastic=False, run_key=None, source_name="", split_name="")`
       (sharing `justdata.core.cache._materialize_cache_store` and `translate_cache_storage_error` to build the full
       cache on each host at its own `policy.path`, translating `StorageError("concurrent_build")` ->
       `CacheError("concurrent_multihost_build")` (with the shared-path "pre-materialize once or use node-local SSD"
       message when `topology.process_count > 1`, else `f"Another writer currently holds the cache lock for {path}."`)
       and `StorageError("invalid_path")` -> `CacheError("invalid_path")` (passing `"quota_exceeded"` and
       `"unsupported_v1_format"` through as the same `CacheError` codes and mapping every other `StorageError` code to
       `CacheError("corrupt")`), performing pre-/post-lock cache-hit checks, stripping `_RUNTIME_BATCH_KEYS`
       (`batch_index`, `epoch`, `global_record_index`, `padding_mask`, `repetition_index`, `view`), merging host/device
       metadata per record (host metadata wins and device `metadata` fills missing keys; a row without host metadata
       starts from `source.get_record_metadata(idx)`), and reopening the published cache with `verify_sha256=False`)
       slicing each local batch to valid rows (`valid = np.asarray(batch["padding_mask"], dtype=bool)`) before writing
       directly to [`justdata.core._storage`](../../src/justdata/core/_storage.py) or streaming valid group-partitioned
       batches directly into [`justdata.core.stats`](../../src/justdata/core/stats.py). `iter_valid_device_batches` runs
       the host stage with `loader_options.replace(mode="eval", drop_remainder=False, metadata_mode="numeric_only")` on
       a single-process topology over the local ETL shards (or, with `canonical_order=True`, over the canonical `0..N-1`
       record stream; that stream, shared with `materialize_device_cache`, forwards `plan.host.op_index_offset` to
       `iter_canonical_records`, so a cached tail plan keeps full-pipeline host `op_index` values), and
       `materialize_device_cache` derives `make_run_key(loader_options.seed, loader_options.view)`, the `bundle.run_key`
       derivation, when no `run_key` is passed and the device prefix is stochastic.
     - [`justdata.jax.stats`](../../src/justdata/jax/stats.py):
       - Define
         `compute_feature_stats(bundle: PipelineBundle, *, feature_key: str, axes: Sequence[str | int], groupby: str | Sequence[str] | None = None, cutpoint: str | None = None) -> dict[Any, dict[str, Any]]`,
         requiring `bundle.mode == "eval"` and `bundle.topology.process_count == 1` at entry (raising `ValueError`
         otherwise and directing callers to build a single-host `LoaderOptions(..., mode="eval")` bundle over the
         training split), then raising `ValueError` for a non-string or empty `feature_key`, empty `axes`, an empty
         `groupby` string, or a `groupby` sequence that is empty or holds a non-string or empty key, and `TypeError` for
         string, bytes, or non-iterable `axes` and for bytes or non-iterable `groupby`.
       - Stream valid rows via `justdata.jax.etl.iter_valid_device_batches` over the bundle's private `_plan`,
         `_source`, and `_loader_options` (always `epoch=0` and `key=None`, so a stochastic device op in the streamed
         prefix raises `ValueError` through `require_key`) into
         [`justdata.core.stats`](../../src/justdata/core/stats.py), joining per-row group keys (the bare metadata value
         for a string or one-element sequence, a tuple of values for a longer sequence, with `bytes` decoded to `str`
         and list or array values converted to nested tuples) in the main process via
         `source.get_record_metadata(int(idx))` when `groupby is not None` and partitioning `features` into
         rank-preserving `[N_g, ...]` sub-batches per unique group (`[N_valid, ...]` under `"all"` when
         `groupby is None`). Raise `KeyError` when a streamed batch lacks `feature_key` or a `groupby` key is found
         neither at the top level of the record metadata nor under its nested `"metadata"` mapping, and return `{}` when
         no valid row is streamed.
       - Treat integer `axes` as indices into `[B, ...]` directly with batch axis `0` always included (so Vision
         `axes=(0, 2, 3)` on `[B, C, H, W]` reduces `(0, 2, 3)` to shape `(C,)`). Set `layout = None` at
         `cutpoint="device_frontend"` so named axes (`"time"`, `"frequency"`/`"freq"`, `"channel"`) resolve across
         rank-4 `[B, T, F, C]` spectrograms and the rank-3 `[B, T, C]` `raw_waveform` frontend; use
         `PipelinePlan.layout` at `cutpoint=None` (`"bt"`, `"btc"`, `"btf"`, `"bft"`, `"bcft"`, `"btfc"`, `"bhwc"`,
         `"bchw"`) combined with batch axis `0`.
     - [`justdata.jax.loader`](../../src/justdata/jax/loader.py):
       - Define `PipelineBundle` (including `topology: TopologySpec`, `host_schema` leading dim `host_batch_size`,
         `device_schema` leading dim `global_batch_size`, `iter_device(..., validate_every_batch=False)`, and
         `iter_ready(..., prefetch=None, validate_every_batch=False)`, resolving `prefetch=None` to `0` when
         `num_workers == 0` and to `2` otherwise) and exclusive
         `ReplayEpoch(bundle: PipelineBundle, state: ReplayState, remaining_batches: int, remaining_examples: int)`
         where
         `remaining_examples = (total_batches - cursor) * global_batch_size if drop_remainder else max(0, N - cursor * global_batch_size)`.
       - Implement `load(..., data_dir=None)`, `load_inventory(...)` (without a `pre_filter` parameter, so passing
         `pre_filter=...` raises `TypeError`), and `load_replay_epoch(..., epoch=0, state=None, data_dir=None)`, passing
         `mixing_scope` and `data_shards` into `spec.compile(...)` and injecting
         `trace_span=jax.profiler.TraceAnnotation` into [`justdata.core.engine`](../../src/justdata/core/engine.py). A
         URI-string source requires a non-empty `split` (`ValueError`), and a URI loader that returns a different number
         of sources than requested splits names them `"<uri>[i]"`. `load()` hashes a `source` descriptor
         `{"sources", "splits", "source_digest", "num_examples", "is_admitted_inventory"}` (URI strings or
         `RecordSource` class names), a `cache` descriptor `{"cutpoint", "fingerprint", "froze_stochastic", "path"}`,
         and a `sidecar` descriptor `{"immutable", "path", "policy"}` into `ExecutedConfig`, and passes the comma-joined
         source labels and splits to the host engine for `HostWorkerError` attribution.
       - Raise `ReplayError("invalid_replay_cursor", "epoch_mismatch", ...)` in `PipelineBundle._resolve_epoch` on
         mismatched replay `epoch`, reject `pre_filter` on `AdmittedInventory` (`ValueError` in `load` /
         `load_replay_epoch`), reject `allow_stochastic_freeze=True` on replay
         (`ReplayError("unsupported_replay", "stochastic_cache_freeze", ...)`), and reject mutable sidecars
         (`not sidecar.immutable`) on replay (`ReplayError("unsupported_replay", "streaming_sidecar", ...)`).
       - Bind stochastic-freeze caches in `load()` to `epoch = 0` (raising `ValueError` on `iter_*(epoch != 0)`), and
         dispatch host cutpoints to `materialize_host_cache` and `"device_frontend"` to
         `justdata.jax.etl.materialize_device_cache` before recompiling the tail `PipelinePlan` with
         `start_cutpoint=resolved_cutpoint`.
       - Resolve sources in `_resolve_sources` (also imported by
         [`vision/eval_buckets.py`](../../src/justdata/vision/eval_buckets.py) and
         [`acoustic/corruptions.py`](../../src/justdata/acoustic/corruptions.py), while
         [`vision/pipelines.py`](../../src/justdata/vision/pipelines.py) imports `_assemble_pipeline_bundle`, which
         calls `_specialize_schema` to bind a leading `None` dimension of rank `>= 1` leaves to the batch size and
         builds the `ExecutedConfig` and `PipelineBundle`): `source` must be a URI string, a `RecordSource`, or a
         non-empty sequence of them (`TypeError` / `ValueError`), `split` must be `None`, a non-empty string, or a
         non-empty sequence of non-empty strings and is required for URI items, a URI loader returning no sources raises
         `ValueError`, its splits are named after `split` when it returns one source per split and `f"{uri}[{i}]"`
         otherwise, and a directly passed `RecordSource` takes the single requested split name or `""`. Several resolved
         sources become one `ConcatRecordSource(..., split_names=...)`, the engine receives `source_name` (the URI
         strings or `RecordSource` class names) and `split_name` (the requested splits), each joined with `","`, and
         only directly passed sources (an `AdmittedInventory`, or a `ConcatRecordSource` / `IndexedRecordSource`
         wrapping one) count as admitted inventories for the `pre_filter` rejection. `load`, `load_inventory`, and
         `load_replay_epoch` compile the full `PipelinePlan` before resolving sources and raise `ValueError` when the
         resolved source, or a child of a resolved `ConcatRecordSource`, lists a top-level `host_schema` key in its
         optional `missing_record_keys()` mapping (record key to reason), instead of failing on the missing leaf at the
         first device batch. `load`, `load_inventory`, and `load_replay_epoch` raise `TypeError` when `spec`,
         `loader_options`, `topology`, `cache`, `sidecar`, `state`, or `admitted` has the wrong type;
         `load_replay_epoch` raises `ReplayError("invalid_replay_cursor", "state_format", ...)` for a negative, boolean,
         or non-integer `epoch`, while `PipelineBundle._resolve_epoch` raises `ValueError` for such an `epoch` on
         `iter_*`. `PipelineBundle` keeps its execution inputs in private non-repr fields (`_source`, `_plan`,
         `_loader_options`, `_sidecar`, `_bound_epoch`, `_bound_epoch_is_replay`, `_start_batch`, `_source_name`,
         `_split_name`). `iter_host` hands a sidecar to the engine, while `iter_device` records each consumed row with
         `padding_mask == True` and a non-negative index from main-process `get_record_metadata` plus the plan's
         combined view descriptors, and passes `sidecar.flush` as `on_clean_close` only for a mutable sidecar.
         `describe()` returns a header line (mode, spec type, cardinality, data shards, data-parallel processes), a
         `[Host/Grain]` block listing preprocess and augment op type names and `host_schema` leaves as
         `path: dtype[shape]`, and a `[Device/JAX]` block listing each `DeviceStage` op's index, type, `scope`,
         `is_stochastic`, and `cutpoint` (or the transform type and `is_stochastic` otherwise) followed by the
         `device_schema` leaves.
1. **[`.gitlab-ci.yml`](../../.gitlab-ci.yml) [Modify]**
   - **Type / Scope:** CI multi-device and multi-process test coverage.
   - **Proposed Changes:** Add the simulated 4-device CPU test step
     (`XLA_FLAGS="--xla_force_host_platform_device_count=4"`) plus the 2-process local `jax.distributed.initialize`
     subprocess test running [`tests/test_device_prefetch_sharding.py`](../../tests/test_device_prefetch_sharding.py).
     The `test` stage runs the `test` job (devenv `uv lock --check`, `devenv test`, then the 4-device step), `lint`
     ([`tests/doctor/test_lint.sh`](../../tests/doctor/test_lint.sh) in the pinned `uv:0.11.16` Python 3.12 image),
     `package-support` (Python 3.11–3.13 matrix), and a manual `golden` job (`allow_failure: false`;
     `uv sync --extra golden`, `pytest -o addopts= -m golden --junitxml=golden.xml`, and
     [`check_report.py`](../../tests/acoustic/golden/check_report.py) `golden.xml --expected 26`); the `build` stage's
     `build:distribution` job runs `uv build --clear --no-sources` after `test`, `lint`, and `package-support`; and the
     tag-only `publish` job, which needs `build:distribution` and `golden`, runs
     [`tests/doctor/check_release_version.py`](../../tests/doctor/check_release_version.py) and
     `uv publish --trusted-publishing always`.
1. **Slice 1 Tests**
   - **`[Create]`:**
     - [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py): Static `TID251` check (with the rule that
       only [`engine.py`](../../src/justdata/core/engine.py) imports `grain`, lazily), static core acyclicity
       (`justdata.core` never imports `justdata.jax`, `justdata.vision`, or `justdata.acoustic`), single-source checks
       (each `Literal` alias defined once, each `Literal` value set declared once, shared aliases and constants
       re-exported by identity rather than redefined, and `_PAD_MODE_CODES` covering exactly `PadMode`), standalone
       subprocess host-package import check (keeping `jax`, `jaxlib`, `scipy`, `grain`, `justdata.jax`, `tensorflow`,
       `torch`, and `torchcodec` out of `sys.modules`), lazy `justdata.acoustic.host` and top-level PEP 562 export
       resolution checks, an `assert_worker_isolation()` check that observes XLA backends without initializing any, and
       spawned-worker device-package / no-GPU-backend check.
     - [`tests/test_device_prefetch_sharding.py`](../../tests/test_device_prefetch_sharding.py):
       - Verify 4-device single-process `NamedSharding` under `--xla_force_host_platform_device_count=4` (every 4-device
         test here, in [`tests/test_vision_mixing.py`](../../tests/test_vision_mixing.py), the zero-collective
         `padding_mask` mixing test in [`tests/test_cross_modal_parity.py`](../../tests/test_cross_modal_parity.py), and
         the acoustic mixer suites (`test_wavmix.py`, `test_batch_mixup.py`, `test_batch_cutmix_spec.py`,
         `test_batch_mixstyle.py`, and `test_ast_pipeline.py` under `tests/acoustic/`) goes through
         `tests/sharding_harness.require_4_devices`, which re-runs it in a `pytest` subprocess with that flag and
         `JAX_PLATFORMS=cpu` when fewer than 4 devices are live, so plain `uv run pytest` also covers it; the acoustic
         mixer suites compile on both meshes from `data_parallel_shardings`), 4-device 2D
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
       - Verify `topology_from_jax` rejection of non-contiguous and uneven host shards, `prefetch=N` bounding H2D-staged
         batches to `N`, finalization of an abandoned unclosed `DevicePrefetcher` (stopping its producer thread and
         closing the host iterator), `resolve_device_sharding` rejecting non-`NamedSharding` on multi-host topologies,
         `DeviceStage` key requirements and cutpoint `op_index` preservation with `compute_feature_stats`, `load()` with
         a `"device_frontend"` cache, `load_inventory`, sidecar tracking and `view_records` (with immutable validation
         on `iter_device`/`iter_ready`), and `load_replay_epoch`, `materialize_device_cache` (`cutpoint=None`, per-host
         multi-host build, `"invalid_path"` mapping, post-lock hit), `pre_filter` rejection for an `AdmittedInventory`
         wrapped in `ConcatRecordSource`/`IndexedRecordSource`, host-only cache fingerprints excluding the `"jax"`
         version while `"device_frontend"` tracks it, and a single XLA compilation across batches and sentinel tails.
     - [`tests/test_grain_engine_resources.py`](../../tests/test_grain_engine_resources.py):
       `threadpoolctl`/optional-`cv2`/Arrow `worker_init_fn` clamping and `intra_op_threads` override, Linux `/dev/shm`
       preflight, `>= 65_536`-byte selective `SharedMemoryArray` file-descriptor cap, `num_workers=0 == 4` order and
       host `PCG64` RNG parity, lazy per-worker `mmap` pickling, and buffered main-process `MetadataSidecar` flush,
       exception-exit non-flush, and `topology.process_count > 1` rejection, plus the lazy-`grain` and zero
       `jax`/`jaxlib`/`scipy`/`tensorflow` import check on [`engine.py`](../../src/justdata/core/engine.py), zero leaked
       `/dev/shm` segments after a `"quota_exceeded"` `materialize_host_cache` abort or a host iterator closed after one
       batch, `R=1`/`R=3` repeated-augmentation placement with `N=0`/`N=1` cardinalities and `-1` sentinel padding,
       `ConcatRecordSource`/`IndexedRecordSource`/`iter_canonical_records` traces and `HostWorkerError` source/split
       attribution, the `/dev/shm` preflight on `iter_canonical_records` and `materialize_host_cache`, and identical
       numeric-only/empty-view `view_id`s from `build_host_iterator` and `MetadataSidecar`.
     - [`tests/test_arrow_storage_v2.py`](../../tests/test_arrow_storage_v2.py): Uncompressed `metadata.arrow` +
       `records.arrow` (`record_batch_size=256`, little-endian `{data, shape}`) round-trips, main-process-only
       `open_inventory`/`inspect_cache` SHA-256 vs. fast `CachePolicy` open validation, multi-source `splits_info`
       ordering and `snapshot_exists` rejection, narrow cache keys + stochastic-freeze `(run_seed, 0, view)` key (the
       `epoch != 0` rejection is covered by [`tests/test_cache_execution.py`](../../tests/test_cache_execution.py) and
       [`tests/test_device_prefetch_sharding.py`](../../tests/test_device_prefetch_sharding.py)), `CacheError.code`
       (`"incompatible"`, `"quota_exceeded"`, `"stochastic_upstream"`, `"concurrent_multihost_build"`,
       `"unsupported_v1_format"`), `inspect_cache` returning `{"state": "unsupported_v1_format", ...}`,
       `InventoryLoadError.issue["code"] == "unsupported_v1_format"`, and auto-gated 3-cutpoint selection, plus empty
       stores, `missing_source`/`missing_split`/`invalid_splits` admission preflight errors, staging-directory cleanup
       after a failed write, pickle round trips of `BatchSchema`, `PipelinePlan`, and `MetadataFilter` across protocols,
       vectorized PyArrow metadata filter/groupby parity without opening `records.arrow`, and single-host lock
       contention mapping to `"concurrent_multihost_build"` with `froze_stochastic` validation.
   - **`[Modify]`:** [`tests/conftest.py`](../../tests/conftest.py) (the shared `classification_sample` fixture),
     [`tests/loader_harness.py`](../../tests/loader_harness.py) (the picklable `InMemoryRecordSource` with a SHA-256
     `source_digest` over its name, record count, and `example_id`s, `make_synthetic_record_source`, the deterministic
     `ScaleHostTransform` and stochastic `JitterHostTransform`, and the JAX-free `SyntheticV2Spec`, whose `compile`
     builds a `features`/`label` plan with optional host jitter, a `device_frontend`-tagged scaling op, a per-sample
     noise op, and an `apply_scoped_batch_mix` mixer drawing `sample_beta`), and the existing
     [`tests/test_replay.py`](../../tests/test_replay.py) (staged as `tests/test_replay_v2.py` until Slice 4), rewritten
     for `ReplayState` v2 (`justdata.replay.v2`) round-trips, `justdata.replay.v1` `"unsupported_v1_format"` rejection
     prior to key-set validation, `load_replay_epoch` $O(1)$ cursor resume, `remaining_examples` under
     `drop_remainder=True`/`False`, and stochastic-freeze / mutable-sidecar replay rejection, plus monotonic
     `with_next_batch` bounds, `validate_compatible` exact matching on every field except `next_batch`, `ReplayState`
     format errors, `canonical_source_digest` and `count_real_examples`, mismatched-`epoch` rejection, immutable-sidecar
     rejoin on admitted-inventory replay (including an empty epoch), and replay over a completed deterministic
     preprocess cache.
1. **Slice 1 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest tests/test_import_firewall.py tests/test_grain_engine_resources.py tests/test_arrow_storage_v2.py tests/test_replay_v2.py && XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py && uv run pytest`.

#### Slice 2 — Vision Classification & DINOv2 SSL (`src/justdata/vision/`)

1. **[`src/justdata/vision/specs.py`](../../src/justdata/vision/specs.py) [Create]**
   - **Type / Scope:** JAX-free vision classification and SSL specs and compilation entrypoints.
   - **Proposed Changes:**
     - Define nested frozen `_SerializableConfig` configs:
       - `RandAugmentConfig(num_layers: int = 2, magnitude: float = 9.0, magnitude_std: float = 0.0, prob_to_apply: float | None = None, cutout_const: float = 40.0, translate_const: float = 100.0, rotate_max: float = 30.0, shear_max: float = 0.3, enhance_max: float = 0.9, posterize_max_bits: int = 4, exclude_ops: tuple[str, ...] = ())`
       - `TrivialAugmentConfig(wide: bool = True, cutout_const: float = 40.0, translate_const: float | None = None, exclude_ops: tuple[str, ...] = ())`
         (where the host [`TrivialAugment`](../../src/justdata/vision/host/auto_augment.py) op resolves
         `translate_const=None` per image to `32.0` when `wide=True` and `(150.0 / 331.0) * image_width` when
         `wide=False`; on both configs `cutout_const` is retained for config and preset-hash parity but has no effect,
         because Cutout is outside the 14-op RA/TA pool)
       - `ColorJitterConfig(brightness: float = 0.0, contrast: float = 0.0, saturation: float = 0.0, hue: float = 0.0, probability: float = 1.0)`
       - `PhotometricDistortionConfig(brightness: float = 32.0 / 255.0, contrast: float = 0.5, saturation: float = 0.5, hue: float = 0.05, probability: float = 0.5)`
       - `EvalViewConfig(mode: EvalViewMode = "center_crop", resize_size: int | None = None, num_crops: int = 1, include_flip: bool = False, interpolation: InterpolationMode = "bilinear")`
         (`EvalViewMode`: `"center_crop"`, `"resize_crop"`, `"multi_crop"`; inheriting target `image_size` from
         `VisionClassificationSpec.image_size`; using `EvalViewConfig.resize_size` when set else
         `VisionClassificationSpec.val_resize_size` with `"auto"` resolving to `int(image_size / 0.875)`, and under
         `mode="resize_crop"` resolving to `int(image_size / 0.875)` across both runtime resizing and `view_descriptors`
         when both are `None` while `mode="center_crop"` keeps `resize_size=None` (with `scale=1.0` unless the short
         side is below `image_size`, which is upsampled to `image_size` and recorded in `scale`); keying 5D
         `[B, V, H, W, 3]` output on `num_views > 1` so any `V=1` configuration—including `mode="multi_crop"` with
         `num_crops=1, include_flip=False`—emits 4D `[B, H, W, 3]`, while any `V > 1` emits 5D `[B, V, H, W, 3]` with a
         single center crop at `num_crops=1`, 4 corners + center at `num_crops=5`, otherwise `np.linspace`-spaced crops
         in one row (or column) when only `W` (or `H`) exceeds the crop size, else a `ceil(sqrt(num_crops))`-column grid
         read row-major and truncated to `num_crops`, and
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
       `label_mode: LabelMode = "single_label"` (`LabelMode`: `"single_label"`, `"multi_label"`, `"event_frames"`),
       `num_classes: int | None = None`, `one_hot_labels: bool = False`, `keep_hard_label_in_metadata: bool = True`,
       `random_erasing_prob: float = 0.0`, `normalize_image: bool = True`,
       `normalization_mode: NormalizationMode = "mean_std"` (`NormalizationMode`: `"mean_std"`, `"per_image"`),
       `normalization_params: tuple[tuple[float, float, float], tuple[float, float, float]] | None = IMAGENET_NORM`,
       `permute_image: bool = True`, `eval_view_config: EvalViewConfig | None = None`, and `augment_eval: bool = False`.
       `compile()` sets `use_augment = mode == "train" or augment_eval`, which selects the train-time host crop and
       RA/TA ops over eval crops/views, applies `num_repeats` (otherwise `1`), and, in
       [`build_classification_device_stage`](../../src/justdata/vision/device/pipelines.py), gates `RandomErasingOp`,
       `MixupCutMixOp`, and label smoothing/BCE targets; `augment_type="color_jitter"` adds `ColorJitterOp` only under
       that gate and when `color_jitter` is active (`probability > 0` and at least one strength `> 0`). `MixupCutMixOp`
       is added only when `mixup_alpha > 0` or `cutmix_alpha > 0` and receives the spec's values (its standalone class
       defaults are `mixup_alpha=0.8` and `cutmix_alpha=1.0`). `VisionDINOv2Spec` and the dense device builders gate
       augmentation on `mode == "train"` alone, and `VisionSegmentationSpec` uses `augment_type` only for host RA/TA,
       rejecting `"color_jitter"`.
     - `VisionClassificationSpec.compile` applies `train_image_size` only when `mode == "train"`. With
       `start_cutpoint=None`, `HostStage.preprocess` starts with `DecodeVisionImage` and the private deterministic
       `_NormalizeClassificationLabel` (casting `multi_label` / `event_frames` labels to `float32` and, for
       `single_label`, integer scalars to `int64` and floating labels to `float32`, so cached `"host_preprocessed"`
       records already carry these dtypes). A deterministic `ClassificationCropTransform` (`crop_type="none"`) joins
       `preprocess`, while stochastic crops, `RandAugment` (`ra_config=None` falls back to `RandAugmentConfig()`), and
       `TrivialAugment` (`wide` taken from `augment_type`, `ta_config=None` falling back to
       `TrivialAugmentConfig(wide=wide)`) go into `augment`. A non-augmenting compile with `eval_view_config=None`
       appends `EvalCropTransform(image_size, val_resize_size, interpolation)` and emits no `view_descriptors`
       (short-side resize to the resolved size then center crop, or with `val_resize_size=None` a direct resize to
       `(image_size, image_size)`; `ValueError` when the resolved size is below `image_size`); with an `EvalViewConfig`
       it appends `EvalViewTransform.from_config(...)`, whose `EvalViewConfig.interpolation` overrides the spec's, and
       builds `view_descriptors` from `resolved_val_resize_size()` (`eval_view_config.resize_size` when set, else
       `int(image_size / 0.875)` for `val_resize_size="auto"` or for `None` with
       `eval_view_config.mode == "resize_crop"`, else `val_resize_size`). `EvalViewConfig` exposes `effective_num_crops`
       (`num_crops` in `multi_crop`, else `1`), `num_views`, and `is_multi_view` (`num_views > 1`), and `view_metadata`
       is typed `crop_box: int32[B, V, 4]`, `scale: float32[B, V]`, `flip: bool[B, V]`, and `view_index: int32[B, V]`.
       `build_classification_device_stage` adds
       `RandomErasingOp(prob=random_erasing_prob, channels_first=permute_image)`, keeping the op's `scale`, `ratio`, and
       `replace` defaults, only when augmenting with `random_erasing_prob > 0`. Labels follow `label_mode`:
       `single_label` hosts `label: int64[B]` and devices `float32[B, num_classes]` when mixing is active,
       `one_hot_labels=True`, or an augmenting compile uses `label_smoothing > 0` or `bce_target`, else `int64[B]`;
       `multi_label` uses `float32[B, num_classes]` and `event_frames` `float32[B, T, num_classes]` on both sides.
       `compile` raises `ValueError` when such a `single_label` pipeline has `num_classes=None`, and
       `_validate_compile_args` (shared by all four vision specs) rejects any `start_cutpoint` outside
       `("host_preprocessed", "host_ready")`, including `"device_frontend"`. `validate()` (nested configs may be passed
       as mappings) requires positive `image_size`, `train_image_size`, and integer `val_resize_size`, ordered
       `crop_scale` in `(0, 1]` and ordered positive `crop_ratio`, `padding >= 0`, `num_repeats >= 1`, non-negative
       `mixup_alpha` / `cutmix_alpha`, `mix_prob`, `switch_prob`, and `random_erasing_prob` in `[0, 1]`,
       `label_smoothing` in `[0, 1)`, `num_classes >= 1`, and a 3-channel mean with positive std for any non-`None`
       `normalization_params` (which must be set when `normalize_image=True` with `normalization_mode="mean_std"`);
       nested configs require `RandAugmentConfig` `num_layers >= 0`, `magnitude` in `[0, 30]`, `prob_to_apply` in
       `[0, 1]`, `posterize_max_bits` in `[0, 7]`, and non-negative remaining constants, `TrivialAugmentConfig`
       non-negative constants, `ColorJitterConfig` / `PhotometricDistortionConfig` non-negative `brightness` /
       `contrast` / `saturation`, `hue` in `[0, 0.5]`, and `probability` in `[0, 1]`, and `EvalViewConfig`
       `resize_size >= 1` and `num_crops >= 1`.
     - Define `VisionDINOv2Spec(PipelineSpec)` with fields `global_crop_size: int = 224`, `local_crop_size: int = 96`,
       `n_global_crops: int = 2`, `n_local_crops: int = 8`, `global_crop_scale: tuple[float, float] = (0.32, 1.0)`,
       `local_crop_scale: tuple[float, float] = (0.05, 0.32)`, `interpolation: InterpolationMode = "bicubic"`,
       `color_jitter: ColorJitterConfig = ColorJitterConfig(0.4, 0.4, 0.2, 0.1, 0.8)`, `grayscale_prob: float = 0.2`,
       `global_blur_probs: tuple[float, ...] = (1.0, 0.1)`, `local_blur_prob: float = 0.5`,
       `global_solarize_probs: tuple[float, ...] = (0.0, 0.2)`, `local_solarize_prob: float = 0.0` (both global prob
       tuples must match `n_global_crops` in length, checked by `VisionDINOv2Spec.validate()` and by
       `build_dinov2_device_stage` for spec or keyword inputs, while a directly constructed `DINOv2PhotometricOp` checks
       them against the runtime global-crop axis and broadcasts a length-1 tuple to every global crop),
       `blur_sigma_range: tuple[float, float] = (0.1, 2.0)`, `normalize_image: bool = True`,
       `normalization_params: tuple[tuple[float, float, float], tuple[float, float, float]] = IMAGENET_NORM`, and
       `permute_image: bool = True` (emitting stacked `global_crops`, plus `local_crops` when `n_local_crops > 0`, in
       `"train"` and a single `"image"` tensor of size `global_crop_size` in `"eval"`). With `start_cutpoint=None`,
       `preprocess` runs `DecodeVisionImage` and the private `_DropKeysTransform(("label",))` (SSL batches carry no
       label); eval appends `EvalCropTransform(global_crop_size, val_resize_size="auto", interpolation)` (short side
       resized to `int(global_crop_size / 0.875)`, then center crop), train places `DINOv2MultiCropTransform` in
       `augment`, `num_repeats` is `1`, and the schemas omit `local_crops` when `n_local_crops == 0`. `validate()`
       requires positive crop sizes, `n_global_crops >= 1`, `n_local_crops >= 0`, ordered crop scales in `(0, 1]`,
       probabilities in `[0, 1]`, an ordered positive `blur_sigma_range`, positive normalization std, and a non-`None`
       `color_jitter`.
     - Implement `compile(mode, *, start_cutpoint=None, mixing_scope="per_device", data_shards=1)` supporting
       `"host_preprocessed"` and `"host_ready"` (importing `justdata.vision.device` lazily inside `compile()`), and
       `backend_versions()` (reporting installed `"pillow"` and `"opencv"` versions via import-free
       `importlib.metadata`, taking `"opencv"` from the first installed of `opencv-python-headless`, `opencv-python`,
       `opencv-contrib-python-headless`, and `opencv-contrib-python` and omitting a key whose distribution is absent).
       All four vision specs set `PipelinePlan.layout` to `"bchw"` when `permute_image=True`, else `"bhwc"`, and
       `specs.py` defines `resolve_eval_resize_size` (plus `_resolve_eval_view_resize_size`, both imported and
       re-exported by [`justdata.vision.host.crops`](../../src/justdata/vision/host/crops.py)). Export the public
       `Literal` aliases `CropType`, `PadMode`, `InterpolationMode`, `AugmentType`, `LabelMode`, `NormalizationMode`,
       `EvalViewMode`, and `OverflowPolicy`. `CropType`, `PadMode`, and `InterpolationMode` are defined in
       [`justdata.vision.host.geometry`](../../src/justdata/vision/host/geometry.py) and `OverflowPolicy` in
       [`justdata.vision.host.panoptic_targets`](../../src/justdata/vision/host/panoptic_targets.py) (both imported
       eagerly by `specs.py`, which also imports `_MAX_INT16_TARGETS` from `host.semantic_targets`), and `LabelMode`
       re-exports `justdata.core.protocols.LabelMixMode`. Host and device modules import these aliases instead of
       redefining them and derive their validation sets locally with `typing.get_args` (the public
       `crops.VALID_CROP_TYPES`, `VALID_PAD_MODES`, `VALID_INTERPOLATIONS`, and `VALID_EVAL_VIEW_MODES`, one private
       `_VALID_*` set per vision alias in `specs.py`, `geometry._VALID_{CROP_TYPES,PAD_MODES,INTERPOLATIONS}`,
       `panoptic_targets._OVERFLOW_POLICIES`, `device/mixing._VALID_LABEL_MODES`, inline `get_args(PadMode)` checks in
       the device normalize and photometric ops and in `host/filters._pad_4d`, an inline `get_args(NormalizationMode)`
       check in the device normalize op, and inline `get_args(MaskDtype)` checks in `DecodeVisionImage` and
       `HFVisionRecordSource`); `geometry._PAD_MODE_CODES` pins the persisted `image_pad_mode` integer codes
       (`CONSTANT=0`, `REFLECT=1`, `SYMMETRIC=2`). (`VisionSegmentationSpec` and `VisionPanopticSpec` are added in Slice
       3.)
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
       lazy via `bind_lazy_exports`. The `justdata.vision.host` package is bound eagerly, because `specs.py` imports
       `host.geometry`, `host.panoptic_targets`, and `host.semantic_targets`; its own `bind_lazy_exports` barrel keeps
       the Pillow/OpenCV leaf modules lazy, and the `"host"` entry in `vision`'s lazy submodules only matters if those
       imports go away.
     - Register all 16 Slice 2 built-in classification and SSL presets in `PRESET_REGISTRY` without importing
       `justdata.vision.device`: `_default`, `cifar`, `cifar100`, `imagenet_resnet`, `imagenet_a1`, `imagenet_a2`,
       `imagenet_a3`, `dinov2`, `wilds:camelyon17`, `wilds:fmow`, `wilds:iwildcam`, `wilds:rxrx1`,
       `wilds:camelyon17_strong`, `wilds:fmow_strong`, `wilds:iwildcam_strong`, and `wilds:rxrx1_strong`. Every
       classification preset keeps `num_classes=None` (callers set it before a mixing or smoothing train compile),
       `mix_prob=1.0`, `switch_prob=0.5`, `bce_target=False`, and `permute_image=True`: `_default` (224 px,
       `val_resize_size="auto"`, `random_resized`, bicubic,
       `RandAugmentConfig(num_layers=2, magnitude=9.0, cutout_const=40.0, translate_const=101.0)`, Mixup 0.8 / CutMix
       1.0, smoothing 0.1, erasing 0.25, `IMAGENET_NORM` `((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))`); `cifar` /
       `cifar100` (32 px, `val_resize_size=None`, `random_pad` with `padding=4` `CONSTANT`, bilinear,
       `trivial_augment_wide` with `TrivialAugmentConfig(wide=True)`, Mixup 0.8 / CutMix 1.0, smoothing 0.1, erasing
       0.25, and `((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))` /
       `((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))` normalization); `imagenet_resnet` (`_default` with
       `augment_type="color_jitter"`, `ra_config=None`, `ColorJitterConfig(0.4, 0.4, 0.4, 0.1, 1.0)`, and Mixup 0.2);
       `imagenet_a1` / `imagenet_a2` (224 px, `val_resize_size=None`, bicubic `random_resized`, RandAugment magnitude
       7.0 / 6.0 with `cutout_const=40.0, translate_const=101.0`, Mixup 0.2 / CutMix 1.0, smoothing 0.1, erasing 0.35 /
       0.25); `imagenet_a3` (`image_size=224`, `train_image_size=160`, `val_resize_size=236`, RandAugment magnitude 6.0
       with `cutout_const=40.0, translate_const=72.0`, Mixup 0.1 / CutMix 1.0, smoothing 0.1, no erasing); `dinov2` (the
       `VisionDINOv2Spec` defaults); and the WILDS presets (all `val_resize_size=None`, bilinear, no mixing, smoothing,
       or erasing unless stated): `wilds:camelyon17` / `wilds:fmow` / `wilds:iwildcam` (96 / 224 / 448 px,
       `crop_type="none"`, `augment_type="none"`, `IMAGENET_NORM`), `wilds:rxrx1` (256 px, `random_rot90_hflip`,
       `augment_type="none"`, `normalization_mode="per_image"` with `normalization_params=None`),
       `wilds:camelyon17_strong` (96 px, `random_rot90_hflip`, `ColorJitterConfig(0.2, 0.2, 0.2, 0.05, 1.0)`),
       `wilds:fmow_strong` / `wilds:iwildcam_strong` (224 / 448 px, `resize_random_hflip`, RandAugment magnitude 9.0
       with `cutout_const=40.0, translate_const=101.0` / `cutout_const=80.0, translate_const=203.0`), and
       `wilds:rxrx1_strong` (`wilds:rxrx1` plus `random_erasing_prob=0.25`).
     - Register 5 explicit exact-key aliases: `"cifar10" -> "cifar"`, `"imagenet" -> "_default"`,
       `"imagenette" -> "_default"`, `"stanford_dogs" -> "_default"`, and `"zenodo" -> "_default"`.
     - Register all 11 vision `DatasetInfo` records (`cifar10`, `cifar100`, `imagenet`, `imagenette`, `stanford_dogs`,
       `kitti_road`, `zenodo:`, `wilds:camelyon17`, `wilds:fmow`, `wilds:iwildcam`, `wilds:rxrx1`) in `DATASET_REGISTRY`
       (a caller-facing catalog that no library code path reads, since `load()` takes an explicit spec; each record's
       `default_preset` names a `PRESET_REGISTRY` key that `PipelineSpec.from_preset` resolves) and all 4 `RecordSource`
       URI loaders (`"hf:"`, `"zenodo:"`, `"wilds:"`, `"tfds:"`) in
       [`justdata.vision.datasets`](../../src/justdata/vision/datasets.py). Every vision `DatasetInfo` has
       `task_type="classification"` except `kitti_road` (`"segmentation"`, default preset `kitti_road`); the other
       default presets are `cifar` for `cifar10`, `cifar100` for `cifar100`, the same-named preset for each `wilds:`
       dataset, and `_default` for `imagenet`, `imagenette`, `stanford_dogs`, and `zenodo:`.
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
     `RecordSource` adapters (delegating PEP 562 `__getattr__`/`__dir__` to `bind_lazy_exports` over
     `_SUBMODULE_EXPORTS`—which raises `AttributeError` for unknown names and caches each resolved attribute in the
     module globals—in [`vision/host/__init__.py`](../../src/justdata/vision/host/__init__.py), deriving its 102-name
     `__all__` dynamically from `_SUBMODULE_EXPORTS`, and in
     [`vision/host/sources/__init__.py`](../../src/justdata/vision/host/sources/__init__.py), exporting
     `FilePairRecordSource`, `HFVisionRecordSource`, `TFDSRecordSource`, `WILDSVisionRecordSource`,
     `ZenodoImageFolderRecordSource`, `load_{huggingface,tfds,wilds,zenodo}_*_splits`, and `source_cache_dir`; the
     submodules' own `__all__` lists also export names the package does not re-export: the `Literal` aliases that
     `crops` imports from `specs.py` (`CropType`, `EvalViewMode`, `InterpolationMode`, `PadMode`) and that `geometry`
     defines (`CropType`, `InterpolationMode`, `PadMode`), `geometry.eval_resized_size`, `decode.MaskDtype`,
     `panoptic_targets.OverflowPolicy`, the `crops.VALID_*` validation sets, the underscored
     `decode._MAX_IMAGE_{BYTES,DIM,PIXELS}` budgets that the decode guards read at call time, `auto_augment._B` (the
     `30.0` top of the magnitude scale), and the `host.corruptions` package API).
   - **Proposed Changes:**
     - [`justdata.vision.host.decode`](../../src/justdata/vision/host/decode.py): Implement Pillow `uint8` decoding
       (`DecodeVisionImage`, `NormalizeVisionRecord`, `decode_rgb_{bytes,file,payload}`, `decode_mask_payload`,
       `MaskDtype = Literal["uint8", "uint16"]` (typing `DecodeVisionImage.mask_dtype` and the `mask_dtype` parameters
       of `HFVisionRecordSource` and `load_huggingface_vision_splits`, while `FilePairRecordSource` accepts any NumPy
       dtype spelling of `uint8` or `uint16` and normalizes it to `MaskDtype`), `normalize_rgb_array`,
       `validate_image_{bytes,dimensions,file}`) enforcing shared default `MAX_IMAGE_BYTES = 256 MiB` (encoded
       payloads), `MAX_IMAGE_DIM = 32_768`, and `MAX_IMAGE_PIXELS = 64_000_000` (every payload) guards across all vision
       sources, each replaceable per call through optional positive `max_bytes`, `max_dim`, and `max_pixels` keywords,
       plus canonical
       `decode_mask_png(contents: bytes | bytearray | memoryview, *, dtype=np.uint8, max_bytes=None, max_dim=None, max_pixels=None) -> np.ndarray`
       (returning `HW1` `uint8` or `uint16` after 16-byte PNG signature and single-channel 8-bit/16-bit grayscale IHDR
       validation). `decode_rgb_bytes` and `decode_rgb_file` check the byte cap (`len` or `stat`) before Pillow opens
       the header, then the dimension and pixel caps before `convert("RGB")`; `decode_mask_png` checks the byte cap, the
       16-byte signature + `IHDR` chunk tag and the exact IHDR bit-depth/colour-type bytes (8-bit grayscale for `uint8`,
       16-bit grayscale for `uint16`, so a 16-bit PNG decoded as `uint8` fails), the IHDR dimension caps, and then
       requires Pillow's size to equal the IHDR size and a 2D decoded array. Pillow `DecompressionBombError`,
       `UnidentifiedImageError`, and `OSError` become `ValueError` (`"... has an invalid image header."` or
       `"Mask PNG has an invalid image payload."`). `decode_rgb_payload` sends `bytes`/`bytearray`/`memoryview` to
       `decode_rgb_bytes`, `str`/`os.PathLike` to `decode_rgb_file`, a mapping to its non-null `bytes`, else its
       non-empty `path` (else `ValueError`), a PIL image (an object with `size` and `convert`) to the dimension caps and
       `convert("RGB")`, and anything else to `normalize_rgb_array`, which adds a channel axis to rank-2 input,
       transposes rank-3 input whose first axis is `<= 4` and last axis `> 4` from CHW to HWC, applies the dimension
       caps, repeats one channel to three, keeps the first three of four or more channels (rejecting two), returns
       `uint8` input without rescaling, multiplies floating input whose `nanmax` is `<= 1.0` by 255, and clips to
       `[0, 255]` before truncating to `uint8`. `decode_mask_payload` decodes bytes, paths (checking the byte cap from
       `stat` first), and `{bytes, path}` mappings through `decode_mask_png`, and accepts materialized `[H, W]` /
       `[H, W, 1]` bool or integer arrays whose values fit `dtype` (raising `ValueError` otherwise), applies the
       dimension caps, and returns them as `[H, W, 1]` in `dtype`. The frozen
       `DecodeVisionImage(image_key="image", mask_key=None, mask_dtype="uint8", max_bytes=None, max_dim=None, max_pixels=None)`
       decodes `image_key` and, when `mask_key` is set, the mask, leaving keys the sample lacks untouched;
       `NormalizeVisionRecord(image_key="image", max_bytes=None, max_dim=None, max_pixels=None)` behaves like
       `DecodeVisionImage` without a mask key, is exported and tested, and has no caller under `src/`.
     - [`justdata.vision.host.crops`](../../src/justdata/vision/host/crops.py) &
       [`justdata.vision.host.filters`](../../src/justdata/vision/host/filters.py): Implement all 7 `crop_type` modes,
       each emitting `(image_size, image_size)`: `none` (deterministic direct resize), `random_resized` (random resized
       crop then random horizontal flip), `random_resized_hvflip` (plus a random vertical flip), `random_pad` (pad by
       `padding` with `pad_mode`, direct-resizing first only when the padded image is smaller than the target, then a
       random crop and random horizontal flip), the identical `random_hflip` and `resize_random_hflip` (direct resize
       then random horizontal flip), and `random_rot90_hflip` (random multiple-of-90° rotation and random horizontal
       flip, then direct resize), `ClassificationCropTransform`, `EvalCropTransform`, `EvalViewTransform`,
       `eval_view_count`, `eval_view_descriptors`, `resolve_eval_resize_size` (re-exported from
       [`justdata.vision.specs`](../../src/justdata/vision/specs.py)), shared crop helpers `validate_crop_params` and
       `apply_paired_crop_uint8` (reused by `geometry.PairedSegmentationCropTransform`), the `uint8` crop primitives
       (`resize_rgb_uint8`, `resize_short_side_uint8`, `center_crop_uint8`, `sample_random_resized_crop_box`,
       `random_resized_crop_uint8`, `random_crop_with_pad_uint8`), `DINOv2MultiCropTransform` stacked
       `global_crops`/`local_crops` `uint8` extraction with record-addressed `PCG64` RNG (`ClassificationCropTransform`
       flips horizontally with `horizontal_flip_probability=0.5` in every random mode and, for `random_resized_hvflip`,
       vertically with `vertical_flip_probability=0.5`; `DINOv2MultiCropTransform` uses `crop_ratio=(0.75, 4.0 / 3.0)`,
       `horizontal_flip_probability=0.5`, and `drop_image=True`, which removes the source `image` key), and host
       OpenCV/NumPy 2D spatial filters (`gaussian_blur_hwc`, `gaussian_filter2d`, `gaussian_kernel_1d`, `correlate_hwc`,
       `depthwise_hwc`, `reflect_indices`, `reflect_pad_hwc`).
       `sample_random_resized_crop_box(height, width, rng, *, scale=(0.08, 1.0), ratio=(0.75, 4 / 3))` returns
       `(top, left, crop_h, crop_w)` from up to 10 attempts that each draw an area fraction from `U(scale)` and a
       log-uniform aspect ratio, round both sides, and keep the first box that fits (placing it with uniform `top` and
       `left`), falling back to the centred box that spans the image's full width or height with the image's aspect
       ratio clamped to `ratio`. `random_crop_with_pad_uint8` defaults to `padding=4, pad_mode="REFLECT"`
       (`ClassificationCropTransform` always passes its own `padding` and `pad_mode`), and `random_rot90_hflip` draws
       `k ~ U{0..3}` for a counter-clockwise `np.rot90`, then the flip, then resizes.
       `EvalCropTransform(image_size, val_resize_size="auto", interpolation="bilinear")` resizes the short side to the
       resolved size (`int(image_size / 0.875)` under `"auto"`) and centre-crops, resizes directly to
       `(image_size, image_size)` (distorting the aspect ratio) when `val_resize_size=None`, and rejects a resolved size
       below `image_size`.
       `EvalViewTransform.from_config(config, *, image_size, val_resize_size="auto", image_key="image", emit_view_metadata=True)`
       accepts an `EvalViewConfig` or a `dict` and uses the config's `resize_size` unless it is `None`.
       `eval_view_descriptors` returns one dict per view with keys `view_index`, `crop_index`, `crop_name`, `flip`,
       `mode`, `image_size`, `resize_size`, and `interpolation`, naming crops `center` for a single crop, `top_left`,
       `top_right`, `bottom_left`, `bottom_right`, `center` at `num_crops=5`, and `grid_{i}` otherwise, with the
       unflipped views first and their flipped copies after; other `multi_crop` counts place crops on one row (or
       column) when only the width (or height) exceeds the crop, else on a `ceil(sqrt(num_crops))`-column grid of
       rounded `linspace` offsets taken in row-major order. `view_metadata` holds `crop_box: int32[V, 4]` as
       `(y, x, h, w)` in resized-image pixels, `scale: float32[V]`, `flip: bool[V]`, and `view_index: int32[V]`.
       `DINOv2MultiCropTransform` keeps `crop_ratio=(0.75, 4 / 3)` and `horizontal_flip_probability=0.5` (the DINOv2
       spec does not pass them), draws a box and then a flip per crop with global crops before local crops, drops
       `image` (`drop_image=True`), and omits `local_crops` when `n_local_crops == 0`. `reflect_indices` builds
       reflect-101 gather indices, reflecting again past the axis length and repeating a single-pixel axis;
       `gaussian_kernel_1d(sigma)` returns a `float32` kernel of radius `ceil(3 * sigma)` summing to one, together with
       that radius, and rejects a non-positive sigma. `depthwise_hwc` correlates `float32` input in VALID mode without
       padding, so its output shrinks by the kernel size minus one, while `gaussian_blur_hwc` (where a zero sigma leaves
       that axis) reflect-101-pads each blurred axis by the kernel radius before the same VALID correlation and so keeps
       the spatial size; both run through `cv2.filter2D` (anchor `(0, 0)`, cropped to the valid extent). `correlate_hwc`
       reflect-101-pads by half the odd kernel size and correlates through `np.fft.rfft2`/`irfft2`, keeping the spatial
       size. `gaussian_filter2d(image, filter_shape=3, sigma=1.0, padding="REFLECT", constant_values=0)` accepts 2D, 3D,
       or 4D arrays, builds softmax-normalized Gaussian kernels over `filter_shape` taps, pads with `np.pad` `REFLECT`
       (reflect-101), `SYMMETRIC`, or `CONSTANT`, correlates through the same VALID `cv2.filter2D` path so the output
       keeps the input shape, computes non-floating input in `float32` and casts back to the input dtype, and fills the
       output with NaN before that cast when either sigma is zero, as v1.7.0's `justdata.vision.utils.gaussian_filter2d`
       does. `splat_points(points_yx, weights, size)` bilinearly splats weighted `(y, x)` points into a `float32[H, W]`
       grid and drops contributions that fall outside it.
     - [`justdata.vision.host.auto_augment`](../../src/justdata/vision/host/auto_augment.py) (permanently locked Stage 0
       RA/TA backend): Implement pure-Pillow (`PIL.Image`, `ImageEnhance`, `ImageOps`, zero OpenCV) `RandAugment`,
       `TrivialAugment`, `TrivialAugmentWide`, `apply_pil_op`, `apply_rand_augment`, and `apply_trivial_augment` over
       the canonical 14-op `RAND_AUGMENT_OPS` pool (`RAND_AUGMENT_SPATIAL_OPS` subset) on the 31-bin `0..30` scale in
       `[0, 255]` `uint8` space, compiled into `HostStage.augment` with record-addressed `PCG64` RNG. `RAND_AUGMENT_OPS`
       is, in order, `Identity`, `AutoContrast`, `Equalize`, `Rotate`, `Posterize`, `Solarize`, `Color`, `Contrast`,
       `Brightness`, `Sharpness`, `ShearX`, `ShearY`, `TranslateX`, `TranslateY`, and `RAND_AUGMENT_SPATIAL_OPS` holds
       its five spatial ops `Rotate`, `ShearX`, `ShearY`, `TranslateX`, `TranslateY`. `apply_pil_op` uses
       `frac = level / 30` (with `level` clipped to `[0, 30]`) and a sign of ±1: `Rotate` by `frac * rotate_max * sign`
       degrees, `ShearX`/`ShearY` with affine coefficient `frac * shear_max * sign`, and `TranslateX`/`TranslateY` by
       `frac * translate_const * sign` pixels (all `BILINEAR` with fill colour `(128, 128, 128)`), `Posterize` to
       `clip(8 - round(frac * posterize_max_bits), 1, 8)` bits, `Solarize` at threshold
       `clip(int(255 * (1 - frac)), 0, 255)`, and `Color`, `Contrast`, `Brightness`, and `Sharpness` with factor
       `1 + frac * enhance_max * sign`. The standard bounds are `rotate_max=30`, `shear_max=0.3`, `enhance_max=0.9`, and
       `posterize_max_bits=4`; `TrivialAugmentWide` uses `135`, `0.99`, `0.99`, `6`, and `translate_const=32`. Each
       RandAugment layer draws, in order, an op index over the pool left after `exclude_ops`, a uniform that skips the
       rest of the layer when `prob_to_apply` is set and the draw is `>= prob_to_apply`, a normal magnitude perturbation
       only when `magnitude_std > 0`, and a uniform sign (negative when `> 0.5`); TrivialAugment first draws
       `m ~ U{0..30}` and then runs one such layer. With `apply_to_mask=True` and `mask_key` present, an integer
       `[H, W]` or `[H, W, 1]` mask of the image's size follows only the spatial ops with `NEAREST` resampling (`uint8`
       and `int32` masks directly, other integer dtypes through `int32` and back) and fills vacated pixels with
       `mask_fill_value`, which must fit the mask dtype and falls back to `255` when `None`. `RandAugment` and
       `TrivialAugment` read `image_key="image"` and `mask_key="mask"`, and the host `TrivialAugment.wide` defaults to
       `False` (`TrivialAugmentWide` sets `True`), unlike `TrivialAugmentConfig.wide=True`.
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
       process to keep `torch` out of workers, failing with `FileNotFoundError`/`ValueError` on a missing image file,
       `metadata_array`, or required `y_array` for datasets exposing on-disk paths and decoding in-memory `uint8` arrays
       only for datasets exposing none).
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
       `SolarizeOp`, compiled by `build_dinov2_device_stage` into a single fused `DINOv2PhotometricOp` whose
       `solarize_threshold: float = 0.5` is a builder keyword, not a `VisionDINOv2Spec` field), then, when
       `normalize_image=True` (the default), `NormalizeImage` (`mean_std` or `per_image`, where `normalize_per_image`
       applies a `1 / sqrt(H * W)` std floor and maps constant images to `0.0`) (whose kernels `jax.vmap` over `V` for
       `multi_crop` / flipped eval views) and optional `PermuteNHWCToNCHW` (a plain `jnp.transpose` over any leading
       dimensions). Grayscale, contrast, and saturation use the BT.601 `_LUMA_WEIGHTS = (0.2989, 0.5870, 0.1140)` of
       TensorFlow's `rgb_to_grayscale`. `ColorJitterOp` draws one apply gate per image, then applies in fixed order
       multiplicative brightness, contrast, and saturation factors uniform in `[max(0, 1 - x), 1 + x]` and an HSV hue
       shift uniform in `[-hue, hue]` (each skipped at strength `0`), clipping to `[0, 1]` after every step.
       `PhotometricDistortionOp` (4D input only; defaults brightness `32 / 255`, contrast `0.5`, saturation `0.5`, hue
       `0.05`, `probability=0.5`) gates the four adjustments independently with `probability`, uses the same
       multiplicative factor ranges, applies brightness first and then contrast before or after saturation plus hue on a
       fair coin, and under `image_pad_mode="CONSTANT"` with a `source_valid_mask` restores `image_pad_value / 255.0` on
       `~source_valid_mask`, or the pre-distortion border pixels when `image_pad_value` is `None`. The 9-tap blur kernel
       is `softmax(-x² / (2σ²))` over `x = -4..4`; `σ == 0` (or a non-positive traced or array `σ`) gives the identity
       Dirac kernel, while a `bool`, negative, or non-finite Python-number `σ` raises `ValueError` (4D input converts
       `σ` to an array first, so a negative scalar there yields the identity); the functional
       `gaussian_blur_9x9(image, sigma, *, padding="REFLECT", constant_values=0.0)` takes `[H, W]`, `[H, W, C]`, or
       `[B, H, W, C]` input (scalar `sigma`, or `[B]` for 4D input) and `REFLECT`, `SYMMETRIC`, or `CONSTANT` padding;
       `GaussianBlur9x9Op` (defaults `sigma_range=(0.1, 2.0)`, `probability=0.5`, `padding="REFLECT"`) draws σ uniformly
       in `sigma_range`, and DINOv2 crops always blur with `REFLECT`. `solarize_image` inverts (`1 - x`) pixels
       `>= threshold`; `SolarizeOp` defaults to `threshold=0.5`, `probability=0.2` and `RandomGrayscaleOp` to
       `probability=0.2`. Stochastic device ops resolve their key through `justdata.jax.prng.resolve_sample_keys`: a
       scalar typed key or a raw `(2,)` key array splits into `B` per-sample keys, a typed `Key[B]` or a raw `(B, 2)`
       key array passes through, and any other shape raises `ValueError`. `ColorJitterOp`, `RandomGrayscaleOp`,
       `SolarizeOp`, and `GaussianBlur9x9Op` accept 4D `[B, H, W, 3]` or 5D `[B, V, H, W, 3]` input, splitting each
       sample key into `V` per-view keys for 5D input; when several of an op's `keys` are present (also in
       `PhotometricDistortionOp`), each image key's position among the present keys is folded into the sample keys with
       `jax.random.fold_in`, while a single present key uses them unchanged. `DINOv2PhotometricOp` splits each sample
       key into a global and a local key, then each of those into one key per crop. Constructors validate eagerly with
       `ValueError`: photometric strengths are finite and non-negative with `hue <= 0.5`, probabilities are finite in
       `[0, 1]`, `SolarizeOp.threshold` and `solarize_threshold` lie in `[0, 1]`, `sigma_range` is an ordered
       non-negative pair, `RandomErasingOp` `scale` and `ratio` satisfy `0 < lo <= hi` with a finite `replace`, and
       `NormalizeImage` `mean` / `std` (both required for `mean_std`) are non-empty, finite, equal-length sequences with
       strictly positive `std`; `image_pad_value` must be `None`, a number, or a non-empty non-string sequence of
       numbers, each finite in `[0, 255]` (`TypeError` when it is none of these types, `ValueError` for a `bool`, an
       empty sequence, a non-numeric or `bool` entry, or a non-finite or out-of-range value). `scale_uint8_to_float32`
       (when it restores a `CONSTANT` pad value) and `adjust_contrast` (also inside `PhotometricDistortionOp`) raise
       `ValueError` when `source_valid_mask` does not match the image's spatial shape.
     - [`justdata.vision.device.mixing`](../../src/justdata/vision/device/mixing.py) &
       [`justdata.vision.device.pipelines`](../../src/justdata/vision/device/pipelines.py): Implement `RandomErasingOp`
       (`random_erasing_batch`, porting v1.7.0 `random_erasing` over 4D NHWC or NCHW batches only: per sample, one
       attempt gated by `prob` (default `0.25`) draws an area fraction uniform in `scale` (default `(0.02, 0.33)`) and
       an aspect ratio uniform, not log-uniform, in `ratio` (default `(0.3, 3.3)`), rounds `sqrt(area * ratio)` and
       `sqrt(area / ratio)` to a box height and width clipped to `[1, H]` and `[1, W]`, places the box uniformly, and
       fills it with the constant `replace` (default `0.0`), leaving `padding_mask == False` rows untouched),
       `[D, B_local]` `padding_mask`-aware `MixupCutMixOp` (per shard: one `mix_prob` apply gate and, when both alphas
       are positive, one `switch_prob` CutMix-versus-Mixup switch, with per-sample `sample_beta` lambdas; CutMix spans
       `cut_h // 2` and `cut_w // 2` around a uniform center, where `cut_h = int(sqrt(1 - lam) * H)` and
       `cut_w = int(sqrt(1 - lam) * W)`, clips the box to the image, and re-derives each label weight as
       `1 - box_area / (H * W)`; `bce_target=True` blends labels with `jnp.maximum` instead of the lambda average;
       labels become dense `float32` before mixing, with `label_smoothing` applied only under `"single_label"` and
       ignored for `"multi_label"` / `"event_frames"` as in v1.7.0, and `"single_label"` without `num_classes` raises
       `ValueError` at construction; padded rows of sparse labels become zeros, padded rows of labels already in the
       prepared shape and dtype (dense `float32`) keep their raw values even under smoothing, and other padded rows keep
       the converted values; `PrepareLabelsOp` shares this conversion without forcing dense labels, so it zeroes padded
       rows only when it converts sparse labels and casts `"multi_label"` / `"event_frames"` labels to `float32` only
       when `one_hot_labels`, `bce_target`, or a floating dtype calls for it; using fixed-step Marsaglia-Tsang
       `sample_beta` and `smooth_labels` imported internally from
       [`justdata.jax.mixing`](../../src/justdata/jax/mixing.py), supporting `bce_target` and `label_mode` in
       `("single_label", "multi_label", "event_frames")`), `PrepareLabelsOp` (used by
       `build_classification_device_stage` when mixing is inactive and `one_hot_labels`, `keep_hard_label_in_metadata`,
       or, when augmentation applies, positive `label_smoothing` or `bce_target` is set; it and `MixupCutMixOp` record
       `metadata["hard_label"]` for sparse integer `"single_label"` labels when `keep_hard_label_in_metadata=True`), and
       the 4 `build_*_device_stage` builders (`build_classification_device_stage`, `build_dinov2_device_stage`, plus
       `build_segmentation_device_stage` and `build_panoptic_device_stage` in Slice 3). Each builder takes a duck-typed
       `spec: Any = None`, keyword-only `mode`, and per-field keyword overrides defaulting to a private `_UNSET`
       sentinel (the classification builder's `mixing_scope` and `data_shards` take plain defaults), resolving each spec
       field as the explicit keyword, else the `spec` attribute, else a builder default
       (`build_segmentation_device_stage` defaults `emit_semantic_targets` to the resolved `recorded_geometry` when
       neither supplies it). `NormalizeImage` runs `mean_std` with `normalization_params` (default `IMAGENET_NORM`;
       `None` with `normalize_image=True` raises `ValueError`) in every builder, except that the classification builder
       also honors `normalization_mode="per_image"`; the DINOv2 and dense builders are `mean_std` only. The
       classification builder appends `RandomErasingOp` after normalization and the optional permute, with
       `channels_first=permute_image`. The dense builders take `image_pad_mode` / `image_pad_value` from `geometry`
       (segmentation only when `recorded_geometry=True`) unless overridden, else `"CONSTANT"` / `None`.
       `build_segmentation_device_stage` raises `ValueError` for `photometric` or `color_jitter` when
       `recorded_geometry=False` and appends `ExpandTargetIndexMapOp` only when both `recorded_geometry` and
       `emit_semantic_targets` hold, with `max_targets` from its explicit keyword, else `len(geometry.class_values)`;
       `build_panoptic_device_stage` appends it when `emit_panoptic_targets` (default `True`) holds, with capacity
       `max_targets`, else `max_segments` (mirroring `VisionPanopticSpec.effective_max_targets`); both raise
       `ValueError` when no positive capacity resolves.
1. **Slice 2 Tests**
   - **`[Create]`:** [`tests/test_vision_host_auto_augment.py`](../../tests/test_vision_host_auto_augment.py)
     (validating pure-Pillow multi-layer `[0, 255]` RA/TA semantics, nearest-neighbor mask sync for non-recorded
     segmentation, and seeded distributional bounds on RA/TA outputs (no v1.7.0 reference comparison), plus host decode
     header guards and 8/16-bit PNG mask decoding, all 7 crop modes, eval views, DINOv2 multi-crop, host filters, and
     the `WorkerIsolationAuditTransform` / `NoopHostDeviceTransform` helpers that the WILDS and Zenodo source tests
     import; recorded-geometry/panoptic sample-level rejection is tested in
     [`tests/test_dense_geometry.py`](../../tests/test_dense_geometry.py) and spec-level rejection in
     [`tests/test_segmentation.py`](../../tests/test_segmentation.py)) and
     [`tests/test_vision_hf_sources.py`](../../tests/test_vision_hf_sources.py) (verifying `HFVisionRecordSource`
     `Image(decode=False)` casting and auto-detected mask columns; `[hf]`-only lazy import isolation is tested in
     [`tests/test_source_cache_paths.py`](../../tests/test_source_cache_paths.py) and
     [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py)).
   - **`[Modify]`:** [`tests/augmentation_harness.py`](../../tests/augmentation_harness.py) (bit-exact
     `v2_trees_all_equal` plus same-seed and different-seed assertions for `HostTransform`s under `PCG64` and
     `DeviceStage`s under JAX keys),
     [`tests/test_augmentation_seed_harness.py`](../../tests/test_augmentation_seed_harness.py) (applying them to host
     `RandAugment`, `TrivialAugment`, `TrivialAugmentWide`, random-resized crops, and DINOv2 multi-crop and to device
     `ColorJitterOp`, `RandomErasingOp`, Mixup, CutMix, and DINOv2 photometrics),
     [`tests/test_classification.py`](../../tests/test_classification.py) (`VisionClassificationSpec` and
     `VisionDINOv2Spec` train/eval runs through `load()`: `EvalViewConfig` views and metadata, repeated augmentation
     disabled in eval, `wilds:rxrx1` per-image normalization, zero DINOv2 local crops, multi-label and `event_frames`
     labels with partial eval batches, `backend_versions`, rejection of a conflicting `trivial_augment_wide` flag, and
     `keep_hard_label_in_metadata` under mixing and smoothing),
     [`tests/test_gaussian_filter.py`](../../tests/test_gaussian_filter.py) (retargeted onto
     [`justdata.vision.host.filters`](../../src/justdata/vision/host/filters.py) and
     [`justdata.vision.device.photometric`](../../src/justdata/vision/device/photometric.py)),
     [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py) (covering the vision host package and eager
     `vision/{specs,presets,datasets}.py` modules), [`tests/test_pipelines.py`](../../tests/test_pipelines.py) (RA/TA
     compiled into `HostStage.augment` and photometrics into `DeviceStage`, all seven `crop_type` modes,
     `host_preprocessed`/`host_ready` caching, `num_workers=0` vs. `2` seeded determinism, and the vision dataset
     registry with a subprocess import-firewall check),
     [`tests/test_source_cache_paths.py`](../../tests/test_source_cache_paths.py) (`source_cache_dir` default and
     explicit roots, the TFDS namespaced cache dir and `tfds.data_source()` wrapping, lazy import isolation of
     `sources/hf.py`, forced `Image(decode=False)` with header guards and Arrow fingerprints on `HFVisionRecordSource`,
     RGB mask PNG rejection, and `FilePairRecordSource` decode guards),
     [`tests/test_stages.py`](../../tests/test_stages.py) (`DecodeVisionImage` layout and channel normalization,
     `EvalViewConfig` serialization, view counts, shapes, and metadata, and device normalize/permute on 4D and 5D
     batches), [`tests/test_transforms.py`](../../tests/test_transforms.py) (`ScaleUint8ToFloat32` including exact
     `CONSTANT` pad restoration, `mean_std`/`per_image` normalization and parameter validation, NHWC-to-NCHW permutes,
     RGB/HSV round-trips and pointwise photometric parity, `ColorJitterOp`, grayscale, solarize,
     `PhotometricDistortionOp`, DINOv2 photometric asymmetry, and Pillow short-side resize, center/eval crops, and
     eval-view transforms), [`tests/test_vision_mixing.py`](../../tests/test_vision_mixing.py) (`RandomErasingOp`, label
     preparation and smoothing, and `MixupCutMixOp` layout, CutMix area, multi-label, `padding_mask` partner, and
     `hard_label` contracts, plus a compiled-HLO zero-collective check of the train classification `DeviceStage`
     (`RandomErasingOp` + `per_device` `MixupCutMixOp`) on a 1D `D=4` mesh and of a BCE-target stage on a 2D
     `(dp=2, mp=2)` mesh, re-running itself in a 4-device CPU subprocess when fewer than 4 devices are live),
     [`tests/test_vision_preset_contracts.py`](../../tests/test_vision_preset_contracts.py) (pinning the `preset_hash()`
     of all 20 built-in vision presets and asserting that the presets a fresh interpreter registers on
     `import justdata.vision` are exactly the pinned set),
     [`tests/test_vision_wilds_sources.py`](../../tests/test_vision_wilds_sources.py) (WILDS option parsing, metadata
     validation and fMoW field and timestamp rules, unlabeled and modality guards, WILDS registry and preset contracts,
     decode guards on path-backed datasets, and spawned-worker isolation including `numeric_only` vs. full metadata),
     [`tests/test_vision_zenodo_sources.py`](../../tests/test_vision_zenodo_sources.py) (record-ID, filename, and
     HTTPS-origin checks, metadata validation before cache writes, streamed atomic downloads leaving no partial files on
     failure or timeout, zip/tar unsafe-path, link, duplicate, and size-budget rejection, cache-space preflight,
     serialized cache preparation, shared decode header guards, and Grain worker execution).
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
         `max_segments: int = 128`, `max_targets: int | None = None`, `overflow_policy: OverflowPolicy = "error"`
         (`OverflowPolicy`: `"error"`, `"exclude_supervision"`, `"merge_by_category"`),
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
         `emit_semantic_targets` defaults to `True`, non-recorded callers must pass `emit_semantic_targets=False`);
         every non-`None` `eval_canvas` must be a pair of positive ints divisible by `geometry.patch_size`
         (recorded-geometry segmentation and panoptic specs) or by `patch_size` when `patch_align=True` (non-recorded
         segmentation); `VisionPanopticSpec` requires non-empty unique `class_values` in `[0, 2**31 - 1]`, unique
         `thing_class_values` that are a subset of `class_values`, `void_value` in `[0, 2**63 - 1]`, and `max_segments`
         (and `max_targets` when set) in `[1, _MAX_INT16_TARGETS]`; and `VisionSegmentationSpec.compile()` with
         `recorded_geometry=True` raises `ValueError` when `geometry.class_values` is empty.
       - With `start_cutpoint=None`, the dense `HostStage.preprocess` starts with `DecodeVisionImage` and
         `ValidateDenseSample` / `ValidatePanopticSample` (non-recorded segmentation: `DecodeVisionImage` only).
         Recorded geometry places `DenseGeometryTransform` / `PanopticGeometryTransform` (always
         `fixed_eval_canvas=True`) and the optional `SemanticTargetsTransform` /
         `PanopticTargetsTransform(max_segments=effective_max_targets)` in `preprocess` for eval (only when
         `start_cutpoint=None`) and in `augment` for train. Non-recorded eval uses
         `PairedSegmentationEvalTransform(..., interpolation="bicubic" if patch_align else "bilinear")`; non-recorded
         train builds `PairedSegmentationCropTransform(image_size, crop_type, mask_fill_value)` with its remaining
         defaults (`crop_scale=(0.08, 1.0)`, `crop_ratio=(0.75, 4.0 / 3.0)`, `padding=4`, `pad_mode="REFLECT"`, bicubic,
         flip probabilities `0.5`), placed in `preprocess` when deterministic (`crop_type="none"`) and otherwise in
         `augment` ahead of mask-synced RA/TA. `VisionPanopticSpec.effective_max_targets` is `max_targets`, or
         `max_segments` when `max_targets` is `None`, and sizes the target tables, while `max_segments` sizes the
         `segments` table; panoptic host and device schemas carry `panoptic_mask: int64[B, H, W]` and a six-key
         `segments` sub-schema (`segment_ids: int64`, `category_ids: int32`, `is_crowd: bool`, `valid_mask: bool`, and
         `area: int32` as `[B, max_segments]`, plus `bbox: int32[B, max_segments, 4]`). The recorded `geometry`
         sub-schema types `version`, `patch_size`, `image_interpolation`, `mask_interpolation`, `alignment`, and
         `image_pad_mode` as `int32`, the size vectors as `int32[2]`, `crop_box` and both paddings as `int32[4]`,
         `horizontal_flip`, `is_training`, and `image_antialias` as `bool`, `image_pad_value` as `float32[3]`,
         `mask_fill_value` as `int32` (semantic) or `int64` (panoptic), and `class_values` as `int32[len(class_values)]`
         (semantic) or `int32[0]` (panoptic).
     - [`justdata.vision.presets`](../../src/justdata/vision/presets.py) &
       [`justdata.vision.__init__`](../../src/justdata/vision/__init__.py): Register the 4 built-in dense segmentation
       presets (`kitti_road`, `segmentation_a1`, `segmentation_a2`, `segmentation_a3`) in `PRESET_REGISTRY`
       (`kitti_road`: `recorded_geometry=False`, 224 px, `random_resized`, mask-synced `rand_augment` with
       `RandAugmentConfig()`, `emit_semantic_targets=False`, `mask_fill_value=255`, `patch_align=False`;
       `segmentation_a3` / `a2` / `a1`: `recorded_geometry=True` with `DenseGeometryConfig` defaults except
       `train_resize_range=None` and `train_scale_range=(0.8, 1.25)` / `(0.5, 2.0)` / `(0.1, 2.0)`, `photometric=None`
       on `segmentation_a3` and `PhotometricDistortionConfig()` defaults on `a2` / `a1`, and
       `emit_semantic_targets=True`; all four use `IMAGENET_NORM` and `permute_image=True`) and lazily re-export
       `load_bucketed_eval` in [`justdata.vision.__init__`](../../src/justdata/vision/__init__.py).
     - [`justdata.vision.pipelines`](../../src/justdata/vision/pipelines.py): Add fully typed **17-parameter**
       `load_dense_from_files(...) -> PipelineBundle` (using `TYPE_CHECKING` imports to preserve host firewall
       isolation, accepting either `DenseGeometryConfig` or a `VisionSegmentationSpec` with `recorded_geometry=True` and
       a set `geometry` (both inputs need a non-empty `geometry.class_values`, else `ValueError`; a spec is used as-is
       apart from `eval_canvas`, so the `photometric`, `color_jitter`, `emit_semantic_targets`, `keep_original_mask`,
       `normalize_image`, `normalization_params`, and `permute_image` keywords apply only to `DenseGeometryConfig`
       inputs), defaulting `emit_semantic_targets=False`, with a `seeds`-bound direct-bundle path recording
       `record_seeds_sha256` that rejects `cache`) wrapping `justdata.vision.host.geometry.dense_views_from_files`. With
       `seeds=None`, `load_dense_from_files` keeps only the `FilePairRecordSource` from `dense_views_from_files`
       (discarding the returned transform) and calls `load(source, None, spec, ...)`, so the spec's own compiled host
       stage runs; with `seeds`, it builds a plan with
       `HostStage(preprocess=(ValidateDenseSample, the seeded DenseGeometryTransform, optional SemanticTargetsTransform), augment=())`,
       host and device schemas from `spec.compile("train")` (training-crop shapes), and the device stage of the train or
       eval compile per `loader_options.mode`, then assembles the `PipelineBundle` and `ExecutedConfig` directly. Both
       paths default `loader_options` to `LoaderOptions(global_batch_size=1, mode="eval", num_workers=0)` and
       `mask_dtype=None` to `np.uint8`.
     - [`justdata.vision.minic`](../../src/justdata/vision/minic.py) &
       [`justdata.corruptions`](../../src/justdata/corruptions.py) (vision branch): Implement frozen
       `CorruptedVisionSpec(base_spec, corruption_name, corruption_version, corruption_identity, severity, corruption_domain="image")`
       (with `to_dict`/`from_dict` serialization),
       `create_minic_datasets(source, split, spec: PipelineSpec, *, corruption_types: str | Sequence[str], severity: int = 3, loader_options: LoaderOptions, corruption_versions: Mapping[str, str] | None = None, data_dir: str | os.PathLike[str] | None = None, topology: TopologySpec | None = None, cache: CachePolicy | None = None, sidecar: MetadataSidecar | None = None, pre_filter: MetadataFilter | None = None) -> PipelineBundle | list[PipelineBundle]`
       (returning a single `PipelineBundle` for `str` and `list[PipelineBundle]` for sequences, bumping the default
       Mini-C versions in `_MINIC_VERSIONS` ([`registry.py`](../../src/justdata/vision/host/corruptions/registry.py),
       imported by `justdata.vision.minic` as `_LEGACY_MINIC_VERSIONS`) to
       `{"blur": "2.0.0", "digital": "2.0.0", "noise": "2.0.0", "weather": "2.0.0"}`) and the `modality="vision"` branch
       of `create_corruption_datasets(modality: Modality, *args, **kwargs) -> PipelineBundle | list[PipelineBundle]`,
       which forwards its arguments unchanged to `create_minic_datasets` (`"vision"`) or
       `create_audio_corruption_datasets` (`"acoustic"`) and raises `ValueError` for any other modality; its two typed
       `@overload`s repeat the `create_minic_datasets` parameters plus `**kwargs` and split the return type by
       `corruption_types` (`str` -> `PipelineBundle`, `Sequence[str]` -> `list[PipelineBundle]`), and each builder
       defaults `severity` to `3`.
     - `create_minic_datasets` accepts any registered vision corruption name and resolves each version from
       `corruption_versions[name]` (checked with `get_corruption_descriptor`), then `_LEGACY_MINIC_VERSIONS` (an alias
       of `justdata.vision.host.corruptions.registry._MINIC_VERSIONS` listed in `minic.__all__`), then the single
       registered version (`ValueError` when the name is unknown or has several versions); it raises `TypeError` for a
       non-`PipelineSpec` `spec`, a non-`LoaderOptions` `loader_options`, or a non-`int` `severity`, raises `ValueError`
       unless `severity` is in every resolved descriptor's `severity_values`, and always wraps with
       `corruption_domain="image"`, passing one corruption-independent base cache to every per-corruption `load()`
       through `justdata.core.cache._corruption_base_cache`, which resolves `cache.cutpoint="auto"` to
       `"host_preprocessed"` (the cutpoint upstream of the prepended corruption, so every corruption and severity shares
       one fingerprint) and raises `ValueError` for an explicit `"host_ready"` or `"device_frontend"`.
       `CorruptedVisionSpec` inherits `justdata.core.specs._WrappedPipelineSpecMixin` for `to_dict()`, `from_dict()`,
       and `backend_versions()` delegation: `validate()` requires a `PipelineSpec` `base_spec`, non-empty
       `corruption_name`, `corruption_version`, `corruption_identity`, and `corruption_domain` strings, and an `int`
       `severity`; `to_dict()` adds a module-qualified `base_spec_type`, which `from_dict()` requires for a mapping
       `base_spec` and resolves via `resolve_pipeline_spec_class` only to an already-imported `PipelineSpec` subclass or
       an importable `justdata.`-prefixed class (`ValueError` otherwise, `TypeError` when the name is not a
       `PipelineSpec` subclass or a given spec instance has another type). `CorruptedVisionSpec.compile()` compiles
       `base_spec` with the same arguments, prepends `VisionCorruptionTransform(name, version, severity, domain)` to
       `HostStage.augment` (keeping the base host stage at `start_cutpoint="host_ready"`), merges
       `corruption_view_descriptor(...)` into every base view descriptor (or emits it alone), and reuses the base device
       stage, schemas, `num_repeats`, cutpoints, and layout; `backend_versions()` delegates to `base_spec`.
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
       `center_dense_crop`, `validate_dense_sample`, `eval_resized_size` (also imported by
       [`justdata.vision.eval_buckets`](../../src/justdata/vision/eval_buckets.py)), `resolve_eval_canvas`, and
       `train_input_size` (the patch-aligned square training crop size for a `DenseGeometryConfig` or
       `PanopticGeometryConfig`; eval sizes come from `resolve_eval_canvas`), and PEP 562 lazy re-export of
       `decode_mask_png` from [`justdata.vision.host.decode`](../../src/justdata/vision/host/decode.py). Implement
       `dense_views_from_files(image_paths, config: DenseGeometryConfig, *, mask_paths=None, mask_dtype=np.uint8, seeds=None, eval_canvas=None, fixed_eval_canvas=False) -> tuple[FilePairRecordSource, DenseGeometryTransform]`
       and OpenCV `cv2.INTER_LINEAR` `restore_dense_scores(..., *, from_model_input=False)` /
       `restore_dense_predictions(..., *, from_model_input=False)` (chunked at `_CV2_MAX_CHANNELS = 512`). Implement
       `read_original_mask(source: RecordSource, index: int, *, key: str = "mask") -> np.ndarray`: raise `KeyError` for
       a missing `key` and `TypeError` for bool or non-integer ndarrays or nested lists; return materialized integer
       `[H, W]` / `[H, W, 1]` ndarrays (or nested lists) as 2D arrays with their dtype kept, `"mask"` PIL images in
       grayscale `L` / `I;16` / `I;16B` / `I;16L` / `I` mode as arrays, and `"panoptic_mask"` PIL images in any 2D
       integer mode (`P` included) as `int64` arrays, raising `ValueError` for any other PIL mode; decode a
       `"panoptic_mask"` given as a `uint8[H, W, 3]` array or RGB/RGBA PIL image via `decode_panoptic_rgb`; for
       unmaterialized PNG bytes, paths, or HF `{bytes, path}` mappings, read the IHDR bit depth and colour type itself
       and call `decode_mask_png` with an explicit `dtype` (`np.uint8` for 8-bit, `np.uint16` for 16-bit grayscale),
       squeezing `HW1 -> HW` (cast to `int64` for `"panoptic_mask"`), or decode an 8-bit RGB/RGBA `"panoptic_mask"` via
       `decode_rgb_bytes` + `decode_panoptic_rgb` (`R + 256*G + 65536*B -> int64[H, W]`); any other PNG layout raises
       `ValueError`.
     - [`justdata.vision.host.geometry`](../../src/justdata/vision/host/geometry.py) sampling and replay:
       `sample_dense_geometry(original_size, config, *, is_training, seed=None, rng=None, eval_canvas=None)` (requiring
       non-empty `class_values` and a positive integer `[2]` `original_size`; training takes exactly one of `seed` (an
       `int` or integer `[2]` array, normalized so equal `int32` and `int64` values match, or a `np.random.Generator`)
       and `rng`) and
       `sample_panoptic_geometry(original_size, config, *, void_value, is_training, seed=None, rng=None, eval_canvas=None)`
       (delegating to the dense sampler, then setting `mask_fill_value=int64(void_value)` and an empty `class_values`)
       always emit `version=2`. Training draws, in order, the scale (an inclusive integer shorter-side target from
       `train_resize_range` with `scale = target / min(H, W)`, or a uniform factor from `train_scale_range` times the
       fit scale `min(train_crop_size / H, train_crop_size / W)`; `validate()` requires exactly one of the two ranges),
       the crop `top`, the crop `left` (each uniform over the valid origins of the pre-padded frame), and the flip
       (`random() < horizontal_flip_probability`); it resizes with round-half-up `max(1, floor(size * scale + 0.5))`,
       pre-pads bottom/right up to `train_crop_size`, crops a `train_crop_size` square, and post-pads bottom/right to
       the patch multiple. Evaluation uses `scale = eval_long_side / max(H, W)`, capped by the canvas fit
       `min(canvas_h / H, canvas_w / W)` when a canvas is set and by `1.0` unless `eval_upscale`, clamps the resized
       size to the canvas, keeps the whole frame (no pre-padding, crop origin `(0, 0)`, no flip), and post-pads
       bottom/right to the canvas, or to the patch multiple without one. Records store
       `crop_box = [top, left, height, width]`, `pre_padding` and `post_padding` as `int32[4]`
       `[top, bottom, left, right]` (samplers fill only bottom/right), the fixed codes `image_interpolation=1`
       (bilinear), `mask_interpolation=0` (nearest), and `alignment=1` (half-pixel centers), `image_pad_value` as
       `float32[3]`, and `mask_fill_value` as `int32` (semantic `ignore_value`) or `int64` (panoptic `void_value`).
       Replay first checks the record (`ValueError` unless `version` is a scalar `1` or `2`, the three codes match, the
       `[2]` size vectors are positive, `crop_box` and both paddings are non-negative `[4]` vectors with a positive crop
       height and width, `patch_size > 0`, `image_pad_mode` is in `{0, 1, 2}`, the crop lies inside the pre-padded
       resized frame, `model_input_size` equals the crop size plus `post_padding`, and
       `grid_size * patch_size == model_input_size`), then runs resample, pre-pad, crop, flip, post-pad. On each axis
       where a `version=2` crop lies inside the resized frame it resamples only the crop window (dropping that axis's
       pre-padding and crop offset); `version=1` records always resample the whole resized frame. Images pad with
       `image_pad_mode`, while categorical maps use nearest sampling `min(floor((i + 0.5) * src / dst), src - 1)` and
       constant fills. Both replay functions also replay an optional boolean `annotation_valid_mask` (narrowing
       `pixel_valid_mask`) and extra integer or boolean `HW`/`HW1` maps named in `categorical_fields` (`{name: fill}`
       with a dtype-compatible fill; keys that replay handles itself, such as `mask`, are rejected), which
       `DenseGeometryTransform` and `PanopticGeometryTransform` take as a tuple of `(name, fill)` pairs.
       `DenseGeometryTransform.record_seeds` (set by `dense_views_from_files(seeds=...)`) makes a training transform
       deterministic (`is_stochastic=False`) by seeding a `PCG64` from `record_seeds[i]`, where `i` is
       `metadata["example_id"]` or else `global_record_index`; both transforms expose `resolved_eval_canvas`
       (`resolve_eval_canvas(config, eval_canvas)` when `fixed_eval_canvas`, else `eval_canvas` or `config.eval_canvas`)
       and `output_size` (`train_input_size(config)` in training, else `resolved_eval_canvas`).
       `ValidateDenseSample(keep_original_mask=True)` copies `mask` and `annotation_valid_mask` to `original_mask` and
       `original_annotation_valid_mask`, and `ValidatePanopticSample(keep_original_annotations=True)` copies
       `panoptic_mask`, `segments`, and `annotation_valid_mask` to `original_panoptic_mask`, `original_segments`, and
       `original_annotation_valid_mask`.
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
       constants `AUXILIARY_INPUTS`, `INTERPOLATION_RULES`, `SPATIAL_SCALE_POLICIES`, and `EPISODE_SEED_SALT`, the
       operator-authoring helpers `draw_seed`, `rng_from_seed`, `unit_image`, `severity_row_parameters`, `select_mode`,
       and `render_unit_image`, and the registry type aliases `PlainValue`, `SeverityParameters`, `SeedKey`, `SeedLike`,
       and `CorruptionFn`, all listed in `registry.__all__` but not re-exported by `corruptions/__init__.py`; operator
       functions whose names differ from their registered names (`blur` -> `blur.defocus_blur`, `digital` ->
       `digital.pixelate`, `noise` -> `noise.gaussian_noise`, `weather` -> `weather.snow`, while
       `white_balance_warm`/`white_balance_cool` both register the private `exposure._white_balance`, which the public
       `exposure.white_balance_warm` and `exposure.white_balance_cool` names alias) and public kernels
       `motion.motion_kernel`, `atmosphere.estimate_airlight`, `atmosphere.plasma_field`, and the descriptor factory
       `_conditions.photometric_condition` (returning the `CorruptionDescriptor` shared by the continuous-strength
       photometric conditions in atmosphere, exposure, lens, motion, precipitation, and water);
       `corruptions/__init__.py` additionally re-exports `stable_int64_hash`, `Horizon`, and the 11 operator submodules
       `atmosphere`, `blur`, `digital`, `exposure`, `lens`, `motion`, `noise`, `precipitation`, `standard`, `water`, and
       `weather`) from the v1.7.0 TensorFlow modules to NumPy, OpenCV, and Pillow; `VisionCorruptionTransform`,
       `VisionCorruptionStackTransform`, `RegisteredVisionCorruption`, `corruption_view_descriptor`, `rng_from_seed`,
       `SeedKey`, and `SeedLike` do not exist at v1.7.0, and operators take `SeedKey` integer tuples (public entry
       points accept any `SeedLike`) instead of v1.7.0's int32 shape-`[2]` `tf.Tensor` stateless seeds. Each operator
       module also defines its severity tables, frozen calibration constants (for example `GLITTER_*`, `DROPLET_*`,
       `RAIN_*`, `BLACKBODY_*`, `JPEG_QUALITY`, `DEFOCUS_ALIAS`, and `SNOW_PARAMS`), and `*_DESCRIPTOR` constants as
       public module constants (`blur`, `digital`, `noise`, `standard`, and `weather` list them all in `__all__`, while
       `atmosphere`, `exposure`, `lens`, `motion`, `precipitation`, and `water` list only their descriptors, operators,
       kernels, and `exposure.BLACKBODY_RGB`); these module constants are the source of truth for version `2.0.0`
       outputs. `apply_corruption`, `apply_corruption_at`, and `apply_corruption_stack` accept an `[H, W, 3]` RGB image
       with positive spatial dimensions (else `ValueError`) whose dtype is in the descriptor's `input_dtypes` (the first
       step's for a stack; else `TypeError`): `uint8` only for the five standard operators, `uint8` or `float32` for
       Mini-C and the ten conditions. `noise`, `weather`, `gaussian_noise`, and the seven conditions declaring episode
       or frame draws (`haze`, `low_light`, `shot_noise`, `lens_droplets`, `motion_blur`, `rain`, `sun_glitter`) set
       `uses_randomness=True`, so a `VisionCorruptionTransform` over them is stochastic and raises `ValueError` without
       a record-addressed `PCG64` rng (a `VisionCorruptionStackTransform` only when such a step has positive strength);
       the other nine operators are deterministic. `haze` and `sun_glitter` render in the first declared mode whose
       auxiliary inputs are all supplied (`select_mode`): `depth` (`depth_m`), `horizon` (`horizon`), else `homogeneous`
       for `haze`, and `region` (`region`), `horizon` (`horizon`), else `lower_half` for `sun_glitter`. Each descriptor
       names its kernel in `implementation` and pins its algorithm choices in `implementation_parameters` (both hashed
       into `descriptor.identity`), for example `jpeg_compression` `subsampling="4:2:0"`, the Sakaridis dark-channel
       airlight (`atmosphere.estimate_airlight`) and ImageNet-C diamond-square heightmap (`atmosphere.plasma_field`) of
       `haze`, the signal-dependent shot-plus-read Gaussian noise model of `low_light`, the Planckian blackbody
       coefficient table of the white-balance pair, the 45-droplet pool of `lens_droplets`, the one-sided Gaussian ray
       `motion.motion_kernel(radius, sigma, angle)` of `motion_blur`, and the width-normalized drop count of `rain`.
     - [`heatmaps.py`](../../src/justdata/vision/host/heatmaps.py) takes normalized `[ymin, xmin, ymax, xmax]` boxes,
       `(N,)` labels in `[0, num_classes)` (else `ValueError`), and an image whose first two axes give `(H, W)`, and
       returns `float32[H, W, num_classes]`: `bboxes_to_heatmaps` sets `floor`/`ceil`-rounded, image-clamped boxes to
       one, and `bboxes_to_gaussian_heatmaps` keeps, per class, the maximum of box-confined Gaussians centred on each
       box with `sigma = max(box extent, 1) / 4` pixels per axis.
       [`colorspace.py`](../../src/justdata/vision/host/colorspace.py) converts `float32` values in `[0, 1]` with the
       IEC 61966-2-1 sRGB transfer curve, the sRGB-to-XYZ matrix, the D65 white `(0.95047, 1.0, 1.08883)`, and CIELAB
       `epsilon = 216 / 24389` and `kappa = 24389 / 27` (`lab_to_rgb` clips to `[0, 1]`);
       `estimate_illuminant(image, valid=None)` is first-order Grey-Edge with `MINKOWSKI_ORDER = 6`, the Minkowski mean
       of central-difference gradient magnitudes of the linear image smoothed by a Gaussian of
       `GREY_EDGE_SIGMA_PER_1024_PX * width / 1024` pixels, with gradients per `width / 1024` pixels, excluding border
       pixels, the 3×3 neighbourhood of any pixel with a channel at or above `254 / 255`, and pixels outside `valid`,
       and raising `ValueError` when no pixel remains or a channel estimate is zero.
       [`horizon.py`](../../src/justdata/vision/host/horizon.py) defines the frozen
       `Horizon(left_row, right_row, camera_height_m=None, focal_length_px=None)` (finite rows at `x = 0` and
       `x = width`, camera fields given together, finite, and positive, and `to_dict()` returning plain `float | None`
       fields) and `horizon_coordinates(rows, width, x, y) -> (below, along)` (the `float32` signed perpendicular
       distance below the line and the offset along it from the centre column), which
       `horizon_pixel_coordinates(rows, height, width)` evaluates at every pixel centre `(row + 0.5, column + 0.5)`.
     - [`poisson.py`](../../src/justdata/vision/host/poisson.py) follows OpenCV `NORMAL_CLONE`:
       `seamless_clone(destination, source, mask, offset)` places the source frame's pixel `(0, 0)` at the destination's
       `(row, column)` `offset`, returns the destination unchanged when `clone_bounds` finds no mask pixel after
       clearing the mask's outer one-pixel ring, raises `ValueError` when that ring-cleared bounding box falls outside
       the destination, and otherwise writes `clone_region`'s `np.float64` solution clipped to `[0, 255]` and truncated
       to `uint8`. `clone_region` keeps the destination for regions under 3 pixels high or wide, erodes the mask
       `ERODE_ITERATIONS = 3` times with a 3×3 square, takes forward-difference guidance gradients from the masked
       source inside the eroded mask and from the destination elsewhere, and calls `solve_poisson_dirichlet`, which
       keeps the outer ring as the Dirichlet boundary. Nothing under `src/` calls these helpers;
       [`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py) certifies them against `cv2.seamlessClone`.
     - [`compositing.py`](../../src/justdata/vision/host/compositing.py) fixes `LABEL_ALPHA_THRESHOLD = 0.5`,
       `REFERENCE_WIDTH = 1024`, `PLACEMENT_SCALES = ("keep_row", "horizon")`, and
       `BLENDING_MODES = ("hard", "soft_edge", "harmonized")`. An
       `Instance(image, alpha, class_id, source_id, anchor_row_fraction, source_horizon_offset_px=None, has_context=False, source_illuminant=None)`
       is a `uint8[h, w, 3]` crop with a bool or `[0, 1]` alpha whose bottom row is the waterline at
       `anchor_row_fraction` of the source height; `class_id=None` makes a null paste, and without `has_context` the
       pixels with alpha below `0.5` are filled ring by ring from neighbouring object colours before resizing.
       `PlacementRule(scale="keep_row", max_outside_allowed_share=0.05, min_visible_pixels=64, allow_overlap=False, border_margin_px=0, max_attempts=50, min_scale=0.0, max_scale=2.0, null_source_max_shift: float | None = 0.5)`
       and `BlendingRule(mix=(("hard", 1.0),), edge_sigma_px=1.0, harmonization_strength=1.0)` validate their ranges,
       and `CompositeDescriptor(placement, blending, version=COMPOSITE_VERSION).to_dict()` records 19 keys (the version,
       both rules, the threshold, the reference width, and 14 fixed semantic strings) whose compact sorted JSON SHA-256
       gives `identity = "composite@{version}:sha256:{hex}"`.
       `composite_instances(image, mask, instances, *, allowed, placement, blending, seed, horizon=None, instance_map=None, valid=None) -> CompositeResult`
       (fields `image`, `mask`, `instance_map`, `pasted`, `null_pasted`, `records`, `identity`) takes a non-negative
       `int`, a 2-element integer array, or a `Generator` (drawing two words in `[0, 2**32)`) as `seed`; instance `i`
       draws its blending mode by the mix weights from `PCG64(SeedSequence([*seed, i, 0x424C4E44]))` and attempt `a` its
       two uniforms from `PCG64(SeedSequence([*seed, i, a]))`. `"keep_row"` anchors on a uniformly drawn allowed column
       of row `min(H - 1, int(anchor_row_fraction * H))` at scale 1, and `"horizon"` (requiring `horizon` and a positive
       `source_horizon_offset_px`) anchors uniformly among allowed pixels whose positive distance below the horizon lies
       in `[min_scale, max_scale] * source_horizon_offset_px`, scaling by that distance over the offset; the resized box
       hangs from the anchor at its bottom centre. An attempt fails as `no_allowed_anchor` or `scale_out_of_range` (both
       ending the search), `outside_margin`, `too_small`, `outside_allowed`, `overlap`, or, for null pastes,
       `no_null_source`, `null_source_outside_valid`, or `null_source_outside_allowed`; a rejected `PasteRecord`
       (`source_id`, `class_id`, `status`, `reason`, `attempts`, `rejections`, `box`, `anchor`, `null_source_anchor`,
       `null_source_box`, `null_source_outside_allowed_share`, `scale`, `visible_pixels`, `instance_id`, `blending`)
       names the most frequent reason. `hard` blending uses the binary alpha (`>= 0.5`), while `soft_edge` and
       `harmonized` blur it with a reflect-101 Gaussian of `edge_sigma_px * width / 1024` pixels, and `harmonized` also
       applies linear-light von Kries gains `(frame illuminant / source_illuminant) ** harmonization_strength` when the
       instance carries `source_illuminant` (recording `gains=None` otherwise). Labels and new instance IDs (from
       `instance_map.max() + 1`) go where the `valid`-masked final alpha is at least `0.5` inside the object; a null
       paste copies the background from another allowed anchor clear of the destination box whose depth lies within
       `null_source_max_shift` box heights (any allowed anchor when `null_source_max_shift=None`), writes no label, and
       restores the original labels under earlier pastes.
     - [`corruptions/registry.py`](../../src/justdata/vision/host/corruptions/registry.py) keys descriptor-backed
       entries as `"{name}@{version}"` only; `register_corruption(name, *, descriptor=None)` without a descriptor
       registers the bare `name` as an unversioned custom extension, and raises `ValueError` when
       `descriptor.name != name` or the key exists (naming the registered function). `CorruptionDescriptor` has 25
       fields: 15 always serialized (`name`, a semantic `X.Y.Z` `version`, `input_domain`, `input_dtypes`,
       `output_domain`, `output_shape`, `output_dtype`, unique non-empty `severity_values`, `severity_parameters` rows
       following them with unique names and plain immutable values, `uses_randomness`, the required `seed_contract`,
       `clipping_policy`, `rounding_policy`, `implementation`, and `implementation_parameters`) and 10
       continuous-strength fields (`identity_parameters`, `interpolation`, `spatial_scale_policy`, `reference_width`,
       `spatial_parameters`, `episode_draws`, `frame_draws`, `auxiliary_inputs`, `modes`, `label_effect`) that keep
       their defaults unless `identity_parameters` is set (`supports_strength`). Then the severities are `1..N`
       (`max_strength = N`), the rounding policy is `clip_then_round_half_to_even`, `label_effect` is non-empty,
       `interpolation` and every row of `strength_rows()` (the identity row, then rows `1..N`, as floats) list the
       identity parameters in order with finite values (positive under `"log"`), `absolute_pixels` takes no
       `reference_width` or `spatial_parameters` while `relative_to_width` needs a positive integer `reference_width`,
       spatial parameters are declared parameters, auxiliary inputs are unique members of `AUXILIARY_INPUTS`, and
       `modes` (unique names requiring only declared inputs) exist exactly when auxiliary inputs do and end with a
       fallback requiring none. `identity` is `"{name}@{version}:sha256:<hex>"` over the compact sorted JSON of
       `to_dict()` (the 15 keys, plus the 10 strength keys when `supports_strength`). Looking up an unknown key raises
       `ValueError` listing the available `name@version` entries; `list_corruptions()` returns every registered name
       (bare ones included), while `list_corruption_versions(name)` and `list_corruption_descriptors()` return only
       descriptor-backed entries, sorted. `draw_seed(seed, index)` returns the four `uint32` state words of
       `SeedSequence([*seed, index & 0xFFFFFFFF])`, `rng_from_seed(seed)` is `PCG64(SeedSequence(seed))`, and every
       `SeedLike` normalizes to a `SeedKey`: a `SeedSequence` to its four state words, a non-negative integer (or 0-d
       integer array) to `(value,)`, and a non-negative shape-`(2,)` integer sequence to a pair, rejecting bools, other
       dtypes, and negatives. Severity-only implementations are called as `fn(image, severity, seed)` and
       continuous-strength ones as `fn(image01, parameters, *, frame_seed, episode_seed, mode, **auxiliary)` through
       `render_unit_image`, which derives a missing episode seed as `draw_seed(frame_seed, EPISODE_SEED_SALT)`, scales
       `spatial_parameters` by `width / reference_width` under `relative_to_width`, passes every declared auxiliary
       input (`None` when absent), and clips the output to `[0, 1]`; `unit_image` maps `[0, 255]` to clipped `float32`
       `[0, 1]`, `severity_row_parameters` returns one `float32`-rounded row, and `select_mode` returns the first mode
       whose required inputs were provided. `apply_corruption(image, *, name, version, severity, seed)` requires a
       rank-3 HWC RGB image with positive sides whose dtype name is in `input_dtypes` (`TypeError` otherwise) and an
       integer severity in `severity_values` (`bool` rejected, 0-d arrays accepted), renders continuous-strength
       descriptors at their severity row with `select_mode(descriptor, frozenset())` and no auxiliary input, finalizes
       by `rounding_policy` (`clip_then_truncate_toward_zero` or `clip_then_round_half_to_even` on `[0, 255]`, or
       `codec_native_uint8_decode`, which requires `uint8` output), and requires the output to keep the input shape.
       `apply_minic_corruption(image, corruption, severity, seed)` routes the four Mini-C names to version `2.0.0` and
       otherwise accepts only bare-name registrations (called on a `float32` image with severity `1..5`, then clipped
       and truncated to `uint8`), so a name registered only with a version raises `ValueError`.
       `corruption_view_descriptor(descriptor, *, severity, domain="image")` returns `corruption`, `corruption_version`,
       `corruption_identity`, `corruption_identity_hash` (`stable_int64_hash` of the identity), `severity`, and
       `corruption_domain`. `VisionCorruptionTransform(name, version, severity, image_key="image", domain="image")`
       validates the descriptor and severity at construction, where it also resolves its registry entry (descriptor and
       function) into the instance `__dict__` so pickled copies carry it and spawned workers need no registration (the
       registered function must still pickle by reference), is stochastic exactly when the descriptor uses randomness,
       serializes `name`, `version`, `identity`, `severity`, `image_key`, and `domain`, and seeds each call from
       `[raw0, raw1, identity_salt]` (two `rng.integers(0, 2**31 - 1)` draws and
       `stable_int64_hash(identity) % (2**31 - 1)`) when stochastic or `[0, 0]` otherwise, appending the view index for
       each view of a rank-4 `[V, H, W, 3]` image. The private `_unregister_corruption(name, version=None)` serves only
       tests.
     - [`corruptions/continuous.py`](../../src/justdata/vision/host/corruptions/continuous.py) defines
       `StackStep = tuple[str, str, float]` (`name`, `version`, `strength`), the 11-field `CorruptionRecord` (`name`,
       `version`, `identity`, `strength`, `parameters`, `spatial_scale_policy`, `reference_width`, `image_width`,
       `mode`, the provided and declared `auxiliary_inputs`, and `episode_seed`, either `"provided"` or
       `"derived_from_seed"`), `CorruptionResult(image, record)`, and `CorruptionStackRecord(steps)`, whose `identity`
       is `corruption_stack_identity`'s `"stack:sha256:<hex>"` over the compact JSON of the ordered
       `{"identity", "strength"}` pairs. Strengths are finite `numbers.Real` values (not `bool` or arrays) in
       `[0, max_strength]`, accepted only by continuous-strength descriptors; row 0 is the identity row and row `k`
       severity `k`, integer strengths use their row exactly, and fractional strengths interpolate each parameter
       between rows `floor(strength)` and the next by its rule (`"linear"`, geometric `"log"`, or `"nearest"`, which
       takes the upper row from a fraction of `0.5`), rounded to `float32` (as
       `resolve_parameters(name, version, strength)` returns them).
       `apply_corruption_at(image, *, name, version, strength, seed, episode_seed=None, depth_m=None, horizon=None, region=None) -> CorruptionResult`
       returns the input rounded by the descriptor's policy without rendering at strength 0.
       `apply_corruption_stack(image, *, steps, seed, episode_seed=None, depth_m=None, horizon=None, region=None) -> CorruptionStackResult`
       requires at least one step, validates the image and seeds against the first step's descriptor, rejects auxiliary
       inputs that no step declares and gives each step only its declared ones, renders the positive-strength steps in
       order on the clipped `float32` `[0, 1]` image (recording zero-strength steps without rendering them) with frame
       seed `draw_seed(seed, salt)` and, when given, episode seed `draw_seed(episode_seed, salt)` for
       `salt = stable_int64_hash(f"{index}:{identity}") % 2**31`, and rounds once at the end.
       `VisionCorruptionStackTransform(steps, image_key="image", depth_key=None, region_key=None, horizon=None)`
       normalizes and validates `steps` at construction, resolving each step's registry entry the same way so pickled
       copies run in workers without the registration, reads `depth_m` and `region` from the sample keys when set and
       uses its fixed `horizon`, is stochastic when a positive-strength step uses randomness (seeding `(raw0, raw1)`
       from two `rng.integers(0, 2**31 - 1)` draws, with no identity salt and a derived episode seed) and otherwise
       seeds `(0, 0)`, and has no multi-view path, so a rank-4 `[V, H, W, 3]` image fails the HWC check. `to_dict()`
       records `identity`, `steps`, `image_key`, `depth_key`, `region_key`, and `horizon` (`None` or its `left_row`,
       `right_row`, `camera_height_m`, and `focal_length_px`). Auxiliary inputs must be a `float32` `[H, W]` `depth_m`
       of non-negative metres (`inf` allowed), a `bool` `[H, W]` `region`, and a `Horizon` (`TypeError` for a wrong
       dtype or type, `ValueError` for a wrong rank or shape or a negative depth).
     - [`corruptions/_conditions.py`](../../src/justdata/vision/host/corruptions/_conditions.py)
       `photometric_condition(name, *, severity, identity, interpolation, implementation, implementation_parameters=(), spatial_parameters=(), reference_width=None, episode_draws=(), frame_draws=(), auxiliary_inputs=(), modes=())`
       fixes `version="2.0.0"`, `input_domain` and `output_domain` `"decoded_rgb_hwc_0_255"`,
       `input_dtypes=("uint8", "float32")`, `output_shape="same_as_input_hwc"`, `output_dtype="uint8"`, severities
       `1..N` from the column length, `uses_randomness` exactly when episode or frame draws are declared (with seed
       contract
       `"caller_supplied_stateless_seed_and_optional_episode_seed; missing_episode_seed_is_seedsequence_fold_in_seed_1162889555; draw_i_uses_numpy_seedsequence_pcg64"`,
       else `"caller_supplied_stateless_seed; accepted_validated_and_ignored"`),
       `clipping_policy="clip_input_and_output_to_closed_interval_0_255"`,
       `rounding_policy="clip_then_round_half_to_even"`, an appended `("compute_dtype", "float32")` implementation
       parameter, `relative_to_width` scaling exactly when `reference_width` is given, and `label_effect="none"`.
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
     - [`justdata.vision.host.auto_augment`](../../src/justdata/vision/host/auto_augment.py): As a host-level backstop
       to the spec-level ban, raise `ValueError` from `RandAugment` (when `num_layers > 0`) and `TrivialAugment`
       whenever the op pool left after `exclude_ops` contains a spatial op and the sample carries `geometry`,
       `panoptic_mask`, `segments`, or `targets["target_index_map"]`; mask sync is opt-in through `apply_to_mask`
       (default `False`).
     - [`justdata.vision.device.geometry`](../../src/justdata/vision/device/geometry.py): Add static-shape
       `upsample_logits_to_canvas(logits, canvas_size, *, channels_first=False, method="bilinear", antialias=False)`.
     - [`justdata.vision.eval_buckets`](../../src/justdata/vision/eval_buckets.py): Export `MAX_EVAL_BUCKETS = 6` and
       implement
       `load_bucketed_eval(source, split, spec, *, loader_options, buckets, data_dir=None, topology=None) -> list[tuple[tuple[int, int], PipelineBundle]]`
       (accepting manifest `height`/`width`, `image_height`/`image_width`, or 2+-element
       `original_size`/`image_shape`/`image_size`/`shape` keys and assigning records by minimum padding waste with
       aspect-ratio log-distance tie-break or closest aspect-ratio / largest fit-scale fallback). `buckets` must hold 1
       to `MAX_EVAL_BUCKETS` distinct `(H, W)` pairs of positive integers divisible by `geometry.patch_size`
       (`TypeError` for a non-sequence, otherwise `ValueError`, including `"Duplicate bucket canvas"`), and a
       non-`PipelineSpec` `spec` or non-`LoaderOptions` `loader_options` raises `TypeError`. A record fits a bucket when
       its eval-resized size (`eval_long_side` scaling with round-half-up, capped at `1.0` unless `eval_upscale`,
       ignoring any canvas) fits inside it; fitting buckets rank by
       `(padding waste, |log aspect-ratio ratio|, caller order)` and non-fitting fallbacks by
       `(|log aspect-ratio ratio|, -fit scale, caller order)`. Each non-empty bucket wraps the resolved source in an
       `IndexedRecordSource` whose `pre_filter_digest` is the SHA-256 of the canonical JSON
       `{"kind": "eval_bucket", "canvas", "buckets", "indices_sha256"}` and is loaded with
       `spec.replace(eval_canvas=canvas)` and the caller's `loader_options` and `topology`.
1. **Slice 3 Tests & LaRS Examples [Modify]**
   - **Examples:** [`examples/vision/lars_local_inventory.py`](../../examples/vision/lars_local_inventory.py),
     [`examples/vision/lars_segmentation_presets_plot.py`](../../examples/vision/lars_segmentation_presets_plot.py)
     (executed by [`tests/test_lars_local_example.py`](../../tests/test_lars_local_example.py), importing
     `admit_inventory` and `load_inventory` (inventory example) and `open_inventory` (plot example) from top-level
     `justdata`). `lars_local_inventory.py` rejects unsafe, duplicate, or symlink ZIP members and enforces
     100,000-member, 100 GiB expanded, 32 MiB per-member, and 10,000,000-pixel budgets, admits the split into
     `snapshot/`, writes `metadata.jsonl` (`MetadataSidecar.from_inventory`) and `source.json` (archive and selection
     SHA-256 digests, categories, `max_segments`), removes the output directory on failure, loads the first batch
     through `load_inventory`, and writes `executed_config.json`; `lars_segmentation_presets_plot.py` reopens a semantic
     and a panoptic inventory and applies `spec.compile("train")` `plan.host` ops (`make_host_rng` per stochastic op)
     and `plan.device` by hand to render all three segmentation presets.
   - **Tests:** [`tests/test_compositing.py`](../../tests/test_compositing.py) (hard, null, soft, and harmonized paste
     placement, label and invalid-pixel rules, depth-band and horizon-scale constraints, seeded determinism, composite
     identities and rule validation, Lab colorspace and illuminant estimation, the Poisson solver, and heatmaps),
     [`tests/test_condition_corruptions.py`](../../tests/test_condition_corruptions.py) (continuous-strength photometric
     conditions: registration, integer-strength severity rows and zero-strength identity, seeded determinism, monotonic
     strength response, episode-persistent layouts, cross-resolution agreement, haze, glitter, and horizon auxiliary
     inputs, and a picklable deterministic `VisionCorruptionStackTransform`),
     [`tests/test_corruptions.py`](../../tests/test_corruptions.py) (the Mini-C, standard, and condition corruption
     families registered at `2.0.0` with exact severity tables, descriptor identities and thread-safe registration,
     seeded determinism, half-to-even rounding and input validation, standard and Mini-C severity monotonicity,
     `apply_corruption_at` strength rules and `CorruptionRecord`s, stack rounding and identity, and
     `VisionCorruptionTransform` pickling, RNG, and multi-view),
     [`tests/test_dense_geometry.py`](../../tests/test_dense_geometry.py) (eval long-side cap, upscale, and fixed
     `eval_canvas`, training crop, flip, and padding replay with categorical fields, centered crops, logit restoration,
     half-pixel nearest mask resize, version-2 crop-window resampling, file views and PNG mask decoding,
     `read_original_mask`, and host-transform pickling with mask-synced non-recorded RA/TA),
     [`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py) (retaining the OpenCV 5 `mask.copy()` oracle
     and existing tolerance while replacing `tf.image.resize` in `_smooth()` with
     `cv2.resize(..., interpolation=cv2.INTER_LINEAR)`),
     [`tests/test_identity_sidecars.py`](../../tests/test_identity_sidecars.py) (immutable `MetadataSidecar` mappings
     across reordering and padding, conflict and hash-collision rejection, atomic resume, inventory provenance,
     cached-pipeline sidecar validation, and `2.0.0` vision corruption view descriptors and `ExecutedConfig` hashes),
     [`tests/test_lars_local_example.py`](../../tests/test_lars_local_example.py),
     [`tests/test_loader.py`](../../tests/test_loader.py) (vision classification `load()` train/eval with worker-count
     invariance, Mini-C and `create_corruption_datasets` builders with caching, `pre_filter`, and multi-crop, and a host
     cache surviving a JAX version bump), [`tests/test_panoptic_targets.py`](../../tests/test_panoptic_targets.py) (RGB
     panoptic decoding, crowd and void validity, crop and replay of instances and categorical fields, overflow policies
     and target capacity, supervision state, annotation validation, and inventory round-trips),
     [`tests/test_pipeline_contracts.py`](../../tests/test_pipeline_contracts.py) (seeded end-to-end classification,
     non-recorded `kitti_road`, recorded semantic, and panoptic `PipelineSpec` contracts),
     [`tests/test_presets.py`](../../tests/test_presets.py) (exact and alias `PRESET_REGISTRY` lookups,
     registry-isolated `replace`, DINOv2 per-crop tuples, unknown-preset `ValueError`, thread-safe duplicate rejection,
     and dense preset registration and serialization), [`tests/test_registry.py`](../../tests/test_registry.py) (generic
     `Registry` duplicate and alias rules with concurrent registration, vision dataset, preset, and corruption registry
     lookups, and the lazy `load_bucketed_eval` export under the import firewall),
     [`tests/test_segmentation.py`](../../tests/test_segmentation.py) (segmentation and panoptic spec validation,
     non-recorded mask-synced CPU RA/TA and `patch_align` eval, recorded and panoptic device stages in workers, pad
     restoration, masked contrast, `upsample_logits_to_canvas`, `load_bucketed_eval` partitioning,
     `load_dense_from_files` with cutpoint caching, and `ExpandTargetIndexMapOp` host/device parity),
     [`tests/test_segmentation_presets.py`](../../tests/test_segmentation_presets.py) (fit-scale anchoring, scale-policy
     and photometric validation, preset hashes with resize-range overrides, graded preset specialization and
     determinism, and exact fractional `CONSTANT` pad restoration with and without photometry),
     [`tests/test_semantic_targets.py`](../../tests/test_semantic_targets.py) (compact semantic target round-trips over
     non-contiguous classes, unsupervised all-ignore and padded rows, missing masks and row validity, converter
     validation, `[H, W, 1]` inputs, targets after geometry crops, and inventory round-trips),
     [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py) (shared-definition checks against
     `justdata.vision.host.geometry`, `justdata.vision.host.semantic_targets`, and
     `justdata.vision.host.corruptions.registry`, plus `_PAD_MODE_CODES` coverage of `PadMode`), and
     [`tests/test_transforms.py`](../../tests/test_transforms.py) (constant-pad restoration in `ScaleUint8ToFloat32` and
     `source_valid_mask`-aware `PhotometricDistortionOp`).
1. **Slice 3 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest`.

#### Slice 4 — Acoustic Host, Acoustic Device & Zero-TensorFlow Packaging

The deterministic [`tests/fixtures/v1_7_reference.npz`](../../tests/fixtures/v1_7_reference.npz) (`< 2 MiB`, generated
from the `v1.7.0` tag) captures 183 arrays: fixed seed-`0` synthetic inputs (a `64` × `64` × `3` `uint8` RGB image, a
`64` × `48` × `3` `uint8` rectangular RGB image, a `64` × `64` `uint8` class mask, a `32` × `32` × `4` `float32` dense
score tensor, and a `4` × `16` × `8` `float64` Welford feature batch), 4 `meta_*` provenance scalars (seed, source
version, Pillow and TensorFlow versions), 6 `ref_pillow_*` pinned-Pillow resize and center-crop references, and v1.7.0
outputs for `uint8` scaling and normalization (`v1_scale_*`, `v1_norm_*`), dense geometry (6 recorded `v1_geo_*` records
plus center-crop and eval-scale arrays), `replay_dense_geometry` (`v1_replay_*`), score restoration (`v1_restore_*`,
`v1_tf_eager_upsample_*`), Welford statistics (`v1_welford_*`), and severity `1..5` outputs for 10 of the 19 vision
corruptions (`v1_corr_*`), so [`tests/test_v1_numerical_parity.py`](../../tests/test_v1_numerical_parity.py) verifies
v1.7.0-vs-v2.0 deterministic parity without TensorFlow installed.

1. **[`pyproject.toml`](../../pyproject.toml) [Modify] and [`uv.lock`](../../uv.lock) [Modify]**

   - **Type / Scope:** Zero-TensorFlow dependency and `ty` cutover.
   - **Proposed Changes:** Remove the transitional `tensorflow` and `tensorflow-datasets` core dependencies, the
     `datasets[audio]`, `librosa`, `torch`, and `torchcodec` entries of `[acoustic]` and both dev lists, and
     `replace-imports-with-any = ["tensorflow.**"]`; set the final extras, dev lists, `[tool.uv]` conflicts, and
     `golden`-scoped `pytorch-cpu` sources described under Slice 0; and regenerate [`uv.lock`](../../uv.lock) with the
     pinned `uv@0.11.16 lock` procedure.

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
       (`corruptions`, `dcase2025`, `stats`) lazy behind `bind_lazy_exports` (with `_LAZY_SUBMODULES` and
       `_LAZY_SUBMODULE_EXPORTS`), which caches each resolved submodule or attribute in the module globals and builds
       `__dir__` from those globals, lazy names, and `__all__` (`DCASE_CLASSES` lives in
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
       keys that `justdata.acoustic.device.compat.ast` imports. It also eagerly re-exports `AudioPreset`, the 8
       non-augmentation configs, the shape and key helpers (`compute_num_frames`, `default_output_key`,
       `expected_audio_static_shape`, `frontend_output_kind`, `unbatched_shape_for_layout`), the 6 task constants, the 4
       `evals` metrics (`confusion_matrix`, `macro_classwise_accuracy`, `per_device_accuracy`, `per_scene_accuracy`),
       and the 18 schema constants plus `AudioSample`, and resolves 26 attributes lazily through
       `_LAZY_SUBMODULE_EXPORTS`: the 9 audio corruption specs, registry, and dataset exports (`CorruptedAudioSpec`,
       `CorruptedSpectrogramSpec`, and the 7 corruption functions) from `justdata.acoustic.corruptions`,
       `compute_feature_stats` from `justdata.acoustic.stats`, `make_source_dataset` and `make_target_dataset` from
       `justdata.acoustic.dcase2025`, and 14 DCASE 2025 source, split, and device helpers (including `SplitLeakageError`
       and `assert_stats_allowed`) from `justdata.acoustic.host.sources.dcase2025`.
     - [`justdata.acoustic.configs`](../../src/justdata/acoustic/configs.py): Inherit `AudioPreset` (15 fields: `name`,
       `input_duration`, `target_sample_rate`, `preprocess`, `segment`, `frontend`, `label_transform`, `layout`,
       `output_key=None`, `static_shape=None`, `dtype="float32"`, `train_augment={}`, `eval_views={}` (retained for
       serialization; a non-empty mapping raises `ValueError`, since evaluation views come from `segment`),
       `metadata={}`, `augment_eval=False`, removing the runtime `metadata_mode` field: within a `PipelineBundle` only
       `LoaderOptions.metadata_mode`, or an `iter_host(metadata_mode=...)` override, projects metadata, while the
       standalone `EncodeAcousticMetadataTransform` and `project_acoustic_metadata` helpers take their own
       `metadata_mode` for hand-composed host pipelines) from `justdata.core.specs.PipelineSpec` alongside frozen config
       dataclasses `AudioPreprocessConfig` (9 fields: `target_sample_rate`, `dtype`, `waveform_range`,
       `channel_strategy`, `resampler`, `normalize_waveform`, `remove_dc_offset`, `clip_value`, `cache_after_resample`),
       `SegmentStrategyConfig` (11 fields: `clip_duration`, `train_mode`, `eval_mode`, `pad_mode`, `pad_position`,
       `num_views`, `sliding_hop_duration`, `allow_train_sliding`, `drop_short`, `min_duration`, `duration_policy`),
       `STFTConfig` (13 fields: `sample_rate`, `n_fft`, `win_length`, `hop_length`, `window: WindowKind = "hann"`,
       `window_periodic`, `periodic`, `center`, `pad_mode`, `power`, `normalized`, `onesided`, `eps`), `MelConfig` (6
       fields: `n_mels`, `f_min`, `f_max`, `mel_scale`, `mel_norm`, `filterbank_impl`), `LogCompressionConfig` (10
       fields: `kind`, `amin`, `ref`, `top_db`, `log_offset`, `alpha`, `delta`, `r`, `smooth_coef`, `eps`),
       `FeatureNormConfig` (7 fields: `kind`, `mean`, `std`, `scale`, `bias`, `axes`, `eps`), `FrontendConfig` (6
       fields: `name`, `stft`, `mel`, `log`, `norm`, `n_mfcc`), and `LabelTransformConfig` (9 fields: `mode`,
       `num_classes`, `class_names`, `smoothing`, `keep_hard_label_in_metadata`, `num_frames`, `frame_hop_seconds`,
       `hop_length`, `sample_rate`), and implement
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
       `CodecSimulationConfig(prob, codec)`, `AudioMixupConfig(alpha, prob, label_mode)`,
       `AudioWavMixConfig(alpha, prob)`, `AudioCutMixSpecConfig(alpha, prob, axes)`,
       `AudioBatchMixStyleConfig(prob, mix)`; `RIRConvolutionConfig` rejects a non-`None` `rir_dataset` because dataset
       loading is not implemented and `RIRConvolution(rir=...)` takes explicit impulse responses) from v1.7.0
       `acoustic/augment/configs.py` as `_SerializableConfig` subclasses whose shared `_ensure_probability` also rejects
       `bool` and raises `ValueError` for any value that is not an `int` or `float`, and `expected_audio_static_shape`
       here (sharing `AudioPreset._build_schemas`' frontend frame accounting, `efficientat_logmel` frames over
       `max(T - 1, 0)` samples with `win_length = n_fft` and `ast_kaldi_fbank` `target_length` frames, for a clip of the
       nominal duration), alongside the shape and key helpers `compute_num_frames` (the single definition, re-exported
       by [`justdata.acoustic.device.frontends.stft`](../../src/justdata/acoustic/device/frontends/stft.py)),
       `unbatched_shape_for_layout`, `frontend_output_kind`, and `default_output_key`, and the public `Literal` aliases
       `AudioLayout`, `OutputKind`, `AudioDtype`, `SegmentPadMode`, `DurationPolicy`, `LabelTransformMode`,
       `ResamplerMode`, `ResampleQuality`, `FilterbankImpl`, `AudioDomain`, `ShiftMode`, `NoiseKind`, `CodecKind`,
       `WaveformAugmentName`, `CutMixAxes`, `MixStyleMode`, `TrainSegmentMode`, `EvalSegmentMode`, `PadPosition`,
       `FeatureNormKind`, `PresetChannelStrategy` (the 4 channel strategies `AudioPreprocessConfig` exposes),
       `WaveformNormalization`, `WindowKind`, `STFTPadMode`, `MelScale`, `MelNorm`, `LogKind`, and `FrontendName`, which
       the config fields and shape helpers use (`OutputKind` types `unbatched_shape_for_layout` and
       `frontend_output_kind`; `AudioDomain` types `CorruptedAudioSpec.corruption_domain` and the `input_kind` of
       `audio_wavmix`, `audio_cutmix_spec`, and `audio_batch_mixstyle`) and the host and device modules (`segment`,
       `waveform_augment`, `resampling` as `ResampleMethod` and `ResampleQuality`, `corruptions.registry` as
       `CorruptionDomain`, `labels` as `AudioLabelMode`, `normalization`, `augment.batch`, and `layouts`, which also
       re-exports `unbatched_shape_for_layout`) import instead of redefining. Value sets: `AudioLayout` (`bt`, `btc`,
       `btf`, `bft`, `bcft`, `btfc`), `OutputKind` (`waveform`, `features`), `AudioDtype` (`float32`, `float16`,
       `bfloat16`), `SegmentPadMode` (`zero`, `repeat`, `reflect`), `DurationPolicy` (`keep_1s`,
       `pad_to_model_duration`, `tile_to_model_duration`, `repeat_pad_to_model_duration`, `sliding_windows`, `none`),
       `LabelTransformMode` (`index`, `one_hot`, `multi_hot`, `text`, `event_frames`), `ResampleQuality` (`QQ`, `LQ`,
       `MQ`, `HQ`, `VHQ`), `AudioDomain` (`waveform`, `spectrogram`), `ShiftMode` (`roll`, `zero`), `NoiseKind`
       (`white`, `pink`, `brown`), `CodecKind` (`mulaw`, `alaw`, `mp3_proxy`), `WaveformAugmentName` (the 12 waveform
       augmentation names `random_gain`, `time_shift`, `random_time_shift`, `random_crop`, `additive_noise`,
       `colored_noise`, `polarity_inversion`, `random_clipping`, `dynamic_range_compression`, `rir_convolution`,
       `speed_perturb`, and `codec_simulation`, declared only here: `_WAVEFORM_AUG_NAMES` is
       `frozenset(get_args(WaveformAugmentName))` and `waveform_augment._WAVEFORM_AUGMENT_FNS` is keyed by the alias),
       `CutMixAxes` (`time`, `frequency`, `time_frequency`), `MixStyleMode` (`global`, `frequency`, `channel`),
       `TrainSegmentMode` (`random_crop`, `center_crop`, `full`, `sliding`, `pad_or_crop`), `EvalSegmentMode`
       (`center_crop`, `full`, `sliding`, `multi_crop`), `PadPosition` (`right`, `center`, `random`), `STFTPadMode`
       (`reflect`, `constant`), `MelScale` (`htk`, `slaney`), `MelNorm` (`none`, `slaney`), and `LogKind` (`log`,
       `log10`, `db`, `pcen`). Type `AudioPreprocessConfig.resampler` as `ResamplerMode = "soxr"` (`soxr`, `identity`)
       across all 27 built-in acoustic presets (including `dcase2025_task1_native_44k_1s`). Type
       `MelConfig.filterbank_impl` as `FilterbankImpl = "kaldi_compatible"` (`kaldi_compatible`, `slaney`, `htk`,
       `torchaudio`, `efficientat_kaldi`; updating `panns_frontend()` from `"librosa"` to `"slaney"`). `filterbank_impl`
       selects the filterbank, and `MelConfig.validate` requires `mel_scale`/`mel_norm` to match it (`slaney`:
       `slaney`/`slaney`; `htk`: `htk` with either norm; `kaldi_compatible`, `torchaudio`, `efficientat_kaldi`:
       `htk`/`none`), raising `ValueError` naming `filterbank_impl` and the required values. `AudioPreset.from_dict`
       requires a `target_sample_rate` key, and `validate()` (run by `__post_init__` after coercing nested mappings into
       the config dataclasses) requires a non-empty `name`, a positive `target_sample_rate` and (when set)
       `input_duration`, `preprocess.target_sample_rate == target_sample_rate`, `layout` and `dtype` within their
       aliases, a non-empty `output_key` when set, a tuple or `None` `static_shape`, an empty `eval_views`, and a `bool`
       `augment_eval`. Each config dataclass's `validate()` likewise rejects values outside its `Literal` alias and
       out-of-range values (probabilities outside `[0, 1]`, inverted minimum/maximum pairs, non-positive sizes, rates,
       or `eps`, `win_length > n_fft`, `f_max <= f_min`, compression ratios below `1`, `smoothing` outside `[0, 1)`),
       and `SegmentStrategyConfig` rejects `drop_short=True` and any `min_duration`, as in v1.7.0, because dataset-level
       filtering is not implemented. `compile` raises `ValueError` for a `mode` outside `PipelineMode`, a
       `start_cutpoint` other than `None` or a `ResolvedCutpoint`, a `mixing_scope` outside `MixingScope`, or a
       `data_shards` that is not a positive integer; adds the view axis only in eval mode with `duration_policy="none"`
       and `eval_mode="multi_crop"`, where it skips waveform augmentations and emits one `view_descriptors` entry
       `{"view_index", "mode": "multi_crop", "num_views", "clip_duration"}` per view; takes waveform augmentations from
       `train_augment["waveform"]` when that key exists and otherwise from the top-level `train_augment` entries named
       after a waveform augmentation; resolves AST settings from `metadata["ast"]` updated by `train_augment["ast"]`
       (`target_length` from that mapping, else the time dimension of `static_shape` for the layout; `hop_length=160`
       and `win_length=400` when `frontend.stft` is `None`; the buffer duration from `input_duration`, else
       `segment.clip_duration`); and passes `min_reflect_n_fft` to `SegmentWaveformTransform` only for non-AST frontends
       whose STFT is centered with `pad_mode="reflect"`. The host schema declares `waveform`, `waveform_length`,
       `sample_rate`, `duration`, and the coordinate leaves (`features` and the coordinate leaves for a
       `"device_frontend"` start plan), and the device schema declares the output key and the coordinate leaves, copying
       `static_shape` verbatim when it is set, except where Patchout changes the output shape; neither declares `label`
       or `metadata`. `compute_num_frames` returns `1 + (num_samples + 2 * pad - win_length) // hop_length` with
       `pad = n_fft // 2` when `center` (else `0`), or `0` when the numerator is negative; `unbatched_shape_for_layout`
       maps the waveform layouts `bt` and `btc` to `(T,)` and `(T, C)` and the feature layouts `btf`, `bft`, `bcft`, and
       `btfc` to `(T, F)`, `(F, T)`, `(C, F, T)`, and `(T, F, C)`, raising `ValueError` for any other pairing; and the
       frequency size is `n_fft // 2 + 1` (or `n_fft` when not `onesided`) for `stft_magnitude`, `n_mfcc` for `mfcc`,
       and `mel.n_mels` for the other frontends with a mel config.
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
       `FrontendConfig` builders (`ast_frontend(num_mel_bins=128)`, `ced_frontend()`, `efficientat_frontend()`,
       `panns_frontend(*, sample_rate, window_size, hop_size, mel_bins, fmin, fmax)`, `passt_frontend()`) plus shared
       model-family constants directly into JAX-free
       [`justdata.acoustic.presets`](../../src/justdata/acoustic/presets.py) (retiring v1 `ast_pipeline` with v1
       `DataPipeline` factories and the v1 `register_preset`, `get_dataset_presets`, `get_resolved_preset`, and
       `merge_with_presets` wrappers over the retired `justdata.core.presets`). Built-in presets use `soxr` resampling,
       `mono_mean` channels, no waveform normalization, right-positioned padding (zero, except `repeat` for the
       `*_repeat_to_10s` presets), and `random_crop` / `center_crop` segments (except AST, which uses `full`, and the
       `*_to_10s` presets, which train with `pad_or_crop`). `ast_frontend` is a 16 kHz `ast_kaldi_fbank` (`n_fft=512`,
       `win_length=400`, `hop_length=160`, non-periodic Hann, `center=False`, 128 HTK `kaldi_compatible` mels from 20
       Hz, `log`); `ced_frontend` a 16 kHz `logmel` (`512` / `512` / `160`, 64 HTK `torchaudio` mels up to 8 kHz, `db`
       with `top_db=120.0`); `efficientat_frontend` and `passt_frontend` the same 32 kHz `efficientat_logmel` (`1024` /
       `800` / `320`, non-periodic window, 128 HTK `efficientat_kaldi` mels up to 15 kHz, `log` with `log_offset=1e-5`,
       affine normalization `scale=0.2`, `bias=0.9`); and `panns_frontend` a `logmel` with
       `n_fft = win_length = window_size`, Slaney-scale, Slaney-normalized `slaney` mels, and `db`
       (`panns_cnn14_32k_10s_logmel64`: 32 kHz, `1024` / `320`, 64 mels over 50-14,000 Hz;
       `panns_cnn14_16k_10s_logmel64`: 16 kHz, `512` / `160`, 64 mels over 50-8,000 Hz). The generic log-mel presets use
       HTK `kaldi_compatible` mels with `log` (`audio_default_32k_logmel*` and `audioset_32k_10s_logmel*`: 32 kHz `1024`
       / `800` / `320` up to 15 kHz; `audioset_16k_10s_logmel64`: 16 kHz `400` / `400` / `160` up to 8 kHz;
       `dcase2025_task1_native_44k_1s`: 44.1 kHz `1024` / `1024` / `320`, 128 mels up to 14 kHz, `output_key="inputs"`).
       AST presets (`multi_hot` labels, `btf`, `static_shape=(target_length, 128)`) copy `target_length`, `freqm`,
       `timem`, `mixup`, `mean`, `std`, and `noise` from `AST_RECIPE_CONFIGS` into both `metadata["ast"]` and
       `train_augment["ast"]` (`audioset`: 1024 frames, `freqm=48`, `timem=192`, `mixup=0.5`, `mean=-4.2677393`,
       `std=4.5689974`, no noise, 10 s, 527 classes; `esc50`: 512, 24, 96, 0.0, -6.6268077, 5.358466, no noise, 5 s, 50
       classes; `speechcommands`: 128, 48, 48, 0.6, -6.845978, 5.5654526, noise, 1 s, 35 classes), and
       `AST_REFERENCE_COMMIT` pins the `YuanGongND/ast` reference revision. EfficientAT/DyMN and PaSST presets use
       `bcft` with `static_shape=(1, 128, round(input_duration * 100))`, and PaSST presets add
       `train_augment={"patchout": PATCHOUT}` (`structured_frequency=4`, `structured_time=40`, `unstructured=0`) and
       `metadata["patch_grid"]` copied from `PATCH_GRID` (`input_fdim=128`, `input_tdim=998`, `fstride=10`,
       `tstride=10`), which no code reads; CED, PANNs, and generic presets use `btf` (`bt` for
       `audio_default_16k_waveform`) with no `static_shape`. DCASE `*_1s` model-family presets use
       `duration_policy="keep_1s"`, and the `*_zero_pad_to_10s` / `*_repeat_to_10s` presets use `pad_to_model_duration`
       / `repeat_pad_to_model_duration`. DCASE presets use `index` labels over the 10 `DCASE_CLASSES`, the `audioset_*`
       and the 10 s CED, EfficientAT, DyMN, PaSST, and PANNs presets `multi_hot` over 527 classes, and `audio_default_*`
       presets `index` with no `num_classes`. Preset `metadata` records `preset_version` (`1` for the 7 generic presets,
       `2` for model-family presets), `model_family`, `frontend_contract`, `compatibility_status` (`"frontend_golden"`
       for model families, `"declared"` for `dcase2025_task1_native_44k_1s`, absent on the other generic presets), and
       family-specific keys (`recipe`, `reference_repo`, `reference_commit`, `ast`, `model_size`, `model_name`,
       `source_duration`, `model_input_duration`, `patch_grid`). Export all 6 task constants
       (`AUDIO_CLASSIFICATION_SINGLE_LABEL`, `AUDIO_CLASSIFICATION_MULTI_LABEL`, `AUDIO_EVENT_DETECTION`,
       `AUDIO_RETRIEVAL`, `AUDIO_SELF_SUPERVISED`, `AUDIO_TEXT_PAIR`) and register all 4 acoustic `DatasetInfo` records
       (`esc50`, `speech_commands`, `audioset`, `dcase2025_task1`) plus URI loaders (`"hf_audio:"`, `"local_audio:"`,
       `"dcase2025:"` / `"dcase2025_task1"`) in [`justdata.acoustic.datasets`](../../src/justdata/acoustic/datasets.py).
       Each task constant's value is its lowercase name (e.g. `"audio_classification_single_label"`), and the records
       pair `esc50` and `speech_commands` with the single-label task and the `audio_default_32k_logmel128` /
       `audio_default_16k_waveform` default presets, `audioset` with the multi-label task and
       `audioset_32k_10s_logmel128`, and `dcase2025_task1` with the single-label task and
       `dcase2025_task1_native_44k_1s`. The registered loaders take only `data_dir` and call
       `load_huggingface_audio_splits`, `load_local_audio_manifest_splits`, and `load_dcase2025_task1_splits` with their
       defaults (`audio_column="audio"`, `label_column="label"`, no `target_sample_rate` or `hf_audio_sampling_rate`,
       the default decode budget, `allow_ffmpeg=True`, `decode_audio=True`), so other columns, rates, budgets, or
       `decode_audio=False` require building the `RecordSource`s directly and passing them to `load()`.
     - [`justdata.acoustic.schema`](../../src/justdata/acoustic/schema.py) &
       [`justdata.acoustic.evals`](../../src/justdata/acoustic/evals.py): Export all 18 canonical schema constants
       (`AUDIO`, `CLIP_ID`, `DATASET`, `DURATION`, `END_TIME`, `EXAMPLE_ID`, `FEATURES`, `FILENAME`, `LABEL`,
       `METADATA`, `ORIGINAL_SAMPLE_RATE`, `PATH`, `SAMPLE_RATE`, `SOURCE_ID`, `SPLIT`, `START_TIME`, `WAVEFORM`,
       `WAVEFORM_LENGTH`) and `AudioSample` (adding `waveform_length: NotRequired[Any]` and widening v1.7.0
       `sample_rate: int` to `Any` and `duration: NotRequired[float]` to `NotRequired[Any]`) in
       [`schema.py`](../../src/justdata/acoustic/schema.py) with no `jax` import
       ([`host/adapters.py`](../../src/justdata/acoustic/host/adapters.py) imports and re-exports these constants);
       retain all 4 pure-NumPy metrics (`confusion_matrix`, `macro_classwise_accuracy`, `per_device_accuracy`,
       `per_scene_accuracy`) in [`evals.py`](../../src/justdata/acoustic/evals.py), unchanged from v1.7.0: inputs with
       more than one dimension are reduced by `argmax` over the last axis and others cast to `int64`;
       `macro_classwise_accuracy` and `confusion_matrix` default to `num_classes=10`, the former averaging only over
       classes present in `y_true` (`0.0` when none is) and the latter returning an `int64` `[num_classes, num_classes]`
       matrix that skips out-of-range pairs; `per_device_accuracy` and `per_scene_accuracy` return accuracies keyed by
       group in `str`-sorted order.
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
       `filter_by_metadata(**target_domain) & pre_filter`) when both are provided. `global_batch_size` only builds the
       default `LoaderOptions` when `loader_options is None` (a supplied `loader_options`, including its batch size, is
       used verbatim and any other type raises `TypeError`), a string `spec` resolves through `AudioPreset.from_preset`,
       an empty domain mapping adds no filter, and the module's `__all__` also re-exports `DCASE_CLASSES`, the device
       tables, and the four `parse_*` row parsers.
     - [`justdata.acoustic.stats`](../../src/justdata/acoustic/stats.py) &
       [`justdata.corruptions`](../../src/justdata/corruptions.py) (acoustic branch): Implement
       `compute_feature_stats(bundle, *, feature_key="features", axes: Sequence[str | int] = ("time",), groupby="device", cutpoint="device_frontend", allow_override=False)`
       (defaulting `feature_key="features"` because all acoustic frontends emit `"features"` at
       `cutpoint="device_frontend"` prior to final `output_key` layout remapping) enforcing
       `assert_stats_allowed(split, allow_override=allow_override)` on known DCASE splits or `DCASE2025RecordSource`
       instances before delegating to `justdata.jax.stats.compute_feature_stats`: it reads the `splits` and `sources`
       recorded in the source descriptor of `bundle.config` and, when splits are recorded, asserts each one that names a
       known DCASE split, or every one when a source label contains `"dcase2025"` (case-insensitive) or a
       `DCASE2025RecordSource` is reachable through the `_source` / `sources` attributes of the bundle source (so an
       unknown split on a DCASE source raises the plain `ValueError` of `assert_stats_allowed`), and otherwise asserts
       the `split` of each reachable `DCASE2025RecordSource`; wire
       `create_corruption_datasets(modality="acoustic", ...)` to
       `justdata.acoustic.corruptions.create_audio_corruption_datasets`.

1. **[`src/justdata/acoustic/corruptions.py`](../../src/justdata/acoustic/corruptions.py) [Create]**

   - **Type / Scope:** Non-`host/` acoustic corruption bundle builder, frozen corruption specs, and public re-exports.
   - **Proposed Changes:**
     - Define `CorruptedAudioSpec` (`corruption_domain: AudioDomain = "waveform"`, rejecting `"spectrogram"` with a
       `ValueError` that points to `create_audio_corruption_datasets`) and `CorruptedSpectrogramSpec`, and export both
       specs alongside `apply_audio_corruption`, `create_audio_corruption_datasets`, `get_audio_corruption`,
       `has_audio_corruption`, `list_audio_corruption_versions`, `list_audio_corruptions`, and
       `register_audio_corruption` via `__all__` (re-exporting the 6 JAX-free registry helpers from
       `justdata.acoustic.host.corruptions`, whose operator submodules register the `"2.0.0"`-versioned operators; no
       operator function is re-exported).
     - Implement `create_audio_corruption_datasets` with keyword parameters `corruption_types`, `severity=3`,
       `loader_options`, `corruption_domain: AudioDomain = "waveform"`, `corruption_configs=None`,
       `corruption_versions=None`, `data_dir: str | os.PathLike[str] | None = None`, `topology=None`, `cache=None`,
       `cache_dir: str | os.PathLike[str] | None = None`, `sidecar=None`, and `pre_filter=None` (prepending waveform
       corruptions before `host.augment` via `CorruptedAudioSpec`, whose tail plans compiled at
       `start_cutpoint="host_ready"` or `"device_frontend"` omit the transform because the cache they read was
       materialized from the full plan and already holds corrupted records, while their view descriptors still carry the
       corruption; rejecting `cache_dir` on waveform domain; and, on waveform domain, passing one corruption-independent
       base cache to every per-corruption `load()` through `justdata.core.cache._corruption_base_cache`, which resolves
       `cache.cutpoint="auto"` to `"host_preprocessed"` (the cutpoint upstream of the prepended corruption, so every
       corruption and severity shares one fingerprint) and raises `ValueError` for an explicit `"host_ready"` or
       `"device_frontend"`).
     - For `corruption_domain == "spectrogram"`, require `loader_options.mode == "eval"` and
       `topology.process_count == 1`, raise `ValueError` if both `cache` and `cache_dir` are `None` or both are
       supplied, require a caller `cache` to use `cutpoint="auto"` (`ValueError` otherwise) because the base always
       stores the full deterministic eval output, default `cache_dir` to
       `CachePolicy(Path(cache_dir) / "spectrogram_base", max_bytes=32 * 1024**3, max_examples=1_000_000)`, enforce
       `raw_waveform` rejection and `spec.output_key or default_output_key(spec.frontend)` lookup when
       `isinstance(spec, AudioPreset)` (falling back unconditionally to `output_key = "features"` for non-`AudioPreset`
       `PipelineSpec` subclasses), raise `ValueError` before materializing when the compiled eval `device_schema` has no
       `ArraySpec` at `output_key` or a resolved corruption's `corruption_max_input_rank` is below that field's
       per-example rank, materialize the full deterministic eval `DeviceStage` once via
       [`justdata.jax.etl`](../../src/justdata/jax/etl.py), apply host NumPy `apply_audio_corruption` via
       `CorruptedSpectrogramSpec` to that `output_key`, and attach an empty `DeviceStage(())` to each returned
       `PipelineBundle`.
     - `source`, `split`, and `spec` are positional; a `str` `corruption_types` returns one `PipelineBundle` and a
       sequence returns a list in the same order, and every returned bundle shares the caller's `sidecar`. The builder
       raises `TypeError` for a `spec` that is not a `PipelineSpec`, a `loader_options` that is not a `LoaderOptions`, a
       `corruption_types` that is neither a string nor a sequence, or non-mapping `corruption_configs` /
       `corruption_versions`, and `ValueError` for an invalid `severity`, an unknown `corruption_domain`, or an empty or
       non-string corruption name. The spectrogram base also raises `ValueError` for a `pre_filter` on an
       `AdmittedInventory` source or an eval plan with a stochastic host or device stage, fingerprints the
       `"spectrogram_eval_full"` plan descriptor returned by
       `describe_upstream_host_plan(base_plan, "spectrogram_eval_full", device_ops=device_ops)` with
       `froze_stochastic=False` (so `CachePolicy.allow_stochastic_freeze` has no effect), reuses a completed cache
       through `open_cached_store` when the fingerprint matches (raising `CacheError(code="incompatible")` when it
       differs), and loads each corruption as
       `load(cached_store, None, CorruptedSpectrogramSpec(...), cache=None, pre_filter=None)`.
     - Both specs inherit `_CorruptedAudioSpecBase` (subclassing `justdata.core.specs._WrappedPipelineSpecMixin`),
       validate the corruption name and version against the registry and the severity at construction
       (`CorruptedSpectrogramSpec` also a non-empty `input_key`, default `"features"`), freeze a mapping
       `corruption_config` into a sorted tuple of `(key, value)` pairs, and serialize it back as a mapping in `to_dict`,
       which also records the base spec's module-qualified class under `base_spec_type`; `from_dict` requires
       `base_spec_type` when `base_spec` is a mapping and resolves it via `resolve_pipeline_spec_class` among the loaded
       `PipelineSpec` subclasses or, for a name under `justdata.`, by importing its module and checking that the
       attribute is a `PipelineSpec` subclass, rejecting any other name. `CorruptedSpectrogramSpec.compile` declares the
       `input_key` leaf as `float32` in both schemas and supports only the `"host_ready"` cutpoint.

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
       `adapt_acoustic_sample` and the frozen `AdaptAcousticRecordTransform` (alias `NormalizeAcousticRecord`) share the
       keyword parameters `dataset`, `audio_key="audio"`, `label_key="label"`, `sample_rate_key="sample_rate"`,
       `path_key="path"`, `layout_hint="auto"`, `clip_value`, `default_sample_rate`, `max_samples`, and
       `allow_ffmpeg=True`. They take audio from `waveform`, else from `audio_key` (an array, an `array`/`waveform`
       mapping, a `{bytes, path}` mapping, raw bytes, or a path), else from `path_key`, decoding bytes and paths through
       `AudioDecoder`; for audio decoded from bytes or a path the decoded header sample rate is authoritative, and a
       declared record-level (`sample_rate_key` or `sampling_rate`) or payload-mapping (`sample_rate` or
       `sampling_rate`) rate that differs raises `ValueError`, while a raw array takes its rate from the record key,
       then the payload mapping, then `default_sample_rate`, raising `ValueError` when none is found;
       `to_float32_waveform` scales `int16` by `1 / 32768`, `int32` by `1 / 2**31`, and `uint8` as `(x - 128) / 128`,
       casts other dtypes unscaled, and then applies the optional symmetric `clip_value`; `layout_hint="auto"` keeps
       decoded audio as `[T, C]`, reads non-mapping objects exposing an `array` item as `[C, T]`, and otherwise lets
       `standardize_waveform_layout` (which returns `[T, C]`, expanding rank-1 input to `[T, 1]`) transpose a rank-2
       array only when `shape[0] <= 8` and `shape[-1] > 8`; `slice_waveform_window` keeps samples
       `[round(start_time * sr), round(end_time * sr))` (clamped to the clip) only when both times are set and
       `end_time > start_time`. The result holds only `waveform`, `sample_rate` (`int32`), `duration` (`float32`),
       `label` (when `label_key` is set and present), and `metadata` (the record's `metadata` updated with the
       non-`None` `make_audio_metadata` fields, with `example_id` falling back to `clip_id` and `filename` to the
       basename of the path); every other record key is dropped. `acoustic_source_adapter` (all defaults),
       `esc50_adapter` and `audioset_adapter` (setting `dataset`), and `speech_commands_adapter` (also
       `default_sample_rate=16000`) are exported helpers that no `DatasetInfo` or source loader attaches; inside `src/`,
       only `DCASE2025Task1Adapter` calls `adapt_acoustic_sample` (with `label_key=None`).
     - [`justdata.acoustic.host.decoding`](../../src/justdata/acoustic/host/decoding.py) &
       [`justdata.acoustic.host.resampling`](../../src/justdata/acoustic/host/resampling.py): Scope `AudioDecoder` to
       [`decoding.py`](../../src/justdata/acoustic/host/decoding.py) (sniffing magic bytes for
       WAVE/FLAC/OGG/MP4/WebM/AAC, sending `AV_EXTENSIONS` input to the optional `[acoustic-ffmpeg]` `av` demuxer and
       the rest to GIL-releasing `soundfile` with `LibsndfileError` fallback to `av`, and enforcing a 256 MiB /
       67,108,864 total `float32` sample budget, `_MAX_DECODED_AUDIO_SAMPLES = 67_108_864`, via header inspection,
       bounded chunk reads, and array-payload size checks); implement direct `soxr` (`quality="HQ"`) resampling in
       [`resampling.py`](../../src/justdata/acoustic/host/resampling.py). The two modules also export the
       `DecodeAudioTransform` / `ResampleAudioTransform` host transforms, the functional
       `decode_audio_{bytes,file,payload}`, `decode_wav_{bytes,file}`, and `resample_{waveform,sample}` helpers, and the
       `MAX_DECODED_AUDIO_{BYTES,SAMPLES}` constants (also exported as `_MAX_DECODED_AUDIO_{BYTES,SAMPLES}`), the
       `SOUNDFILE_EXTENSIONS` and `AV_EXTENSIONS` sets, and the `ResampleMethod` alias (`configs.ResamplerMode`) with
       its `VALID_RESAMPLE_METHODS` set.
       `AudioDecoder(max_samples=67_108_864, desired_channels=None, allow_ffmpeg=True)` rejects a `max_samples` that is
       a `bool`, not an `int`, non-positive, or above `MAX_DECODED_AUDIO_SAMPLES` (`None` selects the default; the
       budget can only be lowered, and `DecodeAudioTransform`, `PreprocessWaveformTransform`,
       `AdaptAcousticRecordTransform`, the `decode_audio_*` / `decode_wav_*` helpers, and the `hf_audio:`,
       `local_audio:`, and DCASE 2025 sources validate it the same way) and a `bool`, non-`int`, or non-positive
       `desired_channels` (`None` allowed) with `ValueError`, and a non-`bool` `allow_ffmpeg` with `TypeError`; every
       decode path returns a contiguous `float32 [T, C]` waveform and an `np.int32` sample rate, keeping the first
       `desired_channels` channels or zero-padding missing ones. `decode_bytes` rejects non-bytes-like (`TypeError`) and
       empty (`ValueError`) input; `decode_file` raises `FileNotFoundError` when the path is not a regular file and
       sniffs the first 16 bytes only when the hint or suffix is not in `SOUNDFILE_EXTENSIONS`. `soundfile` reads in
       chunks of at most `_CHUNK_FRAMES = 65_536` frames. The ADTS check (`0xFF` followed by a byte whose high nibble is
       `0xF`) also matches MPEG-1/2 audio frame sync, so MP3 streams without an ID3 tag are routed to `av`.
       `decode_payload` sends bytes-like payloads to `decode_bytes` and `str` / `os.PathLike` to `decode_file`; for a
       mapping it decodes `"bytes"`, else `"path"` when neither `"array"` nor `"waveform"` is set (the path suffix
       serving as the default format hint for both), else the `"array"` / `"waveform"` array with the rate from
       `"sampling_rate"`, then `"sample_rate"`, then `fallback_sample_rate`; other indexable objects are read as HF
       decoder outputs (channel-first `["array"]`, rate from `["sampling_rate"]` or `fallback_sample_rate`), and plain
       arrays use `fallback_sample_rate`, raising `ValueError` when no rate is available or an array exceeds
       `max_samples`. `decode_wav_{bytes,file}` force `allow_ffmpeg=False` with a `".wav"` hint.
       `DecodeAudioTransform(audio_key="audio", path_key="path", output_key="waveform", sample_rate_key="sample_rate", max_samples=67_108_864, desired_channels=None, allow_ffmpeg=True, format_hint=None)`
       is deterministic, requires non-empty string keys (`ValueError`), decodes the first non-`None` of
       `sample[output_key]`, `sample[audio_key]` (both through `decode_payload`, array payloads taking their rate from
       `sample[sample_rate_key]` or `sample["sampling_rate"]`), and `sample[path_key]` (through `decode_file`), drops
       `audio_key` when it differs from `output_key`, and writes the waveform and `np.int32` rate.
       `resample_waveform(waveform, original_sample_rate, target_sample_rate, method="soxr", *, quality="HQ")` accepts
       rank-1 `[T]` or rank-2 `[T, C]` input and positive integer rates (`bool` rejected), raises `ValueError` for a
       `quality` outside `ResampleQuality` (checked before the identity and equal-rate short-circuits) and for
       `method="identity"` whenever the rates differ, and returns the input as contiguous `float32` when the rates match
       or the waveform is empty;
       `resample_sample(sample, *, target_sample_rate, method="soxr", quality="HQ", waveform_key="waveform", sample_rate_key="sample_rate")`
       returns a copy with the resampled waveform and the `np.int32` target rate, and
       `ResampleAudioTransform(target_sample_rate, method="soxr", quality="HQ", waveform_key="waveform", sample_rate_key="sample_rate")`
       is its deterministic transform, validating `method` against `VALID_RESAMPLE_METHODS` and `quality` against
       `ResampleQuality` at construction (`ValueError`).
     - [`justdata.acoustic.host.channel`](../../src/justdata/acoustic/host/channel.py),
       [`justdata.acoustic.host.preprocessing`](../../src/justdata/acoustic/host/preprocessing.py),
       [`justdata.acoustic.host._signal`](../../src/justdata/acoustic/host/_signal.py) &
       [`justdata.acoustic.host.segment`](../../src/justdata/acoustic/host/segment.py): Implement the 7 pure-NumPy
       channel-strategy names (`mono_mean`, `mono_mix`, `mono_left`, `mono_right`, `first`, `index`, `keep`; 5
       implementations, with `mono_mean` aliasing `mono_mix` and `mono_left` aliasing `first`; declared by the
       `ChannelStrategy` alias and its `VALID_CHANNEL_STRATEGIES` set), plus `ChannelSelectTransform` (a standalone
       transform over `waveform_key="waveform"` that `AudioPreset.compile` does not use); `mono_mean` averages channels
       in `float64`, `mono_right` returns channel 1 and falls back to channel 0 for mono input, and `index` accepts
       negative Python-style indices, raising `IndexError` out of range and `TypeError` for a non-integer
       `channel_index`; `AudioPreprocessConfig.channel_strategy` exposes only `mono_mean`, `mono_left`, `mono_right`,
       and `keep` to presets), `PreprocessWaveformTransform` (built by `PreprocessWaveformTransform.from_config`, which
       the exported `make_preprocessing` wraps; combining, in order, `soxr` resampling, channel selection via
       `apply_channel_strategy`, `remove_dc_offset`, `normalize_waveform` `"none"`/`"peak"`/`"rms"` (the
       `WaveformNormMode` alias) rejecting `"lufs"` with `ValueError`, and `clip_value` inside `HostStage.preprocess` in
       [`preprocessing.py`](../../src/justdata/acoustic/host/preprocessing.py); `remove_dc_offset` subtracts each
       channel's mean (accumulated in `float64`), `"peak"` divides by `max(max(|x|), 1e-8)` and `"rms"` by
       `max(sqrt(mean(x**2)), 1e-8)` over all samples and channels, and `clip_value` clips to
       `[-clip_value, clip_value]`; the transform's `layout_hint="auto"`, `max_samples=67_108_864`, and
       `allow_ffmpeg=True` fields have no `AudioPreprocessConfig` counterpart, so `from_config` leaves them at these
       defaults for every preset, while `AudioPreprocessConfig.dtype` (`"float32"`), `waveform_range` (`"[-1,1]"`), and
       `cache_after_resample` are read by no transform (the first two name the only output it produces); for audio
       decoded from bytes or a path the decoded header sample rate is authoritative, and a declared record-level
       (`sample_rate` or `sampling_rate`) or `audio`-mapping (`sample_rate` or `sampling_rate`) rate that differs raises
       `ValueError`, while a raw array takes its rate from the record level, then the `audio` mapping, raising
       `ValueError` when neither is set; the output drops the raw `audio` payload, replaces `waveform`, `sample_rate`,
       and `duration`, keeps every other key, and adds `original_sample_rate`, `original_duration`, `num_channels`,
       `channel_strategy`, and `duration` to `metadata`), shared DSP and seeding helpers `SeedLike`, `_EPS = 1e-8`,
       `_resolve_rng`, `_as_tc`, `_restore_rank`, `_quantize_unit`, `_mulaw_roundtrip`, `_compress_drc_db`,
       `_colored_noise_from_rng`, `_fit_length`, `_convolve_channels` (`np.fft.rfft`/`irfft`), `_normalize_noise`,
       `_add_at_snr`, `_pink_noise`, and `_resize_time` ([`_signal.py`](../../src/justdata/acoustic/host/_signal.py):
       `_resolve_rng` resolves an explicit `Generator` or deterministic `PCG64` seed and raises `ValueError` when
       neither is supplied; `_as_tc` / `_restore_rank` normalize `[T]` / `[T, C]` audio and restore original rank with
       optional mono squeezing; `_quantize_unit`, `_mulaw_roundtrip`, `_compress_drc_db`, and `_colored_noise_from_rng`
       are shared across waveform augmentations and corruptions; `_fit_length` trims or right-zero-pads rank-1/2 audio
       to `max(target, 1)` samples; `_convolve_channels` computes the full linear convolution with a zero-padded
       power-of-two `float64` rFFT (scaling directly for a one-tap IR, an empty IR acting as a unit impulse) and keeps
       `T` samples starting at `argmax|ir|` when `compensate_delay=True` or at `(len(ir) - 1) // 2` otherwise;
       `_normalize_noise` mean-centers and divides by `max(RMS, _EPS)`; `_add_at_snr` adds
       `noise * sqrt(P_signal / (P_noise * 10^(snr_db / 10)))` from global `float64` powers, adding nothing when the
       noise power is zero; `_pink_noise` weights the rFFT of white noise by `1/sqrt(k)` with a zeroed DC bin and
       renormalizes to unit RMS; and `_resize_time` samples half-pixel centers `(i + 0.5) * T / target - 0.5`,
       interpolating linearly when upsampling and applying an antialiased triangle filter of half-width `T / target`
       when downsampling), and [`segment.py`](../../src/justdata/acoustic/host/segment.py) (`segment_waveform`,
       `SegmentWaveformTransform`, running *after* waveform augmentations in `HostStage.augment`, targeting
       `segment.clip_duration * sr` for non-AST presets, emitting `waveform_length: int32`, zero-padding short clips
       `<= n_fft // 2` up to `n_fft // 2 + 1` before reflect STFT framing, and sizing AST static waveform buffers to
       `T = max(int(round(input_duration * sr)), (target_length - 1) * hop_length + win_length)` with
       `waveform_length = min(raw_len, T)` for `"zero"` padding and `T` for `"repeat"`/`"reflect"` padding of a
       non-empty clip, where `"full"` mode (the built-in AST presets' `train_mode` and `eval_mode`) keeps the first `T`
       samples of a longer clip; the reflect-length guard is exposed as `min_reflect_stft_length` /
       `ensure_min_reflect_length` alongside `pad_waveform` and the `VALID_PAD_MODES`, `VALID_PAD_POSITIONS`,
       `VALID_TRAIN_MODES`, `VALID_EVAL_MODES`, and `VALID_DURATION_POLICIES` constants).
       `segment_waveform(audio, sample_rate, config, *, is_training, rng=None, seed=None, static_length=None, min_reflect_n_fft=None, squeeze_mono=False)`
       reads `SegmentStrategyConfig` fields from a dataclass or mapping, targets `static_length` when set or else
       `round(clip_duration * sample_rate)` samples, and resolves the effective mode from `duration_policy`, which
       overrides `train_mode`/`eval_mode` and `pad_mode`: `"keep_1s"` forces `"full"`, `"pad_to_model_duration"` forces
       `"pad_or_crop"` with `"zero"` padding, `"tile_to_model_duration"` and `"repeat_pad_to_model_duration"` force
       `"pad_or_crop"` with `"repeat"` padding, `"sliding_windows"` forces `"sliding"`, and `"none"` uses `train_mode`
       or `eval_mode`; a training `"sliding"` mode raises `ValueError` unless `allow_train_sliding=True`. `"full"` keeps
       the clip unchanged without `static_length`, and with it keeps the first `static_length` samples of a longer clip
       and pads a shorter one per `pad_mode` / `pad_position`, `"random_crop"` draws a start in `[0, T - target]`,
       `"center_crop"` and `"pad_or_crop"` start at `(T - target) // 2`, `"multi_crop"` starts `num_views` windows at
       `round(linspace(0, T - target, num_views))` (the center start when `num_views == 1`), and `"sliding"` steps by
       `sliding_hop_duration` (default `clip_duration`) and always appends a final window ending at the clip end.
       `pad_waveform(audio, target_samples, pad_mode="zero", *, pad_position="right", rng=None, seed=None)` pads with
       zeros, circular repetition, or mirror reflection (zeros for clips of at most one sample), placing the deficit on
       the right, `deficit // 2` before the clip for `"center"`, or at a drawn offset for `"random"`. `pad_waveform` and
       `segment_waveform` raise `ValueError` when they must draw a random crop start or a random pad offset (a positive
       deficit) and neither `rng` nor `seed` is given; deterministic modes and positions need neither, and
       `generate_eval_views`, which takes no `rng` or `seed`, therefore rejects `pad_position="random"` with a positive
       deficit. `waveform_length` counts valid samples: the unpadded length under `"zero"` padding, the full target
       under `"repeat"`/`"reflect"` padding of a nonempty clip (in every crop mode and in `"full"` mode with
       `static_length`), the raw length `T` in `"full"` mode without `static_length`, and the maximum over views for
       `multi_crop`/`sliding`; the reflect-length guard runs after crop/pad and leaves it unchanged. View metadata holds
       `view_start_time` and `view_end_time` (`float32` seconds) and `view_index`; `SegmentWaveformTransform` writes
       them as scalars into `metadata` for single-view modes or emits them as the per-sample `"view_metadata"` mapping
       for `multi_crop`/`sliding`, sets `metadata["original_duration"]` from the input `duration` when absent, and
       rewrites `duration` from the output length.
       `SegmentWaveformTransform(clip_duration, train_mode="random_crop", eval_mode="center_crop", pad_mode="zero", pad_position="right", num_views=1, sliding_hop_duration=None, allow_train_sliding=False, duration_policy="none", is_training=True, static_length=None, min_reflect_n_fft=None, audio_key="waveform", squeeze_mono=False, allow_sliding=False)`
       is built by `from_config` (which rejects `drop_short=True` and a non-`None` `min_duration`), exposes
       `effective_mode`, and is stochastic when the effective mode is `"random_crop"` or when `pad_position="random"`
       can pad (any mode but `"full"`, or `"full"` with `static_length`).
       `ast_waveform_buffer_length(input_duration, sample_rate, target_length, *, hop_length=160, win_length=400)`
       computes the AST buffer length above.
     - [`justdata.acoustic.host.eval_views`](../../src/justdata/acoustic/host/eval_views.py) &
       [`justdata.acoustic.host.metadata`](../../src/justdata/acoustic/host/metadata.py): In static batched
       `PipelineBundle`s, `AudioPreset.compile` rejects `sliding` segmentation (`"sliding"` `train_mode`/`eval_mode` for
       the compiled mode, or `duration_policy="sliding_windows"`) with `ValueError`, and the `SegmentWaveformTransform`
       it builds emits rank-4 `[B, V, T, C]` (plus `"view_metadata"`) for eval `multi_crop` under
       `duration_policy="none"`; host-level `sliding` stays available via `generate_eval_views`, `segment_waveform`,
       `make_eval_views(..., allow_sliding=True)`, and `SegmentWaveformTransform(..., allow_sliding=True)`.
       [`eval_views.py`](../../src/justdata/acoustic/host/eval_views.py) exports the standalone static-view
       `AudioEvalViewsTransform` (aliased as `EvalViewsTransform` and `MultiCropEvalViewsTransform`, with fields typed
       by the `StaticEvalMode` and `StaticPadPosition` aliases; `AudioPreset.compile` does not build it) and
       `validate_static_eval_views`, which the transform calls to reject `sliding`; port `MetadataEncoder` from v1.7.0's
       TensorFlow `acoustic/metadata.py` to pure NumPy and add the `EncodeAcousticMetadataTransform` host transform and
       the `project_acoustic_metadata` helper in [`metadata.py`](../../src/justdata/acoustic/host/metadata.py), which
       re-exports `python_value`, `stable_int64_hash`, `numeric_metadata`, `MetadataMode`, and `VALID_METADATA_MODES`
       from [`justdata.core.metadata`](../../src/justdata/core/metadata.py) and wraps the core `apply_metadata_mode`
       with mode validation and a copy of the input sample. `AudioEvalViewsTransform` defaults `eval_mode="multi_crop"`
       (matching its `MultiCropEvalViewsTransform` alias), while its `from_config` fills a missing `eval_mode` with
       `"center_crop"` and a missing `pad_position` with `"right"` (the `segment_waveform` defaults); it rejects
       `pad_position="random"` with `ValueError`, emits `[V, T]` / `[V, T, C]` views plus `"view_metadata"` only for
       `multi_crop` under `duration_policy="none"`, and otherwise records the single view's `view_start_time`,
       `view_end_time`, and `view_index` in `metadata`. `make_eval_views` returns
       `AudioEvalViewsTransform.from_config(...)` unless `allow_sliding=True`, which returns a nested closure that
       cannot be pickled into spawned Grain workers. `MetadataEncoder` maps the first present key of each field pair
       (`device_id`/`device`, `scene_id`/`scene`, `city_id`/`city`, `split_id`/`split`, `dataset_id`/`dataset`) to an
       `int32` vocabulary index learned by `fit` (from example mappings, skipping numeric values, or from a
       `{field: [values]}` vocabulary), passes integer values through, and encodes missing or unknown values as `-1`;
       `encode` also emits `is_known_device`, `source_id_hash = stable_int64_hash(source_id)`, and an `int64`
       `example_id` (hashing `"{dataset}::{split}::{clip_id}"` when all three exist, else the integer `example_id` or
       its hash). `project_acoustic_metadata` and `EncodeAcousticMetadataTransform` (default
       `metadata_mode="numeric_only"`) merge these codes into `metadata` (when an `encoder` is given) before applying
       the mode; no built-in preset compiles either, since `LoaderOptions.metadata_mode` owns runtime projection. Keep
       [`acoustic/host/__init__.py`](../../src/justdata/acoustic/host/__init__.py) and
       [`acoustic/host/sources/__init__.py`](../../src/justdata/acoustic/host/sources/__init__.py) lazy via
       `bind_lazy_exports` over `_SUBMODULE_EXPORTS`. The host package's `_SUBMODULE_EXPORTS` maps exactly the 135 names
       of its dynamically built `__all__` to their defining submodules (every public `__all__` name of `adapters`,
       `channel`, `decoding`, and `resampling`, and a subset of `corruptions`, `eval_views`, `metadata`,
       `preprocessing`, `segment`, `sources`, and `waveform_augment`), caches each resolved name in the module globals,
       and builds `__dir__` from `globals()`, lazy names, and `__all__`. The `Literal` aliases and `VALID_*` sets of
       those submodules (`WaveformNormMode`, `StaticEvalMode`, `StaticPadPosition`, the segment aliases and constants,
       `MetadataMode`, `VALID_METADATA_MODES`, `NoiseKind`, `ShiftMode`, `CodecKind`), the corruption registry types and
       helpers other than `AudioCorruptionTransform`, `apply_audio_corruption`, `get_audio_corruption`,
       `has_audio_corruption`, `list_audio_corruption_versions`, `list_audio_corruptions`, and
       `register_audio_corruption` (for example `DEFAULT_AUDIO_CORRUPTION_VERSION`, `SeedKey`,
       `resolve_audio_corruption_version`, and the operator modules), and `source_cache_dir` are imported from their
       submodules.
     - [`justdata.acoustic.host.waveform_augment`](../../src/justdata/acoustic/host/waveform_augment.py) &
       [`justdata.acoustic.host.corruptions`](../../src/justdata/acoustic/host/corruptions/__init__.py): Export 28
       waveform-augmentation names (the `HostTransform` classes `RandomGain`, `RandomTimeShift`, `AdditiveNoise`,
       `RandomClipping`, `DynamicRangeCompression`, `RIRConvolution`, `SpeedPerturb`, `CodecSimulation`,
       `PolarityInversion`, `RandomCrop` plus functional/builder helpers `apply_waveform_augmentations`,
       `build_waveform_augment_transforms`, `normalize_waveform_augment_specs`, `colored_noise`, `make_colored_noise`,
       and the functional forms `random_gain`, `time_shift`, `additive_noise`, `random_clipping`, `rir_convolution`,
       `speed_perturb`, `codec_simulation`, `polarity_inversion`, `random_crop`, and `dynamic_range_compression`, plus
       the `NoiseKind`, `ShiftMode`, and `CodecKind` aliases re-exported from `configs.py`; of these, the 14 functions
       other than `build_waveform_augment_transforms` port the v1.7.0 TensorFlow `acoustic/augment/waveform.py` exports,
       whose `make_waveform_augmentation_stage` stage builder is dropped in favor of
       `build_waveform_augment_transforms`; the corruption registry also exports `RegisteredAudioCorruption`,
       `SeverityTable`, `CorruptionDomain` (the `configs.AudioDomain` alias, also used by the batch mixers'
       `input_kind`), `AudioCorruptionFn`, `SeedKey`, `SeedLike`, `identity_corruption`, and, in its `__all__` only, 15
       `_`-prefixed internal shape, DSP, seed, severity, and metadata helpers; the package exports the seven operator
       submodules `codec`, `device`, `dynamics`, `filters`, `noise`, `reverb`, and `timefreq` by name; and each operator
       module exports its severity constants), and port the 17 unversioned v1.7.0 TensorFlow audio corruption operators
       (`codec_compression`, `resampling_degradation`, `device_ir`, `clipping`, `dynamic_range_compression`, `low_pass`,
       `high_pass`, `band_pass`, `equalization_tilt`, `additive_white_noise`, `additive_pink_noise`,
       `additive_brown_noise`, `background_noise`, `reverb_rir`, `time_stretch`, `pitch_shift`, `packet_dropout_gaps`)
       to pure NumPy with no `justdata.jax` imports, registering them with the new deterministic `identity` baseline as
       18 `2.0.0`-versioned operators selected through the new `DEFAULT_AUDIO_CORRUPTION_VERSION` and
       `resolve_audio_corruption_version`, with `corruption_uses_randomness` returning whether an operator draws random
       numbers. `normalize_waveform_augment_specs` accepts `None`, a name string, a mapping with a `"name"` key, a
       `{name: value}` mapping (skipping `None` / `False` values, `True` meaning defaults, a mapping value merged as
       parameters, and any other value passed as `"config"`), or a sequence of these, canonicalizing the
       `random_time_shift` alias to `time_shift`. The 12 `WaveformAugmentName` values (`random_gain`, `time_shift`,
       `random_time_shift`, `random_crop`, `additive_noise`, `colored_noise` (pink by default), `polarity_inversion`,
       `random_clipping`, `dynamic_range_compression`, `rir_convolution`, `speed_perturb`, `codec_simulation`) also
       select the waveform augmentations among the top-level `AudioPreset.train_augment` keys when it has no
       `"waveform"` key. `build_waveform_augment_transforms` compiles one transform per spec, each receiving its own
       record-addressed generator, while the functional `apply_waveform_augmentations` threads one generator through
       every op in order. The functional helpers require `rng` or `seed` before any random draw and raise `ValueError`
       otherwise: each functional form when `prob > 0`, `make_colored_noise` always, and `apply_waveform_augmentations`
       when augmentation is enabled and the normalized spec list is non-empty. `build_waveform_augment_transforms`
       rejects a parameter key the transform does not accept, top-level or inside `config`, with a `ValueError` from the
       transform's `from_config` naming the transform and the unknown keys, and `apply_waveform_augmentations` rejects
       an unknown top-level key with a `TypeError`. Transform defaults are
       `RandomGain(prob=0.5, min_db=-12.0, max_db=12.0)`,
       `RandomTimeShift(prob=0.5, max_shift_seconds=0.5, mode="roll", shift_samples=None)`,
       `RandomCrop(target_length=None, crop_duration=None, prob=1.0)`,
       `AdditiveNoise(prob=0.5, snr_db_min=5.0, snr_db_max=30.0, noise_kind="white")`, `PolarityInversion(prob=0.5)`,
       `RandomClipping(prob=0.2, min_threshold=0.2, max_threshold=1.0)`,
       `DynamicRangeCompression(prob=0.3, threshold_db_min=-30.0, threshold_db_max=-6.0, ratio_min=2.0, ratio_max=8.0, eps=1e-8)`,
       `RIRConvolution(prob=0.3, rir=None, rir_dataset=None, normalize_ir=True, compensate_delay=True)`,
       `SpeedPerturb(prob=0.3, rates=(0.9, 1.0, 1.1))`, and `CodecSimulation(prob=0.2, codec="mulaw")`, each with
       `waveform_key="waveform"`; `shift_samples`, `eps`, and `rir` have no `*Config` counterpart, `RandomCrop` and
       `PolarityInversion` have no `*Config` class, and a `rir_dataset` without an explicit `rir` raises `ValueError`. A
       transform is stochastic when `prob > 0.0` (returning the sample unchanged otherwise); the apply draw is skipped
       at `prob` `0` or `1`, and equal range bounds skip the parameter draw. The synthetic RIR is a unit impulse
       followed by 63 `N(0, 0.05)` taps under `exp(-linspace(0, 4))` decay, L2-normalized when `normalize_ir`;
       `codec="mulaw"` and `"alaw"` round-trip μ-law (μ = 255) and A-law (A = 87.6) through 256 quantization levels, and
       `"mp3_proxy"` applies a `[0.2, 0.6, 0.2]` smoothing FIR and 128-level quantization; speed perturbation resizes to
       `round(T / rate)` samples (at least 1) with `_resize_time` and trims or zero-pads back to `T`. Every transform
       clamps an existing `waveform_length` to the output length and recomputes an existing `duration` when
       `sample_rate` is present.
     - `justdata.acoustic.host.sources`: Implement [`hf.py`](../../src/justdata/acoustic/host/sources/hf.py)
       (`HFAudioRecordSource`, `load_huggingface_audio_splits`, forcing `Audio(decode=False)` and deferring
       `soundfile`/`soxr` imports to record-decode calls so importing
       [`justdata.acoustic.host.sources.hf`](../../src/justdata/acoustic/host/sources/hf.py) in an `[hf]`-only venv
       requires only `datasets`), [`local.py`](../../src/justdata/acoustic/host/sources/local.py)
       (`LocalAudioRecordSource`, `load_local_audio_manifest_splits`, resolving directory `manifest.{csv,jsonl}` /
       `metadata.{csv,jsonl}`, reading CSV/TSV/TAB/JSONL via
       [`_manifests.py`](../../src/justdata/acoustic/host/sources/_manifests.py), raising `ValueError` when any of the
       seven `path`, `label`, `split`, `clip_id`, `source_id`, `start_time`, or `end_time` header columns is missing or
       a row has no path or label, and filling empty cells from alias columns or defaults: `split` from
       `subset`/`partition` or the requested split, `path` from `audio_path`/`filename`/`file`, `label` from
       `scene_label`/`event_label`/`target`, `clip_id` from `segment_id` or the filename stem, `source_id` from
       `recording_id`/`device`, and empty times as `0.0`), and JAX-free
       [`dcase2025.py`](../../src/justdata/acoustic/host/sources/dcase2025.py) (resolving a manifest directory to the
       first existing `manifest.csv`, `metadata.csv`, `dcase2025_task1.csv`, `manifest.tsv`, `metadata.tsv`,
       `manifest.jsonl`, or `metadata.jsonl`; with [`_dcase.py`](../../src/justdata/acoustic/host/sources/_dcase.py)
       re-exporting `DCASE_CLASSES` from [`presets.py`](../../src/justdata/acoustic/presets.py)) providing
       `DCASE2025RecordSource`, `DCASE2025Task1Adapter`, `dcase2025_task1_adapter`, `load_dcase2025_task1_splits`,
       manifest/row parsers `parse_scene_from_row`, `parse_device_from_row`, `parse_city_from_row`, and
       `parse_source_recording_id`, device/split tables `known_train_devices`, `real_devices`, `simulated_devices`, and
       `allow_stats_on_split`, `SplitLeakageError`, and `assert_stats_allowed`; the package also re-exports
       `source_cache_dir` from [`justdata.core.sources`](../../src/justdata/core/sources.py).
     - `hf_audio:<name>` loads each requested split with
       `datasets.load_dataset(name, split=split, cache_dir=source_cache_dir(data_dir, "hf", "acoustic"))`, raises
       `ValueError` when the audio column or (unless `label_column=None`) the label column is missing, and resamples
       each record with `soxr` on read when its rate differs from `target_sample_rate` (else `hf_audio_sampling_rate`).
       Its records hold a `float32` `[T, C]` `waveform`, `sample_rate`, `duration`, `metadata` (`dataset`, `split`,
       `example_id` from the `id` column or the row index, `filename` from the audio path, `original_sample_rate`,
       `duration`), and, when the label cell is present and not `None`, `label` normalized to `int64` for integers and
       booleans, `float32` for floats, `str` otherwise, and the matching array type for sequences; cells carrying
       `bytes` decode through `AudioDecoder.decode_bytes` (with the path suffix as format hint), cells with only a
       `path` through `AudioDecoder.decode_file`, and in-memory arrays are bounded by the same sample budget and must
       carry their own `sampling_rate` (`ValueError` otherwise, even with a `target_sample_rate`).
     - `local_audio:<path>` and `dcase2025:<path>` resolve a relative manifest path against `data_dir` when that
       candidate exists or the bare path does not, and relative audio paths against the manifest directory first and
       `data_dir` second; an empty `local_audio:` or `dcase2025:` path uses `data_dir` (raising `ValueError` without
       one), and `dcase2025_task1` reads the manifest from `data_dir`; any other name extending `dcase2025_task1` (such
       as `dcase2025_task1:/x.csv`) raises `ValueError` pointing to `dcase2025:<path>`. In both loaders a manifest whose
       rows all lack a `split` / `subset` / `partition` value serves every row to each requested split, and a manifest
       mixing rows with and without one raises `ValueError` naming the first split-less row. In both loaders the decoded
       audio is sliced to `[start_time, end_time]` when `end_time > start_time`. `local_audio:` sets
       `metadata["dataset"]` to the manifest file stem, types a split's labels as `int` only when every label in it is
       an integer (`str` otherwise), and with `decode_audio=False` returns the manifest metadata and label without
       opening the file.
     - DCASE rows match column names case-insensitively and treat `""`, `none`, `null`, `nan`, `n/a`, and `na` as
       missing; the scene comes from the first non-missing value among `scene_label` / `scene` / `scene_name` /
       `class_name` (or, when all are missing, `label` / `target`), and when that value is neither a class name nor an
       in-range class index, from a class name in the filename, and an unparsable scene yields `scene_id = -1` and, when
       other records of the split are labelled, `label = -1` (as in v1.7.0); the device comes from `device` /
       `device_id` / `recording_device` / `source_device` / `domain`, else the last device token in the filename, else
       `"unknown"` on the `eval` split, raising `ValueError` otherwise; the city comes from `city` / `recording_city` /
       `location_city`, else (when a scene is parsed) the first filename stem token, after dropping a leading scene name
       when present, if it is neither a device nor a number. `DCASE2025RecordSource.get_record_metadata` returns 19 keys
       (`path`, `split`, `dataset`, `example_id`, `clip_id`, `source_id`, `start_time`, `end_time`, `filename`,
       `scene_label`, `scene_id`, `device`, `device_type` (`"real"`, `"simulated"`, or `"unknown"`), `is_known_device`,
       `city`, `location_id`, `segment_id`, `source_recording_id`, `fold`). The device tables are
       `known_train_devices = {A, B, C, S1, S2, S3}`, `real_devices = {A, B, C, D}`, and
       `simulated_devices = {S1, ..., S10}`, and `allow_stats_on_split` allows `dev_train_25` and forbids `dev_test` and
       `eval`; `assert_stats_allowed` raises a plain `ValueError` for a split missing from that table (even with
       `allow_override=True`) and `SplitLeakageError` for a forbidden split, which `allow_override=True` turns into a
       logged warning plus a `RuntimeWarning`. [`_manifests.py`](../../src/justdata/acoustic/host/sources/_manifests.py)
       exports `_read_manifest` (reading `.jsonl` line by line, skipping blank lines, `.tsv` and `.tab` with the tab
       dialect, and any other suffix as comma-separated CSV, mapping `None` cells to `""` and every value to `str`),
       `_require_uniform_split_values`, `_resolve_manifest_audio_path`, and `_decode_manifest_audio_record` (shared by
       `local.py` and `dcase2025.py`).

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
       `precision=jax.lax.Precision.HIGHEST` (the unnormalized DCT-II scaled by `1 / sqrt(2M)` that v1.7.0's
       `tf.signal.mfccs_from_log_mel_spectrograms` applies, with no orthonormal rescaling of `k=0`;
       [`test_frontend_mfcc_pcen.py`](../../tests/acoustic/test_frontend_mfcc_pcen.py) checks all bins including `k=0`
       against the same formula evaluated in `np.float64` with `rtol=1e-5, atol=1e-6`). Implement all 5 certified
       frontend families (AST, EfficientAT/DyMN, PaSST, CED, PANNs Cnn14) plus STFT, Mel, LogMel, MFCC, PCEN
       (`jax.lax.scan`), and Kaldi fbank with every spectrum-by-mel and DCT matmul at
       `precision=jax.lax.Precision.HIGHEST` (STFT is a `jnp.fft.rfft` with no matmul), `waveform_length`-masked AST DC
       removal, and `valid_frames` zero-masking
       (`valid_frames = jnp.where(waveform_length >= win_length, (waveform_length - win_length) // hop_length + 1, 0)`,
       masking `frame_idx >= valid_frames` to `0.0`). The frontend modules also export their functional kernels
       (`frame_signal`, `precomputed_window`, `reflect_or_constant_pad`, `ensure_waveform_tc`, `stft_magnitude`,
       `stft_power_spectrogram`, `mel_weight_matrix`, `apply_mel_filterbank`, `mel_power`, `mel_spectrogram`,
       `compress_log`, `logmel`, `mfcc`, `mfccs_from_log_mel_spectrograms`, `pcen_compression`, `pcen_mel`,
       `kaldi_fbank`, `compute_num_frames`, `ast_kaldi_fbank`, the re-exported `efficientat_logmel`, and `raw_waveform`,
       which casts to `float32` `[T, C]` and applies the configured `FrontendConfig.norm` unless `apply_norm=False`).
     - Frontend op contracts: `DEVICE_FRONTENDS` is a plain module-level `dict` keyed by the 9 `FrontendName` values
       (`raw_waveform`, `ast_kaldi_fbank`, `stft_magnitude`, `mel_power`, `logmel`, `efficientat_logmel`, `kaldi_fbank`,
       `mfcc`, `pcen_mel`), and `get_device_frontend` raises `ValueError` for any other name. `AcousticFrontendOp`,
       `ASTKaldiFbankOp`, and `EfficientATLogMelOp` store the frontend config as a plain `dict`, accept `[B, T]` /
       `[B, T, C]` waveforms or, with `has_view_axis=True` or a rank-4 input, `[B, V, T]` / `[B, V, T, C]` (`vmap` over
       `B` and `V`), and pass `ast_kaldi_fbank` a `waveform_length` of shape `[B]` (shared by all views) or `[B, V]`;
       their `to_dict()` (the frontend `dict`, `apply_norm` where the op has it, the input and output keys, and
       `has_view_axis`) is the `config` that `_describe_transform` records, so it enters the `device_frontend` cache
       fingerprint. The spectrogram augmentation, `Patchout`, normalization, layout, label, AST pad/crop, SpecAugment,
       normalize, and noise ops, and the batch mixers return the batch unchanged when their input key is absent, whereas
       `AcousticFrontendOp`, `ASTKaldiFbankOp`, and `EfficientATLogMelOp` raise `KeyError` naming `waveform_key` and the
       batch keys when `waveform_key` is absent.
     - STFT ([`stft.py`](../../src/justdata/acoustic/device/frontends/stft.py)): the `STFTConfig` defaults
       (`window="hann"`, `window_periodic=True`, `center=True`, `pad_mode="reflect"`, `power=2.0`, `normalized=False`,
       `onesided=True`, `eps=1e-10`) also fill mapping configs; windows span `win_length` (denominator `win_length` when
       periodic, `win_length - 1` when symmetric; `povey = hann ** 0.85`; a length-1 window is `[1.0]`) and are centred
       by zero padding (the odd extra sample on the right) only when the frame is longer than `win_length`
       (`efficientat_logmel` frames at `n_fft`), while `rfft` zero-pads each frame at the end to `n_fft`; `center=True`
       pads `n_fft // 2` samples on both ends (reflect, or constant when `pad_mode="constant"` or when the signal is not
       longer than the pad); `frame_signal` keeps only complete frames (`pad_end=False`); `normalized=True` divides the
       spectrum by `sqrt(win_length)`; `power=2.0` returns `|X|**2`, `1.0` returns `|X|`, and any other value
       `max(|X|, eps) ** power`, so the default `stft_magnitude` frontend emits a power spectrogram; and
       `onesided=False` mirrors the bins out to `n_fft`.
     - Mel, log, PCEN, MFCC, and Kaldi frontends: mel frontends require `onesided` bins, resolve `f_max=None` to
       Nyquist, and raise `ValueError` when `f_max` exceeds Nyquist or is not above `f_min`; `FrontendConfig` rejects a
       `mel.f_max` above `stft.sample_rate / 2` at construction. `filterbank_impl` alone selects the filterbank:
       `slaney` (Slaney mel scale, always area-normalized), `htk` (`2595 * log10(1 + f / 700)`, area-normalized only
       when `mel_norm="slaney"`), `kaldi_compatible` and `torchaudio` (`1127 * ln(1 + f / 700)`, unnormalized;
       `torchaudio` produces the same weights as `kaldi_compatible` and still raises `ValueError` for mapping configs
       unless `mel_scale="htk"` and `mel_norm="none"`), and `efficientat_kaldi` (Kaldi mel points over the `n_fft // 2`
       bins at `k * sr / n_fft` plus a zero Nyquist row), so `mel_scale` is read only by the `torchaudio` check;
       `MelConfig.validate` rejects `mel_scale`/`mel_norm` values the selected filterbank ignores. `compress_log` floors
       at `amin` and applies `log(x + log_offset)`, `log10(x + log_offset)`, `db` (`10 * log10(x / ref)`, where
       `ref="max"` takes the per-example maximum and `top_db` clamps values below the per-example peak minus `top_db`),
       or `pcen` (`LogCompressionConfig` defaults `kind="log"`, `amin=1e-10`, `ref=1.0`, `top_db=None`,
       `log_offset=0.0`); `logmel`, `mfcc`, and `kaldi_fbank` treat a missing `log` config as `kind="log"`. PCEN
       computes `M_t = (1 - s) * M_{t-1} + s * E_t` from `M_0 = E_0` and returns
       `max((E / (eps + M) ** alpha + delta) ** r - delta ** r, 0)` with defaults `s = smooth_coef = 0.025`,
       `alpha=0.98`, `delta=2.0`, `r=0.5`, and `eps=1e-6`; `pcen_mel` forces `kind="pcen"`. MFCC keeps the first
       `min(n_mels, n_mfcc)` DCT-II coefficients (`FrontendConfig.n_mfcc=13`) with no liftering. `kaldi_fbank` overrides
       the mel config to `filterbank_impl="kaldi_compatible"`, `mel_scale="htk"`, and `mel_norm="none"` and applies no
       dither, pre-emphasis, or energy floor. `ast_kaldi_fbank`
       ([`frontends/ast.py`](../../src/justdata/acoustic/device/frontends/ast.py)) reads only channel 0, requires
       `n_fft == next_power_of_two(win_length)` (`ValueError` otherwise), removes the waveform DC (over
       `waveform_length` when given) and then each frame's mean, applies a fixed `0.97` pre-emphasis within each frame
       and the configured window, builds Kaldi mel banks from `f_min` (`20.0` when a mapping config omits it) to `f_max`
       (Nyquist when `None`, an offset below Nyquist when `<= 0`, and `ValueError` when it exceeds Nyquist), floors mel
       energies at `_KALDI_EPSILON = 1.1920928955078125e-7` before `log`, and ignores the `log` and `norm` configs.
     - [`justdata.acoustic.device.compat`](../../src/justdata/acoustic/device/compat/__init__.py): Implement all 6
       `AST*Op` classes (`ASTMixWaveformsOp`, `ASTKaldiFbankOp`, `ASTPadOrCropFbankOp`, `ASTSpecAugmentOp`,
       `ASTNormalizeFbankOp`, `ASTAddNoiseAndRollOp`) and kernels `ast_pad_or_crop_fbank`, `ast_specaugment`,
       `ast_normalize_fbank`, `ast_add_noise_and_roll`, `ast_frequency_mask`, `ast_time_mask`, and `ast_mix_waveforms`
       (re-exporting `ast_kaldi_fbank` and `ast_waveform_buffer_length`) (subtracting each clip's own valid-span mean,
       or the full-buffer mean of an explicit `AST_MIX_WAVEFORM` partner, before aligning/masking the centered partner
       to primary `len_a`, mixing, and finally zero-meaning over `len_a`) in
       [`src/justdata/acoustic/device/compat/ast.py`](../../src/justdata/acoustic/device/compat/ast.py)
       (`ast_pad_or_crop_fbank` keeps the leading `target_length` frames or right-pads with zeros; `ast_normalize_fbank`
       computes `(x - mean) / (std * 2.0)` with no epsilon, `ASTNormalizeFbankOp` defaulting to `mean=-4.2677393` and
       `std=4.5689974`; the SpecAugment kernels draw a width in `[0, min(max_width, size))` and a uniform start and
       zero-fill that span, frequency before time; `ast_add_noise_and_roll` adds `U(0, 1)` noise scaled by one
       `U(0, 0.1)` draw per example and rolls the time axis by an integer in `[-10, 10)`; `ASTMixWaveformsOp` defaults
       `mixup_prob=0.5`, `alpha=10.0`, `label_mode="multi_label"`, `label_smoothing=0.0` (applied only for
       `"single_label"`), `bce_target=False`, and `mixing_scope="per_device"`, mixes every example that `padding_mask`
       keeps with its explicit partner whenever the batch carries `AST_MIX_WAVEFORM` (using `AST_MIX_LAMBDA` when
       present, else `sample_beta(alpha)`, and ignoring `mixup_prob`), and otherwise, per `apply_scoped_batch_mix`
       shard, splits the key into probability, partner, and Beta keys, draws partners with
       `sample_valid_partner_indices(padding_mask)`, and mixes waveforms and prepared labels only where
       `U(0, 1) < mixup_prob`, while `mixup_prob <= 0.0` only prepares labels), and `EfficientATLogMelOp` /
       `efficientat_logmel` (`preemphasis=0.97`, `frame_length=n_fft`, Nyquist bin zero-padding in `efficientat_kaldi`)
       in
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
       `PadOrCropTimeOp`, `pad_or_crop_time`, `pad_time_to_multiple`, `pad_to_patch_multiple`, `cast_audio_dtype`, and
       the re-exported [`configs.py`](../../src/justdata/acoustic/configs.py) aliases `AudioDtype`, `AudioLayout`, and
       `OutputKind`), [`labels.py`](../../src/justdata/acoustic/device/labels.py) (`PrepareAudioLabelsOp` and all 12
       label helpers `AudioLabelMode` (re-exported `configs.LabelTransformMode`), `LabelMixMode`,
       `blend_prepared_labels`, `broadcast_mix_coefficient`, `is_sparse_int_labels`, and `smooth_labels` (all five
       re-exported from `justdata.jax.mixing`), `label_mode_from_transform`, `mix_labels`, `num_classes_from_transform`,
       `prepare_batch_labels_for_mixing`, `prepare_labels_for_mixing`, and `transform_audio_labels`), pre-STFT `WavMix`
       (`waveform_length = jnp.maximum(len_a, len_b)`), and `[D, B_local]` `padding_mask`-aware `AudioMixup`,
       `AudioCutMix`, and `BatchMixStyle` (promoting `"mixstyle"`/`"frequency_mixstyle"` and defaulting
       `keep_max_lambda=True` on `WavMix`/`AudioMixup`/`AudioCutMix`), all using fixed-step Marsaglia-Tsang
       `sample_beta`. These classes are also exported under `*Op` aliases (`SpecAugmentOp`, `PatchoutOp`, `WavMixOp`,
       `AudioMixupOp`, `AudioCutMixOp`, `AudioCutMixSpecOp`, `BatchMixStyleOp`) alongside functional forms
       (`spec_augment`, `frequency_mask`, `time_mask`, `spectrogram_time_roll`, `mel_bin_shift`,
       `time_frequency_erasing`, `random_eq`, `passt_patchout`, `structured_patchout_{time,frequency}`,
       `unstructured_patchout`, `wavmix`, `audio_wavmix`, `audio_mixup` (aliased `mixup`), `cutmix_spec`,
       `audio_cutmix_spec`, `batch_mixstyle`, `audio_batch_mixstyle`, `mixstyle`, `frequency_mixstyle`), the type
       aliases `SpectrogramLayout`, `BatchSpectrogramLayout`, `FillValue`, and the re-exported `configs.py` aliases
       `CutMixAxes` and `MixStyleMode`, `FeatureNormKind` (re-exported from `configs.py`) and
       `apply_feature_normalization` with
       `normalize_{none,affine,per_clip_mean_std,per_frequency_mean_std,dataset_mean_std,checkpoint_mean_std,kaldi_cmvn}`,
       and `convert_audio_layout` / `unbatched_shape_for_layout`.
       [`justdata.acoustic.device`](../../src/justdata/acoustic/device/__init__.py) re-exports these type aliases
       (`AudioDtype`, `AudioLayout`, `OutputKind`, `FeatureNormKind`, `AudioLabelMode`, `LabelMixMode`, `CutMixAxes`,
       `MixStyleMode`, `SpectrogramLayout`, `BatchSpectrogramLayout`, `FillValue`) alongside the ops and kernels.
     - Layout, label, and normalization semantics: `convert_audio_layout` maps waveform `[T, C]` to `"bt"` (squeezing
       `C`) or `"btc"`, and features `[T, F, C]` to `"btf"` (squeezing `C`), `"bft"` (squeezing `C`, then swapping),
       `"bcft"` (`[C, F, T]`), or `"btfc"`; `ConvertAudioLayoutOp` defaults to `layout="btf"`, `output_kind="features"`,
       `input_key="features"`, `output_key=None` (resolved to `"waveform"` or `"features"` by `output_kind`), and
       `drop_input_key=True` (removing `input_key` when it differs from `output_key`), accepting `[B, ...]` or
       `[B, V, ...]`. `CastAudioDtypeOp` casts each present key of `keys=("features",)` to its `AudioDtype` (`float32`,
       `float16`, or `bfloat16`). `PadOrCropTimeOp`, `pad_or_crop_time` (front crop or right zero-pad),
       `pad_time_to_multiple`, and `pad_to_patch_multiple` are exported utilities that `build_acoustic_device_stage`
       does not use. `transform_audio_labels` returns integer indices for `"index"` (squeezing `[B, 1]`), passes
       floating labels through for `"one_hot"` and otherwise one-hot encodes them through `smooth_labels`, casts
       `"event_frames"` to `float32`, and for `"multi_hot"` passes floating labels through, requires `num_classes`
       otherwise, one-hot encodes `[B]` indices (zeroing out-of-range rows), and for rank-2 integer labels keeps each
       `[num_classes]` row whose entries are all 0 or 1 as a multi-hot vector and scatters every other row as an index
       list, ignoring negative and out-of-range entries. `PrepareAudioLabelsOp` skips `"text"` labels, copies sparse
       integer labels to `metadata["hard_label"]` when `keep_hard_label_in_metadata=True`, and zeroes padded rows of
       sparse labels outside `"index"` mode. `blend_prepared_labels` returns the elementwise maximum (the label union,
       ignoring the coefficient) when `bce_target=True` and `lam * a + (1 - lam) * b` otherwise. Feature normalization
       runs per unbatched `[T, C]` or `[T, F, C]` example: `dataset_mean_std` and `checkpoint_mean_std` compute
       `(x - mean) / (std + eps)` (defaults `mean=0.0`, `std=1.0`), `per_clip_mean_std` computes
       `(x - mean) / sqrt(var + eps)` over `axes` (default all), `per_frequency_mean_std` the same over time,
       `kaldi_cmvn` the same over `axes` (default `("time",)`), and `affine` computes `x * scale + bias`; a length-1
       statistic vector broadcasts, and a longer one must match `F` or `C`. `FeatureNormConfig.mean` and `std` take only
       numeric tuples or `None`; a path string raises `ValueError` at construction.
     - [`justdata.acoustic.device`](../../src/justdata/acoustic/device/__init__.py) defines no PEP 562 `__getattr__`:
       importing it eagerly imports the `augment`, `compat`, `frontends`, `labels`, `layouts`, `normalization`, and
       `pipelines` submodules and re-exports their 123 public names in `__all__`, which is safe because the package is
       device-only and stays lazy behind `justdata.acoustic.__getattr__`.

1. **Zero-TensorFlow Package Support & GPU Preflight
   ([`tests/doctor/test_package_support.sh`](../../tests/doctor/test_package_support.sh) [Modify] and
   [`benchmarks/gpu_preflight.py`](../../benchmarks/gpu_preflight.py) [Modify])**

   - **Proposed Changes:**
     - [`tests/doctor/test_package_support.sh`](../../tests/doctor/test_package_support.sh): Build the wheel and sdist
       with `uv build`; assert that the wheel metadata declares `Requires-Python: >=3.11,<3.14`,
       `License-Expression: MIT`, and `License-File: LICENSE` and that the wheel (a `licenses/LICENSE` entry) and the
       sdist both ship `LICENSE`; then, creating a fresh `uv venv` on the running interpreter per extra and installing
       the built wheel into it (`<wheel>[<extra>]`, or the bare wheel for `base`), loop over
       `for extra in base vision acoustic hf;`, install each venv with plain `uv pip install` (dropping the v1.7.0
       `--torch-backend cpu` flag), assert `importlib.util.find_spec(pkg) is None` for
       `("tensorflow", "torch", "torchcodec")` in every venv, and run extra-scoped fresh-subprocess `sys.modules`
       assertions confirming `"jax"`, `"jaxlib"`, and `"scipy"` stay absent (`import justdata; import justdata.core` in
       `base`; `import justdata.vision; import justdata.vision.host` in `vision`;
       `import justdata.acoustic; import justdata.acoustic.host` in `acoustic`; and
       `import datasets; import justdata.vision.host.sources.hf; import justdata.acoustic.host.sources.hf` in `hf`). CI
       `package-support` runs this script across Python 3.11–3.13.
     - [`benchmarks/gpu_preflight.py`](../../benchmarks/gpu_preflight.py): Initialize JAX in the main process, iterate 2
       batches through a `num_workers=2` `DevicePrefetcher` + `jax.jit(bundle.device_transform)`, assert spawned worker
       PIDs report no non-CPU XLA backends (read from `jax._src.xla_bridge._backends`, raising `RuntimeError` when `jax`
       is loaded but that cache is unreadable) and no `justdata.jax` imports, and verify finite output parity against a
       `num_workers=0` CPU reference pass pinned via `make_single_device_sharding(cpu_device)` (enforcing
       `expected_device=cpu_device` on the reference pass and `active_gpu` on `num_workers=2`, skipping GPU placement
       assertions when no GPU is present). It prints one sorted-key JSON object (`main_pid`, `spawned_worker_pids`,
       `worker_non_cpu_backends`, `worker_justdata_jax_loaded`, `gpu_device`, `cpu_device`, `batches_checked`,
       `max_abs_diff_vs_cpu`) and raises `RuntimeError` on a non-finite output, a multi-worker output differing from the
       reference by more than `1e-4`, no worker PID distinct from the main PID, or a worker with non-CPU backends or
       `justdata.jax` loaded. Verified on an NVIDIA Tesla T4 GPU as recorded in
       [`benchmarks/README.md`](../../benchmarks/README.md) (`cuda:0` main, `cpu:0` reference,
       `worker_justdata_jax_loaded=false`, `max_abs_diff_vs_cpu=4.77e-7`); the `worker_non_cpu_backends` check that
       reads `jax._src.xla_bridge._backends` has not yet been rerun on a GPU.

1. **Slice 4 Tests**

   - **`[Create]`:** [`tests/fixtures/v1_7_reference.npz`](../../tests/fixtures/v1_7_reference.npz) (generated from the
     `v1.7.0` tag) and [`tests/test_v1_numerical_parity.py`](../../tests/test_v1_numerical_parity.py) (validating v2.0
     deterministic numerical tolerance contracts against
     [`tests/fixtures/v1_7_reference.npz`](../../tests/fixtures/v1_7_reference.npz)),
     [`tests/sharding_harness.py`](../../tests/sharding_harness.py) (the shared 4-device CPU harness:
     `require_4_devices` re-runs a test in a pytest subprocess with `--xla_force_host_platform_device_count=4` when
     fewer than four devices are live, `assert_zero_collectives` scans compiled HLO for collective ops, and
     `data_parallel_shardings` returns the batch shardings of a 1D `data=4` mesh and a 2x2 `dp`/`mp` mesh), and
     [`tests/test_pytest_markers.py`](../../tests/test_pytest_markers.py) (a subprocess `pytest --collect-only` check
     that `-m 'not acoustic'` keeps the root `tests/test_modalities.py` items and drops `tests/acoustic/` items, and
     that `-m acoustic` does the reverse, so the directory-scoped `acoustic` marker cannot leak to root tests).
   - **`[Modify]` (harnesses, cross-modal, and root suites):** [`tests/conftest.py`](../../tests/conftest.py),
     [`tests/loader_harness.py`](../../tests/loader_harness.py),
     [`tests/augmentation_harness.py`](../../tests/augmentation_harness.py),
     [`tests/test_arrow_storage_v2.py`](../../tests/test_arrow_storage_v2.py),
     [`tests/test_import_firewall.py`](../../tests/test_import_firewall.py) (adding the unconditional
     `src/justdata/**`-wide static AST ban on `tensorflow`, `torch`, and `torchcodec` with zero file exemptions inside
     `src/justdata/`), [`tests/test_cache_execution.py`](../../tests/test_cache_execution.py) (cache reuse,
     incompatibility, and corruption detection, `"auto"` cutpoint gating and stochastic freeze, the public plan
     description reproducing the `device_frontend` fingerprint, augment `op_index` kept after a frozen preprocess cache,
     quotas, multi-host contention, and v1 rejection),
     [`tests/test_cross_modal_parity.py`](../../tests/test_cross_modal_parity.py) (extending parity with acyclic
     `justdata.jax -> justdata.core` firewall, JSON-round-tripping presets with stable `preset_hash()`, `metadata_mode`
     handling and deterministic eval views, dataset/preset/corruption registry APIs, docs and paired examples for both
     modalities, single XLA compilation across full and sentinel-padded tail batches, `padding_mask` `[D, B_local]`
     mixing, auto-gated stage-typed cache cutpoints, `MetadataSidecar` `view_records`, `ReplayState` v2, and
     `num_workers=0` `iter_device`/`iter_ready` reading records on the consumer thread by default and on the
     `justdata-device-prefetch` thread when `prefetch > 0`),
     [`tests/test_executed_config.py`](../../tests/test_executed_config.py) (canonical immutable `ExecutedConfig`
     snapshots rejecting non-finite values, `replace` isolation, CIFAR size and normalization, SHA-256 changes on
     semantic or loader changes, `pre_filter` and sidecar recording, and invalid configs failing before records are
     read), [`tests/test_finalization.py`](../../tests/test_finalization.py) (host metadata modes and `padding_mask`,
     mismatched metadata keys, finalization order with buffered sidecar writes, `drop_remainder` defaults and host vs.
     device NumPy contracts, sidecar joins across shuffles, and `iter_device` prefetch-limit validation),
     [`tests/test_gpu_preflight.py`](../../tests/test_gpu_preflight.py) (verifying the v2
     [`benchmarks/gpu_preflight.py`](../../benchmarks/gpu_preflight.py) contract),
     [`tests/test_inventory.py`](../../tests/test_inventory.py) (offline admission order surviving source removal,
     all-or-nothing multi-source failure, split declarations, duplicate IDs, digest mismatches, decode and callback
     failure attribution, filter and validator isolation, variable shapes and Unicode IDs, artifact corruption and
     incomplete-snapshot detection, and `load_inventory` execution),
     [`tests/test_loader_nested_metadata.py`](../../tests/test_loader_nested_metadata.py) (nested-metadata sidecars
     keyed by `example_id`, ID hashing, deduplication, missing-identity and conflicting-duplicate rejection, flushes on
     partial consumption, and padding with metadata modes),
     [`tests/test_materialized_sources.py`](../../tests/test_materialized_sources.py) (lazy picklable local-audio, DCASE
     2025, and vision file-pair `RecordSource`s), [`tests/test_modalities.py`](../../tests/test_modalities.py) (a core
     free of modality, JAX, and legacy framework imports, the removed `justdata.audio` alias, and clean modality
     registration), [`tests/test_release_version.py`](../../tests/test_release_version.py) (updating its `"1.7.0"`
     fixture literal to `"2.0.0"`).
   - **`[Modify]` (acoustic suites — `conftest.py` and 50 of the 52 `tests/acoustic/test_*.py` files;
     [`tests/acoustic/test_dcase_metrics.py`](../../tests/acoustic/test_dcase_metrics.py) remains unchanged, and
     [`tests/acoustic/test_golden_fixture_policy.py`](../../tests/acoustic/test_golden_fixture_policy.py) keeps its
     behavior with isort-only formatting):** [`tests/acoustic/conftest.py`](../../tests/acoustic/conftest.py) (the
     `write_wav_file` fixture and an `acoustic` marker added to every item collected under `tests/acoustic/`),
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
     [`tests/acoustic/test_batching.py`](../../tests/acoustic/test_batching.py) (modality-neutral: recursive sentinel
     padding of nested numeric metadata and metadata-mode filtering on `SyntheticV2Spec` bundles and
     `apply_metadata_mode`), [`tests/acoustic/test_channel.py`](../../tests/acoustic/test_channel.py),
     [`tests/acoustic/test_configs.py`](../../tests/acoustic/test_configs.py),
     [`tests/acoustic/test_dcase2025_adapter.py`](../../tests/acoustic/test_dcase2025_adapter.py),
     [`tests/acoustic/test_dcase2025_filters.py`](../../tests/acoustic/test_dcase2025_filters.py) (importing
     `filter_by_metadata` and `groupby_metadata` from `justdata.acoustic`, which re-exports them from
     [`justdata.core.filters`](../../src/justdata/core/filters.py)),
     [`tests/acoustic/test_dcase2025_splits.py`](../../tests/acoustic/test_dcase2025_splits.py),
     [`tests/acoustic/test_decoding.py`](../../tests/acoustic/test_decoding.py),
     [`tests/acoustic/test_eval_views.py`](../../tests/acoustic/test_eval_views.py),
     [`tests/acoustic/test_feature_stats.py`](../../tests/acoustic/test_feature_stats.py) (also covering the
     modality-neutral `WelfordAccumulator` population moments, chunk invariance, and empty-chunk merges, exact
     `accumulate_batch_stats` parity that leaves inputs untouched, and `justdata.jax.stats.compute_feature_stats`
     grouping, padding exclusion, determinism, and eval/single-host enforcement on `SyntheticV2Spec` bundles),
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
     fixtures and tolerances under `tests/acoustic/golden/` untouched; the CED, EfficientAT, PANNs, and PaSST fixtures
     come from `tests/acoustic/golden/generate_corpus.py` with the shared `corpus.py` and their per-family
     `generate_*_golden.py` scripts, while `tests/acoustic/golden/ast/generate_ast_golden.py` synthesizes its own 440 Hz
     \+ 1370 Hz waveform and stores its mean-removed copy as `waveform` inside each AST `.npz`; these scripts and
     `corpus.py` receive isort-only import-order formatting),
     [`tests/acoustic/test_labels.py`](../../tests/acoustic/test_labels.py),
     [`tests/acoustic/test_layouts.py`](../../tests/acoustic/test_layouts.py),
     [`tests/acoustic/test_manifest_formats.py`](../../tests/acoustic/test_manifest_formats.py),
     [`tests/acoustic/test_metadata.py`](../../tests/acoustic/test_metadata.py),
     [`tests/acoustic/test_model_presets.py`](../../tests/acoustic/test_model_presets.py) (pinning the `hash()` and
     `preset_hash()` of all 27 built-in acoustic presets and asserting that the presets a fresh interpreter registers on
     `import justdata.acoustic` are exactly the pinned set),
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
   - **`[Create]`:** [`benchmarks/compare_v1_vs_v2.py`](../../benchmarks/compare_v1_vs_v2.py) and
     [`tests/test_benchmark_compare.py`](../../tests/test_benchmark_compare.py) (the `compare_v1_vs_v2.py` release-gate
     contract: multi-host scaling required unless `--allow-missing-multihost`, latency metric keys matched to the
     baseline, peak `/dev/shm` within `dev_shm_budget_mib` for dense cells, the cache check, and multi-host runs, a
     missing budget failing the gate, merged resource sections, and the `_dev_shm_budget_bytes` formula in
     `benchmark_input_resources.py`).
   - **Proposed Changes:** Update benchmarks for Grain, NumPy, and JAX (ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz
     including EfficientAT/MobileNet step time, warm-cache and cold-disk reads, v1.7.0 `deterministic=False` hard gate
     plus `deterministic=True` reference against v2.0, host-wait latency, H2D-wait latency, `/dev/shm` peak, and
     training step time, using `equinox` when importable (it is in no dependency list) and otherwise an equivalent
     pure-JAX `@jax.jit` step, recorded as `framework` `"equinox"` / `"jax"`; no GPU RA/TA benchmark since Stage 0
     permanently locked host CPU Pillow RA/TA). Implement
     `benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json> [--resources-json <resources.json>] [--allow-missing-multihost] [--min-scaling-efficiency 0.90] [--tolerance 0.0] [--markdown-out <report.md>]`
     comparing a v2.0 report written by `benchmark_performance.py` / `benchmark_training.py` `--json-out` in the
     zero-TensorFlow venv against a v1.7.0 baseline report that no script in the repository emits (it is produced out of
     tree in a `justdata==1.7.0` TensorFlow venv as a JSON object whose `workloads` entries are keyed by `workload`,
     `read_mode` (default `"cold_disk"`), and `batch_size`, and carry either nested `v1_det_false` and optional
     `v1_det_true` metric objects or one flat entry per `deterministic` value, using the v2 metric keys
     `input_samples_per_sec`, `input_host_wait`, `input_h2d_wait` or `input_h2d_put`, and, for training cells,
     `step_time`, `e2e_host_wait`, and `e2e_h2d_wait`) to verify input throughput `>= v1.7.0` (`deterministic=False`),
     host-wait latency, H2D-wait latency, and step time `<= v1.7.0` (`deterministic=False`) under the metric key the
     v1.7.0 cell reports (`e2e_host_wait` / `e2e_h2d_wait` when it has `step_time`, else `input_host_wait` and
     `input_h2d_wait` / `input_h2d_put`), and `>= 90%` per-host input scaling efficiency across hosts (failing when
     `multihost_scaling` has no `P > 1` run unless `--allow-missing-multihost` is set, which prints an explicit
     `SKIPPED` verdict for local diagnostic runs that do not pass the release gate). The script also fails when the v2
     JSON sets `tensorflow_installed: true`, when no `(workload, read_mode, batch_size)` cell matches, when a v1 cell
     has no v2 counterpart or a matched cell lacks its v1.7.0 `deterministic=False` baseline, a host-wait or H2D-wait
     metric on the v1.7.0 side, that same metric key on the v2 side, or a v2 `step_time` the v1.7.0 cell reports (cells
     present only in the v2 report are not compared), and when any v2 cell, multi-host run, or the v2 `shm_audit` counts
     leaked `/dev/shm` segments, when the resource data has no `dense_profiles` cell or no `cache_check` (as after
     `--skip-dense`), and when a resource dense-input cell, cache check, or multi-host run lacks `dev_shm_budget_mib` or
     reports `peak_dev_shm_mib` above it. `--min-scaling-efficiency` (release gating keeps `0.90`) sets the scaling
     threshold, `--markdown-out` also writes the report to a file, and `--tolerance` (default `0.0`, the hard gate) is a
     fractional allowance that relaxes every throughput and latency comparison; release gating keeps it at `0.0`. A
     `--resources-json` `multihost_scaling` section takes precedence over one merged into `--v2-json`, a given
     `--resources-json` alone supplies the `dense_profiles` and `cache_check` the budget check reads (ignoring copies
     merged into `--v2-json`), leaked segments in its `shm_audit` also fail the gate, and the script exits `0` on PASS
     and `1` otherwise. [`benchmarks/benchmark_input_resources.py`](../../benchmarks/benchmark_input_resources.py) runs
     each dense-input case (`512×512`, `1024×1024`, `576×1024`, `1024×576` over `--dense-records 32 256` and
     `--dense-prefetch 1 2`) in a fresh subprocess that raises when the real row count differs, additional peak RSS
     exceeds `MAX_ADDITIONAL_RSS = 1 << 30`, peak `/dev/shm` exceeds its recorded `dev_shm_budget_mib`, or a `/dev/shm`
     segment leaks, then builds one 32-record `host_preprocessed` cache and runs a 1-byte `CachePolicy` quota probe that
     must fail with `quota_exceeded` without leaving a complete cache. Its multi-host suite (`--multihost-counts`,
     defaulting to `1 2 4` with at least 4 CPUs and `1 2` otherwise, always including `P = 1`) launches `P`
     `jax.distributed` subprocesses, pins each to disjoint physical cores via `os.sched_setaffinity` when at least the
     largest `P` physical cores are available, caps every run's per-host Grain workers at one fewer than the physical
     cores per host when the largest `P` exceeds 1 and leaves each host at least two physical cores (keeping one free
     for the main/prefetcher thread), runs the jitted `device_transform` once on the first warmup batch, and times
     `--multihost-steps` batches after `--multihost-warmup`; `--skip-dense` and `--skip-multihost` drop either suite,
     and the script exits `1` on any leaked segment, peak `/dev/shm` above budget, or failed scaling gate. The
     `/dev/shm` budget is the `psm_` bytes present at the run's start plus, per host, `DEV_SHM_UNLINK_SLACK = 2` times
     `(num_workers * (per_worker_buffer_size + 1) + prefetch + 1) * estimate_shm_batch_bytes(host_schema, host_batch_size)`:
     the `check_dev_shm_preflight` worker buffers plus the batch each worker holds while its queue is full, the
     `DevicePrefetcher` queue, and the batch in transfer, doubled because Grain unlinks consumed segments on one
     background thread; a schema leaf with a dynamic inner dimension needs one measured host sample (`record=`), and
     without one the budget raises `ValueError`.
     [`benchmarks/benchmark_performance.py`](../../benchmarks/benchmark_performance.py) covers four input workloads
     (`imagenet_classification`, `imagenet_rsb_a2`, `dinov2_10crop`, `dcase_32k_efficientat`); `cold_disk` evicts
     fixture files with `posix_fadvise(POSIX_FADV_DONTNEED)` and records `page_cache_evicted`, and `warm_cache`
     materializes a `host_preprocessed` mmap cache and then rebuilds the bundle with `dataclasses.replace` over the
     private `PipelineBundle` fields `_source` (a cyclic wrapper over the cached store) and `_loader_options`, a
     benchmark-only use of internals. [`benchmarks/benchmark_training.py`](../../benchmarks/benchmark_training.py)
     offers five workloads (`imagenet_rsb_a2_resnet50`, `imagenet_classification_vit_b16`, `imagenet_rsb_a2_vit_b16`,
     `dinov2_10crop_vits16`, `dcase_32k_efficientat`; all but `imagenet_rsb_a2_vit_b16` by default) over ResNet-50,
     ViT-B/16, DINOv2 ViT-S/16 student+teacher, and EfficientAT-MobileNet models; `--precision auto` resolves to `bf16`
     on TPU, `fp16` on T4/V100/P100 GPUs, `bf16` on other GPUs, and `fp32` on CPU; each cell records `framework`
     (`"equinox"` or the pure-JAX `"jax"` fallback) or, when building or running the training step raises, a
     `step_error` string that fails the cell in the gate whenever v1.7.0 completed it. Both JSON outputs carry
     `schema_version: 2`, `benchmark`, `justdata_version`, `tensorflow_installed`, `hardware`, `config`, `workloads`,
     and `shm_audit` (`total_leaked_segments`, `peak_dev_shm_mib`), and `--merge-resources-json` copies a present
     `multihost_scaling` or `cache_check` and a non-empty `dense_profiles` into the training JSON output and folds in
     its `shm_audit`.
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
     `@eqx.filter_jit` (falling back to an equivalent pure-JAX `@jax.jit` step, printed as `backend=jax-fallback`, when
     `equinox`, which no dependency list includes, is not importable), `NamedSharding`, `iter_device`,
     `bundle.device_transform(batch, bundle.run_key)`, `padding_mask`, and `ReplayEpoch` / `ReplayState` v2 resume
     (`state.with_next_batch(state.next_batch + 1)`). The Equinox example pauses after `max(1, cardinality // 2)`
     batches, round-trips the committed `ReplayState` through `to_json()` / `ReplayState.from_json` into
     `load_replay_epoch(..., state=...)`, and asserts that the resumed parameters and per-batch losses match an
     uninterrupted epoch within `rtol = atol = 1e-6`.
     [`examples/vision/compute_cifar_channel_stats.py`](../../examples/vision/compute_cifar_channel_stats.py) runs
     `compute_feature_stats(bundle, feature_key="image", axes=(0, 2, 3), groupby=None)` over an eval-mode `hf:cifar10`
     `"train"` bundle with `normalize_image=False` (`--batch-size` default 128, `--num-workers` default 4), and
     [`examples/vision/imagenet16_zenodo.py`](../../examples/vision/imagenet16_zenodo.py) plots validation images with
     their string `class_name` metadata through `iter_host(metadata_mode="full")` on a bundle loaded with
     `metadata_mode="numeric_only"`.
1. **Documentation, Repository Governance & Architecture Blueprints**
   - **`[Modify]`:** [`AGENTS.md`](../../AGENTS.md), [`CHANGELOG.md`](../../CHANGELOG.md),
     [`README.md`](../../README.md), [`docs/vision.md`](../vision.md), [`docs/acoustic.md`](../acoustic.md),
     [`docs/dcase2025.md`](../dcase2025.md), [`docs/inventory.md`](../inventory.md), [`docs/presets.md`](../presets.md),
     [`docs/golden_tests.md`](../golden_tests.md), [`src/justdata/EGM.md`](../../src/justdata/EGM.md),
     [`src/justdata/core/EGM.md`](../../src/justdata/core/EGM.md),
     [`src/justdata/vision/EGM.md`](../../src/justdata/vision/EGM.md),
     [`src/justdata/acoustic/EGM.md`](../../src/justdata/acoustic/EGM.md).
   - **`[Create]`:** [`docs/designs/v2_architecture.md`](v2_architecture.md),
     [`docs/migration_v2.md`](../migration_v2.md), [`src/justdata/jax/EGM.md`](../../src/justdata/jax/EGM.md),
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
       [`docs/presets.md`](../presets.md), and [`docs/golden_tests.md`](../golden_tests.md), update the four existing
       `EGM.md` blueprints, and add new ones for the v2.0 `jax/`, `host/`, and `device/` layout.
     - Create [`docs/migration_v2.md`](../migration_v2.md) mapping every v1.7.0 API, schema, and behavioral change to
       v2.0, including `ArraySpec`, `InventoryFilter`, `MetadataFilter`/`groupby_metadata`, `EvalViewConfig` (inheriting
       `image_size` from `VisionClassificationSpec`), `AudioPreprocessConfig.resampler`, `MelConfig.filterbank_impl`,
       `acoustic.stats.compute_feature_stats` (`feature_key` default `"inputs" -> "features"`), and removal of
       `justdata.audio`, `ast_pipeline`, post-index `filter_fn`, v1 lazy cache materialization, and
       `make_stats_iterator`.
1. **Slice 5 Exit Gate:**
   `sh tests/doctor/test_lint.sh && uv run pytest && uv run python benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json> --resources-json <resources.json>`.

### Verification Plan

- **Build & Packaging Matrix:**
  - `sh tests/doctor/test_package_support.sh` (which runs `uv build`) across Python 3.11, 3.12, and 3.13, plus one
    `uv build --clear --no-sources` distribution build on Python 3.12, confirming no `tensorflow`, `torch`, or
    `torchcodec` packages are installed in base, `[vision]`, `[acoustic]`, or `[hf]`, and confirming extra-scoped
    host/HF imports keep `"jax"`, `"jaxlib"`, and `"scipy"` absent from `sys.modules`.
  - `devenv shell -- uv lock --check` (following the pinned `uv@0.11.16 lock` workflow in [AGENTS.md](../../AGENTS.md))
    and `devenv test` on NixOS.
- **Static Analysis & Linting:** the CI `lint` job runs [`tests/doctor/test_lint.sh`](../../tests/doctor/test_lint.sh),
  which runs `ruff check .`, `ruff format --check .`, and `mdformat --check --wrap 120` through the locked `lint`
  dependency group and then `ty check src/` against the locked development environment.
  - `uv run ruff check .` (including `TID251` banning `jax`, `jaxlib`, and `scipy` across host, spec, config, preset,
    dataset, schema, and eval modules).
  - `uv run ruff format --check .`.
  - `uv run ty check src/` (with zero `replace-imports-with-any` exemptions).
  - `sh tests/doctor/test_lint.sh` (including `mdformat --check --wrap 120` over the root `*.md` files and the
    `benchmarks/`, `docs/`, `examples/`, `src/`, and `tests/` trees).
- **Unit, Contract, Multi-Device & Multi-Process Suites:**
  - `uv run pytest tests/test_import_firewall.py tests/test_grain_engine_resources.py tests/test_arrow_storage_v2.py tests/test_vision_host_auto_augment.py`
    (verifying static AST absence of `tensorflow`, `torch`, and `torchcodec` across all files in `src/justdata/**`, host
    and eager spec/registration `TID251` firewall, host subprocess isolation, spawned-worker isolation, and pure-Pillow
    host CPU RA/TA).
  - `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py tests/test_cross_modal_parity.py`
    (verifying compiled-HLO zero-collective `[D, B_local]` mixing, rank-0 scalar replication, 2D `(dp=2, mp=2)` mesh
    sharding, pre-stride sentinel tail padding, a single XLA compilation across batches with zero recompilations, and
    2-process local `jax.distributed.initialize` child-subprocess multi-host handoff; without the flag, each 4-device
    test re-runs itself in a 4-device subprocess, so plain `uv run pytest` covers the same paths).
  - Full default suite: `uv run pytest` (all core, vision, acoustic, corruption, inventory, replay, and parity tests).
- **Numerical Similarity & External-Oracle Golden Certification:**
  - `uv sync --extra golden && uv run pytest -o addopts= -m golden --junitxml=golden.xml && uv run python tests/acoustic/golden/check_report.py golden.xml --expected 26 && uv sync`
    (all 26 golden tests passing with zero skips: 23 acoustic golden tests — 17 frontend tests (AST 6 at
    `rtol=atol=5e-4`, CED 2 at `rtol=5e-3, atol=0.25`, EfficientAT 3 and PaSST 2 at `rtol=atol=3e-3`, PANNs 4 at
    `rtol=1e-3, atol=0.06`) across `tests/acoustic/test_golden_{ast,ced,efficientat,panns,passt}_frontend.py` plus 6
    fixture-policy tests in
    [`tests/acoustic/test_golden_fixture_policy.py`](../../tests/acoustic/test_golden_fixture_policy.py) (5 per-family
    checks of each `metadata.json` (schema version, `frontend_golden` certification, HTTPS source repository,
    40-character source revision, license, and tolerance rationale, with no timestamp) and of the 2 MiB per-`.npz`
    budget, plus 1 check that `corpus.npz` equals the waveforms regenerated from the `corpus.json` recipe and their
    recorded SHA-256s) — against the unmodified external-oracle fixtures and tolerances in `tests/acoustic/golden/` (the
    shared `corpus.npz` and `corpus.json`, 10 per-family `.npz` fixtures: AST 3, CED 1, EfficientAT 1, PANNs 4, PaSST 1,
    and one `metadata.json` per family), plus 3 vision Poisson tests in
    [`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py); re-running `uv sync` removes `torch` from
    `.venv`).
  - `uv run pytest tests/test_v1_numerical_parity.py` (validating against
    [`tests/fixtures/v1_7_reference.npz`](../../tests/fixtures/v1_7_reference.npz): `atol <= 1e-6` for `float32`
    scaling, `mean_std` normalization, layout, and 16×16 `per_image`; for 64×64 `per_image`, `atol <= 1e-6` vs. exact
    `float64` and `atol <= 5e-6` vs. v1.7.0 TensorFlow sequential `float32` sum; exact integer geometry records (eval
    `sample_dense_geometry` fields and `center_dense_crop` `crop_box`) and `atol <= 1e-12` for `WelfordAccumulator`
    `float64` internals; exact `uint8` match with 0 pixel difference on pinned Pillow `center_crop`; `PSNR >= 45 dB` for
    RGB `replay_dense_geometry`; `atol <= 1e-4` in `float32` for OpenCV `restore_dense_scores` outputs vs. v1.7.0
    TensorFlow eager `tf.image.resize`; and `PSNR >= 35 dB` with strictly monotonic severity curves for the 10
    fixture-captured `2.0.0` corruptions).
- **Performance Non-Regression Benchmark Gate:**
  - Run `uv run python benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json>` (passing
    `--resources-json <resources.json>` unless `benchmark_training.py --merge-resources-json` merged its
    `multihost_scaling`, `dense_profiles`, and `cache_check` into the v2 report; the gate fails without a `P > 1`
    multi-host run, and `--allow-missing-multihost` prints a `SKIPPED` section only for local diagnostic runs) across
    the fixed benchmark matrix (warm-cache and cold-disk reads on ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz
    including EfficientAT/MobileNet step time, on single-GPU and multi-GPU setups across `B_local` in `(64, 128, 256)`),
    comparing the out-of-tree v1.7.0 baseline report against the v2.0 report from the zero-TensorFlow venv.
  - Enforce the hard non-regression gate against unthrottled v1.7.0 (`deterministic=False`): input throughput
    `>= v1.7.0` (`deterministic=False`), and host-wait latency, H2D-wait latency, and end-to-end training step time
    `<= v1.7.0` (`deterministic=False`), while additionally reporting v1.7.0 (`deterministic=True`) for determinism
    speedup comparison. Every matched `(workload, read_mode, batch_size)` cell reports host-wait and H2D-wait latency
    (and step time when the v1.7.0 cell has one) under the same metric key on both sides; a missing metric fails the
    gate, and cells present only in the v2.0 report are not compared.
  - Verify `>= 90%` per-host input scaling efficiency across hosts and peak `/dev/shm` usage within each resource cell's
    and multi-host run's `dev_shm_budget_mib` with zero leaked segments.
  - Measured cells: single-GPU NVIDIA Tesla T4 at `B_local = 64` (8/8 cells PASS: 2.19×–21.13× input throughput,
    1.08×–10.24× faster training steps, 0 leaked `/dev/shm`; plus
    [`benchmarks/gpu_preflight.py`](../../benchmarks/gpu_preflight.py) on Tesla T4: `cuda:0` main, `cpu:0` ref,
    `worker_justdata_jax_loaded=false`, `max_abs_diff_vs_cpu=4.77e-7`, with the `worker_non_cpu_backends` check that
    reads the backend cache not yet rerun on a GPU) and CPU simulated multi-host scaling (`P=1,2,4`; 99.0% at `P=2` and
    99.7% at `P=4` per-host efficiency, `>= 90%` gate passed, 0 leaked `/dev/shm`) in
    [`benchmarks/README.md`](../../benchmarks/README.md). Not yet run: every multi-GPU cell and the single-GPU
    `B_local = 128` and `256` cells. The recorded resource and multi-host runs predate the recorded `dev_shm_budget_mib`
    and the mandatory multi-host check, and the T4 `PASS` came from the earlier gate, so the
    peak-`/dev/shm`-within-budget check awaits a rerun of `benchmark_input_resources.py` and the comparison; the gate
    passes only once these cells and that check pass as well.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
