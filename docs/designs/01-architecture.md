# `xylax` v2.0: Grain + NumPy Host and Pure-JAX Device Architecture

- **Author:** clementpoiret
- **Status:** Implemented (v2.0.0, including the fixes listed under `2.0.0` → `Fixed` in
  [`CHANGELOG.md`](../../CHANGELOG.md), such as `HostStage.op_index_offset` and
  `describe_upstream_host_plan(..., device_ops=)`)
- **Date:** 2026-11-26 (reconciled 2026-12-09)

______________________________________________________________________

## Overview

`xylax` is a multimodal data pipeline library used primarily to feed JAX and Equinox training loops—such as `Equimo` (a
JAX/Equinox vision model library) with `rollfast` (a JAX optimizer and learning-rate schedule library)—covering computer
vision (classification, DINOv2 self-supervised learning, recorded-geometry dense targets (semantic and panoptic
segmentation, instance boxes and masks, depth, optical flow, and camera parameters), continuous-strength corruptions)
and acoustics (five external-oracle-certified audio frontends, audio corruptions, and DCASE 2025 split-safe workflows).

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

1. **JAX-free Host Layer (`xylax.core`, `xylax.vision.host`, `xylax.acoustic.host`):** Runs host-side ingestion and
   transforms inside spawned Google Grain worker processes with zero `jax`, `jaxlib`, or `scipy` imports in host
   packages (enforced statically by `ruff` `TID251` and import tests, and at runtime by the worker guards in Section 1).
   Handles indexed random-access source ingestion, deterministic shuffling, block-interleaved multi-host sharding, media
   decoding, resampling, pure-Pillow CPU `RandAugment` / `TrivialAugment` / `TrivialAugmentWide`
   ([`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py)), variable-shape geometry,
   compact dense target packing, variable-resolution corruptions, and worker-side batch collation into compact
   static-shaped numeric payloads; post-inference restoration (`restore_dense_scores` and its siblings) runs on the main
   host process after Device-to-Host (D2H) transfer.
1. **Pure-JAX Device Layer (`xylax.jax`, `xylax.vision.device`, `xylax.acoustic.device`):** Owns runtime orchestration
   (`PipelineBundle`, `xylax.load`), async double-buffered H2D transfer, and an ordered tuple of pure-JAX `DeviceOp`s
   (`(batch, key=None) -> batch`) starting on vision with `ScaleUint8ToFloat32` (`uint8 -> float32 / 255.0`), followed
   by pointwise photometric policies and DINOv2 (fused `DINOv2PhotometricOp` calling the same color-jitter, grayscale,
   `9×9` separable Gaussian-blur, and solarize kernels as the standalone `ColorJitterOp`, `RandomGrayscaleOp`,
   `GaussianBlur9x9Op`, and `SolarizeOp`), normalization, `RandomErasing`, golden-certified acoustic frontends, acoustic
   augmentations, `padding_mask`-aware batch mixing via mesh-agnostic `[D, B_local, ...]` `jax.vmap` with fixed-step
   log-space Marsaglia-Tsang `sample_beta` (zero cross-device HLO collectives), and late 4D boolean target mask
   expansion (`ExpandTargetIndexMapOp`). Callers can execute `bundle.device_transform` standalone under `jax.jit` (for
   evaluation, offline caching/stats, or avoiding full model recompiles) or fuse it directly inside `@eqx.filter_jit` /
   `jax.jit` training steps across CPU, single-GPU, multi-GPU, and multi-host GPU/TPU topologies.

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
   `pyproject.toml`; v2.0 removes it, so `ty check src/` replaces no import with `Any`).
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
   `fetch_ds`, and a `sys.modules`-mutating v1 `audio` compatibility alias for the acoustic package. These increase
   cognitive load and complicate extending the library for new JAX workloads.

**Proposed Solution:** Replace the TensorFlow and `torchcodec` runtime substrate with a breaking v2.0 library built on
Google Grain + NumPy on the host and pure JAX on the device. Make platform-neutral `jax` a standard base dependency
(never pinning CUDA/TPU `jaxlib` plugins) while forbidding `jax`, `jaxlib`, and `scipy` imports across `xylax.core`,
`xylax.vision.host`, and `xylax.acoustic.host`. Isolate catalog loaders (`hf`, `tfds`, `wilds`) and external-oracle
certification (`golden`) behind optional extras, and retire v1 structural debt.

## Goals

1. **Zero TensorFlow and PyTorch in runtime packages:** Base `xylax`, `xylax[vision]`, and `xylax[acoustic]` install and
   pass import probes across Python 3.11–3.13 and the full test suite on the pinned devenv Python 3.12 (including
   NixOS/`devenv`) with zero runtime imports of `tensorflow`, `torch`, or `torchcodec`. `torch` is excluded from
   `xylax`, `xylax[vision]`, `xylax[acoustic]`, `xylax[hf]`, and `xylax[tfds]`, remaining confined to the opt-in
   `[golden]` (`torch`/`torchaudio`/`torchlibrosa` serve only the acoustic fixture generators; the golden tests
   themselves compare against checked-in `.npz` fixtures and the pinned `opencv-python-headless`) and `[wilds]` extras.
   TensorFlow is excluded from every extra except the opt-in `[tfds-audio]` (`xylax[tfds]` plus `tensorflow-cpu>=2.20`
   on x86_64 Linux, or full `tensorflow>=2.20` on aarch64 Linux and arm64 macOS), which TFDS needs to restore `Audio`
   features; it loads TensorFlow only in the main process, and [`02-sources.md`](./02-sources.md) specifies it.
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
   checks that zero modules under `src/xylax/core/`, `src/xylax/vision/host/`, `src/xylax/acoustic/host/`, or eager
   modality registration/spec modules import `jax`, `jaxlib`, or `scipy`, and ensure spawned Grain workers never
   initialize GPU/TPU JAX backends. Assign each transform one authoritative backend (no duplicate NumPy and JAX
   implementations), keep pointwise photometrics and DINOv2 on JAX device, and lock `RandAugment`/`TrivialAugment`
   (RA/TA) permanently to pure-Pillow host CPU execution
   ([`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py)) per Stage 0 empirical
   GPU/TPU benchmarks.
1. **Topology-agnostic JAX/Equinox ergonomics:** Support CPU, single-GPU, multi-GPU (`NamedSharding`), and multi-host
   GPU/TPU (`TopologySpec` + block-interleaved global-batch sharding) through one typed `PipelineBundle` API with
   required `global_batch_size`, `bundle.run_key`, shard-balanced evaluation (`padding_mask`), mesh-agnostic
   `padding_mask`-aware batch mixing, coordinate-addressed deterministic host and device PRNG, $O(1)$ committed-batch
   `ReplayState` resume across built-in sources, and one-switch synchronous debugging (`num_workers=0`).
1. **Numerical similarity to v1.7, external-oracle certification, and security preservation:** Stay within documented
   per-op numerical tolerance budgets against v1.7.0 across deterministic vision and acoustic transforms (stochastic
   augmentations draw from PCG64/JAX Threefry instead of TF Philox and are checked against seeded statistical bounds,
   not v1.7.0 outputs). Pass all 26 golden tests ([docs/golden_tests.md](../golden_tests.md)) — 23 acoustic golden tests
   (17 frontend tests across the five certified frontends plus 6 fixture-policy tests) against the unmodified
   external-oracle fixtures and tolerances in `tests/acoustic/golden/`, plus 3 vision Poisson cloning golden tests —
   while preserving all v1.7 untrusted-media limits (including Zenodo—an open scientific archive hosting dataset tar/zip
   artifacts) and DCASE 2025 split-leakage guards.
1. **Codebase simplification and full static typing:** `ty check src/` passes with zero type errors across the source
   tree and no `replace-imports-with-any` entries. Retire the v1 `audio` compatibility alias, `smart_merge`,
   `core/presets.py`, `core/adapters.py`, 34-parameter `load_ds`, closure factories, and the 27 module-level mutable
   registry dicts in favor of frozen `_SerializableConfig` specs and minimal registries.

## Non-Goals

- **v1.x backward compatibility:** Preserving `tf.data.Dataset` return values, 4-tuple stage factories, v1 preset
  hashes, v1 in-graph lazy cache materialization (`CachePolicy` is eager-only), or reading v1 `records.tfrecord`,
  inventory, or replay artifacts. The TensorFlow-based 1.x line ends at the `v1.7.0` tag.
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
  distributed checkpoint storage (owned by callers such as Equinox/`Equimo`, `rollfast`, and Orbax; `xylax` exposes
  serializable state only).
- **New ML tasks:** Adding video clip pipelines or text tokenization in v2.0; boxes, depth, and optical flow enter only
  as `VisionDenseSpec` target families replayed through one recorded geometry (Section 6.1), not as dedicated task specs
  or augmentation stacks.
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
  [`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py) (`PIL.Image`, `ImageEnhance`,
  `ImageOps`; zero OpenCV `cv2` imports or calls; no device RA/TA module exists). Pointwise photometrics, DINOv2's
  unconditional 2-pass separable `9×9` `GaussianBlur`, `ScaleUint8ToFloat32`, normalization, `RandomErasing`,
  `Mixup`/`CutMix`, and late `ExpandTargetIndexMapOp` remain on JAX device.
- **Question 2 — Resolved (Packaging, `array-record` Marker & `grain==0.2.19` `tree_lib` Isolation):** All v2.0
  dependencies (`grain>=0.2,<0.3`, `numpy`, `pyarrow>=18.0.0`, `jax`, `loguru>=0.7.3`, `filelock>=3.20`,
  `threadpoolctl`, `soxr>=0.5`, `soundfile>=0.12`, `pillow>=12.2.0`, `opencv-python-headless`, optional `av`, and
  `tensorflow-datasets>=4.9.10` and `array-record>=0.9.0; sys_platform != 'win32'` in `[tfds]`) resolved cleanly across
  Python 3.11–3.13 under [`devenv.nix`](../../devenv.nix) and the pinned `uv@0.11.16` lock workflow in
  [AGENTS.md](../../AGENTS.md), with `[tool.uv] conflicts = [[{ extra = "golden" }, { extra = "wilds" }]]` scoping
  `pytorch-cpu` to `[golden]` in [`pyproject.toml`](../../pyproject.toml). Runtime inspection confirmed that
  `grain==0.2.19` (`grain._src.core.tree_lib`) unconditionally imports `jax.tree_util` inside spawned `mp_prefetch`
  workers *before* `worker_init_fn` executes, so setting `JAX_PLATFORMS=cpu` alone is ignored;
  [`assert_worker_isolation()`](../../src/xylax/core/engine.py) therefore also forces the CPU platform on the
  already-imported `jax` module and verifies that no non-CPU XLA backend is initialized (Section 1, Grain `tree_lib`
  GPU-context guard).

## Critical User Journeys (CUJs)

### CUJ 1: Online JAX/Equinox Vision Training & Deterministic Mid-Epoch Resume Across Topologies

- **Given:** An Equinox training script (e.g., `Equimo` + `rollfast`) running on 1 GPU, 8 GPUs (`NamedSharding`), or a
  multi-host TPU/GPU slice, using an ImageNet RSB (`imagenet_a2`) or DINOv2 preset over a Hugging Face dataset (`hf:`)
  or local Arrow IPC inventory, with `tensorflow` and `torch` absent from the environment.
- **When:** The user builds a `ReplayEpoch` via
  `xylax.load_replay_epoch(..., epoch=epoch_idx, state=saved_state, loader_options=LoaderOptions(global_batch_size=..., seed=..., mode="train"))`,
  iterates sharded `uint8` device batches via `epoch.bundle.iter_device(sharding=...)`, applies
  `epoch.bundle.device_transform(batch, epoch.bundle.run_key)` inside `@eqx.filter_jit def train_step(...)`, commits
  each completed step via `state = state.with_next_batch(state.next_batch + 1)`, and later resumes after preemption.
- **Then:** Host workers execute pure-Pillow RA/TA (when enabled, e.g., `imagenet_a2`) without initializing JAX GPU/TPU
  backends or oversubscribing CPU threads, and PCIe transfers compact `uint8` batches within `/dev/shm` budgets. On
  device, `ScaleUint8ToFloat32`, pointwise photometrics / DINOv2 (`9×9` separable `GaussianBlur`), normalization,
  `RandomErasing`, and zero-collective `[D, B_local]` `per_device` Mixup/CutMix (via fixed-step Marsaglia-Tsang
  `sample_beta`) execute fused inside XLA with 1 compilation, throughput `>= v1.7.0`, and step time `<= v1.7.0`.
  Resuming from `ReplayState` (on the process index, `LoaderOptions`, and topology that saved it; §5) seeks in $O(1)$
  via block-interleaved global-batch sharding and reproduces identical host and device streams without external JAX key
  checkpointing.

### CUJ 2: Dense Semantic, Panoptic & Multi-Task Training and Variable-Shape Evaluation

- **Given:** A local LaRS archive admitted via `admit_inventory`, an ordered local image/mask file list
  (`dense_views_from_files`), a SHIFT camera view read in place from its Hugging Face archives (`shift:front`), or a
  custom `RecordSource` with arbitrary rectangular image resolutions and strict integer class/segment PNG masks.
- **When:** During training, host workers validate raw PNG IHDR headers, sample one recorded geometry per sample, replay
  it over the image and every `VisionDenseSpec` target family (compact semantic/panoptic/instance encoding as
  `int16[H, W]` index maps plus 1D target tables, and depth, flow, and camera fields), and pass batches to `DeviceStage`
  (running either masked-luminance `PhotometricDistortionOp` (`photometric=PhotometricDistortionConfig(...)`) with
  `CONSTANT` border restoration via `source_valid_mask` or, mutually exclusively, unmasked `ColorJitterOp`
  (`color_jitter=...`), followed by late per-family expansion into `semantic["masks"]`, `panoptic["masks"]`, and
  `instances["masks"]`). During batched or multi-host evaluation (`eval_long_side=1024`, `patch_size=16`,
  `drop_remainder=False`), host workers pad images onto a fixed patch-aligned `eval_canvas` (or the caller uses
  `xylax.vision.load_bucketed_eval` to run $K \le 6$ fixed single-shape bundles in lockstep) with sentinel-padded tail
  batches (`padding_mask=False`), then transfer compact logits D2H for host OpenCV `restore_dense_scores` /
  `restore_dense_predictions` (and boxes, flow, intrinsics, and 3D boxes through `restore_boxes`, `restore_flow`,
  `restore_intrinsics`, and `restore_boxes_3d`).
- **Then:** Corrupt or paletted PNG masks fail fast with record-attributed errors, and mask IPC/PCIe volume drops by
  `(T / 2)×` (Section 6.1). Each bundle compiles 1 XLA graph, multi-host evaluation yields identical batch counts on
  every host (zero collective deadlocks), and host score restoration operates on compact logits (Section 6.1) with zero
  XLA recompilations.

### CUJ 3: Torch-Free Acoustic Training, DCASE 2025 Split-Safe Stats, and Golden Verification

- **Given:** A Hugging Face audio dataset (`hf:` URI or `xylax.sources.from_hf`) or local DCASE 2025 audio directory
  containing WAV/FLAC/OGG (and optionally MP4/M4A/AAC when `[acoustic-ffmpeg]` is installed) in a runtime training
  environment with zero `tensorflow`, `torch`, or `torchcodec`.
- **When:** In the zero-`torch` runtime environment, the user builds a single-host eval-mode `stats_bundle` over the
  `"dev_train_25"` training split
  (`make_source_dataset(root, split="dev_train_25", ..., loader_options=LoaderOptions(global_batch_size=..., mode="eval"))`)
  and computes training-only feature statistics via
  `xylax.acoustic.stats.compute_feature_stats(stats_bundle, groupby="device")` (enforcing DCASE 2025 split-leakage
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
- **When:** The user calls `admit_inventory` (writing a SHA-256-verified uncompressed Arrow IPC `xylax.inventory.v1`
  snapshot with declared `InventoryFilter` reporting), attaches an ephemeral local-SSD `CachePolicy` (`xylax.cache.v1`)
  and a `MetadataSidecar`, evaluates corruption/Poisson transforms, inspects a failing record using `num_workers=0`
  (eager `bundle.device_transform`) and `bundle.describe()`, or opens a v1 TFRecord snapshot.
- **Then:** Untrusted archives enforce all path-traversal, symlink, and media byte/pixel budgets, and host `np.float64`
  preserves Poisson/geometry precision. Deterministic vision caches stay 4× smaller as `uint8` at `"host_ready"` while
  stochastic training caches stop safely at `"host_preprocessed"`. Synchronous `num_workers=0` produces identical RNG
  outputs with standard Python stack traces and structured `(source, split, record_id, path, worker_pid, stage)` errors
  (with `worker_pid == os.getpid()`), and main-process `MetadataSidecar` updates never race across worker processes.

______________________________________________________________________

## Technical Plan (Architecture)

### 1. Package Layout & Acyclic Host-Worker Import Firewall

`xylax` v2.0 makes platform-neutral `jax` a standard base dependency (matching Equinox, Optax, and Orbax—never pinning
CUDA or TPU `jaxlib` wheels) while enforcing an **acyclic one-way package firewall**:
`xylax.jax -> xylax.sources -> xylax.core`: `core` never imports `sources`, `jax`, or modality packages; `sources`
imports only `core`; and `xylax.jax` never imports modality packages (enforced by
[`tests/test_import_firewall.py`](../../tests/test_import_firewall.py)). The modality-neutral `xylax.sources` layer
(local tables and manifests, Arrow IPC, Hugging Face, TFDS, `wrap`, `project`, and the `hf:` / `tfds:` URI loaders) is
specified in [`02-sources.md`](./02-sources.md).

Under `spawn` multiprocessing—required alongside JAX/CUDA because `fork` deadlocks C++/CUDA threads—initializing
`jaxlib`/CUDA inside CPU workers causes VRAM exhaustion and hangs. The firewall therefore separates three verification
layers:

1. **Static & host-module isolation:** Zero `jax`, `jaxlib`, or `scipy` imports exist anywhere under `src/xylax/core/`,
   `src/xylax/sources/`, `src/xylax/vision/host/`, `src/xylax/acoustic/host/`, or eager modality registration/spec
   modules (`src/xylax/vision/{specs,presets,datasets}.py`,
   `src/xylax/acoustic/{configs,presets,datasets,schema,evals}.py`). Enforced statically via `ruff` `TID251` and by
   subprocess import tests ([`tests/test_import_firewall.py`](../../tests/test_import_firewall.py)) asserting that
   importing host packages never loads `jax`, `jaxlib`, or `scipy`. `grain` is imported only in
   [`core/engine.py`](../../src/xylax/core/engine.py), and only inside functions.
1. **Spawned-worker device-package guard:** Inside Grain `mp_prefetch` workers, the worker initializer and every
   post-unpickle check assert that `xylax.jax`, `xylax.vision.device`, `xylax.acoustic.device`, `tensorflow`, `torch`,
   `torchaudio`, `torchcodec`, and `torchvision` are absent from `sys.modules` (catching custom user `__main__` scripts
   leaking device objects), and a read-only re-check of that set and of the CPU-only backend guard below runs after
   every record read and again after each record's host transforms. Before workers spawn, `preflight_worker_source`
   (§4.2) rejects a source graph that references a banned module.
1. **Grain `tree_lib` GPU-context guard:** Because `grain==0.2.19` (`grain._src.core.tree_lib`) unconditionally imports
   `jax.tree_util` inside spawned workers before `worker_init_fn` executes,
   [`assert_worker_isolation()`](../../src/xylax/core/engine.py) calls `os.environ.setdefault("JAX_PLATFORMS", "cpu")`
   plus `jax_config.update("jax_platforms", "cpu")` via `sys.modules.get("jax")` (remaining Ruff `TID251`-clean) and
   asserts zero non-CPU XLA backends are initialized by reading `jax._src.xla_bridge._backends` (never the initializing
   `jax.extend.backend.backends()`).

Top-level `xylax`, `xylax.core`, `xylax.sources`, `xylax.vision`, `xylax.acoustic`, and the four host subpackages
(`xylax.vision.host`, `xylax.vision.host.sources`, `xylax.acoustic.host`, `xylax.acoustic.host.sources`) resolve their
exports through PEP 562 lazy `__getattr__` / `__dir__` hooks built by the shared `bind_lazy_exports` helper in
[`src/xylax/_lazy.py`](../../src/xylax/_lazy.py), while the two host corruption packages
(`xylax.vision.host.corruptions`, `xylax.acoustic.host.corruptions`) import their operator submodules and public exports
eagerly, staying JAX- and SciPy-free like the rest of the host packages:

- Top-level [`src/xylax/__init__.py`](../../src/xylax/__init__.py) exposes `__version__`, the lazy `sources` submodule,
  and **exactly 9 lazy public symbols**: JAX-free inventory entrypoints (`admit_inventory`, `open_inventory` from
  [`src/xylax/core/inventory.py`](../../src/xylax/core/inventory.py)), JAX-bound orchestration (`PipelineBundle`,
  `ReplayEpoch`, `load`, `load_inventory`, `load_replay_epoch` from
  [`src/xylax/jax/loader.py`](../../src/xylax/jax/loader.py) and `compute_feature_stats` from
  [`src/xylax/jax/stats.py`](../../src/xylax/jax/stats.py)), and `create_corruption_datasets` from
  [`src/xylax/corruptions.py`](../../src/xylax/corruptions.py). Lower-level JAX runtime primitives (`DeviceStage`,
  `DevicePrefetcher`, `etl`, `topology_from_jax`, `sample_beta`, `apply_scoped_batch_mix`, etc.) live in
  [`src/xylax/jax/__init__.py`](../../src/xylax/jax/__init__.py) and are **not** re-exported at top-level `xylax`;
  `xylax.jax` injects `jax.profiler.TraceAnnotation` into the JAX-free host engine
  ([`src/xylax/core/engine.py`](../../src/xylax/core/engine.py)) as an optional tracing callback.
- [`src/xylax/core/__init__.py`](../../src/xylax/core/__init__.py) keeps its Arrow-backed `cache` / `inventory` exports
  lazy so importing `xylax.core` does not eagerly load `pyarrow`, while the
  [`xylax.sources`](../../src/xylax/sources/__init__.py) PEP 562 loader ensures that importing `xylax.sources` and
  calling `from_hf` in an `[hf]`-only environment never requires Pillow, OpenCV, `soundfile`, or `soxr`.
- Modality bundle/stats orchestrators ([`src/xylax/corruptions.py`](../../src/xylax/corruptions.py),
  [`src/xylax/vision/minic.py`](../../src/xylax/vision/minic.py),
  [`src/xylax/vision/eval_buckets.py`](../../src/xylax/vision/eval_buckets.py) re-exported at
  `xylax.vision.load_bucketed_eval`, [`src/xylax/vision/pipelines.py`](../../src/xylax/vision/pipelines.py),
  [`src/xylax/acoustic/corruptions.py`](../../src/xylax/acoustic/corruptions.py),
  [`src/xylax/acoustic/dcase2025.py`](../../src/xylax/acoustic/dcase2025.py),
  [`src/xylax/acoustic/stats.py`](../../src/xylax/acoustic/stats.py)) live outside `*.host.*`.
- **Lazy-safe registration lifecycle:** Modality registration modules (`vision/{presets,datasets,specs}.py` and
  `acoustic/{presets,datasets,configs,schema,evals}.py`) register JAX-free frozen `PipelineSpec` dataclasses and
  `RecordSource` URI factories on `import xylax.vision` / `import xylax.acoustic` without importing `*.device.*`
  ([`src/xylax/vision/specs.py`](../../src/xylax/vision/specs.py) eagerly imports its geometry config, target family
  configs, aliases, and validation bounds from
  `vision/host/{geometry,semantic_targets,panoptic_targets,instance_targets,field_targets}.py`, which keep Pillow/OpenCV
  lazy and import zero JAX/SciPy, and `vision/datasets.py` lists the `shift:<view>` catalog entries from
  `vision/host/sources/_catalog.py` without importing the SHIFT adapter); device modules (`vision/device/*`,
  `acoustic/device/*`) are imported lazily only inside `spec.compile()` in the main process.

```text
+---------------------------------------------------------------------------------+
|                              OPTIONAL EXTRAS                                    |
|  [hf]: datasets>=4.5.0,   [tfds]: tensorflow-datasets>=4.9.10,                  |
|        huggingface-hub>=1.0       array-record>=0.9.0 (non-win32)               |
|  [tfds-audio]: [tfds] + tensorflow-cpu>=2.20 (x86_64 Linux) or tensorflow>=2.20 |
|                (aarch64 Linux, arm64 macOS); TFDS Audio, main process only      |
|  [wilds]: wilds>=2.0.0    [acoustic-ffmpeg]: av (PyAV)                          |
|  [golden]: torch, torchaudio, torchlibrosa, opencv-python-headless (CI only)    |
+---------------------------------------------------------------------------------+
           |  (RecordSource / AudioDecoder;            |  (verify acoustic.device
           v   golden verifies vision.host.poisson)    v   frontends)
+-----------------------------------------+    +----------------------------------+
|    HOST PACKAGES (0% JAX/scipy;         |    |    DEVICE & RUNTIME PACKAGES     |
|    statically enforced via ruff TID251) |    |    (PURE JAX; <- core, sources)  |
|                                         |    |                                  |
|  xylax.core (modality-neutral)       |    |  xylax.jax                    |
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
|   - cache.py                            |    |  xylax.corruptions            |
|                                         |    |                                  |
|  xylax.sources (02-sources.md)       |    |                                  |
|   - tabular, arrow, hf, tfds, wrapping, |    |                                  |
|     mapping, uris (<- imports core)     |    |                                  |
|                                         |    |                                  |
|  xylax.vision.host                   |    |  xylax.vision.device          |
|   - decode.py (Pillow + header guards)  |    |   - ScaleUint8ToFloat32,         |
|   - crops.py, auto_augment.py           |    |     photometrics, 9x9 blur,      |
|     (pure-Pillow CPU RA/TA, zero cv2)   |    |     normalize, RandomErasing,    |
|   - OpenCV restore_dense_scores, flow & |    |     Mixup/CutMix, late mask      |
|     filters/corruptions (per-sample)    |    |     expansion, upsample helper   |
|   - geometry.py (SpatialView engine),   |    |  xylax.vision.{minic,         |
|     {semantic,panoptic,instance,field}_ |    |    eval_buckets, pipelines}      |
|     targets.py (target families)        |    |                                  |
|   - poisson.py (np.float64 FFT DST-I)   |    |                                  |
|   - compositing.py, horizon.py,         |    |                                  |
|     colorspace.py, heatmaps.py          |    |                                  |
|   - sources/{zenodo,wilds,shift}        |    |                                  |
|                                         |    |                                  |
|  xylax.acoustic.host                 |    |  xylax.acoustic.device        |
|   - decoding.py (soundfile + opt. av)   |    |   - WavMix (pre-STFT),           |
|   - resampling.py (soxr), segment.py    |    |     STFT/Mel/LogMel/MFCC/PCEN/   |
|   - channel.py, preprocessing.py,       |    |     Kaldi/AST (Precision.HIGHEST)|
|     waveform_augment.py, _signal.py     |    |   - FeatureNorm, SpecAugment+,   |
|   - adapters.py, metadata.py            |    |     ConvertLayout, Patchout,     |
|   - corruptions/ (pure-NumPy ops),      |    |     AudioMixup/CutMix/MixStyle   |
|     eval_views.py                       |    |  xylax.acoustic.{corruptions, |
|   - sources/{dcase2025,_dcase}.py       |    |    dcase2025, stats}             |
|                                         |    |                                  |
+-------------------+---------------------+    +-----------------+----------------+
                    |  Static compact NumPy batch + masks        ^
                    +---- ONE-WAY H2D (async double-buffered) ---+
                          per-leaf device_put / local-data
```

Dependency allocation in [`pyproject.toml`](../../pyproject.toml):

| Extra / Layer                                  | Packages                                                                                                                                                                                                                                                                                                                                                    | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| :--------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Core (`xylax`)                                 | `grain>=0.2,<0.3`, `numpy`, `pyarrow>=18.0.0`, `jax`, `loguru>=0.7.3`, `filelock>=3.20`, `threadpoolctl`                                                                                                                                                                                                                                                    | Zero `tensorflow`, zero `torch`, zero direct `scipy`. Platform-neutral `jax` (never pins CUDA/TPU `jaxlib` plugins); `ruff` `TID251` bans `jax`, `jaxlib`, and `scipy` in `core/`, `sources/`, `vision/host/`, `acoustic/host/`, and eager modality modules.                                                                                                                                                                                                                                                                                                   |
| Vision (`xylax[vision]`)                       | `pillow>=12.2.0`, `opencv-python-headless`                                                                                                                                                                                                                                                                                                                  | Functional specialization: Pillow for `uint8` decode, `timm`-parity bicubic/bilinear crops, and pure-Pillow host CPU RA/TA; OpenCV for multi-channel `float32` `restore_dense_scores`, spatial filters, and corruptions.                                                                                                                                                                                                                                                                                                                                       |
| Acoustic (`xylax[acoustic]`)                   | `soundfile>=0.12`, `soxr>=0.5`                                                                                                                                                                                                                                                                                                                              | Zero `torch`, zero `torchcodec`, zero direct `scipy` dependency or host-worker `scipy` imports (pure NumPy covers all host audio filters and corruptions).                                                                                                                                                                                                                                                                                                                                                                                                     |
| Acoustic Containers (`xylax[acoustic-ffmpeg]`) | `av` (PyAV)                                                                                                                                                                                                                                                                                                                                                 | Optional torch-free demuxer for MP4/M4A/AAC/WebM HF audio datasets.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Catalog Extras                                 | `[hf]` (`datasets>=4.5.0`, no `[audio]` extra, and `huggingface-hub>=1.0`, which `shift:` downloads use); `[tfds]` (`tensorflow-datasets>=4.9.10`, `array-record>=0.9.0; sys_platform != 'win32'`); `[tfds-audio]` (`xylax[tfds]`, `tensorflow-cpu>=2.20` on x86_64 Linux, `tensorflow>=2.20` on aarch64 Linux and arm64 macOS); `[wilds]` (`wilds>=2.0.0`) | Catalog loaders stay isolated; optional `[wilds]` resolves standard PyPI `torch` wheels when opted into; `[tfds-audio]` is the only extra carrying TensorFlow ([`02-sources.md`](./02-sources.md)).                                                                                                                                                                                                                                                                                                                                                            |
| Golden CI (`xylax[golden]`)                    | `torch==2.10.0`, `torchaudio==2.10.0`, `torchlibrosa==0.1.0`, `opencv-python-headless==5.0.0.93`                                                                                                                                                                                                                                                            | Opt-in golden suite environment: `opencv-python-headless` is the Poisson oracle, the acoustic golden tests compare against checked-in `.npz` fixtures, and `torch`/`torchaudio`/`torchlibrosa` serve only the `tests/acoustic/golden/*/generate_*_golden.py` fixture generators; `[tool.uv] conflicts = [[{ extra = "golden" }, { extra = "wilds" }]]` scopes `[tool.uv.sources]` `pytorch-cpu` to `[golden]` in `uv@0.11.16`. Downstream `pip` users pass `--extra-index-url https://download.pytorch.org/whl/cpu` because `pip` ignores `[tool.uv.sources]`. |
| Dev (`xylax[dev]`)                             | `datasets>=4.5.0`, `matplotlib>=3.10.8`, `opencv-python-headless`, `pillow>=12.2.0`, `pytest>=9.0.2`, `soundfile>=0.12`, `soxr>=0.5`                                                                                                                                                                                                                        | Public test/example convenience extra, separate from the `[dependency-groups].dev` development group.                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

### 2. Core Data Flow (Online Training/Eval & Stage-Typed Offline ETL)

Online training and evaluation enforce a strict one-way H2D crossing. Both `HostStage` (segmented into `preprocess` and
`augment` per-sample `HostTransform` tuples, the `host_preprocess` and `host_augment` segments below, plus the
AND-of-ORs `required_input_keys` that `load` checks against the source before iteration, specified in
[`02-sources.md`](./02-sources.md)) and `DeviceStage` (an ordered tuple of typed `DeviceOp`s carrying `scope`,
`is_stochastic`, and optional named `cutpoint` tags) declare exact stochastic boundaries so `CachePolicy` auto-caches at
the latest deterministic cutpoint without silently freezing training augmentations. Preprocess is deterministic by
convention, not by validation: a stochastic preprocess op runs with record-addressed RNG and makes an `"auto"`
`CachePolicy` raise `stochastic_upstream` unless `allow_stochastic_freeze=True`.

```text
ONLINE TRAINING / EVALUATION (Strict One-Way H2D)
=================================================
[RecordSource: xylax.sources leaves (tables, manifests, Arrow IPC, HF, TFDS ArrayRecord, wrap) / stores]
   |
   |  (Grain MapDataset + stateless O(1) Feistel index shuffle + sentinel -1 tail pad
   |   + block-interleaved global-batch sharding; spawn workers, threadpoolctl clamp)
   v
[HostStage (all HostTransforms run inside one per-slot Grain map transform in core.engine;
            bypassed for sentinel -1 pad slots)]
   |  1. host_preprocess (HostStage.preprocess, deterministic by convention: decode, header/byte guards, format norm, soxr resample,
   |                      audio channel selection & conditioning; vision eval views and eval crops, dense
   |                      ValidateDenseSample, eval-mode recorded geometry on the fixed eval_canvas and eval-mode
   |                      target families incl. compact int16 index maps, and non-stochastic train crops)
   |  2. host_augment    (HostStage.augment: stochastic vision crops, train-mode recorded geometry and target
   |                      families, DINOv2 multi-crop, pure-Pillow CPU RA/TA, audio waveform_augment -> segment /
   |                      multi_crop [B, V, T, C], with segment placed here in every mode)
   v
[Engine Collation: worker-side .batch(host_batch_size) + sentinel dynamic-dim reconciliation]
   |  (Compact static NumPy batch indexed synchronously when num_workers == 0, else via Grain mp_prefetch with
   |   shared-memory transport for >= 64 KiB numeric leaves; every batch carries rank-0 epoch/view/batch_index;
   |   zero strings in IPC; main process retains host (global_record_index, view_id, padding_mask) and joins
   |   string metadata via source.get_record_metadata(idx) + PipelinePlan descriptors)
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
   |                        (both chains: augmentations, mixers, and PrepareAudioLabelsOp label smoothing only
   |                         when apply_aug = mode == "train" or augment_eval and no multi_crop view axis; label
   |                         mixers with prob <= 0.0 are not compiled; PrepareAudioLabelsOp only for a non-text
   |                         label_transform with no label mixer)
   |  - Vision order:       ScaleUint8ToFloat32 (uint8->f32/255.0, restoring float32 CONSTANT
   |                        spec.geometry.image_pad_value/255.0 on ~source_valid_mask)
   |                        -> [0, 1] photometrics (source_valid_mask contrast + CONSTANT restore)
   |                           / DINOv2PhotometricOp (fused permuted jitter, grayscale,
   |                           9x9 blur, solarize@0.5 kernels) + IBOTBlockMaskOp
   |                        -> optional NormalizeImage (normalize_image=True, the default)
   |                        -> optional PermuteNHWCToNCHW
   |                        -> classification only: optional RandomErasingOp (train or augment_eval,
   |                           random_erasing_prob > 0.0) -> [D, B_local] vmap padding_mask-aware MixupCutMixOp
   |                           (0-collective sample_beta + xylax.jax.mixing.smooth_labels;
   |                            or optional PrepareLabelsOp when mixing inactive)
   |                        -> dense only: one late ExpandTargetIndexMapOp per target family with an index map
   |                           -> 4D bool <family>["masks"]
   |  (Executed standalone via jax.jit OR fused inside @eqx.filter_jit train_step)
   v
[Equinox / JAX Model Forward + Backward + rollfast Optimizer Step]
   |  (Dense eval only: compact patch-grid/canvas logits D2H -> host OpenCV
   |   restore_dense_scores / restore_dense_predictions / restore_flow, plus affine
   |   restore_boxes / restore_intrinsics / restore_boxes_3d, with zero XLA recompiles)


STAGE-TYPED OFFLINE CACHE & STATS CUTPOINTS (Eager Per-Sample Arrow IPC; Auto-Gated by is_stochastic)
=====================================================================================================
  cutpoint="host_preprocessed"  : [host_preprocess] -> per-sample Arrow IPC cache
                                  (auto-default when host_augment is stochastic: caching decoded RGB
                                   images or resampled waveforms prior to stochastic crops/host augs)
  cutpoint="host_ready"         : [host_preprocess + host_augment] -> per-sample Arrow IPC cache
                                  (vision deterministic default; acoustic deterministic-host with
                                   pre-STFT WavMix or AST ASTMixWaveformsOp; reloads into DeviceStage)
  cutpoint="device_frontend"    : [HostStage] -> [Main-Process DeviceStage prefix (jax.jit when num_workers > 0,
                                  eager at 0) -> unbatch,
                                  strip padding_mask==False] -> per-sample Arrow IPC / np.float64 stats
                                  (acoustic deterministic-host default without pre-STFT WavMix or AST
                                   ASTMixWaveformsOp; reloads into post-cutpoint DeviceStage tail)
```

All three cache cutpoints materialize eagerly in canonical `0..N-1` record order and persist **unbatched per-sample
records** (for `"device_frontend"`, [`xylax.jax.etl`](../../src/xylax/jax/etl.py) unbatches each local prefix output and
drops `padding_mask == False` tail rows before writing Arrow IPC). Reloading any cache still executes shuffling,
block-interleaved sharding, engine batching, and tail padding dynamically.

### 3. Declarative Specs, `PipelineBundle` & Minimal Registries

v1's 4-tuple `(preprocess_fn, augment_fn, late_augment_fn, postprocess_fn)`, 34-parameter `load_ds`, `smart_merge`,
closure factories, `inspect.signature` config resolvers, `core/presets.py`, `core/adapters.py`, and 27 module-level
registry dicts are retired and consolidated onto existing TF-free primitives:

1. **Unified Frozen Specs (`_SerializableConfig` & `PipelineSpec`):** Promote `_SerializableConfig` (`to_dict`,
   `to_json`, `from_dict`, `from_json`, `replace`, `hash`, and `validate`, with `to_dict` recursing through nested
   configs and dataclasses to feed `to_json`, `hash`, and `preset_hash()`) from
   [`src/xylax/acoustic/configs.py`](../../src/xylax/acoustic/configs.py) into
   [`xylax.core.specs`](../../src/xylax/core/specs.py), backed by the canonical serializer `canonical_config_json` in
   [`xylax.core.executed_config`](../../src/xylax/core/executed_config.py) (retiring v1's duplicate JSON serializers and
   `core/presets.py` / `ResolvedPreset`; three compact sorted-key `json.dumps` encoders remain outside it:
   `AdmittedInventory.source_digest()` and `MetadataSidecar.view_key` emit byte-equivalent UTF-8, while
   `MetadataSidecar.digest` escapes non-ASCII characters). Module-local identity digests encode through the same
   serializer: corruption descriptor `to_json` / `identity`, `CompositeDescriptor.identity`, `corruption_stack_identity`
   (an ordered JSON list, so step order is part of the identity), the dense-loader `record_seeds_sha256` digest, and the
   acoustic frontend, AST, and EfficientAT op `__hash__` methods, so a non-finite value in any of them raises
   `ValueError`. Reuse `AudioPreset` and its nested configs (`STFTConfig`, `MelConfig`, etc.) in
   [`acoustic/configs.py`](../../src/xylax/acoustic/configs.py), the spatial `DenseGeometryConfig` in
   [`vision/host/geometry.py`](../../src/xylax/vision/host/geometry.py), and the dense target family configs
   (`SemanticTargetConfig`, `PanopticTargetConfig`, `InstanceTargetConfig`, `DepthTargetConfig`, `FlowTargetConfig`,
   `CameraTargetConfig`) in `vision/host/*_targets.py`, mirroring that frozen dataclass pattern for vision
   (`VisionClassificationSpec` with `num_repeats: int = 1` for Repeated Augmentation, `VisionDINOv2Spec`, recorded
   `VisionDenseSpec` and non-recorded `VisionPairedSegmentationSpec` with `eval_canvas: tuple[int, int] | None = None`).
   Presets live directly in `Registry[PipelineSpec]` (with explicit aliases such as `"cifar10"` -> `"cifar"` where v1
   relied on prefix fallback) and construct via `Spec.from_preset(...).replace(...)`.
1. **Modality-Neutral Compilation (`spec.compile`) without `core -> modality` Imports:** Each modality's `PipelineSpec`
   subclass implements an abstract method
   `spec.compile(mode: PipelineMode, *, start_cutpoint: str | None = None, mixing_scope: MixingScope = "per_device", data_shards: int = 1) -> PipelinePlan`
   returning:
   - `HostStage(preprocess: tuple[HostTransform, ...] = (), augment: tuple[HostTransform, ...] = (), op_index_offset: int = 0, required_input_keys: tuple[tuple[str, ...], ...] = ())`
     (in [`xylax.core.specs`](../../src/xylax/core/specs.py), exposing `is_preprocess_stochastic`,
     `is_augment_stochastic`, `is_stochastic`, and `accepted_input_keys` (the keys of a leading `SelectInputKeys`, else
     `None`) properties; `required_input_keys` and `SelectInputKeys` are specified in
     [`02-sources.md`](./02-sources.md)): Grain-independent picklable `HostTransform` callables (frozen `@dataclass`es
     for every built-in op except the plain-class `DCASE2025Task1Adapter`, a public standalone adapter that no built-in
     spec places in a `HostStage` because `DCASE2025RecordSource` decodes audio and attaches DCASE metadata and labels
     itself; `__call__(self, sample: dict[str, Any], rng: np.random.Generator | None) -> dict[str, Any]` with
     `is_stochastic: bool`), executed inside [`xylax.core.engine`](../../src/xylax/core/engine.py) both for
     training/eval batches and for the per-record canonical stream `iter_canonical_records` feeds to cache
     materialization. The engine keeps `grain` a lazy import and ships only picklable module-level transforms (zero
     captured user closures, zero worker-side registry lookups, zero `grain` imports outside
     [`engine.py`](../../src/xylax/core/engine.py)). `op_index_offset` counts stochastic upstream ops already applied,
     so a tail plan keeps full-pipeline host `op_index` values.
   - `DeviceStage(ops: tuple[DeviceOp, ...] = (), op_index_offset: int = 0)` (in
     [`xylax.jax.stages`](../../src/xylax/jax/stages.py), implementing the JAX-free `DeviceTransform` protocol in
     [`xylax.core.protocols`](../../src/xylax/core/protocols.py), which also exports `CANONICAL_ARRAY_DTYPES` and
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
   - Both stages travel in the frozen
     `PipelinePlan(host: HostStage, device: DeviceTransform, host_schema: BatchSchema, device_schema: BatchSchema, num_repeats: int = 1, supported_cutpoints: tuple[str, ...] = HOST_CUTPOINTS, view_descriptors: tuple[Mapping[str, Any], ...] = (), layout: str | None = None)`
     (in [`xylax.core.specs`](../../src/xylax/core/specs.py)). The loader specializes both schemas to the host and
     global batch sizes; cache cutpoint resolution ([`core/cache.py`](../../src/xylax/core/cache.py)) validates an
     explicit cutpoint against `supported_cutpoints` and picks the `"auto"` cutpoint from it; the engine reads
     `num_repeats` for repeated-augmentation slot addressing and `view_descriptors` for the sidecar view and the static
     `view_id`; and `compute_feature_stats` resolves named axes through `layout` (except at `"device_frontend"`, where
     it passes `layout=None`). Construction raises `TypeError` for a wrong-typed `host`, `device` (callable with a
     boolean `is_stochastic`), schema, `supported_cutpoints`, or `view_descriptors`, and `ValueError` for a `bfloat16`
     leaf in `host_schema` (`bfloat16` is allowed only in `device_schema`), a non-integer or `< 1` `num_repeats`, a
     non-string, empty, or duplicate cutpoint, or a `layout` that is neither `None` nor a non-empty string; it freezes
     `view_descriptors` into read-only mappings.
   - Tail-plan support: Vision supports `start_cutpoint` in `("host_preprocessed", "host_ready")`; Acoustic supports
     `("host_preprocessed", "host_ready", "device_frontend")`, except `CorruptedSpectrogramSpec`, whose `compile`
     accepts only `mode="eval"` with `start_cutpoint` `None` or `"host_ready"` and declares
     `supported_cutpoints=("host_ready",)`. `"host_preprocessed"` skips `host_preprocess` and runs `host_augment` + full
     `DeviceStage`, with `load()` setting `HostStage.op_index_offset` to the number of stochastic `host_preprocess` ops
     so `host_augment` draws keep their full-pipeline `op_index`; `"host_ready"` skips all of `HostStage` and runs full
     `DeviceStage`; `"device_frontend"` skips `HostStage` and runs `DeviceStage` ops strictly after the
     `"device_frontend"` tag.
1. **Single Ownership of Runtime Options & Public Loading Entrypoints
   ([`xylax.core.inventory`](../../src/xylax/core/inventory.py), [`xylax.jax.loader`](../../src/xylax/jax/loader.py),
   and [`xylax.jax.stats`](../../src/xylax/jax/stats.py), lazily re-exported at `xylax`):** `LoaderOptions` is the
   single owner of runtime execution parameters (keeping `PipelineSpec` presets seed- and mode-agnostic).
   `global_batch_size: int` is **required** with no default; all other fields carry explicit defaults:
   `mode: PipelineMode = "train"`, `seed: int = 0`, `view: int = 0` (independent deterministic stream selector for
   multi-view or parallel evaluation streams), `num_workers: int = 4`, `per_worker_buffer_size: int = 2`,
   `intra_op_threads: int | None = None`, `drop_remainder: bool | None = None` (resolved via the
   `effective_drop_remainder` property to `True` in `"train"` and `False` in `"eval"`),
   `mixing_scope: MixingScope = "per_device"`, and `metadata_mode: MetadataMode = "numeric_only"` (`"none"`,
   `"numeric_only"`, or `"full"`). `AdmittedInventory` implements `RecordSource` and rejects `pre_filter` (§4.1).

```python
# In xylax.core.inventory (JAX-free; re-exported at top-level xylax):
def open_inventory(
    snapshot_dir: str | os.PathLike[str],
    *,
    mmap: bool = True,
    verify_sha256: bool = True,
) -> AdmittedInventory: ...


# In xylax.jax.loader and xylax.jax.stats (lazily re-exported at top-level xylax):
def load(
    # URIs and RecordSources cannot be mixed (ValueError).
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    # Required for URIs; must be None for RecordSources, which select their own split.
    split: str | Sequence[str] | None = None,
    loader_options: LoaderOptions,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,  # None defaults to topology_from_jax()
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    # Rejects raw callables and AdmittedInventory inputs.
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle: ...


def load_inventory(
    admitted: AdmittedInventory,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec | None = None,  # None defaults to topology_from_jax()
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
) -> PipelineBundle: ...  # no pre_filter param (passing pre_filter raises TypeError)


def load_replay_epoch(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,  # same rules as load()
    loader_options: LoaderOptions,
    epoch: int = 0,
    state: ReplayState | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    # Always rejects allow_stochastic_freeze=True.
    cache: CachePolicy | None = None,
    # Immutable only; mutable raises "streaming_sidecar".
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,  # rejects AdmittedInventory inputs
) -> ReplayEpoch: ...


# ReplayEpoch(bundle: PipelineBundle, state: ReplayState, remaining_batches: int, remaining_examples: int)


def compute_feature_stats(
    bundle: PipelineBundle,  # requires mode="eval" and bundle.topology.process_count == 1
    *,
    feature_key: str,
    axes: Sequence[str | int],
    groupby: str | Sequence[str] | None = None,
    # None runs full eval DeviceStage; masks padding_mask == False.
    cutpoint: str | None = None,
) -> dict[Any, dict[str, Any]]: ...


@dataclass(frozen=True)
class PipelineBundle:
    mode: PipelineMode
    spec: PipelineSpec
    topology: TopologySpec  # resolved host/device sharding & DP process topology
    config: ExecutedConfig  # schema_version=2 canonical JSON + sha256
    cardinality: int  # exact total global batch count for the epoch
    # fold_in(jax.random.key(loader_options.seed), loader_options.view)
    run_key: jax.Array
    # Leading dim host_batch_size (global_batch_size // effective_dp_process_count).
    host_schema: BatchSchema
    device_schema: BatchSchema  # leading dim global_batch_size after H2D + DeviceStage
    # Pure un-jitted (batch, key: jax.Array | None = None) -> batch (DeviceStage).
    device_transform: DeviceTransform

    def iter_host(
        self,
        *,
        # None means 0 (or the bound state.epoch on ReplayEpoch); stochastic-freeze caches accept only 0.
        epoch: int | None = None,
        metadata_mode: MetadataMode | None = None,
    ) -> HostBatchIterator: ...  # context-managed iterator with .close()

    # Context-managed H2D iterator with .close() (synchronous at prefetch=0).
    def iter_device(
        self,
        *,
        sharding: jax.sharding.Sharding | None = None,
        prefetch: int | None = None,  # 0 when num_workers == 0, else 2
        epoch: int | None = None,
        validate_every_batch: bool = False,
    ) -> DeviceBatchIterator: ...

    # JIT-compiles device_transform when num_workers > 0; eager at 0.
    def iter_ready(
        self,
        *,
        # Defaults to self.run_key if device_transform.is_stochastic.
        key: jax.Array | None = None,
        sharding: jax.sharding.Sharding | None = None,
        prefetch: int | None = None,  # 0 when num_workers == 0, else 2
        epoch: int | None = None,
        validate_every_batch: bool = False,
    ) -> ReadyBatchIterator: ...

    # Returns [Host/Grain] vs [Device/JAX] stages, dtypes, shapes.
    def describe(self) -> str: ...
```

Key ergonomics and safety rules:

- **Immutable descriptor vs. iterator lifecycles:** `PipelineBundle` holds zero OS resources (no `.close()` method);
  `HostBatchIterator`, `DeviceBatchIterator`, and `ReadyBatchIterator` are context managers with `.close()` and
  `weakref.finalize` teardown when abandoned.
- **PRNG key safety:** Calling `bundle.device_transform(batch, key=None)` directly raises `ValueError` naming active
  stochastic ops when `is_stochastic` is `True` (deterministic `eval` transforms accept `key=None`). In
  `bundle.iter_ready(key=None)`, `key=None` defaults to `self.run_key` when stochastic so notebooks and eval loops work
  with one call.
- **Fusion flexibility & eager debug mode:** Because `bundle.device_transform` is a plain un-jitted Python/JAX function
  until the caller wraps it in `jax.jit` or `@eqx.filter_jit` (and `iter_ready` skips JIT compilation when
  `num_workers == 0` and `prefetch=None` resolves to `0` there), setting
  `LoaderOptions(global_batch_size=..., num_workers=0)` alone runs host and device synchronously on the consumer thread
  and eagerly with standard stack traces and `breakpoint()` (an explicit `prefetch>0` puts `RecordSource` and
  `HostTransform` code back on the background prefetch thread for H2D overlap). Callers can fuse
  `bundle.device_transform` inside `@eqx.filter_jit def train_step(...)` or wrap `jax.jit(bundle.device_transform)`
  standalone when iterating on augmentation parameters or FixRes (train-test resolution adjustment) sizes without
  recompiling the model and optimizer.
- **Minimal registries:** Generic `Registry[T]` in [`src/xylax/core/registry.py`](../../src/xylax/core/registry.py)
  (which also exports `qualified_name`) handles thread-safe exact-key lookups and explicit aliases (`PRESET_REGISTRY`,
  `DATASET_REGISTRY`, and the modality corruption registries `VISION_CORRUPTION_REGISTRY` /
  `ACOUSTIC_CORRUPTION_REGISTRY`, exposed by `Modality` through the public `CORRUPTION_REGISTRIES` mapping /
  `get_corruption_registry(modality)`, which raises `ValueError` for an unknown modality; corruption version contracts
  live in the modality corruption registries). [`src/xylax/core/sources.py`](../../src/xylax/core/sources.py) retains
  the longest-prefix URI resolver and exports `list_source_prefixes`. Five prefixes are registered: `"zenodo:"`,
  `"wilds:"`, and `"shift:"` by `xylax.vision`, and the catalog-only `"hf:"` and `"tfds:"` by
  [`xylax.sources.uris`](../../src/xylax/sources/uris.py). `xylax.acoustic` registers none of its own. A URI names only
  data whose location xylax manages under `data_dir`; a release the user downloaded is read by a typed
  `from_<dataset>(root, *, split, ...)` builder, recorded in `DatasetInfo.builder` so that requesting such a dataset by
  name raises a `ValueError` naming it ([`02-sources.md`](./02-sources.md) §6). The pre-2.0 `"hf_audio:"` and
  `"local_audio:"` prefixes are not registered; looking one up raises a `ValueError` pointing callers at `hf:` and the
  `xylax.sources` builders. Global string adapter registration (`core/adapters.py`) is retired;
  `InventorySource.adapter` accepts `Callable[[dict], dict] | None` only, and each `RecordSource` emits canonical
  records directly.

### 4. Unified Random-Access Host Engine ([`xylax.core.engine`](../../src/xylax/core/engine.py)) & Metadata Contracts

Google Grain is isolated behind [`xylax.core.engine`](../../src/xylax/core/engine.py) so public APIs expose `xylax`'s
modality-neutral `RecordSource` and `HostTransform` protocols rather than pre-1.0 Grain types.

#### 4.1 Unified Random-Access Execution, Multi-Split Composition & Deterministic Host RNG

Every built-in v2.0 source is $O(1)$ random-access indexable: Hugging Face `datasets.load_dataset(..., cache_dir=...)`
caches locally as uncompressed memory-mapped Arrow IPC (`ds_hf[i]` does not decompress Parquet row groups), while
`zenodo:`, `wilds:` (for datasets exposing on-disk image paths), `from_dcase2025`, and the `xylax.sources` local table,
manifest, and Arrow IPC builders ([`02-sources.md`](./02-sources.md)) build deterministic local tables at startup, and
`AdmittedInventory` v2 / `CachePolicy` / `ArrayRecord` are natively indexed. Arrow-backed `RecordSource`s omit open
`pyarrow.memory_map` handles from their pickled state and open per-worker memory-mapped readers lazily on first worker
`__getitem__` (with fork-PID reset) without re-hashing the file (verification runs once in the main process prior to
spawning workers).

- **Single `RecordSource` protocol:** Every source implements `__len__`, `__getitem__(index)`,
  `source_digest() -> str | None` (the SHA-256 hex digest of the canonical snapshot manifest for `AdmittedInventory`;
  the manifest `fingerprint` of an `ArrowRecordStore`, or the SHA-256 of its `manifest.json` when that is empty; for
  `DCASE2025RecordSource`, the manifest file's SHA-256 with dataset, split, length, and `decode_audio`; and child
  digests for `ConcatRecordSource` / `IndexedRecordSource`, which are `None` when any child is unverified), and
  main-process-only `get_record_metadata(index) -> Mapping[str, Any]`. The three-mode provenance contract
  (`SourceProvenance` with `ProvenanceMode` `"verified"` / `"user_fingerprint"` / `"unverified"`), the optional
  `provenance()`, `child_sources()`, `describe_source()`, `record_keys()`, `release_handles()`, and `backend_versions()`
  hooks, the `ColumnarMetadataSource` streaming-metadata protocol, and the digests of the `xylax.sources` leaves are
  specified in [`02-sources.md`](./02-sources.md). Multi-split or multi-source calls (`split: str | Sequence[str]` or a
  sequence of sources) compose via an index-offset `ConcatRecordSource`, while filtered views wrap an index map in
  `IndexedRecordSource`; their digests are kind-tagged canonical-JSON SHA-256 digests over each child's digest, length,
  and split name when split names are set (concat) or over the child digest, `pre_filter` digest, and selected count
  (indexed).
- **Two distinct filter contracts (zero post-index `filter_fn`):** Dynamic post-index `filter_fn` is removed across
  *all* topologies. Filtering splits into two explicit contracts:
  - **Admission-time filtering (`admit_inventory`):** `admit_inventory(..., selection=...)` runs named
    `InventoryFilter(name, version, predicate)` post-decode and post-validation, logging excluded counts and
    `(source, split, record_id, excluded_by)` entries in `report.json`. Passing `pre_filter` on any `AdmittedInventory`
    (including inside `ConcatRecordSource` / `IndexedRecordSource`) raises `ValueError` in `load` and
    `load_replay_epoch`, while `load_inventory` does not declare a `pre_filter` parameter (raising `TypeError` if
    passed).
  - **Load-time metadata filtering (`load` / `load_replay_epoch`):** `pre_filter` accepts only serializable
    [`MetadataFilter`](../../src/xylax/core/filters.py) objects (`filter_by_metadata` declarative column predicates with
    canonical JSON-sorted `set`/`frozenset` values for `*_in` criteria, or named
    `MetadataFilter(name, version, predicate)`; the frozen dataclass also carries `criteria` and
    `children: tuple[MetadataFilter, ...] = ()`, composes via `&`, and serializes `to_dict()` with `kind` in
    `{"and", "predicate", "criteria"}`, an `"and"` node listing its children under `"filters"`), evaluated upfront by
    `select_indices` to build an exact index map. `select_indices` and `groupby_metadata` stream vectorized PyArrow
    column batches from any `ColumnarMetadataSource` (including through `ConcatRecordSource` and monotonic
    `IndexedRecordSource`) and fall back to `get_record_metadata(i)` for other sources and for custom predicates.
    `(filter.to_dict(), selected_indices_sha256)` is hashed into `ExecutedConfig`, `CachePolicy` fingerprints, and
    `ReplayState.source_digest`; raw anonymous callables raise `TypeError`. Unreadable sources fail loudly (never
    silently skipped) via picklable `HostWorkerError` exposing `.source`, `.split`, `.record_id`, `.path`,
    `.worker_pid`, and `.stage` both as attributes and in its `.attribution` dict.
- **Record & view identifier definitions:** `global_record_index` (`int64`) is the `0..N-1` post-filter slot inside the
  active `RecordSource` (or `-1` for sentinel pad rows); `record_id` (`str`) is the stable source/manifest identity;
  `row_id` (`int64`) is derived by `derive_row_id` in [`src/xylax/core/metadata.py`](../../src/xylax/core/metadata.py)
  from integer `metadata["row_id"]` if present, else a 63-bit `stable_int64_hash` of the composite
  `"dataset::split::clip_id"` string (when all three are non-null), else `metadata["example_id"]` (an integer in
  `[0, 2**63)` as-is, any other value hashed), falling back to `global_record_index`, normalizing each value with
  `python_value` first (bytes decoded, arrays and tuples to lists, NumPy scalars to Python) exactly as the sidecar does;
  `MetadataSidecar` keys rows by the same composite hash, else an integer `example_id` in `[0, 2**63)` or a hashed
  string `example_id`, and raises `ValueError` for records with neither; and `view_id` (`int64`) identifies a derived
  view matching static view descriptors on `PipelinePlan` (distinct from `LoaderOptions.view`, which selects an
  independent deterministic epoch/RNG stream).
- **Record-addressed host RNG (resume- and worker-count-invariant):** Let `run_seed = loader_options.seed`. Stochastic
  `HostTransform`s in [`src/xylax/core/engine.py`](../../src/xylax/core/engine.py), for both batches and the canonical
  cache stream, draw from per-record `PCG64` NumPy generators (`make_host_rng`) seeded from
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)`—where `op_index` starts at
  `HostStage.op_index_offset` and increments strictly on `op.is_stochastic == True` transforms—rather than Grain's
  positional `RandomMap` counter, guaranteeing identical host augmentations across mid-epoch slice resumes,
  `num_workers=0` vs. `N`, and any host count. Epoch shuffling in `mode="train"` uses a 4-round Feistel permutation
  seeded with the first four bytes, read little-endian as an unsigned 32-bit integer, of
  `SHA-256("xylax.feistel.v1:<run_seed>:<epoch>:<view>")`. `mode="eval"` deliberately skips the permutation and reads
  records in identity order (`global_record_index = perm_pos`), so eval order is stable across seeds and epochs, eval
  batches are easy to trace back to records, and saved eval `ReplayState` positions stay valid.

#### 4.2 IPC, Worker Threadpool Auto-Budgeting, `/dev/shm` Preflight & Metadata/Sidecar Semantics

- **Native Grain `MapDataset` collation & selective `SharedMemoryArray`:**
  [`src/xylax/core/engine.py`](../../src/xylax/core/engine.py) composes a Grain `MapDataset` with a single slot map:
  each slot `slot_k -> (b, u)` becomes a sentinel `-1` row when `u >= N`, else `perm_pos = u // R` is permuted by a lazy
  $O(1)$-memory stateless 4-round Feistel `index_shuffle` in `mode="train"` (never materializing an $O(N)$ `int64` index
  array; skipped in `mode="eval"` and when `N == 1`), then `source[global_record_index]` + `HostStage` run, followed by
  worker-side batching with dynamic-dim sentinel reconciliation and a post-batch transform attaching rank-0
  `epoch`/`view`/`batch_index` (and, with workers, making non-object `>= 64 KiB` arrays C-contiguous). With
  `num_workers == 0`, `build_host_iterator` indexes that `MapDataset` synchronously in the main process; otherwise it
  multiprocess-prefetches it via `.mp_prefetch(...)` (default `num_workers=4`, `per_worker_buffer_size=2`) with
  `min_shm_size = SHM_MIN_NBYTES = 65_536`, so only non-empty, non-object NumPy array leaves of at least 64 KiB cross
  POSIX shared memory (one `SharedMemoryArray` segment each) while smaller leaves stay inline in the pickled batch, and
  shared-memory file descriptors per in-flight batch scale with the number of such large leaves rather than the total
  leaf count. On normal close or early abort, the engine drains and shuts down Grain's iterator internals to stop shard
  workers promptly and unlink all buffered `/dev/shm` segments.
- **Auto-budgeted C-library thread clamping (`spawn`-safe, per-OS-thread `libgomp` safety):** When `num_workers > 0`,
  each worker derives its intra-op thread budget (`compute_worker_intra_op_threads`) from the process CPU affinity
  divided by `num_workers` (unclamped when `num_workers == 0`, overridable via `LoaderOptions.intra_op_threads`). Rather
  than mutating main-process `os.environ` (which races with concurrent C++ `getenv` threads and misses Grain's lazy
  `__iter__()` spawn), workers clamp at worker init, after unpickling the transform graph, and on each new OS thread:
  optional OpenCV (`cv2.setNumThreads`, imported *before* the `threadpoolctl.threadpool_limits` call so OpenCV's
  BLAS/OpenMP DSOs are already loaded), BLAS/OpenMP (`threadpoolctl.threadpool_limits`, retaining limiter handles
  because GNU OpenMP `libgomp` tracks `num_threads` in thread-local storage), and PyArrow (`pa.set_cpu_count`,
  `pa.set_io_thread_count(1)`). Workers also verify `assert_worker_isolation()` both at startup and after unpickling the
  user's `RecordSource`/`HostTransform` graph, and re-check isolation read-only after every `__getitem__` and after each
  record's host transforms.
- **Main-process worker preflight:** Before workers spawn, `load` and `iter_canonical_records` call
  `preflight_worker_source(source, num_workers)` (exported by [`engine.py`](../../src/xylax/core/engine.py); a no-op
  when `num_workers <= 0`). One Protocol 5 pickling pass over the source graph, counting buffers out-of-band, raises
  `RuntimeError` when the graph references `tensorflow`, `torch`, `torchaudio`, `torchcodec`, `torchvision`,
  `xylax.jax`, `xylax.vision.device`, `xylax.acoustic.device`, or a submodule of one, raises `TypeError` when it cannot
  be pickled, and warns when `num_workers` copies exceed 256 MiB or 25% of available RAM. Iterators built from an
  already-preflighted bundle skip the repeat through `build_host_iterator(..., skip_worker_preflight=True)`.
- **`/dev/shm` preflight, canonical streaming & profiling hooks:** On Linux, before spawning workers in both
  `build_host_iterator` and `iter_canonical_records`, `check_dev_shm_preflight` checks the estimated
  `num_workers * per_worker_buffer_size * estimated_shm_batch_bytes` against available `/dev/shm` free space and fails
  fast with a `RuntimeError` carrying remediation guidance instead of crashing with `SIGBUS`/`ENOSPC`;
  `check_dev_shm_preflight(*, num_workers, per_worker_buffer_size, estimated_shm_batch_bytes, shm_path="/dev/shm")` is a
  no-op off Linux, when `num_workers <= 0` or the estimate is `<= 0`, or when `shm_path` does not exist.
  `estimate_shm_batch_bytes(host_schema, host_batch_size, *, record=None)` counts every numeric leaf whose per-batch
  size is at or above `SHM_MIN_NBYTES`, sizing leaves with a dynamic (`None`) inner dimension from `record` (raising
  `ValueError` without one), a record measured in the main process (`iter_canonical_records` takes
  `estimated_shm_record_bytes` instead), so variable-length payloads give a best-effort estimate rather than a hard
  upper bound. With `num_workers == 0`, `iter_canonical_records` yields records synchronously without a preflight.
  `build_host_iterator` accepts an optional `trace_span` context-manager callback injected by `xylax.jax`
  (`jax.profiler.TraceAnnotation`), wrapping batch fetches in the `"xylax.host.next"` trace span so `xylax.core` never
  imports `jax`.
- **`metadata_mode` and `MetadataSidecar` contracts
  ([`src/xylax/core/metadata.py`](../../src/xylax/core/metadata.py)):**
  - **`metadata_mode`:** `"none"` omits `batch["metadata"]`; `"numeric_only"` (default on `LoaderOptions`) keeps, via
    `numeric_metadata`, only leaves with a NumPy bool/integer/float/complex dtype kind or a Python
    `bool`/`int`/`float`/`complex` value, recursing into nested mappings and dropping those left empty, so strings
    (stripped as in v1, never auto-hashed), bytes, `None`, Python lists/tuples, and object arrays are omitted—while in
    [`engine.py`](../../src/xylax/core/engine.py), whenever a record carries a non-empty `metadata` mapping (even if all
    keys are strings), workers still inject `row_id: int64` and `view_id: int64` and emit
    `batch["metadata"] = {"row_id": int64[B], "view_id": int64[B]}` alongside any numeric leaves (`batch["metadata"]` is
    omitted only when raw metadata is absent/`{}`, `host_schema` declares no numeric `metadata.*` leaves, and no sidecar
    is attached; the main process decides this once per source by probing `source.get_record_metadata(0)`, and batch
    collation requires every valid row to share the first valid row's keys and leaf shapes, raising `ValueError`
    otherwise (sentinel rows are zero-filled from the first valid row), so sources must carry metadata uniformly;
    `stable_int64_hash`, used for `row_id`, `view_id`, sidecar example keys, the acoustic `MetadataEncoder` hashed
    fields, `corruption_identity_hash`, and the corruption RNG salts, derives a non-negative 63-bit signed `int64` from
    the first eight big-endian bytes of SHA-256); `"full"` (supported on `iter_host` only; raises `ValueError` on
    `iter_device` or `iter_ready`) replaces `batch["metadata"]` with the original Python values joined in $O(B)$ in the
    main process via `source.get_record_metadata(idx)`, laid out column-wise as nested dicts of per-path Python lists
    padded for sentinel and missing rows with a default chosen from the first non-`None` value of each path (`False`,
    `0`, `0.0`, `""`, `b""`, else `None`). On the batched `iter_host`/`iter_device`/`iter_ready` path workers send zero
    strings over IPC; the unbatched canonical stream (`iter_canonical_records`, feeding host cache materialization and
    the `device_frontend` ETL) returns whole transformed records, string metadata included, from workers when
    `num_workers > 0`, and the ETL strips string metadata in the main process before the device prefix runs. Worker-side
    `row_id` and numeric `metadata.*` leaves come from the sample's `metadata` after `RecordSource.__getitem__` and
    every host transform have run (whereas the sidecar reads `source.get_record_metadata(idx)`), with `row_id` derived
    by `derive_row_id` as defined in §4.1; `view_id` is always the static plan view id, and record metadata carrying a
    `view_id` key raises `ValueError` under `metadata_mode="numeric_only"` (checked on record 0 in the main process
    before workers start, then on each record in the worker), with or without a sidecar.
    [`metadata.py`](../../src/xylax/core/metadata.py) also exports `python_value`, `get_metadata_value`, `json_value`,
    `apply_metadata_mode` (which pops empty `metadata` without injecting `row_id`/`view_id`), the `MetadataMode` alias
    with its `VALID_METADATA_MODES` set, and the `SidecarPolicy` alias (`"resume"`, `"create"`, `"overwrite"`), and owns
    these derivations: the engine derives worker-side `row_id`/`view_id` through its `derive_row_id`,
    `combined_view_metadata`, and `MetadataSidecar.view_key`, and `xylax.jax.loader` reuses `combined_view_metadata`, so
    `iter_device` and `iter_host` combine view descriptors identically.
  - **`MetadataSidecar`:** Provides the precomputed constructors `MetadataSidecar.from_metadata` and `from_inventory`,
    `read_jsonl`, `digest`, and atomic `write_jsonl(path, *, policy="resume"|"create"|"overwrite")` (fsyncing the temp
    file and parent directory across `os.replace`), keyword-only `path`, `policy`, and `immutable: bool = False`
    constructor arguments, and the main-process `record_metadata`, `record_batch`, `flush`, and `close` methods. The
    precomputed constructors lock `immutable=True` once populated, so direct `add()`/`add_view()`/`add_view_metadata()`
    mutation raises `ValueError`. `from_inventory` reads `metadata.arrow` (without opening `records.arrow`) and keys
    each retained row by the same composite-or-`example_id` identity as `record_metadata`. Reserved
    `RESERVED_METADATA_KEYS` (`row_id`, `row_fingerprint`, `view_id`, `view_fingerprint`) are rejected as input keys;
    immutable verification compares row identities and view metadata exactly but record metadata per key, so extra
    provenance fields such as `"source_record"` from `from_inventory()` do not fail verification. Sidecars map
    `row_id -> record_metadata` (from `source.get_record_metadata(idx)`) and `(row_id, view_id) -> view_metadata`
    (`combined_view_metadata` passes a single mapping in `PipelinePlan.view_descriptors` through and wraps two or more
    as `{"views": [...]}`; a non-empty result—including numeric-only descriptors—hashes via `view_key` into
    `view_records`, so one `view_id` covers all of a plan's descriptors, while no descriptors or a single empty one map
    to `view_id == 0`). Incremental updates during single-host iteration buffer in main-process RAM and flush once
    atomically on a clean iterator end (explicit `.close()`, exhaustion, or a context-manager exit without an
    exception), preventing $O(N^2)$ disk rewrites; an exception (a context-manager exit with an exception, or one raised
    by the raw iterator in `__next__`) and `weakref.finalize` garbage collection tear down without flushing, so the
    iterator does not persist the buffered updates (they stay in the `MetadataSidecar` until an explicit `flush()`).
    `MetadataSidecar.__exit__` and `iter_device` follow the same clean-exit-only rule. Whenever
    `topology.process_count > 1`, `validate_sidecar_usage` rejects *all* mutable sidecars (`not sidecar.immutable`,
    including in-memory `MetadataSidecar(path=None)`) with `ValueError` in favor of precomputed immutable sidecars
    (`MetadataSidecar.from_inventory` / `from_metadata`); `load_replay_epoch` rejects every mutable sidecar on any
    topology (`ReplayError("unsupported_replay", "streaming_sidecar", ...)`), and any attached sidecar requires
    `metadata_mode="numeric_only"` (so `iter_host(metadata_mode="full" | "none")` with a sidecar raises `ValueError`).
    During `iter_device`, `DevicePrefetcher` retains a small host-side `(global_record_index, view_id, padding_mask)`
    tuple alongside each prefetched device batch so sidecar updates never force a D2H sync stall. `iter_device` builds
    its host iterator without the sidecar, so device batches carry worker-derived `row_id`/`view_id`, while `iter_host`
    overwrites them with the IDs `MetadataSidecar.record_batch` returns. Because the two sides read different inputs, a
    source must return identical identity keys (`dataset`, `split`, `clip_id`, `example_id`, `row_id`) from
    `__getitem__`'s `metadata` and from `get_record_metadata`, and host transforms must not change them. Under that
    contract the two agree for every record a sidecar accepts: the sidecar rejects the reserved `row_id`/`view_id` input
    keys, derives the same composite or `example_id` identity from the same `python_value`-normalized values, and raises
    `ValueError` for an integer `example_id` outside `[0, 2**63)`, an `example_id` that is neither an integer nor a
    string (such as a `bool` or `float`), or a record with no identity, where the worker would hash it or fall back to
    `global_record_index`.

### 5. Multi-Topology Sharding, Mesh-Agnostic Mixing, PRNG & `ReplayState`

- **`TopologySpec` & block-interleaved global-batch sharding:**
  - `TopologySpec(process_index: int = 0, process_count: int = 1, local_device_count: int = 1, data_shards: int | None = None, dp_process_index: int | None = None, dp_process_count: int | None = None)`
    is a JAX-free frozen dataclass in [`src/xylax/core/specs.py`](../../src/xylax/core/specs.py) with derived properties
    `effective_data_shards = (process_count * local_device_count) if data_shards is None else data_shards`,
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
    [`topology_from_jax(mesh=None, data_axis=None, *, global_batch_size=None)`](../../src/xylax/jax/topology.py)
    populates it in the main process. On a multi-axis mesh `data_axis` defaults to `"data"` when present (else
    `ValueError`), and `batch_axis_shard_count` counts a tuple `PartitionSpec` batch axis as the product of its axis
    sizes. On 2D `(dp, mp)` meshes it derives `(dp_process_index, dp_process_count)` directly from local `data_axis`
    device coordinates, raising `ValueError` if a host's `data_axis` coordinates are non-contiguous, uneven across
    hosts, or do not partition `0..D-1` into equal non-overlapping intervals, or if `global_batch_size` is not divisible
    by `effective_data_shards` (which `TopologySpec` already requires to be divisible by `effective_dp_process_count`).
    `dp_process_count` is the number of distinct host intervals, which is smaller than `process_count` when several
    hosts share one data-parallel slice. Passing `topology=None` to `load`, `load_inventory`, or `load_replay_epoch`
    defaults to `topology_from_jax()`.
  - **Block-interleaved global-batch sharding with pre-stride sentinel padding & Repeated Augmentation (`R >= 1`):**
    Rather than contiguous $1/P$ slicing (which couples global batch membership to host count and makes post-shard
    seeking overshoot), [`src/xylax/core/engine.py`](../../src/xylax/core/engine.py) computes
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
  - **Per-leaf [`DevicePrefetcher`](../../src/xylax/jax/prefetch.py) sharding, defaults & teardown:** When
    `sharding=None`, `iter_device` / `iter_ready` defaults to single-device placement when `effective_data_shards == 1`,
    a 1D data-axis `NamedSharding` over `Mesh(np.array(local_devices[:topology.effective_data_shards]), ("data",))` on
    single-host multi-device runs (raising `ValueError` when fewer local devices exist than `effective_data_shards`), or
    raises `ValueError` requiring an explicit `NamedSharding` when `process_count > 1`; whenever `sharding` is supplied,
    startup asserts its batch-axis shard count equals `topology.effective_data_shards` (and requires `NamedSharding`
    when `process_count > 1`). `DevicePrefetcher` shards rank `>= 1` `[B, ...]` leaves (including
    `sample_rate: int32[B]`, `waveform_length: int32[B]`, `padding_mask: bool[B]`) across the batch axis while
    replicating rank-0 scalars (`epoch`, `view`, `batch_index`); `DevicePrefetcher`, `DeviceBatchIterator`, and
    `ReadyBatchIterator` expose `.sharding` (plus `.is_jitted` on `ReadyBatchIterator`). `iter_device` / `iter_ready`
    default `prefetch` to `2` when `num_workers > 0` and to `0` when `num_workers == 0`: a background thread stages at
    most `prefetch` device batches ahead of the consumer, while `prefetch=0` runs synchronously on the consumer thread
    with no background thread. Placement is async per-leaf on single-host runs and process-local global array assembly
    with explicit global shapes on multi-host runs (`process_count > 1`), emitting `"xylax.h2d"`,
    `"xylax.prefetch_wait"`, and `"xylax.device_transform"` `TraceAnnotation` spans. `DevicePrefetcher` asserts equal
    cross-host `cardinality` once, on the caller's thread, whenever `cardinality` is known, `process_count > 1`, and
    `jax.distributed.is_initialized()`. Shutdown drains prefetched device batches, joins the producer thread with a
    bounded timeout, and propagates worker or H2D exceptions onto the consumer thread without deadlocking; an abandoned,
    unclosed iterator is still finalized.
- **Mesh-agnostic `per_device` batch mixing (`[D, B_local, ...]` `vmap`), fixed-step `sample_beta` & coordinate-folded
  PRNG:**
  - Every host batch carries rank-0 `epoch: int32[]`, `view: int32[]`, `batch_index: int64[]` and rank-1
    `global_record_index: int64[B]` (plus `repetition_index: int32[B]` when Repeated Augmentation is active).
  - [`src/xylax/jax/prng.py`](../../src/xylax/jax/prng.py) encodes every integer coordinate into collision-free 3-word
    `(is_neg, hi, lo)` `uint32` tuples under disjoint per-sample and per-batch domain tags so negative sentinel indices
    (`-1`) never collide and `int32`/`int64`/Python `int` fold identically regardless of `jax_enable_x64`.
  - `DeviceStage` ([`src/xylax/jax/stages.py`](../../src/xylax/jax/stages.py), carrying `ops=()`,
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
      `0..D-1` via `apply_scoped_batch_mix` before reshaping back to `[B_global, ...]`. When the batch carries
      `padding_mask`, its mask guard restores padded rows and every row of a shard with `<= 1` valid row to their input
      values on each leaf whose shape and dtype the mixer keeps, while leaves the mixer converts or adds, such as sparse
      labels turned into soft labels, come from the mixer output. Because `jax.random.beta` lowers through
      `jax.random.gamma`'s rejection `while_loop` and inserts cross-device `all-reduce` collectives under GSPMD
      `NamedSharding`, [`src/xylax/jax/mixing.py`](../../src/xylax/jax/mixing.py) implements `sample_beta` (`b=None`
      defaulting to symmetric `a`) over a fixed 16-step `jax.lax.scan` log-space Marsaglia-Tsang Gamma sampler (with
      Ahrens-Dieter boost for `alpha < 1`, per-element rejection `< 2e-21`), used by every vision and acoustic
      mixer—plus `smooth_labels`, which passes sparse integer labels through unchanged when `label_smoothing == 0.0`,
      `one_hot=False`, and `bce_target=False`—so XLA compiles `per_device` mixing to shard-local SPMD code with **zero
      collectives** (enforced by compiled HLO tests) across 1 CPU, 1D DDP, and 2D FSDP/TP meshes.
    - For standalone safety, `DeviceStage` first isolates each `per_batch` op via
      `fold_batch_key(base_key, epoch, view, batch_index, shard_id=0, op_index=op_index)`, and `apply_scoped_batch_mix`
      then folds `(epoch, view, batch_index, shard_id, op_index=0)` per shard (or `shard_id=0` under
      `mixing_scope="global"`) so mixers remain coordinate-deterministic both inside `DeviceStage` and when invoked
      directly outside `DeviceStage`. The one mixer path outside `apply_scoped_batch_mix` is `ASTMixWaveformsOp` with an
      explicit partner (`AST_MIX_WAVEFORM` in the batch, written by a caller's host transform; nothing in `xylax` writes
      it), which mixes every unpadded row with its precomputed partner using `AST_MIX_LAMBDA` when present, else `[B]`
      lambdas drawn with `sample_beta(alpha)` directly from the op key, and ignores `mixup_prob`, `mixing_scope`, and
      `data_shards`, mixing whenever `AST_MIX_WAVEFORM` is present, as v1.7.0 does.
    - Every mixer (`MixupCutMixOp`, `WavMix`, `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`, `BatchMixStyle`) honors
      `padding_mask`. `sample_valid_partner_indices` draws partners strictly from `padding_mask == True` rows as a
      uniform random permutation of the valid indices, applying a cyclic shift only when the draw is the full identity,
      so individual rows may still pair with themselves. Padded rows pair with themselves, and shards with `<= 1` valid
      row get identity partners behind empty-shard guards; for mixers run through `apply_scoped_batch_mix`, its mask
      guard then restores those rows exactly on shape- and dtype-preserving leaves.
  - Callers pass constant `bundle.run_key` (derived from `run_seed` and `loader_options.view`); `DeviceStage` folds
    batch, sample, shard, and op coordinates into `bundle.run_key`, keeping `ReplayState` self-contained without
    checkpointing running JAX keys.
- **Committed-batch `ReplayState` (`REPLAY_SCHEMA = "xylax.replay.v1"`):**
  - Returned and resumed via
    `xylax.load_replay_epoch(..., epoch=epoch_idx, state=saved_state) -> ReplayEpoch(bundle, state, remaining_batches, remaining_examples)`.
    The returned `bundle` is bound to `(state.epoch, start_batch=state.next_batch)`: `bundle.cardinality` stays
    `total_batches`, resumed `batch["batch_index"]` starts at `state.next_batch`, and `iter_*(epoch=None)` defaults to
    `state.epoch` (a mismatched `epoch != state.epoch` raises
    `ReplayError(status="invalid_replay_cursor", reason="epoch_mismatch")`). Callers commit completed steps explicitly
    via `state = state.with_next_batch(state.next_batch + 1)` and persist `state.to_json()`. Passing a `CachePolicy`
    with `allow_stochastic_freeze=True` to `load_replay_epoch` is rejected unconditionally with
    `ReplayError(status="unsupported_replay", reason="stochastic_cache_freeze")`, and a source whose provenance is
    `"unverified"` with `ReplayError(status="unsupported_replay", reason="unverified_source_provenance")`.
  - Records `source_digest` (canonicalized via `canonical_source_digest`; `AdmittedInventory.source_digest()` provides
    cryptographic content verification while the `hf:`, `tfds:`, `wilds:`, `zenodo:`, DCASE, and local `xylax.sources`
    digests verify dataset fingerprints, configuration, manifest bytes, or opt-in file path/size/`mtime_ns` stats only),
    `config_digest`, `run_seed`, `epoch`, `view`, `global_batch_size`, `drop_remainder`, `total_batches`, `next_batch`,
    `mixing_scope`, `data_shards`, and generic `backend_versions: Mapping[str, str]` collected without importing
    JAX/Grain by [`collect_backend_versions`](../../src/xylax/core/replay.py) (core versions
    `python`/`grain`/`numpy`/`jax`/`pyarrow`/`xylax`, always present, plus installed library versions declared by the
    active modality spec and by every node of the source graph (`collect_source_backend_versions`;
    [`02-sources.md`](./02-sources.md)); an extra key may repeat a core key only with the same version, and a
    contradicting version raises `ValueError`—keeping [`xylax.core.replay`](../../src/xylax/core/replay.py)
    modality-neutral). The same merged map is the cache fingerprint's `upstream_backend_versions` at the
    `"device_frontend"` cutpoint, while host-only cutpoints (`HOST_CUTPOINTS`) drop its `"jax"` entry (§7).
    `config_digest` is `bundle.config.sha256()`, the SHA-256 of the canonical `ExecutedConfig` JSON that
    [`build_executed_config_v2`](../../src/xylax/core/executed_config.py) assembles from everything that shapes the run:
    the pipeline `spec_type`, `preset_hash`, and `spec.to_dict()`, the source descriptor, the `pre_filter` mapping and
    digest, every `LoaderOptions` field plus `effective_drop_remainder`, the full `TopologySpec` (including
    `process_index` and `dp_process_index`) with its effective values, `mixing_scope`, the normalized
    `backend_versions`, the attached cache (`cutpoint`, `fingerprint`, `froze_stochastic`, `path`) and sidecar
    (`immutable`, `path`, `policy`) descriptors, and the host and device schemas specialized to the host and global
    batch sizes. `ReplayState.validate_compatible()` checks exact equality on all fields except `next_batch`, raising
    `ReplayError(status="incompatible_replay", reason="state_mismatch")` on mismatch (alongside `"schema"`,
    `"state_format"`, and `"batch_position"` error reasons). Global batch membership and record order are
    topology-invariant (device-side `per_device` mixing still folds keys per `effective_data_shards` shard), but a saved
    `ReplayState` is not portable: it resumes only on the same process index with the same `LoaderOptions`, topology,
    cache, and sidecar configuration, and any other combination (such as another host's state or a changed
    `num_workers`) fails with `state_mismatch`.

### 6. Modality Architectures

#### 6.1 Vision (`xylax.vision.host` & `xylax.vision.device`)

- **Host decode, resize, `EvalViewConfig`, pure-Pillow RA/TA, recorded geometry, compact targets, corruptions &
  restoration:**
  - Functional specialization by primitive (no swappable `ImageBackend` registry): **Pillow** for `uint8` image
    decoding, antialiased `timm`-parity bicubic/bilinear `box` crops/resizing, and permanent host CPU `RandAugment` /
    `TrivialAugment` / `TrivialAugmentWide`
    ([`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py), zero OpenCV); **OpenCV
    (`cv2`)** for multi-channel `float32 [H, W, C]` `restore_dense_scores` / `restore_dense_predictions` /
    `restore_flow` (`cv2.INTER_LINEAR`, matching TensorFlow's non-antialiased `half_pixel_centers=True` bilinear grid),
    full-window non-antialiased (`image_antialias=False`) dense image and bilinear float-map resizing in
    [`geometry.py`](../../src/xylax/vision/host/geometry.py), and the `cv2.filter2D`, `cv2.erode`, `float32`
    `cv2.warpAffine`, and `cv2.resize` kernels of `corruptions` (`motion_blur` and `rain` correlate through NumPy FFT,
    and `jpeg_compression` is a Pillow JPEG encode/decode round trip); **pure NumPy (`np.float64`, `np.fft`)** for
    [`src/xylax/vision/host/poisson.py`](../../src/xylax/vision/host/poisson.py) (Poisson seamless region cloning via
    FFT DST-I).
  - Shared [`src/xylax/vision/host/decode.py`](../../src/xylax/vision/host/decode.py) enforces the 256 MiB raw-byte
    budget and Pillow header check on encoded payloads (bytes, paths, `{bytes, path}` mappings) and the 32,768 px
    dimension and 64M-pixel caps on every payload, whatever its source. The generic `xylax.sources` builders (local
    tables and manifests, Arrow IPC, `hf:`, `tfds:`) return raw payloads, so every vision plan's preprocessing starts
    with `SelectInputKeys` (dropping each top-level key outside the spec's accepted set) and the `DecodeVisionImage`
    host op, which decodes `image` (or, when it is absent, a top-level `path`) and an optional mask, and always records
    a top-level `path` as `metadata["path"]` and `metadata["filename"]` (keeping existing values); this single decode
    path is specified in [`02-sources.md`](./02-sources.md). Already-decoded payloads (PIL images, checked before any
    mode conversion, and arrays such as the `wilds:` in-memory path) get only the dimension and pixel caps. These limits
    are hard caps: every decode/validate helper, `DecodeVisionImage`, and the `WILDSVisionRecordSource` constructor
    accept optional `max_bytes` (where encoded bytes exist), `max_dim`, and `max_pixels` overrides that may only lower
    them (`None` keeps the cap, and a value outside `[1, cap]` raises `ValueError`), while the URI loaders (`hf:`,
    `tfds:`, `wilds:`, `zenodo:`) always validate at the caps. `decode_mask_png(contents, *, dtype="auto")` (taking
    `bytes | bytearray | memoryview`; `"auto"` follows the PNG bit depth, else `"uint8"` / `"uint16"` or their NumPy
    dtypes) retains raw PNG IHDR header validation ahead of Pillow to reject paletted/RGB masks before decoding.
    `from_hf` casts every decodable media feature to `decode=False`, so raw `{bytes, path}` payloads always reach these
    guards. Label-free and image-and-mask-only splits load through `hf:` (records then omit `label`). `load()` checks a
    source's `record_keys()` against each plan's `HostStage.required_input_keys` before iteration, so classification
    over a label-free split raises `ValueError` unless the spec sets `labeled=False`, which requires only image/path,
    strips any `label`, and drops `label` from both schemas.
  - **Classification `EvalViewConfig` & `wilds:rxrx1` parity:** `VisionClassificationSpec` supports `EvalViewConfig`
    (`center_crop`, `resize_crop`, and `multi_crop`), `random_rot90_hflip`, and `normalization_mode: NormalizationMode`
    (`"mean_std"` or `"per_image"`, the latter for `wilds:rxrx1` per-image per-channel standardization with a
    `1 / sqrt(H * W)` std floor that maps constant images to `0.0`). Output rank keys on `num_views`: any `V=1`
    configuration, including `mode="multi_crop"` with `num_crops=1, include_flip=False`, emits 4D `[B, H, W, 3]`, while
    any mode with `V > 1` emits 5D `[B, V, H, W, 3]` with each `DeviceOp` handling the view axis itself (`DeviceStage`
    adds no `vmap`). `multi_crop` uses a single center crop at `num_crops=1` and 4 corners + center at `num_crops=5`;
    other counts place `np.linspace`-spaced crops in one row (or column) when only `W` (or `H`) exceeds the crop size,
    else a `ceil(sqrt(num_crops))`-column grid read row-major and truncated to `num_crops`. Every `EvalViewConfig` mode
    emits `view_metadata` (`crop_box`, `scale`, `flip`, `view_index`). Runtime resizing and `view_descriptors` resolve
    the eval short-side resize as `EvalViewConfig.resize_size` when set, else `int(image_size / 0.875)` under the
    default `VisionClassificationSpec.val_resize_size="auto"` for every mode including `center_crop`; with an explicit
    `val_resize_size=None`, only `mode="resize_crop"` still resolves to `int(image_size / 0.875)` while
    `mode="center_crop"` keeps `resize_size=None` (with `scale=1.0` unless the short side is below `image_size`, which
    is upsampled to `image_size` and recorded in `scale`). With the default `eval_view_config=None`, non-augmented
    classification eval instead appends
    [`EvalCropTransform`](../../src/xylax/vision/host/crops.py)`(image_size, val_resize_size, interpolation=spec.interpolation)`,
    which differs from `EvalViewConfig` in three ways: it inherits the spec's `interpolation` (default `"bicubic"`,
    whereas `EvalViewConfig.interpolation` defaults to `"bilinear"`); it emits no `view_metadata`, and the plan carries
    no `view_descriptors`; and with `val_resize_size=None` it resizes the whole image straight to the
    `image_size x image_size` square without preserving aspect ratio or cropping.
  - **DINOv2 host multi-crop:** `VisionDINOv2Spec` places one stochastic
    [`DINOv2MultiCropTransform`](../../src/xylax/vision/host/crops.py) in `HostStage.augment` for `mode="train"`,
    forwarding the spec's `global_crop_size`, `local_crop_size`, `n_global_crops`, `n_local_crops`, `global_crop_scale`,
    `local_crop_scale`, and `interpolation`. For each of the `n_global_crops` (`>= 1`) global crops and then each of the
    `n_local_crops` (`>= 0`) local crops, it samples a RandomResizedCrop box with `crop_ratio=(0.75, 4/3)` and the
    matching scale range, resizes the box to the crop size, and flips it horizontally with probability
    `horizontal_flip_probability=0.5`, all drawn from the record-addressed generator. It emits stacked `uint8`
    `global_crops` `[n_global_crops, S, S, 3]` and, only when `n_local_crops > 0`, `local_crops`
    `[n_local_crops, s, s, 3]`, dropping the source `image` (`drop_image=True`). DINOv2 eval runs no multi-crop: it
    appends `EvalCropTransform(image_size=global_crop_size, val_resize_size="auto", interpolation=spec.interpolation)`
    to the preprocess stage and feeds the single `"image"` to the device stage below.
  - **Permanent pure-Pillow host CPU RA/TA:** `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` run permanently
    in Grain workers via [`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py)
    (compiled into `HostStage.augment` by [`src/xylax/vision/specs.py`](../../src/xylax/vision/specs.py); zero OpenCV
    imports; no `vision/device/auto_augment.py`). It preserves v1's canonical 14-op `RAND_AUGMENT_OPS` pool and **31-bin
    magnitude scale** (`B = 30`, matching `torchvision` parameterization: `RandAugment` takes a continuous `magnitude`
    in `[0, 30]` plus optional Gaussian `magnitude_std` noise clipped to `[0, 30]`, while `TrivialAugment` and
    `TrivialAugmentWide` draw an integer bin `m ~ U{0..30}`) in `[0, 255]` `uint8` image space between sequential layers
    so `Equalize`, `Posterize`, and `Solarize` preserve exact integer semantics regardless of layer order. RA/TA is
    forbidden entirely (photometric ops included) on recorded-geometry pipelines so no target family's index maps,
    boxes, or fields ever desynchronize from the recorded view: `VisionDenseSpec` declares no `augment_type`,
    `ra_config`, or `ta_config` field, and the host RA/TA ops reject spatial ops on any sample carrying `geometry`
    (which every recorded replay emits), `panoptic_mask`, or `segments`. Nearest-neighbor mask-synced affine RA/TA
    applies only to `VisionPairedSegmentationSpec` raw top-level `mask` tensors (the spec builds
    `RandAugment`/`TrivialAugment` with `apply_to_mask=True`, whose host default is `False`, filling vacated pixels with
    `mask_fill_value`).
  - **Recorded geometry ("replayable dense targets") & valid masks:** `VisionDenseSpec` (fields `geometry`, the six
    optional target families `semantic`, `panoptic`, `instances`, `depth`, `flow`, and `camera` (each `None` by default;
    mappings are coerced to their configs), `eval_canvas=None`, `photometric=None`, `color_jitter=None`,
    `keep_original_annotations=False`, `normalize_image=True`, `normalization_params=IMAGENET_NORM`,
    `permute_image=True`) samples one view per sample from the purely spatial `DenseGeometryConfig` (11 fields:
    `train_crop_size=512`, `train_resize_range=(512, 1024)`, `train_scale_range=None`,
    `horizontal_flip_probability=0.5`, `eval_long_side=1024`, `eval_upscale=False`, `eval_canvas=None`, `patch_size=16`,
    `image_pad_mode="CONSTANT"`, `image_pad_value=(0.0, 0.0, 0.0)`, `image_antialias=True`; `validate()` requires
    exactly one of `train_resize_range` (two ordered positive integers) and `train_scale_range` (two ordered positive
    finite numbers) and an `eval_canvas`, when set, divisible by `patch_size`) and replays it over the image and every
    configured family. Label contracts (class IDs, ignore and void values, capacities) belong to the families, so a spec
    without families yields image and geometry only, and the `segmentation_a1/a2/a3` presets are family-free recipes
    specialized with `.replace(semantic=SemanticTargetConfig(class_values=...))`. Coordinate sampling runs in host
    `np.float64` and emits the purely spatial 17-field version-3 `sample["geometry"]` record (`version`,
    `original_size`, `resized_size`, `model_input_size`, `grid_size`, `crop_box`, `pre_padding`, `post_padding`,
    `horizontal_flip`, `is_training`, `image_antialias`, `image_interpolation`, `mask_interpolation`, `alignment`,
    `image_pad_mode`, `image_pad_value`, `patch_size`). Record readers also accept `version=1` and `version=2` records,
    ignoring their label fields (`mask_fill_value`, `class_values`), and version-3 sampling draws the record-addressed
    RNG in the version-2 order, so equal seeds give version-2-equal views (pinned by
    [`tests/test_dense_numerical_parity.py`](../../tests/test_dense_numerical_parity.py)). Identical warps therefore
    replay across the image, every family, and extra aligned maps, and `restore_dense_scores` (with keyword-only
    `from_model_input: bool = False` on `restore_dense_scores`, `restore_dense_predictions`, and `restore_flow`) first
    bilinearly resizes `scores` up to `model_input_size` when `from_model_input=False` (skipping that initial resize
    when `from_model_input=True`), slices off `post_padding` to `resized_size`, and bilinearly upsamples logits back to
    `original_size` (spatial coordinate replay is distinct from `ReplayState` mid-epoch cursor replay). Geometry emits
    distinct validity masks:
    - `source_valid_mask: bool[H, W]` (top level): `True` on pixels coming from the resized source image (excluding
      synthetic border padding, *including* annotation-ignore pixels—used for masked contrast statistics and `CONSTANT`
      border restoration).
    - Segmentation supervision ships once per pixel: `-1` in a packed `semantic` / `panoptic`
      `target_index_map: int16[H, W]` marks every unsupervised pixel (outside `source_valid_mask`, ignore label, or
      annotation unavailable through the replayed top-level `annotation_valid_mask`, also void and crowd pixels in
      panoptic, plus overflow thing pixels under `overflow_policy="exclude_supervision"`—used for loss computation and
      mask matching), with no class-value or `bool` validity map next to it; only panoptic without `emit_targets` ships
      that validity as `panoptic["pixel_valid_mask"]: bool[H, W]`.
    - `depth["valid_mask"]` / `flow["valid_mask"]: bool[H, W]`: source-backed pixels whose resampled value comes only
      from finite source values (depth also above `min_depth` and at most `max_depth` when set); `annotation_valid_mask`
      does not apply to them.
  - **Recorded-geometry engine: seeds, `SpatialView`, `TargetFamily`, replay, restoration & host transforms** (in
    [`geometry.py`](../../src/xylax/vision/host/geometry.py)):
    - Training `sample_dense_geometry` takes at most one of `seed` and `rng` (both, or neither in training, raise
      `ValueError`; evaluation ignores them): `seed` is an `np.random.Generator`, an `int`, or a shape-`[2]` integer
      array whose values must fit `int64`, and equal `int32` and `int64` values give identical views (boolean or
      non-integer seeds raise `TypeError`); `rng` must be an `np.random.Generator` (else `TypeError`).
    - `validate_dense_sample(sample, targets=())` requires a positive `[H, W, 3]` image, runs each family's `prepare`
      against the image size (raising `ValueError` naming the family and key when one of its `required_input_keys` is
      absent or `None`), and checks an optional boolean `annotation_valid_mask` of the image size; nothing is resampled
      or cropped. `center_dense_crop(record, center, *, offset=(0, 0))` recenters a training record's crop (an
      evaluation record raises `ValueError`) on a continuous original-frame `[row, column]` point (pixel `(r, c)` covers
      `[r, r + 1) x [c, c + 1)`), shifted by an integer `offset` in resized pixels and clipped to valid corners.
    - `SpatialView(record, original_annotation_valid_mask=None)`, built once per sample and record, maps continuous
      original coordinates to model input as `x' = ax x + bx`, `y' = ay y + by` (`ax < 0` under a flip), exposes
      `source_valid_mask` and the replayed `annotation_valid_mask`, and has one method per aligned-field kind: `image`
      (HWC RGB to `uint8`), `categorical` (nearest with a constant fill, a `bool` for a boolean map or an `int` that
      fits an integer map's categorical dtype; every nearest field of one size shares its gather indices),
      `label_valid_mask` (labelled, source-backed, annotation-valid pixels), `float_map` (`"nearest"` or non-antialiased
      `"bilinear"` `MapInterpolation`, values never rescaled, valid only where the sampled pixel or every positively
      weighted bilinear tap is valid), `vector_map` (`[H, W, 2]` `(dx, dy)` pixel displacements scaled by `(ax, ay)`, so
      a flip negates `dx`), `boxes` (xyxy rows mapped, re-sorted, and clipped to the bounding rectangle of
      `source_valid_mask`, returned with their clipped / unclipped visible fraction), `intrinsics`
      (`A K diag(sign(ax), 1, 1)` for the pixel map `A`), `boxes_3d` (under a flip, center x negated and rotation `R`
      mapped to `M R M_lat` with `M = diag(-1, 1, 1)` and `M_lat = diag(1, 1, -1)`; quaternions always `w >= 0`), and
      `extrinsics` (right-multiplied by `diag(-1, 1, 1, 1)` under a flip), so every camera-frame annotation follows the
      same x-mirrored camera.
    - The `TargetFamily` protocol, implemented by the frozen family configs below, declares class-level `name` (its
      single output batch key), `input_keys`, `required_input_keys`, and `prepare_fields`, plus
      `prepare(sample, image_hw)` (decode and validate the family's original-frame inputs, reading only the config
      fields named in `prepare_fields`), `replay(inputs, view)` (map prepared inputs through the `SpatialView` and pack
      targets), `schema(height, width)` (the host leaves under `name`, typed `FamilySchema`), and `index_map` (the
      `(leaf, capacity)` the device stage expands into boolean `masks`, or `None`; the spec's device schema adds that
      `masks` leaf from it). Family names within one transform must be distinct.
    - `replay_dense_geometry(sample, record, *, targets=())` validates the sample with `validate_dense_sample`, requires
      it at `original_size`, and emits `image: uint8[H, W, 3]`, `geometry`, `source_valid_mask`, the replayed
      `annotation_valid_mask` when supplied, and one key per family holding that family's replayed fields; family input
      keys are consumed, every other sample key passes through, and a family output that would overwrite an existing
      sample key raises `ValueError`.
    - `restore_dense_scores` accepts only floating, finite, positive-size `[H, W, C]` scores and evaluation records with
      no flip, zero `pre_padding`, and `crop_box == [0, 0, *resized_size]` (training, flipped, pre-padded, or cropped
      records raise `ValueError`); with `from_model_input=True` the scores must already match `model_input_size`.
      `restore_dense_predictions` returns `int32` argmax channel indices, not `class_values` IDs, and `restore_flow`
      applies the same evaluation contract to `[H, W, 2]` flow, then divides each channel by the forward pixel scale.
      `restore_boxes(boxes, record, *, clip=True)`, `restore_intrinsics(intrinsics, record)`, and
      `restore_boxes_3d(boxes, record)` invert the affine map of any record, training crops and flips included.
    - `ValidateDenseSample(targets=(), keep_original_annotations=False)` is the deterministic wrapper of
      `validate_dense_sample`; with `keep_original_annotations=True` it also keeps each family's validated
      original-frame inputs as `original[<family>][<input key>]` (plus `original["annotation_valid_mask"]`), which
      replay passes through.
      `DenseGeometryTransform(config, targets=(), is_training=True, eval_canvas=None, fixed_eval_canvas=True, record_seeds=None)`
      samples a record and replays it on a sample that `ValidateDenseSample` (or its cached output, or
      `DecodeAndDenseGeometryTransform`) already prepared for the same `targets`; it never re-validates, so composing it
      by hand without `ValidateDenseSample` is unsupported, and validation runs once per sample per pass, in
      `HostStage.preprocess`. `ValidateDenseSample.to_dict()`, which the preprocess cache fingerprint hashes, describes
      each family by its `prepare_fields` only, so replay and packing settings (`max_instances`, panoptic `max_targets`,
      overflow policies, `expand_masks`, `emit_targets`, interpolation, depth bounds) never invalidate a training
      `"host_preprocessed"` cache, while `DenseGeometryTransform.to_dict()` describes the full family configs keyed by
      family name. The transform evaluates on `resolve_eval_canvas` when `fixed_eval_canvas=True`, else on `eval_canvas`
      or `config.eval_canvas` when set and on the tight patch multiple (dynamic shape) otherwise. Training geometry is
      stochastic unless it holds per-record `record_seeds`, indexed by `metadata["example_id"]` (else
      `global_record_index`, else `ValueError`), so it requires positional record IDs such as the `str(index)`
      `example_id` of the `from_columns` source that `dense_views_from_files` builds (engine-applied host transforms see
      no `global_record_index`, which is attached only after them). `dense_views_from_files` builds a training transform
      exactly when `seeds` is passed (its length must match `image_paths`) and defaults `fixed_eval_canvas=False`;
      spec-compiled stages and `load_dense_from_files` pass `fixed_eval_canvas=True`.
    - Non-recorded
      `PairedSegmentationCropTransform(image_size, crop_type="random_resized", crop_scale=(0.08, 1.0), crop_ratio=(0.75, 4 / 3), padding=4, pad_mode="REFLECT", interpolation="bicubic", horizontal_flip_probability=0.5, vertical_flip_probability=0.5, mask_fill_value=255, image_key="image", mask_key="mask")`
      draws randomness in the same order as `ClassificationCropTransform` and mirrors each image warp on the mask by
      nearest neighbor (a missing or `None` mask is skipped), sharing every crop box, rotation, and flip draw between
      image and mask and padding the mask with `mask_fill_value`: `"none"` resizes to the `image_size` square without
      RNG, `random_resized` and `random_resized_hvflip` crop one shared box, `random_pad` first resizes to the square
      when either padded side is shorter than `image_size` and pads the image with `pad_mode` before cropping one shared
      window, `random_hflip` and `resize_random_hflip` resize to the square, and `random_rot90_hflip` rotates by `k`
      quarter turns before the square resize; every mode except `"none"` then applies one shared
      `horizontal_flip_probability` draw (before the resize for `random_rot90_hflip`), and `random_resized_hvflip` adds
      a shared `vertical_flip_probability` draw.
      `PairedSegmentationEvalTransform(image_size, patch_align=False, patch_size=16, eval_canvas=None, mask_fill_value=255, interpolation="bilinear", image_key="image", mask_key="mask")`
      with `patch_align=True` resizes the short side to `image_size`, shrinks to fit the canvas, and pads bottom/right
      (image `0`, mask `mask_fill_value`) onto `eval_canvas` or, when it is `None`, the square of side `image_size`
      rounded up to a `patch_size` multiple; with `patch_align=False` it resizes directly to `eval_canvas` or
      `(image_size, image_size)`. `eval_canvas` must be divisible by `patch_size` only when `patch_align=True`.
      Spec-compiled `VisionPairedSegmentationSpec` eval stages pass `interpolation="bicubic"` when `patch_align=True`
      and keep the `"bilinear"` default otherwise.
  - **Dense evaluation canvas, original-annotation lookup & opt-in bucketed helper:** `VisionDenseSpec` and
    `VisionPairedSegmentationSpec` expose `eval_canvas: tuple[int, int] | None = None`: on `VisionDenseSpec`,
    `spec.eval_canvas=None` falls back to `spec.geometry.eval_canvas` first before defaulting to the patch-aligned
    square derived from `eval_long_side` (callers may pass an explicit `(H, W)` rectangle such as `(576, 1024)` for 16:9
    LaRS), while on `VisionPairedSegmentationSpec` (which has no `geometry`), `eval_canvas=None` resolves to the square
    of side `image_size` rounded up to a `patch_size` multiple when `patch_align=True` (the spec has no
    `eval_long_side`, so a non-square frame whose short-side resize overflows that square shrinks to fit it; pass an
    explicit patch-aligned `eval_canvas`, or switch to `VisionDenseSpec` and `load_bucketed_eval`, which rejects every
    other spec, to keep the short side at `image_size`) and `(image_size, image_size)` when `patch_align=False`. Every
    dense eval path gives 1 static `host_schema` and 1 XLA compilation per `PipelineBundle`. Every `PipelineBundle`
    keeps a single-cursor $O(1)$ `ReplayState`. Batched dense evaluation omits variable-shape original-frame annotations
    from static device batches; callers retrieve original-resolution ground-truth masks on host via the modality-scoped
    helper
    `xylax.vision.host.geometry.read_original_mask(source: RecordSource, index: int, *, key: str = "mask") -> np.ndarray`
    (reading `source[index][key]` from any `RecordSource`, including `AdmittedInventory`, `ConcatRecordSource`, the
    `xylax.sources` builders, and `hf:`, which return raw bytes or paths, and raising `KeyError` when `key` is absent;
    `"panoptic_mask"` decodes through `decode_panoptic_mask_payload` and every other key through
    `decode_mask_payload(dtype="auto")`, the decoders `DecodeVisionImage` uses: masks accept PNG bytes, paths, and
    `{bytes, path}` mappings via single-channel `decode_mask_png`, grayscale (`L` / `I;16*` / `I`) PIL images, and
    `uint8`/`uint16`/`int16`/`int32`/`int64` (or bool, cast to `uint8`) `[H, W]` / `[H, W, 1]` arrays, while
    `"panoptic_mask"` also decodes 8-bit RGB/RGBA PNGs, PIL images, and `uint8[H, W, 3|4]` arrays via
    `decode_panoptic_rgb`, returns grayscale or integer inputs as `int64`, and rejects other PIL modes (`P` included),
    bool, and non-integer inputs with `ValueError`), or read, from `iter_host` at `global_batch_size=1`, the
    `original[<family>][<input key>]` leaves that `VisionDenseSpec(keep_original_annotations=True)` keeps through
    `ValidateDenseSample`. Opt-in multi-aspect bucketing is implemented outside `host/` in
    [`src/xylax/vision/eval_buckets.py`](../../src/xylax/vision/eval_buckets.py) (exporting `MAX_EVAL_BUCKETS = 6` and
    `load_bucketed_eval`, lazily re-exported at `xylax.vision.load_bucketed_eval`) with signature
    `load_bucketed_eval(source, spec, *, split=None, loader_options, buckets, data_dir=None, topology=None) -> list[tuple[tuple[int, int], PipelineBundle]]`
    (a subset of `xylax.load`'s keywords, with the same `split` rules: no `cache`, `sidecar`, or `pre_filter`; it raises
    `TypeError` when `spec` is not a `PipelineSpec` or `loader_options` not a `LoaderOptions`, and `ValueError` unless
    the spec is a `VisionDenseSpec` and `loader_options.mode == "eval"`), partitioning records using manifest `(H, W)`
    dimensions from `get_record_metadata` (accepting `height`/`width`, `image_height`/`image_width`, or 2+-element
    `original_size`/`image_shape`/`image_size`/`shape`) into $K \le 6$ fixed-canvas bundles iterated in lockstep,
    assigning each record deterministically to the fitting bucket with minimum pixel padding waste (aspect-ratio
    log-distance tie-break), else to the closest-aspect-ratio, largest-fit-scale bucket, and omitting empty buckets
    consistently across hosts.
  - **Dense target families:** Each family config (a frozen dataclass sharing the private `_TargetFamilyConfig` base and
    `int16` capacity check of [`vision/host/_targets.py`](../../src/xylax/vision/host/_targets.py); no family module
    imports a sibling) writes exactly one top-level batch key named after itself, so families compose without key
    collisions. Its inputs are dataset-agnostic original-frame sample keys, so any `RecordSource` emitting them (such as
    `shift:` below) feeds the same spec. `VisionDenseSpec.compile` accepts `annotation_valid_mask`, `image`, `metadata`,
    `path`, and every configured family's `input_keys`, and requires `image` or `path` plus every configured family's
    `required_input_keys`. Shapes below are batched (`B` batch, `H x W` model input):
    - `semantic` (`SemanticTargetConfig(class_values, ignore_value=255, expand_masks=True, mask_dtype="auto")`, in
      [`semantic_targets.py`](../../src/xylax/vision/host/semantic_targets.py)): reads an optional `mask` (decoded
      through `decode_mask_payload` with `mask_dtype`; every value must be a `class_values` entry or `ignore_value`,
      else `ValueError("mask contains undeclared class/ignore values")`, and an `ignore_value` outside the mask dtype
      raises), replays it nearest-neighbor, and always emits the packed `class_ids`, `class_indices`, `target_index_map`
      (all `-1` without a mask), `target_valid_mask`, `num_targets`, and `supervision_valid`; with `expand_masks` the
      device stage adds `masks: bool[B, len(class_values), H, W]`. The leaf set does not depend on the mask, so
      mask-free inference (`load_dense_from_files(..., mask_paths=None)`), records with and without masks, and varying
      integer mask dtypes batch together; `semantic_class_map` recovers `int32` class values.
    - `panoptic`
      (`PanopticTargetConfig(class_values, thing_class_values, void_value=0, max_segments=128, max_targets=None, overflow_policy="error", emit_targets=True)`,
      in [`panoptic_targets.py`](../../src/xylax/vision/host/panoptic_targets.py)): reads the required `panoptic_mask`
      (decoded through `decode_mask_payload(dtype="panoptic")`) and `segments`, checked by the
      `validate_panoptic_sample` rules below, and emits `mask: int64[B, H, W]` (nearest, padded with `void_value`),
      `segments` (`segment_ids`, `category_ids`, `is_crowd`, `valid_mask`, and recomputed `area` and
      `bbox = [left, top, width, height]` of the valid rows still visible in the view, padded to `max_segments`), and,
      with `emit_targets`, the packed leaves of `panoptic_map_to_targets` at capacity `max_targets` (default
      `max_segments`) under `overflow_policy`, the device stage adding `masks: bool[B, capacity, H, W]`; without it,
      `pixel_valid_mask` instead.
    - `instances`
      (`InstanceTargetConfig(class_values, max_instances=128, overflow_policy="error", track_ids=False, masks=False, boxes_3d=False, min_box_size=1.0, min_visible_fraction=0.0)`,
      in [`instance_targets.py`](../../src/xylax/vision/host/instance_targets.py)): reads the required `instances`
      mapping (only `boxes` as xyxy continuous half-open pixels, `class_ids` in `class_values`, and, when enabled,
      `track_ids`, `boxes_3d` rows of center xyz, size `(l, h, w)`, and box-to-camera quaternion `(w, x, y, z)`, and a
      `mask_index_map` holding `-1` or the row owning each pixel). Replay keeps, in input order, the rows whose clipped
      box width and height are at least `min_box_size`, whose visible fraction is at least `min_visible_fraction`, and,
      with `masks`, that keep a replayed mask pixel; more kept rows than `max_instances` (`<= 32767`) raise under
      `"error"` (naming count and capacity), while `"keep_largest"` keeps the largest clipped boxes (earlier rows win
      ties) and counts the rest in `num_overflow`. It emits `boxes: float32[B, N, 4]` (model-input pixels, clipped to
      the visible content), `class_ids`, `class_indices` (positions in `class_values`), `valid_mask`, `num_instances`,
      `num_overflow`, and optionally `track_ids: int64[B, N]`, `boxes_3d: float32[B, N, 10]`, and
      `mask_index_map: int16[B, H, W]` renumbered to kept rows (`-1` elsewhere), padded to `N = max_instances`; with
      `masks=True` the device stage adds `masks: bool[B, max_instances, H, W]`.
    - `depth` (`DepthTargetConfig(min_depth=0.0, max_depth=None, interpolation="nearest")`, in
      [`field_targets.py`](../../src/xylax/vision/host/field_targets.py)): reads the required planar Z-depth
      `depth: float[H, W]` and emits `map: float32[B, H, W]` (values never rescaled, `0` where invalid) and
      `valid_mask`.
    - `flow` (`FlowTargetConfig(interpolation="nearest")`, in `field_targets.py`): reads the required
      `flow: float[H, W, 2]` of `(dx, dy)` original-frame pixel displacements (x right, y down) and emits
      `map: float32[B, H, W, 2]` in model-input pixels (`0` where invalid) and `valid_mask`.
    - `camera` (`CameraTargetConfig(extrinsics=False)`, in `field_targets.py`): reads the required `camera` mapping
      (`intrinsics: float[3, 3]` and, with `extrinsics`, a camera-to-world `extrinsics: float[4, 4]`) and emits
      `intrinsics: float32[B, 3, 3]` in model-input pixels and optionally the `extrinsics: float32[B, 4, 4]` of the
      (flip-mirrored) camera frame.
  - **Compact semantic, panoptic & instance targets:** The semantic, panoptic, and instance families (bounding semantic
    `len(class_values)`, panoptic `max_segments` and `max_targets`, and `max_instances` to the `int16` limit `32767`)
    run all dynamic segment validation, sorting, overflow ranking, and merging on host NumPy, emitting a single 2D
    `int16[H, W]` index map (`target_index_map`, or `mask_index_map` for instances; `-1` for void/unassigned) plus 1D
    target tables—cutting mask IPC and PCIe volume by `(T / 2)×` (`32×–64×` for panoptic `max_targets=64–128`; `1.5×`
    for 3-class LaRS semantic masks):
    - [`panoptic_targets.py`](../../src/xylax/vision/host/panoptic_targets.py) packs active targets contiguously into
      `0..count-1` and emits **9 keys** (`class_ids`, `class_indices`, `segment_ids`, `is_thing`, `target_index_map`,
      `target_valid_mask`, `num_targets`, `num_overflow_things`, `supervision_valid`).
      `validate_panoptic_sample(sample, *, class_values, thing_class_values, void_value=0, max_segments)` checks the
      panoptic class contract (non-empty unique non-negative `int32` `class_values`, `thing_class_values` a unique
      subset of them, a non-negative `int64` `void_value`, `0 < max_segments <= 32767`), the image, a non-negative
      categorical `[H, W]` `panoptic_mask` of the image size (returned as `int64`), an optional boolean
      `annotation_valid_mask`, and the `segments` table (`segment_ids: int64`, `category_ids: int32`, `is_crowd: bool`,
      `valid_mask: bool`, optionally with both `area` and `bbox`); among valid rows it rejects more than `max_segments`
      rows (`"segment capacity exceeded"`), negative IDs, IDs equal to `void_value`, duplicate IDs, categories outside
      `class_values`, and any disagreement between the map's non-void IDs and the table, then returns the valid rows
      sorted by segment ID and zero-padded to `max_segments` (dropping `area` and `bbox`).
      `panoptic_map_to_targets(mask, segments, *, class_values, thing_class_values, void_value=0, max_segments, pixel_valid_mask, overflow_policy="error")`
      treats `max_segments` as the target capacity (the table may hold more rows), drops void, crowd, and invalid
      (`~pixel_valid_mask`) pixels, and orders targets as present stuff classes in `class_values` order, then non-crowd
      things with valid pixels by category order and segment ID, then merged overflow targets. When stuff and thing
      targets exceed `max_segments`, `"error"` raises `ValueError("panoptic target capacity exceeded")`; the other
      policies rank things by valid area (descending, ties in target order) and keep the largest that fit as their own
      targets: `"exclude_supervision"` sets the remaining things' pixels to `-1`, and `"merge_by_category"` reserves one
      merged target per category with leftover things (in category order, with `segment_ids` set to `void_value` and
      `is_thing=False`), keeping a category's single leftover thing as its own instance; both raise the same error when
      the stuff targets plus any required merged targets alone do not fit. `num_overflow_things` counts things without
      their own target, `num_targets` the active targets, and `supervision_valid` whether any pixel stays valid. The
      `panoptic` family packs replayed views through the same code without re-validating them.
      `panoptic_map_to_semantic(mask, segments, *, class_values, thing_class_values, semantic_values, ignore_value=255, void_value=0, max_segments, annotation_valid_mask=None, include_crowd=True)`
      maps each category to the `semantic_values` entry at its `class_values` position as `int32[H, W]`, writing
      `ignore_value` on void, annotation-invalid, and (with `include_crowd=False`) crowd pixels.
    - [`semantic_targets.py`](../../src/xylax/vision/host/semantic_targets.py) stores sparse `class_values` slot indices
      `0..len(class_values)-1` and emits **6 keys** (`class_ids`, `class_indices`, `target_index_map`,
      `target_valid_mask`, `num_targets`, `supervision_valid`, omitting `segment_ids`, `is_thing`, and
      `num_overflow_things`). Recorded-geometry validation and semantic-target encoding accept the categorical dtypes
      `uint8`/`uint16`/`int16`/`int32`/`int64` (which also gate `panoptic_mask`, `instances.mask_index_map`, and
      non-boolean `SpatialView.categorical` maps), while non-recorded RA/TA accepts any integer dtype. Aligned
      `expand_target_index_map(target_index_map, max_targets: int, *, target_valid_mask=None)` helpers
      (`[H, W] -> [T, H, W]`, `[B, H, W] -> [B, T, H, W]`; an integer map and positive `int` `max_targets`, else
      `ValueError` / `TypeError`) live in both
      [`vision/host/semantic_targets.py`](../../src/xylax/vision/host/semantic_targets.py) (JAX-free NumPy helper for
      host utilities/tests) and [`vision/device/targets.py`](../../src/xylax/vision/device/targets.py) (pure-JAX kernel
      backing `ExpandTargetIndexMapOp`).
      `semantic_map_to_targets(mask, *, class_values, ignore_value, pixel_valid_mask)` applies the semantic class
      contract (non-empty unique `int` `class_values`, at most `32767` of them, and an `int` `ignore_value` outside
      them, all in `int32` range; shared by `SemanticTargetConfig.validate()`) and emits `class_ids` (`class_values` as
      `int32`), `class_indices` (`0..T-1`), `target_index_map` (the slot of each valid labeled pixel, else `-1`),
      `target_valid_mask` (classes present among valid pixels, `pixel_valid_mask & (mask != ignore_value)`),
      `num_targets` (the number of present classes), and `supervision_valid` (any class present); a `None` mask requires
      an all-`False` `pixel_valid_mask` and yields no targets.
      `semantic_class_map(target_index_map, *, class_values, ignore_value)` inverts the packing for `[H, W]` or
      `[B, H, W]` maps (`int32`, `-1` to `ignore_value`; slots outside `[-1, len(class_values) - 1]` raise).
  - **Host-side original-coordinate restoration:** `restore_dense_scores`, `restore_dense_predictions`, and
    `restore_flow` (dense fields, using OpenCV `cv2.INTER_LINEAR`) and `restore_boxes`, `restore_intrinsics`, and
    `restore_boxes_3d` (affine and camera-frame inverses) live in
    [`src/xylax/vision/host/geometry.py`](../../src/xylax/vision/host/geometry.py), transferring compact logits D2H (up
    to `256×` smaller from a `patch_size=16` grid than canvas-resolution logits) with zero XLA recompilations;
    `vision.device` exposes only an optional static-shape
    `upsample_logits_to_canvas(logits, canvas_size, *, channels_first=False, method="bilinear", antialias=False)` helper
    in [`src/xylax/vision/device/geometry.py`](../../src/xylax/vision/device/geometry.py).
  - **Host corruptions, compositing, auxiliary vision modules & bundle builders:** Per-sample vision corruptions live in
    [`xylax.vision.host.corruptions`](../../src/xylax/vision/host/corruptions/__init__.py)—comprising all **19**
    built-in `2.0.0`-versioned operators (`blur`, `digital`, `noise`, `weather`, `gaussian_blur`, `gaussian_noise`,
    `jpeg_compression`, `contrast_reduction`, `brightness_reduction`, `haze`, `low_light`, `overexposure`,
    `white_balance_warm`, `white_balance_cool`, `shot_noise`, `lens_droplets`, `motion_blur`, `rain`, `sun_glitter`)
    across legacy Mini-C, standard severity, and continuous-strength condition families plus the continuous-strength /
    stack / registry API (`apply_corruption`, `apply_corruption_at`, `apply_corruption_stack`, `apply_minic_corruption`,
    `resolve_parameters`, `corruption_stack_identity`, `register_corruption`, `list_corruptions`,
    `list_corruption_versions`, `list_corruption_descriptors`, `get_corruption_descriptor`, `severity_table`,
    `corruption_view_descriptor`, `VisionCorruptionTransform`, `VisionCorruptionStackTransform`,
    `RegisteredVisionCorruption`, `CorruptionDescriptor`, `CorruptionRecord`, `CorruptionResult`,
    `CorruptionStackRecord`, `CorruptionStackResult`, `StackStep`, the `Horizon` dataclass from
    [`horizon.py`](../../src/xylax/vision/host/horizon.py), `stable_int64_hash` from
    [`core/metadata.py`](../../src/xylax/core/metadata.py), and the eleven family submodules `atmosphere`, `blur`,
    `digital`, `exposure`, `lens`, `motion`, `noise`, `precipitation`, `standard`, `water`, and `weather`, plus the
    registry-module constants `AUXILIARY_INPUTS = ("depth_m", "horizon", "region")`,
    `INTERPOLATION_RULES = ("linear", "log", "nearest")`,
    `SPATIAL_SCALE_POLICIES = ("absolute_pixels", "relative_to_width")`, and `EPISODE_SEED_SALT = 0x45504953`,
    importable from `xylax.vision.host.corruptions.registry` but not re-exported by the package)—alongside
    [`src/xylax/vision/host/colorspace.py`](../../src/xylax/vision/host/colorspace.py),
    [`src/xylax/vision/host/compositing.py`](../../src/xylax/vision/host/compositing.py) (`COMPOSITE_VERSION = "2.1.0"`,
    whose `CompositeDescriptor.identity` hashes a `draws` entry naming the `PCG64` stream, so identities differ from
    v1.7.0's under the same version string; using Pillow `'F'` float resizing),
    [`src/xylax/vision/host/horizon.py`](../../src/xylax/vision/host/horizon.py), and
    [`src/xylax/vision/host/heatmaps.py`](../../src/xylax/vision/host/heatmaps.py). All three vision corruption families
    carry descriptor version `2.0.0`, hashed into `ExecutedConfig`, because their kernels run on NumPy/OpenCV/Pillow
    instead of v1.7.0's TensorFlow; descriptors name `numpy` (or `pillow` for `jpeg_compression`) `_v2` implementations
    with `PCG64` seed contracts, while severity tables, `identity_parameters`, `interpolation`, domains, dtypes, and
    rounding/clipping policies match v1.7.0. JAX-bound `PipelineBundle` builders live outside `host/` at
    [`src/xylax/vision/minic.py`](../../src/xylax/vision/minic.py) (frozen
    `CorruptedVisionSpec(base_spec, corruption_name, corruption_version, corruption_identity, severity, corruption_domain="image")`
    with `to_dict`/`from_dict` serialization and `create_minic_datasets`) and
    [`src/xylax/corruptions.py`](../../src/xylax/corruptions.py) (`create_corruption_datasets`, defaulting
    `severity: int = 3`). Local vision datasets enter through `admit_inventory`, the `xylax.sources` builders
    ([`02-sources.md`](./02-sources.md)), or [`geometry.py`](../../src/xylax/vision/host/geometry.py)'s
    `dense_views_from_files(image_paths, config, *, mask_paths=None, targets=(), seeds=None, eval_canvas=None, fixed_eval_canvas=False, allow_symlinks=False)`,
    which returns a JAX-free `(TabularRecordSource, DecodeAndDenseGeometryTransform)` pair over undecoded `path` /
    `mask` file paths (built with `from_columns`, `example_id = str(i)`; `mask_paths` requires a family reading `mask`,
    whose `mask_dtype` decodes it), and the fully typed `load_dense_from_files(...) -> PipelineBundle` (including
    `allow_symlinks`) in [`src/xylax/vision/pipelines.py`](../../src/xylax/vision/pipelines.py), taking only a
    `VisionDenseSpec` (anything else raises `TypeError`), and exposing a `seeds`-bound direct-bundle path recording
    `record_seeds_sha256` that rejects `cache`, or any custom `RecordSource`. Generic catalog sources (`hf:` /
    `from_hf`, `tfds:` / `from_tfds`) live in `xylax.sources` and are specified in [`02-sources.md`](./02-sources.md);
    the vision-specific catalog sources are [`sources/zenodo.py`](../../src/xylax/vision/host/sources/zenodo.py),
    [`sources/wilds.py`](../../src/xylax/vision/host/sources/wilds.py), and
    [`sources/shift.py`](../../src/xylax/vision/host/sources/shift.py), whose contracts follow. Catalog sources cache
    under `source_cache_dir(data_dir, ...)` (rooted at `~/.cache/xylax` when `data_dir=None`): `hf` (the `datasets`
    cache), `tfds`, `wilds` (the WILDS `root_dir`), `zenodo/<record_id>`, and `shift`. `WILDSVisionRecordSource`,
    `ZenodoImageFolderRecordSource`, and `ShiftRecordSource`, like every `xylax.sources` leaf, share the core engine's
    index contract in `__getitem__` and `get_record_metadata`: a `bool` or non-integer index raises `TypeError`, a
    negative index wraps once by the length, and an index still out of range raises `IndexError`. The read-only
    `WILDSVisionRecordSource.is_path_backed` property tells whether images are read from paths rather than in-memory
    arrays.
  - **Generic local, `hf:`, and `tfds:` source contracts:** These sources are modality-neutral `xylax.sources` builders
    specified in [`02-sources.md`](./02-sources.md): they emit raw payloads and source-owned metadata, and the vision
    plan decodes images and masks with `DecodeVisionImage` (above). Classification plans normalize labels host-side (an
    integer scalar to `np.int64`, floating arrays to `float32`, and `float32` for multi-label modes); a record without
    `label` passes through and fails the `required_input_keys` preflight unless the spec sets `labeled=False`.
  - **`wilds:` source contract:** URIs read `wilds:<name>[?key=value&...]` over the options `download` and `unlabeled`
    (booleans accepting `1`/`true`/`yes`/`y` and `0`/`false`/`no`/`n`, default `false`), `split_scheme` (default
    `"official"`), `version` (omitted from `wilds.get_dataset` when absent), and `source_metadata`; unknown, duplicate,
    or empty-valued options raise `ValueError`. The URI parser calls
    `load_wilds_vision_splits(name, splits, *, split_scheme, version, download, unlabeled, source_metadata, data_dir)`,
    which applies every rule below to Python callers too. `amazon`, `civilcomments` (text), `globalwheat` (object
    detection), `ogb-molpcba` (graph), `poverty` (regression), and `py150` (code/text) are rejected naming their task
    type, and any other name outside the four supported datasets lists them. Splits ending in `_unlabeled` are
    unlabeled: labeled and unlabeled splits cannot share one call, `unlabeled=true` requires unlabeled splits, and any
    unlabeled split opens the dataset with `unlabeled=True` and emits no `label`. FMoW-only `source_metadata` takes a
    comma-separated subset of `location_id` (the parent directory of the raw `img_path`) and `timestamp` (ISO-8601 with
    an explicit UTC designator or offset), rejects empty, duplicate, unknown, and target-equivalent (`category`, `y`)
    fields, aligns rows through a one-to-one in-range `dataset.full_idxs`, and stores the strings in canonical field
    order under `metadata["wilds_source"]`. Record metadata holds `dataset`, `split`, `example_id` (`str(wilds_index)`),
    `wilds_index` (`np.int64`), `split_scheme` and `version` read from the dataset (else the requested values), `wilds`
    (each `metadata_fields` entry as `np.int64`), and `path`/`filename` for path-backed sources. A dataset exposing any
    of `image_paths`, `_data_dir`, FMoW `root`, or a path-valued `_input_array` is path-backed: the main process builds
    path/metadata tables, resolving each record to the first existing candidate image file, and a record with no
    existing candidate raises `FileNotFoundError` naming the dataset, split, WILDS index, and candidates tried, while a
    missing or non-2-D `metadata_array`, or a missing `y_array` for a labeled split, raises `ValueError`. Only a dataset
    exposing none of them iterates its subset and decodes every image into an in-memory `uint8` array in the main
    process, so `torch` is never imported in workers. FMoW loading runs under a `pd.to_datetime` pandas compatibility
    shim that rebinds the process-wide `pandas.to_datetime` only for the duration of `wilds.get_dataset`.
  - **`zenodo:` source contract:** URIs read `zenodo:<record_id>?file=<archive>` with `record_id` matching
    `[1-9][0-9]*`, a required basename-only `file` (no separators, drive, NUL, `.`, or `..`), and no other, duplicate,
    or empty option. The URI parser calls `load_zenodo_imagefolder_splits(record_id, splits, *, archive, data_dir)`,
    which validates the record ID and archive name before any request and records the canonical URI as the dataset name.
    The untrusted-archive thresholds, validation rules, and error types are those of v1.7.0. The archive entry is
    matched by `key` or `filename` in `https://zenodo.org/api/records/<record_id>` and downloads from `links.content`,
    `links.download`, `links.self` ending in `/content`, or
    `https://zenodo.org/records/<record_id>/files/<file>?download=1`, in that order, each pinned to `https` host
    `zenodo.org` on port 443 without credentials, under 60 s network and 3600 s total download timeouts. A declared
    `size` must be a non-negative integer of at most 20 GiB; the stream is capped at the declared size (else 20 GiB) and
    must match a declared size exactly, a `checksum` (`<algorithm>:<hex>` over any `hashlib` algorithm, bare hex meaning
    MD5) is verified while streaming, and the temporary file is `fsync`ed and published with `os.replace`. Under
    `source_cache_dir(data_dir, "zenodo", record_id)` the cache holds `files/<file>`, `extracted/<stem>` (stripping
    `.tar.gz`/`.tar.bz2`/`.tar.xz` as one suffix), and `locks/<file>.lock`, a blocking `filelock.FileLock` serializing
    download and extraction; a cached archive is re-hashed on every load (re-downloaded and re-extracted on mismatch)
    and is reused unverified when the record declares no checksum. Extraction detects ZIP then TAR by content,
    preflights every member (unsafe or escaping paths, duplicate normalized paths, links, special files, the
    100,000-member and 100 GiB expanded-byte caps, and free disk space), uses `tarfile` `filter="data"` when available,
    and swaps a sibling temporary directory in with `os.replace`. The ImageFolder root is the extracted directory when
    it holds every requested split, else its unique child that does (several raise `ValueError`); the class vocabulary
    is the sorted union of non-hidden class directories across every split directory in the root, not only the requested
    splits, so separately loaded splits share label indices. Images are files under a class directory (recursively) with
    a case-insensitive `.bmp`, `.gif`, `.jpeg`, `.jpg`, `.png`, or `.webp` suffix, header-validated against the shared
    Pillow limits in the main process at load, and a split without images raises `ValueError`. Records carry `image`,
    `label` (`np.int64`), and metadata `dataset` (the full `zenodo:` URI), `record_id`, `archive`, `split`,
    `class_name`, `class_index`, `filename`, `path`, and `example_id` (the root-relative POSIX path).
  - **`shift:` source contract:** URIs read `shift:<view>?annotations=<csv>&download=<bool>&revision=<rev>` with one of
    six camera views (`front`, `left_stereo`, `left_45`, `left_90`, `right_45`, `right_90`; the catalog lists one
    `shift:<view>` entry each), splits `train` and `val`, and no other or duplicate option (several views are several
    URIs). The root `source_cache_dir(data_dir, "shift")` mirrors the `RhizomeResearch/SHIFT` Hugging Face repository
    (`discrete/images/<split>/<view>/`), so an `hf download` of the selected files or an existing devkit-layout
    directory works as is. `det_2d.json` is always read and `img.zip` unless `load_shift_splits(..., images=False)` (no
    `image` key, so image specs reject the source); `annotations` (parsed by `xylax.core.sources.parse_uri_list`) adds
    `semseg` (`mask`), `depth` (meters), `flow` (original-frame pixels), `det_3d` (`instances.boxes_3d`), and
    `det_insseg_2d` (`instances.mask_index_map`, decoded from COCO RLE in pure NumPy). Records follow the `det_2d.json`
    frame order and hold `image` (JPEG bytes), `instances` (half-open `boxes`, `class_ids`, `track_ids`), `camera`
    (`intrinsics`, camera-to-world `extrinsics`), the selected annotation keys—the per-sample `VisionDenseSpec` family
    contract above—and `metadata` (`example_id` `<view>/<video>/<frame:08d>`, `view`, `video`, `video_index`,
    `frame_index`, and the Scalabel frame attributes such as `weather_coarse` and `timeofday_coarse`, as `float64` when
    every value parses), which is columnar, so `filter_by_metadata` selects domains without reading payloads. Frame 500,
    which has archive members but no label entry, is never indexed, and `describe_source()` counts its members per
    archive. Missing files raise one `FileNotFoundError` naming them and the `hf download` command unless
    `download=true` fetches exactly those files at `revision` through `huggingface_hub` (`[hf]`); in-place indexing,
    member reads, download verification, and provenance are specified in [`02-sources.md`](./02-sources.md).
- **Device pure-JAX scaling, photometrics, DINOv2, mixing & late mask expansion:**
  - `DeviceStage` ([`src/xylax/vision/device/pipelines.py`](../../src/xylax/vision/device/pipelines.py), exporting
    `build_classification_device_stage`, `build_dinov2_device_stage`, and `build_dense_device_stage`; vision specs
    report `"pillow"` and `"opencv"` via `backend_versions()`) always begins with `ScaleUint8ToFloat32`
    (`uint8 -> float32 / 255.0`), followed by device photometrics (`PhotometricDistortionOp`, `ColorJitterOp`), DINOv2
    asymmetric multi-crop PyTree transforms, `NormalizeImage` (`mean_std` or `per_image`; only when
    `normalize_image=True`, the default), optional `PermuteNHWCToNCHW`, `RandomErasingOp` (backed by the exported
    `random_erasing_batch`; added only by `build_classification_device_stage` when `mode == "train"` or `augment_eval`
    and `random_erasing_prob > 0.0`), classification-only zero-collective `[D, B_local]` `MixupCutMixOp` or
    `PrepareLabelsOp`, and late per-family `ExpandTargetIndexMapOp`s.
    - A classification stage adds `ColorJitterOp` only when `augment_type == "color_jitter"`, so classification specs
      and `build_classification_device_stage` raise `ValueError` for a `color_jitter` config under any other
      `augment_type`; `VisionPairedSegmentationSpec` rejects `augment_type="color_jitter"`. `VisionClassificationSpec`
      declares no `photometric`, `image_pad_mode`, or `image_pad_value` field, so classification stages add
      `PhotometricDistortionOp` only through those `build_classification_device_stage` keywords, while `spec.compile()`
      reaches it through the `VisionDenseSpec.photometric` config.
    - DINOv2 stages consume stacked `uint8` `global_crops` and `local_crops` (default `224` / `98` px for ViT-\*/14
      alignment) in `"train"` and a single `"image"` in `"eval"`; in either mode, scaling, normalization, and
      permutation also cover `global_crops` and `local_crops` whenever a batch carries them, independent of
      `n_local_crops`. `build_dinov2_device_stage` compiles a single fused `DINOv2PhotometricOp` (whose `ColorJitter`
      randomly permutes active brightness/contrast/saturation/hue sub-ops, whose `global_blur_probs=(1.0, 0.1)` /
      `local_blur_prob=0.5` follow the intended BYOL/DINO/DINOv2 design rather than Meta's inverted `keep_p = 1 - p`
      bug, and whose `solarize_threshold: float = 0.5` is configurable only through the builder keyword since
      `VisionDINOv2Spec` declares no such field), followed in `"train"` mode by a zero-collective stratified
      `IBOTBlockMaskOp` (in [`src/xylax/vision/device/masking.py`](../../src/xylax/vision/device/masking.py)) when
      `ibot_masking` (`IBOTMaskingConfig`, enabled by default with `patch_size=14`) is set, emitting `ibot_masks` and
      `ibot_mask_weights`. `ColorJitterOp`, `RandomGrayscaleOp`, `GaussianBlur9x9Op`, `SolarizeOp`, and
      `IBOTBlockMaskOp` are also exported standalone.
    - Classification label handling uses `MixupCutMixOp` when Mixup/CutMix is active, else `PrepareLabelsOp` (in
      [`src/xylax/vision/device/mixing.py`](../../src/xylax/vision/device/mixing.py)) when `one_hot_labels`,
      `keep_hard_label_in_metadata`, or, when augmentation applies, positive `label_smoothing` or `bce_target` is set.
      Neither runs when `labeled=False`, where active Mixup/CutMix raises `ValueError`. Both ops record
      `metadata["hard_label"]` only when `keep_hard_label_in_metadata=True` (the default),
      `label_mode == "single_label"`, and labels are sparse integer `[B]` / `[B, 1]`, a leaf `device_schema` does not
      declare.
  - `build_dense_device_stage(spec, *, mode="train")` compiles both dense specs (duck-typed): `ScaleUint8ToFloat32`,
    then, in training only, the spec's `photometric` or `color_jitter` op, `NormalizeImage`, optional
    `PermuteNHWCToNCHW`, and finally one `ExpandTargetIndexMapOp` per entry of `spec.target_families` whose `index_map`
    is set (none for `VisionPairedSegmentationSpec`, which has no families, `photometric`, or `color_jitter` field, and
    pads with `CONSTANT` zeros). `VisionDenseSpec` treats `photometric` (`PhotometricDistortionConfig`) and
    `color_jitter` (`ColorJitterConfig`) as mutually exclusive `DeviceStage` options (setting both raises `ValueError`
    in the spec and in `build_dense_device_stage`): in `PhotometricDistortionOp`, `adjust_contrast` computes its
    grayscale luminance mean strictly over `source_valid_mask` pixels with an empty-mask guard across *all*
    `image_pad_mode` settings—making contrast a pixelwise affine map conditioned solely on valid-region luminance that
    commutes with `"REFLECT"` and `"SYMMETRIC"` borders—and restores `spec.geometry.image_pad_value / 255.0` on
    `~source_valid_mask` when `spec.geometry.image_pad_mode == "CONSTANT"`. `ColorJitterOp` remains unmasked
    post-geometry (matching v1). In addition, dense `ScaleUint8ToFloat32` restores exact `float32`
    `spec.geometry.image_pad_value / 255.0` on `~source_valid_mask` whenever
    `spec.geometry.image_pad_mode == "CONSTANT"` even when `photometric` is off, preventing `0.5/255` `uint8`
    quantization drift on fractional pad values.
  - `ExpandTargetIndexMapOp` ([`src/xylax/vision/device/targets.py`](../../src/xylax/vision/device/targets.py)) executes
    at the **end** of `DeviceStage` (after all `per_sample` ops so 4D boolean masks never inflate intermediate HBM),
    masking sentinel `padding_mask == False` rows to `-1` (void) before expanding the family's `int16[B, H, W]` index
    map, read from `batch[targets_key][index_map_key]` only (`targets_key` is the required family batch key,
    `index_map_key` defaults to `"target_index_map"` and is `"mask_index_map"` for `instances`, and `masks_key` defaults
    to `"masks"`; a batch without that leaf raises `KeyError`), into `batch[targets_key][masks_key]` while keeping the
    masked index map available for index-aware losses. The pure-JAX `expand_target_index_map` maps `-1` and out-of-range
    indices to all-`False` masks. `upsample_logits_to_canvas` accepts only floating 3D or 4D logits and a static pair of
    positive `int`s as `canvas_size`, returning input already at the canvas shape unchanged and otherwise calling
    `jax.image.resize`.

#### 6.2 Acoustic (`xylax.acoustic.host` & `xylax.acoustic.device`)

- **Host decoding, resampling, segmentation, `eval_views` & pure-NumPy corruptions:**
  - Hugging Face audio loads through the modality-neutral `hf:` URI or `xylax.sources.from_hf`
    ([`02-sources.md`](./02-sources.md)), which casts every decodable media feature to `decode=False` (zero
    `torch`/`torchcodec`), so bytes and paths decode through `AudioDecoder` inside the host plan. The pre-2.0
    `hf_audio:` and `local_audio:` prefixes are removed; local audio enters through the `xylax.sources` builders.
  - `AudioDecoder` (scoped to [`src/xylax/acoustic/host/decoding.py`](../../src/xylax/acoustic/host/decoding.py)) takes
    the format from `format_hint` (which overrides a file's suffix) and sniffs container magic bytes on every byte
    payload, but on a file only when that format is missing or outside `SOUNDFILE_EXTENSIONS`. Input whose format or
    sniffed magic is in `AV_EXTENSIONS` (`.mp4`, `.m4a`, `.aac`, `.webm`, `.opus`, `.mkv`, `.mka`, `.wma`, `.mov`) goes
    straight to optional `av` (`[acoustic-ffmpeg]`; `ValueError` when `allow_ffmpeg=False`, `ImportError` when `av` is
    not installed); everything else goes through GIL-releasing `soundfile` (`libsndfile`), falling back to `av` on a
    `libsndfile` decode error or on a time window `libsndfile` cannot seek when `allow_ffmpeg=True`, and raising
    `ValueError` when that fallback is disabled or `av` is not installed. It enforces a 256 MiB / 67,108,864-sample
    decoded audio budget (`MAX_DECODED_AUDIO_SAMPLES` `float32` samples, the 256 MiB `MAX_DECODED_AUDIO_BYTES` expressed
    in samples; only the sample count is compared) by raising `ValueError` instead of truncating, at the container
    header when it declares a frame count or duration, over the running total of bounded chunk reads, on the element
    count of already-decoded array payloads, and, for a windowed decode (`AudioDecoder.decode_window`, used when a
    record carries `start_time` / `end_time`; [`02-sources.md`](./02-sources.md)), on the requested window span, which
    alone counts against the budget (a windowed PyAV decode also discards at most `MAX_DECODED_AUDIO_SAMPLES` pre-roll
    samples). Callers may lower the budget through `max_samples` on `AudioDecoder`, `DecodeAudioTransform`,
    `PreprocessWaveformTransform`, `AdaptAcousticRecordTransform`, the `decode_audio_*` / `decode_wav_*` helpers, and
    `from_dcase2025`, never raise it. `AudioPreset` builds its `PreprocessWaveformTransform` through `from_config`,
    which forwards neither `max_samples` nor `allow_ffmpeg` (`AudioPreprocessConfig` has no such fields), so preset
    pipelines decode at the default budget with ffmpeg allowed; a lower budget needs a hand-built transform.
    `AudioPreset.backend_versions()` reports installed `"soundfile"`, `"soxr"`, and `"av"` through import-free
    `importlib.metadata`.
  - `PreprocessWaveformTransform` (in `HostStage.preprocess`) decodes only the record's `[start_time, end_time)` window
    (or slices it from an already-decoded waveform), then resamples every channel with `resampler="soxr"`
    (GIL-releasing; TF resampler removed) or `"identity"` (`ResamplerMode`; `ValueError` unless the input is already at
    the target rate) at fixed `soxr` quality `"HQ"` (the standalone `resample_waveform`, `resample_sample`, and
    `ResampleAudioTransform` take the `ResampleQuality` alias `"QQ"`, `"LQ"`, `"MQ"`, `"HQ"`, `"VHQ"`, default `"HQ"`,
    validated eagerly with `ValueError`), then selects channels (all 7 strategies in
    [`src/xylax/acoustic/host/channel.py`](../../src/xylax/acoustic/host/channel.py): `mono_mean`, `mono_mix`,
    `mono_left`, `mono_right`, `first`, `index`, `keep`; `AudioPreset` exposes only `mono_mean`, `mono_left`,
    `mono_right`, and `keep` through `AudioPreprocessConfig.channel_strategy`, so `mono_mix`, `first`, and `index` with
    `channel_index` are reachable only through a hand-built `PreprocessWaveformTransform`,
    `PreprocessWaveformTransform.from_config` or `make_preprocessing` over a mapping or attribute object, or
    `ChannelSelectTransform`), and then conditions the waveform (`remove_dc_offset`, `normalize_waveform`,
    `clip_value`), recording `original_sample_rate`, `original_duration`, `num_channels`, `channel_strategy`,
    `duration`, the window bounds, and `path` / `filename` in the record metadata.
  - `HostStage.augment` runs variable-length waveform augmentations (the 12 `WaveformAugmentName` values, built by
    `build_waveform_augment_transforms` from `train_augment["waveform"]`, else from matching top-level `train_augment`
    keys) **before** `SegmentWaveformTransform`. Segmentation targets `segment.clip_duration * target_sample_rate` on
    non-AST presets unless the effective segment mode is `"full"` (`duration_policy="keep_1s"`, or
    `train_mode`/`eval_mode` `"full"` with `duration_policy="none"`), which passes the waveform through at native length
    with a dynamic host time dimension, as in the four `keep_1s` presets `dcase2025_task1_ced_16k_1s`,
    `dcase2025_task1_efficientat_32k_1s`, `dcase2025_task1_dymn_32k_1s`, and `dcase2025_task1_passt_32k_1s`. Every
    segment mode zero-pads short clips and views below the minimum center-reflect STFT length `n_fft // 2 + 1` so the
    device pads with reflection, raising the static host `T` of fixed-length modes to
    `max(target_samples, n_fft // 2 + 1)`; because `efficientat_logmel` drops one sample for its `0.97` pre-emphasis, a
    waveform of exactly that length reaches the pad with `n_fft // 2` samples and
    [`reflect_or_constant_pad`](../../src/xylax/acoustic/device/frontends/stft.py) pads it with zeros instead, as it
    does for any input with `T <= n_fft // 2`. `AudioPreset.input_duration` is consulted only for AST buffer sizing and
    `expected_audio_static_shape`. The host emits `float32` waveforms `[B, T, C]` (static `T` except on non-AST presets
    whose effective segment mode is `"full"`; `C = 1` unless `channel_strategy == "keep"`, which leaves `C` dynamic)
    plus `waveform_length: int32[B]`, `sample_rate: int32[B]`, and `duration: float32[B]`. When the time axis is
    dynamic, `device_schema` also declares the frontend output time axis as `None` unless `AudioPreset.static_shape` is
    set (which it copies verbatim), while `expected_audio_static_shape` still returns `static_shape` when set, else the
    nominal shape for a clip of exactly `input_duration` (else `segment.clip_duration`) seconds, e.g. `(101, 64)` for
    `dcase2025_task1_ced_16k_1s`, whose compiled `features` spec is `(None, None, 64)`; with `duration_policy="none"`
    and `eval_mode="multi_crop"` it prepends the `num_views` view axis to either shape, and it raises `ValueError` for
    `duration_policy="sliding_windows"` or, with `duration_policy="none"`, `eval_mode="sliding"`. For AST presets, host
    framing sizes the static waveform buffer to cover the full sample span of `target_length` Kaldi frames (clamping
    `waveform_length` to the buffer length), ensuring all `target_length` fbank frames survive H2D intact without
    truncating AudioSet, ESC-50, or SpeechCommands spectrograms.
  - **`eval_views` parity:** `multi_crop` runs per-sample inside `host_augment` emitting rank-4 `[B, V, T, C]` (plus
    runtime `"view_metadata"`; preserving v1.7's `[B, V, ...]` per-clip grouping with each device op mapping over `V`
    itself, and device augmentations and batch mixers omitted under `has_view_axis`; zero startup scan). Matching v1.7's
    contract, `AudioPreset.compile` rejects sliding segmentation with `ValueError` in static batched `PipelineBundle`s
    whenever it is effective (`duration_policy="sliding_windows"` in either mode, or `duration_policy="none"` with
    `train_mode="sliding"` in train or `eval_mode="sliding"` in eval) (deferring manifest-indexed pre-shard window
    expansion to `Future Improvements`), while exposed at host level via `generate_eval_views`, `segment_waveform`,
    `make_eval_views(..., allow_sliding=True)`, and `SegmentWaveformTransform(..., allow_sliding=True)`. `AudioPreset`
    also exposes `augment_eval: bool = False`.
  - **Pure-NumPy audio corruptions (`waveform` vs. `spectrogram`):** All **18** built-in per-sample audio corruption
    operators (`identity`, `codec_compression`, `resampling_degradation`, `device_ir`, `clipping`,
    `dynamic_range_compression`, `low_pass`, `high_pass`, `band_pass`, `equalization_tilt`, `additive_white_noise`,
    `additive_pink_noise`, `additive_brown_noise`, `background_noise`, `reverb_rir`, `time_stretch`, `pitch_shift`,
    `packet_dropout_gaps`) live once in pure NumPy inside
    [`xylax.acoustic.host.corruptions`](../../src/xylax/acoustic/host/corruptions/__init__.py) (zero `scipy`, zero JAX
    duplication). Except the parameter-free `identity`, each reads 5-level severity tables defined as module constants
    in its operator module; version `2.0.0` outputs are fixed by these tables, by in-module constants, and by per-call
    `config` overrides (`levels`, `intermediate_sample_rate`, `ir`, `background`, `rir`, `max_ir_samples`,
    `reference_hz` (default `1000`), `factor`, `semitones`, `probability`, `gap_ms`, and `sample_rate`, which defaults
    to `32000` for direct callers; `max_ir_samples` defaults to `4096`). `codec_compression` round-trips μ-law and clips
    its input and output to `[-1, 1]` in either domain, `low_pass` / `high_pass` / `band_pass` are brick-wall rFFT
    masks, white, pink, and brown noise are unit-RMS and mixed at the table SNR over the clip's global power, and
    `packet_dropout_gaps` always drops at least one gap.
    `register_audio_corruption(name, *, version="2.0.0", uses_randomness=True, max_input_rank=2)` (`max_input_rank` a
    positive `int`, or `None` accepting any per-example rank; `ValueError` otherwise) registers under
    `f"{name}@{version}"` in `ACOUSTIC_CORRUPTION_REGISTRY`, requires non-empty names without `"@"` and `X.Y.Z`
    versions, raises `ValueError` on a duplicate `name@version`, and attaches the unversioned alias `name` only to the
    first registered version of a name. The package exports `DEFAULT_AUDIO_CORRUPTION_VERSION = "2.0.0"`,
    `list_audio_corruption_versions`, `resolve_audio_corruption_version`, `corruption_uses_randomness`, and
    `corruption_max_input_rank`; unversioned lookups (these and `get_audio_corruption`) resolve to `"2.0.0"` when
    registered, else to the only registered version, and raise `ValueError` when several versions exist without
    `"2.0.0"`. The built-ins register as an import side effect of `xylax.acoustic.host.corruptions`, and six of them use
    randomness: `additive_white_noise`, `additive_pink_noise`, `additive_brown_noise`, `background_noise`, `reverb_rir`,
    and `packet_dropout_gaps`.
    `AudioCorruptionTransform(name, severity, domain="waveform", input_key=None, config=None, salt=0, version=None)`
    pins `version` to the registered one and resolves the registry entry at construction, so pickled copies run in
    spawned workers that lack the registration (the registered function must still pickle by reference); it validates
    `severity` as an integer `1..5` (`int`, `np.integer`, or a 0-d integer array; `bool`, floats such as `3.0`, strings,
    and other arrays raise `ValueError`, in `apply_audio_corruption` and `create_audio_corruption_datasets` too) and
    defaults `input_key` to `"waveform"` or `"features"` by domain. A stochastic operator requires the record-addressed
    rng (`ValueError` otherwise), from which the transform draws two `rng.integers(0, 2**31 - 1)` seed words `w0, w1`
    and seeds the operator with `(w0, w1, (stable_int64_hash(f"{name}@{version}") + salt) % (2**31 - 1))`, mirroring
    `VisionCorruptionTransform`, so different corruptions of one record draw independent noise; deterministic operators
    receive the seed `(0, 0)`. A rank-3 `[V, T, C]` waveform is corrupted per view with the view index appended to the
    seed. The waveform domain requires `sample_rate` and fills the operator's `config["sample_rate"]` from it unless
    already set; the spectrogram domain does not, so the Hz-based operators (`resampling_degradation`, the four filters,
    synthetic `reverb_rir`, and `packet_dropout_gaps`) fall back to `32000` there unless `config` sets it, as v1.7.0
    does. The transform writes `metadata` keys `corruption`, `corruption_version`, `severity` (`np.int32`), and
    `corruption_domain`, whereas `view_descriptor()` records the version under `"version"`.
    `apply_audio_corruption(audio_or_features, corruption, severity, seed=None, config=None, *, version=None)` validates
    `severity`, treats `seed=None` as `(0, 0)`, and returns contiguous `float32`. The evaluation/benchmark builder
    `create_audio_corruption_datasets` (validating optional `corruption_versions`, defaulting to `"2.0.0"`) lives
    outside `host/` at [`src/xylax/acoustic/corruptions.py`](../../src/xylax/acoustic/corruptions.py) alongside
    `CorruptedAudioSpec` (whose `corruption_domain: AudioDomain = "waveform"` (`"waveform"` or `"spectrogram"`) raises
    `ValueError` for `"spectrogram"`, pointing callers at the builder) and `CorruptedSpectrogramSpec` (both carrying
    `corruption_version`; `CorruptedSpectrogramSpec.compile` accepts only `mode="eval"` and `start_cutpoint` `None` or
    `"host_ready"`, raising `ValueError` for any other cutpoint). `create_audio_corruption_datasets` wraps the spec in
    `CorruptedAudioSpec` for `corruption_domain="waveform"`, which prepends the corruption before `host.augment` (and
    the builder rejects `cache_dir`); at `start_cutpoint="host_ready"` or `"device_frontend"` the base host stage is
    returned unchanged, because the corruption already ran upstream of the cached rows. With
    `corruption_domain="spectrogram"`, the builder requires `loader_options.mode == "eval"`,
    `topology.process_count == 1`, and exactly one of `cache` or `cache_dir` (each `ValueError` otherwise), rejects
    `raw_waveform` frontends and resolves `output_key` as `spec.output_key or default_output_key(spec.frontend)` for an
    `AudioPreset` (else `"features"` for any other `PipelineSpec`), materializes the full deterministic eval
    `DeviceStage` once via [`src/xylax/jax/etl.py`](../../src/xylax/jax/etl.py) into a caller-supplied
    `cache: CachePolicy` restricted to `cutpoint="auto"` (`ValueError` otherwise), or else into a quota-bounded
    `CachePolicy` it builds at `<cache_dir>/spectrogram_base` with a 32 GiB / 1,000,000-example default quota (never
    unmanaged temporary files, matching v1 post-postprocess semantics; the builder creates no directory, so `cache_dir`,
    or a caller `cache` path's parent, must already exist, else `CacheError("invalid_path")`), applies host NumPy
    `apply_audio_corruption` via `CorruptedSpectrogramSpec` to that resolved `output_key` (e.g., `"inputs"` for
    `dcase2025_task1_native_44k_1s` or `"features"` otherwise), and attaches an empty `DeviceStage(())` to each returned
    `PipelineBundle`—zero `jax.pure_callback`. Each example's `output_key` array reaches the operator in its compiled
    layout (with a leading view axis under eval `multi_crop`): `identity`, `clipping`, `dynamic_range_compression`,
    `codec_compression`, and `additive_white_noise` register `max_input_rank=None` and act on any shape, while the other
    13 register the default `2`, accept only `[T]` or `[T, C]` (axis 0 is treated as time, which is the frequency axis
    under `bft`), and raise `ValueError` for examples of rank 3 or more (`bcft` and `btfc` layouts, or `btf`/`bft` with
    a view axis). `create_audio_corruption_datasets` (before materializing the base cache) and
    `CorruptedSpectrogramSpec.compile` therefore compare each operator's `corruption_max_input_rank` with the
    per-example rank of the compiled eval `device_schema.fields[output_key]` and raise `ValueError` on a mismatch or
    when that field is absent or not an `ArraySpec`.
  - [`src/xylax/acoustic/host/sources/dcase2025.py`](../../src/xylax/acoustic/host/sources/dcase2025.py) keeps DCASE
    2025 record sources, manifest parsers, `SplitLeakageError`, and `assert_stats_allowed` strictly JAX-free, while
    [`src/xylax/acoustic/dcase2025.py`](../../src/xylax/acoustic/dcase2025.py) outside `host/` re-exports those symbols
    (alongside `DCASE2025Task1Adapter`, `dcase2025_task1_adapter`, and the
    `from_dcase2025(root, *, split, manifest=None, ...)` builder) and exposes
    `make_source_dataset(source, split="dev_train_25", ...)` and `make_target_dataset(source, split="dev_test", ...)`,
    which take the dataset directory (read by that builder) or a `RecordSource` reporting exactly `split`, and load it
    via [`xylax.jax.loader.load`](../../src/xylax/jax/loader.py) (preserving all v1.7.0 source/target split-safety rules
    and error types unchanged).
  - [`src/xylax/acoustic/configs.py`](../../src/xylax/acoustic/configs.py) serializes every config field into `hash()`
    and `preset_hash()`, so removing a field changes preset hashes: removing
    `AudioPreprocessConfig.cache_after_resample` would change the preset hashes of all 27 built-in acoustic presets and
    removing `STFTConfig.periodic` those of the 26 with an STFT config (the v2 `hash()` and `preset_hash()` values are
    pinned in [`tests/acoustic/test_model_presets.py`](../../tests/acoustic/test_model_presets.py); every v2 `hash()`
    differs from its v1.7.0 value). Each retained fixed-value field raises `ValueError` when set otherwise:
    `cache_after_resample: bool = True`, the `AudioPreprocessConfig.dtype` (`"float32"`) and `waveform_range`
    (`"[-1,1]"`) markers, the `LabelTransformConfig` fields `num_frames`, `frame_hop_seconds`, `hop_length`, and
    `sample_rate` (must stay `None`, because event lists are not rasterized and `event_frames` labels arrive as dense
    `[T_frames, C]` arrays), `AudioPreset.eval_views` (must stay empty; evaluation views come from
    `segment.eval_mode="multi_crop"`), and `SegmentStrategyConfig.drop_short` and `min_duration` (must stay `False` /
    `None`, since dataset-level filtering is not implemented). `LabelTransformConfig.class_names` (any tuple or `None`;
    the DCASE presets set it) is hashed but read by no transform, and `STFTConfig.periodic: bool | None = None` is
    retained without raising (a non-`None` value is copied into `window_periodic` and `periodic` reset to `None`).
    `AudioPreprocessConfig.normalize_waveform` retains `"lufs"` in config validation, but `PreprocessWaveformTransform`
    rejects it with `ValueError` at construction (so `AudioPreset.compile()` fails before any record is read), as does
    each call of the functional `normalize_waveform`.
- **Device ordered `DeviceOp` acoustic pipelines & golden-certified frontends:**
  - Static STFT windows (all 4 windows: `hann`, `hamming`, `povey`, `rectangular`), all 5 mel filterbanks
    (`kaldi_compatible`, `slaney`, `htk`, `torchaudio`, `efficientat_kaldi`), the MFCC DCT-II basis, and the AST mel
    banks are constructed in `np.float64` on host before casting to `float32`, built on first use by module-level
    `@lru_cache(maxsize=64)` NumPy helpers in
    [`xylax.acoustic.device.frontends`](../../src/xylax/acoustic/device/frontends/__init__.py), and wrapped with
    `jnp.asarray` on each call, so they become XLA constants when the `DeviceStage` is traced under `jax.jit`. They are
    consumed by `AcousticFrontendOp`, which dispatches through `DEVICE_FRONTENDS`, and by `EfficientATLogMelOp` in
    [`src/xylax/acoustic/device/compat/efficientat.py`](../../src/xylax/acoustic/device/compat/efficientat.py), which
    applies `preemphasis=0.97` and `frame_length=n_fft`; the `efficientat_kaldi` filterbank zero-pads its Nyquist bin,
    and the static schema and `expected_audio_static_shape` count `max(num_samples - 1, 0)` samples when deriving
    `efficientat_logmel` frame counts.
  - Because `DeviceStage` is an ordered tuple of typed `DeviceOp`s, pre-STFT `WavMix` (updating `waveform_length` to the
    maximum of the two mixed clip lengths) and AST `ASTMixWaveformsOp` / `ast_mix_waveforms` (subtracting each clip's
    *own* valid-span mean (the whole buffer when the batch has no `waveform_length`, and always for an explicit
    `AST_MIX_WAVEFORM` partner) before aligning/masking the centered partner to the primary clip's valid
    `waveform_length`, mixing, and finally zero-meaning over that span) execute *before* nonlinear STFT/fbank and
    automatically reject `device_frontend` caching via `is_stochastic` prefix checks.
  - Non-AST pipelines compiled by [`build_acoustic_device_stage`](../../src/xylax/acoustic/device/pipelines.py) execute
    in order: optional pre-STFT `WavMix` -> frontend emitting canonical rank-4 `[B, T_frames, F, C]` (`"btfc"`) or
    rank-3 `[B, T, C]` (`"btc"` for `raw_waveform`) at `cutpoint="device_frontend"` -> `FeatureNormalizationOp` (when
    `frontend.norm.kind != "none"`) -> per-sample spectrogram augmentations (`SpecAugment`, plus `FrequencyMaskOp`,
    `TimeMaskOp`, `SpectrogramTimeRollOp`, `MelBinShiftOp`, `TimeFrequencyErasingOp`, `RandomEQOp` in
    [`src/xylax/acoustic/device/augment/spectrogram.py`](../../src/xylax/acoustic/device/augment/spectrogram.py)) ->
    `ConvertAudioLayoutOp` (layout permutation + `output_key` remapping;
    [`layouts.py`](../../src/xylax/acoustic/device/layouts.py) also provides `PadOrCropTimeOp`) -> `Patchout` ->
    post-frontend batch mixers (`AudioMixup`, `AudioCutMix`, `BatchMixStyle`, promoting
    `"mixstyle"`/`"frequency_mixstyle"` and defaulting `keep_max_lambda=True` on `WavMix`/`AudioMixup`/`AudioCutMix`) ->
    optional `CastAudioDtypeOp` (when `dtype != "float32"`) -> optional `PrepareAudioLabelsOp`
    ([`labels.py`](../../src/xylax/acoustic/device/labels.py)). AST compiles `AST*Op` classes in exact sequence:
    optional `ASTMixWaveformsOp` -> `ASTKaldiFbankOp` (computing `waveform_length`-masked DC removal over valid samples
    and zero-masking frames past `waveform_length`'s valid `pad_end=False` frame count to `0.0` instead of `log(eps)`)
    -> `ASTPadOrCropFbankOp` (`cutpoint="device_frontend"`) -> optional `ASTSpecAugmentOp` -> `ASTNormalizeFbankOp` ->
    optional `ASTAddNoiseAndRollOp` -> `ConvertAudioLayoutOp` -> optional `CastAudioDtypeOp` -> optional
    `PrepareAudioLabelsOp`.
  - Augmentations, label mixers, and label smoothing apply when `mode == "train"` or `AudioPreset.augment_eval=True`
    (which also applies the host waveform augmentations in `"eval"` mode), and never with a `multi_crop` eval view axis
    (`AudioPreset.compile` likewise omits the host waveform augmentations under that view axis); only then do `WavMix`,
    the spectrogram augmentations, `Patchout`, the batch mixers, and the AST augmentation ops compile. A `wavmix`,
    `mixup`, or `cutmix_spec` spec with `prob <= 0.0`, or any of them under a `"text"` label transform, compiles no op
    (`BatchMixStyle` still applies). Each compiled label mixer (`WavMix`, `AudioMixup` from `mixup`, `AudioCutMix` from
    `cutmix_spec`, and on the AST chain `ASTMixWaveformsOp`) emits final labels; `label_transform.smoothing` goes to the
    first label mixer the builder appends, and later ones get `0.0` unless their spec sets `label_smoothing`.
    `PrepareAudioLabelsOp` is appended only when a non-`"text"` `label_transform` is set and no label mixer is compiled,
    and smooths only when augmentations apply, so multi-crop eval views get unsmoothed labels even with
    `augment_eval=True`. Non-AST label mixers take `label_mode` from the spec, else
    `label_mode_from_transform(preset.label_transform)` when it is a `LabelMixMode`, else `"single_label"`, and
    `num_classes` from the spec or the label transform.
  - Per-sample spectrogram ops in [`spectrogram.py`](../../src/xylax/acoustic/device/augment/spectrogram.py) default
    `feature_key="features"` and `prob=1.0` and run under `jax.vmap` on unbatched samples: `SpecAugment`
    (`freq_mask_max_width=0`, `time_mask_max_width=0`, `num_freq_masks=1`, `num_time_masks=1`, `fill_value="zero"`),
    `FrequencyMaskOp` / `TimeMaskOp` (`max_width=0`), `SpectrogramTimeRollOp` (`max_shift=0`, optional fixed `shift`),
    `MelBinShiftOp` (`max_bins=0`, optional fixed `shift`, `zero_pad=True`), `TimeFrequencyErasingOp`
    (`max_time_width=None`, `max_freq_width=None`, `None` meaning the full axis), and `RandomEQOp` (`num_bands=1`,
    `min_db=-6.0`, `max_db=6.0`, `min_band_width=1`, `max_band_width=None`). Masks fill with `FillValue` `"zero"` or the
    per-sample `"mean"` / `"min"`; `MelBinShiftOp` rolls the frequency axis and, with `zero_pad`, zeroes the wrapped-in
    bins; `RandomEQOp` applies random-band dB gains in `float32` and casts back to the input dtype. `prob` gates each
    sample with its own draw (`prob >= 1.0` always applies, `prob <= 0.0` returns the input), and `is_stochastic` is
    `prob > 0.0` on these ops and on the batch mixers. Sample layouts are `SpectrogramLayout` (`"tf"`, `"ft"`, `"tfc"`,
    `"cft"`; `None` resolves rank 2 to `"tf"` and rank 3 to `"tfc"`), and the batch mixers take `BatchSpectrogramLayout`
    (those four plus `"btf"`, `"bft"`, `"btfc"`, `"bcft"`; `None` resolves rank 2, 3, and 4 to `"tf"`, `"btf"`, and
    `"btfc"`). Rows with `padding_mask == False` keep their input values. `xylax.jax.prng.resolve_sample_keys` splits a
    scalar typed key or a raw `(2,)` key into `B` keys, uses a typed `Key[B]` or raw `(B, 2)` key array as is, and
    raises `ValueError` for any other shape.
  - [`Patchout`](../../src/xylax/acoustic/device/augment/patchout.py) (`structured_frequency=0`, `structured_time=0`,
    `unstructured=0`, `feature_key="features"`, `layout=None`, `debug=False`) drops `min(count, size)` randomly chosen
    frequency rows and then time slices per sample, keeping the rest in order, so each sample has the static shape
    `[T - n_t, F - n_f, ...]` in its layout; `unstructured > 0` then flattens the remaining time-frequency grid into
    tokens and drops `unstructured` of them, giving `[N]` for rank-2 samples and channel-last `[N, C]` for rank-3
    samples. Rows with `padding_mask == False` keep their leading indices instead of a random subset and record `-1`
    dropped indices. `debug=True` stores the dropped indices under `metadata["patchout"]` (`structured_frequency`,
    `structured_time`, `unstructured`). `passt_patchout` takes the counts as `structured_frequency` / `structured_time`
    / `unstructured` or the aliases `n_freq_patches` / `n_time_patches` / `n_patches` (which win when both are given, as
    in the builder) and returns `(patched, dropped)` when `debug=True`. `Patchout.is_stochastic` is the constant field
    `True`, even when every count is `0`. The `AudioPreset` device schema reports the device output's time and frequency
    dimensions as `None` whenever Patchout is added, with the token shape `[N]` / `[N, C]` when `unstructured > 0`.
  - Batch mixers in [`batch.py`](../../src/xylax/acoustic/device/augment/batch.py) default `prob=1.0`,
    `mixing_scope="per_device"`, and `data_shards=1`; the label mixers also default `label_mode="single_label"`,
    `num_classes=None`, `label_smoothing=0.0`, `bce_target=False`, `keep_max_lambda=True`, and `label_key="label"`.
    `WavMix` (`alpha=0.8`, `input_key="waveform"`, `waveform_length_key="waveform_length"`) accepts `[B, T]` or
    `[B, T, C]` (else `ValueError`); `AudioMixup` (`alpha=0.8`), `AudioCutMix` (`alpha=1.0`, `axes="time_frequency"`),
    and `BatchMixStyle` (`alpha=0.1`, `mix="global"`, `eps=1e-6`) default `input_key="features"`. `prob <= 0.0` returns
    the batch untouched, labels included. Otherwise, within each shard of `apply_scoped_batch_mix`, one uniform draw
    against `prob` decides whether the whole shard mixes, and the label mixers prepare dense `float32` targets
    (smoothing only in `"single_label"` mode) even when it does not; padded rows get zero targets when the labels were
    sparse class indices and otherwise keep their raw values. `AudioCutMix` replaces a partner box along `axes`
    (`"time"`, `"frequency"`, or both for `"time_frequency"`) sized from `lam` and blends labels by the unreplaced area;
    with `label_mode="event_frames"` it requires `[B, T_frames, C]` labels whose `T_frames` matches the spectrogram time
    bins (`ValueError` otherwise) and, when `axes="time"`, splices the partner's frame labels inside the cut instead.
    `BatchMixStyle` re-standardizes each sample (mean and `sqrt(var + eps)`) with `lam`-mixed partner statistics over
    `(T, F, C)` (`mix="global"`), `(T, C)` (`"frequency"`), or `(T, F)` (`"channel"`), leaves labels untouched, and
    returns a shard of `<= 1` rows unchanged. The functional wrappers default to `mixing_scope="global"`; `audio_wavmix`
    raises `ValueError` unless `input_kind="waveform"`, `audio_cutmix_spec` and `audio_batch_mixstyle` unless
    `input_kind="spectrogram"`, and `mixstyle` / `frequency_mixstyle` expose no `mixing_scope` or `data_shards`, so they
    always mix globally.
  - `build_acoustic_device_stage(preset, *, mode="train", start_cutpoint=None, mixing_scope="per_device", data_shards=1)`
    reads a duck-typed preset (mapping or attributes) and raises `ValueError` for a `mode` outside `PipelineMode`, a
    `start_cutpoint` other than `None`, `"host_preprocessed"`, `"host_ready"`, or `"device_frontend"`, a `mixing_scope`
    outside `MixingScope`, a non-positive or non-`int` `data_shards`, a missing `preset.frontend`, or sliding
    segmentation that is effective in `mode` (the same rule as `AudioPreset.compile`); only `"device_frontend"` trims
    the stage (`suffix_after("device_frontend")`). The non-AST branch defaults `layout` / `output_key` to `"bt"` /
    `"waveform"` for `raw_waveform` and `"btf"` / `"features"` otherwise, selects `EfficientATLogMelOp` when
    `frontend.name == "efficientat_logmel"` (else `AcousticFrontendOp`), and raises `ValueError` for spectrogram specs
    (including `Patchout`) on `raw_waveform` in every mode, and, when augmentations apply, for `cutmix_spec` (at any
    `prob`, unless the label transform mode is `"text"`, which skips it), `batch_mixstyle`, or `frequency_mixstyle` on
    `raw_waveform` and for unknown spectrogram or batch spec names. Specs come from duck-typed
    `preset.spectrogram_augmentations` / `preset.batch_augmentations` (`AudioPreset` has neither), else
    `train_augment["spectrogram"]` / `train_augment["batch"]`, else the top-level `train_augment` keys naming a
    spectrogram op (`spec_augment`, `specaugment`, `frequency_mask`, `time_mask`, `spectrogram_time_roll`,
    `mel_bin_shift`, `time_frequency_erasing`, `random_eq`, `patchout`, `passt_patchout`) or a batch op (`wavmix`,
    `mixup`, `cutmix`, `cutmix_spec`, `batch_mixstyle`, `mixstyle`, `frequency_mixstyle`); each may be `None` / `False`
    (no spec), a name, a spec mapping with `"name"`, a name-keyed mapping (skipping `None` / `False` values, `True`
    meaning defaults, merging a mapping or dataclass value, and storing any other value under `"config"`), or a sequence
    of these (`TypeError` otherwise); a nested `"config"` dataclass or mapping is expanded and overlaid by the spec's
    non-`None` top-level keys. `patchout` maps to `passt_patchout`, `cutmix` to `cutmix_spec`, and batch-level
    `mixstyle` to `batch_mixstyle`; a spectrogram-level `mixstyle` / `frequency_mixstyle` is promoted to
    `batch_mixstyle` with `mix` defaulting to `"global"` / `"frequency"`, specs named `"none"` are dropped, and
    `spec_augment` accepts `freqm` / `timem` for `freq_mask_max_width` / `time_mask_max_width`.
  - Builder spec values default to the op defaults above, except that `input_key` defaults to the resolved `output_key`
    for post-frontend mixers and `AudioCutMix` / `BatchMixStyle` `layout` defaults to the preset's resolved `layout`
    (the ops' rank-based inference would read a `bcft` batch as `btfc`), and `Patchout` defaults `feature_key` to the
    resolved `output_key` and `layout` to the per-sample form of the preset layout. Every other spectrogram augmentation
    runs on the canonical `"features"` tensor in `tfc` form before `ConvertAudioLayoutOp`, so
    `build_acoustic_device_stage` raises `ValueError`, in every mode, when such a spec sets a `layout` other than
    `"tfc"` or `None` or a `feature_key` other than `"features"`.
  - The AST branch takes its options only from `preset.metadata["ast"]` updated by `train_augment["ast"]`:
    `target_length` (else the time dimension of `static_shape` for layout `btf`, `bft`, `bcft`, or `btfc`, else
    `ValueError`), `mean` (default `-4.2677393`), `std` (default `4.5689974`), and, when augmentations apply, `freqm` /
    `timem` (an `ASTSpecAugmentOp` when either is positive), `noise` (`ASTAddNoiseAndRollOp` when true), and `mixup` (an
    `ASTMixWaveformsOp` with `alpha=10.0` when positive and the label mode is not `"text"`, falling back to
    `label_mode="multi_label"` when the label transform yields no `LabelMixMode`). `build_acoustic_device_stage` raises
    `ValueError` in every mode when an AST preset carries generic spectrogram or batch augmentation specs.
  - All five golden-certified frontend families (`AST`, `EfficientAT/DyMN`, `PaSST`, `CED HF`, `PANNs Cnn14`) plus
    `Mel`, `LogMel`, `MFCC`, `PCEN` (`jax.lax.scan`), and `Kaldi fbank` run every spectrum-by-mel and DCT matmul at
    `precision=jax.lax.Precision.HIGHEST`; `STFT` is a `jnp.fft.rfft` with no matmul. Modality-neutral
    [`xylax.jax.stats.compute_feature_stats(bundle, *, feature_key, axes, groupby=None, cutpoint=None)`](../../src/xylax/jax/stats.py)
    requires `bundle.mode == "eval"` and `bundle.topology.process_count == 1` (failing fast with `ValueError` otherwise
    so `HostStage` and `DeviceStage` are deterministic and `drop_remainder=False` retains tail examples), drives
    `HostStage` and the `DeviceStage` prefix through `cutpoint` (the full eval `DeviceStage` when `cutpoint=None`) via
    [`xylax.jax.etl.iter_valid_device_batches`](../../src/xylax/jax/etl.py), with named axes resolving across rank-4
    `[B, T, F, C]` spectrograms and the rank-3 `[B, T, C]` `raw_waveform` output at `cutpoint="device_frontend"`, joins
    string `groupby` keys (grouping by the bare metadata value for a string or one-element sequence and by a tuple of
    values for a longer sequence, with `bytes` decoded to `str` and list or array values converted to nested tuples) in
    the main process via `get_record_metadata`, and feeds [`xylax.core.stats`](../../src/xylax/core/stats.py)'s
    pure-NumPy `np.float64` Welford/Chan consumer (returning `np.float32` `mean`/`std` dicts).
    [`xylax.acoustic.stats.compute_feature_stats(bundle, *, feature_key="features", axes=("time",), groupby="device", cutpoint="device_frontend", allow_override=False)`](../../src/xylax/acoustic/stats.py)
    is a split-guarded wrapper (accepting `axes: Sequence[str | int] = ("time",)` and defaulting
    `feature_key="features"` because every acoustic frontend emits `"features"` at `cutpoint="device_frontend"` before
    final `output_key` layout remapping) that enforces `assert_stats_allowed(split, allow_override=allow_override)`
    before delegating on every recorded split that is a known DCASE split, on every recorded split when any recorded
    source name contains `"dcase2025"` or a DCASE node is found, and on the splits of `DCASE2025RecordSource` nodes in
    the live source graph and of `kind == "dcase2025_task1"` nodes in the recorded `source.descriptors` (which covers
    cached `ArrowRecordStore` bundles). [`src/xylax/acoustic/evals.py`](../../src/xylax/acoustic/evals.py) adds the
    DCASE metrics `macro_classwise_accuracy`, `per_device_accuracy`, `per_scene_accuracy`, and `confusion_matrix`.

### 7. Storage Format ([`xylax.core._storage`](../../src/xylax/core/_storage.py)), Inventory vs. Cache Boundary & Numerical Similarity Contract

- **Inventory vs. Cache conceptual boundary:**
  - `AdmittedInventory` (`admit_inventory`, `xylax.inventory.v1`) is an **immutable, standalone source-of-truth dataset
    snapshot** that validates expected SHA-256 asset digests, preserves stable `record_id` provenance after original
    upstream archives are removed, runs post-decode/post-validation
    `selection: InventoryFilter | Sequence[InventoryFilter] | None = None`, and emits **declared filter reporting** in
    `report.json` (while `load` and `load_replay_epoch` raise `ValueError` on `pre_filter` for admitted inventories, and
    `load_inventory` omits the `pre_filter` parameter so passing it raises `TypeError`).
  - `CachePolicy` (`xylax.cache.v1`) is an **ephemeral, stage-keyed acceleration cache** on local SSD that skips
    repeated decode/resample/frontend work and is keyed by an upstream fingerprint: when upstream inputs or stages
    change, opening the existing cache raises `CacheError(code="incompatible")` and it must be removed or relocated
    before rebuilding.
- **Arrow IPC schema ([`src/xylax/core/_storage.py`](../../src/xylax/core/_storage.py)):**
  - Defines a single uncompressed Arrow IPC layout (optional LZ4/Zstd compression is deferred to `Future Improvements`),
    written by `ArrowRecordWriter` and read by `ArrowRecordStore` (a `RecordSource` with columnar metadata, provenance,
    description, and record-key hooks); storage failures raise `StorageError` with a machine-readable `.code` (plus
    `.message`, `.path`, and `.details`). Scalar/metadata columns live in a separated `metadata.arrow` file, enabling
    fast vectorized PyArrow `pre_filter` scans and main-process `get_record_metadata(idx)` joins for `groupby`,
    `MetadataSidecar`, and `iter_host(metadata_mode="full")` on cache hits, while variable-shape ndarrays (`image`,
    `mask`, `waveform`) live in binary `records.arrow` with dtypes and nested PyTree key paths in `manifest.json`,
    opened via memory-mapped Arrow IPC for zero-copy $O(1)$ reads (`mmap: bool = True` may be set to `False` on network
    filesystems).
  - In-place mutation of `records.arrow` is forbidden: builds write to a sibling temp directory under non-blocking
    `filelock` and publish via atomic `os.replace` (swapping out an existing path through a backup rename with rollback
    on failure), preserving open POSIX mmap inodes. `CachePolicy` builders check for a compatible cache again under the
    build lock, returning it or raising `CacheError`, so they never replace an existing cache. Verification runs once in
    the **main process** before spawning workers (workers skip re-hashing on lazy `mmap` open): `open_inventory`
    (default `verify_sha256=True`, which also binds `report.json` to the manifest `fingerprint`; the `report.json`
    snapshot digests, a non-empty manifest `fingerprint` (else `"invalid_snapshot"`), and `metadata.arrow` `example_id`
    ordering are checked regardless of `verify_sha256`) and `inspect_cache` perform full byte-size + SHA-256
    verification and check every `records.arrow` batch row count, while `CachePolicy` open runs fast manifest,
    byte-size, Arrow magic/footer, schema, and boundary-batch row-count checks without re-hashing payloads; both paths
    require the manifest-derived Arrow schemas and a single `count`-row `metadata.arrow` batch.
  - **Exception attribute contract:** Preserving existing v1 exception attributes, `CacheError` reports machine-readable
    errors on `.code` (`"stochastic_upstream"`, `"incompatible"`, `"quota_exceeded"`, `"concurrent_multihost_build"`,
    `"invalid_cutpoint"`, `"invalid_path"`, `"corrupt"`, and `"unverified_source_provenance"` when a cache is requested
    over an unverified source; a missing cache parent directory raises `"invalid_path"` rather than being created),
    `InventoryLoadError` reports 16 structured codes on `.issue["code"]` (including `"snapshot_exists"` and
    `"snapshot_digest_mismatch"`), and `ReplayError` (a `ValueError`) reports a coarse `.status` with a specific
    `.reason`: `"incompatible_replay"` with `"schema"`, `"state_mismatch"`, or `"state_format"` (malformed state fields,
    digests, or JSON); `"invalid_replay_cursor"` with `"state_format"` (malformed
    `run_seed`/`epoch`/`view`/`total_batches`/`next_batch` or batch position, or a negative `load_replay_epoch` epoch),
    `"batch_position"`, or `"epoch_mismatch"`; and `"unsupported_replay"` with `"stochastic_cache_freeze"`,
    `"streaming_sidecar"`, or `"unverified_source_provenance"`, while `inspect_cache` returns structured state dicts
    (`"missing"`, `"incomplete"`, `"complete"`, or `"corrupt"`).
- **Eager auto-gated stage-typed `CachePolicy` cutpoints & multi-host behavior:**
  - `CachePolicy(path: Path | str, *, cutpoint: CacheCutpoint = "auto", max_bytes: int, max_examples: int, mmap: bool = True, allow_stochastic_freeze: bool = False)`.
    All Arrow IPC caches materialize **eagerly** in canonical `0..N-1` record order prior to shuffled/sharded iteration
    (host cutpoints through Grain workers in [`xylax.core.cache`](../../src/xylax/core/cache.py); `"device_frontend"`
    through the `HostStage` and a host-local `DeviceStage` prefix in [`xylax.jax.etl`](../../src/xylax/jax/etl.py)),
    raising `CacheError(code="quota_exceeded")` if `max_bytes` or `max_examples` is exceeded (and checking quotas on
    cache hits too). [`xylax.core.cache`](../../src/xylax/core/cache.py) also exports `CacheCutpoint`
    (`Literal["auto", "host_preprocessed", "host_ready", "device_frontend"]`), `ResolvedCutpoint`,
    `resolve_cache_cutpoint` (returning `(resolved_cutpoint, froze_stochastic)`), `describe_upstream_host_plan`,
    `compute_cache_fingerprint`, `open_cached_store`, `inspect_cache`, and `materialize_host_cache`.
  - Cache fingerprints hash `"schema": "xylax.cache.v1"`, the `"cutpoint"` when supplied (`load()` passes the resolved
    cutpoint, the acoustic spectrogram-corruption base cache passes `"spectrogram_eval_full"`, and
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
    unsupported); otherwise a `host_augment` containing any `is_stochastic=True` op resolves to `"host_preprocessed"`
    (caching decoded RGB images or resampled waveforms prior to stochastic crops and host augmentations); a
    deterministic host resolves to `"device_frontend"` when the plan declares it and no `is_stochastic=True` device op
    runs at or before the `device_frontend` boundary (every stochastic device op counts when no op carries the
    `device_frontend` tag), else to `"host_ready"` (deterministic vision pipelines, whose plans declare only
    `"host_preprocessed"` and `"host_ready"`, preserving 4× `uint8` compactness, and acoustic pipelines with pre-STFT
    stochastic mixing such as `WavMix` or the AST `ASTMixWaveformsOp`), else to `"host_preprocessed"`. When the required
    cutpoint is not declared, `"auto"` raises `CacheError(code="invalid_cutpoint")`. An explicit cutpoint missing from
    `supported_cutpoints` raises `CacheError(code="invalid_cutpoint")`, and requesting a cutpoint downstream of any
    `is_stochastic=True` op fails fast with `CacheError(code="stochastic_upstream")` unless
    `allow_stochastic_freeze=True`.
  - For `"device_frontend"`, [`src/xylax/jax/etl.py`](../../src/xylax/jax/etl.py) builds the full canonical `0..N-1`
    cache on each host with host-local `jax.jit` over `jax.local_devices()` (eager at `num_workers == 0`), dropping
    padded tail rows and runtime batch keys and merging host/device metadata before writing per-record Arrow IPC.
    `CachePolicy` builds at every cutpoint, `"device_frontend"` included, are scoped to node-local SSD under
    non-blocking `filelock`: on multi-host clusters (`process_count > 1`), hosts reuse an already-materialized shared
    cache directly or build independently on node-local SSD paths, and any lock contention fails fast with
    `CacheError(code="concurrent_multihost_build")`. `compute_feature_stats` and spectrogram-domain corruption ETL
    require `topology.process_count == 1`.
- **Numerical similarity & certification tolerances (v2.0 vs. v1.7.0 & external oracles):**

| Component / Family                                                | Reference Oracle                                                                                                                                                                                       | Verification Contract                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| :---------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 5 acoustic frontend families (23 tests: 17 frontend + 6 policy)   | Unmodified `tests/acoustic/golden/` external oracles                                                                                                                                                   | Pass 23/23 acoustic golden tests (26/26 total golden tests with 3 vision Poisson tests via [`check_report.py`](../../tests/acoustic/golden/check_report.py) `--expected 26`, zero skips) at certified tolerances with `jax.lax.Precision.HIGHEST`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Poisson seamless cloning (3 tests)                                | OpenCV 5 `cv2.seamlessClone` ([`tests/test_golden_poisson.py`](../../tests/test_golden_poisson.py))                                                                                                    | Pass all 3 golden tests at existing tolerance in host `np.float64` (`np.fft`, passing `mask.copy()` because OpenCV 5 mutates masks in-place).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Deterministic cast, scale, channel norm, layout                   | v1.7.0 TensorFlow reference & exact `float64`                                                                                                                                                          | `atol <= 1e-6` (`float32`) vs. v1.7.0 TF for cast, scale, `mean_std`, layout, and 16×16 `per_image`; for 64×64 `per_image`, `atol <= 1e-6` vs. exact `float64` and `atol <= 5e-6` vs. v1.7.0 TF sequential float32 sum (~4.3e-6 TF drift; [`tests/test_v1_numerical_parity.py`](../../tests/test_v1_numerical_parity.py)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Geometry coordinates & Welford accumulation                       | v1.7.0 `float64` reference                                                                                                                                                                             | Exact equality for every eval `sample_dense_geometry` record field and for `center_dense_crop` `crop_box` on the frozen v1.7.0 training record; `atol <= 1e-12` for single-batch, Chan-merged, and per-group `WelfordAccumulator` `float64` internals; `atol <= 1e-6` for the finalized `float32` mean/std of `WelfordAccumulator.finalize()` and `accumulate_batch_stats`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Recorded dense engine (semantic and panoptic families)            | Frozen capture of the pre-target-family code (`tests/fixtures/dense_v2_record_reference.npz`, [`tests/test_dense_numerical_parity.py`](../../tests/test_dense_numerical_parity.py), never regenerated) | Exact equality for sampled and re-centered geometry records (every field but the version-2 label fields `mask_fill_value` and `class_values`, which version 3 drops, and `version` itself), replayed images, masks, validity maps, packed semantic and panoptic targets, restored scores and predictions, and host batches; `atol <= 1e-5` for `float32` device-stage outputs.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Vision resizers, dense replay/restoration, corruptions            | v1.7.0 reference snapshots (Pillow/OpenCV vs. TF)                                                                                                                                                      | `0` `uint8` diff vs. frozen pinned-Pillow bicubic/bilinear `center_crop` and direct-resize references; `PSNR >= 45 dB` for RGB `replay_dense_geometry`; `atol <= 1e-4` (`float32`) for OpenCV `restore_dense_scores` logits vs. v1.7 TF eager `tf.image.resize`; `PSNR >= 35 dB` vs. v1.7.0 and strictly monotonic severity `1..5` curves for the 10 fixture-captured v2.0.0 corruptions (`blur`, `digital`, `gaussian_blur`, `jpeg_compression`, `contrast_reduction`, `brightness_reduction`, `overexposure`, `white_balance_warm`, `white_balance_cool`, `haze`), plus strength-`0` identity and integer-strength `apply_corruption_at` / `apply_corruption` equality for the continuous `overexposure`, `white_balance_warm`, `white_balance_cool`, and `haze`; the other 9 corruptions (`noise`, `weather`, `gaussian_noise`, `low_light`, `shot_noise`, `lens_droplets`, `motion_blur`, `rain`, `sun_glitter`) draw randomness and have no v1.7.0 fixture outputs.                                                                                                                                                                                                                                                                                              |
| Stochastic augmentations (`RA`/`TA`/`Mixup`/DINOv2/`SpecAugment`) | Seeded statistical bounds (no v1.7.0 reference outputs)                                                                                                                                                | RA/TA ([`tests/test_vision_host_auto_augment.py`](../../tests/test_vision_host_auto_augment.py)): the canonical 14-op pool and 5-op spatial subset, `uint8` shape-preserving outputs for every op, level-`0` identity, `Posterize` / `Solarize` bounds on the 31-bin `0..30` scale (4 vs. 6 cleared bits for standard vs. wide `Posterize`), `128` translate fill, `TrivialAugment` vs. `TrivialAugmentWide` translate and posterize bounds, PCG64 determinism and pickling, and 160 seeded draws per `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` whose per-draw mean intensities average within `25` of the input mean and vary with a standard deviation above `2`; no test compares RA/TA outputs or distributions with v1.7.0. Every stochastic op draws from PCG64/JAX Threefry instead of TF Philox (`WavMix`, `AudioMixup`, and `AudioCutMix` draw one λ per row where v1.7.0 `audio_wavmix`, `audio_mixup`, and `audio_cutmix_spec` drew one scalar λ per batch; `SpecAugment` and `spec_augment` are new, while v1.7.0 masked spectrograms only through `frequency_mask`, `time_mask`, and `ast_specaugment`; `photometric_distortion` computes contrast mean on post-crop `source_valid_mask` pixels rather than pre-crop full-image pixels). |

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
  [`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py), which runs inside parallel
  Grain workers at ~0% accelerator step overhead and ~3× v1.7.0 throughput.

### Alternative E: Keep All Per-Sample Image Auto-Augmentation and Photometrics on CPU (`RandAugment` + DINOv2 on CPU)

- **Pros:** Avoids GPU compute overhead for `Equalize` histograms and `GaussianBlur` masking, keeps Pillow image-domain
  semantics, and keeps the JAX device stage minimal (`cast/normalize`, `Mixup`/`CutMix`, `RandomErasing`, acoustic
  frontends).
- **Cons:** Leaves pointwise photometric and DINOv2 blur math on CPU Grain workers (bottlenecking throughput on
  CPU-starved GPU/TPU nodes) and forfeits XLA kernel fusion with post-H2D `uint8 -> float32` scaling and normalization.
- **Reason for Rejection:** Pointwise photometrics and DINOv2 (`9×9` separable `GaussianBlur`) therefore remain fused on
  JAX device, while **pure-Pillow host CPU RA/TA**
  ([`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py)) was permanently locked for
  `RandAugment`/`TrivialAugment`/`TrivialAugmentWide` based on Stage 0 empirical GPU/TPU benchmarks.

### Alternative F: Leaner v2.0 Core MVP Deferring Corruptions, Panoptic, DCASE, and WILDS to v2.1+

- **Pros:** Shorter path to an initial v2.0 release for standard classification and DINOv2 training loops in
  `Equimo`/`rollfast`.
- **Cons:** Forces concurrent maintenance of two incompatible runtime stacks (`1.x` TensorFlow for dense, panoptic,
  corruption, and DCASE/acoustic users alongside `2.0` Grain/JAX), fragments downstream upgrades, and prevents
  validating shared `xylax.core` cross-modal contracts until both modalities are migrated.
- **Reason for Rejection:** Dual-stack maintenance cost and deferred cross-modal validation outweigh the shorter initial
  MVP path; vertical-slice delivery while v1 users stay on the `v1.7.0` release achieves full parity incrementally.

### Alternative G: Third-Party Augmentation Wrappers (`albumentations`, `dm-pix`, `optax`)

- **Pros:** Offloads primitive implementation code for standard vision augmentations and label smoothing to external
  packages.
- **Cons:** Under this v2.0 design's dependency policy—reusing third-party packages only for complex,
  performance-critical C/SIMD media, DSP, or columnar I/O primitives—none qualify: `albumentations` pulls a large
  transitive dependency tree for CPU augmentations superseded by pure-Pillow host CPU RA/TA
  ([`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py)) and pure-JAX device
  photometrics; `dm-pix` adds dependencies while lacking `source_valid_mask`-aware dense photometrics; and `optax` is
  unnecessary for a few lines of `jax.numpy` label smoothing.
- **Reason for Rejection:** Fails this design's dependency policy and adds unneeded runtime packages; external reuse is
  reserved for C/SIMD media, DSP, and columnar I/O libraries (`pillow`, `opencv-python-headless`, `soundfile`, `soxr`,
  `pyarrow`, optional `av`).

### Alternative H: Keep `tensorflow-datasets` as a Core Dependency

- **Pros:** Preserves v1.7's default TFDS dataset catalog without requiring an extra install flag.
- **Cons:** Although `tensorflow-datasets` omits `tensorflow` from its pip dependency list, `download_and_prepare()` and
  most TFDS dataset builders import `tensorflow` at runtime to build or read TFRecord files; `tfds.data_source()` only
  runs without TensorFlow on pre-built `ArrayRecord` datasets. Keeping `tfds` in core either breaks on first download or
  pulls TensorFlow back into training environments.
- **Reason for Rejection:** Moving TFDS to an optional `[tfds]` extra strictly for pre-built ArrayRecord sources keeps
  default installs free of TensorFlow while `[hf]` (plain `datasets` without `torch`) and local Arrow IPC inventories
  cover zero-TF workflows. TFDS `Audio` features are the one exception: TFDS restores them only with TensorFlow, so the
  opt-in `[tfds-audio]` extra adds `tensorflow-cpu>=2.20` on x86_64 Linux (full `tensorflow>=2.20` on aarch64 Linux and
  arm64 macOS), which `from_tfds` loads only in the main process, with GPUs/TPUs hidden and no TensorFlow op run, while
  Grain workers stay TensorFlow-free ([`02-sources.md`](./02-sources.md), Alternative 8).

### Alternative I: Use `ArrayRecord` as the Sole Core Snapshot and Cache Format

- **Pros:** Native Google Grain $O(1)$ random-access container designed alongside `grain` and `tfds.data_source()`.
- **Cons:** `array_record` relies on C++ binary wheels with narrow platform coverage that has lagged on macOS, NixOS,
  and new Python minor releases (such as Python 3.13), and lacks native columnar metadata filtering without decoding
  full record blobs.
- **Reason for Rejection:** Uncompressed `pyarrow` Arrow IPC provides broad Python 3.11–3.13 and NixOS wheel coverage,
  zero-copy memory-mapped $O(1)$ random access, and columnar metadata filtering for `AdmittedInventory` and
  `CachePolicy`, while callers can still pass a `grain.sources.ArrayRecordDataSource` to `xylax.sources.wrap`. `xylax`
  ships no dedicated ArrayRecord source; its only ArrayRecord-backed source is `TFDSRecordSource`, which reads a
  prepared TFDS split's ArrayRecord shards through `array_record` directly rather than `tfds.data_source()`
  ([`02-sources.md`](./02-sources.md)).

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
  [`xylax.core.engine`](../../src/xylax/core/engine.py) meets FD and throughput budgets without maintaining custom IPC
  lifecycle code.

______________________________________________________________________

## Risks & Mitigations

| Risk / Architectural Limit                                                                    | Impact                                                                                                                                                                                                                                                                                | Mitigation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| :-------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Pre-1.0 Google Grain API & multiprocessing churn**                                          | Breaking `grain` API or SHM/worker changes could destabilize host execution across upgrades.                                                                                                                                                                                          | Isolate all `grain` imports inside [`xylax.core.engine`](../../src/xylax/core/engine.py) and pin a `<major>.<minor>` upper bound in [`pyproject.toml`](../../pyproject.toml).                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **`pyarrow.memory_map` `SIGBUS`, startup hash cost & multi-host cache collisions**            | Truncating a mapped `records.arrow` kills workers with `SIGBUS`; per-open SHA-256 stalls multi-hundred-GB caches; concurrent multi-host builds on a shared path race.                                                                                                                 | Forbid in-place mutation (sibling temp dir + atomic `os.replace`), verify once in the main process (full SHA-256 on `open_inventory` / `inspect_cache`; fast manifest/size/footer/schema and boundary-batch row-count checks without re-hashing on `CachePolicy` open), expose `mmap=False` for network filesystems, and scope `CachePolicy` builds at every cutpoint, `"device_frontend"` included, to node-local SSD under non-blocking `filelock` (reusing pre-materialized shared caches directly, or failing fast with `CacheError(code="concurrent_multihost_build")` on simultaneous multi-host misses). |
| **Untrusted media decode bombs across all vision & audio sources**                            | Decompression bombs in `hf:`, local files, `wilds:`, or WAV/FLAC/MP4 streams could OOM workers before any budget check.                                                                                                                                                               | Cast every decodable HF media feature to `decode=False` in [`xylax.sources.hf`](../../src/xylax/sources/hf.py), enforce 256 MiB / 32,768 px / 64M-pixel Pillow guards in shared [`xylax.vision.host.decode`](../../src/xylax/vision/host/decode.py), and enforce a 256 MiB / max-sample decoded audio budget via header inspection, bounded chunk reads, and array-payload size checks (raising `ValueError`, never truncating) in [`xylax.acoustic.host.decoding`](../../src/xylax/acoustic/host/decoding.py).                                                                                                 |
| **`/dev/shm` leaks on `SIGKILL` & `DevicePrefetcher` teardown deadlocks**                     | `weakref.finalize` cannot run on `SIGKILL` or C segfaults; consumer exceptions can block background prefetch enqueues indefinitely.                                                                                                                                                   | Reclaim segments on normal/exception exit via `.close()` + `weakref.finalize`, enforce Linux `/dev/shm` preflight caps before worker launch, and tear down `DevicePrefetcher` with an event-driven non-blocking drain loop that re-raises worker/H2D exceptions on the consumer thread.                                                                                                                                                                                                                                                                                                                         |
| **Spawned-worker JAX imports (`__main__` scripts or Grain `tree_lib`)**                       | Custom host classes in a JAX-importing `__main__` script or `grain==0.2.19`'s `tree_lib` could load `jax` and initialize CUDA inside workers.                                                                                                                                         | Enforce static `ruff TID251` + subprocess import tests on host and eager spec/registration modules, assert device packages (`xylax.jax`, `*.device`) stay absent after worker unpickle, and call `os.environ.setdefault("JAX_PLATFORMS", "cpu")` + `jax_config.update("jax_platforms", "cpu")` via `sys.modules.get("jax")` in `assert_worker_isolation()`, verifying zero non-CPU XLA backends by reading `jax._src.xla_bridge._backends` (never the initializing `jax.extend.backend.backends()`).                                                                                                            |
| **HBM OOM under default `prefetch=2` (`num_workers > 0`) & worker-side batching latency/RAM** | Large DINOv2/1024px batches inflate HBM with 2 in-flight buffers; worker-side `.batch(host_batch_size)` serializes first-batch decode on one worker.                                                                                                                                  | Expose `prefetch=1` (and synchronous `prefetch=0`) escape hatches on `iter_device()`, wrap only `>= 64 KiB` leaves via `WithOptionsIterDataset(DatasetOptions(min_shm_size=65_536))` (one SHM segment per such leaf), and document `num_workers=4, per_worker_buffer_size=2` defaults and memory tuning.                                                                                                                                                                                                                                                                                                        |
| **Removal of post-index dynamic `filter_fn` & lazy cache mode**                               | Pipelines filtering on decoded tensor values or relying on v1 in-graph lazy caching require migration.                                                                                                                                                                                | Provide load-time serializable `MetadataFilter` (`pre_filter`), admission-time post-decode `InventoryFilter`, and eager canonical Arrow IPC `CachePolicy` builds, preserving exact cardinality and $O(1)$ seeking.                                                                                                                                                                                                                                                                                                                                                                                              |
| **TFDS `ArrayRecord`-only scope & `array-record` platform wheel coverage**                    | TFRecord-only TFDS datasets do not load without conversion; the locked `array-record` `0.9.0` ships no sdist and CPython 3.11–3.13 wheels only for Linux x86_64/aarch64 and macOS arm64, so Windows is excluded (`sys_platform != 'win32'`) and Intel macOS has no installable wheel. | Keep `[tfds]` strictly optional (`array-record>=0.9.0; sys_platform != 'win32'`); document `[hf]` and `admit_inventory` Arrow IPC as primary zero-TF paths when `array-record` is unavailable on a target platform.                                                                                                                                                                                                                                                                                                                                                                                             |
| **GPU RA/TA performance regression & multi-host tail stalls**                                 | The loop-free dense 4-family pure-JAX RA/TA prototype exceeded the 3% step-time gate on Tesla T4 (benchmarked including `--xla_gpu_deterministic_ops=true`) and regressed TPU v5e1 in unpublished Stage 0 measurements; uneven tail batches deadlock multi-host collectives.          | Stage 0 permanently locked pure-Pillow host CPU RA/TA ([`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py)), eliminating accelerator RA/TA step overhead; pre-stride sentinel `-1` padding guarantees identical batch counts across all hosts.                                                                                                                                                                                                                                                                                                                               |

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
    **`<= v1.7.0 (deterministic=False)`** in every `(workload, read_mode, batch_size)` cell of the v1.7.0 report (step
    time where the v1.7.0 cell has one); a missing metric fails the gate, and cells present only in the v2.0 report are
    not compared.
  - Multi-host input throughput (samples/sec per host) must retain **`>= 90%`** per-host scaling efficiency from 1 to
    $P$ hosts at constant `host_batch_size`, with zero cross-device collectives in default `per_device` mixing (enforced
    by compiled HLO tests); the gate fails when no `P > 1` multi-host run is present.
  - Every benchmark cell and resource audit must leak zero `/dev/shm` segments, and peak `/dev/shm` must stay within the
    `dev_shm_budget_mib` recorded for each dense-input resource cell, the cache check, and each multi-host run; a
    missing budget or leaked-segment count, or a report without dense-input resource cells or a cache check, fails the
    gate.
  - **Gate status ([`benchmarks/README.md`](../../benchmarks/README.md)):** The hard gate is open: only the single-GPU
    `B_local = 64` cells are measured (the multi-GPU cells and the single-GPU `B_local = 128` and `256` cells are not
    yet run), and the recorded resource and multi-host runs predate the per-cell `dev_shm_budget_mib` and the mandatory
    multi-host check, so the peak-`/dev/shm`-within-budget check awaits a rerun. Measured: single-GPU NVIDIA Tesla T4
    benchmarks (`B = 64`, `fp16`) achieved **2.19×–21.13×** higher input throughput and **1.08×–10.24×** faster
    end-to-end Equinox training steps vs. `v1.7.0 (deterministic=False)` with 0 leaked `/dev/shm` segments; CPU
    simulated `jax.distributed` multi-host scaling (`P = 1, 2, 4` at `B_host = 32`) achieved **99.0%** (`P=2`) and
    **99.7%** (`P=4`) per-host efficiency with 0 leaked `/dev/shm` segments.
- **Bandwidth and memory bounds:** Image batches cross IPC and PCIe as `uint8` (4× smaller than `float32`); semantic,
  panoptic, and instance-mask targets cross as 2D `int16` index maps (`(T / 2)×` smaller than 4D boolean masks per
  Section 6.1) and expand at the end of `DeviceStage`; dense evaluation transfers compact logits D2H (Section 6.1) for
  host restoration. A Linux `/dev/shm` free-space preflight check bounds host shared memory, and `DevicePrefetcher` caps
  H2D-staged HBM batches awaiting the consumer at `prefetch` (default `2` when `num_workers > 0`, configurable to `1`
  for large DINOv2/1024px batches).
- **Bounded XLA compilations:** Every `PipelineBundle` has one immutable `host_schema` and `device_schema` and triggers
  1 XLA compilation for `DeviceStage` when `num_workers > 0` (at `num_workers == 0` the stage runs eagerly; opt-in
  `load_bucketed_eval` runs $K \le 6$ independent single-shape bundles).

### Security & Data Integrity

- **Untrusted media & storage protections:** Preserve all v1.7.0 thresholds, validation rules, and error types unchanged
  for Zenodo origin pinning, HTTP timeouts, archive and extracted-size caps, member-count limits, path-traversal and
  symlink rejection, raw PNG IHDR mask validation, SHA-256 manifest digests, and atomic temp-directory renames. Cast
  every decodable media feature to `decode=False` on `hf:` / `from_hf`, apply the default 256 MiB raw-byte budget and
  Pillow header check to every encoded vision payload and the 32,768 px / 64M-pixel caps to every vision payload
  (already-decoded PIL images and arrays included) across all vision sources, enforce 256 MiB / max-sample audio decode
  budgets in [`xylax.acoustic.host.decoding`](../../src/xylax/acoustic/host/decoding.py), and verify Arrow IPC integrity
  in the main process prior to `pyarrow.memory_map` (`verify_sha256=True` default on `open_inventory`).
- **Experimental split safety:** Preserve DCASE 2025 `SplitLeakageError` and `assert_stats_allowed` checks unchanged so
  `dev_test` and `eval` cannot feed feature statistics: `assert_stats_allowed` (run by the acoustic
  `compute_feature_stats` and by `make_source_dataset` / `make_target_dataset` when `allow_stats=True`) checks the split
  name only, raises `ValueError` for an unknown split, and raises `SplitLeakageError` for `dev_test` or `eval` unless
  `allow_override=True`, which warns instead. `parse_source_recording_id` only fills the `source_recording_id` metadata
  field; no recording-ID comparison runs across splits.

### Observability & Operational Debuggability

- **Standard JAX profiling & diagnostics:** Wrap host-wait (via injected `trace_span` callback) and H2D transfer waits
  in `jax.profiler.TraceAnnotation` spans; JAX's own `JAX_EXPLAIN_CACHE_MISSES=1` environment flag (never set by xylax)
  is the suggested manual aid for explaining unexpected retraces.
- **Startup & boundary guards:** Linux `/dev/shm` free-space preflight check before spawning workers, cross-host
  equal-batch-count assertion when `topology.process_count > 1`, first-batch (and opt-in per-batch via
  `validate_every_batch=True`) H2D validator (`validate_host_batch_for_device`) that rejects string/bytes/object leaves
  anywhere in the batch and checks leaves against the bundle's `host_schema`, reporting exact offending key paths (e.g.,
  leaked string metadata), `bundle.describe()`, and structured worker error enrichment carrying
  `(source, split, record_id, path, worker_pid, stage)`.

### Rollout & Rollback

- **Rollout:** v1 receives no maintenance branch; `v1.7.0` is the final v1 release tag. Build v2.0 via
  pre-implementation validation gates followed by six vertical slices (`Slice 0` Build/CI -> `Slice 1` Core & JAX ->
  `Slice 2` Vision Classification & DINOv2 SSL -> `Slice 3` Vision Dense Semantic/Panoptic Segmentation & Vision
  Corruptions -> `Slice 4` Acoustic Host, Acoustic Device & Zero-TensorFlow Packaging, including cross-modal parity ->
  `Slice 5` Benchmarks, Examples, Architecture Blueprints & Documentation), with each slice passing its own unit tests
  and static checks before moving to the next.
- **Backward incompatibility handling:** v2.0 introduces new persisted schema identifiers (`xylax.inventory.v1`,
  `xylax.cache.v1`, `xylax.replay.v1`, `ExecutedConfig` `schema_version=2`, corruption descriptors `2.0.0`) and
  namespaces preset hashes (`"xylax.preset.v1:"`) so experiments never collide with 1.x ones. 1.x artifacts are not
  readable.
- **Rollback:** There is no v1 maintenance branch; the 1.x line ends at the `v1.7.0` tag.

______________________________________________________________________

## Additional Resources

- [AGENTS.md](../../AGENTS.md) — Repository invariants, pinned `uv@0.11.16` lockfile procedure (prevents unrelated
  marker churn), and `devenv` CLI/lock alignment rules (prevents CI Nix store lock hangs).
- [02-sources.md](./02-sources.md) — The modality-neutral `xylax.sources` layer this spec defers to.
- [README.md](../../README.md), [sources.md](../sources.md), [vision.md](../vision.md), [acoustic.md](../acoustic.md),
  [dcase2025.md](../dcase2025.md), [inventory.md](../inventory.md), [presets.md](../presets.md),
  [golden_tests.md](../golden_tests.md), and [benchmarks/README.md](../../benchmarks/README.md) — Implemented v2.0.0
  public API, modality contracts, security limits, migration guide, benchmark evidence, and certification
  specifications.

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
  host CPU Pillow ([`src/xylax/vision/host/auto_augment.py`](../../src/xylax/vision/host/auto_augment.py)); if post-v2.0
  profiling on high-accelerator-to-CPU nodes identifies host CPU RA/TA as a bottleneck, custom sparse or Pallas device
  kernels for `Equalize` and affine warps can be evaluated as an opt-in device backend.
- **Pure-Python WILDS CSV/archive adapter:** Replacing the `wilds` package wrapper for the four supported WILDS vision
  datasets (`camelyon17`, `fmow`, `iwildcam`, `rxrx1`) would remove the last optional runtime `torch` dependency even
  for WILDS users.
- **Free-threaded Python (3.13t/3.14t) evaluation:** Once `grain`, `pyarrow`, `jax`, and media wheels support no-GIL
  Python builds, in-process multi-threaded host execution may eliminate worker multiprocessing overhead for Python-heavy
  custom transforms as well.
- **New modality tasks (v2.x+):** Video clip pipelines and sequence packing (NaViT-style host packing) fit directly into
  the `HostStage` -> `DeviceStage` contract, as fixed-capacity boxes, depth, and flow already do as `VisionDenseSpec`
  target families.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
