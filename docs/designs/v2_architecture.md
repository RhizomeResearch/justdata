# `justdata` v2.0: Grain + NumPy Host and Pure-JAX Device Architecture

- **Author:** clementpoiret
- **Status:** Proposed
- **Date:** 2026-11-26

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
   variable-shape geometry, compact panoptic/semantic target indexing, variable-resolution corruptions, and worker-side
   batch collation into compact static-shaped numeric payloads; post-inference `restore_dense_scores` runs on the main
   host process after Device-to-Host (D2H) transfer.
1. **Pure-JAX Device Layer (`justdata.jax`, `justdata.vision.device`, `justdata.acoustic.device`):** Owns runtime
   orchestration (`PipelineBundle`, `justdata.load`), async double-buffered H2D transfer, and an ordered tuple of
   pure-JAX `DeviceOp`s (`(batch, key=None) -> batch`) covering `[0, 255]` 4-family auto-augmentation and photometric
   policies, post-policy `uint8 -> float32 / 255.0` scaling and normalization, golden-certified acoustic frontends,
   acoustic augmentations, `padding_mask`-aware batch mixing via mesh-agnostic `[D, B_local, ...]` `jax.vmap`, and late
   4D boolean target mask expansion. Callers can execute `bundle.device_transform` standalone under `jax.jit` (for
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
   static type inference for all TensorFlow imports (`replace-imports-with-any = ["tensorflow.**"]` in
   `pyproject.toml`).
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
   install and pass their test suites across Python 3.11–3.13 (including NixOS/`devenv`) with zero runtime imports of
   `tensorflow`, `torch`, or `torchcodec`. `torch` is excluded from `justdata`, `justdata[vision]`,
   `justdata[acoustic]`, `justdata[hf]`, and `justdata[tfds]`, remaining confined to the opt-in `[golden]`
   (`torchaudio`/`torchlibrosa` oracle tests) and `[wilds]` extras.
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
   checks that zero modules under `src/justdata/core/`, `src/justdata/vision/host/`, or `src/justdata/acoustic/host/`
   import `jax`, `jaxlib`, or `scipy`, and ensure spawned Grain workers never initialize GPU/TPU JAX backends. Assign
   each transform one authoritative backend (no duplicate NumPy and JAX implementations), keep pointwise photometrics
   and DINOv2 on JAX device, and lock one permanent v2.0 `RandAugment`/`TrivialAugment` (RA/TA) backend via a
   pre-implementation GPU/CPU benchmark.
1. **Topology-agnostic JAX/Equinox ergonomics:** Support CPU, single-GPU, multi-GPU (`NamedSharding`), and multi-host
   GPU/TPU (`TopologySpec` + block-interleaved global-batch sharding) through one typed `PipelineBundle` API with
   required `global_batch_size`, `bundle.run_key`, shard-balanced evaluation (`padding_mask`), mesh-agnostic
   `padding_mask`-aware batch mixing, coordinate-addressed deterministic host and device PRNG, $O(1)$ committed-batch
   `ReplayState` v2 resume across built-in sources, and one-switch synchronous debugging (`num_workers=0`).
1. **Numerical similarity to v1.7, external-oracle certification, and security preservation:** Stay within documented
   per-op numerical tolerance budgets against v1.7.0 across deterministic vision and acoustic transforms (matching
   physical parameter formulas and distributions for stochastic augmentations). Pass all 26 golden tests — 23 acoustic
   golden tests against the unmodified external-oracle fixtures and tolerances in `tests/acoustic/golden/`
   ([docs/golden_tests.md](../golden_tests.md)) plus 3 vision Poisson cloning golden tests — while preserving all v1.7
   untrusted-media limits (including Zenodo—an open scientific archive hosting dataset tar/zip artifacts) and DCASE 2025
   split-leakage guards.
1. **Codebase simplification and full static typing:** Remove `replace-imports-with-any = ["tensorflow.**"]` once legacy
   TensorFlow modules are deleted so `ty check src/` passes with zero type errors across the source tree. Retire
   `justdata.audio` (v1 compatibility alias), `smart_merge`, `core/presets.py`, `core/adapters.py`, 35-parameter
   `load_ds`, closure factories, and the 18 mutable global registries in favor of frozen `_SerializableConfig` specs and
   minimal registries.

## Non-Goals

- **v1.x backward compatibility:** Preserving `tf.data.Dataset` return values, 4-tuple stage factories, v1 preset
  hashes, v1 in-graph lazy cache materialization (`CachePolicy` v2 is eager-only), or v1 `records.tfrecord` /
  `justdata.inventory.v1` / `justdata.replay.v1` compatibility (existing `1.x` users stay on the frozen `1.x` branch;
  opening v1 artifacts fails fast with `"unsupported_v1_format"` per Section 7).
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

## Open Questions

- **Question 1 (Pre-Implementation GPU `RandAugment`/`TrivialAugment` & `Equalize` Benchmark):** On single-GPU and
  multi-GPU hardware—including `--xla_gpu_deterministic_ops=true`, with optional TPU verification when available—does
  **(a) the unconditional loop-free dense 4-family pure-JAX RA/TA kernel** (using scatter-free 256-bin tiled
  equality-sum `Equalize`) achieve `<= 3%` end-to-end training step time increase relative to a no-RA/TA
  `uint8 -> float32` baseline on ViT-B/16 and ResNet-50 (`224×224`, `B_local=64–256`) and meet the throughput
  `>= v1.7.0` / step time `<= v1.7.0` bar compared to **(b) host CPU Pillow/OpenCV RA/TA**? This benchmark locks **one
  permanent v2.0 backend** for RA/TA prior to porting Vision (never shipping both CPU and GPU RA/TA). Pointwise
  photometrics and DINOv2 (running its separable `9×9` `GaussianBlur` as an unconditional dense 2-pass 1D convolution)
  always remain on JAX device.
- **Question 2 (Pre-Implementation Packaging & Grain Worker Isolation on NixOS & Python 3.11–3.13):** Do `grain`,
  `pyarrow`, `jax`, `filelock`, `threadpoolctl`, `soxr`, `soundfile`, `pillow`, and `opencv-python-headless` resolve
  without dependency conflicts in `devenv.nix` and CI across Python 3.11–3.13 under the pinned `uv@0.11.16` lock
  workflow in [AGENTS.md](../../AGENTS.md), including
  `[tool.uv] conflicts = [[{"extra": "golden"}, {"extra": "wilds"}]]` for extra-scoped `pytorch-cpu` resolution?
  Additionally, when `jax` is installed alongside `grain` (v0.2.14+, whose `grain._src.core.tree_lib` conditionally
  imports `jax.tree_util`), does a spawned Grain `mp_prefetch` worker leave `jax` unloaded—or, if `grain` imports
  `jax.tree_util` before user hooks run, does `JAX_PLATFORMS=cpu` inside `worker_init_fn` guarantee zero GPU/TPU XLA
  backend initialization? If optional `array-record` fails to resolve on Python 3.13 or NixOS, `[tfds]` stays gated to
  supported Linux Python builds while affected platforms default to `[hf]` or `admit_inventory` Arrow IPC.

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
- **Then:** Host workers never initialize JAX GPU/TPU backends or oversubscribe CPU threads, and PCIe transfers compact
  `uint8` batches within `/dev/shm` budgets. On device, 4-family pure-JAX auto-augmentation, photometrics,
  normalization, and mesh-agnostic `per_device` Mixup/CutMix execute fused inside XLA with 1 compilation, throughput
  `>= v1.7.0`, and step time `<= v1.7.0`. Resuming from `ReplayState` v2 seeks in $O(1)$ via block-interleaved
  global-batch sharding and reproduces identical host and device streams without external JAX key checkpointing.

### CUJ 2: Dense Semantic & Panoptic Segmentation Training and Variable-Shape Evaluation

- **Given:** A local LaRS archive admitted via `admit_inventory`, an ordered local image/mask file list
  (`dense_views_from_files`), or a custom `RecordSource` with arbitrary rectangular image resolutions and strict integer
  class/segment PNG masks.
- **When:** During training, host workers validate raw PNG IHDR headers, apply paired recorded geometry and compact
  panoptic/semantic target encoding (`target_index_map: int16[H, W]` plus 1D target tables), and pass batches to
  `DeviceStage` (running masked-luminance `photometric_distortion` with `CONSTANT` border restoration via
  `source_valid_mask`, optional unmasked `color_jitter`, and late `targets["masks"]` expansion). During batched or
  multi-host evaluation (`eval_long_side=1024`, `patch_size=16`, `drop_remainder=False`), host workers pad images onto a
  fixed patch-aligned `eval_canvas` (or the caller uses `justdata.vision.load_bucketed_eval` to run $K \le 6$ fixed
  single-shape bundles in lockstep) with sentinel-padded tail batches (`padding_mask=False`), then transfer compact
  logits D2H for host OpenCV `restore_dense_scores` / `restore_dense_predictions`.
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
   `src/justdata/core/`, `src/justdata/vision/host/`, or `src/justdata/acoustic/host/`. Enforced statically via `ruff`
   `TID251` and verified in standalone subprocess import tests (`tests/test_import_firewall.py`) asserting `"jax"`,
   `"jaxlib"`, and `"scipy"` never enter `sys.modules` when importing host packages.
1. **Spawned-worker device-package guard:** Inside Grain `mp_prefetch` workers, `worker_init_fn` and a post-unpickle
   check always assert `"justdata.jax"`, `"justdata.vision.device"`, and `"justdata.acoustic.device"` are absent from
   `sys.modules` (catching custom user `__main__` scripts leaking device objects).
1. **Grain `tree_lib` GPU-context guard:** If pre-implementation verification (Open Question 2) shows `grain` v0.2.14+'s
   `grain._src.core.tree_lib` imports `jax.tree_util` before user hooks run, `worker_init_fn` sets
   `os.environ.setdefault("JAX_PLATFORMS", "cpu")` inside the worker process and asserts zero GPU/TPU XLA backends are
   initialized.

Top-level `src/justdata/__init__.py`, `vision/__init__.py`, and `acoustic/__init__.py` use PEP 562 lazy `__getattr__`
exports:

- JAX-free inventory entrypoints (`admit_inventory`, `open_inventory`) live in `justdata.core.inventory` and are lazily
  re-exported at top-level `justdata`.
- JAX-bound orchestration (`PipelineBundle`, `load`, `load_inventory`, `load_replay_epoch`, `compute_feature_stats`,
  `DeviceStage`, `DevicePrefetcher`, `etl`, `topology_from_jax`) lives in `justdata.jax` (lazily re-exported at
  top-level `justdata`) and injects the plain-Python `trace_span` callback into `justdata.core.engine`.
- Modality bundle/stats orchestrators (`justdata.corruptions`, `justdata.vision.minic`, `justdata.vision.eval_buckets`
  re-exported at `justdata.vision.load_bucketed_eval`, `justdata.vision.pipelines`, `justdata.acoustic.corruptions`,
  `justdata.acoustic.dcase2025`, `justdata.acoustic.stats`) live outside `*.host.*`.
- **Lazy-safe registration lifecycle:** Modality registration modules (`vision/{presets,datasets}.py` and
  `acoustic/{presets,datasets}.py`) register JAX-free frozen `PipelineSpec` dataclasses and `RecordSource` URI factories
  on first modality/loader entry without importing `*.device.*`; device modules (`vision/device/*`, `acoustic/device/*`)
  are imported lazily only inside `spec.compile()` in the main process.

```text
+---------------------------------------------------------------------------------+
|                              OPTIONAL EXTRAS                                    |
|  [hf]: datasets                   [tfds]: tensorflow-datasets, array-record     |
|  [wilds]: wilds (isolated)        [acoustic-ffmpeg]: av (PyAV)                  |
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
|     PipelinePlan)                       |    |   - prng.py (coord+op folding)   |
|   - executed_config.py, filters.py      |    |   - mixing.py ([D, B_local] vmap)|
|   - registry.py, sources.py, replay.py  |    |   - etl.py (main-proc batched    |
|   - metadata.py, stats.py (np.float64)  |    |     JIT driver), stats.py        |
|   - inventory.py (admit/open_inventory) |    |  justdata.corruptions            |
|   - cache.py                            |    |                                  |
|                                         |    |  justdata.vision.device          |
|  justdata.vision.host                   |    |   - [0, 255] 4-family RA/TA,     |
|   - decode.py (Pillow + header guards)  |    |     photometrics, 9x9 blur,      |
|   - OpenCV restore_dense_scores &       |    |     scale/norm, RandomErasing,   |
|     filters/corruptions (per-sample)    |    |     Mixup/CutMix, late mask      |
|   - geometry.py, panoptic_targets.py,   |    |     expansion, upsample helper   |
|     semantic_targets.py (int16 map)     |    |  justdata.vision.{minic,         |
|   - poisson.py (np.float64 FFT DST-I)   |    |    eval_buckets, pipelines}      |
|   - sources/{files,hf,zenodo,tfds,wilds}|    |                                  |
|                                         |    |  justdata.acoustic.device        |
|  justdata.acoustic.host                 |    |   - WavMix (pre-STFT),           |
|   - decoding.py (soundfile + opt. av)   |    |     STFT/Mel/LogMel/MFCC/PCEN/   |
|   - resampling.py (soxr), segment.py    |    |     Kaldi/AST (Precision.HIGHEST)|
|   - corruptions/ (pure-NumPy ops),      |    |   - SpecAugment, Patchout,       |
|     eval_views.py                       |    |     AudioMixup/CutMix/MixStyle   |
|   - sources/{hf,local,dcase2025}.py     |    |  justdata.acoustic.{corruptions, |
|                                         |    |    dcase2025, stats}             |
+-------------------+---------------------+    +-----------------+----------------+
                    |  Static compact NumPy batch + masks        ^
                    +---- ONE-WAY H2D (async double-buffered) ---+
                          per-leaf device_put / local-data
```

Dependency allocation in `pyproject.toml`:

| Extra / Layer                                     | Packages                                                                                                       | Notes                                                                                                                                                                                                                                                                                                               |
| :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Core (`justdata`)                                 | `grain`, `numpy`, `pyarrow`, `jax`, `loguru`, `filelock`, `threadpoolctl`                                      | Zero `tensorflow`, zero `torch`, zero direct `scipy`. Platform-neutral `jax` (never pins CUDA/TPU `jaxlib` plugins); `ruff` `TID251` bans `jax`, `jaxlib`, and `scipy` in `core/`, `vision/host/`, and `acoustic/host/`.                                                                                            |
| Vision (`justdata[vision]`)                       | `pillow`, `opencv-python-headless`                                                                             | Functional specialization: Pillow for `uint8` decode and `timm`-parity bicubic/bilinear crops; OpenCV for multi-channel `float32` `restore_dense_scores`, spatial filters, and corruptions.                                                                                                                         |
| Acoustic (`justdata[acoustic]`)                   | `soundfile`, `soxr`                                                                                            | Zero `torch`, zero `torchcodec`, zero direct `scipy` dependency or host-worker `scipy` imports (pure NumPy covers all host audio filters and corruptions).                                                                                                                                                          |
| Acoustic Containers (`justdata[acoustic-ffmpeg]`) | `av` (PyAV)                                                                                                    | Optional torch-free demuxer for MP4/M4A/AAC/WebM HF audio datasets.                                                                                                                                                                                                                                                 |
| Catalog Extras                                    | `[hf]` (`datasets`, no `[audio]` extra); `[tfds]` (`tensorflow-datasets`, `array-record`); `[wilds]` (`wilds`) | Catalog loaders stay isolated; optional `[wilds]` resolves standard PyPI `torch` wheels when opted into.                                                                                                                                                                                                            |
| Golden CI (`justdata[golden]`)                    | `torch`, `torchaudio`, `torchlibrosa`, `opencv-python-headless`                                                | Opt-in external-oracle test suite only; `[tool.uv] conflicts = [[{"extra": "golden"}, {"extra": "wilds"}]]` scopes `[tool.uv.sources]` `pytorch-cpu` to `[golden]` in `uv@0.11.16`. Downstream `pip` users pass `--extra-index-url https://download.pytorch.org/whl/cpu` because `pip` ignores `[tool.uv.sources]`. |

### 2. Core Data Flow (Online Training/Eval & Stage-Typed Offline ETL)

Online training and evaluation enforce a strict one-way H2D crossing. Both `HostStage` (segmented into deterministic
`host_preprocess` and `host_augment` per-sample `HostTransform`s) and `DeviceStage` (an ordered tuple of typed
`DeviceOp`s carrying `scope`, `is_stochastic`, and optional named `cutpoint` tags) declare exact stochastic boundaries
so `CachePolicy` v2 auto-caches at the latest deterministic cutpoint without silently freezing training augmentations.

```text
ONLINE TRAINING / EVALUATION (Strict One-Way H2D)
=================================================
[RecordSource: Arrow IPC / mmap HF Arrow / Local Files & Manifests / ArrayRecord]
   |
   |  (Grain MapDataset + stateless O(1) Feistel index shuffle + sentinel -1 tail pad
   |   + block-interleaved global-batch sharding; spawn workers, threadpoolctl clamp)
   v
[HostStage (per-record HostTransform adapted to grain.transforms.Map in core.engine;
            bypassed for sentinel -1 pad slots)]
   |  1. host_preprocess (deterministic: decode, header/byte guards, format norm, soxr resample)
   |  2. host_augment    (spatial crops/geometry, fixed eval_canvas, compact int16 target_index_map,
   |                      audio segment/waveform_augment/multi_crop)
   v
[Engine Collation: worker-side .batch(host_batch_size) + sentinel zero-row padding]
   |  (Compact static NumPy batch over native Grain SharedMemoryArray for leaves >= 64 KiB;
   |   zero strings in IPC; main process retains host (global_record_index, view_id, padding_mask)
   |   and joins string metadata via source.get_record_metadata(idx) + PipelinePlan descriptors)
   v
[Boundary Schema Validator (shapes, dtypes, no string leaves)]
   |
   |  === SINGLE ASYNC ONE-WAY H2D (Double-Buffered DevicePrefetcher) ===>
   |      Per-leaf sharding: shard [B, ...] leaves; replicate rank-0 scalars
   |      Single-host: per-leaf device placement / Multi-host: process-local global array assembly
   v
[DeviceStage: ordered tuple of DeviceOp -> pure (batch, key=None) -> batch]
   |  - Acoustic order: optional pre-STFT WavMix / ast_mix_waveforms -> STFT/Mel/Kaldi/AST
   |                    (valid_frames zero-mask; cutpoint="device_frontend") -> SpecAugment/Patchout
   |                    -> feature norm/layout -> AudioMixup/AudioCutMix/BatchMixStyle
   |  - Vision order:   optional [0, 255] 4-family RA/TA -> single uint8->f32/255.0
   |                    (restoring float32 CONSTANT image_pad_value/255.0) -> [0, 1] photometrics
   |                    (source_valid_mask contrast + CONSTANT fill restore) / DINOv2 (ColorJitter,
   |                    RandomGrayscale, 9x9 separable GaussianBlur, Solarize@0.5) -> Normalize
   |                    -> optional NHWC->NCHW -> RandomErasing -> [D, B_local] vmap
   |                    padding_mask-aware Mixup/CutMix + smooth_labels
   |                    -> late expand_target_index_map -> 4D bool masks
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
                                   pre-STFT WavMix; reloads into DeviceStage)
  cutpoint="device_frontend"    : [HostStage] -> [Main-Process jax.jit(DeviceStage prefix) -> unbatch,
                                  strip padding_mask==False] -> per-sample Arrow IPC / np.float64 stats
                                  (acoustic deterministic-host default without pre-STFT WavMix;
                                   reloads into post-cutpoint DeviceStage tail)
```

All three cache cutpoints materialize eagerly in canonical `0..N-1` record order and persist **unbatched per-sample
records** (for `"device_frontend"`, `justdata.jax.etl` unbatches each local JIT output and drops `padding_mask == False`
tail rows before writing Arrow IPC). Reloading any cache still executes shuffling, block-interleaved sharding, engine
batching, and tail padding dynamically.

### 3. Declarative Specs, `PipelineBundle` & Minimal Registries

v1's 4-tuple `(preprocess_fn, augment_fn, late_augment_fn, postprocess_fn)`, 35-parameter `load_ds`, `smart_merge`,
closure factories, `inspect.signature` config resolvers, `core/presets.py`, `core/adapters.py`, and 18 global registries
are retired and consolidated onto existing TF-free primitives:

1. **Unified Frozen Specs (`_SerializableConfig` & `PipelineSpec`):** Promote `_SerializableConfig` from
   `src/justdata/acoustic/configs.py` into `justdata.core.specs`, backed exclusively by the canonical serializer
   `canonical_config_json` in `justdata.core.executed_config` (retiring duplicate JSON serializers and retiring
   `core/presets.py` / `ResolvedPreset`). Reuse `AudioPreset` and its nested configs (`STFTConfig`, `MelConfig`, etc.)
   in `acoustic/configs.py` and `DenseGeometryConfig` / `PanopticGeometryConfig` in `vision/host/geometry.py`, mirroring
   that frozen dataclass pattern for vision (`VisionClassificationSpec` with `num_repeats: int = 1` for Repeated
   Augmentation, `VisionDINOv2Spec`, `VisionSegmentationSpec` and `VisionPanopticSpec` with
   `eval_canvas: tuple[int, int] | None = None`). Presets live directly in `Registry[PipelineSpec]` (with explicit
   aliases such as `"cifar10"` -> `"cifar"` where v1 relied on prefix fallback) and construct via
   `Spec.from_preset(...).replace(...)`.
1. **Modality-Neutral Compilation (`spec.compile`) without `core -> modality` Imports:** Each modality's `PipelineSpec`
   subclass implements an abstract method
   `spec.compile(mode: Literal["train", "eval"], *, start_cutpoint: str | None = None, mixing_scope: Literal["per_device", "global"] = "per_device", data_shards: int = 1) -> PipelinePlan`
   returning:
   - `HostStage(preprocess: tuple[HostTransform, ...], augment: tuple[HostTransform, ...])` (in `justdata.core.specs`):
     Grain-independent picklable frozen `@dataclass` `HostTransform` callables
     (`__call__(self, sample: dict[str, Any], rng: np.random.Generator | None) -> dict[str, Any]` with
     `is_stochastic: bool`), adapted to `grain.transforms.Map` exclusively inside `justdata.core.engine` (zero closures,
     zero worker-side registry lookups, zero `grain` imports outside `engine.py`).
   - `DeviceStage(ops: tuple[DeviceOp, ...])` (in `justdata.jax.stages`, implementing the JAX-free `DeviceTransform`
     protocol in `justdata.core.protocols` referenced by `PipelinePlan`): a pure callable
     `(batch, key: jax.Array | None = None) -> batch` wrapping an ordered tuple of pure batch-level `DeviceOp`s where
     each declares `scope: Literal["per_sample", "per_batch"]`, `is_stochastic: bool`, and an optional
     `cutpoint: str | None` tag. `DeviceStage` exposes aggregate `is_stochastic: bool` and passes each stochastic
     `DeviceOp` its own `(op_index)`-folded key stream (`Key[B]` via `fold_sample_keys` for `"per_sample"` or
     shard/batch keys via `fold_batch_key` for `"per_batch"`), preventing correlated draws across multiple stochastic
     ops in one stage.
   - Tail-plan support: Vision supports `start_cutpoint` in `("host_preprocessed", "host_ready")`; Acoustic supports
     `("host_preprocessed", "host_ready", "device_frontend")`. `"host_preprocessed"` skips `host_preprocess` and runs
     `host_augment` + full `DeviceStage`; `"host_ready"` skips all of `HostStage` and runs full `DeviceStage`;
     `"device_frontend"` skips `HostStage` and runs `DeviceStage` ops strictly after the `"device_frontend"` tag.
1. **Single Ownership of Runtime Options & Public Loading Entrypoints (`justdata.core.inventory`, `justdata.jax.loader`,
   and `justdata.jax.stats`, lazily re-exported at `justdata`):** `LoaderOptions` is the single owner of runtime
   execution parameters (keeping `PipelineSpec` presets seed- and mode-agnostic). `global_batch_size: int` is
   **required** with no default; all other fields carry explicit defaults: `mode: Literal["train", "eval"] = "train"`,
   `seed: int = 0`, `view: int = 0` (independent deterministic stream selector for multi-view or parallel evaluation
   streams), `num_workers: int = 4`, `per_worker_buffer_size: int = 2`, `intra_op_threads: int | None = None`,
   `drop_remainder: bool | None = None` (resolving to `True` in `"train"` and `False` in `"eval"`),
   `mixing_scope: Literal["per_device", "global"] = "per_device"`, and
   `metadata_mode: Literal["none", "numeric_only", "full"] = "numeric_only"`. `AdmittedInventory` implements
   `RecordSource`; passing `pre_filter is not None` whenever any input `source` is an `AdmittedInventory` raises
   `ValueError` across `load` and `load_replay_epoch`.

```python
# In justdata.core.inventory (JAX-free; re-exported at top-level justdata):
def open_inventory(
    path: Path, *, mmap: bool = True, verify_sha256: bool = True
) -> AdmittedInventory: ...

# In justdata.jax.loader and justdata.jax.stats (lazily re-exported at top-level justdata):
def load(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    data_dir: str | os.PathLike | None = None,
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
) -> PipelineBundle: ...                       # post-admission pre_filter is forbidden

def load_replay_epoch(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    epoch: int = 0,
    state: ReplayState | None = None,
    data_dir: str | os.PathLike | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,          # rejects allow_stochastic_freeze=True
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,  # rejects AdmittedInventory inputs
) -> ReplayEpoch: ...
# ReplayEpoch(bundle: PipelineBundle, state: ReplayState, remaining_batches: int, remaining_examples: int)

def compute_feature_stats(
    bundle: PipelineBundle,             # requires mode="eval" and bundle.topology.process_count == 1
    *,
    feature_key: str,
    axes: tuple[str | int, ...],
    groupby: str | Sequence[str] | None = None,
    cutpoint: str | None = None,        # None runs full eval DeviceStage; masks padding_mask == False
) -> dict[Any, dict[str, Any]]: ...

@dataclass(frozen=True)
class PipelineBundle:
    mode: Literal["train", "eval"]
    spec: PipelineSpec
    topology: TopologySpec              # resolved host/device sharding & DP process topology
    config: ExecutedConfig              # schema_version=2 canonical JSON + sha256
    cardinality: int                    # exact total global batch count for the epoch
    run_key: jax.Array                  # fold_in(jax.random.key(loader_options.seed), loader_options.view)
    host_schema: BatchSchema            # leading dim host_batch_size (global_batch_size // effective_dp_process_count)
    device_schema: BatchSchema          # leading dim global_batch_size after H2D + DeviceStage
    device_transform: DeviceStage       # pure un-jitted (batch, key: jax.Array | None = None) -> batch

    def iter_host(
        self,
        *,
        epoch: int | None = None,       # None -> 0 (or bound state.epoch on ReplayEpoch)
        metadata_mode: Literal["none", "numeric_only", "full"] | None = None,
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
    def describe(self) -> str: ...      # prints [Host/Grain] vs [Device/JAX] stages, dtypes, shapes
```

Key ergonomics and safety rules:

- **Immutable descriptor vs. iterator lifecycles:** `PipelineBundle` holds zero OS resources (no `.close()` method);
  `HostBatchIterator`, `DeviceBatchIterator`, and `ReadyBatchIterator` are context managers with `.close()` and
  `weakref.finalize` teardown.
- **PRNG key safety:** Calling `bundle.device_transform(batch, key=None)` directly raises `ValueError` naming active
  stochastic ops when `is_stochastic` is `True` (deterministic `eval` transforms accept `key=None`). In
  `bundle.iter_ready(key=None)`, `key=None` defaults to `self.run_key` when stochastic so notebooks and eval loops work
  with one call.
- **Fusion flexibility & eager debug mode:** Because `bundle.device_transform` is a plain un-jitted Python/JAX function
  until the caller wraps it in `jax.jit` or `@eqx.filter_jit` (and `iter_ready` skips JIT compilation when
  `num_workers == 0`), setting `LoaderOptions(global_batch_size=..., num_workers=0)` runs host and device synchronously
  and eagerly with standard stack traces and `breakpoint()`. Callers can fuse `bundle.device_transform` inside
  `@eqx.filter_jit def train_step(...)` or wrap `jax.jit(bundle.device_transform)` standalone when iterating on
  augmentation parameters or FixRes (train-test resolution adjustment) sizes without recompiling the model and
  optimizer.
- **Minimal registries:** Generic `Registry[T]` in `justdata.core.registry` handles exact-key lookups (`presets`,
  `datasets`, `corruptions`). `justdata.core.sources` retains the longest-prefix URI resolver (`"hf:"`, `"hf_audio:"`,
  `"zenodo:"`, `"local_audio:"`, `"dcase2025:"`, `"wilds:"`, `"tfds:"`). Global string adapter registration
  (`core/adapters.py`) is retired; `InventorySource.adapter` accepts `Callable[[dict], dict] | None` only, and each
  `RecordSource` emits canonical records directly.

### 4. Unified Random-Access Host Engine (`justdata.core.engine`) & Metadata Contracts

Google Grain is isolated behind `justdata.core.engine` so public APIs expose `justdata`'s modality-neutral
`RecordSource` and `HostTransform` protocols rather than pre-1.0 Grain types.

#### 4.1 Unified Random-Access Execution, Multi-Split Composition & Deterministic Host RNG

Every built-in v2.0 source is $O(1)$ random-access indexable: Hugging Face `datasets.load_dataset(..., cache_dir=...)`
caches locally as uncompressed memory-mapped Arrow IPC (`ds_hf[i]` does not decompress Parquet row groups), while
`zenodo:`, `wilds:`, `local_audio:`, `dcase2025:`, and local vision file lists build deterministic local path tables at
startup, and `AdmittedInventory` v2 / `CachePolicy` v2 / `ArrayRecord` are natively indexed. Arrow-backed
`RecordSource`s pickle only `(path, manifest_meta)` (`__getstate__` omits open `pyarrow.memory_map` handles) and open
per-worker memory-mapped readers lazily on first worker `__getitem__` without re-hashing the file (verification runs
once in the main process prior to spawning workers).

- **Single `RecordSource` protocol:** Every source implements `__len__`, `__getitem__(index)`, `source_digest() -> str`
  (SHA-256 manifest digest for `AdmittedInventory`/local manifests, Arrow cache fingerprint for `hf:`/`hf_audio:`), and
  main-process-only `get_record_metadata(index) -> Mapping[str, Any]`. Multi-split or multi-source calls
  (`split: str | Sequence[str]` or a sequence of sources) compose via an index-offset `ConcatRecordSource`.
- **Two distinct filter contracts (zero post-index `filter_fn`):** Dynamic post-index `filter_fn` is removed across
  *all* topologies. Filtering splits into two explicit contracts:
  - **Admission-time filtering (`admit_inventory`):** `admit_inventory(..., selection=...)` runs named
    `InventoryFilter(name, version, predicate)` post-decode and post-validation, logging excluded counts and
    `record_id`s in `report.json`. Passing `pre_filter` on any `AdmittedInventory` raises `ValueError` across
    `load_inventory`, `load`, and `load_replay_epoch`.
  - **Load-time metadata filtering (`load` / `load_replay_epoch`):** `pre_filter` accepts only serializable
    `MetadataFilter` objects (`filter_by_metadata` declarative column predicates or named
    `MetadataFilter(name, version, predicate)`), evaluated upfront over manifest/Arrow metadata columns to build an
    exact index map. `(filter.to_dict(), selected_indices_sha256)` is hashed into `ExecutedConfig`, `CachePolicy`
    fingerprints, and `ReplayState.source_digest`; raw anonymous callables raise `TypeError`. Silent source skipping in
    v1 `fetch_ds` is removed—unreadable sources fail loudly with structured attribution
    `(source, split, record_id, path, worker_pid, stage)`.
- **Record & view identifier definitions:** `global_record_index` (`int64`) is the `0..N-1` post-filter slot inside the
  active `RecordSource` (or `-1` for sentinel pad rows); `record_id` (`str`) is the stable source/manifest identity;
  `row_id` (`int64`) is the 63-bit `stable_int64_hash` provenance key derived from `record_id` (mapping to
  `MetadataSidecar`); and `view_id` (`int64`) identifies a derived view matching static view descriptors on
  `PipelinePlan` (distinct from `LoaderOptions.view`, which selects an independent deterministic epoch/RNG stream).
- **Record-addressed host RNG (resume- and worker-count-invariant):** Let `run_seed = loader_options.seed`. Stochastic
  `HostTransform`s are adapted inside `justdata.core.engine` into deterministic `grain.transforms.Map` steps deriving
  per-record `PCG64` NumPy generators seeded from the coordinate tuple
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)` rather than Grain's positional `RandomMap`
  counter—guaranteeing identical host augmentations across mid-epoch slice resumes, `num_workers=0` vs. `N`, and any
  host count.

#### 4.2 IPC, Worker Threadpool Auto-Budgeting, `/dev/shm` Preflight & Metadata/Sidecar Semantics

- **Native Grain `MapDataset` collation & selective `SharedMemoryArray`:** `justdata.core.engine` composes Grain
  `MapDataset` -> lazy $O(1)$-memory stateless Feistel index mapping (`grain.experimental.index_shuffle` over virtual
  global slot index, never materializing an $O(N)$ `int64` index array) -> `.map(...)` -> `.batch(host_batch_size)` ->
  `.to_iter_dataset(ReadOptions(num_threads=1)).mp_prefetch(...)` (default `num_workers=4`, `per_worker_buffer_size=2`).
  Because panoptic/dense batches carry ~35–45 numeric leaves (geometry, target tables, metadata), the engine wraps only
  large array leaves (`nbytes >= 64 KiB`) in `SharedMemoryArray` while keeping scalar/1D leaves as inline NumPy
  arrays—capping shared-memory file descriptors (FDs) to 2–6 per in-flight batch (well below `ulimit -n = 1024`).
- **Auto-budgeted C-library thread clamping (`spawn`-safe, zero `os.environ` mutation):** When `num_workers > 0`, each
  worker derives its intra-op thread budget from the process CPU affinity divided by `num_workers` (unclamped when
  `num_workers == 0`, overridable via `LoaderOptions.intra_op_threads`). Rather than mutating main-process `os.environ`
  (which races with concurrent C++ `getenv` threads and misses Grain's lazy `__iter__()` spawn), Grain's
  `worker_init_fn` clamps BLAS/OpenMP pools, PyArrow worker/IO pools, and optional OpenCV threadpools (skipping OpenCV
  when `[vision]` is absent). Workers also verify the runtime device-package and GPU-context guards specified in Section
  1 both at startup and after unpickling the user's `RecordSource`/`HostTransform` graph.
- **`/dev/shm` preflight & profiling hooks:** On Linux, before spawning workers, `justdata.core.engine` checks estimated
  `num_workers * per_worker_buffer_size * estimated_shm_batch_bytes` against available `/dev/shm` free space and fails
  fast with remediation guidance instead of crashing with `SIGBUS`/`ENOSPC`. `justdata.core.engine` accepts an optional
  `trace_span` context-manager callback injected by `justdata.jax` (`jax.profiler.TraceAnnotation`) so `justdata.core`
  never imports `jax`.
- **`metadata_mode` and `MetadataSidecar` contracts:**
  - **`metadata_mode`:** `"none"` omits `batch["metadata"]`; `"numeric_only"` (default on `LoaderOptions`) preserves
    v1's string-stripping contract—omitting UTF-8 string leaves instead of auto-hashing them, retaining numeric leaves
    plus `row_id: int64` and `view_id: int64` (where `stable_int64_hash`, used for `row_id`, `view_id`, and
    `corruption_identity_hash`, derives a non-negative 63-bit signed `int64` from SHA-256); `"full"` (supported on
    `iter_host` only; raises `ValueError` on `iter_device` or `iter_ready`) attaches original Python string dictionaries
    joined in $O(B)$ in the main process via `source.get_record_metadata(idx)`. Workers send zero strings over IPC.
  - **`MetadataSidecar`:** Preserves v1's precomputed immutable constructors (`MetadataSidecar.from_metadata`,
    `from_inventory`), `row_fingerprint`/`view_fingerprint` stale-cache checks, and
    `write_jsonl(path, policy="resume"|"create"|"overwrite")`, mapping `row_id -> record_metadata` (from
    `source.get_record_metadata(idx)`) and `(row_id, view_id) -> view_metadata` (from static stage descriptors on
    `PipelinePlan`, such as active corruption name, version, and domain). Incremental updates during single-host
    iteration buffer in main-process RAM and flush once atomically on iterator `.close()` (preventing $O(N^2)$ disk
    rewrites). Whenever `topology.process_count > 1`, incremental file-backed `MetadataSidecar(path=...)` updates raise
    `ValueError` in favor of precomputed immutable sidecars (`MetadataSidecar.from_inventory` / `from_metadata`). During
    `iter_device`, `DevicePrefetcher` retains a small host-side `(global_record_index, view_id, padding_mask)` tuple
    alongside each prefetched device batch so sidecar updates never force a D2H sync stall.

### 5. Multi-Topology Sharding, Mesh-Agnostic Mixing, PRNG & `ReplayState` v2

- **`TopologySpec` & block-interleaved global-batch sharding:**
  - `TopologySpec(process_index: int = 0, process_count: int = 1, local_device_count: int = 1, data_shards: int | None = None, dp_process_index: int | None = None, dp_process_count: int | None = None)`
    is a JAX-free frozen dataclass in `justdata.core.specs` with derived properties
    `effective_data_shards = (process_count * local_device_count) if data_shards is None else data_shards`,
    `effective_dp_process_index = process_index if dp_process_index is None else dp_process_index`,
    `effective_dp_process_count = process_count if dp_process_count is None else dp_process_count`,
    `host_batch_size = global_batch_size // effective_dp_process_count`, and
    `B_local = global_batch_size // effective_data_shards` (validating `process_count >= 1`, `local_device_count >= 1`,
    `effective_data_shards >= 1`, `0 <= effective_dp_process_index < effective_dp_process_count <= process_count`, and
    `effective_data_shards % effective_dp_process_count == 0`).
    `justdata.jax.topology.topology_from_jax(mesh=None, data_axis=None)` populates it in the main process, deriving
    `(dp_process_index, dp_process_count)` directly from local `data_axis` device coordinates on 2D `(dp, mp)` meshes
    (raising `ValueError` if a host's `data_axis` coordinates are non-contiguous or uneven across hosts, or if
    `global_batch_size` is not divisible by `effective_data_shards` and `effective_dp_process_count`). Passing
    `topology=None` to `load`, `load_inventory`, or `load_replay_epoch` defaults to `topology_from_jax()`.
  - **Block-interleaved global-batch sharding with pre-stride sentinel padding & Repeated Augmentation (`R >= 1`):**
    Rather than contiguous $1/P$ slicing (which couples global batch membership to host count and makes post-shard
    seeking overshoot), `justdata.core.engine` computes `global_batches = ceil(N / global_batch_size)`
    (`N // global_batch_size` when `drop_remainder=True`) over the epoch's stateless Feistel permutation of `0..N-1`.
    Within each global batch, a bijective transposed `(batch, shard, local_slot)` schedule maps virtual slots across
    data shards (matching `timm` `RASampler`'s `N`-view truncation when `num_repeats = R > 1` and emitting sentinel `-1`
    beyond `N` under `drop_remainder=False`). Each data-parallel host rank (`effective_dp_process_index`) reads its
    strided slice of every global batch before worker-side `.batch(host_batch_size)`. Sentinel `-1` slots short-circuit
    around `RecordSource.__getitem__` and `HostStage` to emit a zeroed schema-template row (`padding_mask=False`,
    `supervision_valid=False` when present, `global_record_index=-1`). Because the transposed mapping is a bijection
    over each global batch, every host yields the exact same `global_batches` count (preventing multi-host tail-batch
    collective deadlocks), global batch `b` contains the identical multiset of `(global_record_index, repetition_index)`
    pairs across all topologies `D` (exact same ordered rows when `R == 1`), consecutive repeats `0..R-1` land on `R`
    distinct shards whenever `D >= R` (wrapping safely when `D < R`), `next_batch` seeking stays $O(1)$, and
    `count_real_examples` remains exact.
  - **Per-leaf `DevicePrefetcher` sharding, defaults & teardown:** When `sharding=None`, `iter_device` / `iter_ready`
    defaults to single-device placement when `effective_data_shards == 1`, a 1D data-axis `NamedSharding` across local
    devices on single-host multi-device runs, or raises `ValueError` requiring an explicit `NamedSharding` when
    `process_count > 1`; whenever `sharding` is supplied, startup asserts its batch-axis shard count equals
    `topology.effective_data_shards`. `DevicePrefetcher` constructs per-leaf shardings that shard rank `>= 1` `[B, ...]`
    leaves (including `sample_rate: int32[B]`, `waveform_length: int32[B]`, `padding_mask: bool[B]`) across the batch
    axis while replicating rank-0 scalars (`epoch`, `view`, `batch_index`). A background thread (`prefetch=2` default)
    performs async per-leaf device placement on single-host runs and process-local global array assembly with explicit
    global shapes on multi-host runs (`process_count > 1`). Shutdown uses an event-driven non-blocking drain loop that
    releases queued shared-memory arrays and propagates worker or H2D exceptions onto the consumer thread without
    deadlocking.
- **Mesh-agnostic `per_device` batch mixing (`[D, B_local, ...]` `vmap`) & coordinate-folded PRNG:**
  - Every host batch carries rank-0 `epoch: int32[]`, `view: int32[]`, `batch_index: int64[]` and rank-1
    `global_record_index: int64[B]` (plus `repetition_index: int32[B]` when Repeated Augmentation is active).
  - `DeviceStage` never calls `shard_map` or `jax.lax.axis_index` and requires no `Mesh` or `PartitionSpec` at compile
    time:
    - `per_sample` ops fold keys from `(key, epoch, view, global_record_index, repetition_index, op_index)` —
      bit-identical across any GPU or host count and independent across stacked stochastic ops.
    - `mixing_scope="per_device"` (default) reshapes `[B_global, ...] -> [D, B_local, ...]`
      (`D = topology.effective_data_shards`) and `jax.vmap`s the `padding_mask`-aware local mixer over shard indices
      `0..D-1`, folding `(key, epoch, view, batch_index, shard_id, op_index)` before reshaping back to
      `[B_global, ...]`. Under GSPMD `NamedSharding(mesh, P(data_axis, ...))` with `mesh.shape[data_axis] == D`, XLA
      lowers this to shard-local SPMD code with zero collectives (enforced by compiled HLO tests) and runs identically
      on 1 CPU, 1D DDP, and 2D FSDP/TP meshes.
    - `mixing_scope="global"` (opt-in) folds `(key, epoch, view, batch_index, op_index)` across the full global batch.
    - Every mixer (`Mixup`, `CutMix`, `WavMix`, `AudioMixup`, `AudioCutMix`, `BatchMixStyle`) honors `padding_mask`:
      valid rows sample partners strictly from `padding_mask == True` rows while padded rows stay zeroed/unchanged, and
      any shard with `<= 1` valid row executes an exact identity fallback with empty-shard guards in the inactive
      branch.
  - Callers pass constant `bundle.run_key` (derived from `run_seed` and `loader_options.view`); `DeviceStage` folds
    batch, sample, shard, and op coordinates into `bundle.run_key`, keeping `ReplayState` v2 self-contained without
    checkpointing running JAX keys.
- **Committed-batch `ReplayState` v2 (`schema="justdata.replay.v2"`):**
  - Returned and resumed via
    `justdata.load_replay_epoch(..., epoch=epoch_idx, state=saved_state) -> ReplayEpoch(bundle, state, remaining_batches, remaining_examples)`.
    The returned `bundle` is bound to `(state.epoch, start_batch=state.next_batch)`: `bundle.cardinality` stays
    `total_batches`, resumed `batch["batch_index"]` starts at `state.next_batch`, and `iter_*(epoch=None)` defaults to
    `state.epoch` (raising `ReplayError` if a mismatched `epoch != state.epoch` is passed). Callers commit completed
    steps explicitly via `state = state.with_next_batch(state.next_batch + 1)` and persist `state.to_json()`. Passing a
    `CachePolicy` with `allow_stochastic_freeze=True` over stochastic upstream ops to `load_replay_epoch` raises
    `ReplayError(status="unsupported_replay", reason="stochastic_cache_freeze")`.
  - Records `source_digest` (`AdmittedInventory.source_digest()` provides cryptographic content verification; unadmitted
    `hf:`/file `source_digest()` verifies metadata/cache fingerprints only), `config_digest`, `run_seed`, `epoch`,
    `view`, `global_batch_size`, `drop_remainder`, `total_batches`, `next_batch`, `mixing_scope`, `data_shards`, and
    generic `backend_versions: Mapping[str, str]` (core versions `python`/`grain`/`numpy`/`jax`/ `justdata` plus
    installed library versions declared by the active modality spec—keeping `justdata.core.replay` modality-neutral).
    All `ReplayState` fields except `next_batch` must match on resume, or `load_replay_epoch` raises
    `ReplayError(status="incompatible_replay", reason="state_mismatch")`.

### 6. Modality Architectures

#### 6.1 Vision (`justdata.vision.host` & `justdata.vision.device`)

- **Host decode, resize, `EvalViewConfig`, recorded geometry, compact targets, corruptions & restoration:**
  - Functional specialization by primitive (no swappable `ImageBackend` registry): **Pillow** for `uint8` image decoding
    and antialiased `timm`-parity bicubic/bilinear `box` crops/resizing; **OpenCV (`cv2`)** for multi-channel
    `float32 [H, W, C]` `restore_dense_scores` / `restore_dense_predictions` (`cv2.INTER_LINEAR`, matching TensorFlow's
    non-antialiased `half_pixel_centers=True` bilinear grid), spatial filters, morphological erosion, and float warps in
    `corruptions`; **pure NumPy (`np.float64`, `np.fft`)** for `poisson.py` (Poisson seamless region cloning via FFT
    DST-I).
  - Shared `justdata.vision.host.decode` enforces the 256 MiB raw-byte, 32,768 px dimension, and 64M-pixel Pillow header
    guards across *all* vision sources (`zenodo:`, `hf:`, `files.py`, `wilds:`), and `decode_mask_png` retains raw PNG
    IHDR header validation ahead of Pillow to reject paletted/RGB masks before decoding.
    `justdata.vision.host.sources.hf` casts image and mask columns with `Image(decode=False)` so raw `{bytes, path}`
    payloads always pass through `justdata.vision.host.decode` and `decode_mask_png` before Pillow decoding.
  - **Classification `EvalViewConfig` & `wilds:rxrx1` parity:** `VisionClassificationSpec` supports `EvalViewConfig`
    (`center_crop`, `resize_crop`, and 5/10-crop `multi_crop` emitting `[B, V, H, W, 3]` plus `view_metadata`, with
    `DeviceStage` `vmap`-ing over `V`), `random_rot90_hflip`, and `normalization_mode: Literal["mean_std", "per_image"]`
    (for `wilds:rxrx1` per-image per-channel standardization).
  - **Recorded geometry ("replayable dense segmentation") & valid masks:** `DenseGeometryConfig` and
    `PanopticGeometryConfig` execute coordinate sampling math in host `np.float64` while emitting `int32`/`bool` record
    fields (`original_size`, `resized_size`, `crop_box`, `post_padding`, `horizontal_flip`) in `sample["geometry"]` so
    identical warps replay across paired masks/modalities and `restore_dense_scores` slices off `post_padding` to
    `resized_size` before bilinearly upsampling logits back to `original_size` (spatial coordinate replay is distinct
    from `ReplayState` v2 mid-epoch cursor replay). Geometry emits two distinct masks:
    - `source_valid_mask: bool[H, W]`: `True` on pixels coming from the resized source image (excluding synthetic border
      padding, *including* annotation-ignore pixels—used for masked contrast statistics and `CONSTANT` border
      restoration).
    - `pixel_valid_mask: bool[H, W]`: stricter supervision mask (`source_valid_mask == True`, non-ignore label, and
      annotation available, also excluding void/crowd/overflow pixels in panoptic—used for loss computation and mask
      matching).
  - **Dense evaluation canvas, `original_mask` lookup & opt-in bucketed helper:** `VisionSegmentationSpec` and
    `VisionPanopticSpec` expose `eval_canvas: tuple[int, int] | None = None` (`None` defaults to the patch-aligned
    square derived from `eval_long_side`; callers may pass an explicit `(H, W)` rectangle such as `(576, 1024)` for 16:9
    LaRS)—giving 1 static `host_schema`, 1 XLA compilation, and single-cursor $O(1)$ `ReplayState` on every
    `PipelineBundle`. Batched dense evaluation omits variable-shape `original_mask` from static device batches; callers
    retrieve original-resolution ground-truth masks on host via the modality-scoped helper
    `justdata.vision.host.geometry.read_original_mask(source: RecordSource, index: int, *, key: str = "mask") -> np.ndarray`
    (returning materialized 2D integer ndarrays directly and, when unmaterialized PNG bytes/paths are stored, decoding
    `"mask"` via single-channel `decode_mask_png` and `"panoptic_mask"` via RGB or grayscale panoptic PNG decoding,
    working uniformly across `AdmittedInventory`, `FilePairRecordSource`, `ConcatRecordSource`, `hf:`, and custom
    `RecordSource`s; or `iter_host` at `global_batch_size=1` when `keep_original_mask=True`). Opt-in multi-aspect
    bucketing is implemented outside `host/` in `justdata.vision.eval_buckets` and lazily re-exported at
    `justdata.vision.load_bucketed_eval` with signature
    `load_bucketed_eval(source, split, spec, *, loader_options, buckets, data_dir=None, topology=None) -> list[tuple[tuple[int, int], PipelineBundle]]`
    (matching `justdata.load`), partitioning records using manifest `(H, W)` dimensions from `get_record_metadata`
    (omitting empty buckets consistently across hosts) into $K \le 6$ fixed-canvas bundles iterated in lockstep.
  - **Compact panoptic & semantic targets:** `panoptic_targets.py` and `semantic_targets.py` run all dynamic segment
    validation, sorting, overflow ranking, and merging on host NumPy, emitting 1D target arrays (`class_ids`,
    `segment_ids`, `is_thing`, `target_valid_mask`) plus a single 2D `target_index_map: int16[H, W]` (`0..count-1`, `-1`
    for void/unassigned)—cutting mask IPC and PCIe volume by `(T / 2)×` (`32×–64×` for panoptic `max_targets=64–128`;
    `1.5×` for 3-class LaRS semantic masks).
  - **Host-side original-coordinate restoration:** `restore_dense_scores` and `restore_dense_predictions` live in
    `justdata.vision.host.geometry` using OpenCV `cv2.INTER_LINEAR`, transferring compact logits D2H (up to `256×`
    smaller from a `patch_size=16` grid than canvas-resolution logits) with zero XLA recompilations; `vision.device`
    exposes only an optional static-shape `upsample_logits_to_canvas` helper.
  - **Host corruptions, auxiliary vision modules & bundle builders:** Per-sample vision corruptions—covering
    continuous-strength, severity-only, and legacy Mini-C operators—live in `justdata.vision.host.corruptions` alongside
    `compositing.py`, `horizon.py`, and `heatmaps.py`. All three vision corruption families bump their descriptor
    version hashed into `ExecutedConfig` to `2.0.0` because their underlying kernels change from TensorFlow to
    NumPy/OpenCV. JAX-bound `PipelineBundle` builders live outside `host/` at `justdata.vision.minic`
    (`create_minic_datasets`) and `justdata.corruptions` (`create_corruption_datasets`). Local vision datasets enter
    through `admit_inventory`, `justdata.vision.host.sources.files` (`FilePairRecordSource`, with
    `dense_views_from_files` returning JAX-free source + `HostTransform` components and bundle helpers in
    `justdata.vision.pipelines`), or any custom `RecordSource`. Remote/catalog sources decompose into `sources/hf.py`
    (with forced `Image(decode=False)`), `sources/zenodo.py` (preserving all v1.7.0 untrusted-archive thresholds,
    validation rules, and error types unchanged), `sources/tfds.py` (`[tfds]` `tfds.data_source()` wrapper), and
    `sources/wilds.py` (building path/metadata tables in the main process so `torch` is never imported in workers). The
    unused, unregistered v1 stub `src/justdata/vision/tasks/depth.py` is deleted.
- **Device pure-JAX photometrics, 4-family auto-augmentation & late mask expansion:**
  - Device photometrics (`ColorJitter`, `RandomGrayscale`, `Solarize`), DINOv2's fixed-`9×9`-support random-`sigma`
    `GaussianBlur` (`sigma in [0.1, 2.0]`, executed as an unconditional dense 2-pass separable 1D convolution), and
    DINOv2 asymmetric multi-crop PyTree transforms (consuming 2 stacked `uint8` arrays `global_crops` and `local_crops`)
    always execute in `justdata.vision.device`.
  - All sequential `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` layers preserve v1's **31-bin magnitude
    scale** (discrete magnitude indices `0..30`, matching `torchvision` parameterization) and execute in `[0, 255]`
    integer-quantized image space between layers so `Equalize`, `Posterize`, and `Solarize` preserve integer semantics
    regardless of layer order, running `uint8 -> float32 / 255.0` scaling and channel normalization once after all RA
    layers finish.
  - The 14-op RA/TA pool compiles into **4 loop-free parameterized pure-JAX auto-augmentation families** (1: 2×3 affine
    grid sample; 2: fused pointwise color/solarize/posterize; 3: 3×3 sharpness filter; 4: `AutoContrast` + scatter-free
    256-bin tiled equality-sum `Equalize` so `--xla_gpu_deterministic_ops=true` incurs zero atomic scatter
    serialization). The pre-implementation benchmark (Open Question 1) compares strictly **(a) unconditional loop-free
    dense 4-family pure-JAX RA/TA** against **(b) host CPU Pillow/OpenCV RA/TA**, locking **one permanent v2.0 RA/TA
    backend** (falling back to CPU Pillow/OpenCV only if GPU RA/TA exceeds 3% end-to-end training step time increase
    relative to a no-RA/TA `uint8 -> float32` baseline on ViT-B/16 and ResNet-50 or fails the throughput gate; custom
    sparse/Pallas `Equalize` kernels remain in `Future Improvements`). RA/TA geometric affine warps are forbidden on
    recorded-geometry (`VisionSegmentationSpec(recorded_geometry=True)`) and panoptic (`VisionPanopticSpec`) pipelines
    so `target_index_map` never desynchronizes from host-built 1D target tables; mask-synced affine RA/TA applies only
    to `VisionSegmentationSpec(recorded_geometry=False)` raw `mask` tensors (filling vacated pixels with
    `mask_fill_value`).
  - Dense recorded-geometry pipelines separate `photometric_distortion` (`photometric_kwargs`) from `color_jitter`
    (`color_jitter_kwargs`) on `DeviceStage`: in `photometric_distortion`, `adjust_contrast` computes its grayscale
    luminance mean strictly over `source_valid_mask` pixels with an empty-mask guard across *all* `image_pad_mode`
    settings—making contrast a pixelwise affine map conditioned solely on valid-region luminance that commutes with
    `"REFLECT"` and `"SYMMETRIC"` borders—and restores `image_pad_value` on `~source_valid_mask` when
    `spec.image_pad_mode == "CONSTANT"`. `color_jitter` remains unmasked post-geometry (matching v1). In addition, dense
    `uint8 -> float32` scaling restores exact `float32` `image_pad_value` on `~source_valid_mask` whenever
    `spec.image_pad_mode == "CONSTANT"` even when `photometric_distortion` is off, preventing `0.5/255` `uint8`
    quantization drift on fractional pad values.
  - `expand_target_index_map` executes at the **end** of `DeviceStage` (after all `per_sample` ops so 4D boolean masks
    never inflate intermediate HBM), expanding `target_index_map: int16[B, H, W]` into `targets["masks"]` while keeping
    `target_index_map` available for index-aware losses.

#### 6.2 Acoustic (`justdata.acoustic.host` & `justdata.acoustic.device`)

- **Host decoding, resampling, segmentation, `eval_views` & pure-NumPy corruptions:**
  - `hf_audio:` loads plain `datasets` with forced `Audio(decode=False)` (zero `torch`/`torchcodec`).
  - `AudioDecoder` (scoped to `justdata.acoustic.host.decoding`) routes WAV/FLAC/OGG through GIL-releasing `soundfile`
    (`libsndfile`) and optionally MP4/M4A/AAC/WebM through `av` (`[acoustic-ffmpeg]`), enforcing a 256 MiB / max-sample
    decoded audio budget via header inspection and bounded chunk reads before truncation.
  - Resampling uses `soxr` (`libsoxr`, GIL-releasing; TF resampler removed). Channel selection, segmentation/padding to
    fixed `input_duration` (zero-padding short clips below the minimum center-reflect STFT length so center-reflect
    framing never fails), and variable-length waveform augmentations run on host, emitting static-shaped `float32`
    waveforms `[B, T]` (or `[B, T, C]`) plus `waveform_length: int32[B]`. For AST presets, host framing sizes the static
    waveform buffer to cover the full sample span of `target_length` Kaldi frames (clamping `waveform_length` to the
    buffer length), ensuring all `target_length` fbank frames survive H2D intact without truncating AudioSet, ESC-50, or
    SpeechCommands spectrograms.
  - **`eval_views` parity:** `multi_crop` runs per-sample inside `host_augment` emitting `[B, V, T]` (preserving v1.7's
    `[B, V, ...]` per-clip grouping with `DeviceStage` `vmap`-ing over `V`, zero startup scan). Matching v1.7's
    contract, `sliding` is exposed solely via the direct host helper (`generate_eval_views`) and rejected
    unconditionally in static batched `PipelineBundle`s (deferring manifest-indexed pre-shard window expansion to
    `Future Improvements`).
  - **Pure-NumPy audio corruptions (`waveform` vs. `spectrogram`):** All per-sample audio corruption operators live once
    in pure NumPy inside `justdata.acoustic.host.corruptions` (zero `scipy`, zero JAX duplication). The
    evaluation/benchmark builder `create_audio_corruption_datasets` lives outside `host/` at
    `justdata.acoustic.corruptions`. With `corruption_domain="waveform"`, it inserts the corruption into `host_augment`.
    With `corruption_domain="spectrogram"`, it materializes the full deterministic eval `DeviceStage` once via
    `justdata.jax.etl` into a caller-supplied `cache: CachePolicy` (or quota-bounded `CachePolicy` at `cache_dir: Path`,
    never unmanaged temporary files, matching v1 post-postprocess semantics), applies host NumPy
    `apply_audio_corruption` to `sample["features"]`, and attaches an empty `DeviceStage(())` to each returned
    `PipelineBundle`—zero `jax.pure_callback`.
  - `justdata.acoustic.host.sources.dcase2025` keeps DCASE 2025 record sources, manifest parsers, `SplitLeakageError`,
    and `assert_stats_allowed` strictly JAX-free, while `justdata.acoustic.dcase2025` outside `host/` re-exports those
    symbols and exposes `make_source_dataset` and `make_target_dataset` via `justdata.jax.loader.load` (preserving all
    v1.7.0 source/target split-safety rules and error types unchanged).
- **Device ordered `DeviceOp` acoustic pipelines & golden-certified frontends:**
  - Static STFT windows (Hann/Povey, constructed in `np.float64` on host before casting to `float32`) and
    Kaldi/Slaney/HTK mel filterbanks are precomputed once at compile time as frozen constants.
  - Because `DeviceStage` is an ordered tuple of typed `DeviceOp`s, pre-STFT `WavMix` (updating `waveform_length` to the
    maximum of the two mixed clip lengths) and AST `ast_mix_waveforms` (preserving the primary clip's length,
    padding/cropping the partner to match, and subtracting masked mean over the valid primary span before and after
    mixing per v1 `compat/ast.py`) execute *before* nonlinear STFT/fbank and automatically reject `device_frontend`
    caching via `is_stochastic` prefix checks. AST follows its exact sequence: `ast_kaldi_fbank` (computing
    `waveform_length`-masked DC removal over valid samples and zero-masking frames past `waveform_length`'s valid
    `pad_end=False` frame count to `0.0` instead of `log(eps)`) -> `ast_pad_or_crop_fbank`
    (`cutpoint="device_frontend"`) -> `ast_specaugment` -> `ast_normalize_fbank` -> `ast_add_noise_and_roll`.
  - All five golden-certified frontend families (`AST`, `EfficientAT/DyMN`, `PaSST`, `CED HF`, `PANNs Cnn14`) plus
    `STFT`, `Mel`, `LogMel`, `MFCC`, `PCEN` (`jax.lax.scan`), and `Kaldi fbank` enforce
    `precision=jax.lax.Precision.HIGHEST` on spectrum-by-mel matmuls. `SpecAugment`, `Patchout`, feature normalization,
    and `[D, B_local]` `padding_mask`-aware `AudioMixup`/`AudioCutMix`/`BatchMixStyle` execute in
    `justdata.acoustic.device`. Modality-neutral
    `justdata.jax.stats.compute_feature_stats(bundle, *, feature_key, axes, groupby=None, cutpoint=None)` requires
    `bundle.mode == "eval"` and `bundle.topology.process_count == 1` (failing fast with `ValueError` otherwise so
    `HostStage` and `DeviceStage` are deterministic and `drop_remainder=False` retains tail examples), drives
    `HostStage` followed by `jax.jit` over the `DeviceStage` prefix through `cutpoint` top-down via `justdata.jax.etl`
    (running the full eval `DeviceStage` when `cutpoint=None` and masking out `padding_mask == False` rows, supporting
    Vision `feature_key="image"`, `axes=(0, 2, 3)` directly), joins string `groupby` keys in the main process via
    `get_record_metadata`, and feeds `justdata.core.stats`'s pure-NumPy `np.float64` Welford/Chan consumer (returning
    `np.float32` `mean`/`std` dicts).
    `justdata.acoustic.stats.compute_feature_stats(bundle, *, feature_key="features", axes=("time",), groupby="device", cutpoint="device_frontend", allow_override=False)`
    is a thin split-guarded wrapper (defaulting `feature_key="features"` because every acoustic frontend emits
    `"features"` at `cutpoint="device_frontend"` before final `output_key` layout remapping) validating split(s)
    recorded in `bundle.config` via `assert_stats_allowed(split, allow_override=allow_override)` before delegating.

### 7. Storage Format (`justdata.core._storage`), Inventory vs. Cache Boundary & Numerical Similarity Contract

- **Inventory vs. Cache conceptual boundary:**
  - `AdmittedInventory` (`admit_inventory`, `justdata.inventory.v2`) is an **immutable, standalone source-of-truth
    dataset snapshot** that validates expected SHA-256 asset digests, preserves stable `record_id` provenance after
    original upstream archives are removed, runs post-decode/post-validation
    `selection: InventoryFilter | Sequence[InventoryFilter] | None = None`, and emits **declared filter reporting** in
    `report.json` (while `load_inventory`, `load`, and `load_replay_epoch` reject `pre_filter` on admitted inventories).
  - `CachePolicy` (`justdata.cache.v2`) is an **ephemeral, stage-keyed acceleration cache** on local SSD that skips
    repeated decode/resample/frontend work and invalidates only when upstream inputs or stages change.
- **Arrow IPC v2 schema (`justdata.core._storage`):**
  - Replaces `core/_records.py` with a single uncompressed Arrow IPC layout (optional LZ4/Zstd compression is deferred
    to `Future Improvements`). Scalar/metadata columns live in a separated `metadata.arrow` file (enabling fast
    vectorized `pre_filter` scans and main-process `get_record_metadata(idx)` joins for `groupby`, `MetadataSidecar`,
    and `iter_host(metadata_mode="full")` on cache hits), while variable-shape ndarrays (`image`, `mask`, `waveform`)
    live in binary `records.arrow` with dtypes and nested PyTree key paths in `manifest.json`, opened via memory-mapped
    Arrow IPC for zero-copy $O(1)$ reads (`mmap: bool = True` may be set to `False` on network filesystems).
  - In-place mutation of `records.arrow` is forbidden: builds write to a sibling temp directory under non-blocking
    `filelock` and publish via atomic `os.replace`. Verification runs once in the **main process** before spawning
    workers (workers skip re-hashing on lazy `mmap` open): `open_inventory` (default `verify_sha256=True`) and
    `inspect_cache` perform full byte-size + SHA-256 verification, while `CachePolicy` open runs fast $O(1)$ manifest,
    byte-size, and Arrow magic/footer checks.
  - **Exception attribute contract:** Preserving existing v1 exception attributes (`src/justdata/core/cache.py`,
    `src/justdata/core/inventory.py`, `src/justdata/core/replay.py`), `CacheError` reports machine-readable errors on
    `.code` (`"unsupported_v1_format"`, `"stochastic_upstream"`, `"quota_exceeded"`, `"concurrent_multihost_build"`),
    `InventoryLoadError` reports on `.issue["code"]` (`"unsupported_v1_format"`), and `ReplayError` reports on `.reason`
    (`"unsupported_v1_format"`, `"state_mismatch"`, `"stochastic_cache_freeze"`). Opening v1 `records.tfrecord` /
    `justdata.inventory.v1` / `justdata.cache.v1` / `justdata.replay.v1` artifacts fails immediately with
    `"unsupported_v1_format"` on the respective exception attribute.
- **Eager auto-gated stage-typed `CachePolicy` cutpoints & multi-host behavior:**
  - `CachePolicy(path: Path, *, cutpoint: Literal["auto", "host_preprocessed", "host_ready", "device_frontend"] = "auto", max_bytes: int, max_examples: int, mmap: bool = True, allow_stochastic_freeze: bool = False)`.
    All Arrow IPC caches materialize **eagerly** in canonical `0..N-1` record order prior to shuffled/sharded iteration
    (`justdata.core.cache` streaming `0..N-1` through Grain workers for host cutpoints; `justdata.jax.etl` driving
    `HostStage` followed by `jax.jit` over the `DeviceStage` prefix through `cutpoint` directly into
    `justdata.core._storage` for `"device_frontend"`), raising `CacheError(code="quota_exceeded")` if `max_bytes` or
    `max_examples` is exceeded.
  - Cache fingerprints hash only the upstream inputs and stage plan through `cutpoint` (`source_digest`,
    `pre_filter_digest`, upstream stage plan JSON through `cutpoint`, and `upstream_backend_versions`) so changing
    training seed, worker count, batch size, device count, or downstream augmentations (`Mixup`, `SpecAugment`) never
    invalidates an upstream deterministic cache. Whenever `allow_stochastic_freeze=True` freezes one or more
    `is_stochastic=True` upstream ops, eager materialization in `load()` binds to `epoch = 0`, hashes
    `(run_seed, 0, view)` into the fingerprint, and rejects `iter_*(epoch != 0)` with `ValueError`.
  - `"auto"` selects the latest deterministic boundary: `"host_preprocessed"` when `host_augment` contains any
    `is_stochastic=True` op (caching decoded RGB images or resampled waveforms prior to stochastic crops and host
    augmentations); `"host_ready"` for deterministic vision pipelines (preserving 4× `uint8` compactness) and for
    deterministic-host acoustic pipelines *with* pre-STFT `WavMix`; `"device_frontend"` for deterministic-host acoustic
    pipelines without pre-STFT `WavMix`. Requesting a cutpoint downstream of any `is_stochastic=True` op fails fast with
    `CacheError(code="stochastic_upstream")` unless `allow_stochastic_freeze=True`.
  - For `"device_frontend"`, `justdata.jax.etl` executes single-host local `jax.jit` over `jax.local_devices()`,
    unbatches outputs, and strips `padding_mask == False` tail rows before writing per-record Arrow IPC. `CachePolicy`
    builds are scoped to node-local SSD under non-blocking `filelock`: on multi-host clusters (`process_count > 1`),
    hosts reuse an already-materialized shared cache directly (or build independently on node-local SSD paths), and fail
    fast with `CacheError(code="concurrent_multihost_build")` if multiple hosts miss simultaneously on the same shared
    path.
- **Numerical similarity & certification tolerances (v2.0 vs. v1.7.0 & external oracles):**

| Component / Family                                                | Reference Oracle                                              | Verification Contract                                                                                                                                                                                                                                                                                                                             |
| :---------------------------------------------------------------- | :------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 5 acoustic frontend families (23 tests)                           | Unmodified `tests/acoustic/golden/` external oracles          | Pass 23/23 acoustic golden tests (26/26 total golden tests with 3 vision Poisson tests via `check_report.py --expected 26`, zero skips) at certified tolerances with `jax.lax.Precision.HIGHEST`.                                                                                                                                                 |
| Poisson seamless cloning (3 tests)                                | OpenCV 5 `cv2.seamlessClone` (`tests/test_golden_poisson.py`) | Pass all 3 golden tests at existing tolerance in host `np.float64` (`np.fft`, passing `mask.copy()` because OpenCV 5 mutates masks in-place).                                                                                                                                                                                                     |
| Deterministic cast, scale, channel norm, layout                   | v1.7.0 TensorFlow reference                                   | `atol <= 1e-6` (`float32`).                                                                                                                                                                                                                                                                                                                       |
| Geometry coordinates & Welford `compute_feature_stats`            | v1.7.0 `float64` reference                                    | `atol <= 1e-12` (host `np.float64`).                                                                                                                                                                                                                                                                                                              |
| Vision resizers, dense replay/restoration, continuous corruptions | v1.7.0 reference snapshots (Pillow/OpenCV vs. TF)             | `0` `uint8` diff on pinned Pillow bicubic/bilinear `center_crop` vs. `timm`; max pixel diff `<= 1/255` or `PSNR >= 45 dB` for RGB `replay_dense_geometry`; `atol <= 1e-4` (`float32`) for OpenCV `restore_dense_scores` logits vs. v1.7 TF eager `tf.image.resize`; `PSNR >= 35 dB` and exact severity-curve monotonicity for v2.0.0 corruptions. |
| Stochastic augmentations (`RA`/`TA`/`Mixup`/DINOv2/`SpecAugment`) | v1.7.0 physical bounds & statistical distributions            | Identical 31-bin (`0..30`) physical parameter formulas and empirical distribution parity (RNG changes from TF Philox to PCG64/JAX Threefry; `photometric_distortion` computes contrast mean on post-crop `source_valid_mask` pixels rather than pre-crop full-image pixels).                                                                      |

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

### Alternative D: Naive 14-Branch GPU `RandAugment`/`TrivialAugment` via `vmap(lax.switch)`

- **Pros:** Direct 1:1 port of v1.7's 14 separate augmentation primitives into JAX with minimal restructuring.
- **Cons:** Under `jax.vmap`, `jax.lax.switch` over 14 heterogeneous ops lowers into evaluating all 14 branches for
  every sample in the batch and masking the output—14× wasted compute per layer (~28× for 2-layer `RandAugment`) plus
  large XLA compile times.
- **Reason for Rejection:** Replaced by the loop-free dense 4-family pure-JAX auto-augmentation kernel with scatter-free
  tiled equality-sum `Equalize` (benchmarked against host CPU Pillow/OpenCV RA/TA per Open Question 1).

### Alternative E: Keep All Per-Sample Image Auto-Augmentation and Photometrics on CPU (`RandAugment` + DINOv2 on CPU)

- **Pros:** Avoids GPU compute overhead for `Equalize` histograms and `GaussianBlur` masking, keeps Pillow/OpenCV
  image-domain semantics, and keeps the JAX device stage minimal (`cast/normalize`, `Mixup`/`CutMix`, `RandomErasing`,
  acoustic frontends).
- **Cons:** Leaves heavy photometric and affine math on CPU Grain workers (bottlenecking throughput on CPU-starved
  GPU/TPU nodes) and forfeits XLA kernel fusion with post-policy `uint8 -> float32` scaling and normalization.
- **Reason for Rejection:** CPU-bound photometric and affine execution restricts host scaling on accelerator-dense nodes
  and prevents post-policy XLA fusion; pointwise photometrics and DINOv2 therefore remain on JAX device, while CPU
  Pillow/OpenCV serves as the permanent fallback for RA/TA only if the Open Question 1 benchmark shows GPU RA/TA exceeds
  3% step-time increase (relative to a no-RA/TA `uint8 -> float32` baseline) or misses the throughput gate.

### Alternative F: Leaner v2.0 Core MVP Deferring Corruptions, Panoptic, DCASE, and WILDS to v2.1+

- **Pros:** Shorter path to an initial v2.0 release for standard classification and DINOv2 training loops in
  `Equimo`/`rollfast`.
- **Cons:** Forces concurrent maintenance of two incompatible runtime stacks (`1.x` TensorFlow for dense, panoptic,
  corruption, and DCASE/acoustic users alongside `2.0` Grain/JAX), fragments downstream upgrades, and prevents
  validating shared `justdata.core` cross-modal contracts until both modalities are migrated.
- **Reason for Rejection:** Dual-stack maintenance cost and deferred cross-modal validation outweigh the shorter initial
  MVP path; vertical-slice delivery on a `v2` branch while `1.x` stays frozen achieves full parity incrementally.

### Alternative G: Third-Party Augmentation Wrappers (`albumentations`, `dm-pix`, `optax`)

- **Pros:** Offloads primitive implementation code for standard vision augmentations and label smoothing to external
  packages.
- **Cons:** Under this v2.0 design's dependency policy—reusing third-party packages only for complex,
  performance-critical C/SIMD media, DSP, or columnar I/O primitives—none qualify: `albumentations` pulls a large
  transitive dependency tree for CPU augmentations superseded by either the 4-family pure-JAX kernel or the existing
  Pillow/OpenCV `[vision]` dependencies if CPU RA/TA is selected; `dm-pix` adds dependencies while lacking 4-family
  canonical RA/TA and `source_valid_mask`-aware dense photometrics; and `optax` is unnecessary for a few lines of
  `jax.numpy` label smoothing.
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
  `CachePolicy` v2, while `grain.sources.ArrayRecordDataSource` remains usable through a thin `RecordSource` adapter
  adding `source_digest()` and `get_record_metadata(index)`.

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
- **Reason for Rejection:** Native Grain `SharedMemoryArray` behind `justdata.core.engine` meets FD and throughput
  budgets without maintaining custom IPC lifecycle code.

______________________________________________________________________

## Risks & Mitigations

| Risk / Architectural Limit                                                         | Impact                                                                                                                                                                | Mitigation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| :--------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Pre-1.0 Google Grain API & multiprocessing churn**                               | Breaking `grain` API or SHM/worker changes could destabilize host execution across upgrades.                                                                          | Isolate all `grain` imports inside `justdata.core.engine` and pin a `<major>.<minor>` upper bound in `pyproject.toml`.                                                                                                                                                                                                                                                                                                                                                                                         |
| **`pyarrow.memory_map` `SIGBUS`, startup hash cost & multi-host cache collisions** | Truncating a mapped `records.arrow` kills workers with `SIGBUS`; per-open SHA-256 stalls multi-hundred-GB caches; concurrent multi-host builds on a shared path race. | Forbid in-place mutation (sibling temp dir + atomic `os.replace`), verify once in the main process (full SHA-256 on `open_inventory` / `inspect_cache`; fast $O(1)$ manifest/size/footer checks on `CachePolicy` open), expose `mmap=False` for network filesystems, and scope `CachePolicy` builds to node-local SSD under non-blocking `filelock` (reusing pre-materialized shared caches directly, or failing fast with `CacheError(code="concurrent_multihost_build")` on simultaneous multi-host misses). |
| **Untrusted media decode bombs across all vision & audio sources**                 | Decompression bombs in `hf:`, local files, `wilds:`, or WAV/FLAC/MP4 streams could OOM workers before truncation.                                                     | Force `Image(decode=False)` in `vision.host.sources.hf` and `Audio(decode=False)` in `acoustic.host.sources.hf`, enforce 256 MiB / 32,768 px / 64M-pixel Pillow guards in shared `justdata.vision.host.decode`, and enforce a 256 MiB / max-sample decoded audio budget via header inspection + bounded chunk reads in `justdata.acoustic.host.decoding`.                                                                                                                                                      |
| **`/dev/shm` leaks on `SIGKILL` & `DevicePrefetcher` teardown deadlocks**          | `weakref.finalize` cannot run on `SIGKILL` or C segfaults; consumer exceptions can block background prefetch enqueues indefinitely.                                   | Reclaim segments on normal/exception exit via `.close()` + `weakref.finalize`, enforce Linux `/dev/shm` preflight caps before worker launch, and tear down `DevicePrefetcher` with an event-driven non-blocking drain loop that re-raises worker/H2D exceptions on the consumer thread.                                                                                                                                                                                                                        |
| **Spawned-worker JAX imports (`__main__` scripts or Grain `tree_lib`)**            | Custom host classes in a JAX-importing `__main__` script or Grain v0.2.14+'s `tree_lib` could load `jax` and initialize CUDA inside workers.                          | Enforce static `ruff TID251` + subprocess import tests on host packages, assert device packages (`justdata.jax`, `*.device`) stay absent after worker unpickle, and verify Grain `tree_lib` in Open Question 2 (setting `JAX_PLATFORMS=cpu` in `worker_init_fn` and asserting zero GPU/TPU XLA backends initialized if `grain` imports `jax.tree_util`).                                                                                                                                                       |
| **HBM OOM under `prefetch=2` & worker-side batching latency/RAM**                  | Large DINOv2/1024px batches inflate HBM with 2 in-flight buffers; worker-side `.batch(host_batch_size)` serializes first-batch decode on one worker.                  | Expose `prefetch=1` escape hatch on `iter_device()`, wrap only `>= 64 KiB` leaves in `SharedMemoryArray` (capping SHM FDs to 2–6/batch), and document `num_workers=4, per_worker_buffer_size=2` defaults and memory tuning.                                                                                                                                                                                                                                                                                    |
| **Removal of post-index dynamic `filter_fn` & lazy cache mode**                    | Pipelines filtering on decoded tensor values or relying on v1 in-graph lazy caching require migration.                                                                | Provide load-time serializable `MetadataFilter` (`pre_filter`), admission-time post-decode `InventoryFilter`, and eager canonical Arrow IPC `CachePolicy` builds, preserving exact cardinality and $O(1)$ seeking.                                                                                                                                                                                                                                                                                             |
| **TFDS `ArrayRecord`-only scope & Python 3.13/NixOS `array-record` wheel lag**     | TFRecord-only TFDS datasets do not load without conversion; `array-record` wheels may lag new Python releases or NixOS.                                               | Keep `[tfds]` strictly optional; document `[hf]` and `admit_inventory` Arrow IPC as primary zero-TF paths when `array-record` is unavailable on a target platform.                                                                                                                                                                                                                                                                                                                                             |
| **GPU RA/TA performance regression & multi-host tail stalls**                      | Deterministic GPU ops could add >3% step overhead on sparse RA/TA ops; uneven tail batches deadlock multi-host collectives.                                           | Lock one permanent v2.0 RA/TA backend (unconditional dense 4-family pure-JAX vs. host CPU Pillow/OpenCV) via the Open Question 1 benchmark before Vision implementation; pre-stride sentinel `-1` padding guarantees identical batch counts across all hosts.                                                                                                                                                                                                                                                  |

______________________________________________________________________

## Non-Functional Requirements

### Performance & Scalability

- **Non-regression bar (hard gate):** Evaluated via a fixed benchmark matrix across warm-cache and cold-disk reads at
  matched `global_batch_size` and worker/CPU budgets on ImageNet-224 (classification + RSB A2), DINOv2 10-crop SSL, and
  DCASE 32 kHz acoustic benchmarks (including lightweight EfficientAT/MobileNet step time to account for GPU STFT
  compute) on single-GPU and multi-GPU setups. The hard pass/fail gate compares always-deterministic v2.0 against
  **unthrottled `v1.7.0 (deterministic=False)`** (the faster v1.7 mode), while `v1.7.0 (deterministic=True)` is
  additionally measured and reported to quantify determinism speedup:
  - Input throughput (samples/sec) must be **`>= v1.7.0 (deterministic=False)`**.
  - Host-wait latency, H2D-wait latency, and end-to-end Equinox training step time must be
    **`<= v1.7.0 (deterministic=False)`**.
  - Multi-host input throughput (samples/sec per host) must retain **`>= 90%`** per-host scaling efficiency from 1 to
    $P$ hosts at constant `host_batch_size`, with zero cross-device collectives in default `per_device` mixing (enforced
    by compiled HLO tests).
- **Bandwidth and memory bounds:** Image batches cross IPC and PCIe as `uint8` (4× smaller than `float32`); panoptic and
  semantic batches cross as 2D `int16` `target_index_map` (`(T / 2)×` smaller than 4D boolean masks per Section 6.1) and
  expand at the end of `DeviceStage`; dense evaluation transfers compact logits D2H (Section 6.1) for host restoration.
  A Linux `/dev/shm` free-space preflight check bounds host shared memory, and `DevicePrefetcher` caps in-flight HBM
  buffers (default `prefetch=2`, configurable to `1` for large DINOv2/1024px batches).
- **Bounded XLA compilations:** Every `PipelineBundle` has one immutable `host_schema` and `device_schema` and triggers
  1 XLA compilation for `DeviceStage` (opt-in `load_bucketed_eval` runs $K \le 6$ independent single-shape bundles).

### Security & Data Integrity

- **Untrusted media & storage protections:** Preserve all v1.7.0 thresholds, validation rules, and error types unchanged
  for Zenodo origin pinning, HTTP timeouts, archive and extracted-size caps, member-count limits, path-traversal and
  symlink rejection, raw PNG IHDR mask validation, SHA-256 manifest digests, and atomic temp-directory renames. Force
  `Image(decode=False)` on `hf:` and `Audio(decode=False)` on `hf_audio:`, extend the 256 MiB / 32,768 px / 64M-pixel
  Pillow header guards to all vision sources, enforce 256 MiB / max-sample audio decode budgets in
  `justdata.acoustic.host.decoding`, and verify Arrow IPC integrity in the main process prior to `pyarrow.memory_map`
  (`verify_sha256=True` default on `open_inventory`).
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

- **Rollout:** Freeze a `1.x` maintenance branch before starting v2.0 work. Build v2.0 on a dedicated branch via
  pre-implementation validation gates followed by six vertical slices (`Slice 0` Build/CI -> `Slice 1` Core & JAX ->
  `Slice 2` Vision classification and SSL -> `Slice 3` Vision Dense/Panoptic & Corruptions -> `Slice 4` Acoustic, Golden
  & TF Dependency Cutover -> `Slice 5` Cross-Modal Parity, Benchmarks, Examples & Docs), with each slice passing its own
  unit tests and static checks before moving to the next.
- **Backward incompatibility handling:** v2.0 bumps all persisted schema identifiers (`justdata.inventory.v2`,
  `justdata.cache.v2`, `justdata.replay.v2`, `ExecutedConfig` `schema_version=2`, corruption descriptors `2.0.0`) and
  namespaces v2 preset hashes so v1 and v2 experiments never collide. Opening v1 artifacts fails immediately with
  `"unsupported_v1_format"` (Section 7).
- **Rollback:** Downstream users requiring TensorFlow or v1 APIs pin `justdata>=1.7,<2.0` from the frozen `1.x` branch.

______________________________________________________________________

## Additional Resources

- [AGENTS.md](../../AGENTS.md) — Repository invariants, pinned `uv@0.11.16` lockfile procedure (prevents unrelated
  marker churn), and `devenv` CLI/lock alignment rules (prevents CI Nix store lock hangs).
- [README.md](../../README.md), [vision.md](../vision.md), [acoustic.md](../acoustic.md),
  [dcase2025.md](../dcase2025.md), [inventory.md](../inventory.md), [presets.md](../presets.md), and
  [golden_tests.md](../golden_tests.md) — Current v1.7.0 contracts, security limits, and certification specifications.

## Future Improvements

- **Footer-indexed stateless super-block Parquet streaming:** If uncached remote `hf://` Parquet shards or tar streams
  are added post-v2.0, cache Parquet file footers once, permute row groups into fixed-row-count super-blocks, and apply
  stateless Feistel permutation per super-block so sequential I/O retains exact sharding and $O(1)$ `ReplayState`
  resume.
- **Optional Arrow IPC cache compression (LZ4/Zstd):** If post-v2.0 profiling identifies disk capacity bottlenecks on
  large audio or feature caches, add opt-in per-record LZ4/Zstd Arrow IPC compression alongside the uncompressed
  zero-copy default.
- **Manifest-indexed batched `sliding` acoustic `eval_views`:** Extend `sliding` evaluation views beyond the direct host
  helper `generate_eval_views` to static batched `PipelineBundle`s via a pre-shard window index table built from
  manifest sample counts with deterministic `row_id`/`view_id` mapping and `ReplayState` tracking.
- **Custom sparse/Pallas GPU/TPU kernels for `Equalize` or tiled vision ops:** If post-v2.0 profiling identifies
  histogram computation or high-resolution affine warps as a bottleneck under deterministic XLA flags, custom sparse or
  Pallas kernels can replace the dense pure-`jax.numpy` kernel behind the same `DeviceOp` contract.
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

Implementation executes on a dedicated `v2` branch after tagging and freezing the `1.x` maintenance branch. Every file
touched across build/CI, `src/`, `tests/`, `benchmarks/`, `examples/`, and `docs/` is enumerated below in vertical-slice
order (Slice 0 through Slice 5). To keep `uv run ty check src/` and the full `uv run pytest` suite passing at the end of
every slice, Slice 0 through Slice 3 follow a **uniform additive coexistence contract** ahead of a **single atomic
cutover in Slice 4**:

- Slice 0 adds v2 runtime dependencies and Ruff `TID251` while retaining transitional TensorFlow, `tensorflow-datasets`,
  `librosa`, `torch`, `torchcodec`, `datasets[audio]`, and `replace-imports-with-any = ["tensorflow.**"]`.
- Through Slice 3, all 115 legacy TensorFlow files (9 `core/`, 45 `vision/`, 2 `audio/`, and 59 `acoustic/`), all legacy
  v1 public symbols and registries in shared `core/*.py`, `vision/*.py`, and `src/justdata/corruptions.py`, and all
  existing v1 helpers in `tests/conftest.py`, `tests/loader_harness.py`, and `tests/augmentation_harness.py` remain
  intact. Breaking same-name core replacements (`inventory`, `cache`, `replay`) stage in
  `src/justdata/core/_inventory_v2.py`, `src/justdata/core/_cache_v2.py`, and `src/justdata/core/_replay_v2.py` during
  Slices 1–3 so unmigrated v1 callers and tests continue running without symbol collisions.
- Slice 4 promotes `_inventory_v2.py`, `_cache_v2.py`, and `_replay_v2.py` into `src/justdata/core/inventory.py`,
  `src/justdata/core/cache.py`, and `src/justdata/core/replay.py`, deletes all 115 legacy TensorFlow files, migrates all
  remaining v1 test suites, and switches packaging, `ty`, `tests/test_import_firewall.py`, and CI checks to
  zero-TensorFlow enforcement.
- `EGM.md` files under `src/justdata/**/` are per-directory Elephant-Goldfish Model (EGM) architecture blueprints
  documenting each package's exported interface, invariants, side effects, and subdirectory boundaries.

### Stage 0 Pre-Implementation Validation Gates (Must Pass Before Slice 0)

All four Stage 0 gates execute in disposable scratch scripts before Slice 0 begins:

1. **Packaging, NixOS Wheel & Grain Worker Isolation Gate:**
   - Verify `grain`, `numpy`, `pyarrow`, `jax`, `filelock`, `threadpoolctl`, `pillow`, `opencv-python-headless`,
     `soundfile`, `soxr`, and optional `av` / `array-record` resolve without dependency conflicts under `devenv.nix` and
     `uv@0.11.16` across Python 3.11–3.13 (including `[tool.uv] conflicts = [[{"extra": "golden"}, {"extra": "wilds"}]]`
     for extra-scoped `pytorch-cpu` resolution) with no `tensorflow`, `torch`, or `torchcodec` transitive dependencies
     in base, `[vision]`, `[acoustic]`, or `[hf]`.
   - If optional `array-record` lacks compatible wheels on Python 3.13 or NixOS, scope `[tfds]` to
     `array-record; sys_platform == "linux" and python_version < "3.13"` without blocking Slice 0.
   - Inspect `sys.modules` and initialized XLA backends inside a spawned Grain `mp_prefetch` worker with `jax` installed
     and `JAX_PLATFORMS=cpu` set in `worker_init_fn`: record whether `grain._src.core.tree_lib` imports `jax.tree_util`
     and confirm `[k for k in jax.extend.backend.backends() if k != "cpu"] == []`, preventing GPU/TPU context
     initialization in workers.
1. **Hugging Face PyTorch-Free Audio Decode Gate:** Confirm `datasets` `Audio(decode=False)` -> `soundfile`
   (WAV/FLAC/OGG) and optional `av` (MP4/M4A/AAC/WebM) execute inside spawned Grain workers with no `torch` imports.
1. **Acoustic Golden Parity Gate:** Prototype the 5 pure-JAX acoustic frontends (`jax.lax.Precision.HIGHEST`, host
   `np.float64` precomputed windows and mel filterbanks, AST static waveform buffer sizing covering all `target_length`
   Kaldi frames per Section 6.2, `waveform_length`-masked AST DC removal, and `valid_frames` zero-masking) and verify
   **all 23 acoustic golden tests** (17 frontend/pipeline + 6 fixture-policy in `tests/acoustic/test_golden_*.py`)
   against the unmodified external-oracle fixtures in `tests/acoustic/golden/`.
1. **Throughput & Pure-JAX RA/TA Gate:**
   - Run a standalone prototype benchmark script over local-SSD synthetic fixtures (2,048 256×256 JPEG images and 2,048
     32 kHz 10 s WAV clips; 50 warmup + 200 timed steps across `B_local` in `(64, 128, 256)`) comparing v1.7.0
     TensorFlow (`deterministic=False` hard gate plus `deterministic=True` reference) against the v2.0 prototype on
     ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz (including EfficientAT/MobileNet step time) on single-GPU and
     multi-GPU hardware (TPU optional).
   - Compare **(a) unconditional loop-free dense 4-family pure-JAX RA/TA** (scatter-free 256-bin tiled equality-sum
     `Equalize`) against **(b) host CPU Pillow/OpenCV RA/TA**, including `--xla_gpu_deterministic_ops=true`.
   - Lock **one permanent v2.0 RA/TA backend in Stage 0 before Slice 0**: keep GPU RA/TA if it achieves `<= 3%`
     step-time increase relative to a no-RA/TA `uint8 -> float32` baseline on ViT-B/16 and ResNet-50 (224×224, `B_local`
     in `(64, 128, 256)`) and meets input throughput `>= v1.7.0` (`deterministic=False`) and step time `<= v1.7.0`
     (`deterministic=False`); otherwise lock CPU Pillow/OpenCV for RA/TA. Pointwise photometric transforms and DINOv2
     (dense 2-pass separable 9×9 `GaussianBlur`) always remain on JAX device.

### Target Files to Create, Modify, or Delete

#### Slice 0 — Build, Environment & Transitional Setup

1. **`pyproject.toml` [Modify] and `src/justdata/__init__.py` [Modify]**
   - **Type / Scope:** Package metadata, transitional dependency extras, dev dependency group, Ruff `TID251`, and `ty`
     config.
   - **Proposed Changes:**
     - **Version sync:** Set both `pyproject.toml` `version` and top-level `src/justdata/__init__.py`
       `__version__ = "2.0.0.dev0"` (preserving a top-level string literal compatible with `runpy.run_path` in
       `tests/doctor/check_release_version.py`; finalized to `"2.0.0"` at Slice 4 cutover).
     - **Core dependencies (transitional):** Add `grain>=0.2,<0.3`, `numpy`, `pyarrow`, `jax` (platform-neutral),
       `loguru`, `filelock>=3.20`, and `threadpoolctl` alongside transitional `tensorflow>=2.18.1` and
       `tensorflow-datasets>=4.9.9` (both removed at Slice 4 cutover).
     - **Optional extras & `[dependency-groups].dev` (transitional):** Replace `datasets[vision]>=4.5.0` with plain
       `datasets>=4.5.0` and add `opencv-python-headless` across `[vision]` (retaining `pillow>=12.2.0`),
       `[project.optional-dependencies].dev`, and `[dependency-groups].dev` while retaining transitional
       `datasets[audio]`, `librosa`, `torch`, and `torchcodec` until Slice 4 cutover. Define
       `[hf] = ["datasets>=4.5.0"]`, `[acoustic-ffmpeg] = ["av"]`,
       `[tfds] = ["tensorflow-datasets>=4.9.9", "array-record"]` (with Gate 1 platform/version markers if required),
       `[wilds]` (`wilds>=2.0.0`, resolving standard PyPI `torch` wheels), and `[golden]` preserving existing exact
       oracle pins (`opencv-python-headless==5.0.0.93`, `torch==2.10.0`, `torchaudio==2.10.0`, `torchlibrosa==0.1.0`).
       Keep `[tool.uv.sources]` `pytorch-cpu` active for transitional `torch` through Slice 3.
     - **Ruff `TID251` host import firewall:** Set `[tool.ruff.lint] select = ["E4", "E7", "E9", "F", "TID251"]`, ban
       `"jax"`, `"jaxlib"`, and `"scipy"` in `[tool.ruff.lint.flake8-tidy-imports.banned-api]`, and configure
       `[tool.ruff.lint.per-file-ignores]` to exempt `"TID251"` only on `"src/justdata/jax/**"`,
       `"src/justdata/vision/device/**"`, `"src/justdata/acoustic/device/**"`, `"src/justdata/__init__.py"`,
       `"src/justdata/corruptions.py"`, `"src/justdata/vision/__init__.py"`, `"src/justdata/vision/minic.py"`,
       `"src/justdata/vision/eval_buckets.py"`, `"src/justdata/vision/pipelines.py"`,
       `"src/justdata/acoustic/__init__.py"`, `"src/justdata/acoustic/corruptions.py"`,
       `"src/justdata/acoustic/dcase2025.py"`, `"src/justdata/acoustic/stats.py"`, `"tests/**"`, `"benchmarks/**"`, and
       `"examples/**"`. (Because `per-file-ignores` suppresses `TID251` per file, root `TID251` remains dedicated to the
       host `jax`/`jaxlib`/`scipy` ban across all slices while the unconditional `src/justdata/**`-wide
       `tensorflow`/`torch`/`torchcodec` static AST ban activates in `tests/test_import_firewall.py` at Slice 4.)
     - **`ty` analysis config:** Set
       `[tool.ty.analysis] allowed-unresolved-imports = ["av", "array_record", "array_record.**", "datasets", "tensorflow_datasets", "wilds"]`
       while retaining `replace-imports-with-any = ["tensorflow.**"]` until Slice 4 cutover.
1. **`uv.lock` [Modify]**
   - **Type / Scope:** Dependency lockfile.
   - **Proposed Changes:** Regenerate via the pinned `uv@0.11.16 lock` procedure in [AGENTS.md](../../AGENTS.md)
     (preventing unrelated marker churn) after `pyproject.toml` updates.
1. **`devenv.nix` [Modify], `devenv.lock` [Modify], and (only if `devenv.lock` advances) `.gitlab-ci.yml` [Modify]**
   - **Type / Scope:** Nix/devenv development environment and CI `devenv` CLI alignment.
   - **Proposed Changes:** Keep `ffmpeg`, `zlib`, `stdenv.cc.cc`, and `libuv` for `soundfile`, `soxr`, and `av`; add
     `libsndfile` if required by Linux wheel resolution. If `devenv.lock` advances, update the `nix profile install`
     `devenv` commit SHA in `.gitlab-ci.yml` to match `devenv.lock` per [AGENTS.md](../../AGENTS.md) (preventing CI Nix
     store lock hangs; `.gitlab-ci.yml` otherwise remains unchanged in Slice 0).
1. **Slice 0 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && sh tests/doctor/test_lint.sh && uv run pytest`.

#### Slice 1 — Modality-Neutral Core (`src/justdata/core/`) and Pure-JAX Runtime (`src/justdata/jax/`)

Legacy v1 `core/` modules (`_records.py`, `execution.py`, `config_resolution.py`, `finalization.py`, `label_mixing.py`,
`augmentations.py`, `adapters.py`, `presets.py`, `loader.py`, plus untouched v1 `inventory.py`, `cache.py`, and
`replay.py`), legacy v1 entrypoints in shared `core/*.py` files, and `src/justdata/audio/` remain intact through Slice 3
and are replaced/deleted atomically in Slice 4 once all modalities migrate.

1. **`src/justdata/__init__.py` [Modify]**
   - **Type / Scope:** Top-level package entrypoints (PEP 562 lazy `__getattr__`).
   - **Proposed Changes:** Lazily expose `admit_inventory`, `open_inventory` (from `justdata.core._inventory_v2` in
     Slices 1–3, promoted to `justdata.core.inventory` in Slice 4), `load`, `load_inventory`, `load_replay_epoch`,
     `compute_feature_stats`, `PipelineBundle`, `ReplayEpoch`, and `create_corruption_datasets` without pulling `jax`
     into spawned host workers.
1. **`src/justdata/core/protocols.py` [Create]**
   - **Type / Scope:** Modality-neutral core typing contracts (JAX-, `scipy`-, and `grain`-free).
   - **Proposed Changes:**
     - Define `RecordSource` (`__len__`, `__getitem__`, `source_digest() -> str`,
       `get_record_metadata(index) -> Mapping[str, Any]`).
     - Define Grain-independent `HostTransform` (picklable frozen callable `__call__(self, sample, rng) -> sample` with
       `is_stochastic: bool`), `DeviceOp` (pure batch-level callable declaring
       `scope: Literal["per_sample", "per_batch"]`, `is_stochastic: bool`, and optional `cutpoint: str | None`), and
       JAX-free `DeviceTransform` (`__call__(self, batch, key=None) -> batch`, `is_stochastic: bool`, implemented by
       `justdata.jax.stages.DeviceStage`).
     - Define frozen `ArraySpec(shape: tuple[int | None, ...], dtype: str)` (allowing canonical NumPy dtype names
       `bool`, `uint8`, `uint16`, `int16`, `int32`, `int64`, `float16`, `float32`, `float64`, `complex64`, `complex128`,
       plus `"string"` restricted to scalar `shape=()` metadata leaves) and
       `BatchSchema(fields: Mapping[str, ArraySpec | "BatchSchema"])` with `to_leaves()` and `from_leaves()` over sorted
       dictionary keys.
1. **`src/justdata/core/registry.py` [Modify]**
   - **Type / Scope:** Core exact-key extension registries (JAX-free).
   - **Proposed Changes:** Add a thread-safe, duplicate-rejecting generic `Registry[T]` for exact-key lookups and
     explicit aliases, instantiating `PRESET_REGISTRY: Registry[PipelineSpec]`,
     `DATASET_REGISTRY: Registry[DatasetInfo]` (frozen
     `DatasetInfo(name: str, modality: Literal["vision", "acoustic"], task_type: str, default_preset: str)`), and
     modality-scoped versioned corruption registries. Isolate legacy v1 `_DATASETS` on private `_LegacyDatasetInfo` and
     retain legacy `DataPipeline`, `register_pipeline`, `register_dataset`, and `get_dataset_info` helpers until Slice 4
     cutover deletes them.
1. **`src/justdata/core/specs.py` [Create]**
   - **Type / Scope:** JAX-free declarative specs, `TopologySpec`, `LoaderOptions`, `HostStage`, and `PipelinePlan`.
   - **Proposed Changes:**
     - `_SerializableConfig`: Promote from `src/justdata/acoustic/configs.py`, backed by
       `justdata.core.executed_config.canonical_config_json`.
     - `PipelineSpec(_SerializableConfig, ABC)`: Define classmethod `from_preset(cls, name: str) -> Self` (looking up
       `PRESET_REGISTRY.get(name)` and raising `TypeError` when `not isinstance(preset, cls)`),
       `replace(self, **changes) -> Self`, `preset_hash(self) -> str` (SHA-256 hex digest of
       `"justdata.preset.v2:" + canonical_config_json(self.to_dict())`), `backend_versions(self) -> dict[str, str]`, and
       abstract
       `compile(self, mode: Literal["train", "eval"], *, start_cutpoint: str | None = None, mixing_scope: Literal["per_device", "global"] = "per_device", data_shards: int = 1) -> PipelinePlan`.
     - `TopologySpec`: Define frozen dataclass
       `TopologySpec(process_index=0, process_count=1, local_device_count=1, data_shards=None, dp_process_index=None, dp_process_count=None)`
       with derived properties
       `effective_data_shards = (process_count * local_device_count) if data_shards is None else data_shards`,
       `effective_dp_process_index = process_index if dp_process_index is None else dp_process_index`, and
       `effective_dp_process_count = process_count if dp_process_count is None else dp_process_count`. Validate
       `process_count >= 1`, `local_device_count >= 1`, `effective_data_shards >= 1`,
       `0 <= effective_dp_process_index < effective_dp_process_count <= process_count`, and
       `effective_data_shards % effective_dp_process_count == 0` (so `data_shards=0` raises `ValueError`).
     - `LoaderOptions`: Define frozen `LoaderOptions` with required `global_batch_size: int` and explicit defaults for
       `mode="train"`, `seed=0`, `view=0`, `num_workers=4`, `per_worker_buffer_size=2`, `intra_op_threads=None`,
       `drop_remainder=None`, `mixing_scope="per_device"`, and `metadata_mode="numeric_only"`.
     - `HostStage` & `PipelinePlan`: Define `HostStage(preprocess, augment)` and
       `PipelinePlan(host: HostStage, device: DeviceTransform, host_schema: BatchSchema, device_schema: BatchSchema, num_repeats: int = 1, supported_cutpoints: tuple[str, ...] = ("host_preprocessed", "host_ready"), view_descriptors: tuple[Mapping[str, Any], ...] = (), layout: str | None = None)`.
1. **`src/justdata/core/engine.py` [Create]**
   - **Type / Scope:** Internal Grain execution facade (sole module importing `grain`; JAX- and `scipy`-free).
   - **Proposed Changes:**
     - **Grain pipeline & selective `SharedMemoryArray`:** Wrap Grain `MapDataset`, stateless $O(1)$-memory Feistel
       index mapping (`grain.experimental.index_shuffle`), `HostTransform -> grain.transforms.Map` adapter,
       `.batch(host_batch_size)`, `.to_iter_dataset(ReadOptions(num_threads=1))`, and `.mp_prefetch()`. Insert a
       post-`.batch(host_batch_size)` `grain.transforms.Map` step before `.to_iter_dataset(...).mp_prefetch(...)` that
       copies only `np.ndarray` leaves with `arr.nbytes >= 65_536` into `grain.python.SharedMemoryArray` (capping
       shared-memory file descriptors to 2–6 per batch), unwrapping and unlinking handles in
       `HostBatchIterator.__next__` and during `.close()` drain.
     - **Indexing, Repeated Augmentation, sentinel tail padding & sharding:** Implement `ConcatRecordSource` and
       block-interleaved global-batch sharding with `G = global_batch_size`, `D = effective_data_shards`,
       `P_dp = effective_dp_process_count`, `B_local = G // D`, `local_shards = D // P_dp`, and
       `host_batch_size = G // P_dp`. For global batch `b` and host-local slot `s in [0, host_batch_size)`, compute
       `local_d = s // B_local`, `i = s % B_local`, and `d = effective_dp_process_index * local_shards + local_d`. Set
       `u = b * G + d * B_local + i` when `R == 1` (preserving exact ordered rows across all `D`) and
       `u = b * G + i * D + d` when `R > 1` (placing consecutive repeats across distinct shards when `D >= R`). Emit
       sentinel `-1` if `u >= N` under `drop_remainder=False`, else
       `global_record_index = feistel_perm(run_seed, epoch, view)[u // R]` and `repetition_index = u % R`. Handle
       `N == 0` (`global_batches = 0`, empty iterator) and `N == 1` (`feistel_perm` returns `0`). Short-circuit sentinel
       `-1` slots around `RecordSource.__getitem__` and `HostStage`, constructing zeroed per-sample rows from
       `PipelinePlan.host_schema` over batched leaves (`len(spec.shape) >= 1` using `spec.shape[1:]`, skipping rank-0
       `len(spec.shape) == 0` batch-level scalars and overriding `padding_mask=np.bool_(False)`,
       `global_record_index=np.int64(-1)`, and `supervision_valid=np.bool_(False)` when present).
     - **PRNG coordinates & host RNG:** Attach rank-0 scalars `epoch: int32[]`, `view: int32[]`, and
       `batch_index: int64[]` after `.batch(host_batch_size)` alongside batched
       `global_record_index: int64[host_batch_size]`. Derive per-record host RNG via
       `np.random.Generator(np.random.PCG64(np.random.SeedSequence([run_seed, epoch, view, global_record_index, repetition_index, op_index])))`.
     - **Worker isolation & thread clamping:** In `worker_init_fn` and post-unpickle hooks, assert `"justdata.jax"`,
       `"justdata.vision.device"`, and `"justdata.acoustic.device"` are absent from `sys.modules`, call
       `os.environ.setdefault("JAX_PLATFORMS", "cpu")`, and verify no GPU/TPU XLA backend initialization occurs if Grain
       `tree_lib` imports `jax.tree_util`. Compute `cpu_budget = len(os.sched_getaffinity(0))` (falling back to
       `os.cpu_count() or 1`) and
       `intra = loader_options.intra_op_threads if loader_options.intra_op_threads is not None else max(1, cpu_budget // num_workers)`
       (validating `>= 1`), calling `threadpoolctl.threadpool_limits(limits=intra)`, `pyarrow.set_cpu_count(intra)`,
       `pyarrow.set_io_thread_count(1)`, and optional `cv2.setNumThreads(intra)` guarded by `try: import cv2` /
       `except ImportError: pass` without mutating main-process `os.environ`.
     - **Lifecycle & diagnostics:** Enforce the Linux `/dev/shm` preflight check, invoke the injected `trace_span`
       callback, attach structured worker error attribution, and return context-managed `HostBatchIterator` with
       `.close()` and `weakref.finalize`.
1. **`src/justdata/core/_storage.py` [Create]**
   - **Type / Scope:** Internal Arrow IPC v2 reader/writer and manifest verification (JAX-free; supersedes
     `src/justdata/core/_records.py`, deleted at Slice 4 cutover).
   - **Proposed Changes:**
     - **Partitioning & wire schema:** Write `sample.get("metadata", {})` scalar leaves (`str`, `bool`, `int64`,
       `float64`) into single-RecordBatch uncompressed `metadata.arrow` (preserving `example_id: large_utf8`) for
       vectorized `pre_filter` scans and `get_record_metadata(idx)` joins. Store all non-`metadata` leaves in
       uncompressed `records.arrow` (`record_batch_size=256`) under positional column names `"col_0"`, `"col_1"`, ...
       with Arrow schema `pa.struct([("data", pa.large_binary()), ("shape", pa.list_(pa.int64()))])` holding
       C-contiguous little-endian raw ndarray bytes
       (`np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()`).
     - **Manifest & on-disk files:** Write `manifest.json` with keys `schema` (`"justdata.inventory.v2"` or
       `"justdata.cache.v2"`), `count`, `records_bytes`, `records_sha256`, `metadata_bytes`, `metadata_sha256`,
       `fingerprint`, `metadata_columns`, and `columns`
       (`[{"id": "col_0", "path": list[str], "dtype": str, "shape": list[int | None]}]`), avoiding delimiter collisions
       on nested PyTree keys. On-disk files are `manifest.json`, `metadata.arrow`, and `records.arrow` (plus
       `report.json` for `justdata.inventory.v2`).
     - **Mmap, atomic publish & v1 rejection:** Open via lazy per-worker `pyarrow.memory_map` (`__getstate__` pickles
       only `(path, manifest_meta)`, `mmap: bool = True`). Forbid in-place mutation by building in sibling temporary
       directory `path.with_name(f".{path.name}.tmp.{pid}")` under non-blocking `FileLock(f"{path}.lock", timeout=0)` +
       atomic `os.replace`. Verify once in the main process (full byte-size + SHA-256 on `open_inventory` and
       `inspect_cache`; $O(1)$ manifest/size/footer check on `CachePolicy` open). On v1 `records.tfrecord` snapshots,
       raise `CacheError(code="unsupported_v1_format")` or `InventoryLoadError`
       (`issue["code"] == "unsupported_v1_format"`), while diagnostic `inspect_cache` returns
       `{"state": "unsupported_v1_format", "path": os.fspath(root)}` without raising.
1. **`src/justdata/core/executed_config.py` [Modify]**
   - **Type / Scope:** Single canonical JSON serializer and execution snapshot (JAX-free).
   - **Proposed Changes:** Reuse `canonical_config_json` across `_SerializableConfig`, `ExecutedConfig`, and corruption
     descriptors; add v2 `schema_version=2` snapshot construction capturing frozen `PipelineSpec`, source descriptor,
     `MetadataFilter` digest, `LoaderOptions`, `TopologySpec`, `mixing_scope`, and generic
     `backend_versions: Mapping[str, str]` without altering `ExecutedConfig.from_dict` for transitional v1 callers.
1. **`src/justdata/core/_replay_v2.py` [Create]** *(promoted to `src/justdata/core/replay.py` at Slice 4 cutover)*
   - **Type / Scope:** Modality-neutral committed-batch replay state (JAX-free; keeps legacy
     `src/justdata/core/replay.py` untouched through Slice 3).
   - **Proposed Changes:**
     - Bump schema to `justdata.replay.v2` and define `ReplayEpoch` exclusively in `justdata.jax.loader` (not in
       `core`).
     - Check `value.get("schema") == "justdata.replay.v1"` **before** key-set validation in `ReplayState.from_dict`,
       raising
       `ReplayError("incompatible_replay", "unsupported_v1_format", "v1 replay state is not supported in v2.0.")`.
     - Canonicalize `source_digest` as a 64-char lowercase SHA-256 hex digest of
       `canonical_config_json({"source": source.source_digest(), "pre_filter": pre_filter_digest})`.
     - Replace hardcoded framework/media fields with `backend_versions: Mapping[str, str]` coerced in `__post_init__` to
       `MappingProxyType(dict(sorted(backend_versions.items())))` (serialized as a sorted JSON object in `to_dict()`),
       add `mixing_scope` and `data_shards`, and validate exact equality on all fields except `next_batch`
       (`ReplayError("incompatible_replay", "state_mismatch", ...)`).
     - Retain `ReplayError`, `with_next_batch`, `to_json`, `from_json`, and pure-NumPy
       `count_real_examples(batch) -> int` (`int(np.asarray(batch["padding_mask"], dtype=np.bool_).sum())`).
1. **`src/justdata/core/metadata.py` [Modify]**
   - **Type / Scope:** Metadata projection and main-process sidecars (JAX-free).
   - **Proposed Changes:**
     - Update
       `MetadataSidecar.__init__(self, *, path: str | os.PathLike | None = None, policy: Literal["resume", "create", "overwrite"] = "resume")`
       (`immutable: bool = False` for incremental instances; `True` for `from_metadata` and `from_inventory`; zero-arg
       `MetadataSidecar()` remains valid). Under `"resume"`, load existing JSONL records at construction (`"create"`
       raises `FileExistsError` if `path` exists; `"overwrite"` starts empty).
     - Preserve `metadata_mode="numeric_only"` string stripping (`row_id: int64`, `view_id: int64`, `stable_int64_hash`
       computing SHA-256 first 8 bytes masked with `(1 << 63) - 1`), support `"full"` on `iter_host` only (`ValueError`
       on `iter_device`/`iter_ready`), and raise `ValueError` if a sidecar is supplied with
       `metadata_mode != "numeric_only"` or if a mutable sidecar (`not sidecar.immutable`) is used when
       `topology.process_count > 1`.
     - Buffer incremental updates in main-process RAM and flush atomically (`temporary file + os.replace`) on normal
       exhaustion or explicit `.close()`, skipping disk flush when exiting a `with` block via an unhandled exception.
       Update `MetadataSidecar.from_inventory(admitted)` to read `metadata.arrow` directly for v2 `AdmittedInventory`
       without decoding `records.arrow` while retaining the `hasattr(admitted, "dataset")` legacy branch and TensorFlow
       `py_function` helpers until Slice 4 cutover deletes them.
1. **`src/justdata/core/filters.py` [Modify], `src/justdata/core/sources.py` [Modify], and `src/justdata/core/stats.py`
   [Modify]**
   - **Type / Scope:** Serializable pre-index metadata filters, longest-prefix URI source resolver, and `np.float64`
     Welford statistics (JAX-free).
   - **Proposed Changes:**
     - `justdata.core.filters`: Define
       `MetadataFilter(name: str, version: str, predicate: Callable[[Mapping[str, Any]], bool] | None = None, criteria: Mapping[str, Any] | None = None)`
       with `__and__`, `to_dict()`, and `select_indices(source: RecordSource) -> np.ndarray` (hashing
       `(to_dict(), selected_indices_sha256)` and rejecting anonymous callables with `TypeError`). Define
       `filter_by_metadata(**criteria: Any) -> MetadataFilter` (equality and `<key>_in` membership predicates over
       `source.get_record_metadata(i)` / `metadata.arrow`) and
       `groupby_metadata(source: RecordSource, keys: str | Sequence[str]) -> dict[Any, MetadataFilter]` returning
       per-group `MetadataFilter`s usable directly as `pre_filter=` in `load(...)`, retaining
       `metadata_filter_predicate` and transitional `isinstance(..., tf.data.Dataset)` dispatch branches until Slice 4
       cutover deletes them.
     - `justdata.core.sources`: Retain `source_cache_dir(data_dir, *parts) -> Path` and longest-prefix URI resolution;
       define the `SourceLoader` protocol
       `(dataset_name: str, splits: Sequence[str], *, data_dir: str | os.PathLike | None = None) -> list[RecordSource]`
       with `register_record_source_loader` / `get_record_source_loader` isolated from legacy `_SOURCE_LOADERS` through
       Slice 3 so Slice 2/3 URI registrations do not collide with legacy `vision/sources.py` (promoted to
       `register_source_loader` / `get_source_loader` at Slice 4 cutover when `load_tfds_splits`,
       `_dataset_from_materialized_records`, and `register_default_source_loader` are deleted and unprefixed URI strings
       raise `ValueError`).
     - `justdata.core.stats`: Export pure-NumPy `np.float64` `WelfordAccumulator` and `accumulate_batch_stats` over
       rank-preserving `[N_g, ...]` valid-row batch arrays returning
       `{"mean": np.asarray(mean, dtype=np.float32), "std": np.asarray(np.sqrt(variance), dtype=np.float32), "count": int, "axes": axes, "feature_key": feature_key}`
       with no `batch_transform` callback. Retain legacy `import tensorflow as tf`, `compute_feature_stats`,
       `make_stats_iterator`, and `_apply_stats_metadata_mode` only until Slice 4 cutover deletes them.
1. **`src/justdata/core/_inventory_v2.py` [Create] and `src/justdata/core/_cache_v2.py` [Create]** *(promoted to
   `src/justdata/core/inventory.py` and `src/justdata/core/cache.py` at Slice 4 cutover)*
   - **Type / Scope:** Strict offline inventories and eager auto-gated stage-typed disk caches (JAX-free; keeps legacy
     `src/justdata/core/inventory.py` and `src/justdata/core/cache.py` untouched through Slice 3).
   - **Proposed Changes:**
     - `justdata.core._inventory_v2`: Implement
       `admit_inventory(sources: Mapping[str, InventorySource], splits_info: Mapping[str, Sequence[str]], *, inventory_id: str, snapshot_dir: str | os.PathLike, output_signature: Mapping[str, Any] | BatchSchema, selection: InventoryFilter | Sequence[InventoryFilter] | None = None) -> AdmittedInventory`
       and `open_inventory(snapshot_dir, *, mmap=True, verify_sha256=True) -> AdmittedInventory` onto
       `justdata.core._storage`, preserving `InventoryAsset`, `InventoryRecord`, `InventorySource` (narrowing `adapter`
       to `Callable[[dict], dict] | None`), `InventoryLoadError`, multi-source `splits_info` ordering, `inventory_id`
       validation, `missing_source`/`missing_split`/`invalid_splits` preflight checks, pre-publish
       `InventoryLoadError(issue["code"] == "snapshot_exists")` rejection if `snapshot_dir` already exists before atomic
       `os.replace`, `metadata.example_id: ArraySpec((), "string")` injection, and SHA-256 verification. Define
       `InventoryFilter(name: str, version: str, predicate: Callable[[dict[str, Any]], bool])`
       (`to_dict() -> {"name": name, "version": version}`), evaluate normalized `selection` filters in order with
       short-circuit exclusion, and record `"selection"`, per-filter `"excluded_counts"`, and per-record `"excluded"`
       (`record_id`, `split`, `excluded_by`) in `report.json`. Define
       `AdmittedInventory(path: Path, report: dict[str, Any], manifest: dict[str, Any], schema: BatchSchema, mmap: bool = True)`
       implementing `RecordSource`.
     - `justdata.core._cache_v2`: Implement eager-only
       `CachePolicy(path, *, cutpoint="auto", max_bytes, max_examples, mmap=True, allow_stochastic_freeze=False)`,
       `CacheError`, `materialize_host_cache`, and `inspect_cache` (full SHA-256 verification) onto
       `justdata.core._storage`, supporting `"host_preprocessed"`, `"host_ready"`, and `"device_frontend"` with no
       `batch_transform` callback. Write `manifest.json`, `metadata.arrow`, and `records.arrow` directly inside `path`
       (raising `CacheError(code="incompatible", ...)` if `path` holds a completed v2 cache with a different
       fingerprint). Key only on
       `(source_digest, pre_filter_digest, upstream_stage_plan_json, upstream_backend_versions)` for the upstream stage
       plan through `cutpoint`, plus `(run_seed, 0, view)` when `allow_stochastic_freeze=True` freezes stochastic ops.
       Raise `CacheError(code="stochastic_upstream")`, `CacheError(code="quota_exceeded")`, or
       `CacheError(code="concurrent_multihost_build")` under non-blocking `FileLock(f"{path}.lock", timeout=0)` on
       simultaneous multi-host shared-path misses.
1. **`src/justdata/core/__init__.py` [Modify]**
   - **Type / Scope:** JAX-free core exports.
   - **Proposed Changes:** Add new v2 exports `ArraySpec`, `BatchSchema`, `RecordSource`, `HostTransform`, `DeviceOp`,
     `DeviceTransform`, `_SerializableConfig`, `PipelineSpec`, `TopologySpec`, `LoaderOptions`, `HostStage`,
     `PipelinePlan`, `Registry`, `DatasetInfo`, `PRESET_REGISTRY`, `DATASET_REGISTRY`, `MetadataFilter`,
     `WelfordAccumulator`, `accumulate_batch_stats`, and `source_cache_dir` alongside all existing v1 re-exports in
     Slice 1; at the Slice 4 cutover, switch `CacheError`, `CachePolicy`, `inspect_cache`, `AdmittedInventory`,
     `InventoryAsset`, `InventoryFilter`, `InventoryLoadError`, `InventoryRecord`, `InventorySource`, `admit_inventory`,
     `open_inventory`, `ReplayError`, `ReplayState`, `count_real_examples`, `filter_by_metadata`, `groupby_metadata`,
     `MetadataSidecar`, `stable_int64_hash`, `ExecutedConfig`, `canonical_config_json`, `get_source_loader`, and
     `register_source_loader` exclusively to their v2 implementations while removing retired v1 symbols.
1. **`src/justdata/jax/__init__.py` [Create], `src/justdata/jax/stages.py` [Create], `src/justdata/jax/topology.py`
   [Create], `src/justdata/jax/prefetch.py` [Create], `src/justdata/jax/prng.py` [Create], `src/justdata/jax/mixing.py`
   [Create], `src/justdata/jax/etl.py` [Create], `src/justdata/jax/stats.py` [Create], and `src/justdata/jax/loader.py`
   [Create]**
   - **Type / Scope:** Pure-JAX runtime and orchestration layer (`justdata.jax -> justdata.core` acyclic).
   - **Proposed Changes:**
     - `justdata.jax.stages`: Implement `DeviceStage(ops: tuple[DeviceOp, ...])` satisfying
       `justdata.core.protocols.DeviceTransform`, exposing aggregate `is_stochastic` and folding per-op `op_index` PRNG
       streams via `justdata.jax.prng`.
     - `justdata.jax.topology`: Implement `topology_from_jax(mesh=None, data_axis=None)` deriving
       `(dp_process_index, dp_process_count)` from local `data_axis` coordinates (raising `ValueError` on non-contiguous
       or uneven host shards) and validating `global_batch_size` divisibility by `effective_data_shards` and
       `effective_dp_process_count`.
     - `justdata.jax.prefetch`:
       - Build context-managed async double-buffered `DevicePrefetcher` with JAX 0.7+ per-leaf sharding:
         `SingleDeviceSharding(jax.local_devices()[0])` on 1 device,
         `NamedSharding(jax.make_mesh((len(jax.local_devices()),), ("data",)), PartitionSpec("data"))` on single-host
         multi-GPU, explicit `NamedSharding` required on multi-host, and `NamedSharding(sharding.mesh, PartitionSpec())`
         for rank-0 scalars `epoch`, `view`, and `batch_index`.
       - Transfer via `jax.device_put(batch, leaf_shardings)` on single-host and `jax.tree.map` calling
         `jax.make_array_from_process_local_data(leaf_sharding, local_leaf, global_shape=(global_batch_size, *local_leaf.shape[1:]) if local_leaf.ndim >= 1 else ())`
         on multi-host.
       - Implement teardown via `threading.Event` `stop_event` + timed `Queue.put(..., timeout=0.05)` drain loop, retain
         host-side `(global_record_index, view_id, padding_mask)` for sidecars without D2H stalls, run the first-batch
         (and opt-in `validate_every_batch=True`) boundary schema validator, assert cross-host equal `cardinality` via
         `jax.experimental.multihost_utils.assert_equal(jnp.int64(cardinality), ...)` when `topology.process_count > 1`
         and `jax.distributed.is_initialized()`, and emit `jax.profiler.TraceAnnotation` spans.
     - `justdata.jax.prng`: Implement
       `fold_sample_keys(key, epoch, view, global_record_index, repetition_index, op_index)`,
       `fold_batch_key(key, epoch, view, batch_index, shard_id, op_index)`, and `require_key(key, op_names)`.
     - `justdata.jax.mixing`: Implement mesh-agnostic `padding_mask`-aware batch mixing via
       `[B_global, ...] -> [D, B_local, ...]` `jax.vmap` over `jnp.arange(D, dtype=jnp.int32)`
       (`mixing_scope="per_device"` default, `"global"` opt-in; exact identity fallback when
       `valid_count = jnp.sum(padding_mask) <= 1` with `jnp.maximum(valid_count, 1)` guards in the inactive branch) and
       pure-JAX `smooth_labels`.
     - `justdata.jax.etl`: Implement the main-process single-host local `jax.jit` driver executing `HostStage` followed
       by `jax.jit` over the `DeviceStage` prefix through `cutpoint`. Slice each local batch to valid rows
       (`valid = np.asarray(batch["padding_mask"], dtype=bool)`) before writing directly to `justdata.core._storage`
       (`materialize_device_cache` for `"device_frontend"` caches and full eval `DeviceStage` materialization for
       spectrogram-domain audio corruptions) or streaming valid group-partitioned batches directly into
       `justdata.core.stats`.
     - `justdata.jax.stats`:
       - Define
         `compute_feature_stats(bundle: PipelineBundle, *, feature_key: str, axes: tuple[str | int, ...], groupby: str | Sequence[str] | None = None, cutpoint: str | None = None) -> dict[Any, dict[str, Any]]`,
         requiring `bundle.mode == "eval"` and `bundle.topology.process_count == 1` at entry (raising `ValueError`
         otherwise and directing callers to build a single-host `LoaderOptions(..., mode="eval")` bundle over the
         training split).
       - Stream valid rows via `justdata.jax.etl` into `justdata.core.stats`, joining per-row group keys in the main
         process via `source.get_record_metadata(int(idx))` when `groupby is not None` and partitioning `features` into
         rank-preserving `[N_g, ...]` sub-batches per unique group (`[N_valid, ...]` under `"all"` when
         `groupby is None`).
       - Treat integer `axes` as indices into `[B, ...]` directly with batch axis `0` always included (so Vision
         `axes=(0, 2, 3)` on `[B, C, H, W]` reduces `(0, 2, 3)` to shape `(C,)`). Resolve named axes (`"time"`,
         `"frequency"`/`"freq"`, `"channel"`) against the active stage's batched layout (`"btf"` at
         `cutpoint="device_frontend"` where `"time" -> 1`, `"frequency" -> 2`; or `PipelinePlan.layout` at
         `cutpoint=None`: `"btf"`, `"bft"`, `"bcft"`, `"btfc"`, `"bhwc"`, `"bchw"`) combined with batch axis `0`.
     - `justdata.jax.loader`:
       - Define `PipelineBundle` (including `topology: TopologySpec`, `host_schema` leading dim `host_batch_size`,
         `device_schema` leading dim `global_batch_size`, `iter_device(..., validate_every_batch=False)`, and
         `iter_ready(..., prefetch=2, validate_every_batch=False)`) and exclusive
         `ReplayEpoch(bundle: PipelineBundle, state: ReplayState, remaining_batches: int, remaining_examples: int)`
         where
         `remaining_examples = (total_batches - cursor) * global_batch_size if drop_remainder else max(0, N - cursor * global_batch_size)`.
       - Implement `load(..., data_dir=None)`, `load_inventory(...)`, and
         `load_replay_epoch(..., epoch=0, state=None, data_dir=None)`, passing `mixing_scope` and `data_shards` into
         `spec.compile(...)` and injecting `trace_span=jax.profiler.TraceAnnotation` into `justdata.core.engine`.
       - Reject `pre_filter` on `AdmittedInventory` (`ValueError`), reject `allow_stochastic_freeze=True` on replay
         (`ReplayError("unsupported_replay", "stochastic_cache_freeze", ...)`), and reject mutable sidecars
         (`not sidecar.immutable`) on replay (`ReplayError("unsupported_replay", "streaming_sidecar", ...)`).
       - Bind stochastic-freeze caches in `load()` to `epoch = 0` (raising `ValueError` on `iter_*(epoch != 0)`), and
         dispatch host cutpoints to `materialize_host_cache` and `"device_frontend"` to
         `justdata.jax.etl.materialize_device_cache` before recompiling the tail `PipelinePlan` with
         `start_cutpoint=resolved_cutpoint`.
1. **`.gitlab-ci.yml` [Modify]**
   - **Type / Scope:** CI multi-device and multi-process test coverage.
   - **Proposed Changes:** Add the simulated 4-device CPU test step
     (`XLA_FLAGS="--xla_force_host_platform_device_count=4"`) plus the 2-process local `jax.distributed.initialize`
     subprocess test running `tests/test_device_prefetch_sharding.py`.
1. **Slice 1 Tests**
   - **`[Create]`:**
     - `tests/test_import_firewall.py`: Static `TID251` check, standalone subprocess host-package import check, and
       spawned-worker device-package / no-GPU-backend check.
     - `tests/test_device_prefetch_sharding.py`:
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
     - `tests/test_grain_engine_resources.py`: `threadpoolctl`/optional-`cv2`/Arrow `worker_init_fn` clamping and
       `intra_op_threads` override, Linux `/dev/shm` preflight, `>= 65_536`-byte selective `SharedMemoryArray`
       file-descriptor cap, `num_workers=0 == 4` order and host `PCG64` RNG parity, lazy per-worker `mmap` pickling, and
       buffered main-process `MetadataSidecar` flush, exception-exit non-flush, and `topology.process_count > 1`
       rejection.
     - `tests/test_arrow_storage_v2.py`: Uncompressed `metadata.arrow` + `records.arrow` (`record_batch_size=256`,
       little-endian `{data, shape}`) round-trips, main-process-only `open_inventory`/`inspect_cache` SHA-256 vs.
       `CachePolicy` $O(1)$ open validation, multi-source `splits_info` ordering and `snapshot_exists` rejection, narrow
       cache keys + stochastic-freeze `(run_seed, 0, view)` key and `epoch != 0` rejection, `CacheError.code`
       (`"incompatible"`, `"quota_exceeded"`, `"stochastic_upstream"`, `"concurrent_multihost_build"`,
       `"unsupported_v1_format"`), `inspect_cache` returning `{"state": "unsupported_v1_format", ...}`,
       `InventoryLoadError.issue["code"] == "unsupported_v1_format"`, and auto-gated 3-cutpoint selection.
     - `tests/test_replay_v2.py`: `ReplayState` v2 (`justdata.replay.v2`) round-trips, `justdata.replay.v1`
       `"unsupported_v1_format"` rejection prior to key-set validation, `load_replay_epoch` $O(1)$ cursor resume,
       `remaining_examples` under `drop_remainder=True`/`False`, and stochastic-freeze / mutable-sidecar replay
       rejection (folded into `tests/test_replay.py` and deleted in Slice 4).
   - **`[Modify]` (strictly additive — all existing v1 fixtures and helpers retained until Slice 4):**
     `tests/conftest.py`, `tests/loader_harness.py`.
1. **Slice 1 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest tests/test_import_firewall.py tests/test_grain_engine_resources.py tests/test_arrow_storage_v2.py tests/test_replay_v2.py && XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py && uv run pytest`.

#### Slice 2 — Vision Classification & DINOv2 SSL (`src/justdata/vision/`)

1. **`src/justdata/vision/specs.py` [Create]**
   - **Type / Scope:** JAX-free vision classification and SSL specs and compilation entrypoints.
   - **Proposed Changes:**
     - Define nested frozen `_SerializableConfig` configs:
       - `RandAugmentConfig(num_layers: int = 2, magnitude: float = 9.0, magnitude_std: float = 0.0, prob_to_apply: float | None = None, cutout_const: float = 40.0, translate_const: float = 100.0, rotate_max: float = 30.0, shear_max: float = 0.3, enhance_max: float = 0.9, posterize_max_bits: int = 4, exclude_ops: tuple[str, ...] = ())`
       - `TrivialAugmentConfig(wide: bool = True, cutout_const: float = 40.0, translate_const: float | None = None, exclude_ops: tuple[str, ...] = ())`
         (where `translate_const=None` resolves to `32.0` when `wide=True` and `(150.0 / 331.0) * image_width` when
         `wide=False`)
       - `ColorJitterConfig(brightness: float = 0.0, contrast: float = 0.0, saturation: float = 0.0, hue: float = 0.0, probability: float = 1.0)`
       - `PhotometricDistortionConfig(brightness: float = 32.0 / 255.0, contrast: float = 0.5, saturation: float = 0.5, hue: float = 0.05, probability: float = 0.5)`
       - `EvalViewConfig(mode: Literal["center_crop", "resize_crop", "multi_crop"] = "center_crop", resize_size: int | None = None, num_crops: int = 1, include_flip: bool = False, interpolation: Literal["bilinear", "bicubic"] = "bilinear")`
         (inheriting target `image_size` from `VisionClassificationSpec.image_size`; using `EvalViewConfig.resize_size`
         when set else `VisionClassificationSpec.val_resize_size` with `"auto"` resolving to `int(image_size / 0.875)`;
         emitting `[B, H, W, 3]` for `center_crop`/`resize_crop` or `num_crops == 1` with `include_flip=False`, and
         `[B, V, H, W, 3]` under `mode="multi_crop"` with 4 corners + center at `num_crops=5`, evenly spaced grid crops
         otherwise, and `V = num_crops * (2 if include_flip else 1)`)
     - Define `VisionClassificationSpec(PipelineSpec)` with fields `image_size: int = 224`,
       `train_image_size: int | None = None`, `val_resize_size: int | Literal["auto"] | None = "auto"`,
       `crop_type: Literal["none", "random_resized", "random_resized_hvflip", "random_pad", "random_hflip", "resize_random_hflip", "random_rot90_hflip"] = "random_resized"`,
       `crop_scale: tuple[float, float] = (0.08, 1.0)`, `crop_ratio: tuple[float, float] = (0.75, 4.0 / 3.0)`,
       `padding: int = 0`, `pad_mode: Literal["CONSTANT", "REFLECT", "SYMMETRIC"] = "CONSTANT"`,
       `interpolation: Literal["bilinear", "bicubic"] = "bicubic"`,
       `augment_type: Literal["none", "rand_augment", "trivial_augment", "trivial_augment_wide", "color_jitter"] = "rand_augment"`,
       `ra_config: RandAugmentConfig | None = None`, `ta_config: TrivialAugmentConfig | None = None`,
       `color_jitter: ColorJitterConfig | None = None`, `num_repeats: int = 1`, `mixup_alpha: float = 0.0`,
       `cutmix_alpha: float = 0.0`, `mix_prob: float = 1.0`, `switch_prob: float = 0.5`, `label_smoothing: float = 0.0`,
       `bce_target: bool = False`,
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
       `global_blur_probs: tuple[float, float] = (1.0, 0.1)`, `local_blur_prob: float = 0.5`,
       `global_solarize_probs: tuple[float, float] = (0.0, 0.2)`, `local_solarize_prob: float = 0.0`,
       `blur_sigma_range: tuple[float, float] = (0.1, 2.0)`, `normalize_image: bool = True`,
       `normalization_params: tuple[tuple[float, float, float], tuple[float, float, float]] = IMAGENET_NORM`, and
       `permute_image: bool = True`.
     - Implement `compile(mode, *, start_cutpoint=None, mixing_scope="per_device", data_shards=1)` supporting
       `"host_preprocessed"` and `"host_ready"` (importing `justdata.vision.device` lazily inside `compile()`), and
       `backend_versions()`. (`VisionSegmentationSpec` and `VisionPanopticSpec` are added in Slice 3.)
1. **`src/justdata/vision/__init__.py` [Modify], `src/justdata/vision/datasets.py` [Modify], and
   `src/justdata/vision/presets.py` [Modify]**
   - **Type / Scope:** Eager JAX-free registration and lazy PEP 562 vision exports.
   - **Proposed Changes:**
     - On `import justdata.vision`, eagerly import JAX-free `justdata.vision.datasets`, `justdata.vision.presets`, and
       `justdata.vision.specs` (satisfying the `AGENTS.md` registration contract without importing `jax`), while keeping
       `justdata.vision.device` and JAX bundle orchestrators (`minic`, `eval_buckets`, `pipelines`) lazy behind PEP 562
       `__getattr__` (retaining legacy v1 re-exports in `vision/__init__.py`, `vision/presets.py`, and
       `vision/datasets.py` until Slice 4 cutover removes them).
     - Register all 16 Slice 2 built-in classification and SSL presets in `PRESET_REGISTRY` without importing
       `justdata.vision.device`: `_default`, `cifar`, `cifar100`, `imagenet_resnet`, `imagenet_a1`, `imagenet_a2`,
       `imagenet_a3`, `dinov2`, `wilds:camelyon17`, `wilds:fmow`, `wilds:iwildcam`, `wilds:rxrx1`,
       `wilds:camelyon17_strong`, `wilds:fmow_strong`, `wilds:iwildcam_strong`, and `wilds:rxrx1_strong`.
     - Register 5 explicit exact-key aliases: `"cifar10" -> "cifar"`, `"imagenet" -> "_default"`,
       `"imagenette" -> "_default"`, `"stanford_dogs" -> "_default"`, and `"zenodo" -> "_default"`.
     - Register vision `DatasetInfo` records in `DATASET_REGISTRY` and `RecordSource` URI loaders (`"hf:"`, `"zenodo:"`,
       `"wilds:"`, `"tfds:"`) in `justdata.vision.datasets`.
1. **`src/justdata/vision/host/__init__.py` [Create], `src/justdata/vision/host/decode.py` [Create],
   `src/justdata/vision/host/crops.py` [Create], `src/justdata/vision/host/filters.py` [Create],
   `src/justdata/vision/host/sources/__init__.py` [Create], `src/justdata/vision/host/sources/files.py` [Create],
   `src/justdata/vision/host/sources/hf.py` [Create], `src/justdata/vision/host/sources/zenodo.py` [Create],
   `src/justdata/vision/host/sources/tfds.py` [Create], and `src/justdata/vision/host/sources/wilds.py` [Create]**
   *(plus `src/justdata/vision/host/auto_augment.py` [Create] **only if Stage 0 Gate 4 locks CPU Pillow/OpenCV RA/TA**)*
   - **Type / Scope:** JAX- and `scipy`-free vision host decoding, cropping, and `RecordSource` adapters (legacy
     `src/justdata/vision/sources.py` stays intact until Slice 4 deletes all legacy TensorFlow modules together).
   - **Proposed Changes:**
     - `justdata.vision.host.decode`: Implement Pillow `uint8` decoding enforcing shared 256 MiB raw-byte, 32,768 px
       dimension, and 64,000,000-pixel (`_MAX_IMAGE_PIXELS = 64_000_000`) header guards across all vision sources, plus
       canonical `decode_mask_png(contents: bytes, *, dtype: np.dtype = np.uint8) -> np.ndarray` (returning `HW1`
       `uint8` or `uint16` after 16-byte PNG signature and single-channel 8-bit/16-bit grayscale IHDR validation).
     - `justdata.vision.host.crops` & `justdata.vision.host.filters`: Implement all 7 `crop_type` modes (`none` plus the
       6 spatial crop strategies `random_resized`, `random_resized_hvflip`, `random_pad`, `random_hflip`,
       `resize_random_hflip`, `random_rot90_hflip`), `EvalViewConfig` (`center_crop`, `resize_crop`, `multi_crop`),
       DINOv2 stacked `global_crops`/`local_crops` `uint8` extraction with record-addressed `PCG64` RNG, and host OpenCV
       2D spatial filters.
     - `justdata.vision.host.sources`: Implement `FilePairRecordSource` (`files.py`), lazy-mmap Arrow `hf.py` forcing
       `Image(decode=False)` on image and mask columns (deferring `PIL`/`cv2` imports to record-decode calls so
       importing `justdata.vision.host.sources.hf` in an `[hf]`-only venv requires only `datasets`), `zenodo.py`
       preserving all v1.7.0 untrusted-archive thresholds and validation rules, `tfds.py` registering the `"tfds:"` URI
       prefix, and `wilds.py` (building its manifest in the main process to keep `torch` out of workers).
     - `justdata.vision.host.auto_augment` (conditional CPU RA/TA): Create only if Stage 0 Gate 4 locks CPU
       Pillow/OpenCV RA/TA, compiling RA/TA into `HostStage.augment` instead of `DeviceStage`.
1. **`src/justdata/vision/device/__init__.py` [Create], `src/justdata/vision/device/normalize.py` [Create],
   `src/justdata/vision/device/photometric.py` [Create], `src/justdata/vision/device/mixing.py` [Create], and
   `src/justdata/vision/device/pipelines.py` [Create]** *(plus `src/justdata/vision/device/auto_augment.py` [Create]
   **only if Stage 0 Gate 4 locks GPU pure-JAX RA/TA**)*
   - **Type / Scope:** Pure-JAX vision classification and SSL `DeviceOp`s.
   - **Proposed Changes:**
     - `justdata.vision.device.auto_augment` (conditional GPU RA/TA): Create only if Stage 0 Gate 4 locks GPU pure-JAX
       RA/TA. Implement sequential `[0, 255]` 4-family pure-JAX `RandAugment`, `TrivialAugment`, and
       `TrivialAugmentWide` over the canonical 14-op `RAND_AUGMENT_OPS` pool on the 31-bin `0..30` scale (with wider
       magnitude bounds under `TrivialAugmentWide` and no `jax.lax.while_loop`):
       - Family 0 (2×3 bilinear affine grid sample with constant RGB fill `128` and nearest mask fill
         `mask_fill_value`): `Identity`, `Rotate`, `ShearX`, `ShearY`, `TranslateX`, and `TranslateY`.
       - Family 1 (pointwise `[0, 255]`): `Brightness`, `Color`, `Contrast`, `Solarize`, and `Posterize`.
       - Family 2 (3×3 depthwise convolution): `Sharpness`.
       - Family 3 (histogram ops): `AutoContrast` and scatter-free `Equalize` computing 256-bin per-channel histograms
         via `jax.lax.scan` over 16 bin chunks of 16 gray levels (`x[..., None] == bins_16`, bounding boolean workspace
         to ~307 MiB at `B=128`, 224×224×3) followed by `jnp.cumsum` LUT gather.
     - `justdata.vision.device.photometric` & `justdata.vision.device.normalize`: Execute single post-policy
       `uint8 -> float32 / 255.0` scaling immediately after optional `[0, 255]` RA/TA, followed in `[0, 1]` `float32`
       domain by `photometric_distortion`, `color_jitter`, and DINOv2 asymmetric multi-crop PyTree ops (`ColorJitter`,
       `RandomGrayscale`, unconditional dense 2-pass separable 9×9 `GaussianBlur`, and `Solarize` at `[0, 1]` threshold
       `0.5` using `global_solarize_probs` and `local_solarize_prob`), then `mean_std` or `per_image` channel
       normalization and optional `NHWC -> NCHW` (`jax.vmap` over `V` for `multi_crop`).
     - `justdata.vision.device.mixing` & `justdata.vision.device.pipelines`: Implement `RandomErasing`, `[D, B_local]`
       `padding_mask`-aware `Mixup`/`CutMix` (supporting `bce_target` and `label_mode` in
       `("single_label", "multi_label", "event_frames")`), and `smooth_labels`.
1. **Slice 2 Tests**
   - **`[Create]`:** `tests/test_vision_device_auto_augment.py` (if Stage 0 Gate 4 locks GPU RA/TA) **or**
     `tests/test_vision_host_auto_augment.py` (if Stage 0 Gate 4 locks CPU RA/TA), validating multi-layer `[0, 255]`
     RA/TA semantics, scatter-free `Equalize` under deterministic GPU ops (when GPU-locked), and v1.7.0 tolerance and
     distributional parity.
   - **`[Modify]` (`tests/augmentation_harness.py` strictly additive until Slice 4):** `tests/augmentation_harness.py`,
     `tests/test_augmentation_seed_harness.py`, `tests/test_classification.py`, `tests/test_gaussian_filter.py`
     (retargeted onto `justdata.vision.host.filters` and `justdata.vision.device.photometric`),
     `tests/test_pipelines.py`, `tests/test_source_cache_paths.py`, `tests/test_stages.py`, `tests/test_transforms.py`,
     `tests/test_vision_mixing.py`, `tests/test_vision_preset_contracts.py`, `tests/test_vision_wilds_sources.py`,
     `tests/test_vision_zenodo_sources.py`.
1. **Slice 2 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest`.

#### Slice 3 — Vision Dense Semantic/Panoptic Segmentation & Vision Corruptions

All 45 legacy TensorFlow `vision/` modules remain on disk through Slice 3 (deleted atomically in Slice 4) so unmigrated
Slice 4 cross-modal and root suites continue passing at the Slice 3 Exit Gate.

1. **`src/justdata/vision/specs.py` [Modify], `src/justdata/vision/presets.py` [Modify],
   `src/justdata/vision/__init__.py` [Modify], `src/justdata/vision/pipelines.py` [Modify],
   `src/justdata/vision/minic.py` [Modify], and `src/justdata/corruptions.py` [Modify]**
   - **Type / Scope:** Dense segmentation/panoptic specs and presets, lazy `load_bucketed_eval` export, and vision
     corruption bundle builders.
   - **Proposed Changes:**
     - `justdata.vision.specs`:
       - Define `VisionSegmentationSpec(PipelineSpec)` with fields `recorded_geometry: bool = True`,
         `geometry: DenseGeometryConfig | None = None`, `eval_canvas: tuple[int, int] | None = None`,
         `photometric: PhotometricDistortionConfig | None = None`, `color_jitter: ColorJitterConfig | None = None`,
         `emit_semantic_targets: bool = True`, `keep_original_mask: bool = False`, `image_size: int = 224`,
         `crop_type: Literal["none", "random_resized", "random_resized_hvflip", "random_pad", "random_hflip", "resize_random_hflip", "random_rot90_hflip"] = "random_resized"`,
         `augment_type: Literal["none", "rand_augment", "trivial_augment", "trivial_augment_wide", "color_jitter"] = "none"`,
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
       - Enforce `validate()` invariants on both specs: reject simultaneous non-`None` `photometric` and `color_jitter`
         (`ValueError`); on `VisionSegmentationSpec` with `recorded_geometry=True`, require `geometry is not None` and
         reject `augment_type != "none"`, `ra_config is not None`, or `ta_config is not None`; on
         `VisionSegmentationSpec` with `recorded_geometry=False`, reject `geometry is not None`,
         `photometric is not None`, `color_jitter is not None`, `emit_semantic_targets=True`, or
         `keep_original_mask=True`.
     - `justdata.vision.presets` & `justdata.vision.__init__`: Register the 4 built-in dense segmentation presets
       (`kitti_road`, `segmentation_a1`, `segmentation_a2`, `segmentation_a3`) in `PRESET_REGISTRY` (retaining legacy v1
       preset helpers until Slice 4) and lazily re-export `load_bucketed_eval` in `justdata.vision.__init__`.
     - `justdata.vision.pipelines`: Add `load_dense_from_files(...) -> PipelineBundle` wrapping
       `justdata.vision.host.geometry.dense_views_from_files` alongside legacy v1 pipeline functions (removed at Slice 4
       cutover).
     - `justdata.vision.minic` & `justdata.corruptions` (vision branch): Implement
       `create_minic_datasets(source, split, spec: PipelineSpec, *, corruption_types: str | Sequence[str], severity: int = 3, loader_options: LoaderOptions, corruption_versions: Mapping[str, str] | None = None, data_dir: str | os.PathLike | None = None, topology: TopologySpec | None = None, cache: CachePolicy | None = None, sidecar: MetadataSidecar | None = None, pre_filter: MetadataFilter | None = None) -> PipelineBundle | list[PipelineBundle]`
       (returning a single `PipelineBundle` for `str` and `list[PipelineBundle]` for sequences, bumping default
       `_LEGACY_MINIC_VERSIONS` to `{"blur": "2.0.0", "digital": "2.0.0", "noise": "2.0.0", "weather": "2.0.0"}`) and
       the `modality="vision"` branch of
       `create_corruption_datasets(modality: Literal["vision", "acoustic"], source, split, spec: PipelineSpec, *, corruption_types: str | Sequence[str], severity: int, loader_options: LoaderOptions, **kwargs) -> PipelineBundle | list[PipelineBundle]`,
       retaining transitional v1 TensorFlow dispatch when `not isinstance(spec, PipelineSpec)` until Slice 4 cutover
       removes it.
1. **`src/justdata/vision/host/geometry.py` [Create], `src/justdata/vision/host/panoptic_targets.py` [Create],
   `src/justdata/vision/host/semantic_targets.py` [Create], `src/justdata/vision/host/heatmaps.py` [Create],
   `src/justdata/vision/host/colorspace.py` [Create], `src/justdata/vision/host/compositing.py` [Create],
   `src/justdata/vision/host/horizon.py` [Create], `src/justdata/vision/host/poisson.py` [Create],
   `src/justdata/vision/host/corruptions/__init__.py` [Create], `src/justdata/vision/host/corruptions/registry.py`
   [Create], `src/justdata/vision/host/corruptions/continuous.py` [Create],
   `src/justdata/vision/host/corruptions/standard.py` [Create], `src/justdata/vision/host/corruptions/_conditions.py`
   [Create], `src/justdata/vision/host/corruptions/atmosphere.py` [Create],
   `src/justdata/vision/host/corruptions/blur.py` [Create], `src/justdata/vision/host/corruptions/digital.py` [Create],
   `src/justdata/vision/host/corruptions/exposure.py` [Create], `src/justdata/vision/host/corruptions/lens.py` [Create],
   `src/justdata/vision/host/corruptions/motion.py` [Create], `src/justdata/vision/host/corruptions/noise.py` [Create],
   `src/justdata/vision/host/corruptions/precipitation.py` [Create], `src/justdata/vision/host/corruptions/water.py`
   [Create], and `src/justdata/vision/host/corruptions/weather.py` [Create]**
   - **Type / Scope:** JAX- and `scipy`-free dense geometry, compact targets, host restoration, and per-sample vision
     corruptions.
   - **Proposed Changes:**
     - `justdata.vision.host.geometry`: Reuse frozen `DenseGeometryConfig` and `PanopticGeometryConfig` (host
       `np.float64` coordinate math, canonical `sample["geometry"]` keys `original_size`, `resized_size`, `crop_box`,
       `post_padding`, `horizontal_flip`, fixed `eval_canvas`, `source_valid_mask`, and `pixel_valid_mask`) and
       re-export `decode_mask_png` from `justdata.vision.host.decode`. Implement
       `dense_views_from_files(image_paths, config: DenseGeometryConfig, *, mask_paths=None, mask_dtype=np.uint8, seeds=None) -> tuple[FilePairRecordSource, HostTransform]`
       and OpenCV `cv2.INTER_LINEAR` `restore_dense_scores` / `restore_dense_predictions`. Implement
       `read_original_mask(source: RecordSource, index: int, *, key: str = "mask") -> np.ndarray`: return materialized
       2D integer ndarrays directly; for unmaterialized PNG bytes or paths, auto-detect 8-bit vs. 16-bit grayscale IHDR
       via `decode_mask_png` and squeeze `HW1 -> HW` for `"mask"`, or decode `"panoptic_mask"` via RGB PNG +
       `decode_panoptic_rgb` (`R + 256*G + 65536*B -> int64[H, W]`) or single-channel integer PNG when grayscale.
     - `justdata.vision.host.panoptic_targets` & `justdata.vision.host.semantic_targets`: Emit compact
       `target_index_map: int16[H, W]` and 1D target tables.
     - `justdata.vision.host` image helpers & `justdata.vision.host.corruptions`: Port `heatmaps.py`, `colorspace.py`,
       `compositing.py`, `horizon.py`, pure-NumPy `np.float64` `poisson.py`, and all vision corruption families
       (continuous-strength, severity-only, and legacy Mini-C — all bumping descriptor version to `2.0.0`) to NumPy,
       OpenCV, and Pillow.
1. **`src/justdata/vision/device/targets.py` [Create], `src/justdata/vision/device/geometry.py` [Create],
   `src/justdata/vision/eval_buckets.py` [Create], `src/justdata/vision/device/normalize.py` [Modify],
   `src/justdata/vision/device/photometric.py` [Modify], and the locked RA/TA module
   (`src/justdata/vision/device/auto_augment.py` [Modify] or `src/justdata/vision/host/auto_augment.py` [Modify])**
   - **Type / Scope:** Late device mask expansion, dense photometric/padding restoration, optional static upsampling,
     and bucketed evaluation builder (outside `src/justdata/vision/host/`).
   - **Proposed Changes:**
     - `justdata.vision.device.targets`: Expand `target_index_map` to 4D `targets["masks"]` as the final `DeviceOp`.
     - `justdata.vision.device.normalize` & `justdata.vision.device.photometric`: Implement `source_valid_mask`-masked
       `adjust_contrast`
       (`jnp.sum(jnp.where(source_valid_mask, gray, 0.0)) / jnp.maximum(jnp.sum(source_valid_mask), 1.0)`) in
       `photometric_distortion` vs. unmasked `color_jitter`; restore
       `(jnp.asarray(image_pad_value, dtype=jnp.float32) / 255.0)` on `~source_valid_mask[..., None]` whenever
       `image_pad_mode == "CONSTANT"` both at `uint8 -> float32 / 255.0` scaling and at the end of
       `photometric_distortion` prior to `(x - mean) / std` channel normalization.
     - Locked RA/TA module: Enforce non-recorded-only mask-synced affine RA/TA (forbidding affine RA/TA on
       recorded-geometry and panoptic specs).
     - `justdata.vision.device.geometry`: Add static-shape `upsample_logits_to_canvas`.
     - `justdata.vision.eval_buckets`: Implement
       `load_bucketed_eval(source, split, spec, *, loader_options, buckets, data_dir=None, topology=None) -> list[tuple[tuple[int, int], PipelineBundle]]`.
1. **Slice 3 Tests & LaRS Examples [Modify]**
   - **Examples:** `examples/vision/lars_local_inventory.py`, `examples/vision/lars_segmentation_presets_plot.py`
     (executed by `tests/test_lars_local_example.py`, importing `admit_inventory` and `open_inventory` from top-level
     `justdata`).
   - **Tests:** `tests/test_compositing.py`, `tests/test_condition_corruptions.py`, `tests/test_corruptions.py`,
     `tests/test_dense_geometry.py`, `tests/test_golden_poisson.py` (retaining the OpenCV 5 `mask.copy()` oracle and
     existing tolerance while replacing `tf.image.resize` in `_smooth()` with
     `cv2.resize(..., interpolation=cv2.INTER_LINEAR)`), `tests/test_identity_sidecars.py`,
     `tests/test_lars_local_example.py`, `tests/test_loader.py`, `tests/test_panoptic_targets.py`,
     `tests/test_pipeline_contracts.py`, `tests/test_presets.py`, `tests/test_registry.py`,
     `tests/test_segmentation.py`, `tests/test_segmentation_presets.py`, `tests/test_semantic_targets.py`.
1. **Slice 3 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest`.

#### Slice 4 — Acoustic Host, Acoustic Device & Final TensorFlow Cutover

Before removing TensorFlow from `pyproject.toml`, generate deterministic `tests/fixtures/v1_7_reference.npz` (`< 2 MiB`)
from the frozen `1.x` tag (capturing fixed seed-`0` synthetic inputs and v1.7.0 outputs over a `64` × `64` × `3` `uint8`
RGB image, `64` × `64` `uint8` class mask, `32` × `32` × `4` `float32` dense score tensor, `4` × `16` × `8` `float64`
Welford feature batch, and severity `1..5` reference corruptions) so `tests/test_v1_numerical_parity.py` verifies
v1.7.0-vs-v2.0 deterministic parity without TensorFlow installed. Delete the legacy directory package
`src/justdata/acoustic/corruptions/` **before** (or atomically with) creating the module file
`src/justdata/acoustic/corruptions.py` to prevent Python package-vs-module shadowing.

1. **`src/justdata/acoustic/__init__.py` [Modify], `src/justdata/acoustic/configs.py` [Modify],
   `src/justdata/acoustic/datasets.py` [Modify], `src/justdata/acoustic/presets.py` [Modify],
   `src/justdata/acoustic/dcase2025.py` [Modify], `src/justdata/acoustic/schema.py` [Modify],
   `src/justdata/acoustic/evals.py` [Modify], `src/justdata/acoustic/stats.py` [Modify], and
   `src/justdata/corruptions.py` [Modify]**
   - **Type / Scope:** Eager JAX-free acoustic registration, lazy PEP 562 acoustic API, non-`host/` DCASE/stats
     orchestrators, and acoustic corruption dispatch.
   - **Proposed Changes:**
     - `justdata.acoustic.__init__`: On `import justdata.acoustic`, eagerly import JAX-free `justdata.acoustic.configs`,
       `justdata.acoustic.datasets`, `justdata.acoustic.presets`, `justdata.acoustic.schema`, and
       `justdata.acoustic.evals` (satisfying the `AGENTS.md` registration contract without importing `jax`), while
       keeping `justdata.acoustic.device` and JAX bundle orchestrators (`corruptions`, `dcase2025`, `stats`) lazy behind
       PEP 562 `__getattr__`. Re-export `MetadataFilter`, `filter_by_metadata`, and `groupby_metadata` from
       `justdata.core.filters`, the 12 augmentation `*Config` dataclasses from `justdata.acoustic.configs`, and all 25
       JAX-free model-family builders (20 `AudioPreset` builders + 5 `FrontendConfig` builders) and shared constants
       (`AST_REFERENCE_COMMIT`, `AST_RECIPE_CONFIGS`, `AST_MIX_LABEL`, `AST_MIX_LAMBDA`, `AST_MIX_WAVEFORM`,
       `PATCH_GRID`, `PATCHOUT`, `DCASE_CLASSES`) from `justdata.acoustic.presets`.
     - `justdata.acoustic.configs`: Inherit `AudioPreset` from `justdata.core.specs.PipelineSpec` (removing
       runtime-owned `metadata_mode`, now owned solely by `LoaderOptions`) and implement
       `compile(mode, *, start_cutpoint=None, mixing_scope="per_device", data_shards=1) -> PipelinePlan` (supporting
       pre-STFT `WavMix`/`ast_mix_waveforms`, exact AST ordering, and `"host_preprocessed"`, `"host_ready"`, and
       `"device_frontend"`) plus `backend_versions()`
       (`{"soundfile": ..., "soxr": ..., **({"av": ...} if av_used else {})}`). Relocate all 12 frozen augmentation
       `*Config` dataclasses (`RandomGainConfig`, `RandomTimeShiftConfig`, `AdditiveNoiseConfig`,
       `RandomClippingConfig`, `DynamicRangeCompressionConfig`, `RIRConvolutionConfig`, `SpeedPerturbConfig`,
       `CodecSimulationConfig`, `AudioMixupConfig`, `AudioWavMixConfig`, `AudioCutMixSpecConfig`,
       `AudioBatchMixStyleConfig`) and `expected_audio_static_shape` here. Change `AudioPreprocessConfig.resampler` to
       `Literal["soxr", "identity"] = "soxr"` across all 27 built-in acoustic presets (including
       `dcase2025_task1_native_44k_1s`). Change `MelConfig.filterbank_impl` to
       `Literal["kaldi_compatible", "slaney", "htk", "torchaudio", "efficientat_kaldi"] = "kaldi_compatible"` (updating
       `panns_frontend()` from `"librosa"` to `"slaney"`).
     - `justdata.acoustic.presets` & `justdata.acoustic.datasets`: Consolidate all 25 JAX-free model-family builders (20
       `AudioPreset` builders + 5 `FrontendConfig` builders: `ast_*`, `ced_*`, `efficientat_*`, `dymn_*`,
       `dcase2025_task1_*`, `panns_*`, `passt_*`) and shared model-family constants directly into JAX-free
       `justdata.acoustic.presets` (retiring v1 `ast_pipeline` with v1 `DataPipeline` factories); register acoustic
       `DatasetInfo` records and URI loaders (`"hf_audio:"`, `"local_audio:"`, `"dcase2025:"` / `"dcase2025_task1"`) in
       `justdata.acoustic.datasets`.
     - `justdata.acoustic.schema` & `justdata.acoustic.evals`: Add `WAVEFORM_LENGTH = "waveform_length"` (exported in
       `__all__`) and `waveform_length: NotRequired[Any]` on `AudioSample` in `schema.py` with no `jax` import; retain
       NumPy `evals.py`.
     - `justdata.acoustic.dcase2025`: Re-export the JAX-free split-safety and parser symbols from
       `justdata.acoustic.host.sources.dcase2025`, and implement
       `make_source_dataset(dataset: str = "dcase2025_task1", split: str = "dev_train_25", source_domain: Mapping[str, Any] | None = None, spec: AudioPreset | str = "dcase2025_task1_efficientat_32k_1s", *, global_batch_size: int = 32, loader_options: LoaderOptions | None = None, allow_stats: bool = True, allow_override: bool = False, data_dir: str | os.PathLike | None = None, topology: TopologySpec | None = None, cache: CachePolicy | None = None, sidecar: MetadataSidecar | None = None, pre_filter: MetadataFilter | None = None) -> PipelineBundle`
       (and symmetric `make_target_dataset` defaulting `split="dev_test"`, `target_domain=None`, `allow_stats=False`).
       When `loader_options is None`, default `mode="train"` on source `"dev_train_25"` and `mode="eval"` otherwise;
       honor `loader_options.mode` verbatim when supplied; enforce
       `assert_stats_allowed(split, allow_override=allow_override)` when `allow_stats=True`; compose `source_domain` (or
       `target_domain`) with `pre_filter` via `filter_by_metadata(**source_domain) & pre_filter` (or
       `filter_by_metadata(**target_domain) & pre_filter`) when both are provided.
     - `justdata.acoustic.stats` & `justdata.corruptions` (acoustic branch): Implement
       `compute_feature_stats(bundle, *, feature_key="features", axes=("time",), groupby="device", cutpoint="device_frontend", allow_override=False)`
       (defaulting `feature_key="features"` because all acoustic frontends emit `"features"` at
       `cutpoint="device_frontend"` prior to final `output_key` layout remapping) validating split(s) in the source
       descriptor in `bundle.config` via `assert_stats_allowed(split, allow_override=allow_override)` before delegating
       to `justdata.jax.stats.compute_feature_stats`; wire `create_corruption_datasets(modality="acoustic", ...)` to
       `justdata.acoustic.corruptions.create_audio_corruption_datasets` and remove the transitional v1 vision branch.
1. **`src/justdata/acoustic/corruptions.py` [Create]** *(only after deleting `src/justdata/acoustic/corruptions/`)*
   - **Type / Scope:** Non-`host/` acoustic corruption bundle builder and public re-exports.
   - **Proposed Changes:**
     - Export
       `__all__ = ["apply_audio_corruption", "create_audio_corruption_datasets", "get_audio_corruption", "has_audio_corruption", "list_audio_corruptions", "register_audio_corruption"]`
       (re-exporting JAX-free operators and registry helpers from `justdata.acoustic.host.corruptions`).
     - Implement `create_audio_corruption_datasets` accepting `data_dir=None`,
       `corruption_domain: Literal["waveform", "spectrogram"] = "waveform"`, `corruption_configs=None`, `cache=None`,
       and `cache_dir=None`.
     - For `corruption_domain == "spectrogram"`, require `loader_options.mode == "eval"` and
       `topology.process_count == 1`, raise `ValueError` if both `cache` and `cache_dir` are `None` or both are
       supplied, and default `cache_dir` to
       `CachePolicy(Path(cache_dir) / "spectrogram_base", max_bytes=32 * 1024**3, max_examples=1_000_000)`. Materialize
       the full deterministic eval `DeviceStage` once via `justdata.jax.etl` and attach an empty `DeviceStage(())` to
       each returned `PipelineBundle`.
1. **`src/justdata/acoustic/host/__init__.py` [Create], `src/justdata/acoustic/host/adapters.py` [Create],
   `src/justdata/acoustic/host/decoding.py` [Create], `src/justdata/acoustic/host/resampling.py` [Create],
   `src/justdata/acoustic/host/channel.py` [Create], `src/justdata/acoustic/host/preprocessing.py` [Create],
   `src/justdata/acoustic/host/_signal.py` [Create], `src/justdata/acoustic/host/segment.py` [Create],
   `src/justdata/acoustic/host/eval_views.py` [Create], `src/justdata/acoustic/host/metadata.py` [Create],
   `src/justdata/acoustic/host/waveform_augment.py` [Create], `src/justdata/acoustic/host/corruptions/__init__.py`
   [Create], `src/justdata/acoustic/host/corruptions/codec.py` [Create],
   `src/justdata/acoustic/host/corruptions/device.py` [Create], `src/justdata/acoustic/host/corruptions/dynamics.py`
   [Create], `src/justdata/acoustic/host/corruptions/filters.py` [Create],
   `src/justdata/acoustic/host/corruptions/noise.py` [Create], `src/justdata/acoustic/host/corruptions/registry.py`
   [Create], `src/justdata/acoustic/host/corruptions/reverb.py` [Create],
   `src/justdata/acoustic/host/corruptions/timefreq.py` [Create], `src/justdata/acoustic/host/sources/__init__.py`
   [Create], `src/justdata/acoustic/host/sources/hf.py` [Create], `src/justdata/acoustic/host/sources/local.py`
   [Create], `src/justdata/acoustic/host/sources/_manifests.py` [Create],
   `src/justdata/acoustic/host/sources/dcase2025.py` [Create], and `src/justdata/acoustic/host/sources/_dcase.py`
   [Create]**
   - **Type / Scope:** JAX- and `scipy`-free acoustic host modules.
   - **Proposed Changes:**
     - `justdata.acoustic.host.decoding` & `justdata.acoustic.host.resampling`: Scope `AudioDecoder` to `decoding.py`
       (GIL-releasing `soundfile` fast path plus optional `[acoustic-ffmpeg]` `av` demuxer, enforcing a 256 MiB /
       67,108,864 total `float32` sample budget, `_MAX_DECODED_AUDIO_SAMPLES = 67_108_864`, via header inspection and
       bounded chunk reads); implement direct `soxr` resampling in `resampling.py`.
     - `justdata.acoustic.host.channel`, `justdata.acoustic.host.preprocessing`, `justdata.acoustic.host._signal` &
       `justdata.acoustic.host.segment`: Implement pure-NumPy channel selection, `remove_dc_offset` /
       `normalize_waveform` (`"none"`, `"peak"`, `"rms"`, rejecting `"lufs"` with `ValueError`) / `clip_value`
       (`preprocessing.py`), shared DSP helpers `_fit_length`, `_convolve_channels` (`np.fft.rfft`/`irfft`),
       `_normalize_noise`, `_add_at_snr`, and `_pink_noise` (`_signal.py`), and `segment.py` emitting
       `waveform_length: int32` (zero-padding short clips `<= n_fft // 2` up to `n_fft // 2 + 1` before reflect STFT
       framing, and sizing AST static waveform buffers to
       `T = max(int(round(input_duration * sr)), (target_length - 1) * hop_length + win_length)` with
       `waveform_length = min(raw_len, T)`).
     - `justdata.acoustic.host.eval_views` & `justdata.acoustic.host.metadata`: Emit `[B, V, T]` for `multi_crop` inside
       static batched `PipelineBundle`s while exposing `sliding` solely via the direct host helper `generate_eval_views`
       (rejected unconditionally in static batched `PipelineBundle`s); port `MetadataEncoder` and acoustic metadata
       projection helpers to pure NumPy in `metadata.py`.
     - `justdata.acoustic.host.waveform_augment` & `justdata.acoustic.host.corruptions`: Port all per-sample waveform
       augmentations and audio corruption operators to pure NumPy with no `justdata.jax` imports.
     - `justdata.acoustic.host.sources`: Implement `hf.py` forcing `Audio(decode=False)` (deferring `soundfile`/`soxr`
       imports to record-decode calls so importing `justdata.acoustic.host.sources.hf` in an `[hf]`-only venv requires
       only `datasets`), `local.py`, and JAX-free `dcase2025.py` (with `_dcase.py` and `_manifests.py`) providing
       `DCASE2025RecordSource`, manifest/row parsers `parse_scene_from_row`, `parse_device_from_row`,
       `parse_city_from_row`, and `parse_source_recording_id`, device/split tables `known_train_devices`,
       `real_devices`, `simulated_devices`, and `allow_stats_on_split`, `SplitLeakageError`, and `assert_stats_allowed`.
1. **`src/justdata/acoustic/device/__init__.py` [Create], `src/justdata/acoustic/device/frontends/__init__.py` [Create],
   `src/justdata/acoustic/device/frontends/stft.py` [Create], `src/justdata/acoustic/device/frontends/mel.py` [Create],
   `src/justdata/acoustic/device/frontends/log.py` [Create], `src/justdata/acoustic/device/frontends/mfcc.py` [Create],
   `src/justdata/acoustic/device/frontends/pcen.py` [Create], `src/justdata/acoustic/device/frontends/kaldi.py`
   [Create], `src/justdata/acoustic/device/frontends/ast.py` [Create], `src/justdata/acoustic/device/compat/__init__.py`
   [Create], `src/justdata/acoustic/device/compat/ast.py` [Create], `src/justdata/acoustic/device/compat/efficientat.py`
   [Create], `src/justdata/acoustic/device/augment/__init__.py` [Create],
   `src/justdata/acoustic/device/augment/spectrogram.py` [Create], `src/justdata/acoustic/device/augment/patchout.py`
   [Create], `src/justdata/acoustic/device/augment/batch.py` [Create], `src/justdata/acoustic/device/normalization.py`
   [Create], `src/justdata/acoustic/device/layouts.py` [Create], `src/justdata/acoustic/device/labels.py` [Create], and
   `src/justdata/acoustic/device/pipelines.py` [Create]**
   - **Type / Scope:** Pure-JAX acoustic `DeviceOp`s (omitting empty `src/justdata/acoustic/device/compat/ced.py`,
     `src/justdata/acoustic/device/compat/panns.py`, and `src/justdata/acoustic/device/compat/passt.py` since their
     builders are JAX-free in `justdata.acoustic.presets`).
   - **Proposed Changes:**
     - `justdata.acoustic.device.frontends`: Precompute Hann/Povey windows and Kaldi, Slaney, HTK, Torchaudio, and
       EfficientAT mel filterbanks in host `np.float64` before casting to `jnp.float32`. For `"slaney"`, compute
       piecewise linear-below-`1000.0 Hz` (`f_sp = 200.0 / 3.0`) and log-above-`1000.0 Hz`
       (`logstep = np.log(6.4) / 27.0`) bin edges over `np.linspace(0.0, sr / 2.0, 1 + n_fft // 2, dtype=np.float64)`
       with Slaney area normalization `2.0 / (mel_hz[2 : n_mels + 2] - mel_hz[:n_mels])[:, None]`. For MFCC (`mfcc.py`),
       precompute the `M` × `n_mfcc` DCT-II basis in host `np.float64` as
       `W[m, k] = np.sqrt(2.0 / M) * np.cos(np.pi * (m + 0.5) * k / M)` and contract with
       `precision=jax.lax.Precision.HIGHEST` (matching `tf.signal.mfccs_from_log_mel_spectrograms` on all bins including
       `k=0` within `atol <= 1e-6`). Implement all 5 certified frontend families (AST, EfficientAT/DyMN, PaSST, CED,
       PANNs Cnn14) plus STFT, Mel, LogMel, MFCC, PCEN (`jax.lax.scan`), and Kaldi fbank with
       `precision=jax.lax.Precision.HIGHEST`, `waveform_length`-masked AST DC removal, and `valid_frames` zero-masking
       (`valid_frames = jnp.where(waveform_length >= win_length, (waveform_length - win_length) // hop_length + 1, 0)`,
       masking `frame_idx >= valid_frames` to `0.0`).
     - `justdata.acoustic.device.compat`: Implement `ast_pad_or_crop_fbank`, `ast_specaugment`, `ast_normalize_fbank`,
       `ast_add_noise_and_roll`, and `ast_mix_waveforms` (primary `len_a` length semantics + masked mean subtraction) in
       `src/justdata/acoustic/device/compat/ast.py`, and `efficientat_logmel` in
       `src/justdata/acoustic/device/compat/efficientat.py`.
     - `justdata.acoustic.device.augment`, `justdata.acoustic.device.normalization`, `justdata.acoustic.device.layouts`,
       `justdata.acoustic.device.labels` & `justdata.acoustic.device.pipelines`: Implement `SpecAugment`, `Patchout`,
       normalization, `layouts.py` (including `pad_or_crop_time`, `pad_time_to_multiple`, `pad_to_patch_multiple`, and
       `cast_audio_dtype`), `labels.py`, pre-STFT `WavMix` (`waveform_length = jnp.maximum(len_a, len_b)`), and
       `[D, B_local]` `padding_mask`-aware `AudioMixup`, `AudioCutMix`, and `BatchMixStyle`.
1. **Atomic Legacy TensorFlow Deletion (115 legacy files) & Staging Promotion [Delete] / [Modify]**
   - **Core staging promotion (`[Modify]` / `[Delete]`):** Replace `src/justdata/core/inventory.py` [Modify],
     `src/justdata/core/cache.py` [Modify], and `src/justdata/core/replay.py` [Modify] with the Slice 1 implementations
     from `src/justdata/core/_inventory_v2.py` [Delete], `src/justdata/core/_cache_v2.py` [Delete], and
     `src/justdata/core/_replay_v2.py` [Delete], updating internal imports in `src/justdata/__init__.py` [Modify],
     `src/justdata/core/__init__.py` [Modify], `src/justdata/core/metadata.py` [Modify], and
     `src/justdata/jax/loader.py` [Modify].
   - **Core & vision legacy cleanup (`[Modify]`):** Remove all transitional v1 TensorFlow imports, registries, and
     branches from `src/justdata/core/__init__.py`, `src/justdata/core/registry.py`, `src/justdata/core/sources.py`,
     `src/justdata/core/filters.py`, `src/justdata/core/stats.py`, `src/justdata/core/metadata.py`,
     `src/justdata/vision/__init__.py`, `src/justdata/vision/datasets.py`, `src/justdata/vision/presets.py`,
     `src/justdata/vision/pipelines.py`, `src/justdata/vision/minic.py`, and `src/justdata/corruptions.py` (promoting
     `register_record_source_loader` / `get_record_source_loader` to `register_source_loader` / `get_source_loader` and
     removing `make_stats_iterator`, `_apply_stats_metadata_mode`, `load_tfds_splits`,
     `_dataset_from_materialized_records`, `register_default_source_loader`, `metadata_filter_predicate`, and TensorFlow
     `py_function` sidecar helpers).
   - **Core legacy modules deleted (9 files):** `src/justdata/core/_records.py`, `src/justdata/core/execution.py`,
     `src/justdata/core/config_resolution.py`, `src/justdata/core/finalization.py`, `src/justdata/core/label_mixing.py`,
     `src/justdata/core/augmentations.py`, `src/justdata/core/adapters.py`, `src/justdata/core/presets.py`,
     `src/justdata/core/loader.py`.
   - **Vision legacy TensorFlow modules deleted (45 files):**
     - `src/justdata/vision/augmentations/__init__.py`, `src/justdata/vision/augmentations/auto.py`,
       `src/justdata/vision/augmentations/color.py`, `src/justdata/vision/augmentations/composed.py`,
       `src/justdata/vision/augmentations/geometric.py`, `src/justdata/vision/augmentations/mixing.py`,
       `src/justdata/vision/augmentations/registry.py`, `src/justdata/vision/augmentations/EGM.md`.
     - `src/justdata/vision/corruptions/__init__.py`, `src/justdata/vision/corruptions/_conditions.py`,
       `src/justdata/vision/corruptions/atmosphere.py`, `src/justdata/vision/corruptions/blur.py`,
       `src/justdata/vision/corruptions/continuous.py`, `src/justdata/vision/corruptions/digital.py`,
       `src/justdata/vision/corruptions/exposure.py`, `src/justdata/vision/corruptions/lens.py`,
       `src/justdata/vision/corruptions/motion.py`, `src/justdata/vision/corruptions/noise.py`,
       `src/justdata/vision/corruptions/precipitation.py`, `src/justdata/vision/corruptions/registry.py`,
       `src/justdata/vision/corruptions/standard.py`, `src/justdata/vision/corruptions/water.py`,
       `src/justdata/vision/corruptions/weather.py`, `src/justdata/vision/corruptions/EGM.md`.
     - `src/justdata/vision/encodings/__init__.py`, `src/justdata/vision/encodings/heatmaps.py`,
       `src/justdata/vision/encodings/panoptic_targets.py`, `src/justdata/vision/encodings/semantic_targets.py`,
       `src/justdata/vision/encodings/EGM.md`.
     - `src/justdata/vision/tasks/__init__.py`, `src/justdata/vision/tasks/classification.py`,
       `src/justdata/vision/tasks/depth.py`, `src/justdata/vision/tasks/panoptic.py`,
       `src/justdata/vision/tasks/segmentation.py`, `src/justdata/vision/tasks/EGM.md`.
     - `src/justdata/vision/sources.py`, `src/justdata/vision/stages.py`, `src/justdata/vision/transforms.py`,
       `src/justdata/vision/colorspace.py`, `src/justdata/vision/compositing.py`, `src/justdata/vision/filters.py`,
       `src/justdata/vision/geometry.py`, `src/justdata/vision/horizon.py`, `src/justdata/vision/poisson.py`,
       `src/justdata/vision/utils.py`.
   - **Audio alias deleted (2 files):** `src/justdata/audio/__init__.py`, `src/justdata/audio/EGM.md`.
   - **Acoustic flat modules deleted (24 files):** `src/justdata/acoustic/adapters.py`,
     `src/justdata/acoustic/batching.py`, `src/justdata/acoustic/channel.py`, `src/justdata/acoustic/_dcase.py`,
     `src/justdata/acoustic/decoding.py`, `src/justdata/acoustic/eval_views.py`, `src/justdata/acoustic/filters.py`,
     `src/justdata/acoustic/jax.py`, `src/justdata/acoustic/labels.py`, `src/justdata/acoustic/layouts.py`,
     `src/justdata/acoustic/_manifests.py`, `src/justdata/acoustic/metadata.py`,
     `src/justdata/acoustic/normalization.py`, `src/justdata/acoustic/pipelines.py`,
     `src/justdata/acoustic/postprocessing.py`, `src/justdata/acoustic/preprocessing.py`,
     `src/justdata/acoustic/_random.py`, `src/justdata/acoustic/registry.py`, `src/justdata/acoustic/resampling.py`,
     `src/justdata/acoustic/segment.py`, `src/justdata/acoustic/_signal.py`, `src/justdata/acoustic/sources.py`,
     `src/justdata/acoustic/stages.py`, `src/justdata/acoustic/tasks.py`.
   - **Acoustic legacy subdirectories deleted (35 files):**
     - `src/justdata/acoustic/augment/__init__.py`, `src/justdata/acoustic/augment/_common.py`,
       `src/justdata/acoustic/augment/batch.py`, `src/justdata/acoustic/augment/configs.py`,
       `src/justdata/acoustic/augment/patchout.py`, `src/justdata/acoustic/augment/spectrogram.py`,
       `src/justdata/acoustic/augment/waveform.py`, `src/justdata/acoustic/augment/EGM.md`.
     - `src/justdata/acoustic/compat/__init__.py`, `src/justdata/acoustic/compat/ast.py`,
       `src/justdata/acoustic/compat/ced.py`, `src/justdata/acoustic/compat/efficientat.py`,
       `src/justdata/acoustic/compat/panns.py`, `src/justdata/acoustic/compat/passt.py`,
       `src/justdata/acoustic/compat/EGM.md`.
     - `src/justdata/acoustic/corruptions/__init__.py`, `src/justdata/acoustic/corruptions/codec.py`,
       `src/justdata/acoustic/corruptions/datasets.py`, `src/justdata/acoustic/corruptions/device.py`,
       `src/justdata/acoustic/corruptions/dynamics.py`, `src/justdata/acoustic/corruptions/filters.py`,
       `src/justdata/acoustic/corruptions/noise.py`, `src/justdata/acoustic/corruptions/registry.py`,
       `src/justdata/acoustic/corruptions/reverb.py`, `src/justdata/acoustic/corruptions/timefreq.py`,
       `src/justdata/acoustic/corruptions/EGM.md` *(deleted before creating `src/justdata/acoustic/corruptions.py`)*.
     - `src/justdata/acoustic/frontends/__init__.py`, `src/justdata/acoustic/frontends/ast.py`,
       `src/justdata/acoustic/frontends/kaldi.py`, `src/justdata/acoustic/frontends/log.py`,
       `src/justdata/acoustic/frontends/mel.py`, `src/justdata/acoustic/frontends/mfcc.py`,
       `src/justdata/acoustic/frontends/pcen.py`, `src/justdata/acoustic/frontends/stft.py`,
       `src/justdata/acoustic/frontends/EGM.md`.
1. **Final TensorFlow Cutover & Preflight Update (`pyproject.toml` [Modify], `src/justdata/__init__.py` [Modify],
   `uv.lock` [Modify], `tests/doctor/test_package_support.sh` [Modify], and `benchmarks/gpu_preflight.py` [Modify])**
   - **Proposed Changes:**
     - `pyproject.toml`, `src/justdata/__init__.py` & `uv.lock`:
       - Finalize `version` and `__version__ = "2.0.0"`, update `description` to remove TensorFlow framing, and remove
         `tensorflow>=2.18.1` and `tensorflow-datasets>=4.9.9` from `[project].dependencies`.
       - Set `[vision] = ["pillow>=12.2.0", "opencv-python-headless"]` and
         `[acoustic] = ["soundfile>=0.12", "soxr>=0.5"]`; set both `[project.optional-dependencies].dev` and
         `[dependency-groups].dev` (preserving `{ include-group = "lint" }` in `[dependency-groups].dev`) to
         `["datasets>=4.5.0", "matplotlib>=3.10.8", "opencv-python-headless", "pillow>=12.2.0", "pytest>=9.0.2", "soundfile>=0.12", "soxr>=0.5"]`.
       - Configure `[tool.uv] conflicts = [[{"extra": "golden"}, {"extra": "wilds"}]]` with `[tool.uv.sources]`
         `torch = { index = "pytorch-cpu", extra = "golden" }` and
         `torchaudio = { index = "pytorch-cpu", extra = "golden" }`.
       - Delete `replace-imports-with-any = ["tensorflow.**"]` from `[tool.ty.analysis]` (keeping root Ruff `TID251`
         dedicated to the host `jax`/`jaxlib`/`scipy` ban), and relock `uv.lock` via `uv@0.11.16 lock`.
     - `tests/doctor/test_package_support.sh`: Expand loop to `for extra in base vision acoustic hf;`, remove
       `--torch-backend cpu` from `uv pip install`, assert `importlib.util.find_spec(pkg) is None` for
       `("tensorflow", "torch", "torchcodec")` in every venv, and run extra-scoped fresh-subprocess `sys.modules`
       assertions confirming `"jax"`, `"jaxlib"`, and `"scipy"` stay absent (`import justdata; import justdata.core` in
       `base`; `import justdata.vision; import justdata.vision.host` in `vision`;
       `import justdata.acoustic; import justdata.acoustic.host` in `acoustic`; and
       `import datasets; import justdata.vision.host.sources.hf; import justdata.acoustic.host.sources.hf` in `hf`).
       Existing CI `package-support` runs this script across Python 3.11–3.13 without `.gitlab-ci.yml` edits.
     - `benchmarks/gpu_preflight.py`: Repurpose to initialize JAX in the main process, iterate 2 batches through a
       `num_workers=2` `DevicePrefetcher` + `jax.jit(bundle.device_transform)`, assert spawned worker PIDs report no
       non-CPU XLA backends and no `justdata.jax` imports, and verify finite output parity against `num_workers=0` CPU
       execution (skipping GPU-specific device assertions when no GPU is present).
1. **Slice 4 Tests**
   - **`[Create]`:** `tests/fixtures/v1_7_reference.npz` (generated from the frozen `1.x` tag before TensorFlow removal)
     and `tests/test_v1_numerical_parity.py` (validating v2.0 deterministic numerical tolerance contracts against
     `tests/fixtures/v1_7_reference.npz`).
   - **`[Delete]`:** `tests/test_adapters.py`, `tests/acoustic/test_audio_alias.py`, `tests/test_replay_v2.py` (folded
     into `tests/test_replay.py`).
   - **`[Modify]` (harnesses, cross-modal, and root suites):** `tests/conftest.py`, `tests/loader_harness.py`,
     `tests/augmentation_harness.py` (removing legacy TensorFlow helpers), `tests/test_arrow_storage_v2.py` (updating
     promoted `justdata.core.inventory` / `justdata.core.cache` imports), `tests/test_import_firewall.py` (adding the
     unconditional `src/justdata/**`-wide static AST ban on `tensorflow`, `torch`, and `torchcodec` with zero file
     exemptions inside `src/justdata/`), `tests/test_cache_execution.py`, `tests/test_cross_modal_parity.py` (extending
     parity with acyclic `justdata.jax -> justdata.core` firewall, `padding_mask` `[D, B_local]` mixing, auto-gated
     stage-typed cache cutpoints, `MetadataSidecar` `view_records`, and `ReplayState` v2),
     `tests/test_executed_config.py`, `tests/test_finalization.py`, `tests/test_gpu_preflight.py` (verifying the v2
     `benchmarks/gpu_preflight.py` contract), `tests/test_inventory.py`, `tests/test_loader_nested_metadata.py`,
     `tests/test_materialized_sources.py`, `tests/test_modalities.py`, `tests/test_release_version.py` (updating its
     `"1.7.0"` fixture literal to `"2.0.0"`), `tests/test_replay.py`.
   - **`[Modify]` (acoustic suites — 51 of 53 `tests/acoustic/test_*.py` files plus `conftest.py`;
     `tests/acoustic/test_golden_fixture_policy.py` remains unchanged):** `tests/acoustic/conftest.py`,
     `tests/acoustic/test_acoustic_presets.py`, `tests/acoustic/test_acoustic_registry.py`,
     `tests/acoustic/test_adapters_acoustic.py`, `tests/acoustic/test_ast_frontend.py`,
     `tests/acoustic/test_ast_pipeline.py`, `tests/acoustic/test_audio_corruption_datasets.py`,
     `tests/acoustic/test_audio_corruption_registry.py`, `tests/acoustic/test_audio_corruptions.py`,
     `tests/acoustic/test_augment_specs.py`, `tests/acoustic/test_batch_cutmix_spec.py`,
     `tests/acoustic/test_batch_mixstyle.py`, `tests/acoustic/test_batch_mixup.py`, `tests/acoustic/test_batching.py`,
     `tests/acoustic/test_channel.py`, `tests/acoustic/test_configs.py`, `tests/acoustic/test_dcase2025_adapter.py`,
     `tests/acoustic/test_dcase2025_filters.py` (importing filter helpers from `justdata.core.filters` /
     `justdata.acoustic`), `tests/acoustic/test_dcase2025_splits.py`, `tests/acoustic/test_dcase_metrics.py`,
     `tests/acoustic/test_decoding.py`, `tests/acoustic/test_eval_views.py`, `tests/acoustic/test_feature_stats.py`,
     `tests/acoustic/test_frontend_kaldi.py`, `tests/acoustic/test_frontend_logmel.py`,
     `tests/acoustic/test_frontend_mel.py`, `tests/acoustic/test_frontend_mfcc_pcen.py`,
     `tests/acoustic/test_frontend_stft.py`, `tests/acoustic/test_golden_ast_frontend.py`,
     `tests/acoustic/test_golden_ced_frontend.py`, `tests/acoustic/test_golden_efficientat_frontend.py`,
     `tests/acoustic/test_golden_panns_frontend.py`, `tests/acoustic/test_golden_passt_frontend.py` (updating these 5
     golden test runners to invoke v2 pure-JAX frontends while leaving the `.npz`/`.json` external-oracle fixtures and
     tolerances under `tests/acoustic/golden/` untouched), `tests/acoustic/test_labels.py`,
     `tests/acoustic/test_layouts.py`, `tests/acoustic/test_manifest_formats.py`, `tests/acoustic/test_metadata.py`,
     `tests/acoustic/test_model_presets.py`, `tests/acoustic/test_normalization.py`, `tests/acoustic/test_patchout.py`,
     `tests/acoustic/test_pipeline_contracts.py`, `tests/acoustic/test_preprocessing.py`,
     `tests/acoustic/test_resampling.py`, `tests/acoustic/test_segment.py`, `tests/acoustic/test_signal.py`,
     `tests/acoustic/test_source_target_builders.py`, `tests/acoustic/test_sources_hf.py`,
     `tests/acoustic/test_sources_local.py`, `tests/acoustic/test_spectrogram_augmentations.py`,
     `tests/acoustic/test_static_shapes.py`, `tests/acoustic/test_waveform_augmentations.py`,
     `tests/acoustic/test_wavmix.py`.
1. **Slice 4 Exit Gate:**
   `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest && sh tests/doctor/test_package_support.sh && uv sync --extra golden && uv run pytest -o addopts= -m golden --junitxml=golden.xml && uv run python tests/acoustic/golden/check_report.py golden.xml --expected 26 && uv sync`.

#### Slice 5 — Benchmarks, Examples, Architecture Blueprints & Documentation

1. **Benchmarks**
   - **`[Modify]`:** `benchmarks/benchmark_input_resources.py`, `benchmarks/benchmark_performance.py`,
     `benchmarks/benchmark_training.py`, `benchmarks/README.md`.
   - **`[Create]`:** `benchmarks/compare_v1_vs_v2.py`.
   - **Proposed Changes:** Update benchmarks for Grain, NumPy, and JAX (ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz
     including EfficientAT/MobileNet step time, warm-cache and cold-disk reads, v1.7.0 `deterministic=False` hard gate
     plus `deterministic=True` reference against v2.0, host-wait latency, H2D-wait latency, `/dev/shm` peak, dense
     4-family GPU RA/TA vs. CPU RA/TA, and Equinox step time). Implement
     `benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json>` comparing JSON reports
     generated separately in the frozen `1.x` TensorFlow venv and the v2.0 zero-TensorFlow venv to verify input
     throughput `>= v1.7.0` (`deterministic=False`), host-wait latency, H2D-wait latency, and step time `<= v1.7.0`
     (`deterministic=False`), and `>= 90%` per-host input scaling efficiency across hosts.
1. **Runnable Examples**
   - **`[Modify]`:** `examples/vision/cifar10_classification.py`, `examples/vision/compute_cifar_channel_stats.py`,
     `examples/vision/create_minic_corruptions.py`, `examples/vision/hf_vision_dataset.py`,
     `examples/vision/imagenet16_zenodo.py`, `examples/vision/maritime_conditions.py`,
     `examples/vision/semantic_targets.py`, `examples/vision/wilds_fmow.py`,
     `examples/acoustic/compute_dcase_source_stats.py`, `examples/acoustic/create_audio_corruptions.py`,
     `examples/acoustic/dcase2025_efficientat.py`, `examples/acoustic/hf_audio_dataset.py` *(with
     `examples/vision/lars_local_inventory.py` and `examples/vision/lars_segmentation_presets_plot.py` already migrated
     in Slice 3)*.
   - **`[Create]`:** `examples/vision/equinox_training_loop.py`.
   - **Proposed Changes:** Migrate the remaining 12 examples to `PipelineBundle` (updating
     `examples/acoustic/compute_dcase_source_stats.py` to pass an eval-mode `stats_bundle` built on `"dev_train_25"` via
     `make_source_dataset(split="dev_train_25", ..., loader_options=LoaderOptions(global_batch_size=..., mode="eval"))`
     with default `feature_key="features"` since `make_source_dataset` defaults to `mode="train"` on `"dev_train_25"`)
     and create `examples/vision/equinox_training_loop.py` demonstrating `@eqx.filter_jit`, `NamedSharding`,
     `iter_device`, `bundle.device_transform(batch, bundle.run_key)`, `padding_mask`, and `ReplayEpoch` / `ReplayState`
     v2 resume (`state.with_next_batch(state.next_batch + 1)`).
1. **Documentation, Repository Governance & Architecture Blueprints**
   - **`[Modify]`:** `AGENTS.md`, `CHANGELOG.md`, `README.md`, `docs/vision.md`, `docs/acoustic.md`,
     `docs/dcase2025.md`, `docs/inventory.md`, `docs/presets.md`, `docs/golden_tests.md`, `src/justdata/EGM.md`,
     `src/justdata/core/EGM.md`, `src/justdata/vision/EGM.md`, `src/justdata/acoustic/EGM.md`.
   - **`[Create]`:** `docs/migration_v2.md`, `src/justdata/jax/EGM.md`, `src/justdata/vision/host/EGM.md`,
     `src/justdata/vision/device/EGM.md`, `src/justdata/vision/host/corruptions/EGM.md`,
     `src/justdata/vision/host/sources/EGM.md`, `src/justdata/acoustic/host/EGM.md`,
     `src/justdata/acoustic/device/EGM.md`, `src/justdata/acoustic/host/corruptions/EGM.md`,
     `src/justdata/acoustic/host/sources/EGM.md`, `src/justdata/acoustic/device/frontends/EGM.md`,
     `src/justdata/acoustic/device/compat/EGM.md`, `src/justdata/acoustic/device/augment/EGM.md`.
   - **Proposed Changes:**
     - Update `AGENTS.md` (repository map, acyclic `justdata.jax -> justdata.core` firewall, Ruff `TID251`, Grain
       engine, Arrow IPC `_storage.py`, `PipelineBundle` contract, and verification commands) and add v2.0 breaking
       release notes to `CHANGELOG.md`.
     - Update `README.md`, `docs/vision.md`, `docs/acoustic.md`, `docs/dcase2025.md`, `docs/inventory.md`,
       `docs/presets.md`, `docs/golden_tests.md`, and existing/new `EGM.md` blueprints for the v2.0 `host/` and
       `device/` layout.
     - Create `docs/migration_v2.md` mapping every v1.7.0 API, schema, and behavioral change to v2.0, including
       `ArraySpec`, `InventoryFilter`, `MetadataFilter`/`groupby_metadata`, `EvalViewConfig` (inheriting `image_size`
       from `VisionClassificationSpec`), `AudioPreprocessConfig.resampler`, `MelConfig.filterbank_impl`,
       `acoustic.stats.compute_feature_stats` (`feature_key` default `"inputs" -> "features"`), and removal of
       `justdata.audio`, `ast_pipeline`, post-index `filter_fn`, v1 lazy cache materialization, and
       `make_stats_iterator`.
1. **Slice 5 Exit Gate:**
   `sh tests/doctor/test_lint.sh && uv run pytest && uv run python benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json>`.

### Verification Plan

- **Build & Packaging Matrix:**
  - `uv build --clear --no-sources` and `sh tests/doctor/test_package_support.sh` across Python 3.11, 3.12, and 3.13,
    confirming no `tensorflow`, `torch`, or `torchcodec` packages are installed in base, `[vision]`, `[acoustic]`, or
    `[hf]`, and confirming extra-scoped host/HF imports keep `"jax"`, `"jaxlib"`, and `"scipy"` absent from
    `sys.modules`.
  - `devenv shell -- uv lock --check` (following the pinned `uv@0.11.16 lock` workflow in [AGENTS.md](../../AGENTS.md))
    and `devenv test` on NixOS.
- **Static Analysis & Linting:**
  - `uv run ruff check .` (including `TID251` banning `jax`, `jaxlib`, and `scipy` across host, spec, config, preset,
    dataset, schema, and eval modules).
  - `uv run ruff format --check .`.
  - `uv run ty check src/` (with zero `replace-imports-with-any` exemptions).
  - `sh tests/doctor/test_lint.sh` (including `mdformat --wrap 120` on all Markdown docs).
- **Unit, Contract, Multi-Device & Multi-Process Suites:**
  - `uv run pytest tests/test_import_firewall.py tests/test_grain_engine_resources.py tests/test_arrow_storage_v2.py`
    (verifying static AST absence of `tensorflow`, `torch`, and `torchcodec` across all files in `src/justdata/**`, host
    subprocess isolation, and spawned-worker isolation) plus the Stage-0-locked RA/TA suite
    (`tests/test_vision_device_auto_augment.py` or `tests/test_vision_host_auto_augment.py`).
  - `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py tests/test_cross_modal_parity.py`
    (verifying compiled-HLO zero-collective `[D, B_local]` mixing, rank-0 scalar replication, 2D `(dp=2, mp=2)` mesh
    sharding, pre-stride sentinel tail padding, a single XLA compilation across batches with zero recompilations, and
    2-process local `jax.distributed.initialize` child-subprocess multi-host handoff).
  - Full default suite: `uv run pytest` (all core, vision, acoustic, corruption, inventory, replay, and parity tests).
- **Numerical Similarity & External-Oracle Golden Certification:**
  - `uv sync --extra golden && uv run pytest -o addopts= -m golden --junitxml=golden.xml && uv run python tests/acoustic/golden/check_report.py golden.xml --expected 26 && uv sync`
    (all 26 golden tests passing with zero skips: 23 acoustic golden tests against the unmodified external-oracle
    fixtures and tolerances in `tests/acoustic/golden/` plus 3 vision Poisson tests in `tests/test_golden_poisson.py`;
    re-running `uv sync` removes `torch` from `.venv`).
  - `uv run pytest tests/test_v1_numerical_parity.py` (validating against `tests/fixtures/v1_7_reference.npz`:
    `atol <= 1e-6` for `float32` normalization and casting, `atol <= 1e-12` for `float64` geometry coordinates and
    Welford stats, exact `uint8` match with 0 pixel difference on pinned Pillow `center_crop`, `<= 1/255` or
    `PSNR >= 45 dB` for RGB `replay_dense_geometry`, `atol <= 1e-4` in `float32` for OpenCV `restore_dense_scores`
    outputs vs. v1.7.0 TensorFlow eager `tf.image.resize`, and `PSNR >= 35 dB` with exact severity-curve monotonicity
    for `2.0.0` corruptions).
- **Performance Non-Regression Benchmark Gate:**
  - Run `uv run python benchmarks/compare_v1_vs_v2.py --v1-json <v1_report.json> --v2-json <v2_report.json>` across the
    fixed benchmark matrix (warm-cache and cold-disk reads on ImageNet-224, DINOv2 10-crop, and DCASE 32 kHz including
    EfficientAT/MobileNet step time), comparing JSON reports generated in the frozen `1.x` TensorFlow venv and the v2.0
    zero-TensorFlow venv.
  - Enforce the hard non-regression gate against unthrottled v1.7.0 (`deterministic=False`): input throughput
    `>= v1.7.0` (`deterministic=False`), and host-wait latency, H2D-wait latency, and end-to-end training step time
    `<= v1.7.0` (`deterministic=False`), while additionally reporting v1.7.0 (`deterministic=True`) for determinism
    speedup comparison.
  - Verify `>= 90%` per-host input scaling efficiency across hosts, peak `/dev/shm` usage within budget with zero leaked
    segments, and (if GPU RA/TA is locked in Stage 0) a step-time increase `<= 3%` over the no-RA/TA `uint8 -> float32`
    baseline on ViT-B/16 and ResNet-50.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
