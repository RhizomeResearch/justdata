# AGENTS.md

Repository-specific guidance for agents working on `justdata`. This file applies to the entire repository. Add a nested
`AGENTS.md` only when a subtree needs rules that do not apply elsewhere.

## Start Here

- Read the relevant implementation and tests before changing behavior.
- Use `README.md` for the public API and the files under `docs/` for modality contracts. When these descriptive
  documents disagree with the code, treat code and tests as the source of truth and fix the documentation.
- Design documents under `docs/designs/` are written before the implementation and state intended behavior. A
  discrepancy may mean the design is not fully implemented yet or that the design is stale. Decide case by case: fix the
  code when the design states the intended or stronger behavior, fix the design when it is merely imprecise or the code
  made a deliberate better choice, and ask when the choice changes public behavior.
- Keep changes within the requested scope. Preserve current behavior unless the task explicitly changes a contract.

## Repository Map

`justdata` is a Grain-, NumPy-, and pure-JAX-native data pipeline library using a `src/` layout:

- `src/justdata/`: top-level PEP 562 lazy public entrypoints (`load`, `load_inventory`, `load_replay_epoch`,
  `admit_inventory`, `open_inventory`, `compute_feature_stats`, `create_corruption_datasets`, `PipelineBundle`,
  `ReplayEpoch`) and cross-modal `corruptions.py`.
- `src/justdata/core/`: JAX- and SciPy-free modality-neutral specs (`_SerializableConfig`, `PipelineSpec`,
  `TopologySpec`, `LoaderOptions`, `HostStage`, `PipelinePlan`), protocols (`RecordSource`, `HostTransform`, `DeviceOp`,
  `DeviceTransform`, `ArraySpec`, `BatchSchema`), exact-key registries (`PRESET_REGISTRY`, `DATASET_REGISTRY`,
  corruption registries), URI source loader registry, `MetadataFilter`, `MetadataSidecar`, `ExecutedConfig`,
  `WelfordAccumulator`, uncompressed Arrow IPC v2 `_storage.py`, `inventory.py`, `cache.py`, `replay.py`, and internal
  Grain host `engine.py`.
- `src/justdata/jax/`: pure-JAX runtime and orchestration layer (`loader.py`, `stages.py`, `topology.py`, `prefetch.py`,
  `prng.py`, `mixing.py`, `etl.py`, `stats.py`).
- `src/justdata/vision/`: eager JAX-free registration (`specs.py`, `presets.py`, `datasets.py`), lazy host package
  (`host/`: Pillow decode with header guards, crops, CPU Pillow RA/TA `auto_augment.py`, OpenCV/NumPy recorded geometry
  and score restoration, compact `int16` semantic/panoptic targets, `np.float64` FFT DST-I Poisson cloning, compositing,
  version `2.0.0` corruptions, `sources/`), lazy pure-JAX device package (`device/`: photometrics, DINOv2 9×9 separable
  `GaussianBlur`, scale/norm, `RandomErasing`, `Mixup`/`CutMix`, late `ExpandTargetIndexMapOp`,
  `upsample_logits_to_canvas`), and lazy bundle helpers (`minic.py`, `eval_buckets.py`, `pipelines.py`).
- `src/justdata/acoustic/`: eager JAX-free registration (`configs.py`, `presets.py`, `datasets.py`, `schema.py`,
  `evals.py`), lazy host package (`host/`: `AudioDecoder` via `soundfile` + optional `av`, `soxr` resampling,
  segmentation with `waveform_length`, pure-NumPy waveform augmentations and audio corruptions, `eval_views.py`,
  `sources/`), lazy pure-JAX device package (`device/`: `Precision.HIGHEST` frontends STFT/Mel/LogMel/MFCC/PCEN/Kaldi/
  AST/EfficientAT, `SpecAugment`, `Patchout`, pre-STFT `WavMix`, `AudioMixup`/`AudioCutMix`/`BatchMixStyle`), and lazy
  bundle helpers (`corruptions.py`, `dcase2025.py`, `stats.py`).
- `tests/`: core, firewall, sharding, storage, replay, parity, vision, and `tests/acoustic/` (including opt-in golden
  compatibility tests).
- `examples/vision/` and `examples/acoustic/`: runnable, modality-specific examples.
- `benchmarks/`: input resource, performance, GPU preflight, and v1-vs-v2 comparison benchmarks.

Documentation routes:

- `docs/vision.md`: vision host/device architecture, schemas, presets, dense geometry, corruptions, and parity.
- `docs/acoustic.md`: acoustic schema, host/device stages, frontends, DCASE split safety, corruptions, and parity.
- `docs/dcase2025.md`: DCASE Task 1 sources, targets, split-safe stats, and metadata filters.
- `docs/inventory.md`: Arrow IPC v2 offline inventory admission, `CachePolicy` boundary, and `ReplayState` v2.
- `docs/presets.md`: `PipelineSpec` presets, `justdata.preset.v2:` SHA-256 hash contract, and `ExecutedConfig`.
- `docs/golden_tests.md`: opt-in external-reference certification workflow (26 golden tests).
- `docs/migration_v2.md`: v1.7.0 to v2.0.0 breaking changes and migration guide.

## Environment And Commands

The development environment pins Python 3.12 through devenv; the published package supports Python 3.11–3.13. The
tracked `.envrc` activates devenv after a one-time approval.

```bash
direnv allow                                                                    # approve automatic activation once
devenv shell                                                                    # enter the environment manually
uv sync                                                                         # install/update development dependencies
uv run pytest                                                                   # default suite (excludes golden tests)
uv run pytest tests/path.py::test                                               # focused test
XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest \
    tests/test_device_prefetch_sharding.py                                      # 4-device sharding + 2-process test
uv run ruff check .                                                             # lint (host TID251 firewall, isort)
uv run ruff format --check .                                                    # formatting check
uv run ty check src/                                                            # strict type check (zero Any shims)
sh tests/doctor/test_lint.sh                                                    # CI lint, including Markdown formatting
sh tests/doctor/test_package_support.sh                                         # packaging & zero-TF/torch probe
devenv test                                                                     # CI-equivalent default pytest entry point
```

Run commands from the repository root. If the shell is not already activated, use `devenv shell -- <command>`.

## Architectural Invariants

### Acyclic Import Firewall And Registration

- Maintain the one-way acyclic dependency direction `justdata.jax -> justdata.core` (never `core -> jax`, and never
  `core -> vision` or `core -> acoustic`).
- Zero `jax`, `jaxlib`, or `scipy` imports are allowed under `src/justdata/core/`, `src/justdata/vision/host/`,
  `src/justdata/acoustic/host/`, or eager registration/spec modules (`vision/{specs,presets,datasets}.py`,
  `acoustic/{configs,presets,datasets,schema,evals}.py`). This is enforced statically via Ruff `TID251` in
  `pyproject.toml` and dynamically in subprocess tests in `tests/test_import_firewall.py`.
- Zero `tensorflow`, `torch`, or `torchcodec` imports are allowed anywhere under `src/justdata/` (`tensorflow_datasets`
  is allowed only lazily inside `src/justdata/vision/host/sources/tfds.py`).
- Import `justdata.vision` or `justdata.acoustic` before resolving built-in modality presets, datasets, or URI source
  loaders; their package `__init__.py` modules eagerly import JAX-free registration/spec modules while keeping device
  and bundle orchestrators lazy via PEP 562 `__getattr__`.
- Use explicit namespaces. Do not restore retired v1 modules such as `justdata.audio`, `justdata.core.adapters`,
  `justdata.core.presets`, `justdata.core.loader`, or legacy flat `vision/` / `acoustic/` TF modules.
- Registry mutation (`Registry[T]` and `register_source_loader`) must remain thread-safe and reject duplicate keys or
  aliases with descriptive `ValueError`s. Source URIs require explicit prefixes (`hf:`, `hf_audio:`, `zenodo:`,
  `local_audio:`, `dcase2025:`, `dcase2025_task1`, `wilds:`, `tfds:`).

### Grain Engine And Spawned Worker Isolation

- Isolate all `grain` imports strictly lazily inside execution functions in `src/justdata/core/engine.py`. Importing
  `justdata.core` or `justdata.core.engine` must never pull `grain`, `jax`, `jaxlib`, or `scipy` into `sys.modules`.
- `grain==0.2.19` (`grain._src.core.tree_lib`) unconditionally imports `jax.tree_util` inside spawned worker processes
  before `worker_init_fn` executes, so setting `os.environ.setdefault("JAX_PLATFORMS", "cpu")` alone is ignored.
  `assert_worker_isolation()` in `src/justdata/core/engine.py` must also call
  `jax_config.update("jax_platforms", "cpu")` through `sys.modules.get("jax")` (staying Ruff `TID251`-clean), verify
  zero non-CPU XLA backends are initialized by reading `jax._src.xla_bridge._backends` (never call
  `jax.extend.backend.backends()`, which initializes XLA clients when none exist), and assert that `justdata.jax`,
  `justdata.vision.device`, and `justdata.acoustic.device` remain absent from `sys.modules`.
- Clamp BLAS/OpenMP (`threadpoolctl`), PyArrow (`pa.set_cpu_count`, `pa.set_io_thread_count(1)`), and optional OpenCV
  (`cv2.setNumThreads`) threadpools inside workers per OS thread so GNU OpenMP (`libgomp`) thread-local pools cannot
  oversubscribe CPUs. Keep Linux `/dev/shm` preflight checks and selective `SharedMemoryArray` wrapping (`>= 64 KiB`
  leaves) intact.

### PipelineBundle, Host/Device Boundary, And Mixing Contracts

Every v2.0 pipeline crosses a strict one-way Host-to-Device boundary:

```text
RecordSource -> HostStage(preprocess, augment) -> Grain batch + selective SHM -> DevicePrefetcher (H2D) -> DeviceStage(DeviceOp tuple)
```

- `PipelineBundle` is an immutable descriptor holding zero OS resources (no `.close()`). `iter_host()`, `iter_device()`,
  and `iter_ready()` return context-managed iterators with `.close()` and `weakref.finalize` teardown.
- `LoaderOptions` is the single owner of runtime execution parameters (`global_batch_size` required, `mode`, `seed`,
  `view`, `num_workers`, `per_worker_buffer_size`, `intra_op_threads`, `drop_remainder`, `mixing_scope`,
  `metadata_mode`). Keep `PipelineSpec` presets seed- and mode-agnostic.
- Keep `justdata.core` schema-neutral: never assume modality keys (`image`, `mask`, `label`, `waveform`, `features`).
- Declare each `Literal` value set once and use the alias or `typing.get_args(alias)` elsewhere; never repeat its values
  inline or as a string set/tuple, and give any value set used twice an alias (enforced by
  `tests/test_import_firewall.py`). Runtime aliases shared across layers (`MixingScope`, `LabelMixMode`,
  `ResolvedCutpoint`, `PipelineMode`, `OpScope`) live in `justdata.core.protocols`, `Modality` in
  `justdata.core.registry`, `MetadataMode` and `SidecarPolicy` in `justdata.core.metadata`, acoustic aliases in
  `acoustic/configs.py`, and vision geometry aliases in `vision/host/geometry.py` (re-exported by `vision/specs.py`,
  which imports it eagerly).
- Preserve the canonical acoustic schema: `waveform`, `sample_rate`, and optional `waveform_length`, `label`,
  `features`, `duration`, and `metadata`.
- **Locked v2.0 Vision RA/TA Backend:** `RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` run permanently on
  host CPU Pillow (`justdata.vision.host.auto_augment`). Empirical GPU/TPU benchmarks showed unconditional 4-family
  pure-JAX RA/TA exceeded the 3% step-time gate on Tesla T4 and regressed TPU v5e1, whereas CPU Pillow RA/TA runs in
  Grain workers at ~0% step overhead and ~3× v1.7.0 throughput. Do not add duplicate device RA/TA kernels; keep
  pointwise photometrics, DINOv2 9×9 separable `GaussianBlur`, `uint8 -> float32 / 255.0` scaling/normalization,
  `RandomErasing`, `Mixup`/`CutMix`, and late `ExpandTargetIndexMapOp` on JAX device.
- **GSPMD Zero-Collective Mixing:** `jax.random.beta` inside `jax.vmap` over `[D, B_local]` lowers through
  `jax.random.gamma`'s rejection `while_loop` and inserts cross-device `all-reduce` collectives under GSPMD
  `NamedSharding`. All batch mixers (`MixupCutMixOp`, `WavMix`, `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`,
  `BatchMixStyle`) must use fixed-step log-space Marsaglia-Tsang `justdata.jax.mixing.sample_beta` via
  `apply_scoped_batch_mix` so `mixing_scope="per_device"` compiles with zero HLO collectives.
- Keep host RNG record-addressed via `PCG64`
  (`(run_seed, epoch, view, global_record_index, repetition_index, op_index)`) and device RNG coordinate-folded via JAX
  Threefry (`fold_sample_keys` / `fold_batch_key`) so `num_workers=0` matches multiprocess execution and mid-epoch
  `ReplayState` v2 resume is exact without checkpointing running JAX keys.
- A `"host_preprocessed"` tail plan keeps full-pipeline host `op_index` values through `HostStage.op_index_offset` (set
  in `justdata.jax.loader.load`); any new start-cutpoint path must set it. Host `op_index` counts only stochastic ops,
  while `DeviceStage.op_index_offset` is positional over all device ops (`suffix_after` adds the tag position + 1).
- Acoustic STFT/mel/DCT matmuls must retain `precision=jax.lax.Precision.HIGHEST` to avoid Ampere/TPU TF32 drift.

### Storage, Presets, Dependencies, And Compatibility

- **Arrow IPC v2 Storage (`src/justdata/core/_storage.py`):** Inventories (`justdata.inventory.v2`) and stage-typed
  caches (`justdata.cache.v2`) use uncompressed `metadata.arrow` + `records.arrow` (`record_batch_size=256`) +
  `manifest.json` (plus `report.json` for inventories), written to a sibling staging directory under non-blocking
  `filelock` and published via atomic `os.replace`. `justdata.core.cache.describe_upstream_host_plan` (and its
  `_describe_transform`) is the only cache plan descriptor; `load()` and the acoustic spectrogram corruption cache
  fingerprint through it, so any change to its output invalidates every existing cache. Integrity checks run once in the
  main process before spawning workers. Opening legacy v1 artifacts (`records.tfrecord`, `justdata.inventory.v1`,
  `justdata.cache.v1`, `justdata.replay.v1`) must fail fast with `"unsupported_v1_format"`.
- Presets are modality-scoped frozen `PipelineSpec` subclasses registered in `PRESET_REGISTRY` (47 built-in presets plus
  5 explicit vision aliases). v2 preset hashes use `spec.preset_hash()` (`"justdata.preset.v2:"` SHA-256). Contract
  changes require corresponding preset-hash and parity test updates; every built-in preset's `preset_hash()` is pinned
  in `tests/test_vision_preset_contracts.py` or `tests/acoustic/test_model_presets.py`, and a new built-in preset fails
  until its hash is pinned there.
- Keep base `justdata`, `[vision]`, `[acoustic]`, and `[hf]` completely free of `tensorflow`, `torch`, `torchcodec`, and
  `librosa`. Put vision backends in `[vision]`, audio decode/resample in `[acoustic]`, optional FFmpeg container
  demuxing in `[acoustic-ffmpeg]`, catalog adapters in `[hf]`/`[tfds]`/`[wilds]`, and external oracles in `[golden]`.
  Keep `[tool.uv] conflicts = [[{ extra = "golden" }, { extra = "wilds" }]]` with `pytorch-cpu` scoped to `[golden]`.
- Change dependencies in `pyproject.toml`, then regenerate `uv.lock` with `uv lock`; do not hand-edit the lockfile.
- Lock with the uv version pinned in `.gitlab-ci.yml` (`0.11.16`). A newer devenv `uv` rewrites unrelated markers
  whenever it relocks, and entering `devenv shell` runs `uv sync`, which relocks after any `pyproject.toml` change
  (including a version bump) before your command runs. Run, in this order:
  `UVX=$(devenv shell -- sh -c 'command -v uvx' | tail -1)`, `jj restore uv.lock`, then `"$UVX" uv@0.11.16 lock`.
- When updating `devenv.lock`, also move the devenv CLI pinned by `nix profile install` in `.gitlab-ci.yml` to the
  matching release. With CLI 2.1.3 and modules newer than 2.4.0, the `devenv:python:uv` shell task waits forever for
  "exclusive access to the Nix store" and the `test` and `golden` jobs hit the 1-hour timeout. Confirmed by running the
  CI image `nixos/nix@sha256:1a711b6…` under podman with the repository mounted at `/builds/justdata`.
- Maintain vision/acoustic parity across metadata propagation, `MetadataSidecar`, deterministic evaluation views, seeded
  transforms, corruption datasets, `padding_mask`-aware `[D, B_local]` mixing, auto-gated stage-typed caching, and
  `ReplayState` v2.
- Do not claim checkpoint or logits compatibility from frontend golden tests; follow the certification levels in
  `docs/golden_tests.md`.
- Treat remote dataset metadata, archives, and decoded media as untrusted. Do not weaken Zenodo URL/checksum/size/
  member/path/symlink checks, Pillow 256 MiB / 32,768 px / 64M-pixel header guards, PNG IHDR mask checks, `AudioDecoder`
  256 MiB / 67,108,864-sample decode budgets, `Image(decode=False)` / `Audio(decode=False)` casts, DCASE 2025
  `SplitLeakageError` checks, or atomic Arrow IPC publication.

## Change And Verification Rules

- Bug fixes must include a regression test that fails without the fix.
- OpenCV 5's Python `cv2.seamlessClone` writes its eroded mask back into the mask array it is given; pass `mask.copy()`
  when comparing against it.
- New or changed public behavior requires tests and updates to the relevant README, modality document, or runnable
  example.
- Prefer focused tests while iterating. Before handoff, run the smallest set that fully covers the changed contract and
  report any checks not run.
- For Python changes, run `uv run ruff check .`, `uv run ruff format --check .`, and `uv run ty check src/`
  (`pyproject.toml` uses zero `replace-imports-with-any` exemptions).
- For shared loader, engine, sharding, registry, spec, metadata, storage, cache, or replay changes, run
  `uv run pytest tests/test_import_firewall.py tests/test_cross_modal_parity.py` and
  `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py` in
  addition to focused tests.
- For broad or cross-cutting changes, run the full `uv run pytest` suite.
- For dependency, environment, or CI changes, run the pinned `uv@0.11.16 lock` workflow,
  `sh tests/doctor/test_package_support.sh`, `sh tests/doctor/test_lint.sh`, and the full default suite.
- Golden tests are opt-in. Run the 26-test workflow in `docs/golden_tests.md` only when changing certified golden
  behavior, fixtures, or golden dependencies, then run `uv sync` to restore the zero-`torch` development environment.
- `sh tests/doctor/test_lint.sh` runs `mdformat --check` over every Markdown file in the tree, including gitignored ones
  such as `*_DRIFT_REPORT.md`; format or remove them before running it.
- Documentation-only changes do not require the Python suite unless they alter documented commands or executable
  contracts; format Markdown with `uv run --locked --only-group lint mdformat --wrap 120` and verify links, paths, and
  symbols against the repository.

Useful focused suites:

- `tests/test_import_firewall.py`: zero-TF/torch AST ban, core acyclicity, Ruff `TID251`, subprocess & worker isolation.
- `tests/test_grain_engine_resources.py`: worker threadpool clamping, `/dev/shm` preflight, SHM FD caps, sidecar flush.
- `tests/test_device_prefetch_sharding.py`: 4-device/2D mesh sharding, 0-collective HLO mixing, 2-process multi-host.
- `tests/test_arrow_storage_v2.py`: Arrow IPC v2 storage, cache cutpoints, fingerprints, v1 rejection.
- `tests/test_replay.py`: `ReplayState` v2 resume, compatibility checks, and `remaining_examples`.
- `tests/test_v1_numerical_parity.py`: v2.0 deterministic parity vs. frozen `tests/fixtures/v1_7_reference.npz`.
- `tests/test_vision_preset_contracts.py` and `tests/test_vision_host_auto_augment.py`: vision preset hashes and CPU
  RA/TA.
- `tests/test_cross_modal_parity.py`: shared vision/acoustic v2 contracts.
- `tests/acoustic/`: acoustic host, device, DCASE 2025, corruption, and opt-in golden suites.
