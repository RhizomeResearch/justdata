# AGENTS.md

Repository-specific reference for `justdata`.

## Package Layout And Docs

- `src/justdata/`: PEP 562 lazy public entrypoints and cross-modal `corruptions.py`.
- `src/justdata/core/`: JAX-, SciPy-, and modality-free specs, protocols, thread-safe registries, Arrow IPC v2
  storage/inventory/cache/replay, and Grain host `engine.py`.
- `src/justdata/sources/`: modality-neutral lazy `RecordSource` builders, `project`/`wrap`, and `hf:`/`tfds:` URI
  loaders layered on `core` (`justdata.core <- justdata.sources <- justdata.jax` / modalities); guide in
  `docs/sources.md`.
- `src/justdata/jax/`: pure-JAX runtime (`loader`, `stages`, `topology`, `prefetch`, `prng`, `mixing`, `etl`, `stats`).
- `src/justdata/{vision,acoustic}/`: eager JAX-free registration/spec modules at package root, lazy CPU `host/`, lazy
  pure-JAX `device/`, and lazy bundle helpers. Importing `justdata.vision` or `justdata.acoustic` registers built-in
  presets, datasets, and URI source loaders without importing `jax`, `scipy`, or `grain`.
- `README.md` and `docs/*.md` document current public and modality contracts (code and tests are authoritative; update
  them when changing public behavior).

## Commands And Tooling Pitfalls

Tracked `.envrc` / `devenv shell` provides Python 3.12 and native libraries (`ffmpeg`, `zlib`, `libuv`); the package
supports Python 3.11–3.13. Run from the repository root (`devenv shell -- <cmd>` when outside an activated shell):

```bash
uv run pytest tests/path.py::test_name                                      # focused test
uv run pytest                                                               # default suite (excludes golden, live_sources, tfds_audio)
XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest \
    tests/test_device_prefetch_sharding.py                                  # 4-device sharding + 2-process test
uv run ruff check . && uv run ruff format --check . && uv run ty check src/ # lint, format, strict type check
sh tests/doctor/test_lint.sh                                                # CI lint (Ruff, mdformat, ty)
sh tests/doctor/test_package_support.sh                                     # wheel/sdist + clean-venv extras probe
```

Non-obvious tooling and verification traps:

- **Pinned `uv@0.11.16` lockfile:** `devenv` ships a newer `uv` than CI (`.gitlab-ci.yml` pins `0.11.16`), and entering
  `devenv shell` runs `uv sync`, rewriting `uv.lock` markers after any `pyproject.toml` edit (including version bumps).
  Never hand-edit `uv.lock`; after changing `pyproject.toml`, run in order:
  `UVX=$(devenv shell -- sh -c 'command -v uvx' | tail -1)`, `jj restore uv.lock`, `"$UVX" uv@0.11.16 lock`.
- **`devenv.lock` and CI CLI sync:** When updating `devenv.lock`, update the `devenv` commit in `.gitlab-ci.yml`
  (`nix profile install`) to the matching release so CI Nix-store evaluation does not deadlock.
- **Ruff import firewall:** Keep `TID251` probes in `tests/doctor/test_lint.sh`, not pytest. The PyPI Ruff binary needs
  the standard Linux dynamic loader provided by the lint image but absent from the Nix test image.
- **Markdown lint (`test_lint.sh`):** `mdformat --check --wrap 120` checks `./*.md` and Markdown under `benchmarks`,
  `docs`, `examples`, `src`, and `tests`, including untracked/gitignored files (e.g. `*_DRIFT_REPORT.md`). Format edited
  Markdown with `uv run --locked --only-group lint mdformat --wrap 120 <paths>` or remove scratch `.md` files first.
  Ruff's formatter also checks fenced Python examples in Markdown.
- **Frozen dataclass mixins:** Use getter-only properties inside `if TYPE_CHECKING:` for fields supplied by frozen
  subclasses. Plain annotations promise writability to ty; runtime properties can become inherited dataclass defaults.
- **Opt-in golden suite (`docs/golden_tests.md`):** Run only when changing golden-certified behavior, fixtures, or
  `[golden]` dependencies, then run `uv sync` afterward to remove `torch` and restore the zero-`torch` dev environment.
  Do not claim checkpoint or logits compatibility from frontend-only golden tests.
- **Optional source backends:** `uv run --extra ...` installs into the shared `.devenv` venv; run `uv sync` afterward to
  restore the default environment. Removing a package can leave empty directories behind (e.g.
  `site-packages/tensorflow_datasets/core/`), which import as namespace packages and defeat `pytest.importorskip`;
  delete them with `find <dir> -type d -empty -delete`. TFDS `Audio` tests need TensorFlow:
  `uv run --locked --extra vision --extra acoustic --extra tfds-audio pytest -o addopts= -m tfds_audio tests/sources/`.
- **Test speed:** `tests/conftest.py` appends `--xla_backend_optimization_level=0` to `XLA_FLAGS` and points
  `JAX_COMPILATION_CACHE_DIR` at a session temp dir (both inherited by subprocess tests). Subprocesses that set their
  own `XLA_FLAGS` must append to the inherited value. Run device stages under `jax.jit` in tests (eager dispatch
  compiles every primitive) and avoid needless `num_workers > 0`: each Grain worker pool spawn imports JAX (~5 s).
- **Examples and docs figures:** `tests/test_examples.py` (default suite, ~5 min) runs every argparse example's `--help`
  and every offline example; add new offline examples to its `OFFLINE_RUNS` / `PLOT_RUNS`. The `docs/assets/*.jpg`
  figures come from `examples/{vision,acoustic}/plot_*.py` (default `--output-dir docs/assets`, inputs in
  `docs/assets/inputs/`); rerun them with `MPLBACKEND=Agg` after changing a preset, augmentation, or corruption they
  show. Hub repositories that ship only a loading script (e.g. `google/speech_commands`) fail under `datasets>=4`.
- **Shared-layer verification:** Changes to shared `core/` or `jax/` contracts should run
  `tests/test_import_firewall.py`, `tests/test_cross_modal_parity.py`, and the 4-device
  `tests/test_device_prefetch_sharding.py` suite.

## Architectural Invariants

- **Acyclic import firewall & extras:** Dependency flow is strictly one-way
  (`justdata.jax -> justdata.sources -> justdata.core`; `core` never imports `jax`, `sources`, or modality packages;
  `sources` imports only `core`; `justdata.jax` never imports modality packages; `host` never imports `device`). Zero
  `jax`, `jaxlib`, or `scipy` imports are allowed in `core/`, `sources/`, `vision/host/`, `acoustic/host/`, or eager
  modality registration/spec modules (Ruff `TID251` + `tests/test_import_firewall.py`). Zero `tensorflow`, `torch`, or
  `torchcodec` imports are allowed under `src/justdata/` (`tensorflow_datasets` lazily in `sources/tfds.py` only). Keep
  base `justdata`, `[vision]`, `[acoustic]`, `[hf]`, and `[tfds]` free of `tensorflow`, `torch`, `torchcodec`, and
  `librosa`. `[tfds-audio]` is the only extra carrying TensorFlow (CPU-only `tensorflow-cpu` on x86_64 Linux) because
  TFDS restores `Audio` features with it: `sources/tfds.py` touches TFDS's already-imported module only via
  `sys.modules` (to hide GPUs/TPUs), reads records through `array_record` with stand-in features so no TF op runs, and
  never reopens the TFDS builder in workers, which must stay TensorFlow-free. Keep `tensorflow-datasets>=4.9.10` (older
  releases cannot restore datasets under protobuf 7). Keep `[tool.uv] conflicts` between `[golden]` and `[wilds]` with
  `pytorch-cpu` scoped to `[golden]`.
- **Grain host engine & worker isolation (`core/engine.py`):** Keep `grain` imports lazy inside functions (`grain`
  imports `jax.tree_util` in spawned workers before `worker_init_fn`). `assert_worker_isolation()` must force CPU-only
  JAX via `sys.modules.get("jax")` and inspect `jax._src.xla_bridge._backends` directly (never call
  `jax.extend.backend.backends()`, which initializes XLA clients), keep device packages unimported, and preserve
  per-thread BLAS/OpenMP/PyArrow/OpenCV threadpool clamping and `/dev/shm` guards.
- **Single-source `Literal` aliases:** Declare each `Literal` value set once as a type alias and reuse the alias or
  `typing.get_args(alias)`—never repeat its values inline or as a string tuple/set, and give any `Literal` used twice an
  alias (`tests/test_import_firewall.py`). Shared runtime aliases live in `core/{protocols,registry,metadata}.py`;
  modality aliases live in `vision/host/geometry.py` (re-exported by `vision/specs.py`) and `acoustic/configs.py`.
- **Host/device & spec contracts:** `core/` is schema-neutral (never hardcode modality keys). `LoaderOptions` owns
  runtime parameters (`global_batch_size`, `mode`, `seed`, workers, sharding, `metadata_mode`); `PipelineSpec` presets
  stay seed- and mode-agnostic. `PipelineBundle` holds zero OS resources; iterators own teardown. Vision `RandAugment` /
  `TrivialAugment*` stay on CPU Pillow (`vision/host/auto_augment.py`); do not add device RA/TA kernels. Acoustic
  STFT/mel/DCT matmuls must pass `precision=jax.lax.Precision.HIGHEST`.
- **Zero-collective GSPMD mixing & stateless RNG:** Batch mixers must use `justdata.jax.mixing.sample_beta` via
  `apply_scoped_batch_mix`—never `jax.random.beta` / `jax.random.gamma`, whose rejection `while_loop` emits cross-device
  collectives under `vmap` + `NamedSharding`. Keep host RNG record-addressed (`PCG64` over
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)`) and device RNG coordinate-folded via
  Threefry (`fold_sample_keys` / `fold_batch_key`). Cutpoint tail plans must preserve full-pipeline `op_index` via
  `HostStage.op_index_offset` (stochastic-op count) and `DeviceStage.op_index_offset` (positional op index).
- **Storage, caches, presets, parity, and safety:** Arrow IPC v2 stores stage to a sibling directory under `filelock`
  and publish via atomic `os.replace`; v1 artifacts must fail fast with `"unsupported_v1_format"`.
  `justdata.core.cache.describe_upstream_host_plan` is the sole cache fingerprint descriptor—changing its output
  invalidates existing caches. Built-in preset `spec.preset_hash()` digests are pinned in
  `tests/test_vision_preset_contracts.py` and `tests/acoustic/test_model_presets.py`. Keep vision and acoustic aligned
  across metadata/sidecars, `padding_mask` mixing, eval views, corruptions, stage caching, and `ReplayState` v2. Do not
  weaken untrusted archive/URL/checksum/path guards, image/audio header and decode-budget guards, `decode=False` casts,
  or DCASE `SplitLeakageError` checks.

## Specs and Contracts

- Authoritative specs live under `docs/designs/` and are indexed in `docs/designs/SITEMAP.md`.
- At the end of an implementation, after the checks above (`ruff`, `ty`, `pytest`, ...), update every per-directory
  `EGM.md` the change affects, following the style and format already in it. This needs no prior approval.
- When behavior evolves, mutate the existing `docs/designs/0X-*.md` spec in place rather than adding a new one. Unlike
  `EGM.md` files, changes to `docs/designs/` need approval beforehand.
- Write ephemeral EGM scratch (briefs, plans, checklists, reports) to `tmp/egm/`, which is git-ignored.
- Raw team intake goes in `tmp/intake/`, which is git-ignored. Extract its durable constraints into `docs/designs/` when
  asked, and never link `tmp/intake/` from tracked files.
