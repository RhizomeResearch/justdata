# AGENTS.md

Repository-specific reference for `xylax`.

## Blueprints, Specs, And Docs

- **Codebase map & invariants:** Read [src/xylax/EGM.md](src/xylax/EGM.md) for package topology, global invariants, and
  links to every per-directory `EGM.md`. Read the target directory's `EGM.md` (including its `## Verification` commands)
  before modifying code in it.
- **Design specs:** Authoritative specs live under [docs/designs/SITEMAP.md](docs/designs/SITEMAP.md)
  ([01-architecture.md](docs/designs/01-architecture.md), [02-sources.md](docs/designs/02-sources.md)). When behavior
  evolves, mutate the existing `docs/designs/0X-*.md` spec in place rather than adding a new one—changes to
  `docs/designs/` require prior approval.
- **Post-change sync:** After checks pass, update every affected per-directory `EGM.md` in its existing style (no prior
  approval needed), and update `README.md` / `docs/*.md` when public contracts change.
- **Scratch & intake:** Write ephemeral EGM scratch (briefs, plans, checklists, reports) to git-ignored `tmp/egm/`. Raw
  team intake lives in git-ignored `tmp/intake/`; extract durable constraints into `docs/designs/` only when asked, and
  never link `tmp/intake/` from tracked files.

## Cross-Cutting Code Rules

- **Acyclic import firewall:** Dependency flow is strictly one-way (`xylax.jax -> xylax.sources -> xylax.core`; `core`
  and `sources` never import `jax` or modalities; `xylax.jax` never imports modalities; `host` never imports `device`).
  Zero `jax`, `jaxlib`, or `scipy` imports in `core/`, `sources/`, `*/host/`, or eager modality modules (Ruff `TID251` +
  `tests/test_import_firewall.py`); zero `tensorflow`, `torch`, or `torchcodec` imports under `src/xylax/`. See
  [src/xylax/EGM.md](src/xylax/EGM.md) and [01-architecture.md](docs/designs/01-architecture.md) §1 before changing
  imports or extras in `pyproject.toml`.
- **URI or builder:** A URI names only data xylax places under `data_dir` (`hf:`, `tfds:`, `zenodo:`, `wilds:`,
  `shift:`) and never carries a path. A release the user downloads gets a typed `from_<dataset>(root, *, split, ...)`
  builder and a `DatasetInfo(..., builder=...)` entry, so loading it by name raises an error naming the builder
  (`tests/test_registry.py`); see [02-sources.md](docs/designs/02-sources.md) §6 before adding a source.
- **Single-source `Literal` aliases:** Declare each `Literal` value set once as a type alias and reuse the alias or
  `typing.get_args(alias)`—never repeat its values inline or as a string tuple/set, and alias any `Literal` used twice
  (`tests/test_import_firewall.py`).
- **Frozen dataclass mixins (`ty`) & Python 3.11 defaults:** Use getter-only properties inside `if TYPE_CHECKING:` for
  fields supplied by frozen subclasses (plain annotations promise writability to `ty`, and runtime properties become
  inherited defaults). Never use bare `MappingProxyType({})` as a `@dataclass` default—Python 3.11 rejects unhashable
  defaults with `ValueError`; use `field(default_factory=...)`.

## Commands And Tooling Pitfalls

Tracked `.envrc` / `devenv shell` provides Python 3.12 and native libraries (`ffmpeg`, `zlib`, `libuv`); the package
supports Python 3.11–3.13. Run from the repository root (`devenv shell -- <cmd>` when outside an activated shell):

```bash
uv run pytest tests/path.py::test_name                                      # focused test
uv run pytest                                                               # default suite (excludes golden, live_sources, tfds_audio)
XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest \
    tests/test_device_prefetch_sharding.py                                  # 4-device sharding + 2-process test
uv run ruff check . && uv run ruff format --check . && uv run ty check src/ # lint, format, strict type check
sh tests/doctor/test_lint.sh                                                # CI lint (Ruff, TID251, mdformat, ty)
sh tests/doctor/test_package_support.sh                                     # wheel/sdist + clean-venv extras probe
```

- **Pinned `uv@0.11.16` lockfile:** `devenv` ships a newer `uv` than CI (`.gitlab-ci.yml` pins `0.11.16`), and entering
  `devenv shell` runs `uv sync`, rewriting `uv.lock` markers after any `pyproject.toml` edit. Never hand-edit `uv.lock`;
  after changing `pyproject.toml`, run in order: `UVX=$(devenv shell -- sh -c 'command -v uvx' | tail -1)`,
  `jj restore uv.lock`, `"$UVX" uv@0.11.16 lock`.
- **`devenv.lock` and CI CLI sync:** When updating `devenv.lock`, update the `devenv` commit in `.gitlab-ci.yml`
  (`nix profile install`) to the matching release so CI Nix-store evaluation does not deadlock.
- **Ruff `TID251` & Markdown lint (`test_lint.sh`):** Keep `TID251` probes in `tests/doctor/test_lint.sh`, not pytest
  (the PyPI Ruff binary needs the standard Linux dynamic loader absent from the Nix test image).
  `mdformat --check --wrap 120` scans `./*.md` and Markdown under `benchmarks`, `docs`, `examples`, `src`, and `tests`,
  including untracked/gitignored `.md` files—format with `uv run --locked --only-group lint mdformat --wrap 120 <paths>`
  or remove scratch `.md` files (note `tmp/` is excluded). Ruff also formats fenced Python blocks in Markdown.
- **Shared `.devenv` venv after `--extra` / `[golden]`:** `uv run --extra ...` mutates `.devenv` (see
  [docs/golden_tests.md](docs/golden_tests.md) and [src/xylax/sources/EGM.md](src/xylax/sources/EGM.md) for opt-in
  suites). Run `uv sync` afterward to restore the zero-`torch`/`tensorflow` environment, and clean leftover empty
  namespace-package directories (e.g. `site-packages/tensorflow_datasets/core/`) with
  `find <dir> -type d -empty -delete` so they do not defeat `pytest.importorskip`.
- **Regenerating acoustic oracles:** To keep the default test environment torch-free while generating fixtures, use
  `UV_PROJECT_ENVIRONMENT=artifact-staging/preset-oracles uv sync --locked --extra golden --no-install-project --no-default-groups`,
  then run the fixture generator with `artifact-staging/preset-oracles/bin/python`.
- **MUSES release layout:** Use the `gt_panoptic_trainval.zip` JSON IDs (the `meta.json` scene key without
  `_frame_camera`) and `*_gt_labelTrainIds.png` in the semantic ZIP. Both differ from examples in the upstream README.
- **Test speed:** `tests/conftest.py` appends `--xla_backend_optimization_level=0` to `XLA_FLAGS` and sets a session
  `JAX_COMPILATION_CACHE_DIR`; subprocess tests setting `XLA_FLAGS` must append to the inherited value. Run device
  stages under `jax.jit` in tests and avoid needless `num_workers > 0` (~5 s JAX import per Grain worker spawn). Gate
  4-device tests with `require_4_devices` (`tests/sharding_harness.py`), which runs every selected 4-device test in one
  4-device pytest subprocess per session instead of one interpreter per test.
- **`jj` new-file size limit:** `jj` refuses to snapshot new files over 1 MiB (`Refused to snapshot`), leaving them
  untracked; commit a larger test fixture once with `jj --config snapshot.max-new-file-size=2MiB status`.
- **Examples and docs figures:** Add new offline examples to `OFFLINE_RUNS` / `PLOT_RUNS` in `tests/test_examples.py`.
  Rerun `examples/{vision,acoustic}/plot_*.py` with `MPLBACKEND=Agg` after changing a preset, augmentation, or
  corruption shown in `docs/assets/*.jpg`.
