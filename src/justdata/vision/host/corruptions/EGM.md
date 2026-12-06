# `justdata.vision.host.corruptions`

## Overview

Pure-CPU (NumPy + OpenCV + Pillow) vision corruption suite providing 19 registered `v2.0.0` corruptions across three
families: 4 legacy Mini-C corruptions, 5 standard corruptions, and 10 continuous-strength photometric/physical condition
corruptions, plus ordered float32 corruption stack composition and picklable `HostTransform` wrappers.

## Interface

- **Registry & HostTransform (`registry.py`, `__init__.py`)**:
  - Data types `[registry.py:CorruptionDescriptor]`, `[registry.py:RegisteredVisionCorruption]`, type aliases
    (`CorruptionFn`, `PlainValue`, `SeedKey`, `SeedLike`, `SeverityParameters`), registry constants (`AUXILIARY_INPUTS`,
    `EPISODE_SEED_SALT`, `INTERPOLATION_RULES`, `SPATIAL_SCALE_POLICIES`), picklable `HostTransform`
    `[registry.py:VisionCorruptionTransform]`, and `[__init__.py:Horizon]` (re-exported from `../horizon.py`).
  - Registry API `[registry.py:register_corruption]`, `[registry.py:get_corruption_descriptor]`,
    `[registry.py:list_corruption_descriptors]`, `[registry.py:list_corruption_versions]`,
    `[registry.py:list_corruptions]`.
  - Direct execution & metadata `[registry.py:apply_corruption]`, `[registry.py:apply_minic_corruption]`,
    `[registry.py:corruption_view_descriptor]`, `[registry.py:severity_table]`.
  - Shared deterministic helpers `[registry.py:draw_seed]`, `[registry.py:rng_from_seed]`, `[registry.py:unit_image]`,
    `[registry.py:severity_row_parameters]`, `[registry.py:select_mode]`, `[registry.py:render_unit_image]`,
    `[registry.py:stable_int64_hash]`.
- **Continuous Strength & Stacks (`continuous.py`, `_conditions.py`)**:
  - Stack types `[continuous.py:StackStep]`, `[continuous.py:CorruptionRecord]`, `[continuous.py:CorruptionResult]`,
    `[continuous.py:CorruptionStackRecord]`, `[continuous.py:CorruptionStackResult]`, and `HostTransform`
    `[continuous.py:VisionCorruptionStackTransform]`.
  - Continuous execution `[continuous.py:corruption_stack_identity]`, `[continuous.py:resolve_parameters]`,
    `[continuous.py:apply_corruption_at]`, `[continuous.py:apply_corruption_stack]`.
  - Condition factory `[_conditions.py:photometric_condition]` binding `label_effect="none"` and
    `clip_then_round_half_to_even` quantization.
- **Registered Corruptions (19 entries, all version `2.0.0`)**:
  - **Mini-C (4)**: `[blur.py:defocus_blur]` (`"blur"`), `[digital.py:pixelate]` (`"digital"`),
    `[noise.py:gaussian_noise]` (`"noise"`), `[weather.py:snow]` (`"weather"`).
  - **Standard (5)** (`standard.py`): `"gaussian_blur"`, `"gaussian_noise"`, `"jpeg_compression"`,
    `"contrast_reduction"`, `"brightness_reduction"`.
  - **Continuous Photometric Conditions (10)**:
    - `[atmosphere.py:haze]` (`"haze"`, modes `depth`/`horizon`/`homogeneous`; exports
      `[atmosphere.py:estimate_airlight]`, `[atmosphere.py:plasma_field]`).
    - `[exposure.py]` (`"low_light"`, `"overexposure"`, `"white_balance_warm"`, `"white_balance_cool"`, `"shot_noise"`).
    - `[lens.py]` (`"lens_droplets"`).
    - `[motion.py]` (`"motion_blur"`, exports `[motion.py:motion_kernel]`).
    - `[precipitation.py]` (`"rain"`).
    - `[water.py]` (`"sun_glitter"`, modes `region`/`horizon`/`lower_half`).

## Invariants

- **Strict Host Import Firewall**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`, or `grain`
  imports anywhere in this package. All spatial filters, FFTs, and random draws run on NumPy + OpenCV + Pillow.
- **Deterministic Stateless Seeding**: Every corruption draws solely from explicit seeds or record-addressed `PCG64`
  RNGs (`draw_seed` / `rng_from_seed` / `stable_int64_hash`), ensuring bit-identical uint8 outputs across runs and Grain
  worker counts.
- **Per-Instance Identity Memoization**: Transforms pin their registry entries at construction (`_entry` /
  `_resolved_steps` cached in the instance `__dict__`, so pickled copies run in spawned workers lacking
  main-process-only registrations) and memoize the descriptor identity digest per instance:
  `VisionCorruptionTransform._identity_salt` feeds the per-record `SeedSequence` entropy, and
  `VisionCorruptionStackTransform._step_identities` (filled lazily per step index on the first stack call) feeds
  per-step stack salts and `CorruptionRecord.identity`. Memoized values must equal a fresh `descriptor.identity`,
  keeping outputs identical to uncached `apply_corruption_stack` calls.
- **Validated Severity on Direct Calls**: Mini-C and standard corruption functions validate `severity` before indexing
  their severity tables (`_get_severity_index` in `registry.py` for Mini-C 1..5, `_severity_index` in `standard.py`
  against the descriptor's `severity_values`), so `0` or negative severities raise `ValueError` instead of wrapping to
  the strongest levels.
- **Single-Rounding Stack Composition**: `apply_corruption_stack` validates optional conditioning inputs (`depth_m`
  float32 `>= 0`, `region` bool mask, `horizon` `Horizon`), evaluates ordered continuous steps in float32 `[0, 1]`, and
  performs `clip_then_round_half_to_even` to `uint8` once at stack exit.
- **Explicit Versioned Registry**: Built-in corruptions are registered into
  `justdata.core.registry.VISION_CORRUPTION_REGISTRY` under an explicit `(name, version)` pair (`"2.0.0"`) with an
  immutable `CorruptionDescriptor` declaring severity tables, modes, and `label_effect`;
  `register_corruption(name, descriptor=None)` also supports unversioned custom extensions consumed by
  `apply_minic_corruption`.

## Side Effects

- Importing `justdata.vision.host.corruptions` imports all corruption submodules and populates the process-global
  `justdata.core.registry.VISION_CORRUPTION_REGISTRY` with all 19 built-in `v2.0.0` vision corruptions.
- Corruption execution itself is pure in-memory array processing with no filesystem or network I/O.

## Verification

- Mini-C, standard, and registry tests: `uv run pytest tests/test_corruptions.py`
- Continuous-strength conditions, stacks, and numerical parity:
  `uv run pytest tests/test_condition_corruptions.py tests/test_v1_numerical_parity.py tests/test_import_firewall.py`
