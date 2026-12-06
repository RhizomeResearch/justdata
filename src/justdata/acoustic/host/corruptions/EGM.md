# `justdata.acoustic.host.corruptions`

## Overview

Pure-NumPy per-sample acoustic corruption library and registry (zero JAX, SciPy, TensorFlow, or PyTorch) supplying 18
registered severity-indexed (`1..5`) corruptions spanning additive/background noise, synthetic/explicit room
reverberation, frequency-domain filters, dynamics, codec/resampling degradation, device impulse responses, and
time-frequency perturbations, wrapped in the picklable `AudioCorruptionTransform` `HostTransform`.

## Interface

- **Registry & HostTransform (`registry.py`, `__init__.py`)**:
  - Registry API `[registry.py:DEFAULT_AUDIO_CORRUPTION_VERSION]` (`"2.0.0"`),
    `[registry.py:RegisteredAudioCorruption]`, `[registry.py:register_audio_corruption]`,
    `[registry.py:get_audio_corruption]`, `[registry.py:has_audio_corruption]`, `[registry.py:list_audio_corruptions]`,
    `[registry.py:list_audio_corruption_versions]`, `[registry.py:resolve_audio_corruption_version]`,
    `[registry.py:corruption_uses_randomness]`, `[registry.py:corruption_max_input_rank]`.
  - Direct execution & transform `[registry.py:apply_audio_corruption]`, `[registry.py:AudioCorruptionTransform]`
    (supporting `input_key`, `salt`, eager `@cached_property` `_entry` resolution in `__post_init__` for spawned worker
    pickling, and `stable_int64_hash(f"{name}@{version}") + salt` per-corruption seed salting, with the pure identity
    hash memoized per key by the process-local `[registry.py:_identity_salt]` `lru_cache(maxsize=256)`), types
    `[registry.py:AudioCorruptionFn]`, `[registry.py:CorruptionDomain]` (re-exported `[../../configs.py:AudioDomain]`),
    `[registry.py:SeverityTable]`, `[registry.py:SeedKey]`, `[registry.py:SeedLike]`, baseline
    `[registry.py:identity_corruption]` (`"identity"`), plus 15 internal DSP/seeding helpers in `registry.py:__all__`;
    `__init__.py:__all__` also re-exports the 7 corruption submodules (`codec`, `device`, `dynamics`, `filters`,
    `noise`, `reverb`, `timefreq`).
- **Registered Corruptions (18 entries in `ACOUSTIC_CORRUPTION_REGISTRY`)**:
  - **Baseline (`registry.py`)**: `"identity"` (deterministic).
  - **Noise (`noise.py`)**: `[noise.py:additive_white_noise]`, `[noise.py:additive_pink_noise]`,
    `[noise.py:additive_brown_noise]`, `[noise.py:background_noise]` (all stochastic; tables `WHITE_NOISE_SNR_DB`,
    `PINK_NOISE_SNR_DB`, `BROWN_NOISE_SNR_DB`, `BACKGROUND_NOISE_SNR_DB`).
  - **Reverberation (`reverb.py`)**: `[reverb.py:reverb_rir]` (stochastic synthetic exponential-decay tail or explicit
    `config["rir"]`, `REVERB_RT60_SECONDS`).
  - **Frequency Filters (`filters.py`)**: `[filters.py:low_pass]`, `[filters.py:high_pass]`, `[filters.py:band_pass]`,
    `[filters.py:equalization_tilt]` (all deterministic `rfft` filters; tables `LOWPASS_HZ_32K`, `HIGHPASS_HZ_32K`,
    `BANDPASS_HZ_32K`, `EQUALIZATION_TILT_DB_PER_OCTAVE`).
  - **Dynamics (`dynamics.py`)**: `[dynamics.py:clipping]`, `[dynamics.py:dynamic_range_compression]` (deterministic;
    tables `CLIPPING_THRESHOLD`, `DRC_THRESHOLD_DB`, `DRC_RATIO`).
  - **Codec & Resampling (`codec.py`)**: `[codec.py:codec_compression]` (mu-law quantization, `CODEC_MULAW_LEVELS`; the
    module also exports the unused v1.7.0 `CODEC_BITRATE_KBPS` table), `[codec.py:resampling_degradation]` (antialiased
    downsample/upsample roundtrip, `RESAMPLING_INTERMEDIATE_HZ_32K`).
  - **Device IR (`device.py`)**: `[device.py:device_ir]` (deterministic 5-tap or custom IR convolution,
    `DEVICE_IR_SET`).
  - **Time-Frequency (`timefreq.py`)**: `[timefreq.py:time_stretch]` (deterministic, `TIME_STRETCH_FACTOR`),
    `[timefreq.py:pitch_shift]` (deterministic, `PITCH_SHIFT_SEMITONES`), `[timefreq.py:packet_dropout_gaps]`
    (stochastic, `PACKET_DROPOUT_PROBABILITY`, `PACKET_DROPOUT_GAP_MS`).

## Invariants

- **Strict Host Import Firewall**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`, or `grain`
  imports. All convolutions, frequency filters, pink-noise shaping, and antialiased resampling use pure NumPy
  (`justdata.acoustic.host._signal`).
- **Validated Severity `1..5` & Contiguous `float32` Output**: Every corruption validates scalar integer severity in
  `1..5` (rejecting booleans and out-of-range values) and returns a contiguous `np.float32` array preserving input rank:
  five elementwise/whole-array corruptions (`identity`, `additive_white_noise`, `clipping`, `dynamic_range_compression`,
  `codec_compression`) set `max_input_rank=None` and accept arbitrary ranks, while the remaining 13 set
  `max_input_rank=2` and enforce `[T]` or `[T, C]`.
- **Domain, Versioning & Multi-View Semantics**: `AudioCorruptionTransform` resolves and pins semantic corruption
  `version` (defaulting to `DEFAULT_AUDIO_CORRUPTION_VERSION = "2.0.0"`), supports `domain="waveform"` (injecting
  `sample["sample_rate"]` into `config` and corrupting each view of rank-3 `[V, T, C]` multi-crop inputs with
  view-salted seeds) and `domain="spectrogram"` (operating on `features`), writes `corruption`, `corruption_version`,
  `severity`, and `corruption_domain` into `sample["metadata"]`, and includes `"version"` in `view_descriptor()`.
- **Thread-Safe Versioned Duplicate-Rejecting Registration**: `register_audio_corruption(..., version="2.0.0")`
  validates semantic `X.Y.Z` versions and registers `RegisteredAudioCorruption` entries into
  `justdata.core.registry.ACOUSTIC_CORRUPTION_REGISTRY` under `f"{name}@{version}"` (adding unversioned alias `name` on
  first registration) under `_META_LOCK`; duplicate `name@version` keys fail with a descriptive `ValueError`.
- **Record-Addressed Seeding**: Stochastic corruptions (`is_stochastic=True`) require an explicit `np.random.Generator`
  in `AudioCorruptionTransform.__call__` and derive deterministic `PCG64` streams via `SeedSequence`.

## Side Effects

- Importing `justdata.acoustic.host.corruptions` imports all 7 corruption modules and populates the process-global
  `ACOUSTIC_CORRUPTION_REGISTRY` with all 18 built-in audio corruptions.
- Corruption execution itself is pure in-memory NumPy array processing.

## Verification

- Registry, operator contracts, and corruption dataset bundles:
  `uv run pytest tests/acoustic/test_audio_corruption_registry.py tests/acoustic/test_audio_corruptions.py tests/acoustic/test_audio_corruption_datasets.py tests/test_import_firewall.py`
