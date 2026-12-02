# `justdata.acoustic.host.sources`

## Overview

JAX-, SciPy-, TensorFlow-, and PyTorch-free acoustic `RecordSource` adapters backing Hugging Face audio (`hf_audio:`),
local audio manifests (`local_audio:`), and DCASE 2025 Task 1 (`dcase2025:` / `dcase2025_task1`), along with pure-Python
manifest readers, DCASE metadata parsers, and split-leakage guards.

## Interface

- **Lazy Package Facade (`__init__.py`)**: Exposes `[__init__.py:source_cache_dir]` (resolving
  `<data_dir or ~/.cache/justdata>/<parts...>`) and lazily re-exports all source classes, loaders, DCASE helpers, and
  `[__init__.py:DCASE_CLASSES]` via PEP 562 `__getattr__`.
- **Shared Manifest & Scene Helpers (`_manifests.py`, `_dcase.py`)**:
  - `[_dcase.py:DCASE_CLASSES]`: Re-export of the canonical 10-class tuple for DCASE 2025 Task 1 acoustic scenes
    (defined in `justdata.acoustic.presets` so `import justdata.acoustic` keeps `justdata.acoustic.host` lazy).
  - `[_manifests.py:_read_manifest]`: Pure-Python CSV, TSV/TAB, and JSONL manifest parser returning string-normalized
    row dicts and column sets; `[_manifests.py:_require_uniform_split_values]` rejects manifests that mix rows with and
    without a `split` column value (enforced by both `local.py` and `dcase2025.py`);
    `[_manifests.py:_resolve_manifest_audio_path]` and `[_manifests.py:_decode_manifest_audio_record]` share local audio
    path resolution and lazy decode/window slicing across `local.py` and `dcase2025.py`.
- **Hugging Face Audio (`hf.py`)**:
  - `[hf.py:HFAudioRecordSource]`: Picklable lazy-mmap Arrow `RecordSource` implementing `__len__`, `__getitem__`,
    `get_record_metadata`, and `source_digest`.
  - `[hf.py:load_huggingface_audio_splits]`: Resolves `hf_audio:<repo>` splits into `HFAudioRecordSource`s cached under
    `source_cache_dir(data_dir, "hf", "acoustic")` (accepting `hf_audio_sampling_rate` as a fallback for
    `target_sample_rate`); the registered `hf_audio:` URI loader forwards `?audio_column=`/`?label_column=` query
    options as keywords.
- **Local Audio Manifests (`local.py`)**:
  - `[local.py:LocalAudioRecordSource]`: Picklable deterministic `RecordSource` over local audio files and manifest rows
    with optional `start_time`/`end_time` window slicing, `decode_audio=False` deferred-path mode (also supported on
    `DCASE2025RecordSource`), and `source_digest` over file stats.
  - `[local.py:load_local_audio_manifest_splits]`: Loads `local_audio:<manifest_or_dir>` splits (CSV/TSV/TAB/JSONL)
    after validating required columns (`path`, `label`, `split`, `clip_id`, `source_id`, `start_time`, `end_time`) and
    validating `path` and `label` across every row of the manifest (not only the requested split).
- **DCASE 2025 Task 1 (`dcase2025.py`)**:
  - Source & adapter `[dcase2025.py:DCASE2025RecordSource]`, `[dcase2025.py:DCASE2025Task1Adapter]`,
    `[dcase2025.py:dcase2025_task1_adapter]`, `[dcase2025.py:load_dcase2025_task1_splits]`.
  - Split-safety constants & guard `[dcase2025.py:SplitLeakageError]`, `[dcase2025.py:known_train_devices]`,
    `[dcase2025.py:real_devices]`, `[dcase2025.py:simulated_devices]`, `[dcase2025.py:allow_stats_on_split]`,
    `[dcase2025.py:assert_stats_allowed]`.
  - Metadata parsers `[dcase2025.py:parse_scene_from_row]`, `[dcase2025.py:parse_device_from_row]`,
    `[dcase2025.py:parse_city_from_row]`, `[dcase2025.py:parse_source_recording_id]`.

## Invariants

- **Strict Import Firewall & Optional Extra Isolation**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`,
  `torchcodec`, or `grain` imports. Importing `justdata.acoustic.host.sources.hf` in an `[hf]`-only environment never
  imports `soundfile`, `soxr`, or `av` until a record is actually decoded or resampled.
- **Zero-`torchcodec` Hugging Face Loading**: `HFAudioRecordSource` always casts the HF audio column to
  `datasets.Audio(decode=False)` so Hugging Face never invokes `torchcodec`. Encoded bytes or file paths are decoded
  lazily via `justdata.acoustic.host.decoding.AudioDecoder` (with the 256 MiB sample budget) and optionally resampled
  via `soxr`.
- **Metadata Reads Never Decode Audio**: `get_record_metadata(index)` on `HFAudioRecordSource`,
  `LocalAudioRecordSource`, and `DCASE2025RecordSource` reads only Arrow/manifest metadata without opening or decoding
  audio waveforms, allowing `pre_filter` (for example DCASE device/city/scene filtering) to skip rejected clips.
- **DCASE Split-Leakage Guard**: `allow_stats_on_split` permits statistics only on `"dev_train_25"` and rejects
  `"dev_test"` and `"eval"` with `SplitLeakageError` unless `allow_override=True` (which emits a warning).
- **Content-Aware `source_digest()`**: Every `RecordSource` emits a SHA-256 `source_digest()` incorporating dataset
  fingerprint or file `(path, size, mtime_ns)` metadata and manifest fields for cache invalidation.

## Side Effects

- `load_huggingface_audio_splits` downloads and caches Hugging Face Arrow datasets under
  `source_cache_dir(data_dir, "hf", "acoustic")`.
- `load_local_audio_manifest_splits`, `load_dcase2025_task1_splits`, and `__getitem__` perform read-only local
  filesystem reads and `stat()` calls.
- `assert_stats_allowed(..., allow_override=True)` emits a `RuntimeWarning` and logs a warning via `loguru`.

## Verification

- Hugging Face & local manifest sources:
  `uv run pytest tests/acoustic/test_sources_hf.py tests/acoustic/test_sources_local.py tests/acoustic/test_manifest_formats.py`
- DCASE 2025 adapter, domain filters, and split safety:
  `uv run pytest tests/acoustic/test_dcase2025_adapter.py tests/acoustic/test_dcase2025_filters.py tests/acoustic/test_dcase2025_splits.py`
- Import firewall: `uv run pytest tests/test_import_firewall.py`
