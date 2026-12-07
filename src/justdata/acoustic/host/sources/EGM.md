# `justdata.acoustic.host.sources`

## Overview

JAX-, SciPy-, TensorFlow-, and PyTorch-free DCASE 2025 Task 1 `RecordSource` (`dcase2025:` / `dcase2025_task1`), DCASE
metadata parsers, and split-leakage guards. Generic local files, manifests, Arrow, Hugging Face (`hf:`), and TFDS
(`tfds:`) audio sources live in `justdata.sources`.

## Interface

- **Lazy Package Facade (`__init__.py`)**: Lazily re-exports the DCASE source, adapter, split-safety helpers, metadata
  parsers, and `[__init__.py:DCASE_CLASSES]` via PEP 562 `__getattr__`.
- **Scene Helpers (`_dcase.py`)**: `[_dcase.py:DCASE_CLASSES]` re-exports the canonical 10-class tuple for DCASE 2025
  Task 1 acoustic scenes (defined in `justdata.acoustic.presets` so `import justdata.acoustic` keeps
  `justdata.acoustic.host` lazy).
- **DCASE 2025 Task 1 (`dcase2025.py`)**:
  - Source & adapter `[dcase2025.py:DCASE2025RecordSource]`, `[dcase2025.py:DCASE2025Task1Adapter]`,
    `[dcase2025.py:dcase2025_task1_adapter]`, `[dcase2025.py:load_dcase2025_task1_splits]`. Manifests are parsed by
    `justdata.sources.from_manifest` (strict CSV/TSV/TAB/JSONL; ragged rows fail) and indexed in an in-memory
    `TabularRecordSource` built with `justdata.sources.from_columns`; `decode_audio=True` decodes only the
    `[start_time, end_time)` window via `AudioDecoder.decode_window`, `decode_audio=False` returns
    `{path, start_time, end_time, metadata}` for host decoding. `describe_source()` reports
    `{"kind": "dcase2025_task1", "split", ...}`, which `justdata.acoustic.stats` reads from
    `ExecutedConfig["source"]["descriptors"]` so cached bundles keep the split-leakage guard. `record_keys()` reports
    `{waveform, sample_rate, duration, metadata}` when decoding or `{path, start_time, end_time, metadata}` otherwise
    (plus `label` when the manifest carries labels), and `provenance()` is always `"verified"` with the
    `source_digest()` digest.
  - `[dcase2025.py:_resolve_manifest_path]` resolves `dcase2025:<path>` (user-expanded): a relative path is joined to
    `data_dir` when that candidate exists or the path does not exist relative to the working directory. A bare
    `dcase2025:` and the bare `dcase2025_task1` name use `data_dir` and raise `ValueError` without it; other names raise
    `ValueError`. When the resolved path is a directory, it uses the first existing file among `manifest.csv`,
    `metadata.csv`, `dcase2025_task1.csv`, `manifest.tsv`, `metadata.tsv`, `manifest.jsonl`, and `metadata.jsonl`, and
    raises `ValueError` if none exists.
  - Split-safety constants & guard `[dcase2025.py:SplitLeakageError]`, `[dcase2025.py:known_train_devices]`,
    `[dcase2025.py:real_devices]`, `[dcase2025.py:simulated_devices]`, `[dcase2025.py:allow_stats_on_split]` (a
    split-name to bool table), `[dcase2025.py:assert_stats_allowed]`.
  - Metadata parsers `[dcase2025.py:parse_scene_from_row]`, `[dcase2025.py:parse_device_from_row]`,
    `[dcase2025.py:parse_city_from_row]`, `[dcase2025.py:parse_source_recording_id]`.

## Invariants

- **Strict Import Firewall**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`, or `grain` imports.
- **Metadata Reads Never Decode Audio**: `get_record_metadata(index)` and `iter_metadata_batches` on
  `DCASE2025RecordSource` read only the manifest index without opening or decoding audio waveforms, allowing
  `pre_filter` (for example DCASE device/city/scene filtering) to skip rejected clips.
- **DCASE Split-Leakage Guard**: `assert_stats_allowed` permits statistics only on splits that `allow_stats_on_split`
  maps to `True` (`"dev_train_25"`) and rejects `"dev_test"` and `"eval"` with `SplitLeakageError` unless
  `allow_override=True` (which emits a warning). Split names missing from the table raise a plain `ValueError`.
- **Uniform Manifest Split Values**: `load_dcase2025_task1_splits` reads the split from the `split` / `subset` /
  `partition` columns and serves a split-less row to every requested split, so it rejects with `ValueError` any manifest
  that mixes rows with and without a split value (otherwise separately loaded splits would share rows).
- **Content-Aware `source_digest()`**: `DCASE2025RecordSource.source_digest()` hashes the manifest SHA-256 with
  `(dataset, split, length, decode_audio)`, or the in-memory index digest when built without a manifest path.

## Side Effects

- `load_dcase2025_task1_splits` and `__getitem__` perform read-only local filesystem reads; when built with a manifest
  path, `source_digest()` / `provenance()` re-read and SHA-256-hash the manifest file on every call, so the digest
  tracks the on-disk manifest and raises if the file is removed.
- `assert_stats_allowed(..., allow_override=True)` emits a `RuntimeWarning` and logs a warning via `loguru`.

## Verification

- DCASE manifests and record shapes:
  `uv run pytest tests/acoustic/test_manifest_formats.py tests/test_materialized_sources.py`
- DCASE 2025 adapter, domain filters, and split safety:
  `uv run pytest tests/acoustic/test_dcase2025_adapter.py tests/acoustic/test_dcase2025_filters.py tests/acoustic/test_dcase2025_splits.py`
- Import firewall: `uv run pytest tests/test_import_firewall.py`
