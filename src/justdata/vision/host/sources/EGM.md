# `justdata.vision.host.sources`

## Overview

JAX-, TensorFlow-, and SciPy-free random-access `RecordSource` adapters for vision datasets across local file pairs
(`files.py`), Hugging Face Arrow datasets (`hf:`), pre-built TFDS ArrayRecord splits (`tfds:`), WILDS domain-shift
benchmarks (`wilds:`), and security-bounded Zenodo ImageFolder archives (`zenodo:`).

## Interface

- `[__init__.py:__all__]` — Exports `[__init__.py:source_cache_dir]` eagerly and 9 catalog symbols lazily via PEP 562
  `[__init__.py:__getattr__]` so importing one source adapter never pulls optional extras (Pillow, OpenCV, `datasets`,
  `tensorflow-datasets`, `wilds`, or `torch`) into `sys.modules`.
- `[files.py:FilePairRecordSource]` — Picklable random-access `RecordSource` over local `image_paths` with optional
  `labels`, `mask_paths` (`uint8`/`uint16` PNG), per-record `metadata`, optional eager `validate_headers`, and
  stat-based `source_digest()`.
- `[hf.py:HFVisionRecordSource]`, `[hf.py:load_huggingface_vision_splits]` — Lazy-mmap Arrow `RecordSource` for `hf:`
  URI splits casting Hugging Face `Image` columns to `Image(decode=False)` and routing all pixel/mask decoding through
  `justdata.vision.host.decode`.
- `[tfds.py:TFDSRecordSource]`, `[tfds.py:load_tfds_vision_splits]` — Picklable `RecordSource` wrapping pre-built
  `tfds.data_source()` ArrayRecord splits for `tfds:` URIs, reopening handles lazily after unpickling.
- `[wilds.py:WILDSVisionRecordSource]`, `[wilds.py:load_wilds_vision_splits]` — Main-process WILDS loader (`wilds:`
  URIs) extracting pure path/metadata/label tables (or in-memory `uint8` arrays for synthetic sources) into a
  `wilds`-/`torch`-/`pandas`-free `RecordSource` exposing `provenance()` (`"verified"`), `describe_source()`, and
  `record_keys()` (`{"image", "metadata"}` plus `"label"` on labeled splits).
- `[zenodo.py:ZenodoImageFolderRecordSource]`, `[zenodo.py:load_zenodo_imagefolder_splits]` — HTTPS downloader, checksum
  verifier, preflighted ZIP/TAR extractor, and validated ImageFolder `RecordSource` for `zenodo:<id>?file=<name>`,
  scanning each split via `justdata.sources.from_folder(layout="class_folders")` against the archive-wide vocabulary.

## Invariants

- **Host Import Firewall & Lazy Optional Extras**: All modules obey Ruff `TID251` (zero `jax`, `jaxlib`, `scipy`) and
  contain zero `tensorflow`, `torch`, `torchcodec`, or `grain` imports; `[tfds.py:_import_tfds]` is the sole location in
  `src/justdata` permitted to lazily import `tensorflow_datasets`; `[hf.py:HFVisionRecordSource]` defers Pillow/decode
  imports to `__getitem__` and reads filenames from Arrow metadata without decoding pixels in `get_record_metadata`.
- **Hugging Face Schema & Undecoded Column Contract**: `[hf.py:load_huggingface_vision_splits]` requires `hf:` prefix
  (the registered `hf:` URI loader strips `?image_column=`/`?label_column=`/`?mask_column=` query options and passes
  them as keywords) and presence of `image_column` (and `label_column` when `require_label=True`, the function default;
  the registered `hf:` loader passes `require_label=False`, and `[hf.py:HFVisionRecordSource.missing_record_keys]`
  reports an absent label column so `load()` rejects label-requiring specs early), and
  `[hf.py:_force_undecoded_image_columns]` forces `Image(decode=False)` on image/mask columns so untrusted bytes always
  pass `decode.py` byte/dimension/pixel limits.
- **WILDS Worker Isolation & Domain-Shift Rules**: `[wilds.py:_parse_wilds_spec]` and
  `[wilds.py:_validate_wilds_splits]` restrict support to `{'camelyon17', 'fmow', 'iwildcam', 'rxrx1'}`, reject mixing
  labeled and unlabeled splits or passing `?unlabeled=true` with labeled splits, forbid target-equivalent `fmow`
  `source_metadata` (`category`, `y`), restrict `source_metadata` to `fmow` `('location_id', 'timestamp')` requiring
  explicit UTC/timezone offsets and unique `dataset.full_idxs`, and keep `wilds`/`torch`/`pandas` strictly out of
  `WILDSVisionRecordSource` instances passed to Grain workers.
- **Untrusted Zenodo Archive & Image Security Bounds**: `[zenodo.py:_parse_zenodo_spec]`,
  `[zenodo.py:_validate_zenodo_download_url]`, `[zenodo.py:_download_file]`, `[zenodo.py:_preflight_zip]`,
  `[zenodo.py:_preflight_tar]`, and `[zenodo.py:_validate_image_file]` enforce numeric record IDs, basename-only
  `?file=` names, `https://zenodo.org` origin only (port `None`/`443`, no credentials), transfer timeouts (`60 s` socket
  / `3600 s` total), `<= 20 GiB` archive size, exact declared size and checksum matching, ZIP/TAR preflight
  (`<= 100,000` members, `<= 100 GiB` extracted, free disk space check, no duplicates, no path traversal, no
  symlinks/hardlinks/special files, `tarfile` `filter="data"`), archive-wide sorted class vocabularies, and Pillow
  header caps (`<= 256 MiB`, `<= 32,768` px/side, `<= 64,000,000` pixels).
- **Deterministic Provenance & Index Normalization**: All five `RecordSource` classes implement `__len__`, `__getitem__`
  (rejecting `bool` indices), `get_record_metadata`, and canonical SHA-256 `source_digest()`.

## Side Effects

- **Network I/O, Locking & Atomic Cache Extraction**: `[zenodo.py:_fetch_zenodo_record]`, `[zenodo.py:_download_file]`,
  `[zenodo.py:_extract_archive]`, and `[zenodo.py:_prepare_zenodo_archive]` issue HTTPS requests to `zenodo.org`,
  acquire `filelock.FileLock` locks under `<cache>/zenodo/<record_id>/locks/`, write temp files with `os.fsync` and
  atomic `os.replace`, extract into sibling temp directories and swap atomically, and log via `loguru.logger`.
- **Third-Party Dataset Downloads & Temporary Monkeypatch**: `[hf.py:load_huggingface_vision_splits]`,
  `[tfds.py:load_tfds_vision_splits]`, and `[wilds.py:load_wilds_vision_splits]` lazily import optional `datasets`,
  `tensorflow_datasets`, or `wilds` packages and read/download datasets into `source_cache_dir(data_dir, ...)`;
  `[wilds.py:_wilds_fmow_datetime_compat]` temporarily wraps `pandas.to_datetime` around `'fmow'` dataset loading and
  restores it on exit.
- **Lazy Disk Decoding**: `__getitem__` across `FilePairRecordSource`, `HFVisionRecordSource`, `TFDSRecordSource`,
  `WILDSVisionRecordSource`, and `ZenodoImageFolderRecordSource` reads image/mask files or memory-mapped
  Arrow/ArrayRecord shards on demand during iteration.

## Verification

- Run:
  `uv run pytest tests/test_vision_zenodo_sources.py tests/test_vision_wilds_sources.py tests/test_source_cache_paths.py tests/test_materialized_sources.py tests/test_import_firewall.py`
