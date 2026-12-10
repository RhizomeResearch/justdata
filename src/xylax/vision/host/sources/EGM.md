# `xylax.vision.host.sources`

## Overview

JAX-, TensorFlow-, and SciPy-free random-access `RecordSource` adapters for vision benchmark catalogs: WILDS
domain-shift benchmarks (`wilds:`), security-bounded Zenodo ImageFolder archives (`zenodo:`), and the SHIFT driving
dataset read in place from its Hugging Face archives (`shift:`). Generic local files, manifests, Arrow, Hugging Face
(`hf:`), and TFDS (`tfds:`) sources live in `xylax.sources`. Releases the user downloads (dense image benchmarks,
Real-IAD, PolypGen, ACDC, MUSES, Wild-Time FMoW) are read by `from_<dataset>(root, *, split, ...)` builders and have no
URI.

## Interface

- `[dense_files.py]` pairs local Cityscapes, ADE20K and KITTI Road files and joins COCO 2017 panoptic annotations by
  image ID via `from_records`. `xylax.vision.datasets` exports every `from_<dataset>` builder in this package lazily;
  each takes the release directory first and keyword-only selectors (`from_kitti_road(root)` has no `split` because only
  the training set is labelled) and returns a `TabularRecordSource` without defining a source class. They keep the
  portable default digest (`stat_assets=False`): root-relative paths and record values, so copies of a release at
  different paths or with different mtimes share cache entries, and an in-place file edit needs a new cache path.
  Dataset paths are resolved by the normal bounded tabular source.

- `[inspection.py]` reads Real-IAD's per-category split manifests and PolypGen's v3 still/sequence tree. The C6 holdout
  starts at positive seq16 and negative seq14; only the negative-only tree has implicit empty masks.

- `[adverse_driving.py]` reads ACDC adverse frames and MUSES `meta.json` scenes. MUSES and COCO share a one-to-one
  panoptic join by ID. Auxiliary sensor/reference paths are metadata and need not be installed. Invalid/uncertainty
  masks are separate payloads, never semantic ignore masks.

- `[wild_time.py:from_wild_time_fmow]` reconstructs Wild-Time's three annual partitions from WILDS v1.1 CSV row IDs
  without loading the upstream torch pickle. Pre-2013 training concatenates WILDS train then ID validation; later
  environments reset seed-0 MT19937 for each 90/10 split. Mode `all` retains upstream per-environment order.

- `[__init__.py:__all__]` — Exports 13 catalog symbols lazily via PEP 562 `[__init__.py:__getattr__]` so importing one
  source adapter never pulls optional extras (Pillow, OpenCV, `wilds`, `torch`, or `huggingface_hub`) into
  `sys.modules`.

- `[wilds.py:WILDSVisionRecordSource]`, `[wilds.py:load_wilds_vision_splits]`, `[wilds.py:load_wilds_uri]` —
  Main-process WILDS loader (typed
  `name, splits, *, split_scheme, version, download, unlabeled, source_metadata, data_dir`; `load_wilds_uri` parses
  `wilds:` URIs with `xylax.core.sources.split_uri_options` / `parse_uri_bool` / `parse_uri_list` and calls it)
  extracting pure path/metadata/label tables (or in-memory `uint8` arrays for synthetic sources) into a
  `wilds`-/`torch`-/`pandas`-free `RecordSource` exposing `provenance()` (`"verified"`), `describe_source()`, and
  `record_keys()` (`{"image", "metadata"}` plus `"label"` on labeled splits). Its constructor validates
  `max_bytes`/`max_dim`/`max_pixels` overrides eagerly via `xylax.vision.host.decode._resolve_limits` (`ValueError`
  outside `[1, cap]`) and checks in-memory `images` once with `validate_image_dimensions` (they never reach decode), so
  bad caps or oversized arrays fail in the main process rather than on a worker's first read; `is_path_backed` reports
  whether records come from `image_paths` rather than in-memory `images`.

- `[zenodo.py:ZenodoImageFolderRecordSource]`, `[zenodo.py:load_zenodo_imagefolder_splits]` (typed
  `record_id, splits, *, archive, data_dir`), `[zenodo.py:load_zenodo_uri]` (parses `zenodo:` URIs via
  `[zenodo.py:_parse_zenodo_uri]` and calls it) — HTTPS downloader, checksum verifier, preflighted ZIP/TAR extractor,
  and validated ImageFolder `RecordSource` for `zenodo:<id>?file=<name>`, scanning each split via
  `xylax.sources.from_folder(layout="unlabeled", extensions=sorted(_IMAGE_EXTENSIONS))` and taking the class from the
  first path component under the split (files directly under a split directory are ignored, as in v1.7 and torchvision's
  ImageFolder) against the archive-wide vocabulary and header-validating every image in the main process via
  `[zenodo.py:_validate_image_file]`; per-record metadata is kept as an in-memory tuple of dicts. The empty-split check
  ignores dot-prefixed paths, as `from_folder` does, so a split holding only hidden images is reported as empty.

- `[shift.py:ShiftRecordSource]`, `[shift.py:load_shift_splits]`, `[shift.py:load_shift_uri]` — SHIFT discrete-release
  loader (`shift:<view>?annotations=<csv>&download=<bool>&revision=<rev>`, root `source_cache_dir(data_dir, "shift")`
  laid out like the Hub repo). `det_2d.json` is always required and `img.zip` unless `images=False` (Python API only);
  they give every record `image` (JPEG bytes, absent with `images=False`), `instances` (half-open xyxy `boxes`,
  `class_ids`, `track_ids`), `camera` (`intrinsics`, camera-to-world `extrinsics`), and `metadata`; `ShiftAnnotation`
  values add `mask` (`semseg`), `depth` (meters), `flow` (pixels), `instances.boxes_3d` (`det_3d`), and
  `instances.mask_index_map` (`det_insseg_2d`) to the per-sample dense contract. Each source file is indexed once into
  an Arrow IPC part (`<root>/.xylax/index/v1/` or `index_dir=`) row-aligned to `det_2d.json`, plus a `metadata.arrow`
  part derived from it; metadata (frame attributes, `video_index`, `frame_index`) is columnar, so metadata filters read
  no payloads. Per-file knowledge (file name, part builder, record or `instances` key, decoder) lives in one table of
  `_ArchiveFile` / `_LabelFile` descriptors (`[shift.py:_ANNOTATION_FILES]`, `[shift.py:_IMAGES]`). Every part is
  memory-mapped per process (`from_arrow` for label and member parts, a lazily rebuilt `from_arrow_table` over the
  mapped metadata part), so a pickled source carries only paths and part metadata, whatever the split size. Exports the
  class constants `SHIFT_SEMANTIC_CLASS_{NAMES,VALUES}`, `SHIFT_INSTANCE_CLASS_{NAMES,VALUES}`, the Hub repository
  `SHIFT_REPO_ID` (downloads and the missing-file `hf download` hint), the COCO compressed-RLE decoder
  `[shift.py:decode_coco_rle_counts]` behind `det_insseg_2d` masks, and the `ShiftView` (declared in `_catalog.py`,
  which also re-exports `TrainValSplit`, `TrainTestSplit`, and `TrainValTestSplit` from `xylax.sources._types`, so the
  `xylax.vision` catalog lists views without importing the adapter), `ShiftSplit`, `ShiftAnnotation` aliases. URI
  `annotations=` lists and `download=` flags go through `xylax.core.sources` `parse_uri_list` / `parse_uri_bool`.

## Invariants

- **Host Import Firewall & Lazy Optional Extras**: All modules obey Ruff `TID251` (zero `jax`, `jaxlib`, `scipy`) and
  contain zero `tensorflow`, `tensorflow_datasets`, `torch`, `torchcodec`, or `grain` imports.
- **WILDS Worker Isolation & Domain-Shift Rules**: `[wilds.py:_wilds_spec]` (via
  `[wilds.py:_validate_wilds_source_metadata]`, which also rejects a bare string and repeated fields) restricts support
  to `{'camelyon17', 'fmow', 'iwildcam', 'rxrx1'}`, forbids target-equivalent `fmow` `source_metadata` (`category`,
  `y`), and restricts `source_metadata` to `fmow` `('location_id', 'timestamp')`; `[wilds.py:_validate_wilds_splits]`
  rejects mixing labeled and unlabeled splits or passing `unlabeled=True` with labeled splits. After
  `wilds.get_dataset`, `[wilds.py:_prepare_fmow_source_metadata]` (only when `source_metadata` is requested) requires a
  1-D integer `dataset.full_idxs` whose length matches the public dataset and whose entries are unique and within
  `[0, len(dataset.metadata))`, and `[wilds.py:_fmow_timestamp]` requires ISO-8601 timestamps with an explicit UTC
  designator or timezone offset. `wilds`/`torch`/`pandas` stay strictly out of `WILDSVisionRecordSource` instances
  passed to Grain workers.
- **WILDS Image Path Resolution**: `[wilds.py:_wilds_disk_path_candidates]` resolves each image to the first existing
  candidate among `dataset.image_paths[i]`; for FMoW `<root>/rgb_img_<r>.png` then `<_data_dir>/images/rgb_img_<r>.png`
  with `r = dataset.full_idxs[i]` (`r = i` without `full_idxs`); then `_input_array[i]` as given, then (iWildCam)
  `<_data_dir>/train/<entry>` and `<_data_dir>/images/<entry>`, then `<_data_dir>/<entry>`. No existing candidate raises
  `FileNotFoundError` listing the paths tried.
- **Untrusted Zenodo Archive & Image Security Bounds**: `[zenodo.py:_zenodo_spec]`,
  `[zenodo.py:_validate_zenodo_download_url]`, `[zenodo.py:_download_file]`, `[zenodo.py:_preflight_zip]`,
  `[zenodo.py:_preflight_tar]`, and `[zenodo.py:_validate_image_file]` enforce numeric record IDs, basename-only
  `?file=` names, `https://zenodo.org` origin only (port `None`/`443`, no credentials), transfer timeouts (`60 s` socket
  / `3600 s` total), `<= 20 GiB` archive size, exact declared size and checksum matching, ZIP/TAR preflight
  (`<= 100,000` members, `<= 100 GiB` extracted, free disk space check, no duplicates, no path traversal, no
  symlinks/hardlinks/special files, `tarfile` `filter="data"` when `tarfile.data_filter` exists, else unfiltered
  extraction behind the preflight), archive-wide sorted class vocabularies, and Pillow header caps (`<= 256 MiB`,
  `<= 32,768` px/side, `<= 64,000,000` pixels).
- **Deterministic Provenance & Index Normalization**: The WILDS and Zenodo `RecordSource` classes implement `__len__`,
  `__getitem__` (rejecting `bool` indices), `get_record_metadata`, and canonical SHA-256 `source_digest()`;
  `ZenodoImageFolderRecordSource.source_digest()` hashes `kind`, dataset, record id, archive, checksum, split, and an
  N-entry `[example_id, label]` list.
- **SHIFT Archive Reads & Index Consistency**: `[shift.py:_build_archive]` rejects truncated archives (`ValueError`
  naming the path) and requires stored, unencrypted members named `<video>/<frame:08d>_<group>_<view>.<ext>` with a
  member for every labeled frame (frame 500 members are counted, never indexed); dependent JSON parts must match
  `det_2d.json` frames and label ids row by row. `[shift.py:_MemberReader]` holds one descriptor per archive per
  process, drops them on pickle, and checks each member's local header, name, and CRC-32; a forked child detects the PID
  change on first use (no fork hook), closes its inherited copies, and takes a fresh lock. Parts (including
  `metadata.arrow`) rebuild when the source size/mtime (or the `det_2d.json` fingerprint) changes. `provenance()` is
  `"verified"` with a digest over the selection, per-part content fingerprints, and `_DECODE_VERSION`, independent of
  the root path and of whether this run downloaded.

## Side Effects

- **Network I/O, Locking & Atomic Cache Extraction**: `[zenodo.py:_fetch_zenodo_record]`, `[zenodo.py:_download_file]`,
  `[zenodo.py:_extract_archive]`, and `[zenodo.py:_prepare_zenodo_archive]` issue HTTPS requests to `zenodo.org`,
  acquire `filelock.FileLock` locks under `<cache>/zenodo/<record_id>/locks/`, write temp files with `os.fsync` and
  atomic `os.replace`, extract into sibling temp directories and swap atomically, and log via `loguru.logger`.
- **Third-Party Dataset Downloads & Temporary Monkeypatch**: `[wilds.py:load_wilds_vision_splits]` lazily imports the
  optional `wilds` package and reads/downloads datasets into `xylax.core.sources.source_cache_dir(data_dir, "wilds")`;
  `[wilds.py:_wilds_fmow_datetime_compat]` temporarily wraps `pandas.to_datetime` around `'fmow'` dataset loading
  (retrying a call on a `timestamp`-named argument without an explicit `format` with `format="ISO8601"` after a "match
  format" `ValueError`) and restores it on exit.
- **Lazy Disk Decoding**: `__getitem__` on `WILDSVisionRecordSource` and `ZenodoImageFolderRecordSource` reads image
  files on demand during iteration.
- **SHIFT Downloads & Index Writes**: `[shift.py:_download]` (only with `download=True`) lazily imports
  `huggingface_hub`, checks free space, stages each missing file under `<root>/.xylax/downloads/` behind a `filelock`,
  verifies its SHA-256 against the Hub LFS oid, and moves it into place atomically (a mismatch deletes it).
  `[shift.py:_ensure_part]` writes index parts atomically under a `filelock`. With `download=False` (default), missing
  files raise one `FileNotFoundError` listing them (with Hub sizes when reachable within 5 s) and the `hf download`
  command.

## Verification

- Run:
  `uv run pytest tests/test_vision_zenodo_sources.py tests/test_vision_wilds_sources.py tests/test_vision_shift_source.py tests/test_dense_dataset_presets.py tests/test_domain_shift_datasets.py tests/test_import_firewall.py`
- Live (network, ~51 MB): `uv run pytest -o addopts= -m live_sources tests/sources/test_live_sources.py -k shift`
- Official Wild-Time index parity (only local WILDS `rgb_metadata.csv` required):
  `XYLAX_FMOW_ROOT=/data/fmow_v1.1 uv run pytest -o addopts= -m live_sources tests/test_domain_shift_datasets.py`
