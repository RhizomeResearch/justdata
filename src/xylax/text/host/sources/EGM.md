# `xylax.text.host.sources`

## Overview

JAX-, SciPy-, TensorFlow-, and PyTorch-free local text release builders. Currently owns `from_uk_lex` for the
user-downloaded UK-LEX (Zenodo `6355465`) legal statute corpus layered directly over
`xylax.sources.from_manifest(..., in_memory="auto")`.

## Interface

- **Lazy Package Facade (`__init__.py`)**: PEP 562 lazy export wrapper via `xylax._lazy.bind_lazy_exports`.
- **UK-LEX Builder (`uk_lex.py`)**:
  - `[uk_lex.py:UKLexSplit]` (`Literal["train", "val", "test", "all"]`), `[uk_lex.py:UKLexSubset]`
    (`Literal["uk_lex69", "uk_lex18"]`), `[uk_lex.py:UK_LEX_18_LABELS]`, and `[uk_lex.py:UK_LEX_69_LABELS]`.
  - `[uk_lex.py:from_uk_lex]`
    `(root, *, split="train", subset="uk_lex69", years=None, allow_symlinks=False) -> RecordSource`: searches
    `(root, root / "uklex_v2.0", root / "uklex_v1.0")` under `PathGuard`, delegates JSONL scanning, lazy byte-offset
    storage (`in_memory="auto"`), `data_type` split filtering (`split=None` when `split == "all"`), and canonical
    69/18-class `class_to_index` mapping to `xylax.sources.from_manifest`, wraps in `[uk_lex.py:_UKLexRecordSource]`,
    and optionally filters by sorted unique `years` via
    `xylax.core.filters.filter_by_metadata(year_in=sorted_years).select_with_digest(...)` +
    `xylax.core.engine.IndexedRecordSource`.
  - `[uk_lex.py:_UKLexRecordSource]` implements `RecordSource` and `ColumnarMetadataSource`: stores a compact 3-column
    Arrow metadata table (`example_id`, `year: int64`, `data_type`), exposes a lazy per-process tuple cache cleared in
    `__getstate__` for O(1) `get_record_metadata(idx)`, joins trimmed non-empty `title`/`body` via `"\n\n"` in
    `__getitem__`, and implements `record_keys()`, `child_sources()`, `describe_source()`, `provenance()`, and
    `release_handles()`.

## Invariants

- **Strict Import Firewall & Zero `grain` Import**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`,
  or `grain` imports (`from_uk_lex(..., years=...)` imports `IndexedRecordSource` from `xylax.core.engine`, which keeps
  `grain` lazy).
- **Local-Only Release & Path Safety**: Never downloads from Zenodo; points `split="dev"` callers to `split="val"`
  (matching Zenodo `6355465`'s `data_type="val"`); fails closed on missing files (`FileNotFoundError`), duplicate files
  across search directories (`ValueError`), symlinks when `allow_symlinks=False`, missing/empty `id`, non-integer
  `year`, or blank `title` + `body`.
- **Zero Raw Prose in Metadata**: `metadata_column_paths()` exposes only `dataset`, `split`, `example_id`, `year`, and
  `data_type`, keeping statute text out of `metadata.arrow` and `MetadataSidecar` while keeping worker pickle size
  constant with respect to document length under lazy JSONL storage.

## Side Effects

- `from_uk_lex` performs read-only local filesystem reads and retains open lazy JSONL file descriptors only after reads
  until `release_handles()` / `close()`.

## Verification

- Run: `uv run pytest tests/text/test_uk_lex_source.py tests/test_import_firewall.py`
