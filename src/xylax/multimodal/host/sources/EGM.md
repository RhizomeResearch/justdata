# `xylax.multimodal.host.sources`

## Overview

JAX-, SciPy-, TensorFlow-, and PyTorch-free local multimodal release builders. Currently owns `from_mm_imdb` supporting
extracted MM-IMDb 1.0 and 2.0 (IDKG) directories without eager image decoding or putting plot prose into metadata.

## Interface

- **Lazy Package Facade (`__init__.py`)**: PEP 562 lazy export wrapper via `xylax._lazy.bind_lazy_exports`.
- **MM-IMDb Builder (`mm_imdb.py`)**:
  - `[mm_imdb.py:MMImdbVersion]` (`Literal["auto", "1.0", "2.0"]`) and canonical sorted 23-genre tuple
    `[mm_imdb.py:MM_IMDB_23_GENRES]`; reuses `TrainValTestSplit` from `xylax.sources._types`.
  - `[mm_imdb.py:from_mm_imdb]` `(root, *, split="train", version="auto", allow_symlinks=False) -> TabularRecordSource`:
    detects 1.0 (`split.json` + `<id>.json` / `<id>.jpeg` under `root` or `root/dataset/`) vs. 2.0 (`imdbtrain.txt`,
    `imdbdev.txt` for `split="val"`, `imdbtest.txt` under `root` or `root/processor/` + `<id>.json` / `<id>.jpg` with
    `.jpeg` fallback under `root`, `root/dataset/`, or `root/imdb/`), emits `"image"` (lazy path column), `"text"`
    (`list[str]` of stripped non-empty plot summaries), `"label"` (`list<int64>` sorted deduplicated indices into
    `MM_IMDB_23_GENRES`), `example_id` = `imdb_id`, optional integer `year`, and explicit scalar
    `metadata_columns=("year", "imdb_id")`.

## Invariants

- **Strict Import Firewall**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`, or `grain` imports.
- **Fail-Closed Layout & Data Validation**: Points `split="dev"` callers to `split="val"`; rejects ambiguous 1.0+2.0
  roots under `version="auto"`, `split.json` containing both `"dev"` and `"val"`, IDs with `/`, `\`, `..`, or `\x00`,
  symlinks when `allow_symlinks=False` (`PathGuard`), missing JSON/poster files (`FileNotFoundError`), zero remaining
  canonical genres, empty/non-string plots, and `bool` `year` values (unparseable non-bool `year` -> `None`).
- **Lazy Images & Clean Metadata**: Poster JPEGs are never decoded at index time, and plot text is excluded from
  `metadata.arrow`.

## Side Effects

- `from_mm_imdb` performs read-only local filesystem reads across the split index and `<id>.json` metadata files.

## Verification

- Run: `uv run pytest tests/multimodal/test_mm_imdb_and_benchmarks.py tests/test_import_firewall.py`
