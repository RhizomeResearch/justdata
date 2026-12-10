# `xylax.multimodal.host`

## Overview

JAX-, SciPy-, TensorFlow-, and PyTorch-free CPU host facade for `xylax.multimodal`, re-exporting local multimodal
release builders from `./sources/EGM.md` lazily via PEP 562.

## Interface

- **Lazy Package Facade (`__init__.py`)**: PEP 562 lazy export wrapper via `xylax._lazy.bind_lazy_exports` exposing the
  `sources` submodule lazily alongside `MM_IMDB_23_GENRES`, `MMImdbVersion`, and `from_mm_imdb` from `./sources/`.
- **Subdirectories**:
  - `./sources/EGM.md`: Local `MM-IMDb` 1.0 & 2.0 release builder (`from_mm_imdb`).

## Invariants

- **Strict Host Firewall**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`, or `grain` imports
  (`TID251`); importing `xylax.multimodal.host` imports no native media or tokenizer backends.

## Side Effects

- None on import; accessing exported builders lazily imports `./sources/mm_imdb.py`.

## Verification

- Run: `uv run pytest tests/multimodal/ tests/test_import_firewall.py`
