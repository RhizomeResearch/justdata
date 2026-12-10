# `xylax.text.host`

## Overview

JAX-, SciPy-, TensorFlow-, and PyTorch-free CPU host layer for `xylax.text`. Owns main-process tokenizer resolution and
validation (`tokenizer.py`), per-PID immutable Rust `Tokenizer` caching, deterministic and stochastic host text
transforms (`transforms.py`), and local text release builders (`./sources/EGM.md`).

## Interface

- **Lazy Package Facade (`__init__.py`)**: PEP 562 lazy export wrapper via `xylax._lazy.bind_lazy_exports` exposing the
  `sources`, `tokenizer`, and `transforms` submodules lazily alongside 14 re-exported symbols; importing
  `xylax.text.host` loads zero native tokenizer or HTTP libraries.
- **Main-Process Resolver & Per-PID Cache (`tokenizer.py`)**:
  - Untrusted-input byte caps `[tokenizer.py:MAX_TOKENIZER_BYTES]` (`128 MiB`) and
    `[tokenizer.py:MAX_TOKENIZER_CONFIG_BYTES]` (`1 MiB`).
  - Private frozen, picklable `[tokenizer.py:_ResolvedTokenizerRuntime]` carrying
    `(local_path, expected_sha256, provenance, pad_token_id, lowercase, add_special_tokens, prefix_ids, suffix_ids, prefix_type_ids, suffix_type_ids)`
    via `ResolvedArtifacts.runtime["tokenizer"]`.
  - `[tokenizer.py:resolve_tokenizer]` resolves `"pretokenized"`, local `"file"`, and Hugging Face `"hf"` configs into
    `source_cache_dir(data_dir, "tokenizers")`, loads optional companion `tokenizer_config.json` only when basename is
    `"tokenizer.json"`, strips baked-in truncation/padding, verifies `0 <= pad_token_id < vocab_size`, runs the 3-probe
    non-empty affine framing check + bidirectional `add_bos_token`/`add_eos_token` reconciliation (or pair-mode probe
    for `text_pair=True`), and emits path-free `ResolvedArtifacts.provenance["tokenizer"]`.
  - `[tokenizer.py:load_cached_tokenizer]` loads and verifies SHA-256 on bounded buffer bytes (`Tokenizer.from_buffer`)
    into a module-level per-PID immutable cache keyed by `(pid, expected_sha256, max_length_or_none, strategy_or_none)`
    (lock-free `.get()` on warm PID hits, `threading.Lock` on PID reset / cache miss).
- **Host Text Transforms (`transforms.py`)**:
  - Untrusted-input caps `[transforms.py:MAX_TEXT_BYTES]` (`4 MiB`) and `[transforms.py:MAX_TEXT_ITEMS]` (`64`).
  - Shared helpers `[transforms.py:_extract_and_validate_strings]` and pure-NumPy `[transforms.py:_slice_frame_and_pad]`
    (`head_len = floor(budget * head_ratio)`, `tail_len == 0` guard, single pre-allocated `int32[L]` + `bool[L]`
    buffers).
  - Four frozen, picklable `HostTransform` ops with path-free `to_dict()`:
    - `[transforms.py:TokenizeAndPackTextOp]` (`is_stochastic=False`): Path A deterministic single-text (bare encode +
      `_slice_frame_and_pad`) and `text_pair` (`longest_first`) encoding.
    - `[transforms.py:TokenizeUnwindowedTextOp]` (`is_stochastic=False`): Path B numeric-only preprocess emitting
      `(_flat_token_ids, _token_offsets)` via `encode_batch_fast` for `random_train_first_eval` or `_token_ids` for
      `random_window`.
    - `[transforms.py:PackPretokenizedTextOp]` (`is_stochastic=False`): zero-dependency integer ID validation
      (`0 <= id <= 2**31 - 1`, bool rejection, empty `[]` allowed, uniform rejection of pre-padded `attention_mask`
      containing `False`/`0`) for both Path A and Path B (`unwindowed=True`).
    - `[transforms.py:SampleWindowAndFrameOp]` (`is_stochastic=True`): pure-NumPy Path B host augment selecting a
      multi-text candidate (`rng.integers(0, M)`) and/or window (`head`, `head_tail`, `random_window` skipping RNG when
      `len <= budget`), framing via `_slice_frame_and_pad`, and popping internal scratch keys.
- **Subdirectories**:
  - `./sources/EGM.md`: Local `UK-LEX` release builder (`from_uk_lex`).

## Invariants

- **Strict Host Firewall & Deferred Rayon Init**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`, or
  `grain` imports (`TID251`). All `tokenizers` and `huggingface_hub` imports stay strictly function-local inside
  `tokenizer.py` (`os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")` before import) so unpickling ops inside
  Grain workers never initializes Rayon before `_WorkerInitFn` clamps `RAYON_NUM_THREADS=1`.
- **Air-Gapped Pinned HF Cache & Strict Error Translation**: For pinned 40-hex SHAs whose `tokenizer.json` is cached
  locally, optional `tokenizer_config.json` is probed via `try_to_load_from_cache` / `local_files_only=True` (zero
  network calls). On online fetches, `LocalEntryNotFoundError` is caught ahead of `EntryNotFoundError` so transient
  network errors are never misreported as 404; HTTP `401`/`403`/gated raises `PermissionError` naming `HF_TOKEN`, and
  404 on `tokenizer.json` raises `FileNotFoundError` pointing to `wrap` + `pretokenized`.
- **Picklability & Tamper Detection**: Rust `Tokenizer` instances live only in the module-level dict, never on op
  instances, so `fn(0)` never attaches unpicklable state prior to worker spawn. Every cache miss verifies
  `sha256(raw) == expected_sha256` before constructing `Tokenizer.from_buffer(raw)`.
- **Privacy & Caps**: Input validation logs byte counts and item counts, never raw document prose.

## Side Effects

- `resolve_tokenizer` reads local files and (for `"hf"` cache misses) writes downloaded tokenizer files under
  `<data_dir>/tokenizers`.
- `load_cached_tokenizer` mutates the module-level `_TOKENIZER_CACHE` dict (reset per PID) and reads verified local
  tokenizer files.

## Verification

- Run:
  `uv run pytest tests/text/test_text_specs_and_presets.py tests/text/test_text_tokenizer_provenance.py tests/test_import_firewall.py`
