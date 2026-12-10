# Golden tests

Golden tests compare `xylax` with pinned external reference implementations. They certify numerical compatibility that
ordinary shape and smoke tests cannot establish.

In v2.0, the certified acoustic frontend families run in pure JAX (`xylax.acoustic.device.frontends` and
`xylax.acoustic.device.compat`) with `precision=jax.lax.Precision.HIGHEST` on spectrum-by-mel and DCT matmuls to prevent
Ampere/TPU TF32 drift, and are verified against the pinned external-oracle `.npz`/`.json` fixtures and tolerances under
`tests/acoustic/golden/`. Vision Poisson seamless cloning runs in pure NumPy `np.float64`
(`xylax.vision.host.poisson.seamless_clone`) and is verified against pinned `opencv-python-headless`. Text and
multimodal tokenizers (`modernbert`, `clip_224`, `siglip2_224`, `biomedclip_224`) run via standalone Rust `tokenizers`
(`xylax.text.host.tokenizer`) and are verified bit-for-bit against pinned `transformers` and `open_clip` JSON fixtures
under `tests/text/golden/fixtures/`.

The certified frontend parameters are listed in [presets.md](presets.md#acoustic-frontend-contracts), and the modality
guides summarize what each suite covers ([vision.md §9](vision.md#9-golden-compatibility-and-contract-tests),
[acoustic.md §7](acoustic.md#7-golden-compatibility-tests)).

## Certification levels

- **Declared**: the intended external contract is documented, but no checked-in oracle proves it.
- **Frontend Golden**: a passing checked-in fixture proves waveform-to-feature compatibility for the named preset.
- **Logits Golden**: a passing checked-in fixture also proves converted checkpoint logits. This requires reviewed
  checkpoint and derived-output redistribution terms.

A preset must not advertise a level higher than its passing checked-in test. Frontend certification does not imply
checkpoint or logits compatibility.

## Fixture policy

Golden fixtures must satisfy all of these rules:

- The oracle is produced by a pinned external implementation, never by `xylax`.
- Inputs are deterministic synthetic waveforms, never copyrighted source audio. Most families read them from
  `tests/acoustic/golden/corpus.npz`. AST synthesizes its own two-tone 16 kHz waveform in `generate_ast_golden.py` and
  stores it in each fixture's `waveform` array.
- Each compressed fixture is at most 2 MiB, and the complete acoustic golden directory should remain below 5 MiB.
- Metadata records schema version, source repository and 40-character revision, source path, license, dependency
  versions, tensor layout, hashes, tolerances, and a numerical-tolerance rationale.
- Metadata contains no generation timestamp. Regenerating the waveform recipe must produce byte-identical arrays and
  metadata.
- A frontend or preset-hash semantic change requires external regeneration and recertification. Updating an oracle
  solely from changed `xylax` output is forbidden.

Each family README contains its regeneration command. When the shared waveform recipe intentionally changes, regenerate
the corpus first; AST does not use it:

```bash
uv run python tests/acoustic/golden/generate_corpus.py
```

## Acoustic certification index

| Family                | Frontend status | Logits status | External authority                                                                          |
| :-------------------- | :-------------- | :------------ | :------------------------------------------------------------------------------------------ |
| Whisper / BEATs       | Frontend Golden | Declared      | OpenAI Whisper mel assets / Torch STFT; Microsoft BEATs preprocessing with TorchAudio Kaldi |
| AST                   | Frontend Golden | Declared      | YuanGongND/ast + Torchaudio Kaldi fbank                                                     |
| EfficientAT / DyMN    | Frontend Golden | Declared      | fschmid56/EfficientAT `AugmentMelSTFT`                                                      |
| PaSST                 | Frontend Golden | Declared      | kkoutini/PaSST `AugmentMelSTFT`, evaluation without Patchout                                |
| CED Hugging Face      | Frontend Golden | Declared      | `mispeech/ced-base` `CedFeatureExtractor`                                                   |
| CED ONNX/Kaldi helper | Declared        | Declared      | Deferred because its non-centered frontend disagrees with the Hugging Face extractor        |
| PANNs Cnn14 16/32 kHz | Frontend Golden | Declared      | qiuqiangkong/audioset_tagging_cnn + TorchLibrosa                                            |

Logits remain Declared because this repository does not redistribute checkpoints or checkpoint-derived output fixtures.
The golden tests never download weights.

## Dependency isolation (`[golden]` vs. `[wilds]`)

Base `xylax`, `[vision]`, `[acoustic]`, `[text]`, and `[hf]` contain zero `tensorflow`, `torch`, or `torchcodec`
dependencies. External-oracle packages (`torch==2.10.0`, `torchaudio==2.10.0`, `torchlibrosa==0.1.0`,
`opencv-python-headless==5.0.0.93`) are isolated in the opt-in `[golden]` extra.

In `pyproject.toml`, `[tool.uv] conflicts` declares `[golden]` and `[wilds]` mutually exclusive so `[tool.uv.sources]`
can scope `pytorch-cpu` wheels exclusively to `[golden]` without affecting `[wilds]` or runtime installs. Downstream
`pip` users installing `xylax[golden]` should pass `--extra-index-url https://download.pytorch.org/whl/cpu` if CPU-only
PyTorch wheels are desired, because `pip` ignores `[tool.uv.sources]`.

## Running the suites

Default development and CI remain completely independent of `torch` and the golden stack:

```bash
uv run pytest
```

Install and run the optional 38-test golden suite, then restore the zero-`torch` development environment:

```bash
uv sync --extra golden --extra text
uv run pytest -o addopts= -m golden --junitxml=golden.xml
uv run python tests/acoustic/golden/check_report.py golden.xml --expected 38
uv sync
```

The report guard requires **exactly 38 tests and zero skips**:

- **27 acoustic golden tests**: 20 frontend tests across
  `tests/acoustic/test_golden_{ast,ced,efficientat,panns,passt}_frontend.py` and
  `tests/acoustic/test_encoder_inputs.py`, plus 7 fixture-policy tests in `tests/acoustic/test_golden_fixture_policy.py`
- **3 vision Poisson seamless cloning golden tests** (`tests/test_golden_poisson.py`)
- **8 text & multimodal tokenizer golden tests** (`tests/text/golden/test_tokenizer_golden.py`): 4 fixture-policy tests
  and 4 exact `int32`/`bool` token-ID parity tests across `modernbert` (`transformers.AutoTokenizer`), `clip_224`
  (`transformers.CLIPTokenizerFast`), `siglip2_224` (`transformers.AutoTokenizer` with `lowercase=True`), and
  `biomedclip_224` (`open_clip.tokenizer.HFTokenizer`). Regenerate fixtures in isolation without mutating `.devenv` via:

```bash
UV_CACHE_DIR=artifact-staging/uv-cache uv run --script \
    tests/text/golden/generate_tokenizer_golden.py
```

The GitLab `golden` job is manual because of dependency cost, but it is not allowed to fail and is required before PyPI
tag publication.

## Vision golden & contract suites

- `tests/test_golden_poisson.py` compares host `np.float64` `xylax.vision.host.poisson.seamless_clone` against the
  pinned `opencv-python-headless==5.0.0.93` `cv2.seamlessClone(NORMAL_CLONE)` on three deterministic synthetic image
  sizes (passing `mask.copy()` because OpenCV 5 mutates the mask array in-place). OpenCV solves in `float32` and `xylax`
  in `float64`, and both truncate toward zero, so the test allows at most 1 `uint8` level of difference on fewer than
  0.1% of pixels.
- Vision preset contracts live in `tests/test_vision_preset_contracts.py`, `tests/test_dense_dataset_presets.py` and
  `tests/test_segmentation_presets.py`. These cover config hashes, alias resolution, SSL outputs and dense target
  encodings; vision model logits are not certified.
- Deterministic v1.7.0-vs-v2.0 numerical parity (`float32` scale/norm, `float64` geometry & Welford stats, Pillow
  `center_crop`, dense replay/restoration, and `2.0.0` corruptions) is verified in the default non-golden suite by
  `tests/test_v1_numerical_parity.py` against `tests/fixtures/v1_7_reference.npz` with zero TensorFlow installed.
- Recorded dense outputs (semantic and panoptic geometry records, replay, target packing, restoration, and host and
  device batches) are pinned in the default suite by `tests/test_dense_numerical_parity.py` against
  `tests/fixtures/dense_v2_record_reference.npz`. The fixture was captured once from a fixed revision and is never
  regenerated from newer code; only the test's runner functions follow API changes.
