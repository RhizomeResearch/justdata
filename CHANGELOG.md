# Changelog

## 2.0.0 — 2026-11-28

This breaking major release replaces the TensorFlow, `tf.data`, `torch`, and `torchcodec` runtime stack with a **Google
Grain + NumPy host layer** and a **pure-JAX device layer** across core, vision, and acoustic pipelines. All 47 built-in
presets (plus 5 explicit vision aliases), dense recorded-geometry segmentation and panoptic pipelines, vision and audio
corruptions, DCASE 2025 split-safety guards, offline inventory admission, stage-typed caching, committed-batch replay,
and all 26 external-oracle golden tests are preserved on the zero-TensorFlow runtime.

See [the v2.0 migration guide](docs/migration_v2.md) for a complete API-by-API upgrade map.

### Breaking Changes

- **New public loading API (`PipelineBundle`, `LoaderOptions`, `TopologySpec`):** `justdata.load`,
  `justdata.load_inventory`, and `justdata.load_replay_epoch` replace `load_ds`, `fetch_ds`, and `return_raw_ds=True` /
  `finalize_epoch`. All loaders take `(source, spec, *, split=None, loader_options, ...)`: `split` is keyword-only,
  required for catalog URI strings, and must be `None` for `RecordSource` objects (mixed URI/`RecordSource` sequences
  raise `ValueError`); `load_replay_epoch`, `create_minic_datasets`, `create_audio_corruption_datasets`,
  `load_bucketed_eval`, and `justdata.create_corruption_datasets(modality, source, spec, *, split=None, ...)` follow the
  same order. Callers construct an immutable `PipelineBundle` holding zero OS resources and consume context-managed
  iterators via `bundle.iter_host()`, `bundle.iter_device()`, or `bundle.iter_ready()`, or fuse pure
  `bundle.device_transform(batch, bundle.run_key)` inside `@eqx.filter_jit` / `jax.jit` training steps. `LoaderOptions`
  is now the single owner of runtime execution parameters (`global_batch_size` required, `mode`, `seed`, `view`,
  `num_workers`, `drop_remainder`, `mixing_scope`, `metadata_mode`).
- **Declarative frozen `PipelineSpec` presets:** Vision and acoustic recipes are frozen `_SerializableConfig`
  `PipelineSpec` subclasses (`VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionSegmentationSpec`,
  `VisionPanopticSpec`, `AudioPreset`) registered in `PRESET_REGISTRY` with 5 explicit exact-key vision aliases
  (`cifar10`, `imagenet`, `imagenette`, `stanford_dogs`, `zenodo`). Construct and customize presets with
  `Spec.from_preset(...).replace(...)` instead of `get_pipeline(..., overrides=...)` or `smart_merge`. v2 preset hashes
  use `spec.preset_hash()` with the `"justdata.preset.v2:"` SHA-256 namespace.
- **Schema and inventory contract updates:** `ArraySpec` and `BatchSchema` replace `tf.TensorSpec` in
  `admit_inventory(..., output_signature=...)` and `PipelineBundle.{host_schema,device_schema}`. `InventoryFilter` now
  takes `(name, version, predicate)` instead of `(transformation_id, predicate)`. `InventorySource.adapter` accepts a
  callable or `None` only.
- **Explicit pre-index filtering only:** Post-index dynamic `filter_fn` is removed across all topologies. Load-time
  filtering uses serializable `MetadataFilter` (`filter_by_metadata`, `groupby_metadata`) via `pre_filter=` on `load`
  and `load_replay_epoch`, while admitted inventories enforce admission-time `InventoryFilter` and forbid post-admission
  `pre_filter` (`load_inventory` omits `pre_filter`; `load` and `load_replay_epoch` raise `ValueError`).
- **Vision API updates:** `EvalViewConfig` inherits `image_size` from `VisionClassificationSpec` (and uses `resize_size`
  or `val_resize_size`). Dense evaluation batches onto a static patch-aligned `eval_canvas` (with opt-in
  `justdata.vision.load_bucketed_eval` for multi-aspect datasets) and retrieves original-resolution ground truth on host
  via `justdata.vision.host.geometry.read_original_mask`. All vision corruption descriptors bump to version `2.0.0`.
- **Acoustic API updates:** `AudioPreprocessConfig.resampler` is restricted to `Literal["soxr", "identity"] = "soxr"`
  across all 27 acoustic presets. `MelConfig.filterbank_impl` replaces `"librosa"` with `"slaney"` (updating
  `panns_frontend()`). `justdata.acoustic.stats.compute_feature_stats` now accepts a single-host eval-mode
  `PipelineBundle`, validates DCASE split safety, and defaults `feature_key="features"` (was `"inputs"`) and
  `cutpoint="device_frontend"`. AST presets compile directly through `AudioPreset` without a separate `ast_pipeline`.
  `justdata.acoustic.corruptions` replaces the old `corruptions/` subpackage for `create_audio_corruption_datasets`.
- **Versioned v2 storage, cache, config, and replay schemas:** Persisted snapshots (`justdata.inventory.v2`), eager
  stage-typed caches (`justdata.cache.v2`), executed configs (`schema_version=2`), and replay cursors
  (`justdata.replay.v2`) use uncompressed Arrow IPC (`metadata.arrow` + `records.arrow` + `manifest.json`). Opening
  legacy v1 artifacts (`records.tfrecord`, `justdata.inventory.v1`, `justdata.cache.v1`, `justdata.replay.v1`) fails
  fast with `"unsupported_v1_format"`.
- **Stricter acoustic configuration validation:** The following configurations now raise instead of being silently
  ignored, truncated, or overridden:
  - `LabelTransformConfig` raises `ValueError` when `num_frames`, `frame_hop_seconds`, `hop_length`, or `sample_rate` is
    set. No transform read them, so a v1.7.0 event-rasterization config validated and was silently ignored;
    `event_frames` labels must arrive as dense `[T_frames, C]` arrays.
  - `CodecSimulationConfig`, `CodecSimulation`, and `codec_simulation` no longer accept `bitrate`, which no codec read;
    passing it to either constructor, `CodecSimulationConfig.from_dict`, or `codec_simulation` now raises `TypeError`
    instead of producing the same output as `bitrate=None`.
  - `AudioPreset` raises `ValueError` for a non-empty `eval_views`, which no pipeline reads; configure evaluation views
    with `segment.eval_mode="multi_crop"` and `segment.num_views`. Built-in preset hashes are unchanged.
  - `MelConfig` requires `mel_scale` and `mel_norm` to match `filterbank_impl`: `"slaney"` needs `"slaney"`/`"slaney"`,
    `"htk"` needs `mel_scale="htk"`, and `"kaldi_compatible"`, `"torchaudio"`, and `"efficientat_kaldi"` need
    `mel_scale="htk"` with `mel_norm="none"`.
  - `FrontendConfig` raises `ValueError` when `mel.f_max` exceeds `stft.sample_rate / 2`, and the `ast_kaldi_fbank`
    frontend rejects an `f_max` above Nyquist.
  - `FeatureNormConfig.mean` and `std` accept only numeric tuples or `None`; string path references raise `ValueError`.
  - `RIRConvolutionConfig` raises `ValueError` for any `rir_dataset`, which is not implemented; pass an explicit `rir`
    array to `RIRConvolution`.
  - Acoustic `max_samples` must be a positive `int` no greater than the 67,108,864-sample decode budget; it may only
    lower the budget, and any other value raises `ValueError`.
  - `soxr` resampling validates `quality` against `ResampleQuality` and raises `ValueError` for any other value.
  - The waveform-augmentation `from_config` constructors raise `ValueError` for mapping keys they do not accept instead
    of dropping them.
  - `AudioPreprocessConfig` raises `ValueError` when `cache_after_resample` is not `True`. No pipeline read it (caching
    is configured with `CachePolicy`), so a v1.7.0 `cache_after_resample=False` validated and was silently ignored; the
    field remains only so preset hashes stay stable.
- **Catalog-only URIs and Python source builders:** URIs name catalog datasets only: `hf:<repo>` (one backend for vision
  and audio; only `?config=` and `?revision=` options), `tfds:<name>`, `zenodo:`, `wilds:`, and `dcase2025:` /
  `dcase2025_task1`. `hf_audio:`, `local_audio:`, and Hugging Face column query options (`?image_column=`, ...) are
  removed without shims; build local, in-memory, or renamed-column sources with `justdata.sources` (for example
  `from_hf("uoft-cs/cifar10", split="test", columns={"image": "img"})` or `from_manifest(..., class_to_index=...)`).
  Hugging Face downloads move to `<data_dir>/hf`. Sources emit undecoded payloads: vision segmentation and panoptic
  specs decode mask paths in `HostStage.preprocess`, mask decoders return 2-D `[H, W]` arrays (default
  `mask_dtype="auto"`), `normalize_rgb_array` rejects NaN, Inf, and out-of-`[0, 255]` floats, and
  `dense_views_from_files` returns `(TabularRecordSource, DecodeAndDenseGeometryTransform)`. Acoustic
  `PreprocessWaveformTransform` decodes only the `[start_time, end_time]` window via `AudioDecoder.decode_window`, and
  string labels need `class_to_index`. Built-in specs drop unconsumed top-level source keys via `SelectInputKeys`;
  built-in preset hashes are unchanged.
- **Explicit DCASE URI forms:** `dcase2025_task1:<path>` names raise `ValueError`; use `dcase2025:<path>` for a manifest
  path or `dcase2025_task1` with `data_dir`. A bare `dcase2025:` without `data_dir` also raises `ValueError`.
- **Non-recorded `patch_align` segmentation eval uses one static canvas:**
  `VisionSegmentationSpec(recorded_geometry=False, patch_align=True)` and `PairedSegmentationEvalTransform` with
  `eval_canvas=None` pad every frame onto the square of side `image_size` rounded up to `patch_size` (frames whose
  short-side resize overflows it shrink to fit) instead of each frame's own patch multiple, so the bundle declares a
  static `host_schema`, batches mixed aspect ratios, and compiles `DeviceStage` once. Pass an explicit `eval_canvas` or
  use `justdata.vision.load_bucketed_eval` to keep the short side at `image_size` on non-square frames.

### Removed

- Removed `tensorflow`, `tensorflow-datasets`, `torch`, `torchcodec`, and `librosa` from base `justdata`, `[vision]`,
  `[acoustic]`, and `[hf]` runtime dependencies.
- Removed the `justdata.audio` v1 compatibility alias for `justdata.acoustic`.
- Removed `load_ds`, `fetch_ds`, `get_pipeline`, `smart_merge`, `configure_tensorflow_cpu`, `make_stats_iterator`,
  `ast_pipeline`, `justdata.core.adapters`, `justdata.core.presets`, `justdata.core.loader`, post-index `filter_fn`, v1
  in-graph lazy cache materialization, and the unused `justdata.vision.tasks.depth` stub.
- Removed the v1 function registries and pipeline factories: `register_pipeline` / `get_pipeline_for_dataset` /
  `DataPipeline`, `register_preset` / `get_resolved_preset` / `merge_with_presets`, `register_dataset` /
  `get_dataset_info`, `register_default_source_loader`, the `register_audio_*` / `get_audio_*` / `has_audio_*` /
  `list_audio_*` component registries (corruptions excepted), `justdata.vision.augmentations`
  (`register_augment_strategy`, `register_crop_strategy`), `justdata.vision.pipelines.default_*_pipeline`, and the
  `justdata.vision.tasks` package. Presets and datasets register through `PRESET_REGISTRY` and `DATASET_REGISTRY`; see
  the migration guide's API map.
- `compute_epoch_cardinality` no longer accepts `num_repeats`. Repeated Augmentation keeps the `N`-slot epoch, so the
  keyword never changed the count; drop it from calls, which now raise `TypeError`.
- `TrivialAugmentConfig.resolved_translate_const` is removed. The host `TrivialAugment` op resolves
  `translate_const=None` per image.
- `justdata.vision.minic.__all__` no longer exports the private `_LEGACY_MINIC_VERSIONS`.
- Removed the `hf_audio:` and `local_audio:` URI loaders, the per-modality Hugging Face loaders
  (`load_huggingface_vision_splits`, `load_huggingface_audio_splits`; `hf:` now resolves through `from_hf`), the
  pre-release `justdata.vision.host.sources.{files,hf,tfds}` (`FilePairRecordSource`, ...) and
  `justdata.acoustic.host.sources.{hf,local,_manifests}` modules, `NormalizeVisionRecord`, and the modality re-exports
  of `source_cache_dir` (use `justdata.core.sources.source_cache_dir`). Resolving a removed prefix raises `ValueError`
  pointing at `hf:` and the `justdata.sources` builders.

### Added

- **Acyclic host/device architecture & import firewall:** Separated JAX- and SciPy-free host packages (`justdata.core`,
  `justdata.vision.host`, `justdata.acoustic.host`) from pure-JAX device packages (`justdata.jax`,
  `justdata.vision.device`, `justdata.acoustic.device`), enforced via Ruff `TID251`, subprocess isolation tests, and
  spawned Grain worker guards (including `grain._src.core.tree_lib` CPU-platform locking and per-thread
  BLAS/OpenMP/PyArrow/OpenCV threadpool clamping).
- **Grain random-access host engine (`justdata.core.engine`):** Stateless Feistel index shuffling, block-interleaved
  global-batch sharding with pre-stride sentinel `-1` tail padding, Repeated Augmentation (`num_repeats`), record-
  addressed `PCG64` host RNG, selective `SharedMemoryArray` IPC (`>= 64 KiB` leaves), Linux `/dev/shm` preflight checks,
  structured `HostWorkerError` attribution, and buffered main-process `MetadataSidecar` flushing.
- **Pure-JAX device runtime (`justdata.jax`):** Ordered `DeviceStage` of typed `DeviceOp`s, double-buffered async H2D
  `DevicePrefetcher` with per-leaf `NamedSharding` and rank-0 scalar replication, coordinate-folded Threefry PRNG,
  `topology_from_jax` (1D DDP and 2D `(dp, mp)` meshes), `justdata.jax.etl` batched JIT driver, and zero-collective
  GSPMD `[D, B_local]` `padding_mask`-aware batch mixing via fixed-step log-space Marsaglia-Tsang `sample_beta`.
- **Vision host/device stack:** Shared Pillow `uint8` decode with 256 MiB / 32,768 px / 64M-pixel header guards across
  all vision sources, forced `Image(decode=False)` on Hugging Face sources, worker-isolated `wilds:` sources, permanent
  host CPU Pillow `RandAugment`/`TrivialAugment`/`TrivialAugmentWide` (`justdata.vision.host.auto_augment`), pure-JAX
  photometrics and DINOv2 9×9 separable `GaussianBlur`, compact `int16` `target_index_map` with late device
  `ExpandTargetIndexMapOp`, OpenCV `restore_dense_scores` / `restore_dense_predictions`, `load_bucketed_eval`,
  `load_dense_from_files`, `read_original_mask`, and pure-NumPy `np.float64` FFT DST-I Poisson cloning.
- **Torch-free acoustic host/device stack:** `AudioDecoder` (`soundfile` + optional `[acoustic-ffmpeg]` `av` with 256
  MiB / 67,108,864-sample decode budgets), forced `Audio(decode=False)` on Hugging Face sources, direct `soxr`
  resampling, `WAVEFORM_LENGTH` schema key, AST static buffer sizing with masked DC removal and `valid_frames`
  zero-masking, pure-JAX `jax.lax.Precision.HIGHEST` frontends (STFT, Mel, LogMel, MFCC, PCEN, Kaldi fbank, AST,
  EfficientAT/DyMN, PaSST, CED, PANNs), pre-STFT `WavMix`, `SpecAugment`, `Patchout`, and pure-NumPy
  waveform/spectrogram corruptions.
- **Auto-gated stage-typed `CachePolicy` v2 & `ReplayState` v2:** Eager canonical Arrow IPC caching across
  `"host_preprocessed"`, `"host_ready"`, and `"device_frontend"` cutpoints with narrow upstream-only fingerprints, and
  $O(1)$ committed-batch `ReplayState` v2 resume across built-in sources.
- **Strict static typing and isolated extras:** Removed `replace-imports-with-any = ["tensorflow.**"]` so
  `ty check src/` passes cleanly across the entire codebase, and isolated `[golden]` vs. `[wilds]` via
  `[tool.uv] conflicts` with `pytorch-cpu` scoped exclusively to `[golden]`.
- **Modality-neutral `justdata.sources` builders:** A lazy, JAX/torch/TensorFlow-free package (no new default
  dependencies; the base `pyarrow` pin is now `pyarrow>=18.0.0`) with `from_folder`, `from_manifest` (CSV/TSV/JSONL),
  `from_records`, `from_columns`, `from_arrow_table`, `from_arrow` (sharded uncompressed Arrow IPC), `from_hf` (`[hf]`),
  `from_tfds` (`[tfds]`, `array-record>=0.9.0` on non-Windows), `wrap` (Python sequences, Grain
  `RandomAccessDataSource`s, and PyTorch map-style datasets by duck typing; sources referencing `torch` fail closed with
  `num_workers > 0`), and `project` / `SchemaProjection` (`columns` renames, `class_to_index`, `drop_unmapped`). Sources
  report `SourceProvenance` (`verified`, `user_fingerprint`, or `unverified`); `CachePolicy` and `load_replay_epoch`
  reject `unverified` sources. `ExecutedConfig["source"]` records provenance, `source_digest`, and descriptors, and
  `PipelineBundle.describe()` prints a `[Source]` section. Custom URI loaders can parse query options with the new
  `justdata.core.sources.split_uri_options(uri, prefix, *, allowed)` helper. See [the sources guide](docs/sources.md)
  and the new `examples/vision/imagenet_class_folder.py`, `examples/vision/custom_arrow_parquet_and_wrap.py`, and
  `examples/acoustic/esc50_and_speech_commands.py`.
- `justdata.acoustic.configs.__all__` now lists every acoustic `Literal` alias the module declares.
- `ArraySpec` accepts the device-only `bfloat16` dtype. `PipelinePlan` raises `ValueError` for a `bfloat16` leaf in
  `host_schema`, and Arrow IPC caches cannot store it.
- **`[tfds-audio]` extra for TFDS `Audio` datasets:** TFDS restores `Audio` features only with TensorFlow, so
  `from_tfds` and `tfds:` need `justdata[tfds-audio]` for datasets that have them and otherwise raise `ImportError`
  naming the extra. It installs the CPU-only `tensorflow-cpu` on x86_64 Linux and `tensorflow` on arm64 Linux and
  Apple-silicon macOS. TensorFlow is imported only in the process that calls `from_tfds`, with GPUs and TPUs hidden from
  it; records are read through `array_record` with stand-in features, so no TensorFlow op runs and Grain workers never
  import it. Image-only and tensor datasets need only `[tfds]`, which requires `tensorflow-datasets>=4.9.10` (the first
  release that restores datasets under protobuf 7).
- **Unlabeled classification (`VisionClassificationSpec(labeled=False)`):** Runs a classification preset's preprocessing
  over images without labels, for example to extract embeddings or make pseudo-labels. The spec requires only `image` or
  `path`, strips a source's `label`, declares no `label` schema leaf, and ignores the label options; `compile()` raises
  `ValueError` when Mixup or CutMix would be active. The new field changes the `preset_hash()` of every built-in
  `VisionClassificationSpec` preset.

### Changed

Behavior refined on `main` before the 2.0.0 tag; "previously" refers to earlier 2.0 development builds, not to v1.7.0.

- `MetadataFilter` rejects non-empty `children` combined with `predicate` or `criteria` with `ValueError`; such a filter
  previously matched and serialized as its children alone, silently dropping the predicate or criteria. Compose filters
  with `&`.
- The acoustic device schema follows the device builder's Patchout spec extraction: Patchout nested under
  `train_augment["spectrogram"]` (or duck-typed `spectrogram_augmentations`) reports `None` time and frequency
  dimensions, the channel dimension of `btfc` is kept, and `unstructured > 0` (or `n_patches > 0`) reports the token
  shape `[N]` / `[N, C]` instead of the spectrogram rank.
- **Spectrogram-domain corruptions check feature rank up front:**
  `create_audio_corruption_datasets(..., corruption_domain="spectrogram")` (before it materializes the base cache) and
  `CorruptedSpectrogramSpec.compile` raise `ValueError` when an operator cannot accept the per-example rank of the
  corrupted feature field (or the field is missing), instead of failing per record during iteration.
  `register_audio_corruption` gains `max_input_rank: int | None = 2`, read back by the new `corruption_max_input_rank`;
  operators registered without it are treated as `[T]`/`[T, C]`-only.
- Corruption descriptor, `CompositeDescriptor`, and corruption stack identities, the dense-loader `record_seeds_sha256`
  digest, and the acoustic frontend op hashes encode through `canonical_config_json`. Built-in identities are unchanged;
  a custom descriptor or frontend mapping with a non-finite value now raises `ValueError` when its identity or hash is
  computed instead of encoding `NaN` / `Infinity`, and a custom descriptor with non-ASCII strings gets a new identity
  because they are no longer `\uXXXX`-escaped.
- **`hf:` accepts label-free splits:** Hugging Face sources no longer require a label column, so DINOv2,
  `VisionClassificationSpec(labeled=False)`, and other label-free specs run over image-only Hugging Face datasets.
  `load()` raises `ValueError` before spawning workers when a source cannot emit a key the spec requires (such as
  `image` or `path`, plus `label` for a labeled classification spec), naming the
  `justdata.sources.project(source, columns=...)` fix, instead of failing at the first device batch.
- **`num_workers=0` alone runs synchronously:** `PipelineBundle.iter_device()` / `iter_ready()` take
  `prefetch: int | None = None`, resolving to `0` when `LoaderOptions.num_workers == 0` and to `2` otherwise, so
  `RecordSource` and `HostTransform` code runs on the consumer thread without passing `prefetch=0`. Callers that relied
  on the default H2D overlap at `num_workers=0` (for example `examples/vision/lars_local_inventory.py` and
  `examples/vision/semantic_targets.py`) now iterate synchronously; pass an explicit `prefetch=2` to keep it.
- **`view_id` always comes from the plan:** Under `metadata_mode="numeric_only"`, a numeric `view_id` in record metadata
  replaced the static `PipelinePlan.view_descriptors` id when no `MetadataSidecar` was attached, while the sidecar
  rejected the same key. Under `"numeric_only"`, record metadata carrying `view_id` now raises `ValueError` with or
  without a sidecar, naming the offending record.
- `collect_backend_versions` always records `grain`, `jax`, and `pyarrow`, raising `PackageNotFoundError` when one is
  not installed instead of omitting it, and raises `ValueError` when an `extra` key (such as one returned by
  `PipelineSpec.backend_versions()`) reports a different version than the core key it names; such a key previously
  overrode the core version silently. An `extra` entry equal to the core version is accepted.
- `VisionClassificationSpec` and `build_classification_device_stage` raise `ValueError` for a `color_jitter` config when
  `augment_type` is not `"color_jitter"`. Only that augment type adds `ColorJitterOp`, so the config was previously
  accepted and silently ignored (for example under the default `"rand_augment"`).
- `build_segmentation_device_stage(recorded_geometry=False)` raises `ValueError` for `photometric` or `color_jitter`,
  passed as keywords or through the spec. Previously `photometric` was silently dropped and `color_jitter` was applied.
- `build_dinov2_device_stage` raises `ValueError` when `global_blur_probs` or `global_solarize_probs` passed as keywords
  does not have exactly `n_global_crops` entries, including a length-1 tuple, as `VisionDINOv2Spec.validate()` already
  required for specs.
- Train-mode `build_dinov2_device_stage` scales a carried `local_crops` leaf to `float32` whatever `n_local_crops` is;
  with `n_local_crops=0` the leaf previously reached `DINOv2PhotometricOp` unscaled.
- **Spectrogram corruptions never create cache directories:**
  `create_audio_corruption_datasets(corruption_domain="spectrogram")` created the base cache's parent directory
  (`cache_dir` itself when `cache_dir` is given). As with `load()`, a missing parent now raises
  `CacheError("invalid_path")`; create the directory first.
- **Source builders reject inputs they cannot serve:** `from_manifest` raises `ValueError` listing the available splits
  when no row carries the requested `split`, instead of returning an empty source; `from_folder` raises `ValueError`
  when `classes` is given for a tree that resolves to the `"unlabeled"` layout, where it was ignored; `from_arrow_table`
  rejects a zero-column table; and `from_tfds` raises `ImportError` when `array-record` is missing at construction
  instead of on the first read.
- **Dense file loaders reject symlinks by default:** `dense_views_from_files` and `load_dense_from_files` take
  `allow_symlinks: bool = False` and reject symlinked image or mask files unless it is `True`; they previously accepted
  them.
- **Image decode caps can only be tightened:** `max_bytes`, `max_dim`, and `max_pixels` on the vision decoders,
  `DecodeVisionImage`, and `WILDSVisionRecordSource` raise `ValueError` outside `[1, cap]` (256 MiB, 32,768 px, and
  64,000,000 pixels) instead of loosening the untrusted-input guards. `DecodeVisionImage` and `WILDSVisionRecordSource`
  check them at construction, and `DecodeVisionImage` also accepts `np.uint8` / `np.uint16` for `mask_dtype`, hashing
  them like `"uint8"` / `"uint16"`.
- **`load_bucketed_eval` prepares its source once:** The source is resolved, key-checked, and provenance-checked once
  before the metadata scan, with one worker preflight, instead of once per bucket through `load()`. Each bucket bundle's
  `ExecutedConfig["source"]` records the caller's source plus an `eval_bucket_digest`.
- **Faster loading and iteration:** Deterministic device stages reuse one JAX trace across iterators over the same stage
  instead of recompiling per iterator. `from_arrow` sources keep up to 32 memory-mapped record batches (at most one
  heap-backed batch) and v2 stores keep every visited memory-mapped batch, so shuffled reads stop re-reading batches.
  Each `load()` evaluates every source node's provenance once, metadata filters stream `metadata.arrow` in 65,536-row
  slices and read only the selected rows of an `IndexedRecordSource` whose parent cannot stream columns, and
  `compute_feature_stats` skips the worker preflight its bundle already ran.

### Fixed

Fixes made on `main` before the 2.0.0 tag; "previously" refers to earlier 2.0 development builds, not to v1.7.0.

- **Stricter input validation matching the documented contracts:** `BatchSchema` and `BatchSchema.from_dict` raise
  `ValueError` (not `TypeError`) for a mapping that mixes string and non-string keys. `resample_waveform` and
  `ResampleAudioTransform` reject non-integer sample rates (`44100.7`, `"16000"`) instead of truncating them, and audio
  corruption builders and specs reject non-integer severities (`2.7`, `"3"`) with `ValueError`.

- **Audio sample-rate fallback skips `None` values:** `decode_payload` and `DecodeAudioTransform` now fall through a
  rate key that is present but `None` to the next documented source (`sampling_rate`, `sample_rate`, then the fallback
  rate) instead of raising "missing a sample rate"; an `"array": None` payload entry likewise falls through to
  `"waveform"`.

- **`build_acoustic_device_stage` rejects train-mode sliding segmentation:** A duck-typed preset with
  `duration_policy="none"` and `train_mode="sliding"` now raises `ValueError` in train mode, matching
  `AudioPreset.compile`.

- **Benchmark `/dev/shm` budget gate cannot pass vacuously:** `benchmarks/compare_v1_vs_v2.py` fails when the resource
  data has no `dense_profiles` cells or no `cache_check`, instead of reporting a PASS with zero checked cells.

- **Acoustic manifests cannot leak split-less rows across splits:** `dcase2025:` and `dcase2025_task1` manifests (and
  `justdata.sources.from_manifest` manifests) in which some rows carry a `split` / `subset` / `partition` value and
  others do not now raise `ValueError` naming the first split-less row. Previously that row was added to every requested
  split, so `make_source_dataset(split="dev_train_25")` statistics could include rows also served by
  `make_target_dataset(split="dev_test")`. Manifests in which no row has a split value still serve every row to each
  requested split.

- **`wilds:` fails fast on missing on-disk files:** A dataset exposing on-disk image paths with one missing image file,
  a missing or non-2-D `metadata_array`, or a missing `y_array` for a labeled split silently decoded the whole split
  into in-memory `uint8` arrays. It now raises `FileNotFoundError` (naming the dataset, split, WILDS index, and paths
  tried) or `ValueError`; only datasets exposing no on-disk paths load into memory. FMoW image paths now follow
  `dataset.full_idxs` (previously a split with sequestered rows read the wrong `rgb_img_<i>.png`), and unlabeled
  iWildCam resolves `<_data_dir>/images/`.

- **In-memory `WILDSVisionRecordSource` enforces its dimension caps:** A source built directly with `images=` accepted
  `max_dim` and `max_pixels` but never applied them, nor the default 32,768 px and 64M-pixel caps. The constructor now
  checks every array against them and raises `ValueError` naming the dataset, split, and WILDS index; the `wilds:`
  loader already capped these images when decoding them in the main process.

- **Spectrogram corruption caches reject explicit cutpoints:**
  `create_audio_corruption_datasets(corruption_domain="spectrogram", cache=CachePolicy(cutpoint=...))` ignored any
  cutpoint other than `"auto"` and always cached the full deterministic eval output. It now raises `ValueError` for any
  cutpoint other than `"auto"`.

- **Frozen `"host_preprocessed"` caches keep host augment RNG streams:** With
  `CachePolicy(allow_stochastic_freeze=True)` and a stochastic `host_preprocess` op, the cached tail plan restarted
  `host_augment` at host `op_index` 0, reusing the frozen preprocess op's `PCG64` stream at epoch 0. `HostStage` now
  carries `op_index_offset`, which `load()` sets to the number of frozen stochastic preprocess ops, so cached epoch 0
  matches the uncached run. `justdata.jax.etl.iter_valid_device_batches(..., canonical_order=True)` passes the same
  offset, so canonical-order ETL over a cached tail plan draws the same `host_augment` noise as the uncached plan.

- **`describe_upstream_host_plan` reproduces `load()` cache fingerprints:** The public helper omitted the device ops
  through the frontend cutpoint, so a `"device_frontend"` fingerprint built with it never matched the cache `load()`
  wrote. It now takes `device_ops=` (required for `"device_frontend"`, rejected otherwise) and is the descriptor
  `load()` itself uses; fingerprints of existing caches are unchanged.

- **`/dev/shm` preflight budgets variable-length leaves:** `estimate_shm_batch_bytes` skipped host-schema leaves with a
  dynamic (`None`) inner dimension, so `build_host_iterator` let pipelines with large variable-length payloads (for
  example unsegmented waveforms) spawn workers that later crashed with `SIGBUS`/`ENOSPC`. It now sizes those leaves from
  a `record=` measured sample (raising `ValueError` without one), and `build_host_iterator` measures its first host slot
  in the main process before the preflight.

- **Multi-host `"device_frontend"` cache misses build node-local caches:** `load(..., cache=CachePolicy(...))` raised
  `ValueError` when a `"device_frontend"` cache (including `cutpoint="auto"` on deterministic-host acoustic pipelines)
  missed under `topology.process_count > 1`. Each host now materializes the full cache on its own node-local path, and
  simultaneous misses on one shared path raise `CacheError(code="concurrent_multihost_build")` with a shared-path
  diagnostic.

- **`groupby_metadata` groups only records its filters select:** A record lacking a group key, or every record when the
  key has no `metadata.arrow` column, formed a `None` group whose `filter_by_metadata(key=None)` selected none of them.
  Such records now belong to no group, and an explicit null still forms the `None` group. Records whose group value is
  `NaN`, which no filter matches, also belong to no group. Booleans no longer merge with equal numbers under Python
  equality: `{"a": 1}` and `{"a": True}` formed one group `1` whose filter selected only the first record, and such keys
  now raise `ValueError` because one result key cannot name both groups.

- **Record metadata lookup failures surface at iterator construction:** `build_host_iterator` treated a `RecordSource`
  whose `get_record_metadata(0)` raised as metadata-free, so `"numeric_only"` sentinel rows lacked the numeric leaves
  and `row_id`/`view_id` that real rows carried. The exception now propagates from `build_host_iterator` and every
  `iter_*` call built on it.

- **Acoustic corruptions of one record draw independent noise:** `AudioCorruptionTransform` seeded every stochastic
  operator with the same two record-addressed words, so the bundles of one `create_audio_corruption_datasets` call
  reused one noise draw per record. Stochastic operators are now seeded with
  `(w0, w1, (stable_int64_hash(f"{name}@{version}") + salt) % (2**31 - 1))`, as `VisionCorruptionTransform` salts with
  its corruption identity; stochastic acoustic corruption outputs change for every record.

- **Corruption builders share one base cache across corruptions:** `create_minic_datasets` and waveform-domain
  `create_audio_corruption_datasets` passed the caller's `CachePolicy` unchanged to every per-corruption `load()`, so
  under `cutpoint="auto"` a deterministic corruption cached at `"host_ready"` or `"device_frontend"` and the second
  corruption at the same path raised `CacheError("incompatible")`. Both builders now resolve `"auto"` to
  `"host_preprocessed"`, upstream of the corruption, and raise `ValueError` for an explicit `"host_ready"` or
  `"device_frontend"`; caches previously written by these builders under `"auto"` at a later cutpoint must be rebuilt.

- **Acoustic label mixers with `prob <= 0.0` compile no op:** `build_acoustic_device_stage` appended an inert `WavMix`,
  `AudioMixup`, or `AudioCutMix` for a `wavmix`, `mixup`, or `cutmix_spec` spec with `prob=0.0` and treated labels as
  handled, so a `one_hot` `LabelTransformConfig` left raw indices and a later active mixer lost the label smoothing.
  Such specs now compile nothing: labels go through `PrepareAudioLabelsOp`, the next active mixer receives the
  smoothing, and later stochastic device ops shift positional `op_index` (different RNG streams). A `cutmix_spec` on a
  waveform frontend still raises `ValueError` for every `prob`.

- **Acoustic device stages reject augmentation specs their frontend branch cannot run:** `build_acoustic_device_stage`
  silently dropped `spectrogram` augmentation and `patchout` specs on a `raw_waveform` frontend and generic spectrogram
  or batch specs on an AST preset. A `raw_waveform` preset carrying spectrogram specs (including `Patchout`) now raises
  `ValueError` naming them in `"eval"` mode as well as `"train"`, and compiling an AST preset that carries generic
  spectrogram or batch specs (top-level, under `spectrogram`/`batch`, or duck-typed
  `spectrogram_augmentations`/`batch_augmentations`) raises `ValueError` pointing to the `train_augment["ast"]` keys; no
  built-in preset is affected.

- **Inventories with an empty manifest fingerprint fail to open:** `open_inventory` skipped the `report.json` digest
  binding when `manifest.json` carried an empty `fingerprint`. It now raises `InventoryLoadError` with code
  `"invalid_snapshot"`, whether or not `verify_sha256` is set.

- **`HostWorkerError.split` names the failing record's split:** On multi-split loads, `split` (and the split in the
  reserved-`view_id` error) reported the comma-joined split list. The record's own split from
  `ConcatRecordSource.split_for_index` now wins, also through the `IndexedRecordSource` of a pre-filtered load, and an
  exception raised by `split_for_index` propagates instead of being swallowed.

- **Abandoned `iter_ready()` iterators do not flush a `MetadataSidecar`:** Garbage-collecting an unclosed
  `ReadyBatchIterator` ran the clean-close callbacks and flushed a mutable sidecar as if the epoch had completed. Only
  an explicit `.close()`, a clean `with` exit, or exhaustion flushes it now.

- **`decode_mask_payload` rejects masks that do not fit the target dtype:** Float mask arrays were truncated and integer
  class ids outside the `uint8`/`uint16` range wrapped into valid-looking labels (including Hugging Face mask columns).
  Such arrays now raise `ValueError`.

- **Corruption stack fingerprints include `horizon`:** `VisionCorruptionStackTransform.to_dict()` now records `horizon`,
  so stacks that differ only in `horizon` no longer share a cache fingerprint. Every cache and `ExecutedConfig` whose
  cached prefix holds such a stack gets a new fingerprint; rebuild existing caches.

- **Custom audio corruptions run in spawned workers:** `AudioCorruptionTransform` resolves its registry entry once at
  construction and carries it when pickled, so a corruption registered only in the main process runs in spawned Grain
  workers instead of failing the registry lookup there.

- **`benchmark_training.py --merge-resources-json` keeps the cache check:** It merged only `multihost_scaling` and
  `dense_profiles`, so `compare_v1_vs_v2.py` run without `--resources-json` silently skipped the cache check's
  `/dev/shm` budget gate. It now merges `cache_check` as well.

- **Acoustic frontends raise on a missing waveform key:** `AcousticFrontendOp`, `ASTKaldiFbankOp`, and
  `EfficientATLogMelOp` returned the batch unchanged when `waveform_key` was absent; they now raise `KeyError` listing
  the available keys. Callers that relied on the pass-through now get an exception.

- **`multi_hot` label detection is per row:** For integer `[B, C]` labels, `transform_audio_labels` and
  `prepare_labels_for_mixing` treated the whole batch as either 0/1 multi-hot rows or class-index rows, so one
  non-binary row turned every other row into scattered indices. Each row is now classified on its own, which changes
  outputs for mixed batches.

- **Decoded header sample rates are authoritative:** For bytes or path audio, a record-level `sample_rate` /
  `sampling_rate` replaced the decoded header rate, mislabelling the samples. `adapt_acoustic_sample`,
  `PreprocessWaveformTransform`, `AudioDecoder.decode_payload`, and `DecodeAudioTransform` now use the header rate and
  raise `ValueError` when a declared record or payload rate contradicts it; in-memory arrays keep their declared rate.

- **Stochastic waveform helpers require `rng` or `seed`:** The functional waveform augmentations, `make_colored_noise`,
  `pad_waveform`, and `segment_waveform` fell back to a fixed `PCG64(0)` stream when called without `rng` or `seed`,
  repeating one draw on every call. A call that needs randomness now raises `ValueError` instead.

- **`"full"` segmentation reports the padded length under repeat/reflect padding:** With `static_length` and
  `pad_mode="repeat"` or `"reflect"`, `segment_waveform` in `"full"` mode reported `waveform_length = min(raw_len, T)`,
  although every padded sample holds signal. It now reports `T`, as the other modes do, which changes `waveform_length`
  and the derived masks for short clips.

- **`expected_audio_static_shape` follows the AST frontend:** For an `ast_kaldi_fbank` preset without `static_shape`, it
  now returns `target_length` frames from the AST config (`metadata["ast"]` or `train_augment["ast"]`) and raises
  `ValueError` when no `target_length` is set, instead of returning `None` or an STFT frame count.

- **`admit_inventory` rejects unsupported metadata schema leaves up front:** A non-scalar or unsupported-dtype (for
  example `complex64` or `bfloat16`) `metadata.*` leaf in `output_signature` now raises `InventoryLoadError` with code
  `"invalid_schema"` before any record is read, instead of failing later with `"snapshot_io"`.

- **Multi-crop eval views keep unsmoothed labels:** With `AudioPreset.augment_eval=True` and
  `segment.eval_mode="multi_crop"`, `PrepareAudioLabelsOp` smoothed the labels of `[B, V, ...]` eval batches although
  every augmentation and mixer is omitted under the view axis. Label smoothing is now off there too; train mode, and
  eval mode with `augment_eval=True` and no view axis, still smooth labels.

- **Spectrogram corruption bundles keep the raw source's lineage:** Bundles from
  `create_audio_corruption_datasets(corruption_domain="spectrogram")` recorded only the feature cache as their source,
  so DCASE split guards such as `compute_feature_stats`'s `SplitLeakageError` could not see the raw splits. They now
  record the raw source's names, splits, descriptors, `pre_filter`, and backend versions, while `provenance` and
  `source_digest` stay the cache's own.

- **In-memory audio arrays respect the decode budget:** Hugging Face arrays, TFDS PCM, and `wrap(...)` waveforms are
  converted to `float32` whole before windowing but skipped the 67,108,864-sample budget (or a lower `max_samples`). An
  array over the budget now raises `ValueError`.

- **Encoded audio without a container rate uses declared rates:** For bytes or path audio whose container declares no
  sample rate, `adapt_acoustic_sample` and `PreprocessWaveformTransform` fall back to the payload's own rate, then its
  `fallback_sample_rate`, then the record's `sample_rate` / `sampling_rate`, and `AudioDecoder.decode_payload` and
  `DecodeAudioTransform` pass their fallback rate to bytes and path payloads, instead of raising that the audio exposes
  no valid sample rate. Windowed reads of files without a seekable frame count fall back to PyAV when
  `allow_ffmpeg=True` instead of raising `ValueError`.

- **Spectrogram augmentations reject a non-canonical `layout` or `feature_key`:** Every spectrogram augmentation except
  `Patchout` runs on the canonical `tfc` `"features"` tensor before `ConvertAudioLayoutOp`, but a spec's `layout` or
  `feature_key` override was honored and read the wrong axes or tensor. `build_acoustic_device_stage` now raises
  `ValueError` for a `layout` other than `"tfc"` or `None` or a `feature_key` other than `"features"`.

- **Source digests cover what records carry, not host roots:** `from_records` / `from_columns` hashed absolute path
  cells, so the same records on another mount got a new digest; they now hash them relative to `base_dir` (else the
  working directory). `from_manifest` also hashes its `base_dir` relative to the manifest, so one manifest resolved
  against different trees no longer shares a digest, and `from_tfds` digests include `dataset_name`, which every
  record's `metadata["dataset"]` carries. With `stat_assets=True`, a `base_dir` containing `..` segments keys stat
  entries relatively instead of by host-absolute path. Cache fingerprints over these sources change; rebuild existing
  caches.

- **Record identities agree across read paths:** Streamed `example_id` metadata from float or bool id columns used
  Arrow's string casts (`"1"`, `"true"`) while per-record reads gave `"1.0"` and `"True"`, so a `MetadataFilter` on
  `example_id` selected different records depending on the path; both now stringify as Python does. `derive_row_id`
  normalizes identity values (including an explicit `row_id`) with `python_value` as `MetadataSidecar` does, so worker
  and sidecar `row_id`s agree.

- **Tabular, Arrow, and Hugging Face source edge cases:** A CSV/TSV manifest starting with a UTF-8 BOM no longer hides
  its first pinned string column (an ID, path, or split column was parsed with inferred types). Struct cells, such as
  panoptic `segments` tables stored in Arrow, are extracted field by field and keep their `int32` / `bool` dtypes.
  Multi-shard `from_arrow` accepts shards whose nested fields differ only in nullability or field metadata, Arrow read
  and metadata-decode failures raise `RuntimeError` naming the shard path and row, and a closed `ArrowIPCRecordSource`
  stays closed when pickled or copied. A Hugging Face `metadata_columns` target named `__example_id` or `__path` no
  longer collides with internal helper columns.

- **`tfds:` and `zenodo:` ignore stray local files:** `tfds:<name>` resolved a same-named directory in the working
  directory before `<data_dir>/tfds`; it now resolves names only under `<data_dir>/tfds`. The `zenodo:` empty-split
  check counted images under dot-prefixed paths, which `from_folder` skips, and now reports a split holding only such
  images as empty.

- **`dense_views_from_files` accepts integer seeds:** Explicit `seeds` were normalized twice, so integer seeds and seed
  pairs with negative words raised `ValueError`; raw seeds now reach `DenseGeometryTransform`, which normalizes them
  once.

- **Direct standard corruption calls validate severity:** Calling `gaussian_blur`, `gaussian_noise`, `jpeg_compression`,
  `contrast_reduction`, or `brightness_reduction` directly with a severity of `0` or below indexed the severity table
  from its end and applied the strongest levels; it now raises `ValueError`.

- **Benchmark `/dev/shm` leak gate cannot pass on missing counts:** `benchmarks/compare_v1_vs_v2.py` treated a missing
  `leaked_shm_segments` or `total_leaked_segments` count as zero; a missing count now fails the gate.

### Compatibility

- All 26 external-oracle golden tests — 23 acoustic golden tests (17 frontend + 6 fixture-policy) against unmodified
  `tests/acoustic/golden/` fixtures plus 3 vision Poisson seamless cloning tests — pass with zero skips via
  `check_report.py --expected 26`.
- Deterministic numerical parity against v1.7.0 is verified in `tests/test_v1_numerical_parity.py` against
  `tests/fixtures/v1_7_reference.npz` with zero TensorFlow installed.
- Users requiring TensorFlow or v1.x APIs should pin `justdata>=1.7,<2.0`.

## 1.7.0 — 2026-11-16

This release makes null pastes measure compositing seams alone: their background now comes from checked windows at the
paste's depth.

### Fixed

- A null paste's background window is now checked. At most `max_outside_allowed_share` of what it draws, weighted by its
  final alpha so soft edges count as faintly as they are drawn, may come from outside `allowed`, and no pixel it draws
  may come from outside `valid`; failing sources are rejected as `null_source_outside_allowed` or
  `null_source_outside_valid`. Only the source anchor was checked before, so a null paste could copy shore, ignore
  regions, or real obstacles into the frame without a label.

### Changed

- Compositing is version 2.1.0. Null pastes draw their source among the allowed anchors within
  `PlacementRule.null_source_max_shift` paste heights of the destination's depth (default 0.5), measured below the
  horizon when one is given and by row otherwise. They drew from the whole frame, where the water has another texture
  scale and perspective. Sources whose window leaves the image or whose box meets the destination box are excluded
  before the draw instead of failing the attempt.

### Added

- `PlacementRule.null_source_max_shift`; `None` keeps whole-frame draws.
- `PasteRecord.null_source_box` and `PasteRecord.null_source_outside_allowed_share` record what a null paste copied.

### Compatibility

- Null pastes render differently under the default rule, and composite identities change to `composite@2.1.0`. Real
  pastes draw exactly as before, but a later real paste can land elsewhere when an earlier null paste moved or was
  rejected, because the overlap check sees different occupied pixels.

## 1.6.0 — 2026-11-16

This release makes composited labels match the rendered pixels in every blending mode.

### Changed

- Compositing is version 2.0.0, and its blending API changes. `BlendingRule(mode=..., feather_sigma_px=...)` becomes
  `BlendingRule(mix=..., edge_sigma_px=..., harmonization_strength=...)`, and each paste draws its mode from the
  weighted `mix` of `hard`, `soft_edge`, and `harmonized`. Every mode composites with an explicit alpha, and labels mark
  the object's pixels rendered at least half from the object. See
  [compositing](docs/vision.md#16-compositing-annotated-instances).
- `harmonized` replaces the `poisson` mode and the CIELAB harmonization option. It adapts the object to the
  destination's light and exposure with per-channel linear-light gains, the ratio of the two frames' Grey-Edge
  illuminants. Poisson cloning and CIELAB matching took the colour and brightness of the water around the object, which
  tinted objects blue and pushed white ones toward black, and Poisson cloning's mask erosion erased parts thinner than
  about 7 pixels while leaving their labels.
- `feather` becomes `soft_edge`, centred on the edge with a default sigma of 1 px at width 1024 instead of 2. The wider
  blur drew a halo of the source frame's background around objects.

### Added

- `Instance.has_context` declares that a crop's pixels outside its alpha are the source frame's surroundings. Without
  it, those pixels are replaced by the nearest object colours before use.
- `Instance.source_illuminant` and `justdata.vision.colorspace.estimate_illuminant`, a Grey-Edge estimate of a frame's
  illuminant colour and level, adapt objects between frames.
- `PlacementRule(min_scale=0.0, max_scale=2.0)`: horizon scaling draws anchors only where the crop's scale is in range,
  and an instance with no such anchor is rejected with `scale_out_of_range`.

### Compatibility

- Code that builds `BlendingRule` with `mode`, `feather_sigma_px`, `harmonization_ring_px`, or `poisson` must move to
  `mix` and the new modes. Composite identities change to `composite@2.0.0`, and the `above_horizon` rejection reason is
  gone: anchors above the horizon are never drawn. `seamless_clone` and its golden test are unchanged.

## 1.5.0 — 2026-11-15

This release renders controlled scene conditions, such as haze, low light, glitter, and lens droplets, at continuous
strengths with episode-persistent structure, and stacks them. It also composites annotated instances into dense labels.

### Added

- Corruption descriptors can declare a continuous-strength contract: an identity row, a per-parameter `linear`, `log`,
  or `nearest` interpolation rule, a `relative_to_width` spatial scale, episode and frame draws, auxiliary inputs with
  ordered modes, and a `label_effect`. See
  [continuous strength](docs/vision.md#continuous-strength-episodes-and-scene-inputs).
- `apply_corruption_at(image, *, name, version, strength, seed, episode_seed=None, depth_m=None, horizon=None, region=None)`
  returns the image and a `CorruptionRecord` with the resolved parameters, the mode that ran, and the inputs given.
  `resolve_parameters(name, version, strength)` returns those parameters without rendering.
- `apply_corruption_stack(image, *, steps, seed, episode_seed=None, ...)` applies ordered steps in float, rounds once,
  and records a stack identity over the ordered step identities and strengths.
- `justdata.vision.horizon.Horizon` describes a horizon line and, optionally, the camera height and focal length.
- `justdata.vision.compositing.composite_instances` pastes annotated instances, or background null pastes, into a frame.
  It updates the class and instance maps, enforces placement constraints, blends with hard, feathered, or Poisson edges
  and optional CIELAB harmonization, and records each request as placed or rejected with counted reasons. See
  [compositing](docs/vision.md#16-compositing-annotated-instances).
- `justdata.vision.poisson.seamless_clone` reproduces OpenCV `seamlessClone(NORMAL_CLONE)` with an FFT-based sine
  transform solver; a golden test compares them.
- Ten version-1.0.0 photometric conditions: `haze`, `low_light`, `sun_glitter`, `lens_droplets`, `rain`, `motion_blur`,
  `overexposure`, `white_balance_warm`, `white_balance_cool`, and `shot_noise`. See
  [scene condition corruptions](docs/vision.md#scene-condition-corruptions).

### Compatibility

- The nine existing descriptors keep their identities and outputs; the continuous-strength fields are serialized only
  when declared. Mini-C datasets accept the new names at integer severities.
- The `golden` extra adds `opencv-python-headless==5.0.0.93`, and the golden suite now has 26 tests.
- Byte identity holds within one execution mode. Inside a caller's `tf.function`, constant folding can change at most
  one level on rare pixels compared with eager calls.

### Fixed

- Seeded training loads with both per-sample and late augmentation are reproducible. Both stages drew from one random
  generator while running concurrently, so batches traded late-augmentation seeds between identical runs. Late
  augmentation now has its own generator and runs serially when `deterministic=True`. Per-sample augmentation keeps its
  seeds; late-augmentation outputs for a given seed differ from earlier releases and stay fixed.

## 1.4.0 — 2026-10-21

This release adds composable object-centric dense views, exact 16-bit mask decoding, and independent panoptic target
budgets with explicit overflow policies.

### Added

- `justdata.vision.geometry.decode_mask_png(contents, dtype=tf.uint8)` decodes 8-bit or 16-bit grayscale PNG label IDs
  without rescaling. The requested dtype must match the stored bit depth; palette, color, and JPEG masks remain
  rejected. `dense_views_from_files` accepts `mask_dtype=tf.uint16` for 16-bit masks and retains its 8-bit default.
- `center_dense_crop(record, center, offset=(0, 0))` centers a sampled semantic or panoptic training crop on an
  original-coordinate point, with optional integer offsets in resized pixels. It preserves the sampled resize, flip,
  padding, and record version, and clips the corner to valid crop origins. Evaluation records are rejected.
- `replay_dense_geometry` and `replay_panoptic_geometry` accept `categorical_fields={name: fill}` for further paired
  integer or boolean HW/HW1 maps. They preserve IDs and dtypes, validate source dimensions and fills, and return HW maps
  without changing pixel supervision. See the composed example in
  [numeric records and replay](docs/vision.md#numeric-records-and-replay).
- Panoptic `postproc_kwargs.max_targets` sets a target budget independently of the source table's `max_segments`.
  `overflow_policy="error"` retains strict failure by default; `"exclude_supervision"` keeps the largest things that fit
  and excludes overflow pixels from supervision; `"merge_by_category"` retains the largest things that fit alongside
  per-category overflow targets, preserving class-mask coverage. Ties follow configured category order, then segment ID.
  See [panoptic segmentation](docs/vision.md#13-panoptic-segmentation).

### Fixed

- Direct `panoptic_map_to_targets` and `with_panoptic_targets` calls no longer apply their target capacity to the
  segment table. Crowd rows and multiple stuff segments of one category can now exceed the target budget when the
  resulting targets fit; map/table consistency and category validation remain strict.

### Compatibility

- Geometry records and sampling streams are unchanged. Extra categorical fields still pass through untransformed unless
  explicitly selected, and file-list mask decoding remains 8-bit by default.
- Panoptic targets always include the scalar int32 `num_overflow_things`, counting visible things without their own
  target. This adds a key to the dataset element structure, including when the default `"error"` policy is used.
- The executed panoptic configuration gains `max_targets` and `overflow_policy`; its `target_set` is version 2 and
  records the resolved target capacity and policy. Executed-configuration digests change for existing panoptic
  pipelines, so configurations and caches keyed by those digests must be regenerated.
- Merged overflow targets have `is_thing=False` and the void segment ID. They preserve semantic coverage but not
  individual instance supervision. Use `"error"` or `"exclude_supervision"` when each emitted thing-class target must
  remain an individual instance.

## 1.3.0 — 2026-10-16

This release replays dense training views without resampling the whole frame, makes their seeds independent of the
integer dtype, and builds dense views directly from image and mask file lists.

### Added

- `justdata.vision.geometry.dense_views_from_files` builds one dense view per image file, in input order, with a
  deterministic parallel `tf.data` map and no registered source. An `[N, 2]` int32 or int64 `seeds` array selects
  per-example training views; without seeds, every element is the evaluation view. Masks must be 8-bit grayscale PNG
  files: 16-bit, palette, RGB, and JPEG masks fail instead of decoding to rewritten class IDs. See
  [numeric records and replay](docs/vision.md#numeric-records-and-replay).

### Performance

- New dense geometry records use version 2, whose replay resamples RGB and gathers masks and validity only for the part
  of the crop inside the resized frame. Before, it resized the whole frame and then cropped. For a 512 × 512 training
  view of a 1080 × 1920 frame on one CPU thread, replay takes 14.9 ms instead of 41.4 ms for RGB alone, and 29.4 ms
  instead of 56.2 ms with a uint8 mask, where source label validation now accounts for most of the remaining time.

### Fixed

- Select the same dense view for equal int32 and int64 seed values. `sample_dense_geometry`, `sample_panoptic_geometry`,
  and the recorded-geometry segmentation and panoptic augmentation stages now widen seeds to int64 before splitting
  them. Before, Python-list seeds, which TensorFlow makes int32, and NumPy or `tf.data` seeds, which default to int64,
  sampled unrelated views.

### Compatibility

- Seeds supplied by `load_ds`, `finalize_epoch`, and inventory epoch replay were already int64 and keep their sampled
  geometry. Direct callers passing int32 seeds, including Python lists, get different views than with 1.2.
- `sample_dense_geometry` and `sample_panoptic_geometry` emit version-2 records, and the executed configuration of the
  recorded-geometry pipelines reports `record_version: 2`, which changes its digest. Version-2 masks and validity equal
  version 1, as do evaluation views with the default antialiasing. Other RGB values differ by float32 rounding of kernel
  positions, below 0.1 on the 0–255 scale. Version-1 records saved with 1.2 still replay exactly as before.

## 1.2.1 — 2026-09-24

This patch release adds static type checking to the lint checks and fixes the defects it exposed.

### Fixed

- Resample with soxr again. `resampler="soxr"`, and `kaiser_best` when librosa is unavailable, failed because soxr does
  not accept an `axis` argument; `[T, C]` waveforms are now resampled per channel.
- Report the existing owner when a name is registered twice even if that owner has no `__qualname__`, such as a
  `functools.partial` or a callable instance. This covers the pipeline, adapter, vision strategy and corruption, and
  acoustic registries, which previously raised `AttributeError` instead of the descriptive `ValueError`.
- Pass the seed to classification augment strategies by keyword, as `AugmentStrategyFn` declares, so custom strategies
  with a keyword-only `seed` work.
- Require exactly one of `sidecar` or `path` in `attach_sidecar_views` and `verify_sidecar_keys` when the dataset is
  built. Passing neither previously failed only during iteration. `finalize_dataset` already enforced this.
- Raise a `ValueError` from `ast_pipeline`, instead of a `TypeError`, when `static_shape` has no static time dimension
  and `metadata["ast"]["target_length"]` is absent.

### Maintenance and compatibility

- Type check `src/` with ty in `tests/doctor/test_lint.sh`. The check resolves imports against the locked development
  environment, so the GitLab lint job now installs it. TensorFlow imports are treated as untyped because `Tensor`
  operators are attached at runtime.
- Acoustic config `from_dict` accepts a mapping or an instance of the same config class and raises a descriptive
  `TypeError` otherwise. Sequences of key-value pairs are no longer accepted.
- Correct annotations without changing runtime behavior: optional parameter defaults, audio layouts, and new
  `SegmentPadMode`, `DurationPolicy`, and `LabelTransformMode` aliases in `justdata.acoustic.configs`.

## 1.2.0 — 2026-09-24

This release adds strict offline inventory admission and reproducible, bounded data execution for dense vision tasks,
while keeping the existing loader route available.

### Added

- Admit an ordered local inventory with verified content hashes, complete identity reconciliation, declared filtering,
  structured failures, and an offline snapshot. The existing `fetch_ds` and `load_ds` route retains its permissive
  source handling.
- Apply explicit, recursively merged pipeline overrides, including values equal to defaults, and export a canonical
  snapshot of the executed stages and loader settings for full-digest fingerprinting.
- Produce replayable paired image and categorical-mask geometry with explicit ignore padding, pixel validity,
  original-coordinate records, and evaluation logit restoration.
- Preserve complete source identities in immutable metadata sidecars and keep per-view geometry distinct across
  shuffling, batching, cache reuse, and resumed iteration.
- Reconstruct deterministic epochs from admitted inventories at committed batch positions. Partial evaluation batches
  retain every real sample and expose row validity and real-example counts.
- Configure bounded prefetch and CPU-only TensorFlow input execution. Protected caches expose completion, quotas,
  failures, and content/configuration checks.
- Convert semantic maps to fixed-capacity class-mask target sets with absent slots, spatial validity, and explicit
  all-ignore disposition. Add panoptic target conversion and graded segmentation augmentation presets.

See [inventory admission](docs/inventory.md), [executed configuration](docs/presets.md#executed-configuration), and
[dense segmentation](docs/vision.md#12-replayable-dense-segmentation) for the public contracts.

## 1.1.0 — 2026-09-05

This release adds reusable seeded training epochs, more vision corruption and source-metadata options, and performance
improvements across vision, acoustic, and shared data pipelines.

### Added

- `tools["finalize_epoch"]` for datasets prepared with `load_ds(..., return_raw_ds=True)`. Reuse loader and graph
  preparation while choosing an explicit seed for each complete epoch. With `deterministic=True`, repeating a seed
  reproduces augmentation and shuffle independently of earlier iterator consumption. Replaced in v2.0.0 by
  `bundle.iter_*(epoch=...)` and [deterministic epoch replay](docs/inventory.md#deterministic-epoch-replay).
- Optional `augment_is_stateless=True` on `finalize_epoch` to parallelize per-sample augmentation while retaining output
  order and indexed seeds with `deterministic=True`. The callback must depend only on its sample and supplied seed,
  without stateful RNG, mutable state, or side effects. The default remains `False`.
- `load_ds` concurrency controls: `map_parallel_calls`, `private_threadpool_size`, and `max_intra_op_parallelism`.
  Omitted values retain TensorFlow defaults; deterministic standard augmentation remains serial unless explicitly
  enabled through the stateless epoch option.
- Five versioned TensorFlow vision corruptions: `gaussian_blur`, `gaussian_noise`, `jpeg_compression`,
  `contrast_reduction`, and `brightness_reduction`. The `apply_corruption` API takes an exact operator version,
  severity, and stateless seed. Immutable descriptors expose numerical and seed contracts. Mini-C supports these names
  and adds corruption identity, version, domain, and hash metadata. See
  [vision corruptions](docs/vision.md#10-versioned-image-corruptions).
- Classification `crop_kwargs` and the `random_resized_hvflip` strategy, combining a random resized crop with
  independently seeded horizontal and vertical flips. Existing presets retain their hashes and crop behavior.
- Optional WILDS FMoW `source_metadata=location_id,timestamp`, aligned through the public-to-raw index mapping and
  validated against authoritative source fields. Requested strings appear under `metadata["wilds_source"]`; omitting the
  option leaves the source schema unchanged. See [WILDS sources](docs/vision.md#5-wilds-source-loading).

### Performance

- Tensorize materialized local audio, DCASE, and Zenodo image records to remove Python generator overhead during
  iteration. Media reading and decoding remain lazy, and conversion failures preserve iteration-time validation errors.
- Avoid extra tensor loops for single-view vision evaluation and mono acoustic convolution, retaining the existing
  multi-view and multichannel paths.
- Reduce NumPy allocations in statistics accumulation and Hugging Face waveform conversion without changing arithmetic
  or input ownership.
- Apply spectrogram augmentation to feature tensors without copying unchanged waveform and metadata fields through
  per-sample maps. Preserve shape validation and debug metadata behavior.
- Use scatter-based patchout masks for large grids to avoid large pairwise comparison matrices; retain the original path
  for small grids.
- Run eligible Mixup and CutMix batches directly in NCHW when random erasing is disabled. Broadcast random-erasing masks
  across channels, and skip solarization pixel arithmetic when its probability gate is off.
- Fuse safe metadata filtering into postprocessing for `numeric_only` and `none`. Preserve separate stages where
  required for sidecar writers, hooks, or errors from computed fields that are subsequently discarded.
- Add standalone source/evaluation and training benchmarks with output hashes. All 29 benchmark cases matched their
  respective saved baseline outputs.

Representative CPU measurements from the September audit:

| Workload                                                        |   Before |   After |
| --------------------------------------------------------------- | -------: | ------: |
| 257 PNG records, including decoding                             |   176 ms |   89 ms |
| Spectrogram masking, 32 rows retaining 320,000-sample waveforms | 13.12 ms | 7.57 ms |
| Patchout, 12,800 positions and 1,000 dropped positions          |  3.20 ms | 1.18 ms |
| NCHW CutMix, 32 × 224 × 224 RGB batch                           | 14.31 ms | 8.44 ms |
| Seeded 512-image epoch, serial to four augmentation workers     | 1,430 ms |  549 ms |

These measure CPU input-pipeline work, not end-to-end training or GPU throughput. Record tensorization trades additional
construction work for faster iteration. See [benchmark methodology and results](benchmarks/README.md) for environments,
baselines, memory measurements, and compatibility checks.

### Fixed

- Apply constant fill directly in geometric augmentation operations, including rotation, translation, and shear, without
  temporary alpha-channel wrapping.
- Honor `map_parallel_calls` when writing metadata sidecars.

### Maintenance and compatibility

- Consolidate shared acoustic manifest, signal, RNG, augmentation, and padding helpers, and simplify vision preset and
  augmentation internals.
- Retain the fixed 14-operation automatic-augmentation pool. The compatibility argument `cutout_const` remains accepted
  and has no effect.
- Preserve legacy Mini-C `noise`, `blur`, `weather`, and `digital` behavior. Corruption operator version `1.0.0` is
  independent of this package release.
- The performance changes preserve existing arithmetic, RNG assignment, pipeline stage order, and default concurrency.
  The new epoch parallelism is opt-in.
- Use CPU PyTorch wheels for uv development/golden dependencies to reduce CI disk usage; repair direnv activation and
  run GitLab lint in a compatible image using a dedicated lint dependency group.
