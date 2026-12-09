# Changelog

## 2.0.0 — Unreleased

First release of `xylax`: a **Google Grain + NumPy host layer** and a **pure-JAX device layer** across core, vision, and
acoustic pipelines, with zero `tensorflow`, `torch`, or `torchcodec` in runtime dependencies. It includes 74 built-in
presets (40 vision and 34 acoustic, plus 2 vision aliases), recorded-geometry dense pipelines that compose semantic,
panoptic, instance, depth, flow, and camera targets, a SHIFT driving-dataset source, vision and audio corruptions, DCASE
2025 split-safety guards, offline inventory admission, stage-typed caching, committed-batch replay, and 30 golden tests.

### Added

- Local readers and [runnable examples](examples/vision/benchmark_datasets.py) for Real-IAD, PolypGen, adverse-driving
  ACDC, RGB MUSES and Wild-Time FMoW. Dense views preserve binary masks, panoptic IDs and independent uncertainty
  annotations. Wild-Time reproduces the benchmark's annual splits over WILDS imagery.
- **Public loading API (`PipelineBundle`, `LoaderOptions`, `TopologySpec`):** `xylax.load`, `xylax.load_inventory`, and
  `xylax.load_replay_epoch` take `(source, spec, *, split=None, loader_options, ...)` and return an immutable
  `PipelineBundle` holding zero OS resources. Consume it through context-managed `bundle.iter_host()`,
  `bundle.iter_device()`, or `bundle.iter_ready()` iterators, or fuse the pure
  `bundle.device_transform(batch, bundle.run_key)` inside `@eqx.filter_jit` / `jax.jit` training steps. `LoaderOptions`
  is the single owner of runtime execution parameters (`global_batch_size`, `mode`, `seed`, `view`, `num_workers`,
  `drop_remainder`, `mixing_scope`, `metadata_mode`).
- **Declarative frozen `PipelineSpec` presets:** `VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionDenseSpec`,
  `VisionPairedSegmentationSpec`, and `AudioPreset` are registered in `PRESET_REGISTRY` and customized with
  `Spec.from_preset(...).replace(...)`. `spec.preset_hash()` is a SHA-256 digest in the `"xylax.preset.v1:"` namespace.
  The [preset catalog](docs/presets.md) covers image and speech encoders, native semantic and panoptic annotations, and
  full-duration environmental clips, with references, layouts, and model-side operations for each family.
- **Acyclic host/device architecture & import firewall:** JAX- and SciPy-free host packages (`xylax.core`,
  `xylax.vision.host`, `xylax.acoustic.host`) are separated from pure-JAX device packages (`xylax.jax`,
  `xylax.vision.device`, `xylax.acoustic.device`), enforced via Ruff `TID251`, subprocess isolation tests, and spawned
  Grain worker guards (including `grain._src.core.tree_lib` CPU-platform locking and per-thread
  BLAS/OpenMP/PyArrow/OpenCV threadpool clamping).
- **Grain random-access host engine (`xylax.core.engine`):** Stateless Feistel index shuffling, block-interleaved
  global-batch sharding with pre-stride sentinel `-1` tail padding, Repeated Augmentation (`num_repeats`),
  record-addressed `PCG64` host RNG, selective `SharedMemoryArray` IPC (`>= 64 KiB` leaves), Linux `/dev/shm` preflight
  checks, structured `HostWorkerError` attribution, and buffered main-process `MetadataSidecar` flushing.
- **Pure-JAX device runtime (`xylax.jax`):** Ordered `DeviceStage` of typed `DeviceOp`s, double-buffered async H2D
  `DevicePrefetcher` with per-leaf `NamedSharding` and rank-0 scalar replication, coordinate-folded Threefry PRNG,
  `topology_from_jax` (1D DDP and 2D `(dp, mp)` meshes), the `xylax.jax.etl` batched JIT driver, and zero-collective
  GSPMD `[D, B_local]` `padding_mask`-aware batch mixing via fixed-step log-space Marsaglia-Tsang `sample_beta`.
- **Vision host/device stack:** Shared Pillow `uint8` decode with 256 MiB / 32,768 px / 64M-pixel header guards across
  all vision sources, forced `Image(decode=False)` on Hugging Face sources, worker-isolated `wilds:` sources, host CPU
  Pillow `RandAugment`/`TrivialAugment`/`TrivialAugmentWide` (`xylax.vision.host.auto_augment`), pure-JAX photometrics
  and DINOv2 9×9 separable `GaussianBlur`, compact `int16` `target_index_map` with late device `ExpandTargetIndexMapOp`,
  OpenCV `restore_dense_scores` / `restore_dense_predictions`, `load_bucketed_eval`, `load_dense_from_files`,
  `read_original_mask`, and pure-NumPy `np.float64` FFT DST-I Poisson cloning. Dense evaluation batches onto a static
  patch-aligned `eval_canvas`.
- **Composable recorded dense pipelines (`VisionDenseSpec`):** One spatial `DenseGeometryConfig` record (version 3)
  replays the image and every enabled target family: `semantic` (`SemanticTargetConfig`), `panoptic`
  (`PanopticTargetConfig`), `instances` (`InstanceTargetConfig`: boxes, class and track ids, 3-D boxes, and instance
  masks, padded to `max_instances` with an `"error"` or `"keep_largest"` overflow policy), `depth`
  (`DepthTargetConfig`), `flow` (`FlowTargetConfig`, vectors rescaled and mirrored with the view), and `camera`
  (`CameraTargetConfig`: intrinsics and optional extrinsics). Each family writes one top-level batch key named after
  itself, so families compose without key collisions. `ValidateDenseSample` validates and prepares each sample once and
  `DenseGeometryTransform` replays its output; `build_dense_device_stage` appends one `ExpandTargetIndexMapOp` per
  family with an index map. `restore_boxes`, `restore_flow`, `restore_intrinsics`, and `restore_boxes_3d` join
  `restore_dense_scores` / `restore_dense_predictions` in mapping predictions back to the original frame. The
  `segmentation_a1`/`a2`/`a3` presets are dataset-agnostic `VisionDenseSpec` recipes specialized with
  `.replace(semantic=SemanticTargetConfig(class_values=...))`, and `kitti_road` is a `VisionPairedSegmentationSpec`
  (mask-synchronized RandAugment without a geometry record).
- **Dense pipeline performance:** Label validation and target packing use lookup tables and `bincount` instead of
  sorting, nearest-neighbor resampling gathers contiguous rows and columns without transposing copies, and the
  `"host_preprocessed"` cache fingerprint of `ValidateDenseSample` covers only the family fields it reads, so changing
  replay or packing settings keeps a training cache.
- **SHIFT source (`shift:<view>`):**
  `shift:<view>?annotations=semseg,depth,flow,det_3d,det_insseg_2d&download=true&revision=main` (or
  `xylax.vision.host.sources.load_shift_splits`) loads the discrete SHIFT release for one of six camera views from the
  Hugging Face repository layout, with one `shift:<view>` catalog entry per view. Records read stored ZIP members in
  place through a per-file Arrow IPC index under `<root>/.xylax/index/` (no extraction), frame 500 (which has no labels)
  is excluded, and the `det_2d.json` frame attributes (weather, time of day, town, simulator parameters) are columnar
  metadata for `filter_by_metadata`. `download=true` fetches exactly the missing files through `huggingface_hub` and
  verifies their SHA-256; `huggingface-hub` is an explicit member of the `[hf]` extra.
  `load_shift_splits(..., images=False)` loads labels, camera, and metadata without reading or downloading `img.zip`.
  [`shift_multitask.py`](examples/vision/shift_multitask.py) feeds every annotation into one `VisionDenseSpec`.
- **Unlabeled classification (`VisionClassificationSpec(labeled=False)`):** Runs a classification preset's preprocessing
  over images without labels, for example to extract embeddings or make pseudo-labels. The spec requires only `image` or
  `path`, strips a source's `label`, declares no `label` schema leaf, and ignores the label options; `compile()` raises
  `ValueError` when Mixup or CutMix would be active.
- **Torch-free acoustic host/device stack:** `AudioDecoder` (`soundfile` + optional `[acoustic-ffmpeg]` `av` with 256
  MiB / 67,108,864-sample decode budgets), forced `Audio(decode=False)` on Hugging Face sources, direct `soxr`
  resampling, the `WAVEFORM_LENGTH` schema key, AST static buffer sizing with masked DC removal and `valid_frames`
  zero-masking, pure-JAX `jax.lax.Precision.HIGHEST` frontends (STFT, Mel, LogMel, MFCC, PCEN, Kaldi fbank, AST,
  EfficientAT/DyMN, PaSST, CED, PANNs, Whisper, BEATs), pre-STFT `WavMix`, `SpecAugment`, `Patchout`, phase-vocoder
  `time_stretch` and `pitch_shift`, and pure-NumPy waveform/spectrogram corruptions.
  `xylax.acoustic.stats.compute_feature_stats` computes feature normalization statistics from a single-host eval-mode
  `PipelineBundle` with DCASE split-safety validation.
- **Strict configuration validation:** Acoustic configurations raise instead of silently ignoring, truncating, or
  overriding fields that no pipeline reads (for example `MelConfig` requires `mel_scale` and `mel_norm` to match
  `filterbank_impl`, and `FrontendConfig` rejects a `mel.f_max` above Nyquist).
- **Arrow IPC storage, auto-gated stage-typed `CachePolicy`, and `ReplayState`:** Persisted inventory snapshots
  (`xylax.inventory.v1`), eager stage-typed caches (`xylax.cache.v1`) across the `"host_preprocessed"`, `"host_ready"`,
  and `"device_frontend"` cutpoints with narrow upstream-only fingerprints, and $O(1)$ committed-batch replay cursors
  (`xylax.replay.v1`) use uncompressed Arrow IPC (`metadata.arrow` + `records.arrow` + `manifest.json`) published
  atomically under `filelock`.
- **Schema and filtering contracts:** `ArraySpec` and `BatchSchema` describe
  `admit_inventory(..., output_signature=...)` and `PipelineBundle.{host_schema,device_schema}`; `ArraySpec` accepts the
  device-only `bfloat16` dtype, which `PipelinePlan` rejects in `host_schema`. Load-time filtering uses serializable
  `MetadataFilter` (`filter_by_metadata`, `groupby_metadata`) via `pre_filter=`, while admitted inventories enforce
  admission-time `InventoryFilter`.
- **Modality-neutral `xylax.sources` builders:** A lazy, JAX/torch/TensorFlow-free package with `from_folder`,
  `from_manifest` (CSV/TSV/JSONL), `from_records`, `from_columns`, `from_arrow_table`, `from_arrow` (sharded
  uncompressed Arrow IPC), `from_hf` (`[hf]`), `from_tfds` (`[tfds]`, `array-record>=0.9.0` on non-Windows), `wrap`
  (Python sequences, Grain `RandomAccessDataSource`s, and PyTorch map-style datasets by duck typing; sources referencing
  `torch` fail closed with `num_workers > 0`), and `project` / `SchemaProjection` (`columns` renames, `class_to_index`,
  `drop_unmapped`). Sources report `SourceProvenance` (`verified`, `user_fingerprint`, or `unverified`); `CachePolicy`
  and `load_replay_epoch` reject `unverified` sources. Custom URI loaders can parse query options with
  `xylax.core.sources.split_uri_options(uri, prefix, *, allowed)` and their values with `parse_uri_bool` and
  `parse_uri_list`. See [the sources guide](docs/sources.md).
- **`[tfds-audio]` extra for TFDS `Audio` datasets:** TFDS restores `Audio` features only with TensorFlow, so
  `from_tfds` and `tfds:` need `xylax[tfds-audio]` for datasets that have them and otherwise raise `ImportError` naming
  the extra. It installs the CPU-only `tensorflow-cpu` on x86_64 Linux and `tensorflow` on arm64 Linux and Apple-silicon
  macOS. TensorFlow is imported only in the process that calls `from_tfds`, with GPUs and TPUs hidden from it; records
  are read through `array_record` with stand-in features, so no TensorFlow op runs and Grain workers never import it.
  Image-only and tensor datasets need only `[tfds]`, which requires `tensorflow-datasets>=4.9.10`.
- **Strict static typing and isolated extras:** `ty check src/` passes across the entire codebase, and `[golden]` and
  `[wilds]` are declared conflicting in `[tool.uv] conflicts` with `pytorch-cpu` scoped exclusively to `[golden]`.

### Changed

- RSB presets use repeated augmentation for A1/A2 and emit BCE class-presence targets. RxRx1 uses per-channel sample
  standard deviation. AST Speech Commands follows the checkpoint vocabulary; EfficientAT, DyMN, and PaSST use mel-space
  Kaldi banks. PaSST preserves the full spectrogram for model-side token Patchout. AudioSet tag lists can vary in length
  within a batch.
- Sources follow one rule: a URI names data whose location xylax manages under `data_dir`, and a typed
  `from_<dataset>(root, *, split, ...)` builder reads a release you downloaded. DCASE 2025 Task 1 therefore loads
  through `xylax.acoustic.datasets.from_dcase2025(root, *, split, manifest=None)`, and `make_source_dataset` /
  `make_target_dataset` take the dataset directory, or a ready `RecordSource` reporting the requested split, as their
  first argument. The `dcase2025:` and `dcase2025_task1` source names from development builds are removed.
  `DatasetInfo.builder` records each release's builder, and loading such a dataset by name raises a `ValueError` that
  names it.
- `xylax.vision.host.sources.load_zenodo_imagefolder_splits(record_id, splits, *, archive, data_dir=None)` and
  `load_wilds_vision_splits(name, splits, *, split_scheme="official", version=None, download=False, unlabeled=False, source_metadata=(), data_dir=None)`
  take typed arguments instead of a URI string, and the `zenodo:` / `wilds:` URIs are parsed into those calls. Both URIs
  now reject empty options such as `?version=`.
- The `imagenette`, `stanford_dogs`, and `zenodo` preset aliases from development builds are removed. Use `imagenet` for
  the strong recipe or `transfer_224` for sparse-label transfer. The `zenodo:` source URI remains available.

Recorded dense pipelines were rebuilt around `VisionDenseSpec` before this release. Code written against earlier 2.0.0
development builds migrates as follows:

| Before                                                                                                                                                                                 | Now                                                                                                                                                                                                                                                                                                            |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `VisionSegmentationSpec(recorded_geometry=True)`, `VisionPanopticSpec`                                                                                                                 | `VisionDenseSpec` with `semantic=SemanticTargetConfig(...)` or `panoptic=PanopticTargetConfig(...)`                                                                                                                                                                                                            |
| `VisionSegmentationSpec(recorded_geometry=False)`                                                                                                                                      | `VisionPairedSegmentationSpec` (same behavior)                                                                                                                                                                                                                                                                 |
| `DenseGeometryConfig(class_values=..., ignore_value=...)`, `PanopticGeometryConfig`                                                                                                    | Spatial-only `DenseGeometryConfig`; label contracts on `SemanticTargetConfig` / `PanopticTargetConfig`                                                                                                                                                                                                         |
| `emit_semantic_targets`, `emit_panoptic_targets`, `keep_original_mask`                                                                                                                 | `expand_masks` on `SemanticTargetConfig`, `emit_targets` on `PanopticTargetConfig`; `keep_original_annotations`                                                                                                                                                                                                |
| Batch keys `mask`, `pixel_valid_mask`, `targets`, `panoptic_mask`, `segments`                                                                                                          | `semantic.*` (the packed `targets.*` leaves; `mask` and `pixel_valid_mask` become `semantic.target_index_map`, `-1` unsupervised, and `semantic_class_map` recovers class values) and `panoptic.*` (for example `panoptic.mask`, `panoptic.segments`; `panoptic.pixel_valid_mask` only without `emit_targets`) |
| `build_segmentation_device_stage`, `build_panoptic_device_stage`                                                                                                                       | `build_dense_device_stage`                                                                                                                                                                                                                                                                                     |
| `ExpandTargetIndexMapOp` defaulting to `targets_key="targets"`, with a top-level index-map fallback                                                                                    | `ExpandTargetIndexMapOp` takes a required `targets_key` and reads only `batch[targets_key][index_map_key]` and raises `KeyError` when it is missing                                                                                                                                                            |
| `SemanticTargetsTransform`, `PanopticTargetsTransform`, `with_semantic_targets`, `with_panoptic_targets`, `ValidatePanopticSample`, `PanopticGeometryTransform`, `*_panoptic_geometry` | Family configs, prepared by `ValidateDenseSample` and replayed by `DenseGeometryTransform`; `sample_dense_geometry`, `replay_dense_geometry`                                                                                                                                                                   |
| `replay_dense_geometry(..., categorical_fields=...)`, `DenseGeometryTransform(categorical_fields=...)`                                                                                 | Extra aligned maps pass through replay unchanged; replay them with `SpatialView(out["geometry"]).categorical(map, fill)`                                                                                                                                                                                       |
| `load_dense_from_files(paths, DenseGeometryConfig \| VisionSegmentationSpec, mask_dtype=..., eval_canvas=..., photometric=..., ...)`                                                   | `load_dense_from_files(paths, VisionDenseSpec(geometry=..., semantic=SemanticTargetConfig(..., mask_dtype=...), eval_canvas=..., ...))`                                                                                                                                                                        |
| Geometry record version 2                                                                                                                                                              | Version 3, without `mask_fill_value` and `class_values`; versions 1 and 2 still replay                                                                                                                                                                                                                         |

The `kitti_road` and `segmentation_a1`/`a2`/`a3` preset hashes change, and existing dense caches no longer match their
fingerprints and are rebuilt.

### Compatibility

- Recorded semantic and panoptic geometry, target packing, restoration, and host and device batches reproduce the
  pre-`VisionDenseSpec` outputs frozen in `tests/fixtures/dense_v2_record_reference.npz`
  (`tests/test_dense_numerical_parity.py`; device-stage floats to `1e-5`); only the record fields removed by design
  differ, and the semantic class map and pixel validity no longer ship apart from `target_index_map`, which reproduces
  them on every supervised pixel.
- The golden suite covers 20 acoustic frontend tests against the reference fixtures in `tests/acoustic/golden/`, 7
  fixture-policy tests, and 3 vision Poisson seamless cloning tests. `check_report.py --expected 30` requires all 30 to
  run with zero skips.
- Deterministic numerical parity against the frozen TensorFlow reference arrays is verified in
  `tests/test_v1_numerical_parity.py` against `tests/fixtures/v1_7_reference.npz` with zero TensorFlow installed.
