# `justdata.acoustic.host`

## Overview

JAX-, SciPy-, TensorFlow-, and PyTorch-free CPU host transforms for acoustic pipelines running inside Grain worker
processes. Owns bounded audio decoding (`soundfile` + optional `av`), GIL-releasing `soxr` resampling, channel
selection, deterministic waveform preprocessing, static/multi-view segmentation, numeric metadata encoding, 10
per-sample waveform augmentations, 18 audio corruptions (`./corruptions/EGM.md`), and acoustic `RecordSource` adapters
(`./sources/EGM.md`).

## Interface

- **Lazy Package Facade (`__init__.py`)**: Lazily re-exports the primary host transforms, functions, constants,
  corruptions, and sources via PEP 562 `__getattr__`, ensuring importing `justdata.acoustic.host` loads zero `jax`,
  `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`, `librosa`, `grain`, `soundfile`, or `soxr` (submodule-only
  type aliases, `VALID_*` sets, `_signal._EPS`, and selected corruption helpers `DEFAULT_AUDIO_CORRUPTION_VERSION`,
  `corruption_max_input_rank`, `resolve_audio_corruption_version` remain on their defining submodules).
- **Canonical Adapters (`adapters.py`)**:
  - 18 schema/metadata key constants (`AUDIO`, `WAVEFORM`, `WAVEFORM_LENGTH`, `SAMPLE_RATE`, `ORIGINAL_SAMPLE_RATE`,
    `LABEL`, `FEATURES`, `DURATION`, `METADATA`, `PATH`, `FILENAME`, `DATASET`, `SPLIT`, `EXAMPLE_ID`, `CLIP_ID`,
    `SOURCE_ID`, `START_TIME`, `END_TIME`), `[adapters.py:FALLBACK_SAMPLE_RATE]` (encoded-audio mapping key used only
    when the container exposes no rate), `[adapters.py:LayoutHint]`, and `[adapters.py:AcousticAdapter]`.
  - Pure-NumPy normalization `[adapters.py:ensure_audio_rank]`, `[adapters.py:to_float32_waveform]` (returns one owned
    C-contiguous `float32` copy; PCM scaling and optional `clip_value` clipping run in place on it; raises on integer
    dtypes other than `int16`/`int32`/`uint8` PCM), `[adapters.py:standardize_waveform_layout]`,
    `[adapters.py:infer_duration]`, `[adapters.py:make_audio_metadata]`, shared window validation
    `[adapters.py:resolve_audio_window]` / `[adapters.py:audio_window_frames]`, `[adapters.py:slice_waveform_window]`,
    `[adapters.py:adapt_acoustic_sample]`, dataset helpers (`[adapters.py:acoustic_source_adapter]`,
    `[adapters.py:esc50_adapter]`, `[adapters.py:speech_commands_adapter]`, `[adapters.py:audioset_adapter]`), and
    `HostTransform` `[adapters.py:AdaptAcousticRecordTransform]` (alias `[adapters.py:NormalizeAcousticRecord]`).
- **Bounded Decoding (`decoding.py`)**: `[decoding.py:MAX_DECODED_AUDIO_BYTES]` (`256 MiB`),
  `[decoding.py:MAX_DECODED_AUDIO_SAMPLES]` (`67_108_864`), `[decoding.py:SOUNDFILE_EXTENSIONS]`,
  `[decoding.py:AV_EXTENSIONS]`, `[decoding.py:AudioDecoder]` (including bounded-seek
  `[decoding.py:AudioDecoder.decode_window]`), functional wrappers (`[decoding.py:decode_wav_bytes]`,
  `[decoding.py:decode_wav_file]`, `[decoding.py:decode_audio_bytes]`, `[decoding.py:decode_audio_file]`,
  `[decoding.py:decode_audio_payload]`), and `HostTransform` `[decoding.py:DecodeAudioTransform]`.
- **Resampling & Channels (`resampling.py`, `channel.py`)**:
  - `[resampling.py:ResampleMethod]` (`"soxr"` | `"identity"`), `[resampling.py:VALID_RESAMPLE_METHODS]`,
    `[resampling.py:resample_waveform]`, `[resampling.py:resample_sample]`, `[resampling.py:ResampleAudioTransform]`.
  - `[channel.py:ChannelStrategy]`, `[channel.py:VALID_CHANNEL_STRATEGIES]`, `[channel.py:mono_mix]`
    (`[channel.py:mono_mean]`), `[channel.py:first]` (`[channel.py:mono_left]`), `[channel.py:mono_right]`,
    `[channel.py:index]`, `[channel.py:keep]`, `[channel.py:apply_channel_strategy]`,
    `[channel.py:ChannelSelectTransform]`.
- **Deterministic Preprocessing (`preprocessing.py`)**: `[preprocessing.py:WaveformNormMode]` (re-exported from
  `justdata.acoustic.configs`, whose `WaveformNormalization` adds the host-unsupported `"lufs"`),
  `[preprocessing.py:remove_dc_offset]`, `[preprocessing.py:normalize_waveform]`, `[preprocessing.py:clip_value]`,
  `[preprocessing.py:PreprocessWaveformTransform]` (decodes only the `[start_time, end_time)` window, moves
  `path`/window/rate transport keys into `metadata` (a present-but-`None` window bound is recorded as the unbounded
  `0.0`, as in `adapt_acoustic_sample`, so records from one windowed source keep uniform metadata keys), and normalizes
  optional labels to `int64` / `float32`), `[preprocessing.py:make_preprocessing]`.
- **Segmentation & Evaluation Views (`segment.py`, `eval_views.py`)**:
  - `[segment.py:DurationPolicy]`, `[segment.py:EvalSegmentMode]`, `[segment.py:PadPosition]`,
    `[segment.py:SegmentPadMode]`, `[segment.py:TrainSegmentMode]`, `VALID_*` sets (`VALID_DURATION_POLICIES`,
    `VALID_EVAL_MODES`, `VALID_PAD_MODES`, `VALID_PAD_POSITIONS`, `VALID_TRAIN_MODES`),
    `[segment.py:min_reflect_stft_length]`, `[segment.py:ensure_min_reflect_length]`,
    `[segment.py:ast_waveform_buffer_length]`, `[segment.py:pad_waveform]`, `[segment.py:segment_waveform]`,
    `[segment.py:SegmentWaveformTransform]`.
  - `[eval_views.py:StaticEvalMode]`, `[eval_views.py:StaticPadPosition]`, `[eval_views.py:validate_static_eval_views]`,
    `[eval_views.py:generate_eval_views]`, `[eval_views.py:AudioEvalViewsTransform]` (aliases
    `[eval_views.py:EvalViewsTransform]`, `[eval_views.py:MultiCropEvalViewsTransform]`),
    `[eval_views.py:make_eval_views]`.
- **Numeric Metadata Encoding (`metadata.py`)**: `[metadata.py:MetadataMode]`, `[metadata.py:VALID_METADATA_MODES]`,
  `[metadata.py:python_value]`, `[metadata.py:stable_int64_hash]`, `[metadata.py:numeric_metadata]`,
  `[metadata.py:apply_metadata_mode]`, `[metadata.py:MetadataEncoder]`, `[metadata.py:project_acoustic_metadata]`,
  `[metadata.py:EncodeAcousticMetadataTransform]`.
- **Waveform Augmentations (`waveform_augment.py`, `_signal.py`)**:
  - Picklable per-sample `HostTransform`s `[waveform_augment.py:RandomGain]`, `[waveform_augment.py:RandomTimeShift]`,
    `[waveform_augment.py:RandomCrop]`, `[waveform_augment.py:AdditiveNoise]`,
    `[waveform_augment.py:PolarityInversion]`, `[waveform_augment.py:RandomClipping]`,
    `[waveform_augment.py:DynamicRangeCompression]`, `[waveform_augment.py:RIRConvolution]`,
    `[waveform_augment.py:SpeedPerturb]`, `[waveform_augment.py:CodecSimulation]`.
  - Type aliases (`[waveform_augment.py:CodecKind]`, `[waveform_augment.py:NoiseKind]`,
    `[waveform_augment.py:ShiftMode]`), functional ops (`[waveform_augment.py:make_colored_noise]`,
    `[waveform_augment.py:random_gain]`, `[waveform_augment.py:time_shift]`, `[waveform_augment.py:random_crop]`,
    `[waveform_augment.py:additive_noise]`, `[waveform_augment.py:colored_noise]`,
    `[waveform_augment.py:polarity_inversion]`, `[waveform_augment.py:random_clipping]`,
    `[waveform_augment.py:dynamic_range_compression]`, `[waveform_augment.py:rir_convolution]`,
    `[waveform_augment.py:speed_perturb]`, `[waveform_augment.py:codec_simulation]`), and compilers
    `[waveform_augment.py:normalize_waveform_augment_specs]`, `[waveform_augment.py:build_waveform_augment_transforms]`,
    `[waveform_augment.py:apply_waveform_augmentations]`.
  - Shared pure-NumPy DSP and seeding helpers in `_signal.py` (`[_signal.py:SeedLike]`, `[_signal.py:_EPS]`,
    `[_signal.py:_resolve_rng]`, `[_signal.py:_as_tc]`, `[_signal.py:_restore_rank]`, `[_signal.py:_fit_length]`,
    `[_signal.py:_convolve_channels]`, `[_signal.py:_normalize_noise]`, `[_signal.py:_add_at_snr]`,
    `[_signal.py:_pink_noise]`, `[_signal.py:_colored_noise_from_rng]`, `[_signal.py:_quantize_unit]`,
    `[_signal.py:_mulaw_roundtrip]`, `[_signal.py:_compress_drc_db]`, `[_signal.py:_resize_time]`).
- **Subdirectories**:
  - `./sources/EGM.md`: DCASE 2025 Task 1 (`dcase2025:`) `RecordSource` and split-leakage guards (generic sources live
    in `justdata.sources`).
  - `./corruptions/EGM.md`: 18 pure-NumPy waveform/spectrogram corruptions and `AudioCorruptionTransform`.

## Invariants

- **Strict Host Import Firewall**: Zero `jax`, `jaxlib`, `scipy`, `tensorflow`, `torch`, `torchcodec`, or `grain`
  imports anywhere in `src/justdata/acoustic/host/**`. Optional native audio dependencies (`soundfile`, `soxr`, `av`)
  are imported strictly lazily inside decode/resample calls.
- **256 MiB Decoded Audio Budget**: `AudioDecoder` enforces `MAX_DECODED_AUDIO_SAMPLES = 67_108_864` (256 MiB of
  `float32`) by inspecting container headers first and reading in bounded chunks (`65_536` frames) before allocating the
  concatenated waveform, routing WAV/FLAC/OGG via `soundfile` and MP4/M4A/AAC/WebM containers via optional `av`
  (`allow_ffmpeg=True`). `decode_window` checks only the requested window against the budget (seeking with `soundfile`,
  falling back to PyAV via `[decoding.py:_UnseekableWindowError]` when the file has no seekable frame count; seeking the
  selected PyAV stream and discarding at most `min(MAX_DECODED_AUDIO_SAMPLES, max(max_samples, 2_000_000))` pre-roll
  samples); in-memory arrays (HF arrays, TFDS PCM, `wrap(...)` output) are checked whole against the resolved
  `max_samples` budget before windowing, since they are converted to `float32` in full; windows are validated once
  (non-negative finite seconds, `end > start`; a `0`/`None` start means `0.0` and a `0`/`None` end means the clip end,
  because float manifest columns encode a missing end as `0.0`) and never sliced twice.
- **Header Rate Wins, Then Fallbacks**: Encoded bytes, paths, and `{bytes, path}` payloads decode with a fallback rate
  used only when the container declares none: the payload's own rate, then its `"fallback_sample_rate"`, then the
  record's sample-rate field (`_decode_or_get_waveform(record_sample_rate=...)`, `AudioDecoder.decode_payload`,
  `DecodeAudioTransform`). A declared payload or record rate that contradicts the decoded header raises `ValueError`
  (`AudioDecoder.decode_payload`'s `fallback_sample_rate` argument is a fallback, not a declaration). After a PyAV seek,
  every frame must carry a timestamp.
- **Static Batching & STFT Safety**:
  - `AudioEvalViewsTransform` and default `SegmentWaveformTransform(allow_sliding=False)` (as compiled by `AudioPreset`)
    reject `sliding` / `duration_policy="sliding_windows"` in static batched pipelines (direct host-level sliding
    evaluation is exposed via `generate_eval_views`, `segment_waveform`, `make_eval_views(..., allow_sliding=True)`, and
    `SegmentWaveformTransform(..., allow_sliding=True)`) and reject unsupported `drop_short` / `min_duration`.
  - `segment.py` pads clips shorter than `n_fft // 2 + 1` via `ensure_min_reflect_length` when center-reflect STFT is
    used, computes static AST buffers via `ast_waveform_buffer_length`, emits `waveform_length`, and keeps
    `sample["metadata"]` scalar-valued for `ArrowRecordWriter` compatibility.
  - `normalize_waveform` explicitly rejects `"lufs"` because built-in deterministic normalization requires no loudness
    target.
- **Record-Addressed PCG64 Determinism**: Every stochastic `HostTransform` requires an explicit record-addressed
  `np.random.Generator` (raising `ValueError` if `rng=None`) and produces owned, contiguous `float32` `[T, C]` arrays.

## Side Effects

- `AudioDecoder.decode_file`, `AudioDecoder.decode_payload`, `decode_audio_file`, `decode_wav_file`,
  `decode_audio_payload`, `DecodeAudioTransform`, `adapt_acoustic_sample`, `AdaptAcousticRecordTransform`, and
  `PreprocessWaveformTransform` (via `_decode_or_get_waveform`) perform read-only local filesystem reads when given path
  or `{"path": ...}` payloads.
- All resampling, channel selection, standalone preprocessing helpers (`remove_dc_offset`, `normalize_waveform`,
  `clip_value`), segmentation, metadata projection, and waveform augmentation transforms are pure in-memory
  computations.

## Verification

- Adapters, decoding, resampling, channels, and preprocessing:
  `uv run pytest tests/acoustic/test_adapters_acoustic.py tests/acoustic/test_decoding.py tests/acoustic/test_resampling.py tests/acoustic/test_channel.py tests/acoustic/test_preprocessing.py`
- Segmentation, eval views, metadata, signal DSP, and waveform augmentations:
  `uv run pytest tests/acoustic/test_segment.py tests/acoustic/test_eval_views.py tests/acoustic/test_metadata.py tests/acoustic/test_signal.py tests/acoustic/test_waveform_augmentations.py`
- Import firewall: `uv run pytest tests/test_import_firewall.py`
