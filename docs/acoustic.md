# Acoustic Pipelines

`xylax.acoustic` is the audio modality package for Grain + NumPy host loading and pure-JAX device frontends,
augmentations, batch mixing, DCASE 2025 helpers, feature statistics, and audio corruption benchmarks — with **zero
`tensorflow`, `torch`, `torchcodec`, or `librosa`** in runtime dependencies.

The vision counterpart is [docs/vision.md](vision.md). Shared inventory, Arrow IPC caching, and replay contracts live in
[docs/inventory.md](inventory.md). Loading popular audio datasets is covered in [datasets.md](datasets.md), and the
figures on this page come from the `plot_*.py` scripts in [`examples/acoustic/`](../examples/README.md#figures), which
run one CC0 bird-call clip through `xylax.load`.

______________________________________________________________________

## 1. Why xylax owns audio frontends

Audio checkpoints assume exact frontend semantics: resampling, channel folding, segmentation, STFT windowing, mel scale,
log compression, feature normalization, tensor layout, and static shape. Owning the frontend inside a frozen, hashable
`AudioPreset` guarantees that training loops, evaluation loops, offline `CachePolicy` materialization,
`compute_feature_stats`, corruption benchmarks, and external-oracle golden tests execute the exact same pure-JAX math.

______________________________________________________________________

## 2. Acoustic canonical schema

Raw, host-preprocessed, and device acoustic samples use the keys defined in `xylax.acoustic.schema`:

| Key               | Meaning                                                                                                         |
| :---------------- | :-------------------------------------------------------------------------------------------------------------- |
| `waveform`        | Float32 waveform in time-major layout (`[T, C]` on host; `[B, T]` / `[B, T, C]` or `[B, V, ...]` when batched). |
| `sample_rate`     | Integer (`int32`) sample rate for `waveform`.                                                                   |
| `waveform_length` | Optional `int32` valid sample count (`WAVEFORM_LENGTH`) preserved across host framing for masked device math.   |
| `label`           | Optional class index, one-hot/multi-hot vector, text label, or event-frame target.                              |
| `features`        | Optional model frontend output (`STFT`, `Mel`, `LogMel`, `MFCC`, `PCEN`, `Kaldi fbank`, `AST`, `EfficientAT`).  |
| `duration`        | Optional clip or view duration in seconds.                                                                      |
| `metadata`        | Optional nested metadata (`dataset`, `split`, `example_id`, `clip_id`, `source_id`; DCASE adds `scene_label`).  |

An `event_frames` `label` must already be a dense `[T_frames, C]` array: `LabelTransformConfig` does not rasterize event
lists and raises `ValueError` when `num_frames`, `frame_hop_seconds`, `hop_length`, or `sample_rate` is set.

Shared engine coordinate leaves (`padding_mask`, `global_record_index`, `epoch`, `view`, `batch_index`) accompany every
batched `PipelineBundle` element.

______________________________________________________________________

## 3. Host/Device architecture and execution order

Every `AudioPreset` compiles via `spec.compile(mode, ...)` into a JAX-free `HostStage` (running in Grain workers) and a
pure-JAX `DeviceStage` (running on CPU/GPU/TPU):

```mermaid
flowchart TD
    Source["RecordSource<br/>hf: / tfds: / xylax.sources builders / from_dcase2025 / AdmittedInventory"]

    subgraph Host["HostStage: xylax.acoustic.host"]
        subgraph Preprocess["host_preprocess"]
            Decode["AudioDecoder<br/>soundfile + optional av"]
            Resample["float32 layout -> soxr resample"]
            Channel["channel strategy -> DC removal / peak or rms norm / clip"]
        end
        subgraph Augment["host_augment"]
            WaveAug["waveform corruptions / augmentations"]
            Segment["segmentation + padding + waveform_length<br/>or eval multi_crop views"]
        end
    end

    subgraph Device["DeviceStage: xylax.acoustic.device"]
        PreMix["pre-STFT WavMix or ASTMixWaveformsOp"]
        Branch{"frontend.name"}
        Frontend["STFT / Mel / LogMel / MFCC / PCEN / Kaldi / EfficientAT"]
        ASTFbank["ASTKaldiFbankOp -> ASTPadOrCropFbankOp"]
        CutStd{{"cutpoint: device_frontend"}}
        CutAST{{"cutpoint: device_frontend"}}
        Norm["RandomEQOp -> FeatureNormalizationOp"]
        SpecAug["SpecAugment + per-sample spectrogram augs"]
        Layout["ConvertAudioLayoutOp -> Patchout"]
        Mixers["AudioMixup / AudioCutMix / BatchMixStyle"]
        Finish["CastAudioDtypeOp -> PrepareAudioLabelsOp"]
        ASTAug["ASTSpecAugmentOp -> ASTNormalizeFbankOp -> ASTAddNoiseAndRollOp"]
        ASTFinish["ConvertAudioLayoutOp -> CastAudioDtypeOp -> PrepareAudioLabelsOp"]
    end

    Source --> Decode
    Decode --> Resample
    Resample --> Channel
    Channel --> WaveAug
    WaveAug --> Segment
    Segment -->|"one-way async H2D<br/>DevicePrefetcher"| PreMix
    PreMix --> Branch
    Branch -->|"standard frontends"| Frontend
    Branch -->|"ast_kaldi_fbank"| ASTFbank
    Frontend --> CutStd
    CutStd --> Norm
    Norm --> SpecAug
    SpecAug --> Layout
    Layout --> Mixers
    Mixers --> Finish
    ASTFbank --> CutAST
    CutAST --> ASTAug
    ASTAug --> ASTFinish
```

- The host stage runs in Grain workers with zero JAX, zero SciPy, and zero Torch. Host segmentation also sizes the AST
  static waveform buffer.
- The device stage is pure JAX, with `Precision.HIGHEST` on spectrum-by-mel and DCT matmuls. The AST fbank zero-masks
  frames past `valid_frames`, which is derived from `waveform_length`.
- Pre-STFT mixing, spectrogram augmentations, `Patchout`, batch mixers, and label smoothing apply only when
  `mode == "train"` or `AudioPreset.augment_eval=True`, and are all omitted when a multi-crop view axis is present.
  `WavMix` precedes standard frontends and `ASTMixWaveformsOp` precedes `ASTKaldiFbankOp`.
- `ConvertAudioLayoutOp` permutes to the preset `layout` (`bt`, `btc`, `btf`, `bft`, `bcft`, `btfc`) and renames
  `"features"` to `output_key`.
- Batch mixers are zero-collective over `[D, B_local]` and `padding_mask`-aware.
- `CastAudioDtypeOp` compiles only when `dtype != "float32"`. `PrepareAudioLabelsOp` is skipped when a label mixer
  (`WavMix`, `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`) already prepares the labels.

### Host decoding (`AudioDecoder`) and resampling (`soxr`)

- **Undecoded source payloads:** Sources emit undecoded audio, and `PreprocessWaveformTransform` decodes it on host.
  `hf:` / `xylax.sources.from_hf` use plain `datasets` (`[hf]` extra) and cast every `Audio` feature to `decode=False`,
  so Hugging Face never invokes `torchcodec`. `tfds:` / `from_tfds` emit encoded audio as
  `{"bytes", "fallback_sample_rate"}` (the fallback applies only when the container exposes no rate) and raw PCM as
  `{"array", "sampling_rate"}`, range-checking `int64` PCM into `int16`. `soundfile`/`soxr`/`av` are imported lazily
  only when decoding records. Sources are covered in
  [Record sources and manifest formats](#record-sources-and-manifest-formats).
- **Input keys:** Full `AudioPreset` plans start with `SelectInputKeys`, which keeps only `waveform`, `audio`, `path`,
  `sample_rate` / `sampling_rate`, `original_sample_rate`, `start_time`, `end_time`, `duration`, `label`, and `metadata`
  (plus the `ast_mix_*` keys for AST presets) and requires one of `waveform`, `audio`, or `path`. Rename other columns
  with a source builder's `columns=` mapping.
- **`PreprocessWaveformTransform`:** Decodes `waveform`, `audio` (bytes, path, or `{"array", "sampling_rate"}`), or
  `path` inputs. When `start_time` / `end_time` (seconds) are present, `AudioDecoder.decode_window` seeks and decodes
  only that window; a missing or `0` bound means the clip start or end, and `end_time <= start_time` otherwise raises
  `ValueError`. It moves the `path` (plus `filename`) and window transport keys into `metadata`, and normalizes `label`:
  integers become `int64`, floats `float32`, integer lists `int64` arrays, and mixed int/float lists `float32` arrays.
  String, bytes, and bool labels raise `TypeError`; map string labels to indices with a builder's `class_to_index=`.
- **Sample-rate authority:** For bytes or path audio, the decoded container header rate is authoritative.
  `adapt_acoustic_sample` and `PreprocessWaveformTransform` raise `ValueError` when a declared record-level
  `sample_rate` / `sampling_rate` or payload rate contradicts it. In-memory arrays use their declared payload or record
  rate and raise `ValueError` without one.
- **`AudioDecoder` (`xylax.acoustic.host.decoding`):** Routes WAV, FLAC, OGG, AIFF, AU, CAF, RF64, and W64 through
  GIL-releasing `soundfile` (`libsndfile`, in `[acoustic]`), and optionally MP4, M4A, AAC, WebM, Opus, MKV, MKA, WMA,
  and MOV through `av` (PyAV, in `[acoustic-ffmpeg]`). `AudioDecoder` enforces a **256 MiB / 67,108,864 total `float32`
  sample budget** (`MAX_DECODED_AUDIO_SAMPLES = 67_108_864`) via header inspection and bounded chunk reads, raising
  `ValueError` on over-budget input instead of truncating it. `max_samples` on the acoustic decoders, transforms,
  helpers, and sources may only lower this budget; a larger value raises `ValueError`.
- **Resampling (`xylax.acoustic.host.resampling`):** `AudioPreprocessConfig.resampler` accepts
  `Literal["soxr", "identity"] = "soxr"`. All 34 built-in presets use GIL-releasing `soxr` (`libsoxr`) and handle
  multichannel `[T, C]` waveforms directly. The `soxr` quality is the `ResampleQuality` alias (`"QQ"`, `"LQ"`, `"MQ"`,
  `"HQ"`, `"VHQ"`, default `"HQ"`); `resample_waveform`, `resample_sample`, and `ResampleAudioTransform` reject any
  other value with `ValueError` before resampling, including equal-rate and empty inputs.
- **Waveform normalization:** Supports `"none"`, `"peak"`, and `"rms"` (pure NumPy). `"lufs"` is part of the
  `WaveformNormalization` alias, so `AudioPreprocessConfig` and `AudioPreset` accept and hash it, but
  `spec.compile(...)` raises `ValueError` when it builds `PreprocessWaveformTransform`.

### Segmentation, `waveform_length`, AST buffering, and `eval_views`

- `SegmentStrategyConfig.pad_position` (`"right"`, `"center"`, `"random"`) applies consistently across `"zero"`,
  `"repeat"`, and `"reflect"` padding. Short clips below `n_fft // 2 + 1` are zero-padded up to the minimum reflect
  length so centered STFT padding uses reflection. `efficientat_logmel` drops one sample for pre-emphasis before
  centring, so a clip of exactly `n_fft // 2 + 1` samples reaches the pad with `n_fft // 2` and
  `reflect_or_constant_pad` pads with zeros instead.
- Host framing emits `waveform_length: int32` (`WAVEFORM_LENGTH`) recording the valid sample span before right-padding.
- **AST static buffer & `valid_frames` masking:** For `ast_kaldi_fbank` presets, host framing sizes the static waveform
  buffer to `T = max(int(round(input_duration * sr)), (target_length - 1) * hop_length + win_length)` and sets
  `waveform_length = min(raw_len, T)` for `"zero"` padding and `T` for `"repeat"`/`"reflect"` padding of a non-empty
  clip, in every segment mode including `"full"`. On device, `ast_kaldi_fbank` computes DC mean removal strictly over
  `[0, waveform_length)` and zero-masks frames past `valid_frames = (waveform_length - win_length) // hop_length + 1` to
  `0.0` (matching AST's `ZeroPad2d` semantics rather than emitting `log(eps)`).
- **`eval_views` contract:**
  - `eval_mode="multi_crop"` runs per-sample on host emitting `[V, T]` / `[V, T, C]` (batched `[B, V, ...]`) while each
    device op handles `V` itself (`AcousticFrontendOp`, `ASTKaldiFbankOp`, and `EfficientATLogMelOp` key on
    `has_view_axis` or a rank-4 waveform, `ConvertAudioLayoutOp`, `FeatureNormalizationOp`, and `ASTPadOrCropFbankOp` on
    input rank, and device augmentations, batch mixers, and label smoothing are omitted under `has_view_axis`, even with
    `augment_eval=True`; `DeviceStage` adds no `vmap`) with zero startup scan.
  - Views apply only when `segment.duration_policy="none"`. Any other policy (`keep_1s`, `pad_to_model_duration`,
    `repeat_pad_to_model_duration`, `tile_to_model_duration`) takes precedence and silently ignores
    `eval_mode="multi_crop"`. This affects the 8 `dcase2025_task1_*` presets other than `dcase2025_task1_native_44k_1s`,
    which emit one view per clip.
  - `eval_mode="sliding"` and `duration_policy="sliding_windows"` have data-dependent view counts and are supported only
    via direct host helpers (`xylax.acoustic.host.eval_views.generate_eval_views`,
    `make_eval_views(..., allow_sliding=True)`, `xylax.acoustic.host.segment.segment_waveform`, and
    `SegmentWaveformTransform(..., allow_sliding=True)`); static batched `PipelineBundle`s reject
    `duration_policy="sliding_windows"` in either mode, and with `duration_policy="none"` reject `eval_mode="sliding"`
    in eval and `train_mode="sliding"` in train, with `ValueError`.
  - `drop_short=True` and non-`None` `min_duration` remain rejected during `SegmentStrategyConfig` validation.
  - Evaluation views come only from `segment.eval_mode` and `segment.num_views`; `AudioPreset.eval_views` is kept for
    serialization and a non-empty mapping raises `ValueError`.

### Pure-JAX device frontends, pre-STFT mixing, and `CachePolicy` cutpoints

- Static Hann/Povey/Hamming/rectangular windows, Kaldi/Slaney/HTK/Torchaudio/EfficientAT mel filterbanks, and MFCC
  DCT-II bases are precomputed in host `np.float64` before casting to `jnp.float32`. All spectrum-by-mel and DCT matmuls
  enforce `precision=jax.lax.Precision.HIGHEST` to prevent Ampere/TPU TF32 drift.
- `"slaney"` mel filterbanks (`MelConfig.filterbank_impl="slaney"`, used by `panns_frontend()`) compute piecewise
  linear-below-1000 Hz / log-above-1000 Hz edges with exact Slaney area normalization in pure NumPy/JAX (zero
  `librosa`).
- `filterbank_impl` fixes the mel scale and normalization, so `MelConfig` raises `ValueError` unless `mel_scale` and
  `mel_norm` match it: `"slaney"` requires `mel_scale="slaney"` and `mel_norm="slaney"`; `"htk"` requires
  `mel_scale="htk"` with either norm; `"kaldi_compatible"`, `"torchaudio"` (same weights as `"kaldi_compatible"`), and
  `"efficientat_kaldi"` require `mel_scale="htk"` and `mel_norm="none"`.
- Pre-STFT `WavMix` (updating `waveform_length = jnp.maximum(len_a, len_b)`) and `ASTMixWaveformsOp` execute *before*
  STFT/fbank inside `DeviceStage`. All batch mixers (`WavMix`, `AudioMixup`, `AudioCutMix`, `BatchMixStyle`) use
  fixed-step Marsaglia-Tsang `xylax.jax.mixing.sample_beta` via `apply_scoped_batch_mix` for zero cross-device HLO
  collectives under `mixing_scope="per_device"`. `build_acoustic_device_stage` compiles no `WavMix`, `AudioMixup`, or
  `AudioCutMix` for a `wavmix`, `mixup`, or `cutmix_spec` spec with `prob <= 0.0`, so labels still go through
  `PrepareAudioLabelsOp` and the label smoothing passes to the next active mixer.
- **Stage-typed caching (`CachePolicy`):** Acoustic plans support all three cutpoints (`"host_preprocessed"`,
  `"host_ready"`, `"device_frontend"`). With `cutpoint="auto"`, stochastic host augmentation stops at
  `"host_preprocessed"`, deterministic-host pipelines with pre-STFT mixing (`WavMix` or `ASTMixWaveformsOp`) stop at
  `"host_ready"`, and deterministic-host pipelines without pre-STFT mixing cache `"device_frontend"` via `xylax.jax.etl`
  (reloading directly into post-frontend normalization, spectrogram augmentation, layout conversion, `Patchout`, and
  batch mixing; multi-host jobs build `"device_frontend"` caches on node-local SSD or reuse pre-materialized ones).

[`plot_frontends.py`](../examples/acoustic/plot_frontends.py) runs one clip through EfficientAT, AST, CED and PANNs
frontends and through MFCC and PCEN variants of a generic preset. Each preset keeps its own sample rate, clip length,
mel scale, and normalization, so the panels differ in size and value range:

![One bird-call clip through the EfficientAT, AST, CED, PANNs, MFCC, and PCEN frontends](assets/acoustic-frontends.jpg)

______________________________________________________________________

## 4. Choosing a preset and loading data

All 34 built-in acoustic presets are registered when importing `xylax.acoustic` (see [docs/presets.md](presets.md) for
the complete catalog and frontend parameters):

| Use case                                              | Presets                                                                                                                                   |
| :---------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| EfficientAT or DyMN 32 kHz log-mel checkpoints        | `efficientat_32k_10s_logmel128`, `dymn_32k_10s_logmel128`, or `dcase2025_task1_{efficientat,dymn}_32k_1s` (+ EfficientAT-only 10 s pads). |
| PaSST encoders (model-side token Patchout)            | `passt_32k_10s_logmel128` or `dcase2025_task1_passt_32k_1s` (+ 10 s zero/repeat pad variants).                                            |
| AST 16 kHz Kaldi fbank checkpoints (`YuanGongND/ast`) | `ast_audioset_16k_10s_fbank128`, `ast_esc50_16k_5s_fbank128`, `ast_speechcommands_16k_1s_fbank128`.                                       |
| CED 16 kHz 64-mel Hugging Face checkpoints            | `ced_{tiny,mini,small,base}_16k_logmel64`, `dcase2025_task1_ced_16k_1s`.                                                                  |
| PANNs Cnn14 16/32 kHz 64-mel (`slaney`) checkpoints   | `panns_cnn14_16k_10s_logmel64`, `panns_cnn14_32k_10s_logmel64`.                                                                           |
| Whisper and BEATs encoders                            | `whisper_16k_30s_logmel80`, `whisper_16k_30s_logmel128`, `beats_16k_10s_fbank128`.                                                        |
| Generic waveform or log-mel experiments               | `audio_default_16k_waveform`, `audio_default_32k_logmel64`, `audio_default_32k_logmel128`, `audioset_*`, `dcase2025_task1_native_44k_1s`. |

Inspect a preset and load a `PipelineBundle`:

```python
import xylax
import xylax.acoustic  # registers all 34 acoustic presets
from xylax.acoustic import AudioPreset
from xylax.acoustic.datasets import from_dcase2025
from xylax.core import LoaderOptions

spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
print(spec.preset_hash())  # 64-char SHA-256 hex of "xylax.preset.v1:" + canonical JSON

bundle = xylax.load(
    from_dcase2025("/path/to/dcase", split="dev_train_25"),
    spec,
    loader_options=LoaderOptions(
        global_batch_size=64,
        mode="train",
        seed=0,
        metadata_mode="numeric_only",
    ),
)

with bundle.iter_ready(epoch=0) as batches:
    batch = next(iter(batches))
    features = batch["features"]
    labels = batch["label"]
    padding_mask = batch["padding_mask"]
```

AST presets compile directly through `AudioPreset` (the v1 `ast_pipeline` helper is removed):

```python
import xylax
import xylax.acoustic
from xylax.acoustic import AudioPreset
from xylax.core import LoaderOptions

ast_spec = AudioPreset.from_preset("ast_audioset_16k_10s_fbank128")
bundle = xylax.load(
    "hf:my-org/audioset",
    ast_spec,
    split="validation",
    loader_options=LoaderOptions(global_batch_size=16, mode="eval"),
)
# Output batch["features"] has static shape (16, 1024, 128), batch["label"] has shape (16, 527).
```

For operation-exact AST waveform mixup, supply `AST_MIX_WAVEFORM`, `AST_MIX_LABEL`, and `AST_MIX_LAMBDA` fields in input
samples; `AudioPreset.compile("train")` orders `ASTMixWaveformsOp` -> `ASTKaldiFbankOp` -> `ASTPadOrCropFbankOp`
(`cutpoint="device_frontend"`) -> `ASTSpecAugmentOp` -> `ASTNormalizeFbankOp` -> `ASTAddNoiseAndRollOp` ->
`ConvertAudioLayoutOp` -> optional `CastAudioDtypeOp` -> optional `PrepareAudioLabelsOp`. AST presets take device
augmentations only from the `train_augment["ast"]` keys `freqm`, `timem`, `noise`, and `mixup`; compiling one that also
carries generic spectrogram or batch augmentation specs (`spec_augment`, `patchout`, `mixup`, `wavmix`, ...) raises
`ValueError` in either mode, as does a `raw_waveform` preset carrying spectrogram augmentation specs.

All 12 frozen augmentation config dataclasses (`RandomGainConfig`, `RandomTimeShiftConfig`, `AdditiveNoiseConfig`,
`RandomClippingConfig`, `DynamicRangeCompressionConfig`, `RIRConvolutionConfig`, `SpeedPerturbConfig`,
`CodecSimulationConfig`, `AudioMixupConfig`, `AudioWavMixConfig`, `AudioCutMixSpecConfig`, `AudioBatchMixStyleConfig`)
live in `xylax.acoustic.configs` and are re-exported from `xylax.acoustic`. `RIRConvolutionConfig` rejects a non-`None`
`rir_dataset` at construction because dataset loading is not implemented; pass explicit impulse responses to
`RIRConvolution(rir=...)`.

### Configuring augmentations (`train_augment`)

`AudioPreset.train_augment` is a mapping that `spec.compile(mode)` reads. Augmentations and label smoothing apply only
when `mode == "train"` or `AudioPreset.augment_eval=True`, and never under a multi-crop view axis, so multi-crop eval
views keep unsmoothed labels even with `augment_eval=True`. Eval mode with the default `augment_eval=False` ignores
them.

| Group                    | Names (aliases)                                                                                                                                                                                                                   | Where it runs                                                                   |
| :----------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------ |
| `waveform` (host)        | `random_gain`, `time_shift` (`random_time_shift`), `random_crop`, `additive_noise`, `colored_noise`, `polarity_inversion`, `random_clipping`, `dynamic_range_compression`, `rir_convolution`, `speed_perturb`, `codec_simulation` | `HostStage.augment`, before segmentation                                        |
| `spectrogram` (device)   | `spec_augment` (`specaugment`), `frequency_mask`, `time_mask`, `spectrogram_time_roll`, `mel_bin_shift`, `time_frequency_erasing`, `random_eq`, `patchout` (`passt_patchout`)                                                     | After `FeatureNormalizationOp`; `random_eq` before it; `patchout` after layout  |
| `batch` (device)         | `wavmix`, `mixup`, `cutmix` (`cutmix_spec`), `batch_mixstyle` (`mixstyle`), `frequency_mixstyle`                                                                                                                                  | `wavmix` before the frontend; the others after layout conversion and `Patchout` |
| `ast` (AST presets only) | `freqm`, `timem`, `noise`, `mixup`                                                                                                                                                                                                | `ASTMixWaveformsOp`, `ASTSpecAugmentOp`, `ASTAddNoiseAndRollOp`                 |

Write each augmentation as a top-level key whose value is one of:

- a mapping of keyword arguments;
- `True`, for the defaults;
- `None` or `False`, to disable it;
- a config dataclass such as `RandomGainConfig(prob=0.3)`.

Alternatively, group them under `"waveform"`, `"spectrogram"`, or `"batch"`, as a mapping or as a list of
`{"name": ..., **kwargs}` dicts. A group key replaces the top-level keys of that group. Top-level keys that match no
name are ignored. Inside a group key, an unknown name raises `ValueError`.

`random_eq` boosts or cuts `num_bands` random frequency bands by a gain drawn from `[min_db, max_db]` dB of signal
level. It runs on the unnormalized frontend output, where that gain is exact: an offset of `gain * power / 20` decades
in `log` / `log10` / `db` features (`power` from `frontend.stft`), or a factor of `10 ** (gain * power / 20)` on
`stft_magnitude` and `mel_power`. PCEN and MFCC features have no fixed dB scale, so `random_eq` raises `ValueError` on
them.

```python
from xylax.acoustic import AudioPreset

spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s").replace(
    train_augment={
        "random_gain": {"prob": 0.5, "min_db": -6.0, "max_db": 6.0},
        "time_shift": {"prob": 0.5},
        "spec_augment": {"freq_mask_max_width": 16, "time_mask_max_width": 20},
        "mixup": {"alpha": 0.3, "prob": 0.5},
        "frequency_mixstyle": {"alpha": 0.4, "prob": 0.4},
    },
)
plan = spec.compile("train")
# Host augment: RandomGain -> RandomTimeShift -> SegmentWaveformTransform
# Device: EfficientATLogMelOp -> FeatureNormalizationOp -> SpecAugment -> ConvertAudioLayoutOp
#         -> AudioMixup -> BatchMixStyle
```

[`plot_augmentations.py`](../examples/acoustic/plot_augmentations.py) draws several training views per row: host
waveform augmentations (gain, time shift, pink noise), then device SpecAugment, time roll with mel-bin shift,
time-frequency erasing, and random EQ, all on one colour scale:

![Training views of one clip under host waveform augmentations and device spectrogram augmentations](assets/acoustic-augmentations.jpg)

### Record sources and manifest formats

`xylax.load(source, spec, *, split=None, ...)` takes a catalog URI string with a required keyword `split=`, or any
`RecordSource` with `split=None` (or a homogeneous sequence of either). Importing `xylax.acoustic` registers these URI
loaders; local files have no URI prefix and are built in Python with `xylax.sources` (see
[docs/sources.md](sources.md)):

- **`hf:<repo>[?config=<name>&revision=<rev>]`**
  - Needs the `[hf]` extra. The same loader serves vision and acoustic datasets.
  - Loads each split with `datasets.load_dataset(repo, config, split=split, revision=revision, cache_dir=...)`. The
    cache directory is `<data_dir>/hf`, or `~/.cache/xylax/hf` without `data_dir`.
  - Columns pass through unchanged, so an `AudioPreset` reads the `audio` column and an optional numeric `label`
    (Hugging Face `ClassLabel` columns are already integers).
  - Any other URI option raises `ValueError`. Rename columns and map string labels in Python with
    `xylax.sources.from_hf`, which takes the same `split`, `config_name`, `revision`, and `data_dir` plus `columns=`
    (`{target: source}`) and `class_to_index=`:

```python
import xylax
import xylax.acoustic
from xylax.acoustic import AudioPreset
from xylax.core import LoaderOptions
from xylax.sources import from_hf

source = from_hf(
    "my-org/clips",
    split="train",
    columns={"audio": "wav", "label": "scene"},
    class_to_index={"indoor": 0, "outdoor": 1},
)
bundle = xylax.load(
    source,
    AudioPreset.from_preset("audio_default_32k_logmel64"),
    loader_options=LoaderOptions(global_batch_size=32, mode="eval"),
)
```

- **`tfds:<name>`:** Reads an already prepared TFDS split from `<data_dir>/tfds` (`~/.cache/xylax/tfds` without
  `data_dir`) and never downloads or prepares data. Needs the `[tfds-audio]` extra, because TFDS restores `Audio`
  features only with TensorFlow (see [TensorFlow and Audio datasets](sources.md#tensorflow-and-audio-datasets)).

- **`xylax.sources.from_folder(root, *, split=None, layout="auto", classes=None, ...)`**

  - Indexes audio (and other media) files under `root`, or `root/<split>` when `split` is set. Dotfiles are skipped and
    symlinks rejected unless `allow_symlinks=True`.
  - A `<class>/<file>` tree emits `path` plus an `int64` `label`, with class indices from `classes`, the sorted class
    directories across sibling split directories when `split` is set, or the sorted class directories. A flat directory
    emits `path` only. `layout="auto"` infers which and rejects ambiguous trees.
  - Metadata carries `filename` (plus `class_name` / `class_index` for class trees), and `example_id` is the POSIX path
    relative to `root`.

- **`xylax.sources.from_manifest(path, *, split=None, base_dir=None, split_column="split", columns=None, class_to_index=None, ...)`**

  - Reads a `.csv`, `.tsv`/`.tab`, or `.jsonl` manifest (or pass `format=`). The dataset name defaults to the manifest
    file stem.
  - Column names are arbitrary: `columns={"path": "filename", "label": "target"}` maps manifest columns to the canonical
    keys. Path columns (named or mapped to `path` or `audio`) resolve against `base_dir`, which defaults to the
    manifest's directory, and may not escape it unless `allow_external_paths=True`.
  - A manifest whose `split_column` is filled requires `split=...`, and one that mixes rows with and without a split
    value raises `ValueError`. Pass another `split_column` (for example `"fold"`) to split on it.
  - Integer `label` cells stay `int64`. String labels need `class_to_index`, or `PreprocessWaveformTransform` raises
    `TypeError`.
  - Optional `start_time` / `end_time` columns in seconds select a window that the host decoder seeks to via
    `AudioDecoder.decode_window`. Empty values keep the whole file.

```text
path,label,split,start_time,end_time
audio/dog_001.wav,dog,train,,
audio/cat_004.wav,cat,train,0.0,4.0
audio/dog_009.wav,dog,test,,
```

```python
import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic import AudioPreset
from xylax.core import LoaderOptions
from xylax.sources import from_folder, from_manifest

# <root>/train/<class>/<file> trees
folder_source = from_folder("/path/to/dataset/audio", split="train")

manifest_source = from_manifest(
    "/path/to/dataset/manifest.csv",
    split="train",
    class_to_index={"dog": 0, "cat": 1},
)
bundle = xylax.load(
    manifest_source,
    AudioPreset.from_preset("audio_default_32k_logmel64"),
    loader_options=LoaderOptions(global_batch_size=32, mode="train", seed=0),
)
```

`examples/acoustic/esc50_and_speech_commands.py` loads ESC-50 folds with `from_manifest(..., split_column="fold")` and
Speech Commands with `from_hf`.

- **`from_dcase2025(root, *, split, manifest=None)`:** the DCASE 2025 Task 1 release you downloaded, from
  `xylax.acoustic.datasets`. See [docs/dcase2025.md](dcase2025.md#manifest-format) for discovery rules and columns.

`from_manifest` and `from_dcase2025` both reject manifests that mix rows with and without a split value. The removed
`hf_audio:` and `local_audio:` prefixes raise `ValueError` that points at `hf:` and the `xylax.sources` builders.
`CachePolicy`, `load_replay_epoch`, and spectrogram corruption caching need a source with a digest: the builders above
produce verified sources, while unverified ones (for example `wrap(...)` with an `adapter` and no `fingerprint`) raise
`CacheError` / `ReplayError` with `"unverified_source_provenance"`.

### Dataset catalog (`DATASET_REGISTRY`)

`xylax.acoustic` also registers five `DatasetInfo` entries in `xylax.core.DATASET_REGISTRY`:

| Name              | Task type                           | Default preset                     |
| :---------------- | :---------------------------------- | :--------------------------------- |
| `urbansound8k`    | `audio_classification_single_label` | `urbansound8k_32k_4s_logmel128`    |
| `esc50`           | `audio_classification_single_label` | `esc50_32k_5s_logmel128`           |
| `speech_commands` | `audio_classification_single_label` | `speechcommands35_16k_1s_waveform` |
| `audioset`        | `audio_classification_multi_label`  | `audioset_32k_10s_logmel128`       |
| `dcase2025_task1` | `audio_classification_single_label` | `dcase2025_task1_native_44k_1s`    |

The registry is a metadata catalog: `xylax.load()` resolves names only through registered URI source loaders, so none of
these names load. `"dcase2025_task1"` carries `builder="xylax.acoustic.datasets.from_dcase2025"`, and loading it by name
raises a `ValueError` that points there. Load `"esc50"`, `"speech_commands"`, and `"audioset"` through `hf:` or a
`xylax.sources` builder (`from_hf`, `from_folder`, `from_manifest`).

______________________________________________________________________

## 5. DCASE 2025 split safety and feature statistics

DCASE 2025 Task 1 helpers in `xylax.acoustic.dcase2025` separate source training splits (`dev_train_25`) from target
evaluation splits (`dev_test`, `eval`). `xylax.acoustic.stats.compute_feature_stats` requires a single-host
(`process_count == 1`), eval-mode (`mode="eval"`) `PipelineBundle`, checks split safety via `assert_stats_allowed`, and
defaults to `feature_key="features"`, `axes=("time",)`, `groupby="device"`, and `cutpoint="device_frontend"`.

- **Return value:** a dict keyed by group value (`"all"` when `groupby=None`). Each value is
  `{"mean", "std", "count", "axes", "feature_key"}`, with `float32` `mean`/`std`.
- **Shape at the default cutpoint:** at `cutpoint="device_frontend"` the features are canonical `[B, T, F, C]`, so
  reducing over time gives `[F, C]`, e.g. `(128, 1)` for EfficientAT.
- **`groupby` on non-DCASE sources:** the default `groupby="device"` raises `KeyError` when the source metadata has no
  `device` key, as with `hf:` and `xylax.sources` builders. Pass `groupby=None` or a key the source provides.
- **`make_source_dataset` split checks:** it defaults to `allow_stats=True`, which runs `assert_stats_allowed(split)`.
  On `dev_test` / `eval` that raises `SplitLeakageError`, and on a split name outside the DCASE table (e.g. `"train"`)
  it raises `ValueError`. Pass `allow_stats=False` for non-DCASE splits.

See [docs/dcase2025.md](dcase2025.md) for complete examples.

______________________________________________________________________

## 6. Metadata modes and sidecars

`LoaderOptions.metadata_mode` (`"numeric_only"` by default, `"none"`, or host-only `"full"`) and `MetadataSidecar` joins
work as for vision and are described in [inventory.md](inventory.md#metadata-sidecars). `view_id` is reserved in record
metadata: it always comes from `PipelinePlan.view_descriptors`, so a record carrying a `view_id` key raises `ValueError`
under `metadata_mode="numeric_only"`.

______________________________________________________________________

## 7. Golden compatibility tests

The acoustic golden suite covers AST, EfficientAT/DyMN, PaSST, Hugging Face CED, PANNs Cnn14, Whisper and BEATs. It
checks frontend values against external oracles. See [golden_tests.md](golden_tests.md) for reproduction commands and
the 30-test report guard.

______________________________________________________________________

## 8. Audio corruption benchmark

All 18 per-sample audio corruption operators live once in pure NumPy under `xylax.acoustic.host.corruptions` (zero
`scipy`, zero JAX duplication), whose operator submodules register them. `xylax.acoustic.corruptions` (and lazily
`xylax.acoustic`) re-exports the registry helpers (`apply_audio_corruption`, `get_audio_corruption`,
`has_audio_corruption`, `list_audio_corruptions`, `list_audio_corruption_versions`, `register_audio_corruption`)
alongside `create_audio_corruption_datasets`, but no operator function.

The 18 built-ins are all version `2.0.0` and take integer severities `1..5` (`ValueError` otherwise). "Random" means
`corruption_uses_randomness(name)` is `True`: the corruption draws from the record-addressed host RNG. "Any rank" means
`corruption_max_input_rank(name)` is `None`. The other operators accept only per-example `[T]` or `[T, C]` inputs, a max
rank of `2`.

| Module (`host.corruptions.*`) | Corruption                  | Random | Input rank |
| :---------------------------- | :-------------------------- | :----: | :--------- |
| `codec`                       | `codec_compression`         |   no   | any        |
| `codec`                       | `resampling_degradation`    |   no   | `<= 2`     |
| `device`                      | `device_ir`                 |   no   | `<= 2`     |
| `dynamics`                    | `clipping`                  |   no   | any        |
| `dynamics`                    | `dynamic_range_compression` |   no   | any        |
| `filters`                     | `band_pass`                 |   no   | `<= 2`     |
| `filters`                     | `equalization_tilt`         |   no   | `<= 2`     |
| `filters`                     | `high_pass`                 |   no   | `<= 2`     |
| `filters`                     | `low_pass`                  |   no   | `<= 2`     |
| `noise`                       | `additive_white_noise`      |  yes   | any        |
| `noise`                       | `additive_pink_noise`       |  yes   | `<= 2`     |
| `noise`                       | `additive_brown_noise`      |  yes   | `<= 2`     |
| `noise`                       | `background_noise`          |  yes   | `<= 2`     |
| `reverb`                      | `reverb_rir`                |  yes   | `<= 2`     |
| `timefreq`                    | `packet_dropout_gaps`       |  yes   | `<= 2`     |
| `timefreq`                    | `pitch_shift`               |   no   | `<= 2`     |
| `timefreq`                    | `time_stretch`              |   no   | `<= 2`     |
| `registry`                    | `identity`                  |   no   | any        |

`pitch_shift` and `time_stretch` change pitch and tempo independently, like `librosa.effects.pitch_shift` and
`librosa.effects.time_stretch` (which they match to float32 precision): a phase vocoder over a 2048-sample, 512-hop Hann
STFT, plus `soxr` resampling for the pitch shift. `pitch_shift` raises the pitch by 0.5–4 semitones (config `semitones`,
`sample_rate`) and keeps the timing; `time_stretch` slows the content by a factor of 1.02–1.35 (config `factor`) at
unchanged pitch, then crops it back to the input length. Phase vocoding smears transients over about one frame, so both
add mild "phasiness" on top of the intended change.

[`plot_corruptions.py`](../examples/acoustic/plot_corruptions.py) shows 11 of the 18 operators at every severity, as the
log-mel spectrograms a model would see:

![Log-mel spectrograms of one clip under 11 audio corruptions at severities 1 to 5](assets/acoustic-corruptions.jpg)

`create_audio_corruption_datasets` returns one `PipelineBundle` for a single corruption name and a list in input order
for a sequence. It supports two domains:

- `corruption_domain="waveform"` (default): injects `AudioCorruptionTransform` into `HostStage.augment` before
  segmentation and device frontends. Every per-corruption `load()` shares one corruption-independent base
  `cache: CachePolicy`: `cutpoint="auto"` resolves to `"host_preprocessed"`, and an explicit `"host_ready"` or
  `"device_frontend"` raises `ValueError`.
- `corruption_domain="spectrogram"`: requires `loader_options.mode == "eval"`, `topology.process_count == 1`, and
  exactly one of `cache: CachePolicy` or `cache_dir: str | os.PathLike[str]` (defaulting `cache_dir` to a 32 GiB /
  1M-example `CachePolicy` at `Path(cache_dir) / "spectrogram_base"`); a caller `cache` must use `cutpoint="auto"`
  (`ValueError` otherwise) because the base always stores the full deterministic eval output. As with `load()`, the base
  cache path's parent directory (`cache_dir` itself when `cache_dir` is given) must already exist, or the build raises
  `CacheError("invalid_path")`; no directory is created. It materializes the full deterministic eval `DeviceStage` once
  via `xylax.jax.etl`, applies host NumPy `apply_audio_corruption` to the spectrogram feature key, and attaches an empty
  `DeviceStage(())` to each returned `PipelineBundle`. Before materializing, it raises `ValueError` when the compiled
  eval device schema lacks the feature key or when a corruption's `corruption_max_input_rank` (exported by
  `xylax.acoustic.host.corruptions`) is below the per-example feature rank: `identity`, `clipping`,
  `dynamic_range_compression`, `codec_compression`, and `additive_white_noise` accept any rank, while the other 13
  built-ins accept only `[T]` or `[T, C]`, as does any operator registered without
  `register_audio_corruption(..., max_input_rank=...)` (default `2`), so they reject rank-3 features such as `bcft` and
  `btfc` layouts.

```python
import xylax
import xylax.acoustic
from xylax.acoustic import AudioPreset
from xylax.acoustic.corruptions import create_audio_corruption_datasets
from xylax.acoustic.datasets import from_dcase2025
from xylax.core import LoaderOptions

spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
bundles = create_audio_corruption_datasets(
    from_dcase2025("/path/to/dcase", split="dev_test"),
    spec,
    corruption_types=["additive_white_noise", "clipping"],
    severity=3,
    loader_options=LoaderOptions(global_batch_size=64, mode="eval", seed=0),
)
```

______________________________________________________________________

## 9. Vision/acoustic parity guarantees

The default suite enforces identical core contracts across both modalities; `tests/test_cross_modal_parity.py` runs the
shared ones side by side:

| Capability                                      |            Vision |                                Acoustic |
| :---------------------------------------------- | ----------------: | --------------------------------------: |
| Acyclic `xylax.jax -> xylax.core` firewall      |          required |                                required |
| `xylax.preset.v1:` hashable `PipelineSpec`s     |          required |                                required |
| Metadata propagation & `MetadataSidecar` views  |          required |                                required |
| Deterministic eval views & `padding_mask`       |          required |                                required |
| Record-/coordinate-addressed deterministic RNG  |          required |                                required |
| Zero-collective `[D, B_local]` `per_device` mix |          required |                                required |
| Auto-gated stage-typed Arrow IPC caching        |          required |                                required |
| Committed-batch `ReplayState` resume            |          required |                                required |
| Corruption `PipelineBundle` builders            |          required |                                required |
| External-oracle golden certification            | Poisson (3 tests) | 5 frontend families + policy (23 tests) |
