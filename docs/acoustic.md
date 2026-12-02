# Acoustic Pipelines

`justdata.acoustic` is the audio modality package for Grain + NumPy host loading and pure-JAX device frontends,
augmentations, batch mixing, DCASE 2025 helpers, feature statistics, and audio corruption benchmarks — with **zero
`tensorflow`, `torch`, `torchcodec`, or `librosa`** in runtime dependencies.

The vision counterpart is [docs/vision.md](vision.md). Shared inventory, Arrow IPC v2 caching, and replay contracts live
in [docs/inventory.md](inventory.md).

______________________________________________________________________

## 1. Why justdata owns audio frontends

Audio checkpoints assume exact frontend semantics: resampling, channel folding, segmentation, STFT windowing, mel scale,
log compression, feature normalization, tensor layout, and static shape. Owning the frontend inside a frozen, hashable
`AudioPreset` guarantees that training loops, evaluation loops, offline `CachePolicy` v2 materialization,
`compute_feature_stats`, corruption benchmarks, and external-oracle golden tests execute the exact same pure-JAX math.

______________________________________________________________________

## 2. Acoustic canonical schema

Raw, host-preprocessed, and device acoustic samples use the keys defined in `justdata.acoustic.schema`:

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
    Source["RecordSource<br/>hf_audio: / local_audio: / dcase2025: / dcase2025_task1 / AdmittedInventory"]

    subgraph Host["HostStage: justdata.acoustic.host"]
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

    subgraph Device["DeviceStage: justdata.acoustic.device"]
        PreMix["pre-STFT WavMix or ASTMixWaveformsOp"]
        Branch{"frontend.name"}
        Frontend["STFT / Mel / LogMel / MFCC / PCEN / Kaldi / EfficientAT"]
        ASTFbank["ASTKaldiFbankOp -> ASTPadOrCropFbankOp"]
        CutStd{{"cutpoint: device_frontend"}}
        CutAST{{"cutpoint: device_frontend"}}
        Norm["FeatureNormalizationOp"]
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
- Pre-STFT mixing, spectrogram augmentations, `Patchout`, and batch mixers compile only when `mode == "train"` or
  `AudioPreset.augment_eval=True`, and are omitted when a multi-crop view axis is present. `WavMix` precedes standard
  frontends and `ASTMixWaveformsOp` precedes `ASTKaldiFbankOp`.
- `ConvertAudioLayoutOp` permutes to the preset `layout` (`bt`, `btc`, `btf`, `bft`, `bcft`, `btfc`) and renames
  `"features"` to `output_key`.
- Batch mixers are zero-collective over `[D, B_local]` and `padding_mask`-aware.
- `CastAudioDtypeOp` compiles only when `dtype != "float32"`. `PrepareAudioLabelsOp` is skipped when a label mixer
  (`WavMix`, `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`) already prepares the labels.

### Host decoding (`AudioDecoder`) and resampling (`soxr`)

- **`hf_audio:` (`justdata.acoustic.host.sources.hf`):** Uses plain `datasets` (`[hf]` extra) and forces
  `Audio(decode=False)` so Hugging Face never invokes `torchcodec`. `soundfile`/`soxr`/`av` are imported lazily only
  when decoding records. An in-memory array cell must carry its own `sampling_rate` (`ValueError` otherwise, whether or
  not a target rate is set); byte and path cells take the decoded header rate. Column names and URI options are covered
  in [Record sources and manifest formats](#record-sources-and-manifest-formats).
- **Sample-rate authority:** For bytes or path audio, the decoded container header rate is authoritative.
  `adapt_acoustic_sample` and `PreprocessWaveformTransform` raise `ValueError` when a declared record-level
  `sample_rate` / `sampling_rate` or payload rate contradicts it. In-memory arrays use their declared rate.
- **`AudioDecoder` (`justdata.acoustic.host.decoding`):** Routes WAV, FLAC, OGG, AIFF, AU, CAF, RF64, and W64 through
  GIL-releasing `soundfile` (`libsndfile`, in `[acoustic]`), and optionally MP4, M4A, AAC, WebM, Opus, MKV, MKA, WMA,
  and MOV through `av` (PyAV, in `[acoustic-ffmpeg]`). `AudioDecoder` enforces a **256 MiB / 67,108,864 total `float32`
  sample budget** (`MAX_DECODED_AUDIO_SAMPLES = 67_108_864`) via header inspection and bounded chunk reads, raising
  `ValueError` on over-budget input instead of truncating it. `max_samples` on the acoustic decoders, transforms,
  helpers, and sources may only lower this budget; a larger value raises `ValueError`.
- **Resampling (`justdata.acoustic.host.resampling`):** `AudioPreprocessConfig.resampler` accepts
  `Literal["soxr", "identity"] = "soxr"`. All 27 built-in presets use GIL-releasing `soxr` (`libsoxr`) and handle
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
    input rank, and device augmentations and batch mixers are omitted under `has_view_axis`; `DeviceStage` adds no
    `vmap`) with zero startup scan.
  - Views apply only when `segment.duration_policy="none"`. Any other policy (`keep_1s`, `pad_to_model_duration`,
    `repeat_pad_to_model_duration`, `tile_to_model_duration`) takes precedence and silently ignores
    `eval_mode="multi_crop"`. This affects the 8 `dcase2025_task1_*` presets other than `dcase2025_task1_native_44k_1s`,
    which emit one view per clip.
  - `eval_mode="sliding"` and `duration_policy="sliding_windows"` have data-dependent view counts and are supported only
    via direct host helpers (`justdata.acoustic.host.eval_views.generate_eval_views`,
    `make_eval_views(..., allow_sliding=True)`, `justdata.acoustic.host.segment.segment_waveform`, and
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
  fixed-step Marsaglia-Tsang `justdata.jax.mixing.sample_beta` via `apply_scoped_batch_mix` for zero cross-device HLO
  collectives under `mixing_scope="per_device"`. `build_acoustic_device_stage` compiles no `WavMix`, `AudioMixup`, or
  `AudioCutMix` for a `wavmix`, `mixup`, or `cutmix_spec` spec with `prob <= 0.0`, so labels still go through
  `PrepareAudioLabelsOp` and the label smoothing passes to the next active mixer.
- **Stage-typed caching (`CachePolicy`):** Acoustic plans support all three cutpoints (`"host_preprocessed"`,
  `"host_ready"`, `"device_frontend"`). With `cutpoint="auto"`, stochastic host augmentation stops at
  `"host_preprocessed"`, deterministic-host pipelines with pre-STFT mixing (`WavMix` or `ASTMixWaveformsOp`) stop at
  `"host_ready"`, and deterministic-host pipelines without pre-STFT mixing cache `"device_frontend"` via
  `justdata.jax.etl` (reloading directly into post-frontend normalization, spectrogram augmentation, layout conversion,
  `Patchout`, and batch mixing; multi-host jobs build `"device_frontend"` caches on node-local SSD or reuse
  pre-materialized ones).

______________________________________________________________________

## 4. Choosing a preset and loading data

All 27 built-in acoustic presets are registered when importing `justdata.acoustic` (see [docs/presets.md](presets.md)
for the complete catalog and frontend parameters):

| Use case                                              | Presets                                                                                                                                   |
| :---------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| EfficientAT or DyMN 32 kHz log-mel checkpoints        | `efficientat_32k_10s_logmel128`, `dymn_32k_10s_logmel128`, or `dcase2025_task1_{efficientat,dymn}_32k_1s` (+ EfficientAT-only 10 s pads). |
| PaSST 32 kHz 128-mel checkpoints with Patchout        | `passt_32k_10s_logmel128` or `dcase2025_task1_passt_32k_1s` (+ 10 s zero/repeat pad variants).                                            |
| AST 16 kHz Kaldi fbank checkpoints (`YuanGongND/ast`) | `ast_audioset_16k_10s_fbank128`, `ast_esc50_16k_5s_fbank128`, `ast_speechcommands_16k_1s_fbank128`.                                       |
| CED 16 kHz 64-mel Hugging Face checkpoints            | `ced_{tiny,mini,small,base}_16k_logmel64`, `dcase2025_task1_ced_16k_1s`.                                                                  |
| PANNs Cnn14 16/32 kHz 64-mel (`slaney`) checkpoints   | `panns_cnn14_16k_10s_logmel64`, `panns_cnn14_32k_10s_logmel64`.                                                                           |
| Generic waveform or log-mel experiments               | `audio_default_16k_waveform`, `audio_default_32k_logmel64`, `audio_default_32k_logmel128`, `audioset_*`, `dcase2025_task1_native_44k_1s`. |

Inspect a preset and load a `PipelineBundle`:

```python
import justdata
import justdata.acoustic  # registers all 27 acoustic presets and URI source loaders
from justdata.acoustic import AudioPreset
from justdata.core import LoaderOptions

spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
print(
    spec.preset_hash()
)  # 64-char SHA-256 hex of "justdata.preset.v2:" + canonical JSON

bundle = justdata.load(
    "dcase2025_task1",
    "dev_train_25",
    spec,
    loader_options=LoaderOptions(
        global_batch_size=64,
        mode="train",
        seed=0,
        metadata_mode="numeric_only",
    ),
    data_dir="/path/to/dcase",
)

with bundle.iter_ready(epoch=0) as batches:
    batch = next(iter(batches))
    features = batch["features"]
    labels = batch["label"]
    padding_mask = batch["padding_mask"]
```

AST presets compile directly through `AudioPreset` (the v1 `ast_pipeline` helper is removed):

```python
import justdata
import justdata.acoustic
from justdata.acoustic import AudioPreset
from justdata.core import LoaderOptions

ast_spec = AudioPreset.from_preset("ast_audioset_16k_10s_fbank128")
bundle = justdata.load(
    "hf_audio:my-org/audioset",
    "validation",
    ast_spec,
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
live in `justdata.acoustic.configs` and are re-exported from `justdata.acoustic`. `RIRConvolutionConfig` rejects a
non-`None` `rir_dataset` at construction because dataset loading is not implemented; pass explicit impulse responses to
`RIRConvolution(rir=...)`.

### Configuring augmentations (`train_augment`)

`AudioPreset.train_augment` is a mapping that `spec.compile(mode)` reads. Augmentations compile only when
`mode == "train"` or `AudioPreset.augment_eval=True`, and never under a multi-crop view axis. Eval mode with the default
`augment_eval=False` ignores them.

| Group                    | Names (aliases)                                                                                                                                                                                                                   | Where it runs                                                                   |
| :----------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------ |
| `waveform` (host)        | `random_gain`, `time_shift` (`random_time_shift`), `random_crop`, `additive_noise`, `colored_noise`, `polarity_inversion`, `random_clipping`, `dynamic_range_compression`, `rir_convolution`, `speed_perturb`, `codec_simulation` | `HostStage.augment`, before segmentation                                        |
| `spectrogram` (device)   | `spec_augment` (`specaugment`), `frequency_mask`, `time_mask`, `spectrogram_time_roll`, `mel_bin_shift`, `time_frequency_erasing`, `random_eq`, `patchout` (`passt_patchout`)                                                     | After `FeatureNormalizationOp`; `patchout` after `ConvertAudioLayoutOp`         |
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

```python
from justdata.acoustic import AudioPreset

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

### Record sources and manifest formats

`justdata.load(source, split, spec, ...)` takes a URI string or any `RecordSource`. Importing `justdata.acoustic`
registers these acoustic URI loaders:

- **`hf_audio:<repo>[?audio_column=<col>&label_column=<col>]`**
  - Needs the `[hf]` extra.
  - Loads each split with `datasets.load_dataset(repo, split=split, cache_dir=...)`. The cache directory is
    `<data_dir>/hf/acoustic`, or `~/.cache/justdata/hf/acoustic` without `data_dir`.
  - The split must have an `audio` and a `label` column, or the loader raises `ValueError` listing the columns it found.
  - The `audio_column` and `label_column` URI options rename the columns, e.g.
    `"hf_audio:my-org/clips?audio_column=wav&label_column=scene"`. An unknown, duplicate, or empty option raises
    `ValueError`.
  - Other loader arguments have no URI option: `label_column=None` for unlabeled data, `target_sample_rate`,
    `hf_audio_sampling_rate`, `max_samples`, and `allow_ffmpeg`. For those, call
    `justdata.acoustic.host.sources.load_huggingface_audio_splits` directly and pass the source to `justdata.load`:

```python
import justdata
from justdata.acoustic import AudioPreset
from justdata.acoustic.host.sources import load_huggingface_audio_splits
from justdata.core import LoaderOptions

(source,) = load_huggingface_audio_splits(
    "hf_audio:my-org/clips",
    ["train"],
    audio_column="wav",
    label_column="scene",
    target_sample_rate=32000,
    max_samples=32000 * 60,
)
bundle = justdata.load(
    source,
    None,
    AudioPreset.from_preset("audio_default_32k_logmel64"),
    loader_options=LoaderOptions(global_batch_size=32, mode="eval"),
)
```

- **`local_audio:<manifest-or-directory>`**
  - Reads a `.csv`, `.tsv`/`.tab`, or `.jsonl` manifest.
  - A directory resolves to the first existing file among `manifest.csv`, `manifest.jsonl`, `metadata.csv`, and
    `metadata.jsonl`.
  - Relative manifest paths look under `data_dir` first. An empty `local_audio:` uses `data_dir` itself and raises
    `ValueError` without one.
  - The header must contain `path`, `label`, `split`, `clip_id`, `source_id`, `start_time`, and `end_time`, or loading
    raises `ValueError` naming the missing columns. Cells may be empty.
  - Every row needs an audio path (`path`, `audio_path`, `filename`, or `file`) and a label (`label`, `scene_label`,
    `event_label`, or `target`). Relative audio paths resolve against the manifest's directory, then `data_dir`.
  - Integer-looking labels become `int64` class indices. If any label is not an integer, every label stays a string,
    which the numeric label transforms cannot consume.
  - `start_time` / `end_time` in seconds slice the decoded file when `end_time > start_time`. Empty values keep the
    whole file.
  - The dataset name in metadata is the manifest file stem.

```text
path,label,split,clip_id,source_id,start_time,end_time
audio/dog_001.wav,0,train,dog_001,rec_17,,
audio/cat_004.wav,1,train,cat_004,rec_21,0.0,4.0
audio/dog_009.wav,0,test,dog_009,rec_30,,
```

```python
bundle = justdata.load(
    "local_audio:manifest.csv",
    "train",
    AudioPreset.from_preset("audio_default_32k_logmel64"),
    loader_options=LoaderOptions(global_batch_size=32, mode="train", seed=0),
    data_dir="/path/to/dataset",
)
```

- **`dcase2025:<path>` and `dcase2025_task1`:** DCASE 2025 Task 1 manifests. See
  [docs/dcase2025.md](dcase2025.md#manifest-format) for discovery rules and columns.

All three manifest loaders reject manifests that mix rows with and without a `split` / `subset` / `partition` value.

### Dataset catalog (`DATASET_REGISTRY`)

`justdata.acoustic` also registers four `DatasetInfo` entries in `justdata.core.DATASET_REGISTRY`:

| Name              | Task type                           | Default preset                  |
| :---------------- | :---------------------------------- | :------------------------------ |
| `esc50`           | `audio_classification_single_label` | `audio_default_32k_logmel128`   |
| `speech_commands` | `audio_classification_single_label` | `audio_default_16k_waveform`    |
| `audioset`        | `audio_classification_multi_label`  | `audioset_32k_10s_logmel128`    |
| `dcase2025_task1` | `audio_classification_single_label` | `dcase2025_task1_native_44k_1s` |

The registry is a metadata catalog, and `justdata.load()` never reads it. Names resolve only through registered URI
source loaders. `"dcase2025_task1"` loads because it is also a source-loader name. `"esc50"`, `"speech_commands"`, and
`"audioset"` raise `ValueError`, so load those through `hf_audio:` or `local_audio:`.

______________________________________________________________________

## 5. DCASE 2025 split safety and feature statistics

DCASE 2025 Task 1 helpers in `justdata.acoustic.dcase2025` separate source training splits (`dev_train_25`) from target
evaluation splits (`dev_test`, `eval`). `justdata.acoustic.stats.compute_feature_stats` requires a single-host
(`process_count == 1`), eval-mode (`mode="eval"`) `PipelineBundle`, checks split safety via `assert_stats_allowed`, and
defaults to `feature_key="features"`, `axes=("time",)`, `groupby="device"`, and `cutpoint="device_frontend"`.

- **Return value:** a dict keyed by group value (`"all"` when `groupby=None`). Each value is
  `{"mean", "std", "count", "axes", "feature_key"}`, with `float32` `mean`/`std`.
- **Shape at the default cutpoint:** at `cutpoint="device_frontend"` the features are canonical `[B, T, F, C]`, so
  reducing over time gives `[F, C]`, e.g. `(128, 1)` for EfficientAT.
- **`groupby` on non-DCASE sources:** the default `groupby="device"` raises `KeyError` when the source metadata has no
  `device` key, as with `hf_audio:` and `local_audio:`. Pass `groupby=None` or a key the source provides.
- **`make_source_dataset` split checks:** it defaults to `allow_stats=True`, which runs `assert_stats_allowed(split)`.
  On `dev_test` / `eval` that raises `SplitLeakageError`, and on a split name outside the DCASE table (e.g. `"train"`)
  it raises `ValueError`. Pass `allow_stats=False` for non-DCASE splits.

See [docs/dcase2025.md](dcase2025.md) for complete examples.

______________________________________________________________________

## 6. Metadata modes and sidecars

`LoaderOptions.metadata_mode` is shared across vision and acoustic (default `"numeric_only"`):

| Mode           | Behavior                                                                                                              |
| :------------- | :-------------------------------------------------------------------------------------------------------------------- |
| `numeric_only` | Default. Keeps numeric metadata plus `row_id` and `view_id` (`int64`); omits strings so batches transfer cleanly H2D. |
| `none`         | Drops `metadata` from emitted batches.                                                                                |
| `full`         | Supported on `bundle.iter_host(metadata_mode="full")` only (raises `ValueError` on `iter_device` / `iter_ready`).     |

Pass `sidecar=MetadataSidecar(path="metadata.jsonl", policy="resume")` (single-host, buffered in main-process RAM and
flushed atomically on iterator `.close()`) or an immutable `MetadataSidecar.from_inventory(admitted)` /
`MetadataSidecar.from_metadata(records)` (required when `topology.process_count > 1` or under `load_replay_epoch`). Join
`(row_id, view_id)` to `sidecar.records` and `sidecar.view_records` only where `padding_mask` is `True`. `view_id` is
reserved in record metadata: it always comes from `PipelinePlan.view_descriptors`, and a record that carries a `view_id`
key raises `ValueError` under `metadata_mode="numeric_only"`.

______________________________________________________________________

## 7. Golden compatibility tests

All 23 acoustic golden tests (17 frontend + 6 fixture-policy, covering `AST`, `EfficientAT / DyMN`, `PaSST`,
`CED Hugging Face`, and `PANNs Cnn14`) run in pure JAX (`Precision.HIGHEST`) against the unmodified external-oracle
fixtures under `tests/acoustic/golden/`. See [docs/golden_tests.md](golden_tests.md) for the opt-in
`uv sync --extra golden` workflow and 26-test report guard.

______________________________________________________________________

## 8. Audio corruption benchmark

All 18 per-sample audio corruption operators live once in pure NumPy under `justdata.acoustic.host.corruptions` (zero
`scipy`, zero JAX duplication), whose operator submodules register them. `justdata.acoustic.corruptions` (and lazily
`justdata.acoustic`) re-exports the registry helpers (`apply_audio_corruption`, `get_audio_corruption`,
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

`create_audio_corruption_datasets` returns one `PipelineBundle` for a single corruption name and a list in input order
for a sequence. It supports two domains:

- `corruption_domain="waveform"` (default): injects `AudioCorruptionTransform` into `HostStage.augment` before
  segmentation and device frontends. Every per-corruption `load()` shares one corruption-independent base
  `cache: CachePolicy`: `cutpoint="auto"` resolves to `"host_preprocessed"`, and an explicit `"host_ready"` or
  `"device_frontend"` raises `ValueError`.
- `corruption_domain="spectrogram"`: requires `loader_options.mode == "eval"`, `topology.process_count == 1`, and
  exactly one of `cache: CachePolicy` or `cache_dir: str | os.PathLike[str]` (defaulting `cache_dir` to a 32 GiB /
  1M-example `CachePolicy` at `Path(cache_dir) / "spectrogram_base"`); a caller `cache` must use `cutpoint="auto"`
  (`ValueError` otherwise) because the base always stores the full deterministic eval output. It materializes the full
  deterministic eval `DeviceStage` once via `justdata.jax.etl`, applies host NumPy `apply_audio_corruption` to the
  spectrogram feature key, and attaches an empty `DeviceStage(())` to each returned `PipelineBundle`. Before
  materializing, it raises `ValueError` when the compiled eval device schema lacks the feature key or when a
  corruption's `corruption_max_input_rank` (exported by `justdata.acoustic.host.corruptions`) is below the per-example
  feature rank: `identity`, `clipping`, `dynamic_range_compression`, `codec_compression`, and `additive_white_noise`
  accept any rank, while the other 13 built-ins accept only `[T]` or `[T, C]`, as does any operator registered without
  `register_audio_corruption(..., max_input_rank=...)` (default `2`), so they reject rank-3 features such as `bcft` and
  `btfc` layouts.

```python
import justdata
import justdata.acoustic
from justdata.acoustic import AudioPreset
from justdata.acoustic.corruptions import create_audio_corruption_datasets
from justdata.core import LoaderOptions

spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
bundles = create_audio_corruption_datasets(
    "dcase2025_task1",
    "dev_test",
    spec,
    corruption_types=["additive_white_noise", "clipping"],
    severity=3,
    loader_options=LoaderOptions(global_batch_size=64, mode="eval", seed=0),
    data_dir="/path/to/dcase",
)
```

______________________________________________________________________

## 9. Vision/acoustic parity guarantees

The cross-modal parity suite in `tests/test_cross_modal_parity.py` enforces identical core contracts across both
modalities:

| Capability                                       |            Vision |                                Acoustic |
| :----------------------------------------------- | ----------------: | --------------------------------------: |
| Acyclic `justdata.jax -> justdata.core` firewall |          required |                                required |
| `justdata.preset.v2:` hashable `PipelineSpec`s   |          required |                                required |
| Metadata propagation & `MetadataSidecar` views   |          required |                                required |
| Deterministic eval views & `padding_mask`        |          required |                                required |
| Record-/coordinate-addressed deterministic RNG   |          required |                                required |
| Zero-collective `[D, B_local]` `per_device` mix  |          required |                                required |
| Auto-gated stage-typed Arrow IPC v2 caching      |          required |                                required |
| Committed-batch `ReplayState` v2 resume          |          required |                                required |
| Corruption `PipelineBundle` builders             |          required |                                required |
| External-oracle golden certification             | Poisson (3 tests) | 5 frontend families + policy (23 tests) |
