# Extending xylax

xylax has registries and config types for adding your own catalog URIs, corruptions, and acoustic frontends. This page
shows each one and how to compute dataset statistics for your own normalization. Register extensions at import time, at
the top level of your script or of a module it imports: spawned Grain workers re-import your script, so they register
the same extensions before they run.

## Custom URI schemes

`xylax.load("toyshapes:...", split=...)` resolves the URI through a loader registered for its prefix. A loader receives
the URI, the requested split names, and `data_dir`, and returns one `RecordSource` per split. Use
`source_cache_dir(data_dir, ...)` for downloads, so the data lands under the same root as the built-in catalogs
(`~/.cache/xylax` by default):

```python
from pathlib import Path
from urllib.parse import parse_qsl

from xylax.core import RecordSource, register_source_loader, source_cache_dir
from xylax.sources import from_folder


@register_source_loader("myshapes:")
def load_myshapes(
    uri: str, splits: tuple[str, ...], *, data_dir: str | Path | None = None
) -> list[RecordSource]:
    name, _, query = uri.removeprefix("myshapes:").partition("?")
    options = dict(parse_qsl(query))
    root = source_cache_dir(data_dir, "myshapes", name, options.get("version", "v1"))
    # Download or render the dataset into root here if it is not there yet.
    return [from_folder(root, split=split) for split in splits]
```

For stricter option parsing, `xylax.core.sources` has the helpers the `wilds:` and `shift:` catalogs use:
`split_uri_options(uri, "myshapes:", allowed=("version",))` returns the name and options and rejects unknown, repeated,
or empty options, and `parse_uri_bool(value, key=...)` / `parse_uri_list(value, key=...)` read boolean and
comma-separated values. The longest registered prefix wins, and registering the same prefix twice raises `ValueError`
unless `exist_ok=True`. [`custom_uri_scheme.py`](../examples/sources/custom_uri_scheme.py) is a complete scheme that
renders a toy dataset into the cache on first use.

Register a URI only when your loader decides where the data lives, as above. For files whose location the caller
chooses, write a plain function that takes the path and returns a source, like the built-in
`from_<dataset>(root, *, split, ...)` builders. [sources.md](sources.md#choosing-a-source) has the rule.

## Reuse a dense recipe with a different dataset

When only the layout changes, build records rather than writing another transform. For example, a dataset with
black/white JPEG masks, confirmed negative images and an optional pixel-confidence PNG can use the existing families:

```python
from xylax.sources import from_records
from xylax.vision import SemanticTargetConfig, UncertaintyTargetConfig, VisionDenseSpec

source = from_records(
    [
        {
            "image": "a.jpg",
            "mask": "a-mask.jpg",
            "uncertainty_mask": "a-confidence.png",
            "known_background": False,
        },
        {
            "image": "b.jpg",
            "mask": None,
            "uncertainty_mask": None,
            "known_background": True,
        },
    ],
    dataset_name="inspection",
    split="train",
    base_dir="/data/inspection",
    path_columns=("image", "mask", "uncertainty_mask"),
    metadata_columns=("known_background",),
    stat_assets=True,
)
spec = VisionDenseSpec.from_preset("polypgen_semantic").replace(
    semantic=SemanticTargetConfig(
        class_values=(0, 1), foreground_threshold=128, expand_masks=False
    ),
    uncertainty=UncertaintyTargetConfig(levels=(0, 1, 2)),
)
```

`foreground_threshold` binarizes an achromatic 8-bit image **before** geometry (`>= threshold` is foreground). Use `1`
for nonzero lossless masks; omit it for integer class IDs or ignore labels. With thresholding, a missing mask means no
supervision unless the record explicitly sets `metadata.known_background=True`. The uncertainty map is independently
nearest-resampled using the same view. Neither the builder nor the target configs need a dataset registry entry. To
score in the native frame, use `restore_dense_scores` for continuous predictions or `restore_dense_ids` for discrete
IDs; `spec.semantic.decode_mask(record)` returns native ground truth.

## Custom image corruptions

Image corruptions are versioned: a `CorruptionDescriptor` records what an implementation does at each severity, and its
identity travels into view descriptors and metadata. The simplest way to write a descriptor is to copy a built-in one
and change its name, version, implementation, and severity table:

```python
import dataclasses

import numpy as np

from xylax.vision.host.corruptions import (
    apply_corruption,
    get_corruption_descriptor,
    register_corruption,
    severity_table,
)

POSTERIZE = dataclasses.replace(
    get_corruption_descriptor("contrast_reduction", "2.0.0"),
    name="posterize",
    version="1.0.0",
    severity_parameters=severity_table({"bits": [6, 5, 4, 3, 2]}),
    implementation="my_numpy_posterize_v1",
    implementation_parameters=(),
)


@register_corruption("posterize", descriptor=POSTERIZE)
def posterize(image: np.ndarray, severity: int, seed: object) -> np.ndarray:
    bits = dict(POSTERIZE.severity_parameters[severity - 1][1])["bits"]
    step = 2 ** (8 - bits)
    return (image // step) * step


photo = np.full((32, 32, 3), 200, dtype=np.uint8)
posterized = apply_corruption(
    photo, name="posterize", version="1.0.0", severity=3, seed=0
)
```

The function receives a `uint8` RGB `[H, W, 3]` image, the integer severity, and the caller's stateless seed (build a
`numpy.random.Generator(numpy.random.PCG64(seed))` from it if the corruption is random), and must return an image of the
same shape. Once registered, the name works everywhere a built-in does, including
`xylax.create_corruption_datasets("vision", ..., corruption_types=["posterize"])`. `list_corruptions()` and
`list_corruption_descriptors()` list the registry, and [vision.md §10](vision.md#10-versioned-image-corruptions)
describes the built-in descriptors, continuous strengths, and episodes.

## Custom audio corruptions

Audio corruptions take a waveform (or a feature array), the severity, a seed, and an optional `config` mapping that
carries the sample rate and any corruption-specific settings:

```python
from collections.abc import Mapping
from typing import Any

import numpy as np

from xylax.acoustic.corruptions import (
    apply_audio_corruption,
    register_audio_corruption,
)


@register_audio_corruption("tremolo", version="1.0.0", uses_randomness=False)
def tremolo(
    audio: np.ndarray,
    severity: int,
    seed: object,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    sample_rate = (config or {}).get("sample_rate", 16000)
    time = np.arange(audio.shape[-1]) / sample_rate
    depth = 0.15 * severity
    gain = 1.0 - depth * (0.5 + 0.5 * np.sin(2 * np.pi * 5.0 * time))
    return (audio * gain).astype(np.float32)


clip = np.ones(16000, dtype=np.float32)
shaky = apply_audio_corruption(
    clip, "tremolo", 3, seed=0, config={"sample_rate": 16000}, version="1.0.0"
)
```

`max_input_rank` (default `2`) bounds the input rank, so a waveform-only corruption rejects rank-3 feature layouts such
as `bcft`. The built-in corruptions and the benchmark builder are in
[acoustic.md §8](acoustic.md#8-audio-corruption-benchmark).

## Custom acoustic frontends

An `AudioPreset` computes its features on device from a `FrontendConfig`. Swap the frontend of any preset to try a
different representation without writing an op:

```python
import xylax.acoustic  # noqa: F401
from xylax.acoustic import (
    AudioPreset,
    FeatureNormConfig,
    FrontendConfig,
    LogCompressionConfig,
    MelConfig,
    STFTConfig,
)

stft = STFTConfig(sample_rate=16000, n_fft=512, win_length=400, hop_length=160)
mfcc = FrontendConfig(
    name="mfcc",
    stft=stft,
    mel=MelConfig(n_mels=40, f_min=20.0, f_max=8000.0),
    log=LogCompressionConfig(kind="log", amin=1e-6),
    norm=FeatureNormConfig(kind="per_clip_mean_std", axes=("time",)),
    n_mfcc=20,
)
spec = AudioPreset.from_preset("audio_default_16k_waveform").replace(frontend=mfcc)
```

- `FrontendConfig.name` is one of `raw_waveform`, `stft_magnitude`, `mel_power`, `logmel`, `mfcc`, `pcen_mel`,
  `kaldi_fbank`, `ast_kaldi_fbank`, `beats_fbank`, `whisper_logmel`, or `efficientat_logmel`.
- `STFTConfig.sample_rate` must match the preset's sample rate; the host stage resamples inputs to it.
- `LogCompressionConfig.kind` is `log`, `log10`, `db`, or `pcen` (with the PCEN `alpha`, `delta`, `r`, and `smooth_coef`
  parameters).
- `FeatureNormConfig.kind` is `none`, `dataset_mean_std` (with `mean`/`std` from your statistics), `per_clip_mean_std`,
  `per_frequency_mean_std`, `kaldi_cmvn`, `checkpoint_mean_std`, or `affine` (`scale`, `bias`).

[`plot_frontends.py`](../examples/acoustic/plot_frontends.py) draws the built-in model frontends next to MFCC and PCEN,
and [presets.md](presets.md#acoustic-frontend-contracts) lists the exact parameters of each model family. All STFT, mel,
and DCT matmuls run at `jax.lax.Precision.HIGHEST`.

## Dataset statistics

`xylax.compute_feature_stats(bundle, feature_key=..., axes=...)` computes exact `float64` mean and standard deviation
over every real example of a single-host eval-mode bundle, optionally grouped by metadata (`groupby="device"`). The
result feeds `FeatureNormConfig(kind="dataset_mean_std", mean=..., std=...)` or a vision spec's
`normalization_params=(mean, std)`:

```python
import xylax
import xylax.vision  # noqa: F401
from xylax.core import LoaderOptions
from xylax.sources import from_hf
from xylax.vision import VisionClassificationSpec


def main() -> None:
    spec = VisionClassificationSpec.from_preset("cifar10").replace(
        num_classes=10, normalize_image=False, permute_image=False
    )
    bundle = xylax.load(
        from_hf("uoft-cs/cifar10", split="train", columns={"image": "img"}),
        spec,
        loader_options=LoaderOptions(global_batch_size=500, mode="eval"),
    )
    stats = xylax.compute_feature_stats(bundle, feature_key="image", axes=(0, 1, 2))
    print(stats["all"]["mean"], stats["all"]["std"])  # per channel, in [0, 1] units


if __name__ == "__main__":
    main()
```

For arrays you produce yourself, `xylax.core.WelfordAccumulator(axes=...)` gives the same pure-NumPy statistics
incrementally: call `update(batch)` for each `[N, ...]` array of real rows, `merge(other)` to combine accumulators from
several processes, and `finalize()` for the mean, standard deviation, and count. On `VisionTextSpec` bundles (which mix
image and token keys without a single named layout), pass explicit integer `axes` such as `axes=(0, 2, 3)` for default
NCHW `[B, 3, H, W]` `feature_key="image"` (or `(0, 1, 2)` when `vision.permute_image=False`). Statistics on evaluation
splits are refused for DCASE ([dcase2025.md](dcase2025.md#split-safety)), and
[`compute_cifar_channel_stats.py`](../examples/vision/compute_cifar_channel_stats.py) and
[`compute_dcase_source_stats.py`](../examples/acoustic/compute_dcase_source_stats.py) are complete examples.
