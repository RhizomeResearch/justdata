from dataclasses import asdict, dataclass, replace
import io
import math
import sys
import wave

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import justdata.acoustic  # noqa: F401
from justdata.acoustic.corruptions import (
    apply_audio_corruption,
    list_audio_corruptions,
)
from justdata.acoustic.device.augment.batch import (
    audio_batch_mixstyle,
    audio_cutmix_spec,
    audio_mixup,
    audio_wavmix,
    frequency_mixstyle,
    mixstyle,
)
from justdata.acoustic.device.augment.patchout import passt_patchout
from justdata.acoustic.device.augment.spectrogram import (
    RandomEQOp,
    frequency_mask,
    mel_bin_shift,
    random_eq,
    spec_augment,
    spectrogram_time_roll,
    time_frequency_erasing,
    time_mask,
)
from justdata.acoustic.device.compat.ast import ASTKaldiFbankOp
from justdata.acoustic.device.compat.efficientat import EfficientATLogMelOp
from justdata.acoustic.device.frontends import AcousticFrontendOp
from justdata.acoustic.device.normalization import FeatureNormalizationOp
from justdata.acoustic.device.pipelines import build_acoustic_device_stage
from justdata.acoustic.host.decoding import DecodeAudioTransform
from justdata.acoustic.host.waveform_augment import (
    additive_noise,
    codec_simulation,
    colored_noise,
    dynamic_range_compression,
    polarity_inversion,
    random_clipping,
    random_crop,
    random_gain,
    rir_convolution,
    speed_perturb,
    time_shift,
)
from justdata.acoustic.presets import (
    PATCHOUT,
    ast_frontend,
    ced_frontend,
    efficientat_frontend,
)
from justdata.core.cache import CachePolicy
from justdata.core.registry import PRESET_REGISTRY
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from justdata.sources import from_hf
from loader_harness import InMemoryRecordSource


@dataclass(frozen=True)
class AcousticPipelineContract:
    name: str
    preset: str
    sample_rate: int
    output_key: str
    eval_shape: tuple[int, ...]
    label_shape: tuple[int, ...]
    train_shape: tuple[int, ...] | None = None


ACOUSTIC_PIPELINE_CONTRACTS = (
    AcousticPipelineContract(
        "waveform",
        "audio_default_16k_waveform",
        16000,
        "waveform",
        (16000,),
        (),
    ),
    AcousticPipelineContract(
        "logmel",
        "audio_default_32k_logmel64",
        32000,
        "features",
        (101, 64),
        (),
    ),
    AcousticPipelineContract(
        "passt",
        "dcase2025_task1_passt_32k_1s",
        32000,
        "features",
        (1, 128, 100),
        (),
        (1, 124, 60),
    ),
    AcousticPipelineContract(
        "ast",
        "ast_speechcommands_16k_1s_fbank128",
        16000,
        "features",
        (128, 128),
        (35,),
    ),
    AcousticPipelineContract(
        "dcase-efficientat",
        "dcase2025_task1_efficientat_32k_1s",
        32000,
        "features",
        (1, 128, 100),
        (),
    ),
)


def _make_synthetic_acoustic_source(
    *, sample_rate: int, num_examples: int = 3
) -> InMemoryRecordSource:
    base = np.linspace(-0.75, 0.75, sample_rate, dtype=np.float32)
    records = tuple(
        {
            "waveform": np.ascontiguousarray((base * (1.0 - 0.1 * i))[:, None]),
            "sample_rate": np.int32(sample_rate),
            "label": np.int64(i),
            "metadata": {
                "example_id": f"clip-{i}",
                "device_id": np.int32(i),
                "device_name": f"mic-{i}",
            },
        }
        for i in range(num_examples)
    )
    return InMemoryRecordSource(records=records, name="synthetic_acoustic")


@pytest.mark.parametrize(
    "contract",
    ACOUSTIC_PIPELINE_CONTRACTS,
    ids=lambda case: f"acoustic-{case.name}",
)
@pytest.mark.parametrize("mode", ["eval", "train"])
def test_acoustic_pipeline_contract_end_to_end(contract, mode):
    spec = PRESET_REGISTRY.get(contract.preset)
    source = _make_synthetic_acoustic_source(sample_rate=contract.sample_rate)
    bundle = load(
        source,
        spec,
        loader_options=LoaderOptions(
            mode=mode,  # type: ignore[arg-type]
            global_batch_size=2,
            seed=29,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="numeric_only",
        ),
    )

    with bundle.iter_ready() as it:
        batches = list(it)

    expected_shape = (
        contract.train_shape
        if mode == "train" and contract.train_shape is not None
        else contract.eval_shape
    )
    assert bundle.cardinality == 2
    assert len(batches) == 2
    assert batches[0][contract.output_key].shape == (2, *expected_shape)
    assert batches[0][contract.output_key].dtype == jnp.float32
    assert batches[0]["label"].shape == (2, *contract.label_shape)
    assert set(batches[0]["metadata"]) >= {"device_id"}
    assert "device_name" not in batches[0]["metadata"]
    np.testing.assert_array_equal(
        np.asarray(batches[-1]["padding_mask"]), [True, False]
    )


def test_acoustic_eval_contract_is_deterministic():
    contract = ACOUSTIC_PIPELINE_CONTRACTS[1]
    spec = PRESET_REGISTRY.get(contract.preset)

    def snapshot():
        source = _make_synthetic_acoustic_source(sample_rate=contract.sample_rate)
        bundle = load(
            source,
            spec,
            loader_options=LoaderOptions(
                mode="eval",
                global_batch_size=2,
                seed=29,
                drop_remainder=False,
                num_workers=0,
                metadata_mode="numeric_only",
            ),
        )
        with bundle.iter_ready() as it:
            return [np.asarray(batch["features"]) for batch in it]

    first = snapshot()
    second = snapshot()
    for left, right in zip(first, second, strict=True):
        np.testing.assert_allclose(left, right)


def test_acoustic_multi_crop_eval_views_and_sliding_rejection():
    base = PRESET_REGISTRY.get("audio_default_32k_logmel64")
    multi_crop_spec = replace(
        base,
        segment=replace(base.segment, eval_mode="multi_crop", num_views=3),
    )
    source = _make_synthetic_acoustic_source(sample_rate=32000, num_examples=2)
    bundle = load(
        source,
        multi_crop_spec,
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=2,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="none",
        ),
    )

    with bundle.iter_ready() as it:
        batch = next(it)

    assert batch["features"].shape == (2, 3, 101, 64)

    sliding_spec = replace(
        base,
        segment=replace(base.segment, eval_mode="sliding"),
    )
    with pytest.raises(ValueError, match="sliding"):
        sliding_spec.compile("eval")

    # The device builder applies the same effective-sliding rule as compile.
    train_sliding = replace(base, segment=replace(base.segment, train_mode="sliding"))
    for mode, preset in (("eval", sliding_spec), ("train", train_sliding)):
        with pytest.raises(ValueError, match="sliding"):
            preset.compile(mode)
        with pytest.raises(ValueError, match="sliding"):
            build_acoustic_device_stage(preset, mode=mode)
    build_acoustic_device_stage(train_sliding, mode="eval")


@pytest.mark.parametrize(
    ("layout", "static_shape", "train_augment"),
    [
        ("bcft", None, {"patchout": PATCHOUT}),
        ("bcft", None, {"spectrogram": {"patchout": PATCHOUT}}),
        ("bcft", None, {"patchout": {**PATCHOUT, "unstructured": 5}}),
        ("bcft", None, {"patchout": {**PATCHOUT, "n_patches": 5, "unstructured": 0}}),
        ("btfc", (1000, 128, 1), {"spectrogram": {"patchout": PATCHOUT}}),
        ("btfc", (1000, 128, 1), {"patchout": {**PATCHOUT, "unstructured": 5}}),
        ("btf", (1000, 128), {"spectrogram": {"patchout": PATCHOUT}}),
        ("btf", (1000, 128), {"patchout": {**PATCHOUT, "unstructured": 5}}),
    ],
    ids=[
        "top-level",
        "nested-spectrogram",
        "unstructured",
        "n-patches-precedence",
        "btfc-nested",
        "btfc-unstructured",
        "btf-nested",
        "btf-unstructured",
    ],
)
def test_passt_patchout_device_schema_matches_device_output(
    layout, static_shape, train_augment
):
    base = PRESET_REGISTRY.get("passt_32k_10s_logmel128")
    preset = replace(
        base,
        layout=layout,
        static_shape=static_shape or base.static_shape,
        train_augment=train_augment,
    )
    plan = preset.compile("train")
    host_batch = {
        name[0]: np.zeros(
            tuple(2 if dim is None else dim for dim in spec.shape), dtype=spec.dtype
        )
        for name, spec in plan.host_schema.to_leaves()
    }
    host_batch["label"] = np.zeros((2, 527), dtype=np.float32)

    out = plan.device(host_batch, jax.random.key(3))

    schema_shape = plan.device_schema["features"].shape
    concrete = out["features"].shape
    assert len(concrete) == len(schema_shape)
    for schema_dim, dim in zip(schema_shape, concrete, strict=True):
        assert schema_dim is None or schema_dim == dim


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize(
    "spec_augment",
    [
        {"time_mask": {"max_width": 4, "layout": "cft"}},
        {"spec_augment": {"freqm": 8, "feature_key": "spectrogram"}},
    ],
    ids=["layout", "feature_key"],
)
def test_pre_layout_spectrogram_augment_rejects_output_layout_overrides(
    spec_augment, mode
):
    base = PRESET_REGISTRY.get("passt_32k_10s_logmel128")
    preset = replace(base, train_augment={"spectrogram": spec_augment})

    with pytest.raises(ValueError, match="canonical"):
        build_acoustic_device_stage(preset, mode=mode)


def test_pre_layout_spectrogram_augment_accepts_rank_inferred_layout():
    # layout=None infers "tfc" from the rank-3 per-sample canonical features.
    base = PRESET_REGISTRY.get("dcase2025_task1_efficientat_32k_1s")
    batch = {
        "features": np.random.default_rng(0)
        .standard_normal((2, 100, 128, 1))
        .astype(np.float32),
        "label": np.array([0, 1], dtype=np.int32),
    }
    outputs = []
    for kwargs in ({"max_width": 40}, {"max_width": 40, "layout": None}):
        preset = replace(base, train_augment={"spectrogram": {"time_mask": kwargs}})
        stage = build_acoustic_device_stage(
            preset, mode="train", start_cutpoint="device_frontend"
        )
        outputs.append(jax.jit(stage)(batch, jax.random.key(0)))

    jax.tree.map(np.testing.assert_array_equal, outputs[0], outputs[1])


def _random_eq_preset(frontend_name, log_kind, power=2.0, **eq_kwargs):
    base = PRESET_REGISTRY.get("passt_32k_10s_logmel128")
    frontend = replace(
        base.frontend,
        name=frontend_name,
        stft=replace(base.frontend.stft, power=power),
        log=None if log_kind is None else replace(base.frontend.log, kind=log_kind),
    )
    return replace(
        base,
        frontend=frontend,
        train_augment={"spectrogram": {"random_eq": {"num_bands": 2, **eq_kwargs}}},
    )


@pytest.mark.parametrize(
    ("frontend_name", "log_kind", "power", "domain", "units_per_db"),
    [
        # 10*log10 of power: one feature unit per dB.
        ("logmel", "db", 2.0, "log", 1.0),
        # log10 of magnitude: 1/20 decade per dB.
        ("kaldi_fbank", "log10", 1.0, "log", 0.05),
        # Natural log of power: 2/20 decade per dB, ln(10) units per decade.
        ("efficientat_logmel", "log", 2.0, "log", math.log(10.0) / 10.0),
        # Linear power: features scale by 10 ** (g / 10) = exp(g * ln(10) / 10).
        ("mel_power", None, 2.0, "linear", math.log(10.0) / 10.0),
    ],
)
def test_random_eq_runs_before_normalization_in_frontend_db_units(
    frontend_name, log_kind, power, domain, units_per_db
):
    preset = _random_eq_preset(frontend_name, log_kind, power)

    ops = build_acoustic_device_stage(preset, mode="train").ops

    eq_index = next(i for i, op in enumerate(ops) if isinstance(op, RandomEQOp))
    norm_index = next(
        i for i, op in enumerate(ops) if isinstance(op, FeatureNormalizationOp)
    )
    assert eq_index < norm_index
    assert ops[eq_index].domain == domain
    assert ops[eq_index].units_per_db == pytest.approx(units_per_db)


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize(
    ("frontend_name", "log_kind", "eq_kwargs", "match"),
    [
        ("logmel", "pcen", {}, "no exact equivalent"),
        ("pcen_mel", "pcen", {}, "no exact equivalent"),
        ("mfcc", "log", {}, "no exact equivalent"),
        ("logmel", "log", {"units_per_db": 1.0}, "derives domain"),
    ],
)
def test_random_eq_rejects_frontends_without_db_scale_and_scale_overrides(
    frontend_name, log_kind, eq_kwargs, match, mode
):
    preset = _random_eq_preset(frontend_name, log_kind, **eq_kwargs)

    with pytest.raises(ValueError, match=match):
        build_acoustic_device_stage(preset, mode=mode)


def test_acoustic_cache_auto_cutpoint_gating(tmp_path):
    base = PRESET_REGISTRY.get("dcase2025_task1_efficientat_32k_1s")
    source = _make_synthetic_acoustic_source(sample_rate=32000, num_examples=2)

    # Deterministic prefix -> CachePolicy(cutpoint="auto") selects "device_frontend".
    det_bundle = load(
        source,
        base,
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=2,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="none",
        ),
        cache=CachePolicy(
            path=tmp_path / "det_cache",
            max_bytes=64 * 1024 * 1024,
            max_examples=100,
            cutpoint="auto",
        ),
    )
    det_cache = det_bundle.config.to_dict()["cache"]
    assert det_cache["cutpoint"] == "device_frontend"

    # Pre-STFT WavMix makes device_frontend prefix stochastic -> falls back to host_ready.
    wavmix_spec = replace(
        base,
        segment=replace(base.segment, train_mode="center_crop"),
        train_augment={
            "batch": {"wavmix": {"alpha": 0.8, "prob": 1.0, "num_classes": 10}}
        },
    )
    wavmix_bundle = load(
        source,
        wavmix_spec,
        loader_options=LoaderOptions(
            mode="train",
            global_batch_size=2,
            seed=13,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="none",
        ),
        cache=CachePolicy(
            path=tmp_path / "wavmix_cache",
            max_bytes=64 * 1024 * 1024,
            max_examples=100,
            cutpoint="auto",
        ),
    )
    wavmix_cache = wavmix_bundle.config.to_dict()["cache"]
    assert wavmix_cache["cutpoint"] == "host_ready"


_WAVEFORM_AUGMENTS = (
    ("random_gain", random_gain, {}),
    ("time_shift", time_shift, {}),
    ("additive_noise", additive_noise, {}),
    ("colored_noise", colored_noise, {}),
    ("polarity_inversion", polarity_inversion, {}),
    ("random_clipping", random_clipping, {}),
    ("dynamic_range_compression", dynamic_range_compression, {}),
    ("codec_simulation", codec_simulation, {}),
    ("random_crop", random_crop, {"target_length": 128}),
    ("rir_convolution", rir_convolution, {"rir": [1.0, 0.25]}),
    ("speed_perturb", speed_perturb, {"rates": [0.9]}),
)


@pytest.mark.parametrize(
    ("name", "fn", "extra"),
    _WAVEFORM_AUGMENTS,
    ids=[entry[0] for entry in _WAVEFORM_AUGMENTS],
)
def test_host_waveform_augment_contract(name, fn, extra):
    del name
    waveform = np.linspace(-0.8, 0.8, 256, dtype=np.float32)[:, None]
    kwargs = dict(extra)
    kwargs.update(sample_rate=16000, prob=1.0, is_training=True)
    first = fn(waveform, rng=np.random.Generator(np.random.PCG64(7)), **kwargs)
    second = fn(waveform, rng=np.random.Generator(np.random.PCG64(7)), **kwargs)
    evaluation = fn(
        waveform,
        rng=np.random.Generator(np.random.PCG64(7)),
        **{**kwargs, "is_training": False},
    )

    assert first.dtype == np.float32
    assert np.all(np.isfinite(first))
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(evaluation, waveform)


_SPEC_AUGMENTS = (
    ("frequency_mask", frequency_mask, False, {"max_width": 4, "prob": 1.0}),
    ("time_mask", time_mask, False, {"max_width": 4, "prob": 1.0}),
    (
        "spec_augment",
        spec_augment,
        False,
        {"freq_mask_max_width": 4, "time_mask_max_width": 4, "prob": 1.0},
    ),
    (
        "spectrogram_time_roll",
        spectrogram_time_roll,
        False,
        {"max_shift": 4, "prob": 1.0},
    ),
    ("mel_bin_shift", mel_bin_shift, False, {"max_bins": 3, "prob": 1.0}),
    (
        "time_frequency_erasing",
        time_frequency_erasing,
        False,
        {"max_time_width": 4, "max_freq_width": 4, "prob": 1.0},
    ),
    ("random_eq", random_eq, False, {"num_bands": 2, "prob": 1.0}),
    (
        "passt_patchout",
        passt_patchout,
        False,
        {"n_freq_patches": 1, "n_time_patches": 1},
    ),
    ("mixstyle", mixstyle, True, {"alpha": 0.4, "prob": 1.0}),
    ("frequency_mixstyle", frequency_mixstyle, True, {"alpha": 0.4, "prob": 1.0}),
)


@pytest.mark.parametrize(
    ("name", "fn", "batched", "extra"),
    _SPEC_AUGMENTS,
    ids=[entry[0] for entry in _SPEC_AUGMENTS],
)
def test_device_spectrogram_augment_contract(name, fn, batched, extra):
    del name
    spectrogram = jnp.linspace(-1.0, 1.0, 3 * 16 * 24, dtype=jnp.float32).reshape(
        (3, 16, 24)
    )
    value = spectrogram if batched else spectrogram[0]
    layout = "btf" if batched else "tf"
    key = jax.random.key(11)

    first = fn(value, key=key, layout=layout, **extra)
    second = fn(value, key=key, layout=layout, **extra)

    assert first.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(first)))
    np.testing.assert_allclose(np.asarray(first), np.asarray(second))


@pytest.mark.parametrize(
    "name",
    ["wavmix", "mixup", "cutmix_spec", "batch_mixstyle"],
)
def test_device_batch_augment_contract(name):
    labels = jax.nn.one_hot(jnp.arange(4), 4, dtype=jnp.float32)
    key = jax.random.key(13)
    if name == "wavmix":
        inputs = jnp.linspace(-1.0, 1.0, 4 * 64 * 1, dtype=jnp.float32).reshape(
            (4, 64, 1)
        )
        first = audio_wavmix(
            inputs, labels, key=key, prob=1.0, label_mode="multi_label"
        )
        second = audio_wavmix(
            inputs, labels, key=key, prob=1.0, label_mode="multi_label"
        )
    elif name == "mixup":
        inputs = jnp.linspace(-1.0, 1.0, 4 * 16 * 24, dtype=jnp.float32).reshape(
            (4, 16, 24)
        )
        first = audio_mixup(inputs, labels, key=key, prob=1.0, label_mode="multi_label")
        second = audio_mixup(
            inputs, labels, key=key, prob=1.0, label_mode="multi_label"
        )
    elif name == "cutmix_spec":
        inputs = jnp.linspace(-1.0, 1.0, 4 * 16 * 24, dtype=jnp.float32).reshape(
            (4, 16, 24)
        )
        first = audio_cutmix_spec(
            inputs, labels, key=key, prob=1.0, label_mode="multi_label", layout="btf"
        )
        second = audio_cutmix_spec(
            inputs, labels, key=key, prob=1.0, label_mode="multi_label", layout="btf"
        )
    else:
        inputs = jnp.linspace(-1.0, 1.0, 4 * 16 * 24, dtype=jnp.float32).reshape(
            (4, 16, 24)
        )
        first = audio_batch_mixstyle(inputs, labels, key=key, prob=1.0, layout="btf")
        second = audio_batch_mixstyle(inputs, labels, key=key, prob=1.0, layout="btf")

    for left, right in zip(first, second, strict=True):
        assert np.all(np.isfinite(np.asarray(left)))
        np.testing.assert_allclose(np.asarray(left), np.asarray(right))


@pytest.mark.parametrize(
    ("op_type", "make_frontend"),
    [
        (AcousticFrontendOp, ast_frontend),
        (ASTKaldiFbankOp, ast_frontend),
        (EfficientATLogMelOp, efficientat_frontend),
    ],
)
def test_frontend_device_op_hash_rejects_non_finite_frontend_values(
    op_type, make_frontend
):
    frontend = asdict(make_frontend())
    assert hash(op_type(frontend)) == hash(op_type(make_frontend()))
    frontend["mel"]["f_max"] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        hash(op_type(frontend))


@pytest.mark.parametrize(
    ("op_type", "make_frontend"),
    [
        (AcousticFrontendOp, ced_frontend),
        (ASTKaldiFbankOp, ast_frontend),
        (EfficientATLogMelOp, efficientat_frontend),
    ],
)
def test_frontend_device_op_rejects_batch_without_waveform(op_type, make_frontend):
    op = op_type(frontend=make_frontend())
    with pytest.raises(KeyError, match=r"'waveform'.*'features'"):
        op({"features": jnp.zeros((2, 4, 8, 1))})


@pytest.mark.parametrize("name", list_audio_corruptions())
def test_registered_audio_corruption_contract(name):
    waveform = np.linspace(-0.8, 0.8, 512, dtype=np.float32)[:, None]
    first = apply_audio_corruption(
        waveform, name, severity=2, seed=[17, 9], config={"sample_rate": 16000}
    )
    second = apply_audio_corruption(
        waveform, name, severity=2, seed=[17, 9], config={"sample_rate": 16000}
    )

    assert first.shape == waveform.shape
    assert first.dtype == np.float32
    assert np.all(np.isfinite(first))
    np.testing.assert_allclose(first, second)


def test_hf_audio_source_serves_undecoded_bytes_and_decodes_canonical_shape():
    datasets = pytest.importorskip("datasets")

    buf = io.BytesIO()
    stereo = np.stack(
        [np.arange(16, dtype=np.int16), np.arange(16, dtype=np.int16)], axis=1
    )
    with wave.open(buf, "wb") as wav_out:
        wav_out.setnchannels(2)
        wav_out.setsampwidth(2)
        wav_out.setframerate(16000)
        wav_out.writeframes(stereo.tobytes())
    wav_bytes = buf.getvalue()

    ds = datasets.Dataset.from_dict(
        {"audio": [{"bytes": wav_bytes, "path": "sample.wav"}], "label": [1]}
    ).cast_column("audio", datasets.Audio(decode=True))
    source = from_hf(ds, dataset_name="synthetic", split="train")

    assert source.dataset.features["audio"].decode is False
    record = source[0]
    assert record["audio"]["bytes"] == wav_bytes
    sample = DecodeAudioTransform()(record)
    assert sample["waveform"].shape == (16, 2)
    assert sample["waveform"].dtype == np.float32
    assert int(sample["sample_rate"]) == 16000
    assert "torchcodec" not in sys.modules
