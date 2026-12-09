from dataclasses import dataclass, replace
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
from sharding_harness import (
    assert_zero_collectives,
    data_parallel_shardings,
    require_4_devices,
)
from xylax.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    FrontendConfig,
    LabelTransformConfig,
    MelConfig,
    SegmentStrategyConfig,
    STFTConfig,
)
from xylax.acoustic.device.augment.batch import (
    AudioCutMix,
    AudioMixup,
    BatchMixStyle,
    WavMix,
    audio_mixup,
)
from xylax.acoustic.device.compat.ast import (
    AST_MIX_LABEL,
    AST_MIX_WAVEFORM,
    ASTMixWaveformsOp,
)
from xylax.acoustic.device.labels import PrepareAudioLabelsOp
from xylax.acoustic.device.pipelines import build_acoustic_device_stage
from xylax.acoustic.presets import ast_audioset_16k_10s_fbank128
from xylax.core.protocols import ArraySpec, BatchSchema
from xylax.core.specs import HostStage, LoaderOptions, PipelinePlan, PipelineSpec
from xylax.jax.loader import load
from xylax.jax.stages import DeviceStage


def test_mixup_single_label_converts_to_soft_one_hot():
    x = jnp.arange(4 * 3, dtype=jnp.float32).reshape((4, 3))
    labels = jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)

    mixed_x, mixed_y = audio_mixup(
        x,
        labels,
        key=jax.random.key(3),
        alpha=10.0,
        prob=1.0,
        label_mode="single_label",
        num_classes=4,
    )

    assert mixed_x.shape == x.shape
    assert mixed_y.shape == (4, 4)
    assert mixed_y.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(jnp.sum(mixed_y, axis=1)), np.ones(4), atol=1e-6
    )
    assert np.any((np.asarray(mixed_y) > 0.0) & (np.asarray(mixed_y) < 1.0))


def test_mixup_multi_label_soft_multihot():
    x = jnp.arange(4 * 3, dtype=jnp.float32).reshape((4, 3))
    labels = jnp.asarray(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=jnp.float32,
    )

    _mixed_x, mixed_y = audio_mixup(
        x,
        labels,
        key=jax.random.key(4),
        alpha=10.0,
        prob=1.0,
        label_mode="multi_label",
    )

    assert mixed_y.shape == labels.shape
    assert np.any((np.asarray(mixed_y) > 0.0) & (np.asarray(mixed_y) < 1.0))


def test_mixup_event_frames_shape():
    x = jnp.arange(2 * 5 * 3, dtype=jnp.float32).reshape((2, 5, 3))
    labels = jnp.ones((2, 5, 4), dtype=jnp.float32)

    _mixed_x, mixed_y = audio_mixup(
        x,
        labels,
        key=jax.random.key(5),
        alpha=2.0,
        prob=1.0,
        label_mode="event_frames",
    )

    assert mixed_y.shape == labels.shape


def test_mixup_prob_zero_noop():
    x = jnp.arange(2 * 3, dtype=jnp.float32).reshape((2, 3))
    labels = jnp.asarray([0, 1], dtype=jnp.int32)

    mixed_x, mixed_y = audio_mixup(
        x,
        labels,
        key=jax.random.key(7),
        alpha=2.0,
        prob=0.0,
        label_mode="single_label",
    )

    np.testing.assert_array_equal(np.asarray(mixed_x), np.asarray(x))
    np.testing.assert_array_equal(np.asarray(mixed_y), np.asarray(labels))


def test_mixup_requires_num_classes_for_single_label():
    x = jnp.arange(2 * 3, dtype=jnp.float32).reshape((2, 3))
    labels = jnp.asarray([0, 1], dtype=jnp.int32)

    with pytest.raises(ValueError, match="num_classes"):
        audio_mixup(
            x,
            labels,
            key=jax.random.key(8),
            alpha=2.0,
            prob=1.0,
            label_mode="single_label",
        )


@dataclass(frozen=True)
class _WaveformMixupSpec(PipelineSpec):
    num_classes: int = 3

    def compile(
        self,
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        del start_cutpoint
        ops: tuple[Any, ...] = (
            (
                AudioMixup(
                    alpha=0.8,
                    prob=1.0,
                    label_mode="single_label",
                    num_classes=self.num_classes,
                    input_key="waveform",
                    mixing_scope=mixing_scope,
                    data_shards=data_shards,
                ),
            )
            if mode == "train"
            else ()
        )
        host_schema = BatchSchema(
            {
                "waveform": ArraySpec((None, 1), "float32"),
                "label": ArraySpec((None,), "int64"),
            }
        )
        device_schema = BatchSchema(
            {
                "waveform": ArraySpec((None, 1), "float32"),
                "label": ArraySpec((None, self.num_classes), "float32")
                if mode == "train"
                else ArraySpec((None,), "int64"),
            }
        )
        return PipelinePlan(
            host=HostStage(),
            device=DeviceStage(ops),
            host_schema=host_schema,
            device_schema=device_schema,
        )


def test_load_mixup_does_not_mix_with_final_batch_padding():
    source = InMemoryRecordSource(
        records=(
            {"waveform": np.asarray([1.0], dtype=np.float32), "label": np.int64(0)},
            {"waveform": np.asarray([2.0], dtype=np.float32), "label": np.int64(1)},
            {"waveform": np.asarray([3.0], dtype=np.float32), "label": np.int64(2)},
        )
    )
    bundle = load(
        source,
        _WaveformMixupSpec(num_classes=3),
        loader_options=LoaderOptions(
            mode="train",
            global_batch_size=2,
            seed=11,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="none",
        ),
    )

    with bundle.iter_ready() as it:
        final_batch = list(it)[-1]

    valid_wf = float(np.asarray(final_batch["waveform"])[0, 0])
    valid_cls = int(round(valid_wf)) - 1
    expected_one_hot = np.zeros((3,), dtype=np.float32)
    expected_one_hot[valid_cls] = 1.0

    assert valid_wf in {1.0, 2.0, 3.0}
    np.testing.assert_array_equal(np.asarray(final_batch["waveform"])[1], [0.0])
    np.testing.assert_array_equal(np.asarray(final_batch["label"])[0], expected_one_hot)
    np.testing.assert_array_equal(np.asarray(final_batch["label"])[1], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        np.asarray(final_batch["padding_mask"]), [True, False]
    )


@pytest.mark.parametrize(
    "mask_values",
    [[True, False, False, False], [False, False, False, False]],
    ids=["one-valid", "zero-valid"],
)
def test_mixup_handles_zero_and_one_valid_rows_without_nan(mask_values):
    x = jnp.arange(4 * 3, dtype=jnp.float32).reshape((4, 3))
    labels = jnp.asarray([1, 0, 0, 0], dtype=jnp.int32)
    mask = jnp.asarray(mask_values, dtype=jnp.bool_)

    mixed_x, mixed_y = audio_mixup(
        x,
        labels,
        key=jax.random.key(9),
        alpha=0.8,
        prob=1.0,
        label_mode="single_label",
        num_classes=3,
        padding_mask=mask,
    )

    assert np.all(np.isfinite(np.asarray(mixed_x)))
    assert np.all(np.isfinite(np.asarray(mixed_y)))
    np.testing.assert_allclose(np.asarray(mixed_x), np.asarray(x), atol=1e-6)


def test_acoustic_mixers_never_leak_padded_nan_rows_into_valid_rows() -> None:
    """AudioMixup and WavMix keep padded NaN rows out of valid rows in shards with 0 or 1 valid rows."""
    d_shards = 4
    g_batch = 4 * d_shards
    # Shard 1 has 2 valid rows, shard 2 has 1 valid row, and shard 3 has none.
    mask_np = np.array(
        [
            [True, True, True, True],
            [True, False, True, False],
            [False, True, False, False],
            [False, False, False, False],
        ],
        dtype=bool,
    ).reshape(g_batch)
    rng = np.random.default_rng(17)
    labels = jnp.asarray(np.arange(g_batch, dtype=np.int32) % 4)
    common = {
        "label": labels,
        "padding_mask": jnp.asarray(mask_np),
        "epoch": jnp.int32(0),
        "view": jnp.int32(0),
        "batch_index": jnp.int32(1),
    }
    spectrogram = rng.normal(size=(g_batch, 12, 16, 1)).astype(np.float32)
    waveform = rng.normal(size=(g_batch, 64, 1)).astype(np.float32)
    spectrogram[~mask_np] = np.nan
    waveform[~mask_np] = np.nan
    cases = (
        (AudioMixup, "features", {"features": jnp.asarray(spectrogram)}),
        (
            WavMix,
            "waveform",
            {
                "waveform": jnp.asarray(waveform),
                "waveform_length": jnp.full((g_batch,), 64, dtype=jnp.int32),
            },
        ),
    )
    key = jax.random.key(42)
    for op_type, output_key, inputs in cases:
        op = op_type(
            alpha=0.8,
            prob=1.0,
            num_classes=4,
            mixing_scope="per_device",
            data_shards=d_shards,
        )
        out = np.asarray(jax.jit(op)({**common, **inputs}, key)[output_key])
        assert not np.any(np.isnan(out[mask_np])), op_type.__name__


# The padded row (index 7) self-pairs, so mixing leaves it as it was.
def _assert_cutmix_padded_row(out, batch, label):
    np.testing.assert_array_equal(
        np.asarray(out["features"][7]), np.asarray(batch["features"][7]), err_msg=label
    )
    np.testing.assert_array_equal(
        np.asarray(out["label"][7]), np.zeros((4,), dtype=np.float32), err_msg=label
    )


def _assert_mixstyle_padded_row(out, batch, label):
    assert np.all(np.isfinite(np.asarray(out["features"]))), label
    np.testing.assert_allclose(
        np.asarray(out["features"][7]),
        np.asarray(batch["features"][7]),
        atol=1e-5,
        err_msg=label,
    )


def test_per_device_batch_mixers_have_zero_collectives_and_keep_padded_rows(
    request: pytest.FixtureRequest,
):
    # One 4-device subprocess compiles every per-device mixer on both meshes.
    if not require_4_devices(request):
        return
    labels = jnp.arange(8, dtype=jnp.int32) % 4
    padding_mask = jnp.asarray([True] * 7 + [False], dtype=jnp.bool_)
    features = {
        "features": jnp.arange(8 * 6 * 5, dtype=jnp.float32).reshape((8, 6, 5)),
        "label": labels,
        "padding_mask": padding_mask,
    }
    waveform = jnp.arange(8 * 16 * 1, dtype=jnp.float32).reshape((8, 16, 1))
    waveforms = {
        "waveform": waveform,
        "waveform_length": jnp.full((8,), 16, dtype=jnp.int32),
        "label": labels,
        "padding_mask": padding_mask,
    }
    # Without AST_MIX_LAMBDA the explicit partner path samples its own Beta weights.
    ast_partner = {
        **waveforms,
        AST_MIX_WAVEFORM: -waveform,
        AST_MIX_LABEL: (labels + 1) % 4,
    }
    single_label = {"label_mode": "single_label", "num_classes": 4}
    cases = (
        ("AudioMixup", AudioMixup, {"alpha": 0.8, **single_label}, features, None),
        (
            "AudioCutMix",
            AudioCutMix,
            {"alpha": 1.0, "axes": "time_frequency", "layout": "btf", **single_label},
            features,
            _assert_cutmix_padded_row,
        ),
        (
            "BatchMixStyle",
            BatchMixStyle,
            {"alpha": 0.4, "mix": "frequency", "layout": "btf"},
            {"features": features["features"], "padding_mask": padding_mask},
            _assert_mixstyle_padded_row,
        ),
        ("WavMix", WavMix, {"alpha": 0.8, **single_label}, waveforms, None),
        (
            "ASTMixWaveformsOp shard-local path",
            ASTMixWaveformsOp,
            {"mixup_prob": 1.0, "alpha": 10.0, **single_label},
            waveforms,
            None,
        ),
        (
            "ASTMixWaveformsOp explicit partner path",
            ASTMixWaveformsOp,
            {"mixup_prob": 1.0, "alpha": 10.0, **single_label},
            ast_partner,
            None,
        ),
    )
    key = jax.random.key(10)

    for mesh_label, sharding, data_shards in data_parallel_shardings():
        for name, op_type, kwargs, batch, check_padded_row in cases:
            label = f"{name} on {mesh_label}"
            op = op_type(
                **kwargs,
                **({} if op_type is ASTMixWaveformsOp else {"prob": 1.0}),
                mixing_scope="per_device",
                data_shards=data_shards,
            )
            batch_sharded = jax.device_put(batch, sharding)
            compiled = (
                jax.jit(op, in_shardings=(sharding, None), out_shardings=sharding)
                .lower(batch_sharded, key)
                .compile()
            )
            assert_zero_collectives(compiled.as_text(), label)
            if check_padded_row is not None:
                check_padded_row(compiled(batch_sharded, key), batch, label)


@pytest.mark.parametrize(
    ("op", "batch"),
    [
        (
            WavMix(alpha=0.8, prob=0.0, label_mode="single_label", num_classes=4),
            {
                "waveform": jnp.arange(2 * 8 * 1, dtype=jnp.float32).reshape((2, 8, 1)),
                "label": jnp.asarray([0, 1], dtype=jnp.int32),
            },
        ),
        (
            AudioMixup(alpha=0.8, prob=0.0, label_mode="single_label", num_classes=4),
            {
                "features": jnp.arange(2 * 4 * 5, dtype=jnp.float32).reshape((2, 4, 5)),
                "label": jnp.asarray([0, 1], dtype=jnp.int32),
            },
        ),
        (
            AudioCutMix(alpha=1.0, prob=0.0, label_mode="single_label", num_classes=4),
            {
                "features": jnp.arange(2 * 4 * 5, dtype=jnp.float32).reshape((2, 4, 5)),
                "label": jnp.asarray([0, 1], dtype=jnp.int32),
            },
        ),
        (
            BatchMixStyle(alpha=0.4, prob=0.0, mix="frequency", layout="btf"),
            {
                "features": jnp.arange(2 * 4 * 5, dtype=jnp.float32).reshape((2, 4, 5)),
            },
        ),
    ],
)
def test_batch_mixers_prob_zero_are_non_stochastic_noops(op, batch):
    assert op.is_stochastic is False
    stage = DeviceStage((op,))
    assert stage.is_stochastic is False

    out = stage(batch)
    for key, expected in batch.items():
        np.testing.assert_array_equal(np.asarray(out[key]), np.asarray(expected))


def _one_hot_smoothed_preset(
    train_batch_augment: dict[str, Any], frontend_name: str = "logmel"
) -> AudioPreset:
    frontend = (
        FrontendConfig(name="raw_waveform")
        if frontend_name == "raw_waveform"
        else FrontendConfig(
            name="logmel",
            stft=STFTConfig(
                sample_rate=16000, n_fft=400, win_length=400, hop_length=160
            ),
            mel=MelConfig(n_mels=32, filterbank_impl="kaldi_compatible"),
        )
    )
    return AudioPreset(
        name="one_hot_smoothed_mixers",
        input_duration=1.0,
        target_sample_rate=16000,
        preprocess=AudioPreprocessConfig(
            target_sample_rate=16000, resampler="identity"
        ),
        segment=SegmentStrategyConfig(
            clip_duration=1.0,
            train_mode="pad_or_crop",
            eval_mode="center_crop",
            pad_mode="zero",
            pad_position="right",
        ),
        frontend=frontend,
        layout="bt" if frontend_name == "raw_waveform" else "btf",
        label_transform=LabelTransformConfig(
            mode="one_hot", num_classes=4, smoothing=0.1
        ),
        train_augment={"batch": train_batch_augment},
    )


@pytest.mark.parametrize("mixer", ["wavmix", "mixup", "cutmix_spec"])
def test_device_stage_omits_zero_prob_label_mixer_and_prepares_labels(mixer):
    preset = _one_hot_smoothed_preset({mixer: {"prob": 0.0}})

    stage = build_acoustic_device_stage(preset, mode="train")

    assert not any(
        isinstance(op, (WavMix, AudioMixup, AudioCutMix)) for op in stage.ops
    )
    label_op = stage.ops[-1]
    assert isinstance(label_op, PrepareAudioLabelsOp)
    out = label_op({"label": jnp.asarray([0, 1], dtype=jnp.int32)})
    # one_hot * (1 - 0.1) + 0.1 / 4
    hot, cold = 0.9 + 0.025, 0.025
    np.testing.assert_allclose(
        np.asarray(out["label"]),
        np.asarray([[hot, cold, cold, cold], [cold, hot, cold, cold]]),
        atol=1e-6,
    )


def test_device_stage_zero_prob_wavmix_leaves_label_smoothing_to_active_mixup():
    preset = _one_hot_smoothed_preset({"wavmix": {"prob": 0.0}, "mixup": {"prob": 1.0}})

    stage = build_acoustic_device_stage(preset, mode="train")

    assert not any(isinstance(op, WavMix) for op in stage.ops)
    mixups = [op for op in stage.ops if isinstance(op, AudioMixup)]
    assert len(mixups) == 1
    assert mixups[0].label_smoothing == pytest.approx(0.1)


@pytest.mark.parametrize("frontend", ["logmel", "ast"])
@pytest.mark.parametrize(
    ("eval_mode", "expected_smoothing"),
    [("center_crop", 0.1), ("multi_crop", 0.0)],
)
def test_augment_eval_label_smoothing_is_off_for_multi_crop_views(
    frontend, eval_mode, expected_smoothing
):
    base = (
        _one_hot_smoothed_preset({})
        if frontend == "logmel"
        else replace(
            ast_audioset_16k_10s_fbank128(),
            label_transform=LabelTransformConfig(
                mode="one_hot", num_classes=4, smoothing=0.1
            ),
        )
    )
    segment_kwargs: dict[str, Any] = {"eval_mode": eval_mode}
    if eval_mode == "multi_crop":
        segment_kwargs["num_views"] = 3
    preset = replace(
        base,
        augment_eval=True,
        segment=replace(base.segment, **segment_kwargs),
    )

    stage = build_acoustic_device_stage(preset, mode="eval")

    # Without a view axis the AST waveform mixer owns label preparation.
    smoothing = [
        op.smoothing if isinstance(op, PrepareAudioLabelsOp) else op.label_smoothing
        for op in stage.ops
        if isinstance(op, (PrepareAudioLabelsOp, ASTMixWaveformsOp))
    ]
    assert smoothing == [pytest.approx(expected_smoothing)]


def test_device_stage_zero_prob_cutmix_spec_still_rejects_waveform_frontend():
    preset = _one_hot_smoothed_preset(
        {"cutmix_spec": {"prob": 0.0}}, frontend_name="raw_waveform"
    )

    with pytest.raises(ValueError, match="CutMixSpec only supports spectrogram"):
        build_acoustic_device_stage(preset, mode="train")
