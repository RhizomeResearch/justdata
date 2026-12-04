from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.device.compat.ast import (
    AST_MIX_LABEL,
    AST_MIX_LAMBDA,
    AST_MIX_WAVEFORM,
    ASTMixWaveformsOp,
    ASTPadOrCropFbankOp,
)
from justdata.acoustic.device.pipelines import build_acoustic_device_stage
from justdata.acoustic.host.waveform_augment import RandomGain
from justdata.acoustic.presets import (
    ast_audioset_16k_10s_fbank128,
    ast_esc50_16k_5s_fbank128,
    ast_speechcommands_16k_1s_fbank128,
)
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource
from sharding_harness import (
    assert_zero_collectives,
    data_parallel_shardings,
    require_4_devices,
)


def _waveform(num_samples: int = 16000) -> np.ndarray:
    return np.linspace(-0.5, 0.5, num_samples, dtype=np.float32)[:, np.newaxis]


def test_ast_eval_pipeline_outputs_static_fbank_and_multihot_label():
    spec = ast_audioset_16k_10s_fbank128()
    stage = build_acoustic_device_stage(spec, mode="eval")
    batch = {
        "waveform": jnp.asarray(_waveform()[None, ...], dtype=jnp.float32),
        "waveform_length": jnp.asarray([16000], dtype=jnp.int32),
        "label": jnp.asarray([[1, 3]], dtype=jnp.int32),
    }

    result = jax.jit(stage)(batch)

    assert result["features"].shape == (1, 1024, 128)
    assert result["features"].dtype == jnp.float32
    assert result["label"].shape == (1, 527)
    assert float(result["label"][0, 1]) == 1.0
    assert float(result["label"][0, 3]) == 1.0


def test_ast_eval_pipeline_is_deterministic():
    spec = ast_audioset_16k_10s_fbank128()
    source = InMemoryRecordSource(
        records=(
            {
                "waveform": _waveform(),
                "sample_rate": np.int32(16000),
                "label": np.int64(1),
            },
        ),
        name="ast_eval_det",
    )
    bundle = load(
        source,
        spec,
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=1,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="none",
        ),
    )

    with bundle.iter_ready() as first_it:
        first = next(first_it)
    with bundle.iter_ready() as second_it:
        second = next(second_it)

    assert first["features"].shape == (1, 1024, 128)
    np.testing.assert_allclose(
        np.asarray(first["features"]), np.asarray(second["features"])
    )


def test_ast_train_pipeline_mixes_explicit_partner_waveform_and_labels():
    spec = ast_speechcommands_16k_1s_fbank128()
    stage = build_acoustic_device_stage(spec, mode="train")
    wf = jnp.asarray(_waveform()[None, ...], dtype=jnp.float32)
    batch = {
        "waveform": wf,
        "waveform_length": jnp.asarray([16000], dtype=jnp.int32),
        "label": jnp.asarray([1], dtype=jnp.int32),
        AST_MIX_WAVEFORM: -wf,
        AST_MIX_LABEL: jnp.asarray([3], dtype=jnp.int32),
        AST_MIX_LAMBDA: jnp.asarray([0.25], dtype=jnp.float32),
    }

    result = jax.jit(stage)(batch, jax.random.key(7))

    assert result["features"].shape == (1, 128, 128)
    assert result["label"].shape == (1, 35)
    np.testing.assert_allclose(float(result["label"][0, 1]), 0.25, rtol=1e-6)
    np.testing.assert_allclose(float(result["label"][0, 3]), 0.75, rtol=1e-6)


def test_ast_loader_keeps_explicit_partner_keys_through_input_selection():
    wf = _waveform()
    records = tuple(
        {
            "waveform": wf,
            "sample_rate": np.int32(16000),
            "label": np.int64(1),
            AST_MIX_WAVEFORM: -wf,
            AST_MIX_LABEL: np.int64(3),
            AST_MIX_LAMBDA: np.float32(0.25),
            "speaker": "unconsumed",
        }
        for _ in range(2)
    )
    bundle = load(
        InMemoryRecordSource(records=records, name="ast_partner"),
        ast_speechcommands_16k_1s_fbank128(),
        loader_options=LoaderOptions(
            mode="train",
            global_batch_size=2,
            num_workers=0,
            metadata_mode="none",
            seed=0,
        ),
    )

    with bundle.iter_host() as host_it:
        host_batch = next(host_it)
    assert {AST_MIX_WAVEFORM, AST_MIX_LABEL, AST_MIX_LAMBDA} <= set(host_batch)
    assert "speaker" not in host_batch

    with bundle.iter_ready() as ready_it:
        result = next(ready_it)
    labels = np.asarray(result["label"])
    np.testing.assert_allclose(labels[:, 1], 0.25, rtol=1e-6)
    np.testing.assert_allclose(labels[:, 3], 0.75, rtol=1e-6)


def test_ast_waveform_mixup_per_device_hlo_has_zero_collectives():
    if not require_4_devices(
        __file__, "test_ast_waveform_mixup_per_device_hlo_has_zero_collectives"
    ):
        return
    waveform = jnp.arange(8 * 16 * 1, dtype=jnp.float32).reshape((8, 16, 1))
    shard_local = {
        "waveform": waveform,
        "waveform_length": jnp.full((8,), 16, dtype=jnp.int32),
        "label": jnp.arange(8, dtype=jnp.int32) % 4,
        "padding_mask": jnp.asarray([True] * 7 + [False], dtype=jnp.bool_),
    }
    # Without AST_MIX_LAMBDA the explicit partner path samples its own Beta weights.
    explicit_partner = {
        **shard_local,
        AST_MIX_WAVEFORM: -waveform,
        AST_MIX_LABEL: (jnp.arange(8, dtype=jnp.int32) + 1) % 4,
    }
    key = jax.random.key(41)

    for mesh_label, sharding, data_shards in data_parallel_shardings():
        op = ASTMixWaveformsOp(
            mixup_prob=1.0,
            alpha=10.0,
            label_mode="single_label",
            num_classes=4,
            mixing_scope="per_device",
            data_shards=data_shards,
        )
        for path_label, batch in (
            ("shard-local", shard_local),
            ("explicit partner", explicit_partner),
        ):
            batch_sharded = jax.device_put(batch, sharding)
            compiled = (
                jax.jit(op, in_shardings=(sharding, None), out_shardings=sharding)
                .lower(batch_sharded, key)
                .compile()
            )
            assert_zero_collectives(
                compiled.as_text(),
                f"ASTMixWaveformsOp {path_label} path on {mesh_label}",
            )


def test_ast_cutpoint_and_pre_stft_mixup_auto_gating():
    eval_stage = build_acoustic_device_stage(
        ast_speechcommands_16k_1s_fbank128(), mode="eval"
    )
    train_stage = build_acoustic_device_stage(
        ast_speechcommands_16k_1s_fbank128(), mode="train"
    )

    assert "device_frontend" in eval_stage.cutpoints
    assert "device_frontend" in train_stage.cutpoints
    assert any(
        isinstance(op, ASTPadOrCropFbankOp) and op.cutpoint == "device_frontend"
        for op in eval_stage.ops
    )
    assert eval_stage.prefix_through("device_frontend").is_stochastic is False
    # SpeechCommands AST has mixup=0.5 > 0, so ASTMixWaveformsOp runs pre-STFT.
    assert isinstance(train_stage.ops[0], ASTMixWaveformsOp)
    assert train_stage.prefix_through("device_frontend").is_stochastic is True


def test_ast_pipeline_requires_a_static_time_dimension_without_target_length():
    base = ast_speechcommands_16k_1s_fbank128()
    meta_no_target = dict(base.metadata)
    ast_meta = dict(meta_no_target.get("ast", {}))
    ast_meta.pop("target_length", None)
    meta_no_target["ast"] = ast_meta
    aug_no_target = dict(base.train_augment)
    ast_aug = dict(aug_no_target.get("ast", {}))
    ast_aug.pop("target_length", None)
    aug_no_target["ast"] = ast_aug
    invalid = replace(
        base,
        static_shape=(None, 128),
        metadata=meta_no_target,
        train_augment=aug_no_target,
    )

    with pytest.raises(ValueError, match="static time dimension"):
        build_acoustic_device_stage(invalid, mode="eval")


@pytest.mark.parametrize(
    "generic_augment",
    [
        {"spec_augment": {"freqm": 10}},
        {"batch": {"mixup": {}}},
        {"patchout": {"structured_time": 4}},
    ],
    ids=["spec_augment", "batch_mixup", "patchout"],
)
def test_ast_preset_rejects_generic_device_augmentations(generic_augment):
    base = ast_esc50_16k_5s_fbank128()
    invalid = replace(base, train_augment={**base.train_augment, **generic_augment})

    with pytest.raises(ValueError, match=r"train_augment\['ast'\]"):
        build_acoustic_device_stage(invalid, mode="train")
    with pytest.raises(ValueError, match=r"train_augment\['ast'\]"):
        invalid.compile("eval")


def test_ast_preset_accepts_host_waveform_augmentations():
    base = ast_esc50_16k_5s_fbank128()
    preset = replace(
        base,
        train_augment={**base.train_augment, "random_gain": {"prob": 0.5}},
    )

    plan = preset.compile("train")

    assert any(isinstance(op, RandomGain) for op in plan.host.augment)
