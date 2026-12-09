from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
from xylax.acoustic.device.compat.ast import (
    AST_MIX_LABEL,
    AST_MIX_LAMBDA,
    AST_MIX_WAVEFORM,
    ASTMixWaveformsOp,
    ASTPadOrCropFbankOp,
)
from xylax.acoustic.device.pipelines import build_acoustic_device_stage
from xylax.acoustic.host.waveform_augment import RandomGain
from xylax.acoustic.presets import (
    ast_audioset_16k_10s_fbank128,
    ast_esc50_16k_5s_fbank128,
    ast_speechcommands_16k_1s_fbank128,
)
from xylax.core.specs import LoaderOptions
from xylax.jax.loader import load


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

    # Eval takes no key: the train-only noise, roll, and mixup never run.
    assert stage.is_stochastic is False
    assert result["features"].shape == (1, 1024, 128)
    assert result["features"].dtype == jnp.float32
    assert result["label"].shape == (1, 527)
    assert float(result["label"][0, 1]) == 1.0
    assert float(result["label"][0, 3]) == 1.0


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
    assert result["features"].shape == (2, 128, 128)
    assert result["label"].shape == (2, 35)
    labels = np.asarray(result["label"])
    np.testing.assert_allclose(labels[:, 1], 0.25, rtol=1e-6)
    np.testing.assert_allclose(labels[:, 3], 0.75, rtol=1e-6)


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
