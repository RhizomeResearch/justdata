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
from justdata.acoustic.presets import (
    ast_audioset_16k_10s_fbank128,
    ast_speechcommands_16k_1s_fbank128,
)
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource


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
        None,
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
