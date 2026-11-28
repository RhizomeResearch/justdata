from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.device.compat.ast import (
    ast_normalize_fbank,
    ast_pad_or_crop_fbank,
)
from justdata.acoustic.device.frontends.ast import ast_kaldi_fbank
from justdata.acoustic.presets import (
    ast_audioset_16k_10s_fbank128,
    ast_esc50_16k_5s_fbank128,
    ast_frontend,
    ast_speechcommands_16k_1s_fbank128,
)
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource


pytestmark = pytest.mark.golden


GOLDEN_DIR = Path(__file__).parent / "golden" / "ast"

_AST_PRESET_BUILDERS = {
    "ast_audioset_16k_10s_fbank128": ast_audioset_16k_10s_fbank128,
    "ast_esc50_16k_5s_fbank128": ast_esc50_16k_5s_fbank128,
    "ast_speechcommands_16k_1s_fbank128": ast_speechcommands_16k_1s_fbank128,
}


@pytest.mark.parametrize(
    ("fixture_name", "target_length", "mean", "std"),
    [
        ("ast_audioset_eval.npz", 1024, -4.2677393, 4.5689974),
        ("ast_esc50_eval.npz", 512, -6.6268077, 5.358466),
        ("ast_speechcommands_eval.npz", 128, -6.845978, 5.5654526),
    ],
)
def test_ast_eval_frontend_matches_torchaudio_ast_fixture(
    fixture_name,
    target_length,
    mean,
    std,
):
    fixture_path = GOLDEN_DIR / fixture_name
    fixture = np.load(fixture_path)
    waveform = jnp.asarray(fixture["waveform"], dtype=jnp.float32)
    expected = fixture["features"]

    actual = ast_kaldi_fbank(waveform, ast_frontend())
    actual = ast_pad_or_crop_fbank(actual, target_length)
    actual = ast_normalize_fbank(actual, mean, std)

    # Pure-JAX and Torch use different FFT/filterbank kernels; this keeps the
    # comparison tight while allowing sub-milliscale floating-point drift.
    np.testing.assert_allclose(
        np.squeeze(np.asarray(actual), axis=-1), expected, rtol=5e-4, atol=5e-4
    )


@pytest.mark.parametrize(
    ("preset", "fixture_name"),
    [
        ("ast_audioset_16k_10s_fbank128", "ast_audioset_eval.npz"),
        ("ast_esc50_16k_5s_fbank128", "ast_esc50_eval.npz"),
        ("ast_speechcommands_16k_1s_fbank128", "ast_speechcommands_eval.npz"),
    ],
)
def test_ast_eval_pipeline_matches_torchaudio_ast_fixture(preset, fixture_name):
    fixture_path = GOLDEN_DIR / fixture_name
    fixture = np.load(fixture_path)
    spec = _AST_PRESET_BUILDERS[preset]()
    source = InMemoryRecordSource(
        records=(
            {
                "waveform": np.asarray(fixture["waveform"], dtype=np.float32),
                "sample_rate": np.int32(16000),
                "label": np.int64(0),
            },
        ),
        name=f"golden_{preset}",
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
    with bundle.iter_ready() as it:
        result = next(it)

    np.testing.assert_allclose(
        np.asarray(result["features"][0]), fixture["features"], rtol=5e-4, atol=5e-4
    )
