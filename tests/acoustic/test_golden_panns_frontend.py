from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.device.frontends.log import logmel
from justdata.acoustic.presets import (
    panns_cnn14_16k_10s_logmel64,
    panns_cnn14_32k_10s_logmel64,
    panns_frontend,
)
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource


pytestmark = pytest.mark.golden

GOLDEN_ROOT = Path(__file__).parent / "golden"

_PRESET_BUILDERS = {
    "panns_cnn14_32k_10s_logmel64": panns_cnn14_32k_10s_logmel64,
    "panns_cnn14_16k_10s_logmel64": panns_cnn14_16k_10s_logmel64,
}

CASES = [
    (
        32000,
        1024,
        320,
        14000.0,
        "panns_32k_1s.npz",
        "panns_32k_10s_zero_pad.npz",
        "panns_cnn14_32k_10s_logmel64",
    ),
    (
        16000,
        512,
        160,
        8000.0,
        "panns_16k_1s.npz",
        "panns_16k_10s_zero_pad.npz",
        "panns_cnn14_16k_10s_logmel64",
    ),
]


@pytest.mark.parametrize(
    (
        "sample_rate",
        "window_size",
        "hop_size",
        "f_max",
        "fixture_name",
        "_pipeline_fixture",
        "_preset",
    ),
    CASES,
)
def test_panns_frontend_matches_torchlibrosa_fixture(
    sample_rate,
    window_size,
    hop_size,
    f_max,
    fixture_name,
    _pipeline_fixture,
    _preset,
):
    waveform = np.load(GOLDEN_ROOT / "corpus.npz")[f"waveform_{sample_rate}"]
    expected = np.load(GOLDEN_ROOT / "panns" / fixture_name)["features"]
    frontend = panns_frontend(
        sample_rate=sample_rate,
        window_size=window_size,
        hop_size=hop_size,
        mel_bins=64,
        fmin=50.0,
        fmax=f_max,
    )
    actual = logmel(jnp.asarray(waveform[:, None], dtype=jnp.float32), frontend)

    np.testing.assert_allclose(
        np.squeeze(np.asarray(actual), axis=-1),
        expected,
        rtol=1e-3,
        atol=0.06,
    )


@pytest.mark.parametrize(
    (
        "sample_rate",
        "_window_size",
        "_hop_size",
        "_f_max",
        "_frontend_fixture",
        "fixture_name",
        "preset",
    ),
    CASES,
)
def test_panns_eval_pipeline_matches_torchlibrosa_fixture(
    sample_rate,
    _window_size,
    _hop_size,
    _f_max,
    _frontend_fixture,
    fixture_name,
    preset,
):
    waveform = np.load(GOLDEN_ROOT / "corpus.npz")[f"waveform_{sample_rate}"]
    expected = np.load(GOLDEN_ROOT / "panns" / fixture_name)["features"]
    source = InMemoryRecordSource(
        records=(
            {
                "waveform": np.asarray(waveform, dtype=np.float32),
                "sample_rate": np.int32(sample_rate),
                "label": np.int64(0),
            },
        ),
        name=f"golden_{preset}",
    )
    bundle = load(
        source,
        None,
        _PRESET_BUILDERS[preset](),
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=1,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="none",
        ),
    )
    with bundle.iter_ready() as it:
        actual = np.asarray(next(it)["features"][0])

    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=0.06)
