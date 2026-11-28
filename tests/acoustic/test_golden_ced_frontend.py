from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.device.frontends.log import logmel
from justdata.acoustic.presets import ced_frontend, dcase2025_task1_ced_16k_1s
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource


pytestmark = pytest.mark.golden

GOLDEN_ROOT = Path(__file__).parent / "golden"


def _inputs():
    waveform = np.load(GOLDEN_ROOT / "corpus.npz")["waveform_16000"]
    expected = np.load(GOLDEN_ROOT / "ced" / "ced_16k_1s.npz")["features"]
    return waveform, expected


def test_ced_frontend_matches_hugging_face_extractor_fixture():
    waveform, expected = _inputs()
    actual = logmel(jnp.asarray(waveform[:, None], dtype=jnp.float32), ced_frontend())

    np.testing.assert_allclose(
        np.squeeze(np.asarray(actual), axis=-1).T,
        expected,
        rtol=5e-3,
        atol=0.25,
    )


def test_ced_eval_pipeline_matches_hugging_face_extractor_fixture():
    waveform, expected = _inputs()
    source = InMemoryRecordSource(
        records=(
            {
                "waveform": np.asarray(waveform, dtype=np.float32),
                "sample_rate": np.int32(16000),
                "label": np.int64(0),
            },
        ),
        name="golden_ced",
    )
    bundle = load(
        source,
        None,
        dcase2025_task1_ced_16k_1s(),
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

    np.testing.assert_allclose(actual.T, expected, rtol=5e-3, atol=0.25)
