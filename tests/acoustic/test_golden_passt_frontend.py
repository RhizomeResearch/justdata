from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.device.compat.efficientat import efficientat_logmel
from justdata.acoustic.presets import dcase2025_task1_passt_32k_1s, passt_frontend
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource


pytestmark = pytest.mark.golden

GOLDEN_ROOT = Path(__file__).parent / "golden"


def _inputs():
    waveform = np.load(GOLDEN_ROOT / "corpus.npz")["waveform_32000"]
    expected = np.load(GOLDEN_ROOT / "passt" / "passt_32k_1s.npz")["features"]
    return waveform, expected


def test_passt_eval_frontend_matches_upstream_fixture_without_patchout():
    waveform, expected = _inputs()
    actual = efficientat_logmel(
        jnp.asarray(waveform[:, None], dtype=jnp.float32), passt_frontend()
    )

    np.testing.assert_allclose(
        np.squeeze(np.asarray(actual), axis=-1).T,
        expected,
        rtol=3e-3,
        atol=3e-3,
    )


def test_passt_eval_pipeline_matches_upstream_fixture_without_patchout():
    waveform, expected = _inputs()
    source = InMemoryRecordSource(
        records=(
            {
                "waveform": np.asarray(waveform, dtype=np.float32),
                "sample_rate": np.int32(32000),
                "label": np.int64(0),
            },
        ),
        name="golden_passt",
    )
    bundle = load(
        source,
        None,
        dcase2025_task1_passt_32k_1s(),
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=1,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="none",
        ),
    )
    with bundle.iter_ready() as it:
        actual = np.asarray(next(it)["features"][0, 0])

    np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=3e-3)
