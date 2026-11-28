from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.device.compat.efficientat import efficientat_logmel
from justdata.acoustic.presets import (
    dcase2025_task1_dymn_32k_1s,
    dcase2025_task1_efficientat_32k_1s,
    efficientat_frontend,
)
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource


pytestmark = pytest.mark.golden

GOLDEN_ROOT = Path(__file__).parent / "golden"

_PRESET_BUILDERS = {
    "dcase2025_task1_efficientat_32k_1s": dcase2025_task1_efficientat_32k_1s,
    "dcase2025_task1_dymn_32k_1s": dcase2025_task1_dymn_32k_1s,
}


def _inputs():
    waveform = np.load(GOLDEN_ROOT / "corpus.npz")["waveform_32000"]
    expected = np.load(GOLDEN_ROOT / "efficientat" / "efficientat_32k_1s.npz")[
        "features"
    ]
    return waveform, expected


def test_efficientat_eval_frontend_matches_upstream_fixture():
    waveform, expected = _inputs()
    actual = efficientat_logmel(
        jnp.asarray(waveform[:, None], dtype=jnp.float32), efficientat_frontend()
    )

    np.testing.assert_allclose(
        np.squeeze(np.asarray(actual), axis=-1).T,
        expected,
        rtol=3e-3,
        atol=3e-3,
    )


@pytest.mark.parametrize(
    "preset",
    ["dcase2025_task1_efficientat_32k_1s", "dcase2025_task1_dymn_32k_1s"],
)
def test_efficientat_and_dymn_eval_pipelines_match_upstream_fixture(preset):
    waveform, expected = _inputs()
    source = InMemoryRecordSource(
        records=(
            {
                "waveform": np.asarray(waveform, dtype=np.float32),
                "sample_rate": np.int32(32000),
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

    np.testing.assert_allclose(actual[0], expected, rtol=3e-3, atol=3e-3)
