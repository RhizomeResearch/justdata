from pathlib import Path

import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
import xylax
from xylax.acoustic import AudioPreset
from xylax.core import LoaderOptions

pytestmark = pytest.mark.golden


@pytest.mark.parametrize(
    ("name", "reference", "shape"),
    [
        ("beats_16k_10s_fbank128", "beats", (998, 128)),
        ("whisper_16k_30s_logmel80", "whisper_80", (80, 3000)),
        ("whisper_16k_30s_logmel128", "whisper_128", (128, 3000)),
    ],
)
def test_encoder_input_matches_reference(name, reference, shape):
    with np.load(
        Path(__file__).parent / "golden/encoder_inputs/features.npz"
    ) as fixture:
        samples = fixture["samples"]
        expected = fixture[reference]
    waveform = np.zeros(160000 if reference == "beats" else 480000, dtype=np.float32)
    waveform[: samples.size] = samples
    if reference != "beats":
        waveform[-samples.size :] = samples[::-1]
    source = InMemoryRecordSource(
        records=({"waveform": waveform, "sample_rate": 16000},), name=name
    )
    bundle = xylax.load(
        source,
        AudioPreset.from_preset(name),
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
    )
    with bundle.iter_ready() as it:
        features = np.asarray(next(it)["features"][0])
    assert features.shape == shape
    axis = 0 if reference == "beats" else 1
    actual = np.take(features, [0, 1, 8, 50, -2, -1], axis=axis)
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)
