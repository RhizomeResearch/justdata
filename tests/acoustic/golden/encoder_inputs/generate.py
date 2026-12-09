"""Regenerate small BEATs and Whisper encoder reference slices with the [golden] extra."""

import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import torchaudio

ROOT = Path(__file__).parent
WHISPER = "https://raw.githubusercontent.com/openai/whisper/31243bad24cc746f07d4c8bfdd2d974872cb1803"


def main():
    # Nonstationary PCM spans the first and last frame, with silence between.
    waveform = np.zeros(480000, dtype=np.float32)
    samples = (
        np.random.default_rng(2025).uniform(-0.2, 0.4, size=1600).astype(np.float32)
    )
    waveform[:1600] = samples
    waveform[-1600:] = samples[::-1]
    wave = torch.from_numpy(waveform)
    with urlopen(f"{WHISPER}/whisper/assets/mel_filters.npz", timeout=30) as response:
        filters = np.load(io.BytesIO(response.read()))
    # openai/whisper, audio.py:log_mel_spectrogram.
    power = (
        torch.stft(wave, 400, 160, window=torch.hann_window(400), return_complex=True)[
            ..., :-1
        ].abs()
        ** 2
    )
    fixture = {"samples": samples}
    for bins in (80, 128):
        mel = torch.from_numpy(filters[f"mel_{bins}"]) @ power
        log = torch.clamp(mel, min=1e-10).log10()
        features = (torch.maximum(log, log.max() - 8.0) + 4.0) / 4.0
        fixture[f"whisper_{bins}"] = features[:, [0, 1, 8, 50, -2, -1]].numpy()

    # microsoft/unilm@5bdcf477f4d05b495e0512503b7d5692ab1e4568, BEATs.preprocess.
    fbank = torchaudio.compliance.kaldi.fbank(
        wave[:160000].unsqueeze(0) * (2**15),
        num_mel_bins=128,
        sample_frequency=16000,
        frame_length=25,
        frame_shift=10,
    )
    fixture["beats"] = ((fbank - 15.41663) / (2 * 6.55582))[
        [0, 1, 8, 50, -2, -1]
    ].numpy()
    np.savez_compressed(ROOT / "features.npz", **fixture)
    metadata = {
        "schema_version": 1,
        "certification": "frontend_golden",
        "sources": [
            {
                "repository": "https://github.com/openai/whisper",
                "revision": WHISPER.rsplit("/", 1)[-1],
                "path": "whisper/audio.py:log_mel_spectrogram",
                "license": "MIT",
            },
            {
                "repository": "https://github.com/microsoft/unilm",
                "revision": "5bdcf477f4d05b495e0512503b7d5692ab1e4568",
                "path": "beats/BEATs.py:BEATs.preprocess",
                "license": "MIT",
            },
        ],
        "dependencies": {
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "numpy": np.__version__,
        },
        "layouts": {"whisper": "frequency,time", "beats": "time,frequency"},
        "frames": [0, 1, 8, 50, -2, -1],
        "sha256": {
            name: hashlib.sha256(array.tobytes()).hexdigest()
            for name, array in fixture.items()
        },
        "tolerance": {
            "rtol": 0.0003,
            "atol": 0.0003,
            "rationale": "float32 FFT, mel projection and log rounding",
        },
    }
    (ROOT / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
