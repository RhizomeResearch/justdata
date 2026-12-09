# Whisper and BEATs encoder fixtures

Run `uv run --extra golden python tests/acoustic/golden/encoder_inputs/generate.py`. The generator downloads the pinned
Whisper mel matrices, computes Whisper features with Torch and BEATs features with TorchAudio's Kaldi implementation,
and saves six frames from each output. No checkpoint is needed. The synthetic input includes broadband energy, silent
frames and, for Whisper, a nonzero right boundary. Revisions, layouts, hashes and tolerances are in `metadata.json`.
