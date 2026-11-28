"""Render a condition that drifts over an episode of frames, and record each frame.

Usage:
    python examples/vision/maritime_conditions.py OUTPUT_DIR FRAME.png [FRAME.png ...]

Lens droplets ramp from strength 0 to 3 over the first half of the frames, then
hold. The droplet layout comes from the episode seed, so droplets stay put while
new ones fade in. Each frame is written as a PNG next to a JSON record.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

from justdata.vision.host.corruptions import apply_corruption_at
from justdata.vision.host.decode import decode_rgb_file


def drift(index: int, count: int, peak: float = 3.0) -> float:
    ramp_frames = max(1, count // 2)
    return peak * min(1.0, index / ramp_frames)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(
            "Usage: python examples/vision/maritime_conditions.py OUTPUT_DIR FRAME.png [FRAME.png ...]"
        )
    output_dir = Path(sys.argv[1])
    frames = sys.argv[2:]
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_seed = (2026, 1)
    for index, path in enumerate(frames):
        image = decode_rgb_file(path)
        result = apply_corruption_at(
            image,
            name="lens_droplets",
            version="2.0.0",
            strength=drift(index, len(frames)),
            seed=(index, 1),
            episode_seed=episode_seed,
        )
        stem = output_dir / Path(path).stem
        Image.fromarray(result.image).save(f"{stem}.png", format="PNG")
        stem.with_suffix(".json").write_text(
            json.dumps(result.record.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
