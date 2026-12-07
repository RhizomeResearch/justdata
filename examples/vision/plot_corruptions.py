"""Plot the versioned image corruptions at every severity on one photo.

- ``vision-corruptions.jpg``: the five standard corruptions and the four Mini-C families
  at severities 1-5 (``apply_corruption`` / ``apply_minic_corruption``).
- ``vision-conditions.jpg``: the ten continuous-strength scene conditions at strengths
  1-5 (``apply_corruption_at``), with sun glitter kept below the photo's waterline, plus one
  ``apply_corruption_stack`` row chaining haze, rain, and lens droplets.

All calls are pure NumPy/OpenCV host functions; the same ``seed`` always renders the same
pixels. Writes both figures to ``--output-dir`` (default ``docs/assets``). Needs
``matplotlib`` and the ``[vision]`` extra.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from justdata.vision.host.corruptions import (
    Horizon,
    apply_corruption,
    apply_corruption_at,
    apply_corruption_stack,
    apply_minic_corruption,
)

REPO = Path(__file__).resolve().parents[2]
VERSION = "2.0.0"
SEVERITIES = (1, 2, 3, 4, 5)
STANDARD = (
    "gaussian_noise",
    "gaussian_blur",
    "jpeg_compression",
    "contrast_reduction",
    "brightness_reduction",
)
MINIC = ("noise", "blur", "digital", "weather")
CONDITIONS = (
    "haze",
    "low_light",
    "overexposure",
    "sun_glitter",
    "lens_droplets",
    "rain",
    "motion_blur",
    "shot_noise",
    "white_balance_warm",
    "white_balance_cool",
)
STACK = ("haze", "rain", "lens_droplets")


def save_figure(fig: Any, output: Path) -> None:
    """Save ``fig`` as a quality-90 JPEG: photo grids stay small without palette banding."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80)
    plt.close(fig)
    Image.open(buffer).convert("RGB").save(output, quality=90, optimize=True)


def plot_grid(
    image: np.ndarray, rows: list[tuple[str, list[np.ndarray]]], header: str
) -> Any:
    fig, axes = plt.subplots(
        len(rows), len(SEVERITIES) + 1, figsize=(10.5, 1.45 * len(rows)), squeeze=False
    )
    for row, (title, views) in enumerate(rows):
        axes[row, 0].imshow(image)
        axes[row, 0].set_ylabel(title, fontsize=8)
        for col, view in enumerate(views, start=1):
            axes[row, col].imshow(view)
    axes[0, 0].set_title("clean", fontsize=9)
    for col, level in enumerate(SEVERITIES, start=1):
        axes[0, col].set_title(f"{header} {level}", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--image", type=Path, default=REPO / "docs/assets/inputs/scene.jpg"
    )
    parser.add_argument(
        "--horizon-row",
        type=float,
        default=296.0,
        help="Image row of the horizon/waterline (296 for the bundled photo).",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs/assets")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    image = np.asarray(Image.open(args.image).convert("RGB"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        (
            name,
            [
                apply_corruption(
                    image,
                    name=name,
                    version=VERSION,
                    severity=s,
                    seed=(args.seed, index),
                )
                for s in SEVERITIES
            ],
        )
        for index, name in enumerate(STANDARD)
    ]
    rows += [
        (
            f"Mini-C {family}",
            [
                apply_minic_corruption(image, family, s, (args.seed, 100 + index))
                for s in SEVERITIES
            ],
        )
        for index, family in enumerate(MINIC)
    ]
    corruptions = args.output_dir / "vision-corruptions.jpg"
    save_figure(plot_grid(image, rows, "severity"), corruptions)

    # The horizon confines sun glitter to the water. Haze also accepts it, but its
    # flat-water depth model treats everything above the horizon (here sky and town)
    # as infinitely far, so haze keeps its homogeneous-transmission mode here.
    horizon = Horizon(args.horizon_row, args.horizon_row)
    rows = []
    for index, name in enumerate(CONDITIONS):
        views = [
            apply_corruption_at(
                image,
                name=name,
                version=VERSION,
                strength=float(s),
                seed=(args.seed, index),
                horizon=horizon if name == "sun_glitter" else None,
            ).image
            for s in SEVERITIES
        ]
        rows.append((name, views))
    rows.append(
        (
            "stack:\n" + " + ".join(STACK),
            [
                apply_corruption_stack(
                    image,
                    steps=[(name, VERSION, float(s)) for name in STACK],
                    seed=(args.seed, 99),
                ).image
                for s in SEVERITIES
            ],
        )
    )
    conditions = args.output_dir / "vision-conditions.jpg"
    save_figure(plot_grid(image, rows, "strength"), conditions)
    print(f"wrote {corruptions} and {conditions}")


if __name__ == "__main__":
    main()
