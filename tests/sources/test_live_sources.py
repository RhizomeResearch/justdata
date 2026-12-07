"""Opt-in network smoke tests against upstream catalogs (``pytest -o addopts= -m live_sources``)."""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import signal
import socket
import sys
from typing import Any

import numpy as np
import pytest

import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic.presets import ast_speechcommands_16k_1s_fbank128
from xylax.core.specs import LoaderOptions
from xylax.sources import from_hf
import xylax.vision  # noqa: F401
from xylax.vision.specs import VisionClassificationSpec

pytestmark = pytest.mark.live_sources

TIMEOUT_SECONDS = 120
# `datasets` fetches and converts every split of a Hub dataset even for split="test[:16]":
# CIFAR-10 alone needs ~268 MiB (137 MiB of Parquet plus its Arrow copy).
MAX_CACHE_BYTES = 384 * 1024**2


def _on_timeout(signum: int, frame: Any) -> None:
    raise TimeoutError(f"live source test exceeded {TIMEOUT_SECONDS} s")


def _tree_bytes(root: Path) -> int:
    # Hub snapshots are symlinks into blobs/; following them counts every download twice.
    return sum(
        p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink()
    )


@pytest.fixture(scope="session")
def _isolated_hf_home() -> Path:
    # Hub files land under HF_HOME, not the dataset cache_dir. tests/conftest.py points
    # it at a temporary directory before collection; an HF_HUB_CACHE override would
    # send downloads elsewhere and hide them from the cache cap.
    home = Path(os.environ["HF_HOME"])
    try:
        from huggingface_hub import constants
    except ModuleNotFoundError:
        # Without the [hf] extra nothing can write to a Hub cache.
        return home
    hub_cache = Path(constants.HF_HUB_CACHE)
    if not hub_cache.is_relative_to(home):
        pytest.fail(f"Hub cache {hub_cache} is outside the test HF_HOME {home}")
    return home


@pytest.fixture(autouse=True)
def _bounded_live_run(tmp_path: Path, _isolated_hf_home: Path) -> Iterator[Path]:
    hub_before = _tree_bytes(_isolated_hf_home)
    previous_timeout = socket.getdefaulttimeout()
    previous_handler = signal.signal(signal.SIGALRM, _on_timeout)
    socket.setdefaulttimeout(TIMEOUT_SECONDS)
    signal.alarm(TIMEOUT_SECONDS)
    try:
        yield tmp_path
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        socket.setdefaulttimeout(previous_timeout)
    used = _tree_bytes(tmp_path) + _tree_bytes(_isolated_hf_home) - hub_before
    assert used <= MAX_CACHE_BYTES, f"live cache used {used} bytes"


def _ready_batch(source: Any, spec: Any) -> dict[str, Any]:
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=4,
            mode="eval",
            seed=0,
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
    )
    with bundle.iter_ready() as ready_it:
        return next(ready_it)


def test_live_hf_cifar10_slice(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    source = from_hf(
        "uoft-cs/cifar10",
        split="test[:16]",
        data_dir=tmp_path,
        columns={"image": "img"},
    )
    assert len(source) <= 16
    spec = VisionClassificationSpec.from_preset("cifar").replace(num_classes=10)
    batch = _ready_batch(source, spec)
    assert batch["image"].shape == (4, 3, 32, 32)


def test_live_hf_librispeech_dummy_audio_without_torchcodec(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    source = from_hf(
        "hf-internal-testing/librispeech_asr_dummy",
        config_name="clean",
        split="validation[:8]",
        data_dir=tmp_path,
        columns={"label": "speaker_id"},
    )
    assert len(source) <= 8
    spec = ast_speechcommands_16k_1s_fbank128()
    spec = spec.replace(
        label_transform=spec.label_transform.replace(mode="index", num_classes=None)
    )
    batch = _ready_batch(source, spec)
    assert np.asarray(batch["features"]).shape[0] == 4
    assert "torchcodec" not in sys.modules


def test_live_zenodo_uri(tmp_path: Path) -> None:
    uri = os.environ.get("XYLAX_LIVE_ZENODO_URI")
    if not uri:
        pytest.skip("Set XYLAX_LIVE_ZENODO_URI (e.g. zenodo:<record>?file=<name>).")
    split = os.environ.get("XYLAX_LIVE_ZENODO_SPLIT", "val")
    bundle = xylax.load(
        uri,
        VisionClassificationSpec.from_preset("cifar"),
        split=split,
        data_dir=tmp_path,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="eval", seed=0, num_workers=0
        ),
    )
    with bundle.iter_ready() as ready_it:
        assert next(ready_it)["image"].shape[0] == 4
