"""Opt-in network smoke tests against upstream catalogs (``pytest -o addopts= -m live_sources``)."""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import os
from pathlib import Path
import signal
import socket
import sys
from typing import Any
import zipfile

import numpy as np
import pytest

import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic.presets import ast_speechcommands_16k_1s_fbank128
from xylax.core.filters import filter_by_metadata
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


def test_live_shift_labels_download_verify_and_index(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import HfApi
    import pyarrow.ipc as ipc

    from xylax.vision.host.sources import load_shift_splits

    root, index_dir = tmp_path / "shift", tmp_path / "index"
    relative = "discrete/images/val/front"
    directory = root / relative
    directory.mkdir(parents=True)
    # img.zip (2 GB) is always required, so a stand-in keeps the download to the 51 MB
    # det_2d.json. Empty, it fails indexing at the first labeled frame.
    zipfile.ZipFile(directory / "img.zip", "w").close()
    with pytest.raises(ValueError, match=r"img\.zip has no member"):
        load_shift_splits(
            "front", ["val"], root=root, index_dir=index_dir, download=True
        )
    (info,) = HfApi().get_paths_info(
        "RhizomeResearch/SHIFT", [f"{relative}/det_2d.json"], repo_type="dataset"
    )
    with (directory / "det_2d.json").open("rb") as labels:
        assert hashlib.file_digest(labels, "sha256").hexdigest() == info.lfs.sha256

    # Zero-byte members named after the labeled frames let the frame index build.
    with ipc.open_file(index_dir / relative / "det_2d.json.arrow") as reader:
        frames = reader.read_all().select(["video", "frame_index"]).to_pylist()
    with zipfile.ZipFile(directory / "img.zip", "w") as archive:
        for frame in frames:
            name = f"{frame['video']}/{frame['frame_index']:08d}_img_front.jpg"
            archive.writestr(name, b"")
    (source,) = load_shift_splits(
        "front", ["val"], root=root, index_dir=index_dir, download=True
    )
    # 500 sequences of 50 labeled frames; frame 500 has no labels.
    assert len(source) == 500 * 50
    clear = filter_by_metadata(weather_coarse="clear").select_indices(source)
    assert 0 < len(clear) < len(source)
    assert source.get_record_metadata(int(clear[0]))["weather_coarse"] == "clear"

    with pytest.raises(FileNotFoundError) as excinfo:
        load_shift_splits(
            "front", ["val"], root=root, index_dir=index_dir, annotations=("semseg",)
        )
    message = str(excinfo.value)
    assert f"  {relative}/semseg.zip (" in message
    assert f"{relative}/det_2d.json" not in message
    assert "hf download RhizomeResearch/SHIFT --repo-type dataset" in message
