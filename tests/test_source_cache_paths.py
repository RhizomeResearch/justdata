"""Core source cache paths, URI loader registry, and digest/path helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

import justdata.core.sources as core_sources


def test_source_cache_dir_uses_uniform_default_root() -> None:
    assert core_sources.source_cache_dir(None, "zenodo", "123") == (
        Path.home() / ".cache" / "justdata" / "zenodo" / "123"
    )


def test_source_cache_dir_appends_parts_to_explicit_root(tmp_path: Path) -> None:
    assert core_sources.source_cache_dir(tmp_path, "hf", "vision") == (
        tmp_path / "hf" / "vision"
    )


def test_register_source_loader_exist_ok_keeps_first_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(core_sources, "_SOURCE_LOADERS", {})

    def first(*args, **kwargs):
        return []

    def second(*args, **kwargs):
        return []

    core_sources.register_source_loader("demo:")(first)
    with pytest.raises(ValueError, match="already exists"):
        core_sources.register_source_loader("demo:")(second)
    assert core_sources.register_source_loader("demo:", exist_ok=True)(second) is second
    assert core_sources.get_source_loader("demo:x") is first


def test_stream_sha256_entries_frames_each_entry() -> None:
    digest = core_sources.stream_sha256_entries({"kind": "k"}, iter([["a", 1], "b"]))
    assert digest == core_sources.stream_sha256_entries({"kind": "k"}, [["a", 1], "b"])
    assert len(digest) == 64
    # Length framing keeps entry boundaries significant.
    assert digest != core_sources.stream_sha256_entries({"kind": "k"}, ["a", 1, "b"])
    assert digest != core_sources.stream_sha256_entries({"kind": "j"}, [["a", 1], "b"])


def test_root_relative_path_helpers(tmp_path: Path) -> None:
    nested = tmp_path / "split" / "cls" / "img.png"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"12345")
    assert (
        core_sources.root_relative_posix_path(nested, tmp_path) == "split/cls/img.png"
    )
    rel, size, mtime_ns = core_sources.root_relative_stat_entry(nested, tmp_path)
    assert (rel, size, mtime_ns) == ("split/cls/img.png", 5, nested.stat().st_mtime_ns)
    with pytest.raises(ValueError, match="outside root"):
        core_sources.root_relative_posix_path(tmp_path.parent / "x", tmp_path)
    with pytest.raises(FileNotFoundError):
        core_sources.root_relative_stat_entry(tmp_path / "missing.png", tmp_path)
