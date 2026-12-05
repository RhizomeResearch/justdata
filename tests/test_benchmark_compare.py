"""Release-gate contract of the v1.7.0 vs v2.0.0 benchmark comparison and resource audit."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from justdata.core.protocols import ArraySpec, BatchSchema

REPO_ROOT = Path(__file__).resolve().parents[1]


def _benchmark_module(name: str) -> ModuleType:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return importlib.import_module(f"benchmarks.{name}")


def _v1_report() -> dict[str, Any]:
    return {
        "workloads": [
            {
                "workload": "imagenet_rsb_a2",
                "read_mode": "cold_disk",
                "batch_size": 64,
                "v1_det_false": {
                    "input_samples_per_sec": 100.0,
                    "input_host_wait": 5.0,
                    "input_h2d_wait": 2.0,
                },
            }
        ]
    }


def _v2_report() -> dict[str, Any]:
    return {
        "tensorflow_installed": False,
        "workloads": [
            {
                "workload": "imagenet_rsb_a2",
                "read_mode": "cold_disk",
                "batch_size": 64,
                "input_samples_per_sec": 120.0,
                "input_host_wait": 4.0,
                "input_h2d_wait": 1.0,
                "peak_dev_shm_mib": 8.0,
                "leaked_shm_segments": 0,
            }
        ],
        "shm_audit": {"total_leaked_segments": 0},
    }


def _multihost_run(num_processes: int) -> dict[str, Any]:
    return {
        "num_processes": num_processes,
        "host_batch_size": 32,
        "global_batch_size": 32 * num_processes,
        "per_host_samples_per_sec": 95.0,
        "aggregate_samples_per_sec": 95.0 * num_processes,
        "per_host_scaling_efficiency": 1.0 if num_processes == 1 else 0.95,
        "peak_dev_shm_mib": 10.0,
        "dev_shm_budget_mib": 20.0,
        "leaked_shm_segments": 0,
    }


def _resources_report(process_counts: tuple[int, ...] = (1, 2)) -> dict[str, Any]:
    return {
        "dense_profiles": [
            {
                "profile": "training",
                "records": 32,
                "prefetch": 1,
                "peak_dev_shm_mib": 6.0,
                "dev_shm_budget_mib": 12.0,
                "leaked_shm_segments": 0,
            }
        ],
        "cache_check": {
            "profile": "training",
            "records": 32,
            "prefetch": 1,
            "peak_dev_shm_mib": 6.0,
            "dev_shm_budget_mib": 12.0,
            "leaked_shm_segments": 0,
        },
        "multihost_scaling": {"runs": [_multihost_run(p) for p in process_counts]},
        "shm_audit": {"total_leaked_segments": 0},
    }


def test_compare_passes_with_multihost_scaling_and_shm_within_budget() -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    passed, table, failures = compare.compare_reports(
        _v1_report(), _v2_report(), resources_data=_resources_report()
    )
    assert failures == []
    assert passed
    assert "multi-host scaling verified" in table


def _resources_without_multihost() -> dict[str, Any]:
    resources = _resources_report()
    del resources["multihost_scaling"]
    return resources


@pytest.mark.parametrize(
    "resources",
    [_resources_without_multihost(), _resources_report(process_counts=(1,))],
    ids=["absent", "single_process_only"],
)
def test_compare_fails_without_multihost_scaling_unless_opted_out(
    resources: dict[str, Any],
) -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    passed, _table, failures = compare.compare_reports(
        _v1_report(), _v2_report(), resources_data=resources
    )
    assert not passed
    assert any("Multi-host scaling gate failed" in msg for msg in failures)

    passed, table, failures = compare.compare_reports(
        _v1_report(),
        _v2_report(),
        resources_data=resources,
        allow_missing_multihost=True,
    )
    assert failures == []
    assert passed
    assert "multi-host scaling SKIPPED" in table


def _e2e_reports(
    v2_metrics: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    v1 = _v1_report()
    v1["workloads"][0]["v1_det_false"].update(
        {"step_time": 50.0, "e2e_host_wait": 6.0, "e2e_h2d_wait": 3.0}
    )
    v2 = _v2_report()
    v2["workloads"][0].update(v2_metrics)
    return v1, v2


def test_compare_passes_when_e2e_latencies_match_baseline_keys() -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    v1, v2 = _e2e_reports(
        {"step_time": 40.0, "e2e_host_wait": 5.0, "e2e_h2d_wait": 2.0}
    )
    passed, _table, failures = compare.compare_reports(
        v1, v2, resources_data=_resources_report()
    )
    assert failures == []
    assert passed


@pytest.mark.parametrize(
    ("dropped", "metric"),
    [
        (("input_host_wait",), "host-wait"),
        (("input_h2d_wait",), "H2D-wait"),
        (("input_host_wait", "input_h2d_wait"), "host-wait"),
    ],
    ids=["host_wait", "h2d_wait", "both"],
)
def test_compare_fails_when_v2_cell_lacks_baseline_latency_metric(
    dropped: tuple[str, ...], metric: str
) -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    v2 = _v2_report()
    for name in dropped:
        del v2["workloads"][0][name]
    passed, _table, failures = compare.compare_reports(
        _v1_report(), v2, resources_data=_resources_report()
    )
    assert not passed
    assert len(failures) == len(dropped)
    assert any(f"v2 has no {metric} metric `{dropped[0]}`" in msg for msg in failures)


@pytest.mark.parametrize(
    ("dropped", "metric"),
    [("input_host_wait", "host-wait"), ("input_h2d_wait", "H2D-wait")],
)
def test_compare_fails_when_v1_baseline_lacks_latency_metric(
    dropped: str, metric: str
) -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    v1 = _v1_report()
    del v1["workloads"][0]["v1_det_false"][dropped]
    passed, _table, failures = compare.compare_reports(
        v1, _v2_report(), resources_data=_resources_report()
    )
    assert not passed
    assert [f"v1(det=F) has no {metric} metric" in msg for msg in failures] == [True]


@pytest.mark.parametrize(
    ("v2_metrics", "key"),
    [
        ({"step_time": 40.0, "e2e_host_wait": 5.0}, "e2e_h2d_wait"),
        ({"step_time": 40.0, "e2e_h2d_wait": 2.0}, "e2e_host_wait"),
    ],
    ids=["h2d_wait", "host_wait"],
)
def test_compare_reads_v2_latency_under_the_baseline_metric_key(
    v2_metrics: dict[str, float], key: str
) -> None:
    # The v2 cell still reports smaller input_* waits, which must not stand in
    # for the end-to-end wait the v1.7.0 baseline measured.
    compare = _benchmark_module("compare_v1_vs_v2")
    v1, v2 = _e2e_reports(v2_metrics)
    passed, _table, failures = compare.compare_reports(
        v1, v2, resources_data=_resources_report()
    )
    assert not passed
    assert [f"`{key}`" in msg for msg in failures] == [True]


def test_compare_ignores_cells_present_only_in_v2_report() -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    v2 = _v2_report()
    v2["workloads"].append(
        {
            "workload": "imagenet_rsb_a2",
            "read_mode": "cold_disk",
            "batch_size": 128,
            "input_samples_per_sec": 1.0,
        }
    )
    passed, _table, failures = compare.compare_reports(
        _v1_report(), v2, resources_data=_resources_report()
    )
    assert failures == []
    assert passed


def _set_peak(report: dict[str, Any], location: str, peak_mib: float) -> None:
    if location == "multihost_run":
        report["multihost_scaling"]["runs"][1]["peak_dev_shm_mib"] = peak_mib
    elif location == "dense_profile":
        report["dense_profiles"][0]["peak_dev_shm_mib"] = peak_mib
    else:
        report["cache_check"]["peak_dev_shm_mib"] = peak_mib


@pytest.mark.parametrize("location", ["multihost_run", "dense_profile", "cache_check"])
def test_compare_fails_when_peak_dev_shm_exceeds_budget(location: str) -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    resources = _resources_report()
    _set_peak(resources, location, 64.0)
    passed, _table, failures = compare.compare_reports(
        _v1_report(), _v2_report(), resources_data=resources
    )
    assert not passed
    assert len(failures) == 1
    assert "exceeds budget" in failures[0]


def test_compare_checks_dense_profiles_merged_into_v2_report() -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    resources = _resources_report()
    v2 = _v2_report()
    v2["multihost_scaling"] = resources["multihost_scaling"]
    v2["dense_profiles"] = resources["dense_profiles"]
    v2["cache_check"] = resources["cache_check"]
    v2["dense_profiles"][0]["peak_dev_shm_mib"] = 64.0
    passed, _table, failures = compare.compare_reports(_v1_report(), v2)
    assert not passed
    assert ["exceeds budget" in msg for msg in failures] == [True]


@pytest.mark.parametrize("location", ["multihost_run", "dense_profile", "cache_check"])
def test_training_merge_keeps_resource_shm_budget_gates(location: str) -> None:
    training = _benchmark_module("benchmark_training")
    compare = _benchmark_module("compare_v1_vs_v2")
    resources = _resources_report()
    _set_peak(resources, location, 64.0)
    v2 = _v2_report()
    v2["shm_audit"]["peak_dev_shm_mib"] = 8.0
    training._merge_resources_report(v2, resources)
    passed, _table, failures = compare.compare_reports(_v1_report(), v2)
    assert not passed
    assert ["exceeds budget" in msg for msg in failures] == [True]


@pytest.mark.parametrize("section", ["dense_profiles", "cache_check", "both"])
def test_compare_fails_when_resource_budget_sections_are_missing(section: str) -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    resources = _resources_report()
    for key in ("dense_profiles", "cache_check"):
        if section in (key, "both"):
            del resources[key]

    passed, table, failures = compare.compare_reports(
        _v1_report(),
        _v2_report(),
        resources_data=resources,
        allow_missing_multihost=True,
    )

    assert not passed
    assert "VERDICT: PASS" not in table
    for key in ("dense_profiles", "cache_check"):
        assert any(f"no `{key}`" in msg for msg in failures) == (
            section in (key, "both")
        )


@pytest.mark.parametrize(
    "location", ["v2_cell", "v2_shm_audit", "multihost_run", "resources_shm_audit"]
)
def test_compare_fails_when_a_leaked_shm_count_is_missing(location: str) -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    v2 = _v2_report()
    resources = _resources_report()
    if location == "v2_cell":
        del v2["workloads"][0]["leaked_shm_segments"]
    elif location == "v2_shm_audit":
        del v2["shm_audit"]
    elif location == "multihost_run":
        del resources["multihost_scaling"]["runs"][1]["leaked_shm_segments"]
    else:
        del resources["shm_audit"]
    passed, _table, failures = compare.compare_reports(
        _v1_report(), v2, resources_data=resources
    )
    assert not passed
    assert ["no recorded leaked /dev/shm" in msg for msg in failures] == [True]


@pytest.mark.parametrize("location", ["multihost_run", "dense_profile", "cache_check"])
def test_compare_fails_when_resource_run_has_no_dev_shm_budget(location: str) -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    resources = _resources_report()
    if location == "multihost_run":
        del resources["multihost_scaling"]["runs"][1]["dev_shm_budget_mib"]
    elif location == "dense_profile":
        del resources["dense_profiles"][0]["dev_shm_budget_mib"]
    else:
        del resources["cache_check"]["dev_shm_budget_mib"]
    passed, _table, failures = compare.compare_reports(
        _v1_report(), _v2_report(), resources_data=resources
    )
    assert not passed
    assert ["no recorded /dev/shm budget" in msg for msg in failures] == [True]


@pytest.mark.parametrize(
    ("extra_args", "expected_code"),
    [([], 1), (["--allow-missing-multihost"], 0)],
)
def test_compare_cli_requires_multihost_scaling_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_code: int,
) -> None:
    compare = _benchmark_module("compare_v1_vs_v2")
    v1_path = tmp_path / "v1.json"
    v2_path = tmp_path / "v2.json"
    v2 = _v2_report()
    resources = _resources_without_multihost()
    v2["dense_profiles"] = resources["dense_profiles"]
    v2["cache_check"] = resources["cache_check"]
    v1_path.write_text(json.dumps(_v1_report()), encoding="utf-8")
    v2_path.write_text(json.dumps(v2), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_v1_vs_v2.py",
            "--v1-json",
            str(v1_path),
            "--v2-json",
            str(v2_path),
            *extra_args,
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        compare.main()
    assert exc_info.value.code == expected_code
    capsys.readouterr()


def test_resource_dev_shm_budget_covers_worker_buffers_and_prefetch_queue() -> None:
    resources = _benchmark_module("benchmark_input_resources")
    schema = BatchSchema(
        {
            "image": ArraySpec((None, 64, 64, 3), "uint8"),
            "mask": ArraySpec((None, 64, 64), "int32"),
            "label": ArraySpec((None,), "int32"),
            "tokens": ArraySpec((None, None), "int32"),
        }
    )
    # Per 4-row batch, only leaves >= 64 KiB go to /dev/shm: image 49,152 B stays
    # in-band, mask 65,536 B is shared, and the dynamic tokens leaf is sized from the
    # measured record (4 * 8,192 int32 = 131,072 B). In flight: 2 workers * (3
    # buffered + 1 being enqueued) + 2 prefetched + 1 in transfer, doubled for pending
    # unlinks.
    record = {"tokens": np.zeros((8_192,), dtype=np.int32)}
    budget = resources._dev_shm_budget_bytes(
        schema, 4, num_workers=2, per_worker_buffer_size=3, prefetch=2, record=record
    )
    assert budget == 2 * (2 * (3 + 1) + 2 + 1) * (65_536 + 131_072)
    with pytest.raises(ValueError, match="dynamic inner dimension"):
        resources._dev_shm_budget_bytes(
            schema, 4, num_workers=2, per_worker_buffer_size=3, prefetch=2
        )
    assert (
        resources._dev_shm_budget_bytes(
            schema, 4, num_workers=0, per_worker_buffer_size=3, prefetch=2
        )
        == 0
    )
