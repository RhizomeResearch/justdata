"""Compare frozen v1.7.0 TensorFlow vs v2.0.0 zero-TensorFlow benchmark JSON reports.

Run from the repository root:

    uv run python benchmarks/compare_v1_vs_v2.py \\
        --v1-json /path/to/v1_report.json \\
        --v2-json /path/to/v2_report.json

Enforces the v2.0.0 performance non-regression gate against unthrottled
``v1.7.0 (deterministic=False)``:
- Input throughput (samples/sec) ``>= v1.7.0 (deterministic=False)``
- Host-wait latency (ms) ``<= v1.7.0 (deterministic=False)``
- H2D-wait latency (ms) ``<= v1.7.0 (deterministic=False)``
- End-to-end training step latency (ms) ``<= v1.7.0 (deterministic=False)``
- Zero leaked ``/dev/shm`` segments across all v2.0.0 cells and resource audits
- ``>= 90%`` per-host input scaling efficiency across simulated/real multi-host runs
  when multi-host scaling data is present (reported explicitly as ``SKIPPED`` when
  absent unless ``--require-multihost`` is passed)

Additionally prints the speedup comparison against ``v1.7.0 (deterministic=True)``.
Exits ``0`` on full PASS and ``1`` on any regression or validation error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def _metric_ms(entry: dict[str, Any], key: str, stat: str = "mean_ms") -> float | None:
    val = entry.get(key)
    if isinstance(val, dict):
        num = val.get(stat)
        return float(num) if num is not None else None
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _resolve_host_wait_ms(entry: dict[str, Any]) -> float | None:
    # Prefer end-to-end host wait when a training step ran; fall back to input host wait.
    if "step_time" in entry:
        val = _metric_ms(entry, "e2e_host_wait")
        if val is not None:
            return val
    return _metric_ms(entry, "input_host_wait")


def _resolve_h2d_wait_ms(entry: dict[str, Any]) -> float | None:
    if "step_time" in entry:
        val = _metric_ms(entry, "e2e_h2d_wait")
        if val is not None:
            return val
    val = _metric_ms(entry, "input_h2d_wait")
    if val is not None:
        return val
    return _metric_ms(entry, "input_h2d_put")


def _index_v1_entries(
    v1_data: dict[str, Any],
) -> dict[tuple[str, str, int], dict[str, dict[str, Any]]]:
    indexed: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for entry in v1_data.get("workloads", []):
        workload = str(entry["workload"])
        read_mode = str(entry.get("read_mode", "cold_disk"))
        batch_size = int(entry["batch_size"])
        key = (workload, read_mode, batch_size)
        slot = indexed.setdefault(key, {})
        if "v1_det_false" in entry:
            slot["det_false"] = entry["v1_det_false"]
            if "v1_det_true" in entry and entry["v1_det_true"] is not None:
                slot["det_true"] = entry["v1_det_true"]
        else:
            det_flag = bool(entry.get("deterministic", False))
            slot["det_true" if det_flag else "det_false"] = entry
    return indexed


def _index_v2_entries(
    v2_data: dict[str, Any],
) -> dict[tuple[str, str, int], dict[str, Any]]:
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for entry in v2_data.get("workloads", []):
        key = (
            str(entry["workload"]),
            str(entry.get("read_mode", "cold_disk")),
            int(entry["batch_size"]),
        )
        indexed[key] = entry
    return indexed


def _fmt_ratio(num: float | None, den: float | None) -> str:
    if num is None or den is None or den <= 0.0:
        return "n/a"
    return f"{num / den:.2f}x"


def _fmt_float(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.2f}{suffix}"


def _format_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    header_line = (
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    )
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def compare_reports(
    v1_data: dict[str, Any],
    v2_data: dict[str, Any],
    *,
    resources_data: dict[str, Any] | None = None,
    min_scaling_efficiency: float = 0.90,
    tolerance: float = 0.0,
    require_multihost: bool = False,
) -> tuple[bool, str, list[str]]:
    """Compare v1.7.0 and v2.0.0 benchmark reports and return ``(passed, table, failures)``."""
    v1_map = _index_v1_entries(v1_data)
    v2_map = _index_v2_entries(v2_data)

    failures: list[str] = []
    if v2_data.get("tensorflow_installed") is True:
        failures.append(
            "v2 report indicates TensorFlow is installed in the v2 benchmark environment."
        )

    matched_keys = sorted(set(v1_map.keys()) & set(v2_map.keys()))
    missing_in_v2 = sorted(set(v1_map.keys()) - set(v2_map.keys()))
    if not matched_keys:
        failures.append(
            "No matching (workload, read_mode, batch_size) entries between v1 and v2 reports."
        )
    for key in missing_in_v2:
        failures.append(f"Missing v2 benchmark cell for v1 entry {key}.")

    headers = [
        "Workload",
        "Mode",
        "B",
        "v1 det=F in/step",
        "v1 det=T in/step",
        "v2.0 in/step",
        "vs det=F (in/step)",
        "vs det=T (in/step)",
        "Host wait (v1F->v2)",
        "H2D wait (v1F->v2)",
        "SHM (MiB/leak)",
        "Gate",
    ]
    rows: list[list[str]] = []

    for key in matched_keys:
        workload, read_mode, batch_size = key
        v1_slot = v1_map[key]
        v1_f = v1_slot.get("det_false")
        v1_t = v1_slot.get("det_true")
        v2 = v2_map[key]
        cell_failures: list[str] = []

        if v1_f is None:
            cell_failures.append(
                f"{key}: missing v1.7.0 (deterministic=False) baseline."
            )
            rows.append(
                [
                    workload,
                    read_mode,
                    str(batch_size),
                    "missing",
                    "n/a",
                    "n/a",
                    "n/a",
                    "n/a",
                    "n/a",
                    "n/a",
                    "n/a",
                    "FAIL",
                ]
            )
            failures.extend(cell_failures)
            continue

        # 1. Input throughput >= v1.7.0 (deterministic=False)
        v1_f_in = float(v1_f["input_samples_per_sec"])
        v2_in = float(v2["input_samples_per_sec"])
        if v2_in < v1_f_in * (1.0 - tolerance):
            cell_failures.append(
                f"{key}: input throughput regression: v2={v2_in:.2f} < v1(det=F)={v1_f_in:.2f} samp/s"
            )

        # 2. Host-wait latency <= v1.7.0 (deterministic=False)
        v1_f_host = _resolve_host_wait_ms(v1_f)
        v2_host = _resolve_host_wait_ms(v2)
        if v1_f_host is not None and v2_host is not None:
            if v2_host > v1_f_host * (1.0 + tolerance):
                cell_failures.append(
                    f"{key}: host-wait regression: v2={v2_host:.2f}ms > v1(det=F)={v1_f_host:.2f}ms"
                )
        v1_f_in_host = _metric_ms(v1_f, "input_host_wait")
        v2_in_host = _metric_ms(v2, "input_host_wait")
        if v1_f_in_host is not None and v2_in_host is not None:
            if v2_in_host > v1_f_in_host * (1.0 + tolerance):
                cell_failures.append(
                    f"{key}: input host-wait regression: v2={v2_in_host:.2f}ms > v1(det=F)={v1_f_in_host:.2f}ms"
                )

        # 3. H2D-wait latency <= v1.7.0 (deterministic=False)
        v1_f_h2d = _resolve_h2d_wait_ms(v1_f)
        v2_h2d = _resolve_h2d_wait_ms(v2)
        if v1_f_h2d is not None and v2_h2d is not None:
            if v2_h2d > v1_f_h2d * (1.0 + tolerance):
                cell_failures.append(
                    f"{key}: H2D-wait regression: v2={v2_h2d:.2f}ms > v1(det=F)={v1_f_h2d:.2f}ms"
                )

        # 4. End-to-end training step time <= v1.7.0 (deterministic=False)
        v1_f_step = _metric_ms(v1_f, "step_time")
        v2_step = _metric_ms(v2, "step_time")
        if v1_f_step is not None:
            if v2_step is None:
                cell_failures.append(
                    f"{key}: v1(det=F) completed step ({v1_f_step:.2f}ms) but v2 failed: {v2.get('step_error')}"
                )
            elif v2_step > v1_f_step * (1.0 + tolerance):
                cell_failures.append(
                    f"{key}: step-time regression: v2={v2_step:.2f}ms > v1(det=F)={v1_f_step:.2f}ms"
                )

        # 5. Zero leaked /dev/shm segments
        leaked = int(v2.get("leaked_shm_segments", 0))
        if leaked != 0:
            cell_failures.append(f"{key}: leaked {leaked} /dev/shm segments.")

        v1_t_in = float(v1_t["input_samples_per_sec"]) if v1_t is not None else None
        v1_t_step = _metric_ms(v1_t, "step_time") if v1_t is not None else None

        v1_f_col = f"{v1_f_in:.1f}/s / {_fmt_float(v1_f_step, 'ms')}"
        v1_t_col = (
            f"{v1_t_in:.1f}/s / {_fmt_float(v1_t_step, 'ms')}"
            if v1_t_in is not None
            else "n/a"
        )
        v2_col = f"{v2_in:.1f}/s / {_fmt_float(v2_step, 'ms')}"
        sp_f_col = f"{_fmt_ratio(v2_in, v1_f_in)} / {_fmt_ratio(v1_f_step, v2_step)}"
        sp_t_col = f"{_fmt_ratio(v2_in, v1_t_in)} / {_fmt_ratio(v1_t_step, v2_step)}"
        host_col = f"{_fmt_float(v1_f_host, 'ms')} -> {_fmt_float(v2_host, 'ms')}"
        h2d_col = f"{_fmt_float(v1_f_h2d, 'ms')} -> {_fmt_float(v2_h2d, 'ms')}"
        shm_col = f"{float(v2.get('peak_dev_shm_mib', 0.0)):.1f} / {leaked}"

        rows.append(
            [
                workload,
                read_mode,
                str(batch_size),
                v1_f_col,
                v1_t_col,
                v2_col,
                sp_f_col,
                sp_t_col,
                host_col,
                h2d_col,
                shm_col,
                "FAIL" if cell_failures else "PASS",
            ]
        )
        failures.extend(cell_failures)

    # Check global /dev/shm audit
    shm_audit = v2_data.get("shm_audit", {})
    if int(shm_audit.get("total_leaked_segments", 0)) != 0:
        failures.append(
            f"v2 shm_audit reported {shm_audit['total_leaked_segments']} leaked /dev/shm segments."
        )

    sections: list[str] = [
        "### v1.7.0 vs v2.0.0 Performance Non-Regression Gate",
        "",
        _format_markdown_table(headers, rows),
    ]

    # Multi-host per-host scaling efficiency gate
    mh_data = (
        resources_data.get("multihost_scaling")
        if resources_data is not None and resources_data.get("multihost_scaling")
        else v2_data.get("multihost_scaling")
    )
    mh_runs = mh_data.get("runs", []) if isinstance(mh_data, dict) else []
    if mh_data is not None and mh_runs:
        mh_headers = [
            "Hosts (P)",
            "B_host",
            "B_global",
            "Per-host samp/s",
            "Aggregate samp/s",
            "Scaling eff.",
            "Peak SHM (MiB)",
            "Leaked SHM",
            "Gate",
        ]
        mh_rows: list[list[str]] = []
        has_multi_process = False
        for run in mh_runs:
            p_count = int(run["num_processes"])
            eff = float(run["per_host_scaling_efficiency"])
            leaked = int(run.get("leaked_shm_segments", 0))
            run_fail: list[str] = []
            if p_count > 1:
                has_multi_process = True
                if eff < min_scaling_efficiency:
                    run_fail.append(
                        f"multihost P={p_count}: scaling efficiency {eff * 100:.2f}% "
                        f"< {min_scaling_efficiency * 100:.1f}%"
                    )
            if leaked != 0:
                run_fail.append(
                    f"multihost P={p_count}: leaked {leaked} /dev/shm segments"
                )
            failures.extend(run_fail)
            mh_rows.append(
                [
                    str(p_count),
                    str(run["host_batch_size"]),
                    str(run["global_batch_size"]),
                    f"{float(run['per_host_samples_per_sec']):.1f}",
                    f"{float(run['aggregate_samples_per_sec']):.1f}",
                    f"{eff * 100:.1f}%",
                    f"{float(run.get('peak_dev_shm_mib', 0.0)):.1f}",
                    str(leaked),
                    "FAIL" if run_fail else "PASS",
                ]
            )
        if require_multihost and not has_multi_process:
            failures.append(
                "Required multi-host scaling gate needs at least one P > 1 run."
            )
        sections.extend(
            [
                "",
                "### Multi-Host Per-Host Input Scaling Efficiency",
                "",
                _format_markdown_table(mh_headers, mh_rows),
            ]
        )
        mh_status = "verified"
    elif require_multihost:
        reason = (
            "`multihost_scaling` present but contains no runs"
            if mh_data is not None
            else "missing `multihost_scaling` data (pass --resources-json or merge resources report into --v2-json)"
        )
        failures.append(f"Required multi-host scaling gate failed: {reason}.")
        sections.extend(
            [
                "",
                "### Multi-Host Per-Host Input Scaling Efficiency",
                "",
                f"FAIL: {reason} (`--require-multihost` is set).",
            ]
        )
        mh_status = "FAIL"
    else:
        reason = (
            "`multihost_scaling` present but contains no runs"
            if mh_data is not None
            else "`multihost_scaling` data not present in `--v2-json` or `--resources-json`"
        )
        sections.extend(
            [
                "",
                "### Multi-Host Per-Host Input Scaling Efficiency",
                "",
                f"SKIPPED: {reason} (pass `--require-multihost` to enforce the "
                f"`>= {min_scaling_efficiency * 100:.0f}%` multi-host scaling gate).",
            ]
        )
        mh_status = "SKIPPED"

    if resources_data is not None:
        res_leaked = int(
            resources_data.get("shm_audit", {}).get("total_leaked_segments", 0)
        )
        if res_leaked != 0:
            failures.append(
                f"resources shm_audit reported {res_leaked} leaked /dev/shm segments."
            )

    passed = len(failures) == 0
    sections.append("")
    if passed:
        mh_note = (
            "multi-host scaling verified"
            if mh_status == "verified"
            else "multi-host scaling SKIPPED"
        )
        sections.append(
            f"VERDICT: PASS ({len(matched_keys)} workload cells verified; "
            f"0 regressions vs v1.7.0 deterministic=False; 0 leaked /dev/shm segments; {mh_note})."
        )
    else:
        sections.append(f"VERDICT: FAIL ({len(failures)} check(s) failed):")
        for msg in failures:
            sections.append(f"  - {msg}")

    return passed, "\n".join(sections), failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-json", type=Path, required=True)
    parser.add_argument("--v2-json", type=Path, required=True)
    parser.add_argument("--resources-json", type=Path, default=None)
    parser.add_argument("--min-scaling-efficiency", type=float, default=0.90)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument(
        "--require-multihost",
        action="store_true",
        help="Fail if multi-host scaling data (including at least one P > 1 run) is absent.",
    )
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args()

    v1_data = json.loads(args.v1_json.read_text(encoding="utf-8"))
    v2_data = json.loads(args.v2_json.read_text(encoding="utf-8"))
    resources_data = (
        json.loads(args.resources_json.read_text(encoding="utf-8"))
        if args.resources_json is not None
        else None
    )

    passed, output, _failures = compare_reports(
        v1_data,
        v2_data,
        resources_data=resources_data,
        min_scaling_efficiency=args.min_scaling_efficiency,
        tolerance=args.tolerance,
        require_multihost=args.require_multihost,
    )
    print(output)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(output + "\n", encoding="utf-8")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
