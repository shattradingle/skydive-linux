"""Exercise benchmark comparison at the CLI and report boundaries."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from benchmarks.bench_report import compare_reports, extract_metrics, render_markdown

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_bench_report_compares_matching_capture_reports(tmp_path):
    baseline = tmp_path / "baseline.json"
    current = tmp_path / "current.json"
    baseline.write_text(json.dumps({"cap_full": {"p50_ms": 6.5, "p95_ms": 10.0}}))
    current.write_text(json.dumps({"cap_full": {"p50_ms": 6.0, "p95_ms": 9.0}}))
    out_md = tmp_path / "dashboard.md"
    out_json = tmp_path / "dashboard.json"

    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "bench_report.py"),
            "--baseline",
            str(baseline),
            "--current",
            str(current),
            "--out",
            str(out_md),
            "--json-out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    md = out_md.read_text(encoding="utf-8")
    assert "PASS" in md
    for key in (
        "cap_p50_ms",
        "cap_p95_ms",
        "diff_p50_ms",
        "diff_p95_ms",
        "vlm_calls",
        "image_bytes",
        "verified_rate",
        "verified_jobs_per_human_hour",
    ):
        assert key in md
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["current_metrics"]["cap_p95_ms"] == 9.0


def test_bench_report_catches_synthetic_p95_latency_and_verified_regressions(tmp_path):
    base_p = tmp_path / "base.json"
    cur_p = tmp_path / "cur_regressed.json"
    base_p.write_text(
        json.dumps({"cap_p50_ms": 6.5, "cap_p95_ms": 10.0, "diff_p50_ms": 4.2, "diff_p95_ms": 5.0, "verified_rate": 1.0}),
        encoding="utf-8",
    )
    # 1.35x p95 latency regression (> 1.20x threshold)
    cur_p.write_text(
        json.dumps({"cap_p50_ms": 8.0, "cap_p95_ms": 13.5, "diff_p50_ms": 4.3, "diff_p95_ms": 5.1, "verified_rate": 1.0}),
        encoding="utf-8",
    )

    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "bench_report.py"),
            "--baseline",
            str(base_p),
            "--current",
            str(cur_p),
            "--max-p95-regression",
            "0.20",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode != 0
    combined = res.stdout + "\n" + res.stderr
    assert "REGRESSION" in combined
    assert "cap_p95_ms" in combined

    # Also verify verified_rate drop and false_verified > 0 fail cleanly
    rep_vr = compare_reports(
        {"cap_p95_ms": 10.0, "verified_rate": 1.0},
        {"cap_p95_ms": 10.5, "verified_rate": 0.80, "false_verified": 1},
    )
    assert rep_vr["ok"] is False
    assert any("verified_rate" in r for r in rep_vr["regressions"])
    assert any("false_verified" in r for r in rep_vr["regressions"])
    md = render_markdown(rep_vr)
    assert "Regressions Detected" in md


def test_extract_metrics_supports_bench_latency_and_clean_pass():
    m = extract_metrics({"capture": {"p50_ms": 6.2, "p95_ms": 10.4}, "diff": {"p50_ms": 4.1, "p95_ms": 4.9}, "verified_rate": 0.99})
    assert m["cap_p50_ms"] == 6.2
    assert m["cap_p95_ms"] == 10.4
    assert m["diff_p50_ms"] == 4.1
    assert m["diff_p95_ms"] == 4.9
    rep = compare_reports({"cap_p95_ms": 10.0, "diff_p95_ms": 5.0}, m, max_p95_regression=0.20)
    assert rep["ok"] is True


def test_missing_gate_metrics_cannot_pass():
    report = compare_reports({"cap_p95_ms": 10.0}, {"cap_full": {"p95_ms": float("inf")}, "verified_rate": 1.0})
    assert report["ok"] is False
    assert report["current_metrics"]["cap_p95_ms"] is None
    assert report["regressions"] == ["Missing current measurement for cap_p95_ms."]


def test_wall_clock_throughput_and_planner_calls_keep_their_units():
    metrics = extract_metrics({"verified_jobs": 2, "wall_seconds": 1800, "planner_calls": 3})
    assert metrics["verified_jobs_per_wall_hour"] == 4
    assert metrics["verified_jobs_per_human_hour"] is None
    assert metrics["planner_calls"] == 3
    assert metrics["vlm_calls"] is None


def test_simulated_contract_results_cannot_pass_a_live_gate():
    report = compare_reports(
        {"p95_ms": 12.0},
        {"simulated_only": True, "p95_ms": 0.01, "verified_rate": 1.0},
    )
    assert report["ok"] is False
    assert report["current_metrics"]["verified_rate"] is None
