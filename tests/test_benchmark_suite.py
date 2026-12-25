"""Check contract-suite reporting and the optional capture measurement boundary."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench_jobs


@pytest.mark.asyncio
async def test_baseline6_manifest_schema_and_determinism():
    r1 = await bench_jobs.run_benchmark(mix="baseline6", seed=42, skip_live_latency=True)
    r2 = await bench_jobs.run_benchmark(mix="baseline6", seed=42, skip_live_latency=True)

    for key in (
        "git_rev",
        "mix",
        "seed",
        "compositor",
        "model",
        "verified_rate",
        "p50_ms",
        "p95_ms",
        "vlm_calls",
        "image_bytes",
        "verified_jobs_per_human_hour",
        "suite",
    ):
        assert key in r1

    assert r1["mix"] == "baseline6"
    assert r1["p50_ms"] is None and r1["p95_ms"] is None
    assert r1["vlm_calls"] is None
    assert r1["verified_rate"] >= 0.90
    assert r1["false_verified_rate"] == 0.0
    assert r1["suite"]["manifest"]["total_trials"] > 0
    assert [j["job"] for j in r1["suite"]["jobs"]] == [j["job"] for j in r2["suite"]["jobs"]]
    assert [j["oracle_verified"] for j in r1["suite"]["jobs"]] == [j["oracle_verified"] for j in r2["suite"]["jobs"]]


def test_cli_writes_atomic_manifest_and_rejects_unknown_mix(tmp_path):
    out_ok = tmp_path / "baseline.json"
    proc_ok = subprocess.run(
        [sys.executable, str(ROOT / "bench_jobs.py"), "--mix", "baseline6", "--skip-live-latency", "--out", str(out_ok)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    data = json.loads(out_ok.read_text(encoding="utf-8"))
    assert data["mix"] == "baseline6"
    assert not out_ok.with_suffix(".json.tmp").exists()

    out_bad = tmp_path / "bad.json"
    proc_bad = subprocess.run(
        [sys.executable, str(ROOT / "bench_jobs.py"), "--mix", "nonexistent", "--out", str(out_bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0
    assert not out_bad.exists()
    assert not out_bad.with_suffix(".json.tmp").exists()
