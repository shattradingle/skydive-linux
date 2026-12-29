"""Negative controls for the published benchmark and application recording."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("case", "replacement", "error"), [
    ("capture_changing", "0", "wrong frame"),
    ("click_e2e", "1x1", "wrong target"),
    ("capture_static", None, "equal sample counts"),
])
def test_benchmark_rejects_wrong_or_missing_observations(tmp_path, monkeypatch, case, replacement, error):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from benchmark_results import CSV, load_summary

    with CSV.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    item = next(row for row in rows if row["benchmark"] == case)
    if replacement is None:
        rows.remove(item)
    else:
        item["observed"] = replacement
    path = tmp_path / "samples.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=error):
        load_summary(path)


def test_demo_verifier_decodes_frame_count_and_detects_trace_changes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from verify_demo_trace import verify

    root = tmp_path / "docs"
    shutil.copytree(ROOT / "docs", root)
    manifest = root / "benchmarks/real_app_demo_manifest.json"
    data = json.loads(manifest.read_text())
    data["frame_count"] -= 1
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="GIF frame count"):
        verify(root)
    trace = root / "benchmarks/real_app_demo_trace.jsonl"
    trace.write_text(trace.read_text() + "\n")
    with pytest.raises(ValueError, match="trace digest"):
        verify(root)
