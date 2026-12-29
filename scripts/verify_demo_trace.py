#!/usr/bin/env python3
"""Zero-dependency stdlib verifier for the real-app live demo trace, compiled procedure,
and rendered GIF manifest. Fails non-zero on any mismatch or canary leak."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACE_PATH = REPO_ROOT / "docs/benchmarks/real_app_demo_trace.jsonl"
PROC_PATH = REPO_ROOT / "docs/benchmarks/compiled_procedure_sample.json"
MANIFEST_PATH = REPO_ROOT / "docs/benchmarks/real_app_demo_manifest.json"
GIF_PATH = REPO_ROOT / "docs/media/seatbox-real-app-demo.gif"

FORBIDDEN_COORD_KEYS = {"x", "y", "from", "to", "from_x", "from_y", "to_x", "to_y"}
FORBIDDEN_IMAGE_KEYS = {"jpeg", "jpeg_b64", "image", "image_url", "screenshot", "pixels"}


def main() -> int:
    for p in (TRACE_PATH, PROC_PATH, MANIFEST_PATH, GIF_PATH):
        if not p.exists():
            print(f"FAIL: missing required artifact {p}", file=sys.stderr)
            return 1

    gif_hdr = GIF_PATH.read_bytes()[:6]
    if gif_hdr not in (b"GIF87a", b"GIF89a"):
        print(f"FAIL: {GIF_PATH} is not a valid GIF ({gif_hdr!r})", file=sys.stderr)
        return 1

    events = [json.loads(ln) for ln in TRACE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    meta = next((e for e in events if e.get("event") == "run_meta"), None)
    assert meta is not None, "missing run_meta event"

    sway_steps = [e for e in events if e.get("stack") == "seatbox" and e.get("event") == "step"]
    xvfb_steps = [e for e in events if e.get("stack") == "xvfb" and e.get("event") == "step"]
    assert len(sway_steps) == 10, f"expected 10 seatbox steps, got {len(sway_steps)}"
    assert len(xvfb_steps) == 10, f"expected 10 xvfb steps, got {len(xvfb_steps)}"

    sway_diff = next(e for e in events if e.get("stack") == "seatbox" and e.get("event") == "cap_diff_static")
    xvfb_static = next(e for e in events if e.get("stack") == "xvfb" and e.get("event") == "static_recapture")
    compiled = next(e for e in events if e.get("stack") == "seatbox" and e.get("event") == "procedure_compiled")
    sway_sum = next(e for e in events if e.get("stack") == "seatbox" and e.get("event") == "summary")
    xvfb_sum = next(e for e in events if e.get("stack") == "xvfb" and e.get("event") == "summary")
    sqlite_verifies = [e for e in events if e.get("stack") == "seatbox" and e.get("event") == "sqlite_verify"]

    # Hard anti-faking assertions on trace
    assert sway_sum["vlm_calls"] == 0, sway_sum
    assert sway_sum["planner_calls_replay"] == 0, sway_sum
    assert sway_sum["sqlite_rows_verified"] == 2, sway_sum
    assert xvfb_sum["sqlite_rows_verified"] == 2, xvfb_sum
    assert sway_diff["jpeg_bytes"] == 0, sway_diff
    assert compiled["canary_leaks"] == 0, compiled
    assert len(sqlite_verifies) == 2 and all(v.get("ok") is True for v in sqlite_verifies), sqlite_verifies

    # Verify compiled procedure on disk is secret-free & coord-free
    proc_text = PROC_PATH.read_text(encoding="utf-8")
    for canary in (meta["ticket_1"]["title"], meta["ticket_1"]["shadow_notes"]):
        assert canary not in proc_text, f"canary leaked in procedure: {canary!r}"
    proc_data = json.loads(proc_text)
    proc = proc_data["create_incident_ticket"]
    assert len(proc["steps"]) == 5, proc["steps"]
    for step in proc["steps"]:
        extra_keys = {str(k).lower() for k in (step.get("extra") or {})}
        assert not (extra_keys & FORBIDDEN_COORD_KEYS), f"coord key in step: {step}"
        assert not (extra_keys & FORBIDDEN_IMAGE_KEYS), f"image key in step: {step}"

    # Recompute derived summary strictly from raw per-step events and assert exact match to manifest
    sway_caps = [float(s["capture"]["cap_wall_ms"]) for s in sway_steps]
    xvfb_caps = [float(s["capture"]["cap_wall_ms"]) for s in xvfb_steps]
    sway_acts = [float(s["action_ms"]) for s in sway_steps]
    xvfb_acts = [float(s["action_ms"]) for s in xvfb_steps]

    expected = {
        "sway_cap_p50_ms": round(statistics.median(sway_caps), 2),
        "xvfb_cap_p50_ms": round(statistics.median(xvfb_caps), 2),
        "cap_speedup_x": round(round(statistics.median(xvfb_caps), 2) / round(statistics.median(sway_caps), 2), 1),
        "sway_workflow_ms": round(sum(sway_caps) + sum(sway_acts), 2),
        "xvfb_workflow_ms": round(sum(xvfb_caps) + sum(xvfb_acts), 2),
        "workflow_speedup_x": round(round(sum(xvfb_caps) + sum(xvfb_acts), 2) / round(sum(sway_caps) + sum(sway_acts), 2), 1),
        "sway_static_diff_bytes": int(sway_diff["jpeg_bytes"]),
        "sway_static_diff_ms": round(float(sway_diff["diff_ms"]), 2),
        "xvfb_static_recap_bytes": int(xvfb_static["jpeg_bytes"]),
        "xvfb_static_recap_ms": round(float(xvfb_static["cap_wall_ms"]), 2),
        "compile_ms": round(float(compiled["compile_ms"]), 2),
        "compiled_steps": int(compiled["step_count"]),
        "canary_leaks": int(compiled["canary_leaks"]),
        "vlm_calls": 0,
        "planner_calls_replay": 0,
        "sway_sqlite_rows": 2,
        "xvfb_sqlite_rows": 2,
    }

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["derived_summary"] == expected, f"manifest mismatch:\n got={manifest['derived_summary']}\n exp={expected}"
    assert manifest["gif_bytes"] == GIF_PATH.stat().st_size, "gif byte size mismatch with manifest"

    # Cross-check every per-step frame in manifest against trace
    step_frames = [f for f in manifest["frames"] if "step_id" in f]
    assert len(step_frames) == 10, f"expected 10 step frames, got {len(step_frames)}"
    sway_cum = 0.0
    xvfb_cum = 0.0
    for i, mf in enumerate(step_frames):
        se = sway_steps[i]
        xe = xvfb_steps[i]
        s_cap = round(float(se["capture"]["cap_wall_ms"]), 2)
        s_act = round(float(se["action_ms"]), 2)
        sway_cum = round(sway_cum + s_cap + s_act, 1)
        x_cap = round(float(xe["capture"]["cap_wall_ms"]), 2)
        x_act = round(float(xe["action_ms"]), 2)
        xvfb_cum = round(xvfb_cum + x_cap + x_act, 1)
        assert mf["step_id"] == se["step_id"]
        assert mf["sway_cap_ms"] == s_cap
        assert mf["sway_action_ms"] == s_act
        assert mf["sway_cum_ms"] == sway_cum
        assert mf["sway_sqlite_rows"] == se["sqlite_rows"]
        assert mf["xvfb_cap_ms"] == x_cap
        assert mf["xvfb_action_ms"] == x_act
        assert mf["xvfb_cum_ms"] == xvfb_cum
        assert mf["xvfb_sqlite_rows"] == xe["sqlite_rows"]
        assert mf["vlm_calls"] == 0

    print(
        f"DEMO_TRACE_VERIFIED OK: 10/10 steps matched | "
        f"cap p50 {expected['sway_cap_p50_ms']} ms vs {expected['xvfb_cap_p50_ms']} ms ({expected['cap_speedup_x']}x) | "
        f"static diff {expected['sway_static_diff_bytes']} B vs {expected['xvfb_static_recap_bytes']} B | "
        f"workflow {expected['sway_workflow_ms']} ms vs {expected['xvfb_workflow_ms']} ms ({expected['workflow_speedup_x']}x) | "
        f"VLM=0 | SQLite=2/2 | canary_leaks=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
