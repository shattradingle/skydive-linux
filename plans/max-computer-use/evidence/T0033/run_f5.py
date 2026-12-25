#!/usr/bin/env python3
"""Fork Experiment F5 (T0033): SHM CAP/CAP_DIFF vs DMA-BUF (renderD128) Ceiling Benchmark.

Measures 200 frames at 1920x1080 and 2560x1440 across 1 seat and 2 concurrent seats:
  - Candidate A1: Production SHM full-frame CAP (scale=1.0, q=80)
  - Candidate A2: Production SHM dirty-rect CAP_DIFF (q=80)
  - Candidate B:  DMA-BUF wlr-screencopy v3 + GBM /dev/dri/renderD128 + TurboJPEG (q=80)
Captures p50/p95 latency, CPU%, and stability to resolve F5 honestly.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from skydive.native_client import NativeWaylandClient
from skydive.seat import SeatConfig, SeatManager
from skydive.timing import monotonic_ms

EVIDENCE_DIR = Path(__file__).resolve().parent
DMABUF_BIN = EVIDENCE_DIR / "dmabuf_bench"
PROTO_BIN = EVIDENCE_DIR / "probe_proto"


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 3)


def _proc_cpu_ms(pid: int) -> float:
    try:
        txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        rp = txt.rfind(")")
        fields = txt[rp + 2 :].split()
        ticks = int(fields[11]) + int(fields[12])
        hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        return (ticks / float(hz)) * 1000.0
    except Exception:
        return 0.0


async def _bench_shm_seat(seat_env: dict[str, str], *, mode: str, n_frames: int) -> dict[str, Any]:
    client = NativeWaylandClient(env=seat_env)
    await client.start()
    assert client.proc is not None
    pid = client.proc.pid
    # Warm up 3 frames
    prev_h = ""
    for i in range(3):
        if mode == "shm_diff":
            f = await client.capture_diff(i + 1, 1, quality=80, prev_hash=prev_h)
            prev_h = f.frame_hash
        else:
            await client.capture(i + 1, 1, scale=1.0, quality=80, overlay_cursor=False)

    tot: list[float] = []
    caps: list[float] = []
    encs: list[float] = []
    nbytes: list[int] = []
    cpu0 = _proc_cpu_ms(pid)
    wall0 = monotonic_ms()
    for i in range(n_frames):
        t0 = monotonic_ms()
        if mode == "shm_diff":
            # Alternate slight cursor overlay shift or static so diff path exercises both 0-byte and full/tile
            f = await client.capture_diff(10 + i, 1, quality=80, prev_hash=prev_h)
            prev_h = f.frame_hash
        else:
            f = await client.capture(10 + i, 1, scale=1.0, quality=80, overlay_cursor=False)
        tot.append(monotonic_ms() - t0)
        caps.append(float(f.cap_ms))
        encs.append(float(f.enc_ms))
        nbytes.append(len(f.jpeg_bytes))
    wall_ms = monotonic_ms() - wall0
    cpu_used = max(0.0, _proc_cpu_ms(pid) - cpu0)
    await client.close()
    return {
        "ok": True,
        "frames": n_frames,
        "p50_ms": round(statistics.median(tot), 3),
        "p95_ms": _p95(tot),
        "cap_p50_ms": round(statistics.median(caps), 3),
        "enc_p50_ms": round(statistics.median(encs), 3),
        "avg_bytes": round(statistics.mean(nbytes), 1),
        "wall_ms": round(wall_ms, 2),
        "cpu_ms": round(cpu_used, 2),
        "cpu_pct": round((cpu_used / max(1e-6, wall_ms)) * 100.0, 2),
    }


async def _bench_dmabuf_seat(seat_env: dict[str, str], *, n_frames: int) -> dict[str, Any]:
    proc = await asyncio.create_subprocess_exec(
        str(DMABUF_BIN),
        str(n_frames),
        env=seat_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=45.0)
    txt = out_b.decode("utf-8", errors="replace").strip()
    if not txt:
        return {"ok": False, "error": f"empty_output:rc={proc.returncode}:{err_b.decode('utf-8', errors='replace')}"}
    return json.loads(txt.splitlines()[-1])


async def _run_scenario(res_label: str, w: int, h: int, seats_n: int, n_frames: int) -> dict[str, Any]:
    mgr = SeatManager()
    seat_ids = [f"f5-{res_label}-{seats_n}s-{i}-{os.getpid()}" for i in range(seats_n)]
    try:
        handles = []
        for sid in seat_ids:
            mgr.create(SeatConfig(seat_id=sid, width=w, height=h))
            handles.append(mgr.attach(sid))

        shm_cap = await asyncio.gather(*(_bench_shm_seat(s.env, mode="shm_cap", n_frames=n_frames) for s in handles))
        shm_diff = await asyncio.gather(*(_bench_shm_seat(s.env, mode="shm_diff", n_frames=n_frames) for s in handles))
        dmabuf = await asyncio.gather(*(_bench_dmabuf_seat(s.env, n_frames=n_frames) for s in handles))

        def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
            if not all(r.get("ok") for r in rows):
                return {"ok": False, "rows": rows}
            return {
                "ok": True,
                "seats": len(rows),
                "frames_per_seat": n_frames,
                "p50_ms": round(statistics.mean(r["p50_ms"] for r in rows), 3),
                "p95_ms": round(max(r["p95_ms"] for r in rows), 3),
                "cap_p50_ms": round(statistics.mean(r["cap_p50_ms"] for r in rows), 3),
                "enc_p50_ms": round(statistics.mean(r["enc_p50_ms"] for r in rows), 3),
                "cpu_pct_per_seat": round(statistics.mean(r["cpu_pct"] for r in rows), 2),
                "rows": rows,
            }

        return {
            "resolution": f"{w}x{h}",
            "seats": seats_n,
            "shm_cap_full": _agg(list(shm_cap)),
            "shm_cap_diff": _agg(list(shm_diff)),
            "dmabuf_renderD128": _agg(list(dmabuf)),
        }
    finally:
        for sid in seat_ids:
            mgr.stop(sid)


async def main() -> int:
    # Probe protocols on Hyprland and headless Sway
    hypr_proto = json.loads(subprocess.check_output([str(PROTO_BIN)], text=True).strip())
    mgr = SeatManager()
    mgr.create(SeatConfig(seat_id=f"f5-proto-{os.getpid()}", width=1920, height=1080))
    sway_proto = json.loads(
        subprocess.check_output([str(PROTO_BIN)], env=mgr.attach(f"f5-proto-{os.getpid()}").env, text=True).strip()
    )
    mgr.stop(f"f5-proto-{os.getpid()}")

    scenarios = {}
    for label, w, h in [("1080p", 1920, 1080), ("1440p", 2560, 1440)]:
        for seats_n in (1, 2):
            key = f"{label}_{seats_n}seat"
            scenarios[key] = await _run_scenario(label, w, h, seats_n, n_frames=200)

    # Evaluate decision against T0033 thresholds (>=35% p95 speedup OR >=40% CPU reduction)
    dmabuf_ok_all = all(s["dmabuf_renderD128"].get("ok") for s in scenarios.values())
    gains: dict[str, Any] = {}
    meets_gate = False
    if dmabuf_ok_all:
        for k, sc in scenarios.items():
            shm_p95 = sc["shm_cap_full"]["p95_ms"]
            dma_p95 = sc["dmabuf_renderD128"]["p95_ms"]
            shm_cpu = sc["shm_cap_full"]["cpu_pct_per_seat"]
            dma_cpu = sc["dmabuf_renderD128"]["cpu_pct_per_seat"]
            p95_gain_pct = round((1.0 - dma_p95 / max(1e-6, shm_p95)) * 100.0, 2)
            cpu_gain_pct = round((1.0 - dma_cpu / max(1e-6, shm_cpu)) * 100.0, 2)
            gains[k] = {"p95_gain_pct_vs_shm_full": p95_gain_pct, "cpu_gain_pct_vs_shm_full": cpu_gain_pct}
        min_p95_gain = min(v["p95_gain_pct_vs_shm_full"] for v in gains.values())
        min_cpu_gain = min(v["cpu_gain_pct_vs_shm_full"] for v in gains.values())
        meets_gate = (min_p95_gain >= 35.0) or (min_cpu_gain >= 40.0)
        decision = "PASS_DMABUF_REWRITE" if meets_gate else "KEEP_SHM_OPTIMIZE_TILE_CACHE_AND_SWAR"
    else:
        decision = "DMABUF_UNSUPPORTED_OR_UNSTABLE_KEEP_SHM_TILE_CACHE"

    report = {
        "experiment": "F5_shm_vs_dmabuf_capture_ceiling",
        "protocols": {"hyprland": hypr_proto, "headless_sway": sway_proto},
        "scenarios": scenarios,
        "dmabuf_vs_shm_full_gains": gains,
        "meets_35pct_p95_or_40pct_cpu_gate": meets_gate,
        "decision": decision,
    }
    (EVIDENCE_DIR / "f5_bench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
