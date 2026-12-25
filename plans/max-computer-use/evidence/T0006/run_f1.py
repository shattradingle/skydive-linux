"""Fork Experiment F1: Benchmark Candidate A (Private Headless Sway + GPU) vs Candidate B (Hyprland workspace)."""
from __future__ import annotations

import asyncio
import hashlib
import http.server
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path("/home/zero/code/skydive-linux")
sys.path.insert(0, str(ROOT))

from skydive.hypr_ipc import HyprIPC
from skydive.native_client import NativeWaylandClient
from skydive.timing import FrameSubmissionFence, monotonic_ms
from tests.harness_sway import HeadlessSwayHarness

EV_DIR = ROOT / "plans/max-computer-use/evidence/T0006"
EV_DIR.mkdir(parents=True, exist_ok=True)


def _host_clip_hash() -> str:
    r = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, timeout=1.0)
    if r.returncode != 0:
        return "none"
    return hashlib.sha256(r.stdout).hexdigest()


def _rss_mb(pids: list[int]) -> float:
    total_kb = 0
    for pid in pids:
        try:
            for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
                if ln.startswith("VmRSS:"):
                    total_kb += int(ln.split()[1])
                    break
        except OSError:
            pass
    return round(total_kb / 1024.0, 1)


def _p95(vals: list[float]) -> float:
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))])


def _wait_cdp(port: int, timeout_s: float = 8.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.5) as resp:
                return json.loads(resp.read().decode())
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"CDP {port} timed out")


async def _probe_seat_capture(env: dict[str, str], frames: int = 20) -> dict[str, Any]:
    saved = {k: os.environ.get(k) for k in set(env) | {"WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "HYPRLAND_INSTANCE_SIGNATURE"}}
    try:
        for k in ("HYPRLAND_INSTANCE_SIGNATURE", "DISPLAY"):
            os.environ.pop(k, None)
        os.environ["WAYLAND_DISPLAY"] = env["WAYLAND_DISPLAY"]
        os.environ["XDG_RUNTIME_DIR"] = env["XDG_RUNTIME_DIR"]
        client = NativeWaylandClient()
        fence = FrameSubmissionFence()
        try:
            info = await client.start()
            times: list[float] = []
            for i in range(frames + 1):
                t0 = monotonic_ms()
                await client.capture(fence.next_frame_id(), fence.generation, scale=0.6667, quality=82, overlay_cursor=False)
                dt = monotonic_ms() - t0
                if i > 0:
                    times.append(dt)
            return {
                "ok": bool(info.get("ok")),
                "w": info.get("w"),
                "h": info.get("h"),
                "p50_ms": round(statistics.median(times), 2),
                "p95_ms": round(_p95(times), 2),
            }
        finally:
            await client.close()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


async def _probe_webgl(harness: HeadlessSwayHarness) -> dict[str, Any]:
    html = b"""<!doctype html><html><body><canvas id="c" width="256" height="256"></canvas><script>
    const c = document.getElementById('c');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    let info = {webgl_ok: false, version: null, renderer: null, vendor: null};
    if (gl) {
      gl.clearColor(0.2, 0.7, 0.4, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      info = {
        webgl_ok: true,
        version: gl.getParameter(gl.VERSION),
        renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
        vendor: dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
      };
    }
    window.__WEBGL__ = info;
    </script></body></html>"""

    class _H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        def log_message(self, *_a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        cproc, port = harness.launch_chromium(url)
        _wait_cdp(port, timeout_s=8.0)
        from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser = await pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
            page = browser.contexts[0].pages[0]
            await page.wait_for_function("() => window.__WEBGL__ !== undefined", timeout=5000)
            res = await page.evaluate("() => window.__WEBGL__")
            rss = _rss_mb([cproc.pid] + harness.tracked_pids())
            await browser.close()
        res["rss_mb_estimate"] = rss
        return res
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=1.0)


async def main() -> None:
    hypr = HyprIPC()
    host_clip_before = _host_clip_hash()
    host_win_before = (hypr.active_window() or {}).get("address") if hypr.available else ""
    host_cursor_before = hypr.cursor_pos() if hypr.available else None

    boots: list[dict[str, Any]] = []
    webgl_result: dict[str, Any] = {}
    clip_isolated = False

    for run_idx in range(1, 6):
        with HeadlessSwayHarness(width=1920, height=1080, enable_atspi=True) as harness:
            cap = await _probe_seat_capture(harness.env, frames=20)
            rss_sway = _rss_mb(harness.tracked_pids())

            if run_idx == 1:
                # Negative isolation check: wl-copy inside seat must NOT touch host clipboard!
                subprocess.run(
                    ["wl-copy"],
                    input=b"seat_secret_f1",
                    env=harness.env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    timeout=1.0,
                    check=True,
                )
                seat_paste = subprocess.run(["wl-paste", "--no-newline"], env=harness.env, capture_output=True, text=True, timeout=1.0)
                host_clip_mid = _host_clip_hash()
                clip_isolated = (seat_paste.stdout == "seat_secret_f1") and (host_clip_mid == host_clip_before)
                (EV_DIR / "isolation_check.log").write_text(
                    f"seat_paste={seat_paste.stdout!r}\nhost_clip_before={host_clip_before}\nhost_clip_mid={host_clip_mid}\nclip_isolated={clip_isolated}\n",
                    encoding="utf-8",
                )
                webgl_result = await _probe_webgl(harness)

            boots.append({
                "run": run_idx,
                "boot_ms": harness.boot_ms,
                "cap_p50_ms": cap["p50_ms"],
                "cap_p95_ms": cap["p95_ms"],
                "sway_stack_rss_mb": rss_sway,
            })

    host_clip_after = _host_clip_hash()
    host_win_after = (hypr.active_window() or {}).get("address") if hypr.available else ""
    host_cursor_after = hypr.cursor_pos() if hypr.available else None

    boot_times = [b["boot_ms"] for b in boots]
    cap_p95s = [b["cap_p95_ms"] for b in boots]
    passed_f1 = (
        statistics.median(boot_times) < 2000.0
        and bool(webgl_result.get("webgl_ok"))
        and clip_isolated
        and (host_clip_before == host_clip_after)
        and (host_win_before == host_win_after)
    )

    report = {
        "experiment": "F1_isolated_headed_seat",
        "candidate_a": "sway_headless_private_dbus_atspi_clipboard",
        "runs": len(boots),
        "boot_ms_median": round(statistics.median(boot_times), 2),
        "boot_ms_max": round(max(boot_times), 2),
        "cap_p95_ms_median": round(statistics.median(cap_p95s), 2),
        "webgl": webgl_result,
        "webgl_ok": bool(webgl_result.get("webgl_ok")),
        "clip_isolated": clip_isolated,
        "host_clipboard_intact": host_clip_before == host_clip_after,
        "host_focus_intact": host_win_before == host_win_after,
        "host_cursor_before": host_cursor_before,
        "host_cursor_after": host_cursor_after,
        "boots": boots,
        "decision": "PASS_CANDIDATE_A_SWAY_HEADLESS" if passed_f1 else "FALLBACK_CANDIDATE_B_HYPRLAND",
    }
    (EV_DIR / "f1_bench.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())