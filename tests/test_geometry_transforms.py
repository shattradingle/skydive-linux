"""T0013: Multi-monitor, fractional HiDPI scale, and rotated output coordinate engine tests."""
from __future__ import annotations

import asyncio
import http.server
import io
import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import InputGuard
from skydive.native_client import NativeWaylandClient
from skydive.runtime import build_runtime
from skydive.seat import SeatConfig, SeatManager
from skydive.timing import FrameSubmissionFence

CHROMIUM_CANDIDATES = (
    "/home/zero/.opencode/bin/chromium",
    shutil.which("chromium") or "",
    shutil.which("google-chrome") or "",
)


def _find_chromium() -> str:
    for p in CHROMIUM_CANDIDATES:
        if p and os.path.exists(p):
            return p
    return ""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _HitboxOracleServer:
    """Fullscreen asymmetric red hitbox at (25%, 75%) recording exact DOM click error."""

    def __init__(self) -> None:
        self.hits: list[dict[str, Any]] = []
        self._ev = threading.Event()
        self._srv: http.server.ThreadingHTTPServer | None = None
        self._thr: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> str:
        oracle = self
        html = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>Skydive Geometry Oracle</title>
<style>
  html, body { margin: 0; padding: 0; width: 100vw; height: 100vh; overflow: hidden; background: #000; }
  #target {
    position: fixed;
    left: calc(25vw - 40px);
    top: calc(75vh - 40px);
    width: 80px;
    height: 80px;
    background: #ff0000;
  }
</style></head>
<body>
  <div id="target"></div>
  <script>
    window.addEventListener('pointerdown', (e) => {
      const rect = document.getElementById('target').getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const payload = {
        clientX: e.clientX,
        clientY: e.clientY,
        targetX: cx,
        targetY: cy,
        dx: e.clientX - cx,
        dy: e.clientY - cy,
        err: Math.hypot(e.clientX - cx, e.clientY - cy),
        innerWidth: window.innerWidth,
        innerHeight: window.innerHeight,
        dpr: window.devicePixelRatio
      };
      fetch('/hit', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
    });
  </script>
</body></html>"""

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n).decode("utf-8", errors="replace")
                oracle.hits.append(json.loads(raw))
                oracle._ev.set()
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        port = _free_port()
        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _H)
        self._thr = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thr.start()
        self.url = f"http://127.0.0.1:{port}/"
        return self.url

    def clear(self) -> None:
        self.hits.clear()
        self._ev.clear()

    def wait_hit(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        if self._ev.wait(timeout=timeout_s) and self.hits:
            return self.hits[-1]
        return None

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None


def _find_red_centroid(jpeg_bytes: bytes) -> tuple[float, float, int, int, int]:
    """Return (cx, cy, img_w, img_h, red_pixel_count) for bright red (#ff0000) hitbox."""
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    arr = np.asarray(img)
    mask = (arr[:, :, 0] > 190) & (arr[:, :, 1] < 60) & (arr[:, :, 2] < 60)
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return (-1.0, -1.0, img.width, img.height, int(len(xs)))
    return (float(xs.mean()), float(ys.mean()), img.width, img.height, int(len(xs)))


def _swaymsg(env: dict[str, str], *args: str) -> str:
    r = subprocess.run(["swaymsg", *args], env=env, capture_output=True, text=True, timeout=5.0, check=True)
    return r.stdout


def test_negative_unmapped_transform_and_invalid_scale_rejected():
    rt = build_runtime()
    events: list[str] = []

    async def _fail_move(*_a: Any, **_kw: Any) -> None:
        events.append("move")

    async def _fail_btn(*_a: Any, **_kw: Any) -> None:
        events.append("btn")

    rt.client.move_abs = _fail_move  # type: ignore[method-assign]
    rt.client.button = _fail_btn  # type: ignore[method-assign]

    # Corrupt/unmapped transform=99 MUST be rejected with 0 input events
    rt.client._apply_geometry_header({"out_w": 1920, "out_h": 1080, "scale": 1, "transform": 99, "geom_seq": 2})
    ok, reason = rt.client.check_supported_geometry()
    assert ok is False and reason == "unsupported_output_transform:99"

    res = asyncio.run(rt.executor.execute({"type": "click", "x": 500, "y": 500}))
    assert res["ok"] is False
    assert res["status"] == "unsupported"
    assert "transform" in res["error"]
    assert events == []

    # Negative transform=-1 and zero scale=0 also rejected
    rt.client._apply_geometry_header({"out_w": 1920, "out_h": 1080, "scale": 1, "transform": -1, "geom_seq": 3})
    assert rt.client.check_supported_geometry()[0] is False

    rt.client._apply_geometry_header({"out_w": 1920, "out_h": 1080, "scale": 0, "transform": 0, "geom_seq": 4})
    assert rt.client.check_supported_geometry()[0] is False
    assert events == []


def test_logical_dimensions_preferred_over_physical_mode():
    rt = build_runtime()
    changed = rt.client._apply_geometry_header({
        "out_w": 1920,
        "out_h": 1080,
        "logical_w": 1280,
        "logical_h": 720,
        "buf_w": 1920,
        "buf_h": 1080,
        "scale": 2,
        "transform": 0,
        "geom_seq": 2,
    })
    assert changed is True
    assert (rt.client.width, rt.client.height) == (1280, 720)
    assert (rt.client.buf_width, rt.client.buf_height) == (1920, 1080)
    assert rt.client.check_supported_geometry()[0] is True
    sx, sy = rt.executor._to_screen_xy(500, 500, "normalized")
    assert abs(sx - 640) <= 1 and abs(sy - 360) <= 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_sway_geometry_matrix():
    sway_bin = shutil.which("sway")
    chromium_bin = _find_chromium()
    if not sway_bin or not chromium_bin:
        pytest.skip("sway or chromium not installed")

    oracle = _HitboxOracleServer()
    url = oracle.start()
    mgr = SeatManager()
    created = mgr.create(SeatConfig(seat_id="geom-matrix", width=1920, height=1080, scale=1.0))
    assert created["ok"], f"seat create failed: {created}"
    seat = mgr.attach("geom-matrix")
    assert seat is not None

    profile_dir = Path(tempfile.mkdtemp(prefix="skydive-geom-chrome-"))
    chrome: subprocess.Popen[Any] | None = None
    client = NativeWaylandClient(env=seat.env)
    fence = FrameSubmissionFence()
    executor = DesktopExecutor(
        client,
        fence=fence,
        guard=InputGuard(enabled=False),
        settings=ExecutorSettings(cursor_speed="instant", press_ms=15, coord_space="normalized"),
    )

    try:
        # Remove sway borders/titlebars so Chromium fills 100% of the output cleanly
        _swaymsg(seat.env, "default_border none")
        _swaymsg(seat.env, "default_floating_border none")

        chrome = subprocess.Popen(
            [
                chromium_bin,
                "--no-first-run",
                "--no-default-browser-check",
                "--kiosk",
                "--ozone-platform=wayland",
                "--enable-features=UseOzonePlatform",
                "--disable-gpu-sandbox",
                f"--user-data-dir={profile_dir}",
                url,
            ],
            env=dict(seat.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        await client.start()

        async def _wait_for_red_box(expect_w: int, expect_h: int, timeout_s: float = 10.0) -> tuple[Any, float, float, int, int, int]:
            deadline = time.monotonic() + timeout_s
            last = None
            while time.monotonic() < deadline:
                ping = await client.ping()
                if int(ping.get("logical_w") or ping.get("w") or 0) == expect_w and int(ping.get("logical_h") or ping.get("h") or 0) == expect_h:
                    frame = await client.capture(fence.next_frame_id(), fence.generation, scale=0.5, quality=92, overlay_cursor=False)
                    cx, cy, iw, ih, cnt = _find_red_centroid(frame.jpeg_bytes)
                    last = (frame, cx, cy, iw, ih, cnt)
                    if cnt >= 100:
                        rx_frac = cx / iw
                        ry_frac = cy / ih
                        if abs(rx_frac - 0.25) < 0.05 and abs(ry_frac - 0.75) < 0.05:
                            return last
                await asyncio.sleep(0.15)
            raise AssertionError(f"Red hitbox not found upright at (25%,75%) for {expect_w}x{expect_h}: last={last}")

        configs = [
            {
                "name": "1920x1080@1",
                "sway_cmds": ["output HEADLESS-1 mode 1920x1080 scale 1 transform normal"],
                "select_output": "HEADLESS-1",
                "expect_logical": (1920, 1080),
                "check_region": False,
            },
            {
                "name": "1920x1080@1.5",
                "sway_cmds": ["output HEADLESS-1 mode 1920x1080 scale 1.5 transform normal"],
                "select_output": "HEADLESS-1",
                "expect_logical": (1280, 720),
                "check_region": True,
            },
            {
                "name": "1920x1080@2",
                "sway_cmds": ["output HEADLESS-1 mode 1920x1080 scale 2 transform normal"],
                "select_output": "HEADLESS-1",
                "expect_logical": (960, 540),
                "check_region": False,
            },
            {
                "name": "1920x1080_rot90",
                "sway_cmds": ["output HEADLESS-1 mode 1920x1080 scale 1 transform 90"],
                "select_output": "HEADLESS-1",
                "expect_logical": (1080, 1920),
                "check_region": False,
            },
            {
                "name": "1920x1080_rot270",
                "sway_cmds": ["output HEADLESS-1 mode 1920x1080 scale 1 transform 270"],
                "select_output": "HEADLESS-1",
                "expect_logical": (1080, 1920),
                "check_region": False,
            },
            {
                "name": "dual_output_HEADLESS-2",
                "sway_cmds": [
                    "output HEADLESS-1 mode 1920x1080 pos 0 0 scale 1 transform normal",
                    "create_output",
                    "output HEADLESS-2 mode 1280x720 pos 1920 0 scale 1 transform normal",
                    "move container to output HEADLESS-2",
                    "focus output HEADLESS-2",
                ],
                "select_output": "HEADLESS-2",
                "expect_logical": (1280, 720),
                "check_region": False,
            },
        ]

        results: list[dict[str, Any]] = []
        for cfg in configs:
            for scmd in cfg["sway_cmds"]:
                _swaymsg(seat.env, scmd)
                await asyncio.sleep(0.08)

            out_info = await client.select_output(cfg["select_output"])
            assert out_info["ok"] is True
            assert out_info["output"] == cfg["select_output"]

            ew, eh = cfg["expect_logical"]
            frame, cx, cy, iw, ih, cnt = await _wait_for_red_box(ew, eh)
            rx_frac = cx / iw
            ry_frac = cy / ih
            assert abs(rx_frac - 0.25) < 0.03, f"{cfg['name']}: red box X fraction {rx_frac:.4f} != 0.25"
            assert abs(ry_frac - 0.75) < 0.03, f"{cfg['name']}: red box Y fraction {ry_frac:.4f} != 0.75"

            # Verify click accuracy using normalized coordinates derived from the upright capture
            nx = rx_frac * 1000.0
            ny = ry_frac * 1000.0
            oracle.clear()
            click_res = await executor.execute({"type": "click", "x": nx, "y": ny, "coord_space": "normalized"})
            assert click_res["ok"] is True, f"{cfg['name']}: click failed: {click_res}"
            hit = oracle.wait_hit(timeout_s=3.0)
            assert hit is not None, f"{cfg['name']}: Chromium did not receive click event"
            err = float(hit["err"])
            assert err <= 3.0, f"{cfg['name']}: click error {err:.2f}px > 3.0px (hit={hit})"

            region_ok = None
            if cfg["check_region"]:
                # Crop around logical (25%*ew, 75%*eh) and verify the red box is centered in the crop
                reg_rx = int(0.25 * ew) - 60
                reg_ry = int(0.75 * eh) - 60
                rframe = await client.capture_region(
                    fence.next_frame_id(), fence.generation, reg_rx, reg_ry, 120, 120, quality=92
                )
                rcx, rcy, riw, rih, rcnt = _find_red_centroid(rframe.jpeg_bytes)
                assert rcnt >= 200, f"{cfg['name']}: CAP_REGION missed red hitbox (rcnt={rcnt})"
                assert abs(rcx / riw - 0.5) < 0.08 and abs(rcy / rih - 0.5) < 0.08
                region_ok = {
                    "logical_crop": [reg_rx, reg_ry, 120, 120],
                    "buf_crop_size": [riw, rih],
                    "red_frac_in_crop": [round(rcx / riw, 4), round(rcy / rih, 4)],
                }

            results.append({
                "config": cfg["name"],
                "output": client.output_name,
                "logical_size": [client.width, client.height],
                "buf_size": [client.buf_width, client.buf_height],
                "scale": client.output_scale,
                "transform": client.output_transform,
                "capture_size": [iw, ih],
                "red_centroid_frac": [round(rx_frac, 4), round(ry_frac, 4)],
                "click_client_xy": [round(hit["clientX"], 2), round(hit["clientY"], 2)],
                "target_center_xy": [round(hit["targetX"], 2), round(hit["targetY"], 2)],
                "click_error_px": round(err, 3),
                "dpr": hit["dpr"],
                "region_check": region_ok,
            })

        ev_path = os.environ.get("SKYDIVE_T0013_EVIDENCE_PATH")
        if ev_path:
            out_file = Path(ev_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps({"ok": True, "configs": results}, indent=2), encoding="utf-8")
    finally:
        await client.close()
        if chrome and chrome.poll() is None:
            chrome.terminate()
            try:
                chrome.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                chrome.kill()
        mgr.stop("geom-matrix")
        oracle.stop()
        shutil.rmtree(profile_dir, ignore_errors=True)
