"""T0014: Native Wayland dirty-rect diff capture (CAP_DIFF) tests and benchmark."""
from __future__ import annotations

import asyncio
import http.server
import io
import json
import math
import os
import shutil
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from skydive.native_client import NativeWaylandClient, find_wl_binary
from skydive.seat import SeatConfig, SeatManager
from skydive.timing import FrameSubmissionFence, monotonic_ms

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


class _DiffTestServer:
    """Textured desktop-like page with a 60x40 moving colored box controlled via key 'n'."""

    def __init__(self) -> None:
        self.ready = threading.Event()
        self.moves: list[dict[str, int]] = []
        self._move_ev = threading.Event()
        self._srv: http.server.ThreadingHTTPServer | None = None
        self._thr: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> str:
        srv_ref = self
        html = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>Skydive CAP_DIFF Oracle</title>
<style>
  html, body { margin: 0; padding: 0; width: 100vw; height: 100vh; overflow: hidden; background: #1e2430; }
  canvas { display: block; width: 100vw; height: 100vh; }
</style></head>
<body>
  <canvas id="c" width="1920" height="1080"></canvas>
  <script>
    const c = document.getElementById('c');
    const ctx = c.getContext('2d');
    // Draw rich static desktop-like grid/text background so full-frame JPEG is realistic (~60-120KB)
    function drawBg() {
      ctx.fillStyle = '#181d27';
      ctx.fillRect(0, 0, 1920, 1080);
      ctx.strokeStyle = '#2c3547';
      ctx.lineWidth = 1;
      for (let x = 0; x < 1920; x += 24) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 1080); ctx.stroke();
      }
      for (let y = 0; y < 1080; y += 24) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(1920, y); ctx.stroke();
      }
      ctx.font = '14px monospace';
      for (let r = 0; r < 34; r++) {
        ctx.fillStyle = (r % 2 === 0) ? '#8aa4c8' : '#72b896';
        ctx.fillText('Skydive desktop line #' + r + ' :: 0123456789 abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ', 30 + (r % 5) * 40, 28 + r * 31);
        ctx.fillText('col2:' + (r * 37) + ' status=OK lat=3.2ms mem=114MB', 1050, 28 + r * 31);
      }
    }
    const bgCanvas = document.createElement('canvas');
    bgCanvas.width = 1920; bgCanvas.height = 1080;
    const bgCtx = bgCanvas.getContext('2d');
    drawBg();
    bgCtx.drawImage(c, 0, 0);

    let step = 0;
    let bx = 400, by = 300;
    const bw = 60, bh = 40;
    function renderBox(nx, ny, color) {
      // Restore only old box region from static bg, then paint new 60x40 box
      ctx.drawImage(bgCanvas, bx, by, bw, bh, bx, by, bw, bh);
      bx = nx; by = ny;
      ctx.fillStyle = color;
      ctx.fillRect(bx, by, bw, bh);
    }
    renderBox(400, 300, '#ff3333');

    window.addEventListener('keydown', (e) => {
      if (e.key === 'n') {
        step++;
        const nx = (step % 2 === 1) ? 424 : 400;
        const ny = 300 + ((step % 4) < 2 ? 0 : 12);
        const color = (step % 2 === 1) ? '#22ee55' : '#ff3333';
        renderBox(nx, ny, color);
        requestAnimationFrame(() => {
          fetch('/moved', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({step, x: bx, y: by, w: bw, h: bh})
          });
        });
      }
    });
    window.addEventListener('load', () => {
      requestAnimationFrame(() => fetch('/ready', {method: 'POST', body: '{}'}));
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
                if self.path == "/ready":
                    srv_ref.ready.set()
                elif self.path == "/moved":
                    srv_ref.moves.append(json.loads(raw))
                    srv_ref._move_ev.set()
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

    def wait_move(self, count: int, timeout_s: float = 3.0) -> dict[str, int] | None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if len(self.moves) >= count:
                return self.moves[count - 1]
            time.sleep(0.01)
        return None

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cap_diff_static_and_moving_patch_benchmark():
    sway_bin = shutil.which("sway")
    chromium_bin = _find_chromium()
    wl_bin, _ = find_wl_binary()
    if not sway_bin or not chromium_bin or not wl_bin.exists():
        pytest.skip("sway, chromium, or skydive_wl not installed")

    srv = _DiffTestServer()
    url = srv.start()
    mgr = SeatManager()
    created = mgr.create(SeatConfig(seat_id="cap-diff", width=1920, height=1080, scale=1.0))
    assert created["ok"], created
    seat = mgr.attach("cap-diff")
    assert seat is not None

    profile_dir = Path(tempfile.mkdtemp(prefix="skydive-capdiff-chrome-"))
    chrome: subprocess.Popen[Any] | None = None
    client = NativeWaylandClient(env=seat.env)
    fence = FrameSubmissionFence()

    try:
        subprocess.run(["swaymsg", "default_border none"], env=seat.env, check=True, timeout=5.0)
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
        assert srv.ready.wait(timeout=10.0), "Chromium page did not signal ready"
        await client.start()

        # Click center once so Chromium surface is mapped and focused for key events
        await client.move_abs(960, 540)
        await client.button("left", True)
        await client.button("left", False)
        await asyncio.sleep(0.2)

        # Baseline full-frame CAP size for byte-savings comparison
        full_cap = await client.capture(fence.next_frame_id(), fence.generation, scale=1.0, quality=80, overlay_cursor=False)
        full_cap_bytes = len(full_cap.jpeg_bytes)
        assert full_cap_bytes > 10_000, f"Expected textured full-frame JPEG >10KB, got {full_cap_bytes}"

        # Prime CAP_DIFF reference frame (first call always full_frame=True)
        prime = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80)
        assert prime.changed is True
        assert prime.full_frame is True
        assert prime.diff_bbox == (0, 0, 1920, 1080)
        last_hash = prime.frame_hash

        # 1. Static desktop: 15 consecutive CAP_DIFF calls must return changed=False, bytes=0
        static_ms: list[float] = []
        for _ in range(15):
            t0 = monotonic_ms()
            f = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80, prev_hash=last_hash)
            static_ms.append(monotonic_ms() - t0)
            assert f.changed is False, "Static desktop unexpectedly reported changed=True"
            assert f.full_frame is False
            assert len(f.jpeg_bytes) == 0
            assert f.diff_bbox == (0, 0, 0, 0)
            assert f.frame_hash == last_hash

        # 2. Moving 60x40 box: 15 iterations measuring dirty bbox accuracy, latency, and byte savings
        diff_ms: list[float] = []
        diff_bytes: list[int] = []
        last_box = (400, 300, 60, 40)
        for i in range(1, 16):
            # Press 'n' (evdev KEY_N = 49) to move the 60x40 box
            await client.key(49, True)
            await asyncio.sleep(0.01)
            await client.key(49, False)
            mv = srv.wait_move(i, timeout_s=3.0)
            assert mv is not None, f"Chromium did not process move {i}"
            # Wait briefly for compositor commit
            await asyncio.sleep(0.025)

            t0 = monotonic_ms()
            df = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80, prev_hash=last_hash)
            dt = monotonic_ms() - t0

            # If frame wasn't yet presented on first poll, wait 15ms and retry once
            if not df.changed:
                await asyncio.sleep(0.02)
                t0 = monotonic_ms()
                df = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80, prev_hash=last_hash)
                dt = monotonic_ms() - t0

            assert df.changed is True, f"Move {i} not detected by CAP_DIFF"
            assert df.full_frame is False, f"Move {i} unexpectedly promoted to full_frame"
            assert df.diff_bbox is not None
            bx, by, bw, bh = df.diff_bbox
            # Dirty bbox MUST contain the newly moved 60x40 box
            nx, ny, nw, nh = mv["x"], mv["y"], mv["w"], mv["h"]
            assert bx <= nx and by <= ny and (bx + bw) >= (nx + nw) and (by + bh) >= (ny + nh), (
                f"Move {i}: bbox {df.diff_bbox} does not contain moved box {(nx, ny, nw, nh)} (prev={last_box})"
            )
            # Decoded JPEG dimensions must match dirty bbox
            img = Image.open(io.BytesIO(df.jpeg_bytes))
            assert img.size == (bw, bh)

            diff_ms.append(dt)
            diff_bytes.append(len(df.jpeg_bytes))
            last_hash = df.frame_hash
            last_box = (nx, ny, nw, nh)

        p50_diff = statistics.median(diff_ms)
        p95_diff = sorted(diff_ms)[math.ceil(0.95 * len(diff_ms)) - 1]
        p50_static = statistics.median(static_ms)
        avg_diff_bytes = sum(diff_bytes) / len(diff_bytes)
        byte_ratio = avg_diff_bytes / full_cap_bytes

        assert p50_diff <= 5.0, f"CAP_DIFF p50 {p50_diff:.2f}ms > 5.0ms"
        assert byte_ratio < 0.20, f"CAP_DIFF bytes ratio {byte_ratio:.3f} >= 0.20 ({avg_diff_bytes} vs {full_cap_bytes})"

        ev_path = os.environ.get("SKYDIVE_T0014_EVIDENCE_PATH")
        if ev_path:
            out = Path(ev_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "ok": True,
                "samples": len(diff_ms),
                "static_p50_ms": round(p50_static, 3),
                "static_bytes": 0,
                "diff_p50_ms": round(p50_diff, 3),
                "diff_p95_ms": round(p95_diff, 3),
                "full_cap_bytes": full_cap_bytes,
                "avg_diff_bytes": round(avg_diff_bytes, 1),
                "byte_ratio": round(byte_ratio, 4),
                "byte_savings_pct": round((1.0 - byte_ratio) * 100.0, 2),
            }, indent=2), encoding="utf-8")
    finally:
        await client.close()
        if chrome and chrome.poll() is None:
            chrome.terminate()
            try:
                chrome.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                chrome.kill()
        mgr.stop("cap-diff")
        srv.stop()
        shutil.rmtree(profile_dir, ignore_errors=True)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cap_diff_mismatched_hash_and_live_resize_force_full_frame():
    sway_bin = shutil.which("sway")
    wl_bin, _ = find_wl_binary()
    if not sway_bin or not wl_bin.exists():
        pytest.skip("sway or skydive_wl not installed")

    mgr = SeatManager()
    created = mgr.create(SeatConfig(seat_id="cap-diff-neg", width=1920, height=1080, scale=1.0))
    assert created["ok"], created
    seat = mgr.attach("cap-diff-neg")
    assert seat is not None
    client = NativeWaylandClient(env=seat.env)
    fence = FrameSubmissionFence()

    try:
        await client.start()

        # Prime baseline
        f0 = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80)
        assert f0.full_frame is True and f0.diff_bbox == (0, 0, 1920, 1080)

        # Static with valid hash -> 0 bytes
        f1 = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80, prev_hash=f0.frame_hash)
        assert f1.changed is False and len(f1.jpeg_bytes) == 0

        # Negative 1: Mismatched prev_hash -> MUST force full frame [0, 0, 1920, 1080]
        f_bad = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80, prev_hash="deadbeef00001111")
        assert f_bad.changed is True
        assert f_bad.full_frame is True
        assert f_bad.diff_bbox == (0, 0, 1920, 1080)
        assert len(f_bad.jpeg_bytes) > 0
        img_bad = Image.open(io.BytesIO(f_bad.jpeg_bytes))
        assert img_bad.size == (1920, 1080)

        # Negative 2: Live output resize (geom_seq bump) -> MUST force clean full frame [0, 0, 1280, 720]
        subprocess.run(["swaymsg", "output HEADLESS-1 mode 1280x720"], env=seat.env, check=True, timeout=5.0)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            info = await client.ping()
            if int(info.get("logical_w") or info.get("w") or 0) == 1280:
                break
            await asyncio.sleep(0.05)

        f_res = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80, prev_hash=f_bad.frame_hash)
        assert f_res.changed is True
        assert f_res.full_frame is True
        assert f_res.diff_bbox == (0, 0, 1280, 720)
        img_res = Image.open(io.BytesIO(f_res.jpeg_bytes))
        assert img_res.size == (1280, 720)

        # Next static call at 1280x720 returns 0 bytes again
        f_res2 = await client.capture_diff(fence.next_frame_id(), fence.generation, quality=80, prev_hash=f_res.frame_hash)
        assert f_res2.changed is False and len(f_res2.jpeg_bytes) == 0
    finally:
        await client.close()
        mgr.stop("cap-diff-neg")
