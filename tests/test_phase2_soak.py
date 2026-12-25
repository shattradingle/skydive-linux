"""T0016: Phase 2 Integration Gate — Parallel isolated-seat 50-job soak & lock-race guard."""
from __future__ import annotations

import asyncio
import http.server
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

from skydive.ax_tree import AXTreeDiffer
from skydive.baton import BatonController
from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.hypr_ipc import HyprIPC
from skydive.input_guard import InputGuard
from skydive.native_client import NativeWaylandClient, find_wl_binary
from skydive.runtime import DesktopSessionOwner, build_runtime
from skydive.seat import SeatConfig, SeatManager
from skydive.session_registry import SessionRegistry
from skydive.timing import FrameSubmissionFence, ObservationRegistry, monotonic_ms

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


def _host_clipboard_digest() -> str | None:
    """Read host clipboard raw bytes (handles text and binary PNGs) and return SHA-256 hex digest."""
    import hashlib

    try:
        r = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, timeout=0.5)
        if r.returncode != 0:
            return None
        return hashlib.sha256(r.stdout).hexdigest()
    except (OSError, subprocess.SubprocessError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class _SoakWebOracle:
    """Interactive form + moving 60x40 box page for Seat 1 concurrent soak jobs."""

    def __init__(self) -> None:
        self.ready = threading.Event()
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._srv: http.server.ThreadingHTTPServer | None = None
        self._thr: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> str:
        oracle = self
        html = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>Phase 2 Seat1 Oracle</title>
<style>
  html, body { margin: 0; padding: 0; width: 100vw; height: 100vh; overflow: hidden; background: #161b22; color: #e6edf3; font-family: monospace; }
  #box { position: fixed; left: 400px; top: 300px; width: 60px; height: 40px; background: #ff4444; }
  #form { position: fixed; left: 40px; top: 40px; }
  input { font-size: 18px; padding: 6px; width: 320px; }
</style></head>
<body>
  <div id="form">
    <form id="f">
      <input id="q" autocomplete="off" autofocus />
      <button id="go" type="submit">Go</button>
    </form>
  </div>
  <div id="box"></div>
  <script>
    const q = document.getElementById('q');
    const box = document.getElementById('box');
    let step = 0;
    function post(path, obj) {
      fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(obj)});
    }
    document.getElementById('f').addEventListener('submit', (e) => {
      e.preventDefault();
      const val = q.value;
      q.value = '';
      post('/ev', {kind: 'submit', value: val});
    });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'F8') {
        e.preventDefault();
        step++;
        const nx = (step % 2 === 1) ? 424 : 400;
        box.style.left = nx + 'px';
        box.style.background = (step % 2 === 1) ? '#22dd66' : '#ff4444';
        requestAnimationFrame(() => post('/ev', {kind: 'box', step, x: nx, y: 300, w: 60, h: 40}));
      }
    });
    window.addEventListener('load', () => {
      q.focus();
      requestAnimationFrame(() => post('/ready', {}));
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
                    oracle.ready.set()
                else:
                    with oracle._lock:
                        oracle.events.append(json.loads(raw))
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

    def count(self, kind: str) -> int:
        with self._lock:
            return sum(1 for e in self.events if e.get("kind") == kind)

    def wait_for(self, pred: Any, timeout_s: float = 4.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                for ev in reversed(self.events):
                    if pred(ev):
                        return ev
            time.sleep(0.015)
        return None

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None


def _run_seat_atspi_set_and_read(seat_env: dict[str, str], value: str) -> dict[str, Any]:
    """Run direct AT-SPI set_editable_value + read_editable_value in a short subprocess scoped to seat_env."""
    import sys

    code = (
        "import dataclasses, json, sys; "
        "from skydive.ax_tree import AXTreeDiffer; "
        "val = sys.argv[1]; "
        "ax = AXTreeDiffer(); "
        "set_res = ax.set_editable_text(value=val, app_filter='zenity', require_focused=False); "
        "read_res = ax.read_editable_value(app_filter='zenity', require_focused=False); "
        "print(json.dumps({'set': dataclasses.asdict(set_res), 'read': dataclasses.asdict(read_res)}))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, value],
        env=seat_env,
        capture_output=True,
        text=True,
        timeout=8.0,
        check=True,
    )
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_phase2_lock_race_blocked_without_interference():
    if not shutil.which("sway") or not find_wl_binary()[0].exists():
        pytest.skip("sway or skydive_wl unavailable")

    mgr = SeatManager()
    created = mgr.create(SeatConfig(seat_id="p2-lock-race", width=1280, height=720))
    assert created["ok"], created
    seat = mgr.attach("p2-lock-race")
    assert seat is not None

    rt_primary = build_runtime(seat=seat)
    rt_rival = build_runtime(seat=seat)
    try:
        rt_primary.acquire_owner("seat1-primary")
        await rt_primary.client.start()

        # Concurrent rival pointing at Seat 1's lock path MUST fail with desktop_owner_busy
        rival_owner = DesktopSessionOwner(lock_path=seat.owner_lock)
        assert rival_owner.try_acquire("seat1-rival") is False
        with pytest.raises(RuntimeError, match="desktop_owner_busy"):
            rt_rival.acquire_owner("seat1-rival-rt")

        # Primary seat continues working with zero interference
        f = await rt_primary.client.capture_diff(1, 1, quality=80)
        assert f.full_frame is True and len(f.jpeg_bytes) > 0
    finally:
        await rt_primary.client.close()
        rt_primary.release_owner()
        mgr.stop("p2-lock-race")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_phase2_parallel_isolated_seat_50_job_soak():
    sway_bin = shutil.which("sway")
    chromium_bin = _find_chromium()
    zenity_bin = shutil.which("zenity")
    wl_bin, _ = find_wl_binary()
    if not sway_bin or not chromium_bin or not zenity_bin or not wl_bin.exists():
        pytest.skip("sway, chromium, zenity, or skydive_wl not installed")

    # Record host desktop canary BEFORE soak (read-only; never mutated)
    host_env_before = {
        k: os.environ.get(k)
        for k in ("WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE", "DBUS_SESSION_BUS_ADDRESS", "AT_SPI_BUS_ADDRESS", "XDG_RUNTIME_DIR")
    }
    host_hypr = HyprIPC()
    host_win_before = host_hypr.active_window() if host_hypr.available else {}
    host_clip_before = _host_clipboard_digest()

    oracle = _SoakWebOracle()
    url = oracle.start()
    registry = SessionRegistry(default_runtime=build_runtime())
    profile_dir = Path(tempfile.mkdtemp(prefix="skydive-p2-chrome-"))
    tracked_pids: list[int] = []
    chrome: subprocess.Popen[Any] | None = None
    zenity: subprocess.Popen[Any] | None = None

    try:
        # Boot 2 concurrent isolated seats via SessionRegistry (auto-acquires locks & starts skydive_wl)
        res1, res2 = await asyncio.gather(
            registry.create_seat(SeatConfig(seat_id="p2-s1", width=1920, height=1080, scale=1.0)),
            registry.create_seat(SeatConfig(seat_id="p2-s2", width=1920, height=1080, scale=1.5)),
        )
        assert res1["ok"] and res2["ok"], (res1, res2)

        seat1 = registry.seat_manager.attach("p2-s1")
        seat2 = registry.seat_manager.attach("p2-s2")
        assert seat1 is not None and seat2 is not None
        host_sock = str(Path(host_env_before["XDG_RUNTIME_DIR"] or "/run/user/0") / (host_env_before["WAYLAND_DISPLAY"] or ""))
        s1_sock = str(Path(seat1.env["XDG_RUNTIME_DIR"]) / seat1.wayland_display)
        s2_sock = str(Path(seat2.env["XDG_RUNTIME_DIR"]) / seat2.wayland_display)
        assert s1_sock != host_sock and s2_sock != host_sock and s1_sock != s2_sock
        tracked_pids.extend(seat1.tracked_pids())
        tracked_pids.extend(seat2.tracked_pids())

        subprocess.run(["swaymsg", "default_border none"], env=seat1.env, check=True, timeout=5.0)
        subprocess.run(["swaymsg", "default_border none"], env=seat2.env, check=True, timeout=5.0)

        # Seat 1 app: Chromium on 1920x1080@1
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
            env=dict(seat1.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        tracked_pids.append(chrome.pid)

        # Seat 2 app: GTK4 Zenity entry on 1920x1080@1.5 (logical 1280x720)
        zenity = subprocess.Popen(
            [zenity_bin, "--entry", "--title=Phase2Seat2", "--text=Input:"],
            env=dict(seat2.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        tracked_pids.append(zenity.pid)

        assert oracle.ready.wait(timeout=10.0), "Seat 1 Chromium oracle did not become ready"

        rt1 = registry.get("p2-s1")
        rt2 = registry.get("p2-s2")
        s1_client = rt1.client
        s2_client = rt2.client
        assert (s1_client.width, s1_client.height) == (1920, 1080)
        assert (s2_client.width, s2_client.height) == (1280, 720)
        assert s1_client.proc and s2_client.proc
        tracked_pids.extend([s1_client.proc.pid, s2_client.proc.pid])

        # Wait for Seat 2 Zenity AT-SPI entry to register
        deadline = time.monotonic() + 8.0
        atspi_ready = False
        while time.monotonic() < deadline:
            probe_ax = await asyncio.to_thread(_run_seat_atspi_set_and_read, seat2.env, "warmup")
            if probe_ax["set"].get("ok") and probe_ax["read"].get("value") == "warmup":
                atspi_ready = True
                break
            await asyncio.sleep(0.15)
        assert atspi_ready, "Seat 2 Zenity AT-SPI entry did not become writable"

        # Focus Seat 1 Chromium input box
        await s1_client.move_abs(180, 58)
        await s1_client.button("left", True)
        await s1_client.button("left", False)
        await asyncio.sleep(0.15)

        s1_exec = DesktopExecutor(
            s1_client,
            fence=rt1.fence,
            guard=InputGuard(enabled=False),
            settings=ExecutorSettings(cursor_speed="instant", press_ms=10, text_event_ms=2, instant_paste_threshold=999),
        )
        baton1 = rt1.baton

        diff_latencies_ms: list[float] = []
        s1_verified = 0
        s2_verified = 0
        baton_cycles = 0

        async def _run_seat1_25_jobs() -> None:
            nonlocal s1_verified, baton_cycles
            # Prime CAP_DIFF on Seat 1
            prime = await s1_client.capture_diff(rt1.fence.next_frame_id(), rt1.fence.generation, quality=80)
            assert prime.full_frame is True
            last_hash = prime.frame_hash

            # Jobs 1..13: CAP_DIFF moving 60x40 box (evdev KEY_F8 = 66) + static 0-byte check
            for j in range(1, 14):
                # Static check first (allow 1 retry in case Chromium's input caret blinked on that exact ms)
                st_f = await s1_client.capture_diff(rt1.fence.next_frame_id(), rt1.fence.generation, quality=80, prev_hash=last_hash)
                if st_f.changed:
                    last_hash = st_f.frame_hash
                    st_f = await s1_client.capture_diff(rt1.fence.next_frame_id(), rt1.fence.generation, quality=80, prev_hash=last_hash)
                assert st_f.changed is False and len(st_f.jpeg_bytes) == 0

                # Move box via F8 (evdev 66)
                await s1_client.key(66, True)
                await asyncio.sleep(0.01)
                await s1_client.key(66, False)
                ev = oracle.wait_for(lambda e, s=j: e.get("kind") == "box" and e.get("step") == s, timeout_s=3.0)
                assert ev is not None, f"Seat 1 box move {j} not observed"
                await asyncio.sleep(0.025)

                t0 = monotonic_ms()
                df = await s1_client.capture_diff(rt1.fence.next_frame_id(), rt1.fence.generation, quality=80, prev_hash=last_hash)
                dt = monotonic_ms() - t0
                if not df.changed:
                    await asyncio.sleep(0.02)
                    t0 = monotonic_ms()
                    df = await s1_client.capture_diff(rt1.fence.next_frame_id(), rt1.fence.generation, quality=80, prev_hash=last_hash)
                    dt = monotonic_ms() - t0
                assert df.changed is True and df.full_frame is False and df.diff_bbox is not None
                diff_latencies_ms.append(dt)
                last_hash = df.frame_hash
                s1_verified += 1

            # Jobs 14..23: 10 Chromium form submissions verified by HTTP oracle
            for k in range(1, 11):
                token = f"s1job{k}"
                await s1_exec.type_text(token, instant_paste=False)
                await s1_exec.press_chord(["enter"])
                ev = oracle.wait_for(lambda e, t=token: e.get("kind") == "submit" and e.get("value") == t, timeout_s=3.0)
                assert ev is not None, f"Seat 1 submit {token} missed"
                s1_verified += 1

            # Jobs 24..25: 2 Baton pause/resume cycles verifying hold gate + pre-hold obs rejection + atomic release
            for b in range(2):
                pre_frame = await s1_client.capture(rt1.fence.next_frame_id(), rt1.fence.generation, scale=0.5, quality=70, overlay_cursor=False)
                pre_obs = rt1.observations.record(pre_frame, window=None, ax_revision=0)
                # Hold a modifier before pause to prove baton releases it atomically via RELEASE_ALL
                await s1_client.key(29, True)
                await s1_client.modifiers(4)
                p_res = await baton1.request_human(reason="approval", note=f"human_check_{b}")
                assert p_res["ok"] is True and baton1.status()["hold_active"] is True
                assert baton1.check_agent_allowed()[0] is False
                # Pre-hold observation MUST be rejected
                r_stale = baton1.resume_agent(observation_id=pre_obs.observation_id)
                assert r_stale["ok"] is False and baton1.status()["hold_active"] is True
                # Fresh observation post-hold resumes cleanly
                post_frame = await s1_client.capture(rt1.fence.next_frame_id(), rt1.fence.generation, scale=0.5, quality=70, overlay_cursor=False)
                post_obs = rt1.observations.record(post_frame, window=None, ax_revision=0)
                r_ok = baton1.resume_agent(observation_id=post_obs.observation_id)
                assert r_ok["ok"] is True and baton1.status()["hold_active"] is False
                # Verify form still accepts clean un-modified text post-resume (zero stuck Ctrl!)
                tok = f"baton{b}"
                await s1_exec.type_text(tok, instant_paste=False)
                await s1_exec.press_chord(["enter"])
                ev = oracle.wait_for(lambda e, t=tok: e.get("kind") == "submit" and e.get("value") == t, timeout_s=3.0)
                assert ev is not None, f"Seat 1 post-baton submit {tok} failed (stuck modifier?)"
                baton_cycles += 1
                s1_verified += 1

        async def _run_seat2_25_jobs() -> None:
            nonlocal s2_verified
            # Jobs 1..20: 20 direct AT-SPI set_value jobs on 1.5x HiDPI Seat 2 (Unicode + ASCII, 0 keys/clipboard)
            for j in range(1, 21):
                val = f"hidpi-αβγ-{j}" if j % 2 == 0 else f"seat2-job-{j}"
                res = await asyncio.to_thread(_run_seat_atspi_set_and_read, seat2.env, val)
                assert res["set"].get("ok") is True and res["read"].get("value") == val, f"Seat 2 AT-SPI job {j}: {res}"
                s2_verified += 1

            # Jobs 21..23: 3 HiDPI 1.5x CAP_DIFF & CAP_REGION jobs (logical 1280x720, buf 1920x1080)
            f0 = await s2_client.capture_diff(rt2.fence.next_frame_id(), rt2.fence.generation, quality=80)
            assert f0.full_frame is True and f0.diff_bbox == (0, 0, 1920, 1080)
            assert (s2_client.width, s2_client.height) == (1280, 720)
            s2_verified += 1

            # Back-to-back static check (GTK4 smoothly fades its blinking caret over ~200ms;
            # poll up to ~350ms so we exit immediately on static frames and never flake mid-fade)
            prev_h = f0.frame_hash
            f1 = f0
            for attempt in range(12):
                f1 = await s2_client.capture_diff(rt2.fence.next_frame_id(), rt2.fence.generation, quality=80, prev_hash=prev_h)
                if not f1.changed:
                    break
                prev_h = f1.frame_hash
                if attempt >= 1:
                    await asyncio.sleep(0.03)
            assert f1.changed is False and len(f1.jpeg_bytes) == 0
            s2_verified += 1

            rframe = await s2_client.capture_region(rt2.fence.next_frame_id(), rt2.fence.generation, 100, 100, 200, 120, quality=85)
            assert rframe.width == 300 and rframe.height == 180  # exact 1.5x logical->buffer projection
            s2_verified += 1

            # Jobs 24..25: Rotated transform 90 capture + atomic RELEASE_ALL check on Seat 2
            subprocess.run(["swaymsg", "output HEADLESS-1 mode 1920x1080 scale 1 transform 90"], env=seat2.env, check=True, timeout=5.0)
            dl = time.monotonic() + 3.0
            while time.monotonic() < dl:
                p = await s2_client.ping()
                if int(p.get("logical_w") or 0) == 1080 and int(p.get("logical_h") or 0) == 1920:
                    break
                await asyncio.sleep(0.05)
            rot_f = await s2_client.capture(rt2.fence.next_frame_id(), rt2.fence.generation, scale=0.5, quality=80, overlay_cursor=False)
            assert (rot_f.width, rot_f.height) == (540, 960) and rot_f.output_transform == 3
            s2_verified += 1

            await s2_client.key(29, True)
            await s2_client.modifiers(4)
            rel = await s2_client.release_all()
            assert rel == {"ok": True, "buttons_released": 0, "keys_released": 1, "mods_cleared": True}
            s2_verified += 1

        # Execute BOTH 25-job workloads CONCURRENTLY across Seat 1 and Seat 2!
        t_soak_start = monotonic_ms()
        await asyncio.gather(_run_seat1_25_jobs(), _run_seat2_25_jobs())
        soak_elapsed_ms = monotonic_ms() - t_soak_start

        total_verified = s1_verified + s2_verified
        assert total_verified == 50, f"Expected 50/50 verified jobs, got {total_verified} (s1={s1_verified}, s2={s2_verified})"
        diff_p50 = statistics.median(diff_latencies_ms)
        diff_p95 = sorted(diff_latencies_ms)[math.ceil(0.95 * len(diff_latencies_ms)) - 1]
        assert diff_p50 <= 5.0, f"Soak CAP_DIFF p50 {diff_p50:.2f}ms > 5.0ms"

        # Tear down apps and both seats, then verify 0 orphan PIDs
        for p in (chrome, zenity):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    p.kill()
        chrome = zenity = None
        await registry.close_all_isolated()

        # Wait briefly for kernel reaping
        deadline = time.monotonic() + 2.0
        alive = [pid for pid in tracked_pids if _pid_alive(pid)]
        while alive and time.monotonic() < deadline:
            time.sleep(0.05)
            alive = [pid for pid in tracked_pids if _pid_alive(pid)]
        assert alive == [], f"Orphan PIDs remained after Phase 2 teardown: {alive}"

        # Verify host desktop canary is 100% untouched by isolated seats (even if the user switches their own windows)
        host_env_after = {k: os.environ.get(k) for k in host_env_before}
        host_win_after = host_hypr.active_window() if host_hypr.available else {}
        host_clients_after = host_hypr.clients() if host_hypr.available else []
        host_clip_after = _host_clipboard_digest()
        assert host_env_after == host_env_before, f"Host env mutated: {host_env_before} -> {host_env_after}"
        assert host_clip_after == host_clip_before, "Host clipboard mutated during isolated-seat soak!"
        seat_titles = {"Phase2Seat2", "Phase 2 Seat Soak"}
        assert host_win_after.get("pid") not in tracked_pids and host_win_after.get("title") not in seat_titles
        assert all(c.get("pid") not in tracked_pids and c.get("title") not in seat_titles for c in host_clients_after), (
            f"Isolated seat window leaked onto host compositor: {host_clients_after}"
        )

        ev_path = os.environ.get("SKYDIVE_T0016_EVIDENCE_PATH")
        if ev_path:
            out = Path(ev_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "ok": True,
                "jobs_total": 50,
                "jobs_verified": total_verified,
                "seat1_verified": s1_verified,
                "seat2_verified": s2_verified,
                "baton_cycles_verified": baton_cycles,
                "cap_diff_p50_ms": round(diff_p50, 3),
                "cap_diff_p95_ms": round(diff_p95, 3),
                "soak_elapsed_ms": round(soak_elapsed_ms, 1),
                "orphan_pids": alive,
                "host_env_intact": host_env_after == host_env_before,
                "host_clipboard_intact": host_clip_after == host_clip_before,
                "host_active_window_intact": host_win_after.get("address") == host_win_before.get("address"),
            }, indent=2), encoding="utf-8")
    finally:
        for p in (chrome, zenity):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    p.kill()
        await registry.close_all_isolated()
        oracle.stop()
        shutil.rmtree(profile_dir, ignore_errors=True)
