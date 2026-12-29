"""Real-app input hardening and native EOF modifier-release watchdog tests."""
from __future__ import annotations

import http.server
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from seatbox.seat_apps import find_chromium_binary
from seatbox.executor import DesktopExecutor
from seatbox.input_guard import InputGuard
from seatbox.native_client import find_wl_binary
from seatbox.seat import SeatConfig, SeatManager
from seatbox.timing import FrameSubmissionFence
from seatbox.window_control import WindowControlError, WindowController


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _InputProbeServer:
    """Loopback HTML page recording every keydown/keyup/pointerdown/pointerup/pointermove event."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._srv: http.server.ThreadingHTTPServer | None = None
        self._thr: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> str:
        probe = self
        html = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>Seatbox Input Watchdog Probe</title>
<style>html, body { margin: 0; width: 100vw; height: 100vh; background: #111; color: #eee; }</style>
</head>
<body tabindex="0">
  <script>
    document.body.focus();
    function emit(ev) {
      fetch('/ev', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(ev)
      });
    }
    window.addEventListener('keydown', (e) => {
      e.preventDefault();
      emit({type: 'keydown', key: e.key, code: e.code, ctrlKey: e.ctrlKey, shiftKey: e.shiftKey, altKey: e.altKey});
    });
    window.addEventListener('keyup', (e) => {
      emit({type: 'keyup', key: e.key, code: e.code, ctrlKey: e.ctrlKey});
    });
    window.addEventListener('pointerdown', (e) => {
      emit({type: 'pointerdown', button: e.button, buttons: e.buttons, ctrlKey: e.ctrlKey});
    });
    window.addEventListener('pointerup', (e) => {
      emit({type: 'pointerup', button: e.button, buttons: e.buttons, ctrlKey: e.ctrlKey});
    });
    window.addEventListener('pointermove', (e) => {
      emit({type: 'pointermove', buttons: e.buttons, ctrlKey: e.ctrlKey, x: e.clientX, y: e.clientY});
    });
    window.addEventListener('load', () => emit({type: 'ready'}));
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
                with probe._lock:
                    probe.events.append(json.loads(raw))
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
        with self._lock:
            self.events.clear()

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.events)

    def wait_for(self, pred: Any, timeout_s: float = 5.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            for ev in self.snapshot():
                if pred(ev):
                    return ev
            time.sleep(0.03)
        return None

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None


@pytest.mark.asyncio
async def test_executor_release_all_uses_atomic_native_command():
    calls: list[str] = []

    class _AtomicClient:
        width = 1920
        height = 1080
        proc = object()  # simulate live subprocess

        class _Hypr:
            available = False

        hypr = _Hypr()

        async def release_all(self) -> dict[str, Any]:
            calls.append("RELEASE_ALL")
            return {"ok": True, "buttons_released": 1, "keys_released": 2, "mods_cleared": True}

        async def button(self, *_a: Any) -> None:
            calls.append("BTN")

        async def key(self, *_a: Any) -> None:
            calls.append("KEY")

        async def modifiers(self, *_a: Any) -> None:
            calls.append("MODS")

    guard = InputGuard(enabled=False)
    guard.held_buttons.add("left")
    guard.held_keys.add(29)
    guard.held_mods = 4
    ex = DesktopExecutor(_AtomicClient(), fence=FrameSubmissionFence(), guard=guard)  # type: ignore[arg-type]

    out = await ex.release_all()
    assert calls == ["RELEASE_ALL"]
    assert out == {"buttons": 1, "keys": 2, "mods": 1}
    assert not guard.held_buttons and not guard.held_keys and guard.held_mods == 0


@pytest.mark.asyncio
async def test_xwayland_window_control_focus_loss_after_warp_and_clipboard_settle():
    class _FakeHypr:
        available = True

        def __init__(self) -> None:
            self.active_addr = "0xXW"
            self.steal_on_warp = False

        def active_window(self) -> dict[str, Any]:
            return {"address": self.active_addr, "class": "xapp", "xwayland": True}

        def move_cursor_abs(self, _x: int, _y: int) -> dict[str, Any]:
            if self.steal_on_warp:
                self.active_addr = "0xSTOLEN"
            return {"ok": True}

        def cursor_pos(self) -> None:
            return None

    class _FakeClient:
        width = 1920
        height = 1080

        def __init__(self) -> None:
            self.hypr = _FakeHypr()
            self.events: list[tuple[Any, ...]] = []
            self.clip = "old"

        async def move_rel(self, dx: float, dy: float) -> None:
            self.events.append(("rel", dx, dy))

        async def button(self, name: str, down: bool) -> None:
            self.events.append(("btn", name, down))

        async def key(self, code: int, down: bool) -> None:
            self.events.append(("key", code, down))

        async def modifiers(self, dep: int) -> None:
            self.events.append(("mods", dep))

        def clipboard_get(self) -> str:
            return self.clip

        def clipboard_set(self, text: str) -> bool:
            self.clip = text
            return True

    client = _FakeClient()
    wc = WindowController(client=client)  # type: ignore[arg-type]
    win = {"address": "0xXW", "class": "xapp", "at": [0, 0], "size": [400, 300], "xwayland": True}

    # Case 1: Focus stolen during XWayland warp -> abort before clicking!
    client.hypr.steal_on_warp = True
    with pytest.raises(WindowControlError, match="window_focus_lost_after_warp"):
        await wc._run_step("0xXW", win, {"type": "click", "x": 100, "y": 100})
    assert not any(e[0] == "btn" for e in client.events)

    # Case 2: Text paste on XWayland raises clipboard_restore_delay_ms >= 180ms temporarily and restores it
    client.hypr.steal_on_warp = False
    client.hypr.active_addr = "0xXW"
    observed_delays: list[float] = []
    orig_exec = wc.executor.execute

    async def _spy_exec(step: dict[str, Any]) -> dict[str, Any]:
        observed_delays.append(wc.executor.settings.clipboard_restore_delay_ms)
        return {"ok": True}

    wc.executor.execute = _spy_exec  # type: ignore[method-assign]
    wc.executor.settings.clipboard_restore_delay_ms = 20.0
    await wc._run_step("0xXW", win, {"type": "text", "text": "hello xwayland"})
    assert observed_delays == [180.0]
    assert wc.executor.settings.clipboard_restore_delay_ms == 20.0
    wc.executor.execute = orig_exec  # type: ignore[method-assign]


@pytest.mark.integration
def test_held_key_and_button_array_clamping_and_dedup():
    wl_bin, _ = find_wl_binary()
    if not shutil.which("sway") or not wl_bin.exists():
        pytest.skip("sway or seatbox_wl binary not available")

    mgr = SeatManager()
    created = mgr.create(SeatConfig(seat_id="wd-clamp", width=1280, height=720))
    assert created["ok"], created
    seat = mgr.attach("wd-clamp")
    assert seat is not None

    try:
        proc = subprocess.Popen(
            [str(wl_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dict(seat.env),
            text=True,
        )
        assert proc.stdin and proc.stdout

        def _send(cmd: str) -> dict[str, Any]:
            assert proc.stdin and proc.stdout
            proc.stdin.write(cmd + "\n")
            proc.stdin.flush()
            raw = proc.stdout.readline()
            assert raw, f"EOF on {cmd}"
            return json.loads(raw)

        assert _send("PING")["ok"] is True

        for invalid in (
            "KEY 4294967326 1", "KEY 30 1 trailing", "KEY 30 -1", "KEY -1 0",
            "MODS 4294967296", "MOVE 2147483648 0", "REL 1e999 0", "SCROLL 0 1 extra",
            "BTN left 4294967297", "BTN left 1\x00suffix", " " * 511 + "KEY 30 1",
            "CAP_REGION 0 0 99999999999999999999999 1", "CAP nan",
        ):
            assert not _send(invalid)["ok"], invalid
        assert _send("PING")["ok"], "Each malformed command must consume exactly one line"
        released = _send("RELEASE_ALL")
        assert not released["keys_released"] and not released["buttons_released"] and not released["mods_cleared"]

        # Send 40 distinct key-down events (exceeding MAX_HELD_KEYS=32) + duplicates
        for code in range(2, 42):
            assert _send(f"KEY {code} 1")["ok"] is (code < 34)
        for dup in (2, 3, 10, 30, 30):
            assert _send(f"KEY {dup} 1")["ok"] is True

        # Send 20 distinct button-down codes (exceeding MAX_HELD_BTNS=16) + duplicates
        for bcode in range(272, 292):
            assert _send(f"BTN {bcode} 1")["ok"] is (bcode < 288)
        assert _send("BTN left 1")["ok"] is True  # duplicate of 272 (BTN_LEFT)
        # Release one of each at capacity, then refill using previously refused codes.
        assert _send("KEY 2 0")["ok"] and _send("KEY 34 1")["ok"]
        assert _send("BTN left 0")["ok"] and _send("BTN 288 1")["ok"]
        assert _send("MODS 5 0 0 0")["ok"] is True

        rel = _send("RELEASE_ALL")
        assert rel["ok"] is True
        assert rel["keys_released"] == 32
        assert rel["buttons_released"] == 16
        assert rel["mods_cleared"] is True

        # Second RELEASE_ALL is a clean no-op
        rel2 = _send("RELEASE_ALL")
        assert rel2 == {"ok": True, "buttons_released": 0, "keys_released": 0, "mods_cleared": False}

        assert _send("QUIT")["ok"] is True
        assert proc.wait(timeout=2.0) == 0
    finally:
        mgr.stop("wd-clamp")


@pytest.mark.integration
def test_live_sway_eof_watchdog_releases_held_modifiers_and_buttons():
    sway_bin = shutil.which("sway")
    chromium_bin = find_chromium_binary()
    wl_bin, _ = find_wl_binary()
    if not sway_bin or not chromium_bin or not wl_bin.exists():
        pytest.skip("sway, chromium, or seatbox_wl not installed")

    probe = _InputProbeServer()
    url = probe.start()
    mgr = SeatManager()
    created = mgr.create(SeatConfig(seat_id="wd-eof", width=1280, height=720))
    assert created["ok"], created
    seat = mgr.attach("wd-eof")
    assert seat is not None

    profile_dir = Path(tempfile.mkdtemp(prefix="seatbox-wd-chrome-"))
    chrome: subprocess.Popen[Any] | None = None

    try:
        subprocess.run(["swaymsg", "default_border none"], env=seat.env, check=True, timeout=5.0)
        from seatbox.seat_apps import chromium_env_flags

        chrome = subprocess.Popen(
            [
                chromium_bin,
                "--no-first-run",
                "--no-default-browser-check",
                "--kiosk",
                "--ozone-platform=wayland",
                "--enable-features=UseOzonePlatform",
                "--disable-gpu-sandbox",
                *chromium_env_flags(),
                f"--user-data-dir={profile_dir}",
                url,
            ],
            env=dict(seat.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        assert probe.wait_for(lambda e: e.get("type") == "ready", timeout_s=10.0) is not None

        # --- Phase 1: Abrupt stdin EOF simulating Python SIGKILL mid-BTN + mid-Ctrl ---
        p1 = subprocess.Popen(
            [str(wl_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dict(seat.env),
            text=True,
        )
        assert p1.stdin and p1.stdout

        def _send(proc: subprocess.Popen[str], cmd: str) -> dict[str, Any]:
            assert proc.stdin and proc.stdout
            proc.stdin.write(cmd + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        assert _send(p1, "PING")["ok"] is True

        # Wait until Chromium's Wayland surface is mapped and receiving pointer events
        deadline = time.monotonic() + 6.0
        mapped = False
        step_x = 620
        while time.monotonic() < deadline:
            assert _send(p1, f"MOVE {step_x} 360")["ok"] is True
            step_x = 640 if step_x == 620 else 620
            if probe.wait_for(lambda e: e.get("type") == "pointermove", timeout_s=0.15) is not None:
                mapped = True
                break
        assert mapped, f"Chromium never received pointermove; events={probe.snapshot()}"

        probe.clear()
        assert _send(p1, "MOVE 640 360")["ok"] is True
        time.sleep(0.03)
        assert _send(p1, "BTN left 1")["ok"] is True
        assert _send(p1, "KEY 29 1")["ok"] is True   # KEY_LEFTCTRL
        assert _send(p1, "MODS 4 0 0 0")["ok"] is True  # Control mask

        # Wait until Chromium actually observes pressed button and Control key
        assert probe.wait_for(lambda e: e.get("type") == "pointerdown" and e.get("buttons") == 1, timeout_s=3.0) is not None, probe.snapshot()
        assert probe.wait_for(lambda e: e.get("type") == "keydown" and e.get("key") == "Control", timeout_s=3.0) is not None, probe.snapshot()

        # Simulate parent Python SIGKILL: abruptly close stdin WITHOUT sending release or QUIT!
        p1.stdin.close()
        rc = p1.wait(timeout=2.0)
        assert rc == 0, f"seatbox_wl exited with {rc} on EOF"

        # Verify Chromium received release events from the EOF watchdog
        assert probe.wait_for(lambda e: e.get("type") == "pointerup", timeout_s=3.0) is not None
        assert probe.wait_for(lambda e: e.get("type") == "keyup" and e.get("key") == "Control", timeout_s=3.0) is not None

        # --- Phase 2: Fresh probe verifies zero stuck modifiers or mouse buttons ---
        p2 = subprocess.Popen(
            [str(wl_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dict(seat.env),
            text=True,
        )
        try:
            assert _send(p2, "PING")["ok"] is True
            time.sleep(0.05)
            probe.clear()
            assert _send(p2, "MOVE 660 380")["ok"] is True
            move_ev = probe.wait_for(lambda e: e.get("type") == "pointermove", timeout_s=2.0)
            assert move_ev is not None and move_ev["buttons"] == 0, f"Stuck mouse button after EOF! ev={move_ev}"
            assert move_ev["ctrlKey"] is False, f"Stuck Ctrl modifier on pointermove after EOF! ev={move_ev}"
            assert _send(p2, "KEY 30 1")["ok"] is True  # 'a'
            time.sleep(0.03)
            assert _send(p2, "KEY 30 0")["ok"] is True
            key_ev = probe.wait_for(lambda e: e.get("type") == "keydown" and e.get("code") == "KeyA", timeout_s=3.0)
            assert key_ev is not None, f"Did not observe KeyA; events={probe.snapshot()}"
            assert key_ev["ctrlKey"] is False, f"Stuck Ctrl modifier after EOF! ev={key_ev}"

            # --- Phase 3: Atomic RELEASE_ALL recovery mid-chord ---
            probe.clear()
            assert _send(p2, "BTN left 1")["ok"] is True
            assert _send(p2, "KEY 29 1")["ok"] is True
            assert _send(p2, "MODS 4 0 0 0")["ok"] is True
            assert probe.wait_for(lambda e: e.get("type") == "pointerdown", timeout_s=2.0) is not None
            rel = _send(p2, "RELEASE_ALL")
            assert rel == {"ok": True, "buttons_released": 1, "keys_released": 1, "mods_cleared": True}
            assert probe.wait_for(lambda e: e.get("type") == "pointerup", timeout_s=2.0) is not None
            assert probe.wait_for(lambda e: e.get("type") == "keyup" and e.get("key") == "Control", timeout_s=2.0) is not None
            assert _send(p2, "QUIT")["ok"] is True
            assert p2.wait(timeout=2.0) == 0
        finally:
            if p2.poll() is None:
                p2.kill()
    finally:
        if chrome and chrome.poll() is None:
            chrome.terminate()
            try:
                chrome.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                chrome.kill()
        mgr.stop("wd-eof")
        probe.stop()
        shutil.rmtree(profile_dir, ignore_errors=True)
