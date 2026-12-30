"""tests: Chromium & Electron Hardening (25 deterministic fixtures + policy-denied uploads & 200 ms slow paste)."""
from __future__ import annotations

import asyncio
import http.server
import json
import os
import shutil
import socketserver
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.adapters.electron_helper import ElectronHybridHelper
from seatbox.ax_tree import AXTreeDiffer
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher

HAS_LIVE_DEPS = bool(shutil.which("sway") and shutil.which("dbus-run-session"))


class _ChromiumPackServer:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._server: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> None:
        srv = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/frame":
                    html = """<!doctype html><html><body>
                    <label for="f_name">Frame Name</label><input id="f_name" aria-label="Frame Name" type="text" value="orig">
                    <label><input id="f_chk" type="checkbox" aria-label="Frame Flag"> Frame Flag</label>
                    <label for="f_sel">Frame Plan</label><select id="f_sel" aria-label="Frame Plan">
                      <option value="free">Free</option><option value="team">Team</option>
                    </select>
                    <label for="f_up">Frame Upload</label><input id="f_up" aria-label="Frame Upload" type="file">
                    <button id="f_btn" type="button" onclick="
                      fetch('/api/ev', {method:'POST', headers:{'Content-Type':'application/json'},
                        body: JSON.stringify({
                          src:'iframe',
                          name: document.getElementById('f_name').value,
                          chk: document.getElementById('f_chk').checked,
                          plan: document.getElementById('f_sel').value,
                          file: document.getElementById('f_up').files[0] ? document.getElementById('f_up').files[0].name : ''
                        })});
                    ">Frame Submit</button>
                    </body></html>"""
                else:
                    html = """<!doctype html><html><head><title>Chromium Pack</title></head><body>
                    <div id="shadow-host"></div>
                    <iframe id="subframe" src="/frame" width="420" height="220"></iframe>
                    <section>
                      <label for="react_in">Controlled Input</label>
                      <input id="react_in" aria-label="Controlled Input" type="text" value="">
                      <div id="react_mirror"></div>
                      <label for="notes_ta">Notes Area</label>
                      <textarea id="notes_ta" aria-label="Notes Area"></textarea>
                      <label for="up_single">Workspace File</label>
                      <input id="up_single" aria-label="Workspace File" type="file">
                      <label for="up_multi">Multi Files</label>
                      <input id="up_multi" aria-label="Multi Files" type="file" multiple>
                      <button id="main_submit" type="button" onclick="
                        fetch('/api/ev', {method:'POST', headers:{'Content-Type':'application/json'},
                          body: JSON.stringify({
                            src:'main',
                            react: window.__reactState || '',
                            notes: document.getElementById('notes_ta').value,
                            single: Array.from(document.getElementById('up_single').files).map(f => f.name),
                            multi: Array.from(document.getElementById('up_multi').files).map(f => f.name)
                          })});
                      ">Main Save</button>
                    </section>
                    <script>
                      // Build nested Shadow DOM host
                      const host = document.getElementById('shadow-host');
                      const sr = host.attachShadow({mode: 'open'});
                      sr.innerHTML = `
                        <label for="sh_in">Shadow Field</label><input id="sh_in" aria-label="Shadow Field" type="text" value="">
                        <label><input id="sh_chk" type="checkbox" aria-label="Shadow Agree"> Shadow Agree</label>
                        <label for="sh_sel">Shadow Tier</label><select id="sh_sel" aria-label="Shadow Tier">
                          <option value="a">Alpha</option><option value="b">Beta</option>
                        </select>
                        <button id="sh_btn" type="button">Shadow Apply</button>
                      `;
                      sr.getElementById('sh_btn').addEventListener('click', () => {
                        fetch('/api/ev', {method:'POST', headers:{'Content-Type':'application/json'},
                          body: JSON.stringify({
                            src:'shadow',
                            val: sr.getElementById('sh_in').value,
                            chk: sr.getElementById('sh_chk').checked,
                            tier: sr.getElementById('sh_sel').value
                          })});
                      });

                      // React-style controlled input: tracks ONLY input/change events!
                      window.__reactState = '';
                      const rin = document.getElementById('react_in');
                      rin.addEventListener('input', (e) => {
                        window.__reactState = e.target.value;
                        document.getElementById('react_mirror').textContent = window.__reactState;
                      });
                    </script>
                    </body></html>"""
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                srv.events.append(json.loads(self.rfile.read(n).decode("utf-8")))
                out = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        socketserver.TCPServer.allow_reuse_address = True
        self._server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()

    def wait_event(self, src: str, prev_len: int, timeout_s: float = 2.5) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if len(self.events) > prev_len and self.events[-1].get("src") == src:
                return self.events[-1]
            time.sleep(0.02)
        raise AssertionError(f"Expected event src={src!r}, got {self.events[prev_len:]}")


@pytest.mark.integration
@pytest.mark.skipif(not HAS_LIVE_DEPS, reason="sway/dbus-run-session not installed")
@pytest.mark.asyncio
async def test_chromium_electron_25_fixtures_live(tmp_path: Path):
    """25/25 deterministic Chromium + simulated Electron fixtures pass independent oracles inside SeatManager."""
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    f_report = ws_dir / "report.txt"
    f_report.write_text("hello report\n", encoding="utf-8")
    f_csv = ws_dir / "data.csv"
    f_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    f_uni = ws_dir / "café.txt"
    f_uni.write_text("東京\n", encoding="utf-8")

    srv = _ChromiumPackServer()
    srv.start()
    mgr = SeatManager()
    seat_id = f"chrome-pack-{os.getpid()}"
    cdp = BrowserCdpAdapter(allowed_upload_roots=(ws_dir,))
    passed = 0

    try:
        mgr.create(SeatConfig(seat_id=seat_id, width=1280, height=720))
        seat = mgr.attach(seat_id)
        launched = SeatAppLauncher().launch_chromium(
            seat, profile_dir=tmp_path / "chrome_prof", url=f"http://127.0.0.1:{srv.port}/",
        )
        assert launched["ok"] is True, launched
        cdp_url = str(launched["cdp_url"])
        router = ActionRouter([cdp])
        ctx = ActionContext(seat_id=seat_id, cdp_url=cdp_url)

        async def _ok(intent: dict[str, Any], label: str) -> dict[str, Any]:
            nonlocal passed
            r = await router.execute(intent, ctx)
            assert r["ok"] is True and r["status"] == "verified", f"Fixture {label} failed: {r}"
            passed += 1
            return r

        # Fixtures 1-5: Shadow DOM (ASCII, Unicode, checkbox, select, button -> HTTP oracle)
        await _ok({"type": "set_value", "target": "Shadow Field", "value": "shadow_v1"}, "1_shadow_ascii")
        await _ok({"type": "set_value", "target": "Shadow Field", "value": "café 東京"}, "2_shadow_unicode")
        await _ok({"type": "ensure_checked", "target": "Shadow Agree", "checked": True}, "3_shadow_chk")
        await _ok({"type": "select_option", "target": "Shadow Tier", "option": "Beta"}, "4_shadow_sel")
        n0 = len(srv.events)
        await _ok({"type": "activate", "target": "Shadow Apply"}, "5_shadow_btn")
        assert srv.wait_event("shadow", n0) == {"src": "shadow", "val": "café 東京", "chk": True, "tier": "b"}

        # Fixtures 6-10: Same-origin iframe (auto-discovery + explicit frame selector + upload + oracle)
        await _ok({"type": "set_value", "target": "Frame Name", "value": "IframeUser"}, "6_iframe_set")
        await _ok({"type": "set_value", "target": "Frame Name", "value": "Grüße", "frame": "#subframe"}, "7_iframe_explicit")
        await _ok({"type": "ensure_checked", "target": "Frame Flag", "checked": True}, "8_iframe_chk")
        await _ok({"type": "select_option", "target": "Frame Plan", "option": "Team"}, "9_iframe_sel")
        await _ok({"type": "set_input_files", "target": "Frame Upload", "files": [str(f_report)]}, "10_iframe_upload")
        n1 = len(srv.events)
        r_fbtn = await router.execute({"type": "activate", "target": "Frame Submit"}, ctx)
        assert r_fbtn["ok"] is True and r_fbtn["status"] == "verified"
        assert srv.wait_event("iframe", n1) == {
            "src": "iframe", "name": "Grüße", "chk": True, "plan": "team", "file": "report.txt",
        }

        # Fixtures 11-15: React controlled inputs & textarea (dispatch_events + readback + Unicode + clear)
        await _ok({"type": "set_value", "target": "Controlled Input", "value": "ReactAlpha", "dispatch_events": True}, "11_react_1")
        await _ok({"type": "set_value", "target": "Controlled Input", "value": "React 東京", "dispatch_events": True}, "12_react_uni")
        await _ok({"type": "set_value", "target": "Notes Area", "value": "line1\nline2"}, "13_textarea")
        await _ok({"type": "set_value", "target": "Notes Area", "value": ""}, "14_textarea_clear")
        await _ok({"type": "set_value", "target": "Notes Area", "value": "final_note"}, "15_textarea_final")

        # Fixtures 16-20: Safe workspace file uploads + main submit oracle
        await _ok({"type": "set_input_files", "target": "Workspace File", "files": [str(f_report)]}, "16_up_report")
        await _ok({"type": "set_input_files", "target": "Workspace File", "files": [str(f_csv)]}, "17_up_csv")
        await _ok({"type": "set_input_files", "target": "Workspace File", "files": [str(f_uni)]}, "18_up_unicode")
        await _ok({"type": "set_input_files", "target": "Multi Files", "files": [str(f_report), str(f_csv)]}, "19_up_multi")
        n2 = len(srv.events)
        await _ok({"type": "activate", "target": "Main Save"}, "20_main_save")
        assert srv.wait_event("main", n2) == {
            "src": "main",
            "react": "React 東京",
            "notes": "final_note",
            "single": ["café.txt"],
            "multi": ["report.txt", "data.csv"],
        }

        # Fixtures 21-25: ElectronHybridHelper (CDP-first, AT-SPI fallback on dead port, & 3 adaptive slow-paste runs)
        mock_ax = AXTreeDiffer()
        ax_val = {"v": ""}
        mock_ax.set_editable_text = lambda value, **_kw: SimpleNamespace(ok=True, status="ok", route="atspi_editable_text", role="text", name="Search", match_count=1, error="", evidence={}) if not ax_val.update(v=value) else None  # type: ignore[method-assign]
        mock_ax.read_editable_value = lambda **_kw: SimpleNamespace(ok=True, status="ok", value=ax_val["v"], char_count=len(ax_val["v"]), truncated=False)  # type: ignore[method-assign]
        electron = ElectronHybridHelper(cdp_adapter=cdp, atspi_adapter=AtspiSemanticAdapter(mock_ax))

        # 21: Electron with live CDP -> routes via CDP
        e1 = await electron.execute({"type": "set_value", "target": "Controlled Input", "value": "ElectronCDP", "dispatch_events": True}, ctx)
        assert e1["ok"] and e1["evidence"]["electron_route"] == "cdp"
        passed += 1

        miss = await electron.execute({"type": "set_value", "target": "Missing Label", "value": "no"}, ctx)
        assert not miss["ok"] and miss["status"] == "absent" and ax_val["v"] == ""

        # 22: Electron with unreachable CDP port -> falls back cleanly to scoped AT-SPI2!
        e2 = await electron.execute(
            {"type": "set_value", "target": "Search", "value": "ElectronAX"},
            ActionContext(seat_id=seat_id, cdp_url="http://127.0.0.1:1"),
        )
        assert e2["ok"] and e2["evidence"]["electron_route"] == "atspi_fallback" and ax_val["v"] == "ElectronAX"
        passed += 1

        # 23-25: Electron adaptive slow-paste settle (40ms, 100ms, 180ms lag -> all verified with clipboard restored!)
        for idx, lag_ms in enumerate((40, 100, 180), start=23):
            clip = {"val": "PRIOR_USER_CLIP"}
            field = {"val": ""}
            target_str = f"SlowPaste_{idx}_café"

            async def _send_slow_paste(delay_s: float = lag_ms / 1000.0) -> None:
                async def _delayed_absorb() -> None:
                    await asyncio.sleep(delay_s)
                    # Simulates slow Electron reading clipboard after delay_s
                    field["val"] = clip["val"]
                asyncio.create_task(_delayed_absorb())

            p_res = await electron.paste_with_adaptive_settle(
                target_str,
                set_clipboard=lambda s: not clip.update(val=s),
                get_clipboard=lambda: clip["val"],
                send_paste=_send_slow_paste,
                read_field=lambda: field["val"],
                max_wait_ms=260.0,
            )
            assert p_res["ok"] is True and p_res["status"] == "verified", f"Fixture {idx} failed: {p_res}"
            assert field["val"] == target_str
            assert clip["val"] == "PRIOR_USER_CLIP"  # Restored cleanly AFTER target absorbed new text!
            passed += 1

        assert passed == 25, f"Expected 25/25 verified fixtures, got {passed}"
    finally:
        await cdp.close()
        mgr.stop(seat_id)
        srv.stop()


@pytest.mark.asyncio
async def test_chromium_electron_negative_sensitive_upload_and_slow_paste(tmp_path: Path):
    """Negative: /etc/passwd, ~/.ssh/id_rsa, and out-of-workspace uploads blocked (policy_denied); 200ms slow paste verified without stale clip."""
    ws_dir = tmp_path / "allowed_ws"
    ws_dir.mkdir()
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("outside", encoding="utf-8")

    # 1. Policy blocks /etc/passwd, ~/.ssh/id_rsa, and out-of-workspace files BEFORE touching any page!
    cdp = BrowserCdpAdapter(allowed_upload_roots=(ws_dir,))
    # Inject a dummy page so execute reaches set_input_files policy check without needing live Chromium
    cdp._pick_page = lambda *_a, **_kw: asyncio.sleep(0, result=(SimpleNamespace(), ""))  # type: ignore[method-assign]
    ctx = ActionContext(seat_id="neg-seat", cdp_url="http://127.0.0.1:9222")

    for bad_path in ("/etc/passwd", str(Path.home() / ".ssh" / "id_rsa"), str(outside_file)):
        res = await cdp.execute({"type": "set_input_files", "target": "Workspace File", "files": [bad_path]}, ctx)
        assert res["ok"] is False
        assert res["status"] == "blocked"
        assert "policy_denied" in res["error"], f"Expected policy_denied for {bad_path}, got {res}"

    # 2. 200 ms slow-paste input: adaptive 250 ms settle absorbs new text WITHOUT pasting stale clipboard!
    electron = ElectronHybridHelper(paste_settle_max_ms=250.0, paste_poll_ms=15.0)
    clip = {"val": "STALE_CLIPBOARD_DATA"}
    field = {"val": ""}

    async def _send_200ms_paste() -> None:
        async def _absorb() -> None:
            await asyncio.sleep(0.20)
            field["val"] = clip["val"]
        asyncio.create_task(_absorb())

    res_ok = await electron.paste_with_adaptive_settle(
        "FRESH_PAYLOAD_200MS",
        set_clipboard=lambda s: not clip.update(val=s),
        get_clipboard=lambda: clip["val"],
        send_paste=_send_200ms_paste,
        read_field=lambda: field["val"],
        max_wait_ms=280.0,
    )
    assert res_ok["ok"] is True and res_ok["status"] == "verified"
    assert field["val"] == "FRESH_PAYLOAD_200MS"
    assert res_ok["evidence"]["stale_clipboard_detected"] is False
    assert clip["val"] == "STALE_CLIPBOARD_DATA"

    # 3. If settle window is truncated below 200 ms (30 ms), slow paste fails truthfully as unverified (never false verified!)
    field["val"] = ""
    res_short = await electron.paste_with_adaptive_settle(
        "TOO_SLOW_PAYLOAD",
        set_clipboard=lambda s: not clip.update(val=s),
        get_clipboard=lambda: clip["val"],
        send_paste=_send_200ms_paste,
        read_field=lambda: field["val"],
        max_wait_ms=30.0,
    )
    assert res_short["ok"] is False and res_short["status"] == "unverified"
    await asyncio.sleep(0.22)  # let background task finish cleanly


async def test_delayed_paste_preserves_a_concurrent_clipboard_change():
    clipboard = {"value": "old"}
    field = {"value": ""}

    def set_clip(text):
        clipboard["value"] = text
        return True

    def paste():
        field["value"] = clipboard["value"]
        clipboard["value"] = "copied while the application processed paste"

    receipt = await ElectronHybridHelper().paste_with_adaptive_settle(
        "new", set_clipboard=set_clip, get_clipboard=lambda: clipboard["value"],
        send_paste=paste, read_field=lambda: field["value"],
    )
    assert receipt["ok"] and field["value"] == "new"
    assert clipboard["value"].startswith("copied while")
