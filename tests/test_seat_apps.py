"""Unit & live integration tests for SeatAppLauncher warm Chromium + policy guards."""
from __future__ import annotations

import http.server
import shutil
import threading
from pathlib import Path

import pytest

from seatbox.policy import SecurityPolicy
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher, find_chromium_binary


def test_seat_app_launcher_blocks_unlisted_shells_and_personal_browser_profiles(tmp_path):
    # Dummy healthy-looking handle (never spawns anything because policy denies first!)
    class _FakeSeat:
        seat_id = "seat_fake"
        runtime_dir = tmp_path
        env: dict[str, str] = {}
        output = {"w": 1280, "h": 720}
        cdp_port = None
        tracked: list = []

        def is_healthy(self) -> bool:
            return True

        def track_process(self, p) -> None:
            self.tracked.append(p)

    seat = _FakeSeat()
    launcher = SeatAppLauncher(policy=SecurityPolicy())

    # 1. Shell command not in seat_allowed_apps -> blocked, 0 processes spawned
    r_sh = launcher.launch_app(seat, ["sh", "-c", "id"])  # type: ignore[arg-type]
    assert r_sh["ok"] is False
    assert r_sh["status"] == "blocked"
    assert "policy_denied" in r_sh["error"]
    assert seat.tracked == []

    # 2. Personal ~/.config/chromium profile without explicit opt-in -> blocked, 0 processes spawned
    if find_chromium_binary():
        r_prof = launcher.launch_chromium(seat, profile_dir=Path.home() / ".config" / "chromium")  # type: ignore[arg-type]
        assert r_prof["ok"] is False
        assert r_prof["status"] == "blocked"
        assert "policy_denied" in r_prof["error"]
        assert seat.tracked == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_seat_chromium_warm_profile_persists_localstorage_and_reaps_cleanly(tmp_path):
    if not shutil.which("sway") or not find_chromium_binary():
        pytest.skip("sway or chromium unavailable")

    html = b"<!doctype html><html><body><h1>Seatbox Warm Profile</h1></body></html>"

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

    warm_profile = tmp_path / "warm_chromium_profile"
    mgr = SeatManager()
    launcher = SeatAppLauncher()
    from playwright.async_api import async_playwright

    try:
        # Seat 1: write localStorage key into dedicated warm profile
        s1 = mgr.create(SeatConfig(width=1280, height=720))
        assert s1["ok"] is True
        h1 = s1["handle"]
        try:
            c1 = launcher.launch_chromium(h1, profile_dir=warm_profile, url=url)
            assert c1["ok"] is True, c1
            assert "Browser" in c1["version"]
            async with async_playwright() as pw:
                b1 = await pw.chromium.connect_over_cdp(c1["cdp_url"])
                p1 = b1.contexts[0].pages[0]
                await p1.wait_for_selector("h1", timeout=5000)
                await p1.evaluate("() => { localStorage.setItem('seatbox_warm', 'persisted_42'); document.cookie = 'seatbox_ck=ok_77; path=/; max-age=3600'; }")
                assert await p1.evaluate("() => localStorage.getItem('seatbox_warm')") == "persisted_42"
                cookies = await b1.contexts[0].cookies()
                assert any(c["name"] == "seatbox_ck" and c["value"] == "ok_77" for c in cookies)
                # Flush Chromium's NetworkService SQLite cookie store cleanly before seat teardown
                cdp = await b1.new_browser_cdp_session()
                await cdp.send("Browser.close")
                await b1.close()
        finally:
            stop1 = mgr.stop(h1.seat_id)
        assert stop1["ok"] is True and stop1["orphans_alive"] is False

        # Seat 2: reopen SAME warm profile -> localStorage & cookie must persist!
        s2 = mgr.create(SeatConfig(width=1280, height=720))
        assert s2["ok"] is True
        h2 = s2["handle"]
        try:
            c2 = launcher.launch_chromium(h2, profile_dir=warm_profile, url=url)
            assert c2["ok"] is True, c2
            async with async_playwright() as pw:
                b2 = await pw.chromium.connect_over_cdp(c2["cdp_url"])
                p2 = b2.contexts[0].pages[0]
                await p2.wait_for_selector("h1", timeout=5000)
                val = await p2.evaluate("() => localStorage.getItem('seatbox_warm')")
                ck = await p2.evaluate("() => document.cookie")
                await b2.close()
            assert val == "persisted_42"
            assert "seatbox_ck=ok_77" in ck
        finally:
            stop2 = mgr.stop(h2.seat_id)
        assert stop2["ok"] is True and stop2["orphans_alive"] is False
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=1.0)
