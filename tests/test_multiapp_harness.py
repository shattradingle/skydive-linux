"""Integration tests for private headless Sway multi-app oracle harness (T0002)."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.native_client import NativeWaylandClient
from seatbox.timing import FrameSubmissionFence
from tests.harness_sway import HeadlessSwayHarness, LocalFormCollector


def _host_clipboard() -> bytes | None:
    if not os.environ.get("WAYLAND_DISPLAY") or not shutil.which("wl-paste"):
        return None
    r = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, timeout=1.0)
    return r.stdout if r.returncode == 0 else None


def _wait_cdp_ready(port: int, timeout_s: float = 8.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.1)
    raise RuntimeError(f"CDP port {port} not ready: {last_err}")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sway_harness_runs_gtk_chromium_and_terminal_oracles_with_zero_host_impact(tmp_path, monkeypatch):
    if not shutil.which("sway") or not shutil.which("zenity"):
        pytest.skip("sway or zenity unavailable")

    host_clip_before = _host_clipboard()

    with HeadlessSwayHarness(width=1280, height=720) as harness:
        assert harness.boot_ms < 3000.0, f"Sway boot too slow: {harness.boot_ms}ms"
        assert harness.wayland_display
        assert "HYPRLAND_INSTANCE_SIGNATURE" not in harness.env

        # Bind NativeWaylandClient to the private Sway env ONLY for this test
        for k, v in harness.env.items():
            monkeypatch.setenv(k, v)
        for k in ("HYPRLAND_INSTANCE_SIGNATURE", "DISPLAY"):
            monkeypatch.delenv(k, raising=False)

        client = NativeWaylandClient()
        info = await client.start()
        assert info["ok"] is True and info["w"] == 1280 and info["h"] == 720
        ex = DesktopExecutor(
            client,
            fence=FrameSubmissionFence(),
            guard=InputGuard(enabled=False),
            settings=ExecutorSettings(press_ms=2.0, text_event_ms=1.0),
        )

        try:
            async def _wait_screen_change(base_hash: str, timeout_s: float = 3.0) -> str:
                deadline = time.monotonic() + timeout_s
                last_h = base_hash
                while time.monotonic() < deadline:
                    f = await client.capture(ex.fence.next_frame_id(), ex.fence.generation, scale=0.5, quality=70, overlay_cursor=False)
                    last_h = f.frame_hash
                    if last_h != base_hash:
                        return last_h
                    await asyncio.sleep(0.05)
                return last_h

            # 1. GTK Zenity oracle (independent stdout bytes)
            h0 = (await client.capture(ex.fence.next_frame_id(), ex.fence.generation, scale=0.5, quality=70, overlay_cursor=False)).frame_hash
            zproc = harness.launch_zenity_entry(entry_text="", title="T0002 GTK")
            await _wait_screen_change(h0, timeout_s=3.0)
            await asyncio.sleep(0.15)
            await ex.execute({"type": "text", "text": "SkyGTK42"})
            await ex.execute({"type": "press", "key": "enter"})
            out_gtk, _ = zproc.communicate(timeout=4.0)
            assert zproc.returncode == 0
            assert out_gtk.rstrip("\n") == "SkyGTK42"

            # 2. Headed Chromium + local loopback form collector oracle
            with LocalFormCollector() as collector:
                _cproc, cdp_port = harness.launch_chromium(collector.url)
                ver = _wait_cdp_ready(cdp_port, timeout_s=8.0)
                assert "Browser" in ver
                await asyncio.sleep(0.5)
                # Verify via Playwright over loopback CDP inside the isolated seat
                from playwright.async_api import async_playwright

                async with async_playwright() as pw:
                    browser = await pw.chromium.connect_over_cdp(f"http://127.0.0.1:{cdp_port}")
                    page = browser.contexts[0].pages[0]
                    await page.wait_for_selector("#q", timeout=5000)
                    await page.fill("#q", "SkyWeb99")
                    await page.click("#sub")
                    sub = collector.wait_submission(timeout_s=4.0)
                    await browser.close()
                assert sub is not None and sub.get("value") == "SkyWeb99"

            # 3. Terminal PTY oracle (independent temp file bytes)
            h_pre_term = (await client.capture(ex.fence.next_frame_id(), ex.fence.generation, scale=0.5, quality=70, overlay_cursor=False)).frame_hash
            term_out = tmp_path / "term_oracle.txt"
            tproc = harness.launch_terminal_oracle(term_out)
            await _wait_screen_change(h_pre_term, timeout_s=3.0)
            await asyncio.sleep(0.25)
            await ex.execute({"type": "text", "text": "SkyTerm77"})
            await ex.execute({"type": "press", "key": "enter"})
            tproc.wait(timeout=4.0)
            assert term_out.exists()
            assert term_out.read_text(encoding="utf-8") == "SkyTerm77"
        finally:
            await client.close()

        rdir = harness.runtime_dir
        pids = harness.tracked_pids()

    # Zero orphan PIDs and temp XDG_RUNTIME_DIR removed
    assert rdir is not None and not rdir.exists()
    assert not harness.any_tracked_alive(), f"orphan PIDs still alive from {pids}"

    # Host clipboard untouched (after monkeypatch restores host env via pytest teardown check below)
    monkeypatch.undo()
    host_clip_after = _host_clipboard()
    assert host_clip_after == host_clip_before


@pytest.mark.integration
def test_sway_harness_cleans_up_all_pids_and_runtime_dir_on_exception():
    if not shutil.which("sway"):
        pytest.skip("sway unavailable")

    harness = HeadlessSwayHarness(width=1280, height=720)
    rdir: Path | None = None
    with pytest.raises(RuntimeError, match="simulated_mid_fixture_boom"):
        with harness:
            rdir = harness.runtime_dir
            assert rdir is not None and rdir.exists()
            harness.launch_zenity_entry(title="Should Be Reaped")
            time.sleep(0.2)
            raise RuntimeError("simulated_mid_fixture_boom")

    assert rdir is not None and not rdir.exists()
    assert not harness.any_tracked_alive()
