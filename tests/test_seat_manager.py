"""Unit and live integration tests for Isolated Headed Seat Manager (T0009)."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys

import pytest

from seatbox.runtime import build_runtime
from seatbox.seat import SeatConfig, SeatManager


def _host_clip_hash() -> str:
    if not os.environ.get("WAYLAND_DISPLAY") or not shutil.which("wl-paste"):
        return "none"
    r = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, timeout=1.0)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else "none"


def test_seat_manager_bad_binary_and_tiny_timeout_clean_up_zero_leaks():
    mgr = SeatManager()

    # 1. Missing binary -> structured unavailable error
    bad = mgr.create(SeatConfig(sway_bin="/nonexistent/sway-bin"))
    assert bad["ok"] is False
    assert bad["status"] == "unavailable"
    assert "seat_start_failed" in bad["error"]
    assert mgr.list() == []

    # 2. Tiny startup timeout -> structured unavailable error, zero leaked processes
    if shutil.which("sway"):
        slow = mgr.create(SeatConfig(startup_timeout_s=0.001))
        assert slow["ok"] is False
        assert slow["status"] == "unavailable"
        assert mgr.list() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_seat_manager_creates_isolated_seat_captures_pastes_unicode_and_leaves_host_untouched():
    if not shutil.which("sway"):
        pytest.skip("sway unavailable")

    host_env_before = os.environ.get("WAYLAND_DISPLAY")
    host_clip_before = _host_clip_hash()

    mgr = SeatManager()
    res = mgr.create(SeatConfig(width=1280, height=720, enable_atspi=True))
    assert res["ok"] is True, res
    handle = res["handle"]
    try:
        assert handle.boot_ms < 2000.0
        assert mgr.attach(handle.seat_id) is handle
        assert mgr.health(handle.seat_id)["ok"] is True
        # Global os.environ must NEVER be mutated!
        assert os.environ.get("WAYLAND_DISPLAY") == host_env_before

        rt = build_runtime(seat=handle)
        assert rt.client.hypr.available is False  # isolated from host Hyprland
        rt.acquire_owner("seat-test")
        try:
            info = await rt.client.start()
            assert info["ok"] is True and info["w"] == 1280 and info["h"] == 720
            frame = await rt.client.capture(rt.fence.next_frame_id(), rt.fence.generation, scale=0.6667, quality=82, overlay_cursor=False)
            assert len(frame.jpeg_bytes) > 500

            # Scoped clipboard copy/paste inside seat must NOT touch host clipboard!
            assert rt.client.clipboard_set("café 東京") is True
            assert rt.client.clipboard_get() == "café 東京"
            assert _host_clip_hash() == host_clip_before

            # Private AT-SPI bus is reachable inside the seat
            if handle.atspi_address:
                probe = subprocess.run(
                    [sys.executable, "-c", "import gi; gi.require_version('Atspi','2.0'); from gi.repository import Atspi; assert Atspi.get_desktop(0) is not None"],
                    env=handle.env,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )
                assert probe.returncode == 0, probe.stderr
        finally:
            await rt.client.close()
            rt.release_owner()
    finally:
        stop_res = mgr.stop(handle.seat_id)

    assert stop_res["ok"] is True
    assert stop_res["orphans_alive"] is False
    assert not handle.runtime_dir.exists()
    assert not handle.any_alive()
    assert _host_clip_hash() == host_clip_before
