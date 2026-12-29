"""Regression tests for focus cursor/window sync, live snapshot cursor, and hotkey/press chord handling."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard, UserInputConflict
from seatbox.keymap import MOD_CTRL, MOD_SHIFT
from seatbox.mcp_server import SeatboxMCPServer
from seatbox.runtime import build_runtime
from seatbox.timing import FrameMeta, FrameSubmissionFence, epoch_ms, monotonic_ms


class _WarpHypr:
    available = True
    event_socket_available = False

    def __init__(self) -> None:
        self.pos = (1702, 920)
        self.active = {"address": "0xEDITOR", "class": "code-editor", "title": "Code Editor", "at": [960, 0], "size": [960, 1080]}
        self.windows = {
            "discord": {"address": "0xDISCORD", "class": "discord", "title": "Discord", "at": [0, 0], "size": [960, 1080], "warp": (485, 788)},
            "ws2": {"address": "0xWS2", "class": "kitty", "title": "Term", "at": [0, 0], "size": [1920, 1080], "warp": (960, 540)},
        }

    def cursor_pos(self) -> tuple[int, int]:
        return self.pos

    def active_window(self) -> dict:
        return dict(self.active)

    def focus_window(self, address=None, window_class=None, title=None) -> dict:
        key = (window_class or title or "").lower()
        target = self.windows.get(key)
        if not target and address:
            target = next((w for w in self.windows.values() if w["address"].lower() == address.lower()), None)
        if not target:
            return {"ok": False, "error": "window_not_found"}
        self.active = {k: v for k, v in target.items() if k != "warp"}
        # Hyprland warps the cursor to the newly focused window's center.
        self.pos = target["warp"]
        return {
            "ok": True,
            "reply": "ok",
            "window": {"address": target["address"], "class": target["class"], "title": target["title"]},
        }

    def switch_workspace(self, workspace) -> dict:
        target = self.windows["ws2"]
        self.active = {k: v for k, v in target.items() if k != "warp"}
        self.pos = target["warp"]
        return {"ok": True, "reply": "ok", "workspace": str(workspace)}


class _RecordingWarpClient:
    width = 1920
    height = 1080

    def __init__(self) -> None:
        self.hypr = _WarpHypr()
        self.events: list[tuple] = []

    async def start(self) -> dict:
        return {"ok": True, "w": self.width, "h": self.height}

    async def move_abs(self, x: int, y: int) -> None:
        self.hypr.pos = (x, y)
        self.events.append(("move_abs", x, y))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", name, down))

    async def key(self, code: int, down: bool) -> None:
        self.events.append(("key", code, down))

    async def modifiers(self, dep: int, *_rest: int) -> None:
        self.events.append(("mods", dep))

    def current_geometry(self) -> tuple[int, int, int, int]:
        return (self.width, self.height, 1, 0)


def _frame(fid: int = 1, h: str = "h1") -> FrameMeta:
    return FrameMeta(fid, 1, epoch_ms() + fid, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, h, b"\xff\xd8\xff\xd9")


@pytest.mark.asyncio
async def test_seatbox_focus_syncs_cursor_and_window_preventing_false_input_guard_conflict():
    server = SeatboxMCPServer()
    client = _RecordingWarpClient()
    server._rt.client = client  # type: ignore[assignment]
    server.client = client  # type: ignore[assignment]
    server.executor.client = client  # type: ignore[assignment]
    server.executor.settings.press_ms = 0
    server._ensure_started = AsyncMock()
    server._last_hash = "old_hash"
    await server._rt.sync_cursor()
    server.guard.mark_synthetic_window("0xEDITOR")

    focus_res = await server._call_tool("seatbox_focus", {"window_class": "discord"})
    focus_payload = json.loads(focus_res["content"][0]["text"])
    assert focus_payload["ok"] is True
    assert focus_payload["cursor"] == [485, 788]
    assert focus_payload["active_window"]["address"] == "0xDISCORD"
    assert server._last_hash == ""
    assert server.guard.expected_cursor == (485, 788)
    assert server.guard.expected_window_addr == "0xDISCORD"

    batch_res = await server._call_tool("seatbox_batch", {
        "actions": [{"type": "hotkey", "keys": ["ctrl", "k"]}],
        "snapshot_after": False,
    })
    batch_payload = json.loads(batch_res["content"][0]["text"])
    assert batch_payload["ok"] is True
    assert not batch_payload.get("interrupted")
    assert ("mods", MOD_CTRL) in client.events
    assert ("key", 37, True) in client.events  # 'k'


@pytest.mark.asyncio
async def test_batch_focus_window_then_hotkey_does_not_trip_input_guard():
    client = _RecordingWarpClient()
    guard = InputGuard()
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(press_ms=0))
    ex.cursor_x, ex.cursor_y = client.hypr.pos
    guard.mark_synthetic_cursor(*client.hypr.pos)
    ex._synced_cursor = True
    guard.mark_synthetic_window("0xEDITOR")

    res = await ex.execute_batch([
        {"type": "focus_window", "window_class": "discord"},
        {"type": "hotkey", "keys": ["ctrl", "k"]},
    ])
    assert res["ok"] is True, f"unexpected batch failure: {res}"
    assert res["completed_prefix"] == 2
    assert guard.expected_cursor == (485, 788)
    assert guard.expected_window_addr == "0xDISCORD"
    assert ("mods", MOD_CTRL) in client.events
    assert ("key", 37, True) in client.events


@pytest.mark.asyncio
async def test_batch_switch_workspace_syncs_cursor_and_window():
    client = _RecordingWarpClient()
    guard = InputGuard()
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(press_ms=0))
    ex.cursor_x, ex.cursor_y = client.hypr.pos
    guard.mark_synthetic_cursor(*client.hypr.pos)
    ex._synced_cursor = True

    res = await ex.execute_batch([
        {"type": "switch_workspace", "workspace": "2"},
        {"type": "press", "key": "enter"},
    ])
    assert res["ok"] is True, f"unexpected batch failure: {res}"
    assert guard.expected_cursor == (960, 540)
    assert guard.expected_window_addr == "0xWS2"
    assert ("key", 28, True) in client.events


@pytest.mark.asyncio
async def test_snapshot_reports_live_os_cursor_without_masking_human_drift():
    server = SeatboxMCPServer()
    client = _RecordingWarpClient()
    server._rt.client = client  # type: ignore[assignment]
    server.client = client  # type: ignore[assignment]
    server.executor.client = client  # type: ignore[assignment]
    server._ensure_started = AsyncMock()
    server._capture = AsyncMock(return_value=_frame(1, "h1"))

    # Expected synthetic cursor is at (100, 100), while human moved OS cursor to (1702, 920)
    server.executor.cursor_x, server.executor.cursor_y = 100, 100
    server.guard.mark_synthetic_cursor(100, 100)
    server.executor._synced_cursor = True

    snap = await server._call_tool("seatbox_snapshot", {})
    meta = json.loads(snap["content"][0]["text"])
    assert meta["cursor"] == [1702, 920]
    # Snapshot must NOT silently clear human pointer drift from InputGuard
    assert server.guard.expected_cursor == (100, 100)


@pytest.mark.asyncio
async def test_resume_after_takeover_also_syncs_active_window():
    rt = build_runtime()
    client = _RecordingWarpClient()
    rt.client = client  # type: ignore[assignment]
    rt.executor.client = client  # type: ignore[assignment]
    rt.executor.settings.press_ms = 0

    rt.guard.mark_synthetic_cursor(1702, 920)
    rt.guard.mark_synthetic_window("0xOLD")
    # External focus change to 0xEDITOR triggers takeover
    with pytest.raises(UserInputConflict, match="focus"):
        await rt.executor.execute({"type": "press", "key": "enter"})
    assert rt.guard.takeover_active is True

    fresh = _frame(2, "h2")
    fresh.generation = rt.fence.generation
    obs = rt.observations.record(fresh, window=client.hypr.active_window())
    resumed = rt.resume_after_takeover(obs.observation_id)
    assert resumed["ok"] is True
    assert rt.guard.expected_window_addr == "0xEDITOR"

    # Subsequent action on the resumed window must succeed
    out = await rt.executor.execute({"type": "press", "key": "enter"})
    assert out["ok"] is True


@pytest.mark.asyncio
async def test_hotkey_and_press_accept_keys_list_string_symbolic_and_minus():
    client = _RecordingWarpClient()
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), settings=ExecutorSettings(press_ms=0))

    r1 = await ex.execute({"type": "hotkey", "keys": ["ctrl", "k"]})
    assert r1["ok"] is True
    assert ("mods", MOD_CTRL) in client.events and ("key", 37, True) in client.events

    client.events.clear()
    r2 = await ex.execute({"type": "hotkey", "name": "copy"})
    assert r2["ok"] is True
    assert ("mods", MOD_CTRL) in client.events and ("key", 46, True) in client.events  # 'c'

    client.events.clear()
    r3 = await ex.execute({"type": "press", "keys": ["ctrl", "shift", "t"]})
    assert r3["ok"] is True
    assert ("mods", MOD_CTRL | MOD_SHIFT) in client.events and ("key", 20, True) in client.events

    client.events.clear()
    r4 = await ex.execute({"type": "hotkey", "keys": ["ctrl", "-"]})
    assert r4["ok"] is True
    assert ("mods", MOD_CTRL) in client.events and ("key", 12, True) in client.events  # '-'


@pytest.mark.asyncio
async def test_hotkey_and_press_reject_empty_spec_instead_of_silent_ok():
    client = _RecordingWarpClient()
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), settings=ExecutorSettings(press_ms=0))

    for bad_cmd in (
        {"type": "hotkey"},
        {"type": "hotkey", "keys": []},
        {"type": "hotkey", "key": "   "},
        {"type": "press"},
        {"type": "press", "key": ""},
        {"type": "press", "keys": []},
    ):
        client.events.clear()
        res = await ex.execute(bad_cmd)
        assert res["ok"] is False, f"expected failure for {bad_cmd}, got {res}"
        assert res["status"] == "failed"
        assert client.events == []

    with pytest.raises(ValueError):
        await ex.press_chord("")
    with pytest.raises(ValueError):
        await ex.press_chord([])
