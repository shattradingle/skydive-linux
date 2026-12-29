"""Regression tests for hardening, safety, state isolation, and native validation."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from seatbox.doctor import run_doctor
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard, UserInputConflict
from seatbox.mcp_server import SeatboxMCPServer
from seatbox.native_client import DEFAULT_WL_BIN
from seatbox.server import create_app
from seatbox.streaming_parser import StreamingCommandParser
from seatbox.timing import FrameMeta, FrameSubmissionFence, monotonic_ms
from seatbox.window_control import WindowControlError, plan_window_actions


class _RecordingClient:
    width = 1920
    height = 1080

    class _Hypr:
        available = False

    hypr = _Hypr()

    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.fail_on_key_down: int | None = None

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append(("move_abs", x, y))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", name, down))

    async def key(self, code: int, down: bool) -> None:
        if down and self.fail_on_key_down == code:
            raise RuntimeError("boom")
        self.events.append(("key", code, down))

    async def modifiers(self, dep: int, *_args: int) -> None:
        self.events.append(("mods", dep))

    def clipboard_get(self) -> str | None:
        return None

    def clipboard_set(self, _text: str) -> bool:
        return False


def _frame(fid: int = 1, h: str = "aaa") -> FrameMeta:
    return FrameMeta(fid, 1, 1000, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, h, b"\xff\xd8\xff\xd9")


@pytest.mark.asyncio
async def test_drag_releases_button_when_cancelled():
    client = _RecordingClient()
    guard = InputGuard(enabled=False)
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(press_ms=1))
    task = asyncio.create_task(ex.execute({"type": "drag", "from": [100, 100], "to": [500, 500], "speed": "deliberate"}))
    while ("button", "left", True) not in client.events:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.events[-1] == ("button", "left", False)
    assert not guard.held_buttons


@pytest.mark.asyncio
async def test_press_chord_releases_mods_and_key_when_cancelled():
    client = _RecordingClient()
    guard = InputGuard(enabled=False)
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(press_ms=100))
    task = asyncio.create_task(ex.execute({"type": "press", "key": "ctrl+t"}))
    while ("key", 20, True) not in client.events:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ("mods", 0) in client.events
    assert ("key", 29, False) in client.events
    assert ("key", 20, False) in client.events
    assert not guard.held_keys and guard.held_mods == 0


@pytest.mark.asyncio
async def test_type_text_releases_shift_on_key_error():
    client = _RecordingClient()
    client.fail_on_key_down = 30  # 'A'
    guard = InputGuard(enabled=False)
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(text_event_ms=0))
    with pytest.raises(RuntimeError, match="boom"):
        await ex.type_text("A", instant_paste=False)
    assert client.events[-1] == ("mods", 0)
    assert guard.held_mods == 0 and not guard.held_keys


@pytest.mark.asyncio
async def test_release_all_continues_on_error_and_reports_count():
    guard = InputGuard()
    guard.held_buttons = {"left", "right"}
    guard.held_keys = {29}
    seen: list[str] = []

    async def rel_btn(b: str) -> None:
        seen.append(f"btn:{b}")
        if b == "left":
            raise OSError("gone")

    async def rel_key(k: int) -> None:
        seen.append(f"key:{k}")

    async def clr_mods() -> None:
        raise RuntimeError("mods failed")

    res = await guard.release_all(rel_btn, rel_key, clr_mods)
    assert res["buttons_released"] == 2
    assert res["keys_released"] == 1
    assert res["errors"] == 2
    assert "btn:right" in seen and "key:29" in seen


@pytest.mark.asyncio
async def test_mcp_batch_does_not_mutate_default_settings():
    server = SeatboxMCPServer()
    server._ensure_started = AsyncMock()
    server.executor.execute = AsyncMock(return_value={"ok": True})
    assert server.executor.settings.coord_space == "normalized"
    assert server.executor.settings.cursor_speed == "fast"
    await server._call_tool("seatbox_batch", {
        "actions": [{"type": "click", "x": 10, "y": 10}],
        "coord_space": "screen",
        "cursor_speed": "deliberate",
        "snapshot_after": False,
    })
    assert server.executor.settings.coord_space == "normalized"
    assert server.executor.settings.cursor_speed == "fast"
    call_kwargs = server.executor.execute.await_args.kwargs
    assert call_kwargs == {"coord_space": "screen", "cursor_speed": "deliberate"}


@pytest.mark.asyncio
async def test_mcp_batch_handles_user_input_conflict_cleanly():
    server = SeatboxMCPServer()
    server._ensure_started = AsyncMock()
    server.executor.execute = AsyncMock(side_effect=[{"ok": True}, UserInputConflict("pointer moved")])
    res = await server._call_tool("seatbox_batch", {
        "actions": [{"type": "move", "x": 50, "y": 50}, {"type": "click"}, {"type": "press", "key": "a"}],
        "snapshot_after": False,
    })
    payload = json.loads(res["content"][0]["text"])
    assert payload["interrupted"] is True
    assert len(payload["results"]) == 2
    assert payload["results"][0]["ok"] is True
    assert payload["results"][1]["interrupted"] is True


@pytest.mark.parametrize("crop,space", [
    ([0, 0, 0, 100], "normalized"),
    ([900, 0, 200, 100], "normalized"),
    ([-1, 0, 100, 100], "normalized"),
    ([0, 0, float("nan"), 100], "normalized"),
    ([1920, 0, 10, 10], "screen"),
    ([10, 10, -5, 50], "screen"),
    ([10, 10, 50], "normalized"),
])
def test_mcp_resolve_crop_rejects_invalid_bounds(crop, space):
    server = SeatboxMCPServer()
    with pytest.raises(ValueError):
        server._resolve_crop(crop, space)


@pytest.mark.asyncio
async def test_mcp_last_hash_tracks_scale_and_quality():
    server = SeatboxMCPServer()
    server._ensure_started = AsyncMock()
    server.client.capture = AsyncMock(return_value=_frame(1, "h1"))
    server._settle_capture = AsyncMock(return_value=_frame(2, "h2"))
    server.executor.execute = AsyncMock(return_value={"ok": True})

    # Non-default quality invalidates settle comparison against default batch capture.
    await server._call_tool("seatbox_snapshot", {"scale": 0.6667, "quality": 50})
    await server._call_tool("seatbox_batch", {"actions": [{"type": "click"}]})
    assert server._settle_capture.await_args.args[0] == ""

    # Default scale+quality preserves settle comparison.
    await server._call_tool("seatbox_snapshot", {"scale": 0.6667, "quality": 82})
    await server._call_tool("seatbox_batch", {"actions": [{"type": "click"}]})
    assert server._settle_capture.await_args.args[0] == "h1"


@pytest.mark.integration
def test_http_daemon_ws_invalid_json_and_non_mutating_batch():
    app = create_app(enable_ring=False)
    with TestClient(app) as tc:
        res = tc.post("/batch", json={"actions": [], "coord_space": "screen", "snapshot_after": False})
        assert res.status_code == 200 and res.json()["ok"] is True
        with tc.websocket_connect("/ws") as ws:
            ws.send_text("{bad json")
            err = ws.receive_json()
            assert err["op"] == "error" and "invalid_json" in err["error"]
            ws.send_json({"op": "timing"})
            ok = ws.receive_json()
            assert ok["op"] == "telemetry.frame"


def test_window_plan_guards_drag_from_to_lists_and_middle_click():
    win = {"address": "0x1", "class": "app", "at": [100, 50], "size": [1001, 501]}
    plan = plan_window_actions(win, [
        {"type": "drag", "from": [0, 0], "to": [1000, 1000]},
        {"type": "middle_click", "x": 500, "y": 500},
    ])
    assert plan[0]["from"] == [100, 50] and plan[0]["to"] == [1100, 550] and plan[0]["coord_space"] == "screen"
    assert plan[1]["x"] == 600 and plan[1]["y"] == 300 and plan[1]["coord_space"] == "screen"

    with pytest.raises(WindowControlError, match="target_guard refused"):
        plan_window_actions(win, [{"type": "drag", "from": [10, 10], "to": [500, 500], "coord_space": "screen"}])
    with pytest.raises(WindowControlError, match="drag requires"):
        plan_window_actions(win, [{"type": "drag", "to": [500, 500]}])


def test_streaming_parser_ignores_nested_type_text():
    p = StreamingCommandParser(enable_live_text_deltas=True)
    stream = '{"type":"vfs","meta":{"type":"text","text":"nope"},"path":"a"}'
    updates = []
    for i in range(0, len(stream), 4):
        updates.extend(p.feed(stream[i : i + 4]))
    assert not any(u.op == "delta" for u in updates)
    ready = [u.command for u in updates if u.op == "ready"]
    assert len(ready) == 1 and ready[0]["type"] == "vfs"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_native_daemon_rejects_malformed_commands_and_handles_huge_region():
    proc = await asyncio.create_subprocess_exec(
        str(DEFAULT_WL_BIN),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=16 * 1024 * 1024,
    )
    try:
        assert proc.stdin and proc.stdout
        cases = [
            ("BTN foo 1", False, "btn_failed"),
            ("BTN left 9", False, "btn_failed"),
            ("CAP nope", False, "bad_cap_args"),
            ("CAP_REGION 10 20", False, "bad_cap_region_args"),
            ("CAP_REGION 10 10 2147483647 2147483647 75 -1 -1 0", True, None),
            ("QUIT", True, None),
        ]
        for line, expect_ok, expect_err in cases:
            proc.stdin.write((line + "\n").encode())
            await proc.stdin.drain()
            hdr = json.loads((await proc.stdout.readline()).decode())
            assert hdr["ok"] is expect_ok, (line, hdr)
            if expect_err:
                assert hdr["error"] == expect_err
            if expect_ok and "bytes" in hdr:
                data = await proc.stdout.readexactly(int(hdr["bytes"]))
                assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


@pytest.mark.asyncio
async def test_doctor_contract():
    rep = await run_doctor()
    assert rep["mode"] in {"full_control", "read_only", "unavailable"}
    assert rep["ok"] is (rep["mode"] == "full_control")
    assert "wayland" in rep and "hyprland_ipc" in rep and "clipboard" in rep


@pytest.mark.asyncio
async def test_agent_shared_runtime_does_not_restart_or_close_daemon():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from seatbox.agent import SeatboxAgent
    from seatbox.runtime import SeatboxRuntime

    client = SimpleNamespace(start=AsyncMock(), close=AsyncMock())
    executor = SimpleNamespace(release_all=AsyncMock(), policy=SimpleNamespace(allowed_api_hosts=None))
    sync_cursor = AsyncMock()
    rt = SimpleNamespace(
        client=client,
        timing=SimpleNamespace(),
        fence=SimpleNamespace(),
        guard=SimpleNamespace(),
        ax=SimpleNamespace(),
        vfs=SimpleNamespace(),
        executor=executor,
        sync_cursor=sync_cursor,
    )
    assert isinstance(rt, SimpleNamespace) and SeatboxRuntime is not None
    agent = SeatboxAgent(runtime=rt)  # type: ignore[arg-type]
    info = await agent.start()
    assert info["shared_runtime"] is True
    client.start.assert_not_awaited()
    sync_cursor.assert_awaited_once()
    await agent.close()
    executor.release_all.assert_awaited_once()
    client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_subtask_reuses_runtime_and_clears_last_hash(monkeypatch):
    from unittest.mock import AsyncMock

    from seatbox.mcp_server import SeatboxMCPServer

    srv = SeatboxMCPServer()
    srv._ensure_started = AsyncMock()
    srv._last_hash = "deadbeef"
    captured = {}

    class FakeAgent:
        def __init__(self, config=None, runtime=None, **_kwargs):
            captured["config"] = config
            captured["runtime"] = runtime

        run = AsyncMock(return_value={"ok": True, "finished": True, "reason": "done"})

    monkeypatch.setattr("seatbox.mcp_server.SeatboxAgent", FakeAgent)
    monkeypatch.setenv("SEATBOX_API_KEY", "k")
    monkeypatch.setenv("SEATBOX_API_BASE", "http://127.0.0.1:8795/v1")
    out = await srv._call_tool("seatbox_run_subtask", {"goal": "click ok"})
    assert json.loads(out["content"][0]["text"])["ok"] is True
    assert captured["runtime"] is srv._rt
    assert captured["config"].api_key == "k"
    assert srv._last_hash == ""
