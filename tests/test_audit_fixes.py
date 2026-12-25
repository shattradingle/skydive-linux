"""Regression tests for the 2026-12-24 audit fixes across MCP, runtime, executor, agent, AX, pointing, server, and CLI."""
from __future__ import annotations

import argparse
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from skydive.agent import AgentConfig, SkydiveAgent
from skydive.ax_tree import AXTreeDiffer
from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import InputGuard, QuietPeriods, UserInputConflict
from skydive.mcp_server import TOOLS, SkydiveMCPServer
from skydive.native_client import NativeWaylandClient
from skydive.pointing import locate_target_checked
from skydive.runtime import DesktopSessionOwner, build_runtime
from skydive.server import create_app
from skydive.timing import FrameMeta, FrameSubmissionFence, ObservationRegistry, monotonic_ms


def _frame(fid: int = 1, gen: int = 1, src_w: int = 1920, src_h: int = 1080) -> FrameMeta:
    return FrameMeta(
        fid, gen, 1000 + fid * 10, monotonic_ms(), 1280, 720, src_w, src_h, 1.0, 1.0, f"h{fid}", b"\xff\xd8\xff\xd9"
    )


def test_agent_config_rejects_live_text_streaming():
    with pytest.raises(ValueError, match="live_text_streaming"):
        AgentConfig(live_text_streaming=True)


@pytest.mark.asyncio
async def test_agent_require_verified_and_redacted_events():
    def respond(_req):
        content = '{"type":"text","text":"super-secret-value"}\n{"type":"finish","reason":"done"}\n'
        ev = json.dumps({"choices": [{"delta": {"content": content}}]})
        return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

    class _MockClient:
        width = 1920
        height = 1080

        class _Hypr:
            available = False

        hypr = _Hypr()

        async def key(self, *_a):
            pass

        async def modifiers(self, *_a):
            pass

        def clipboard_get(self):
            return None

        def clipboard_set(self, _t):
            return True

    events: list[dict] = []
    agent = SkydiveAgent(
        config=AgentConfig(max_turns=1, require_verified=True),
        exec_settings=ExecutorSettings(press_ms=0, text_event_ms=0, clipboard_restore_delay_ms=0),
    )
    agent.client = _MockClient()  # type: ignore[assignment]
    agent.executor.client = _MockClient()  # type: ignore[assignment]
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    agent.capture_frame = AsyncMock(return_value=_frame())  # type: ignore[method-assign]

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("skydive.agent.httpx.AsyncClient", return_value=client):
        res = await agent.run("type secret", on_event=events.append)

    assert res["ok"] is False
    assert res["finished"] is False
    assert res["status"] == "unverified"
    assert events and "super-secret-value" not in json.dumps(events)


@pytest.mark.asyncio
async def test_mcp_resume_tool_and_batch_emits_fresh_observation_id():
    tool_names = {t["name"] for t in TOOLS}
    assert "skydive_resume" in tool_names

    server = SkydiveMCPServer()
    server._ensure_started = AsyncMock()
    server.client.capture = AsyncMock(return_value=_frame(1, gen=1))
    server.client.hypr = SimpleNamespace(available=True, cursor_pos=lambda: (400, 400), active_window=lambda: {"address": "0x1", "class": "app", "title": "t", "at": [0, 0], "size": [100, 100]})  # type: ignore[assignment]

    # Simulate mouse takeover
    server.guard.mark_synthetic_cursor(100, 100)
    with pytest.raises(UserInputConflict):
        server.guard.check_or_raise((400, 400), kind="click")
    assert server.guard.takeover_active is True

    # Unknown observation rejected
    bad = await server._call_tool("skydive_resume", {"observation_id": "obs_missing"})
    assert json.loads(bad["content"][0]["text"])["ok"] is False
    assert server.guard.takeover_active is True

    # Fresh snapshot -> skydive_resume clears takeover
    snap = await server._call_tool("skydive_snapshot", {})
    obs_id = json.loads(snap["content"][0]["text"])["observation_id"]
    ok_res = await server._call_tool("skydive_resume", {"observation_id": obs_id})
    ok_payload = json.loads(ok_res["content"][0]["text"])
    assert ok_payload["ok"] is True
    assert ok_payload["takeover_active"] is False

    # skydive_batch with snapshot_after=True returns a fresh observation_id
    server.client.capture = AsyncMock(return_value=_frame(2, gen=1))
    b_res = await server._call_tool("skydive_batch", {
        "actions": [{"type": "vfs", "op": "list"}],
        "snapshot_after": True,
    })
    b_payload = json.loads(b_res["content"][0]["text"])
    assert b_payload["frame"]["observation_id"].startswith("obs_")


@pytest.mark.asyncio
async def test_mcp_and_agent_acquire_and_release_desktop_owner_lock(tmp_path):
    lock_path = tmp_path / "skydive.lock"
    blocker = DesktopSessionOwner(lock_path=lock_path)
    assert blocker.try_acquire("other-proc") is True

    rt = build_runtime(lock_path=lock_path)
    agent = SkydiveAgent(config=AgentConfig(max_turns=1), runtime=None)
    agent._rt.owner = DesktopSessionOwner(lock_path=lock_path)
    with pytest.raises(RuntimeError, match="desktop_owner_busy"):
        await agent.start()

    blocker.release()
    rt.acquire_owner("me")
    assert rt.owner.held is True
    rt.release_owner()
    assert rt.owner.held is False


def test_observation_registry_checks_ax_revision_title_and_window_appearance():
    fence = FrameSubmissionFence()
    reg = ObservationRegistry(fence=fence)
    obs_no_win = reg.record(_frame(1, gen=1), window=None, ax_revision=3)

    ok, err = reg.validate(
        obs_no_win.observation_id,
        current_window={"address": "0xNEW", "class": "popup", "title": "Alert"},
    )
    assert ok is False and "window_appeared" in err

    ok_ax, err_ax = reg.validate(obs_no_win.observation_id, current_ax_revision=4)
    assert ok_ax is False and "ax_revision_changed" in err_ax

    obs_win = reg.record(
        _frame(2, gen=1),
        window={"address": "0xA", "class": "app", "title": "Old Title", "at": [0, 0], "size": [100, 100]},
        ax_revision=5,
    )
    ok_t, err_t = reg.validate(
        obs_win.observation_id,
        current_window={"address": "0xA", "class": "app", "title": "New Title", "at": [0, 0], "size": [100, 100]},
        require_title=True,
    )
    assert ok_t is False and "window_title_changed" in err_t


@pytest.mark.asyncio
async def test_window_closed_predicate_rejects_focus_steal_when_window_still_exists():
    class _HyprWithPopup:
        available = True

        def __init__(self) -> None:
            self.target_alive = True

        def active_window(self):
            # Focus was stolen by a popup 0xPOP while 0xORIG is still open!
            return {"address": "0xPOP", "class": "popup", "title": "Popup"}

        def find_window(self, address=None, **_kw):
            if address == "0xORIG" and self.target_alive:
                return {"address": "0xORIG", "class": "orig", "title": "Dialog"}
            return None

    client = SimpleNamespace(width=1920, height=1080, hypr=_HyprWithPopup())
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False))

    # Window 0xORIG still exists even though active_window is 0xPOP -> MUST be False!
    assert ex._eval_predicate("window_closed", {}, prev_window_addr="0xORIG") is False
    client.hypr.target_alive = False
    assert ex._eval_predicate("window_closed", {}, prev_window_addr="0xORIG") is True


@pytest.mark.asyncio
async def test_geometry_guard_blocks_click_and_move_on_unmapped_transform():
    rt = build_runtime()
    rt.client._apply_geometry_header({"out_w": 1920, "out_h": 1080, "scale": 1, "transform": 99, "geom_seq": 2})
    for cmd in ({"type": "move", "x": 100, "y": 100}, {"type": "click", "x": 100, "y": 100}, {"type": "drag", "from": [0, 0], "to": [10, 10]}):
        res = await rt.executor.execute(cmd)
        assert res["ok"] is False
        assert res["status"] == "unsupported"
        assert "transform" in res["error"]


@pytest.mark.asyncio
async def test_pointing_corroboration_requires_independent_signal():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        text = body["messages"][0]["content"][1]["text"]
        if "Confirm whether" in text:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"found"}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"found","bbox_2d":[100,100,200,200]}'}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # Same model/url/image -> MUST NOT falsely report corroborated=True
        same = await locate_target_checked(b"imgA", "Save", corroborate=True, client=client)
        assert same.status == "found"
        assert same.corroborated is False
        assert same.reason == "no_independent_corroborator"

        # Independent model/image -> corroborates genuinely
        indep = await locate_target_checked(
            b"imgA",
            "Save",
            corroborate=True,
            corroborate_model="other-model",
            corroborate_jpeg=b"imgB",
            client=client,
        )
        assert indep.status == "found"
        assert indep.corroborated is True


def test_ax_tree_truncation_flag_and_exact_match_priority_with_element_id(monkeypatch):
    ax = AXTreeDiffer(max_nodes=2)
    out = ax.ingest_nodes([
        {"native_key": "k1", "role": "entry", "name": "a"},
        {"native_key": "k2", "role": "entry", "name": "b"},
        {"native_key": "k3", "role": "entry", "name": "c"},
    ])
    assert out["truncated"] is True

    # Live read_editable_value honors element_id and ranks exact name over substring!
    class _FakeState:
        def __init__(self, nicks):
            self._nicks = nicks

        def get_states(self):
            return [SimpleNamespace(value_nick=n) for n in self._nicks]

    class _FakeText:
        def __init__(self, val):
            self._val = val

        def get_character_count(self):
            return len(self._val)

        def get_text(self, start, end):
            return self._val[start:end]

    class _FakeAcc:
        def __init__(self, role, name, val="", children=(), states=("editable",)):
            self._role = role
            self._name = name
            self._val = val
            self._children = list(children)
            self._states = states

        def get_role_name(self):
            return self._role

        def get_name(self):
            return self._name

        def get_state_set(self):
            return _FakeState(self._states)

        def get_component_iface(self):
            return None

        def get_text_iface(self):
            return _FakeText(self._val) if self._role == "entry" else None

        def get_child_count(self):
            return len(self._children)

        def get_child_at_index(self, i):
            return self._children[i]

    child0 = _FakeAcc("entry", "Search query extra", "wrong-sub")
    child1 = _FakeAcc("entry", "Search", "exact-val")
    app = _FakeAcc("application", "demo", children=(child0, child1), states=())
    desktop = _FakeAcc("desktop", "d", children=(app,), states=())

    fake_atspi = SimpleNamespace(
        get_desktop=lambda _i: desktop,
        CoordType=SimpleNamespace(SCREEN=0),
        Text=SimpleNamespace(get_text=lambda ti, s, e: ti.get_text(s, e)),
    )
    monkeypatch.setattr("skydive.ax_tree._load_atspi", lambda: (fake_atspi, ""))

    ax2 = AXTreeDiffer()
    snap = ax2.snapshot_atspi(disable_diff=True)
    assert snap["truncated"] is False

    rb_exact = ax2.read_editable_value(target_name="Search", require_focused=False)
    assert rb_exact.status == "ok" and rb_exact.value == "exact-val"

    # element_id targeting the substring node returns THAT exact node
    sub_node = next(n for n in ax2.all_nodes() if n.name == "Search query extra")
    rb_id = ax2.read_editable_value(element_id=sub_node.elem_id, require_focused=False)
    assert rb_id.status == "ok" and rb_id.value == "wrong-sub"


def test_http_resume_and_ws_vfs_isolation_without_global_swap(monkeypatch):
    monkeypatch.setattr("skydive.native_client.NativeWaylandClient.start", AsyncMock(return_value={"ok": True, "w": 1920, "h": 1080}))
    monkeypatch.setattr("skydive.native_client.NativeWaylandClient.close", AsyncMock())
    monkeypatch.setattr("skydive.native_client.NativeWaylandClient.capture", AsyncMock(return_value=_frame(1, gen=1)))

    app = create_app(enable_ring=False)
    with TestClient(app) as tc:
        r_frame = tc.get("/frame.jpg")
        obs_id = r_frame.headers["X-Observation-Id"]
        r_res = tc.post("/resume", json={"observation_id": obs_id})
        assert r_res.status_code == 200 and r_res.json()["ok"] is True

        with tc.websocket_connect("/ws") as ws1:
            ws1.send_json({"op": "action", "command": {"type": "vfs", "op": "write", "path": "a.txt", "content": "1"}})
            assert ws1.receive_json()["result"]["ok"] is True
            ws1.send_json({"op": "resume", "observation_id": obs_id})
            assert ws1.receive_json()["result"]["ok"] is True

        with tc.websocket_connect("/ws") as ws2:
            ws2.send_json({"op": "action", "command": {"type": "vfs", "op": "list"}})
            assert ws2.receive_json()["result"]["files"] == []


@pytest.mark.asyncio
async def test_cli_win_act_exits_nonzero_on_failure(monkeypatch):
    from skydive.cli import cmd_win

    class _FakeWC:
        async def act(self, *_a, **_kw):
            return {"ok": False, "status": "blocked", "error": "focus_lost"}

        async def close(self):
            pass

    monkeypatch.setattr("skydive.cli.WindowController", _FakeWC)
    args = argparse.Namespace(
        win_cmd="act", target="win", actions='[{"type":"click","x":500,"y":500}]',
        coord_space="normalized", dry_run=False, no_guard=False, no_fit=False,
        no_focus=False, restore_focus=False,
    )
    with pytest.raises(SystemExit) as exc:
        await cmd_win(args)
    assert exc.value.code == 1


@pytest.mark.asyncio
async def test_mcp_subtask_handles_unreachable_endpoint_cleanly():
    server = SkydiveMCPServer()
    server._ensure_started = AsyncMock()
    with patch("skydive.mcp_server.SkydiveAgent.run", AsyncMock(side_effect=httpx.ConnectError("refused"))):
        res = await server._call_tool("skydive_run_subtask", {"goal": "test"})
    payload = json.loads(res["content"][0]["text"])
    assert payload["ok"] is False
    assert payload["status"] == "unavailable"


def test_executor_clipboard_restore_delay_default_safe():
    assert ExecutorSettings().clipboard_restore_delay_ms >= 100.0


@pytest.mark.asyncio
async def test_native_client_select_output_validates_and_sends():
    c = NativeWaylandClient()
    with pytest.raises(ValueError, match="invalid output"):
        await c.select_output("bad name")
    c._cmd = AsyncMock(return_value={"ok": True, "w": 2560, "h": 1440, "scale": 1, "transform": 0, "output": "DP-1", "geom_seq": 4})  # type: ignore[method-assign]
    out = await c.select_output("DP-1")
    c._cmd.assert_awaited_once_with("OUTPUT DP-1")
    assert out["output"] == "DP-1"
    assert (c.width, c.height) == (2560, 1440)
