"""Tests for T0011: Human-in-the-loop Baton Pass across BatonController, MCP, and HTTP/WS."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from skydive.baton import BatonState
from skydive.mcp_server import TOOLS, SkydiveMCPServer
from skydive.server import create_app
from skydive.timing import FrameMeta, epoch_ms, monotonic_ms


def _frame(fid: int, gen: int) -> FrameMeta:
    return FrameMeta(fid, gen, epoch_ms() + fid, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, f"h{fid}", b"\xff\xd8\xff\xd9")


@pytest.mark.asyncio
async def test_mcp_baton_pause_blocks_mutations_rejects_prehold_obs_and_resumes_cleanly():
    tool_names = {t["name"] for t in TOOLS}
    assert "skydive_baton_pause" in tool_names
    assert "skydive_baton_resume" in tool_names

    srv = SkydiveMCPServer()
    srv._ensure_started = AsyncMock()
    srv.client.hypr = type("_H", (), {"available": False})()  # type: ignore[assignment]
    srv.client.capture = AsyncMock(return_value=_frame(1, gen=1))  # type: ignore[method-assign]
    srv.executor.release_all = AsyncMock(return_value={"buttons_released": 1, "keys_released": 1, "errors": 0})  # type: ignore[method-assign]

    # Capture a pre-hold observation
    snap_pre = await srv._call_tool("skydive_snapshot", {})
    pre_obs = json.loads(snap_pre["content"][0]["text"])["observation_id"]

    # Pause for 2FA -> releases inputs, advances fence, locks out mutations
    gen_before = srv.fence.generation
    p_res = await srv._call_tool("skydive_baton_pause", {"reason": "2fa", "note": "Enter SMS code"})
    p_data = json.loads(p_res["content"][0]["text"])
    assert p_data["ok"] is True
    assert p_data["state"] == BatonState.HUMAN_HOLD.value
    assert p_data["baton_reason"] == "2fa"
    assert srv.fence.generation == gen_before + 1
    assert srv.executor.release_all.await_count == 1

    # Negative 1: skydive_batch & skydive_set_value blocked during HUMAN_HOLD with 0 side effects
    b_blocked = await srv._call_tool("skydive_batch", {
        "actions": [{"type": "vfs", "op": "write", "path": "nope.txt", "content": "x"}],
        "snapshot_after": False,
    })
    b_data = json.loads(b_blocked["content"][0]["text"])
    assert b_data["ok"] is False and b_data["status"] == "blocked"
    assert "human_baton_hold" in b_data["error"]
    assert srv.vfs.list() == []

    sv_blocked = await srv._call_tool("skydive_set_value", {"value": "abc"})
    sv_data = json.loads(sv_blocked["content"][0]["text"])
    assert sv_data["ok"] is False and sv_data["status"] == "blocked"

    # Negative 2: resuming with pre-hold observation_id MUST be rejected!
    bad_resume = await srv._call_tool("skydive_baton_resume", {"observation_id": pre_obs})
    bad_data = json.loads(bad_resume["content"][0]["text"])
    assert bad_data["ok"] is False and bad_data["status"] == "blocked"
    assert srv._rt.baton.state == BatonState.HUMAN_HOLD

    # Human completes 2FA -> fresh snapshot -> skydive_baton_resume succeeds!
    srv.client.capture = AsyncMock(return_value=_frame(2, gen=srv.fence.generation))  # type: ignore[method-assign]
    snap_post = await srv._call_tool("skydive_snapshot", {})
    post_obs = json.loads(snap_post["content"][0]["text"])["observation_id"]

    ok_resume = await srv._call_tool("skydive_baton_resume", {"observation_id": post_obs})
    ok_data = json.loads(ok_resume["content"][0]["text"])
    assert ok_data["ok"] is True and ok_data["state"] == BatonState.ACTIVE_AGENT.value

    # Agent mutations work again cleanly!
    b_ok = await srv._call_tool("skydive_batch", {
        "observation_id": post_obs,
        "actions": [{"type": "vfs", "op": "write", "path": "after.txt", "content": "ok"}],
        "snapshot_after": False,
    })
    assert json.loads(b_ok["content"][0]["text"])["ok"] is True
    assert [f["path"] for f in srv.vfs.list()] == ["after.txt"]


def test_http_and_ws_baton_pause_blocks_until_fresh_resume(monkeypatch):
    monkeypatch.setattr("skydive.native_client.NativeWaylandClient.start", AsyncMock(return_value={"ok": True, "w": 1920, "h": 1080}))
    monkeypatch.setattr("skydive.native_client.NativeWaylandClient.close", AsyncMock())
    gen_box = {"gen": 1}

    async def fake_cap(self, frame_id, generation, **_kw):
        return _frame(frame_id, generation)

    monkeypatch.setattr("skydive.native_client.NativeWaylandClient.capture", fake_cap)
    monkeypatch.setattr("skydive.hypr_ipc.HyprIPC.available", property(lambda _self: False))

    app = create_app(enable_ring=False)
    with TestClient(app) as tc:
        r_pre = tc.get("/frame.jpg")
        pre_obs = r_pre.headers["X-Observation-Id"]

        rp = tc.post("/baton/pause", json={"reason": "captcha", "note": "Solve Cloudflare"})
        assert rp.status_code == 200 and rp.json()["state"] == "HUMAN_HOLD"
        assert tc.get("/baton/status").json()["hold_active"] is True

        # HTTP /batch blocked during hold
        rb = tc.post("/batch", json={"actions": [{"type": "sleep", "ms": 1}], "snapshot_after": False})
        assert rb.json()["ok"] is False and rb.json()["status"] == "blocked"

        # WS action blocked during hold
        with tc.websocket_connect("/ws") as ws:
            ws.send_json({"op": "action", "command": {"type": "sleep", "ms": 1}})
            wres = ws.receive_json()["result"]
            assert wres["ok"] is False and wres["status"] == "blocked"

        # Stale pre-hold observation rejected
        assert tc.post("/baton/resume", json={"observation_id": pre_obs}).json()["ok"] is False

        # Fresh frame -> resume succeeds
        r_post = tc.get("/frame.jpg")
        post_obs = r_post.headers["X-Observation-Id"]
        assert tc.post("/baton/resume", json={"observation_id": post_obs}).json()["ok"] is True
        assert tc.get("/baton/status").json()["hold_active"] is False
