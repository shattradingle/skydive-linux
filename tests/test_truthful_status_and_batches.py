"""PR 3 tests: shared validation, fail-fast batches, truthful status across MCP, HTTP, CLI, and agent."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from skydive.agent import AgentConfig, SkydiveAgent
from skydive.mcp_server import TOOLS, SkydiveMCPServer
from skydive.server import create_app
from skydive.timing import FrameMeta, monotonic_ms


class _DummyClient:
    width = 1920
    height = 1080

    class _Hypr:
        available = False

    hypr = _Hypr()

    def __init__(self) -> None:
        self.events: list[tuple] = []

    async def start(self):
        return {"ok": True, "w": 1920, "h": 1080}

    async def close(self):
        return None

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append(("move_abs", x, y))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", name, down))

    async def key(self, code: int, down: bool) -> None:
        self.events.append(("key", code, down))

    async def modifiers(self, dep: int, *_args: int) -> None:
        self.events.append(("mods", dep))

    def clipboard_get(self):
        return None

    def clipboard_set(self, _text: str):
        return False


def _frame(fid: int = 1, gen: int = 1) -> FrameMeta:
    return FrameMeta(fid, gen, 1000, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, f"h{fid}", b"\xff\xd8\xff\xd9")


@pytest.mark.asyncio
async def test_mcp_batch_preflight_blocks_unsupported_before_vfs_write():
    """Unsupported action followed by VFS write must fail preflight with zero side effects."""
    server = SkydiveMCPServer()
    server._ensure_started = AsyncMock()
    res = await server._call_tool("skydive_batch", {
        "actions": [
            {"type": "totally_unsupported_action"},
            {"type": "vfs", "op": "write", "path": "should_not_exist.txt", "content": "bad"},
        ],
        "snapshot_after": False,
    })
    payload = json.loads(res["content"][0]["text"])
    assert payload["ok"] is False
    assert payload["status"] == "failed"
    assert payload["failed_step"] == 0
    assert payload["completed_prefix"] == 0
    assert payload["skipped_suffix"] == 2
    assert payload["rolled_back"] is False
    assert server.vfs.list() == []


@pytest.mark.asyncio
async def test_mcp_batch_runtime_failure_stops_dependent_action_and_reports_prefix_suffix():
    """Step 0 succeeds, step 1 fails at runtime -> step 2 must NOT run, rolled_back=False."""
    server = SkydiveMCPServer()
    server._ensure_started = AsyncMock()
    server.executor.client = _DummyClient()  # type: ignore[assignment]
    res = await server._call_tool("skydive_batch", {
        "actions": [
            {"type": "vfs", "op": "write", "path": "step0.txt", "content": "ok"},
            {"type": "text", "text": "café 東京"},  # fails because DummyClient has no clipboard
            {"type": "vfs", "op": "write", "path": "step2.txt", "content": "must_not_run"},
        ],
        "snapshot_after": False,
    })
    payload = json.loads(res["content"][0]["text"])
    assert payload["ok"] is False
    assert payload["status"] == "failed"
    assert payload["failed_step"] == 1
    assert payload["completed_prefix"] == 1
    assert payload["skipped_suffix"] == 1
    assert payload["rolled_back"] is False
    paths = [f["path"] for f in server.vfs.list()]
    assert paths == ["step0.txt"]


def test_http_batch_preflight_and_fail_fast(monkeypatch):
    """HTTP /batch must return ok=False and skip dependent wait after unsupported action."""
    app = create_app(enable_ring=False)
    monkeypatch.setattr("skydive.native_client.NativeWaylandClient.start", AsyncMock(return_value={"ok": True, "w": 1920, "h": 1080}))
    monkeypatch.setattr("skydive.native_client.NativeWaylandClient.close", AsyncMock())
    with TestClient(app) as tc:
        r = tc.post("/batch", json={
            "actions": [
                {"type": "unsupported_op"},
                {"type": "sleep", "ms": 10},
            ],
            "snapshot_after": False,
        })
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False
        assert body["status"] == "failed"
        assert body["failed_step"] == 0
        assert body["completed_prefix"] == 0
        assert body["skipped_suffix"] == 2
        assert body["rolled_back"] is False


@pytest.mark.asyncio
async def test_agent_unsupported_action_followed_by_finish_fails_truthfully():
    """Scripted unsupported action followed by finish must NOT return ok=True or finished=True."""
    cmds = [{"type": "bogus_action"}, {"type": "finish", "reason": "claimed done"}]

    def respond(_request):
        content = "".join(json.dumps(c) + "\n" for c in cmds)
        ev = json.dumps({"choices": [{"delta": {"content": content}}]})
        return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

    agent = SkydiveAgent(config=AgentConfig(max_turns=2))
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    agent.capture_frame = AsyncMock(return_value=_frame())  # type: ignore[method-assign]
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("skydive.agent.httpx.AsyncClient", return_value=client):
        res = await agent.run("do something")

    assert res["ok"] is False
    assert res["finished"] is False
    assert res["status"] == "failed"
    assert res["contract_version"] == "2"


@pytest.mark.asyncio
async def test_agent_wait_exhausting_turn_budget_returns_timed_out():
    def respond(_request):
        ev = json.dumps({"choices": [{"delta": {"content": '{"type":"sleep","ms":1}\n'}}]})
        return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

    agent = SkydiveAgent(config=AgentConfig(max_turns=2, settle_max_ms=0))
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    agent.capture_frame = AsyncMock(return_value=_frame())  # type: ignore[method-assign]
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("skydive.agent.httpx.AsyncClient", return_value=client):
        res = await agent.run("wait forever")

    assert res["ok"] is False
    assert res["finished"] is False
    assert res["status"] == "timed_out"
    assert res["reason"] == "max_turns_reached"


@pytest.mark.asyncio
async def test_agent_finish_without_independent_predicate_is_executed_unverified():
    def respond(_request):
        ev = json.dumps({"choices": [{"delta": {"content": '{"type":"finish","reason":"done"}\n'}}]})
        return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

    agent = SkydiveAgent(config=AgentConfig(max_turns=2))
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    agent.capture_frame = AsyncMock(return_value=_frame())  # type: ignore[method-assign]
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("skydive.agent.httpx.AsyncClient", return_value=client):
        res = await agent.run("say done")

    assert res["ok"] is True
    assert res["finished"] is True
    assert res["status"] == "executed_unverified"
    assert res["verified"] is False


@pytest.mark.asyncio
async def test_agent_stale_frame_result_halts_turn_and_reports_status():
    def respond(_request):
        cmds = [{"type": "move", "x": 100, "y": 100}, {"type": "finish", "reason": "done"}]
        content = "".join(json.dumps(c) + "\n" for c in cmds)
        ev = json.dumps({"choices": [{"delta": {"content": content}}]})
        return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

    agent = SkydiveAgent(config=AgentConfig(max_turns=1))
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    # Frame has generation 1, but fence is already at generation 2 -> stale!
    agent.fence.advance()
    agent.capture_frame = AsyncMock(return_value=_frame(1, gen=1))  # type: ignore[method-assign]
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("skydive.agent.httpx.AsyncClient", return_value=client):
        res = await agent.run("click")

    assert res["ok"] is False
    assert res["finished"] is False
    assert res["status"] in ("failed", "blocked")


@pytest.mark.asyncio
async def test_cli_run_exits_nonzero_on_failed_agent_status(monkeypatch):
    import argparse
    from skydive.cli import cmd_run

    class _FailAgent:
        def __init__(self, **_kwargs):
            pass

        async def run(self, _goal, on_event=None):
            return {"ok": False, "finished": False, "status": "timed_out", "reason": "max_turns_reached"}

    monkeypatch.setattr("skydive.cli.SkydiveAgent", _FailAgent)
    args = argparse.Namespace(
        goal="x", model="m", api_base="", api_key="", scale=0.6667, quality=82,
        max_turns=1, ax=False, no_ax=True,
    )
    with pytest.raises(SystemExit) as exc:
        await cmd_run(args)
    assert exc.value.code == 1


def test_mcp_schema_exposes_contract_and_fail_fast():
    batch_tool = next(t for t in TOOLS if t["name"] == "skydive_batch")
    assert "fail-fast" in batch_tool["description"].lower() or "preflight" in batch_tool["description"].lower()
