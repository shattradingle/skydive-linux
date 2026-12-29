import json
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from seatbox.agent import AgentConfig, SeatboxAgent
from seatbox.input_guard import UserInputConflict
from seatbox.mcp_server import SeatboxMCPServer
from seatbox.timing import FrameMeta, monotonic_ms


def frame(i=1, age=0):
    return FrameMeta(i, 1, 1000, monotonic_ms()-age, 1280, 720, 1920, 1080,
                     4, 2, str(i), bytes([i]))


@pytest.mark.asyncio
async def test_settle():
    agent = SeatboxAgent(AgentConfig(settle_poll_ms=0))
    agent.capture_frame = AsyncMock(return_value=frame(2))
    assert (await agent.settle_after_action("1", frame())).frame_id == 2
    agent.capture_frame.assert_awaited_once()
    agent.config.settle_max_ms = 0
    assert (await agent.settle_after_action("2")).frame_id == 2
    server = SeatboxMCPServer()
    server._capture = AsyncMock(return_value=frame())
    await server._settle_capture("", 500)
    server._capture.assert_awaited_once()


@pytest.mark.asyncio
async def test_optional_ax():
    server = SeatboxMCPServer()
    server._ensure_started = AsyncMock()
    server._capture = AsyncMock(return_value=frame())
    server.ax.snapshot_atspi = Mock(return_value={"count": 3})
    await server._call_tool("seatbox_snapshot", {})
    server.ax.snapshot_atspi.assert_not_called()
    result = await server._call_tool("seatbox_snapshot", {"include_ax": True})
    assert json.loads(result["content"][0]["text"])["ax"]["count"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("action_type", ["wait", "sleep", "clipboard_read", "vfs"])
@pytest.mark.parametrize("changed", [False, True])
async def test_nonvisual_batch_skips_default_settle_but_captures_fresh_frame(action_type, changed):
    server = SeatboxMCPServer()
    server._ensure_started = AsyncMock()
    original = frame(1)
    fresh = frame(2) if changed else frame(1)
    server._last_hash = original.frame_hash
    server._capture = AsyncMock(return_value=fresh)
    server.executor.execute = AsyncMock(return_value={"ok": True})
    result = await server._call_tool("seatbox_batch", {"actions": [{"type": action_type}]})
    payload = json.loads(result["content"][0]["text"])
    assert server._capture.await_count == 1
    assert payload["frame"]["hash"] == fresh.frame_hash
    assert payload["frame"]["changed"] is changed


@pytest.mark.asyncio
async def test_nonvisual_batch_respects_explicit_settle_ms():
    server = SeatboxMCPServer()
    server._ensure_started = AsyncMock()
    server._last_hash = frame(1).frame_hash
    fresh = frame(2)
    server._settle_capture = AsyncMock(return_value=fresh)
    server.executor.execute = AsyncMock(return_value={"ok": True})
    result = await server._call_tool("seatbox_batch", {
        "actions": [{"type": "sleep"}], "settle_ms": 17,
    })
    assert json.loads(result["content"][0]["text"])["ok"] is True
    server._settle_capture.assert_awaited_once_with(frame(1).frame_hash, 17.0)


@pytest.mark.asyncio
async def test_mixed_batch_keeps_default_settle_behavior():
    server = SeatboxMCPServer()
    server._ensure_started = AsyncMock()
    server._last_hash = frame(1).frame_hash
    fresh = frame(2)
    server._settle_capture = AsyncMock(return_value=fresh)
    server.executor.execute = AsyncMock(return_value={"ok": True})
    result = await server._call_tool("seatbox_batch", {
        "actions": [{"type": "sleep"}, {"type": "click"}],
    })
    assert json.loads(result["content"][0]["text"])["ok"] is True
    server._settle_capture.assert_awaited_once_with(frame(1).frame_hash, 50.0)


@pytest.mark.asyncio
async def test_nonvisual_batch_without_snapshot_does_not_capture():
    server = SeatboxMCPServer()
    server._ensure_started = AsyncMock()
    server._capture = AsyncMock(return_value=frame())
    server.executor.execute = AsyncMock(return_value={"ok": True})
    result = await server._call_tool("seatbox_batch", {
        "actions": [{"type": "clipboard_read"}], "snapshot_after": False,
    })
    assert json.loads(result["content"][0]["text"])["ok"] is True
    server._capture.assert_not_awaited()


async def run(agent, responses):
    messages = []

    def respond(request):
        cmds = responses[len(messages)]
        messages.append(json.loads(request.content)["messages"])
        delta = {"content": "".join(json.dumps(cmd) + "\n" for cmd in cmds)}
        event = json.dumps({"choices": [{"delta": delta}]})
        return httpx.Response(200, text=f"data: {event}\n\ndata: [DONE]\n\n")

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    agent.start = AsyncMock()
    agent.close = AsyncMock()
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client):
        result = await agent.run("test")
    agent.close.assert_awaited_once()
    assert all(sum(m["role"] == "system" for m in turn) == 1 for turn in messages)
    return result, messages


@pytest.mark.asyncio
async def test_inspect_once():
    agent = SeatboxAgent()
    agent.capture_frame = AsyncMock(return_value=frame())
    agent.client.capture_region = AsyncMock(return_value=frame(2))
    agent.ax.snapshot_atspi = Mock(return_value={"text": "example"})
    result, messages = await run(agent, [
        [{"type": "inspect", "crop": [0, 0, 500, 500], "ax": True}],
        [{"type": "finish"}],
    ])
    assert result["finished"]
    agent.capture_frame.assert_awaited_once()
    assert agent.client.capture_region.await_args.args[2:] == (0, 0, 960, 540)
    content = messages[1][-1]["content"]
    assert "example" in content[0]["text"] and "Native crop" in content[0]["text"]
    assert content[1]["image_url"]["detail"] == "high"


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [False, True])
async def test_batch_freshness(stale):
    agent = SeatboxAgent()
    agent.capture_frame = AsyncMock(side_effect=[frame(), frame(2, 1000 if stale else 0), frame(3)])
    agent.executor.execute = AsyncMock(return_value={"ok": True})
    result, messages = await run(agent, [
        [{"type": "move"}, {"type": "click"}], [{"type": "finish"}],
    ])
    assert agent.executor.execute.await_count == 2
    assert agent.capture_frame.await_count == (3 if stale else 2)
    assert result["timing"]["stages"]["sendToFirstAction"]["count"] == 1


@pytest.mark.asyncio
async def test_conflict_stops_stream():
    agent = SeatboxAgent()
    agent.capture_frame = AsyncMock(return_value=frame())
    agent.executor.execute = AsyncMock(side_effect=UserInputConflict("user"))
    result, _ = await run(agent, [[{"type": "click"}, {"type": "press"}]])
    assert not result["ok"] and not result["finished"]
    agent.executor.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_ax_disables_model_request():
    agent = SeatboxAgent(AgentConfig(allow_ax_inspect=False))
    agent.capture_frame = AsyncMock(return_value=frame())
    agent.ax.snapshot_atspi = Mock()
    result, _ = await run(agent, [[{"type": "inspect", "ax": True}], [{"type": "finish"}]])
    assert result["finished"]
    agent.ax.snapshot_atspi.assert_not_called()
    assert agent.capture_frame.await_count == 2
