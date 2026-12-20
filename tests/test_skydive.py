"""Comprehensive unit, adversarial, and live Wayland/MCP integration tests for skydive-linux."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skydive.ax_tree import AXTreeDiffer
from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import ClickPacing, InputGuard, QuietPeriods, UserInputConflict
from skydive.keymap import MOD_CTRL, MOD_SHIFT, parse_key_spec
from skydive.native_client import NativeWaylandClient
from skydive.streaming_parser import StreamingCommandParser
from skydive.timing import FrameSubmissionFence
from skydive.vfs import TaskVFS


class FakeHypr:
    available = True
    def __init__(self, pos=(500, 500)):
        self._pos = pos
    def cursor_pos(self):
        return self._pos
    def active_window(self):
        return {"class": "test", "title": "Test Window"}


class MockWaylandClient:
    def __init__(self, w=1920, h=1080):
        self.width = w
        self.height = h
        self.hypr = FakeHypr((w // 2, h // 2))
        self.log: list[tuple] = []
        self._clip: str | None = "orig_clip"

    async def move_abs(self, x: int, y: int) -> None:
        self.log.append(("move_abs", x, y))
        self.hypr._pos = (x, y)

    async def move_rel(self, dx: float, dy: float) -> None:
        self.log.append(("move_rel", dx, dy))

    async def button(self, name: str, down: bool) -> None:
        self.log.append(("button", name, down))

    async def scroll(self, dx: float, dy: float) -> None:
        self.log.append(("scroll", dx, dy))

    async def key(self, code: int, down: bool) -> None:
        self.log.append(("key", code, down))

    async def modifiers(self, dep: int, lat: int = 0, loc: int = 0, grp: int = 0) -> None:
        self.log.append(("mods", dep))

    def clipboard_get(self) -> str | None:
        return self._clip

    def clipboard_set(self, text: str) -> bool:
        self._clip = text
        self.log.append(("clip_set", text))
        return True


def test_streaming_parser_live_text_deltas_and_escapes():
    p = StreamingCommandParser(enable_live_text_deltas=True)
    stream = (
        '```json\n'
        '{"type":"move","x":100,"y":200}\n'
        '{"type":"text","text":"hi\\n\\"world\\"\\u0021"}\n'
        '{bad json}\n'
        '{"type":"press","key":"enter"}\n'
        '```'
    )
    deltas = []
    ready = []
    cancelled = 0
    for i in range(0, len(stream), 2):
        for upd in p.feed(stream[i : i + 2]):
            if upd.op == "delta":
                deltas.append(upd.text_delta)
            elif upd.op == "ready":
                ready.append(upd.command)
            elif upd.op == "cancelled":
                cancelled += 1

    assert "".join(deltas) == 'hi\n"world"!'
    assert cancelled == 1
    assert [c["type"] for c in ready] == ["move", "text", "press"]
    assert ready[1]["_already_streamed"] is True


def test_frame_submission_fence():
    f = FrameSubmissionFence()
    assert f.is_valid(1, 1000)
    gen2 = f.advance(retire_before_ms=2000)
    assert gen2 == 2
    assert not f.is_valid(1, 2500)
    assert not f.is_valid(2, 1500)
    assert f.is_valid(2, 2000)


def test_ax_tree_stable_ids_and_diff():
    ax = AXTreeDiffer()
    s1 = [
        {"native_key": "app/0", "role": "push button", "name": "Submit", "bounds": (10, 20, 100, 40), "states": ["sensitive"]},
        {"native_key": "app/1", "role": "entry", "name": "Search", "value": "", "bounds": (10, 80, 200, 30)},
    ]
    r1 = ax.ingest_nodes(s1)
    assert r1["mode"] == "full" and r1["count"] == 2
    assert ax.get_element(1).center() == (60, 40)

    # Identical snapshot -> unchanged
    r2 = ax.ingest_nodes(s1)
    assert r2["mode"] == "diff" and r2["unchanged"] is True

    # Mutate entry value, remove button, add link
    s3 = [
        {"native_key": "app/1", "role": "entry", "name": "Search", "value": "skydive", "bounds": (10, 80, 200, 30)},
        {"native_key": "app/2", "role": "link", "name": "Docs", "bounds": (10, 120, 80, 20)},
    ]
    r3 = ax.ingest_nodes(s3)
    assert r3["mode"] == "diff"
    assert r3["added"] == 1 and r3["changed"] == 1 and r3["removed"] == 1
    assert ax.get_element(2).name == "Search"  # stable ID preserved!


def test_task_vfs_crud_and_security():
    vfs = TaskVFS()
    assert vfs.write("plan.md", "step 1\nstep 2")["ok"]
    assert vfs.append("plan.md", "\nstep 3")["ok"]
    assert vfs.patch("plan.md", "step 2", "step 2 DONE")["ok"]
    rd = vfs.read("plan.md")
    assert "step 2 DONE" in rd["content"] and rd["total_lines"] == 3
    assert len(vfs.search("DONE")) == 1
    with pytest.raises(ValueError):
        vfs.write("../escape.txt", "nope")


def test_keymap_chords():
    mods, code = parse_key_spec("ctrl+shift+t")
    assert code == 20
    assert sum(m[1] for m in mods) == (MOD_CTRL | MOD_SHIFT)


@pytest.mark.asyncio
async def test_executor_actions_guard_and_click_pacing():
    mc = MockWaylandClient(1920, 1080)
    ax = AXTreeDiffer()
    ax.ingest_nodes([{"native_key": "btn/ok", "role": "push button", "name": "OK", "bounds": (400, 300, 100, 40)}])
    fence = FrameSubmissionFence()
    guard = InputGuard(quiet=QuietPeriods(pointer_ms=200, click_ms=200, keyboard_ms=200, drift_px=15))
    ex = DesktopExecutor(mc, fence=fence, guard=guard, ax=ax, settings=ExecutorSettings(press_ms=1, text_event_ms=0))

    # 1. Click by AX element_id -> center (450, 320)
    res = await ex.execute({"type": "click", "element_id": 1}, frame_gen=fence.generation, frame_epoch_ms=1000)
    assert res["ok"] is True
    assert ("move_abs", 450, 320) in mc.log
    assert ("button", "left", True) in mc.log and ("button", "left", False) in mc.log

    # 2. Clipboard instant paste for long string restores original clipboard
    mc.log.clear()
    await ex.execute({"type": "text", "text": "this is a long string that should paste instantly"})
    assert mc._clip == "orig_clip"
    assert ("clip_set", "this is a long string that should paste instantly") in mc.log

    # 3. Human cursor drift raises UserInputConflict, releases held keys, bumps fence
    await ex.execute({"type": "hold", "key": "shift"})
    assert 42 in guard.held_keys
    mc.hypr._pos = (1200, 900)  # simulate human yanking mouse away!
    with pytest.raises(UserInputConflict):
        await ex.execute({"type": "click", "x": 500, "y": 500})
    assert len(guard.held_keys) == 0
    assert fence.generation == 2

    # 4. Stale frame is skipped cleanly
    stale = await ex.execute({"type": "move", "x": 100, "y": 100}, frame_gen=1, frame_epoch_ms=1000)
    assert stale["skipped"] == "stale_frame"

    # 5. ClickPacing review mode rejects when reviewer returns False
    async def reject(_act):
        return False
    ex.pacing = ClickPacing(mode="review", deadline_ms=500, reviewer=reject)
    ex.guard.enabled = False
    rej = await ex.execute({"type": "click", "x": 100, "y": 100})
    assert rej["cancelled"] == "click_pacing_rejected"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_wayland_capture_and_mcp_handshake():
    client = NativeWaylandClient()
    info = await client.start()
    try:
        assert info["ok"] is True
        assert info["has_screencopy"] is True
        assert info["has_pointer"] is True
        assert info["has_keyboard"] is True
        f = await client.capture(1, 1, scale=0.5, quality=75, cursor_x=500, cursor_y=400)
        assert f.jpeg_bytes[:2] == b"\xff\xd8" and f.jpeg_bytes[-2:] == b"\xff\xd9"
        assert f.width > 0 and f.height > 0
        # 1:1 native pixel crop region
        r = await client.capture_region(2, 1, 100, 100, 640, 360, quality=85, cursor_x=200, cursor_y=200)
        assert r.jpeg_bytes[:2] == b"\xff\xd8" and r.jpeg_bytes[-2:] == b"\xff\xd9"
        assert r.width == 640 and r.height == 360
    finally:
        await client.close()

    # Live stdio MCP handshake + 7-tool surface + snapshot + crop + windows
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "skydive.cli", "mcp",
        cwd=str(ROOT),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=16 * 1024 * 1024,
    )
    try:
        assert proc.stdin and proc.stdout
        for req in [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "skydive_snapshot", "arguments": {"include_ax": False}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "skydive_snapshot", "arguments": {"crop": [100, 100, 300, 300], "include_ax": False}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "skydive_windows", "arguments": {}}},
        ]:
            proc.stdin.write((json.dumps(req) + "\n").encode())
            await proc.stdin.drain()
            resp = json.loads((await proc.stdout.readline()).decode())
            if req["id"] == 1:
                assert resp["result"]["serverInfo"]["name"] == "skydive-linux"
            elif req["id"] == 2:
                names = {t["name"] for t in resp["result"]["tools"]}
                assert {"skydive_snapshot", "skydive_batch", "skydive_windows", "skydive_focus", "skydive_ax", "skydive_run_subtask", "skydive_timing"} <= names
            elif req["id"] in (3, 4):
                content = resp["result"]["content"]
                assert content[1]["mimeType"] == "image/jpeg"
                assert len(content[1]["data"]) > 1000
            elif req["id"] == 5:
                data = json.loads(resp["result"]["content"][0]["text"])
                assert data["display"] == [client.width, client.height] and isinstance(data["windows"], list)
    finally:
        proc.terminate()
        await proc.wait()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_frame_ring_buffer_and_http_daemon():
    from fastapi.testclient import TestClient
    from skydive.frame_stream import FrameRingBuffer
    from skydive.server import create_app

    client = NativeWaylandClient()
    await client.start()
    fence = FrameSubmissionFence()
    ring = FrameRingBuffer(client, fence, lambda: (500, 500), target_fps=30.0, scale=0.5, quality=70)
    try:
        await ring.start()
        await asyncio.sleep(0.15)
        f = ring.latest()
        assert f is not None and f.jpeg_bytes[:2] == b"\xff\xd8"
        assert len(ring.frames) >= 2
    finally:
        await ring.stop()
        await client.close()

    with TestClient(create_app(enable_ring=False)) as tc:
        r = tc.get("/health")
        assert r.status_code == 200 and r.json()["ok"] is True
        img = tc.get("/frame.jpg?scale=0.5&quality=70")
        assert img.status_code == 200
        assert img.content[:2] == b"\xff\xd8" and img.content[-2:] == b"\xff\xd9"
        assert float(img.headers["x-cap-ms"]) > 0


@pytest.mark.asyncio
async def test_agent_sse_streaming_e2e():
    """End-to-end test of SkydiveAgent streaming SSE -> StreamingCommandParser -> DesktopExecutor -> AVASTiming."""
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    import uvicorn
    from skydive.agent import AgentConfig, SkydiveAgent
    from skydive.timing import FrameMeta

    mock_llm = FastAPI()

    @mock_llm.post("/v1/chat/completions")
    async def mock_chat():
        chunks = [
            '{"type":"move","x":500,',
            '"y":500}\n{"type":"text",',
            '"text":"hello ',
            'skydive"}\n{"type":"vfs","op":"write","path":"out.txt","content":"ok"}\n',
            '{"type":"finish","reason":"verified"}\n',
        ]
        async def gen():
            for c in chunks:
                yield f'data: {json.dumps({"choices": [{"delta": {"content": c}}]})}\n\n'
                await asyncio.sleep(0.005)
            yield f'data: {json.dumps({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 45}})}\n\n'
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    # Spin up mock SSE server on ephemeral local port
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    cfg = uvicorn.Config(mock_llm, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(cfg)
    srv_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)

    try:
        agent = SkydiveAgent(
            config=AgentConfig(
                api_base=f"http://127.0.0.1:{port}/v1",
                api_key="test",
                include_ax=False,
                max_turns=3,
            ),
            exec_settings=ExecutorSettings(press_ms=1, text_event_ms=0),
        )
        mc = MockWaylandClient(1920, 1080)
        agent.client = mc  # type: ignore[assignment]
        agent.executor.client = mc  # type: ignore[assignment]

        async def fake_start():
            return {"ok": True, "w": 1920, "h": 1080}
        async def fake_close():
            return None
        async def fake_cap(high_res=False):
            return FrameMeta(1, agent.fence.generation, 1000, 10.0, 1280, 720, 1920, 1080, 4.0, 2.0, "abc", b"\xff\xd8\xff\xd9")

        agent.start = fake_start  # type: ignore[method-assign]
        agent.close = fake_close  # type: ignore[method-assign]
        agent.capture_frame = fake_cap  # type: ignore[method-assign]

        result = await agent.run("test streaming goal")
        assert result["ok"] is True
        assert result["finished"] is True
        assert result["reason"] == "verified"
        assert result["timing"]["tokens"] == {"input": 120, "output": 45}
        assert result["timing"]["actions_executed"] >= 3
        assert any(f["path"] == "out.txt" for f in result["vfs_files"])
        # Verify move + live typed keystrokes occurred
        assert any(ev[0] == "move_abs" for ev in mc.log)
        assert sum(1 for ev in mc.log if ev[0] == "key" and ev[2] is True) >= len("hello skydive")
    finally:
        server.should_exit = True
        await srv_task


