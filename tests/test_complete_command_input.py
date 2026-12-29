"""PR 2 regression tests: complete-command buffering, exact Unicode/clipboard input, cancellation safety."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from seatbox.agent import AgentConfig, SeatboxAgent
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.streaming_parser import StreamingCommandParser
from seatbox.timing import FrameMeta, FrameSubmissionFence, monotonic_ms


SECTION1_FIXTURES = [
    ("", "Sky42"),
    ("", "café 東京"),
    ("replace me", "hello world"),
    ("old", "A+B=3"),
    ("old", "Grüße"),
    ("", "e\u0301 combining 🚀"),
    ("", "  leading and trailing \t "),
]


class OracleDesktopClient:
    """Simulated desktop client that models a real text widget + clipboard ownership."""

    width = 1920
    height = 1080

    class _Hypr:
        available = False

    hypr = _Hypr()

    def __init__(
        self,
        *,
        clipboard_available: bool = True,
        initial_clipboard: str | None = "user_clip",
        mutate_clipboard_on_paste: str | None = None,
    ) -> None:
        self.clipboard_available = clipboard_available
        self.clipboard: str | None = initial_clipboard
        self.mutate_clipboard_on_paste = mutate_clipboard_on_paste
        self.typed_chars: list[str] = []
        self.pasted_texts: list[str] = []
        self.events: list[tuple] = []
        self._mods = 0
        self.cancel_on_paste = False
        self.paste_started = asyncio.Event()

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append(("move_abs", x, y))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", name, down))

    async def key(self, code: int, down: bool) -> None:
        self.events.append(("key", code, down))
        # Ctrl+V paste detection (code 47 = 'v', MOD_CTRL = 4)
        if down and code == 47 and (self._mods & 4):
            self.paste_started.set()
            if self.cancel_on_paste:
                await asyncio.sleep(10.0)
            if self.clipboard is not None:
                self.pasted_texts.append(self.clipboard)
                self.typed_chars.append(self.clipboard)
            if self.mutate_clipboard_on_paste is not None:
                self.clipboard = self.mutate_clipboard_on_paste

    async def modifiers(self, dep: int, *_args: int) -> None:
        self._mods = dep
        self.events.append(("mods", dep))

    def clipboard_get(self) -> str | None:
        if not self.clipboard_available:
            return None
        return self.clipboard

    def clipboard_set(self, text: str) -> bool:
        if not self.clipboard_available:
            return False
        self.clipboard = text
        self.events.append(("clip_set", text))
        return True

    @property
    def total_input_events(self) -> int:
        return sum(1 for e in self.events if e[0] in ("key", "button", "move_abs", "clip_set"))


def _frame(fid: int = 1) -> FrameMeta:
    return FrameMeta(fid, 1, 1000, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, f"h{fid}", b"\xff\xd8\xff\xd9")


def test_parser_defaults_to_buffered_no_live_deltas():
    p = StreamingCommandParser()
    assert p.enable_live_text_deltas is False
    raw = '{"type":"text","text":"café 東京"}'
    updates = []
    for ch in raw:
        updates.extend(p.feed(ch))
    assert not any(u.op == "delta" for u in updates)
    assert any(u.op == "begin" for u in updates)
    ready = [u.command for u in updates if u.op == "ready"]
    assert ready == [{"type": "text", "text": "café 東京"}]


@pytest.mark.parametrize("_initial,target", SECTION1_FIXTURES)
def test_every_split_position_preserves_exact_text(_initial, target):
    raw = json.dumps({"type": "text", "text": target}, ensure_ascii=False)
    for split in range(1, len(raw)):
        p = StreamingCommandParser()
        upds = p.feed(raw[:split]) + p.feed(raw[split:])
        assert not any(u.op == "delta" for u in upds)
        ready = [u.command for u in upds if u.op == "ready"]
        assert len(ready) == 1
        assert ready[0]["text"] == target


@pytest.mark.parametrize("_initial,target", SECTION1_FIXTURES)
def test_every_split_position_escaped_json(_initial, target):
    raw = json.dumps({"type": "text", "text": target}, ensure_ascii=True)
    for split in range(1, len(raw)):
        p = StreamingCommandParser()
        upds = p.feed(raw[:split]) + p.feed(raw[split:])
        ready = [u.command for u in upds if u.op == "ready"]
        assert len(ready) == 1
        assert ready[0]["text"] == target


@pytest.mark.asyncio
async def test_truncated_or_malformed_stream_produces_zero_input():
    """A truncated text command ending in 'partial' must produce ZERO OS input."""
    chunks = ['{"type":"text","text":"partial']

    def respond(_request):
        body = "".join(
            f'data: {json.dumps({"choices": [{"delta": {"content": c}}]})}\n\n' for c in chunks
        ) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body)

    mc = OracleDesktopClient()
    agent = SeatboxAgent(
        config=AgentConfig(max_turns=1),
        exec_settings=ExecutorSettings(press_ms=0, text_event_ms=0),
    )
    agent.client = mc  # type: ignore[assignment]
    agent.executor.client = mc  # type: ignore[assignment]
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    agent.capture_frame = AsyncMock(return_value=_frame())  # type: ignore[method-assign]

    progress_events = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client):
        await agent.run("type text", on_event=progress_events.append)

    assert mc.total_input_events == 0
    assert any(ev.get("event") == "command_begin" for ev in progress_events)


@pytest.mark.asyncio
async def test_agent_split_unicode_text_delivers_exact_value_via_clipboard():
    """Reproduces the exact Section 1 'café 東京' split-chunk bug."""
    raw = '{"type":"text","text":"café 東京"}\n{"type":"finish","reason":"done"}\n'
    # Split right before closing quote & brace of café 東京
    idx = raw.index('"}')
    chunks = [raw[:idx], raw[idx:]]

    def respond(_request):
        body = "".join(
            f'data: {json.dumps({"choices": [{"delta": {"content": c}}]})}\n\n' for c in chunks
        ) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body)

    mc = OracleDesktopClient(initial_clipboard="keep_me")
    agent = SeatboxAgent(
        config=AgentConfig(max_turns=1),
        exec_settings=ExecutorSettings(press_ms=0, text_event_ms=0),
    )
    agent.client = mc  # type: ignore[assignment]
    agent.executor.client = mc  # type: ignore[assignment]
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    agent.capture_frame = AsyncMock(return_value=_frame())  # type: ignore[method-assign]

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client):
        res = await agent.run("type café 東京")

    assert res["ok"] is True
    assert mc.pasted_texts == ["café 東京"]
    assert mc.clipboard == "keep_me"


@pytest.mark.asyncio
async def test_unmappable_chars_fail_explicitly_without_clipboard_or_forced_keys():
    mc_no_clip = OracleDesktopClient(clipboard_available=False)
    ex = DesktopExecutor(mc_no_clip, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False))

    res = await ex.execute({"type": "text", "text": "café 東京"})
    assert res["ok"] is False
    assert "clipboard" in res["error"] or "unmappable" in res["error"]
    assert mc_no_clip.total_input_events == 0

    mc_ok_clip = OracleDesktopClient(clipboard_available=True)
    ex2 = DesktopExecutor(mc_ok_clip, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False))
    res2 = await ex2.execute({"type": "text", "text": "Grüße", "instant_paste": False})
    assert res2["ok"] is False
    assert "unmappable" in res2["error"]
    assert mc_ok_clip.total_input_events == 0


@pytest.mark.asyncio
async def test_clipboard_not_clobbered_when_owner_changes_during_paste():
    mc = OracleDesktopClient(initial_clipboard="old_clip", mutate_clipboard_on_paste="concurrent_user_copy")
    ex = DesktopExecutor(mc, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False))
    res = await ex.execute({"type": "paste", "text": "café 東京"})
    assert res["ok"] is True
    assert mc.pasted_texts == ["café 東京"]
    # Because another owner replaced clipboard with 'concurrent_user_copy', we must NOT overwrite it with 'old_clip'!
    assert mc.clipboard == "concurrent_user_copy"


@pytest.mark.asyncio
async def test_clipboard_restored_safely_on_cancelled_paste():
    mc = OracleDesktopClient(initial_clipboard="precious_clip")
    mc.cancel_on_paste = True
    ex = DesktopExecutor(mc, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False))
    task = asyncio.create_task(ex.execute({"type": "paste", "text": "café 東京"}))
    await asyncio.wait_for(mc.paste_started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert mc.clipboard == "precious_clip"
    assert not ex.guard.held_keys and ex.guard.held_mods == 0


def test_clipboard_set_detaches_stdio_for_wl_copy_daemon(monkeypatch):
    import subprocess
    from seatbox.native_client import NativeWaylandClient

    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert NativeWaylandClient.clipboard_set("café 東京") is True
    assert seen["cmd"] == ["wl-copy"]
    assert seen["kwargs"]["stdout"] is subprocess.DEVNULL
    assert seen["kwargs"]["stderr"] is subprocess.DEVNULL
    assert seen["kwargs"]["close_fds"] is True

