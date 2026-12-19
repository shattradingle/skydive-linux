from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, call, Mock
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import InputGuard
from skydive.timing import FrameSubmissionFence


class FakeClient:
    width = height = 100

    class Hypr:
        available = False

    hypr = Hypr()

    def __init__(self):
        self.events = []

    async def move_abs(self, x, y):
        self.events.append(("move", x, y))

    async def button(self, name, down):
        self.events.append(("button", name, down))

    async def key(self, code, down):
        self.events.append(("key", code, down))

    async def modifiers(self, dep, *args):
        self.events.append(("mods", dep))

    def clipboard_get(self):
        return None

    def clipboard_set(self, text):
        return False


def make_executor(press_ms=1.0, text_event_ms=0.0):
    client = FakeClient()
    executor = DesktopExecutor(
        client,
        fence=FrameSubmissionFence(),
        guard=InputGuard(enabled=False),
        settings=ExecutorSettings(press_ms=press_ms, text_event_ms=text_event_ms),
    )
    return executor, client


@pytest.mark.asyncio
async def test_simple_click_uses_short_default_hold_and_releases():
    executor, client = make_executor()
    assert ExecutorSettings().press_ms == pytest.approx(1.0)
    await executor.execute({"type": "click"})
    assert client.events == [("button", "left", True), ("button", "left", False)]
    assert not executor.guard.held_buttons


@pytest.mark.asyncio
async def test_click_override_and_double_click_semantics(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    executor, client = make_executor(press_ms=7)
    await executor.execute({"type": "double_click"})
    assert sleep.await_args_list == [call(.007), call(.035), call(.007)]
    assert client.events == [
        ("button", "left", True), ("button", "left", False),
        ("button", "left", True), ("button", "left", False),
    ]


@pytest.mark.asyncio
async def test_click_releases_button_when_hold_is_cancelled():
    executor, client = make_executor(press_ms=100)
    task = asyncio.create_task(executor.execute({"type": "click"}))
    while ("button", "left", True) not in client.events:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.events[-1] == ("button", "left", False)
    assert not executor.guard.held_buttons


@pytest.mark.asyncio
async def test_text_deadline_absorbs_late_wakeups(monkeypatch):
    executor, client = make_executor(text_event_ms=5)
    # Wake 2 ms late, then 6 ms late. The third deadline has already passed.
    clock = Mock()
    clock.time.side_effect = [0, 0, .007, .016]
    clock.sleep = AsyncMock()
    clock.get_running_loop.return_value = clock
    monkeypatch.setattr("skydive.executor.asyncio", clock)
    await executor.type_text("abc", instant_paste=False)
    assert len([e for e in client.events if e[0] == "key"]) == 6
    assert [args.args[0] for args in clock.sleep.await_args_list] == pytest.approx([.005, .003])
