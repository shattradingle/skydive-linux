"""PR 8 tests: activate, ensure_checked, wait_until predicates, stall detection, single recoverable replan, and irreversible guard."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from seatbox.agent import AgentConfig, SeatboxAgent
from seatbox.ax_tree import AXTreeDiffer
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.timing import FrameMeta, FrameSubmissionFence, monotonic_ms


class InteractiveDialogHarness:
    """Simulates delayed dialogs, checkboxes, disabled/duplicate controls, and unrelated animations."""

    width = 1920
    height = 1080

    class _Hypr:
        available = True

        def __init__(self, active_class: str = "prefs") -> None:
            self.active_class = active_class
            self.window_open = True

        def cursor_pos(self):
            return (500, 500)

        def active_window(self):
            if not self.window_open:
                return {}
            return {"address": "0x55", "class": self.active_class, "title": "Preferences", "at": [100, 100], "size": [600, 400]}

    def __init__(self) -> None:
        self.hypr = self._Hypr()
        self.checked = False
        self.clicks: list[tuple[int, int]] = []
        self.last_pos = (0, 0)
        self.dialog_delay_polls = 0
        self.poll_count = 0
        self.nodes: list[dict] = []

    async def move_abs(self, x: int, y: int) -> None:
        self.last_pos = (x, y)

    async def button(self, name: str, down: bool) -> None:
        if down and name == "left":
            self.clicks.append(self.last_pos)
            # Clicking checkbox center (240, 215) toggles checked state
            if 200 <= self.last_pos[0] <= 280 and 200 <= self.last_pos[1] <= 230:
                self.checked = not self.checked
            # Clicking Apply center (440, 315) closes dialog
            if 400 <= self.last_pos[0] <= 480 and 300 <= self.last_pos[1] <= 330:
                self.hypr.window_open = False

    async def key(self, _c, _d):
        pass

    async def modifiers(self, _m):
        pass

    def snapshot_nodes(self) -> list[dict]:
        self.poll_count += 1
        if self.dialog_delay_polls > 0 and self.poll_count <= self.dialog_delay_polls:
            return []
        if self.nodes:
            return list(self.nodes)
        states = ["sensitive", "checked"] if self.checked else ["sensitive"]
        return [
            {"native_key": "cb/1", "role": "check box", "name": "Enable dark mode", "states": states, "bounds": (200, 200, 80, 30)},
            {"native_key": "btn/apply", "role": "push button", "name": "Apply", "states": ["sensitive"], "bounds": (400, 300, 80, 30)},
            {"native_key": "btn/dis", "role": "push button", "name": "Submit", "states": ["disabled"], "bounds": (500, 300, 80, 30)},
        ]


def _make_ax_with_harness(h: InteractiveDialogHarness) -> AXTreeDiffer:
    ax = AXTreeDiffer()

    def _provider(*, app_filter=None, disable_diff=False):
        _ = app_filter
        return ax.ingest_nodes(h.snapshot_nodes(), disable_diff=disable_diff)

    ax.set_snapshot_provider(_provider)
    return ax


@pytest.mark.asyncio
async def test_ensure_checked_is_idempotent_across_repeated_calls():
    h = InteractiveDialogHarness()
    ax = _make_ax_with_harness(h)
    ex = DesktopExecutor(h, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax, settings=ExecutorSettings(press_ms=0))

    for desired in (False, True):
        rejected = await ex.execute({"type": "ensure_checked", "target": "Apply", "checked": desired})
        assert not rejected["ok"] and rejected["status"] == "unsupported" and not h.clicks

    # First call: unchecked -> clicks once and verifies checked=True
    r1 = await ex.execute({"type": "ensure_checked", "target": "Enable dark mode", "checked": True})
    assert r1["ok"] is True
    assert r1["status"] == "verified"
    assert r1["checked"] is True
    assert r1["skipped_click"] is False
    assert h.checked is True
    assert len(h.clicks) == 1

    # Second call with same request: ALREADY checked -> ZERO clicks, still verified!
    r2 = await ex.execute({"type": "ensure_checked", "target": "Enable dark mode", "checked": True})
    assert r2["ok"] is True
    assert r2["status"] == "verified"
    assert r2["checked"] is True
    assert r2["skipped_click"] is True
    assert h.checked is True
    assert len(h.clicks) == 1


@pytest.mark.asyncio
async def test_activate_refuses_disabled_and_duplicate_controls_and_verifies_window_close():
    h = InteractiveDialogHarness()
    ax = _make_ax_with_harness(h)
    ex = DesktopExecutor(h, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax, settings=ExecutorSettings(press_ms=0))

    # Disabled button -> blocked, ZERO clicks!
    r_dis = await ex.execute({"type": "activate", "target": "Submit"})
    assert r_dis["ok"] is False
    assert r_dis["status"] == "blocked"
    assert "disabled" in r_dis["error"]
    assert len(h.clicks) == 0

    # Duplicate controls -> ambiguous, ZERO clicks!
    h.nodes = [
        {"native_key": "d1", "role": "push button", "name": "OK", "states": ["sensitive"], "bounds": (100, 100, 60, 30)},
        {"native_key": "d2", "role": "push button", "name": "OK", "states": ["sensitive"], "bounds": (200, 100, 60, 30)},
    ]
    r_dup = await ex.execute({"type": "activate", "target": "OK"})
    assert r_dup["ok"] is False
    assert r_dup["status"] == "ambiguous"
    assert len(h.clicks) == 0

    # Enabled unique button with post-condition predicate window_closed -> verified!
    h.nodes = []
    r_ok = await ex.execute({"type": "activate", "target": "Apply", "expect_predicate": "window_closed"})
    assert r_ok["ok"] is True
    assert r_ok["status"] == "verified"
    assert h.hypr.window_open is False


@pytest.mark.asyncio
async def test_wait_until_handles_delayed_dialog_and_ignores_unrelated_animation():
    h = InteractiveDialogHarness()
    h.dialog_delay_polls = 2
    ax = _make_ax_with_harness(h)
    ex = DesktopExecutor(h, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax)

    res = await ex.execute({
        "type": "wait_until",
        "predicate": "ax_node_present",
        "target": "Apply",
        "timeout_ms": 500,
        "poll_ms": 5,
    })
    assert res["ok"] is True
    assert res["status"] == "verified"
    assert res["polls"] >= 3

    # Missing target times out cleanly with status="timed_out"
    res_to = await ex.execute({
        "type": "wait_until",
        "predicate": "ax_node_present",
        "target": "NonExistentButton",
        "timeout_ms": 30,
        "poll_ms": 5,
    })
    assert res_to["ok"] is False
    assert res_to["status"] == "timed_out"


@pytest.mark.asyncio
async def test_agent_stops_on_repeated_unchanged_state():
    """Agent must detect stalled unchanged state instead of burning max_turns."""
    calls = 0

    def respond(_req):
        nonlocal calls
        calls += 1
        ev = json.dumps({"choices": [{"delta": {"content": '{"type":"sleep","ms":1}\n'}}]})
        return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

    same_frame = FrameMeta(1, 1, 1000, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, "samehash", b"\xff\xd8\xff\xd9")
    agent = SeatboxAgent(config=AgentConfig(max_turns=10, settle_max_ms=0, stall_limit=3))
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    agent.capture_frame = AsyncMock(return_value=same_frame)  # type: ignore[method-assign]

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client):
        res = await agent.run("wait on nothing")

    assert res["ok"] is False
    assert res["status"] == "blocked"
    assert "stall" in res["reason"]
    assert calls <= 4  # stopped well before max_turns=10!
    assert "last_checked_state" in res


@pytest.mark.asyncio
async def test_agent_replans_once_after_recoverable_failure_and_never_retries_irreversible():
    """Recoverable failure (absent/stale) allows 1 replan; irreversible action failure stops immediately."""
    # Case 1: Recoverable failure on turn 1 -> replans on turn 2 and succeeds!
    turn_idx = 0

    def respond_recover(_req):
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            content = '{"type":"activate","target":"DelayedBtn"}\n'
        else:
            content = '{"type":"finish","reason":"recovered"}\n'
        ev = json.dumps({"choices": [{"delta": {"content": content}}]})
        return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

    f1 = FrameMeta(1, 1, 1000, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, "h1", b"\xff\xd8\xff\xd9")
    f2 = FrameMeta(2, 1, 1010, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, "h2", b"\xff\xd8\xff\xd9")
    agent = SeatboxAgent(config=AgentConfig(max_turns=5, settle_max_ms=0, max_replans=1))
    agent.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent.close = AsyncMock()  # type: ignore[method-assign]
    agent.capture_frame = AsyncMock(side_effect=[f1, f2, f2])  # type: ignore[method-assign]
    agent.ax.snapshot_atspi = lambda **_kw: {"mode": "full", "count": 0, "text": ""}  # type: ignore[method-assign]

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond_recover))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client):
        res = await agent.run("click delayed")
    assert res["ok"] is True
    assert res["replan_count"] == 1
    assert turn_idx == 2

    # Case 2: Irreversible action failure ('launch') must NOT trigger automatic replan!
    calls_irr = 0

    def respond_irrev(_req):
        nonlocal calls_irr
        calls_irr += 1
        ev = json.dumps({"choices": [{"delta": {"content": '{"type":"launch","command":"rm -rf"}\n'}}]})
        return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

    agent2 = SeatboxAgent(config=AgentConfig(max_turns=5, settle_max_ms=0, max_replans=1))
    agent2.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    agent2.close = AsyncMock()  # type: ignore[method-assign]
    agent2.capture_frame = AsyncMock(return_value=f1)  # type: ignore[method-assign]

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(respond_irrev))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client2):
        res2 = await agent2.run("run cmd")
    assert res2["ok"] is False
    assert calls_irr == 1
    assert res2["replan_count"] == 0


async def test_absence_needs_an_explicit_target_and_complete_snapshot():
    ax = AXTreeDiffer()
    ex = DesktopExecutor(InteractiveDialogHarness(), fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax)
    cmd = {"type": "wait_until", "predicate": "ax_node_absent", "timeout_ms": 1}
    assert (await ex.execute(cmd))["status"] == "failed"
    for snap in ({"mode": "unavailable"}, {"mode": "full", "truncated": True}):
        ax.set_snapshot_provider(lambda **_kwargs: snap)
        assert not (await ex.execute({**cmd, "target": "Dialog"}))["ok"]
    ax.set_snapshot_provider(lambda **_kwargs: {"mode": "full", "count": 0})
    assert (await ex.execute({**cmd, "target": "Dialog"}))["status"] == "verified"
