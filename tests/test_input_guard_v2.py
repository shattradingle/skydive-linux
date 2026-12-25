"""Tests for T0005: InputGuard v2 (mid-drag contention, focus watch, keyboard takeover, capabilities)."""
from __future__ import annotations

import time

import pytest

from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.hypr_ipc import HyprIPC
from skydive.input_guard import InputGuard, QuietPeriods, UserInputConflict
from skydive.runtime import build_runtime
from skydive.timing import FrameMeta, FrameSubmissionFence, epoch_ms, monotonic_ms


class _ContentionDesktop:
    width = 1920
    height = 1080

    class _Hypr:
        available = True
        event_socket_available = True

        def __init__(self) -> None:
            self.pos = (100, 100)
            self.win = "0xAAA"
            self.drift_on_move = 0
            self.focus_steal_on_move = 0
            self.move_calls = 0

        def cursor_pos(self):
            return self.pos

        def active_window(self):
            return {"address": self.win, "class": "app", "title": "Main", "at": [0, 0], "size": [800, 600]}

    def __init__(self) -> None:
        self.hypr = self._Hypr()
        self.buttons: list[tuple[str, bool]] = []
        self.moves: list[tuple[int, int]] = []

    async def move_abs(self, x: int, y: int) -> None:
        self.hypr.move_calls += 1
        self.moves.append((x, y))
        self.hypr.pos = (x, y)
        if self.hypr.drift_on_move and self.hypr.move_calls == self.hypr.drift_on_move:
            # Human yanks pointer away mid-drag!
            self.hypr.pos = (x + 250, y + 250)
        if self.hypr.focus_steal_on_move and self.hypr.move_calls == self.hypr.focus_steal_on_move:
            # External window steals focus mid-drag!
            self.hypr.win = "0xSTEAL"

    async def button(self, name: str, down: bool) -> None:
        self.buttons.append((name, down))

    async def key(self, _c: int, _d: bool) -> None:
        pass

    async def modifiers(self, _m: int) -> None:
        pass


@pytest.mark.asyncio
async def test_mid_drag_pointer_drift_aborts_under_100ms_and_releases_buttons():
    client = _ContentionDesktop()
    client.hypr.drift_on_move = 3  # drift on step 3 of balanced drag
    guard = InputGuard(quiet=QuietPeriods(pointer_ms=50, click_ms=50, keyboard_ms=50, drift_px=18))
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(press_ms=0))

    t0 = time.perf_counter()
    with pytest.raises(UserInputConflict, match="pointer"):
        await ex.execute({"type": "drag", "from": [100, 100], "to": [800, 800], "speed": "deliberate"})
    abort_ms = (time.perf_counter() - t0) * 1000.0

    assert abort_ms < 100.0, f"drag abort took {abort_ms:.1f}ms (>= 100ms)"
    assert guard.held_buttons == set()
    assert guard.takeover_active is True
    assert guard.takeover_source == "pointer"
    # Pressed once, released cleanly
    assert ("left", True) in client.buttons and ("left", False) in client.buttons


@pytest.mark.asyncio
async def test_mid_drag_focus_steal_and_hypr_socket2_event_lock_out_until_fresh_resume():
    client = _ContentionDesktop()
    client.hypr.focus_steal_on_move = 3
    guard = InputGuard()
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(press_ms=0))

    with pytest.raises(UserInputConflict, match="focus"):
        await ex.execute({"type": "drag", "from": [100, 100], "to": [800, 800], "speed": "deliberate"})
    assert guard.held_buttons == set()
    assert guard.takeover_active is True
    assert guard.takeover_source == "focus"

    # Parse Hyprland socket2 event stream directly
    g2 = InputGuard()
    g2.mark_synthetic_window("0xAAA")
    ev_name, ev_data = HyprIPC.parse_event_line("activewindowv2>>bbb")
    assert g2.observe_hypr_event(ev_name, ev_data) is True
    assert g2.takeover_active is True and g2.takeover_source == "focus"


@pytest.mark.asyncio
async def test_keyboard_takeover_blocks_mutations_and_rejects_stale_observation_resume():
    rt = build_runtime()
    rt.guard.mark_synthetic_cursor(200, 200)
    rt.guard.mark_human_activity("keyboard")
    assert rt.guard.takeover_active is True
    assert rt.guard.takeover_source == "keyboard"

    # Any click/key attempt raises UserInputConflict with 0 OS calls
    called = False

    async def fail_btn(*_a):
        nonlocal called
        called = True

    rt.client.button = fail_btn  # type: ignore[method-assign]
    with pytest.raises(UserInputConflict, match="keyboard"):
        await rt.executor.execute({"type": "click", "x": 500, "y": 500})
    assert called is False

    # Stale observation rejected by resume_after_takeover
    old_frame = FrameMeta(1, 1, 1000, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, "h1", b"\xff\xd8\xff\xd9")
    old_obs = rt.observations.record(old_frame)
    rt.fence.advance()
    bad_res = rt.resume_after_takeover(old_obs.observation_id)
    assert bad_res["ok"] is False and bad_res["status"] == "blocked"
    assert rt.guard.takeover_active is True

    # Fresh observation clears lockout cleanly (recorded with current epoch & active window, as skydive_snapshot does)
    cur_win = rt.client.hypr.active_window() if rt.client.hypr.available else None
    fresh_frame = FrameMeta(2, rt.fence.generation, epoch_ms() + 10, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, "h2", b"\xff\xd8\xff\xd9")
    fresh_obs = rt.observations.record(fresh_frame, window=cur_win)
    ok_res = rt.resume_after_takeover(fresh_obs.observation_id)
    assert ok_res["ok"] is True and ok_res["takeover_active"] is False
    assert rt.guard.takeover_source == ""


def test_input_guard_capabilities_reports_honest_signals():
    g = InputGuard()
    caps = g.capabilities(hypr_available=True, event_socket_available=True, keyboard_signal=False)
    assert caps["pointer_drift"] is True
    assert caps["focus_watch"] is True
    assert caps["keyboard_signal"] is False
    assert caps["isolated_seat_recommended"] is True
