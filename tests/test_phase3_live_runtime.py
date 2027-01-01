"""TDD tests for Phase 3 Task 6: LiveMotorController concurrent execution & <50ms barge-in."""
from __future__ import annotations

import asyncio
import gc
import io
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from seatbox.fast_actor import ActorRunResult, ActorStep, FastActor
from seatbox.live_runtime import InterruptReceipt, LiveMotorController, _ensure_client_ready
from seatbox.native_client import NativeWaylandClient, RawFrame


def _make_rgb(width: int = 240, height: int = 160, cx: int = 120, cy: int = 80) -> np.ndarray:
    im = Image.new("RGB", (width, height), (20, 24, 38))
    dr = ImageDraw.Draw(im)
    dr.rectangle((cx - 14, cy - 12, cx + 14, cy + 12), fill=(240, 82, 36))
    dr.line((cx - 6, cy, cx + 6, cy), fill=(255, 255, 255), width=3)
    return np.asarray(im, dtype=np.uint8)


def _encode_jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class _InstrumentedSeat:
    """Mock Wayland seat recording exact chronological input events and held-input balances."""

    width = 240
    height = 160
    hypr = None

    def __init__(
        self,
        *,
        frame_delay_s: float = 0.004,
        with_release_all: bool = False,
        key_down_delay_s: float = 0.0,
    ) -> None:
        self._rgb = _make_rgb(self.width, self.height)
        self._jpeg = _encode_jpeg(self._rgb)
        self._frame_delay_s = frame_delay_s
        self._key_down_delay_s = key_down_delay_s
        self.events: list[tuple[float, str, Any]] = []
        self.held_buttons: dict[str, int] = {}
        self.held_keys: dict[int, int] = {}
        self.held_mods: int = 0
        self.max_button_depth: int = 0
        self.max_key_depth: int = 0
        self.had_negative_balance: bool = False
        self.first_button_down = asyncio.Event()
        self.first_key_down = asyncio.Event()
        self.release_all_calls: int = 0
        if with_release_all:
            self.release_all = self._release_all_impl  # type: ignore[method-assign]

    async def capture_raw(self, scale: float = 1.0) -> RawFrame:
        await asyncio.sleep(self._frame_delay_s)
        return RawFrame(rgb=self._rgb, mono_ms=time.monotonic() * 1000.0, width=self.width, height=self.height)

    async def capture(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(self._frame_delay_s)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def capture_region(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(self._frame_delay_s)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append((time.monotonic(), "move_abs", (int(x), int(y))))

    async def button(self, name: str, down: bool) -> None:
        self.events.append((time.monotonic(), "button", (name, bool(down))))
        cur = self.held_buttons.get(name, 0)
        if down:
            cur += 1
            self.held_buttons[name] = cur
            self.max_button_depth = max(self.max_button_depth, cur)
            self.first_button_down.set()
        else:
            cur -= 1
            if cur < 0:
                self.had_negative_balance = True
            self.held_buttons[name] = cur

    async def key(self, code: int, down: bool) -> None:
        self.events.append((time.monotonic(), "key", (int(code), bool(down))))
        cur = self.held_keys.get(code, 0)
        if down:
            cur += 1
            self.held_keys[code] = cur
            self.max_key_depth = max(self.max_key_depth, cur)
            self.first_key_down.set()
            if self._key_down_delay_s > 0:
                await asyncio.sleep(self._key_down_delay_s)
        else:
            cur -= 1
            if cur < 0:
                self.had_negative_balance = True
            self.held_keys[code] = cur

    async def modifiers(self, mask: int) -> None:
        self.events.append((time.monotonic(), "modifiers", int(mask)))
        self.held_mods = int(mask)

    async def _release_all_impl(self) -> dict[str, Any]:
        self.release_all_calls += 1
        self.events.append((time.monotonic(), "release_all", None))
        b_rel = sum(v for v in self.held_buttons.values() if v > 0)
        k_rel = sum(v for v in self.held_keys.values() if v > 0)
        for b in list(self.held_buttons):
            if self.held_buttons[b] > 0:
                self.held_buttons[b] = 0
        for k in list(self.held_keys):
            if self.held_keys[k] > 0:
                self.held_keys[k] = 0
        had_mods = self.held_mods != 0
        self.held_mods = 0
        return {"ok": True, "buttons_released": b_rel, "keys_released": k_rel, "mods_cleared": had_mods}

    def total_held_buttons(self) -> int:
        return sum(self.held_buttons.values())

    def total_held_keys(self) -> int:
        return sum(self.held_keys.values())


@pytest.mark.asyncio
async def test_barge_in_cancels_running_hold_and_track_under_50ms_and_releases_button():
    """Start 5s hold_and_track, barge in with click after 40ms; release <50ms strictly before click move_abs."""
    seat = _InstrumentedSeat(frame_delay_s=0.004)
    actor = FastActor(seat)
    ctrl = LiveMotorController(actor)

    hold_step = ActorStep("hold_and_track", target="@xy:500,500", track_timeout_ms=5000.0)
    t_sub = time.monotonic()
    job1 = await ctrl.submit([hold_step], replace=True)
    # submit() must be non-blocking (returns immediately while hold_and_track runs in background)
    assert (time.monotonic() - t_sub) * 1000.0 < 30.0
    assert isinstance(job1, str) and job1

    await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
    await asyncio.sleep(0.04)
    assert ctrl.active_state()["running"] is True
    assert ctrl.active_state()["job_id"] == job1
    assert seat.total_held_buttons() == 1

    # Barge in with a click at a distinct screen target (900, 200 -> pixel (216, 32))
    click_step = ActorStep("click", target="@xy:900,200")
    t_barge = time.monotonic()
    job2 = await ctrl.submit([click_step], replace=True, reason="barge_click")
    barge_latency_ms = (time.monotonic() - t_barge) * 1000.0
    assert job2 != job1
    assert barge_latency_ms < 50.0, f"Barge-in took {barge_latency_ms:.2f}ms (>= 50ms)"

    res2 = await ctrl.wait_current(timeout=2.0)
    assert res2 is not None and res2.ok

    # Verify exact chronological ordering:
    # hold_and_track press -> hold_and_track release -> click move_abs(216, 32) -> click press -> click release
    btn_events = [(i, ev) for i, ev in enumerate(seat.events) if ev[1] == "button"]
    assert len(btn_events) == 4, f"Expected 4 button events (hold down/up + click down/up), got {btn_events}"
    assert [ev[2] for _, ev in btn_events] == [
        ("left", True),
        ("left", False),
        ("left", True),
        ("left", False),
    ]
    hold_release_idx = btn_events[1][0]
    click_press_idx = btn_events[2][0]

    # Click's move_abs to (216, 32) MUST occur strictly after hold_and_track released left button
    click_moves = [
        i for i, ev in enumerate(seat.events)
        if ev[1] == "move_abs" and abs(ev[2][0] - 216) <= 2 and abs(ev[2][1] - 32) <= 2
    ]
    assert click_moves, f"Click move_abs not found in events: {seat.events}"
    assert hold_release_idx < click_moves[0] < click_press_idx, (
        f"Release ({hold_release_idx}) must precede click move ({click_moves[0]}) and press ({click_press_idx})"
    )
    assert seat.total_held_buttons() == 0
    assert seat.max_button_depth == 1
    assert not seat.had_negative_balance


@pytest.mark.asyncio
async def test_rapid_double_interrupt_never_leaves_stuck_key_or_button():
    """Launch hold_key('s', 3000) and fire rapid interrupt()/submit() bursts; final balance is strictly 0."""
    seat = _InstrumentedSeat(frame_delay_s=0.003)
    actor = FastActor(seat)
    ctrl = LiveMotorController(actor)

    await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=3000.0)], replace=True)
    await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)
    assert seat.total_held_keys() == 1

    # Fire 3 rapid interrupts + rapid replacement hold_keys + final double interrupt
    r1 = await ctrl.interrupt("rapid_1")
    r2 = await ctrl.interrupt("rapid_2")
    assert isinstance(r1, InterruptReceipt)
    assert r1.interrupted is True and r1.released is True and r1.latency_ms < 50.0
    assert r2.interrupted is False and r2.job_id is None and r2.released is True and r2.latency_ms < 20.0

    # Launch and immediately hammer with concurrent interrupts + replacement submits
    await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=3000.0)], replace=True)
    await asyncio.sleep(0.01)
    results = await asyncio.gather(
        ctrl.interrupt("burst_a"),
        ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=3000.0)], replace=True),
        ctrl.interrupt("burst_b"),
        ctrl.interrupt("burst_c"),
    )
    assert any(isinstance(r, InterruptReceipt) and r.released for r in results)

    # One final idempotent interrupt to settle if submit won the last lock slot
    final_r = await ctrl.interrupt("final_settle")
    assert final_r.released is True
    assert ctrl.active_state()["running"] is False
    assert seat.total_held_keys() == 0
    assert seat.total_held_buttons() == 0
    assert seat.max_key_depth <= 1
    assert seat.max_button_depth <= 1
    assert not seat.had_negative_balance


@pytest.mark.asyncio
async def test_barge_in_interrupts_draw_path_and_releases_before_next_action():
    """Start long draw_path, barge in with click; left button release fires strictly before click move_abs/press."""
    seat = _InstrumentedSeat(frame_delay_s=0.003)
    actor = FastActor(seat)
    ctrl = LiveMotorController(actor)

    draw_step = ActorStep(
        "draw_path",
        points=[(100.0, 100.0), (500.0, 500.0), (900.0, 800.0)],
        drag_duration_ms=3000.0,
    )
    await ctrl.submit([draw_step], replace=True)
    await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
    await asyncio.sleep(0.025)
    assert seat.total_held_buttons() == 1

    # Barge in with click at (100, 900) -> pixel (24, 144)
    t0 = time.monotonic()
    await ctrl.submit([ActorStep("click", target="@xy:100,900")], replace=True, reason="barge_draw")
    assert (time.monotonic() - t0) * 1000.0 < 50.0

    res = await ctrl.wait_current(timeout=2.0)
    assert res is not None and res.ok

    btn_events = [(i, ev) for i, ev in enumerate(seat.events) if ev[1] == "button"]
    assert [ev[2] for _, ev in btn_events] == [
        ("left", True),
        ("left", False),
        ("left", True),
        ("left", False),
    ]
    draw_release_idx = btn_events[1][0]
    click_press_idx = btn_events[2][0]
    click_moves = [
        i for i, ev in enumerate(seat.events)
        if ev[1] == "move_abs" and abs(ev[2][0] - 24) <= 2 and abs(ev[2][1] - 144) <= 2
    ]
    assert click_moves
    assert draw_release_idx < click_moves[0] < click_press_idx
    assert seat.total_held_buttons() == 0
    assert seat.max_button_depth == 1
    assert not seat.had_negative_balance


@pytest.mark.asyncio
async def test_concurrent_submit_and_interrupt_serialized_with_no_overlap():
    """Concurrent gather(submit, submit, interrupt, submit) executes strictly serialized with zero overlap."""
    seat = _InstrumentedSeat(frame_delay_s=0.004)
    actor = FastActor(seat)

    # Spy on FastActor.run_chunk concurrency to assert max simultaneous in-flight == 1
    in_flight = 0
    max_in_flight = 0
    orig_run_chunk = actor.run_chunk

    async def _guarded_run_chunk(steps: list[ActorStep]) -> ActorRunResult:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            return await orig_run_chunk(steps)
        finally:
            in_flight -= 1

    actor.run_chunk = _guarded_run_chunk  # type: ignore[method-assign]
    ctrl = LiveMotorController(actor)

    await asyncio.gather(
        ctrl.submit([ActorStep("hold_and_track", target="@xy:500,500", track_timeout_ms=2000.0)], replace=True),
        ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=2000.0)], replace=True),
        ctrl.interrupt("concurrent_stop"),
        ctrl.submit([ActorStep("draw_path", points=[(100.0, 100.0), (800.0, 800.0)], drag_duration_ms=2000.0)], replace=True),
        ctrl.submit([ActorStep("click", target="@xy:250,250")], replace=True),
    )

    await ctrl.interrupt("cleanup")
    assert max_in_flight <= 1, f"Detected overlapping motor executions: max_in_flight={max_in_flight}"
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert seat.max_button_depth <= 1
    assert seat.max_key_depth <= 1
    assert not seat.had_negative_balance


@pytest.mark.asyncio
async def test_active_state_and_on_complete_and_close():
    """Verify active_state(), wait_current(), sync/async on_complete safety, job_id isolation, and close()."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)

    completed_log: list[tuple[str, bool]] = []

    async def _on_complete(job_id: str, result: ActorRunResult | None) -> None:
        completed_log.append((job_id, bool(result and result.ok)))
        if len(completed_log) == 2:
            raise RuntimeError("boom in callback should not crash controller")

    ctrl = LiveMotorController(actor, on_complete=_on_complete)

    # Initial idle state
    st0 = ctrl.active_state()
    assert st0 == {
        "running": False,
        "job_id": None,
        "started_mono_ms": None,
        "step_kinds": [],
        "last_result": None,
        "last_error": None,
        "interrupt_count": 0,
        "completed_count": 0,
        "closed": False,
    }
    assert await ctrl.wait_current() is None

    # Normal completion
    j1 = await ctrl.submit([ActorStep("click", target="@xy:300,300")])
    res1 = await ctrl.wait_current(timeout=2.0)
    assert res1 is not None and res1.ok
    assert completed_log == [(j1, True)]
    st1 = ctrl.active_state()
    assert st1["running"] is False
    assert st1["job_id"] is None
    assert st1["completed_count"] == 1
    assert st1["last_result"] is res1
    assert st1["last_error"] is None

    # Start long hold, inspect running state, then interrupt -> cancelled job must NOT fire on_complete or clobber last_result
    j2 = await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=3000.0)], replace=True)
    await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)
    st_run = ctrl.active_state()
    assert st_run["running"] is True
    assert st_run["job_id"] == j2
    assert isinstance(st_run["started_mono_ms"], float) and st_run["started_mono_ms"] > 0
    assert st_run["step_kinds"] == ["hold_key"]

    receipt = await ctrl.interrupt("stop_hold")
    assert receipt.interrupted is True
    assert receipt.job_id == j2
    assert receipt.reason == "stop_hold"
    assert receipt.released is True
    assert receipt.latency_ms < 50.0
    assert completed_log == [(j1, True)]  # cancelled j2 did NOT fire on_complete
    st2 = ctrl.active_state()
    assert st2["interrupt_count"] == 1
    assert st2["completed_count"] == 1
    assert st2["last_result"] is res1  # preserved, not overwritten by cancelled j2

    # Second normal completion where on_complete raises -> controller survives cleanly
    j3 = await ctrl.submit([ActorStep("click", target="@xy:400,400")])
    res3 = await ctrl.wait_current(timeout=2.0)
    assert res3 is not None and res3.ok
    assert len(completed_log) == 2 and completed_log[1] == (j3, True)
    assert ctrl.active_state()["completed_count"] == 2
    assert ctrl.active_state()["last_result"] is res3

    # Active job interrupted by close(), and subsequent submit() rejected
    seat.first_key_down.clear()
    j4 = await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=3000.0)])
    await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)
    close_receipt = await ctrl.close()
    assert close_receipt.interrupted is True
    assert close_receipt.job_id == j4
    assert close_receipt.released is True
    assert ctrl.active_state()["closed"] is True
    assert ctrl.active_state()["running"] is False
    assert seat.total_held_keys() == 0

    # Idempotent second close
    close_receipt2 = await ctrl.close()
    assert close_receipt2.interrupted is False
    assert close_receipt2.released is True

    # Submit after close raises RuntimeError
    with pytest.raises(RuntimeError, match="closed"):
        await ctrl.submit([ActorStep("click", target="@xy:500,500")])

    # Sync on_complete callback + run_chunk exception records last_error without crashing loop
    sync_seen: list[tuple[str, ActorRunResult | None]] = []

    class _FailingOnceActor:
        client = seat

        def __init__(self) -> None:
            self.calls = 0

        def abort(self) -> None:
            pass

        async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
            self.calls += 1
            if self.calls == 1:
                raise ValueError("simulated motor fault")
            return ActorRunResult(ok=True, status="completed")

    ctrl_sync = LiveMotorController(_FailingOnceActor(), on_complete=lambda jid, res: sync_seen.append((jid, res)))
    jf = await ctrl_sync.submit([ActorStep("click", target="@xy:100,100")])
    assert await ctrl_sync.wait_current(timeout=1.0) is None
    assert ctrl_sync.active_state()["last_error"] == "ValueError: simulated motor fault"
    assert ctrl_sync.active_state()["completed_count"] == 0
    assert sync_seen == [(jf, None)]

    jok = await ctrl_sync.submit([ActorStep("click", target="@xy:100,100")])
    res_ok = await ctrl_sync.wait_current(timeout=1.0)
    assert res_ok is not None and res_ok.ok
    assert ctrl_sync.active_state()["last_error"] is None
    assert ctrl_sync.active_state()["completed_count"] == 1
    assert sync_seen[-1][0] == jok and sync_seen[-1][1] is res_ok


@pytest.mark.asyncio
async def test_replace_false_queues_without_blocking_barge_in():
    """replace=False awaits running job sequentially without holding transition lock against replace=True/interrupt."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)
    ctrl = LiveMotorController(actor)

    # Part A: Sequential queueing when uninterrupted
    await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=40.0)], replace=True)
    t0 = time.monotonic()
    j_next = await ctrl.submit([ActorStep("click", target="@xy:500,500")], replace=False)
    waited_ms = (time.monotonic() - t0) * 1000.0
    assert waited_ms >= 25.0  # waited for 40ms hold_key to finish before spawning click
    res = await ctrl.wait_current(timeout=2.0)
    assert res is not None and res.ok and j_next
    assert seat.total_held_keys() == 0 and seat.total_held_buttons() == 0

    # Part B: replace=False waiting on a long job must NOT block an urgent interrupt() barge-in
    seat.first_key_down.clear()
    await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=4000.0)], replace=True)
    await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)

    queued_waiter = asyncio.create_task(
        ctrl.submit([ActorStep("click", target="@xy:600,600")], replace=False)
    )
    await asyncio.sleep(0.015)
    assert not queued_waiter.done()

    t_int = time.monotonic()
    receipt = await ctrl.interrupt("urgent_barge")
    int_ms = (time.monotonic() - t_int) * 1000.0
    assert receipt.interrupted is True and receipt.released is True
    assert int_ms < 50.0, f"replace=False blocked interrupt() for {int_ms:.2f}ms"

    # Queued waiter can now proceed cleanly after the interrupted job released
    await asyncio.wait_for(queued_waiter, timeout=1.0)
    res_q = await ctrl.wait_current(timeout=2.0)
    assert res_q is not None and res_q.ok
    assert seat.total_held_keys() == 0 and seat.total_held_buttons() == 0


@pytest.mark.asyncio
async def test_barge_in_during_fast_actor_drag_and_type_text_releases_inputs():
    """Cancelling FastActor mid-drag (even during post-mousedown pause) or mid-type_text releases all inputs."""
    # 1) Drag cancellation right after mouse button down (during the 15ms hold before first move)
    seat_drag = _InstrumentedSeat(frame_delay_s=0.002)
    ctrl_drag = LiveMotorController(FastActor(seat_drag))
    await ctrl_drag.submit(
        [ActorStep("drag", target="@xy:200,200", drag_to="@xy:800,800", drag_steps=20, drag_duration_ms=2000.0)],
        replace=True,
    )
    await asyncio.wait_for(seat_drag.first_button_down.wait(), timeout=1.0)
    r_drag = await ctrl_drag.interrupt("cancel_drag_early")
    assert r_drag.interrupted is True and r_drag.released is True and r_drag.latency_ms < 50.0
    assert seat_drag.total_held_buttons() == 0
    assert not seat_drag.had_negative_balance

    # 2) type_text cancellation while a shifted character key is pressed down
    seat_type = _InstrumentedSeat(frame_delay_s=0.002, key_down_delay_s=0.05)
    ctrl_type = LiveMotorController(FastActor(seat_type))
    await ctrl_type.submit([ActorStep("type_text", text="ABCDEF", instant_paste=False)], replace=True)
    await asyncio.wait_for(seat_type.first_key_down.wait(), timeout=1.0)
    r_type = await ctrl_type.interrupt("cancel_type_mid_key")
    assert r_type.interrupted is True and r_type.released is True and r_type.latency_ms < 50.0
    assert seat_type.total_held_keys() == 0
    assert seat_type.held_mods == 0
    assert not seat_type.had_negative_balance


@pytest.mark.asyncio
async def test_release_all_barrier_and_caller_cancel_safety():
    """client.release_all() safety barrier runs on interrupt/timeout, and cancelling interrupt() caller stays safe."""
    # Part A: Client with release_all() gets barrier called on interrupt
    seat = _InstrumentedSeat(frame_delay_s=0.003, with_release_all=True)
    ctrl = LiveMotorController(FastActor(seat))
    await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=3000.0)], replace=True)
    await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)
    r = await ctrl.interrupt("barrier_check")
    assert r.interrupted is True and r.released is True and r.latency_ms < 50.0
    assert seat.release_all_calls == 1
    assert seat.total_held_keys() == 0

    # Part B: Stuck task that ignores cancellation times out -> release_all() barrier still releases inputs!
    class _StuckActor:
        def __init__(self, client: Any) -> None:
            self.client = client
            self.started = asyncio.Event()
            self.release_gate = asyncio.Event()

        def abort(self) -> None:
            pass

        async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
            await self.client.button("left", True)
            self.started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                # Simulate slow/hung cleanup exceeding release_timeout_s
                await self.release_gate.wait()
                raise
            return ActorRunResult(ok=True, status="completed")

    seat_stuck = _InstrumentedSeat(with_release_all=True)
    stuck_actor = _StuckActor(seat_stuck)
    ctrl_stuck = LiveMotorController(stuck_actor, release_timeout_s=0.025)
    await ctrl_stuck.submit([ActorStep("hold_and_track", target="@xy:500,500")])
    await asyncio.wait_for(stuck_actor.started.wait(), timeout=1.0)
    assert seat_stuck.total_held_buttons() == 1

    r_stuck = await ctrl_stuck.interrupt("force_timeout")
    assert r_stuck.interrupted is True
    assert r_stuck.released is False  # task did NOT unwind, so controller refuses to claim released=True
    assert ctrl_stuck.active_state()["running"] is True
    assert seat_stuck.release_all_calls == 1
    assert seat_stuck.total_held_buttons() == 0
    stuck_actor.release_gate.set()
    await asyncio.sleep(0.01)
    assert ctrl_stuck.active_state()["running"] is False

    # Part C: If the caller of interrupt() itself is cancelled mid-wait, the motor task still finishes & releases
    seat_cc = _InstrumentedSeat(with_release_all=True)
    cc_started = asyncio.Event()
    cc_allow_finish = asyncio.Event()

    class _SlowCleanupActor:
        def __init__(self, client: Any) -> None:
            self.client = client

        def abort(self) -> None:
            pass

        async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
            await self.client.button("left", True)
            cc_started.set()
            try:
                await asyncio.sleep(5.0)
            finally:
                await cc_allow_finish.wait()
                await self.client.button("left", False)
            return ActorRunResult(ok=True, status="completed")

    ctrl_cc = LiveMotorController(_SlowCleanupActor(seat_cc), release_timeout_s=0.25)
    await ctrl_cc.submit([ActorStep("hold_and_track", target="@xy:500,500")])
    await asyncio.wait_for(cc_started.wait(), timeout=1.0)

    interrupt_caller = asyncio.create_task(ctrl_cc.interrupt("outer_cancel"))
    await asyncio.sleep(0.01)
    interrupt_caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await interrupt_caller

    # Now let the slow cleanup finish; detached cleanup ensures button is released & controller becomes idle
    cc_allow_finish.set()
    await asyncio.sleep(0.03)
    assert seat_cc.total_held_buttons() == 0
    assert ctrl_cc.active_state()["running"] is False
    assert seat_cc.release_all_calls == 1

    # Part D: Caller C1 of interrupt() cancelled, then C2 immediately submits replacement hold -> C1 cleanup must NOT release C2's hold
    seat_handoff = _InstrumentedSeat(with_release_all=True)
    h1_started = asyncio.Event()
    h1_allow_finish = asyncio.Event()
    h2_started = asyncio.Event()

    class _HandoffActor:
        def __init__(self, client: Any) -> None:
            self.client = client
            self.run_no = 0

        def abort(self) -> None:
            pass

        async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
            self.run_no += 1
            cur = self.run_no
            await self.client.button("left", True)
            if cur == 1:
                h1_started.set()
                try:
                    await asyncio.sleep(5.0)
                finally:
                    await h1_allow_finish.wait()
                    await self.client.button("left", False)
            else:
                h2_started.set()
                try:
                    await asyncio.sleep(5.0)
                finally:
                    await self.client.button("left", False)
            return ActorRunResult(ok=True, status="completed")

    ctrl_h = LiveMotorController(_HandoffActor(seat_handoff), release_timeout_s=0.25)
    await ctrl_h.submit([ActorStep("hold_and_track", target="@xy:500,500")])
    await asyncio.wait_for(h1_started.wait(), timeout=1.0)

    c1 = asyncio.create_task(ctrl_h.interrupt("c1_cancelled"))
    await asyncio.sleep(0.01)
    c1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await c1

    # C2 barges in immediately while job 1 is still finishing cleanup
    c2_sub = asyncio.create_task(ctrl_h.submit([ActorStep("hold_and_track", target="@xy:500,500")], replace=True))
    await asyncio.sleep(0.01)
    h1_allow_finish.set()
    await asyncio.wait_for(c2_sub, timeout=1.0)
    await asyncio.wait_for(h2_started.wait(), timeout=1.0)
    await asyncio.sleep(0.02)

    # Job 2 must STILL be holding left button (C1's cleanup did not spuriously invoke release_all!)
    assert seat_handoff.total_held_buttons() == 1
    assert seat_handoff.release_all_calls == 1
    await ctrl_h.close()
    assert seat_handoff.total_held_buttons() == 0


@pytest.mark.asyncio
async def test_submit_applies_region_without_mutating_caller_steps():
    """submit(steps, region=...) scopes steps with region=None without mutating caller ActorStep instances."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    ctrl = LiveMotorController(FastActor(seat))
    step = ActorStep("click", target="@xy:500,500")
    assert step.region is None

    await ctrl.submit([step], region=(20, 40, 100, 80))
    res = await ctrl.wait_current(timeout=2.0)
    assert res is not None and res.ok
    assert step.region is None  # original step not mutated
    # (500, 500) in region (20, 40, 100, 80) -> (70, 80)
    moves = [ev[2] for ev in seat.events if ev[1] == "move_abs"]
    assert moves and abs(moves[-1][0] - 70) <= 1 and abs(moves[-1][1] - 80) <= 1


class _NativeWaylandMockSeat(_InstrumentedSeat):
    """NativeWaylandClient-faithful mock that kills proc (proc = None) on mid-I/O CancelledError."""

    def __init__(self, *, frame_delay_s: float = 0.004, key_down_delay_s: float = 0.0) -> None:
        super().__init__(
            frame_delay_s=frame_delay_s,
            with_release_all=True,
            key_down_delay_s=key_down_delay_s,
        )
        self.proc: Any = SimpleNamespace(returncode=None, pid=1001)
        self.start_calls: int = 0
        self.abort_proc_calls: int = 0

    async def start(self) -> dict[str, Any]:
        self.start_calls += 1
        self.proc = SimpleNamespace(returncode=None, pid=1001 + self.start_calls)
        return {"ok": True}

    def _abort_proc(self) -> None:
        self.abort_proc_calls += 1
        self.proc = None
        for b in list(self.held_buttons):
            self.held_buttons[b] = 0
        for k in list(self.held_keys):
            self.held_keys[k] = 0
        self.held_mods = 0

    def _require_proc(self) -> None:
        if self.proc is None or getattr(self.proc, "returncode", None) is not None:
            raise RuntimeError("seatbox_wl process is not running")

    async def capture_raw(self, scale: float = 1.0) -> RawFrame:
        self._require_proc()
        try:
            return await super().capture_raw(scale=scale)
        except asyncio.CancelledError:
            self._abort_proc()
            raise

    async def capture(self, *args: Any, **kwargs: Any) -> Any:
        self._require_proc()
        try:
            return await super().capture(*args, **kwargs)
        except asyncio.CancelledError:
            self._abort_proc()
            raise

    async def capture_region(self, *args: Any, **kwargs: Any) -> Any:
        self._require_proc()
        try:
            return await super().capture_region(*args, **kwargs)
        except asyncio.CancelledError:
            self._abort_proc()
            raise

    async def move_abs(self, x: int, y: int) -> None:
        self._require_proc()
        await super().move_abs(x, y)

    async def button(self, name: str, down: bool) -> None:
        self._require_proc()
        await super().button(name, down)

    async def key(self, code: int, down: bool) -> None:
        self._require_proc()
        try:
            await super().key(code, down)
        except asyncio.CancelledError:
            self._abort_proc()
            raise

    async def modifiers(self, mask: int) -> None:
        self._require_proc()
        await super().modifiers(mask)


@pytest.mark.asyncio
async def test_native_wayland_cooperative_abort_preserves_proc_and_forced_cancel_auto_restarts():
    """Cooperative abort exits hold_and_track/hold_key without killing proc; forced cancel auto-restarts proc."""
    # Part A: Cooperative abort exits hold_and_track and hold_key cleanly without triggering _abort_proc()
    seat = _NativeWaylandMockSeat(frame_delay_s=0.004)
    actor = FastActor(seat)
    ctrl = LiveMotorController(actor)

    await ctrl.submit([ActorStep("hold_and_track", target="@xy:500,500", track_timeout_ms=5000.0)], replace=True)
    await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
    await asyncio.sleep(0.015)

    r1 = await ctrl.interrupt("coop_hold_and_track")
    assert r1.interrupted is True and r1.released is True and r1.latency_ms < 50.0
    assert seat.abort_proc_calls == 0
    assert seat.proc is not None
    assert seat.start_calls == 0
    assert seat.total_held_buttons() == 0

    # hold_key wakes immediately via _abort_event in <10ms without task.cancel()
    seat.first_key_down.clear()
    await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=4000.0)], replace=True)
    await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)

    r2 = await ctrl.interrupt("coop_hold_key")
    assert r2.interrupted is True and r2.released is True and r2.latency_ms < 20.0
    assert seat.abort_proc_calls == 0
    assert seat.proc is not None
    assert seat.total_held_keys() == 0

    # Part B: Forced cancel mid-I/O kills proc (proc = None) -> submit(replace=True) auto-restarts via client.start()
    seat2 = _NativeWaylandMockSeat(frame_delay_s=0.004, key_down_delay_s=0.08)
    actor2 = FastActor(seat2)
    ctrl2 = LiveMotorController(actor2, cooperative_grace_s=0.005, release_timeout_s=0.1)

    await ctrl2.submit([ActorStep("type_text", text="ABCDEF", instant_paste=False)], replace=True)
    await asyncio.wait_for(seat2.first_key_down.wait(), timeout=1.0)

    # Replacement barge-in must escalate to task.cancel() (killing proc mid-key I/O), then auto-restart proc
    await ctrl2.submit([ActorStep("click", target="@xy:700,400")], replace=True, reason="force_barge")
    assert seat2.abort_proc_calls == 1
    assert seat2.start_calls == 1
    assert seat2.proc is not None

    res = await ctrl2.wait_current(timeout=2.0)
    assert res is not None and res.ok
    assert seat2.total_held_buttons() == 0
    assert seat2.total_held_keys() == 0


@pytest.mark.asyncio
async def test_submit_replace_raises_and_never_overlaps_when_old_task_refuses_to_unwind():
    """submit(replace=True) raises RuntimeError and never spawns a second concurrent motor task if old job hangs."""
    seat = _InstrumentedSeat(with_release_all=True)
    in_flight = 0
    max_in_flight = 0
    started = asyncio.Event()
    release_gate = asyncio.Event()

    class _RefuseUnwindActor:
        def __init__(self) -> None:
            self.client = seat
            self.runs = 0

        def abort(self) -> None:
            pass

        async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
            nonlocal in_flight, max_in_flight
            self.runs += 1
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await self.client.button("left", True)
                started.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    await release_gate.wait()
                    raise
                return ActorRunResult(ok=True, status="completed")
            finally:
                in_flight -= 1

    actor = _RefuseUnwindActor()
    ctrl = LiveMotorController(actor, release_timeout_s=0.025)

    await ctrl.submit([ActorStep("hold_and_track", target="@xy:500,500")], replace=True)
    await asyncio.wait_for(started.wait(), timeout=1.0)

    with pytest.raises(RuntimeError, match="failed to unwind/release cleanly"):
        await ctrl.submit([ActorStep("click", target="@xy:200,200")], replace=True)

    # Second motor job was NEVER spawned!
    assert actor.runs == 1
    assert max_in_flight == 1
    assert ctrl.active_state()["running"] is True

    # Once the hung task actually finishes unwinding, controller recovers cleanly
    release_gate.set()
    await asyncio.sleep(0.02)
    assert ctrl.active_state()["running"] is False

    # Replacement now succeeds without overlap
    j2 = await ctrl.submit([ActorStep("click", target="@xy:200,200")], replace=True)
    assert j2 == "motor-2"
    await ctrl.close()
    assert max_in_flight == 1


@pytest.mark.asyncio
async def test_safe_release_all_error_and_return_value_handling():
    """_safe_release_all() handles RuntimeError/TimeoutError/TypeError, sync release_all(), and {'ok': False}."""
    class _DummyActor:
        def __init__(self, client: Any) -> None:
            self.client = client

        def abort(self) -> None:
            pass

        async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
            return ActorRunResult(ok=True, status="completed")

    # 1) Async RuntimeError
    async def _raise_rt() -> None:
        raise RuntimeError("broken pipe")

    ctrl_rt = LiveMotorController(_DummyActor(SimpleNamespace(release_all=_raise_rt)))
    assert await ctrl_rt._safe_release_all() is False

    # 2) Async TimeoutError
    async def _hang() -> None:
        await asyncio.sleep(5.0)

    ctrl_to = LiveMotorController(_DummyActor(SimpleNamespace(release_all=_hang)), release_timeout_s=0.015)
    assert await ctrl_to._safe_release_all() is False

    # 3) Sync TypeError (e.g. wrong signature / unexpected internal error)
    def _raise_te() -> None:
        raise TypeError("bad signature")

    ctrl_te = LiveMotorController(_DummyActor(SimpleNamespace(release_all=_raise_te)))
    assert await ctrl_te._safe_release_all() is False

    # 4) Sync release_all returning True / None / False / {'ok': False}
    sync_calls = 0

    def _sync_ok() -> dict[str, Any]:
        nonlocal sync_calls
        sync_calls += 1
        return {"ok": True}

    ctrl_sync = LiveMotorController(_DummyActor(SimpleNamespace(release_all=_sync_ok)))
    assert await ctrl_sync._safe_release_all() is True
    assert sync_calls == 1

    ctrl_false = LiveMotorController(_DummyActor(SimpleNamespace(release_all=lambda: False)))
    assert await ctrl_false._safe_release_all() is False

    async def _async_ok_false() -> dict[str, Any]:
        return {"ok": False, "error": "seat_busy"}

    ctrl_ok_false = LiveMotorController(_DummyActor(SimpleNamespace(release_all=_async_ok_false)))
    assert await ctrl_ok_false._safe_release_all() is False


@pytest.mark.asyncio
async def test_async_on_complete_survives_gc_and_reentrant_submit_interrupt_without_deadlock():
    """Async on_complete stays strongly referenced across gc.collect() and can re-entrantly submit/interrupt."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)
    cb_entered = asyncio.Event()
    cb_resume = asyncio.Event()
    cb_finished = asyncio.Event()
    reentrant_jobs: list[str] = []
    ctrl_holder: list[LiveMotorController] = []

    async def _reentrant_cb(job_id: str, result: ActorRunResult | None) -> None:
        if job_id == "motor-1":
            cb_entered.set()
            await cb_resume.wait()
            ctrl = ctrl_holder[0]
            j2 = await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=2000.0)], replace=True)
            reentrant_jobs.append(j2)
            r = await ctrl.interrupt("reentrant_stop")
            assert r.released is True
            cb_finished.set()

    ctrl = LiveMotorController(actor, on_complete=_reentrant_cb)
    ctrl_holder.append(ctrl)

    j1 = await ctrl.submit([ActorStep("click", target="@xy:300,300")], replace=True)
    assert j1 == "motor-1"
    res1 = await ctrl.wait_current(timeout=2.0)
    assert res1 is not None and res1.ok

    await asyncio.wait_for(cb_entered.wait(), timeout=1.0)
    # Trigger multiple GC passes while async on_complete is suspended; tracked task must NOT be collected!
    gc.collect()
    gc.collect()
    cb_resume.set()

    await asyncio.wait_for(cb_finished.wait(), timeout=2.0)
    assert reentrant_jobs == ["motor-2"]
    assert ctrl.active_state()["running"] is False
    assert seat.total_held_keys() == 0


@pytest.mark.asyncio
async def test_interrupt_cancelled_during_release_all_completes_barrier_before_replacement():
    """If interrupt() caller is cancelled mid-release_all(), replacement submit() awaits barrier completion first."""
    release_entered = asyncio.Event()
    release_allow_finish = asyncio.Event()
    order: list[str] = []
    release_all_calls = 0

    class _BarrierSeat(_InstrumentedSeat):
        def __init__(self) -> None:
            super().__init__(frame_delay_s=0.002, with_release_all=False)

        async def release_all(self) -> dict[str, Any]:
            nonlocal release_all_calls
            release_all_calls += 1
            order.append("release_all_start")
            release_entered.set()
            await release_allow_finish.wait()
            order.append("release_all_end")
            return await self._release_all_impl()

        async def move_abs(self, x: int, y: int) -> None:
            order.append(f"move_abs:{x},{y}")
            await super().move_abs(x, y)

    seat = _BarrierSeat()
    ctrl = LiveMotorController(FastActor(seat), release_timeout_s=0.5)

    await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=3000.0)], replace=True)
    await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)

    # Start interrupt() and cancel its caller strictly while inside release_all()
    int_caller = asyncio.create_task(ctrl.interrupt("outer_cancelled_in_release"))
    await asyncio.wait_for(release_entered.wait(), timeout=1.0)
    int_caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await int_caller

    # Immediately submit replacement while release_all() is STILL in flight
    sub_task = asyncio.create_task(
        ctrl.submit([ActorStep("click", target="@xy:800,200")], replace=True, reason="after_cancel")
    )
    await asyncio.sleep(0.015)
    # Replacement MUST NOT have spawned/moved while release_all() is still blocked
    assert not sub_task.done()
    assert not any(ev.startswith("move_abs:") for ev in order)

    # Unblock release_all(); replacement now completes strictly AFTER release_all_end
    release_allow_finish.set()
    j2 = await asyncio.wait_for(sub_task, timeout=1.0)
    assert j2 == "motor-2"
    res2 = await ctrl.wait_current(timeout=2.0)
    assert res2 is not None and res2.ok

    # Let any orphan cleanup settle and verify no spurious second release_all() or double interrupt count
    await asyncio.sleep(0.02)
    assert release_all_calls == 1
    assert ctrl.active_state()["interrupt_count"] == 1
    rel_end_idx = order.index("release_all_end")
    first_move_idx = next(i for i, ev in enumerate(order) if ev.startswith("move_abs:"))
    assert rel_end_idx < first_move_idx
    assert seat.total_held_keys() == 0 and seat.total_held_buttons() == 0


@pytest.mark.asyncio
async def test_close_immediately_unblocks_replace_false_waiter_on_hung_task():
    """close() arriving while submit(replace=False) waits on a hung task unblocks waiter immediately."""
    seat = _InstrumentedSeat(with_release_all=True)
    started = asyncio.Event()
    release_gate = asyncio.Event()

    class _HungActor:
        client = seat

        def abort(self) -> None:
            pass

        async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
            started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                await release_gate.wait()
                raise
            return ActorRunResult(ok=True, status="completed")

    ctrl = LiveMotorController(_HungActor(), release_timeout_s=0.3)
    await ctrl.submit([ActorStep("hold_key", keys="s", hold_ms=3000.0)], replace=True)
    await asyncio.wait_for(started.wait(), timeout=1.0)

    waiter = asyncio.create_task(ctrl.submit([ActorStep("click", target="@xy:500,500")], replace=False))
    await asyncio.sleep(0.015)
    assert not waiter.done()

    t_close = time.monotonic()
    close_task = asyncio.create_task(ctrl.close("shutdown"))
    with pytest.raises(RuntimeError, match="closed"):
        await asyncio.wait_for(waiter, timeout=0.1)
    unblock_ms = (time.monotonic() - t_close) * 1000.0
    # Waiter woke up immediately without waiting for close()'s 300ms release_timeout_s!
    assert unblock_ms < 80.0

    release_gate.set()
    await asyncio.wait_for(close_task, timeout=1.0)


@pytest.mark.asyncio
async def test_press_chord_finally_releases_all_modifiers_best_effort_and_reraises_first():
    """_press_chord finally: attempts every modifier release even if modifiers(0) or an earlier release fails."""
    released_keys: list[int] = []
    mod_calls: list[int] = []

    class _FaultyModSeat(_InstrumentedSeat):
        async def modifiers(self, mask: int) -> None:
            mod_calls.append(mask)
            if mask == 0:
                raise RuntimeError("modifiers_zero_failed")

        async def key(self, code: int, down: bool) -> None:
            if not down:
                released_keys.append(code)
                if len(released_keys) == 2:
                    raise ValueError("second_release_failed")
            await super().key(code, down)

    actor = FastActor(_FaultyModSeat())
    with pytest.raises(RuntimeError, match="modifiers_zero_failed"):
        await actor._press_chord(["ctrl", "shift", "c"], hold_ms=1.0)

    assert mod_calls[-1] == 0
    # Main key ('c') + BOTH modifiers (shift, ctrl) must all have been attempted for release!
    assert len(released_keys) == 3


@pytest.mark.asyncio
async def test_pre_start_cancellation_race_executes_zero_inputs_for_replaced_job():
    """Back-to-back submit(steps1) then submit(steps2, replace=True) before T1 ticks executes 0 inputs for steps1."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)
    run_chunk_calls: list[list[str]] = []
    orig_run_chunk = actor.run_chunk

    async def _spied_run_chunk(steps: list[ActorStep]) -> ActorRunResult:
        run_chunk_calls.append([f"{s.kind}:{s.target or s.keys}" for s in steps])
        return await orig_run_chunk(steps)

    actor.run_chunk = _spied_run_chunk  # type: ignore[method-assign]
    ctrl = LiveMotorController(actor)

    steps1 = [
        ActorStep("hold_key", keys="a", hold_ms=1000.0),
        ActorStep("click", target="@xy:100,100"),
    ]
    steps2 = [ActorStep("click", target="@xy:900,800")]

    # Back-to-back submits with ZERO event-loop yields between them so T1 has not ticked yet
    j1 = await ctrl.submit(steps1, replace=True)
    j2 = await ctrl.submit(steps2, replace=True, reason="immediate_replace")
    assert j1 != j2

    res2 = await ctrl.wait_current(timeout=2.0)
    assert res2 is not None and res2.ok

    # steps1 MUST NEVER have entered FastActor.run_chunk() and MUST have emitted 0 OS inputs
    assert run_chunk_calls == [["click:@xy:900,800"]]
    assert not any(ev[1] == "key" for ev in seat.events), f"Replaced job leaked key events: {seat.events}"
    moves = [ev[2] for ev in seat.events if ev[1] == "move_abs"]
    assert moves, "Expected steps2 click move_abs"
    assert all(abs(x - 216) <= 2 and abs(y - 128) <= 2 for x, y in moves), f"Unexpected move targets: {moves}"
    assert [ev[2] for ev in seat.events if ev[1] == "button"] == [("left", True), ("left", False)]
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert ctrl.active_state()["completed_count"] == 1
    assert ctrl.active_state()["interrupt_count"] == 1


@pytest.mark.asyncio
async def test_interrupt_recovers_aborted_wayland_client_and_serializes_concurrent_start(
    monkeypatch: pytest.MonkeyPatch,
):
    """interrupt() auto-restarts aborted Wayland client, _ensure_client_ready serializes start, and start() is idempotent."""
    # Part A: Forced cancel mid-key I/O during interrupt() (not submit()) auto-restarts client via start()
    seat = _NativeWaylandMockSeat(frame_delay_s=0.004, key_down_delay_s=0.08)
    ctrl = LiveMotorController(FastActor(seat), cooperative_grace_s=0.005, release_timeout_s=0.1)

    await ctrl.submit([ActorStep("type_text", text="ABCDEF", instant_paste=False)], replace=True)
    await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)

    receipt = await ctrl.interrupt("stop_mid_key")
    assert receipt.interrupted is True
    assert receipt.released is True
    assert seat.abort_proc_calls == 1
    assert seat.start_calls == 1
    assert seat.proc is not None
    # Client is immediately usable after interrupt()
    frame = await seat.capture_raw(scale=1.0)
    assert frame.width == seat.width

    # Part B: Concurrent _ensure_client_ready(client) calls serialize through per-client lock (single start())
    slow_start_calls = 0

    class _SlowStartSeat(_NativeWaylandMockSeat):
        async def start(self) -> dict[str, Any]:
            nonlocal slow_start_calls
            slow_start_calls += 1
            await asyncio.sleep(0.02)
            return await super().start()

    slow_seat = _SlowStartSeat()
    slow_seat.proc = None
    results = await asyncio.gather(
        _ensure_client_ready(slow_seat),
        _ensure_client_ready(slow_seat),
        _ensure_client_ready(slow_seat),
    )
    assert slow_start_calls == 1
    assert results.count(True) == 1
    assert slow_seat.proc is not None

    # Part C: Real NativeWaylandClient.start() serializes concurrent calls without double-spawning subprocess
    spawn_calls = 0

    async def _fake_exec(*args: Any, **kwargs: Any) -> Any:
        nonlocal spawn_calls
        spawn_calls += 1
        await asyncio.sleep(0.015)
        return SimpleNamespace(returncode=None, pid=5000 + spawn_calls, stderr=None, stdin=None, stdout=None)

    wl = NativeWaylandClient(binary_path="/bin/true", env={"WAYLAND_DISPLAY": "wayland-test"})
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    async def _fake_ping() -> dict[str, Any]:
        return {"ok": True, "w": 1280, "h": 720, "has_screencopy": True, "has_pointer": True, "has_keyboard": True}

    wl.ping = _fake_ping  # type: ignore[method-assign]
    r_a, r_b = await asyncio.gather(wl.start(), wl.start())
    assert spawn_calls == 1
    assert r_a["ok"] is True and r_b["ok"] is True
    assert wl.proc is not None
    await ctrl.close()
