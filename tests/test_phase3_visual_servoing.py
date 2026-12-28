"""TDD tests for Phase 3 Task 4: Auto-baseline VisualCue, re-acquiring hold_and_track, and velocity-lead servo_target."""
from __future__ import annotations

import asyncio
import io
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from skydive.chunk_planner import LIVE_PROMPT, REACTION_PROMPT, _parse_steps_list
from skydive.fast_actor import ActorStep, FastActor
from skydive.native_client import RawFrame
from skydive.pointing import PointingResult
from skydive.reactive import VisualCue


def _encode_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_textured_target(size: int = 37, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patch = rng.integers(30, 235, (size, size, 3), dtype=np.uint8)
    im = Image.fromarray(patch, mode="RGB")
    dr = ImageDraw.Draw(im)
    dr.rectangle((2, 2, size - 3, size - 3), outline=(250, 210, 40), width=3)
    dr.line((4, size // 2, size - 5, size // 2), fill=(255, 255, 255), width=3)
    dr.line((size // 2, 4, size // 2, size - 5), fill=(30, 220, 240), width=3)
    return np.asarray(im, dtype=np.uint8)


def _draw_patch(canvas: np.ndarray, patch: np.ndarray, cx: int, cy: int) -> None:
    h, w = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    r_y, r_x = ph // 2, pw // 2
    y0, x0 = cy - r_y, cx - r_x
    y1, x1 = y0 + ph, x0 + pw
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        raise ValueError("patch out of bounds")
    canvas[y0:y1, x0:x1] = patch


def _dark_blue_frame(width: int = 240, height: int = 160, obj_box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[:, :] = (14, 24, 58)  # dark blue background
    if obj_box is not None:
        x1, y1, x2, y2 = obj_box
        arr[y1:y2, x1:x2] = (235, 240, 250)  # bright object
    return arr


@pytest.mark.asyncio
async def test_watch_trigger_auto_baseline_fires_without_rgb_color_guess():
    """Auto-baseline triggers on >6% deviation with color=None, stays quiet while lingering, and rearms on clear."""
    quiet = _dark_blue_frame()
    # ROI is [400, 400, 600, 600] -> x in [96, 144], y in [64, 96] (48x32 = 1536 px)
    # 20x16 bright object inside ROI = 320 px -> ~20.8% changed pixels (> 6%)
    entered = _dark_blue_frame(obj_box=(110, 72, 130, 88))
    outside = _dark_blue_frame(obj_box=(10, 10, 30, 26))

    # 1) Direct VisualCue check: auto baseline vs diff mode
    cue_auto = VisualCue((400, 400, 600, 600), threshold=0.06, color=None, baseline_mode="auto")
    cue_diff = VisualCue((400, 400, 600, 600), threshold=0.06, color=None, baseline_mode="diff")

    assert cue_auto.update(quiet) is False
    assert cue_diff.update(quiet) is False

    # Distant change ignored
    assert cue_auto.update(outside) is False
    assert cue_diff.update(outside) is False

    # First entry triggers both
    assert cue_auto.update(entered) is True
    assert cue_diff.update(entered) is True

    # Object lingers stationary for 6 frames: auto stays latched (no rearm, no fade), diff sees 0 delta & prematurely rearms
    for _ in range(6):
        assert cue_auto.update(entered) is False
        assert cue_diff.update(entered) is False

    # Object leaves (returns to dark-blue background):
    # - auto does NOT false-trigger on exit, and rearms cleanly
    # - diff falsely triggers on the exit transition!
    assert cue_auto.update(quiet) is False
    assert cue_diff.update(quiet) is True

    # Second entry triggers auto again!
    assert cue_auto.update(entered) is True

    # 2) End-to-end watch_trigger via FastActor using capture_raw() with color=None and baseline_mode="auto"
    seq = [quiet, outside, entered, entered, entered, entered, quiet, quiet, entered]

    class _RawCueSeat:
        width, height = 240, 160
        hypr = None

        def __init__(self) -> None:
            self.idx = 0
            self.raw_calls = 0
            self.jpeg_calls = 0
            self.keys: list[tuple[int, bool]] = []

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            self.raw_calls += 1
            await asyncio.sleep(0.012)
            rgb = seq[min(self.idx, len(seq) - 1)]
            self.idx += 1
            return RawFrame(rgb=rgb, mono_ms=time.monotonic() * 1000.0, width=self.width, height=self.height)

        async def capture(self, *args: Any, **kwargs: Any) -> Any:
            self.jpeg_calls += 1
            rgb = seq[min(self.idx, len(seq) - 1)]
            return SimpleNamespace(jpeg_bytes=_encode_jpeg(rgb), frame_hash="")

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((k, down))

    seat = _RawCueSeat()
    actor = FastActor(seat)
    step = ActorStep(
        "watch_trigger",
        watch_box=(400, 400, 600, 600),
        keys="1",
        color=None,
        threshold=0.06,
        baseline_mode="auto",
        repeat=2,
        interval_ms=40,
        track_timeout_ms=500,
    )
    res = await actor.run_chunk([step])
    assert res.ok
    assert seat.raw_calls >= len(seq)
    assert seat.jpeg_calls == 0
    # Fired twice: once on first entry, once on second entry (not while lingering, not on exit)
    assert seat.keys == [(2, True), (2, False), (2, True), (2, False)]


@pytest.mark.asyncio
async def test_hold_and_track_reacquires_after_lane_jump_using_label_or_template():
    """Abrupt 180px vertical lane jump re-locks within 3 frames via template search OR FastOCR without dropping button."""
    w, h = 320, 360
    patch = _make_textured_target(size=37, seed=19)

    def make_scene(cx: int, cy: int, alt_patch: np.ndarray | None = None) -> np.ndarray:
        bg = np.full((h, w, 3), (20, 26, 38), dtype=np.uint8)
        _draw_patch(bg, patch if alt_patch is None else alt_patch, cx, cy)
        return bg

    # Part A: 180px vertical jump (y=80 -> y=260), identical template -> coarse-to-fine template re-acquisition
    positions_a = [
        (140, 80),   # init frame
        (144, 80),   # normal local track
        (148, 80),   # normal local track
        (148, 260),  # jump frame 1 (+180px vertically -> far outside local window)
        (152, 260),  # jump frame 2 -> 2nd consecutive <0.4 triggers coarse-to-fine reacquire!
        (156, 260),  # jump frame 3 -> locked on new lane
        (160, 260),  # continuing on new lane
    ]
    frames_a = [make_scene(cx, cy) for cx, cy in positions_a]

    class _LaneSeat:
        width, height = w, h
        hypr = None

        def __init__(self, frames: list[np.ndarray]) -> None:
            self.frames = frames
            self.idx = 0
            self.moves: list[tuple[int, int, int]] = []  # (frame_idx, x, y)
            self.buttons: list[tuple[str, bool]] = []

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            await asyncio.sleep(0.005)
            rgb = self.frames[min(self.idx, len(self.frames) - 1)]
            self.idx += 1
            return RawFrame(rgb=rgb, mono_ms=time.monotonic() * 1000.0, width=self.width, height=self.height)

        async def capture(self, *args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(0.005)
            rgb = self.frames[min(self.idx, len(self.frames) - 1)]
            self.idx += 1
            return SimpleNamespace(jpeg_bytes=_encode_jpeg(rgb), frame_hash="")

        async def move_abs(self, x: int, y: int) -> None:
            self.moves.append((self.idx, x, y))

        async def button(self, btn: str, down: bool) -> None:
            self.buttons.append((btn, down))

    seat_a = _LaneSeat(frames_a)
    start_nx = 140 * 1000.0 / (w - 1)
    start_ny = 80 * 1000.0 / (h - 1)
    step_a = ActorStep(
        "hold_and_track",
        target=f"@xy:{start_nx:.2f},{start_ny:.2f}",
        track_timeout_ms=90,
    )
    res_a = await FastActor(seat_a).run_chunk([step_a])
    assert res_a.ok
    # Mouse button stayed held throughout re-acquisition and released cleanly once at end
    assert seat_a.buttons == [("left", True), ("left", False)]
    assert res_a.steps[0].detail.get("reacquires", 0) >= 1
    # Verify re-lock occurred within 3 frames of the jump (jump starts at idx=4, so idx <= 6)
    relock_moves_a = [m for m in seat_a.moves if abs(m[2] - 260) <= 8]
    assert relock_moves_a, f"Tracker never re-locked onto y=260; moves={seat_a.moves}"
    assert relock_moves_a[0][0] <= 6, f"Took >3 frames to re-lock after jump: {relock_moves_a[0]}"

    # Part B: 180px vertical jump + completely different appearance (template NCC fails) -> FastOCR reacquire_label fallback
    alt_patch = np.full((37, 37, 3), (40, 180, 90), dtype=np.uint8)
    alt_patch[10:27, 8:29] = (15, 30, 15)
    frames_b = [
        make_scene(140, 80),
        make_scene(144, 80),
        make_scene(220, 260, alt_patch=alt_patch),  # jump frame 1 (idx=3)
        make_scene(220, 260, alt_patch=alt_patch),  # jump frame 2 (idx=4) -> OCR reacquire
        make_scene(224, 260, alt_patch=alt_patch),  # jump frame 3 (idx=5) -> tracking refreshed template
        make_scene(228, 260, alt_patch=alt_patch),
    ]

    class _StubOCR:
        available = True

        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def locate_targets(self, _jpeg: bytes, labels: list[str]) -> list[PointingResult | None]:
            self.calls.append(list(labels))
            if labels == ["LANE_B"]:
                nx = 220 * 1000.0 / (w - 1)
                ny = 260 * 1000.0 / (h - 1)
                return [PointingResult(status="found", point=(nx, ny), source="fast_ocr", match_count=1)]
            return [None for _ in labels]

    seat_b = _LaneSeat(frames_b)
    stub_ocr = _StubOCR()
    step_b = ActorStep(
        "hold_and_track",
        target=f"@xy:{start_nx:.2f},{start_ny:.2f}",
        reacquire_label="LANE_B",
        track_timeout_ms=90,
    )
    res_b = await FastActor(seat_b, fast_ocr=stub_ocr).run_chunk([step_b])
    assert res_b.ok
    assert seat_b.buttons == [("left", True), ("left", False)]
    assert stub_ocr.calls, "Expected FastOCR reacquire_label fallback to be invoked"
    assert res_b.steps[0].detail.get("reacquires", 0) >= 1
    relock_moves_b = [m for m in seat_b.moves if abs(m[1] - 220) <= 12 and abs(m[2] - 260) <= 8]
    assert relock_moves_b, f"OCR re-acquisition did not move pointer to (220, 260); moves={seat_b.moves}"
    assert relock_moves_b[0][0] <= 5


@pytest.mark.asyncio
async def test_servo_target_leads_moving_object_and_fires_on_indicator_color():
    """Target moves at 120 px/s; servo_target uses capture_raw(), leads by vx*lead_ms (<6 px error), fires <30 ms."""
    w, h = 640, 360
    vx_true = 120.0  # px/s
    lead_ms = 80.0
    lead_px_true = vx_true * (lead_ms / 1000.0)  # 9.6 px
    start_x, start_y = 120.0, 180.0
    patch = _make_textured_target(size=39, seed=42)
    indicator_color = (30, 235, 80)

    class _MovingServoSeat:
        width, height = w, h
        hypr = None

        def __init__(self, *, fail_raw: bool = False) -> None:
            self.fail_raw = fail_raw
            self.t0: float | None = None
            self.indicator_shown_at: float | None = None
            self.raw_calls = 0
            self.jpeg_calls = 0
            self.moves: list[tuple[float, int, int]] = []
            self.keys: list[tuple[float, int, bool]] = []

        def _render(self, now: float) -> np.ndarray:
            if self.t0 is None:
                self.t0 = now
            elapsed = now - self.t0
            cx = int(round(min(w - 30, start_x + vx_true * elapsed)))
            cy = int(round(start_y))
            bg = np.full((h, w, 3), (18, 22, 34), dtype=np.uint8)
            _draw_patch(bg, patch, cx, cy)
            # Show bright green alignment indicator in watch_box [750, 50, 950, 250] after 180ms of motion
            if elapsed >= 0.18:
                if self.indicator_shown_at is None:
                    self.indicator_shown_at = now
                bg[30:80, 500:580] = indicator_color
            return bg

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            self.raw_calls += 1
            if self.fail_raw:
                raise RuntimeError("SHM raw capture unavailable")
            await asyncio.sleep(0.014)
            now = time.monotonic()
            return RawFrame(rgb=self._render(now), mono_ms=now * 1000.0, width=w, height=h)

        async def capture(self, *args: Any, **kwargs: Any) -> Any:
            self.jpeg_calls += 1
            await asyncio.sleep(0.014)
            now = time.monotonic()
            return SimpleNamespace(jpeg_bytes=_encode_jpeg(self._render(now)), frame_hash="")

        async def move_abs(self, x: int, y: int) -> None:
            self.moves.append((time.monotonic(), x, y))

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((time.monotonic(), k, down))

        async def modifiers(self, mask: int) -> None:
            pass

    seat = _MovingServoSeat(fail_raw=False)
    start_nx = start_x * 1000.0 / (w - 1)
    start_ny = start_y * 1000.0 / (h - 1)
    step = ActorStep(
        "servo_target",
        target=f"@xy:{start_nx:.2f},{start_ny:.2f}",
        watch_box=(750.0, 50.0, 950.0, 250.0),
        lead_ms=lead_ms,
        trigger_color=indicator_color,
        trigger_keys="space",
        repeat=1,
        cooldown_ms=100.0,
        min_ratio=0.06,
        tolerance=65,
        track_timeout_ms=1500.0,
    )
    res = await FastActor(seat).run_chunk([step])
    assert res.ok, f"servo_target failed: {res}"
    assert seat.raw_calls >= 5
    assert seat.jpeg_calls == 0
    assert seat.t0 is not None and seat.indicator_shown_at is not None

    # Verify pointer aimed ahead of true target position by vx * lead_ms (< 6 px error) after 3 warmup frames
    assert len(seat.moves) >= 6
    lead_errors: list[float] = []
    for t_mv, mx, my in seat.moves[4:]:
        true_x = start_x + vx_true * (t_mv - seat.t0)
        expected_aim_x = true_x + lead_px_true
        lead_errors.append(abs(mx - expected_aim_x))
        assert mx > true_x + 3.0, f"Pointer {mx} did not lead target {true_x:.1f}"
        assert abs(my - start_y) <= 6.0
    median_err = sorted(lead_errors)[len(lead_errors) // 2]
    assert median_err < 6.0, f"Median velocity-lead error {median_err:.2f}px >= 6px (errors={lead_errors})"

    # Verify trigger key fired within 30ms of indicator appearing and cleanly released
    assert [(k, d) for _, k, d in seat.keys] == [(57, True), (57, False)]
    reaction_ms = (seat.keys[0][0] - seat.indicator_shown_at) * 1000.0
    assert 0.0 <= reaction_ms < 30.0, f"Reaction latency {reaction_ms:.2f}ms >= 30ms"

    # Also verify seamless fallback when capture_raw() raises
    seat_fb = _MovingServoSeat(fail_raw=True)
    res_fb = await FastActor(seat_fb).run_chunk([step])
    assert res_fb.ok
    assert seat_fb.jpeg_calls >= 5
    assert [(k, d) for _, k, d in seat_fb.keys] == [(57, True), (57, False)]


@pytest.mark.asyncio
async def test_servo_target_cancellation_releases_keys_and_parses_in_planner():
    """CancelledError leaves zero held keys, and _parse_steps_list handles servo_target + JSON nulls cleanly."""
    w, h = 320, 200
    patch = _make_textured_target(size=35, seed=9)
    rgb = np.full((h, w, 3), (20, 24, 36), dtype=np.uint8)
    _draw_patch(rgb, patch, 160, 100)
    # Indicator immediately visible inside watch_box so trigger key presses right away
    rgb[10:60, 220:300] = (20, 240, 80)

    key_down_evt = asyncio.Event()

    class _CancelSeat:
        width, height = w, h
        hypr = None

        def __init__(self) -> None:
            self.keys: list[tuple[int, bool]] = []
            self.moves: list[tuple[int, int]] = []

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            await asyncio.sleep(0.002)
            return RawFrame(rgb=rgb, mono_ms=time.monotonic() * 1000.0, width=w, height=h)

        async def move_abs(self, x: int, y: int) -> None:
            self.moves.append((x, y))

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((k, down))
            if down:
                key_down_evt.set()
                # Yield long enough so cancellation arrives while key is held
                await asyncio.sleep(0.25)

        async def modifiers(self, mask: int) -> None:
            pass

    seat = _CancelSeat()
    actor = FastActor(seat)
    step = ActorStep(
        "servo_target",
        target="@xy:500,500",
        watch_box=(650.0, 0.0, 980.0, 350.0),
        trigger_color=(20, 240, 80),
        trigger_keys="space",
        repeat=3,
        track_timeout_ms=3000.0,
    )
    task = asyncio.create_task(actor.run_chunk([step]))
    await asyncio.wait_for(key_down_evt.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Every key pressed down must have a matching release -> zero held keys!
    held: set[int] = set()
    for code, down in seat.keys:
        if down:
            held.add(code)
        else:
            held.discard(code)
    assert seat.keys and not held, f"Keys left held after cancellation: {seat.keys}"

    # Verify _parse_steps_list parses servo_target, reacquire_label, baseline_mode, and JSON null values cleanly
    parsed = _parse_steps_list(
        [
            {
                "kind": "servo_target",
                "target": "@xy:300,400",
                "start_xy": [300, 400],
                "watch_box": [700, 100, 900, 300],
                "lead_ms": 95,
                "trigger_color": [30, 230, 70],
                "trigger_keys": ["space"],
                "reacquire_label": "TARGET",
                "baseline_mode": "auto",
                "cooldown_ms": 180,
                "min_ratio": 0.07,
                "tolerance": 60,
                "repeat": 2,
                "track_timeout_ms": 5000,
            },
            {
                "kind": "servo_target",
                "target": "@xy:500,500",
                "start_xy": None,
                "watch_box": None,
                "lead_ms": None,
                "trigger_color": None,
                "trigger_keys": None,
                "reacquire_label": None,
                "baseline_mode": None,
                "cooldown_ms": None,
                "min_ratio": None,
                "tolerance": None,
                "repeat": None,
                "track_timeout_ms": None,
                "sample_notes": None,
                "reset_on_pause_ms": None,
            },
            {
                "kind": "hold_and_track",
                "target": "@xy:400,500",
                "reacquire_label": "NODE_A",
            },
            {
                "kind": "watch_trigger",
                "watch_box": [400, 400, 600, 600],
                "keys": "1",
                "baseline_mode": "diff",
            },
        ],
        None,
    )
    assert len(parsed) == 4
    s0, s1, s2, s3 = parsed
    assert s0.kind == "servo_target"
    assert s0.lead_ms == 95.0
    assert s0.trigger_color == (30, 230, 70)
    assert s0.trigger_keys == ["space"]
    assert s0.reacquire_label == "TARGET"
    assert s0.baseline_mode == "auto"
    assert s0.cooldown_ms == 180.0
    assert s0.min_ratio == 0.07
    assert s0.tolerance == 60
    assert s0.repeat == 2

    assert s1.kind == "servo_target"
    assert s1.lead_ms == 80.0
    assert s1.trigger_color is None
    assert s1.trigger_keys == ""
    assert s1.reacquire_label == ""
    assert s1.baseline_mode == "auto"
    assert s1.repeat == 1
    assert s1.sample_notes == 0
    assert s1.reset_on_pause_ms == 0

    assert s2.kind == "hold_and_track" and s2.reacquire_label == "NODE_A"
    assert s3.kind == "watch_trigger" and s3.baseline_mode == "diff"

    # Planner prompts expose the new capabilities
    assert "servo_target" in REACTION_PROMPT and "servo_target" in LIVE_PROMPT
    assert "reacquire_label" in REACTION_PROMPT and "baseline_mode" in REACTION_PROMPT
