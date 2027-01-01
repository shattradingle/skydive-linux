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

from seatbox.chunk_planner import LIVE_PROMPT, REACTION_PROMPT, _parse_steps_list
from seatbox.fast_actor import ActorStep, FastActor
from seatbox.keymap import parse_key_spec
from seatbox.native_client import RawFrame
from seatbox.pointing import PointingResult
from seatbox.reactive import VisualCue, _normalize_key_specs
from seatbox.tracking import coarse_to_fine_template_search, tracking_backend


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


@pytest.mark.asyncio
async def test_mid_run_raw_to_scaled_capture_fallback_preserves_geometry_and_stops_retrying_invalid_raw():
    """Mid-run capture_raw() -> scaled capture() fallback preserves tracker/baseline geometry and disables bad raw."""
    # Part A: servo_target starts on 320x200 capture_raw(), drops mid-run to 213x133 scaled JPEG capture()
    w, h = 320, 200
    patch = _make_textured_target(size=35, seed=31)
    indicator_color = (30, 235, 80)

    class _MidDropServoSeat:
        width, height = w, h
        hypr = None

        def __init__(self) -> None:
            self.raw_calls = 0
            self.jpeg_calls = 0
            self.capture_scales: list[float] = []
            self.step_i = 0
            self.moves: list[tuple[int, int]] = []
            self.keys: list[tuple[int, bool]] = []

        def _render(self, idx: int) -> np.ndarray:
            cx = min(w - 30, 100 + idx * 4)
            bg = np.full((h, w, 3), (18, 22, 34), dtype=np.uint8)
            _draw_patch(bg, patch, cx, 100)
            if idx >= 4:
                bg[16:64, 245:305] = indicator_color
            return bg

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            self.raw_calls += 1
            if self.raw_calls >= 3:
                raise RuntimeError("SHM dropped mid-run")
            await asyncio.sleep(0.01)
            rgb = self._render(self.step_i)
            self.step_i += 1
            return RawFrame(rgb=rgb, mono_ms=time.monotonic() * 1000.0, width=w, height=h)

        async def capture(self, *args: Any, **kwargs: Any) -> Any:
            self.jpeg_calls += 1
            self.capture_scales.append(float(kwargs.get("scale", 1.0)))
            await asyncio.sleep(0.01)
            rgb = self._render(self.step_i)
            self.step_i += 1
            # Deliberately return a 0.6667x scaled JPEG to verify resize back to initial (h, w)
            scaled = Image.fromarray(rgb, mode="RGB").resize((213, 133), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            scaled.save(buf, format="JPEG", quality=88)
            return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

        async def move_abs(self, x: int, y: int) -> None:
            self.moves.append((x, y))

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((k, down))

        async def modifiers(self, mask: int) -> None:
            pass

    seat_a = _MidDropServoSeat()
    start_nx = 100 * 1000.0 / (w - 1)
    start_ny = 100 * 1000.0 / (h - 1)
    step_a = ActorStep(
        "servo_target",
        target=f"@xy:{start_nx:.2f},{start_ny:.2f}",
        watch_box=(750.0, 50.0, 960.0, 350.0),
        trigger_color=indicator_color,
        trigger_keys="space",
        repeat=1,
        track_timeout_ms=1000.0,
    )
    res_a = await FastActor(seat_a).run_chunk([step_a])
    assert res_a.ok, f"Mid-run fallback crashed or timed out: {res_a}"
    assert seat_a.raw_calls == 3  # 2 good + 1 failure, then disabled
    assert seat_a.jpeg_calls >= 3
    assert all(sc == 1.0 for sc in seat_a.capture_scales)
    assert seat_a.keys == [(57, True), (57, False)]

    # Part B: watch_trigger auto-baseline where capture_raw() returns empty array mid-run -> disabled immediately
    quiet = _dark_blue_frame(width=240, height=160)
    entered = _dark_blue_frame(width=240, height=160, obj_box=(110, 72, 130, 88))

    class _EmptyRawWatchSeat:
        width, height = 240, 160
        hypr = None

        def __init__(self) -> None:
            self.raw_calls = 0
            self.jpeg_calls = 0
            self.keys: list[tuple[int, bool]] = []

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            self.raw_calls += 1
            await asyncio.sleep(0.005)
            if self.raw_calls == 1:
                return RawFrame(rgb=quiet, mono_ms=time.monotonic() * 1000.0, width=240, height=160)
            return RawFrame(rgb=np.empty((0, 0, 3), dtype=np.uint8), mono_ms=time.monotonic() * 1000.0, width=0, height=0)

        async def capture(self, *args: Any, **kwargs: Any) -> Any:
            self.jpeg_calls += 1
            await asyncio.sleep(0.005)
            src = quiet if self.jpeg_calls == 1 else entered
            scaled = Image.fromarray(src, mode="RGB").resize((160, 106), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            scaled.save(buf, format="JPEG", quality=90)
            return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((k, down))

    seat_b = _EmptyRawWatchSeat()
    step_b = ActorStep(
        "watch_trigger",
        watch_box=(400, 400, 600, 600),
        keys="1",
        color=None,
        threshold=0.06,
        baseline_mode="auto",
        repeat=1,
        track_timeout_ms=500,
    )
    res_b = await FastActor(seat_b).run_chunk([step_b])
    assert res_b.ok, f"watch_trigger fallback failed: {res_b}"
    assert seat_b.raw_calls == 2  # frame 1 ok, frame 2 empty -> _raw_unavailable=True, never retried
    assert seat_b.jpeg_calls >= 2
    assert seat_b.keys == [(2, True), (2, False)]


@pytest.mark.asyncio
async def test_privacy_mask_invoked_on_capture_raw_init_and_reacquire():
    """Privacy masking must run on encoded JPEGs from capture_raw() on both init targeting and OCR reacquire."""
    w, h = 320, 360
    patch = _make_textured_target(size=37, seed=13)
    alt_patch = np.full((37, 37, 3), (40, 180, 90), dtype=np.uint8)
    alt_patch[10:27, 8:29] = (15, 30, 15)

    def make_scene(cx: int, cy: int, p: np.ndarray) -> np.ndarray:
        bg = np.full((h, w, 3), (20, 26, 38), dtype=np.uint8)
        _draw_patch(bg, p, cx, cy)
        return bg

    frames = [
        make_scene(140, 80, patch),
        make_scene(144, 80, patch),
        make_scene(220, 260, alt_patch),
        make_scene(220, 260, alt_patch),
        make_scene(224, 260, alt_patch),
    ]

    class _MaskSeat:
        width, height = w, h
        hypr = None

        def __init__(self) -> None:
            self.idx = 0
            self.moves: list[tuple[int, int]] = []
            self.buttons: list[tuple[str, bool]] = []

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            await asyncio.sleep(0.005)
            rgb = frames[min(self.idx, len(frames) - 1)]
            self.idx += 1
            return RawFrame(rgb=rgb, mono_ms=time.monotonic() * 1000.0, width=w, height=h)

        async def move_abs(self, x: int, y: int) -> None:
            self.moves.append((x, y))

        async def button(self, btn: str, down: bool) -> None:
            self.buttons.append((btn, down))

    sentinel = b"MASKED_JPEG_TAG:"
    mask_calls: list[tuple[int, Any]] = []
    ocr_seen_masked: list[tuple[list[str], bool]] = []

    class _SpyOCR:
        available = True

        def locate_targets(self, jpeg: bytes, labels: list[str]) -> list[PointingResult | None]:
            ocr_seen_masked.append((list(labels), jpeg.startswith(sentinel)))
            if labels == ["INIT_TARGET"]:
                nx = 140 * 1000.0 / (w - 1)
                ny = 80 * 1000.0 / (h - 1)
                return [PointingResult(status="found", point=(nx, ny), source="fast_ocr", match_count=1)]
            if labels == ["REACQ_TARGET"]:
                nx = 220 * 1000.0 / (w - 1)
                ny = 260 * 1000.0 / (h - 1)
                return [PointingResult(status="found", point=(nx, ny), source="fast_ocr", match_count=1)]
            return [None for _ in labels]

    seat = _MaskSeat()
    actor = FastActor(seat, fast_ocr=_SpyOCR())

    def _spy_mask(jpeg: bytes, region: Any) -> bytes:
        mask_calls.append((len(jpeg), region))
        return sentinel + jpeg

    actor._apply_privacy_mask = _spy_mask  # type: ignore[method-assign]
    step = ActorStep(
        "hold_and_track",
        target="INIT_TARGET",
        reacquire_label="REACQ_TARGET",
        track_timeout_ms=90,
    )
    res = await actor.run_chunk([step])
    assert res.ok
    assert len(mask_calls) >= 2, f"Expected privacy mask on both init and reacquire; calls={mask_calls}"
    assert (["INIT_TARGET"], True) in ocr_seen_masked
    assert (["REACQ_TARGET"], True) in ocr_seen_masked


@pytest.mark.asyncio
async def test_safety_guard_blocks_reacquire_label_and_chrome_guard_enforced_under_capture_raw():
    """reacquire_label is gated by ActionSafetyGuard, and @xy header chrome guard + malformed @xy work under capture_raw."""
    w, h = 320, 200
    rgb = np.full((h, w, 3), (24, 28, 40), dtype=np.uint8)
    _draw_patch(rgb, _make_textured_target(size=35, seed=5), 160, 100)

    class _GuardSeat:
        width, height = w, h
        hypr = None

        def __init__(self) -> None:
            self.moves: list[tuple[int, int]] = []
            self.buttons: list[tuple[str, bool]] = []
            self.keys: list[tuple[int, bool]] = []

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            return RawFrame(rgb=rgb, mono_ms=time.monotonic() * 1000.0, width=w, height=h)

        async def move_abs(self, x: int, y: int) -> None:
            self.moves.append((x, y))

        async def button(self, btn: str, down: bool) -> None:
            self.buttons.append((btn, down))

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((k, down))

    # 1) Dangerous reacquire_label blocked before any input on both hold_and_track and servo_target
    for kind in ("hold_and_track", "servo_target"):
        seat = _GuardSeat()
        actor = FastActor(seat)
        res = await actor.run_chunk([
            ActorStep(kind, target="@xy:500,500", reacquire_label="Delete account", track_timeout_ms=200)
        ])
        assert res.status == "blocked_safety" and res.review_prompt
        assert not seat.moves and not seat.buttons and not seat.keys

    # 2) @xy:950,30 top-header chrome guard enforced under capture_raw() (non-empty JPEG supplied to OCR)
    class _ChromeOCR:
        available = True

        def __init__(self) -> None:
            self.extracted_sizes: list[int] = []
            self.locate_sizes: list[int] = []

        def extract_text(self, jpeg: bytes) -> str:
            self.extracted_sizes.append(len(jpeg))
            return "Exit"

        def locate_targets(self, jpeg: bytes, labels: list[str]) -> list[PointingResult | None]:
            self.locate_sizes.append(len(jpeg))
            return [PointingResult(status="not_found", reason="missing") for _ in labels]

    for kind in ("hold_and_track", "servo_target"):
        seat = _GuardSeat()
        ocr = _ChromeOCR()
        actor = FastActor(seat, fast_ocr=ocr, guard_session_chrome=True)
        actor._active_goal = "track the moving target on canvas"
        res = await actor.run_chunk([ActorStep(kind, target="@xy:950,30", track_timeout_ms=200)])
        assert not res.ok
        assert res.steps[0].status == "blocked_chrome"
        assert ocr.extracted_sizes and ocr.extracted_sizes[0] > 0
        assert not seat.moves and not seat.buttons

    # 3) Malformed "@xy:bad" lazily encodes JPEG instead of passing empty b"" to OCR
    seat_bad = _GuardSeat()
    ocr_bad = _ChromeOCR()
    actor_bad = FastActor(seat_bad, fast_ocr=ocr_bad)
    res_bad = await actor_bad.run_chunk([ActorStep("hold_and_track", target="@xy:bad", track_timeout_ms=200)])
    assert not res_bad.ok
    assert res_bad.steps[0].status == "not_found"
    assert ocr_bad.locate_sizes and ocr_bad.locate_sizes[0] > 0


@pytest.mark.asyncio
async def test_servo_target_subms_bursts_duplicate_frames_and_auto_baseline_without_trigger_color():
    """Sub-ms bursts & 120/60 Hz duplicate frames do not freeze or oscillate velocity; auto-baseline fires w/o color."""
    w, h = 640, 360
    vx_true = 160.0  # px/s
    lead_ms = 80.0
    lead_px_true = vx_true * (lead_ms / 1000.0)  # 12.8 px
    start_x, start_y = 100.0, 180.0
    patch = _make_textured_target(size=39, seed=77)

    # Synthetic schedule:
    # - frame 0: t=0.0ms (init)
    # - frames 1..3: sub-ms burst (+0.4ms each) at t=0.4, 0.8, 1.2ms (must NOT freeze velocity!)
    # - frames 4..23: 120 Hz capture (8.33ms steps) of a 60 Hz display (16.67ms refresh -> every 2nd frame identical!)
    schedule_ms: list[tuple[float, float]] = [(0.0, 0.0)]  # (capture_ms, display_quantized_ms)
    schedule_ms.extend([(0.4, 0.0), (0.8, 0.0), (1.2, 0.0)])
    for k in range(1, 23):
        cap_ms = k * (1000.0 / 120.0)
        disp_ms = (k // 2) * (1000.0 / 60.0)
        schedule_ms.append((cap_ms, disp_ms))

    class _BurstDupSeat:
        width, height = w, h
        hypr = None

        def __init__(self) -> None:
            self.idx = 0
            self.base_mono_ms = time.monotonic() * 1000.0
            self.frame_cache: dict[float, np.ndarray] = {}
            self.moves: list[tuple[int, int, int]] = []  # (idx, mx, my)
            self.keys: list[tuple[int, bool]] = []

        def _render(self, disp_ms: float, *, cue_on: bool) -> np.ndarray:
            key = disp_ms + (1e6 if cue_on else 0.0)
            if key not in self.frame_cache:
                cx = int(round(min(w - 30, start_x + vx_true * (disp_ms / 1000.0))))
                bg = np.full((h, w, 3), (14, 24, 58), dtype=np.uint8)
                _draw_patch(bg, patch, cx, int(round(start_y)))
                if cue_on:
                    bg[30:80, 500:580] = (235, 240, 250)  # bright cue inside watch_box (no trigger_color needed)
                self.frame_cache[key] = bg
            return self.frame_cache[key]

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            i = min(self.idx, len(schedule_ms) - 1)
            cap_ms, disp_ms = schedule_ms[i]
            cue_on = i >= len(schedule_ms) - 2
            self.idx += 1
            return RawFrame(
                rgb=self._render(disp_ms, cue_on=cue_on),
                mono_ms=self.base_mono_ms + cap_ms,
                width=w,
                height=h,
            )

        async def move_abs(self, x: int, y: int) -> None:
            self.moves.append((self.idx, x, y))

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((k, down))

        async def modifiers(self, mask: int) -> None:
            pass

    seat = _BurstDupSeat()
    start_nx = start_x * 1000.0 / (w - 1)
    start_ny = start_y * 1000.0 / (h - 1)
    step = ActorStep(
        "servo_target",
        target=f"@xy:{start_nx:.2f},{start_ny:.2f}",
        watch_box=(750.0, 50.0, 950.0, 250.0),
        lead_ms=lead_ms,
        trigger_color=None,
        baseline_mode="auto",
        trigger_keys=[" "],  # literal spacebar preserved!
        repeat=1,
        track_timeout_ms=1500.0,
    )
    res = await FastActor(seat).run_chunk([step])
    assert res.ok, f"servo_target auto-baseline burst/dup failed: {res}"
    # Auto-baseline fired spacebar without needing trigger_color
    assert seat.keys == [(57, True), (57, False)]

    # Verify velocity did NOT freeze at 0 and did NOT oscillate wildly across duplicate frames
    detail = res.steps[0].detail
    vx_est = float(detail.get("vx_px_s", 0.0))
    assert abs(vx_est - vx_true) <= 35.0, f"Estimated vx={vx_est} drifted too far from {vx_true}"

    # Check steady-state lead offsets on frames after warmup (idx >= 10): smooth positive lead, zero drops back to 0
    leads: list[float] = []
    for idx, mx, my in seat.moves:
        if idx < 10:
            continue
        _, disp_ms = schedule_ms[min(idx - 1, len(schedule_ms) - 1)]
        true_x = start_x + vx_true * (disp_ms / 1000.0)
        leads.append(mx - true_x)
        assert abs(my - start_y) <= 4.0
    assert len(leads) >= 6
    assert min(leads) >= lead_px_true * 0.55, f"Velocity dipped/froze on duplicate frame: leads={leads}"
    assert max(leads) - min(leads) <= 6.0, f"Wild duplicate-frame oscillation detected: leads={leads}"


def test_coarse_to_fine_template_search_distinguishes_red_vs_blue_on_jpeg_bytes(monkeypatch: pytest.MonkeyPatch):
    """Pin BGR->RGB channel ordering: search on JPEG bytes must pick red target over identical-silhouette blue twin."""
    import seatbox.tracking as tracking_mod

    h, w = 200, 340
    size = 37
    # Build two twins with identical grayscale luminance/structure by swapping R and B channels around a textured core
    rng = np.random.default_rng(123)
    base_luma = rng.integers(35, 110, (size, size), dtype=np.uint8)
    red_patch = np.stack([base_luma, base_luma, base_luma], axis=-1).copy()
    blue_patch = red_patch.copy()

    # Add distinct colored geometric features (red target vs blue distractor)
    red_patch[4:size - 4, 4:size - 4] = (210, 55, 35)
    red_patch[10:27, 10:27] = (245, 195, 45)
    red_patch[15:22, 6:31] = (230, 35, 35)

    blue_patch[4:size - 4, 4:size - 4] = (35, 55, 210)
    blue_patch[10:27, 10:27] = (45, 195, 245)
    blue_patch[15:22, 6:31] = (35, 35, 230)

    scene = np.full((h, w, 3), (24, 24, 24), dtype=np.uint8)
    _draw_patch(scene, blue_patch, 90, 100)   # distractor on the left
    _draw_patch(scene, red_patch, 245, 100)   # true target on the right
    scene_jpeg = _encode_jpeg(scene, quality=95)

    tmpl_gray = (
        (
            77 * red_patch[:, :, 0].astype(np.uint16)
            + 150 * red_patch[:, :, 1].astype(np.uint16)
            + 29 * red_patch[:, :, 2].astype(np.uint16)
            + 128
        )
        >> 8
    ).astype(np.uint8)

    backends = ["numpy"]
    if tracking_backend() == "cv2":
        backends.append("cv2")

    for be in backends:
        hit = coarse_to_fine_template_search(
            scene_jpeg,
            tmpl_gray,
            template_rgb=red_patch,
            min_score=0.62,
            backend=be,
        )
        assert hit is not None, f"Failed to locate red target on backend={be}"
        (cx, cy), score = hit
        assert abs(cx - 245.0) <= 3.0 and abs(cy - 100.0) <= 3.0, (
            f"Backend={be} picked wrong target ({cx:.1f}, {cy:.1f}) instead of red (245, 100) (score={score:.3f})"
        )

    # Also pin cv2 BGR->RGB decode ordering even in numpy-only environments
    cvt_calls: list[int] = []

    class _FakeCV2:
        IMREAD_COLOR = 1
        COLOR_BGR2RGB = 4

        @staticmethod
        def imdecode(_buf: np.ndarray, _flag: int) -> np.ndarray:
            with Image.open(io.BytesIO(scene_jpeg)) as im:
                rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return rgb_arr[:, :, ::-1].copy()  # OpenCV decodes JPEG as BGR

        @staticmethod
        def cvtColor(arr: np.ndarray, code: int) -> np.ndarray:
            cvt_calls.append(code)
            assert code == _FakeCV2.COLOR_BGR2RGB
            return arr[:, :, ::-1].copy()

    monkeypatch.setattr(tracking_mod, "cv2", _FakeCV2)
    decoded_rgb = tracking_mod._decode_rgb_u8(scene_jpeg, backend="cv2")
    assert decoded_rgb is not None
    assert cvt_calls == [_FakeCV2.COLOR_BGR2RGB]
    # Red target center at (245, 100) must have R > B, while blue distractor at (90, 100) has B > R
    r_px = decoded_rgb[100, 245]
    b_px = decoded_rgb[100, 90]
    assert int(r_px[0]) > int(r_px[2]) + 100, f"Red pixel channels swapped: {r_px}"
    assert int(b_px[2]) > int(b_px[0]) + 100, f"Blue pixel channels swapped: {b_px}"


@pytest.mark.asyncio
async def test_input_validation_opt_rgb_spacebar_watch_trigger_null_threshold_and_nonfinite_floats():
    """Validate malformed RGB errors, spacebar preservation, watch_trigger threshold=None, and non-finite floats."""
    # 1) _opt_rgb raises ValueError on non-None malformed RGB values (both color and trigger_color)
    bad_rgbs: list[Any] = [
        "green",
        [255, 0],
        [255, 0, 0, 1],
        [256, 0, 0],
        [-1, 0, 0],
        [True, 0, 0],
        [float("nan"), 0, 0],
        [255, None, 0],
    ]
    for bad in bad_rgbs:
        with pytest.raises(ValueError):
            _parse_steps_list([{"kind": "watch_trigger", "watch_box": [0, 0, 100, 100], "color": bad}], None)
        with pytest.raises(ValueError):
            _parse_steps_list([{"kind": "servo_target", "target": "@xy:500,500", "trigger_color": bad}], None)

    # 2) Literal spacebar " " preserved in _parse_steps_list and _normalize_key_specs
    parsed = _parse_steps_list(
        [
            {"kind": "servo_target", "target": "@xy:500,500", "trigger_keys": [" "]},
            {"kind": "servo_target", "target": "@xy:500,500", "trigger_keys": " "},
        ],
        None,
    )
    assert parsed[0].trigger_keys == [" "]
    assert parsed[1].trigger_keys == " "
    assert _normalize_key_specs([" "]) == [" "]
    assert _normalize_key_specs(" ") == [" "]
    assert _normalize_key_specs(["ctrl", " "]) == [["ctrl", "space"]]
    assert parse_key_spec(_normalize_key_specs([" "])[0]) == ([], 57)
    assert parse_key_spec(_normalize_key_specs(" ")[0]) == ([], 57)
    assert parse_key_spec(_normalize_key_specs(["ctrl", " "])[0])[1] == 57

    # 3) watch_trigger handles {"threshold": None, "tolerance": None} gracefully using step defaults
    quiet = _dark_blue_frame()
    entered = _dark_blue_frame(obj_box=(110, 72, 130, 88))
    seq = [quiet, entered]

    class _NullThreshSeat:
        width, height = 240, 160
        hypr = None

        def __init__(self) -> None:
            self.idx = 0
            self.keys: list[tuple[int, bool]] = []

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            rgb = seq[min(self.idx, len(seq) - 1)]
            self.idx += 1
            return RawFrame(rgb=rgb, mono_ms=time.monotonic() * 1000.0, width=240, height=160)

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((k, down))

    seat = _NullThreshSeat()
    res = await FastActor(seat).run_chunk([
        ActorStep(
            "watch_trigger",
            cues=[{"watch_box": [400, 400, 600, 600], "keys": "1", "threshold": None, "tolerance": None}],
            threshold=0.06,
            repeat=1,
            track_timeout_ms=300,
        )
    ])
    assert res.ok
    assert seat.keys == [(2, True), (2, False)]

    # 4) Non-finite lead_ms and track_timeout_ms are rejected cleanly as invalid before motor actions
    for bad_step in (
        ActorStep("servo_target", target="@xy:500,500", lead_ms=float("nan"), track_timeout_ms=200),
        ActorStep("servo_target", target="@xy:500,500", lead_ms=float("inf"), track_timeout_ms=200),
        ActorStep("servo_target", target="@xy:500,500", track_timeout_ms=float("nan")),
        ActorStep("hold_and_track", target="@xy:500,500", track_timeout_ms=float("inf")),
    ):
        s_nf = _NullThreshSeat()
        r_nf = await FastActor(s_nf).run_chunk([bad_step])
        assert not r_nf.ok
        assert r_nf.steps[0].status == "invalid"
        assert not s_nf.keys
