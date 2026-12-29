"""Pure-NumPy/PIL Visual Template Tracker + VisualTrackerAdapter + doctor tracking_backend tests."""
from __future__ import annotations

import io
import statistics
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from seatbox.adapters.visual_tracker import VisualTrackerAdapter
from seatbox.doctor import run_doctor
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.router import ActionContext, ActionRouter
from seatbox.timing import FrameMeta, FrameSubmissionFence
from seatbox.tracking import TargetTemplate, TrackedTarget, tracking_backend


def _encode_rgb(arr: np.ndarray, quality: int = 98) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_textured_patch(seed: int = 4, size: int = 45) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patch = rng.integers(20, 230, (size, size, 3), dtype=np.uint8)
    im = Image.fromarray(patch, mode="RGB")
    draw = ImageDraw.Draw(im)
    draw.rectangle([3, 3, size - 4, size - 4], outline=(70, 230, 20), width=3)
    return np.asarray(im, dtype=np.uint8)


def _scene_220x320() -> tuple[np.ndarray, np.ndarray]:
    img = np.zeros((220, 320, 3), dtype=np.uint8)
    patch = _make_textured_patch(seed=4, size=45)
    img[40:85, 50:95] = patch
    return img, patch


def test_numpy_backend_mirrors_all_tracking_invariants():
    assert tracking_backend() in ("cv2", "numpy")

    # 1. Finds moved target
    img, patch = _scene_220x320()
    tracker = TargetTemplate(_encode_rgb(img), 226, 284, radius=18, backend="numpy")
    assert tracker.backend == "numpy"
    moved = np.zeros_like(img)
    moved[130:175, 210:255] = patch
    res = tracker.find(_encode_rgb(moved))
    assert res is not None
    assert res[0] == pytest.approx(725, abs=12)
    assert res[1] == pytest.approx(695, abs=12)

    # 2. Duplicate target is rejected as ambiguous (None)
    dup = img.copy()
    dup[130:175, 210:255] = patch
    assert tracker.find(_encode_rgb(dup)) is None

    # 3. Wrong color and absent scene are rejected
    wrong = np.zeros_like(img)
    w_im = Image.fromarray(wrong, mode="RGB")
    ImageDraw.Draw(w_im).rectangle([213, 133, 251, 171], outline=(180, 20, 220), width=3)
    assert tracker.find(_encode_rgb(np.asarray(w_im, dtype=np.uint8))) is None
    assert tracker.find(_encode_rgb(np.zeros_like(img))) is None

    # 4. Flat or clipped template rejected
    flat = np.full((120, 120, 3), 80, dtype=np.uint8)
    with pytest.raises(ValueError, match="flat"):
        TargetTemplate(_encode_rgb(flat), 500, 500, radius=20, backend="numpy")
    with pytest.raises(ValueError, match="clipped"):
        TargetTemplate(_encode_rgb(img), 0, 0, radius=20, backend="numpy")

    # 5. Geometry change rejected
    with pytest.raises(ValueError, match="geometry"):
        tracker.find(_encode_rgb(np.zeros((221, 320, 3), dtype=np.uint8)))


def test_numpy_tracked_target_negative_invalidation_guards():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    patch = _make_textured_patch(seed=11, size=41)
    img[70:111, 100:141] = patch

    frame = SimpleNamespace(
        jpeg_bytes=_encode_rgb(img),
        generation=1,
        frame_id=1,
        src_width=1280,
        src_height=720,
        frame_hash="h1",
        output_scale=1,
        output_transform=0,
    )
    # Center is (120, 90) on 640x360 -> normalized (187.8, 250.7)
    pt = (120 * 1000.0 / 639.0, 90 * 1000.0 / 359.0)
    tracked = TrackedTarget(frame, pt, radius=18, window_id="0xAAA", backend="numpy")

    # 1. Window ID mismatch -> None + needs_reacquire=True
    frame2 = SimpleNamespace(**{**frame.__dict__, "frame_id": 2, "frame_hash": "h2"})
    assert tracked.propose(frame2, window_id="0xBBB") is None
    assert tracked.needs_reacquire is True

    # 2. Generation mismatch -> None + needs_reacquire=True
    tracked2 = TrackedTarget(frame, pt, radius=18, window_id="0xAAA", backend="numpy")
    frame_gen = SimpleNamespace(**{**frame.__dict__, "frame_id": 2, "frame_hash": "h2", "generation": 2})
    assert tracked2.propose(frame_gen, window_id="0xAAA") is None
    assert tracked2.needs_reacquire is True

    # 3. Two identical distractor patches -> None + needs_reacquire=True (0 clicks)
    tracked3 = TrackedTarget(frame, pt, radius=18, window_id="0xAAA", backend="numpy")
    dup = img.copy()
    dup[200:241, 400:441] = patch
    frame_dup = SimpleNamespace(**{**frame.__dict__, "frame_id": 2, "frame_hash": "h_dup", "jpeg_bytes": _encode_rgb(dup)})
    assert tracked3.propose(frame_dup, window_id="0xAAA") is None
    assert tracked3.needs_reacquire is True


@pytest.mark.asyncio
async def test_visual_tracker_adapter_1_acquire_plus_19_fast_tracked_clicks():
    """1 pointing acquisition + 19 tracked repeat clicks on moving target: 0 extra pointing calls, <=3 px error, <15 ms median."""
    patch = _make_textured_patch(seed=42, size=45)
    # 20 distinct target centers on a 640x360 half-scale frame (1280x720 logical display -> 2x factor)
    positions_half = [(90 + i * 22, 70 + (i % 5) * 45) for i in range(20)]

    class _MovingClient:
        width = 1280
        height = 720
        hypr = SimpleNamespace(available=False, active_window=lambda: {}, cursor_pos=lambda: None)

        def __init__(self) -> None:
            self.step_idx = 0
            self.clicks_screen: list[tuple[int, int]] = []
            self.last_move = (0, 0)

        def current_jpeg(self) -> bytes:
            cx, cy = positions_half[self.step_idx]
            img = np.full((360, 640, 3), 24, dtype=np.uint8)
            img[cy - 22 : cy + 23, cx - 22 : cx + 23] = patch
            return _encode_rgb(img, quality=92)

        async def capture(self, frame_id: int, generation: int, **_kw: Any) -> FrameMeta:
            return FrameMeta(
                frame_id=frame_id, generation=generation, capture_epoch_ms=0, capture_mono_ms=0.0,
                width=640, height=360, src_width=1280, src_height=720,
                cap_ms=1.0, enc_ms=1.0, jpeg_bytes=self.current_jpeg(),
                frame_hash=f"step-{self.step_idx}-{frame_id}",
            )

        async def move_abs(self, x: int, y: int) -> None:
            self.last_move = (int(x), int(y))

        async def button(self, _btn: str, pressed: bool) -> None:
            if pressed:
                self.clicks_screen.append(self.last_move)

        async def ping(self) -> dict[str, Any]:
            return {"ok": True, "w": 1280, "h": 720, "geom_seq": 1}

    class _CountingPointingAdapter:
        def __init__(self) -> None:
            self.calls = 0

        async def locate(self, _desc: str, **_kw: Any) -> dict[str, Any]:
            self.calls += 1
            cx, cy = positions_half[client.step_idx]
            nx = cx * 1000.0 / 639.0
            ny = cy * 1000.0 / 359.0
            return {
                "ok": True,
                "status": "found",
                "point": [nx, ny],
                "screen_point": [int(round(nx / 1000.0 * 1280)), int(round(ny / 1000.0 * 720))],
                "match_count": 1,
                "corroborated": True,
                "image_bytes": 12000,
                "planner_calls": 1,
            }

    client = _MovingClient()
    fence = FrameSubmissionFence()
    ex = DesktopExecutor(
        client,  # type: ignore[arg-type]
        fence=fence,
        guard=InputGuard(enabled=False),
        settings=ExecutorSettings(press_ms=0.5, text_event_ms=0.5),
    )
    rt = SimpleNamespace(client=client, fence=fence, executor=ex)
    pointer = _CountingPointingAdapter()
    tracker_adapter = VisualTrackerAdapter(pointing_adapter=pointer, radius=18, backend="numpy")
    router = ActionRouter([tracker_adapter])
    ctx = ActionContext(seat_id="track-seat", runtime=rt, window={"address": "0xWIN1"})

    track_times: list[float] = []
    errors_px: list[float] = []
    for i in range(20):
        client.step_idx = i
        res = await router.execute({"type": "activate", "visual_target": "Play Badge"}, ctx)
        assert res["ok"] is True and res["status"] == "completed_unverified", f"step {i}: {res}"
        assert res["route"] == "visual_tracked"
        if i == 0:
            assert res["evidence"]["acquired"] is True
            assert res["planner_calls"] == 1
        else:
            assert res["evidence"]["cache_hit"] is True
            assert res["planner_calls"] == 0
            track_times.append(float(res["evidence"]["track_ms"]))

        # Verify clicked screen coordinate matches ground-truth center within <= 3 px!
        gt_sx = positions_half[i][0] * (1280.0 / 639.0)
        gt_sy = positions_half[i][1] * (720.0 / 359.0)
        got_sx, got_sy = client.clicks_screen[-1]
        err = ((got_sx - gt_sx) ** 2 + (got_sy - gt_sy) ** 2) ** 0.5
        errors_px.append(err)
        assert err <= 3.0, f"step {i}: clicked {(got_sx, got_sy)} vs gt {(gt_sx, gt_sy)} (err={err:.2f}px)"

    assert pointer.calls == 1, f"Expected 1 acquisition call, got {pointer.calls}"
    median_ms = statistics.median(track_times)
    assert median_ms < 15.0, f"Median NumPy track time too slow: {median_ms:.2f} ms"

    # Negative check on adapter: swapping window with auto_reacquire=False emits 0 clicks
    tracker_adapter.auto_reacquire = False
    clicks_before = len(client.clicks_screen)
    res_swap = await router.execute(
        {"type": "activate", "visual_target": "Play Badge"},
        ActionContext(seat_id="track-seat", runtime=rt, window={"address": "0xOTHER"}),
    )
    assert res_swap["ok"] is False and res_swap["status"] == "unsupported"
    assert len(client.clicks_screen) == clicks_before


@pytest.mark.asyncio
async def test_doctor_reports_tracking_backend():
    rep = await run_doctor()
    assert rep["optional"]["tracking_backend"] in ("cv2", "numpy", "unavailable")
    assert rep["optional"]["tracking_backend"] == tracking_backend()
