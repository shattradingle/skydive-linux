"""Synthetic translated textures with transient selection and unrelated moving status displays."""
from __future__ import annotations

import numpy as np
import pytest

from skydive.tracking import analyze_reveal_and_motion_burst


def texture_frames(seed, row, direction=1):
    rng = np.random.default_rng(seed)
    h, w = 400, 640
    patch = rng.integers(40, 250, size=(42, 42), dtype=np.uint8)
    scene = rng.integers(16, 24, size=(h, w), dtype=np.uint8)
    x = int(rng.integers(225, 355))
    drift = int(rng.integers(56, 85)) * direction
    for t in range(-20, 22):
        frame = scene.copy()
        # A tall, unrelated blinking status display changes at the motion boundary.
        frame[-95:-10, 3:44] = 186 if t <= 0 else 57
        for offset in (-112, 0, 112):
            cx = x + offset + round(drift * max(t, 0) / 21)
            frame[row - 21:row + 21, cx - 21:cx + 21] = patch
        if -19 <= t <= -8:
            frame[row - 18:row + 18, x - 18:x + 18] = 250
        yield frame, (x + drift, row)


@pytest.mark.parametrize("seed,row,direction", [(5, 54, 1), (23, 212, -1), (3, 358, 1)])
def test_default_tracking_uses_motion_wherever_it_appears(seed, row, direction):
    frames, points = zip(*texture_frames(seed, row, direction), strict=True)
    result = analyze_reveal_and_motion_burst(list(frames))
    assert result is not None
    tracker, _ = result
    px = np.array(tracker.point_norm) * [639, 399] / 1000
    assert np.linalg.norm(px - points[-1]) < 21
    assert tracker.track_count >= 3


def test_rejects_static_highlight_and_unrelated_single_frame_change():
    frame = next(texture_frames(22, 129))[0]
    frames = [frame] * 31
    changed = frame.copy()
    changed[40:210, 25:280] = 200
    assert analyze_reveal_and_motion_burst([*frames, changed]) is None


async def test_lost_feed_during_motion_never_clicks_last_known_location():
    import io
    from types import SimpleNamespace

    from PIL import Image

    from skydive.fast_actor import ActorStep, FastActor

    class Stream:
        width, height, hypr = 640, 400, None

        def __init__(self):
            self.frames = iter(texture_frames(5, 200))
            self.inputs = []

        async def capture(self, *args, **kwargs):
            buf = io.BytesIO()
            sample = next(self.frames, None)
            if sample is not None:
                Image.fromarray(sample[0]).save(buf, "JPEG", quality=95)
            return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

        async def move_abs(self, x, y):
            self.inputs.append((x, y))

        async def button(self, name, down):
            self.inputs.append((name, down))

    stream = Stream()
    result = await FastActor(stream, takeover_policy="off").run_chunk([ActorStep("watch_and_track")])
    assert not result.ok and result.status == "escalate_planner"
    assert result.steps[-1].detail["cycles_completed"] == 0
    assert not stream.inputs
