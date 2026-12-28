"""Real OCR, motor outcome reporting and live action validation."""
import io
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, ImageFont

from skydive.fast_actor import ActorRunResult, ActorStep, FastActor, StepOutcome
from skydive.fast_ocr import get_fast_ocr
from skydive.live_session import LiveOmniSession, _motor_feedback, _validated_live_steps


class Modal:
    width, height, hypr = 720, 400, None

    def __init__(self, text):
        self.inputs = []
        img = Image.new("RGB", (self.width, self.height), "#192938")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except OSError:
            font = ImageFont.load_default(size=16)
        draw.text((360, 200), text, fill="white", font=font, anchor="mm")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=87)
        self.jpeg = buf.getvalue()

    async def capture(self, *args, **kwargs):
        return SimpleNamespace(jpeg_bytes=self.jpeg)

    async def move_abs(self, x, y):
        self.inputs.append((x, y))

    async def button(self, button, down):
        self.inputs.append((button, down))


@pytest.mark.parametrize(("label", "goal", "allowed"), [
    ("End meeting", "Wait until the host returns", False),
    ("Finish early", "Do not click finish early", False),
    ("Leave now", "Click leave now", True),
    ("Start review", "Review all sections", True),
])
async def test_modal_session_control_ocr(label, goal, allowed):
    if not get_fast_ocr().available:
        pytest.skip("Requires local Tesseract")
    seat = Modal(label)
    actor = FastActor(seat, takeover_policy="off", privacy_masking=False)
    actor._active_goal = goal
    result = await actor.run_chunk([ActorStep("click", target="@xy:500,500")])
    assert result.ok == bool(seat.inputs) == allowed
    if not allowed:
        assert result.steps[-1].status == "blocked_chrome"
        assert "Blocked" in _motor_feedback(result)


@pytest.mark.parametrize("bad", [
    {}, {"kind": "nonexistent"}, {"kind": "key"}, {"kind": "hotkey", "keys": ""},
    {"kind": "hold_key", "keys": "bogus"}, {"kind": "click"}, 42,
])
def test_invalid_batch_rejected_in_full(bad):
    with pytest.raises(ValueError):
        _validated_live_steps([{"kind": "click", "target": "OK"}, bad], None)


def test_named_key_maps_to_hotkey():
    key, = _validated_live_steps([{"kind": "key", "key": "right"}], None)
    assert key.kind == "hotkey" and key.keys == "right"


def test_failure_status_and_motor_timing_exclude_typed_values_and_screenshots():
    events = []
    session = LiveOmniSession(FastActor(Modal("One")), trace_fn=events.append)
    bad = ActorRunResult(False, "escalate_planner", [StepOutcome(
        0, "click", "not_found", 71.5, {"target": "sensitive-text"},
    )], total_ms=74)
    session._motor_finished("motor-1", bad)
    assert events[0]["elapsed_ms"] == 74 and not events[0]["ok"]
    assert events[0]["steps"][0]["status"] == "not_found"
    assert "not found" in session._latest_motor_receipt[1]
    assert "sensitive-text" not in str(events) + str(session._latest_motor_receipt)
    assert "failed" in _motor_feedback(None)
