"""Unit tests for v0.5.4 Phase 1 upgrades: VisualEventStream, pinned memory, chrome guard, streaming ASR, cursor-follow."""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from PIL import Image

from skydive.audio_stream import SeatAudioTranscriber
from skydive.chunk_planner import ChunkPlanner
from skydive.fast_actor import ActorStep, FastActor
from skydive.pointing import PointingResult
from skydive.safety_guard import ActionSafetyGuard
from skydive.visual_stream import (
    VisualEventStream,
    compose_keyframe_strip,
    decode_gray_thumb,
    frame_change_score,
)


def _make_jpeg(color: tuple[int, int, int], *, patch: tuple[int, int, int, int, tuple[int, int, int]] | None = None) -> bytes:
    im = Image.new("RGB", (320, 180), color)
    if patch is not None:
        x0, y0, x1, y1, pcol = patch
        for y in range(y0, y1):
            for x in range(x0, x1):
                im.putpixel((x, y), pcol)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@dataclass
class _FakeFrame:
    jpeg_bytes: bytes
    frame_hash: str = "h1"


class _FakeClient:
    def __init__(self, frames: list[bytes]) -> None:
        self.width = 1280
        self.height = 720
        self.hypr = None
        self._frames = list(frames)
        self._idx = 0
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[tuple[str, bool]] = []

    async def capture(self, *_a: Any, **_kw: Any) -> _FakeFrame:
        jpg = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return _FakeFrame(jpeg_bytes=jpg, frame_hash=f"h{self._idx}")

    async def capture_region(self, *_a: Any, **_kw: Any) -> _FakeFrame:
        return await self.capture()

    async def move_abs(self, x: int, y: int) -> None:
        self.moves.append((int(x), int(y)))

    async def button(self, name: str, down: bool) -> None:
        self.clicks.append((name, down))

    async def key(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def modifiers(self, *_a: Any, **_kw: Any) -> None:
        pass


def test_visual_event_stream_captures_transient_flash_and_ignores_static() -> None:
    base = _make_jpeg((20, 24, 30))
    flash = _make_jpeg((20, 24, 30), patch=(40, 30, 280, 140, (245, 220, 60)))
    stream = VisualEventStream(client=None, change_threshold=0.02, min_event_gap_ms=100.0)
    stream.note_reference_frame(base, mono_ms=1000.0)

    # Static frames do not trigger events
    assert stream.push_frame(base, mono_ms=1200.0) is False
    assert stream.pop_transient_keyframes(base) == []

    # Transient flash appears and then disappears back to `base`
    assert stream.push_frame(flash, mono_ms=1500.0) is True
    assert stream.push_frame(base, mono_ms=2000.0) is True

    # Current screen is `base` again -> only `flash` survives pop_transient_keyframes!
    transient = stream.pop_transient_keyframes(base)
    assert len(transient) == 1
    assert frame_change_score(decode_gray_thumb(transient[0].jpeg_bytes), decode_gray_thumb(base)) > 0.1

    strip = compose_keyframe_strip(transient, now_mono_ms=2500.0)
    assert len(strip) > 200
    with Image.open(io.BytesIO(strip)) as im:
        assert im.size[0] >= 400
        assert im.size[1] > 180


@pytest.mark.asyncio
async def test_chunk_planner_pinned_working_memory_and_transient_strip_delivery() -> None:
    base = _make_jpeg((15, 20, 28))
    flash = _make_jpeg((15, 20, 28), patch=(30, 20, 290, 150, (250, 180, 40)))
    client = _FakeClient([base, base])

    captured_payloads: list[dict[str, Any]] = []
    turn = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        turn["n"] += 1
        if turn["n"] == 1:
            content = json.dumps({
                "done": False,
                "reply": "noted rule",
                "memory_set": {"route": "A->C->D", "avoid": "B"},
                "steps": [{"kind": "click", "target": "@xy:500,500"}],
            })
        else:
            content = json.dumps({
                "done": True,
                "reply": "finished with memory",
                "memory_delete": ["avoid"],
                "steps": [],
            })
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        planner = ChunkPlanner(
            client,
            safety=ActionSafetyGuard(review_mode="off"),
            planner_url="http://mock.local/v1/chat/completions",
            planner_model="mock-vlm",
            http_client=http,
            use_fast_ocr=False,
            takeover_policy="off",
            privacy_masking=False,
            coordinate_grid=False,
            enable_visual_stream=False,
        )
        # Attach a manual VisualEventStream pre-loaded with a transient flash event
        vs = VisualEventStream(client, change_threshold=0.02, min_event_gap_ms=50.0)
        vs.note_reference_frame(base, mono_ms=100.0)
        vs.push_frame(flash, mono_ms=300.0)
        planner._visual_stream = vs

        res = await planner.execute("Complete dynamic route task", mode="live", max_rounds=4)
        assert res.ok is True
        assert res.transient_strips_attached == 1
        assert res.working_memory == {"route": "A->C->D"}

        # Round 1 sent 2 images (current frame + transient strip)
        r1_user = captured_payloads[0]["messages"][-1]["content"]
        img_parts = [p for p in r1_user if isinstance(p, dict) and p.get("type") == "image_url"]
        assert len(img_parts) == 2

        # Round 2 included [Pinned Working Memory] with route & avoid
        r2_user = captured_payloads[1]["messages"][-1]["content"]
        r2_text = "\n".join(p["text"] for p in r2_user if isinstance(p, dict) and p.get("type") == "text")
        assert "[Pinned Working Memory]" in r2_text
        assert "A->C->D" in r2_text


@pytest.mark.asyncio
async def test_fast_actor_chrome_guard_blocks_unprompted_mute_and_exit() -> None:
    base = _make_jpeg((25, 25, 30))
    client = _FakeClient([base])
    actor = FastActor(
        client,
        safety=ActionSafetyGuard(review_mode="off"),
        use_fast_ocr=False,
        takeover_policy="off",
        privacy_masking=False,
        guard_session_chrome=True,
    )
    actor._active_goal = "Complete the audio mixing challenge"

    # Inject a fake locate_batch returning a hit for "Sound on"
    async def _fake_locate(_jpeg: bytes, labels: list[str], _http: Any, **_kw: Any) -> tuple[list[PointingResult | None], int, int, int]:
        return [PointingResult(status="found", point=(900.0, 40.0), source="ocr")], len(labels), 0, 0

    actor._locate_batch = _fake_locate  # type: ignore[method-assign]

    res = await actor.run_chunk([ActorStep(kind="click", target="Sound on")])
    assert res.ok is False
    assert res.status == "escalate_planner"
    assert res.clicks_executed == 0
    assert res.steps[0].status == "blocked_chrome"
    assert res.steps[0].detail["chrome_control"].lower() == "sound on"

    # When the user explicitly asks to mute/exit, it is allowed
    actor._active_goal = "Click Sound on to mute the tab"
    res2 = await actor.run_chunk([ActorStep(kind="click", target="Sound on")])
    assert res2.ok is True
    assert res2.clicks_executed == 1


def test_streaming_asr_partial_and_recent_events() -> None:
    asr = SeatAudioTranscriber("test_seat")
    assert asr.silence_gap_s <= 0.35
    assert asr.max_utterance_s <= 3.0
    asr._set_partial_line("turn up the vocals")
    txt = asr.recent_transcript()
    assert "live] turn up the vocals" in txt

    asr._record_line("turn up the vocals now")
    txt2 = asr.recent_transcript()
    assert "live]" not in txt2
    assert "turn up the vocals now" in txt2
    events = asr.recent_events()
    assert len(events) == 1
    assert events[0][2] == "turn up the vocals now"


def test_fast_ocr_ignores_checkbox_glyph_neighbor_for_isolation() -> None:
    from skydive.fast_ocr import OCRWord, _is_isolated_span

    # Checkbox glyph '7' directly left of 'welding' should not mark 'welding' as prose
    words = [
        OCRWord(line_key=(41, 1, 1), word="7", x1=512, y1=481, x2=523, y2=489),
        OCRWord(line_key=(41, 1, 1), word="welding", x1=528, y1=482, x2=570, y2=494),
    ]
    assert _is_isolated_span(words, 1, 1) is True

    # Real neighboring word still marks prose as non-isolated
    prose = [
        OCRWord(line_key=(42, 1, 1), word="learn", x1=490, y1=482, x2=523, y2=494),
        OCRWord(line_key=(42, 1, 1), word="welding", x1=528, y1=482, x2=570, y2=494),
    ]
    assert _is_isolated_span(prose, 1, 1) is False
