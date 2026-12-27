"""Unit tests for v0.5 FastActor, KV-cached multi-target grounding, CAP_DIFF settle, and Review Pause."""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from skydive.fast_actor import ActorStep, FastActor
from skydive.pointing import locate_targets_kv_cached
from skydive.safety_guard import ActionSafetyGuard
from skydive.settle import wait_for_settle
from skydive.timing import FrameMeta


def _fake_frame(frame_id: int, generation: int, *, jpeg_bytes: bytes, frame_hash: str, changed: bool = True) -> FrameMeta:
    return FrameMeta(
        frame_id=frame_id,
        generation=generation,
        capture_epoch_ms=1.0,
        capture_mono_ms=1.0,
        width=1280,
        height=720,
        src_width=1920,
        src_height=1080,
        cap_ms=5.0,
        enc_ms=1.0,
        jpeg_bytes=jpeg_bytes,
        frame_hash=frame_hash,
        changed=changed,
    )


class FakeWaylandClient:
    def __init__(self, diff_sequence: list[tuple[bool, str, bytes]] | None = None) -> None:
        self.width = 1920
        self.height = 1080
        self.events: list[tuple[str, Any]] = []
        self._diffs = list(diff_sequence or [(True, "h1", b"diff"), (False, "h1", b""), (False, "h1", b"")])
        self._diff_idx = 0

    async def capture(self, frame_id: int, generation: int, **_kw: Any) -> FrameMeta:
        self.events.append(("capture", frame_id))
        return _fake_frame(frame_id, generation, jpeg_bytes=b"\xff\xd8FAKEJPEG\xff\xd9", frame_hash="h0")

    async def capture_region(self, frame_id: int, generation: int, rx: int, ry: int, rw: int, rh: int, **_kw: Any) -> FrameMeta:
        self.events.append(("capture_region", (rx, ry, rw, rh)))
        return _fake_frame(frame_id, generation, jpeg_bytes=b"\xff\xd8FAKEREGION\xff\xd9", frame_hash="h0")

    async def capture_diff(self, frame_id: int, generation: int, **_kw: Any) -> FrameMeta:
        idx = min(self._diff_idx, len(self._diffs) - 1)
        self._diff_idx += 1
        changed, fhash, jbytes = self._diffs[idx]
        self.events.append(("capture_diff", changed))
        return _fake_frame(frame_id, generation, jpeg_bytes=jbytes, frame_hash=fhash, changed=changed)

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append(("move_abs", (x, y)))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", (name, down)))

    async def key(self, code: int, down: bool) -> None:
        self.events.append(("key", (code, down)))


class FakeOverlay:
    def __init__(self, shared_log: list[tuple[str, Any]]) -> None:
        self.log = shared_log
        self.running = True

    @contextlib.asynccontextmanager
    async def self_masked(self) -> AsyncIterator[None]:
        self.log.append(("overlay_hide", True))
        try:
            yield
        finally:
            self.log.append(("overlay_show", True))

    async def cursor(self, x: float, y: float) -> None:
        self.log.append(("overlay_cursor", (int(x), int(y))))

    async def box(self, x1: float, y1: float, x2: float, y2: float, *, color: str = "cyan", label: str = "") -> None:
        self.log.append(("overlay_box", (color, label)))

    async def card(self, x: float, y: float, w: float, h: float, text: str) -> None:
        self.log.append(("overlay_card", text))

    async def status(self, state: str, text: str) -> None:
        self.log.append(("overlay_status", (state, text)))


def _make_mock_http(boxes_by_call: list[list[int]]) -> tuple[httpx.AsyncClient, list[str]]:
    seen_images: list[str] = []
    call_idx = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        content = body["messages"][0]["content"]
        seen_images.append(content[0]["image_url"]["url"])
        idx = min(call_idx["i"], len(boxes_by_call) - 1)
        call_idx["i"] += 1
        box = boxes_by_call[idx]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(box)}}]},
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), seen_images


def test_safety_guard_blocks_destructive_and_allows_benign() -> None:
    guard = ActionSafetyGuard(review_mode="block")
    assert guard.inspect(target_label="New viewers checkbox").safe is True
    assert guard.inspect(target_label="Apply filter").safe is True

    for danger in ("Send email", "Delete repository", "Pay now", "Place order", "Publish post", "Transfer funds"):
        v = guard.inspect(target_label=danger)
        assert v.safe is False
        assert v.risk_level == "review"
        assert v.matched_term


def test_wait_for_settle_detects_change_and_two_quiet_frames() -> None:
    client = FakeWaylandClient(
        diff_sequence=[
            (True, "h1", b"frame1"),
            (True, "h2", b"frame2"),
            (False, "h2", b""),
            (False, "h2", b""),
        ]
    )
    seq = {"n": 0}

    def next_id() -> int:
        seq["n"] += 1
        return seq["n"]

    res = asyncio.run(
        wait_for_settle(client, frame_id_fn=next_id, prev_hash="h0", stable_frames=2, poll_interval_ms=0.0)
    )
    assert res.settled is True
    assert res.saw_change is True
    assert res.polls == 4
    assert res.diff_bytes_last == 0


def test_kv_cached_grounding_reuses_exact_image_prefix() -> None:
    http, seen_images = _make_mock_http([[100, 100, 200, 200], [300, 300, 400, 400], [500, 500, 600, 600]])
    try:
        results = asyncio.run(
            locate_targets_kv_cached(b"\xff\xd8TEST\xff\xd9", ["Likes", "Shares", "Apply"], client=http)
        )
    finally:
        asyncio.run(http.aclose())

    assert len(results) == 3
    assert all(r.status == "found" for r in results)
    assert results[0].source == "vision_full"
    assert results[1].source == "vision_kv_cache"
    assert results[2].source == "vision_kv_cache"
    assert len(set(seen_images)) == 1  # identical base64 image URI hits llama-server KV cache


def test_fast_actor_self_masks_executes_burst_and_halts_on_review_pause(tmp_path: Path) -> None:
    client = FakeWaylandClient()
    overlay = FakeOverlay(client.events)
    http, _ = _make_mock_http([[100, 100, 200, 200], [300, 300, 400, 400], [500, 500, 600, 600]])
    actor = FastActor(
        client,
        overlay=overlay,
        safety=ActionSafetyGuard(review_mode="block"),
        http_client=http,
        use_fast_ocr=False,
        abort_file=tmp_path / "abort",
    )
    steps = [
        ActorStep(kind="click_many", targets=["New viewers", "Likes", "Send & Delete All"], click_delay_ms=0.0),
    ]
    try:
        res = asyncio.run(actor.run_chunk(steps))
    finally:
        asyncio.run(http.aclose())

    assert res.ok is False
    assert res.status == "blocked_safety"
    assert res.clicks_executed == 2  # clicked the 2 benign boxes, 0 clicks on destructive button!
    assert res.vlm_calls == 3
    assert res.kv_cache_hits == 2

    # Verify strict self-masking order: overlay_hide -> capture -> overlay_show
    names = [e[0] for e in client.events]
    hide_i = names.index("overlay_hide")
    cap_i = names.index("capture")
    show_i = names.index("overlay_show")
    assert hide_i < cap_i < show_i

    # Verify red review pause box & review status were rendered on overlay
    assert ("overlay_box", ("red", "REVIEW PAUSE: send")) in client.events
    assert any(e[0] == "overlay_status" and e[1][0] == "review" for e in client.events)


def test_fast_actor_external_abort_file_and_live_steering(tmp_path: Path) -> None:
    abort_path = tmp_path / "skydive-abort"
    abort_path.write_text("1", encoding="utf-8")
    client = FakeWaylandClient()
    http, _ = _make_mock_http([[100, 100, 200, 200]])
    actor = FastActor(client, http_client=http, abort_file=abort_path)
    try:
        res_abort = asyncio.run(actor.run_chunk([ActorStep(kind="click", target="Likes")]))
        assert res_abort.status == "aborted"
        assert res_abort.clicks_executed == 0
        assert not abort_path.exists()

        actor.steer("click Dislikes instead")
        res_steer = asyncio.run(actor.run_chunk([ActorStep(kind="click", target="Likes")]))
        assert res_steer.status == "steered"
        assert res_steer.steering_message == "click Dislikes instead"
        assert res_steer.clicks_executed == 0
    finally:
        asyncio.run(http.aclose())


def test_fast_ocr_inprocess_finds_dark_and_light_ui_labels() -> None:
    import io
    from PIL import Image, ImageDraw, ImageFont
    from skydive.fast_ocr import get_fast_ocr

    ocr = get_fast_ocr()
    if not ocr.available:
        return
    im = Image.new("RGB", (600, 300), (20, 24, 30))
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=18)
    d.text((40, 40), "New viewers", fill=(240, 244, 250), font=font)
    d.rectangle((40, 140, 260, 196), fill=(242, 245, 250))
    d.text((65, 158), "Apply filter", fill=(15, 20, 28), font=font)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)

    hits = ocr.locate_targets(buf.getvalue(), ["New viewers checkbox", "Apply filter button", "Nonexistent icon"])
    assert hits[0] is not None and hits[0].status == "found" and hits[0].source == "fast_ocr"
    assert hits[1] is not None and hits[1].status == "found" and hits[1].source == "fast_ocr"
    assert hits[2] is None
