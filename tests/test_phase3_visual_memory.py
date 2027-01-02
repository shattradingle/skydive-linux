"""Tests for Phase 3 Task 5: VisualMemoryBank and ChunkPlanner visual episodic memory integration."""
from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

import seatbox.chunk_planner as cp_mod
from seatbox.chunk_planner import ChunkPlanner, prune_prefix_messages
from seatbox.safety_guard import ActionSafetyGuard
from seatbox.visual_memory import VisualMemoryBank, VisualMemoryItem, normalize_key


def _make_quadrant_jpeg(width: int = 400, height: int = 200) -> bytes:
    """Create a 4-quadrant RGB test image: TL=red, TR=green, BL=blue, BR=yellow."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    mx, my = width // 2, height // 2
    arr[:my, :mx] = (235, 25, 25)      # TL red
    arr[:my, mx:] = (25, 225, 25)      # TR green
    arr[my:, :mx] = (25, 25, 235)      # BL blue
    arr[my:, mx:] = (235, 235, 25)     # BR yellow
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_solid_jpeg(rgb: tuple[int, int, int], width: int = 400, height: int = 400) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), rgb).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _decode_data_uri(uri: str) -> bytes:
    prefix = "data:image/jpeg;base64,"
    assert uri.startswith(prefix)
    return base64.b64decode(uri[len(prefix) :])


@dataclass
class _FakeFrame:
    jpeg_bytes: bytes
    frame_hash: str = "h1"


class _FakeClient:
    def __init__(self, frames: list[bytes], width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.hypr = None
        self._frames = list(frames)
        self._idx = 0

    async def capture(self, *_a: Any, **_kw: Any) -> _FakeFrame:
        jpg = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return _FakeFrame(jpeg_bytes=jpg, frame_hash=f"h{self._idx}")

    async def capture_region(self, *_a: Any, **_kw: Any) -> _FakeFrame:
        return await self.capture()

    async def move_abs(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def button(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def key(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def modifiers(self, *_a: Any, **_kw: Any) -> None:
        pass


def test_pin_crop_stores_labeled_thumbnail_and_composes_recall_sheet() -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    bank = VisualMemoryBank(max_items=4)
    assert len(bank) == 0
    assert bank.compose_recall_sheet() == b""

    item1 = bank.pin_crop("top_left", quad_jpg, [0, 0, 500, 500], note="red card")
    item2 = bank.pin_crop("top_right", quad_jpg, [500, 0, 1000, 500], note="green badge")
    item3 = bank.pin_crop("bot_left", quad_jpg, [0, 500, 500, 1000], note="blue icon")
    item4 = bank.pin_crop("bot_right", quad_jpg, [500, 500, 1000, 1000], note="yellow star")

    assert all(isinstance(it, VisualMemoryItem) for it in (item1, item2, item3, item4))
    assert len(bank) == 4
    assert bank.keys() == ["top_left", "top_right", "bot_left", "bot_right"]
    assert len(bank.list_items()) == 4

    # Thumbnail is compact 180x180 RGB, preserves 2:1 aspect ratio via letterboxing, and keeps color
    assert item1 is not None
    with Image.open(io.BytesIO(item1.jpeg_bytes)) as thumb:
        assert thumb.mode == "RGB"
        assert thumb.size == (180, 180)
        cx_r, cx_g, cx_b = thumb.getpixel((90, 90))
        assert cx_r > 180 and cx_g < 70 and cx_b < 70
        # Top letterbox strip is dark background, not stretched red
        top_r, top_g, top_b = thumb.getpixel((90, 5))
        assert top_r < 50 and top_g < 50 and top_b < 60

    # Compose full 4-item recall sheet
    sheet = bank.compose_recall_sheet()
    assert len(sheet) > 500
    with Image.open(io.BytesIO(sheet)) as im:
        assert im.mode == "RGB"
        # Multi-column contact sheet: at least 2 columns wide and > 180px tall (header + thumb)
        assert im.width >= 360
        assert im.height > 200

    # Filtered recall sheet for subset of keys
    sub_sheet = bank.compose_recall_sheet(keys=["top_right"])
    assert len(sub_sheet) > 200
    with Image.open(io.BytesIO(sub_sheet)) as sub_im:
        assert sub_im.width == 180
        assert sub_im.height > 180

    # Missing keys yield empty bytes
    assert bank.compose_recall_sheet(keys=["does_not_exist"]) == b""

    # Updating an existing key refreshes it in-place without evicting others
    updated = bank.pin_crop("top_left", quad_jpg, [500, 0, 1000, 500], note="now green")
    assert updated is not None
    assert len(bank) == 4
    assert bank.keys() == ["top_right", "bot_left", "bot_right", "top_left"]
    assert updated.note == "now green"

    # Adding a 5th key triggers FIFO eviction of the oldest item ("top_right")
    item5 = bank.pin_crop("fifth", quad_jpg, [0, 500, 500, 1000], note="fifth crop")
    assert item5 is not None
    assert len(bank) == 4
    assert bank.keys() == ["bot_left", "bot_right", "top_left", "fifth"]

    # Delete & clear helpers
    assert bank.delete("bot_right") is True
    assert bank.delete("bot_right") is False
    assert len(bank) == 3
    bank.clear()
    assert len(bank) == 0
    assert bank.compose_recall_sheet() == b""


def test_pin_crop_validates_clamps_orders_and_rejects_invalid_inputs() -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    bank = VisualMemoryBank(max_items=6)

    # Reversed coordinates are ordered cleanly
    rev = bank.pin_crop("reversed", quad_jpg, [500, 500, 0, 0], note="reversed box")
    assert rev is not None
    assert rev.box_norm == (0.0, 0.0, 500.0, 500.0)

    # Partially out-of-bounds box is clamped to 0..1000
    clamped = bank.pin_crop("clamped", quad_jpg, [-100, -50, 400, 400], note="clamped")
    assert clamped is not None
    assert clamped.box_norm == (0.0, 0.0, 400.0, 400.0)

    # Reject empty/whitespace keys
    assert bank.pin_crop("", quad_jpg, [0, 0, 500, 500]) is None
    assert bank.pin_crop("   ", quad_jpg, [0, 0, 500, 500]) is None

    # Reject empty / degenerate / wholly out-of-bounds boxes
    assert bank.pin_crop("zero_w", quad_jpg, [200, 100, 200, 400]) is None
    assert bank.pin_crop("zero_h", quad_jpg, [100, 300, 400, 300]) is None
    assert bank.pin_crop("oob_hi", quad_jpg, [1100, 1100, 1300, 1300]) is None
    assert bank.pin_crop("oob_lo", quad_jpg, [-200, -200, -10, -10]) is None

    # Reject bad box shapes / types / non-finite numbers
    assert bank.pin_crop("short", quad_jpg, [0, 0, 500]) is None  # type: ignore[arg-type]
    assert bank.pin_crop("nan_box", quad_jpg, [0, 0, float("nan"), 500]) is None
    assert bank.pin_crop("inf_box", quad_jpg, [0, 0, float("inf"), 500]) is None
    assert bank.pin_crop("bool_box", quad_jpg, [True, 0, 500, 500]) is None  # type: ignore[list-item]
    assert bank.pin_crop("none_box", quad_jpg, [0, None, 500, 500]) is None  # type: ignore[list-item]
    assert bank.pin_crop("str_box", quad_jpg, ["a", 0, 500, 500]) is None  # type: ignore[list-item]

    # Reject corrupt or empty JPEG bytes
    assert bank.pin_crop("empty_jpg", b"", [0, 0, 500, 500]) is None
    assert bank.pin_crop("bad_jpg", b"not-a-valid-jpeg", [0, 0, 500, 500]) is None

    # Only the 2 valid entries exist
    assert bank.keys() == ["reversed", "clamped"]


@pytest.mark.asyncio
async def test_chunk_planner_applies_memory_pin_crop_and_attaches_recall_image() -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    plain_jpg = _make_solid_jpeg((40, 44, 52), 400, 200)
    client = _FakeClient([quad_jpg, plain_jpg, plain_jpg])

    captured_payloads: list[dict[str, Any]] = []
    turn = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        turn["n"] += 1
        if turn["n"] == 1:
            content = json.dumps({
                "done": False,
                "reply": "pinned both symbols",
                "memory_set": {"round1_seen": "yes"},
                "memory_pin_crop": [
                    {"key": "icon_a", "box": [0, 0, 500, 500], "note": "red quadrant"},
                    {"key": "icon_b", "box": [500, 0, 1000, 500], "note": "green quadrant"},
                ],
                "steps": [{"kind": "click", "target": "@xy:500,500"}],
            })
        elif turn["n"] == 2:
            content = json.dumps({
                "done": False,
                "reply": "recall icon_a only",
                "memory_recall": ["icon_a"],
                "steps": [{"kind": "click", "target": "@xy:250,250"}],
            })
        else:
            content = json.dumps({
                "done": True,
                "reply": "matched icon_a",
                "memory_delete": ["icon_a"],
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
        res = await planner.execute("Remember the symbols and match them later", mode="live", max_rounds=4)
        assert res.ok is True
        assert res.rounds_executed == 3

        # Round 1 had only 1 image (current screen), no pinned visual memory yet
        r1_content = captured_payloads[0]["messages"][-1]["content"]
        r1_imgs = [p for p in r1_content if isinstance(p, dict) and p.get("type") == "image_url"]
        assert len(r1_imgs) == 1

        # Round 2 includes recall sheet JPEG (2 items) alongside [Pinned Visual Memory] text
        r2_content = captured_payloads[1]["messages"][-1]["content"]
        r2_imgs = [p for p in r2_content if isinstance(p, dict) and p.get("type") == "image_url"]
        r2_text = "\n".join(p["text"] for p in r2_content if isinstance(p, dict) and p.get("type") == "text")
        assert len(r2_imgs) == 2
        assert "[Pinned Visual Memory" in r2_text
        assert "icon_a" in r2_text and "red quadrant" in r2_text
        assert "icon_b" in r2_text and "green quadrant" in r2_text
        r2_sheet_bytes = _decode_data_uri(r2_imgs[1]["image_url"]["url"])
        with Image.open(io.BytesIO(r2_sheet_bytes)) as r2_im:
            # 2 items side by side -> 2 columns
            assert r2_im.width >= 360

        # Round 3 includes focused recall sheet JPEG for only ["icon_a"]
        r3_content = captured_payloads[2]["messages"][-1]["content"]
        r3_imgs = [p for p in r3_content if isinstance(p, dict) and p.get("type") == "image_url"]
        r3_text = "\n".join(p["text"] for p in r3_content if isinstance(p, dict) and p.get("type") == "text")
        assert len(r3_imgs) == 2
        assert "[Pinned Visual Memory" in r3_text
        r3_sheet_bytes = _decode_data_uri(r3_imgs[1]["image_url"]["url"])
        with Image.open(io.BytesIO(r3_sheet_bytes)) as r3_im:
            # Focused recall of 1 item -> single column (180 px wide)
            assert r3_im.width == 180

        # Round 3's memory_delete removed icon_a from visual_memory while leaving icon_b
        assert planner.visual_memory.keys() == ["icon_b"]

        # reset_memory clears both text working_memory and visual_memory
        planner.reset_memory()
        assert planner.working_memory == {}
        assert len(planner.visual_memory) == 0


@pytest.mark.asyncio
async def test_chunk_planner_crops_ungridded_privacy_masked_frame() -> None:
    white_jpg = _make_solid_jpeg((250, 250, 250), 400, 400)
    client = _FakeClient([white_jpg, white_jpg], width=400, height=400)

    turn = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        turn["n"] += 1
        if turn["n"] == 1:
            content = json.dumps({
                "done": False,
                "reply": "pin left and right",
                "memory_pin_crop": [
                    {"key": "left_clean", "box": [50, 50, 450, 450], "note": "should be ungridded"},
                    {"key": "right_secret", "box": [550, 50, 950, 450], "note": "should be masked"},
                ],
                "steps": [{"kind": "click", "target": "@xy:100,100"}],
            })
        else:
            content = json.dumps({"done": True, "reply": "done", "steps": []})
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
            privacy_masking=True,
            coordinate_grid=True,
            enable_visual_stream=False,
        )

        # Simulate privacy masking blacking out the right half of every captured frame
        def _fake_privacy_mask(jpeg_bytes: bytes, _region: Any) -> bytes:
            with Image.open(io.BytesIO(jpeg_bytes)) as im:
                arr = np.asarray(im.convert("RGB")).copy()
            arr[:, arr.shape[1] // 2 :] = 0
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
            return buf.getvalue()

        planner.actor._apply_privacy_mask = _fake_privacy_mask  # type: ignore[method-assign]

        res = await planner.execute("Pin visual regions safely", mode="live", max_rounds=3)
        assert res.ok is True

        left_item = planner.visual_memory.get("left_clean")
        right_item = planner.visual_memory.get("right_secret")
        assert left_item is not None and right_item is not None

        # Left crop must be clean white with NO cyan coordinate grid overlay lines
        with Image.open(io.BytesIO(left_item.jpeg_bytes)) as lim:
            larr = np.asarray(lim, dtype=np.uint8)
        cyan_pixels = int(np.count_nonzero((larr[:, :, 0] < 120) & (larr[:, :, 1] > 160) & (larr[:, :, 2] > 180)))
        assert cyan_pixels == 0
        assert float(larr.mean()) > 235.0

        # Right crop must reflect the privacy-masked black region (never unmasked original white)
        with Image.open(io.BytesIO(right_item.jpeg_bytes)) as rim:
            rarr = np.asarray(rim, dtype=np.uint8)
        assert float(rarr.mean()) < 25.0


@pytest.mark.asyncio
async def test_chunk_planner_handles_malformed_visual_memory_json_gracefully() -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    client = _FakeClient([quad_jpg, quad_jpg])

    turn = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        turn["n"] += 1
        if turn["n"] == 1:
            content = json.dumps({
                "done": False,
                "reply": "bad memory fields",
                "memory_pin_crop": [
                    "not-a-dict",
                    {"key": "", "box": [0, 0, 500, 500]},
                    {"key": "bad_box", "box": "oops"},
                    {"key": "empty_box", "box": [100, 100, 100, 200]},
                    {"key": "valid_one", "box": [0, 0, 500, 500], "note": "ok"},
                ],
                "memory_recall": "not-a-list",
                "memory_delete": {"not": "a-list"},
                "steps": [{"kind": "click", "target": "@xy:100,100"}],
            })
        else:
            content = json.dumps({
                "done": True,
                "reply": "still alive",
                "memory_pin_crop": "not-a-list",
                "memory_recall": [None, "", 123],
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
        res = await planner.execute("Handle malformed planner memory payloads", mode="live", max_rounds=3)
        assert res.ok is True
        assert planner.visual_memory.keys() == ["valid_one"]


@pytest.mark.asyncio
async def test_chunk_planner_single_turn_mode_attaches_recall_sheet() -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    client = _FakeClient([quad_jpg, quad_jpg])

    captured_payloads: list[dict[str, Any]] = []
    turn = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        turn["n"] += 1
        if turn["n"] == 1:
            content = json.dumps({
                "done": False,
                "reply": "pin one",
                "memory_pin_crop": [{"key": "target_icon", "box": [0, 0, 500, 500], "note": "red"}],
                "steps": [{"kind": "click", "target": "@xy:100,100"}],
            })
        else:
            content = json.dumps({"done": True, "reply": "done", "steps": []})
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
            conversation_mode="single_turn",
            coordinate_grid=False,
            enable_visual_stream=False,
        )
        res = await planner.execute("Single turn recall test", mode="live", max_rounds=3)
        assert res.ok is True
        r2_content = captured_payloads[1]["messages"][-1]["content"]
        r2_imgs = [p for p in r2_content if isinstance(p, dict) and p.get("type") == "image_url"]
        r2_text = "\n".join(p["text"] for p in r2_content if isinstance(p, dict) and p.get("type") == "text")
        assert len(r2_imgs) == 2
        assert "[Pinned Visual Memory" in r2_text
        assert "target_icon" in r2_text


def test_compose_recall_sheet_handles_unicode_notes_and_odd_grid_counts() -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    bank = VisualMemoryBank(max_items=6)
    for idx in range(5):
        item = bank.pin_crop(f"slot_{idx}", quad_jpg, [0, 0, 500, 500], note=f"★ icon #{idx} 日本語")
        assert item is not None
    sheet = bank.compose_recall_sheet()
    assert len(sheet) > 500
    with Image.open(io.BytesIO(sheet)) as im:
        # 5 items -> 3 cols x 2 rows
        assert im.width == 3 * 180 + 2 * 4
        assert im.height == 2 * (180 + 34) + 4


@pytest.mark.asyncio
async def test_chunk_planner_attaches_transient_strip_and_recall_sheet_together() -> None:
    from seatbox.visual_stream import VisualEventStream

    base = _make_solid_jpeg((20, 24, 30), 400, 200)
    flash = _make_quadrant_jpeg(400, 200)
    client = _FakeClient([flash, base])

    captured_payloads: list[dict[str, Any]] = []
    turn = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        turn["n"] += 1
        if turn["n"] == 1:
            content = json.dumps({
                "done": False,
                "reply": "pin crop",
                "memory_pin_crop": [{"key": "badge", "box": [0, 0, 500, 500], "note": "red"}],
                "steps": [{"kind": "click", "target": "@xy:100,100"}],
            })
        else:
            content = json.dumps({"done": True, "reply": "done", "steps": []})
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
        res = await planner.execute("Pin then inspect transient + recall", mode="live", max_rounds=1)
        assert res.ok is False and res.status == "max_rounds"
        assert planner.visual_memory.keys() == ["badge"]

        # Inject a transient flash event before Round 2
        vs = VisualEventStream(client, change_threshold=0.02, min_event_gap_ms=50.0)
        vs.note_reference_frame(base, mono_ms=100.0)
        vs.push_frame(flash, mono_ms=300.0)
        planner._visual_stream = vs

        res2 = await planner.execute("Pin then inspect transient + recall", mode="live", max_rounds=1)
        assert res2.ok is True
        r2_content = captured_payloads[1]["messages"][-1]["content"]
        r2_imgs = [p for p in r2_content if isinstance(p, dict) and p.get("type") == "image_url"]
        r2_text = "\n".join(p["text"] for p in r2_content if isinstance(p, dict) and p.get("type") == "text")
        assert len(r2_imgs) == 3
        assert "attached as image 2" in r2_text
        assert "attached as image 3" in r2_text


@pytest.mark.asyncio
async def test_prefix_cache_strips_stale_recall_sheets_emits_single_stub_and_compacts_conv_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    plain_a = _make_solid_jpeg((30, 34, 40), 400, 200)
    plain_b = _make_solid_jpeg((50, 54, 62), 400, 200)
    plain_c = _make_solid_jpeg((70, 74, 82), 400, 200)
    client = _FakeClient([quad_jpg, plain_a, plain_b, plain_c])

    captured_payloads: list[dict[str, Any]] = []
    conv_ref: dict[str, list[dict[str, Any]]] = {}
    orig_prune = cp_mod.prune_prefix_messages

    def _spy_prune(messages: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        conv_ref["messages"] = messages
        return orig_prune(messages, **kwargs)

    monkeypatch.setattr(cp_mod, "prune_prefix_messages", _spy_prune)

    turn = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        turn["n"] += 1
        if turn["n"] == 1:
            content = json.dumps({
                "done": False,
                "reply": "pin two crops",
                "memory_pin_crop": [
                    {"key": "crop_a", "box": [0, 0, 500, 500], "note": "red"},
                    {"key": "crop_b", "box": [500, 0, 1000, 500], "note": "green"},
                ],
                "steps": [{"kind": "click", "target": "@xy:100,100"}],
            })
        elif turn["n"] == 2:
            content = json.dumps({
                "done": False,
                "reply": "focus crop_a",
                "memory_recall": ["crop_a"],
                "steps": [{"kind": "click", "target": "@xy:200,200"}],
            })
        elif turn["n"] == 3:
            content = json.dumps({
                "done": False,
                "reply": "delete all crops",
                "memory_delete": ["crop_a", "crop_b"],
                "steps": [{"kind": "click", "target": "@xy:300,300"}],
            })
        else:
            content = json.dumps({"done": True, "reply": "done", "steps": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    def _all_image_urls(msgs: list[dict[str, Any]]) -> list[str]:
        return [
            p["image_url"]["url"]
            for m in msgs
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if isinstance(p, dict) and p.get("type") == "image_url"
        ]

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
            conversation_mode="prefix_cache",
            max_in_prefix_images=2,
            coordinate_grid=False,
            enable_visual_stream=False,
        )
        res = await planner.execute("Track symbols across 4 rounds", mode="live", max_rounds=5)
        assert res.ok is True
        assert res.rounds_executed == 4
        # Minor #6: _last_ungridded_jpeg is cleared in execute()'s finally block
        assert planner._last_ungridded_jpeg == b""

    # Round 1: only Round 1 primary screenshot
    r1_urls = _all_image_urls(captured_payloads[0]["messages"])
    assert len(r1_urls) == 1

    # Round 2: Round 1 primary + Round 2 primary + Round 2 recall sheet (2 items) = 3 total
    r2_urls = _all_image_urls(captured_payloads[1]["messages"])
    assert len(r2_urls) == 3
    r2_recall_url = r2_urls[-1]

    # Round 3: Round 2 primary ONLY (Round 2 recall sheet stripped!) + Round 3 primary + Round 3 recall sheet (1 item) = 3 total
    r3_urls = _all_image_urls(captured_payloads[2]["messages"])
    assert len(r3_urls) == 3
    assert r2_recall_url not in r3_urls
    r3_recall_url = r3_urls[-1]
    assert r3_recall_url != r2_recall_url

    # Round 4 (after memory_delete removed all crops): Round 3 primary + Round 4 primary = 2 total, NO stale recall sheets
    r4_msgs = captured_payloads[3]["messages"]
    r4_urls = _all_image_urls(r4_msgs)
    assert len(r4_urls) == 2
    assert r2_recall_url not in r4_urls
    assert r3_recall_url not in r4_urls

    # Every pruned user message emits at most ONE omission stub (never stacked duplicate stubs)
    for msg in r4_msgs:
        if msg.get("role") == "user" and isinstance(msg.get("content"), list):
            stubs = [
                p["text"]
                for p in msg["content"]
                if isinstance(p, dict)
                and p.get("type") == "text"
                and "omitted to preserve KV prefix cache" in str(p.get("text", ""))
            ]
            assert len(stubs) <= 1

    # Aged-out base64 images are compacted out of conv_messages in-place (Rounds 1-3 retain 0 base64 images)
    conv_msgs = conv_ref["messages"]
    user_msgs = [m for m in conv_msgs if m.get("role") == "user"]
    assert len(user_msgs) == 4
    for aged_user in user_msgs[:-1]:
        assert _all_image_urls([aged_user]) == []
    # Latest completed turn keeps at most 1 primary image (max_in_prefix_images - 1)
    assert len(_all_image_urls([user_msgs[-1]])) == 1

    # Direct unit check on prune_prefix_messages with 3 images per turn (primary + strip + recall)
    raw_msgs = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,P1"}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,S1"}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,R1"}},
                {"type": "text", "text": "turn 1"},
            ],
        },
        {"role": "assistant", "content": "a1"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,P2"}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,S2"}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,R2"}},
                {"type": "text", "text": "turn 2"},
            ],
        },
        {"role": "assistant", "content": "a2"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,P3"}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,R3"}},
                {"type": "text", "text": "turn 3"},
            ],
        },
    ]
    pruned = prune_prefix_messages(raw_msgs, max_in_prefix_images=2)
    assert _all_image_urls(pruned) == [
        "data:image/jpeg;base64,P2",
        "data:image/jpeg;base64,P3",
        "data:image/jpeg;base64,R3",
    ]
    # Turn 1 had 3 images stripped -> must emit exactly 1 omission stub, not 3
    t1_stubs = [
        p["text"]
        for p in pruned[1]["content"]
        if isinstance(p, dict) and p.get("type") == "text" and "omitted" in p["text"]
    ]
    assert len(t1_stubs) == 1
    # Turn 2 had 2 auxiliary images stripped -> must emit exactly 1 omission stub
    t2_stubs = [
        p["text"]
        for p in pruned[3]["content"]
        if isinstance(p, dict) and p.get("type") == "text" and "omitted" in p["text"]
    ]
    assert len(t2_stubs) == 1


def test_key_normalization_roundtrip_control_char_sanitization_and_recall_cap() -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    bank = VisualMemoryBank(max_items=6)

    # >64-char key round-trips consistently across pin_crop -> get / select_items / delete
    long_key = "  prefix_" + ("k" * 80) + "_suffix  "
    expected_key = normalize_key(long_key)
    assert len(expected_key) == 64
    pinned = bank.pin_crop(long_key, quad_jpg, [0, 0, 500, 500], note="ok")
    assert pinned is not None
    assert pinned.key == expected_key
    assert bank.get(long_key) is pinned
    assert bank.select_items([long_key]) == [pinned]
    assert bank.delete(long_key) is True
    assert bank.get(long_key) is None

    # Control chars, newlines, and extra whitespace are stripped/collapsed in both key and note
    dirty_key = "\x00  bad\n\tkey\x07\x1f  name\x7f  "
    dirty_note = "line1\n\x00line2\x1b[31m\t\x7f" + ("z" * 140)
    item = bank.pin_crop(dirty_key, quad_jpg, [0, 0, 500, 500], note=dirty_note)
    assert item is not None
    assert item.key == "bad key name"
    assert "\n" not in item.key and "\x00" not in item.key and "\x1f" not in item.key and "\x7f" not in item.key
    assert "\n" not in item.note and "\x00" not in item.note and "\x1b" not in item.note and "\x7f" not in item.note
    assert len(item.note) <= 120
    assert bank.get(dirty_key) is item
    assert bank.select_items([dirty_key]) == [item]
    assert bank.delete(dirty_key) is True

    # Only control chars / non-str normalize to empty and are rejected
    assert normalize_key("\x00\x01\x1f\x7f\n\t ") == ""
    assert normalize_key(123) == ""
    assert bank.pin_crop("\x00\x1f\x7f", quad_jpg, [0, 0, 500, 500]) is None

    # ChunkPlanner._apply_memory_updates normalizes keys across pin/recall/delete/unpin and caps memory_recall length
    client = _FakeClient([quad_jpg])
    planner = ChunkPlanner(
        client,
        safety=ActionSafetyGuard(review_mode="off"),
        use_fast_ocr=False,
        takeover_policy="off",
        privacy_masking=False,
        visual_memory_max_items=6,
    )
    planner._apply_memory_updates(
        {
            "memory_pin_crop": [
                {"key": long_key, "box": [0, 0, 500, 500], "note": "n\x00\x1f1"},
                {"key": dirty_key, "box": [500, 0, 1000, 500], "note": "n2"},
            ],
            "memory_recall": [long_key, dirty_key] + [f"extra_{i}\n\x00" for i in range(40)],
        },
        source_jpeg=quad_jpg,
    )
    assert planner.visual_memory.get(long_key) is not None
    assert planner.visual_memory.get(dirty_key) is not None
    assert planner._pending_visual_recall is not None
    assert len(planner._pending_visual_recall) == 12  # capped at max(12, max_items)
    assert planner._pending_visual_recall[0] == expected_key
    assert planner._pending_visual_recall[1] == "bad key name"
    assert all("\n" not in k and "\x00" not in k for k in planner._pending_visual_recall)

    # Unpin and delete with unnormalized >64-char / dirty keys succeed cleanly
    planner._apply_memory_updates({"memory_unpin": [dirty_key], "memory_delete": [long_key]})
    assert len(planner.visual_memory) == 0


@pytest.mark.asyncio
async def test_cli_planner_visual_memory_passes_recall_and_cleans_temp_files_on_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from seatbox.visual_stream import VisualEventStream

    quad_jpg = _make_quadrant_jpeg(400, 200)
    plain_jpg = _make_solid_jpeg((30, 35, 42), 400, 200)
    client = _FakeClient([plain_jpg, plain_jpg, plain_jpg])

    created_paths: list[Path] = []
    real_ntf = cp_mod.tempfile.NamedTemporaryFile

    # 1. Success path: all 3 temp files (screen, strip, recall) exist during subprocess and are unlinked after
    seen_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, out_txt: str) -> None:
            self.returncode = 0
            self._out = out_txt.encode("utf-8")

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, b""

    def _tracking_ntf(*args: Any, **kwargs: Any) -> Any:
        f = real_ntf(*args, **kwargs)
        created_paths.append(Path(f.name))
        return f

    async def _fake_exec(*cmd: str, **kwargs: Any) -> _FakeProc:
        seen_cmds.append(list(cmd))
        i_paths = [Path(cmd[i + 1]) for i, tok in enumerate(cmd) if tok == "-i"]
        assert len(i_paths) == 3
        assert all(p.is_file() for p in i_paths)
        return _FakeProc(json.dumps({"done": True, "reply": "cli ok", "steps": []}))

    monkeypatch.setattr(cp_mod.tempfile, "NamedTemporaryFile", _tracking_ntf)
    monkeypatch.setattr(cp_mod.asyncio, "create_subprocess_exec", _fake_exec)

    planner = ChunkPlanner(
        client,
        planner_url="",
        planner_cli="codex",
        use_fast_ocr=False,
        takeover_policy="off",
        privacy_masking=False,
        coordinate_grid=False,
        enable_visual_stream=False,
    )
    planner.visual_memory.pin_crop("badge", quad_jpg, [0, 0, 500, 500], note="red badge")

    vs = VisualEventStream(client, change_threshold=0.02, min_event_gap_ms=50.0)
    vs.note_reference_frame(plain_jpg, mono_ms=100.0)
    vs.push_frame(quad_jpg, mono_ms=300.0)
    planner._visual_stream = vs

    parsed, err, had_strip = await planner._plan_chunk_with_cli(
        "codex", "/usr/bin/codex", "Check recall sheet", mode="live", region=None, history=[],
    )
    assert err == ""
    assert parsed is not None and parsed["done"] is True
    assert had_strip is True
    assert len(created_paths) == 3
    assert "[Pinned Visual Memory] (contact sheet path:" in seen_cmds[0][-1]
    assert all(not p.exists() for p in created_paths)

    # 2. Failure path: NamedTemporaryFile fails on 2nd and 3rd temp file -> earlier temp files MUST still be unlinked
    for fail_on_call in (2, 3):
        created_paths.clear()
        calls = {"n": 0}

        def _failing_ntf(*args: Any, _fail_at: int = fail_on_call, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == _fail_at:
                raise OSError(f"simulated disk full on temp file #{_fail_at}")
            f = real_ntf(*args, **kwargs)
            created_paths.append(Path(f.name))
            return f

        monkeypatch.setattr(cp_mod.tempfile, "NamedTemporaryFile", _failing_ntf)
        vs2 = VisualEventStream(client, change_threshold=0.02, min_event_gap_ms=50.0)
        vs2.note_reference_frame(plain_jpg, mono_ms=100.0)
        vs2.push_frame(quad_jpg, mono_ms=300.0)
        planner._visual_stream = vs2

        parsed_err, err_msg, _ = await planner._plan_chunk_with_cli(
            "codex", "/usr/bin/codex", "Check cleanup on failure", mode="live", region=None, history=[],
        )
        assert parsed_err is None
        assert "cli_planner_error:codex:OSError:" in err_msg
        assert len(created_paths) == fail_on_call - 1
        assert all(not p.exists() for p in created_paths)


@pytest.mark.asyncio
async def test_realtime_noop_throttle_waits_on_missing_or_repeated_recall_and_bypasses_only_on_fresh_valid_recall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    client = _FakeClient([quad_jpg] * 6)

    # Track real no-op throttle sleeps per round by faking monotonic clock advance on asyncio.sleep(0.05)
    fake_now = {"t": 100.0}
    round_sleeps: dict[int, int] = {}
    turn = {"n": 0}

    monkeypatch.setattr(cp_mod.time, "monotonic", lambda: fake_now["t"])

    async def _fake_sleep(delay: float) -> None:
        if delay <= 0.1:
            round_sleeps[turn["n"]] = round_sleeps.get(turn["n"], 0) + 1
            fake_now["t"] += 2.0  # finish the 1.6s wait loop in 1 tick

    monkeypatch.setattr(cp_mod.asyncio, "sleep", _fake_sleep)

    def _handler(request: httpx.Request) -> httpx.Response:
        turn["n"] += 1
        if turn["n"] == 1:
            # Pin two crops and request a FRESH valid recall of crop_a -> should bypass wait
            content = json.dumps({
                "done": False,
                "reply": "pin and recall crop_a",
                "memory_pin_crop": [
                    {"key": "crop_a", "box": [0, 0, 500, 500], "note": "red"},
                    {"key": "crop_b", "box": [500, 0, 1000, 500], "note": "green"},
                ],
                "memory_recall": ["crop_a"],
                "steps": [],
            })
        elif turn["n"] == 2:
            # Round 2 ALREADY received crop_a; repeating memory_recall: ["crop_a"] MUST NOT bypass wait
            content = json.dumps({
                "done": False,
                "reply": "repeat crop_a",
                "memory_recall": ["crop_a"],
                "steps": [],
            })
        elif turn["n"] == 3:
            # Missing recall key MUST NOT bypass wait
            content = json.dumps({
                "done": False,
                "reply": "missing key",
                "memory_recall": ["does_not_exist"],
                "steps": [],
            })
        else:
            content = json.dumps({"done": True, "reply": "done", "steps": []})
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
            realtime=True,
            coordinate_grid=False,
            enable_visual_stream=False,
        )
        res = await planner.execute("Test realtime recall throttle", mode="live", max_rounds=5)
        assert res.ok is True
        assert res.rounds_executed == 4

    # Round 1 had a fresh valid recall -> bypassed throttle (0 sleeps)
    assert round_sleeps.get(1, 0) == 0
    # Round 2 repeated the already-delivered recall key -> throttled (>= 1 sleep)
    assert round_sleeps.get(2, 0) >= 1
    # Round 3 requested a missing recall key -> throttled (>= 1 sleep)
    assert round_sleeps.get(3, 0) >= 1


def test_visual_memory_bank_max_items_zero_is_disabled_noop() -> None:
    quad_jpg = _make_quadrant_jpeg(400, 200)
    bank = VisualMemoryBank(max_items=0)
    assert bank.max_items == 0
    assert len(bank) == 0
    assert bool(bank) is False
    assert bank.pin_crop("icon_a", quad_jpg, [0, 0, 500, 500], note="ignored") is None
    assert len(bank) == 0
    assert bank.get("icon_a") is None
    assert bank.delete("icon_a") is False
    assert bank.select_items() == []
    assert bank.describe_items() == ""
    assert bank.compose_recall_sheet() == b""

    # ChunkPlanner honors visual_memory_max_items=0 without clamping to 1
    client = _FakeClient([quad_jpg])
    planner = ChunkPlanner(
        client,
        safety=ActionSafetyGuard(review_mode="off"),
        use_fast_ocr=False,
        takeover_policy="off",
        privacy_masking=False,
        visual_memory_max_items=0,
    )
    assert planner.visual_memory.max_items == 0
    planner._apply_memory_updates(
        {
            "memory_pin_crop": [{"key": "icon_a", "box": [0, 0, 500, 500], "note": "ignored"}],
            "memory_recall": ["icon_a"],
        },
        source_jpeg=quad_jpg,
    )
    assert len(planner.visual_memory) == 0
    assert planner._pending_visual_recall is None
    assert planner._prepare_visual_memory_payload() == (b"", "")

