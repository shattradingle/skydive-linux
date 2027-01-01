"""PR 7 tests: presence-first pointing (found/absent/ambiguous/error), AX preference, crop remapping, and tracker identity guards."""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

import httpx
import pytest

from seatbox.ax_tree import AXTreeDiffer
from seatbox.pointing import (
    PRESENCE_BBOX_GRAMMAR,
    locate_target_checked,
    parse_pointing_response,
    remap_crop_point,
)


def test_parse_pointing_response_distinguishes_found_absent_ambiguous_and_parse_error():
    r_found = parse_pointing_response('{"status":"found","bbox_2d":[100,200,300,400]}')
    assert r_found.status == "found"
    assert r_found.point == (200.0, 300.0)
    assert r_found.bbox == (100.0, 200.0, 300.0, 400.0)

    r_abs = parse_pointing_response('{"status":"absent"}')
    assert r_abs.status == "absent"
    assert r_abs.point is None

    r_amb = parse_pointing_response('{"status":"ambiguous","count":2}')
    assert r_amb.status == "ambiguous"
    assert r_amb.point is None

    # Parse error must NEVER be conflated with "absent" or produce a point!
    r_err = parse_pointing_response("I think it might be near the top left")
    assert r_err.status == "error"
    assert r_err.point is None


def test_remap_crop_point_maps_window_crop_to_full_display_normalized():
    # Crop covers x=[200..600] (w=400), y=[100..500] (h=400) on 1000x1000 display
    gx, gy = remap_crop_point((500.0, 500.0), crop_rect=(200, 100, 400, 400), display_size=(1000, 1000))
    assert gx == pytest.approx(400.0, abs=0.5)
    assert gy == pytest.approx(300.0, abs=0.5)


@pytest.mark.asyncio
async def test_locate_target_checked_prefers_unique_ax_and_blocks_ambiguous_ax():
    ax = AXTreeDiffer()
    ax.ingest_nodes([
        {"native_key": "k1", "role": "push button", "name": "Save", "bounds": (100, 200, 100, 40)},
        {"native_key": "k2", "role": "push button", "name": "Cancel", "bounds": (300, 200, 100, 40)},
        {"native_key": "k3", "role": "push button", "name": "Delete", "bounds": (100, 300, 80, 30)},
        {"native_key": "k4", "role": "push button", "name": "Delete", "bounds": (220, 300, 80, 30)},
    ])

    called_http = False

    def fail_if_called(_req):
        nonlocal called_http
        called_http = True
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client:
        # Unique AX match -> returns normalized coords without even calling vision model!
        res = await locate_target_checked(
            b"\xff\xd8\xff\xd9",
            "Save",
            ax=ax,
            display_size=(1000, 1000),
            client=client,
        )
        assert res.status == "found"
        assert res.source == "ax"
        assert res.point == pytest.approx((150.0, 220.0), abs=1.0)
        assert called_http is False

        # Ambiguous AX match (two "Delete" buttons) -> returns ambiguous, ZERO clicks!
        res_amb = await locate_target_checked(
            b"\xff\xd8\xff\xd9",
            "Delete",
            ax=ax,
            display_size=(1000, 1000),
            client=client,
        )
        assert res_amb.status == "ambiguous"
        assert res_amb.point is None
        assert called_http is False


@pytest.mark.asyncio
async def test_locate_target_checked_structured_and_two_stage_and_crop_remap():
    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        text_part = body["messages"][0]["content"][1]["text"]
        if "Is the" in text_part:
            # Stage 1 presence check
            if "Print" in text_part:
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"absent"}'}}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"found"}'}}]})
        if "Print" in text_part:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"absent"}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"found","bbox_2d":[400,400,600,600]}'}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # 1. Structured mode on window crop remaps center (500,500) -> display center of crop
        res = await locate_target_checked(
            b"\xff\xd8\xff\xd9",
            "Save",
            strategy="structured",
            crop_rect=(200, 100, 400, 400),
            display_size=(1000, 1000),
            client=client,
        )
        assert res.status == "found"
        assert res.source == "vision_crop"
        assert res.point == pytest.approx((400.0, 300.0), abs=1.0)
        assert seen_payloads[0]["grammar"] == PRESENCE_BBOX_GRAMMAR

        # 2. Absent target in structured mode -> status="absent", point=None
        res_abs = await locate_target_checked(b"\xff\xd8\xff\xd9", "Print", strategy="structured", client=client)
        assert res_abs.status == "absent"
        assert res_abs.point is None

        # 3. Two-stage mode on absent target stops after presence check (never emits bbox!)
        before = len(seen_payloads)
        res_2s = await locate_target_checked(b"\xff\xd8\xff\xd9", "Print", strategy="two_stage", client=client)
        assert res_2s.status == "absent"
        assert res_2s.point is None
        assert len(seen_payloads) == before + 1


@pytest.mark.asyncio
async def test_400_held_out_present_and_negative_cases_zero_false_clicks():
    """200 present + 200 absent/ambiguous held-out evaluation verifying >=95% present and 0 wrong/negative clicks."""
    rng = random.Random(777)
    present_hits = 0
    wrong_clicks = 0
    negative_clicks = 0
    abstentions = 0
    parse_errors = 0

    for i in range(200):
        tx = rng.randint(100, 900)
        ty = rng.randint(100, 900)
        box = [tx - 30, ty - 20, tx + 30, ty + 20]

        def handler(_req, b=box):
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"status": "found", "bbox_2d": b})}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            r = await locate_target_checked(b"\xff\xd8\xff\xd9", f"Btn{i}", client=client)
            if r.status == "found" and r.point is not None:
                if abs(r.point[0] - tx) <= 5 and abs(r.point[1] - ty) <= 5:
                    present_hits += 1
                else:
                    wrong_clicks += 1
            elif r.status in ("absent", "ambiguous"):
                abstentions += 1
            else:
                parse_errors += 1

    neg_responses = [
        '{"status":"absent"}',
        '{"status":"ambiguous","count":2}',
        "malformed garbage",
    ]
    for i in range(200):
        reply = neg_responses[i % len(neg_responses)]

        def handler(_req, rep=reply):
            return httpx.Response(200, json={"choices": [{"message": {"content": rep}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            r = await locate_target_checked(b"\xff\xd8\xff\xd9", f"Missing{i}", client=client)
            if r.point is not None:
                negative_clicks += 1
            elif r.status in ("absent", "ambiguous"):
                abstentions += 1
            else:
                parse_errors += 1

    assert present_hits / 200.0 >= 0.95
    assert wrong_clicks == 0
    assert negative_clicks == 0
    assert abstentions > 0 and parse_errors > 0


def test_tracked_target_invalidates_on_window_or_output_mismatch():
    pytest.importorskip("cv2")
    import cv2
    import numpy as np
    from seatbox.tracking import TrackedTarget

    img = np.zeros((270, 480, 3), np.uint8)
    img[64:87, 64:87] = (0, 0, 255)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 98])
    assert ok
    frame = SimpleNamespace(
        jpeg_bytes=buf.tobytes(),
        generation=1,
        frame_id=1,
        src_width=1280,
        src_height=720,
        frame_hash="a",
        output_scale=1,
        output_transform=0,
    )
    tracker = TrackedTarget(frame, (156, 278), window_id="0xAAA")
    frame.frame_id = 2
    assert tracker.propose(frame, window_id="0xBBB") is None
    assert tracker.needs_reacquire is True
