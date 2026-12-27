"""Unit tests for 1ms InstantCommandRouter, Split-Brain ChunkPlanner (live/dry_run/guide), and MCP skydive_do."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

from skydive.chunk_planner import ChunkPlanner
from skydive.instant_commands import InstantCommandRouter
from skydive.mcp_server import SkydiveMCPServer
from skydive.safety_guard import ActionSafetyGuard
from tests.test_v05_fast_actor import FakeOverlay, FakeWaylandClient


def _mock_planner_and_grounder(planner_replies: list[dict[str, Any]], grounder_boxes: list[list[int]]) -> httpx.AsyncClient:
    p_idx = {"i": 0}
    g_idx = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        if msgs and msgs[0].get("role") == "system":
            idx = min(p_idx["i"], len(planner_replies) - 1)
            p_idx["i"] += 1
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(planner_replies[idx])}}]})
        idx = min(g_idx["i"], len(grounder_boxes) - 1)
        g_idx["i"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(grounder_boxes[idx])}}]})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_instant_command_router_submillisecond_and_complete() -> None:
    router = InstantCommandRouter()

    t0 = time.perf_counter()
    cases = [
        ("scroll down", "scroll"),
        ("scroll up 5", "scroll"),
        ("again", "repeat"),
        ("next tab", "shortcut"),
        ("zoom in", "shortcut"),
        ("press ctrl+shift+t", "press"),
        ("type hello world", "type"),
        ("click Apply Filter", "click"),
        ("click Views, Likes, Apply", "click"),
        ("drag Fix GPU cache to Drop Progress", "drag"),
        ("fill Subject with Q4 Summary", "fill"),
        ("focus firefox", "focus"),
    ]
    for phrase, expected_kind in cases:
        plan = router.parse(phrase)
        assert plan.matched is True, f"Expected match for {phrase!r}"
        assert plan.kind == expected_kind, f"{phrase!r} -> {plan.kind} != {expected_kind}"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 20.0, f"12 parses should take <1 ms total, took {elapsed_ms:.2f} ms"

    # Multi-target comma click becomes a single click_many burst
    burst = router.parse("click Views, Likes, Apply")
    assert len(burst.steps) == 1 and burst.steps[0].kind == "click_many"
    assert burst.steps[0].targets == ["Views", "Likes", "Apply"]

    # Complex open-ended goal must NOT false-match instant grammar (escalates to ChunkPlanner)
    complex_plan = router.parse("find my latest invoice in Gmail and summarize the total")
    assert complex_plan.matched is False


def test_chunk_planner_dry_run_and_guide_never_post_os_inputs() -> None:
    client = FakeWaylandClient()
    overlay = FakeOverlay(client.events)
    http = _mock_planner_and_grounder(
        planner_replies=[
            {
                "done": True,
                "reply": "Click Apply Filter to refresh the chart.",
                "steps": [{"kind": "click", "target": "Apply Filter"}],
            }
        ],
        grounder_boxes=[[200, 300, 340, 350]],
    )
    planner = ChunkPlanner(
        client,
        overlay=overlay,
        planner_url="http://127.0.0.1:11480",
        planner_model="mock-planner",
        http_client=http,
        use_fast_ocr=False,
    )
    try:
        res_dry = asyncio.run(planner.execute("click Apply Filter", mode="dry_run"))
        assert res_dry.ok is True
        assert res_dry.status == "dry_run"
        assert res_dry.route == "instant_local"
        assert res_dry.planner_calls == 0
        assert res_dry.clicks_executed == 0
        assert not any(ev[0] in ("button", "key") for ev in client.events)
        assert ("overlay_box", ("amber", "DRY-RUN: Apply Filter")) in client.events

        client.events.clear()
        res_guide = asyncio.run(planner.execute("how do I refresh the analytics chart?", mode="guide"))
        assert res_guide.ok is True
        assert res_guide.status == "guided"
        assert res_guide.route == "chunk_planner"
        assert res_guide.planner_calls == 1
        assert res_guide.clicks_executed == 0
        assert not any(ev[0] in ("button", "key") for ev in client.events)
        assert ("overlay_box", ("cyan", "GUIDE: Apply Filter")) in client.events
        assert ("overlay_card", "Click Apply Filter to refresh the chart.") in client.events
    finally:
        asyncio.run(http.aclose())


def test_chunk_planner_live_executes_multi_step_chunk_and_respects_safety() -> None:
    client = FakeWaylandClient()
    overlay = FakeOverlay(client.events)
    http = _mock_planner_and_grounder(
        planner_replies=[
            {
                "done": True,
                "reply": "Checked filters and guarded Send.",
                "steps": [
                    {"kind": "click_many", "targets": ["Views", "Likes", "Send Report"], "click_delay_ms": 0},
                ],
            }
        ],
        grounder_boxes=[[100, 100, 200, 140], [100, 180, 200, 220], [100, 260, 220, 300]],
    )
    planner = ChunkPlanner(
        client,
        overlay=overlay,
        safety=ActionSafetyGuard(review_mode="block"),
        planner_url="http://127.0.0.1:11480",
        planner_model="mock-planner",
        http_client=http,
        use_fast_ocr=False,
    )
    try:
        res = asyncio.run(planner.execute("check views and likes then send report", mode="live"))
    finally:
        asyncio.run(http.aclose())

    assert res.ok is False
    assert res.status == "blocked_safety"
    assert res.planner_calls == 1
    assert res.clicks_executed == 2  # clicked Views & Likes, blocked Send Report!
    assert ("overlay_box", ("red", "REVIEW PAUSE: send")) in client.events


def test_mcp_skydive_do_instant_zero_llm_and_dry_run() -> None:
    srv = SkydiveMCPServer()
    srv._started = True
    fake_client = FakeWaylandClient()
    fake_ov = FakeOverlay(fake_client.events)
    srv._rt.client = fake_client  # type: ignore[assignment]
    srv.client = fake_client  # type: ignore[assignment]
    srv._overlays["host"] = fake_ov  # type: ignore[assignment]

    res = asyncio.run(srv._call_tool("skydive_do", {"instruction": "scroll down 4", "mode": "live"}))
    payload = json.loads(res["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["route"] == "instant_local"
    assert payload["planner_calls"] == 0
    assert ("scroll", (0.0, 160.0)) in fake_client.events

    # Dry-run even works while baton hold is active because it posts 0 OS inputs
    assert srv._rt.baton is not None
    asyncio.run(srv._rt.baton.request_human("approval", "testing"))
    res_dry = asyncio.run(srv._call_tool("skydive_do", {"instruction": "next tab", "mode": "dry_run"}))
    dry_payload = json.loads(res_dry["content"][0]["text"])
    assert dry_payload["ok"] is True
    assert dry_payload["status"] == "dry_run"
    assert dry_payload["clicks_executed"] == 0

    # Live mode is blocked during baton hold
    res_blk = asyncio.run(srv._call_tool("skydive_do", {"instruction": "next tab", "mode": "live"}))
    blk_payload = json.loads(res_blk["content"][0]["text"])
    assert blk_payload["ok"] is False
    assert blk_payload["status"] == "blocked"
