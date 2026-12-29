"""Presence-First Visual Pointing wired into ActionRouter, DesktopExecutor, and MCP (seatbox_locate)."""
from __future__ import annotations

import asyncio
import io
import json
import shutil
import subprocess
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from seatbox.adapters.vision_pointing import VisionPointingAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.mcp_server import SeatboxMCPServer
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat_apps import SeatAppLauncher, find_chromium_binary
from seatbox.timing import FrameMeta, FrameSubmissionFence


class _MockCropClient:
    """Deterministic NativeWaylandClient stub recording CAP_REGION crops and pointer clicks."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.hypr = SimpleNamespace(available=False, active_window=lambda: {}, cursor_pos=lambda: None)
        self.crops: list[tuple[int, int, int, int]] = []
        self.clicks: list[tuple[int, int]] = []
        self.moves: list[tuple[int, int]] = []

    def _make_jpeg(self, w: int, h: int, seed_rgb: tuple[int, int, int]) -> bytes:
        img = Image.new("RGB", (max(8, w), max(8, h)), seed_rgb)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    async def capture_region(self, frame_id: int, generation: int, rx: int, ry: int, rw: int, rh: int, **_kw: Any) -> FrameMeta:
        self.crops.append((rx, ry, rw, rh))
        # Return distinct bytes per crop dimensions so multi-view corroboration is genuinely distinct
        jb = self._make_jpeg(rw, rh, (min(255, rx % 200), min(255, ry % 200), len(self.crops) * 30 % 255))
        return FrameMeta(
            frame_id=frame_id, generation=generation, capture_epoch_ms=0, capture_mono_ms=0.0,
            width=rw, height=rh, src_width=self.width, src_height=self.height,
            cap_ms=1.0, enc_ms=1.0, jpeg_bytes=jb, frame_hash=f"crop-{len(self.crops)}",
        )

    async def capture(self, frame_id: int, generation: int, **_kw: Any) -> FrameMeta:
        jb = self._make_jpeg(self.width, self.height, (20, 20, 20))
        return FrameMeta(
            frame_id=frame_id, generation=generation, capture_epoch_ms=0, capture_mono_ms=0.0,
            width=self.width, height=self.height, src_width=self.width, src_height=self.height,
            cap_ms=1.0, enc_ms=1.0, jpeg_bytes=jb, frame_hash="full",
        )

    async def move_abs(self, x: int, y: int) -> None:
        self.moves.append((int(x), int(y)))

    async def button(self, btn: str, pressed: bool) -> None:
        if pressed and self.moves:
            self.clicks.append(self.moves[-1])

    async def ping(self) -> dict[str, Any]:
        return {"ok": True, "w": self.width, "h": self.height, "geom_seq": 1}


def _make_mock_runtime() -> tuple[Any, _MockCropClient]:
    client = _MockCropClient(1280, 720)
    fence = FrameSubmissionFence()
    ex = DesktopExecutor(
        client,  # type: ignore[arg-type]
        fence=fence,
        guard=InputGuard(enabled=False),
        ax=AXTreeDiffer(),
        settings=ExecutorSettings(press_ms=1.0, text_event_ms=1.0),
    )
    rt = SimpleNamespace(client=client, fence=fence, ax=ex.ax, executor=ex)
    return rt, client


@pytest.mark.asyncio
async def test_vision_pointing_adapter_crop_zoom_corroboration_and_click():
    rt, client = _make_mock_runtime()
    # Window at (200, 100, 500, 300): target center is exactly at window center (450, 250) in screen coords!
    # In window crop coords, center is (500, 500) normalized -> bbox [450, 440, 550, 560].
    # On the zoomed re-crop centered at (450, 250), center is ALSO (500, 500)!
    seen_images: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        img_url = body["messages"][0]["content"][0]["image_url"]["url"]
        seen_images.append(img_url)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"found","bbox_2d":[450,440,550,560]}'}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = VisionPointingAdapter(provider="vlm", url="http://127.0.0.1:11480/v1/chat/completions", http_client=http)
        router = ActionRouter([adapter])
        ctx = ActionContext(
            seat_id="unit-seat",
            runtime=rt,
            window={"at": [200, 100], "size": [500, 300]},
        )

        res = await router.execute(
            {"type": "activate", "visual_target": "Custom Gear Icon", "corroborate": True},
            ctx,
        )
        assert res["ok"] is True and res["status"] == "completed_unverified"
        assert res["route"] == "visual_pointed"
        assert res["evidence"]["corroborated"] is True
        assert res["planner_calls"] == 2
        assert res["image_bytes"] > 0

        # Two genuinely distinct CAP_REGION captures occurred (window crop + tighter zoomed re-crop!)
        assert len(client.crops) == 2
        assert client.crops[0] == (200, 100, 500, 300)
        assert client.crops[1][2] < client.crops[0][2] and client.crops[1][3] < client.crops[0][3]
        assert len(seen_images) == 2 and seen_images[0] != seen_images[1]

        # Clicked exact hitbox center (450, 250) within <= 3 px!
        assert len(client.clicks) == 1
        cx, cy = client.clicks[0]
        assert abs(cx - 450) <= 3 and abs(cy - 250) <= 3


@pytest.mark.asyncio
async def test_vision_pointing_negative_absent_ambiguous_and_unreachable_zero_clicks(monkeypatch):
    rt, client = _make_mock_runtime()

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        prompt = body["messages"][0]["content"][1]["text"]
        if "TwoIcons" in prompt:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"ambiguous","count":2}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"absent"}'}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = VisionPointingAdapter(provider="vlm", url="http://127.0.0.1:11480/v1/chat/completions", http_client=http)
        router = ActionRouter([adapter])
        ctx = ActionContext(runtime=rt, window={"x": 0, "y": 0, "w": 640, "h": 360})

        # 1. Absent -> status='absent', 0 clicks
        r_abs = await router.execute({"type": "activate", "visual_target": "MissingBtn"}, ctx)
        assert r_abs["ok"] is False and r_abs["status"] == "absent"
        assert len(client.clicks) == 0 and len(client.moves) == 0

        # 2. Ambiguous -> status='ambiguous', 0 clicks
        r_amb = await router.execute({"type": "activate", "visual_target": "TwoIcons"}, ctx)
        assert r_amb["ok"] is False and r_amb["status"] == "ambiguous"
        assert len(client.clicks) == 0 and len(client.moves) == 0

    # 3. Connection-refused grounder -> distinct status='unavailable', 0 clicks!
    unreachable_adapter = VisionPointingAdapter(provider="vlm", url="http://127.0.0.1:19997/v1/chat/completions")
    router_unavail = ActionRouter([unreachable_adapter])
    r_unavail = await router_unavail.execute(
        {"type": "activate", "visual_target": "AnyIcon"},
        ActionContext(runtime=rt, window={"x": 0, "y": 0, "w": 640, "h": 360}),
    )
    assert r_unavail["ok"] is False and r_unavail["status"] == "unavailable"
    assert len(client.clicks) == 0 and len(client.moves) == 0

    # 4. DesktopExecutor activate(visual_target=...) also refuses dispatch cleanly on unreachable grounder
    monkeypatch.setenv("SEATBOX_POINTING_URL", "http://127.0.0.1:19997/v1/chat/completions")
    rt.executor.router = router_unavail
    r_ex = await rt.executor.execute({
        "type": "activate",
        "visual_target": "AnyIcon",
        "provider": "vlm",
        "window": {"x": 0, "y": 0, "w": 640, "h": 360},
    })
    assert r_ex["ok"] is False and r_ex["status"] == "unavailable"
    assert len(client.clicks) == 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_sway_canvas_locate_and_corroborated_click():
    if not shutil.which("sway") or not shutil.which("tesseract") or not find_chromium_binary():
        pytest.skip("sway, tesseract, or chromium not installed")
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        pytest.skip("playwright not installed")

    import urllib.parse

    # Pure HTML5 <canvas> app (ZERO DOM buttons, ZERO AT-SPI buttons!) with JS hit oracle!
    html_body = """<!doctype html>
<html><body style="margin:0;overflow:hidden;background:#1c2028;">
<canvas id="c" width="1280" height="720"></canvas>
<script>
  const c = document.getElementById('c');
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#1c2028'; ctx.fillRect(0, 0, 1280, 720);
  const btns = [
    {label: 'Launch', x: 80, y: 80, w: 160, h: 48, fill: '#2a72e0'},
    {label: 'Duplicate', x: 280, y: 80, w: 160, h: 48, fill: '#3a404c'},
    {label: 'Duplicate', x: 280, y: 160, w: 160, h: 48, fill: '#3a404c'},
  ];
  ctx.font = 'bold 20px sans-serif';
  ctx.textBaseline = 'middle';
  for (const b of btns) {
    ctx.fillStyle = b.fill;
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(b.label, b.x + 28, b.y + b.h / 2);
  }
  window.__clicks = [];
  c.addEventListener('click', e => window.__clicks.push({x: e.clientX, y: e.clientY}));
</script>
</body></html>"""
    url = "data:text/html;charset=utf-8," + urllib.parse.quote(html_body)

    mcp = SeatboxMCPServer()
    launcher = SeatAppLauncher()
    try:
        res_c = await mcp._call_tool("seatbox_seat_create", {"seat_id": "point-canvas", "width": 1280, "height": 720, "enable_atspi": False})
        assert json.loads(res_c["content"][0]["text"])["ok"] is True
        seat = mcp.sessions.seat_manager.attach("point-canvas")
        assert seat is not None
        subprocess.run(["swaymsg", "default_border none"], env=seat.env, check=True, timeout=5.0)
        launched = launcher.launch_chromium(seat, url=url, extra_args=["--kiosk"])
        assert launched["ok"], launched

        rt = mcp.sessions.get("point-canvas")
        # Wait for the blue button itself, not a toolbar or a renderer error screen.
        for _ in range(100):
            rf = await rt.client.capture_region(rt.fence.next_frame_id(), rt.fence.generation, 0, 0, 520, 260, quality=92)
            rgb = np.asarray(Image.open(io.BytesIO(rf.jpeg_bytes)).convert("RGB"))
            if np.allclose(rgb[85:95, 85:95].mean(axis=(0, 1)), (42, 114, 224), atol=15):
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("Chromium did not render the canvas in the private seat")

        # 1. MCP seatbox_locate with zoomed corroboration -> found, corroborated=True, ZERO clicks!
        loc_raw = await mcp._call_tool("seatbox_locate", {
            "description": "Launch",
            "crop": [0, 0, 520, 260],
            "corroborate": True,
            "provider": "local_ocr",
            "seat_id": "point-canvas",
        })
        loc = json.loads(loc_raw["content"][0]["text"])
        assert loc["ok"] is True and loc["status"] == "found" and loc["corroborated"] is True, loc
        sx, sy = loc["screen_point"]
        assert 80 <= sx <= 240 and 80 <= sy <= 128, loc

        batched = await rt.executor.execute_batch([{
            "type": "locate", "description": "Launch", "provider": "local_ocr", "crop_rect": [0, 0, 520, 260],
        }])
        assert batched["verified"], batched
        assert batched["results"][0]["evidence"]["screen_point"] == loc["screen_point"]

        # 2. MCP seatbox_locate on Duplicate & Missing -> ambiguous / absent
        dup_loc = json.loads((await mcp._call_tool("seatbox_locate", {
            "description": "Duplicate", "crop": [0, 0, 520, 260], "provider": "local_ocr", "seat_id": "point-canvas",
        }))["content"][0]["text"])
        assert dup_loc["ok"] is False and dup_loc["status"] == "ambiguous", dup_loc

        abs_loc = json.loads((await mcp._call_tool("seatbox_locate", {
            "description": "GhostTarget", "crop": [0, 0, 520, 260], "provider": "local_ocr", "seat_id": "point-canvas",
        }))["content"][0]["text"])
        assert abs_loc["ok"] is False and abs_loc["status"] == "absent", abs_loc

        # 3. ActionRouter + VisionPointingAdapter clicks the custom <canvas> Launch button!
        router = ActionRouter([VisionPointingAdapter(provider="local_ocr")])
        r_click = await router.execute(
            {"type": "activate", "visual_target": "Launch", "crop_rect": [0, 0, 520, 260], "corroborate": True},
            ActionContext(seat_id="point-canvas", runtime=rt),
        )
        assert r_click["ok"] is True and r_click["status"] == "completed_unverified" and r_click["evidence"]["corroborated"] is True

        # Independent Chromium JS oracle verifies the exact canvas click landed inside Launch [80..240, 80..128]!
        async with async_playwright() as pw:
            browser = await pw.chromium.connect_over_cdp(launched["cdp_url"])
            page = browser.contexts[0].pages[0]
            clicks = await page.evaluate("() => window.__clicks")
            await browser.close()
        assert len(clicks) == 1, clicks
        assert 80 <= clicks[0]["x"] <= 240 and 80 <= clicks[0]["y"] <= 128, clicks
    finally:
        await mcp.sessions.close_all_isolated()


@pytest.mark.parametrize(("url", "second"), [
    (None, None),
    ("https://blocked.example/v1", None),
    ("https://allowed.example/v1", "https://blocked.example/v1"),
])
async def test_pointing_validates_each_api_host_before_capture(monkeypatch, url, second):
    monkeypatch.delenv("SEATBOX_POINTING_URL", raising=False)
    rt, client = _make_mock_runtime()
    rt.executor.policy.allowed_api_hosts = ("allowed.example",)
    pointer = VisionPointingAdapter(provider="vlm", url=url, corroborate_url=second)
    result = await pointer.locate("OK", runtime=rt, corroborate=bool(second))
    assert result["status"] == "blocked" and "disallowed_api_host" in result["reason"]
    assert result["image_bytes"] == result["planner_calls"] == 0
