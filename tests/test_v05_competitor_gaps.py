"""Comprehensive tests for all 3 eval fixes + 10 competitor-issue-mined upgrades."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from PIL import Image

from skydive.chunk_planner import ChunkPlanner, detect_cli_planner
from skydive.fast_actor import ActorStep, FastActor
from skydive.fast_ocr import is_visual_only_target
from skydive.instant_commands import InstantCommandRouter
from skydive.pointing import (
    PointingResult,
    locate_target_zoom_refine,
    parse_point,
    parse_pointing_response,
)
from skydive.privacy_mask import extract_window_privacy_rects, mask_jpeg_regions
from skydive.safety_guard import ActionSafetyGuard, ApprovalTokenStore
from skydive.takeover import PhysicalTakeoverGuard


def _solid_jpeg(w: int = 320, h: int = 200, color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@dataclass
class _FakeFrame:
    jpeg_bytes: bytes
    frame_hash: str = "h1"
    width: int = 1920
    height: int = 1080


class _FakeHypr:
    def __init__(
        self,
        *,
        cursor: tuple[int, int] = (500, 400),
        monitors: list[dict[str, Any]] | None = None,
        clients: list[dict[str, Any]] | None = None,
    ) -> None:
        self.available = True
        self._cursor = cursor
        self._monitors = monitors or [
            {"id": 0, "x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1.0, "focused": True, "activeWorkspace": {"id": 1}},
        ]
        self._clients = clients or []

    def cursor_pos(self) -> tuple[int, int]:
        return self._cursor

    def monitors(self) -> list[dict[str, Any]]:
        return list(self._monitors)

    def active_monitor(self) -> dict[str, Any] | None:
        return next((m for m in self._monitors if m.get("focused")), self._monitors[0] if self._monitors else None)

    def active_monitor_region(self) -> tuple[int, int, int, int] | None:
        m = self.active_monitor()
        if not m:
            return None
        s = float(m.get("scale", 1.0) or 1.0)
        return (int(m["x"]), int(m["y"]), int(round(m["width"] / s)), int(round(m["height"] / s)))

    def clients(self) -> list[dict[str, Any]]:
        return list(self._clients)


class _FakeClient:
    def __init__(
        self,
        *,
        hypr: _FakeHypr | None = None,
        diff_changes: bool = True,
    ) -> None:
        self.width = 1920
        self.height = 1080
        self.hypr = hypr or _FakeHypr()
        self.diff_changes = diff_changes
        self.moves: list[tuple[int, int]] = []
        self.buttons: list[tuple[str, bool]] = []
        self.keys: list[tuple[int, bool]] = []
        self.mods: list[int] = []
        self.scrolls: list[tuple[float, float]] = []
        self.captured_regions: list[tuple[int, int, int, int] | None] = []
        self.last_captured_jpeg: bytes = b""
        self._clip = "original_clipboard"
        self.pasted: list[str] = []

    async def capture(self, frame_id: int, gen: int, **_kw: Any) -> _FakeFrame:
        self.captured_regions.append(None)
        raw = _solid_jpeg(320, 200, (250, 250, 250))
        self.last_captured_jpeg = raw
        return _FakeFrame(jpeg_bytes=raw, frame_hash=f"h{frame_id}")

    async def capture_region(self, frame_id: int, gen: int, rx: int, ry: int, rw: int, rh: int, **_kw: Any) -> _FakeFrame:
        self.captured_regions.append((rx, ry, rw, rh))
        raw = _solid_jpeg(320, 200, (250, 250, 250))
        self.last_captured_jpeg = raw
        return _FakeFrame(jpeg_bytes=raw, frame_hash=f"hr{frame_id}", width=rw, height=rh)

    async def capture_diff(self, frame_id: int, gen: int, **_kw: Any) -> _FakeFrame:
        if self.diff_changes:
            return _FakeFrame(jpeg_bytes=b"\xff\xd8diff", frame_hash=f"diff_{frame_id}")
        return _FakeFrame(jpeg_bytes=b"", frame_hash="h1")

    async def move_abs(self, x: int, y: int) -> None:
        self.moves.append((x, y))
        self.hypr._cursor = (x, y)

    async def button(self, btn: str, down: bool) -> None:
        self.buttons.append((btn, down))

    async def key(self, code: int, down: bool) -> None:
        self.keys.append((code, down))

    async def modifiers(self, mask: int) -> None:
        self.mods.append(mask)

    async def scroll(self, dx: float, dy: float) -> None:
        self.scrolls.append((dx, dy))

    def clipboard_get(self) -> str:
        return self._clip

    def clipboard_set(self, text: str) -> bool:
        self._clip = text
        self.pasted.append(text)
        return True


class _FakeOverlay:
    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def self_masked(self):
        import contextlib
        return contextlib.nullcontext()

    async def box(self, *args: Any, **kw: Any) -> None:
        self.events.append(("box", (args, kw)))

    async def card(self, *args: Any, **kw: Any) -> None:
        self.events.append(("card", (args, kw)))

    async def cursor(self, x: float, y: float) -> None:
        self.events.append(("cursor", (x, y)))

    async def status(self, state: str, text: str) -> None:
        self.events.append(("status", (state, text)))

    async def clear(self) -> None:
        self.events.append(("clear", None))

    async def clear_boxes(self) -> None:
        self.events.append(("clear_boxes", None))


# --- 1. Eval Fix: visual-only icon targets short-circuit OCR ---
def test_visual_only_icon_short_circuit():
    assert is_visual_only_target("red gear icon") is True
    assert is_visual_only_target("magnifying glass") is True
    assert is_visual_only_target("trash can") is True
    assert is_visual_only_target("Apply Filter") is False
    assert is_visual_only_target('click "Settings" icon') is False


# --- 2. #1 Post-action CAP_DIFF verification (Freefall #214/#1297, DeskDive #371) ---
@pytest.mark.asyncio
async def test_post_action_verification_warns_on_zero_diff():
    client_noop = _FakeClient(diff_changes=False)
    actor = FastActor(client_noop, use_fast_ocr=False, verify_effects=True, takeover_policy="off")
    res = await actor.run_chunk([ActorStep(kind="click", target="@cursor")])
    assert res.ok is True
    assert len(res.effect_warnings) == 1
    assert res.effect_warnings[0]["effect_verified"] is False
    assert res.effect_warnings[0]["post_action_warning"] == "no_visual_change_detected"

    client_ok = _FakeClient(diff_changes=True)
    actor_ok = FastActor(client_ok, use_fast_ocr=False, verify_effects=True, takeover_policy="off")
    res_ok = await actor_ok.run_chunk([ActorStep(kind="click", target="@cursor")])
    assert res_ok.ok is True
    assert res_ok.effect_warnings == []
    assert res_ok.steps[0].detail["effect_verified"] is True


# --- 3. #2 Physical User Takeover Guard (DeskDive #370, #259, #253) ---
@pytest.mark.asyncio
async def test_physical_takeover_guard_fast_and_slow_touchpad_and_policy():
    hypr = _FakeHypr(cursor=(400, 400))
    guard = PhysicalTakeoverGuard(hypr, policy="mouse_and_keyboard", deadband_px=28.0, cumulative_px=42.0, grace_ms=50.0)
    guard.reset()
    # Small idle jitter (< 28px) must NOT false-trigger (DeskDive #253)
    hypr._cursor = (402, 401)
    assert guard.check().detected is False

    # Slow deliberate touchpad drift across several polls (DeskDive #259) MUST trigger
    for dx in (8, 16, 24, 32, 44):
        hypr._cursor = (400 + dx, 400)
        ev = guard.check()
    assert ev.detected is True
    assert ev.reason == "physical_pointer_takeover"

    # keyboard_only policy (DeskDive #370) ignores pointer movement
    kb_guard = PhysicalTakeoverGuard(hypr, policy="keyboard_only")
    kb_guard.reset()
    hypr._cursor = (900, 900)
    assert kb_guard.check().detected is False

    # FastActor stops immediately on takeover when user yanks mouse mid-chunk
    ov = _FakeOverlay()
    client2 = _FakeClient(hypr=_FakeHypr(cursor=(300, 300)))
    orig_scroll = client2.scroll

    async def _human_yank(dx: float, dy: float) -> None:
        await orig_scroll(dx, dy)
        client2.hypr._cursor = (900, 700)

    client2.scroll = _human_yank  # type: ignore[method-assign]
    actor2 = FastActor(client2, overlay=ov, use_fast_ocr=False, takeover_policy="mouse_and_keyboard")
    res2 = await actor2.run_chunk([
        ActorStep(kind="scroll", scroll_dy=120),
        ActorStep(kind="click", target="@cursor"),
    ])
    assert res2.ok is False
    assert res2.status == "user_takeover"
    assert res2.takeover is not None and res2.takeover["reason"] == "physical_pointer_takeover"
    assert res2.clicks_executed == 0


# --- 4. #3 Structured MCP Review Pause + one-time approval_token (DeskDive #374) & #10 Multilingual verbs (OpenSky #957) ---
@pytest.mark.asyncio
async def test_structured_review_pause_token_and_multilingual_safety():
    store = ApprovalTokenStore(ttl_seconds=60.0)
    guard = ActionSafetyGuard(review_mode="block", token_store=store)

    # Multilingual destructive labels MUST trigger Review Pause (OpenSky #957)
    for lbl in ("Send Report", "Bezahlen", "Supprimer le compte", "送信する", "立即支付", "שלח עכשיו", "Удалить"):
        v = guard.inspect(target_label=lbl, action_type="click")
        assert v.safe is False, f"expected safety block for {lbl}"
        assert v.approval_token.startswith("skv_apv_")
        prompt = v.to_review_prompt()
        assert prompt["status"] == "review_required"
        assert prompt["approval_token"] == v.approval_token

    # Approving with the issued token allows that EXACT target once, then expires (one-time)
    v_send = guard.inspect(target_label="Send Report", action_type="click")
    tok = v_send.approval_token

    # Wrong target must NOT consume token
    wrong_guard = ActionSafetyGuard(review_mode="block", approval_token=tok, token_store=store)
    assert wrong_guard.inspect(target_label="Delete Account", action_type="click").safe is False

    # Right target consumes token once
    right_guard = ActionSafetyGuard(review_mode="block", approval_token=tok, token_store=store)
    assert right_guard.inspect(target_label="Send Report", action_type="click").safe is True
    # Replay of same token is rejected
    replay_guard = ActionSafetyGuard(review_mode="block", approval_token=tok, token_store=store)
    assert replay_guard.inspect(target_label="Send Report", action_type="click").safe is False


# --- 5. #4 Local VLM <think> stripping, pixel/unit/norm1000 normalization & 2-pass zoom-crop (DeskDive #341, #342) ---
@pytest.mark.asyncio
async def test_pointing_think_strip_coord_norm_and_zoom_refine():
    # Strip <think>...</think> and unclosed reasoning
    r1 = parse_pointing_response("<think>checking top left...</think>\n[100, 200, 300, 400]")
    assert r1.status == "found" and r1.point == (200.0, 300.0)

    r2 = parse_pointing_response("reasoning... </think> ```json\n[0.1, 0.2, 0.3, 0.4]\n```")
    assert r2.status == "found" and r2.point == (200.0, 300.0)

    # Raw pixel coords (>1000) normalized via image_size
    pt_px = parse_point("[960, 540, 1920, 1080]", image_size=(1920, 1080))
    assert pt_px == (750.0, 750.0)

    # 2-pass zoom-crop refinement maps crop coords back onto full screen
    calls: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        # Return exact center of crop -> should map cleanly near coarse center (500, 500)
        return httpx.Response(200, json={"choices": [{"message": {"content": "[450, 450, 550, 550]"}}]})

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as http:
        jpeg = _solid_jpeg(1000, 1000)
        coarse = PointingResult(status="found", point=(500.0, 500.0), bbox=(480.0, 480.0, 520.0, 520.0))
        refined = await locate_target_zoom_refine(jpeg, "tiny gear", coarse=coarse, crop_px=400, client=http)
    assert refined.status == "found"
    assert refined.source == "vision_zoom_crop"
    assert refined.point is not None
    assert abs(refined.point[0] - 500.0) < 2.0 and abs(refined.point[1] - 500.0) < 2.0
    assert len(calls) == 1


# --- 6. #5 Multi-monitor active scoping (DeskDive #372, Freefall #748) ---
@pytest.mark.asyncio
async def test_multi_monitor_scopes_to_active_monitor():
    hypr = _FakeHypr(monitors=[
        {"id": 0, "x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1.0, "focused": False, "activeWorkspace": {"id": 1}},
        {"id": 1, "x": 1920, "y": 0, "width": 2560, "height": 1440, "scale": 1.25, "focused": True, "activeWorkspace": {"id": 2}},
    ])
    client = _FakeClient(hypr=hypr)
    actor = FastActor(client, use_fast_ocr=False, scope_active_monitor=True, takeover_policy="off")
    await actor._capture_masked(region=None)
    # 2560 / 1.25 = 2048, 1440 / 1.25 = 1152
    assert client.captured_regions == [(1920, 0, 2048, 1152)]


# --- 7. #6 Privacy allowlist & blocklist masking (DeskDive #380) ---
def test_window_privacy_blocklist_and_allowlist():
    wins = [
        {"class": "chromium", "title": "Docs", "at": [0, 0], "size": [1000, 800], "mapped": True, "workspace": {"id": 1}},
        {"class": "org.keepassxc.KeePassXC", "title": "Vault", "at": [100, 100], "size": [400, 300], "mapped": True, "workspace": {"id": 1}},
    ]
    # Default blocklist redacts KeePassXC
    rects = extract_window_privacy_rects(wins, active_workspace_ids={1})
    assert rects == [(100, 100, 400, 300)]

    # Strict allowlist redacts everything except allowlisted apps
    rects_allow = extract_window_privacy_rects(wins, allowlist=["chromium"], active_workspace_ids={1})
    assert rects_allow == [(100, 100, 400, 300)]

    # Verify pixel redaction blacks out the exact region
    raw = _solid_jpeg(1000, 800, (240, 240, 240))
    masked, count = mask_jpeg_regions(raw, rects, src_size=(1000, 800))
    assert count == 1
    im = Image.open(io.BytesIO(masked))
    r, g, b = im.getpixel((250, 200))
    assert max(r, g, b) < 15  # blackened


# --- 8. #7 Zero-API-key CLI brain detection (DeskDive #307, OpenSky #1002) ---
def test_cli_planner_detection():
    assert detect_cli_planner("off") is None
    with patch("shutil.which", side_effect=lambda name: "/usr/bin/claude" if name == "claude" else None):
        assert detect_cli_planner("auto") == ("claude", "/usr/bin/claude")
        assert detect_cli_planner("codex") is None


# --- 9. #8 Deictic "here" / "this" pointing (DeskDive #160) ---
@pytest.mark.asyncio
async def test_deictic_click_and_drag_here():
    router = InstantCommandRouter()
    p1 = router.parse("click here")
    assert p1.matched and p1.steps[0].target == "@cursor"
    p2 = router.parse("double click this")
    assert p2.matched and p2.steps[0].click_count == 2 and p2.steps[0].target == "@cursor"
    p3 = router.parse("right click here")
    assert p3.matched and p3.steps[0].button == "right" and p3.steps[0].target == "@cursor"
    p4 = router.parse("drag this to Done")
    assert p4.matched and p4.steps[0].target == "@cursor" and p4.steps[0].drag_to == "Done"

    # Executing "click here" hits live cursor position with ZERO screen captures!
    client = _FakeClient(hypr=_FakeHypr(cursor=(777, 333)))
    planner = ChunkPlanner(client, use_fast_ocr=False, takeover_policy="off")
    res = await planner.execute("double click here", mode="live")
    assert res.ok is True
    assert res.clicks_executed == 1
    assert client.captured_regions == []  # 0 captures!
    assert client.moves == [(777, 333)]
    assert len([b for b in client.buttons if b == ("left", True)]) == 2


# --- 10. #9 Guide-mode hover-to-clear (DeskDive #211) ---
@pytest.mark.asyncio
async def test_guide_hover_to_clear():
    hypr = _FakeHypr(cursor=(250, 150))  # already inside box [200, 100, 300, 200]
    client = _FakeClient(hypr=hypr)
    ov = _FakeOverlay()
    planner = ChunkPlanner(client, overlay=ov, use_fast_ocr=False)
    cleared = await planner.watch_guide_hover_clear([[200.0, 100.0, 300.0, 200.0]], timeout_s=1.0, poll_interval_s=0.02)
    assert cleared is True
    assert ("clear", None) in ov.events


# --- 11. #10 Non-US keyboard layout auto-clipboard paste (OpenSky #993) ---
@pytest.mark.asyncio
async def test_non_us_layout_routes_punctuation_via_clipboard():
    client = _FakeClient()
    actor = FastActor(client, use_fast_ocr=False, takeover_policy="off")
    with patch.dict(os.environ, {"SKYDIVE_KB_LAYOUT": "de"}):
        await actor._type_text("https://example.com/a/b")
    # Should paste via clipboard instead of sending raw keycodes that map '/' -> '#' on German QWERTZ
    assert "https://example.com/a/b" in client.pasted
    assert client._clip == "original_clipboard"  # restored!
