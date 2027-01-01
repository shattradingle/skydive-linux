"""T0017: Unified Semantic Action Router & Contract v3 receipt tests."""
from __future__ import annotations

from typing import Any

import pytest

from seatbox.contracts import CONTRACT_V3_VERSION
from seatbox.router import LADDER_ORDER, ActionContext, ActionRouter


class _StubAdapter:
    def __init__(
        self,
        name: str,
        *,
        supported_apps: set[str] | None = None,
        response: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.supported_apps = supported_apps
        self.response = response or {"ok": True, "status": "verified"}
        self.calls: list[tuple[dict[str, Any], ActionContext]] = []

    def supports(self, intent: dict[str, Any], ctx: ActionContext) -> bool:
        if self.supported_apps is None:
            return True
        return (ctx.app_filter or "") in self.supported_apps

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        self.calls.append((intent, ctx))
        return dict(self.response)


@pytest.mark.asyncio
async def test_router_priority_ladder_cdp_atspi_and_vision_fallthrough():
    # Register intentionally out of order to prove strict LADDER_ORDER enforcement
    vlm = _StubAdapter(
        "vlm_fallback",
        response={"ok": True, "status": "completed_unverified", "planner_calls": 1, "image_bytes": 65000},
    )
    atspi = _StubAdapter(
        "atspi_direct",
        supported_apps={"zenity", "gtk-app"},
        response={"ok": True, "status": "verified", "evidence": {"exact_value_match": True}},
    )
    cdp = _StubAdapter(
        "browser_cdp",
        supported_apps={"chromium"},
        response={"ok": True, "status": "verified", "evidence": {"dom_value": "hello"}},
    )
    router = ActionRouter([vlm, atspi, cdp])
    assert [a.name for a in router.ordered_adapters()] == ["browser_cdp", "atspi_direct", "vlm_fallback"]

    # 1. Browser intent -> handled by browser_cdp, 0 AT-SPI/vision calls, 0 planner calls, 0 image bytes
    r_web = await router.execute(
        {"type": "set_value", "target": "Search", "value": "hello"},
        ActionContext(seat_id="seat-1", app_filter="chromium"),
    )
    assert r_web["contract_version"] == CONTRACT_V3_VERSION
    assert r_web["ok"] is True
    assert r_web["status"] == "verified"
    assert r_web["route"] == "browser_cdp"
    assert r_web["seat_id"] == "seat-1"
    assert r_web["planner_calls"] == 0 and r_web["image_bytes"] == 0
    assert len(cdp.calls) == 1 and len(atspi.calls) == 0 and len(vlm.calls) == 0

    # 2. GTK intent -> browser_cdp unsupported, handled by atspi_direct, 0 vision calls
    r_gtk = await router.execute(
        {"type": "set_value", "target": "Name", "value": "Alice"},
        ActionContext(seat_id="seat-2", app_filter="zenity"),
    )
    assert r_gtk["ok"] is True and r_gtk["status"] == "verified"
    assert r_gtk["route"] == "atspi_direct"
    assert r_gtk["planner_calls"] == 0 and r_gtk["image_bytes"] == 0
    assert len(atspi.calls) == 1 and len(vlm.calls) == 0

    # 3. Custom canvas app -> both CDP and AT-SPI unsupported -> falls through cleanly to vlm_fallback
    r_canvas = await router.execute(
        {"type": "activate", "target": "DrawTool"},
        ActionContext(seat_id="seat-3", app_filter="blender-canvas"),
    )
    assert r_canvas["ok"] is True
    assert r_canvas["status"] == "completed_unverified"
    assert r_canvas["route"] == "vlm_fallback"
    assert r_canvas["planner_calls"] == 1 and r_canvas["image_bytes"] == 65000
    assert len(vlm.calls) == 1
    assert [a["adapter"] for a in r_canvas["attempts"]] == ["browser_cdp", "atspi_direct", "vlm_fallback"]


@pytest.mark.asyncio
async def test_router_negative_halts_on_ambiguous_protected_and_blocked():
    vision_clicks = _StubAdapter("visual_pointed", response={"ok": True, "status": "verified", "image_bytes": 12000})
    vlm_clicks = _StubAdapter("vlm_fallback", response={"ok": True, "status": "verified", "planner_calls": 1, "image_bytes": 80000})

    for halt_status, err in (
        ("ambiguous", "multiple_matching_buttons:Save"),
        ("protected", "protected_password_field"),
        ("blocked", "target_disabled:Submit"),
    ):
        atspi = _StubAdapter("atspi_direct", response={"ok": False, "status": halt_status, "error": err})
        router = ActionRouter([atspi, vision_clicks, vlm_clicks])
        res = await router.execute({"type": "activate", "target": "Save"}, ActionContext(app_filter="gtk"))
        assert res["ok"] is False
        assert res["status"] == halt_status
        assert res["route"] == "atspi_direct"
        assert res["error"] == err
        assert res["planner_calls"] == 0 and res["image_bytes"] == 0
        # STRICT STOP RULE: lower pixel/VLM adapters MUST NEVER be invoked!
        assert len(vision_clicks.calls) == 0
        assert len(vlm_clicks.calls) == 0


@pytest.mark.asyncio
async def test_router_modes_env_override_and_invalid_intent(monkeypatch):
    atspi = _StubAdapter("atspi_direct", response={"ok": False, "status": "unsupported", "error": "custom_canvas"})
    vlm = _StubAdapter("vlm_fallback", response={"ok": True, "status": "verified", "planner_calls": 1, "image_bytes": 40000})
    router = ActionRouter([atspi, vlm])

    # semantic_only mode: NEVER invokes vlm_fallback even when AT-SPI returns unsupported
    monkeypatch.setenv("SEATBOX_ROUTER_MODE", "semantic_only")
    r_sem = await router.execute({"type": "activate", "target": "CanvasBtn"})
    assert r_sem["ok"] is False and r_sem["status"] == "unsupported"
    assert r_sem["route"] == "none"
    assert len(atspi.calls) == 1 and len(vlm.calls) == 0

    # vlm_only mode: skips semantic adapters completely for rollback / shadow A/B
    monkeypatch.setenv("SEATBOX_ROUTER_MODE", "vlm_only")
    r_vlm = await router.execute({"type": "activate", "target": "CanvasBtn"})
    assert r_vlm["ok"] is True and r_vlm["route"] == "vlm_fallback"
    assert len(atspi.calls) == 1 and len(vlm.calls) == 1

    # Invalid action fails preflight with 0 adapter calls
    r_bad = await router.execute({"type": "unknown_op"})
    assert r_bad["ok"] is False and r_bad["status"] == "failed" and r_bad["attempts"] == []

    # Invalid mode raises ValueError
    with pytest.raises(ValueError, match="invalid_router_mode"):
        ActionRouter([], mode="bogus")
    assert LADDER_ORDER == (
        "ipc_cli",
        "browser_cdp",
        "atspi_direct",
        "visual_tracked",
        "visual_pointed",
        "vlm_fallback",
    )
