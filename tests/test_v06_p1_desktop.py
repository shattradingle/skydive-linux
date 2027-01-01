"""v0.6 P1 tests: Door 1 Desktop App, Try Offline, Local Whisper PTT, Task 3 CDP batch/table, Task 7 CaptureHub, Task 6 Guarded Streaming."""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.contracts import validate_action
from seatbox.control_socket import HYPR_BINDS_SNIPPET
from seatbox.desktop_app import (
    LocalWhisperPTT,
    format_receipt_status,
    probe_model_connections,
    render_desktop_cockpit_html,
    run_try_offline_demo,
)
from seatbox.policy import SecurityPolicy
from seatbox.streaming_parser import GuardedStreamDispatcher, StepsFirstActionParser
from seatbox.timing import FrameMeta
from seatbox.visual_stream import SeatCaptureHub, compute_change_bbox, extract_dirty_crop, is_region_stable


def _rgb_jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# P1 Door 1: Offline Demo, Honest Model Tiers, Whisper PTT, Receipts, Hypr Float
# ---------------------------------------------------------------------------


def test_p1_try_offline_demo_verifies_persisted_state_and_preserves_user_edit(tmp_path: Path):
    receipt = run_try_offline_demo(
        tmp_path,
        corrected_date="2026-02-04",
        user_note="User kept net-30 terms",
    )
    assert receipt.ok is True
    assert receipt.verified is True
    assert receipt.status == "verified"
    assert receipt.graded_separately_from_model is True
    assert receipt.network_calls == 0
    assert receipt.model_calls == 0
    assert receipt.sent_externally is False
    assert receipt.original_date == "2026-01-15"
    assert receipt.corrected_date == "2026-02-04"
    assert receipt.unresolved_fields == ["PO Number"]
    assert receipt.persisted_values["Due Date"] == "2026-02-04"
    assert receipt.persisted_values["PO Number"] == "[UNRESOLVED]"
    assert receipt.persisted_values["User Note"] == "User kept net-30 terms"
    assert Path(receipt.exported_copy_path).is_file()


def test_p1_honest_model_tiers_receipt_badges_and_hypr_floating_rules():
    opts = probe_model_connections(env={}, grounder_url="http://127.0.0.1:1")
    ids = [o.id for o in opts]
    assert ids == ["try_offline", "byos_subscription", "api_key", "local_model", "existing_agent_mcp"]
    local_opt = next(o for o in opts if o.id == "local_model")
    assert "NOT equivalent to frontier planners" in local_opt.limitations

    assert format_receipt_status({"status": "verified", "verified": True})["badge"] == "Verified"
    assert format_receipt_status({"status": "ok", "ok": True})["badge"] == "Needs verification"
    assert format_receipt_status({"status": "completed_unverified", "ok": True})["badge"] == "Needs verification"
    assert format_receipt_status({"status": "blocked_safety"})["badge"] == "Awaiting approval"

    assert "bind = CTRL, Space" in HYPR_BINDS_SNIPPET
    assert "windowrulev2 = float" in HYPR_BINDS_SNIPPET

    html_doc = render_desktop_cockpit_html(options=opts, whisper_ready=False)
    assert "Show me" in html_doc and "Do it" in html_doc and "Pause here" in html_doc
    assert "Stop run" in html_doc and "Needs verification" in html_doc


@pytest.mark.asyncio
async def test_p1_local_whisper_ptt_loopback_mock():
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/inference":
            return httpx.Response(200, json={"text": "change due date to January 22"})
        return httpx.Response(404)

    ptt = LocalWhisperPTT("http://127.0.0.1:8093")
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        res = await ptt.transcribe_wav(b"RIFF\x00\x00\x00\x00WAVE", client=http)
    assert res["ok"] is True
    assert res["text"] == "change due date to January 22"


# ---------------------------------------------------------------------------
# P1 Task 3: cdp_extract_table, cdp_batch_fill, redirect origin check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task3_cdp_extract_table_and_batch_fill_with_conflict_prefix():
    assert validate_action({"type": "cdp_extract_table"}) == (True, "")
    assert validate_action({"type": "cdp_batch_fill", "writes": [{"selector": "#name", "value": "Ada"}]}) == (True, "")
    assert validate_action({"type": "cdp_batch_fill", "writes": []})[0] is False

    # Mock Playwright Page & Locators
    state: dict[str, str] = {"#client": "", "#notes": "keep my edit", "#pwd": ""}

    class _FakeLoc:
        def __init__(self, sel: str, *, protected: bool = False, disabled: bool = False) -> None:
            self.sel = sel
            self.protected = protected
            self.disabled = disabled

        async def count(self) -> int:
            return 1 if self.sel in state else 0

        @property
        def first(self) -> _FakeLoc:
            return self

        async def is_visible(self) -> bool:
            return True

        async def evaluate(self, js: str, arg: Any = None) -> Any:
            if "isProtected" in js:
                return {"tag": "input", "inputType": "password" if self.protected else "text", "disabled": self.disabled, "isProtected": self.protected}
            if arg is not None:
                state[self.sel] = str(arg)
            return None

        async def fill(self, val: str, timeout: int = 3000) -> None:
            state[self.sel] = val

        async def input_value(self, timeout: int = 3000) -> str:
            return state[self.sel]

    class _FakePage:
        url = "https://app.example.test/invoices/new"

        async def evaluate(self, js: str, opts: dict[str, Any]) -> dict[str, Any]:
            return {
                "found": True,
                "url": self.url,
                "headers": ["Item", "Qty", "Price", "Secret"],
                "rows": [["Widget", "2", "15.00", "<protected>"], ["Cable", "1", "8.50", "<protected>"]],
                "row_count": 2,
                "truncated": False,
            }

        def locator(self, sel: str) -> _FakeLoc:
            return _FakeLoc(sel, protected=(sel == "#pwd"))

        async def goto(self, url: str, wait_until: str = "domcontentloaded", timeout: int = 3000) -> None:
            # Simulate redirect to disallowed domain
            self.url = "https://evil-redirect.invalid/phish"

        async def title(self) -> str:
            return "Invoices"

    page = _FakePage()
    fake_browser = SimpleNamespace(contexts=[SimpleNamespace(pages=[page])], is_connected=lambda: True)
    policy = SecurityPolicy(allowed_domains=("app.example.test",))
    cdp = BrowserCdpAdapter(policy=policy)
    cdp._browsers["http://127.0.0.1:9222"] = fake_browser

    # 1. cdp_extract_table with allowlisted columns
    tab_res = await cdp._exec_extract_table(page, {"columns": ["Item", "Price"]})
    assert tab_res["ok"] is True and tab_res["status"] == "verified"
    assert tab_res["evidence"]["headers"] == ["Item", "Price"]
    assert tab_res["evidence"]["records"] == [{"Item": "Widget", "Price": "15.00"}, {"Item": "Cable", "Price": "8.50"}]

    # 2. cdp_batch_fill preserves user edit and stops cleanly at protected password field
    batch_res = await cdp._exec_batch_fill(
        page,
        {
            "expected_origin": "https://app.example.test",
            "writes": [
                {"selector": "#client", "value": "Northwind"},
                {"selector": "#notes", "value": "overwrite attempt", "preserve_existing": True},
                {"selector": "#pwd", "value": "hunter2"},
            ],
        },
        timeout_ms=2000,
    )
    assert batch_res["ok"] is False
    assert batch_res["status"] == "protected"
    assert batch_res["evidence"]["completed_prefix"] == 2
    assert batch_res["evidence"]["failed_index"] == 2
    assert len(batch_res["evidence"]["pending_writes"]) == 1
    assert state["#client"] == "Northwind"
    assert state["#notes"] == "keep my edit"
    assert state["#pwd"] == ""

    # 3. Redirect to disallowed domain after goto is blocked
    nav_res = await cdp._exec_navigate(page, {"url": "https://app.example.test/go"}, timeout_ms=2000)
    assert nav_res["ok"] is False and nav_res["status"] == "blocked"
    assert "redirect_domain_blocked" in nav_res["error"]


# ---------------------------------------------------------------------------
# P1 Task 7: Dirty-Rect Crops, Region Stability & Single-Owner SeatCaptureHub
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task7_dirty_bbox_stability_and_seat_capture_hub():
    base = np.full((120, 200, 3), 20, dtype=np.uint8)
    moved = base.copy()
    moved[10:30, 150:180] = (230, 200, 40)  # small 30x20 spinner top-right (2.5% area)

    bbox, frac = compute_change_bbox(base, moved, logical_size=(1000, 600))
    assert bbox is not None
    assert 0.01 < frac < 0.05
    # Left target region is still stable despite right-side spinner!
    assert is_region_stable(base, moved, (0.0, 0.0, 0.5, 1.0)) is True
    assert is_region_stable(base, moved, (0.7, 0.0, 1.0, 0.5)) is False

    jpg_base = _rgb_jpeg(base)
    jpg_moved = _rgb_jpeg(moved)
    crop = extract_dirty_crop(jpg_moved, bbox, src_size=(1000, 600))
    assert len(crop) > 0

    frames = [
        FrameMeta(1, 1, 1, 1.0, 200, 120, 1000, 600, 1.0, 0.5, "h1", jpg_base, geometry_seq=1, changed=True, full_frame=True),
        FrameMeta(2, 1, 2, 2.0, 200, 120, 1000, 600, 1.0, 0.5, "h2", jpg_moved, geometry_seq=1, changed=True, full_frame=False),
        FrameMeta(3, 1, 3, 3.0, 200, 120, 1000, 600, 1.0, 0.5, "h3", jpg_base, geometry_seq=2, changed=True, full_frame=True),
    ]

    class _HubClient:
        geometry_seq = 1

        async def capture(self, fid: int, gen: int, **kw: Any) -> FrameMeta:
            return frames.pop(0)

        async def capture_diff(self, fid: int, gen: int, **kw: Any) -> FrameMeta:
            return frames.pop(0)

    seen: list[dict[str, Any]] = []
    hub = SeatCaptureHub(_HubClient())
    hub.subscribe(seen.append)

    p1 = await hub.poll_once()
    p2 = await hub.poll_once()
    p3 = await hub.poll_once()
    assert len(seen) == 3
    assert p1["full_refresh"] is True
    assert p2["full_refresh"] is False and len(p2["dirty_crop_bytes"]) > 0
    assert p3["full_refresh"] is True and p3["geometry_seq"] == 2


# ---------------------------------------------------------------------------
# P1 Task 6: Versioned StepsFirstActionParser & GuardedStreamDispatcher
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task6_versioned_stream_parser_byte_splits_early_dispatch_and_divergence_hold():
    payload = (
        '{"steps":['
        '{"seq_id":1,"kind":"click","target":"Next","reversible":true},'
        '{"seq_id":1,"kind":"click","target":"Next","reversible":true},'
        '{"seq_id":2,"kind":"click","target":"Delete account"},'
        '{"seq_id":3,"kind":"scroll","scroll_dy":3}'
        '],"done":false,"reply":"done'  # intentionally truncated malformed suffix
    )
    # 1-byte split test + deduplication + risk classification
    parser = StepsFirstActionParser()
    envelopes: list[dict[str, Any]] = []
    for ch in payload:
        envelopes.extend(parser.feed_envelopes(ch))
    assert len(envelopes) == 3  # duplicate seq_id=1 dropped cleanly!
    assert envelopes[0]["eligible_early_dispatch"] is True
    assert envelopes[1]["eligible_early_dispatch"] is False  # destructive verb deferred!
    assert envelopes[2]["eligible_early_dispatch"] is True

    # GuardedStreamDispatcher: early step diverges on assert_text_visible -> cancels suffix & compensates once
    executed: list[str] = []
    compensated: list[str] = []

    async def _exec(step: dict[str, Any]) -> dict[str, Any]:
        executed.append(str(step.get("target") or step.get("kind")))
        return {"ok": True}

    async def _assert(name: str, expected: Any, res: dict[str, Any]) -> bool:
        return False if name == "assert_text_visible" else True

    async def _comp(step: dict[str, Any], rev: str) -> bool:
        compensated.append(f"{step.get('target')}@{rev}")
        return True

    dispatcher = GuardedStreamDispatcher(execute_fn=_exec, assert_fn=_assert, compensate_fn=_comp)
    div_stream = [
        '{"steps":[{"kind":"click","target":"Tab B","reversible":true,"assert_text_visible":"Expected Heading"},',
        '{"kind":"click","target":"Send email"}]}',
    ]
    out = await dispatcher.run_stream(div_stream, doc_revision="rev-7", user_edit_intervened=False)
    assert out["ok"] is False
    assert out["status"] == "diverged_hold"
    assert out["failed_index"] == 0
    assert out["compensated"] is True
    assert compensated == ["Tab B@rev-7"]
    # Consequential "Send email" was NEVER executed after divergence!
    assert executed == ["Tab B"]

    # When a user edit intervened, compensation MUST NOT fire
    dispatcher2 = GuardedStreamDispatcher(execute_fn=_exec, assert_fn=_assert, compensate_fn=_comp)
    out2 = await dispatcher2.run_stream(div_stream, doc_revision="rev-7", user_edit_intervened=True)
    assert out2["compensated"] is False
