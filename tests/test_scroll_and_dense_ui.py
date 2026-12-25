"""T0037 tests: Dense UI, Virtualized Scrolling (500-row list -> #387), End-of-List Guard (#9999), and 16-icon Toolbar Crop Grid."""
from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from skydive.ax_tree import AXTreeDiffer
from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import InputGuard
from skydive.navigation import VirtualizedListMatcher, locate_in_toolbar_tiles, split_toolbar_tiles
from skydive.timing import FrameMeta, FrameSubmissionFence, monotonic_ms


class _Virtualized500RowHarness:
    """Simulates a 500-row virtualized HTML/AX list (25 visible rows per viewport, recycled slots)."""

    width = 1280
    height = 720

    class _Hypr:
        available = True

        def active_window(self) -> dict[str, Any]:
            return {"address": "0xLIST", "class": "browser", "title": "500-Row Table"}

        def cursor_pos(self) -> tuple[int, int]:
            return (400, 300)

    def __init__(self, total_rows: int = 500, viewport_size: int = 25) -> None:
        self.hypr = self._Hypr()
        self.total_rows = total_rows
        self.viewport_size = viewport_size
        self.offset = 0  # 0 .. total_rows - viewport_size
        self.selected_row_id: str | None = None
        self.scroll_calls = 0

    def visible_rows(self) -> list[dict[str, Any]]:
        end = min(self.total_rows, self.offset + self.viewport_size)
        return [
            {
                "id": f"row-{i}",
                "record_id": f"rec-{i:04d}",
                "name": f"Invoice #{i} — Account {i * 7}",
                "text": f"Invoice #{i} — Account {i * 7}",
                "selected": (self.selected_row_id == f"rec-{i:04d}"),
            }
            for i in range(self.offset + 1, end + 1)
        ]

    async def move_abs(self, _x: int, _y: int) -> None:
        pass

    async def scroll(self, _dx: float, dy: float) -> None:
        self.scroll_calls += 1
        # dy < 0 scrolls down (advances 20 rows per scroll step), clamped at bottom!
        delta = int(-dy * 4)
        max_off = max(0, self.total_rows - self.viewport_size)
        self.offset = max(0, min(max_off, self.offset + delta))

    async def capture_diff(self, frame_id: int, generation: int, **_kw: Any) -> FrameMeta:
        return FrameMeta(
            frame_id=frame_id,
            generation=generation,
            capture_epoch_ms=1000 + frame_id,
            capture_mono_ms=monotonic_ms(),
            width=1280,
            height=720,
            src_width=1280,
            src_height=720,
            cap_ms=1.0,
            enc_ms=0.5,
            frame_hash=f"viewport_offset_{self.offset}",
            jpeg_bytes=b"",
            changed=True,
            full_frame=False,
        )

    def dom_state(self, _spec: dict[str, Any]) -> dict[str, Any]:
        rows = self.visible_rows()
        return {
            "ok": True,
            "url": "http://127.0.0.1/invoices",
            "text": "\n".join(r["text"] for r in rows),
            "selectors": {f"#{r['id']}": True for r in rows},
            "elements": rows,
        }


@pytest.mark.asyncio
async def test_scroll_until_500_row_virtualized_list_and_dense_16_icon_toolbar():
    """Positive: finds & selects Row #387/500 in virtualized list and achieves 16/16 (100% >=95%) dense toolbar accuracy."""
    h = _Virtualized500RowHarness(total_rows=500, viewport_size=25)
    ax = AXTreeDiffer()
    ax.set_snapshot_provider(lambda **_kw: ax.ingest_nodes([
        {
            "native_key": f"slot/{idx}",
            "role": "list item",
            "name": r["name"],
            "states": ["sensitive", "selected"] if r["selected"] else ["sensitive"],
            "bounds": (40, 80 + idx * 24, 500, 22),
        }
        for idx, r in enumerate(h.visible_rows())
    ], disable_diff=True))

    ex = DesktopExecutor(
        h,  # type: ignore[arg-type]
        fence=FrameSubmissionFence(),
        guard=InputGuard(enabled=False),
        ax=ax,
        settings=ExecutorSettings(press_ms=0),
        dom_provider=h.dom_state,
    )

    # 1. Scroll down to locate Row #387 out of 500!
    res = await ex.execute({
        "type": "scroll_until",
        "selector": "#row-387",
        "direction": "down",
        "step_dy": 5,
        "max_steps": 30,
        "settle_ms": 0,
    })
    assert res["ok"] is True and res["status"] == "verified", res
    assert res["steps"] >= 15
    assert res["end_reached"] is False

    # 2. Match & deduplicate visible virtualized rows by stable record_id and verify selection via ax_selected_equals
    matcher = VirtualizedListMatcher()
    found = matcher.find_in_visible(h.visible_rows(), record_id="rec-0387")
    assert found["ok"] is True and found["status"] == "found"
    assert found["row"]["id"] == "row-387"

    h.selected_row_id = "rec-0387"
    sel_chk = await ex.execute({
        "type": "wait_until",
        "predicate": "ax_selected_equals",
        "target": found["row"]["name"],
        "value": found["row"]["name"],
        "timeout_ms": 200,
        "poll_ms": 10,
    })
    assert sel_chk["ok"] is True and sel_chk["status"] == "verified"

    # Duplicate rows in matcher MUST return status='ambiguous' (0 clicks)
    dup_res = matcher.find_in_visible([
        {"id": "a", "text": "Duplicate Item"},
        {"id": "b", "text": "Duplicate Item"},
    ], text="Duplicate Item")
    assert dup_res["ok"] is False and dup_res["status"] == "ambiguous"

    # 3. Dense 16-icon horizontal toolbar (1280x48, 16 icons x 80px wide) -> split_toolbar_tiles + locate_in_toolbar_tiles!
    toolbar_rect = (0, 60, 1280, 48)
    tiles = split_toolbar_tiles(toolbar_rect, (1280, 720), tile_w=240, overlap_px=32)
    assert len(tiles) >= 6

    icon_hitboxes = {
        f"icon_{i:02d}": (i * 80 + 10, 68, i * 80 + 70, 100)  # (x1, y1, x2, y2)
        for i in range(16)
    }

    class _TilePointingStub:
        """Deterministic tile-scoped pointer verifying tile overlap deduplication & exact global coordinates."""

        async def locate(self, desc: str, *, crop_rect: tuple[int, int, int, int], **_kw: Any) -> dict[str, Any]:
            tx, ty, tw, th = crop_rect
            hb = icon_hitboxes.get(desc)
            if hb is None:
                return {"ok": False, "status": "absent", "screen_point": None, "image_bytes": 1200, "planner_calls": 0}
            cx = (hb[0] + hb[2]) // 2
            cy = (hb[1] + hb[3]) // 2
            if tx <= cx < tx + tw and ty <= cy < ty + th:
                return {
                    "ok": True,
                    "status": "found",
                    "screen_point": [cx, cy],
                    "point": [cx * 1000.0 / 1280.0, cy * 1000.0 / 720.0],
                    "image_bytes": 1200,
                    "planner_calls": 0,
                }
            return {"ok": False, "status": "absent", "screen_point": None, "image_bytes": 1200, "planner_calls": 0}

    hits_ok = 0
    for name, (x1, y1, x2, y2) in icon_hitboxes.items():
        loc = await locate_in_toolbar_tiles(
            name,
            toolbar_rect,
            (1280, 720),
            pointing_adapter=_TilePointingStub(),
            runtime=SimpleNamespace(),
            tile_w=240,
            overlap_px=32,
        )
        assert loc["ok"] is True and loc["status"] == "found", f"{name}: {loc}"
        sx, sy = loc["screen_point"]
        if x1 <= sx <= x2 and y1 <= sy <= y2:
            hits_ok += 1
    assert hits_ok == 16  # 100% (>=95% threshold!)

    # Missing icon MUST return absent with 0 clicks
    miss = await locate_in_toolbar_tiles(
        "nonexistent_icon",
        toolbar_rect,
        (1280, 720),
        pointing_adapter=_TilePointingStub(),
        runtime=SimpleNamespace(),
    )
    assert miss["ok"] is False and miss["status"] == "absent" and miss["screen_point"] is None


@pytest.mark.asyncio
async def test_scroll_until_negative_absent_row_9999_halts_at_end():
    """Negative: searching for non-existent row #9999 detects end-of-list and stops within max_steps returning status=='absent'."""
    h = _Virtualized500RowHarness(total_rows=500, viewport_size=25)
    ex = DesktopExecutor(
        h,  # type: ignore[arg-type]
        fence=FrameSubmissionFence(),
        guard=InputGuard(enabled=False),
        settings=ExecutorSettings(press_ms=0),
        dom_provider=h.dom_state,
    )

    res = await ex.execute({
        "type": "scroll_until",
        "selector": "#row-9999",
        "direction": "down",
        "step_dy": 10,  # 40 rows/step -> reaches bottom in ~12 steps, then 2 unchanged steps -> halts around step 14!
        "max_steps": 40,
        "stop_on_end": True,
        "settle_ms": 0,
    })
    assert res["ok"] is False
    assert res["status"] == "absent"
    assert res["end_reached"] is True
    assert res["steps"] < 40  # Stopped early via end-of-scroll detection, NOT burning all 40 steps!
    assert "scroll_end_reached" in res["error"]

    # Also test infinite-scroll feed bound: never hangs past max_steps!
    tick = {"n": 0}

    class _InfiniteFeedClient(_Virtualized500RowHarness):
        async def scroll(self, _dx: float, _dy: float) -> None:
            tick["n"] += 1

        def dom_state(self, _spec: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True, "selectors": {}, "elements": [{"id": f"dyn-{tick['n']}", "text": f"item {tick['n']}"}]}

        async def capture_diff(self, frame_id: int, generation: int, **_kw: Any) -> FrameMeta:
            return FrameMeta(frame_id, generation, 1000, monotonic_ms(), 1280, 720, 1280, 720, 1.0, 0.5, f"inf_{tick['n']}", b"")

    inf = _InfiniteFeedClient()
    ex_inf = DesktopExecutor(inf, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), dom_provider=inf.dom_state)  # type: ignore[arg-type]
    r_inf = await ex_inf.execute({
        "type": "scroll_until",
        "selector": "#never_appears",
        "max_steps": 7,
        "settle_ms": 0,
    })
    assert r_inf["ok"] is False
    assert r_inf["status"] == "absent"
    assert r_inf["steps"] == 7
    assert "scroll_max_steps_reached" in r_inf["error"]
