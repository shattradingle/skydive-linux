"""v0.6 P2 tests: Task 1 coordinate contract & consensus, Task 2 icon detector & SoM, Task 4 TieredPlannerRouter, Task 5 AppMemoryStore."""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from seatbox.app_memory import AppMemoryStore
from seatbox.chunk_planner import TieredPlannerRouter
from seatbox.pointing import PointingResult, locate_target_consensus, parse_coordinate_contract, parse_point
from seatbox.som import build_som_index
from seatbox.ui_detector import detect_ui_elements


# ---------------------------------------------------------------------------
# Task 1: Unified Coordinate Contract & Consensus Localization
# ---------------------------------------------------------------------------


def test_task1_coordinate_contract_units_formats_crop_dpi_rotation():
    # Reproduced defect: on 1920x1080, BOTH list [1440, 540] AND structured dict must yield (750.0, 500.0)
    p_list = parse_point("[1440, 540]", image_size=(1920, 1080))
    p_obj = parse_point('{"point": [1440, 540], "units": "pixels"}', image_size=(1920, 1080))
    assert p_list == (750.0, 500.0)
    assert p_obj == (750.0, 500.0)

    # Fractional box [0..1] must NOT become ~1px; center of [0.25, 0.25, 0.75, 0.75] is (500, 500)
    p_frac = parse_coordinate_contract([0.25, 0.25, 0.75, 0.75], units="0..1")
    assert p_frac == (500.0, 500.0)

    # XML <point> and click(x, y) formats
    assert parse_point('<point x="250" y="750"/>') == (250.0, 750.0)
    assert parse_point("click(0.4, 0.6)") == (400.0, 600.0)

    # Crop origin + DPI + rotation round-trip
    p_crop = parse_coordinate_contract(
        [100, 50],
        units="pixels",
        crop_origin=(400, 200),
        crop_size=(200, 100),
        display_size=(1000, 1000),
    )
    assert p_crop == (500.0, 250.0)

    p_rot = parse_coordinate_contract([250, 100], units="0..1000", rotation=90)
    assert p_rot == (100.0, 750.0)

    # Out-of-range coordinates rejected
    with pytest.raises(ValueError, match="out of"):
        parse_coordinate_contract([1.5, 0.5], units="0..1")
    with pytest.raises(ValueError, match="exceeds bounds"):
        parse_coordinate_contract([2500, 100], units="pixels", image_size=(1920, 1080))


def test_task1_locate_target_consensus_agreement_and_abstention():
    c1 = PointingResult(status="found", point=(400.0, 300.0))
    c2 = PointingResult(status="found", point=(408.0, 306.0))
    agreed = locate_target_consensus([c1, c2], tolerance_norm=25.0)
    assert agreed.status == "found" and agreed.corroborated is True
    assert agreed.point == (404.0, 303.0)

    c_far = PointingResult(status="found", point=(700.0, 300.0))
    disagreed = locate_target_consensus([c1, c_far], tolerance_norm=25.0)
    assert disagreed.status == "ambiguous" and disagreed.corroborated is False and disagreed.point is None


# ---------------------------------------------------------------------------
# Task 2: Local UI Icon Detector & Generation-Bound Set-of-Mark Index
# ---------------------------------------------------------------------------


def test_task2_ui_detector_and_som_dedup_nested_and_stale_generation():
    # Draw synthetic dark UI with 2 distinct square icons + a wide card
    im = Image.new("RGB", (320, 180), (14, 22, 28))
    dr = ImageDraw.Draw(im)
    dr.rectangle([20, 20, 52, 52], outline=(230, 240, 245), width=2)
    dr.rectangle([80, 20, 112, 52], outline=(62, 198, 184), width=2)
    dr.rectangle([20, 80, 260, 150], outline=(160, 190, 200), width=2)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    jpg = buf.getvalue()

    els, elapsed_ms = detect_ui_elements(np.asarray(im))
    assert len(els) >= 2
    assert elapsed_ms < 250.0

    som = build_som_index(
        observation_generation=5,
        dom_elements=[
            {"role": "dialog", "name": "Settings", "bounds": [10, 10, 300, 160], "id": "dlg"},
            {"role": "button", "name": "Save", "bounds": [20, 20, 32, 32], "id": "btn-save"},
        ],
        ax_nodes=[
            # Near-identical duplicate of Save button -> should be deduplicated
            SimpleNamespace(role="push button", name="Save", bounds=(21, 20, 31, 32), bounds_valid=True, native_key="ax1"),
        ],
        ocr_boxes=[{"text": "Cancel", "bbox": [80, 20, 32, 32]}],
        icon_boxes=els,
    )
    # Preserves both outer dialog AND nested Save button, suppresses near-identical AX duplicate
    labels = [(e.role, e.label, e.source) for e in som.elements]
    assert ("dialog", "Settings", "dom") in labels
    assert ("button", "Save", "dom") in labels
    assert ("push button", "Save", "atspi") not in labels

    # Valid generation resolves cleanly; stale generation rejects!
    hit, err = som.resolve(2, current_generation=5)
    assert hit is not None and err == "" and hit.label == "Save"
    stale_hit, stale_err = som.resolve(2, current_generation=6)
    assert stale_hit is None and "stale_som_generation" in stale_err

    rendered = som.render_overlay_jpeg(jpg)
    assert rendered != jpg and len(rendered) > 0


# ---------------------------------------------------------------------------
# Task 4: TieredPlannerRouter (£0 Local Default + Spend Cap Enforcement)
# ---------------------------------------------------------------------------


def test_task4_tiered_planner_router_local_default_and_budget_enforcement():
    # Default router is strictly local-only (£0)
    local_router = TieredPlannerRouter()
    d_auto = local_router.select_tier(structured_screen=True)
    assert d_auto.tier == "local" and d_auto.allowed is True and d_auto.estimated_cost_usd == 0.0

    d_req_frontier = local_router.select_tier(requested_tier="frontier")
    assert d_req_frontier.allowed is False and "local_only_default" in d_req_frontier.reason

    # Authorized spend-capped router
    capped = TieredPlannerRouter(max_spend_usd=0.025, allow_remote=True, budget_turn_cost_usd=0.002, frontier_turn_cost_usd=0.02)
    assert capped.select_tier(deterministic_ready=True).tier == "local"

    d_budget = capped.select_tier(structured_screen=True)
    assert d_budget.tier == "budget" and d_budget.allowed is True
    capped.record_spend(0.002)

    d_frontier = capped.select_tier(no_progress_rounds=2)
    assert d_frontier.tier == "frontier" and d_frontier.allowed is True and d_frontier.reason == "two_no_progress_rounds"
    capped.record_spend(0.02)

    # Next frontier call exceeds remaining $0.003 budget -> refused cleanly!
    d_over = capped.select_tier(sparse_canvas=True)
    assert d_over.tier == "frontier" and d_over.allowed is False and d_over.reason == "spend_limit_exceeded"


# ---------------------------------------------------------------------------
# Task 5: Opt-in Verified SQLite AppMemoryStore (<250 Token Hint Block)
# ---------------------------------------------------------------------------


def test_task5_app_memory_store_verified_only_expiry_and_token_cap(tmp_path: Path):
    store = AppMemoryStore(tmp_path / "app_memory.sqlite3")
    # Unverified facts MUST be rejected
    assert store.put_verified(app_class="libreoffice", kind="shortcut", key="save", value="Ctrl+S", verified=False) is False

    # Verified facts persist, scrub secrets, and render under 250 tokens
    assert store.put_verified(
        app_class="libreoffice",
        kind="shortcut",
        key="command_palette",
        value="Ctrl+K",
        verified=True,
        ttl_seconds=3600,
    ) is True
    assert store.put_verified(
        app_class="libreoffice",
        kind="quirk",
        key="auth_header",
        value="never paste sk-secretvalue1234567890",
        verified=True,
        ttl_seconds=3600,
    ) is True

    block = store.render_memory_block(app_class="libreoffice", max_tokens=250)
    assert "[App UI Memory]" in block
    assert "Ctrl+K" in block
    assert "sk-secretvalue1234567890" not in block
    assert len(block) <= 250 * 4

    # Expired facts are excluded & pruned
    assert store.put_verified(app_class="libreoffice", kind="selector", key="old", value="#old", ttl_seconds=1.0) is True
    assert store.query(app_class="libreoffice", now=9_999_999_999.0) == []
    assert store.prune_expired(now=9_999_999_999.0) >= 1

    # Explicit delete works cleanly
    assert store.delete(app_class="libreoffice") >= 0
    assert store.query(app_class="libreoffice") == []
