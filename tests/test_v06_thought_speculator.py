"""Unit tests for Phase 3: ThoughtSpeculator (Tier A pre-glide + Tier B opt-in nav) and Grounder idle TTL."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from seatbox.grounder_server import (
    COORDINATE_GBNF_GRAMMAR,
    reap_idle_grounder,
    resolve_grounder_paths,
    touch_grounder_activity,
)
from seatbox.thought_speculator import ThoughtSpeculator


def test_thought_speculator_tier_a_preglide_by_id_and_unique_label() -> None:
    spec = ThoughtSpeculator(allow_reversible_nav=False)
    targets = [
        {"id": "e12", "label": "Apply", "bbox": [400, 200, 480, 240]},
        {"id": "e13", "label": "Save", "bbox": [500, 200, 560, 240]},
        {"id": "e14", "label": "Save", "bbox": [600, 200, 660, 240]},  # duplicate label -> ambiguous
        {"id": "e99", "label": "Password", "bbox": [100, 100, 200, 140], "protected": True},
    ]

    # Explicit element ID triggers Tier A pre-glide to bbox center (440, 220)
    hints = spec.push_thought("I should click e12 next", targets=targets)
    assert len(hints) == 1
    assert hints[0].kind == "pre_glide"
    assert hints[0].target_id == "e12"
    assert (hints[0].x, hints[0].y) == (440.0, 220.0)

    # Same target repeated emits no duplicate glide
    assert spec.push_thought(" yes e12 looks right", targets=targets) == []

    # Protected field must never trigger pre-glide
    spec.reset()
    assert spec.push_thought("Focus e99 now", targets=targets) == []

    # Ambiguous duplicate quoted label "Save" must NOT guess
    assert spec.push_thought('Click "Save" button', targets=targets) == []

    # Unique quoted label "Apply" works cleanly
    hints2 = spec.push_thought('Actually click "Apply" now', targets=targets)
    assert len(hints2) == 1
    assert hints2[0].label == "Apply"
    assert (hints2[0].x, hints2[0].y) == (440.0, 220.0)


def test_thought_speculator_parses_digest_and_tier_b_rejects_hedges() -> None:
    digest = '[e7] button "Settings" @(120, 48)\n[e8] button "Close" @(980, 20)'
    spec = ThoughtSpeculator(allow_reversible_nav=True)

    # Incomplete sentence (no period) does NOT dispatch Tier B
    h1 = spec.push_thought("I will open https://example.com/docs", digest=digest)
    assert all(h.kind != "reversible_nav" for h in h1)

    # Hedged sentence ("maybe") must NEVER dispatch Tier B
    h2 = spec.push_thought(" or maybe go to https://other.example.com.\n", digest=digest)
    assert all(h.kind != "reversible_nav" for h in h2)

    # Clean non-hedged completed sentence dispatches Tier B open_url + registers dedup key
    h3 = spec.push_thought("Let me open https://github.com/trending. Also check e7.", digest=digest)
    navs = [h for h in h3 if h.kind == "reversible_nav"]
    glides = [h for h in h3 if h.kind == "pre_glide"]
    assert len(navs) == 1
    assert navs[0].action == "open_url"
    assert navs[0].value == "https://github.com/trending"
    assert spec.should_skip_confirmed(navs[0].dedup_key) is True
    assert spec.should_skip_confirmed(navs[0].dedup_key) is False  # one-shot consume
    assert len(glides) == 1 and glides[0].target_id == "e7"


def test_grounder_tier_resolution_gbnf_and_idle_reap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.delenv("SEATBOX_GROUNDER_MODEL_PATH", raising=False)
    monkeypatch.delenv("SEATBOX_GROUNDER_MMPROJ_PATH", raising=False)

    p2 = resolve_grounder_paths(model_tier="2b")
    p4 = resolve_grounder_paths(model_tier="4b")
    assert "2B" in p2["model"] and "2B" in p2["mmproj"]
    assert "4B" in p4["model"] and "4B" in p4["mmproj"]
    assert r'\"point\"' in COORDINATE_GBNF_GRAMMAR

    stopped_ports: list[int] = []

    def _fake_stop(*, port: int = 11480, timeout_s: float = 5.0) -> dict[str, Any]:
        stopped_ports.append(port)
        return {"ok": True, "stopped": True, "port": port}

    import seatbox.grounder_server as gs

    monkeypatch.setattr(gs, "stop_grounder", _fake_stop)
    t0 = touch_grounder_activity(11480)
    # Within TTL -> not reaped
    r_fresh = reap_idle_grounder(port=11480, idle_ttl_s=300.0, now=t0 + 120.0)
    assert r_fresh["reaped"] is False
    assert stopped_ports == []
    # Past TTL -> reaped cleanly
    r_old = reap_idle_grounder(port=11480, idle_ttl_s=300.0, now=t0 + 305.0)
    assert r_old["reaped"] is True
    assert stopped_ports == [11480]
