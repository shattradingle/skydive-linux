"""Parameterized procedure store/replay, drift invalidation, and cancel control tests."""
from __future__ import annotations

import asyncio

import pytest

from seatbox.ax_tree import AXTreeDiffer
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.procedures import Procedure, ProcedureRunner, ProcedureStep, ProcedureStore, validate_procedure
from seatbox.timing import FrameSubmissionFence


def test_procedure_validation_rejects_fixed_coords_screenshots_and_literal_values():
    # Valid parameterized procedure passes
    good = Procedure(
        name="replace_query",
        app_class="zenity",
        app_version="3.44",
        prerequisites=[{"predicate": "ax_node_present", "target": "Query"}],
        steps=[
            ProcedureStep(action_type="set_value", target="Query", param_key="query"),
            ProcedureStep(action_type="activate", target="OK", predicate="window_closed"),
        ],
    )
    ok, err = validate_procedure(good)
    assert ok is True and err == ""

    # Fixed coordinates rejected
    bad_coords = Procedure(
        name="bad1",
        app_class="zenity",
        app_version="3.44",
        steps=[ProcedureStep(action_type="activate", target="OK", extra={"x": 450, "y": 300})],
    )
    ok1, err1 = validate_procedure(bad_coords)
    assert ok1 is False and "coordinate" in err1

    # Screenshot/image data rejected
    bad_img = Procedure(
        name="bad2",
        app_class="zenity",
        app_version="3.44",
        steps=[ProcedureStep(action_type="activate", target="OK", extra={"jpeg_b64": "AAAA"})],
    )
    ok2, err2 = validate_procedure(bad_img)
    assert ok2 is False and "screenshot" in err2

    # Literal value without param_key rejected
    bad_val = Procedure(
        name="bad3",
        app_class="zenity",
        app_version="3.44",
        steps=[ProcedureStep(action_type="set_value", target="Query", extra={"value": "secret123"})],
    )
    ok3, err3 = validate_procedure(bad_val)
    assert ok3 is False and ("literal" in err3 or "param_key" in err3)


def test_procedure_store_roundtrip_without_secrets(tmp_path):
    store = ProcedureStore(tmp_path / "procs.json")
    proc = Procedure(
        name="set_pref",
        app_class="prefs",
        app_version="1.2",
        prerequisites=[{"predicate": "ax_node_present", "target": "Dark Mode"}],
        steps=[ProcedureStep(action_type="ensure_checked", target="Dark Mode", param_key="enabled")],
    )
    store.save(proc)
    loaded = store.get("set_pref")
    assert loaded is not None
    assert loaded.app_class == "prefs"
    assert loaded.app_version == "1.2"
    assert len(loaded.steps) == 1
    assert loaded.steps[0].param_key == "enabled"


@pytest.mark.asyncio
async def test_procedure_runner_replays_with_zero_planner_calls_detects_drift_and_honors_cancel():
    class _MiniApp:
        width = 1920
        height = 1080

        class _Hypr:
            available = True

            def cursor_pos(self):
                return (500, 500)

            def active_window(self):
                return {"address": "0x9", "class": "prefs", "title": "Prefs"}

        hypr = _Hypr()

        def __init__(self) -> None:
            self.checked = False
            self.pos = (0, 0)

        async def move_abs(self, x, y):
            self.pos = (x, y)

        async def button(self, name, down):
            if down and name == "left":
                self.checked = not self.checked

        async def key(self, _c, _d):
            pass

        async def modifiers(self, _m):
            pass

        def nodes(self):
            st = ["sensitive", "checked"] if self.checked else ["sensitive"]
            return [{"native_key": "cb/dm", "role": "check box", "name": "Dark Mode", "states": st, "bounds": (100, 100, 80, 30)}]

    app = _MiniApp()
    ax = AXTreeDiffer()
    ax.set_snapshot_provider(lambda **_kw: ax.ingest_nodes(app.nodes(), disable_diff=True))
    ex = DesktopExecutor(app, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax, settings=ExecutorSettings(press_ms=0))

    proc = Procedure(
        name="toggle_dm",
        app_class="prefs",
        app_version="1.2",
        prerequisites=[{"predicate": "ax_node_present", "target": "Dark Mode"}],
        steps=[ProcedureStep(action_type="ensure_checked", target="Dark Mode", param_key="enabled")],
    )

    runner = ProcedureRunner(ex)
    # 1. Clean replay: 0 planner calls, verified!
    r_ok = await runner.run(proc, params={"enabled": True}, current_app_class="prefs", current_app_version="1.2")
    assert r_ok["ok"] is True
    assert r_ok["status"] == "verified"
    assert r_ok["planner_calls"] == 0
    assert app.checked is True

    # 2. App version drift -> invalidates and falls back to planner!
    r_drift = await runner.run(proc, params={"enabled": True}, current_app_class="prefs", current_app_version="2.0")
    assert r_drift["ok"] is False
    assert r_drift["fallback_to_planner"] is True
    assert proc.drift_invalidated is True

    # 3. Visible cancel control halts immediately
    proc.drift_invalidated = False
    cancel = asyncio.Event()
    cancel.set()
    r_cancel = await runner.run(proc, params={"enabled": False}, current_app_class="prefs", current_app_version="1.2", cancel_event=cancel)
    assert r_cancel["ok"] is False
    assert r_cancel["status"] == "interrupted"
