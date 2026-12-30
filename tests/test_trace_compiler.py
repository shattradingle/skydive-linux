"""Verified Trace Compiler unit + live end-to-end canary audit & 0-VLM replay tests."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.compiler import CompileError, TraceCompiler
from seatbox.procedures import ProcedureRunner, ProcedureStore
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher, find_chromium_binary
from seatbox.telemetry import TaskTrace
from tests.test_procedures_wired import _ProcOracleServer

ROOT = Path(__file__).resolve().parent.parent


def test_trace_compiler_refuses_unverified_raw_coords_and_password_traces(tmp_path):
    store = ProcedureStore(tmp_path / "procs.json")
    compiler = TraceCompiler()

    # (a) executed_unverified trace -> CompileError, 0 saved
    t_unv = TaskTrace(goal="unverified")
    t_unv.record_action(
        {"type": "activate", "target": "Submit"},
        {"ok": True, "status": "executed_unverified", "route": "atspi_direct"},
    )
    with pytest.raises(CompileError, match="unverified"):
        compiler.compile_and_save(t_unv, store, name="bad_unv", app_class="gtk", app_version="1.0")

    # (b) Raw coordinate click trace -> CompileError, 0 saved
    t_coord = TaskTrace(goal="raw_click")
    t_coord.record_action(
        {"type": "click", "x": 450, "y": 320},
        {"ok": True, "status": "verified", "route": "vlm_fallback"},
    )
    with pytest.raises(CompileError, match="coordinate"):
        compiler.compile_and_save(t_coord, store, name="bad_coord", app_class="gtk", app_version="1.0")

    # (c) Trace touching a protected/password field -> CompileError, 0 saved
    t_pw = TaskTrace(goal="pw_trace")
    t_pw.record_action(
        {"type": "set_value", "target": "Account Password", "value": "SUPER_SECRET_PW"},
        {"ok": True, "status": "verified", "route": "browser_cdp", "evidence": {"protected": True}},
    )
    with pytest.raises(CompileError, match="protected"):
        compiler.compile_and_save(t_pw, store, name="bad_pw", app_class="chromium", app_version="1.0")

    assert store.list_names() == []
    assert not store.path.exists()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_trace_compile_canary_alice_replay_bob_42_zero_vlm(tmp_path):
    if not shutil.which("sway") or not find_chromium_binary():
        pytest.skip("sway or chromium not installed")
    try:
        import playwright  # noqa: F401
    except ImportError:
        pytest.skip("playwright not installed")

    oracle = _ProcOracleServer()
    url = oracle.start()
    mgr = SeatManager()
    launcher = SeatAppLauncher()
    cdp = BrowserCdpAdapter()
    trace_file = tmp_path / "verified_run.jsonl"
    store_path = tmp_path / "procedures.json"

    try:
        created = mgr.create(SeatConfig(seat_id="compile-web", width=1280, height=720, enable_atspi=False))
        assert created["ok"], created
        seat = mgr.attach("compile-web")
        assert seat is not None
        launched = launcher.launch_chromium(seat, url=url)
        assert launched["ok"], launched
        cdp_url = launched["cdp_url"]

        router = ActionRouter([cdp], mode="semantic_only")
        ctx = ActionContext(seat_id="compile-web", cdp_url=cdp_url)
        w = await router.execute({"type": "wait_until", "predicate": "selector_visible", "selector": "#f_name"}, ctx)
        assert w["ok"] is True

        # 1. Execute initial task ONCE with canary value 'CANARY_ALICE' and record to TaskTrace JSONL
        trace = TaskTrace(goal="submit order for CANARY_ALICE", trace_path=trace_file)
        initial_steps = [
            {"type": "set_value", "target": "Customer Name", "value": "CANARY_ALICE"},
            {"type": "select_option", "target": "Plan Tier", "option": "pro"},
            {"type": "ensure_checked", "target": "Accept Terms", "checked": True},
            {"type": "activate", "target": "Submit Order"},
        ]
        for idx, cmd in enumerate(initial_steps):
            rec = await router.execute(cmd, ctx)
            assert rec["ok"] is True and rec["status"] == "verified", (idx, rec)
            trace.record_action(cmd, rec, turn=1)

        for _ in range(30):
            if len(oracle.submissions) >= 1:
                break
            await asyncio.sleep(0.01)
        assert oracle.submissions[0] == {"name": "CANARY_ALICE", "tier": "pro", "agree": True}

        # 2. Compile JSONL trace via CLI `seatbox proc compile` into ProcedureStore
        cli_env = {**os.environ, "PYTHONPATH": str(ROOT), "SEATBOX_PROCEDURES_PATH": str(store_path)}
        comp = subprocess.run(
            [
                sys.executable, "-m", "seatbox.cli", "proc", "compile", str(trace_file),
                "--name", "compiled_order_flow",
                "--app-class", "chromium",
                "--app-version", "1.0",
                "--param-map", json.dumps({"Customer Name": "customer", "Plan Tier": "tier", "Accept Terms": "agree"}),
                "--prerequisites", json.dumps([{"predicate": "selector_visible", "selector": "#f_name"}]),
            ],
            env=cli_env,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert comp.returncode == 0, f"{comp.stdout}\n{comp.stderr}"
        comp_out = json.loads(comp.stdout)
        assert comp_out["ok"] is True and comp_out["steps"] == 4
        assert comp_out["param_keys"] == ["customer", "tier", "agree"]

        # 3. Audit disk files: ZERO occurrences of 'CANARY_ALICE' on disk!
        trace_disk = trace_file.read_text(encoding="utf-8")
        proc_disk = store_path.read_text(encoding="utf-8")
        assert "CANARY_ALICE" not in trace_disk
        assert "CANARY_ALICE" not in proc_disk

        # 4. Replay compiled procedure with 'BOB_42' at 0 planner calls!
        store = ProcedureStore(store_path)
        compiled_proc = store.get("compiled_order_flow")
        assert compiled_proc is not None

        runner = ProcedureRunner(router=router)
        replay = await runner.run(
            compiled_proc,
            params={"customer": "BOB_42", "tier": "max", "agree": True},
            current_app_class="chromium",
            current_app_version="1.0",
            ctx=ctx,
        )
        assert replay["ok"] is True and replay["status"] == "verified", replay
        assert replay["planner_calls"] == 0 and replay["fallback_to_planner"] is False

        for _ in range(30):
            if len(oracle.submissions) >= 2:
                break
            await asyncio.sleep(0.01)
        assert oracle.submissions[1] == {"name": "BOB_42", "tier": "max", "agree": True}

        # Persist compiler audit evidence
        (tmp_path / "compiler_audit.json").write_text(
            json.dumps({
                "ok": True,
                "procedure_name": compiled_proc.name,
                "compiled_steps": len(compiled_proc.steps),
                "param_keys": [s.param_key for s in compiled_proc.steps if s.param_key],
                "canary_occurrences_in_trace_jsonl": trace_disk.count("CANARY_ALICE"),
                "canary_occurrences_in_procedures_json": proc_disk.count("CANARY_ALICE"),
                "replay_status": replay["status"],
                "replay_planner_calls": replay["planner_calls"],
                "oracle_initial": oracle.submissions[0],
                "oracle_replay": oracle.submissions[1],
            }, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        await cdp.close()
        mgr.stop("compile-web")
        oracle.stop()


def test_compiler_preserves_review_and_target_scope_and_refuses_incomplete_replay():
    def compile_step(**fields):
        trace = TaskTrace(goal="Save")
        trace.record_action({"type": "activate", "target": "Save", **fields}, {"ok": True, "status": "verified"})
        return TraceCompiler().compile(trace, name="save", app_class="demo", app_version="1").steps[0]

    scope = {"irreversible": True, "exact": False, "page_index": 0, "frame": "#child"}
    assert compile_step(**scope).extra == scope
    with pytest.raises(CompileError, match="unreplayable_target"):
        compile_step(url_contains="customer")
    with pytest.raises(CompileError, match="unreplayable_predicate"):
        compile_step(expect_predicate="file_exists", path="/tmp/done")
