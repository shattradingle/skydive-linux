"""T0025: ProcedureStore & ProcedureRunner wired into ActionRouter, MCP, and CLI."""
from __future__ import annotations

import asyncio
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from skydive.mcp_server import SkydiveMCPServer
from skydive.procedures import Procedure, ProcedureRunner, ProcedureStep, ProcedureStore
from skydive.seat import SeatConfig
from skydive.seat_apps import SeatAppLauncher, find_chromium_binary

ROOT = Path(__file__).resolve().parent.parent

PROC_WEB_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Skydive Proc Testbed</title></head><body>
  <input id="f_name" aria-label="Customer Name" value="" />
  <select id="f_tier" aria-label="Plan Tier">
    <option value="free">Free</option>
    <option value="pro">Pro</option>
    <option value="max">Max</option>
  </select>
  <label><input id="f_agree" type="checkbox" aria-label="Accept Terms" /> Accept Terms</label>
  <button id="f_submit" type="button">Submit Order</button>
  <script>
    document.getElementById('f_submit').addEventListener('click', () => {
      fetch('/submit', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          name: document.getElementById('f_name').value,
          tier: document.getElementById('f_tier').value,
          agree: document.getElementById('f_agree').checked,
        })
      });
    });
  </script>
</body></html>""".encode("utf-8")


class _ProcOracleServer:
    def __init__(self) -> None:
        self.submissions: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.server: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> str:
        owner = self

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(PROC_WEB_HTML)))
                self.end_headers()
                self.wfile.write(PROC_WEB_HTML)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                with owner.lock:
                    owner.submissions.append(data)
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return url

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread:
            self.thread.join(timeout=1.0)


@pytest.mark.asyncio
async def test_procedure_negative_save_rejects_coords_images_literals_and_drift_blocks(tmp_path):
    store_path = tmp_path / "procedures.json"
    store = ProcedureStore(store_path)

    # 1. Saving coordinates -> ValueError
    with pytest.raises(ValueError, match="coordinate"):
        store.save(Procedure(
            name="bad_coord", app_class="chromium", app_version="1.0",
            steps=[ProcedureStep(action_type="activate", target="OK", extra={"x": 500, "y": 300})],
        ))

    # 2. Saving screenshot/image -> ValueError
    with pytest.raises(ValueError, match="screenshot"):
        store.save(Procedure(
            name="bad_img", app_class="chromium", app_version="1.0",
            steps=[ProcedureStep(action_type="activate", target="OK", extra={"jpeg_b64": "AAAA"})],
        ))

    # 3. Saving literal value -> ValueError
    with pytest.raises(ValueError, match="literal"):
        store.save(Procedure(
            name="bad_lit", app_class="chromium", app_version="1.0",
            steps=[ProcedureStep(action_type="set_value", target="Query", param_key="q", extra={"value": "secret"})],
        ))

    # 4. Save clean procedure, then replay with mismatched app_version -> drift_invalidated=True, fallback=True, 0 mutations!
    good = Procedure(
        name="clean_form", app_class="chromium", app_version="1.0",
        steps=[ProcedureStep(action_type="set_value", target="Customer Name", param_key="customer")],
    )
    store.save(good)
    assert store.list_names() == ["clean_form"]

    mutated = False

    class _CountingAdapter:
        name = "browser_cdp"

        def supports(self, _i, _c):
            return True

        async def execute(self, _i, _c):
            nonlocal mutated
            mutated = True
            return {"ok": True, "status": "verified"}

    from skydive.router import ActionRouter

    runner = ProcedureRunner(router=ActionRouter([_CountingAdapter()]))
    res = await runner.run(good, params={"customer": "Alice"}, current_app_class="chromium", current_app_version="2.0")
    assert res["ok"] is False
    assert res["status"] == "blocked"
    assert res["drift_invalidated"] is True
    assert res["fallback_to_planner"] is True
    assert good.drift_invalidated is True
    assert mutated is False

    # MCP save also refuses forbidden payloads cleanly without writing to disk
    mcp = SkydiveMCPServer()
    bad_mcp = json.loads((await mcp._call_tool("skydive_procedure_save", {
        "store_path": str(store_path),
        "procedure": {
            "name": "bad_mcp",
            "app_class": "chromium",
            "app_version": "1.0",
            "steps": [{"action_type": "activate", "target": "OK", "extra": {"x": 500}}],
        },
    }))["content"][0]["text"])
    assert bad_mcp["ok"] is False and "coordinate" in bad_mcp["error"]
    assert "bad_mcp" not in store.list_names()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_mcp_and_cli_4_step_parameterized_procedure_replay_zero_vlm(tmp_path):
    if not shutil.which("sway") or not find_chromium_binary():
        pytest.skip("sway or chromium not installed")
    try:
        import playwright  # noqa: F401
    except ImportError:
        pytest.skip("playwright not installed")

    oracle = _ProcOracleServer()
    url = oracle.start()
    store_path = tmp_path / "procedures.json"
    mcp = SkydiveMCPServer()
    launcher = SeatAppLauncher()

    try:
        r_seat = json.loads((await mcp._call_tool("skydive_seat_create", {
            "seat_id": "proc-web", "width": 1280, "height": 720, "enable_atspi": False,
        }))["content"][0]["text"])
        assert r_seat["ok"] is True
        seat = mcp.sessions.seat_manager.attach("proc-web")
        assert seat is not None
        launched = launcher.launch_chromium(seat, url=url)
        assert launched["ok"], launched
        cdp_url = launched["cdp_url"]

        # 1. Save a 4-step parameterized procedure via MCP skydive_procedure_save
        proc_def = {
            "name": "submit_order_flow",
            "app_class": "chromium",
            "app_version": "1.0",
            "prerequisites": [{"predicate": "selector_visible", "selector": "#f_name"}],
            "steps": [
                {"action_type": "set_value", "target": "Customer Name", "param_key": "customer"},
                {"action_type": "select_option", "target": "Plan Tier", "param_key": "tier"},
                {"action_type": "ensure_checked", "target": "Accept Terms", "param_key": "agree"},
                {"action_type": "activate", "target": "Submit Order"},
            ],
        }
        r_save = json.loads((await mcp._call_tool("skydive_procedure_save", {
            "procedure": proc_def, "store_path": str(store_path),
        }))["content"][0]["text"])
        assert r_save["ok"] is True and r_save["name"] == "submit_order_flow"

        # 2. List via MCP and CLI `skydive proc list`
        r_list = json.loads((await mcp._call_tool("skydive_procedure_list", {
            "store_path": str(store_path),
        }))["content"][0]["text"])
        assert r_list["ok"] is True and [p["name"] for p in r_list["procedures"]] == ["submit_order_flow"]

        cli_env = {**os.environ, "PYTHONPATH": str(ROOT), "SKYDIVE_PROCEDURES_PATH": str(store_path)}
        cli_list = subprocess.run(
            [sys.executable, "-m", "skydive.cli", "proc", "list"],
            env=cli_env, capture_output=True, text=True, timeout=10.0,
        )
        assert cli_list.returncode == 0, cli_list.stderr
        assert "submit_order_flow" in cli_list.stdout

        # 3. Replay Parameter Set #1 via MCP at 0 planner calls!
        r_run1 = json.loads((await mcp._call_tool("skydive_procedure_run", {
            "name": "submit_order_flow",
            "params": {"customer": "Alice-東京", "tier": "pro", "agree": True},
            "current_app_class": "chromium",
            "current_app_version": "1.0",
            "seat_id": "proc-web",
            "store_path": str(store_path),
        }))["content"][0]["text"])
        assert r_run1["ok"] is True and r_run1["status"] == "verified", r_run1
        assert r_run1["planner_calls"] == 0 and r_run1["fallback_to_planner"] is False
        for _ in range(30):
            if len(oracle.submissions) >= 1:
                break
            await asyncio.sleep(0.01)
        assert oracle.submissions[0] == {"name": "Alice-東京", "tier": "pro", "agree": True}

        # 4. Replay Parameter Set #2 via CLI `skydive proc run` at 0 planner calls!
        cli_run = subprocess.run(
            [
                sys.executable, "-m", "skydive.cli", "proc", "run", "submit_order_flow",
                "--app-class", "chromium", "--app-version", "1.0",
                "--cdp-url", cdp_url,
                "--params", json.dumps({"customer": "Bob-42", "tier": "max", "agree": True}),
            ],
            env=cli_env, capture_output=True, text=True, timeout=15.0,
        )
        assert cli_run.returncode == 0, f"{cli_run.stdout}\n{cli_run.stderr}"
        cli_out = json.loads(cli_run.stdout)
        assert cli_out["ok"] is True and cli_out["status"] == "verified" and cli_out["planner_calls"] == 0
        for _ in range(30):
            if len(oracle.submissions) >= 2:
                break
            await asyncio.sleep(0.01)
        assert oracle.submissions[1] == {"name": "Bob-42", "tier": "max", "agree": True}

        # 5. Version drift replay via MCP -> drift_invalidated=True, fallback_to_planner=True, 0 new submissions!
        r_drift = json.loads((await mcp._call_tool("skydive_procedure_run", {
            "name": "submit_order_flow",
            "params": {"customer": "Drift", "tier": "free", "agree": False},
            "current_app_class": "chromium",
            "current_app_version": "9.9",
            "seat_id": "proc-web",
            "store_path": str(store_path),
        }))["content"][0]["text"])
        assert r_drift["ok"] is False and r_drift["drift_invalidated"] is True and r_drift["fallback_to_planner"] is True
        assert len(oracle.submissions) == 2

        # Stored JSON has 0 literal parameter values leaked
        raw_disk = store_path.read_text(encoding="utf-8")
        assert "Alice-東京" not in raw_disk and "Bob-42" not in raw_disk
    finally:
        await mcp.cdp.close()
        await mcp.sessions.close_all_isolated()
        oracle.stop()
