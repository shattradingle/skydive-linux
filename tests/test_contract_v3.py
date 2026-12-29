"""Contract v3 freeze, 1:1 schema parity (MCP/HTTP/CLI), v2 backward compatibility & negative checks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from seatbox.mcp_server import CORE_TOOL_NAMES, TOOLS, SeatboxMCPServer, validate_tool_args
from seatbox.server import create_app
from seatbox.timing import FrameMeta, epoch_ms, monotonic_ms

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DOC = REPO_ROOT / "docs" / "CONTRACT_V3.md"


def _frame(fid: int, gen: int = 1) -> FrameMeta:
    return FrameMeta(fid, gen, epoch_ms() + fid, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, f"h{fid}", b"\xff\xd8\xff\xd9")


def test_contract_v3_doc_matches_live_mcp_openapi_and_cli_1_to_1():
    doc = CONTRACT_DOC.read_text(encoding="utf-8")

    # 1. Every MCP tool name and every declared inputSchema property appears in docs/CONTRACT_V3.md
    assert len(TOOLS) == 19
    for tool in TOOLS:
        name = tool["name"]
        assert f"`{name}`" in doc, f"MCP tool {name} missing from docs/CONTRACT_V3.md"
        props = tool["inputSchema"].get("properties") or {}
        for prop in props:
            assert f"`{prop}`" in doc, f"MCP tool {name} property '{prop}' missing from docs/CONTRACT_V3.md"

    # 2. Every FastAPI OpenAPI route & HTTP method appears in docs/CONTRACT_V3.md
    app = create_app(enable_ring=False)
    openapi_paths = app.openapi()["paths"]
    for route, methods in openapi_paths.items():
        assert f"`{route}`" in doc, f"HTTP route {route} missing from docs/CONTRACT_V3.md"
        for method in methods:
            assert method.upper() in doc, f"HTTP method {method.upper()} for {route} missing from docs/CONTRACT_V3.md"

    # 3. Every CLI subcommand appears in docs/CONTRACT_V3.md and `seatbox.cli --help`
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    hres = subprocess.run(
        [sys.executable, "-m", "seatbox.cli", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert hres.returncode == 0
    for cmd in ("doctor", "bench", "cap", "ax", "run", "mcp", "serve", "win", "proc"):
        assert cmd in hres.stdout, f"CLI subcommand {cmd} missing from --help"
        assert f"`seatbox {cmd}" in doc, f"CLI subcommand {cmd} missing from docs/CONTRACT_V3.md"


@pytest.mark.asyncio
async def test_contract_v3_backward_compatible_v2_mcp_calls():
    """Legacy v2 MCP payloads (no seat_id, no observation_id, legacy seatbox_ax_state alias) keep working."""
    srv = SeatboxMCPServer()
    srv._ensure_started = AsyncMock()
    srv.client.hypr = type("_H", (), {"available": False})()  # type: ignore[assignment]
    srv.client.capture = AsyncMock(return_value=_frame(1, gen=1))  # type: ignore[method-assign]

    # v2 seatbox_snapshot without seat_id
    snap = await srv._call_tool("seatbox_snapshot", {})
    meta = json.loads(snap["content"][0]["text"])
    assert meta["seat_id"] == "host"
    assert meta["observation_id"]

    # v2 seatbox_batch without seat_id or observation_id
    batch = await srv._call_tool("seatbox_batch", {
        "actions": [{"type": "vfs", "op": "write", "path": "v2.txt", "content": "compat"}],
        "snapshot_after": False,
    })
    bdata = json.loads(batch["content"][0]["text"])
    assert bdata["ok"] is True
    assert bdata["contract_version"] == "2"
    for v3_key in ("verified", "route", "planner_calls", "image_bytes", "elapsed_ms"):
        assert v3_key in bdata

    # v2 seatbox_windows & legacy seatbox_ax_state alias
    win_res = json.loads((await srv._call_tool("seatbox_windows", {}))["content"][0]["text"])
    assert "windows" in win_res
    ax_res = json.loads((await srv._call_tool("seatbox_ax_state", {}))["content"][0]["text"])
    assert ax_res["seat_id"] == "host"


def test_contract_v3_negative_malformed_mcp_stdio_and_http_batch(monkeypatch):
    """Malformed param types, unknown action, invalid seat_id, unknown tool return structured errors with 0 crashes."""
    # 1. Direct validator checks
    ok_arr, err_arr = validate_tool_args("seatbox_batch", {"actions": "not-an-array"})
    assert ok_arr is False and "array" in err_arr
    ok_enum, err_enum = validate_tool_args("seatbox_baton_pause", {"reason": "invalid_reason"})
    assert ok_enum is False and "reason" in err_enum
    ok_req, err_req = validate_tool_args("seatbox_resume", {})
    assert ok_req is False and "observation_id" in err_req

    # 2. Real stdio MCP JSON-RPC subprocess receiving malformed requests
    rpc_lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "seatbox_batch", "arguments": {"actions": "not-an-array"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "seatbox_batch", "arguments": {"actions": [{"type": "totally_fake"}], "seat_id": "nonexistent_seat_99"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "seatbox_nonexistent_tool", "arguments": {}}}),
    ]) + "\n"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "seatbox.cli", "mcp"],
        input=rpc_lines,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stdio MCP crashed (rc={proc.returncode}): {proc.stderr}"
    responses = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    by_id = {r["id"]: r for r in responses}
    assert {t["name"] for t in by_id[2]["result"]["tools"]} == CORE_TOOL_NAMES
    assert len(CORE_TOOL_NAMES) == 10
    full = subprocess.run(
        [sys.executable, "-m", "seatbox.cli", "mcp", "--all-tools"],
        input=rpc_lines.splitlines()[1] + "\n", env=env, capture_output=True, text=True, check=True, timeout=15,
    )
    assert json.loads(full.stdout)["result"]["tools"] == TOOLS
    # id=3: string where array expected -> structured invalid_arguments error
    r3 = json.loads(by_id[3]["result"]["content"][0]["text"])
    assert r3["ok"] is False and "invalid_arguments" in r3["error"]
    # id=4: invalid seat_id -> structured seat_not_found error (no crash)
    r4 = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert r4["ok"] is False and r4["status"] == "absent" and "seat_not_found" in r4["error"]
    # id=5: unknown tool -> structured JSON-RPC isError=True
    assert by_id[5]["result"]["isError"] is True and "Unknown tool" in by_id[5]["result"]["content"][0]["text"]

    # 3. HTTP POST /batch malformed payloads (string instead of array, unknown action type)
    monkeypatch.setattr("seatbox.native_client.NativeWaylandClient.start", AsyncMock(return_value={"ok": True, "w": 1920, "h": 1080}))
    monkeypatch.setattr("seatbox.native_client.NativeWaylandClient.close", AsyncMock())
    app = create_app(enable_ring=False)
    with TestClient(app) as tc:
        r_bad_type = tc.post("/batch", json={"actions": "not-a-list"})
        assert r_bad_type.status_code == 422
        r_unknown_act = tc.post("/batch", json={"actions": [{"type": "no_such_action"}], "snapshot_after": False})
        assert r_unknown_act.status_code == 200
        body = r_unknown_act.json()
        assert body["ok"] is False and body["status"] == "failed" and "unknown action type" in body.get("error", "")
