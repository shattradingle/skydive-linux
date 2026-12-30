"""Public entry points must use the same routes, seat boundaries and policy."""
from __future__ import annotations

import asyncio
import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.baton import BatonState
from seatbox.contracts import SUPPORTED_ACTION_TYPES
from seatbox.mcp_server import TOOLS, SeatboxMCPServer
from seatbox.native_client import NativeWaylandClient
from seatbox.policy import SecurityPolicy, resolve_api_key, validate_api_endpoint
from seatbox.router import ActionContext
from seatbox.runtime import build_runtime
from seatbox.seat_apps import find_chromium_binary
from seatbox.server import create_app


def payload(message):
    return json.loads(message["content"][0]["text"])


def test_batch_enum_follows_contract():
    schema = next(t for t in TOOLS if t["name"] == "seatbox_batch")["inputSchema"]
    action = schema["properties"]["actions"]["items"]
    assert action["required"] == ["type"]
    assert set(action["properties"]["type"]["enum"]) == SUPPORTED_ACTION_TYPES


@pytest.mark.parametrize("action", [
    {"type": "scroll_until", "target": "Go"},
    {"type": "switch_workspace", "workspace": "2"},
    {"type": "focus_window", "title": "editor"},
    {"type": "select_option", "option": "one"},
    {"type": "set_numeric", "value": 3},
    {"type": "grab_focus"},
    {"type": "navigate", "url": "https://example.org"},
    {"type": "set_input_files", "files": ["test.csv"]},
    {"type": "terminal_run", "command": "echo test"},
])
async def test_forbidden_suffix_cannot_run_first_step(action):
    rt = build_runtime(policy=SecurityPolicy(allow_input=False, allow_launch=True))
    out = await rt.executor.execute_batch([{"type": "vfs", "op": "write", "path": "effect"}, action])
    assert not out["ok"] and out["status"] == "blocked" and out["failed_step"] == 1
    assert out["completed_prefix"] == 0 and out["results"] == []
    assert rt.vfs.list() == []


async def test_read_scopes_apply_at_preflight_and_evaluation(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    secret = tmp_path / "private"
    secret.write_text("private marker")
    (root / "link").symlink_to(secret)
    policy = SecurityPolicy(allowed_file_roots=(root,), allow_clipboard=False, allow_launch=True)
    rt = build_runtime(policy=policy)
    rt.client.clipboard_get = Mock(side_effect=AssertionError("unexpected clipboard read"))
    rt.client.clipboard_set = Mock(side_effect=AssertionError("unexpected clipboard write"))
    rt.client.key = AsyncMock()
    await rt.executor.type_text("a" * 25)
    assert rt.client.key.await_count == 50
    for pred in (
        {"predicate": "file_contains", "path": str(secret), "text": "marker"},
        {"predicate": "file_exists", "path": str(root / "link")},
        {"predicate": "clipboard_contains", "text": "marker"},
        {"predicate": "dom_text_contains", "text": "ok", "cdp_url": "http://localhost:8888"},
    ):
        nested = {"predicate": "any_of", "predicates": [{"predicate": "all_of", "predicates": [pred]}]}
        for cmd in ({"type": "wait_until", **nested}, {"type": "scroll_until", **nested},
                    {"type": "activate", "expect_predicate": "any_of", "predicates": nested["predicates"]}):
            assert (await rt.executor.execute(cmd))["status"] == "blocked"
    assert not await rt.executor._eval_predicate_async("file_exists", {"path": str(root / "link")})
    public = root / "public"
    public.write_text("ok")
    read = {"type": "wait_until", "predicate": "file_contains", "path": str(public), "text": "ok"}
    assert (await rt.executor.execute(read))["status"] == "verified"
    assert (await build_runtime().executor.execute(read))["status"] == "blocked"


async def test_no_action_can_supply_server_settings(tmp_path):
    policy = SecurityPolicy(allowed_upload_dirs=(tmp_path / "allowed",))
    adapter = BrowserCdpAdapter(policy=policy, allowed_upload_roots=(tmp_path,))
    outside = tmp_path / "outside.txt"
    outside.write_text("sample")
    assert not policy.check_upload_file(outside, allowed_roots=(tmp_path,))[0]
    assert not SecurityPolicy().check_upload_file(outside)[0]
    for field, value in (("allowed_roots", [str(tmp_path)]), ("allow_protected", True), ("cdp_url", "http://localhost:9")):
        cmd = {"type": "set_input_files", "path": str(outside), field: value}
        assert (await adapter.execute(cmd, ActionContext()))["status"] == "blocked"
    server = SeatboxMCPServer(policy=policy, procedure_path=tmp_path / "safe.json")
    server._ensure_started = AsyncMock(side_effect=AssertionError("must reject before touching host"))
    for name, args in (
        ("seatbox_procedure_save", {"store_path": str(outside), "procedure": {}}),
        ("seatbox_procedure_list", {"store_path": str(outside)}),
        ("seatbox_run_subtask", {"goal": "inspect", "api_base": "http://localhost:9"}),
        ("seatbox_run_subtask", {"goal": "inspect", "api_key": "untrusted"}),
        ("seatbox_dom", {"cdp_url": "http://localhost:9"}),
        ("seatbox_dom", {"seat_id": "not-here"}),
        ("seatbox_windows", {"seat_id": "not-here"}),
        ("seatbox_batch", {"seat_id": "  ", "actions": []}),
    ):
        assert payload(await server._call_tool(name, args))["ok"] is False
    assert outside.read_text() == "sample"
    for field in ("pointing_url", "url"):
        cmd = {"type": "activate", "visual_target": "Save", field: "http://localhost:9999"}
        assert (await server.executor.execute(cmd))["status"] == "blocked"


def test_environment_keys_bound_to_provider_and_explicit_allowlist(monkeypatch):
    monkeypatch.setenv("SEATBOX_API_BASE", "http://127.0.0.1:8795/v1")
    monkeypatch.setenv("SEATBOX_API_KEY", "test-only")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test")
    assert resolve_api_key("http://127.0.0.1:8795/v1/") == "test-only"
    for endpoint in ("http://127.0.0.1:1234/v1", "http://127.0.0.1:8795/other",
                     "http://api.openai.com/v1", "https://anything.openrouter.ai/v1"):
        assert resolve_api_key(endpoint) == "local"
    assert not validate_api_endpoint("http://localhost:8795/v1", ("api.openai.com",))[0]


async def test_mcp_baton_blocks_alternate_routes_before_host_start():
    srv = SeatboxMCPServer()
    srv._rt.baton.state = BatonState.HUMAN_HOLD
    srv._ensure_started = AsyncMock(side_effect=AssertionError("hold must apply before starting host"))
    for name, args in (
        ("seatbox_run_subtask", {"goal": "test"}),
        ("seatbox_focus", {"title": "Terminal"}),
        ("seatbox_procedure_run", {"name": "test", "current_app_class": "a", "current_app_version": "1"}),
        ("seatbox_set_value", {"value": "test"}),
    ):
        assert payload(await srv._call_tool(name, args))["reason"] == "human_baton_hold"


def test_http_ws_reject_egress_and_input_before_dispatch(monkeypatch):
    for method in ("start", "close"):
        monkeypatch.setattr(NativeWaylandClient, method, AsyncMock(return_value={}))
    monkeypatch.setattr(NativeWaylandClient, "capture", AsyncMock(side_effect=AssertionError("not allowed")))
    policy = SecurityPolicy(allow_image_egress=False, allow_input=False, allow_observe=False)
    with TestClient(create_app(policy=policy)) as client:
        assert client.get("/frame.jpg").status_code == 403
        assert client.get("/ax").status_code == 403
        write = {"type": "vfs", "op": "write", "path": "effect"}
        assert client.post("/batch", json={"actions": [write], "snapshot_after": True}).status_code == 403
        result = client.post("/batch", json={"actions": [{"type": "vfs"}]}).json()
        assert result["results"][0]["files"] == []
        with client.websocket_connect("/ws") as ws:
            for msg in ({"op": "snapshot"}, {"op": "action", "seat_id": []}, {"op": "invalid"}):
                ws.send_json(msg)
                assert ws.receive_json()["op"] == "error"
            for cmd in (["click"], {"type": "set_numeric", "value": 1}, {"type": "scroll_until", "target": "Go"}):
                ws.send_json({"op": "action", "command": cmd})
                assert ws.receive_json()["result"]["ok"] is False
            ws.send_json({"op": "timing"})
            assert ws.receive_json()["op"] == "telemetry.frame"


@pytest.mark.parametrize("invalid", [
    {"type": "drag", "from": [5], "to": [1, 2]},
    {"type": "drag", "to_x": 2},
    {"type": "select_option", "option": "Pro", "index": []},
    {"type": "scroll_until", "target": "Top", "max_steps": -1},
    {"type": "scroll_until", "target": "Top", "settle_ms": None},
    {"type": "scroll_until", "target": "Top", "step_dy": float("nan")},
    {"type": "set_value", "value": "test", "verify_retries": []},
    {"type": "ensure_checked", "verify_poll_ms": -1},
    {"type": "wait_until", "predicate": "any_of", "predicates": [
        {"predicate": "text_present", "text": "ready", "page_index": "2"}]},
])
async def test_malformed_suffix_rejected_before_mutation(invalid):
    rt = build_runtime()
    result = await rt.executor.execute_batch([{"type": "vfs", "op": "write", "path": "effect"}, invalid])
    assert not result["ok"] and result["failed_step"] == 1 and result["completed_prefix"] == 0
    assert rt.vfs.list() == []


def test_native_scope_excludes_browser_even_when_connected():
    adapter = BrowserCdpAdapter()
    ctx = ActionContext(cdp_url="http://127.0.0.1:3333")
    for kind in ("read_value", "select_option"):
        assert not adapter.supports({"type": kind, "element_id": 1}, ctx)
        assert not adapter.supports({"type": kind, "app": "Editor", "target": "Name"}, ctx)
        assert adapter.supports({"type": kind, "selector": "#name"}, ctx)


async def test_focus_metadata_requires_observation(tmp_path):
    policy = SecurityPolicy(allow_observe=False, allowed_upload_dirs=(tmp_path,))
    sample = tmp_path / "file"
    sample.write_text("ok")
    assert policy.check_upload_file(sample)[0]
    assert not policy.check_upload_file(" " + str(sample))[0]
    assert not policy.check_upload_file(str(sample) + " ")[0]
    srv = SeatboxMCPServer(policy=policy)
    srv._ensure_started = AsyncMock(side_effect=AssertionError("must reject before starting host"))
    assert payload(await srv._call_tool("seatbox_focus", {"title": "x"}))["status"] == "blocked"
    for cmd in ({"type": "switch_workspace", "workspace": 1}, {"type": "focus_window", "title": "x"}):
        assert (await srv.executor.execute(cmd))["status"] == "blocked"


@pytest.mark.integration
async def test_mcp_create_launch_navigate_form_and_upload(tmp_path: Path):
    if not shutil.which("sway") or not find_chromium_binary():
        pytest.skip("needs Sway and Chromium")
    pytest.importorskip("playwright")

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"""<input id="customer"><select id="plan"><option>Free</option>
                <option>Pro</option></select><input id="file" type="file">
                <div class="busy">Saving</div><button id="noop">Apply</button>
                <button onclick="document.querySelector('#customer').value='Changed'">Save As</button>
                <button>Duplicate</button><a href="#next">Duplicate</a>
                <button>Nested</button><iframe srcdoc="<button>Nested</button>"></iframe>
                <input autocomplete="one-time-code" id="otp" value="hidden-otp">""")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    upload = tmp_path / "invoice.csv"
    upload.write_text("id,total\n1,15")
    policy = SecurityPolicy(allow_seat_browser=True, allowed_upload_dirs=(tmp_path,), allowed_domains=("127.0.0.1",))
    mcp = SeatboxMCPServer(policy=policy)
    seat = {"seat_id": "browser-batch"}

    async def batch(*actions):
        return payload(await mcp._call_tool("seatbox_batch", {**seat, "actions": list(actions), "snapshot_after": False}))

    try:
        assert payload(await mcp._call_tool("seatbox_seat_create", {**seat, "enable_atspi": False}))["ok"]
        result = await batch(
            {"type": "launch", "app": "chromium"},
            {"type": "navigate", "url": f"http://127.0.0.1:{server.server_port}/"},
            {"type": "set_value", "selector": "#customer", "value": "Sample"},
            {"type": "select_option", "selector": "#plan", "option": "Pro"},
            {"type": "set_input_files", "selector": "#file", "path": str(upload)},
            {"type": "read_value", "selector": "#customer"},
        )
        assert result["ok"], result
        assert result["results"][-1]["evidence"]["value"] == "Sample"
        assert all(r["route"] == "browser_cdp" and r["verified"] for r in result["results"][1:])
        for target, status in (("Save", "absent"), ("Duplicate", "ambiguous"), ("Nested", "ambiguous")):
            rejected = await batch({"type": "activate", "target": target})
            assert rejected["status"] == status and not rejected["ok"], str(rejected)
        wait = {"type": "wait_until", "predicate": "all_of", "timeout_ms": 200, "predicates": [
            {"predicate": "dom_selector_present", "selector": "div.busy", "page_index": 0},
            {"predicate": "text_present", "text": "Saving", "url_contains": "127.0.0.1"},
        ]}
        assert (await batch(wait))["ok"]
        for selector in ("div.busy", "#noop"):
            result = await batch({"type": "wait_until", "predicate": "dom_selector_absent",
                                  "selector": selector, "timeout_ms": 40})
            assert not result["ok"]
        assert not (await batch({"type": "wait_until", "predicate": "dom_selector_absent",
                                "selector": ".unknown", "page_index": 12, "timeout_ms": 40}))["ok"]
        click = {"type": "activate", "selector": "#noop", "expect_predicate": "text_present",
                 "text": "Saved", "timeout_ms": 300}
        failed = await batch(click)
        assert failed["failed_step"] == 0 and not failed["results"][0]["verified"], failed
        assert failed["results"][0]["status"] == "unverified"
        verified = await batch({**click, "text": "Saving"})
        assert verified["ok"] and verified["results"][0]["verified"]
        failed = await batch(
            {"type": "read_value", "selector": "#customer"},
            {"type": "select_option", "selector": "#plan", "option": "missing", "timeout_ms": 50},
            {"type": "set_value", "selector": "#customer", "value": "Unexpected"},
        )
        assert not failed["ok"] and failed["completed_prefix"] == failed["failed_step"] == 1, failed
        assert "TimeoutError" in failed["error"] and len(failed["results"]) == 2
        read = await batch({"type": "read_value", "selector": "#customer"})
        assert read["results"][0]["evidence"]["value"] == "Sample"
        dom = payload(await mcp._call_tool("seatbox_dom", seat))
        assert dom["ok"] and "hidden-otp" not in json.dumps(dom)
        assert (await batch({"type": "read_value", "selector": "#otp"}))["status"] == "protected"
        assert (await batch({"type": "navigate", "url": "file:///tmp/denied"}))["status"] == "blocked"
        rt, _ = mcp._get_runtime(seat["seat_id"])
        proc = rt.seat._browser_proc
        assert proc is not None
        proc.terminate()
        await asyncio.to_thread(proc.wait, timeout=5)
        assert rt.executor.browser_url is None
        assert (await batch({"type": "launch", "app": "chromium"}))["ok"]
        assert rt.seat._browser_proc.pid != proc.pid
        assert not mcp._started
    finally:
        await mcp.sessions.close_all_isolated()
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()
