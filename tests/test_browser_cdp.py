"""Warm Headed Browser CDP/DOM Semantic Adapter unit + 20-flow live seat integration tests."""
from __future__ import annotations

import asyncio
import http.server
import json
import shutil
import threading
from typing import Any

import pytest

from seatbox.adapters.browser_cdp import BrowserCdpAdapter, validate_cdp_url
from seatbox.mcp_server import SeatboxMCPServer
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher, find_chromium_binary

TESTBED_HTML = br"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Seatbox 20-Flow Testbed</title>
<style>
  body { font-family: sans-serif; margin: 16px; }
  .row { margin: 8px 0; }
  #modal { display: none; border: 2px solid #333; padding: 12px; background: #eee; }
  #scrollbox { height: 120px; overflow-y: auto; border: 1px solid #999; padding: 6px; }
  .item { height: 28px; display: block; width: 220px; text-align: left; }
</style>
</head>
<body>
  <div class="row">
    <input id="inp_ascii" aria-label="ASCII Field" value="" />
    <input id="inp_uni1" aria-label="Unicode Field 1" value="" />
    <input id="inp_uni2" aria-label="Unicode Field 2" value="" />
    <input id="inp_replace" aria-label="Replace Field" value="stale_initial_value" />
    <input id="inp_sibling" aria-label="Untouched Sibling" value="KEEP_ME" />
    <input id="inp_secret" type="password" aria-label="Account Password" value="TOP_SECRET_PW_999" />
  </div>
  <div class="row">
    <label><input id="cb_check" type="checkbox" aria-label="Enable Sync" /> Enable Sync</label>
    <label><input id="cb_uncheck" type="checkbox" aria-label="Disable Ads" checked /> Disable Ads</label>
    <label><input id="cb_idem" type="checkbox" aria-label="Already Checked" checked /> Already Checked</label>
  </div>
  <div class="row">
    <select id="sel_region" aria-label="Region"><option value="us">US</option><option value="uk">UK</option><option value="jp">JP</option></select>
    <select id="sel_tier" aria-label="Tier"><option value="free">Free</option><option value="pro">Pro</option><option value="max">Max</option></select>
    <select id="sel_theme" aria-label="Theme"><option value="light">Light</option><option value="dark">Dark</option></select>
  </div>
  <div class="row">
    <button id="btn_primary" type="button">Run Primary</button>
    <button id="btn_open_modal" type="button">Open Modal</button>
    <button id="btn_dup_1" type="button">Duplicate Action</button>
    <button id="btn_dup_2" type="button">Duplicate Action</button>
  </div>
  <div id="modal">
    <p>Confirm Action</p>
    <button id="btn_modal_confirm" type="button">Confirm Modal</button>
  </div>
  <div id="shadow_host"></div>
  <div class="row">
    <button id="btn_trigger_async" type="button">Trigger Async</button>
    <span id="async_slot"></span>
  </div>
  <div id="scrollbox"></div>
  <script>
    const post = (flow, payload) => fetch('/oracle', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({flow, ...payload})
    });
    for (const [id, flow] of [['inp_ascii','f01_ascii'],['inp_uni1','f02_unicode_jp'],['inp_uni2','f03_unicode_de'],['inp_replace','f04_replace']]) {
      document.getElementById(id).addEventListener('input', e => post(flow, {value: e.target.value, sibling: document.getElementById('inp_sibling').value}));
    }
    for (const [id, flow] of [['cb_check','f05_cb_check'],['cb_uncheck','f06_cb_uncheck'],['cb_idem','f07_cb_idem']]) {
      document.getElementById(id).addEventListener('change', e => post(flow, {checked: e.target.checked}));
    }
    for (const [id, flow] of [['sel_region','f08_sel_uk'],['sel_tier','f09_sel_max'],['sel_theme','f10_sel_dark']]) {
      document.getElementById(id).addEventListener('change', e => post(flow, {value: e.target.value}));
    }
    document.getElementById('btn_primary').addEventListener('click', () => post('f11_btn_primary', {clicked: true}));
    document.getElementById('btn_open_modal').addEventListener('click', () => {
      document.getElementById('modal').style.display = 'block';
      post('f12_open_modal', {opened: true});
    });
    document.getElementById('btn_modal_confirm').addEventListener('click', () => {
      document.getElementById('modal').style.display = 'none';
      post('f13_confirm_modal', {confirmed: true});
    });
    document.getElementById('btn_dup_1').addEventListener('click', () => post('dup_clicked', {which: 1}));
    document.getElementById('btn_dup_2').addEventListener('click', () => post('dup_clicked', {which: 2}));

    const sh = document.getElementById('shadow_host').attachShadow({mode: 'open'});
    sh.innerHTML = `<input id="sh_inp" aria-label="Shadow Input" /><button id="sh_btn" type="button">Shadow Apply</button><label><input id="sh_cb" type="checkbox" /> Shadow Toggle</label>`;
    sh.getElementById('sh_inp').addEventListener('input', e => post('f14_shadow_input', {value: e.target.value}));
    sh.getElementById('sh_btn').addEventListener('click', () => post('f15_shadow_btn', {clicked: true}));
    sh.getElementById('sh_cb').addEventListener('change', e => post('f16_shadow_cb', {checked: e.target.checked}));

    document.getElementById('btn_trigger_async').addEventListener('click', () => {
      post('f17_trigger_async', {triggered: true});
      setTimeout(() => {
        const b = document.createElement('button');
        b.id = 'btn_async_ready';
        b.textContent = 'Async Ready';
        b.addEventListener('click', () => post('f18_async_click', {clicked: true}));
        document.getElementById('async_slot').appendChild(b);
      }, 150);
    });

    const sb = document.getElementById('scrollbox');
    for (let i = 1; i <= 50; i++) {
      const b = document.createElement('button');
      b.className = 'item';
      b.id = 'row_' + i;
      b.textContent = 'Record #' + i;
      b.addEventListener('click', () => post(i === 40 ? 'f19_scroll_row40' : 'f20_scroll_row50', {row: i, sibling: document.getElementById('inp_sibling').value}));
      sb.appendChild(b);
    }
  </script>
</body>
</html>"""

SECOND_PAGE_HTML = b"<!doctype html><html><head><title>Second Page</title></head><body><h1>Navigated OK</h1></body></html>"


class _OracleServer:
    def __init__(self) -> None:
        self.events: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.server: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> str:
        owner = self

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = SECOND_PAGE_HTML if self.path.startswith("/next") else TESTBED_HTML
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                with owner.lock:
                    owner.events[str(data["flow"])] = data
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self.base_url

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread:
            self.thread.join(timeout=1.0)


@pytest.mark.asyncio
async def test_cdp_loopback_policy_blocks_remote_url():
    assert validate_cdp_url("http://127.0.0.1:9222")[0] is True
    assert validate_cdp_url("http://localhost:9222")[0] is True
    assert validate_cdp_url("http://10.0.0.5:9222")[0] is False
    assert validate_cdp_url("file:///etc/passwd")[0] is False

    adapter = BrowserCdpAdapter()

    class _NeverCallVision:
        name = "vlm_fallback"
        called = False

        def supports(self, _i: dict[str, Any], _c: ActionContext) -> bool:
            return True

        async def execute(self, _i: dict[str, Any], _c: ActionContext) -> dict[str, Any]:
            self.called = True
            return {"ok": True, "status": "verified"}

    vision = _NeverCallVision()
    router = ActionRouter([adapter, vision])

    # Non-loopback CDP URL must be blocked immediately with 0 fallthrough
    res = await router.execute(
        {"type": "activate", "target": "Run Primary"},
        ActionContext(cdp_url="http://10.0.0.5:9222"),
    )
    assert res["ok"] is False and res["status"] == "blocked"
    assert "non_loopback_cdp_blocked" in res["error"]
    assert vision.called is False

    snap = await adapter.snapshot_dom("http://10.0.0.5:9222")
    assert snap["ok"] is False and snap["status"] == "blocked"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_seat_browser_cdp_20_flows_and_negative_guards():
    if not shutil.which("sway") or not find_chromium_binary():
        pytest.skip("sway or chromium not installed")
    try:
        import playwright  # noqa: F401
    except ImportError:
        pytest.skip("playwright not installed")

    oracle = _OracleServer()
    base_url = oracle.start()
    mgr = SeatManager()
    launcher = SeatAppLauncher()
    adapter = BrowserCdpAdapter()

    class _NeverCallVision:
        name = "vlm_fallback"
        called = False

        def supports(self, _i: dict[str, Any], _c: ActionContext) -> bool:
            return True

        async def execute(self, _i: dict[str, Any], _c: ActionContext) -> dict[str, Any]:
            self.called = True
            return {"ok": True, "status": "verified"}

    vision = _NeverCallVision()
    router = ActionRouter([adapter, vision])

    try:
        created = mgr.create(SeatConfig(seat_id="cdp-20", width=1280, height=720))
        assert created["ok"], created
        seat = mgr.attach("cdp-20")
        assert seat is not None

        launched = launcher.launch_chromium(seat, url=f"{base_url}/")
        assert launched["ok"], launched
        cdp_url = launched["cdp_url"]
        ctx = ActionContext(seat_id="cdp-20", cdp_url=cdp_url)

        # Wait for page ready via CDP wait_until
        r_wait = await router.execute({"type": "wait_until", "predicate": "selector_visible", "selector": "#inp_ascii"}, ctx)
        assert r_wait["ok"] is True and r_wait["status"] == "verified" and r_wait["route"] == "browser_cdp"

        # Compact DOM snapshot must capture interactive elements and REDACT password value!
        snap = await adapter.snapshot_dom(cdp_url, max_elements=80, max_chars=3000)
        assert snap["ok"] is True and snap["image_bytes"] == 0 and snap["count"] >= 15
        assert "TOP_SECRET_PW_999" not in json.dumps(snap)
        assert "<protected>" in snap["text"]

        # Verify MCP seatbox_dom tool returns the same compact password-safe snapshot
        mcp = SeatboxMCPServer(cdp_url=cdp_url)
        try:
            dom_res = await mcp._call_tool("seatbox_dom", {"max_elements": 60})
            dom_payload = json.loads(dom_res["content"][0]["text"])
            assert dom_payload["ok"] is True and dom_payload["image_bytes"] == 0
            assert "TOP_SECRET_PW_999" not in json.dumps(dom_payload)
        finally:
            await mcp.cdp.close()

        # Negative guards (all MUST halt without invoking vision or clicking/leaking!)
        r_dup = await router.execute({"type": "activate", "target": "Duplicate Action"}, ctx)
        assert r_dup["ok"] is False and r_dup["status"] == "ambiguous"
        assert "dup_clicked" not in oracle.events

        r_pw_read = await router.execute({"type": "read_value", "selector": "#inp_secret"}, ctx)
        assert r_pw_read["ok"] is False and r_pw_read["status"] == "protected"
        assert "TOP_SECRET_PW_999" not in json.dumps(r_pw_read)

        r_pw_write = await router.execute({"type": "set_value", "selector": "#inp_secret", "value": "overwrite"}, ctx)
        assert r_pw_write["ok"] is False and r_pw_write["status"] == "protected"

        # Execute all 20 local web flows through ActionRouter -> BrowserCdpAdapter
        flows: list[tuple[str, dict[str, Any], Any]] = [
            ("f01_ascii", {"type": "set_value", "target": "ASCII Field", "value": "SkyCDP42"}, lambda: oracle.events.get("f01_ascii", {}).get("value") == "SkyCDP42" and oracle.events["f01_ascii"]["sibling"] == "KEEP_ME"),
            ("f02_unicode_jp", {"type": "set_value", "target": "Unicode Field 1", "value": "café 東京"}, lambda: oracle.events.get("f02_unicode_jp", {}).get("value") == "café 東京"),
            ("f03_unicode_de", {"type": "set_value", "target": "Unicode Field 2", "value": "Grüße"}, lambda: oracle.events.get("f03_unicode_de", {}).get("value") == "Grüße"),
            ("f04_replace", {"type": "set_value", "target": "Replace Field", "value": "fresh_value"}, lambda: oracle.events.get("f04_replace", {}).get("value") == "fresh_value"),
            ("f05_cb_check", {"type": "ensure_checked", "target": "Enable Sync", "checked": True}, lambda: oracle.events.get("f05_cb_check", {}).get("checked") is True),
            ("f06_cb_uncheck", {"type": "ensure_checked", "target": "Disable Ads", "checked": False}, lambda: oracle.events.get("f06_cb_uncheck", {}).get("checked") is False),
            ("f07_cb_idem", {"type": "ensure_checked", "target": "Already Checked", "checked": True}, lambda: "f07_cb_idem" not in oracle.events),
            ("f08_sel_uk", {"type": "select_option", "target": "Region", "option": "uk"}, lambda: oracle.events.get("f08_sel_uk", {}).get("value") == "uk"),
            ("f09_sel_max", {"type": "select_option", "target": "Tier", "option": "max"}, lambda: oracle.events.get("f09_sel_max", {}).get("value") == "max"),
            ("f10_sel_dark", {"type": "select_option", "target": "Theme", "option": "dark"}, lambda: oracle.events.get("f10_sel_dark", {}).get("value") == "dark"),
            ("f11_btn_primary", {"type": "activate", "target": "Run Primary"}, lambda: oracle.events.get("f11_btn_primary", {}).get("clicked") is True),
            ("f12_open_modal", {"type": "activate", "target": "Open Modal"}, lambda: oracle.events.get("f12_open_modal", {}).get("opened") is True),
            ("f13_confirm_modal", {"type": "activate", "target": "Confirm Modal"}, lambda: oracle.events.get("f13_confirm_modal", {}).get("confirmed") is True),
            ("f14_shadow_input", {"type": "set_value", "selector": "#sh_inp", "value": "in_shadow"}, lambda: oracle.events.get("f14_shadow_input", {}).get("value") == "in_shadow"),
            ("f15_shadow_btn", {"type": "activate", "selector": "#sh_btn"}, lambda: oracle.events.get("f15_shadow_btn", {}).get("clicked") is True),
            ("f16_shadow_cb", {"type": "ensure_checked", "selector": "#sh_cb", "checked": True}, lambda: oracle.events.get("f16_shadow_cb", {}).get("checked") is True),
            ("f17_trigger_async", {"type": "activate", "target": "Trigger Async"}, lambda: oracle.events.get("f17_trigger_async", {}).get("triggered") is True),
            ("f18_async_click", {"type": "activate", "selector": "#btn_async_ready", "timeout_ms": 2000}, lambda: oracle.events.get("f18_async_click", {}).get("clicked") is True),
            ("f19_scroll_row40", {"type": "activate", "selector": "#row_40"}, lambda: oracle.events.get("f19_scroll_row40", {}).get("row") == 40),
            ("f20_scroll_row50", {"type": "activate", "selector": "#row_50"}, lambda: oracle.events.get("f20_scroll_row50", {}).get("row") == 50 and oracle.events["f20_scroll_row50"]["sibling"] == "KEEP_ME"),
        ]

        verified_count = 0
        for name, intent, oracle_check in flows:
            if name == "f18_async_click":
                w = await router.execute({"type": "wait_until", "predicate": "selector_visible", "selector": "#btn_async_ready", "timeout_ms": 2000}, ctx)
                assert w["ok"] is True and w["status"] == "verified"
            res = await router.execute(intent, ctx)
            assert res["ok"] is True, f"{name} failed: {res}"
            assert res["status"] == "verified", f"{name} not verified: {res}"
            if intent["type"] == "activate":
                assert res["evidence"]["click_observed"] is True
            assert res["route"] == "browser_cdp"
            assert res["planner_calls"] == 0 and res["image_bytes"] == 0
            # Poll briefly for async browser fetch() POST to hit local HTTP oracle
            for _ in range(40):
                if oracle_check():
                    break
                await asyncio.sleep(0.01)
            assert oracle_check(), f"{name} oracle mismatch: {oracle.events.get(name)}"
            verified_count += 1

        assert verified_count == 20
        assert "dup_clicked" not in oracle.events

        # Verify navigate + wait_until(url_matches & text_present)
        r_nav = await router.execute({"type": "navigate", "url": f"{base_url}/next"}, ctx)
        assert r_nav["ok"] is True and r_nav["status"] == "verified" and "/next" in r_nav["evidence"]["url"]
        r_u = await router.execute({"type": "wait_until", "predicate": "url_matches", "pattern": "/next"}, ctx)
        assert r_u["ok"] is True and r_u["status"] == "verified"
        r_t = await router.execute({"type": "wait_until", "predicate": "text_present", "text": "Navigated OK"}, ctx)
        assert r_t["ok"] is True and r_t["status"] == "verified"

        # Vision fallback was NEVER invoked across all 20 flows + negative guards!
        assert vision.called is False
    finally:
        await adapter.close()
        mgr.stop("cdp-20")
        oracle.stop()
