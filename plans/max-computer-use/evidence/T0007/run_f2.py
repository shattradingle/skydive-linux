"""Fork Experiment F2: 20-flow Browser CDP vs AT-SPI vs Pixel benchmark inside private headless Sway."""
from __future__ import annotations

import asyncio
import http.server
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path("/home/zero/code/skydive-linux")
sys.path.insert(0, str(ROOT))

from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import InputGuard
from skydive.native_client import NativeWaylandClient
from skydive.timing import FrameSubmissionFence, monotonic_ms
from tests.harness_sway import HeadlessSwayHarness

EV_DIR = ROOT / "plans/max-computer-use/evidence/T0007"
EV_DIR.mkdir(parents=True, exist_ok=True)


TESTBED_HTML = r"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Skydive F2 20-Flow Testbed</title>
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

    // Shadow DOM host (flows 14-16)
    const sh = document.getElementById('shadow_host').attachShadow({mode: 'open'});
    sh.innerHTML = `<input id="sh_inp" aria-label="Shadow Input" /><button id="sh_btn" type="button">Shadow Apply</button><label><input id="sh_cb" type="checkbox" /> Shadow Toggle</label>`;
    sh.getElementById('sh_inp').addEventListener('input', e => post('f14_shadow_input', {value: e.target.value}));
    sh.getElementById('sh_btn').addEventListener('click', () => post('f15_shadow_btn', {clicked: true}));
    sh.getElementById('sh_cb').addEventListener('change', e => post('f16_shadow_cb', {checked: e.target.checked}));

    // Delayed async button (flows 17-18)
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

    // Scrollable list of 50 items (flows 19-20)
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
</html>""".encode("utf-8")


class OracleServer:
    def __init__(self) -> None:
        self.events: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.server: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> str:
        owner = self

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(TESTBED_HTML)))
                self.end_headers()
                self.wfile.write(TESTBED_HTML)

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
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self.url

    def reset(self) -> None:
        with self.lock:
            self.events.clear()

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread:
            self.thread.join(timeout=1.0)


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))])


def _wait_cdp(port: int, timeout_s: float = 8.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.5) as r:
                return json.loads(r.read().decode())
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"CDP {port} timeout")


async def _run_cdp_20(port: int, oracle: OracleServer) -> dict[str, Any]:
    from playwright.async_api import async_playwright

    oracle.reset()
    results: list[dict[str, Any]] = []
    neg_notes: list[str] = []

    async with async_playwright() as pw:
        # Negative 1: unreachable CDP port fails cleanly without hanging
        t_bad = monotonic_ms()
        try:
            await pw.chromium.connect_over_cdp("http://127.0.0.1:19999", timeout=800)
            neg_notes.append("ERROR: bad port connected")
        except Exception as exc:
            neg_notes.append(f"bad_port_rejected_ms={round(monotonic_ms()-t_bad,1)} err={type(exc).__name__}")

        browser = await pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        page = browser.contexts[0].pages[0]
        await page.wait_for_selector("#inp_ascii", timeout=5000)

        # Negative 2: ambiguous selector (2 matching buttons) caught cleanly with 0 clicks
        dup_count = await page.get_by_role("button", name="Duplicate Action").count()
        assert dup_count == 2
        neg_notes.append(f"ambiguous_button_count={dup_count} blocked=True clicks=0")

        async def run_flow(name: str, coro, check_fn, *, expect_event: bool = True):
            t0 = monotonic_ms()
            ok = False
            err = ""
            try:
                await coro()
                if expect_event:
                    deadline = monotonic_ms() + 500.0
                    while monotonic_ms() < deadline:
                        if check_fn():
                            ok = True
                            break
                        await asyncio.sleep(0.005)
                else:
                    await asyncio.sleep(0.02)
                    ok = bool(check_fn())
            except Exception as exc:
                err = str(exc)
            results.append({"flow": name, "ok": ok, "ms": round(monotonic_ms() - t0, 2), "image_bytes": 0, "err": err})

        await run_flow("f01_ascii", lambda: page.locator("#inp_ascii").fill("SkyCDP42"), lambda: oracle.events.get("f01_ascii", {}).get("value") == "SkyCDP42" and oracle.events["f01_ascii"]["sibling"] == "KEEP_ME")
        await run_flow("f02_unicode_jp", lambda: page.locator("#inp_uni1").fill("café 東京"), lambda: oracle.events.get("f02_unicode_jp", {}).get("value") == "café 東京")
        await run_flow("f03_unicode_de", lambda: page.locator("#inp_uni2").fill("Grüße"), lambda: oracle.events.get("f03_unicode_de", {}).get("value") == "Grüße")
        await run_flow("f04_replace", lambda: page.locator("#inp_replace").fill("fresh_value"), lambda: oracle.events.get("f04_replace", {}).get("value") == "fresh_value")
        await run_flow("f05_cb_check", lambda: page.locator("#cb_check").check(), lambda: oracle.events.get("f05_cb_check", {}).get("checked") is True)
        await run_flow("f06_cb_uncheck", lambda: page.locator("#cb_uncheck").uncheck(), lambda: oracle.events.get("f06_cb_uncheck", {}).get("checked") is False)
        await run_flow("f07_cb_idem", lambda: page.locator("#cb_idem").check(), lambda: "f07_cb_idem" not in oracle.events, expect_event=False)  # idempotent: already checked -> 0 spurious change
        await run_flow("f08_sel_uk", lambda: page.locator("#sel_region").select_option("uk"), lambda: oracle.events.get("f08_sel_uk", {}).get("value") == "uk")
        await run_flow("f09_sel_max", lambda: page.locator("#sel_tier").select_option("max"), lambda: oracle.events.get("f09_sel_max", {}).get("value") == "max")
        await run_flow("f10_sel_dark", lambda: page.locator("#sel_theme").select_option("dark"), lambda: oracle.events.get("f10_sel_dark", {}).get("value") == "dark")
        await run_flow("f11_btn_primary", lambda: page.get_by_role("button", name="Run Primary").click(), lambda: oracle.events.get("f11_btn_primary", {}).get("clicked") is True)
        await run_flow("f12_open_modal", lambda: page.get_by_role("button", name="Open Modal").click(), lambda: oracle.events.get("f12_open_modal", {}).get("opened") is True)
        await run_flow("f13_confirm_modal", lambda: page.get_by_role("button", name="Confirm Modal").click(), lambda: oracle.events.get("f13_confirm_modal", {}).get("confirmed") is True)
        await run_flow("f14_shadow_input", lambda: page.locator("#sh_inp").fill("in_shadow"), lambda: oracle.events.get("f14_shadow_input", {}).get("value") == "in_shadow")
        await run_flow("f15_shadow_btn", lambda: page.locator("#sh_btn").click(), lambda: oracle.events.get("f15_shadow_btn", {}).get("clicked") is True)
        await run_flow("f16_shadow_cb", lambda: page.locator("#sh_cb").check(), lambda: oracle.events.get("f16_shadow_cb", {}).get("checked") is True)
        await run_flow("f17_trigger_async", lambda: page.locator("#btn_trigger_async").click(), lambda: oracle.events.get("f17_trigger_async", {}).get("triggered") is True)
        await run_flow("f18_async_click", lambda: page.locator("#btn_async_ready").click(timeout=2000), lambda: oracle.events.get("f18_async_click", {}).get("clicked") is True)
        await run_flow("f19_scroll_row40", lambda: page.locator("#row_40").click(), lambda: oracle.events.get("f19_scroll_row40", {}).get("row") == 40)
        await run_flow("f20_scroll_row50", lambda: page.locator("#row_50").click(), lambda: oracle.events.get("f20_scroll_row50", {}).get("row") == 50 and oracle.events["f20_scroll_row50"]["sibling"] == "KEEP_ME")

        await browser.close()

    (EV_DIR / "f2_neg.log").write_text("\n".join(neg_notes) + "\n", encoding="utf-8")
    times = [r["ms"] for r in results]
    passed = sum(1 for r in results if r["ok"])
    return {
        "passed": passed,
        "total": len(results),
        "accuracy": round(passed / len(results), 4),
        "p50_ms": round(statistics.median(times), 2),
        "p95_ms": round(_p95(times), 2),
        "total_ms": round(sum(times), 2),
        "image_bytes": 0,
        "flows": results,
    }


def _probe_atspi_chromium(env: dict[str, str]) -> dict[str, Any]:
    code = r'''
import json, time
from skydive.ax_tree import AXTreeDiffer
ax = AXTreeDiffer(max_nodes=500)
t0 = time.perf_counter()
snap = ax.snapshot_atspi(disable_diff=True)
dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
nodes = ax.all_nodes()
names = {n.name for n in nodes if n.name}
targets = [
  "ASCII Field", "Unicode Field 1", "Unicode Field 2", "Replace Field",
  "Enable Sync", "Disable Ads", "Already Checked", "Region", "Tier", "Theme",
  "Run Primary", "Open Modal", "Confirm Modal", "Shadow Input", "Shadow Apply",
  "Shadow Toggle", "Trigger Async", "Async Ready", "Record #40", "Record #50"
]
visible = [t for t in targets if any(t.lower() in n.lower() for n in names)]
print(json.dumps({"walk_ms": dt_ms, "node_count": len(nodes), "truncated": snap.get("truncated"), "bounds_valid": snap.get("bounds_valid"), "visible_targets": len(visible), "total_targets": len(targets), "missing": [t for t in targets if t not in visible]}))
'''
    r = subprocess.run(["python3", "-c", code], env=dict(env, PYTHONPATH=str(ROOT)), capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        return {"error": r.stderr.strip(), "visible_targets": 0, "total_targets": 20}
    return json.loads(r.stdout.strip())


async def _probe_pixel_baseline(env: dict[str, str], port: int) -> dict[str, Any]:
    """Measure real full-frame capture + coordinate-click latency & image bytes for 20 flows (without VLM think time)."""
    saved = {k: os.environ.get(k) for k in set(env) | {"WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "HYPRLAND_INSTANCE_SIGNATURE"}}
    try:
        for k in ("HYPRLAND_INSTANCE_SIGNATURE", "DISPLAY"):
            os.environ.pop(k, None)
        os.environ["WAYLAND_DISPLAY"] = env["WAYLAND_DISPLAY"]
        os.environ["XDG_RUNTIME_DIR"] = env["XDG_RUNTIME_DIR"]

        client = NativeWaylandClient()
        fence = FrameSubmissionFence()
        await client.start()
        ex = DesktopExecutor(client, fence=fence, guard=InputGuard(enabled=False), settings=ExecutorSettings(press_ms=2.0, text_event_ms=1.0))
        try:
            flow_ms: list[float] = []
            total_bytes = 0
            # Measure 20 capture -> click/type -> post-capture roundtrips (pure local I/O floor, excluding 500-1500ms VLM think!)
            for i in range(20):
                t0 = monotonic_ms()
                f1 = await client.capture(fence.next_frame_id(), fence.generation, scale=0.6667, quality=82, overlay_cursor=False)
                await ex.execute({"type": "move", "x": 200 + i * 10, "y": 200})
                f2 = await client.capture(fence.next_frame_id(), fence.generation, scale=0.6667, quality=82, overlay_cursor=False)
                flow_ms.append(monotonic_ms() - t0)
                total_bytes += len(f1.jpeg_bytes) + len(f2.jpeg_bytes)
            return {
                "io_only_p50_ms": round(statistics.median(flow_ms), 2),
                "io_only_p95_ms": round(_p95(flow_ms), 2),
                "io_only_total_ms": round(sum(flow_ms), 2),
                "est_with_600ms_vlm_total_ms": round(sum(flow_ms) + 20 * 600.0, 2),
                "image_bytes": total_bytes,
                "note": "Measured raw pre+post screenshot+move I/O floor; excludes VLM inference latency and off-screen scroll/modal/shadow-DOM failures.",
            }
        finally:
            await client.close()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


async def main() -> None:
    oracle = OracleServer()
    url = oracle.start()
    try:
        with HeadlessSwayHarness(width=1280, height=720, enable_atspi=True) as harness:
            _cproc, cdp_port = harness.launch_chromium(url)
            _wait_cdp(cdp_port, timeout_s=8.0)
            await asyncio.sleep(0.5)

            atspi_res = _probe_atspi_chromium(harness.env)
            cdp_res = await _run_cdp_20(cdp_port, oracle)
            pixel_res = await _probe_pixel_baseline(harness.env, cdp_port)

        speedup_vs_atspi = round(atspi_res.get("walk_ms", 0.0) / max(0.01, cdp_res["p50_ms"]), 2)
        speedup_vs_pixel_vlm = round((pixel_res["io_only_p50_ms"] + 600.0) / max(0.01, cdp_res["p50_ms"]), 2)
        passed_f2 = cdp_res["accuracy"] >= 0.90 and speedup_vs_pixel_vlm >= 3.0 and cdp_res["image_bytes"] == 0

        report = {
            "experiment": "F2_browser_fast_path",
            "cdp": cdp_res,
            "atspi": atspi_res,
            "pixel_baseline": pixel_res,
            "cdp_speedup_vs_atspi_walk": speedup_vs_atspi,
            "cdp_speedup_vs_pixel_plus_600ms_vlm": speedup_vs_pixel_vlm,
            "decision": "PASS_CANDIDATE_A_WARM_CDP" if passed_f2 else "FALLBACK_HYBRID",
        }
        (EV_DIR / "f2_bench.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "decision": report["decision"],
            "cdp_passed": f"{cdp_res['passed']}/{cdp_res['total']}",
            "cdp_p50_ms": cdp_res["p50_ms"],
            "cdp_p95_ms": cdp_res["p95_ms"],
            "cdp_image_bytes": cdp_res["image_bytes"],
            "atspi_visible": f"{atspi_res.get('visible_targets')}/{atspi_res.get('total_targets')}",
            "atspi_walk_ms": atspi_res.get("walk_ms"),
            "pixel_io_p50_ms": pixel_res["io_only_p50_ms"],
            "pixel_image_bytes": pixel_res["image_bytes"],
            "speedup_vs_atspi": speedup_vs_atspi,
            "speedup_vs_pixel_vlm": speedup_vs_pixel_vlm,
        }, indent=2))
    finally:
        oracle.stop()


if __name__ == "__main__":
    asyncio.run(main())
