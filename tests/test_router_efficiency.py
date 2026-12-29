"""Exercise Chromium, GTK4, and canvas routing against application state in private Sway seats."""
from __future__ import annotations

import asyncio
import http.server
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.adapters.vision_pointing import VisionPointingAdapter
from seatbox.adapters.visual_tracker import VisualTrackerAdapter
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat import SeatConfig
from seatbox.seat_apps import SeatAppLauncher, find_chromium_binary
from seatbox.session_registry import SessionRegistry
from seatbox.runtime import build_runtime


ROOT = Path(__file__).resolve().parent.parent

WEB_HTML = br"""<!doctype html>
<html><head><meta charset="utf-8"><title>Phase3 Web Gate</title>
<style>
  body { font-family: sans-serif; margin: 12px; }
  #scrollbox { height: 100px; overflow-y: auto; border: 1px solid #999; }
  .item { height: 26px; display: block; width: 200px; }
</style></head><body>
  <input id="inp_ascii" aria-label="ASCII Field" value="" />
  <input id="inp_uni" aria-label="Unicode Field" value="" />
  <input id="inp_rep" aria-label="Replace Field" value="old_val" />
  <label><input id="cb_on" type="checkbox" aria-label="Enable Sync" /> Enable Sync</label>
  <label><input id="cb_off" type="checkbox" aria-label="Disable Ads" checked /> Disable Ads</label>
  <label><input id="cb_idem" type="checkbox" aria-label="Already Checked" checked /> Already Checked</label>
  <select id="sel_reg" aria-label="Region"><option value="us">US</option><option value="uk">UK</option><option value="jp">JP</option></select>
  <button id="btn_go" type="button">Run Primary</button>
  <button id="btn_dup1" type="button">Duplicate Action</button>
  <button id="btn_dup2" type="button">Duplicate Action</button>
  <div id="sh_host"></div>
  <div id="scrollbox"></div>
  <script>
    const post = (k, p) => fetch('/oracle', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({k, ...p})});
    document.getElementById('inp_ascii').addEventListener('input', e => post('w01', {v: e.target.value}));
    document.getElementById('inp_uni').addEventListener('input', e => post('w02', {v: e.target.value}));
    document.getElementById('inp_rep').addEventListener('input', e => post('w03', {v: e.target.value}));
    document.getElementById('cb_on').addEventListener('change', e => post('w04', {c: e.target.checked}));
    document.getElementById('cb_off').addEventListener('change', e => post('w05', {c: e.target.checked}));
    document.getElementById('cb_idem').addEventListener('change', e => post('w06', {c: e.target.checked}));
    document.getElementById('sel_reg').addEventListener('change', e => post('w07', {v: e.target.value}));
    document.getElementById('btn_go').addEventListener('click', () => post('w08', {ok: true}));
    document.getElementById('btn_dup1').addEventListener('click', () => post('dup', {n: 1}));
    document.getElementById('btn_dup2').addEventListener('click', () => post('dup', {n: 2}));
    const sh = document.getElementById('sh_host').attachShadow({mode:'open'});
    sh.innerHTML = `<input id="sh_in" aria-label="Shadow In" />`;
    sh.getElementById('sh_in').addEventListener('input', e => post('w09', {v: e.target.value}));
    const sb = document.getElementById('scrollbox');
    for (let i = 1; i <= 45; i++) {
      const b = document.createElement('button'); b.className = 'item'; b.id = 'row_' + i; b.textContent = 'Row #' + i;
      b.addEventListener('click', () => post('w10', {row: i}));
      sb.appendChild(b);
    }
  </script>
</body></html>"""

CANVAS_HTML = """<!doctype html>
<html><body style="margin:0;overflow:hidden;background:#1c2028;">
<canvas id="c" width="1280" height="720"></canvas>
<script>
  const c = document.getElementById('c');
  const ctx = c.getContext('2d');
  // Textured custom button badge (drawn with contrasting stripes + label for tracker & OCR)
  const positions = [[120,100],[220,140],[320,110],[180,220],[360,200]];
  let step = 0;
  function draw(idx) {
    const [x, y] = positions[idx % positions.length];
    ctx.fillStyle = '#1c2028'; ctx.fillRect(0, 0, 1280, 720);
    ctx.fillStyle = '#2a72e0'; ctx.fillRect(x, y, 160, 48);
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold 20px sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('Pulse', x + 22, y + 24);
    ctx.fillStyle = '#facc15'; ctx.fillRect(x + 118, y + 12, 24, 24);
  }
  draw(0);
  window.__hits = [];
  c.addEventListener('click', e => {
    const [x, y] = positions[step % positions.length];
    const inside = (e.clientX >= x && e.clientX <= x + 160 && e.clientY >= y && e.clientY <= y + 48);
    window.__hits.push({step, x: e.clientX, y: e.clientY, inside});
    if (inside) { step += 1; draw(step); }
  });
</script></body></html>"""


class _WebOracle:
    def __init__(self) -> None:
        self.events: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.server: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> str:
        owner = self

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = CANVAS_HTML.encode("utf-8") if self.path.startswith("/canvas") else WEB_HTML
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                with owner.lock:
                    owner.events[str(data["k"])] = data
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


class _UnexpectedVisualFallback:
    name = "vlm_fallback"

    def supports(self, _intent: dict[str, Any], _ctx: ActionContext) -> bool:
        return True

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        pytest.fail(f"Unexpected visual fallback for {intent['type']} on {ctx.seat_id}")


def _run_live_gtk4_5_tasks(seat_env: dict[str, str]) -> dict[str, Any]:
    """Run 5 live GTK4 AT-SPI semantic tasks inside the isolated seat's D-Bus/AT-SPI session."""
    tmp = Path(tempfile.mkdtemp(prefix="seatbox-p3-gtk4-"))
    state_file = tmp / "state.json"
    app_py = tmp / "app.py"
    drv_py = tmp / "drv.py"
    app_py.write_text(
        f"""import json, gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk
STATE = {str(state_file)!r}
class A(Gtk.Application):
    def dump(self, *_a):
        row = self.lb.get_selected_row()
        sel = row.get_child().get_text() if row else ""
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump({{"entry": self.e.get_text(), "sw": self.sw.get_active(), "sel": sel, "spin": self.sp.get_value()}}, f)
    def do_activate(self):
        w = Gtk.ApplicationWindow(application=self, title="P3GTK4")
        b = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6); w.set_child(b)
        self.e = Gtk.Entry(); self.e.update_property([Gtk.AccessibleProperty.LABEL], ["Display Name"]); self.e.connect("changed", self.dump); b.append(self.e)
        self.sw = Gtk.Switch(); self.sw.update_property([Gtk.AccessibleProperty.LABEL], ["Agree Terms"]); self.sw.connect("notify::active", self.dump); b.append(self.sw)
        self.lb = Gtk.ListBox(); self.lb.set_selection_mode(Gtk.SelectionMode.SINGLE); self.lb.update_property([Gtk.AccessibleProperty.LABEL], ["Region List"])
        for opt in ("North", "South", "West"):
            r = Gtk.ListBoxRow(); r.set_child(Gtk.Label(label=opt)); self.lb.append(r)
        self.lb.connect("row-selected", self.dump); b.append(self.lb)
        adj = Gtk.Adjustment(value=10.0, lower=0.0, upper=100.0, step_increment=1.0, page_increment=10.0)
        self.sp = Gtk.SpinButton(adjustment=adj, climb_rate=1.0, digits=0); self.sp.update_property([Gtk.AccessibleProperty.LABEL], ["Retry Count"]); self.sp.connect("value-changed", self.dump); b.append(self.sp)
        self.dump(); w.present()
A().run([])
""",
        encoding="utf-8",
    )
    drv_py.write_text(
        """import asyncio, json, time
from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.router import ActionContext, ActionRouter
async def main():
    ax = AXTreeDiffer()
    dl = time.monotonic() + 8.0
    while time.monotonic() < dl:
        if ax.snapshot_atspi(disable_diff=True).get("count", 0) >= 3:
            break
        time.sleep(0.08)
    router = ActionRouter([AtspiSemanticAdapter(ax=ax)], mode="auto")
    ctx = ActionContext(seat_id="p3-gtk")
    intents = [
        {"type": "set_value", "target": "Display Name", "value": "Phase3-λ"},
        {"type": "ensure_checked", "target": "Agree Terms", "checked": True},
        {"type": "ensure_checked", "target": "Agree Terms", "checked": True},
        {"type": "select_option", "target": "Region List", "option": "South"},
        {"type": "set_numeric", "target": "Retry Count", "value": 64},
    ]
    recs = [await router.execute(it, ctx) for it in intents]
    print(json.dumps({"receipts": recs}))

asyncio.run(main())
""",
        encoding="utf-8",
    )
    proc = subprocess.Popen([sys.executable, str(app_py)], env=dict(seat_env), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        dl = time.monotonic() + 8.0
        while time.monotonic() < dl and not state_file.exists():
            time.sleep(0.05)
        assert state_file.exists(), "GTK4 fixture did not start"
        dr = subprocess.run(
            [sys.executable, str(drv_py)],
            env={**seat_env, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            timeout=25.0,
        )
        assert dr.returncode == 0, f"GTK4 driver failed:\n{dr.stdout}\n{dr.stderr}"
        out = json.loads(dr.stdout.strip().splitlines()[-1])
        out["oracle"] = json.loads(state_file.read_text(encoding="utf-8"))
        return out
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mixed_router_actions_match_application_state():
    if not shutil.which("sway") or not shutil.which("tesseract") or not find_chromium_binary():
        pytest.skip("sway, tesseract, or chromium not installed")
    try:
        import gi
        from playwright.async_api import async_playwright

        gi.require_version("Gtk", "4.0")
        gi.require_version("Atspi", "2.0")
    except (ImportError, ValueError):
        pytest.skip("GTK4, Atspi, or playwright unavailable")

    oracle = _WebOracle()
    web_url = oracle.start()
    canvas_url = f"{web_url.rstrip('/')}/canvas"

    registry = SessionRegistry(default_runtime=build_runtime())
    launcher = SeatAppLauncher()
    cdp_adapter = BrowserCdpAdapter()

    try:
        # Boot 2 isolated seats: seat-web (Chromium web + canvas) and seat-gtk (GTK4 AT-SPI)
        r1 = await registry.create_seat(SeatConfig(seat_id="p3-web", width=1280, height=720, enable_atspi=False))
        r2 = await registry.create_seat(SeatConfig(seat_id="p3-gtk", width=1280, height=720, enable_atspi=True))
        assert r1["ok"] and r2["ok"], (r1, r2)

        seat_web = registry.seat_manager.attach("p3-web")
        seat_gtk = registry.seat_manager.attach("p3-gtk")
        assert seat_web is not None and seat_gtk is not None
        subprocess.run(["swaymsg", "default_border none"], env=seat_web.env, check=True, timeout=5.0)
        rt_web = registry.get("p3-web")

        # Launch Chromium on web testbed
        ch_web = launcher.launch_chromium(seat_web, url=web_url, extra_args=["--kiosk"])
        assert ch_web["ok"], ch_web
        cdp_url = ch_web["cdp_url"]

        web_intents: list[tuple[str, dict[str, Any], Any]] = [
            ("w01", {"type": "set_value", "target": "ASCII Field", "value": "Phase3OK"}, lambda: oracle.events.get("w01", {}).get("v") == "Phase3OK"),
            ("w02", {"type": "set_value", "target": "Unicode Field", "value": "café 東京"}, lambda: oracle.events.get("w02", {}).get("v") == "café 東京"),
            ("w03", {"type": "set_value", "target": "Replace Field", "value": "new_val"}, lambda: oracle.events.get("w03", {}).get("v") == "new_val"),
            ("w04", {"type": "ensure_checked", "target": "Enable Sync", "checked": True}, lambda: oracle.events.get("w04", {}).get("c") is True),
            ("w05", {"type": "ensure_checked", "target": "Disable Ads", "checked": False}, lambda: oracle.events.get("w05", {}).get("c") is False),
            ("w06", {"type": "ensure_checked", "target": "Already Checked", "checked": True}, lambda: "w06" not in oracle.events),
            ("w07", {"type": "select_option", "target": "Region", "option": "uk"}, lambda: oracle.events.get("w07", {}).get("v") == "uk"),
            ("w08", {"type": "activate", "target": "Run Primary"}, lambda: oracle.events.get("w08", {}).get("ok") is True),
            ("w09", {"type": "set_value", "selector": "#sh_in", "value": "shadow_ok"}, lambda: oracle.events.get("w09", {}).get("v") == "shadow_ok"),
            ("w10", {"type": "activate", "selector": "#row_40"}, lambda: oracle.events.get("w10", {}).get("row") == 40),
        ]

        pointing = VisionPointingAdapter(provider="local_ocr")
        tracker = VisualTrackerAdapter(pointing_adapter=pointing, radius=18, backend="numpy")
        router_auto = ActionRouter([cdp_adapter, tracker, pointing, _UnexpectedVisualFallback()], mode="auto")
        ctx_web = ActionContext(seat_id="p3-web", cdp_url=cdp_url, runtime=rt_web)

        # Wait for page ready
        w_ready = await router_auto.execute({"type": "wait_until", "predicate": "selector_visible", "selector": "#inp_ascii"}, ctx_web)
        assert w_ready["ok"] is True

        for k, intent, chk in web_intents:
            rec = await router_auto.execute(intent, ctx_web)
            assert rec["ok"] is True and rec["status"] == "verified" and rec["route"] == "browser_cdp", (k, rec)
            for _ in range(30):
                if chk():
                    break
                await asyncio.sleep(0.01)
            assert chk(), f"Web oracle mismatch for {k}: {oracle.events.get(k)}"

        # Ambiguous guard probe: Duplicate Action MUST halt with 0 fallthrough clicks!
        dup_rec = await router_auto.execute({"type": "activate", "target": "Duplicate Action"}, ctx_web)
        assert dup_rec["ok"] is False and dup_rec["status"] == "ambiguous"
        assert "dup" not in oracle.events

        # 5 live GTK4 AT-SPI tasks in auto mode
        gtk_auto = await asyncio.to_thread(_run_live_gtk4_5_tasks, seat_gtk.env)
        assert gtk_auto["oracle"] == {"entry": "Phase3-λ", "sw": True, "sel": "South", "spin": 64.0}, gtk_auto["oracle"]
        for rec in gtk_auto["receipts"]:
            assert rec["ok"] is True and rec["status"] == "verified" and rec["route"] == "atspi_direct", rec

        # Navigate Chromium to pure HTML5 <canvas> for 5 live visual/tracked repeat-click tasks!
        nav_c = await router_auto.execute({"type": "navigate", "url": canvas_url}, ctx_web)
        assert nav_c["ok"] is True
        w_can = await router_auto.execute({"type": "wait_until", "predicate": "selector_visible", "selector": "#c"}, ctx_web)
        assert w_can["ok"] is True
        # Wait until Wayland compositor presents the dark (#1c2028) canvas frame with the painted Pulse badge
        for _ in range(30):
            rf = await rt_web.client.capture_region(rt_web.fence.next_frame_id(), rt_web.fence.generation, 0, 0, 600, 320, quality=90)
            arr = np.asarray(Image.open(io.BytesIO(rf.jpeg_bytes)))
            if float(arr.mean()) < 80.0 and float(arr.std()) > 10.0:
                break
            await asyncio.sleep(0.05)

        ctx_canvas = ActionContext(seat_id="p3-web", runtime=rt_web, window={"address": "0xCANVAS", "x": 0, "y": 0, "w": 640, "h": 360})
        for step in range(5):
            rec = await router_auto.execute(
                {"type": "activate", "visual_target": "Pulse", "crop_rect": [0, 0, 640, 360]},
                ctx_canvas,
            )
            assert rec["ok"] is True and not rec["verified"] and rec["status"] == "completed_unverified", f"canvas step {step}: {rec}"
            assert rec["route"] == "visual_tracked", f"canvas step {step} routed to {rec['route']}: {rec['attempts']}"
            if step > 0:
                assert rec["evidence"].get("cache_hit") is True
            await asyncio.sleep(0.06)  # Allow Chromium canvas repaint before next tracked frame

        # Verify independent Chromium JS canvas oracle recorded all 5 clicks inside the moving Pulse badge!
        async with async_playwright() as pw:
            br = await pw.chromium.connect_over_cdp(cdp_url)
            pg = br.contexts[0].pages[0]
            hits = await pg.evaluate("() => window.__hits")
            await br.close()
        assert len(hits) == 5 and all(h["inside"] for h in hits), hits

    finally:
        await cdp_adapter.close()
        await registry.close_all_isolated()
        oracle.stop()
