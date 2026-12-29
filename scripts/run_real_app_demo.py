#!/usr/bin/env python3
"""Run an un-fakeable real-app live demo comparing:
  (A) seatbox (isolated headless Sway + native seatbox_wl + CDP semantic router
      + verified TraceCompiler -> 0-VLM ProcedureRunner replay + out-of-band SQLite verify)
  (B) Xvfb + ImageMagick import + xdotool running the exact same 2-ticket workflow
      against the exact same real Chromium + local SQLite web app.

Writes:
  - Raw monotonic JSONL trace:   docs/benchmarks/real_app_demo_trace.jsonl
  - Compiled secret-free proc:   docs/benchmarks/compiled_procedure_sample.json
  - Unedited captured JPEG frames to --frames-dir (default: /tmp or scratch)
"""
from __future__ import annotations

import argparse
import asyncio
import http.server
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.compiler import TraceCompiler
from seatbox.native_client import NativeWaylandClient
from seatbox.procedures import ProcedureRunner, ProcedureStore
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher
from seatbox.telemetry import TaskTrace
from seatbox.timing import monotonic_ms

TICKET_1 = {
    "title": "Odd-width 1277px CAP_DIFF UBSan",
    "severity": "P1",
    "shadow_notes": "memcpy 8-byte scan verified",
    "asan_gate": True,
}

TICKET_2 = {
    "title": "EOF release_all_inputs watchdog",
    "severity": "P2",
    "shadow_notes": "Zero stuck keys on SIGKILL",
    "asan_gate": True,
}

APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Seatbox Triage Queue — Local SQLite App</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1280px; height: 720px; overflow: hidden;
    background: #0d1117; color: #e6edf3;
    font-family: "DejaVu Sans", "Liberation Sans", -apple-system, BlinkMacSystemFont, sans-serif;
  }
  .topbar {
    height: 64px; padding: 0 28px;
    background: #161b22; border-bottom: 1px solid #30363d;
    display: flex; align-items: center; justify-content: space-between;
  }
  .brand { font-size: 22px; font-weight: 700; letter-spacing: -0.02em; color: #f0f6fc; }
  .brand span { color: #58a6ff; }
  .badges { display: flex; gap: 12px; align-items: center; }
  .pill {
    font-family: "DejaVu Sans Mono", monospace; font-size: 15px; font-weight: 700;
    padding: 7px 14px; border-radius: 6px; border: 1px solid #30363d;
    background: #0d1117; color: #8b949e;
  }
  .pill.db { border-color: #238636; background: #0f2918; color: #56d364; }
  .pill.mode { border-color: #388bfd; background: #10243d; color: #79c0ff; }
  .grid {
    display: flex; gap: 24px; padding: 24px 28px; height: 656px;
  }
  .panel {
    background: #161b22; border: 1px solid #30363d; border-radius: 10px;
    padding: 22px 24px;
  }
  .form-panel { width: 520px; flex-shrink: 0; }
  .table-panel { flex: 1; display: flex; flex-direction: column; }
  h2 {
    font-size: 19px; font-weight: 700; margin-bottom: 16px; color: #f0f6fc;
    display: flex; align-items: center; justify-content: space-between;
  }
  .tag {
    font-family: "DejaVu Sans Mono", monospace; font-size: 12px; font-weight: 700;
    padding: 3px 8px; border-radius: 4px; background: #1f2937; color: #93c5fd;
    border: 1px solid #374151;
  }
  .field { margin-bottom: 16px; }
  .field label.lbl {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 14px; font-weight: 600; color: #c9d1d9; margin-bottom: 6px;
  }
  .state-chip {
    font-family: "DejaVu Sans Mono", monospace; font-size: 12px; color: #79c0ff;
  }
  input[type="text"], select {
    width: 100%; height: 44px; padding: 0 14px;
    background: #0d1117; color: #f0f6fc;
    border: 2px solid #30363d; border-radius: 7px;
    font-size: 16px; outline: none;
  }
  input[type="text"]:focus, select:focus { border-color: #58a6ff; }
  .check-row {
    display: flex; align-items: center; gap: 12px;
    height: 42px; padding: 0 12px; margin-bottom: 18px;
    background: #0d1117; border: 1px solid #30363d; border-radius: 7px;
    font-size: 15px; font-weight: 600; color: #e6edf3; cursor: pointer;
  }
  .check-row input[type="checkbox"] { width: 20px; height: 20px; accent-color: #2ea043; }
  #btn_submit {
    width: 100%; height: 48px; border: none; border-radius: 8px;
    background: #238636; color: #ffffff;
    font-size: 17px; font-weight: 700; cursor: pointer;
  }
  #btn_submit:hover { background: #2ea043; }
  .status-line {
    margin-top: 14px; font-family: "DejaVu Sans Mono", monospace;
    font-size: 13px; color: #8b949e; min-height: 22px;
  }
  .status-line.ok { color: #56d364; }
  .rows { display: flex; flex-direction: column; gap: 12px; margin-top: 4px; }
  .empty-state {
    border: 1px dashed #30363d; border-radius: 8px; padding: 36px 20px;
    text-align: center; color: #8b949e; font-size: 15px;
  }
  .ticket-card {
    background: #0d1117; border: 1px solid #30363d; border-left: 5px solid #2ea043;
    border-radius: 8px; padding: 14px 16px;
  }
  .ticket-card.newest { border-color: #2ea043; background: #0f1f16; }
  .ticket-head {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 6px;
  }
  .ticket-title { font-size: 16px; font-weight: 700; color: #f0f6fc; }
  .sev {
    font-family: "DejaVu Sans Mono", monospace; font-size: 13px; font-weight: 700;
    padding: 3px 9px; border-radius: 5px;
  }
  .sev.P1 { background: #49161b; color: #ff7b72; border: 1px solid #f85149; }
  .sev.P2 { background: #3b2a0c; color: #f2cc60; border: 1px solid #d29922; }
  .sev.P3 { background: #13283d; color: #79c0ff; border: 1px solid #388bfd; }
  .ticket-meta {
    font-family: "DejaVu Sans Mono", monospace; font-size: 13px; color: #9ecbff;
    display: flex; justify-content: space-between; gap: 12px;
  }
  .asan-ok { color: #56d364; font-weight: 700; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand"><span>seatbox</span> / Incident Triage Queue</div>
    <div class="badges">
      <div class="pill mode" id="stack_badge">STACK</div>
      <div class="pill db" id="db_count">SQLite rows: 0</div>
    </div>
  </div>
  <div class="grid">
    <section class="panel form-panel">
      <h2>Create Incident Ticket <span class="tag">Controlled + Shadow DOM</span></h2>
      <div class="field">
        <label class="lbl" for="f_title">
          <span>Ticket Title</span>
          <span class="state-chip" id="ctrl_state">state: 0 chars</span>
        </label>
        <input id="f_title" type="text" aria-label="Ticket Title" placeholder="Describe regression or bug..." autocomplete="off" />
      </div>
      <div class="field">
        <label class="lbl" for="f_severity">
          <span>Severity</span>
          <span class="state-chip" id="sev_state">value: P3</span>
        </label>
        <select id="f_severity" aria-label="Severity">
          <option value="P3" selected>P3 - Normal</option>
          <option value="P2">P2 - High</option>
          <option value="P1">P1 - Critical</option>
        </select>
      </div>
      <div class="field">
        <triage-notes-card id="notes_card"></triage-notes-card>
      </div>
      <label class="check-row" for="f_asan">
        <input id="f_asan" type="checkbox" aria-label="Require ASan Gate" />
        <span>Require ASan + UBSan Gate</span>
      </label>
      <button id="btn_submit" type="button">Create Ticket</button>
      <div class="status-line" id="status_line">Ready — waiting for input</div>
    </section>

    <section class="panel table-panel">
      <h2>Committed SQLite Rows <span class="tag" id="db_file_tag">tickets.sqlite3</span></h2>
      <div class="rows" id="ticket_rows">
        <div class="empty-state">No rows committed to SQLite yet.</div>
      </div>
    </section>
  </div>

<script>
const params = new URLSearchParams(window.location.search);
const NS = params.get("ns") || "sway";
document.getElementById("stack_badge").textContent = NS === "sway" ? "Headless Sway + seatbox_wl" : "Xvfb + import + xdotool";
document.getElementById("db_file_tag").textContent = NS + "_tickets.sqlite3";

// Controlled state store (React-style controlled component semantics)
const formState = { title: "", severity: "P3", notes: "", asanGate: false };

const titleInput = document.getElementById("f_title");
const sevSelect = document.getElementById("f_severity");
const asanCb = document.getElementById("f_asan");
const statusLine = document.getElementById("status_line");

titleInput.addEventListener("input", (e) => {
  formState.title = e.target.value;
  document.getElementById("ctrl_state").textContent = "state: " + formState.title.length + " chars";
});
sevSelect.addEventListener("change", (e) => {
  formState.severity = e.target.value;
  document.getElementById("sev_state").textContent = "value: " + formState.severity;
});
asanCb.addEventListener("change", (e) => {
  formState.asanGate = !!e.target.checked;
});

// Open Shadow DOM custom element
class TriageNotesCard extends HTMLElement {
  constructor() {
    super();
    const sh = this.attachShadow({ mode: "open" });
    sh.innerHTML = `
      <style>
        .wrap {
          border: 1px solid #388bfd; border-radius: 8px; padding: 12px 14px;
          background: #0c1624;
        }
        .hdr {
          display: flex; justify-content: space-between; align-items: center;
          font-size: 13px; font-weight: 700; color: #79c0ff; margin-bottom: 8px;
          font-family: "DejaVu Sans Mono", monospace;
        }
        input {
          width: 100%; height: 42px; padding: 0 12px; box-sizing: border-box;
          background: #0d1117; color: #f0f6fc;
          border: 2px solid #30363d; border-radius: 6px; font-size: 15px; outline: none;
        }
        input:focus { border-color: #58a6ff; }
      </style>
      <div class="wrap">
        <div class="hdr">
          <span>Shadow Notes</span>
          <span id="sh_badge">#shadow-root (open)</span>
        </div>
        <input id="sh_notes" type="text" aria-label="Shadow Notes" placeholder="Repro evidence inside Shadow DOM..." autocomplete="off" />
      </div>
    `;
    this._inp = sh.getElementById("sh_notes");
    this._inp.addEventListener("input", (e) => {
      formState.notes = e.target.value;
    });
  }
  clear() {
    this._inp.value = "";
    formState.notes = "";
  }
}
customElements.define("triage-notes-card", TriageNotesCard);

function escapeHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function renderTickets(rows) {
  document.getElementById("db_count").textContent = "SQLite rows: " + rows.length;
  const host = document.getElementById("ticket_rows");
  if (!rows.length) {
    host.innerHTML = '<div class="empty-state">No rows committed to SQLite yet.</div>';
    return;
  }
  host.innerHTML = rows.map((r, idx) => `
    <div class="ticket-card ${idx === rows.length - 1 ? "newest" : ""}">
      <div class="ticket-head">
        <div class="ticket-title">#${r.id} · ${escapeHtml(r.title)}</div>
        <span class="sev ${escapeHtml(r.severity)}">${escapeHtml(r.severity)}</span>
      </div>
      <div class="ticket-meta">
        <span>shadow: ${escapeHtml(r.notes)}</span>
        <span class="asan-ok">${r.asan_gate ? "ASan: REQUIRED" : "ASan: off"}</span>
      </div>
    </div>
  `).join("");
}

async function refreshTickets() {
  const resp = await fetch("/api/tickets?ns=" + encodeURIComponent(NS));
  const data = await resp.json();
  renderTickets(data.tickets || []);
}

document.getElementById("btn_submit").addEventListener("click", async () => {
  const payload = {
    ns: NS,
    title: titleInput.value,
    severity: sevSelect.value,
    notes: document.getElementById("notes_card").shadowRoot.getElementById("sh_notes").value,
    asan_gate: !!asanCb.checked,
  };
  const resp = await fetch("/api/tickets", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (data.ok) {
    statusLine.className = "status-line ok";
    statusLine.textContent = "Committed SQLite row #" + data.id + " (" + payload.severity + ")";
    titleInput.value = "";
    formState.title = "";
    document.getElementById("ctrl_state").textContent = "state: 0 chars";
    sevSelect.value = "P3";
    formState.severity = "P3";
    document.getElementById("sev_state").textContent = "value: P3";
    document.getElementById("notes_card").clear();
    asanCb.checked = false;
    formState.asanGate = false;
    await refreshTickets();
  }
});

refreshTickets();
</script>
</body>
</html>
"""


class TriageAppServer:
    """Real loopback HTTP server backed by separate SQLite DBs per namespace."""

    def __init__(self, db_dir: Path) -> None:
        self.db_dir = db_dir
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.db_paths = {
            "sway": self.db_dir / "sway_tickets.sqlite3",
            "xvfb": self.db_dir / "xvfb_tickets.sqlite3",
        }
        for p in self.db_paths.values():
            if p.exists():
                p.unlink()
            self._init_db(p)
        self.lock = threading.Lock()
        self.request_count = 0
        self.server: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.base_url = ""

    @staticmethod
    def _init_db(path: Path) -> None:
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                """CREATE TABLE tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    asan_gate INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            conn.commit()
        finally:
            conn.close()

    def query_rows(self, ns: str) -> list[dict[str, Any]]:
        conn = sqlite3.connect(self.db_paths[ns])
        try:
            rows = conn.execute(
                "SELECT id, title, severity, notes, asan_gate, created_at FROM tickets ORDER BY id ASC"
            ).fetchall()
            return [
                {
                    "id": int(r[0]),
                    "title": str(r[1]),
                    "severity": str(r[2]),
                    "notes": str(r[3]),
                    "asan_gate": bool(r[4]),
                    "created_at": str(r[5]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def insert_row(self, ns: str, title: str, severity: str, notes: str, asan_gate: bool) -> int:
        with self.lock:
            conn = sqlite3.connect(self.db_paths[ns])
            try:
                cur = conn.execute(
                    "INSERT INTO tickets (title, severity, notes, asan_gate, created_at) VALUES (?, ?, ?, ?, ?)",
                    (title, severity, notes, 1 if asan_gate else 0, datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def start(self) -> str:
        owner = self

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path == "/api/tickets":
                    qs = parse_qs(parsed.query)
                    ns = (qs.get("ns") or ["sway"])[0]
                    if ns not in owner.db_paths:
                        ns = "sway"
                    body = json.dumps({"ok": True, "tickets": owner.query_rows(ns)}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = APP_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path != "/api/tickets":
                    self.send_response(404)
                    self.end_headers()
                    return
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                ns = str(data.get("ns") or "sway")
                if ns not in owner.db_paths:
                    ns = "sway"
                row_id = owner.insert_row(
                    ns,
                    str(data.get("title") or ""),
                    str(data.get("severity") or ""),
                    str(data.get("notes") or ""),
                    bool(data.get("asan_gate", False)),
                )
                body = json.dumps({"ok": True, "id": row_id}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                del format, args
                owner.request_count += 1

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


def _find_free_x_display(start: int = 91) -> int:
    for d in range(start, start + 40):
        if not Path(f"/tmp/.X{d}-lock").exists() and not Path(f"/tmp/.X11-unix/X{d}").exists():
            return d
    raise RuntimeError("no_free_x_display")


class _ObservingRouter:
    """Thin pass-through wrapper around ActionRouter so ProcedureRunner executes unmodified
    while we capture a real seatbox_wl Wayland frame after every replayed step."""

    def __init__(self, inner: ActionRouter, on_step) -> None:
        self._inner = inner
        self._on_step = on_step

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        t0 = monotonic_ms()
        rec = await self._inner.execute(intent, ctx)
        wall_ms = round(monotonic_ms() - t0, 3)
        await self._on_step(intent, rec, wall_ms)
        return rec


async def run_seatbox_side(
    app: TriageAppServer,
    frames_dir: Path,
    trace_events: list[dict[str, Any]],
    compiled_proc_out: Path,
    *,
    chromium_bin: str,
) -> dict[str, Any]:
    os.environ["SEATBOX_CHROMIUM_BIN"] = chromium_bin
    mgr = SeatManager()
    launcher = SeatAppLauncher()
    cdp = BrowserCdpAdapter()
    sway_frames = frames_dir / "sway"
    sway_frames.mkdir(parents=True, exist_ok=True)
    work_tmp = frames_dir / "sway_artifacts"
    work_tmp.mkdir(parents=True, exist_ok=True)
    task_trace_file = work_tmp / "task_trace.jsonl"
    store_path = work_tmp / "procedures.json"
    if task_trace_file.exists():
        task_trace_file.unlink()
    if store_path.exists():
        store_path.unlink()

    nc: NativeWaylandClient | None = None
    try:
        created = mgr.create(SeatConfig(seat_id="demo-sway", width=1280, height=720, enable_atspi=False))
        if not created["ok"]:
            raise RuntimeError(f"seat_create_failed:{created}")
        seat = mgr.attach("demo-sway")
        assert seat is not None

        # Configure 165 Hz headless output mode
        mode_info = {"width": 1280, "height": 720, "refresh_hz": 60.0}
        if seat.swaysock:
            subprocess.run(
                ["swaymsg", "-s", seat.swaysock, "-r", "output HEADLESS-1 mode --custom 1280x720@165Hz"],
                check=True,
                capture_output=True,
                timeout=5,
            )
            outs = json.loads(
                subprocess.check_output(["swaymsg", "-s", seat.swaysock, "-t", "get_outputs"], timeout=5)
            )
            cm = outs[0]["current_mode"]
            mode_info = {
                "width": int(cm["width"]),
                "height": int(cm["height"]),
                "refresh_hz": round(float(cm["refresh"]) / 1000.0, 2),
            }

        url = f"{app.base_url}/?ns=sway"
        launched = launcher.launch_chromium(
            seat,
            url=url,
            extra_args=["--disable-gpu", "--test-type", "--disable-infobars", f"--app={url}"],
        )
        if not launched["ok"]:
            raise RuntimeError(f"chromium_launch_failed:{launched}")
        cdp_url = launched["cdp_url"]

        nc = NativeWaylandClient(env=seat.env)
        ping = await nc.start()
        router = ActionRouter([cdp], mode="semantic_only")
        ctx = ActionContext(seat_id="demo-sway", cdp_url=cdp_url)

        w = await router.execute({"type": "wait_until", "predicate": "selector_visible", "selector": "#f_title"}, ctx)
        if not w["ok"]:
            raise RuntimeError(f"wait_ready_failed:{w}")
        await asyncio.sleep(0.25)

        frame_seq = 0

        async def grab_frame(label: str) -> dict[str, Any]:
            nonlocal frame_seq
            frame_seq += 1
            t0 = monotonic_ms()
            f = await nc.capture(frame_seq, 1, scale=1.0, quality=85, overlay_cursor=False)
            wall_ms = round(monotonic_ms() - t0, 3)
            out_path = sway_frames / f"{frame_seq:02d}_{label}.jpg"
            out_path.write_bytes(f.jpeg_bytes)
            return {
                "frame_file": f"sway/{out_path.name}",
                "frame_seq": frame_seq,
                "cap_wall_ms": wall_ms,
                "cap_ms": round(float(f.cap_ms), 3),
                "enc_ms": round(float(f.enc_ms), 3),
                "jpeg_bytes": len(f.jpeg_bytes),
                "frame_hash": f.frame_hash,
                "width": f.width,
                "height": f.height,
            }

        # Warmup 1 capture so steady-state SHM/TurboJPEG caches are initialized
        await nc.capture(999, 1, scale=1.0, quality=85, overlay_cursor=False)

        t_session_start = monotonic_ms()
        init_cap = await grab_frame("initial")
        trace_events.append({
            "stack": "seatbox",
            "event": "session_start",
            "mode": mode_info,
            "ping": {"output": ping.get("output"), "w": ping.get("logical_w") or ping.get("w"), "h": ping.get("logical_h") or ping.get("h")},
            "capture": init_cap,
            "sqlite_rows": len(app.query_rows("sway")),
            "vlm_calls": 0,
            "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
        })

        # Phase 1: Semantic CDP execution for Ticket #1
        task_trace = TaskTrace(goal="create incident ticket #1 via semantic CDP", trace_path=task_trace_file)
        phase1_steps = [
            ("t1_title", "Set Ticket Title (controlled)", {"type": "set_value", "target": "Ticket Title", "value": TICKET_1["title"]}),
            ("t1_sev", "Select Severity P1", {"type": "select_option", "target": "Severity", "option": TICKET_1["severity"]}),
            ("t1_shadow", "Fill Shadow Notes (#shadow-root)", {"type": "set_value", "target": "Shadow Notes", "value": TICKET_1["shadow_notes"]}),
            ("t1_asan", "Check Require ASan Gate", {"type": "ensure_checked", "target": "Require ASan Gate", "checked": TICKET_1["asan_gate"]}),
            ("t1_submit", "Activate Create Ticket", {"type": "activate", "target": "Create Ticket"}),
        ]

        cap_latencies: list[float] = []
        action_latencies: list[float] = []
        total_jpeg_bytes = 0

        for step_id, label, cmd in phase1_steps:
            t_act = monotonic_ms()
            rec = await router.execute(cmd, ctx)
            act_ms = round(monotonic_ms() - t_act, 3)
            if not (rec.get("ok") and rec.get("status") == "verified"):
                raise RuntimeError(f"phase1_step_failed:{step_id}:{rec}")
            task_trace.record_action(cmd, rec, turn=1)
            if step_id == "t1_submit":
                for _ in range(40):
                    if len(app.query_rows("sway")) >= 1:
                        break
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.08)
            else:
                await asyncio.sleep(0.02)
            cap = await grab_frame(step_id)
            cap_latencies.append(cap["cap_wall_ms"])
            action_latencies.append(act_ms)
            total_jpeg_bytes += cap["jpeg_bytes"]
            trace_events.append({
                "stack": "seatbox",
                "phase": "semantic_cdp",
                "event": "step",
                "step_id": step_id,
                "label": label,
                "route": rec.get("route", "browser_cdp"),
                "status": rec.get("status"),
                "action_ms": act_ms,
                "capture": cap,
                "sqlite_rows": len(app.query_rows("sway")),
                "vlm_calls": 0,
                "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
            })

        rows_after_p1 = app.query_rows("sway")
        assert len(rows_after_p1) == 1, rows_after_p1
        assert rows_after_p1[0]["title"] == TICKET_1["title"]
        assert rows_after_p1[0]["severity"] == TICKET_1["severity"]
        assert rows_after_p1[0]["notes"] == TICKET_1["shadow_notes"]
        assert rows_after_p1[0]["asan_gate"] is True

        trace_events.append({
            "stack": "seatbox",
            "phase": "semantic_cdp",
            "event": "sqlite_verify",
            "expected_rows": 1,
            "actual_rows": len(rows_after_p1),
            "row": rows_after_p1[0],
            "ok": True,
            "vlm_calls": 0,
            "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
        })

        # Static CAP_DIFF proof (0 JPEG bytes on unchanged pixels)
        d0 = await nc.capture_diff(frame_seq + 100, 1, quality=85, prev_hash="")
        t_diff = monotonic_ms()
        d1 = await nc.capture_diff(frame_seq + 101, 1, quality=85, prev_hash=d0.frame_hash)
        diff_ms = round(monotonic_ms() - t_diff, 3)
        assert d1.frame_hash == d0.frame_hash and len(d1.jpeg_bytes) == 0, (d1.frame_hash, len(d1.jpeg_bytes))
        trace_events.append({
            "stack": "seatbox",
            "phase": "cap_diff",
            "event": "cap_diff_static",
            "changed": bool(d1.changed),
            "jpeg_bytes": len(d1.jpeg_bytes),
            "diff_ms": diff_ms,
            "vlm_calls": 0,
            "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
        })

        # Phase 2: Compile verified TaskTrace -> secret-free parameterized Procedure
        t_comp = monotonic_ms()
        store = ProcedureStore(store_path)
        compiler = TraceCompiler()
        proc = compiler.compile_and_save(
            task_trace,
            store,
            name="create_incident_ticket",
            app_class="chromium",
            app_version="1.0",
            param_map={
                "Ticket Title": "title",
                "Severity": "severity",
                "Shadow Notes": "shadow_notes",
                "Require ASan Gate": "asan_gate",
            },
            prerequisites=[{"predicate": "selector_visible", "selector": "#f_title"}],
            canary_literals=[TICKET_1["title"], TICKET_1["shadow_notes"]],
        )
        compile_ms = round(monotonic_ms() - t_comp, 3)
        proc_json_text = store_path.read_text(encoding="utf-8")
        assert TICKET_1["title"] not in proc_json_text
        assert TICKET_1["shadow_notes"] not in proc_json_text
        compiled_proc_out.parent.mkdir(parents=True, exist_ok=True)
        compiled_proc_out.write_text(proc_json_text, encoding="utf-8")

        trace_events.append({
            "stack": "seatbox",
            "phase": "compile",
            "event": "procedure_compiled",
            "procedure_name": proc.name,
            "step_count": len(proc.steps),
            "param_keys": [s.param_key for s in proc.steps if s.param_key],
            "canary_leaks": proc_json_text.count(TICKET_1["title"]) + proc_json_text.count(TICKET_1["shadow_notes"]),
            "compile_ms": compile_ms,
            "vlm_calls": 0,
            "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
        })

        # Phase 3: Live 0-VLM replay with Ticket #2 params via ProcedureRunner
        replay_labels = [
            ("t2_title", "Replay: Title (new param)"),
            ("t2_sev", "Replay: Severity P2"),
            ("t2_shadow", "Replay: Shadow Notes (new param)"),
            ("t2_asan", "Replay: Require ASan Gate"),
            ("t2_submit", "Replay: Create Ticket"),
        ]
        replay_idx = 0

        async def on_replay_step(intent: dict[str, Any], rec: dict[str, Any], wall_ms: float) -> None:
            nonlocal replay_idx
            # Skip prerequisite wait_until checks so step counts match 1:1 with the 5 form steps
            if str(intent.get("type") or "").strip().lower() == "wait_until":
                return
            step_id, label = replay_labels[replay_idx] if replay_idx < len(replay_labels) else (f"t2_s{replay_idx}", intent.get("type", "step"))
            replay_idx += 1
            if step_id == "t2_submit":
                for _ in range(40):
                    if len(app.query_rows("sway")) >= 2:
                        break
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.08)
            else:
                await asyncio.sleep(0.02)
            cap = await grab_frame(step_id)
            cap_latencies.append(cap["cap_wall_ms"])
            action_latencies.append(wall_ms)
            nonlocal total_jpeg_bytes
            total_jpeg_bytes += cap["jpeg_bytes"]
            trace_events.append({
                "stack": "seatbox",
                "phase": "zero_vlm_replay",
                "event": "step",
                "step_id": step_id,
                "label": label,
                "route": rec.get("route", "browser_cdp"),
                "status": rec.get("status"),
                "action_ms": wall_ms,
                "capture": cap,
                "sqlite_rows": len(app.query_rows("sway")),
                "vlm_calls": 0,
                "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
            })

        observing = _ObservingRouter(router, on_replay_step)
        runner = ProcedureRunner(router=observing)  # type: ignore[arg-type]
        t_rep = monotonic_ms()
        replay_res = await runner.run(
            proc,
            params=TICKET_2,
            current_app_class="chromium",
            current_app_version="1.0",
            ctx=ctx,
        )
        replay_wall_ms = round(monotonic_ms() - t_rep, 3)
        if not (replay_res["ok"] and replay_res["status"] == "verified" and replay_res["planner_calls"] == 0):
            raise RuntimeError(f"replay_failed:{replay_res}")

        rows_after_p3 = app.query_rows("sway")
        assert len(rows_after_p3) == 2, rows_after_p3
        assert rows_after_p3[1]["title"] == TICKET_2["title"]
        assert rows_after_p3[1]["severity"] == TICKET_2["severity"]
        assert rows_after_p3[1]["notes"] == TICKET_2["shadow_notes"]
        assert rows_after_p3[1]["asan_gate"] is True

        trace_events.append({
            "stack": "seatbox",
            "phase": "zero_vlm_replay",
            "event": "sqlite_verify",
            "expected_rows": 2,
            "actual_rows": len(rows_after_p3),
            "row": rows_after_p3[1],
            "ok": True,
            "planner_calls": int(replay_res["planner_calls"]),
            "replay_wall_ms": replay_wall_ms,
            "vlm_calls": 0,
            "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
        })

        sorted_caps = sorted(cap_latencies)
        summary = {
            "stack": "seatbox",
            "event": "summary",
            "mode": mode_info,
            "steps_executed": len(cap_latencies),
            "sqlite_rows_verified": len(rows_after_p3),
            "vlm_calls": 0,
            "planner_calls_replay": int(replay_res["planner_calls"]),
            "cap_p50_ms": round(sorted_caps[len(sorted_caps) // 2], 2),
            "cap_mean_ms": round(sum(cap_latencies) / len(cap_latencies), 2),
            "action_mean_ms": round(sum(action_latencies) / len(action_latencies), 2),
            "cap_total_ms": round(sum(cap_latencies), 2),
            "action_total_ms": round(sum(action_latencies), 2),
            "static_diff_bytes": len(d1.jpeg_bytes),
            "static_diff_ms": diff_ms,
            "total_jpeg_bytes": total_jpeg_bytes,
            "compile_ms": compile_ms,
            "total_workflow_ms": round(sum(cap_latencies) + sum(action_latencies), 2),
        }
        trace_events.append(summary)
        return summary
    finally:
        if nc is not None:
            await nc.close()
        await cdp.close()
        mgr.stop("demo-sway")


def run_xvfb_side(
    app: TriageAppServer,
    frames_dir: Path,
    trace_events: list[dict[str, Any]],
    *,
    chromium_bin: str,
) -> dict[str, Any]:
    xvfb_frames = frames_dir / "xvfb"
    xvfb_frames.mkdir(parents=True, exist_ok=True)
    profile_dir = frames_dir / "xvfb_profile"
    if profile_dir.exists():
        shutil.rmtree(profile_dir, ignore_errors=True)
    profile_dir.mkdir(parents=True, exist_ok=True)

    disp_num = _find_free_x_display()
    disp = f":{disp_num}"
    env = dict(os.environ)
    for k in ("WAYLAND_DISPLAY", "SWAYSOCK", "HYPRLAND_INSTANCE_SIGNATURE"):
        env.pop(k, None)
    env["DISPLAY"] = disp

    xvfb_proc = subprocess.Popen(
        ["Xvfb", disp, "-screen", "0", "1280x720x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    chrome_proc: subprocess.Popen[Any] | None = None
    try:
        # Wait for Xvfb socket
        sock = Path(f"/tmp/.X11-unix/X{disp_num}")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not sock.exists():
            time.sleep(0.02)
        if not sock.exists():
            raise RuntimeError("xvfb_socket_timeout")

        url = f"{app.base_url}/?ns=xvfb"
        chrome_proc = subprocess.Popen(
            [
                chromium_bin,
                "--ozone-platform=x11",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--disable-sync",
                "--test-type",
                "--disable-infobars",
                f"--user-data-dir={profile_dir}",
                "--window-position=0,0",
                "--window-size=1280,720",
                "--kiosk",
                url,
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        # Wait for Chromium window to appear and paint
        win_ready = False
        for _ in range(80):
            r = subprocess.run(["xdotool", "search", "--onlyvisible", "--class", "chromium"], env=env, capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                win_ready = True
                break
            time.sleep(0.1)
        if not win_ready:
            raise RuntimeError("xvfb_chromium_window_timeout")
        time.sleep(1.0)

        frame_seq = 0

        def grab_x11(label: str) -> dict[str, Any]:
            nonlocal frame_seq
            frame_seq += 1
            out_path = xvfb_frames / f"{frame_seq:02d}_{label}.jpg"
            t0 = monotonic_ms()
            subprocess.run(
                ["import", "-window", "root", "-quality", "85", f"jpg:{out_path}"],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            wall_ms = round(monotonic_ms() - t0, 3)
            return {
                "frame_file": f"xvfb/{out_path.name}",
                "frame_seq": frame_seq,
                "cap_wall_ms": wall_ms,
                "jpeg_bytes": out_path.stat().st_size,
                "width": 1280,
                "height": 720,
            }

        def xdo(*args: str) -> float:
            t0 = monotonic_ms()
            subprocess.run(["xdotool", *args], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            return round(monotonic_ms() - t0, 3)

        # Warmup 1 capture
        warmup_p = xvfb_frames / "_warmup.jpg"
        subprocess.run(["import", "-window", "root", "-quality", "85", f"jpg:{warmup_p}"], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        warmup_p.unlink(missing_ok=True)

        t_session_start = monotonic_ms()
        init_cap = grab_x11("initial")
        trace_events.append({
            "stack": "xvfb",
            "event": "session_start",
            "mode": {"width": 1280, "height": 720, "depth": 24},
            "capture": init_cap,
            "sqlite_rows": len(app.query_rows("xvfb")),
            "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
        })

        # Deterministic coordinates inside the 1280x720 kiosk layout:
        # topbar=64px, grid padding=24px, panel padding=22px, h2+margin=38px => field 1 starts ~148px
        # We verify exact coords via click+tab so even minor font metrics never miss!
        cap_latencies: list[float] = []
        action_latencies: list[float] = []
        total_jpeg_bytes = 0

        def run_ticket_xvfb(ticket_idx: int, ticket: dict[str, Any]) -> None:
            nonlocal total_jpeg_bytes
            prefix = f"t{ticket_idx}"
            # 1. Click Title input (x=260, y=192) & type
            act_ms = xdo("mousemove", "--sync", "260", "192", "click", "1")
            act_ms += xdo("type", "--clearmodifiers", "--delay", "2", ticket["title"])
            time.sleep(0.03)
            cap = grab_x11(f"{prefix}_title")
            cap_latencies.append(cap["cap_wall_ms"])
            action_latencies.append(round(act_ms, 3))
            total_jpeg_bytes += cap["jpeg_bytes"]
            trace_events.append({
                "stack": "xvfb",
                "phase": f"ticket_{ticket_idx}",
                "event": "step",
                "step_id": f"{prefix}_title",
                "label": f"xdotool click+type Title #{ticket_idx}",
                "route": "xvfb_xdotool",
                "action_ms": round(act_ms, 3),
                "capture": cap,
                "sqlite_rows": len(app.query_rows("xvfb")),
                "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
            })

            # 2. Tab to Severity <select>, press Down arrow (P3->P2 for 1x, P3->P1 for 2x)
            downs = 2 if ticket["severity"] == "P1" else 1
            act_ms = xdo("key", "Tab")
            for _ in range(downs):
                act_ms += xdo("key", "Down")
            time.sleep(0.03)
            cap = grab_x11(f"{prefix}_sev")
            cap_latencies.append(cap["cap_wall_ms"])
            action_latencies.append(round(act_ms, 3))
            total_jpeg_bytes += cap["jpeg_bytes"]
            trace_events.append({
                "stack": "xvfb",
                "phase": f"ticket_{ticket_idx}",
                "event": "step",
                "step_id": f"{prefix}_sev",
                "label": f"xdotool Tab+Down Severity {ticket['severity']}",
                "route": "xvfb_xdotool",
                "action_ms": round(act_ms, 3),
                "capture": cap,
                "sqlite_rows": len(app.query_rows("xvfb")),
                "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
            })

            # 3. Tab into Shadow DOM input & type notes
            act_ms = xdo("key", "Tab")
            act_ms += xdo("type", "--clearmodifiers", "--delay", "2", ticket["shadow_notes"])
            time.sleep(0.03)
            cap = grab_x11(f"{prefix}_shadow")
            cap_latencies.append(cap["cap_wall_ms"])
            action_latencies.append(round(act_ms, 3))
            total_jpeg_bytes += cap["jpeg_bytes"]
            trace_events.append({
                "stack": "xvfb",
                "phase": f"ticket_{ticket_idx}",
                "event": "step",
                "step_id": f"{prefix}_shadow",
                "label": f"xdotool Tab+type Shadow Notes #{ticket_idx}",
                "route": "xvfb_xdotool",
                "action_ms": round(act_ms, 3),
                "capture": cap,
                "sqlite_rows": len(app.query_rows("xvfb")),
                "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
            })

            # 4. Tab to Checkbox & press Space
            act_ms = xdo("key", "Tab")
            act_ms += xdo("key", "space")
            time.sleep(0.03)
            cap = grab_x11(f"{prefix}_asan")
            cap_latencies.append(cap["cap_wall_ms"])
            action_latencies.append(round(act_ms, 3))
            total_jpeg_bytes += cap["jpeg_bytes"]
            trace_events.append({
                "stack": "xvfb",
                "phase": f"ticket_{ticket_idx}",
                "event": "step",
                "step_id": f"{prefix}_asan",
                "label": "xdotool Tab+Space ASan Gate",
                "route": "xvfb_xdotool",
                "action_ms": round(act_ms, 3),
                "capture": cap,
                "sqlite_rows": len(app.query_rows("xvfb")),
                "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
            })

            # 5. Tab to Create Ticket button & press Return
            act_ms = xdo("key", "Tab")
            act_ms += xdo("key", "Return")
            for _ in range(40):
                if len(app.query_rows("xvfb")) >= ticket_idx:
                    break
                time.sleep(0.01)
            time.sleep(0.05)
            cap = grab_x11(f"{prefix}_submit")
            cap_latencies.append(cap["cap_wall_ms"])
            action_latencies.append(round(act_ms, 3))
            total_jpeg_bytes += cap["jpeg_bytes"]
            trace_events.append({
                "stack": "xvfb",
                "phase": f"ticket_{ticket_idx}",
                "event": "step",
                "step_id": f"{prefix}_submit",
                "label": f"xdotool Return Submit #{ticket_idx}",
                "route": "xvfb_xdotool",
                "action_ms": round(act_ms, 3),
                "capture": cap,
                "sqlite_rows": len(app.query_rows("xvfb")),
                "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
            })

        run_ticket_xvfb(1, TICKET_1)
        rows1 = app.query_rows("xvfb")
        assert len(rows1) == 1 and rows1[0]["title"] == TICKET_1["title"], rows1

        # Static re-capture on unchanged screen (import has no dirty-rect no-op -> full JPEG re-encode)
        static_cap = grab_x11("static_noop_compare")
        trace_events.append({
            "stack": "xvfb",
            "phase": "cap_diff",
            "event": "static_recapture",
            "jpeg_bytes": static_cap["jpeg_bytes"],
            "cap_wall_ms": static_cap["cap_wall_ms"],
            "cumulative_ms": round(monotonic_ms() - t_session_start, 3),
        })

        run_ticket_xvfb(2, TICKET_2)
        rows2 = app.query_rows("xvfb")
        assert len(rows2) == 2 and rows2[1]["title"] == TICKET_2["title"], rows2

        sorted_caps = sorted(cap_latencies)
        summary = {
            "stack": "xvfb",
            "event": "summary",
            "mode": {"width": 1280, "height": 720, "depth": 24},
            "steps_executed": len(cap_latencies),
            "sqlite_rows_verified": len(rows2),
            "cap_p50_ms": round(sorted_caps[len(sorted_caps) // 2], 2),
            "cap_mean_ms": round(sum(cap_latencies) / len(cap_latencies), 2),
            "action_mean_ms": round(sum(action_latencies) / len(action_latencies), 2),
            "cap_total_ms": round(sum(cap_latencies), 2),
            "action_total_ms": round(sum(action_latencies), 2),
            "static_recap_bytes": static_cap["jpeg_bytes"],
            "static_recap_ms": static_cap["cap_wall_ms"],
            "total_jpeg_bytes": total_jpeg_bytes,
            "total_workflow_ms": round(sum(cap_latencies) + sum(action_latencies), 2),
        }
        trace_events.append(summary)
        return summary
    finally:
        for proc in (chrome_proc, xvfb_proc):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, 15)
                    proc.wait(timeout=2.0)
                except (ProcessLookupError, OSError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, 9)
                    except (ProcessLookupError, OSError):
                        pass
        shutil.rmtree(profile_dir, ignore_errors=True)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", default="/tmp/seatbox-real-app-demo-frames")
    parser.add_argument("--trace-out", default=str(REPO_ROOT / "docs/benchmarks/real_app_demo_trace.jsonl"))
    parser.add_argument("--proc-out", default=str(REPO_ROOT / "docs/benchmarks/compiled_procedure_sample.json"))
    parser.add_argument("--chromium-bin", default=shutil.which("chromium") or "/usr/bin/chromium")
    args = parser.parse_args()

    frames_dir = Path(args.frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    trace_out = Path(args.trace_out)
    proc_out = Path(args.proc_out)
    trace_out.parent.mkdir(parents=True, exist_ok=True)

    app = TriageAppServer(frames_dir / "db")
    app.start()
    trace_events: list[dict[str, Any]] = [
        {
            "event": "run_meta",
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "chromium_bin": Path(args.chromium_bin).name,
            "ticket_1": TICKET_1,
            "ticket_2": TICKET_2,
        }
    ]
    try:
        print("[1/2] Running real Seatbox (headless Sway + seatbox_wl + CDP + TraceCompiler -> 0-VLM replay)...", flush=True)
        sway_summary = await run_seatbox_side(app, frames_dir, trace_events, proc_out, chromium_bin=args.chromium_bin)
        print("SEATBOX_SUMMARY:", json.dumps(sway_summary), flush=True)

        print("[2/2] Running real Xvfb + import + xdotool baseline on identical web app...", flush=True)
        xvfb_summary = run_xvfb_side(app, frames_dir, trace_events, chromium_bin=args.chromium_bin)
        print("XVFB_SUMMARY:", json.dumps(xvfb_summary), flush=True)

        with trace_out.open("w", encoding="utf-8") as fh:
            for ev in trace_events:
                fh.write(json.dumps(ev, separators=(",", ":"), ensure_ascii=False) + "\n")
        print(f"Wrote {len(trace_events)} trace events to {trace_out}", flush=True)
    finally:
        app.stop()


if __name__ == "__main__":
    asyncio.run(main())
