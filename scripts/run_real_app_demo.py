#!/usr/bin/env python3
"""Record a native file chooser, GTK manifest reader and local Chromium handoff on private Sway."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPS = ROOT / "scripts/demo"
sys.path.insert(0, str(ROOT))

from seatbox.compiler import TraceCompiler
from seatbox.policy import SecurityPolicy
from seatbox.privacy_mask import outbound_jpeg
from seatbox.runtime import build_runtime
from seatbox.seat import SeatConfig, SeatManager

REFERENCE = "NW-8419"


@contextmanager
def carrier(database: Path):
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE collections (reference TEXT PRIMARY KEY)")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write((APPS / "carrier.html").read_bytes())

        def do_POST(self):
            if self.path != "/collect" or int(self.headers.get("Content-Length", "0")) != len(REFERENCE):
                self.send_error(400)
                return
            ref = self.rfile.read(len(REFERENCE)).decode("ascii")
            if ref != REFERENCE:
                self.send_error(422)
                return
            with closing(sqlite3.connect(database)) as db:
                db.execute("INSERT INTO collections VALUES (?)", (ref,))
                db.commit()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(ref.encode("ascii"))

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join(timeout=3)


async def record(rt, frames: Path, url: str, database: Path) -> list[dict]:
    seat = rt.seat
    events = []
    start = time.monotonic()

    def log(kind, **data):
        events.append({"kind": kind, "ms": round((time.monotonic() - start) * 1000, 1), "data": data})

    async def capture(name):
        await asyncio.sleep(0.25)
        frame = await rt.client.capture(rt.fence.next_frame_id(), rt.fence.generation,
                                        scale=1, quality=95, overlay_cursor=False)
        pixels, _ = outbound_jpeg(rt, frame)
        (frames / f"{name}.jpg").write_bytes(pixels)
        log("capture", name=name, sha256=hashlib.sha256(pixels).hexdigest(), width=frame.width, height=frame.height)
        print(f"Captured {name}", flush=True)

    async def action(kind, **fields):
        cmd = {"type": kind, **fields}
        batch = await rt.executor.execute_batch([cmd])
        if not batch["ok"]:
            raise RuntimeError(f"{kind} failed: {batch.get('error')}")
        res = batch["results"][0]
        # The port is ephemeral. Keep the local app's name in the public trace.
        if "url" in cmd:
            cmd["url"] = "<local carrier>"
        log("action", cmd=cmd, result={k: res[k] for k in ("ok", "route", "status", "verified") if k in res})
        return res

    async def wait_for_native(name):
        for _ in range(100):
            snap = rt.ax.snapshot_atspi(app_filter="dispatch", disable_diff=True)
            if name in snap["text"]:
                return
            await asyncio.sleep(0.05)
        raise RuntimeError(f"GTK never exposed {name!r}: {snap.get('error', snap.get('mode'))}")

    await rt.client.start()
    proc = subprocess.Popen(
        [sys.executable, str(APPS / "manifest.py"), str(database.parent / "inbox")],
        env={**seat.env, "HOME": str(database.parent)}, start_new_session=True,
    )
    seat.track_process(proc)
    await wait_for_native("Open manifest")
    await action("launch", app="chromium", url=url)
    await action("wait_until", predicate="selector_visible", selector="#reference", timeout_ms=5000)
    await capture("desk")
    await action("activate", app="Dispatch", target="Open manifest")
    await wait_for_native("Cancel")
    await capture("chooser")
    await action("hotkey", keys=["ctrl", "l"])
    await asyncio.sleep(0.1)
    await action("text", text="manifest.csv", instant_paste=False)
    await capture("file")
    await action("press", key="enter")
    await wait_for_native("Change manifest")
    result = await action("read_value", app="Dispatch", target="Shipment reference")
    reference = result["evidence"]["value"]
    if reference != REFERENCE or result["route"] != "atspi_direct":
        raise RuntimeError("Native field readback did not match the manifest")
    log("readback", reference=reference)
    await capture("loaded")
    await action("set_value", selector="#reference", value=reference)
    await capture("filled")
    await action("activate", selector="#confirm", expect_predicate="dom_url_matches",
                 pattern="/collected$", timeout_ms=3000)
    with closing(sqlite3.connect(database)) as db:
        rows = db.execute("SELECT reference FROM collections").fetchall()
    if rows != [(reference,)]:
        raise RuntimeError("Collection was not recorded exactly once")
    log("sqlite", rows=len(rows), reference=rows[0][0])
    await capture("receipt")
    return events


async def run(output: Path, frames: Path, workspace: Path) -> None:
    frames.mkdir(parents=True, exist_ok=True)
    (workspace / "inbox").mkdir()
    (workspace / "inbox/manifest.csv").write_text(
        f"reference,destination,service,weight\n{REFERENCE},North Pier,Standard freight,3.4 kg\n", encoding="utf-8",
    )
    database = workspace / "carrier.db"
    manager = SeatManager()
    os.environ.setdefault("WLR_RENDERER", "pixman")
    created = manager.create(SeatConfig(width=1344, height=756))
    if not created.get("ok"):
        raise RuntimeError(created["error"])
    seat = created["handle"]
    seat.env.update(XDG_DATA_HOME=str(workspace / "data"),
                    XDG_CONFIG_HOME=str(workspace / "config"), XDG_CACHE_HOME=str(workspace / "cache"),
                    GSETTINGS_BACKEND="memory", LC_ALL="C.UTF-8")
    policy = SecurityPolicy(allow_seat_browser=True, allowed_domains=("127.0.0.1",))
    rt = build_runtime(seat=seat, policy=policy)
    try:
        with carrier(database) as url:
            events = await record(rt, frames, url, database)
    finally:
        try:
            await rt.close()
        finally:
            manager.stop_all()
    actions = [e for e in events if e["kind"] == "action"]
    proc = TraceCompiler().compile(actions[-2:], name="collect_parcel", app_class="chromium",
                                   app_version="1", param_map={"#reference": "reference"}, canary_literals=[REFERENCE])
    evidence = output / "benchmarks"
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "compiled_procedure_sample.json").write_text(
        json.dumps({proc.name: asdict(proc)}, indent=2) + "\n", encoding="utf-8",
    )
    (evidence / "real_app_demo_trace.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8",
    )
    from render_real_app_demo import render
    render(output, frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--frames-dir", type=Path, help="Optionally keep the six original JPEG captures")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="seatbox-demo-") as tmp:
        workspace = Path(tmp)
        asyncio.run(run(args.output_dir, args.frames_dir or workspace / "frames", workspace))


if __name__ == "__main__":
    main()
