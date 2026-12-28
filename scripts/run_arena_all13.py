#!/usr/bin/env python3
"""Run unmodified English Arena ladders in separate headless Sway seats.

Playwright only prepares the public guide and watches for the terminal export.
The planner receives the official prompt, Wayland pixels and isolated audio.
Use scripts/arena_proof.py to verify the downloaded results offline.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import http.server
import json
import os
import shutil
import subprocess
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from playwright.async_api import async_playwright

from skydive.audio_stream import SeatAudioTranscriber
from skydive.chunk_planner import ChunkPlanner
from skydive.native_client import NativeWaylandClient, find_wl_binary
from skydive.seat import SeatConfig, SeatManager
from skydive.seat_apps import SeatAppLauncher
from skydive.timing import monotonic_ms

if __package__:
    from .arena_proof import TASKS, atomic, check_export, digest, summarize, verify_task
else:
    from arena_proof import TASKS, atomic, check_export, digest, summarize, verify_task

PROJECT = Path(__file__).resolve().parents[1]


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class Evidence:
    def __init__(self, folder: Path):
        self.folder = folder
        self.started = monotonic_ms()
        self.out = (folder / "events.jsonl").open("x")
        self.plans = []
        self.models = Counter()
        self.errors = Counter()
        self.requests = self.reused = self.frames = 0

    def __call__(self, event):
        row = {**event, "at_ms": round(event.get("at_ms", monotonic_ms()) - self.started, 2)}
        if row["event"] == "observation":
            self.frames += 1
            for key in ("jpeg", "strip"):
                data = row.pop(key, None)
                if data:
                    name = f"{self.frames:04d}-{key}.jpg"
                    (self.folder / name).write_bytes(data)
                    row[key] = name
        if row["event"] == "plan" and row["ok"]:
            self.plans.append(row["latency_ms"])
        if row["event"] == "request":
            self.requests += 1
            self.reused += int(row.get("connection_reused", False))
            self.models[row.get("model") or "unreported"] += 1
        if row["event"] == "failure":
            self.errors[row["reason"]] += 1
        self.out.write(json.dumps(row, allow_nan=False) + "\n")
        if row["event"] != "input":
            self.out.flush()


class RecordedSeat(NativeWaylandClient):
    def __init__(self, env, trace):
        super().__init__(env=env)
        self.trace = trace
        self.xy = None

    async def move_abs(self, x, y):
        await super().move_abs(x, y)
        self.xy = [x, y]
        self.trace(dict(event="input", kind="move", xy=self.xy))

    async def button(self, name, down):
        await super().button(name, down)
        self.trace(dict(event="input", kind="button", name=name, down=down, xy=self.xy))

    async def key(self, evdev_code, down):
        await super().key(evdev_code, down)
        self.trace(dict(event="input", kind="key", code=evdev_code, down=down))

    async def scroll(self, dx, dy):
        await super().scroll(dx, dy)
        self.trace(dict(event="input", kind="scroll", dx=dx, dy=dy))


async def prepare(page, audio, url, standalone, folder):
    # Probe only silence on about:blank, before loading the benchmark.
    await page.goto("about:blank")
    await page.evaluate("""() => {
        const ctx = window.testAudio = new AudioContext();
        const n = ctx.createConstantSource(); n.offset.value = 0;
        n.connect(ctx.destination); n.start(); return ctx.resume();
    }""")
    for _ in range(24):
        await asyncio.sleep(.12)
        proof = audio.graph.check(audio.sink_name)
        if proof["streams"] and audio.samples_captured:
            break
    else:
        raise RuntimeError("silent_playback_probe_failed")
    await page.goto(url, wait_until="domcontentloaded")
    await page.locator("#agentGuide").click(timeout=12000)
    prompt = await page.locator("#prompt").input_value(timeout=5000)
    if not prompt or len(prompt) > 5000:
        raise RuntimeError("unexpected_prompt")
    (folder / "prompt.txt").write_text(prompt)
    if standalone:
        await page.locator("#guideClose").click()
    else:
        await page.locator("#copy").click()
        await asyncio.sleep(.55)
        if await page.locator("#close").is_visible():
            await page.locator("#close").click()
        await page.get_by_text("AI Agent", exact=False).first.wait_for(state="visible", timeout=5000)
    await asyncio.sleep(.6)
    return prompt, proof


async def export(page, standalone, folder):
    path = folder / "official.json"
    if standalone:
        # The standalone player persists the completed report instead of
        # offering the other tasks' download. Only after the agent has stopped.
        records = await page.evaluate("() => localStorage.getItem('livecua.arena.A1.runs.v1.1')")
        atomic(path, json.loads(records)[-1])
    else:
        async with page.expect_download(timeout=10000) as dl:
            await page.locator("section.result #download").click(timeout=5000)
        await (await dl.value).save_as(path)
    return json.loads(path.read_text())


async def play(planner, prompt, trace):
    while True:
        result = await planner.execute(prompt, max_rounds=36)
        if result.status in ("aborted", "user_takeover", "blocked_safety"):
            raise RuntimeError("agent_" + result.status)
        if not result.ok:
            reason = result.error.split(":", 2)[0]
            if "HTTPStatusError" in result.error:
                reason = "http_" + result.error.rsplit(":", 1)[-1]
            trace(dict(event="failure", reason=reason))
            if reason in ("http_401", "http_403"):
                raise RuntimeError("planner_authentication")
            await asyncio.sleep(5 if reason == "http_429" else 1)
        else:
            await asyncio.sleep(.25)


async def compete(page, client, planner, prompt, trace, standalone, audio, timeout):
    # No browser state reaches play(). Only the official terminal UI ends a run.
    selector = "#results.show" if standalone else "section.result #download"
    terminal = asyncio.create_task(page.locator(selector).wait_for(state="visible", timeout=0))
    agent = asyncio.create_task(play(planner, prompt, trace))
    start = time.monotonic()
    try:
        while time.monotonic() - start < timeout:
            done, _ = await asyncio.wait([agent, terminal], timeout=3, return_when=asyncio.FIRST_COMPLETED)
            if agent in done:
                await agent
            if terminal in done:
                await terminal
                return True
            audio.graph.check(audio.sink_name)
            if audio._proc.poll() is not None:
                raise RuntimeError("recorder_exited")
        return False
    finally:
        planner.abort()
        for job in (terminal, agent):
            job.cancel()
        await asyncio.gather(terminal, agent, return_exceptions=True)
        with contextlib.suppress(Exception):
            await client.release_all()


async def run_one(args, port, code):
    folder = args.out_dir / code
    folder.mkdir()
    trace = Evidence(folder)
    row = dict(code=code, task=TASKS[code], status="failed", score=None, complete=False,
               manifest=digest(args.out_dir / "manifest.json"), started=datetime.now(UTC).isoformat())
    manager = SeatManager()
    client = audio = None
    started = time.monotonic()
    stage = "seat"
    try:
        seat = manager.create(SeatConfig(width=args.width, height=args.height, enable_atspi=False))["handle"]
        stage = "audio"
        audio = SeatAudioTranscriber(seat.seat_id, partial_interval_s=.65)
        status = audio.start()
        if not status["ok"]:
            raise RuntimeError(status["error"].split(":")[0])
        seat.env.update(audio.env_overrides)
        seat.env.update(HOME=str(seat.runtime_dir), XDG_CONFIG_HOME=str(seat.runtime_dir / "config"))
        stage = "browser"
        boot = SeatAppLauncher().launch_chromium(seat, extra_args=[
            "--autoplay-policy=no-user-gesture-required", "--start-fullscreen", "--use-angle=swiftshader",
            "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--test-type",
        ])
        if not boot["ok"]:
            raise RuntimeError("no_chromium")
        client = RecordedSeat(seat.env, trace)
        if not (await client.start()).get("ok"):
            raise RuntimeError("no_wayland")
        standalone = code == "A1"
        url = f"http://127.0.0.1:{port}/" + (
            "cups.html?lang=en&role=agent" if standalone else f"index.html?lang=en#{TASKS[code]}"
        )
        stage = "prepare"
        async with async_playwright() as pw:
            br = await pw.chromium.connect_over_cdp(boot["cdp_url"])
            page = br.contexts[0].pages[0]
            prompt, row["audio"] = await prepare(page, audio, url, standalone, folder)
            await client.move_abs(5, args.height // 2)
            await asyncio.sleep(.3)
            initial = await client.capture(888800, 1, scale=1, quality=88, overlay_cursor=False)
            (folder / "initial.jpg").write_bytes(initial.jpeg_bytes)
            stage = "play"
            async with ChunkPlanner(
                client, planner_url=args.planner_url, planner_cli="off", planner_model=args.planner_model,
                planner_fallback_models=args.planner_fallbacks,
                planner_api_key=os.environ.get(args.planner_key_env, "") if args.planner_key_env else "",
                pointing_url=args.pointing_url, context_digest_fn=None, takeover_policy="off",
                privacy_masking=False, enable_visual_stream=True, audio_source=audio, realtime=True,
                trace_fn=trace, stream_http=args.stream, max_in_prefix_images=2, max_prefix_turns=6,
            ) as planner:
                print(f"{code} playing, seat ready in {time.monotonic()-started:.1f}s", flush=True)
                finished = await compete(page, client, planner, prompt, trace, standalone, audio, args.task_timeout)
            stage = "export"
            await page.screenshot(path=str(folder / "final.jpg"), type="jpeg", quality=90)
            if finished:
                row.update(check_export(code, await export(page, standalone, folder)))
                row["status"] = "scored"
            else:
                row["status"] = "timeout"
            await br.close()
    except Exception as exc:
        row["failure_stage"] = stage
        row["error"] = type(exc).__name__
        import traceback
        print(code, stage, type(exc).__name__, traceback.extract_tb(exc.__traceback__)[-1].lineno,
              str(exc).splitlines()[0][:110] if isinstance(exc, (ValueError, RuntimeError)) else "", flush=True)
    finally:
        if client:
            with contextlib.suppress(Exception):
                await client.close()
        manager.stop_all()
        if audio:
            row.update(utterances=audio.utterances_transcribed, dropped=audio.dropped_utterances,
                       decode_errors=audio.decode_errors, samples=audio.samples_captured,
                       dsp_events=len(audio.dsp.since()) if audio.dsp else 0)
            audio.close()
        trace.out.close()
    row.update(elapsed_s=round(time.monotonic() - started, 2), plan_ms=trace.plans, requests=trace.requests,
               connections_reused=trace.reused, models=dict(trace.models), errors=dict(trace.errors),
               hashes={p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()})
    atomic(folder / "result.json", row)
    print(f"{code} {row['status']} score={row['score']} complete={row['complete']} "
          f"rounds={row.get('rounds')} elapsed={row['elapsed_s']}s calls={row['requests']} errs={row['errors']}", flush=True)
    return row


def revision(where):
    return subprocess.check_output(["git", "-C", str(where), "rev-parse", "HEAD"], text=True).strip()


def initialize(args):
    folder, arena = args.out_dir, args.arena_dir
    folder.mkdir(parents=True, exist_ok=True)
    scripts = [Path(__file__), Path(__file__).with_name("arena_proof.py")]
    sources = [*sorted((PROJECT / "skydive").rglob("*.py")), *scripts]
    sources = {str(p.relative_to(PROJECT)): digest(p) for p in sources}
    manifest = dict(tasks=args.tasks, agent_commit=revision(PROJECT), code=sources,
                    native_sha256=digest(find_wl_binary()[0]), arena_commit=revision(arena),
                    arena_tree={str(p.relative_to(arena)): digest(p) for p in sorted(arena.rglob("*")) if p.is_file()},
                    reference_sha256=digest(arena / "README.md"), width=args.width, height=args.height,
                    chromium=subprocess.check_output([args.chromium, "--version"], text=True).strip(),
                    timeout=args.task_timeout, model=args.planner_model,
                    fallback_models=list(args.planner_fallbacks), stream=args.stream,
                    planner_host=urlsplit(args.planner_url).hostname)
    target = folder / "manifest.json"
    if target.exists():
        if not args.resume or json.loads(target.read_text()) != manifest:
            raise ValueError("Use a fresh output directory or --resume with identical code and settings")
    else:
        if any(folder.iterdir()):
            raise ValueError("Output directory not empty")
        shutil.copyfile(arena / "README.md", folder / "reference.md")
        atomic(target, manifest)


async def main_async(args):
    os.environ["SKYDIVE_CHROMIUM_BIN"] = args.chromium
    initialize(args)
    handler = functools.partial(Quiet, directory=str(args.arena_dir))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for code in args.tasks:
                if (args.out_dir / code / "result.json").is_file():
                    verify_task(args.out_dir, code)
                    continue
                if (args.out_dir / code).exists():
                    raise RuntimeError(f"Preserve incomplete {code} before resuming")
                row = await run_one(args, server.server_address[1], code)
                atomic(args.out_dir / "summary.json", summarize(args.out_dir))
                if row.get("failure_stage") in ("seat", "audio", "browser", "prepare"):
                    break
        finally:
            server.shutdown()
            thread.join(2)
    summary = summarize(args.out_dir)
    atomic(args.out_dir / "summary.json", summary)
    print({k: v for k, v in summary.items() if k != "tasks"})
    return int(bool(summary["missing"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arena-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma-separated IDs or task names")
    ap.add_argument("--planner-url", required=True, help="OpenAI-compatible vision API")
    ap.add_argument("--planner-model", required=True)
    ap.add_argument("--planner-fallbacks", default="", help="comma-separated fallback vision models on 429/502")
    ap.add_argument("--planner-key-env", default="SKYDIVE_API_KEY")
    ap.add_argument("--pointing-url", default="http://127.0.0.1:11480")
    ap.add_argument("--chromium", default=shutil.which("chromium"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--task-timeout", type=int, default=1200)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.planner_fallbacks = [m.strip() for m in args.planner_fallbacks.split(",") if m.strip()]
    names = {v: k for k, v in TASKS.items()}
    args.tasks = [names.get(x.strip().lower(), x.strip().upper()) for x in args.tasks.split(",")]
    if len(set(args.tasks)) != len(args.tasks) or not all(c in TASKS for c in args.tasks):
        ap.error("unknown or duplicate task")
    if args.task_timeout <= 0 or not args.planner_url or not args.planner_model:
        ap.error("provide a positive deadline and explicit HTTP vision backend")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
