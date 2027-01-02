"""Standalone SkyBench runner executing Seatbox's general desktop agent in an isolated Sway seat.

Plugs directly into `skybench.py run --cmd`:
    python3 skybench.py run --challenge job-application --seed 101 --no-open \
      --agent seatbox --agent-version 0.7.0 --model gemini-2.5-flash \
      --where cloud --billing api --helped 0 \
      --cmd "python3 /path/to/benchmarks/skybench_runner.py --prompt {prompt} --url {url} --model {model} --steps {steps}"

Note: `skybench.py` waits up to 60s for the page at `{url}` to load before invoking `--cmd`,
so for headless `--no-open` runs use `--url` directly or run via `--batch` (which launches a
fresh isolated Sway seat + Chromium on `{url}` and passes the live URL to `skybench.py` or runs
directly against `skybench.py`'s embedded server).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from seatbox.chunk_planner import ChunkPlanner
from seatbox.native_client import NativeWaylandClient, find_wl_binary
from seatbox.safety_guard import ActionSafetyGuard
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher

DEFAULT_PLANNER_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Seatbox desktop agent against a SkyBench URL in an isolated Sway seat.")
    p.add_argument("--prompt", required=True, help="Exact SkyBench challenge instruction.")
    p.add_argument("--url", required=True, help="Local SkyBench challenge URL.")
    p.add_argument("--model", default="gemini-2.5-flash", help="Planner vision model name.")
    p.add_argument("--planner-url", default=DEFAULT_PLANNER_URL, help="OpenAI-compatible chat completions base URL.")
    p.add_argument("--planner-key-env", default="GOOGLE_API_KEY", help="Env var holding the planner API key.")
    p.add_argument("--pointing-url", default="", help="Optional local VLM pointing server URL.")
    p.add_argument("--steps", type=int, default=40, help="Maximum planner rounds (matches SkyBench max_steps).")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--wait-load-s", type=float, default=2.0, help="Wait after launching Chromium before first capture.")
    p.add_argument("--use-gpu", action="store_true", help="Enable DRM render node for Chromium.")
    p.add_argument("--summary-out", type=Path, default=None, help="Optional JSON output path for run telemetry.")
    p.add_argument("--trace-out", type=Path, default=None, help="Optional JSONL trace output path.")
    p.add_argument("--request-timeout-s", type=float, default=90.0)
    return p


async def run_seatbox_on_url(args: argparse.Namespace) -> dict[str, Any]:
    api_key = os.environ.get(args.planner_key_env, "") if args.planner_key_env else ""
    if not api_key and not args.planner_url.startswith(("http://127.0.0.1", "http://localhost")):
        raise RuntimeError(f"Missing API key in env var {args.planner_key_env!r}")

    wl_bin, _wl_src = find_wl_binary()
    if not wl_bin.exists():
        raise RuntimeError(f"seatbox_wl binary not found ({wl_bin}); build native/ first")

    trace_fp = None
    if args.trace_out is not None:
        args.trace_out.parent.mkdir(parents=True, exist_ok=True)
        trace_fp = args.trace_out.open("w", encoding="utf-8")

    def _trace(payload: dict[str, Any]) -> None:
        if trace_fp is not None:
            clean: dict[str, Any] = {"ts": round(time.time(), 3)}
            for k, v in payload.items():
                clean[k] = f"<bytes:{len(v)}>" if isinstance(v, (bytes, bytearray)) else v
            trace_fp.write(json.dumps(clean, default=str) + "\n")
            trace_fp.flush()

    manager = SeatManager()
    client: NativeWaylandClient | None = None
    seat = None
    t0 = time.monotonic()
    summary: dict[str, Any] = {
        "ok": False,
        "status": "error",
        "model": args.model,
        "planner_url": args.planner_url,
        "url_host": args.url.split("/", 3)[2] if "://" in args.url else "",
    }
    try:
        seat = manager.create(
            SeatConfig(width=args.width, height=args.height, enable_atspi=False, use_gpu=bool(args.use_gpu))
        )["handle"]
        seat.env.update(HOME=str(seat.runtime_dir), XDG_CONFIG_HOME=str(seat.runtime_dir / "config"))
        boot = SeatAppLauncher().launch_chromium(
            seat,
            url=args.url,
            extra_args=[
                "--start-fullscreen",
                "--no-proxy-server",
                "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                "--test-type",
            ],
        )
        if not boot.get("ok"):
            raise RuntimeError(f"chromium_launch_failed:{boot.get('error', 'unknown')}")

        client = NativeWaylandClient(wl_bin, env=seat.env)
        started = await client.start()
        if not started.get("ok"):
            raise RuntimeError(f"wayland_client_failed:{started.get('error', 'unknown')}")

        await asyncio.sleep(max(0.5, float(args.wait_load_s)))

        planner = ChunkPlanner(
            client,
            safety=ActionSafetyGuard(review_mode="block"),
            planner_url=args.planner_url,
            planner_api_key=api_key,
            planner_model=args.model,
            planner_cli="off",
            pointing_url=args.pointing_url or None,
            profile="desktop",
            prompt_profile="desktop",
            ephemeral=True,
            use_fast_ocr=True,
            guard_session_chrome=False,
            request_timeout_s=float(args.request_timeout_s),
            trace_fn=_trace,
        )
        try:
            result = await planner.execute(args.prompt, mode="live", max_rounds=max(1, int(args.steps)))
        finally:
            await planner.aclose()

        summary.update(
            ok=bool(result.ok),
            status=str(result.status),
            error=str(result.error or ""),
            reply=str(result.reply or ""),
            planner_calls=int(result.planner_calls),
            clicks_executed=int(result.clicks_executed),
            fast_ocr_hits=int(result.fast_ocr_hits),
            vlm_calls=int(result.vlm_calls),
            prompt_tokens=int(result.prompt_tokens),
            cached_prompt_tokens=int(result.cached_prompt_tokens),
            total_ms=round(float(result.total_ms), 2),
        )
    finally:
        summary["elapsed_s"] = round(time.monotonic() - t0, 2)
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass
        if seat is not None:
            try:
                manager.stop(seat.seat_id)
            except Exception:
                pass
        if trace_fp is not None:
            trace_fp.close()
        if args.summary_out is not None:
            args.summary_out.parent.mkdir(parents=True, exist_ok=True)
            args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = asyncio.run(run_seatbox_on_url(args))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr, flush=True)
        return 1
    print(json.dumps(summary), flush=True)
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
