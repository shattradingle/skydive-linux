"""Reproducible job & latency benchmark manifest runner for Skydive-Linux."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skydive.job_suite import run_headless_job_suite
from skydive.native_client import NativeWaylandClient
from skydive.timing import FrameSubmissionFence, monotonic_ms

SUPPORTED_MIXES = ("baseline6",)


def _git_rev() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            cwd=Path(__file__).resolve().parent,
        )
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _p95(samples: list[float]) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return float(ordered[idx])


async def _measure_live_capture(samples: int) -> dict[str, Any]:
    if samples <= 0 or not os.environ.get("WAYLAND_DISPLAY"):
        return {
            "available": False,
            "samples": 0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "avg_image_bytes": 0,
            "total_image_bytes": 0,
            "compositor": "none",
            "output": "",
        }
    client = NativeWaylandClient()
    fence = FrameSubmissionFence()
    try:
        info = await client.start()
        times: list[float] = []
        byte_sizes: list[int] = []
        # 1 warmup frame for SHM allocation, then `samples` measured frames
        for i in range(samples + 1):
            t0 = monotonic_ms()
            frame = await client.capture(
                fence.next_frame_id(),
                fence.generation,
                scale=0.6667,
                quality=82,
                overlay_cursor=False,
            )
            dt = monotonic_ms() - t0
            if i > 0:
                times.append(dt)
                byte_sizes.append(len(frame.jpeg_bytes))
        compositor = "hyprland" if client.hypr.available else "wayland"
        return {
            "available": True,
            "samples": len(times),
            "p50_ms": round(statistics.median(times), 2),
            "p95_ms": round(_p95(times), 2),
            "avg_image_bytes": round(sum(byte_sizes) / max(1, len(byte_sizes))),
            "total_image_bytes": sum(byte_sizes),
            "compositor": compositor,
            "output": str(info.get("output") or ""),
            "display": [int(info.get("w") or 0), int(info.get("h") or 0)],
        }
    finally:
        await client.close()


async def run_benchmark(*, mix: str, seed: int = 42, latency_samples: int = 100, skip_live_latency: bool = False) -> dict[str, Any]:
    if mix not in SUPPORTED_MIXES:
        raise ValueError(f"unsupported mix {mix!r}; expected one of {SUPPORTED_MIXES}")

    suite = await run_headless_job_suite(seed=seed)
    live = (
        await _measure_live_capture(0 if skip_live_latency else latency_samples)
    )

    metrics = suite["metrics"]
    job_elapsed = [float(j["elapsed_ms"]) for j in suite["jobs"]]
    p50_ms = live["p50_ms"] if live["available"] else round(statistics.median(job_elapsed), 2)
    p95_ms = live["p95_ms"] if live["available"] else round(_p95(job_elapsed), 2)
    image_bytes = live["avg_image_bytes"] if live["available"] else 0

    return {
        "schema_version": "1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_rev": _git_rev(),
        "mix": mix,
        "seed": seed,
        "compositor": live["compositor"],
        "model": "simulated_unit_contract_suite",
        "simulated_only": True,
        "benchmark_valid": False,
        "verified_rate": metrics["verified_completion_rate"],
        "false_verified_rate": metrics["false_completions_per_claimed_success"],
        "unintended_mutation_rate": metrics["unintended_mutations_per_attempt"],
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "vlm_calls": metrics["planner_calls"],
        "image_bytes": image_bytes,
        "verified_jobs_per_human_hour": metrics["verified_jobs_per_human_hour"],
        "live_capture": live,
        "suite": suite,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Skydive-Linux benchmark mix and emit manifest JSON.")
    parser.add_argument("--mix", required=True, help=f"Benchmark mix ({', '.join(SUPPORTED_MIXES)})")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latency-samples", type=int, default=100)
    parser.add_argument("--skip-live-latency", action="store_true")
    parser.add_argument("--out", required=True, help="Output JSON path (written atomically)")
    args = parser.parse_args(argv)

    if args.mix not in SUPPORTED_MIXES:
        print(f"error: unsupported mix {args.mix!r}; valid mixes: {', '.join(SUPPORTED_MIXES)}", file=sys.stderr)
        return 2
    if args.latency_samples < 0:
        print("error: --latency-samples must be >= 0", file=sys.stderr)
        return 2

    payload = asyncio.run(
        run_benchmark(
            mix=args.mix,
            seed=args.seed,
            latency_samples=args.latency_samples,
            skip_live_latency=args.skip_live_latency,
        )
    )
    out_path = Path(args.out)
    _atomic_write_json(out_path, payload)
    print(json.dumps({
        "out": str(out_path),
        "git_rev": payload["git_rev"],
        "mix": payload["mix"],
        "verified_rate": payload["verified_rate"],
        "p50_ms": payload["p50_ms"],
        "p95_ms": payload["p95_ms"],
        "vlm_calls": payload["vlm_calls"],
        "image_bytes": payload["image_bytes"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
