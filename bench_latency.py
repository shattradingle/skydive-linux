"""Local live desktop benchmark. No network, saved images or desktop actions."""
import argparse
import asyncio
import json
import math
import statistics
from itertools import count

from seatbox.mcp_server import SeatboxMCPServer
from seatbox.native_client import NativeWaylandClient
from seatbox.timing import monotonic_ms


def _stats(samples):
    s = sorted(samples)
    return {
        "n": len(s),
        "p50_ms": round(statistics.median(s), 3),
        "p95_ms": round(s[math.ceil(0.95 * len(s)) - 1], 3),
    }


def report(name, samples, *, quiet=False):
    st = _stats(samples)
    if not quiet:
        print(name, st["n"], "p50_ms", round(st["p50_ms"], 2), "p95_ms", round(st["p95_ms"], 2), flush=True)
    return st


async def benchmark(n, *, include_diff=False, as_json=False):
    if n < 1:
        raise ValueError("sample count must be positive")
    out = {
        "kind": "infra_benchmark",
        "not_a_real_model_run": True,
    }
    server = SeatboxMCPServer()
    try:
        for name, args in [("snapshot", {}), ("batch", {"actions": []})]:
            times = []
            for _ in range(n + 1):
                start = monotonic_ms()
                result = await server._call_tool("seatbox_" + name, args)
                metadata, image = result["content"]
                if not image.get("data") or (name == "batch" and not json.loads(metadata["text"])["ok"]):
                    raise RuntimeError(f"{name} did not return a successful capture")
                times.append(monotonic_ms() - start)
            out[name] = report(name, times[1:], quiet=as_json)
    finally:
        try:
            await server.client.close()
        finally:
            server._rt.release_owner()

    if include_diff:
        nc = NativeWaylandClient()
        frame_ids = count(1)
        try:
            await nc.start()
            full_times = []
            diff_times = []
            # Warmup full CAP
            await nc.capture(next(frame_ids), 1, scale=0.6667, quality=75, overlay_cursor=False)
            for _ in range(n):
                t0 = monotonic_ms()
                await nc.capture(next(frame_ids), 1, scale=0.6667, quality=75, overlay_cursor=False)
                full_times.append(monotonic_ms() - t0)
            # Warmup CAP_DIFF
            f0 = await nc.capture_diff(next(frame_ids), 1, quality=80, prev_hash="")
            prev_h = f0.frame_hash
            unchanged = 0
            for _ in range(n):
                t1 = monotonic_ms()
                fd = await nc.capture_diff(next(frame_ids), 1, quality=80, prev_hash=prev_h)
                diff_times.append(monotonic_ms() - t1)
                unchanged += fd.frame_hash == prev_h
                prev_h = fd.frame_hash
            out["cap_full"] = report("cap_full", full_times, quiet=as_json)
            out["cap_diff"] = report("cap_diff", diff_times, quiet=as_json)
            out["cap_diff"]["unchanged_frames"] = unchanged
        finally:
            await nc.close()

    if as_json:
        print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", type=int, default=30, metavar="SAMPLES")
    parser.add_argument("--diff", action="store_true", help="Include native full and differential capture")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("-n must be positive")
    asyncio.run(benchmark(args.n, include_diff=args.diff, as_json=args.json))
