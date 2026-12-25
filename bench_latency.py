"""Local live desktop benchmark. No network, saved images or desktop actions."""
import argparse
import asyncio
import json
import math
import statistics
from unittest.mock import patch

import httpx

from skydive.agent import AgentConfig, SkydiveAgent
from skydive.mcp_server import SkydiveMCPServer
from skydive.native_client import NativeWaylandClient
from skydive.timing import monotonic_ms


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
    out = {}
    server = SkydiveMCPServer()
    try:
        for name, args in [("snapshot", {}), ("batch", {"actions": []})]:
            times = []
            for _ in range(n + 1):
                start = monotonic_ms()
                result = await server._call_tool("skydive_" + name, args)
                assert result["content"][-1]["data"]
                times.append(monotonic_ms() - start)
            out[name] = report(name, times[1:], quiet=as_json)
    finally:
        await server.client.close()
        server._rt.release_owner()

    if include_diff:
        nc = NativeWaylandClient()
        await nc.start()
        try:
            full_times = []
            diff_times = []
            # Warmup full CAP
            await nc.capture(1, 1, scale=0.6667, quality=75, overlay_cursor=False)
            for i in range(n):
                t0 = monotonic_ms()
                await nc.capture(10 + i, 1, scale=0.6667, quality=75, overlay_cursor=False)
                full_times.append(monotonic_ms() - t0)
            # Warmup CAP_DIFF
            f0 = await nc.capture_diff(500, 1, quality=80, prev_hash="")
            prev_h = f0.frame_hash
            for i in range(n):
                t1 = monotonic_ms()
                fd = await nc.capture_diff(1000 + i, 1, quality=80, prev_hash=prev_h)
                diff_times.append(monotonic_ms() - t1)
                prev_h = fd.frame_hash
            out["cap_full"] = report("cap_full", full_times, quiet=as_json)
            out["cap_diff"] = report("cap_diff", diff_times, quiet=as_json)
        finally:
            await nc.close()

    arrivals = []

    def respond(request):
        arrivals.append(monotonic_ms())
        cmd = {"type": "finish"} if len(arrivals) == n + 1 else {"type": "wait", "ms": 0}
        event = {"choices": [{"delta": {"content": json.dumps(cmd) + "\n"}}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False)
    cfg = AgentConfig(api_base="http://localhost", api_key="mock", max_turns=n + 1, quality=72)
    with patch("skydive.agent.httpx.AsyncClient", return_value=client):
        result = await SkydiveAgent(cfg).run("Benchmark")
    assert result["finished"] and len(arrivals) == n + 1
    out["mock_turn"] = report("mock_turn", [b - a for a, b in zip(arrivals, arrivals[1:], strict=False)], quiet=as_json)
    if as_json:
        print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=30)
    parser.add_argument("--diff", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    asyncio.run(benchmark(args.n, include_diff=args.diff, as_json=args.json))
