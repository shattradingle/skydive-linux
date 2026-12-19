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
from skydive.timing import monotonic_ms


def report(name, samples):
    print(name, len(samples), "p50_ms", round(statistics.median(samples), 2),
          "p95_ms", round(sorted(samples)[math.ceil(.95 * len(samples)) - 1], 2), flush=True)


async def benchmark(n):
    server = SkydiveMCPServer()
    try:
        for name, args in [("snapshot", {}), ("batch", {"actions": []})]:
            times = []
            for _ in range(n + 1):
                start = monotonic_ms()
                result = await server._call_tool("skydive_" + name, args)
                assert result["content"][-1]["data"]
                times.append(monotonic_ms() - start)
            report(name, times[1:])
    finally:
        await server.client.close()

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
    report("mock_turn", [b - a for a, b in zip(arrivals, arrivals[1:], strict=False)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=30)
    asyncio.run(benchmark(parser.parse_args().n))
