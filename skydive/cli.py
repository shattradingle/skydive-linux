"""CLI entrypoint for skydive-linux (`bench`, `cap`, `ax`, `run`, `mcp`)."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

from .agent import AgentConfig, SkydiveAgent
from .ax_tree import AXTreeDiffer
from .mcp_server import SkydiveMCPServer
from .native_client import NativeWaylandClient
from .streaming_parser import StreamingCommandParser
from .timing import FrameSubmissionFence


async def cmd_bench(frames: int = 20, scale: float = 0.6667, quality: int = 75) -> None:
    client = NativeWaylandClient()
    info = await client.start()
    fence = FrameSubmissionFence()
    try:
        cap_totals = []
        cap_native = []
        enc_native = []
        sizes = []
        for i in range(frames):
            t0 = time.perf_counter()
            f = await client.capture(fence.next_frame_id(), fence.generation, scale=scale, quality=quality, cursor_x=640, cursor_y=360)
            dt = (time.perf_counter() - t0) * 1000.0
            if i > 0:  # skip cold first SHM allocation
                cap_totals.append(dt)
                cap_native.append(f.cap_ms)
                enc_native.append(f.enc_ms)
                sizes.append(len(f.jpeg_bytes))

        # Benchmark Hyprland IPC
        ipc_ms = []
        if client.hypr.available:
            for _ in range(20):
                t0 = time.perf_counter()
                client.hypr.cursor_pos()
                ipc_ms.append((time.perf_counter() - t0) * 1000.0)

        # Benchmark streaming parser throughput
        parser = StreamingCommandParser()
        sample_stream = '{"type":"move","x":412,"y":310}\n{"type":"click"}\n{"type":"text","text":"skydive speed test 123"}\n{"type":"press","key":"enter"}\n'
        t0 = time.perf_counter()
        updates = 0
        for _ in range(100):
            parser.reset()
            for i in range(0, len(sample_stream), 3):
                updates += len(parser.feed(sample_stream[i : i + 3]))
        parse_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

        avg_tot = sum(cap_totals) / len(cap_totals)
        report = {
            "wayland": info,
            "capture_steady_state": {
                "frames": len(cap_totals),
                "scale": scale,
                "quality": quality,
                "avg_total_ms": round(avg_tot, 2),
                "min_total_ms": round(min(cap_totals), 2),
                "avg_screencopy_ms": round(sum(cap_native) / len(cap_native), 2),
                "avg_turbojpeg_ms": round(sum(enc_native) / len(enc_native), 2),
                "fps": round(1000.0 / avg_tot, 1),
                "avg_jpeg_kb": round(sum(sizes) / len(sizes) / 1024.0, 1),
            },
            "hypr_ipc_avg_ms": round(sum(ipc_ms) / len(ipc_ms), 3) if ipc_ms else None,
            "stream_parser_4cmd_ms": round(parse_ms, 3),
        }
        print(json.dumps(report, indent=2))
    finally:
        await client.close()


async def cmd_cap(out_path: str, scale: float, quality: int) -> None:
    client = NativeWaylandClient()
    await client.start()
    fence = FrameSubmissionFence()
    try:
        pos = client.hypr.cursor_pos() if client.hypr.available else (-1, -1)
        cx, cy = pos if pos else (-1, -1)
        f = await client.capture(fence.next_frame_id(), fence.generation, scale=scale, quality=quality, cursor_x=cx, cursor_y=cy)
        with open(out_path, "wb") as fp:
            fp.write(f.jpeg_bytes)
        print(json.dumps({
            "saved": out_path,
            "w": f.width,
            "h": f.height,
            "cap_ms": f.cap_ms,
            "enc_ms": f.enc_ms,
            "bytes": len(f.jpeg_bytes),
            "hash": f.frame_hash,
        }))
    finally:
        await client.close()


def cmd_ax(app: str | None) -> None:
    ax = AXTreeDiffer()
    res = ax.snapshot_atspi(app_filter=app, disable_diff=True)
    print(res.get("text", ""))
    print(f"--- count={res.get('count', 0)} mode={res.get('mode')} ---", file=sys.stderr)


async def cmd_run(args: argparse.Namespace) -> None:
    cfg = AgentConfig(
        api_base=args.api_base or "",
        api_key=args.api_key or "",
        model=args.model,
        scale=args.scale,
        quality=args.quality,
        max_turns=args.max_turns,
        include_ax=args.ax,
        allow_ax_inspect=not args.no_ax,
    )
    agent = SkydiveAgent(config=cfg)
    res = await agent.run(args.goal, on_event=lambda e: print(json.dumps(e), file=sys.stderr))
    print(json.dumps(res, indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="skydive", description="Skydive-Linux ultra-fast computer-use engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="Benchmark native Wayland capture, TurboJPEG, HyprIPC, and streaming parser")
    b.add_argument("--frames", type=int, default=20)
    b.add_argument("--scale", type=float, default=0.6667)
    b.add_argument("--quality", type=int, default=75)

    c = sub.add_parser("cap", help="Capture one JPEG frame")
    c.add_argument("out", nargs="?", default="/tmp/skydive_cap.jpg")
    c.add_argument("--scale", type=float, default=0.6667)
    c.add_argument("--quality", type=int, default=75)

    a = sub.add_parser("ax", help="Dump compact AT-SPI2 accessibility tree")
    a.add_argument("--app", default=None)

    r = sub.add_parser("run", help="Run real-time streaming CUA loop for a goal")
    r.add_argument("goal")
    r.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214")
    r.add_argument("--api-base", default="")
    r.add_argument("--api-key", default="")
    r.add_argument("--scale", type=float, default=0.6667)
    r.add_argument("--quality", type=int, default=72)
    r.add_argument("--max-turns", type=int, default=30)
    ax = r.add_mutually_exclusive_group()
    ax.add_argument("--ax", action="store_true", help="Include accessibility data every turn")
    ax.add_argument("--no-ax", action="store_true", help="Disable on-demand accessibility inspection too")

    sub.add_parser("mcp", help="Run stdio MCP server")

    sv = sub.add_parser("serve", help="Run local HTTP + WebSocket Skydive daemon (127.0.0.1)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8799)
    sv.add_argument("--ring", action="store_true", help="Enable background 15 FPS ring buffer")

    args = p.parse_args(argv)
    if args.cmd == "bench":
        asyncio.run(cmd_bench(args.frames, args.scale, args.quality))
    elif args.cmd == "cap":
        asyncio.run(cmd_cap(args.out, args.scale, args.quality))
    elif args.cmd == "ax":
        cmd_ax(args.app)
    elif args.cmd == "run":
        asyncio.run(cmd_run(args))
    elif args.cmd == "mcp":
        asyncio.run(SkydiveMCPServer().serve_stdio())
    elif args.cmd == "serve":
        import uvicorn
        from .server import create_app
        uvicorn.run(create_app(enable_ring=args.ring), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
