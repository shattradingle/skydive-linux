"""CLI entrypoint for seatbox (`bench`, `cap`, `ax`, `run`, `mcp`)."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

from .adapters.atspi_adapter import AtspiSemanticAdapter
from .adapters.browser_cdp import BrowserCdpAdapter
from .agent import AgentConfig, SeatboxAgent
from .ax_tree import AXTreeDiffer
from .compiler import CompileError, TraceCompiler
from .doctor import run_doctor
from .mcp_server import SeatboxMCPServer
from .migrations import migrate_procedures_store, rollback_procedures_store
from .native_client import NativeWaylandClient
from .policy import SecurityPolicy, redact_for_log
from .procedures import ProcedureRunner, ProcedureStore
from .router import ActionContext, ActionRouter
from .streaming_parser import StreamingCommandParser
from .timing import FrameSubmissionFence
from .window_control import WindowController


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
        sample_stream = '{"type":"move","x":412,"y":310}\n{"type":"click"}\n{"type":"text","text":"seatbox speed test 123"}\n{"type":"press","key":"enter"}\n'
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


async def cmd_doctor(as_json: bool = False) -> None:
    rep = await run_doctor()
    if as_json:
        print(json.dumps(rep, indent=2))
    else:
        wl = rep["wayland"]
        print(f"mode: {rep['mode']}")
        print(f"binary: {'ok' if rep['binary']['exists'] else 'missing'} ({rep['binary']['path']})")
        print(
            f"wayland: {'ok' if wl.get('ok') else 'fail'} "
            f"({wl.get('w', 0)}x{wl.get('h', 0)}, "
            f"screencopy={wl.get('has_screencopy', False)}, "
            f"pointer={wl.get('has_pointer', False)}, "
            f"keyboard={wl.get('has_keyboard', False)})"
        )
        print(f"hyprland_ipc: {'ok' if rep['hyprland_ipc']['available'] else 'unavailable'}")
        print(f"clipboard: wl-copy={rep['clipboard']['wl_copy']} wl-paste={rep['clipboard']['wl_paste']}")
        opt = rep["optional"]
        print(f"optional: atspi={opt['atspi']} tracking_cv2={opt['tracking_cv2']} pillow={opt['pillow']}")
    if not rep["ok"]:
        raise SystemExit(1)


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
    agent = SeatboxAgent(config=cfg)
    res = await agent.run(args.goal, on_event=lambda e: print(json.dumps(redact_for_log(e)), file=sys.stderr))
    print(json.dumps(res, indent=2))
    if not res.get("ok"):
        raise SystemExit(1)


async def cmd_win(args: argparse.Namespace) -> None:
    wc = WindowController()
    try:
        if args.win_cmd == "cap":
            crop = [float(v) for v in args.crop.split(",")] if args.crop else None
            res = await wc.capture_window(args.target, quality=args.quality, crop=crop, auto_fit=not args.no_fit)
            if not res.get("ok"):
                print(json.dumps(res, indent=2))
                raise SystemExit(1)
            frame = res.pop("frame")
            with open(args.out, "wb") as fp:
                fp.write(frame.jpeg_bytes)
            res.update({"saved": args.out, "w": frame.width, "h": frame.height, "hash": frame.frame_hash, "bytes": len(frame.jpeg_bytes), "cap_ms": frame.cap_ms, "enc_ms": frame.enc_ms})
            print(json.dumps(res, indent=2))
        elif args.win_cmd == "act":
            actions = json.loads(args.actions)
            res = await wc.act(
                args.target,
                actions,
                coord_space=args.coord_space,
                dry_run=args.dry_run,
                target_guard=not args.no_guard,
                auto_fit=not args.no_fit,
                focus=not args.no_focus,
                restore_focus=args.restore_focus,
            )
            print(json.dumps(res, indent=2))
            if not res.get("ok"):
                raise SystemExit(1)
        elif args.win_cmd == "fit":
            await wc.start()
            win = wc.hypr.find_window(window=args.target)
            if not win:
                print(json.dumps({"ok": False, "error": "window_not_found"}))
                raise SystemExit(1)
            print(json.dumps(wc.hypr.fit_window(win), indent=2))
    finally:
        await wc.close()


async def cmd_proc(args: argparse.Namespace) -> None:
    store = ProcedureStore(args.store or None)
    if args.proc_cmd in ("migrate", "rollback"):
        result = (migrate_procedures_store(store.path) if args.proc_cmd == "migrate"
                  else rollback_procedures_store(store.path, args.backup))
        print(json.dumps(result, indent=2))
        if not result.get("ok"):
            raise SystemExit(1)
        return
    if args.proc_cmd == "list":
        print(json.dumps({"ok": True, "path": str(store.path), "procedures": store.list_summaries()}, indent=2))
        return
    if args.proc_cmd == "compile":
        pmap = json.loads(args.param_map) if args.param_map else {}
        prereqs = json.loads(args.prerequisites) if args.prerequisites else []
        try:
            proc = TraceCompiler().compile_and_save(
                args.trace_path,
                store,
                name=args.name,
                app_class=args.app_class,
                app_version=args.app_version,
                param_map=pmap,
                prerequisites=prereqs,
            )
        except (CompileError, ValueError) as exc:
            print(json.dumps({"ok": False, "status": "failed", "error": str(exc)}, indent=2))
            raise SystemExit(1) from None
        print(json.dumps({
            "ok": True,
            "status": "compiled",
            "name": proc.name,
            "steps": len(proc.steps),
            "param_keys": [s.param_key for s in proc.steps if s.param_key],
            "path": str(store.path),
        }, indent=2))
        return
    if args.proc_cmd == "run":
        proc = store.get(args.name)
        if proc is None:
            print(json.dumps({"ok": False, "status": "absent", "error": f"procedure_not_found:{args.name}"}))
            raise SystemExit(1)
        params = json.loads(args.params) if args.params else {}
        cdp = BrowserCdpAdapter()
        ax = AXTreeDiffer()
        router = ActionRouter([cdp, AtspiSemanticAdapter(ax=ax)], mode="semantic_only")
        runner = ProcedureRunner(router=router)
        try:
            ctx = ActionContext(app_filter=args.app or None, cdp_url=args.cdp_url or None)
            res = await runner.run(
                proc,
                params=params,
                current_app_class=args.app_class,
                current_app_version=args.app_version,
                ctx=ctx,
            )
            store.save(proc)
            print(json.dumps(res, indent=2))
            if not res.get("ok"):
                raise SystemExit(1)
        finally:
            await cdp.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="seatbox", description="Give an agent its own Linux desktop or control an existing Wayland session.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="Benchmark native Wayland capture, TurboJPEG, HyprIPC, and streaming parser")
    b.add_argument("--frames", type=int, default=20)
    b.add_argument("--scale", type=float, default=0.6667)
    b.add_argument("--quality", type=int, default=75)

    c = sub.add_parser("cap", help="Capture one JPEG frame")
    c.add_argument("out", nargs="?", default="/tmp/seatbox_cap.jpg")
    c.add_argument("--scale", type=float, default=0.6667)
    c.add_argument("--quality", type=int, default=75)

    a = sub.add_parser("ax", help="Dump compact AT-SPI2 accessibility tree")
    a.add_argument("--app", default=None)

    r = sub.add_parser("run", help="Ask a vision model to carry out a desktop task")
    r.add_argument("goal")
    r.add_argument("--model", default="", help="Model ID (defaults to SEATBOX_MODEL or gpt-4o-mini)")
    r.add_argument("--api-base", default="")
    r.add_argument("--api-key", default="")
    r.add_argument("--scale", type=float, default=0.6667)
    r.add_argument("--quality", type=int, default=82)
    r.add_argument("--max-turns", type=int, default=30)
    ax = r.add_mutually_exclusive_group()
    ax.add_argument("--ax", action="store_true", help="Include accessibility data every turn")
    ax.add_argument("--no-ax", action="store_true", help="Disable on-demand accessibility inspection too")

    dr = sub.add_parser("doctor", help="Check Wayland capture/input, Hyprland IPC, clipboard, and optional deps")
    dr.add_argument("--json", action="store_true", help="Emit JSON readiness report")

    mcp = sub.add_parser("mcp", help="Run stdio MCP server")
    mcp.add_argument("--all-tools", action="store_true", help="Expose optional procedures, host tools and subtasks")
    mcp.add_argument("--cdp-url", help="Connect host browser tools to this trusted loopback CDP endpoint")
    mcp.add_argument("--allow-seat-browser", action="store_true", help="Allow launching private Chromium seats")
    mcp.add_argument("--file-root", action="append", default=[], help="Permit file predicates under a directory")
    mcp.add_argument("--upload-root", action="append", default=[], help="Allow browser uploads from a directory")

    wn = sub.add_parser("win", help="Window-scoped capture, fit, and guarded actions (Hyprland)")
    wsub = wn.add_subparsers(dest="win_cmd", required=True)
    wc = wsub.add_parser("cap", help="Capture target window via native 7ms CAP_REGION")
    wc.add_argument("target")
    wc.add_argument("out", nargs="?", default="/tmp/seatbox_win.jpg")
    wc.add_argument("--quality", type=int, default=82)
    wc.add_argument("--crop", default="")
    wc.add_argument("--no-fit", action="store_true")
    wa = wsub.add_parser("act", help="Run guarded window-scoped actions")
    wa.add_argument("target")
    wa.add_argument("actions", help="JSON list of action dicts")
    wa.add_argument("--coord-space", choices=["normalized", "window", "screen"], default="normalized")
    wa.add_argument("--dry-run", action="store_true")
    wa.add_argument("--no-guard", action="store_true")
    wa.add_argument("--no-fit", action="store_true")
    wa.add_argument("--no-focus", action="store_true")
    wa.add_argument("--restore-focus", action="store_true")
    wf = wsub.add_parser("fit", help="Move floating target window cleanly inside monitor bounds")
    wf.add_argument("target")

    pr = sub.add_parser("proc", help="List or replay saved 0-VLM parameterized procedures")
    psub = pr.add_subparsers(dest="proc_cmd", required=True)
    pl = psub.add_parser("list", help="List procedures in the ProcedureStore")
    pl.add_argument("--store", default="", help="Optional path to procedures.json")
    for action in ("migrate", "rollback"):
        migration = psub.add_parser(action, help=f"{action.capitalize()} the procedure store")
        migration.add_argument("--store", default="", help="Path to procedures.json")
        if action == "rollback":
            migration.add_argument("backup", help="Backup path returned by migrate")
    prun = psub.add_parser("run", help="Replay a saved procedure at 0 VLM calls")
    prun.add_argument("name")
    prun.add_argument("--app-class", required=True)
    prun.add_argument("--app-version", required=True)
    prun.add_argument("--params", default="{}", help="JSON object of parameter values")
    prun.add_argument("--cdp-url", default="", help="Optional loopback CDP URL for browser procedures")
    prun.add_argument("--app", default="", help="Optional AT-SPI application filter")
    prun.add_argument("--store", default="", help="Optional path to procedures.json")

    pcomp = psub.add_parser("compile", help="Compile a verified JSONL TaskTrace into a secret-free Procedure")
    pcomp.add_argument("trace_path", help="Path to JSONL TaskTrace file")
    pcomp.add_argument("--name", required=True)
    pcomp.add_argument("--app-class", required=True)
    pcomp.add_argument("--app-version", required=True)
    pcomp.add_argument("--param-map", default="{}", help="Optional JSON mapping target/selector/step_N -> param_key")
    pcomp.add_argument("--prerequisites", default="[]", help="Optional JSON list of prerequisite dicts")
    pcomp.add_argument("--store", default="", help="Optional path to procedures.json")

    sv = sub.add_parser("serve", help="Run local HTTP + WebSocket Seatbox daemon (127.0.0.1)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8799)
    sv.add_argument("--ring", action="store_true", help="Enable background 15 FPS ring buffer")
    sv.add_argument("--allow-remote", action="store_true", help="Explicitly allow binding non-loopback host (requires --auth-token)")
    sv.add_argument("--allow-seat-browser", action="store_true", help="Allow launching private Chromium seats")
    sv.add_argument("--auth-token", default="", help="Bearer auth token (or set SEATBOX_AUTH_TOKEN)")

    args = p.parse_args(argv)
    if args.cmd == "bench":
        asyncio.run(cmd_bench(args.frames, args.scale, args.quality))
    elif args.cmd == "cap":
        asyncio.run(cmd_cap(args.out, args.scale, args.quality))
    elif args.cmd == "ax":
        cmd_ax(args.app)
    elif args.cmd == "run":
        asyncio.run(cmd_run(args))
    elif args.cmd == "doctor":
        asyncio.run(cmd_doctor(as_json=args.json))
    elif args.cmd == "mcp":
        policy = SecurityPolicy(
            allow_seat_browser=args.allow_seat_browser, allowed_file_roots=tuple(args.file_root),
            allowed_upload_dirs=tuple(args.upload_root),
        )
        asyncio.run(SeatboxMCPServer(
            policy=policy, cdp_url=args.cdp_url, all_tools=args.all_tools,
        ).serve_stdio())
    elif args.cmd == "win":
        asyncio.run(cmd_win(args))
    elif args.cmd == "proc":
        asyncio.run(cmd_proc(args))
    elif args.cmd == "serve":
        import os
        import uvicorn
        from .policy import validate_serve_binding
        from .server import create_app

        token = args.auth_token or os.environ.get("SEATBOX_AUTH_TOKEN", "")
        validate_serve_binding(args.host, allow_remote=args.allow_remote, auth_token=token)
        uvicorn.run(
            create_app(enable_ring=args.ring, auth_token=token or None,
                       policy=SecurityPolicy(allow_seat_browser=args.allow_seat_browser)),
            host=args.host,
            port=args.port,
            log_level="warning",
        )


if __name__ == "__main__":
    main()
