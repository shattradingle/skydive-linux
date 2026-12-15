"""Ultra-fast stdio MCP server exposing Skydive-Linux primitives to any AI agent."""
from __future__ import annotations

import asyncio
import base64
import json
import sys
from typing import Any

from .ax_tree import AXTreeDiffer
from .executor import DesktopExecutor, ExecutorSettings
from .input_guard import ClickPacing, InputGuard
from .native_client import NativeWaylandClient
from .timing import AVASTiming, FrameSubmissionFence
from .vfs import TaskVFS


TOOLS = [
    {
        "name": "skydive_snapshot",
        "description": "Capture the screen in ~10ms via native Wayland screencopy + TurboJPEG, with optional in-band cursor overlay and incremental AT-SPI2 AX diff.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scale": {"type": "number", "default": 0.6667},
                "quality": {"type": "integer", "default": 75},
                "include_ax": {"type": "boolean", "default": True},
                "disable_diff": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "skydive_batch",
        "description": "Execute a batch of Skydive desktop actions (move, click, double_click, right_click, drag, scroll, text, press, hotkey, hold, release, sleep, vfs) at sub-millisecond Wayland virtual-input speed, with optional post-action snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "snapshot_after": {"type": "boolean", "default": True},
                "coord_space": {"type": "string", "enum": ["normalized", "screen"], "default": "normalized"},
            },
            "required": ["actions"],
        },
    },
    {
        "name": "skydive_ax_state",
        "description": "Get compact AT-SPI2 accessibility tree with stable element IDs and structural diffing plus Hyprland active window info.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "app": {"type": "string"},
                "disable_diff": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "skydive_timing",
        "description": "Return AVASTiming latency telemetry (capture, encode, execution, actions/min).",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class SkydiveMCPServer:
    def __init__(self) -> None:
        self.client = NativeWaylandClient()
        self.timing = AVASTiming()
        self.fence = FrameSubmissionFence()
        self.guard = InputGuard()
        self.ax = AXTreeDiffer()
        self.vfs = TaskVFS()
        self.executor = DesktopExecutor(
            client=self.client,
            timing=self.timing,
            fence=self.fence,
            guard=self.guard,
            pacing=ClickPacing(),
            ax=self.ax,
            vfs=self.vfs,
            settings=ExecutorSettings(),
        )
        self._started = False

    async def _ensure_started(self) -> None:
        if not self._started:
            await self.client.start()
            self._started = True

    async def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        await self._ensure_started()
        if name == "skydive_snapshot":
            fid = self.fence.next_frame_id()
            frame = await self.client.capture(
                frame_id=fid,
                generation=self.fence.generation,
                scale=float(args.get("scale", 0.6667)),
                quality=int(args.get("quality", 75)),
                cursor_x=self.executor.cursor_x,
                cursor_y=self.executor.cursor_y,
                overlay_cursor=False,
            )
            self.timing.record("captureNative", frame.cap_ms)
            self.timing.record("encodeTurboJPEG", frame.enc_ms)
            win = self.client.hypr.active_window() if self.client.hypr.available else {}
            ax_res = self.ax.snapshot_atspi(disable_diff=bool(args.get("disable_diff", False))) if args.get("include_ax", True) else {}
            meta = {
                "frame_id": frame.frame_id,
                "generation": frame.generation,
                "display": [frame.src_width, frame.src_height],
                "image": [frame.width, frame.height],
                "cap_ms": frame.cap_ms,
                "enc_ms": frame.enc_ms,
                "hash": frame.frame_hash,
                "active_window": {"class": win.get("class"), "title": win.get("title")} if win else None,
                "ax": ax_res,
            }
            return {
                "content": [
                    {"type": "text", "text": json.dumps(meta)},
                    {"type": "image", "data": base64.b64encode(frame.jpeg_bytes).decode("ascii"), "mimeType": "image/jpeg"},
                ]
            }

        if name == "skydive_batch":
            if "coord_space" in args:
                self.executor.settings.coord_space = str(args["coord_space"])
            results = []
            for act in args.get("actions", []):
                results.append(await self.executor.execute(act))
            content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps({"results": results})}]
            if args.get("snapshot_after", True):
                fid = self.fence.next_frame_id()
                frame = await self.client.capture(
                    frame_id=fid,
                    generation=self.fence.generation,
                    scale=0.6667,
                    quality=75,
                    cursor_x=self.executor.cursor_x,
                    cursor_y=self.executor.cursor_y,
                    overlay_cursor=False,
                )
                content.append({
                    "type": "image",
                    "data": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
                    "mimeType": "image/jpeg",
                })
            return {"content": content}

        if name == "skydive_ax_state":
            win = self.client.hypr.active_window() if self.client.hypr.available else {}
            ax_res = self.ax.snapshot_atspi(app_filter=args.get("app"), disable_diff=bool(args.get("disable_diff", False)))
            return {"content": [{"type": "text", "text": json.dumps({"active_window": win, "ax": ax_res})}]}

        if name == "skydive_timing":
            return {"content": [{"type": "text", "text": json.dumps(self.timing.summary())}]}

        raise ValueError(f"Unknown tool: {name}")

    async def serve_stdio(self) -> None:
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=16 * 1024 * 1024)
        protocol = asyncio.StreamReaderProtocol(reader)
        await loop.connect_read_pipe(lambda: protocol, sys.stdin)

        def send(obj: dict[str, Any]) -> None:
            sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
            sys.stdout.flush()

        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    req = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                req_id = req.get("id")
                method = req.get("method", "")
                params = req.get("params") or {}
                if method == "initialize":
                    send({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "skydive-linux", "version": "0.1.0"},
                        },
                    })
                elif method == "notifications/initialized":
                    continue
                elif method == "tools/list":
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
                elif method == "tools/call":
                    try:
                        res = await self._call_tool(params.get("name", ""), params.get("arguments") or {})
                        send({"jsonrpc": "2.0", "id": req_id, "result": res})
                    except Exception as e:
                        send({"jsonrpc": "2.0", "id": req_id, "result": {"isError": True, "content": [{"type": "text", "text": str(e)}]}})
                elif req_id is not None:
                    send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
        finally:
            if self._started:
                await self.client.close()
