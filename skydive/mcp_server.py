"""Ultra-fast stdio MCP server exposing Skydive-Linux primitives to any AI agent
(Gemini Neon in T3 Code, DeepSeek V4.1 Flash in pi, Codex, Claude, etc.).
"""
from __future__ import annotations

import asyncio
import base64
import json
import sys
from typing import Any

from .agent import AgentConfig, SkydiveAgent
from .ax_tree import AXTreeDiffer
from .executor import DesktopExecutor, ExecutorSettings
from .input_guard import ClickPacing, InputGuard
from .native_client import NativeWaylandClient
from .timing import AVASTiming, FrameSubmissionFence, monotonic_ms
from .vfs import TaskVFS


TOOLS = [
    {
        "name": "skydive_snapshot",
        "description": "Capture the desktop in ~7ms via native Wayland screencopy + TurboJPEG, or a 1:1 native-sharpness crop region (`crop: [x,y,w,h]` in normalized 0..1000 coords) for reading small text, with in-band cursor crosshair, active window metadata, and optional AT-SPI2 AX diff (include_ax=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scale": {"type": "number", "default": 0.6667},
                "quality": {"type": "integer", "default": 82},
                "crop": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional [x, y, w, h] region in 0..1000 normalized coords (or screen px if coord_space='screen') captured at 1:1 native pixel sharpness.",
                },
                "coord_space": {"type": "string", "enum": ["normalized", "screen"], "default": "normalized"},
                "include_ax": {"type": "boolean", "default": False},
                "disable_diff": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "skydive_batch",
        "description": "Execute an ordered batch of Skydive actions at <0.2ms Wayland virtual-input speed in ONE roundtrip, wait minimally via ActionSettler frame-hash settle, and optionally return the post-action screenshot + AX diff. Supported action types: move, click, double_click, right_click, drag, scroll, text, paste, clipboard_read, press, hotkey, hold, release, sleep, focus_window, switch_workspace, launch, vfs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {"type": "array", "items": {"type": "object"}},
                "coord_space": {"type": "string", "enum": ["normalized", "screen"], "default": "normalized"},
                "cursor_speed": {"type": "string", "enum": ["fast", "balanced", "deliberate", "instant"], "default": "fast"},
                "settle_ms": {"type": "number", "description": "Max ms to poll for a screen change. Defaults to 50 for visual actions and 0 for waits, clipboard reads and VFS only."},
                "snapshot_after": {"type": "boolean", "default": True},
                "include_ax": {"type": "boolean", "default": False},
            },
            "required": ["actions"],
        },
    },
    {
        "name": "skydive_windows",
        "description": "Instant (<0.2ms) Hyprland inventory of open windows, workspaces, active window, cursor position, and monitors.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "skydive_focus",
        "description": "Instant (<0.5ms) deterministic window or workspace focus via Hyprland IPC (by window_class, title substring, address, or workspace).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_class": {"type": "string"},
                "title": {"type": "string"},
                "address": {"type": "string"},
                "workspace": {"type": "string"},
            },
        },
    },
    {
        "name": "skydive_ax",
        "description": "Get compact AT-SPI2 accessibility tree with stable decimal element_id targets and structural diffing (+ ADDED / ~ CHANGED / - REMOVED).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "app": {"type": "string"},
                "disable_diff": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "skydive_run_subtask",
        "description": "Delegate a fast visual-motor desktop subtask to the local SSE token-streaming Skydive agent (defaults to deepseek/deepseek-v4.1-flash-1214 via or-pin :8795) and return the result + AVASTiming telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "model": {"type": "string", "default": "deepseek/deepseek-v4.1-flash-1214"},
                "api_base": {"type": "string", "default": ""},
                "include_ax": {"type": "boolean", "default": False},
                "max_turns": {"type": "integer", "default": 15},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "skydive_timing",
        "description": "Return AVASTiming multi-stage latency telemetry (capture, TurboJPEG encode, execution, actions/min).",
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
        self._last_hash = ""

    async def _ensure_started(self) -> None:
        if not self._started:
            await self.client.start()
            pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
            if pos:
                self.executor.cursor_x, self.executor.cursor_y = pos
                self.guard.mark_synthetic_cursor(*pos)
                self.executor._synced_cursor = True
            self._started = True

    async def _capture(self, scale: float = 0.6667, quality: int = 82, crop: list[float] | None = None, coord_space: str = "normalized"):
        fid = self.fence.next_frame_id()
        if crop and len(crop) == 4:
            x, y, w, h = [float(v) for v in crop]
            if coord_space == "normalized":
                rx = int(round(x / 1000.0 * self.client.width))
                ry = int(round(y / 1000.0 * self.client.height))
                rw = int(round(w / 1000.0 * self.client.width))
                rh = int(round(h / 1000.0 * self.client.height))
            else:
                rx, ry, rw, rh = int(round(x)), int(round(y)), int(round(w)), int(round(h))
            frame = await self.client.capture_region(
                frame_id=fid,
                generation=self.fence.generation,
                rx=rx, ry=ry, rw=rw, rh=rh,
                quality=quality,
                cursor_x=self.executor.cursor_x,
                cursor_y=self.executor.cursor_y,
                overlay_cursor=False,
            )
        else:
            frame = await self.client.capture(
                frame_id=fid,
                generation=self.fence.generation,
                scale=scale,
                quality=quality,
                cursor_x=self.executor.cursor_x,
                cursor_y=self.executor.cursor_y,
                overlay_cursor=False,
            )
        self.timing.record("captureNative", frame.cap_ms)
        self.timing.record("encodeTurboJPEG", frame.enc_ms)
        # Only compare hashes of frames with the same sampling geometry.
        self._last_hash = frame.frame_hash if not crop and scale == 0.6667 else ""
        return frame

    async def _settle_capture(self, prev_hash: str, max_ms: float) -> Any:
        if not prev_hash or max_ms <= 0:
            return await self._capture()
        deadline = monotonic_ms() + max_ms
        while True:
            frame = await self._capture()
            if frame.frame_hash != prev_hash or monotonic_ms() >= deadline:
                return frame
            await asyncio.sleep(0.002)

    async def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        await self._ensure_started()

        if name == "skydive_snapshot":
            frame = await self._capture(
                scale=float(args.get("scale", 0.6667)),
                quality=int(args.get("quality", 82)),
                crop=args.get("crop"),
                coord_space=str(args.get("coord_space", "normalized")),
            )
            win = self.client.hypr.active_window() if self.client.hypr.available else {}
            ax_res = self.ax.snapshot_atspi(disable_diff=bool(args.get("disable_diff", False))) if args.get("include_ax", False) else {}
            meta = {
                "frame_id": frame.frame_id,
                "generation": frame.generation,
                "display": [frame.src_width, frame.src_height],
                "image": [frame.width, frame.height],
                "cursor": [self.executor.cursor_x, self.executor.cursor_y],
                "cap_ms": frame.cap_ms,
                "enc_ms": frame.enc_ms,
                "hash": frame.frame_hash,
                "active_window": {"class": win.get("class"), "title": win.get("title"), "address": win.get("address")} if win else None,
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
            if "cursor_speed" in args:
                self.executor.settings.cursor_speed = str(args["cursor_speed"])
            actions = args.get("actions", [])
            prev_hash = self._last_hash if actions else ""
            self._last_hash = ""
            results = []
            for act in actions:
                results.append(await self.executor.execute(act))
            payload: dict[str, Any] = {"results": results}
            content: list[dict[str, Any]] = []
            if args.get("snapshot_after", True):
                # These actions cannot change the visible desktop, so the requested
                # fresh frame needs no default settle polling. An explicit settle_ms
                # remains authoritative, including when it is zero.
                quiet_actions = {"wait", "sleep", "clipboard_read", "vfs"}
                quiet_batch = all(
                    str(act.get("type", "")).lower() in quiet_actions
                    for act in actions
                )
                settle_ms = float(args.get("settle_ms", 0 if quiet_batch else 50))
                frame = await self._settle_capture(prev_hash, settle_ms)
                payload["frame"] = {
                    "frame_id": frame.frame_id,
                    "cap_ms": frame.cap_ms,
                    "enc_ms": frame.enc_ms,
                    "hash": frame.frame_hash,
                    "changed": (bool(prev_hash) and frame.frame_hash != prev_hash),
                }
                if args.get("include_ax", False):
                    payload["ax"] = self.ax.snapshot_atspi(disable_diff=False)
                content.append({"type": "text", "text": json.dumps(payload)})
                content.append({
                    "type": "image",
                    "data": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
                    "mimeType": "image/jpeg",
                })
            else:
                content.append({"type": "text", "text": json.dumps(payload)})
            return {"content": content}

        if name == "skydive_windows":
            clients = [
                {
                    "address": c.get("address"),
                    "class": c.get("class"),
                    "title": c.get("title"),
                    "workspace": (c.get("workspace") or {}).get("name"),
                    "at": c.get("at"),
                    "size": c.get("size"),
                    "pid": c.get("pid"),
                    "focused": c.get("focusHistoryID") == 0,
                }
                for c in (self.client.hypr.clients() if self.client.hypr.available else [])
            ]
            active = self.client.hypr.active_window() if self.client.hypr.available else {}
            pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
            return {"content": [{"type": "text", "text": json.dumps({
                "display": [self.client.width, self.client.height],
                "cursor": list(pos) if pos else [self.executor.cursor_x, self.executor.cursor_y],
                "active_window": {"address": active.get("address"), "class": active.get("class"), "title": active.get("title")} if active else None,
                "windows": clients,
            })}]}

        if name == "skydive_focus":
            if args.get("workspace"):
                res = self.client.hypr.switch_workspace(args["workspace"])
            else:
                res = self.client.hypr.focus_window(
                    address=args.get("address"),
                    window_class=args.get("window_class"),
                    title=args.get("title"),
                )
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name in ("skydive_ax", "skydive_ax_state"):
            win = self.client.hypr.active_window() if self.client.hypr.available else {}
            ax_res = self.ax.snapshot_atspi(app_filter=args.get("app"), disable_diff=bool(args.get("disable_diff", False)))
            return {"content": [{"type": "text", "text": json.dumps({"active_window": win, "ax": ax_res})}]}

        if name == "skydive_run_subtask":
            sub = SkydiveAgent(config=AgentConfig(
                api_base=str(args.get("api_base") or ""),
                model=str(args.get("model") or "deepseek/deepseek-v4.1-flash-1214"),
                include_ax=bool(args.get("include_ax", False)),
                max_turns=int(args.get("max_turns", 15)),
            ))
            res = await sub.run(str(args["goal"]))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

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
                            "serverInfo": {"name": "skydive-linux", "version": "0.2.0"},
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
