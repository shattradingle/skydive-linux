"""Ultra-fast stdio MCP server exposing Skydive-Linux primitives to any AI agent
(Gemini Neon in T3 Code, DeepSeek V4.1 Flash in pi, Codex, Claude, etc.).
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import sys
from typing import Any

import httpx

from . import __version__
from .agent import AgentConfig, SkydiveAgent
from .contracts import make_batch_result
from .input_guard import UserInputConflict
from .runtime import build_runtime
from .timing import monotonic_ms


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
        "description": "Preflight and execute an ordered batch of Skydive actions fail-fast at <0.2ms Wayland virtual-input speed in ONE roundtrip, wait minimally via ActionSettler frame-hash settle, and optionally return the post-action screenshot (with fresh observation_id) + AX diff. Returns contract_version '2' with ok, status (verified|executed_unverified|failed|interrupted|blocked|unsupported), failed_step, completed_prefix, skipped_suffix, rolled_back=false. Note: launch is disabled by default (SecurityPolicy). Supported action types: move, click, double_click, right_click, middle_click, drag, scroll, text, paste, clipboard_read, press, hotkey, hold, release, sleep, focus_window, switch_workspace, launch, vfs, set_value, activate, ensure_checked, wait_until.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {"type": "array", "items": {"type": "object"}},
                "observation_id": {"type": "string", "description": "Optional observation_id from skydive_snapshot; batch is rejected if stale or geometry/window changed."},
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
        "description": "Run a desktop subtask with the streaming agent and return its result and timing telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "model": {"type": "string", "default": "deepseek/deepseek-v4.1-flash-1214"},
                "api_base": {"type": "string", "default": ""},
                "api_key": {"type": "string", "default": "", "description": "Optional explicit API key override; omit to use endpoint-bound env credentials."},
                "include_ax": {"type": "boolean", "default": False},
                "max_turns": {"type": "integer", "default": 15},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "skydive_set_value",
        "description": "Replace an editable text field's exact value with local AT-SPI readback verification (never presses Enter, never reads password/protected fields, skips write if already exact).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "value": {"type": "string", "description": "Exact untrimmed target string."},
                "target": {"type": "string", "description": "Optional accessible label/name of the editable field."},
                "element_id": {"type": "integer", "description": "Optional AX element_id from skydive_ax."},
                "app": {"type": "string", "description": "Optional AT-SPI application name filter."},
                "observation_id": {"type": "string", "description": "Optional observation_id to validate before mutating."},
            },
            "required": ["value"],
        },
    },
    {
        "name": "skydive_resume",
        "description": "Explicitly clear human-takeover lockout after a fresh skydive_snapshot by supplying its observation_id (syncs expected cursor to current OS pointer).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string", "description": "Fresh observation_id from skydive_snapshot."},
            },
            "required": ["observation_id"],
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
        self._rt = build_runtime()
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor
        self._started = False
        self._last_hash = ""

    async def _ensure_started(self) -> None:
        if not self._started:
            self._rt.acquire_owner(f"mcp-{os.getpid()}")
            try:
                await self.client.start()
                await self._rt.sync_cursor()
                self._started = True
            except BaseException:
                self._rt.release_owner()
                raise

    def _resolve_crop(self, crop: Any, coord_space: str) -> tuple[int, int, int, int]:
        if not (isinstance(crop, list) and len(crop) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in crop)):
            raise ValueError("crop must be [x, y, w, h] of 4 finite numbers")
        x, y, w, h = [float(v) for v in crop]
        if coord_space == "normalized":
            if not (0 <= x < x + w <= 1000 and 0 <= y < y + h <= 1000):
                raise ValueError("normalized crop must satisfy 0 <= x < x+w <= 1000 and 0 <= y < y+h <= 1000")
            rx = int(round(x / 1000.0 * self.client.width))
            ry = int(round(y / 1000.0 * self.client.height))
            rw = max(1, int(round(w / 1000.0 * self.client.width)))
            rh = max(1, int(round(h / 1000.0 * self.client.height)))
            return rx, ry, rw, rh
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x >= self.client.width or y >= self.client.height:
            raise ValueError("screen crop must be inside display bounds with positive width and height")
        return int(round(x)), int(round(y)), int(round(w)), int(round(h))

    async def _capture(self, scale: float = 0.6667, quality: int = 82, crop: list[float] | None = None, coord_space: str = "normalized"):
        fid = self.fence.next_frame_id()
        if crop is not None:
            rx, ry, rw, rh = self._resolve_crop(crop, coord_space)
            frame = await self.client.capture_region(
                frame_id=fid,
                generation=self.fence.generation,
                rx=rx, ry=ry, rw=rw, rh=rh,
                quality=quality,
                cursor_x=self.executor.cursor_x,
                cursor_y=self.executor.cursor_y,
                overlay_cursor=False,
            )
            self._last_hash = ""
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
            # Only keep hash when capture matches default batch sampling parameters.
            self._last_hash = frame.frame_hash if (round(scale, 4), quality) == (0.6667, 82) else ""
        self.timing.record("captureNative", frame.cap_ms)
        self.timing.record("encodeTurboJPEG", frame.enc_ms)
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

    async def _handle_snapshot(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._capture(
            scale=float(args.get("scale", 0.6667)),
            quality=int(args.get("quality", 82)),
            crop=args.get("crop"),
            coord_space=str(args.get("coord_space", "normalized")),
        )
        win = self.client.hypr.active_window() if self.client.hypr.available else {}
        ax_res = self.ax.snapshot_atspi(disable_diff=bool(args.get("disable_diff", False))) if args.get("include_ax", False) else {}
        obs = self._rt.observations.record(frame, window=win or None, ax_revision=getattr(self.ax, "revision", 0))
        meta = {
            "observation_id": obs.observation_id,
            "frame_id": frame.frame_id,
            "generation": frame.generation,
            "display": [frame.src_width, frame.src_height],
            "output_scale": frame.output_scale,
            "output_transform": frame.output_transform,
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

    async def _handle_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        batch_space = str(args["coord_space"]) if "coord_space" in args else None
        batch_speed = str(args["cursor_speed"]) if "cursor_speed" in args else None
        actions = args.get("actions", [])
        obs_id = args.get("observation_id")
        if obs_id:
            obs_ok, obs_err = self._rt.validate_observation(str(obs_id))
            if not obs_ok:
                payload = make_batch_result(
                    ok=False,
                    status="blocked",
                    results=[],
                    total_actions=len(actions) if isinstance(actions, list) else 0,
                    failed_step=0,
                    completed_prefix=0,
                    error=obs_err,
                )
                return {"content": [{"type": "text", "text": json.dumps(payload)}]}
        prev_hash = self._last_hash if actions else ""
        self._last_hash = ""
        payload = await self.executor.execute_batch(
            actions,
            coord_space=batch_space,
            cursor_speed=batch_speed,
        )
        interrupted = bool(payload.get("interrupted"))
        if not args.get("snapshot_after", True):
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}
        quiet_actions = {"wait", "sleep", "clipboard_read", "vfs"}
        quiet_batch = isinstance(actions, list) and all(
            isinstance(act, dict) and str(act.get("type", "")).lower() in quiet_actions for act in actions
        )
        settle_ms = float(args.get("settle_ms", 0 if quiet_batch or interrupted or not payload.get("ok") else 50))
        frame = await self._settle_capture(prev_hash, settle_ms)
        win = self.client.hypr.active_window() if self.client.hypr.available else None
        obs = self._rt.observations.record(frame, window=win, ax_revision=getattr(self.ax, "revision", 0))
        payload["frame"] = {
            "observation_id": obs.observation_id,
            "frame_id": frame.frame_id,
            "generation": frame.generation,
            "cap_ms": frame.cap_ms,
            "enc_ms": frame.enc_ms,
            "hash": frame.frame_hash,
            "changed": (bool(prev_hash) and frame.frame_hash != prev_hash),
        }
        if args.get("include_ax", False):
            payload["ax"] = self.ax.snapshot_atspi(disable_diff=False)
        return {
            "content": [
                {"type": "text", "text": json.dumps(payload)},
                {"type": "image", "data": base64.b64encode(frame.jpeg_bytes).decode("ascii"), "mimeType": "image/jpeg"},
            ]
        }

    async def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        await self._ensure_started()
        if name == "skydive_snapshot":
            return await self._handle_snapshot(args)
        if name == "skydive_batch":
            return await self._handle_batch(args)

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
            sub = SkydiveAgent(
                config=AgentConfig(
                    api_base=str(args.get("api_base") or ""),
                    api_key=str(args.get("api_key") or ""),
                    model=str(args.get("model") or "deepseek/deepseek-v4.1-flash-1214"),
                    include_ax=bool(args.get("include_ax", False)),
                    max_turns=int(args.get("max_turns", 15)),
                ),
                runtime=self._rt,
            )
            try:
                res = await sub.run(str(args["goal"]))
            except httpx.HTTPError as exc:
                res = {"ok": False, "status": "unavailable", "error": f"subtask_endpoint_error: {exc}"}
            self._last_hash = ""
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "skydive_resume":
            res = self._rt.resume_after_takeover(str(args["observation_id"]))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "skydive_set_value":
            obs_id = args.get("observation_id")
            if obs_id:
                obs_ok, obs_err = self._rt.validate_observation(str(obs_id))
                if not obs_ok:
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "blocked", "type": "set_value", "error": obs_err,
                    })}]}
            cmd = {"type": "set_value", "value": str(args["value"])}
            for k in ("target", "element_id", "app"):
                if k in args and args[k] is not None:
                    cmd[k] = args[k]
            try:
                res = await self.executor.execute(cmd)
            except UserInputConflict as exc:
                res = {"ok": False, "status": "interrupted", "interrupted": True, "error": str(exc)}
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
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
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
                            "serverInfo": {"name": "skydive-linux", "version": __version__},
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
                try:
                    await self.client.close()
                finally:
                    self._rt.release_owner()
