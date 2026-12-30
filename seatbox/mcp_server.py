"""Low-latency stdio MCP server exposing Seatbox primitives to any MCP-compatible client."""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from . import __version__
from .adapters.vision_pointing import VisionPointingAdapter
from .agent import AgentConfig, SeatboxAgent, default_model_name
from .contracts import SUPPORTED_ACTION_TYPES, make_batch_result
from .input_guard import UserInputConflict
from .policy import SecurityPolicy
from .privacy_mask import outbound_jpeg
from .procedures import ProcedureRunner, ProcedureStore, procedure_from_dict
from .router import ActionContext, ActionRouter
from .runtime import SeatboxRuntime, build_runtime
from .seat import SeatConfig
from .session_registry import SessionRegistry
from .timing import monotonic_ms


TOOLS = [
    {
        "name": "seatbox_snapshot",
        "description": "Capture the desktop via native Wayland screencopy + TurboJPEG, or a 1:1 native-sharpness crop region (`crop: [x,y,w,h]` in normalized 0..1000 coords) for reading small text, with in-band cursor crosshair, active window metadata, and optional AT-SPI2 AX diff (include_ax=true).",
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
                "disable_diff": {"default": False, "type": "boolean"},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id (omit for default host runtime)."},
            },
        },
    },
    {
        "name": "seatbox_batch",
        "description": "Preflight a batch and stop on the first failed action. Optionally include a screenshot and accessibility diff. Launch requires server permission. In an isolated seat, use launch with app set to chromium.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array", "items": {
                        "type": "object", "required": ["type"],
                        "properties": {"type": {"type": "string", "enum": sorted(SUPPORTED_ACTION_TYPES)}},
                    },
                },
                "observation_id": {"type": "string", "description": "Optional observation_id from seatbox_snapshot; batch is rejected if stale or geometry/window changed."},
                "coord_space": {"type": "string", "enum": ["normalized", "screen"], "default": "normalized"},
                "cursor_speed": {"type": "string", "enum": ["fast", "balanced", "deliberate", "instant"], "default": "fast"},
                "settle_ms": {"type": "number", "description": "Max ms to poll for a screen change. Defaults to 50 for visual actions and 0 for waits, clipboard reads and VFS only."},
                "snapshot_after": {"type": "boolean", "default": True},
                "include_ax": {"type": "boolean", "default": False},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id (omit for default host runtime)."},
            },
            "required": ["actions"],
        },
    },
    {
        "name": "seatbox_windows",
        "description": "List open windows, workspaces, the active window, the cursor position, and monitors through Hyprland IPC.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "seatbox_focus",
        "description": "Focus a window or workspace through Hyprland IPC using a window class, title substring, address, or workspace.",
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
        "name": "seatbox_ax",
        "description": "Get compact AT-SPI2 accessibility tree with stable decimal element_id targets and structural diffing (+ ADDED / ~ CHANGED / - REMOVED).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "app": {"type": "string"},
                "disable_diff": {"type": "boolean", "default": False},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
        },
    },
    {
        "name": "seatbox_run_subtask",
        "description": "Run a desktop subtask with the streaming agent and return its result and timing telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "seat_id": {"type": "string"},
                "model": {"type": "string", "default": ""},
                "include_ax": {"type": "boolean", "default": False},
                "max_turns": {"type": "integer", "default": 15},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "seatbox_set_value",
        "description": "Replace an editable text field's exact value with local AT-SPI readback verification (never presses Enter, never reads password/protected fields, skips write if already exact).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "value": {"type": "string", "description": "Exact untrimmed target string."},
                "target": {"type": "string", "description": "Optional accessible label/name of the editable field."},
                "element_id": {"type": "integer", "description": "Optional AX element_id from seatbox_ax."},
                "app": {"type": "string", "description": "Optional AT-SPI application name filter."},
                "observation_id": {"type": "string", "description": "Optional observation_id to validate before mutating."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["value"],
        },
    },
    {
        "name": "seatbox_resume",
        "description": "Explicitly clear human-takeover lockout after a fresh seatbox_snapshot by supplying its observation_id (syncs expected cursor to current OS pointer).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string", "description": "Fresh observation_id from seatbox_snapshot."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["observation_id"],
        },
    },
    {
        "name": "seatbox_baton_pause",
        "description": "Pause agent mutations and hand control to a human for manual login, 2FA, CAPTCHA, KYC, or approval. Releases held inputs and advances frame fence.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "enum": ["login", "2fa", "captcha", "kyc", "approval"]},
                "note": {"type": "string", "default": ""},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["reason"],
        },
    },
    {
        "name": "seatbox_baton_resume",
        "description": "Resume agent mutations after a human baton hold using a fresh post-human observation_id from seatbox_snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string", "description": "Fresh observation_id captured after human completion."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["observation_id"],
        },
    },
    {
        "name": "seatbox_seat_create",
        "description": "Create an isolated headed Sway seat with private Wayland display, D-Bus/AT-SPI, clipboard, and ownership lock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "width": {"type": "integer", "default": 1920},
                "height": {"type": "integer", "default": 1080},
                "scale": {"type": "number", "default": 1.0},
                "transform": {
                    "type": "string",
                    "enum": ["normal", "90", "180", "270", "flipped", "flipped-90", "flipped-180", "flipped-270"],
                    "default": "normal",
                },
                "enable_atspi": {"type": "boolean", "default": True},
                "seat_id": {"type": "string"},
            },
        },
    },
    {
        "name": "seatbox_seat_list",
        "description": "List the host runtime and all active isolated seats.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "seatbox_seat_close",
        "description": "Stop and tear down an isolated seat and release its processes, sockets, and ownership lock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seat_id": {"type": "string"},
            },
            "required": ["seat_id"],
        },
    },
    {
        "name": "seatbox_dom",
        "description": "Capture a compact, password-safe semantic DOM snapshot from a headed Chromium instance over loopback CDP (0 image bytes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seat_id": {"type": "string", "description": "Optional isolated seat_id to resolve its active Chromium CDP port."},
                "max_elements": {"type": "integer", "default": 120},
                "max_chars": {"type": "integer", "default": 4000},
                "include_hidden": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "seatbox_locate",
        "description": "Locate a visual UI target via presence-first crop pointing (local OCR or configured VLM grounder) with optional zoomed multi-view corroboration. Never clicks; returns found|absent|ambiguous|error|unavailable.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "Visible label or visual description of the target control."},
                "window": {"type": "object", "description": "Optional window geometry {at:[x,y], size:[w,h]} or {x,y,w,h} for native CAP_REGION crop."},
                "crop": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional explicit crop [x,y,w,h] in logical screen coords.",
                },
                "corroborate": {"type": "boolean", "default": False},
                "provider": {"type": "string", "enum": ["auto", "local_ocr", "vlm"], "default": "auto"},
                "observation_id": {"type": "string", "description": "Optional observation_id to validate before locating."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["description"],
        },
    },
    {
        "name": "seatbox_procedure_list",
        "description": "List saved parameterized procedures (0-VLM replayable workflows) in the ProcedureStore.",
        "inputSchema": {
            "type": "object",
            "properties": {
            },
        },
    },
    {
        "name": "seatbox_procedure_save",
        "description": "Validate and atomically save a parameterized Procedure (rejects coordinates, screenshots, and literal input values).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "procedure": {"type": "object", "description": "Procedure dict with name, app_class, app_version, steps, and optional prerequisites."},
            },
            "required": ["procedure"],
        },
    },
    {
        "name": "seatbox_procedure_run",
        "description": "Replay a saved parameterized procedure at 0 VLM planner calls through ActionRouter (CDP + AT-SPI), with app-version & prerequisite drift fallback.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "params": {"type": "object", "default": {}},
                "current_app_class": {"type": "string"},
                "current_app_version": {"type": "string"},
                "app": {"type": "string"},
                "seat_id": {"type": "string"},
            },
            "required": ["name", "current_app_class", "current_app_version"],
        },
    },
    {
        "name": "seatbox_timing",
        "description": "Return AVASTiming multi-stage latency telemetry (capture, TurboJPEG encode, execution, actions/min).",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


CORE_TOOL_NAMES = frozenset({
    "seatbox_snapshot", "seatbox_batch", "seatbox_ax", "seatbox_dom",
    "seatbox_seat_create", "seatbox_seat_list", "seatbox_seat_close",
    "seatbox_baton_pause", "seatbox_baton_resume", "seatbox_resume",
})
for _tool in TOOLS:
    _tool["inputSchema"]["additionalProperties"] = False
_TOOL_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOLS}


def _json_type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) in (int, float) and abs(value) <= sys.float_info.max and math.isfinite(value)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def validate_tool_args(name: str, args: Any) -> tuple[bool, str]:
    """Validate MCP tool arguments against the frozen TOOLS inputSchema (Contract v3)."""
    canonical = "seatbox_ax" if name == "seatbox_ax_state" else name
    tool = _TOOL_BY_NAME.get(canonical)
    if tool is None:
        return True, ""
    if not isinstance(args, dict):
        return False, "arguments must be a JSON object"
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") or {}
    for req in schema.get("required") or []:
        if req not in args or args[req] is None:
            return False, f"missing required argument '{req}'"
    for key, val in args.items():
        if key not in props:
            return False, f"unknown argument '{key}'"
        if key == "seat_id" and (not isinstance(val, str) or not val or val != val.strip()):
            return False, "invalid seat_id"
        spec = props[key]
        expected_type = spec.get("type")
        if expected_type and not _json_type_matches(val, expected_type):
            return False, f"argument '{key}' must be of type {expected_type}"
        if "enum" in spec and val not in spec["enum"]:
            return False, f"argument '{key}' must be one of {spec['enum']}"
        if key in ("quality", "max_turns") and not (1 <= val <= 100):
            return False, f"argument '{key}' must be between 1 and 100"
        if key == "scale" and not (0 < val <= 4):
            return False, "scale out of range"
        if key == "settle_ms" and not (0 <= val <= 30_000):
            return False, "settle_ms out of range"
        if key in ("max_elements", "max_chars") and not (0 < val <= 1_000_000):
            return False, f"argument '{key}' out of range"
        if expected_type == "array":
            if "minItems" in spec and len(val) < int(spec["minItems"]):
                return False, f"argument '{key}' requires at least {spec['minItems']} items"
            if "maxItems" in spec and len(val) > int(spec["maxItems"]):
                return False, f"argument '{key}' accepts at most {spec['maxItems']} items"
            item_type = (spec.get("items") or {}).get("type")
            if item_type and any(not _json_type_matches(it, item_type) for it in val):
                return False, f"argument '{key}' items must be of type {item_type}"
    return True, ""


def _blocked(reason: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": json.dumps({
        "ok": False, "status": "blocked", "error": reason,
        **({"reason": "human_baton_hold"} if reason.startswith("human_baton_hold") else {}),
    })}]}


class SeatboxMCPServer:
    def __init__(
        self, *, policy: SecurityPolicy | None = None, procedure_path: str | Path | None = None,
        cdp_url: str | None = None, all_tools: bool = False,
    ) -> None:
        self._rt = build_runtime(policy=policy)
        self._rt.executor.cdp_url = cdp_url
        self.store = ProcedureStore(procedure_path)
        self.tools = [t for t in TOOLS if all_tools or t["name"] in CORE_TOOL_NAMES]
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor
        self.sessions = SessionRegistry(self._rt)
        self.cdp = self.executor.browser
        self.pointing = VisionPointingAdapter()
        self._started = False
        self._last_hash = ""

    def _get_runtime(self, seat_id: str | None) -> tuple[SeatboxRuntime, str]:
        key = (seat_id or "").strip() or "host"
        return self.sessions.get(key), key

    def _get_last_hash(self, seat_key: str) -> str:
        return self._last_hash if seat_key == "host" else self.sessions.get_last_hash(seat_key)

    def _set_last_hash(self, seat_key: str, val: str) -> None:
        if seat_key == "host":
            self._last_hash = val
        self.sessions.set_last_hash(seat_key, val)

    async def _ensure_started(self) -> None:
        if not self._started:
            self._rt.acquire_owner(f"mcp-{os.getpid()}")
            try:
                await self.client.start()
                await self._rt.sync_cursor()
                self._started = True
            except BaseException:
                await self._rt.close()
                raise

    def _resolve_crop(self, crop: Any, coord_space: str, *, rt: SeatboxRuntime | None = None) -> tuple[int, int, int, int]:
        client = rt.client if rt is not None else self.client
        if not (isinstance(crop, list) and len(crop) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in crop)):
            raise ValueError("crop must be [x, y, w, h] of 4 finite numbers")
        x, y, w, h = [float(v) for v in crop]
        if coord_space == "normalized":
            if not (0 <= x < x + w <= 1000 and 0 <= y < y + h <= 1000):
                raise ValueError("normalized crop must satisfy 0 <= x < x+w <= 1000 and 0 <= y < y+h <= 1000")
            rx = int(round(x / 1000.0 * client.width))
            ry = int(round(y / 1000.0 * client.height))
            rw = max(1, int(round(w / 1000.0 * client.width)))
            rh = max(1, int(round(h / 1000.0 * client.height)))
            return rx, ry, rw, rh
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x >= client.width or y >= client.height:
            raise ValueError("screen crop must be inside display bounds with positive width and height")
        return int(round(x)), int(round(y)), int(round(w)), int(round(h))

    async def _capture(
        self,
        scale: float = 0.6667,
        quality: int = 82,
        crop: list[float] | None = None,
        coord_space: str = "normalized",
        *,
        rt: SeatboxRuntime | None = None,
        seat_key: str = "host",
    ):
        target_rt = rt if rt is not None else self._rt
        await target_rt.client.prepare_capture()
        fid = target_rt.fence.next_frame_id()
        if crop is not None:
            rx, ry, rw, rh = self._resolve_crop(crop, coord_space, rt=target_rt)
            frame = await target_rt.client.capture_region(
                frame_id=fid,
                generation=target_rt.fence.generation,
                rx=rx, ry=ry, rw=rw, rh=rh,
                quality=quality,
                cursor_x=target_rt.executor.cursor_x,
                cursor_y=target_rt.executor.cursor_y,
                overlay_cursor=False,
            )
            self._set_last_hash(seat_key, "")
        else:
            frame = await target_rt.client.capture(
                frame_id=fid,
                generation=target_rt.fence.generation,
                scale=scale,
                quality=quality,
                cursor_x=target_rt.executor.cursor_x,
                cursor_y=target_rt.executor.cursor_y,
                overlay_cursor=False,
            )
            # Only keep hash when capture matches default batch sampling parameters.
            self._set_last_hash(seat_key, frame.frame_hash if (round(scale, 4), quality) == (0.6667, 82) else "")
        target_rt.timing.record("captureNative", frame.cap_ms)
        target_rt.timing.record("encodeTurboJPEG", frame.enc_ms)
        return frame

    async def _settle_capture(self, prev_hash: str, max_ms: float, *, rt: SeatboxRuntime | None = None, seat_key: str = "host") -> Any:
        if not prev_hash or max_ms <= 0:
            return await self._capture(rt=rt, seat_key=seat_key)
        deadline = monotonic_ms() + max_ms
        while True:
            frame = await self._capture(rt=rt, seat_key=seat_key)
            if frame.frame_hash != prev_hash or monotonic_ms() >= deadline:
                return frame
            await asyncio.sleep(0.002)

    async def _handle_snapshot(self, args: dict[str, Any]) -> dict[str, Any]:
        rt, seat_key = self._get_runtime(args.get("seat_id"))
        frame = await self._capture(
            scale=float(args.get("scale", 0.6667)),
            quality=int(args.get("quality", 82)),
            crop=args.get("crop"),
            coord_space=str(args.get("coord_space", "normalized")),
            rt=rt,
            seat_key=seat_key,
        )
        win = rt.client.hypr.active_window() if rt.client.hypr.available else {}
        pos = rt.client.hypr.cursor_pos() if rt.client.hypr.available else None
        ax_res = rt.ax.snapshot_atspi(disable_diff=bool(args.get("disable_diff", False))) if args.get("include_ax", False) else {}
        obs = rt.observations.record(frame, window=win or None, ax_revision=getattr(rt.ax, "revision", 0))
        meta = {
            "seat_id": seat_key,
            "observation_id": obs.observation_id,
            "frame_id": frame.frame_id,
            "generation": frame.generation,
            "display": [frame.src_width, frame.src_height],
            "output_scale": frame.output_scale,
            "output_transform": frame.output_transform,
            "image": [frame.width, frame.height],
            "cursor": list(pos) if pos is not None else [rt.executor.cursor_x, rt.executor.cursor_y],
            "cap_ms": frame.cap_ms,
            "enc_ms": frame.enc_ms,
            "hash": frame.frame_hash,
            "active_window": {"class": win.get("class"), "title": win.get("title"), "address": win.get("address")} if win else None,
            "ax": ax_res,
        }
        return {
            "content": [
                {"type": "text", "text": json.dumps(meta)},
                {"type": "image", "data": base64.b64encode(outbound_jpeg(rt, frame)[0]).decode("ascii"), "mimeType": "image/jpeg"},
            ]
        }

    async def _handle_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        rt, seat_key = self._get_runtime(args.get("seat_id"))
        batch_space = str(args["coord_space"]) if "coord_space" in args else None
        batch_speed = str(args["cursor_speed"]) if "cursor_speed" in args else None
        actions = args.get("actions", [])
        assert rt.baton is not None
        b_ok, b_err = rt.baton.check_agent_allowed()
        if not b_ok:
            payload = make_batch_result(
                ok=False,
                status="blocked",
                results=[],
                total_actions=len(actions) if isinstance(actions, list) else 0,
                failed_step=0,
                completed_prefix=0,
                error=b_err,
                reason="human_baton_hold",
            )
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}
        obs_id = args.get("observation_id")
        if obs_id:
            obs_ok, obs_err = rt.validate_observation(str(obs_id))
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
        prev_hash = self._get_last_hash(seat_key) if actions else ""
        self._set_last_hash(seat_key, "")
        payload = await rt.executor.execute_batch(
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
        try:
            if seat_key == "host":
                frame = await self._settle_capture(prev_hash, settle_ms)
            else:
                frame = await self._settle_capture(prev_hash, settle_ms, rt=rt, seat_key=seat_key)
            win = rt.client.hypr.active_window() if rt.client.hypr.available else None
            obs = rt.observations.record(frame, window=win, ax_revision=getattr(rt.ax, "revision", 0))
            payload["frame"] = {
                "seat_id": seat_key,
                "observation_id": obs.observation_id,
                "frame_id": frame.frame_id,
                "generation": frame.generation,
                "cap_ms": frame.cap_ms,
                "enc_ms": frame.enc_ms,
                "hash": frame.frame_hash,
                "changed": (bool(prev_hash) and frame.frame_hash != prev_hash),
            }
            if args.get("include_ax", False):
                payload["ax"] = rt.ax.snapshot_atspi(disable_diff=False)
            return {
                "content": [
                    {"type": "text", "text": json.dumps(payload)},
                    {"type": "image", "data": base64.b64encode(outbound_jpeg(rt, frame)[0]).decode("ascii"), "mimeType": "image/jpeg"},
                ]
            }

        except (OSError, RuntimeError, ValueError) as exc:
            payload.pop("frame", None)
            payload["snapshot_error"] = type(exc).__name__
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

    async def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        canonical = "seatbox_ax" if name == "seatbox_ax_state" else name
        if canonical not in _TOOL_BY_NAME:
            raise ValueError(f"Unknown tool: {name}")
        args_ok, args_err = validate_tool_args(name, args)
        if not args_ok:
            return {"content": [{"type": "text", "text": json.dumps({
                "ok": False,
                "status": "failed",
                "error": f"invalid_arguments:{args_err}",
            })}]}
        try:
            if canonical not in {"seatbox_seat_create", "seatbox_seat_close", "seatbox_seat_list"}:
                rt, _ = self._get_runtime(args.get("seat_id"))
                policy = rt.executor.policy
                needs_image = canonical in {"seatbox_snapshot", "seatbox_locate", "seatbox_run_subtask"} or (
                    canonical == "seatbox_batch" and args.get("snapshot_after", True)
                )
                if (needs_image or canonical in {"seatbox_ax", "seatbox_dom", "seatbox_windows", "seatbox_focus",
                                                  "seatbox_procedure_run"}) and not policy.allow_observe:
                    return _blocked("observation_disabled_by_policy")
                if needs_image and not policy.allow_image_egress:
                    return _blocked("image_egress_disabled_by_policy")
                if canonical in {"seatbox_focus", "seatbox_procedure_run", "seatbox_run_subtask", "seatbox_set_value"}:
                    if not policy.allow_input:
                        return _blocked("input_disabled_by_policy")
                    assert rt.baton is not None
                    allowed, reason = rt.baton.check_agent_allowed()
                    if not allowed:
                        return _blocked(reason)
            return await self._dispatch_tool(canonical, args)
        except (ValueError, TypeError, OverflowError) as exc:
            return {"content": [{"type": "text", "text": json.dumps({
                "ok": False, "status": "failed", "error": f"invalid_arguments:{type(exc).__name__}",
            })}]}
        except KeyError as exc:
            err = str(exc).strip("'")
            if err.startswith("seat_not_found:"):
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False,
                    "status": "absent",
                    "error": err,
                })}]}
            raise

    async def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "seatbox_seat_create":
            cfg = SeatConfig(
                width=int(args.get("width", 1920)),
                height=int(args.get("height", 1080)),
                scale=float(args.get("scale", 1.0)),
                transform=str(args.get("transform", "normal")),
                enable_atspi=bool(args.get("enable_atspi", True)),
                seat_id=args.get("seat_id"),
            )
            res = await self.sessions.create_seat(cfg)
            return {"content": [{"type": "text", "text": json.dumps(res)}]}
        if name == "seatbox_seat_list":
            return {"content": [{"type": "text", "text": json.dumps({"ok": True, "seats": self.sessions.list_seats()})}]}
        if name == "seatbox_seat_close":
            res = await self.sessions.close_seat(str(args.get("seat_id") or ""))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}
        if name == "seatbox_procedure_list":
            store = self.store
            return {"content": [{"type": "text", "text": json.dumps({"ok": True, "path": str(store.path), "procedures": store.list_summaries()})}]}
        if name == "seatbox_procedure_save":
            store = self.store
            raw_proc = args.get("procedure")
            if not isinstance(raw_proc, dict):
                return {"content": [{"type": "text", "text": json.dumps({"ok": False, "status": "failed", "error": "procedure must be a JSON object"})}]}
            try:
                proc = procedure_from_dict(raw_proc)
                store.save(proc)
            except ValueError as exc:
                return {"content": [{"type": "text", "text": json.dumps({"ok": False, "status": "failed", "error": str(exc)})}]}
            return {"content": [{"type": "text", "text": json.dumps({"ok": True, "status": "saved", "name": proc.name, "path": str(store.path)})}]}
        if name == "seatbox_procedure_run":
            store = self.store
            proc_name = str(args.get("name") or "")
            proc = store.get(proc_name)
            if proc is None:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "absent", "procedure": proc_name, "fallback_to_planner": True, "error": f"procedure_not_found:{proc_name}",
                })}]}
            rt_for_proc, seat_arg = self._get_runtime(args.get("seat_id"))
            cdp_url = rt_for_proc.executor.browser_url
            needs_native = any(step.action_type.strip().lower() in {"press", "hotkey"} for step in proc.steps)
            if seat_arg == "host" and (not cdp_url or needs_native):
                await self._ensure_started()
            router = ActionRouter(
                rt_for_proc.executor.router.ordered_adapters(mode="semantic_only"), mode="semantic_only",
            )
            runner = ProcedureRunner(rt_for_proc.executor, router=router)
            ctx = ActionContext(
                seat_id=seat_arg,
                app_filter=args.get("app"),
                cdp_url=cdp_url or None,
                runtime=rt_for_proc,
            )
            res = await runner.run(
                proc,
                params=dict(args.get("params") or {}),
                current_app_class=str(args.get("current_app_class") or ""),
                current_app_version=str(args.get("current_app_version") or ""),
                ctx=ctx,
            )
            # Persist updated success_count or drift_invalidated atomically
            store.save(proc)
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_dom":
            rt, _ = self._get_runtime(args.get("seat_id"))
            if not rt.executor.browser_url:
                return _blocked("browser_not_configured_for_seat")
            res = await rt.executor.browser.snapshot_dom(
                rt.executor.browser_url,
                max_elements=int(args.get("max_elements", 120)),
                max_chars=int(args.get("max_chars", 4000)),
                include_hidden=bool(args.get("include_hidden", False)),
            )
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        seat_id = args.get("seat_id")
        if not seat_id or str(seat_id).strip() == "host":
            await self._ensure_started()
        if name == "seatbox_snapshot":
            return await self._handle_snapshot(args)
        if name == "seatbox_batch":
            return await self._handle_batch(args)

        if name == "seatbox_windows":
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

        if name == "seatbox_focus":
            if args.get("workspace"):
                res = self.client.hypr.switch_workspace(args["workspace"])
                expected_addr = None
            else:
                res = self.client.hypr.focus_window(
                    address=args.get("address"),
                    window_class=args.get("window_class"),
                    title=args.get("title"),
                )
                expected_addr = res.get("address") or (res.get("window") or {}).get("address")
            if res.get("ok"):
                sync_info = await self.executor.sync_after_focus(expected_addr)
                self._last_hash = ""
                res = {**res, **sync_info}
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name in ("seatbox_ax", "seatbox_ax_state"):
            rt, seat_key = self._get_runtime(seat_id)
            win = rt.client.hypr.active_window() if rt.client.hypr.available else {}
            ax_res = rt.ax.snapshot_atspi(app_filter=args.get("app"), disable_diff=bool(args.get("disable_diff", False)))
            return {"content": [{"type": "text", "text": json.dumps({"seat_id": seat_key, "active_window": win, "ax": ax_res})}]}

        if name == "seatbox_run_subtask":
            rt, seat_key = self._get_runtime(seat_id)
            sub = SeatboxAgent(
                config=AgentConfig(
                    allowed_api_hosts=rt.executor.policy.allowed_api_hosts,
                    model=str(args.get("model") or default_model_name()),
                    include_ax=bool(args.get("include_ax", False)),
                    max_turns=int(args.get("max_turns", 15)),
                ),
                runtime=rt,
            )
            try:
                res = await sub.run(str(args["goal"]))
            except httpx.HTTPError as exc:
                res = {"ok": False, "status": "unavailable", "error": f"subtask_endpoint_error:{type(exc).__name__}"}
            finally:
                self._set_last_hash(seat_key, "")
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_resume":
            rt, _seat_key = self._get_runtime(seat_id)
            res = rt.resume_after_takeover(str(args["observation_id"]))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_baton_pause":
            rt, _seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            res = await rt.baton.request_human(str(args["reason"]), str(args.get("note", "")))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_baton_resume":
            rt, _seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            res = rt.baton.resume_agent(str(args["observation_id"]))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_set_value":
            rt, _seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            b_ok, b_err = rt.baton.check_agent_allowed()
            if not b_ok:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "blocked", "type": "set_value", "error": b_err, "reason": "human_baton_hold",
                })}]}
            obs_id = args.get("observation_id")
            if obs_id:
                obs_ok, obs_err = rt.validate_observation(str(obs_id))
                if not obs_ok:
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "blocked", "type": "set_value", "error": obs_err,
                    })}]}
            cmd = {"type": "set_value", "value": str(args["value"])}
            for k in ("target", "element_id", "app"):
                if k in args and args[k] is not None:
                    cmd[k] = args[k]
            try:
                res = await rt.executor.execute(cmd)
            except UserInputConflict as exc:
                res = {"ok": False, "status": "interrupted", "interrupted": True, "error": str(exc)}
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_locate":
            rt, seat_key = self._get_runtime(seat_id)
            obs_id = args.get("observation_id")
            if obs_id:
                obs_ok, obs_err = rt.validate_observation(str(obs_id))
                if not obs_ok:
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "blocked", "seat_id": seat_key, "error": obs_err,
                    })}]}
            crop_arg = args.get("crop")
            crop_rect = tuple(int(v) for v in crop_arg) if isinstance(crop_arg, list) and len(crop_arg) == 4 else None
            win = args.get("window") if isinstance(args.get("window"), dict) else (
                rt.client.hypr.active_window() if rt.client.hypr.available else None
            )
            loc = await self.pointing.locate(
                str(args["description"]),
                runtime=rt,
                window=win,
                crop_rect=crop_rect,
                corroborate=bool(args.get("corroborate", False)),
                provider=str(args.get("provider") or "auto"),
            )
            loc["seat_id"] = seat_key
            return {"content": [{"type": "text", "text": json.dumps(loc)}]}

        if name == "seatbox_timing":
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
                try:
                    line = await reader.readline()
                except ValueError:
                    send({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Request too large"}})
                    continue
                if not line:
                    break
                try:
                    req = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                    send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
                    continue
                if (not isinstance(req, dict) or not isinstance(req.get("method"), str)
                        or not isinstance(req.get("params", {}), dict)):
                    send({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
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
                            "serverInfo": {"name": "seatbox", "version": __version__},
                        },
                    })
                elif method == "notifications/initialized":
                    continue
                elif method == "tools/list":
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tools}})
                elif method == "tools/call":
                    try:
                        tool_name = params.get("name", "")
                        if tool_name == "seatbox_ax_state":
                            tool_name = "seatbox_ax"
                        if not any(tool_name == t["name"] for t in self.tools):
                            send({"jsonrpc": "2.0", "id": req_id, "result": {"isError": True,
                                  "content": [{"type": "text", "text": "Unknown tool or disabled by server"}]}})
                            continue
                        res = await self._call_tool(tool_name, params.get("arguments", {}))
                        send({"jsonrpc": "2.0", "id": req_id, "result": res})
                    except Exception as e:
                        send({"jsonrpc": "2.0", "id": req_id, "result": {"isError": True, "content": [{"type": "text", "text": f"Tool failed ({type(e).__name__})"}]}})
                elif req_id is not None:
                    send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
        finally:
            try:
                await self.sessions.close_all_isolated()
            finally:
                await self._rt.close()
