"""Low-latency stdio MCP server exposing Seatbox-Linux primitives to any MCP-compatible client."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import sys
from typing import Any

import httpx

from . import __version__
from .adapters.atspi_adapter import AtspiSemanticAdapter
from .adapters.browser_cdp import BrowserCdpAdapter
from .adapters.vision_pointing import VisionPointingAdapter
from .agent import AgentConfig, SeatboxAgent, default_model_name
from .chunk_planner import ChunkPlanner, _parse_steps_list
from .contracts import make_batch_result
from .fast_actor import ActorStep, FastActor
from .input_guard import UserInputConflict
from .overlay import OverlayClient
from .policy import resolve_live_api_key, validate_live_ws_endpoint
from .procedures import ProcedureRunner, ProcedureStore, procedure_from_dict
from .router import ActionContext, ActionRouter
from .runtime import SeatboxRuntime, build_runtime
from .safety_guard import ActionSafetyGuard
from .seat import SeatConfig
from .session_registry import SessionRegistry
from .timing import monotonic_ms


TOOLS = [
    {
        "name": "seatbox_snapshot",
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
                "disable_diff": {"default": False, "type": "boolean"},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id (omit for default host runtime)."},
            },
        },
    },
    {
        "name": "seatbox_batch",
        "description": "Preflight an ordered input batch, stop on failure, and optionally return a new observation with a screenshot and accessibility diff. Returns contract_version '2' with additive v3 receipt fields (ok, status, verified, route, observation_in, observation_out, predicate, planner_calls, image_bytes, elapsed_ms, failed_step, completed_prefix, skipped_suffix, rolled_back=false). Note: launch is disabled by default (SecurityPolicy). Supported action types: move, click, double_click, right_click, middle_click, drag, scroll, scroll_until, text, paste, clipboard_read, press, hotkey, hold, release, sleep, focus_window, switch_workspace, launch, vfs, set_value, activate, ensure_checked, select_option, set_numeric, grab_focus, navigate, set_input_files, terminal_run, wait_until.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {"type": "array", "items": {"type": "object"}},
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
                "model": {"type": "string", "default": ""},
                "api_base": {"type": "string", "default": ""},
                "api_key": {"type": "string", "default": "", "description": "Optional explicit API key override; omit to use endpoint-bound env credentials."},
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
                "cdp_url": {"type": "string", "description": "Loopback CDP URL (e.g. http://127.0.0.1:9222); optional if seat_id has a running Chromium."},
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
                "store_path": {"type": "string", "description": "Optional override path to procedures.json."},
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
                "store_path": {"type": "string", "description": "Optional override path to procedures.json."},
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
                "cdp_url": {"type": "string"},
                "app": {"type": "string"},
                "seat_id": {"type": "string"},
                "store_path": {"type": "string"},
            },
            "required": ["name", "current_app_class", "current_app_version"],
        },
    },
    {
        "name": "seatbox_timing",
        "description": "Return multi-stage latency telemetry (capture, TurboJPEG encode, execution, actions/min).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "seatbox_run_chunk",
        "description": "Execute a multi-step local FastActor micro-plan (click, click_many, fill_many, type_text, hotkey, key, drag, draw_path, hold_and_track, watch_trigger, hold_key, scroll, wait_settle, annotate) using 18ms in-process FastOCR -> local Vulkan KV-cached VLM fallback, CAP_DIFF settle, self-masked Glass HUD overlay, and Review Pause safety guard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "object"},
                    "minItems": 1,
                    "description": "Ordered list of ActorStep dicts (e.g. {kind:'click_many', targets:[...]}, {kind:'fill_many', fields:[[label, val], ...]}, {kind:'drag', target:'A', drag_to:'B'}, {kind:'wait_settle'}).",
                },
                "window": {
                    "type": "string",
                    "description": "Optional Hyprland window title/class substring to auto-scope region capture.",
                },
                "region": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional default [x, y, w, h] screen pixel region for steps without a per-step region.",
                },
                "overlay": {"type": "boolean", "default": True},
                "safety_mode": {"type": "string", "enum": ["block", "countdown_cancel"], "default": "block"},
                "approval_token": {"type": "string", "description": "One-time approval token issued out-of-band by a human (never returned to MCP callers)."},
                "takeover_policy": {
                    "type": "string",
                    "enum": ["mouse_and_keyboard", "keyboard_only", "off"],
                    "default": "mouse_and_keyboard",
                },
                "verify_effects": {"type": "boolean", "default": True},
                "use_fast_ocr": {"type": "boolean", "default": True},
                "pointing_url": {"type": "string"},
                "pointing_model": {"type": "string"},
                "planner_model": {
                    "type": "string",
                    "description": "Optional live model override when transport is 'live-gemini' or 'live-openai'.",
                },
                "planner_api_key": {
                    "type": "string",
                    "description": "Optional explicit API key override for live transports; omit to use endpoint-bound env credentials.",
                },
                "max_duration_s": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 600,
                    "default": 240,
                    "description": "Maximum duration in seconds for a live WebSocket session (1..600).",
                },
                "transport": {
                    "type": "string",
                    "enum": ["http", "live-gemini", "live-openai"],
                    "default": "http",
                    "description": "Execution transport ('http' runs local FastActor chunk; 'live-gemini' / 'live-openai' routes through LiveOmniSession).",
                },
                "profile": {
                    "type": "string",
                    "enum": ["desktop", "realtime"],
                    "default": "desktop",
                    "description": "Execution profile ('desktop' for concise real-world desktop control; 'realtime' for 60-FPS real-time controllers).",
                },
                "live_url": {
                    "type": "string",
                    "default": "",
                    "description": "Optional WebSocket URL override when transport is 'live-gemini' or 'live-openai'.",
                },
                "seat_id": {"type": "string"},
            },
            "required": ["steps"],
        },
    },
    {
        "name": "seatbox_annotate",
        "description": "Render or clear live native Wayland Glass HUD overlay elements (status pill, neon bounding box, Glass sticky-note card, agent cursor) that automatically self-mask during screen capture.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["card", "box", "status", "cursor", "clear", "clear_boxes", "clear_cards", "hide", "show"],
                },
                "text": {"type": "string", "default": ""},
                "state": {"type": "string", "enum": ["working", "review", "paused", "done"], "default": "working"},
                "color": {"type": "string", "enum": ["cyan", "red", "green", "amber"], "default": "cyan"},
                "rect": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "[x, y, w, h] for card or [x1, y1, x2, y2] for box.",
                },
                "point": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "[x, y] screen pixel coordinates for cursor.",
                },
                "seat_id": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "seatbox_do",
        "description": "Execute a natural-language desktop instruction through Tier-0 <1ms instant grammar (scroll, tabs, hotkeys, click, drag, fill, focus, repeat — 0 LLM calls) or Tier-1 split-brain ChunkPlanner, supporting live, dry_run (Glass HUD preview, 0 clicks), and guide (Glass HUD explanation cards, 0 clicks) modes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {"type": "string"},
                "mode": {"type": "string", "enum": ["live", "dry_run", "guide"], "default": "live"},
                "window": {"type": "string"},
                "region": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "overlay": {"type": "boolean", "default": True},
                "safety_mode": {"type": "string", "enum": ["block", "countdown_cancel"], "default": "block"},
                "approval_token": {"type": "string", "description": "One-time approval token issued out-of-band by a human (never returned to MCP callers)."},
                "takeover_policy": {
                    "type": "string",
                    "enum": ["mouse_and_keyboard", "keyboard_only", "off"],
                    "default": "mouse_and_keyboard",
                },
                "verify_effects": {"type": "boolean", "default": True},
                "planner_cli": {"type": "string", "enum": ["auto", "claude", "codex", "opencode", "agy", "off"]},
                "planner_url": {"type": "string"},
                "planner_model": {"type": "string"},
                "planner_api_key": {"type": "string"},
                "pointing_url": {"type": "string"},
                "pointing_model": {"type": "string"},
                "transport": {
                    "type": "string",
                    "enum": ["http", "live-gemini", "live-openai"],
                    "default": "http",
                    "description": "Planner transport ('http' uses ChunkPlanner; 'live-gemini' / 'live-openai' streams through LiveOmniSession).",
                },
                "profile": {
                    "type": "string",
                    "enum": ["desktop", "realtime"],
                    "default": "desktop",
                    "description": "Execution profile ('desktop' for concise real-world desktop control; 'realtime' for 60-FPS real-time controllers).",
                },
                "live_url": {
                    "type": "string",
                    "default": "",
                    "description": "Optional WebSocket URL override when transport is 'live-gemini' or 'live-openai'.",
                },
                "max_duration_s": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 600,
                    "default": 240,
                    "description": "Maximum duration in seconds for a live WebSocket session (1..600).",
                },
                "max_rounds": {"type": "integer", "default": 4},
                "seat_id": {"type": "string"},
            },
            "required": ["instruction"],
        },
    },
]


_TOOL_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOLS}


def _json_type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) in (int, float) and math.isfinite(float(value))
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
        if val is None or key not in props:
            continue
        spec = props[key]
        expected_type = spec.get("type")
        if expected_type and not _json_type_matches(val, expected_type):
            return False, f"argument '{key}' must be of type {expected_type}"
        if "enum" in spec and val not in spec["enum"]:
            return False, f"argument '{key}' must be one of {spec['enum']}"
        if expected_type in ("number", "integer"):
            if "minimum" in spec and float(val) < float(spec["minimum"]):
                return False, f"argument '{key}' must be >= {spec['minimum']}"
            if "maximum" in spec and float(val) > float(spec["maximum"]):
                return False, f"argument '{key}' must be <= {spec['maximum']}"
        if expected_type == "array":
            if "minItems" in spec and len(val) < int(spec["minItems"]):
                return False, f"argument '{key}' requires at least {spec['minItems']} items"
            if "maxItems" in spec and len(val) > int(spec["maxItems"]):
                return False, f"argument '{key}' accepts at most {spec['maxItems']} items"
            item_type = (spec.get("items") or {}).get("type")
            if item_type and any(not _json_type_matches(it, item_type) for it in val):
                return False, f"argument '{key}' items must be of type {item_type}"
    return True, ""


def _sanitize_mcp_review_prompt(rp: Any) -> Any:
    """Strip live approval tokens before returning Review Pause payloads to MCP LLM callers."""
    if not isinstance(rp, dict):
        return rp
    cleaned = {k: v for k, v in rp.items() if k != "approval_token"}
    cleaned["approval_required"] = True
    cleaned["resume_hint"] = (
        f"Blocked awaiting out-of-band human approval for "
        f"'{rp.get('action_type', 'action')}' on '{rp.get('target', '')}' "
        "(confirm via local Seatbox Review UI / CLI)."
    )
    return cleaned


class SeatboxMCPServer:
    def __init__(self) -> None:
        self._rt = build_runtime()
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor
        self.sessions = SessionRegistry(self._rt)
        self.cdp = BrowserCdpAdapter()
        self.pointing = VisionPointingAdapter()
        self._overlays: dict[str, OverlayClient] = {}
        self._started = False
        self._last_hash = ""

    async def _get_overlay(self, seat_key: str, rt: SeatboxRuntime) -> OverlayClient | None:
        ov = self._overlays.get(seat_key)
        if ov is not None and ov.running:
            return ov
        env = dict(rt.client.env) if getattr(rt.client, "env", None) else None
        ov = OverlayClient(env=env)
        if await ov.start():
            self._overlays[seat_key] = ov
            return ov
        return None

    @staticmethod
    def _parse_actor_steps(raw_steps: list[dict[str, Any]], default_region: tuple[int, int, int, int] | None) -> list[ActorStep]:
        return _parse_steps_list(raw_steps, default_region)

    async def _run_live_session(
        self,
        actor: FastActor,
        *,
        goal: str,
        transport: str,
        live_url: str = "",
        model: str = "",
        api_key: str = "",
        max_duration_s: float | None = None,
        region: tuple[int, int, int, int] | None = None,
        seat_key: str = "host",
        allowed_api_hosts: tuple[str, ...] | None = None,
        profile: str = "desktop",
    ) -> dict[str, Any]:
        if transport not in ("live-gemini", "live-openai"):
            return {
                "ok": False,
                "status": "failed",
                "seat_id": seat_key,
                "error": f"invalid_arguments:unsupported transport '{transport}'",
            }
        clean_url = str(live_url or "").strip()
        if clean_url:
            ep_ok, ep_err = validate_live_ws_endpoint(clean_url, allowed_hosts=allowed_api_hosts)
            if not ep_ok:
                status = "blocked" if ep_err.startswith("disallowed_") else "failed"
                err_out = ep_err if status == "blocked" else f"invalid_arguments:{ep_err}"
                return {
                    "ok": False,
                    "status": status,
                    "seat_id": seat_key,
                    "transport": transport,
                    "error": err_out,
                }
        elif allowed_api_hosts is not None:
            default_url = (
                "wss://generativelanguage.googleapis.com/ws/"
                "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
                if transport == "live-gemini"
                else "wss://api.openai.com/v1/realtime"
            )
            ep_ok, ep_err = validate_live_ws_endpoint(default_url, allowed_hosts=allowed_api_hosts)
            if not ep_ok:
                return {
                    "ok": False,
                    "status": "blocked",
                    "seat_id": seat_key,
                    "transport": transport,
                    "error": ep_err,
                }

        duration_s = 240.0
        if max_duration_s is not None:
            try:
                duration_s = float(max_duration_s)
            except (TypeError, ValueError):
                return {
                    "ok": False,
                    "status": "failed",
                    "seat_id": seat_key,
                    "transport": transport,
                    "error": "invalid_arguments:max_duration_s must be a number between 1 and 600",
                }
            if not math.isfinite(duration_s) or duration_s < 1.0 or duration_s > 600.0:
                return {
                    "ok": False,
                    "status": "failed",
                    "seat_id": seat_key,
                    "transport": transport,
                    "error": "invalid_arguments:max_duration_s must be between 1 and 600",
                }

        protocol = "gemini_live" if transport == "live-gemini" else "openai_realtime"
        resolved_key = resolve_live_api_key(transport, clean_url, str(api_key or ""))
        try:
            from .live_session import LiveOmniConfig, LiveOmniSession

            cfg = LiveOmniConfig(
                protocol=protocol,  # type: ignore[arg-type]
                url=clean_url,
                model=str(model or "").strip(),
                api_key=resolved_key,
                max_duration_s=duration_s,
                profile="realtime" if profile == "realtime" else "desktop",
            )
            session = LiveOmniSession(actor, cfg, region=region)
            try:
                res = await session.run(goal)
            finally:
                await session.close()
        except ImportError as exc:
            return {
                "ok": False,
                "status": "unavailable",
                "seat_id": seat_key,
                "transport": transport,
                "error": f"missing_dependency: {exc}",
            }
        return {
            "ok": res.ok,
            "status": "completed" if res.ok else res.stop_reason,
            "seat_id": seat_key,
            "profile": res.telemetry.get("profile", profile),
            "transport": transport,
            "capabilities": res.telemetry.get("capabilities", ["screen", "audio", "input"]),
            "protocol": res.protocol,
            "model": res.model,
            "done": res.done,
            "summary": res.summary,
            "elapsed_s": res.elapsed_s,
            "frames_sent": res.frames_sent,
            "audio_chunks_sent": res.audio_chunks_sent,
            "tool_calls": res.tool_calls,
            "barge_ins": res.barge_ins,
            "reconnects": res.reconnects,
            "stop_reason": res.stop_reason,
            "error": res.error,
            "memory": res.memory,
            "visual_memory_keys": res.visual_memory_keys,
            "telemetry": res.telemetry,
        }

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
                self._rt.release_owner()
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
        fid = target_rt.fence.next_frame_id()
        ov = self._overlays.get(seat_key)
        mask_ctx = ov.self_masked() if (ov is not None and ov.running) else contextlib.nullcontext()
        async with mask_ctx:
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
                {"type": "image", "data": base64.b64encode(frame.jpeg_bytes).decode("ascii"), "mimeType": "image/jpeg"},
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
                {"type": "image", "data": base64.b64encode(frame.jpeg_bytes).decode("ascii"), "mimeType": "image/jpeg"},
            ]
        }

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
            return await self._dispatch_tool(name, args)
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
            store = ProcedureStore(args.get("store_path"))
            return {"content": [{"type": "text", "text": json.dumps({"ok": True, "path": str(store.path), "procedures": store.list_summaries()})}]}
        if name == "seatbox_procedure_save":
            store = ProcedureStore(args.get("store_path"))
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
            store = ProcedureStore(args.get("store_path"))
            proc_name = str(args.get("name") or "")
            proc = store.get(proc_name)
            if proc is None:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "absent", "procedure": proc_name, "fallback_to_planner": True, "error": f"procedure_not_found:{proc_name}",
                })}]}
            seat_arg = args.get("seat_id")
            cdp_url = str(args.get("cdp_url") or "").strip()
            if not cdp_url and seat_arg:
                handle = self.sessions.seat_manager.attach(str(seat_arg))
                if handle is not None and getattr(handle, "cdp_port", 0):
                    cdp_url = f"http://127.0.0.1:{int(handle.cdp_port)}"
            rt_for_proc = self.sessions.get(str(seat_arg).strip()) if (seat_arg and str(seat_arg).strip() != "host") else self._rt
            router = ActionRouter([self.cdp, AtspiSemanticAdapter(ax=rt_for_proc.ax)], mode="semantic_only")
            runner = ProcedureRunner(rt_for_proc.executor, router=router)
            ctx = ActionContext(
                seat_id=(str(seat_arg).strip() if seat_arg else "host"),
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
            seat_id_arg = args.get("seat_id")
            cdp_url = str(args.get("cdp_url") or "").strip()
            if not cdp_url and seat_id_arg:
                handle = self.sessions.seat_manager.attach(str(seat_id_arg))
                if handle is not None and getattr(handle, "cdp_port", 0):
                    cdp_url = f"http://127.0.0.1:{int(handle.cdp_port)}"
            res = await self.cdp.snapshot_dom(
                cdp_url,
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
            rt, _seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            b_ok, b_err = rt.baton.check_agent_allowed()
            if not b_ok:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "blocked", "type": "run_subtask", "error": b_err, "reason": "human_baton_hold",
                })}]}
            sub = SeatboxAgent(
                config=AgentConfig(
                    api_base=str(args.get("api_base") or ""),
                    api_key=str(args.get("api_key") or ""),
                    model=str(args.get("model") or default_model_name()),
                    include_ax=bool(args.get("include_ax", False)),
                    max_turns=int(args.get("max_turns", 15)),
                ),
                runtime=rt,
            )
            try:
                res = await sub.run(str(args["goal"]))
            except httpx.HTTPError as exc:
                res = {"ok": False, "status": "unavailable", "error": f"subtask_endpoint_error: {exc}"}
            self._last_hash = ""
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

        if name == "seatbox_run_chunk":
            rt, seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            b_ok, b_err = rt.baton.check_agent_allowed()
            if not b_ok:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "blocked", "seat_id": seat_key, "error": b_err, "reason": "human_baton_hold",
                })}]}
            default_reg: tuple[int, int, int, int] | None = None
            reg_arg = args.get("region")
            if isinstance(reg_arg, list) and len(reg_arg) == 4:
                default_reg = (int(reg_arg[0]), int(reg_arg[1]), int(reg_arg[2]), int(reg_arg[3]))
            elif args.get("window") and rt.client.hypr.available:
                win = rt.client.hypr.find_window(window=str(args["window"]))
                if win:
                    at = win.get("at") or [0, 0]
                    sz = win.get("size") or [0, 0]
                    if int(sz[0]) > 0 and int(sz[1]) > 0:
                        default_reg = (int(at[0]), int(at[1]), int(sz[0]), int(sz[1]))
            use_overlay = bool(args.get("overlay", seat_key == "host"))
            ov = await self._get_overlay(seat_key, rt) if use_overlay else None
            safety = ActionSafetyGuard(
                review_mode=str(args.get("safety_mode") or "block"),
                approval_token=str(args.get("approval_token") or ""),
            )
            actor = FastActor(
                rt.client,
                overlay=ov,
                safety=safety,
                pointing_url=args.get("pointing_url"),
                pointing_model=args.get("pointing_model"),
                use_fast_ocr=bool(args.get("use_fast_ocr", True)),
                takeover_policy=str(args.get("takeover_policy") or "mouse_and_keyboard"),
                verify_effects=bool(args.get("verify_effects", True)),
            )
            raw_steps = list(args.get("steps") or [])
            transport = str(args.get("transport") or "http").strip()
            if transport in ("live-gemini", "live-openai"):
                goal = str(args.get("instruction") or args.get("goal") or "").strip()
                if not goal:
                    goal = f"Execute desktop action chunk: {json.dumps(raw_steps, ensure_ascii=False)}"
                allowed_hosts = getattr(getattr(rt.executor, "policy", None), "allowed_api_hosts", None)
                payload = await self._run_live_session(
                    actor,
                    goal=goal,
                    transport=transport,
                    live_url=str(args.get("live_url") or ""),
                    model=str(args.get("planner_model") or ""),
                    api_key=str(args.get("planner_api_key") or ""),
                    max_duration_s=args.get("max_duration_s"),
                    region=default_reg,
                    seat_key=seat_key,
                    allowed_api_hosts=allowed_hosts,
                    profile=str(args.get("profile") or "desktop"),
                )
                return {"content": [{"type": "text", "text": json.dumps(payload)}]}
            steps = self._parse_actor_steps(raw_steps, default_reg)
            run_res = await actor.run_chunk(steps)
            payload = {
                "ok": run_res.ok,
                "status": run_res.status,
                "seat_id": seat_key,
                "total_ms": run_res.total_ms,
                "clicks_executed": run_res.clicks_executed,
                "fast_ocr_hits": run_res.fast_ocr_hits,
                "vlm_calls": run_res.vlm_calls,
                "kv_cache_hits": run_res.kv_cache_hits,
                "steering_message": run_res.steering_message,
                "review_prompt": _sanitize_mcp_review_prompt(run_res.review_prompt),
                "takeover": run_res.takeover,
                "privacy_masked_rects": run_res.privacy_masked_rects,
                "effect_warnings": run_res.effect_warnings,
                "steps": [
                    {
                        "index": s.index,
                        "kind": s.kind,
                        "status": s.status,
                        "elapsed_ms": s.elapsed_ms,
                        "detail": s.detail,
                    }
                    for s in run_res.steps
                ],
            }
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        if name == "seatbox_annotate":
            rt, seat_key = self._get_runtime(seat_id)
            ov = await self._get_overlay(seat_key, rt)
            if ov is None:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "unavailable", "seat_id": seat_key, "error": "overlay_unavailable",
                })}]}
            act = str(args["action"])
            rect = args.get("rect")
            pt = args.get("point")
            text = str(args.get("text") or "")
            if act == "card":
                if not (isinstance(rect, list) and len(rect) == 4):
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "failed", "error": "card requires rect=[x,y,w,h]",
                    })}]}
                await ov.card(float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]), text)
            elif act == "box":
                if not (isinstance(rect, list) and len(rect) == 4):
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "failed", "error": "box requires rect=[x1,y1,x2,y2]",
                    })}]}
                await ov.box(
                    float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]),
                    color=str(args.get("color") or "cyan"), label=text,
                )
            elif act == "status":
                await ov.status(str(args.get("state") or "working"), text)
            elif act == "cursor":
                if not (isinstance(pt, list) and len(pt) == 2):
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "failed", "error": "cursor requires point=[x,y]",
                    })}]}
                await ov.cursor(float(pt[0]), float(pt[1]))
            elif act == "clear":
                await ov.clear()
            elif act == "clear_boxes":
                await ov.clear_boxes()
            elif act == "clear_cards":
                await ov.clear_cards()
            elif act == "hide":
                await ov.hide()
            elif act == "show":
                await ov.show()
            return {"content": [{"type": "text", "text": json.dumps({
                "ok": True, "status": "ready", "seat_id": seat_key, "action": act,
            })}]}

        if name == "seatbox_do":
            rt, seat_key = self._get_runtime(seat_id)
            mode = str(args.get("mode") or "live")
            if mode == "live":
                assert rt.baton is not None
                b_ok, b_err = rt.baton.check_agent_allowed()
                if not b_ok:
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "blocked", "seat_id": seat_key, "error": b_err, "reason": "human_baton_hold",
                    })}]}
            default_reg = None
            reg_arg = args.get("region")
            if isinstance(reg_arg, list) and len(reg_arg) == 4:
                default_reg = (int(reg_arg[0]), int(reg_arg[1]), int(reg_arg[2]), int(reg_arg[3]))
            elif args.get("window") and rt.client.hypr.available:
                win = rt.client.hypr.find_window(window=str(args["window"]))
                if win:
                    at = win.get("at") or [0, 0]
                    sz = win.get("size") or [0, 0]
                    if int(sz[0]) > 0 and int(sz[1]) > 0:
                        default_reg = (int(at[0]), int(at[1]), int(sz[0]), int(sz[1]))
            use_overlay = bool(args.get("overlay", seat_key == "host"))
            ov = await self._get_overlay(seat_key, rt) if use_overlay else None
            transport = str(args.get("transport") or "http").strip()
            if transport in ("live-gemini", "live-openai"):
                if mode != "live":
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False,
                        "status": "failed",
                        "seat_id": seat_key,
                        "transport": transport,
                        "mode": mode,
                        "error": "invalid_arguments:live transport requires mode='live'",
                    })}]}
                live_actor = FastActor(
                    rt.client,
                    overlay=ov,
                    safety=ActionSafetyGuard(
                        review_mode=str(args.get("safety_mode") or "block"),
                        approval_token=str(args.get("approval_token") or ""),
                    ),
                    pointing_url=args.get("pointing_url"),
                    pointing_model=args.get("pointing_model"),
                    takeover_policy=str(args.get("takeover_policy") or "mouse_and_keyboard"),
                    verify_effects=bool(args.get("verify_effects", True)),
                )
                ws_url = str(args.get("live_url") or "").strip()
                planner_url_arg = str(args.get("planner_url") or "").strip()
                if not ws_url and planner_url_arg.startswith(("ws://", "wss://")):
                    ws_url = planner_url_arg
                allowed_hosts = getattr(getattr(rt.executor, "policy", None), "allowed_api_hosts", None)
                live_payload = await self._run_live_session(
                    live_actor,
                    goal=str(args["instruction"]),
                    transport=transport,
                    live_url=ws_url,
                    model=str(args.get("planner_model") or ""),
                    api_key=str(args.get("planner_api_key") or ""),
                    max_duration_s=args.get("max_duration_s"),
                    region=default_reg,
                    seat_key=seat_key,
                    allowed_api_hosts=allowed_hosts,
                    profile=str(args.get("profile") or "desktop"),
                )
                return {"content": [{"type": "text", "text": json.dumps(live_payload)}]}
            planner = ChunkPlanner(
                rt.client,
                overlay=ov,
                safety=ActionSafetyGuard(
                    review_mode=str(args.get("safety_mode") or "block"),
                    approval_token=str(args.get("approval_token") or ""),
                ),
                planner_url=args.get("planner_url"),
                planner_api_key=args.get("planner_api_key"),
                planner_model=args.get("planner_model"),
                planner_cli=args.get("planner_cli"),
                pointing_url=args.get("pointing_url"),
                pointing_model=args.get("pointing_model"),
                takeover_policy=str(args.get("takeover_policy") or "mouse_and_keyboard"),
                verify_effects=bool(args.get("verify_effects", True)),
                profile="realtime" if str(args.get("profile") or "desktop") == "realtime" else "desktop",
                realtime=(str(args.get("profile") or "desktop") == "realtime"),
            )
            do_res = await planner.execute(
                str(args["instruction"]),
                mode=mode,
                region=default_reg,
                max_rounds=int(args.get("max_rounds", 4)),
            )
            return {"content": [{"type": "text", "text": json.dumps({
                "ok": do_res.ok,
                "status": do_res.status,
                "profile": do_res.profile,
                "transport": do_res.transport,
                "capabilities": do_res.capabilities,
                "mode": do_res.mode,
                "route": do_res.route,
                "reply": do_res.reply,
                "seat_id": seat_key,
                "total_ms": do_res.total_ms,
                "planner_calls": do_res.planner_calls,
                "clicks_executed": do_res.clicks_executed,
                "fast_ocr_hits": do_res.fast_ocr_hits,
                "vlm_calls": do_res.vlm_calls,
                "kv_cache_hits": do_res.kv_cache_hits,
                "planned_steps": do_res.planned_steps,
                "review_prompt": _sanitize_mcp_review_prompt(do_res.review_prompt),
                "takeover": do_res.takeover,
                "effect_warnings": do_res.effect_warnings,
                "guide_boxes": do_res.guide_boxes,
                "error": do_res.error,
            })}]}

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
                            "serverInfo": {"name": "seatbox", "version": __version__},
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
            for ov in list(self._overlays.values()):
                await ov.close()
            self._overlays.clear()
            await self.cdp.close()
            await self.sessions.close_all_isolated()
            if self._started:
                try:
                    await self.client.close()
                finally:
                    self._rt.release_owner()
