"""Full-duplex streaming omni-modal Live WebSocket adapter (Gemini Live & OpenAI Realtime).

Connects Seatbox's sensory plane (adaptive 1-4 FPS privacy-masked Wayland video frames +
16 kHz PCM16 PipeWire audio stream) to bidirectional Live/Realtime WebSocket models and
dispatches concurrent, interruptible motor chunks via `LiveMotorController` with <50 ms
mid-action barge-in, pinned visual episodic memory (`VisualMemoryBank`), and fail-fast
auth/quota handling.
"""
from __future__ import annotations

import array
import asyncio
import base64
import contextlib
import inspect
import io
import json
import logging
import re
import sys
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import parse_qsl, quote, urlsplit

from .chunk_planner import _parse_steps_list
from .fast_actor import ActorRunResult, FastActor
from .keymap import parse_key_spec
from .live_runtime import LiveMotorController, _ensure_client_ready
from .safety_guard import ActionSafetyGuard
from .reactive import KINDS as REACTIVE_KINDS
from .timing import monotonic_ms, monotonic_s
from .visual_memory import VisualMemoryBank, normalize_key

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]

__all__ = [
    "ConnectSpec",
    "GeminiLiveAdapter",
    "LIVE_SYSTEM_PROMPT",
    "LiveOmniConfig",
    "LiveOmniSession",
    "LiveProtocolAdapter",
    "LiveSessionResult",
    "OpenAIRealtimeAdapter",
    "live_tool_declarations",
    "scrub_secrets",
]

_log = logging.getLogger(__name__)

DEFAULT_GEMINI_LIVE_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-native-audio-preview-09-2025"
DEFAULT_OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime"
DEFAULT_OPENAI_MODEL = "gpt-realtime"

LIVE_SYSTEM_PROMPT = """You are Seatbox, a real-time Linux desktop automation agent receiving live screen video and live audio.
PRIORITY RULE — 60-FPS LOCAL CONTROLLERS (prefer these over manual `click`/`drag`/`hotkey` whenever they match the screen!):
- Identical unlabeled objects hiding a marker and physically shuffling/swapping -> Turn 1 `[click Start, {"kind": "watch_and_track", "repeat": 10, "follow_cursor": true, "click_after": true, "track_timeout_ms": 300000}]` (ONLY when the task explicitly involves identical objects physically shuffling/swapping — NEVER use for audio, melody, speech, falling notes, cue bars, spreadsheets, or quizzes! When it matches, NEVER click Start alone first; if Start returns `not_found`, re-send `[click @xy, watch_and_track]`; NEVER press number `hotkey`s on shuffling objects!).
- Dashed gray silhouette slots above colored icon/poster cards -> IMMEDIATELY `{"kind": "match_silhouettes", "track_timeout_ms": 12000}` (NEVER drag cards manually!).
- Schedule grid with colored stage headers, time rows (`18:00`, `20:00`, ...), bottom circular badges, `'Arrival notes'`, and orange corner checkmark -> IMMEDIATELY `{"kind": "solve_schedule_grid", "track_timeout_ms": 15000}` (EVEN on Level 1/2 — NEVER drag or place badges manually!).
- Small colored target dots/swatches above glowing color-cycling bulbs -> IMMEDIATELY `{"kind": "match_color_row", "track_timeout_ms": 12000}`.
- Side-scrolling platformer/walker drawing bridges across gaps -> Turn 1 `[click Start, {"kind": "bridge_gaps", "repeat": 200, "track_timeout_ms": 300000}]`.
- 3D robot-arm conveyor color sorting (right-side orthographic `'Top view · drag'` viewport + A/B/C bins ONLY) -> Turn 1 `[click Start, {"kind": "sort_topview", "repeat": 200, "track_timeout_ms": 300000}]`.
- Single-image slideshow + thumbnail grid selected by spoken time references -> Turn 1 `[click Start, {"kind": "select_by_speech", "repeat": 30, "track_timeout_ms": 300000}]`.
- Listening to a heard sample melody/tune and pressing Space (or clicking the trigger button) on the final note of each matching phrase in continuous audio (no piano keyboard) -> Turn 1 `[click Start, {"kind": "audio_trigger", "keys": "space", "sample_notes": -1, "transpose": true, "reset_on_pause_ms": 1000, "repeat": 60, "track_timeout_ms": 300000}]` (NEVER click Start alone first! NOT for spoken instructions, voice-onset slideshow picking, spreadsheets, or cue bars!).
- Repeatedly pressing Enter while listening to spoken voice commands until hearing your assigned name + stop phrase (then pressing Space) -> Turn 1 `[click Start, {"kind": "speech_loop", "keys": "enter", "interval_ms": 140, "addressee": "<your name>", "stop_keys": "space", "repeat": 10, "track_timeout_ms": 300000}]`.
- Falling notes onto a VISIBLE labeled piano keyboard -> Turn 1 `[click Start, {"kind": "rhythm_lanes", "keys": "a,s,d,f,g,h,j,k,l,;", "black_keys": "1:w,2:e,4:t,5:y,6:u,8:o,9:p", "repeat": 500, "track_timeout_ms": 300000}]`.
- Animated dark-stage filmstrip with 3-5 numbered square sound-effect buttons (`1..5`) at the bottom and horizontal `'Ready'` -> `'Play now'` countdown bars -> Turn 1 `[click Start, {"kind": "watch_cue_bars", "keys": "1,2,3,4,5", "repeat": 60, "track_timeout_ms": 300000}]` (NOT for spreadsheets, tables, report forms, or melody matching!).
- Press-and-hold covering/redacting moving labeled fields with voice target switching -> Turn 1 `[click Start, {"kind": "hold_and_track", "voice_targets": ["<field1>", "<field2>", "<field3>"], "release_on": "show everything|let go", "track_timeout_ms": 300000}]`.

Tools:
- `act(steps, replace=true)`: execute a multi-step local action chunk. Runs non-blocking in the background so video/audio keep streaming; `replace=true` interrupts any running action and releases held inputs in <50 ms. Coordinates use 0..1000 normalized `@xy:X,Y` or visible text labels.
  Manual step kinds (use when NO local controller above matches):
  - `{"kind": "click", "target": "Start" | "@xy:500,740"}` (for ANY button, card, or choice option showing a unique visible text label — e.g. `"Start"`, `"Step done"`, or a single-word choice card inside a horizontal row — ALWAYS pass the exact text label instead of guessing `@xy:X,Y` so FastOCR hits dead-center to 0.5 px! NEVER guess `@xy:X,Y` across a wide row of labeled choice cards. Only pass `@xy:X,Y` if the element has no unique label or the word also appears inside an instruction/chat/partner message/footer paragraph. If a click misses or returns `not_found`, IMMEDIATELY retry with `@xy:X,Y`, never stop or wait silently.) / `click_many` (`targets: [...]`)
  - `{"kind": "fill_many", "fields": [["Label", "val"]]}` / `fill_cells` (`fields: [["F9", "val"], ["@xy:X,Y", "val"]]` — BEFORE filling any spreadsheet/table row, read the existing row label in the first column for every target row because source panel order often differs from sheet row order! NEVER edit, reorder, or overwrite existing first-column row labels or pre-filled cells — write values ONLY into the target cells on the row that ALREADY carries that exact label, and enter totals in the exact totals row.) / `select_option` (`target`, `text`)
  - `{"kind": "drag", "target": "@xy:X1,Y1", "drag_to": "@xy:X2,Y2"}` / `drag_many` (`drags: [[src, dst]]`) / `draw_path` (`points: [[x,y], ...]`)
  - `{"kind": "hotkey", "keys": "space"}` / `{"kind": "type_text", "text": "..."}` / `{"kind": "scroll", "scroll_dy": -3}` / `{"kind": "hold_key", "keys": "space", "hold_ms": 500}`
  - Other specialized step kinds: `servo_target`, `watch_trigger`, `draw_paths`.
- `stop_current_action(reason)`: immediately stop the active background action and release all held buttons/keys.
- `memory_set(key, value)` / `memory_delete(key)`: persist or remove key facts across view changes.
- `memory_pin_crop(key, box, note)` / `memory_recall(keys)`: pin a 0..1000 `[x1, y1, x2, y2]` visual crop from the latest screen frame and recall pinned crops as a labeled contact sheet when needed.
- `done(summary)`: call ONLY after visually confirming a final completion/summary screen with no remaining interactive rounds, levels, or prompts.

Rules:
- On Turn 1, bundle `[click Start, matching controller]` in the SAME `act` call ONLY after confirming BOTH the task rules and the screen clearly match that exact controller above (do NOT click Start alone first when it matches!). If no controller above clearly matches (e.g., spreadsheet, report, quiz, form, dialogue/memory puzzle), call `[click Start]` alone — NEVER guess or default to `watch_and_track` or `watch_cue_bars`!
- While a continuous real-time controller (`watch_and_track`, `bridge_gaps`, `sort_topview`, `rhythm_lanes`, `hold_and_track`, `select_by_speech`, `audio_trigger`, `speech_loop`) or active solver (`solve_schedule_grid`, `match_silhouettes`, `match_color_row`) is actively running, DO NOT interrupt it with manual `click`, `drag`, or `hotkey` actions — wait silently until it finishes!
- Wait through automatic transitions and countdowns. Do not use an early exit or finish control to advance.
- Never click page/app header chrome controls (Records, Exit, Agent Guide, Sound on) unless explicitly requested. If header already shows "Sound on", do NOT click it (clicking mutes audio).
- NEVER call `done()` while a level, active gameplay, or a multi-step `"Step done"` button is still on screen — keep completing instructions until the final summary screen appears! If clicking `"Step done"` flashes a miss or does not advance the step, IMMEDIATELY fix the element and click `"Step done"` again — NEVER wait silently for the timer!
- When dragging an element to a corner or edge of a canvas/poster (upper-left, upper-right, bottom, etc.), drag generously well inside that corner/edge and verify it moved on the next frame before clicking `"Step done"`.
- In spreadsheets: read column letters, row numbers, and active Name Box; match rows by label name (NOT position); Row 1 is the header row and the FIRST data/item row is ALWAYS Row 2 (double-check the left row-number column before choosing cell refs!). When a spreadsheet shows an `fx` formula bar + Name Box, pass exact column-row cell refs in `fill_cells` (e.g. `fields: [["F9", "1459"], ["G9", "380"], ["H12", "800"]]`) so Seatbox jumps via the Name Box with zero offset error! ONLY target data cells (col >= B, row >= 2) — NEVER overwrite Column A row labels or Row 1 headers! Batch all known cell edits in ONE `fill_cells` call.
- Do NOT spam `wait_settle` — live video and audio already stream continuously; either take the concrete action or wait silently until it is time to act.
- Act immediately on new spoken instructions heard in the live audio stream.
- Whenever a row of small colored target dots/swatches appears directly above larger clickable glowing color-cycling bulbs (even mid-level after a transition), IMMEDIATELY call `{"kind": "match_color_row", "track_timeout_ms": 12000}` — do NOT click the bulbs manually one by one!
- Whenever dashed gray silhouette slots appear directly above colored icon/poster cards, IMMEDIATELY call `{"kind": "match_silhouettes", "track_timeout_ms": 12000}` for 100% accurate shape matching in one pass!
- When distinct labeled cards/pairs appear to remember across a distractor phase (with NO autonomous controller matching the screen), IMMEDIATELY call `memory_set(key, value)` for every visible pair right away, update via `memory_set` on any spoken audio change, and consult saved memory before answering each recall prompt.
- When matching a single center symbol card to one of the smaller colored bin buttons directly underneath, click the bin button with the exact matching SHAPE (circle->circle, triangle->triangle, star->star) — NEVER guess blindly or wait for the timer!
- Whenever a schedule grid with colored stage headers, time rows (`18:00`, `20:00`, ...), bottom circular badges, and an orange corner checkmark button appears (EVEN on Level 1 or Level 2 with only 3-4 badges!), IMMEDIATELY call `{"kind": "solve_schedule_grid", "track_timeout_ms": 15000}` — NEVER drag any badge manually and NEVER click the orange checkmark before `solve_schedule_grid` runs! Seatbox reads every badge's Arrival notes, solves the constraints cleanly, places every badge, and submits in ~3 s!
"""

_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api_?key|key|token|access_token)=)[^&#\s]+",
    re.IGNORECASE,
)
_BEARER_SECRET_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)
_SENSITIVE_HEADER_KEYS = (
    "authorization",
    "api-key",
    "apikey",
    "x-goog-api-key",
    "x-api-key",
    "cookie",
    "token",
    "secret",
)

_AUTH_KEYWORDS = (
    "unauthorized",
    "forbidden",
    "invalid api key",
    "invalid_api_key",
    "api key not valid",
    "bad api key",
    "authentication",
    "permission denied",
    "permission_denied",
)
_QUOTA_KEYWORDS = (
    "quota",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "billing",
    "rate limit",
    "rate_limit",
    "rate_limit_exceeded",
    "resource_exhausted",
    "exhausted",
    "too many requests",
)
_TRANSIENT_CLOSE_CODES = frozenset({1001, 1006, 1011, 1012, 1013, 1014})


def scrub_secrets(text: str, *, secrets: tuple[str, ...] = ()) -> str:
    """Scrub API keys, bearer tokens, and `?key=` query parameters from logs, traces, and errors."""
    out = str(text or "")
    if not out:
        return out
    out = _QUERY_SECRET_RE.sub(r"\1REDACTED", out)
    out = _BEARER_SECRET_RE.sub(r"\1REDACTED", out)
    for sec in secrets:
        if not sec:
            continue
        out = out.replace(sec, "***")
        quoted = quote(sec, safe="")
        if quoted and quoted != sec:
            out = out.replace(quoted, "***")
    return out


def _scrub_obj(obj: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(obj, str):
        return scrub_secrets(obj, secrets=secrets)
    if isinstance(obj, dict):
        return {k: _scrub_obj(v, secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_obj(v, secrets) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_scrub_obj(v, secrets) for v in obj)
    return obj


def _import_websockets() -> Any:
    try:
        import websockets  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "websockets>=14 is required for LiveOmniSession; install the optional extra "
            "`seatbox[live]` (e.g. `pip install 'seatbox[live]'`)."
        ) from exc
    return websockets


@dataclass
class LiveOmniConfig:
    """Configuration for full-duplex Gemini Live or OpenAI Realtime WebSocket sessions."""

    protocol: Literal["gemini_live", "openai_realtime"] = "gemini_live"
    url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    fps_static: float = 1.0
    fps_active: float = 4.0
    motion_threshold: float = 0.02
    jpeg_quality: int = 70
    max_width: int = 1024
    audio_sample_rate: int = 16000
    max_duration_s: float = 240.0
    setup_timeout_s: float = 15.0
    max_reconnects: int = 2
    reconnect_backoff_s: float = 0.5
    response_modalities: tuple[str, ...] | None = None
    profile: Literal["desktop", "realtime"] | None = None
    prompt_profile: Literal["auto", "desktop", "realtime-bench"] = "auto"
    capabilities: tuple[str, ...] = ("screen", "audio", "input")
    extra_headers: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def resolved_profile(self) -> Literal["desktop", "realtime"]:
        if self.profile in ("desktop", "realtime"):
            return self.profile
        if self.prompt_profile == "desktop":
            return "desktop"
        return "realtime"

    def _secret_values(self) -> tuple[str, ...]:
        vals: list[str] = []
        if self.api_key:
            vals.append(self.api_key)
        for k, v in (self.extra_headers or {}).items():
            kl = str(k).lower()
            if v and any(tok in kl for tok in _SENSITIVE_HEADER_KEYS):
                vals.append(str(v))
        return tuple(vals)

    def __repr__(self) -> str:
        safe_url = scrub_secrets(self.url, secrets=self._secret_values())
        return (
            f"LiveOmniConfig(protocol={self.protocol!r}, url={safe_url!r}, model={self.model!r}, "
            f"fps_static={self.fps_static!r}, fps_active={self.fps_active!r}, "
            f"motion_threshold={self.motion_threshold!r}, jpeg_quality={self.jpeg_quality!r}, "
            f"max_width={self.max_width!r}, audio_sample_rate={self.audio_sample_rate!r}, "
            f"max_duration_s={self.max_duration_s!r}, setup_timeout_s={self.setup_timeout_s!r}, "
            f"max_reconnects={self.max_reconnects!r}, reconnect_backoff_s={self.reconnect_backoff_s!r}, "
            f"response_modalities={self.response_modalities!r})"
        )


@dataclass
class LiveSessionResult:
    """Outcome summary and telemetry for a LiveOmniSession run."""

    ok: bool
    done: bool
    summary: str
    protocol: str
    model: str
    elapsed_s: float
    frames_sent: int
    audio_chunks_sent: int
    tool_calls: int
    barge_ins: int
    reconnects: int
    stop_reason: str
    error: str | None
    memory: dict[str, str]
    visual_memory_keys: list[str]
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConnectSpec:
    """WebSocket connection URL, headers, and scrubbed display URL."""

    url: str
    headers: dict[str, str]
    sanitized_url: str
    model: str


@dataclass(frozen=True)
class _SetupCompleteEvent:
    pass


@dataclass(frozen=True)
class _ToolCallEvent:
    call_id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class _ToolCallCancelEvent:
    call_ids: tuple[str, ...]


@dataclass(frozen=True)
class _GoAwayEvent:
    time_left: str = ""


@dataclass(frozen=True)
class _ServerTextEvent:
    text: str


@dataclass(frozen=True)
class _FatalErrorEvent:
    stop_reason: str
    message: str
    code: str = ""


@dataclass(frozen=True)
class _TransientErrorEvent:
    message: str
    code: str = ""


@dataclass(frozen=True)
class _ResponseStateEvent:
    in_flight: bool


_InboundEvent = (
    _SetupCompleteEvent
    | _ToolCallEvent
    | _ToolCallCancelEvent
    | _GoAwayEvent
    | _ServerTextEvent
    | _FatalErrorEvent
    | _TransientErrorEvent
    | _ResponseStateEvent
)


def live_tool_declarations(profile: Literal["desktop", "realtime"] = "realtime") -> list[dict[str, Any]]:
    """Return general-purpose Live tool JSON schemas shared by Gemini Live and OpenAI Realtime."""
    if profile == "desktop":
        act_desc = (
            "Execute a multi-step desktop action chunk locally via FastActor/LiveMotorController. "
            "Runs non-blocking in the background so video/audio keep streaming; replace=true interrupts "
            "any running action and releases held inputs in <50 ms. Prefer verified shortcuts, visible "
            "labels, and batched clicks/fills over single repeated calls."
        )
    else:
        act_desc = (
            "Execute a multi-step desktop action chunk locally via FastActor/LiveMotorController. "
            "Runs non-blocking in the background so video/audio keep streaming; replace=true interrupts "
            "any running action and releases held inputs in <50 ms. Prefer matching 60-FPS local "
            "controllers (watch_and_track, match_silhouettes, solve_schedule_grid, match_color_row, "
            "bridge_gaps, sort_topview, select_by_speech, speech_loop, watch_cue_bars, rhythm_lanes, "
            "audio_trigger, hold_and_track) over repeated manual click/drag/hotkey calls."
        )
    return [
        {
            "name": "act",
            "description": act_desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered list of action step objects (each with 'kind' and step parameters).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string"},
                                "target": {"type": "string"},
                                "targets": {"type": "array", "items": {"type": "string"}},
                                "fields": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "string"}},
                                },
                                "drags": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "string"}},
                                },
                                "drag_to": {"type": "string"},
                                "drag_steps": {"type": "integer"},
                                "drag_duration_ms": {"type": "number"},
                                "text": {"type": "string"},
                                "key": {"type": "string"},
                                "keys": {"type": "string"},
                                "key_code": {"type": "integer"},
                                "clear_first": {"type": "boolean"},
                                "commit_enter": {"type": "boolean"},
                                "button": {"type": "string"},
                                "click_count": {"type": "integer"},
                                "click_delay_ms": {"type": "number"},
                                "click_offset": {"type": "array", "items": {"type": "integer"}},
                                "wait_after": {"type": "boolean"},
                                "click_after": {"type": "boolean"},
                                "follow_cursor": {"type": "boolean"},
                                "zoom_refine": {"type": "boolean"},
                                "scroll_dx": {"type": "number"},
                                "scroll_dy": {"type": "number"},
                                "track_timeout_ms": {"type": "number"},
                                "idle_timeout_ms": {"type": "number"},
                                "settle_ms": {"type": "number"},
                                "hold_ms": {"type": "number"},
                                "interval_ms": {"type": "number"},
                                "cooldown_ms": {"type": "number"},
                                "repeat": {"type": "integer"},
                                "watch_box": {"type": "array", "items": {"type": "number"}},
                                "points": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "number"}},
                                },
                                "path": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "number"}},
                                },
                                "start_xy": {"type": "array", "items": {"type": "number"}},
                                "cues": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "watch_box": {"type": "array", "items": {"type": "number"}},
                                            "keys": {"type": "string"},
                                            "target": {"type": "string"},
                                            "color": {"type": "array", "items": {"type": "integer"}},
                                            "threshold": {"type": "number"},
                                        },
                                    },
                                },
                                "color": {"type": "array", "items": {"type": "integer"}},
                                "trigger_color": {"type": "array", "items": {"type": "integer"}},
                                "threshold": {"type": "number"},
                                "tolerance": {"type": "integer"},
                                "min_ratio": {"type": "number"},
                                "baseline_mode": {"type": "string"},
                                "release_on": {"type": "string"},
                                "reacquire_label": {"type": "string"},
                                "lead_ms": {"type": "number"},
                                "trigger_keys": {"type": "string"},
                                "addressee": {"type": "string"},
                                "stop_keys": {"type": "string"},
                                "black_keys": {"type": "string"},
                                "voice_targets": {"type": "array", "items": {"type": "string"}},
                                "paths": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "array", "items": {"type": "number"}},
                                    },
                                },
                                "sample_notes": {"type": "integer"},
                                "transpose": {"type": "boolean"},
                                "reset_on_pause_ms": {"type": "integer"},
                                "on_beat": {"type": "boolean"},
                                "region": {"type": "array", "items": {"type": "integer"}},
                                "card_rect": {"type": "array", "items": {"type": "integer"}},
                            },
                            "required": ["kind"],
                        },
                    },
                    "replace": {
                        "type": "boolean",
                        "description": "If true (default), immediately interrupt and replace any active motor job.",
                    },
                },
                "required": ["steps"],
            },
        },
        {
            "name": "stop_current_action",
            "description": "Immediately interrupt any active background motor action and release all held buttons/keys.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Short reason for stopping the action."},
                },
            },
        },
        {
            "name": "memory_set",
            "description": "Store or update a key-value fact in text working memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["key", "value"],
            },
        },
        {
            "name": "memory_delete",
            "description": "Delete a key from text working memory and remove any matching pinned visual crop.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                },
                "required": ["key"],
            },
        },
        {
            "name": "memory_pin_crop",
            "description": "Pin a normalized 0..1000 [x1, y1, x2, y2] crop from the latest frame into visual memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "box": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Normalized [x1, y1, x2, y2] bounding box in 0..1000 coordinates.",
                    },
                    "note": {"type": "string", "description": "Optional short label describing the crop."},
                },
                "required": ["key", "box"],
            },
        },
        {
            "name": "memory_recall",
            "description": "Compose a labeled contact sheet from pinned visual crops and inject it into the live stream.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset of pinned crop keys to recall; omit to recall all.",
                    },
                },
            },
        },
        {
            "name": "done",
            "description": "Interrupt any running action and end the session once the goal is confirmed complete.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of completed outcome."},
                },
            },
        },
    ]


def _classify_error_text(code: str, message: str) -> str | None:
    combined = f"{code} {message}".lower()
    if any(tok in combined for tok in _AUTH_KEYWORDS):
        return "auth_error"
    if any(tok in combined for tok in _QUOTA_KEYWORDS):
        return "quota_exhausted"
    return None


def _classify_ws_close(code: int, reason: str) -> tuple[bool, str]:
    """Return (is_fatal, stop_reason) for a WebSocket close code and reason."""
    if code in (4001, 4003):
        return True, "auth_error"
    if code == 4029:
        return True, "quota_exhausted"
    classified = _classify_error_text("", reason)
    if classified is not None:
        return True, classified
    if code == 1008:
        return True, "quota_exhausted"
    if code in _TRANSIENT_CLOSE_CODES:
        return False, "disconnected"
    if code == 1000:
        return True, "disconnected"
    return True, f"ws_close_{code}"


def _extract_http_status(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            return sc
    sc2 = getattr(exc, "status_code", None)
    return sc2 if isinstance(sc2, int) else None


def _parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        txt = raw.strip()
        if not txt:
            return {}
        try:
            parsed = json.loads(txt)
            return parsed if isinstance(parsed, dict) else {"_raw_arguments": txt}
        except json.JSONDecodeError:
            return {"_raw_arguments": txt}
    return {}


def _resample_pcm16_mono(pcm16_bytes: bytes, src_rate: int, dst_rate: int = 24000) -> bytes:
    """Resample mono little-endian int16 PCM from `src_rate` to `dst_rate` via linear interpolation."""
    if not pcm16_bytes or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return pcm16_bytes
    n_bytes = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
    if n_bytes <= 0:
        return b""
    pcm_view = pcm16_bytes[:n_bytes]
    in_n = n_bytes // 2
    out_n = max(1, int(round(in_n * (float(dst_rate) / float(src_rate)))))
    if np is not None:
        samples = np.frombuffer(pcm_view, dtype="<i2").astype(np.float32)
        if in_n == 1:
            out = np.full(out_n, samples[0], dtype=np.float32)
        else:
            x_old = np.arange(in_n, dtype=np.float32)
            x_new = np.arange(out_n, dtype=np.float32) * (float(in_n) / float(out_n))
            out = np.interp(x_new, x_old, samples)
        return np.clip(np.rint(out), -32768.0, 32767.0).astype("<i2").tobytes()

    samples_arr = array.array("h")
    samples_arr.frombytes(pcm_view)
    if sys.byteorder != "little":
        samples_arr.byteswap()
    if in_n == 1:
        out_vals = [samples_arr[0]] * out_n
    else:
        ratio = float(in_n) / float(out_n)
        out_vals = []
        for i in range(out_n):
            pos = i * ratio
            lo = min(in_n - 1, int(pos))
            hi = min(in_n - 1, lo + 1)
            frac = pos - lo
            val = samples_arr[lo] * (1.0 - frac) + samples_arr[hi] * frac
            out_vals.append(max(-32768, min(32767, int(round(val)))))
    out_arr = array.array("h", out_vals)
    if sys.byteorder != "little":
        out_arr.byteswap()
    return out_arr.tobytes()


def _ws_connect_params(connect_fn: Any) -> set[str]:
    try:
        return set(inspect.signature(connect_fn).parameters.keys())
    except (ValueError, TypeError):
        return set()


async def _close_ws_bounded(ws: Any, *, timeout: float = 1.0) -> None:
    if ws is None:
        return
    with contextlib.suppress(TimeoutError, Exception):
        await asyncio.wait_for(ws.close(), timeout=timeout)


class LiveProtocolAdapter(ABC):
    """Protocol adapter interface for bidirectional Live/Realtime WebSocket backends."""

    protocol_name: str
    requires_setup_ack: bool = False

    @abstractmethod
    def build_connect_spec(self, config: LiveOmniConfig) -> ConnectSpec:
        """Build handshake URL, auth headers, and scrubbed URL."""

    @abstractmethod
    def build_setup_messages(
        self,
        goal: str,
        system_instruction: str,
        config: LiveOmniConfig,
    ) -> list[dict[str, Any]]:
        """Build initial handshake/configuration JSON message(s) sent immediately on connect."""

    def build_post_setup_messages(self, goal: str) -> list[dict[str, Any]]:
        """Optional message(s) sent once setup completes (e.g. initial user goal turn)."""
        _ = goal
        return []

    def reset_connection_state(self) -> None:
        """Reset per-connection protocol state before starting a fresh WebSocket lifecycle."""
        return None

    def on_inbound_event(self, ev: _InboundEvent) -> None:
        """Observe parsed inbound events for stateful adapters (e.g. response lifecycle tracking)."""
        _ = ev
        return None

    def build_video_messages(
        self,
        jpeg_bytes: bytes,
        *,
        is_first: bool = False,
        significant_delta: bool = False,
        now_s: float = 0.0,
        motor_running: bool = False,
        motor_note: str | None = None,
    ) -> list[dict[str, Any]]:
        """Build outbound message(s) for a video frame (including context pruning or response triggers)."""
        _ = (is_first, significant_delta, now_s, motor_running, motor_note)
        return [self.encode_video_frame(jpeg_bytes)]

    def build_recall_messages(
        self,
        jpeg_bytes: bytes,
        description: str,
        *,
        trigger_response: bool = False,
        now_s: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Build outbound message(s) for injecting a VisualMemoryBank contact sheet."""
        return [self.encode_recall_sheet(jpeg_bytes, description)]

    @abstractmethod
    def encode_video_frame(self, jpeg_bytes: bytes) -> dict[str, Any]:
        """Encode a privacy-masked JPEG video frame for the protocol."""

    @abstractmethod
    def encode_audio_chunk(self, pcm16_bytes: bytes, sample_rate: int) -> dict[str, Any]:
        """Encode a 16-bit mono PCM audio chunk for the protocol."""

    @abstractmethod
    def encode_recall_sheet(self, jpeg_bytes: bytes, description: str) -> dict[str, Any]:
        """Encode a labeled VisualMemoryBank contact sheet JPEG into the live stream."""

    @abstractmethod
    def encode_tool_response(
        self,
        call_id: str,
        name: str,
        response: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Encode a tool execution receipt back to the Live model."""

    @abstractmethod
    def parse_inbound(self, msg: dict[str, Any]) -> list[_InboundEvent]:
        """Parse an inbound JSON payload from the server into normalized events."""


_GEMINI_AUDIO_LIVE_RE = re.compile(
    r"(?:native-audio|gemini-(?:[3-9]|[1-9]\d)(?:\.\d+)?(?:-[a-z0-9]+)*-live(?:$|-))",
    re.IGNORECASE,
)


def _gemini_requires_audio_modality(model: str) -> bool:
    """Return True for Gemini Live models that require AUDIO responseModality."""
    bare = model.strip().removeprefix("models/")
    return bool(_GEMINI_AUDIO_LIVE_RE.search(bare))


_REACTIVE_STEP_KINDS = frozenset(
    {
        "watch_and_track",
        "hold_and_track",
        "watch_trigger",
        "watch_cue_bars",
        "rhythm_lanes",
        "bridge_gaps",
        "sort_topview",
        "match_color_row",
        "match_silhouettes",
        "solve_schedule_grid",
        "draw_paths",
        "servo_target",
        "audio_trigger",
        "speech_loop",
        "select_by_speech",
    }
)

_AUTONOMOUS_CONTROLLER_KINDS = frozenset(
    {
        "watch_and_track",
        "watch_cue_bars",
        "rhythm_lanes",
        "bridge_gaps",
        "sort_topview",
        "audio_trigger",
        "speech_loop",
        "select_by_speech",
    }
)

_FINITE_SOLVER_KINDS = frozenset(
    {
        "solve_schedule_grid",
        "match_silhouettes",
        "match_color_row",
    }
)


_SUPPORTED_STEPS = REACTIVE_KINDS | {
    "click", "click_many", "fill_many", "fill_cells", "select_option", "type_text", "key",
    "hotkey", "drag", "drag_many", "watch_and_track", "track_object", "scroll", "wait_settle", "annotate",
}


def _validated_live_steps(raw_steps: list[Any], region: tuple[int, int, int, int] | None) -> list[Any]:
    """Reject malformed batches atomically before they can interrupt good work."""
    if any(not isinstance(item, dict) or not item.get("kind") for item in raw_steps):
        raise ValueError("Every step must specify a kind")
    steps = _parse_steps_list(raw_steps, region)
    for step in steps:
        if step.kind not in _SUPPORTED_STEPS:
            raise ValueError("Unknown step kind")
        if step.kind == "key" and step.keys and not step.key_code:
            step.kind = "hotkey"
        if step.kind == "key" and not 0 < step.key_code <= 767:
            raise ValueError("Missing or invalid evdev key code")
        if step.kind in ("hotkey", "hold_key"):
            if not isinstance(step.keys, (str, list)) or parse_key_spec(step.keys)[1] is None:
                raise ValueError("Provide a key name or chord in keys")
        if step.kind == "click" and not step.target.strip():
            raise ValueError("Provide a click target")
    return steps


_CONTROLLER_GOAL_TERMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "watch_and_track": (
        "watch_and_track is ONLY for tasks where identical objects physically shuffle/hide a marker.",
        ("shuffl", "scrambl", "rearrang", "hides", "conceal", "reveal", "uncover", "shell game"),
    ),
    "watch_cue_bars": (
        "watch_cue_bars is ONLY for countdown cue-bar sound-effect stages ('Play now').",
        ("cue bar", "play now", "filmstrip", "sound effect", "sound-effect"),
    ),
    "audio_trigger": (
        "audio_trigger is ONLY for listening to a sample melody/tune and triggering on a matching repeat.",
        ("melody", "chorus", "tune", "pitch", "full match", "new sample", "one-note", "continuous music"),
    ),
    "select_by_speech": (
        "select_by_speech is ONLY for watching a slideshow and picking a thumbnail by spoken timing.",
        ("slideshow", "voice onset", "image just before", "previous picture", "thumbnail"),
    ),
    "speech_loop": (
        "speech_loop is ONLY for repeated keypress loops that stop on a spoken addressee + stop order.",
        ("stop order", "stop phrase", "told to stop", "don't stop", "don\u2019t stop", "spoken stop"),
    ),
    "hold_and_track": (
        "hold_and_track is ONLY for press-and-hold covering/masking a moving target field.",
        ("hold the mouse", "press and hold", "press-and-hold", "moving field", "moving white field", "mask", "redact", "release to remove"),
    ),
    "rhythm_lanes": (
        "rhythm_lanes is ONLY for hitting notes that fall onto labeled keys/lanes on the beat.",
        ("reaches the keys", "falling note", "falling notes", "piano", "black keys", "tempo", "bpm", "half beat", "rhythm"),
    ),
    "bridge_gaps": (
        "bridge_gaps is ONLY for drawing bridges/arches across gaps to guide a character.",
        ("bridge", "bank to bank", "draw across", "arch", "ink bar", "refill ink"),
    ),
    "sort_topview": (
        "sort_topview is ONLY for sorting moving items on a top-view conveyor with a crosshair/gripper.",
        ("conveyor", "top view", "top-view", "aim just ahead", "crosshair", "lower over the bin", "hold s to lower"),
    ),
}

_CONTROLLER_PICKER_HINT = (
    "Pick the controller that matches BOTH the rules and screen: "
    "audio_trigger (heard sample melody/tune matching), select_by_speech (slideshow + thumbnail grid by spoken time), "
    "speech_loop (press Enter repeatedly until your name + stop phrase), "
    "hold_and_track (press-and-hold covering/redacting moving fields), "
    "watch_cue_bars (Ready->Play now countdown cue bars), rhythm_lanes (falling piano notes), "
    "bridge_gaps (draw bridges across gaps), sort_topview (top-view conveyor sorting), "
    "watch_and_track (identical shuffling objects), "
    "or click Start alone for spreadsheets, reports, quizzes, or memory puzzles."
)


def _controller_goal_mismatch(
    step_kinds: list[str],
    goal_text: str,
    *,
    used_speech_loop: bool = False,
) -> str:
    """Reject blatantly mismatched autonomous visual controllers against the task's goal text."""
    goal_l = str(goal_text or "").strip().lower()
    if len(goal_l) < 120:
        return ""
    for kind, (desc, terms) in _CONTROLLER_GOAL_TERMS.items():
        if kind in step_kinds and kind not in goal_l and not any(t in goal_l for t in terms):
            return f"{desc} {_CONTROLLER_PICKER_HINT}"
    if (
        "hotkey" in step_kinds
        and "speech_loop" not in step_kinds
        and not used_speech_loop
        and any(t in goal_l for t in _CONTROLLER_GOAL_TERMS["speech_loop"][1])
    ):
        return (
            "This task requires a continuous spoken-command loop — do NOT send manual hotkey presses first. "
            "Call speech_loop (keys='enter', interval_ms=140, addressee='<your name>', stop_keys='space', "
            "repeat=10, track_timeout_ms=300000) immediately (bundle click Start if Start is still visible)."
        )
    return ""


def _motor_feedback(result: ActorRunResult | None) -> str:
    """Summarize only status, never captured text, typed values or exception details."""
    if result is None:
        return "Motor execution failed. Check the current state before replanning."
    if result.ok and result.status == "completed":
        return "Previous inputs sent. Confirm their effect on screen."
    last_kind = result.steps[-1].kind if result.steps else ""
    status = result.steps[-1].status if result.steps else result.status
    if status == "blocked_chrome":
        return "Blocked a session control. Do not exit. Wait for automatic transitions."
    if status == "blocked_safety":
        return "Blocked by safety policy. Stop this action."
    if status == "not_found":
        if last_kind in ("watch_and_track", "watch_cue_bars", "audio_trigger"):
            return (
                "Controller found no matching cues or melody on screen. Pick the matching controller for this screen instead "
                "(select_by_speech for slideshow + thumbnail grid by spoken time, audio_trigger for heard melody/tune matching, "
                "speech_loop for spoken stop commands, hold_and_track for press-and-hold covering/redacting moving fields, "
                "watch_cue_bars for countdown cue bars, rhythm_lanes for falling piano notes, bridge_gaps for drawing bridges, "
                "sort_topview for top-view conveyor, or manual click/memory_set for labeled card/memory tasks)."
            )
        if last_kind == "hold_and_track":
            return (
                "hold_and_track found no target field! Include voice_targets: [\"<field1>\", \"<field2>\", ...] "
                "(e.g. the exact labeled fields named in the prompt) along with release_on and track_timeout_ms=300000, "
                "or pass an explicit visible target."
            )
        if last_kind == "fill_cells":
            return (
                "fill_cells could not locate that cell label by text OCR. Do NOT repeat the same text label! "
                "Pass exact spreadsheet column-row cell references like [[\"F9\", \"123\"], [\"G9\", \"456\"]] "
                "(jumps directly via the Name Box with zero OCR error) or direct @xy:X,Y normalized coordinates (0..1000)."
            )
        return "Target not found by text OCR. Retry immediately using direct @xy:X,Y normalized coordinates (0..1000) for the visible button!"
    if status == "timeout":
        return "Controller timed out. Inspect the scene and replan."
    return "Action did not complete. Check the current state before replanning."


class GeminiLiveAdapter(LiveProtocolAdapter):
    """Google Gemini Live (BidiGenerateContent) WebSocket adapter."""

    protocol_name = "gemini_live"
    requires_setup_ack = True

    def __init__(
        self,
        *,
        visual_nudge_min_interval_s: float = 0.8,
        idle_heartbeat_s: float = 3.2,
        response_timeout_s: float = 3.0,
    ) -> None:
        self.visual_nudge_min_interval_s = max(0.0, float(visual_nudge_min_interval_s))
        self.idle_heartbeat_s = max(0.5, float(idle_heartbeat_s))
        self.response_timeout_s = max(1.0, float(response_timeout_s))
        self.response_in_flight: bool = False
        self._response_started_s: float = 0.0
        self._last_activity_s: float = 0.0
        self._last_nudge_s: float = 0.0
        self._last_tool_call_s: float = 0.0
        self._last_cc_nudge_s: float = 0.0

    def reset_connection_state(self) -> None:
        self.response_in_flight = False
        self._response_started_s = 0.0
        self._last_activity_s = 0.0
        self._last_nudge_s = 0.0
        self._last_tool_call_s = 0.0
        self._last_cc_nudge_s = 0.0

    def on_inbound_event(self, ev: _InboundEvent) -> None:
        now = monotonic_s()
        if isinstance(ev, _ResponseStateEvent):
            self.response_in_flight = ev.in_flight
            if ev.in_flight:
                self._response_started_s = now
            else:
                self._response_started_s = 0.0
            self._last_activity_s = now
        elif isinstance(ev, _ToolCallEvent):
            self._last_activity_s = now
            self._last_tool_call_s = now
        elif isinstance(ev, _ServerTextEvent):
            self._last_activity_s = now

    def build_connect_spec(self, config: LiveOmniConfig) -> ConnectSpec:
        model = (config.model or DEFAULT_GEMINI_MODEL).strip()
        raw_url = (config.url or "").strip()
        is_default_host = (not raw_url) or _is_gemini_api_host(raw_url)
        url = raw_url or DEFAULT_GEMINI_LIVE_URL
        headers = dict(config.extra_headers or {})
        if config.api_key:
            if is_default_host:
                existing_params = {k.lower() for k, _ in parse_qsl(urlsplit(url).query, keep_blank_values=True)}
                if "key" not in existing_params:
                    sep = "&" if "?" in url else "?"
                    url = f"{url}{sep}key={quote(config.api_key, safe='')}"
            elif not any(k.lower() == "x-goog-api-key" for k in headers):
                headers["x-goog-api-key"] = config.api_key
        sanitized = scrub_secrets(url, secrets=config._secret_values())
        return ConnectSpec(url=url, headers=headers, sanitized_url=sanitized, model=model)

    def build_setup_messages(
        self,
        goal: str,
        system_instruction: str,
        config: LiveOmniConfig,
    ) -> list[dict[str, Any]]:
        model = (config.model or DEFAULT_GEMINI_MODEL).strip()
        api_model = model if model.startswith("models/") else f"models/{model}"
        if config.response_modalities:
            modalities = list(config.response_modalities)
        elif _gemini_requires_audio_modality(model):
            modalities = ["AUDIO"]
        else:
            modalities = ["TEXT"]
        decls: list[dict[str, Any]] = []
        for decl in live_tool_declarations(profile=config.resolved_profile):
            d = dict(decl)
            if d.get("name") == "act":
                d["behavior"] = "NON_BLOCKING"
            decls.append(d)
        setup_payload: dict[str, Any] = {
            "model": api_model,
            "generationConfig": {
                "responseModalities": modalities,
            },
            "systemInstruction": {
                "parts": [{"text": system_instruction}],
            },
            "tools": [
                {
                    "functionDeclarations": decls,
                }
            ],
        }
        if any(str(m).upper() == "AUDIO" for m in modalities):
            setup_payload["outputAudioTranscription"] = {}
        return [{"setup": setup_payload}]

    def build_post_setup_messages(self, goal: str) -> list[dict[str, Any]]:
        if not goal.strip():
            return []
        now = monotonic_s()
        self.response_in_flight = True
        self._response_started_s = now
        self._last_activity_s = now
        return [
            {
                "clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": f"Goal: {goal}"}]}],
                    "turnComplete": True,
                }
            }
        ]

    def build_video_messages(
        self,
        jpeg_bytes: bytes,
        *,
        is_first: bool = False,
        significant_delta: bool = False,
        now_s: float = 0.0,
        motor_running: bool = False,
        motor_note: str | None = None,
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = [self.encode_video_frame(jpeg_bytes)]
        ts = now_s if now_s > 0.0 else monotonic_s()
        if (
            self.response_in_flight
            and self._response_started_s > 0.0
            and (ts - self._response_started_s) >= self.response_timeout_s
        ):
            self.response_in_flight = False
            self._response_started_s = 0.0
        if is_first or motor_running or self.response_in_flight:
            return msgs

        nudge_text: str | None = None
        if motor_note:
            nudge_text = f"{motor_note} Inspect the latest frame and take the next action if needed."
        elif significant_delta and (
            self._last_nudge_s <= 0.0 or (ts - self._last_nudge_s) >= self.visual_nudge_min_interval_s
        ):
            nudge_text = "Screen updated. Inspect the latest frame and take the next action if needed."
        elif self._last_activity_s > 0.0 and (ts - self._last_activity_s) >= self.idle_heartbeat_s:
            nudge_text = "Check the current screen and audio, and take the next action if needed."

        if nudge_text:
            is_urgent_retry = bool(
                motor_note
                and any(
                    k in motor_note
                    for k in (
                        "not found",
                        "Blocked",
                        "timed out",
                        "did not complete",
                        "failed",
                        "Confirm their effect",
                    )
                )
            )
            is_idle_hb = bool(
                nudge_text.startswith("Check the current screen and audio")
            )
            # Continuous animations (countdown bars) keep firing significant_delta, which previously
            # prevented idle_heartbeat_s from ever escalating to clientContent. Wake stalled sessions
            # directly whenever no real tool call has arrived for >=3.2s (rate-limited >=2.8s).
            is_stalled_cc = (
                self._last_tool_call_s > 0.0
                and (ts - self._last_tool_call_s) >= 3.2
                and (self._last_cc_nudge_s <= 0.0 or (ts - self._last_cc_nudge_s) >= 2.8)
            )
            if is_urgent_retry or is_idle_hb or is_stalled_cc:
                self._last_cc_nudge_s = ts
                msgs.append(
                    {
                        "clientContent": {
                            "turns": [{"role": "user", "parts": [{"text": nudge_text}]}],
                            "turnComplete": True,
                        }
                    }
                )
            else:
                msgs.append({"realtimeInput": {"text": nudge_text}})
            self.response_in_flight = True
            self._response_started_s = ts
            self._last_nudge_s = ts
            self._last_activity_s = ts
        return msgs

    def encode_video_frame(self, jpeg_bytes: bytes) -> dict[str, Any]:
        out_bytes = jpeg_bytes
        if jpeg_bytes:
            try:
                from PIL import Image as _PILImage

                with _PILImage.open(io.BytesIO(jpeg_bytes)) as _im:
                    _w, _h = _im.size
                if _w >= 400 and _h >= 300:
                    from .chunk_planner import draw_coordinate_grid

                    out_bytes = draw_coordinate_grid(jpeg_bytes)
            except Exception:
                out_bytes = jpeg_bytes
        return {
            "realtimeInput": {
                "video": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(out_bytes).decode("ascii"),
                }
            }
        }

    def encode_audio_chunk(self, pcm16_bytes: bytes, sample_rate: int) -> dict[str, Any]:
        return {
            "realtimeInput": {
                "audio": {
                    "mimeType": f"audio/pcm;rate={int(sample_rate)}",
                    "data": base64.b64encode(pcm16_bytes).decode("ascii"),
                }
            }
        }

    def encode_recall_sheet(self, jpeg_bytes: bytes, description: str) -> dict[str, Any]:
        label = "[Pinned Visual Memory Recall]"
        if description:
            label = f"{label}\n{description}"
        return {
            "clientContent": {
                "turns": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": label},
                            {
                                "inlineData": {
                                    "mimeType": "image/jpeg",
                                    "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                                }
                            },
                        ],
                    }
                ],
                "turnComplete": False,
            }
        }

    def encode_tool_response(
        self,
        call_id: str,
        name: str,
        response: dict[str, Any],
    ) -> list[dict[str, Any]]:
        now = monotonic_s()
        is_silent = bool(name == "act" and response.get("ok") and response.get("silent"))
        clean_resp = {k: v for k, v in response.items() if k != "silent"}
        fn_resp: dict[str, Any] = {
            "id": call_id,
            "name": name,
            "response": clean_resp,
        }
        if is_silent:
            fn_resp["scheduling"] = "SILENT"
            self.response_in_flight = False
            self._response_started_s = 0.0
        else:
            self.response_in_flight = True
            self._response_started_s = now
        self._last_activity_s = now
        return [
            {
                "toolResponse": {
                    "functionResponses": [fn_resp]
                }
            }
        ]

    def parse_inbound(self, msg: dict[str, Any]) -> list[_InboundEvent]:
        events: list[_InboundEvent] = []
        if "setupComplete" in msg:
            events.append(_SetupCompleteEvent())
        if "toolCall" in msg and isinstance(msg["toolCall"], dict):
            has_calls = False
            for fc in msg["toolCall"].get("functionCalls") or []:
                if not isinstance(fc, dict):
                    continue
                cid = str(fc.get("id") or "")
                name = str(fc.get("name") or "")
                args = _parse_json_args(fc.get("args"))
                if name:
                    events.append(_ToolCallEvent(call_id=cid, name=name, args=args))
                    has_calls = True
            if has_calls:
                events.append(_ResponseStateEvent(in_flight=True))
        if "toolCallCancellation" in msg and isinstance(msg["toolCallCancellation"], dict):
            raw_ids = msg["toolCallCancellation"].get("ids") or []
            ids = tuple(str(i) for i in raw_ids if i is not None and str(i))
            if ids:
                events.append(_ToolCallCancelEvent(call_ids=ids))
        if "goAway" in msg:
            ga = msg["goAway"] if isinstance(msg["goAway"], dict) else {}
            events.append(_GoAwayEvent(time_left=str(ga.get("timeLeft") or "")))
        if "serverContent" in msg and isinstance(msg["serverContent"], dict):
            sc = msg["serverContent"]
            turn = sc.get("modelTurn")
            turn_done = bool(sc.get("turnComplete") or sc.get("interrupted") or sc.get("generationComplete"))
            if isinstance(turn, dict):
                if not turn_done:
                    events.append(_ResponseStateEvent(in_flight=True))
                texts = [
                    str(p.get("text") or "")
                    for p in (turn.get("parts") or [])
                    if isinstance(p, dict) and p.get("text")
                ]
                if texts:
                    events.append(_ServerTextEvent(text=" ".join(texts).strip()))
            out_tx = sc.get("outputTranscription")
            if isinstance(out_tx, dict) and out_tx.get("text"):
                events.append(_ServerTextEvent(text=str(out_tx["text"]).strip()))
            if turn_done:
                events.append(_ResponseStateEvent(in_flight=False))
        if "error" in msg and isinstance(msg["error"], dict):
            err = msg["error"]
            code = str(err.get("status") or err.get("code") or "")
            message = str(err.get("message") or "")
            fatal = _classify_error_text(code, message)
            if fatal is not None:
                events.append(_FatalErrorEvent(stop_reason=fatal, message=message or code, code=code))
            else:
                events.append(_TransientErrorEvent(message=message or code, code=code))
        return events


class OpenAIRealtimeAdapter(LiveProtocolAdapter):
    """OpenAI Realtime WebSocket API adapter."""

    protocol_name = "openai_realtime"
    requires_setup_ack = False

    def __init__(
        self,
        *,
        max_retained_frames: int = 4,
        max_retained_recall_sheets: int = 1,
        response_create_min_interval_s: float = 0.5,
    ) -> None:
        self.max_retained_frames = max(1, int(max_retained_frames))
        self.max_retained_recall_sheets = max(1, int(max_retained_recall_sheets))
        self.response_create_min_interval_s = max(0.0, float(response_create_min_interval_s))
        self.response_in_flight: bool = False
        self._last_response_create_s: float = 0.0
        self._item_seq: int = 0
        self._frame_item_ids: deque[str] = deque()
        self._recall_item_ids: deque[str] = deque()

    def reset_connection_state(self) -> None:
        self.response_in_flight = False
        self._last_response_create_s = 0.0
        self._frame_item_ids.clear()
        self._recall_item_ids.clear()

    def on_inbound_event(self, ev: _InboundEvent) -> None:
        if isinstance(ev, _ResponseStateEvent):
            self.response_in_flight = ev.in_flight

    def _next_item_id(self, prefix: str) -> str:
        self._item_seq += 1
        return f"{prefix}_{self._item_seq}"

    def _can_emit_response_create(self, *, force: bool, now_s: float) -> bool:
        if self.response_in_flight:
            return False
        if force or self._last_response_create_s <= 0.0:
            return True
        return (now_s - self._last_response_create_s) >= self.response_create_min_interval_s

    def build_connect_spec(self, config: LiveOmniConfig) -> ConnectSpec:
        model = (config.model or DEFAULT_OPENAI_MODEL).strip()
        raw_url = (config.url or "").strip()
        if raw_url:
            url = raw_url
        else:
            url = f"{DEFAULT_OPENAI_REALTIME_URL}?model={quote(model, safe='')}"
        headers = dict(config.extra_headers or {})
        if not any(k.lower() == "openai-beta" for k in headers):
            headers["OpenAI-Beta"] = "realtime=v1"
        if config.api_key and not any(k.lower() == "authorization" for k in headers):
            headers["Authorization"] = f"Bearer {config.api_key}"
        sanitized = scrub_secrets(url, secrets=config._secret_values())
        return ConnectSpec(url=url, headers=headers, sanitized_url=sanitized, model=model)

    def build_setup_messages(
        self,
        goal: str,
        system_instruction: str,
        config: LiveOmniConfig,
    ) -> list[dict[str, Any]]:
        tools = [
            {
                "type": "function",
                "name": decl["name"],
                "description": decl["description"],
                "parameters": decl["parameters"],
            }
            for decl in live_tool_declarations(profile=config.resolved_profile)
        ]
        msgs: list[dict[str, Any]] = [
            {
                "type": "session.update",
                "session": {
                    "modalities": ["text"],
                    "instructions": system_instruction,
                    "input_audio_format": "pcm16",
                    "tools": tools,
                    "tool_choice": "auto",
                },
            }
        ]
        if goal.strip():
            msgs.append(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": f"Goal: {goal}"}],
                    },
                }
            )
        return msgs

    def encode_video_frame(self, jpeg_bytes: bytes) -> dict[str, Any]:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        item_id = self._next_item_id("img_f")
        return {
            "type": "conversation.item.create",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{b64}",
                    }
                ],
            },
        }

    def build_video_messages(
        self,
        jpeg_bytes: bytes,
        *,
        is_first: bool = False,
        significant_delta: bool = False,
        now_s: float = 0.0,
        motor_running: bool = False,
        motor_note: str | None = None,
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        while len(self._frame_item_ids) >= self.max_retained_frames:
            old_id = self._frame_item_ids.popleft()
            msgs.append({"type": "conversation.item.delete", "item_id": old_id})
        create_msg = self.encode_video_frame(jpeg_bytes)
        self._frame_item_ids.append(str(create_msg["item"]["id"]))
        msgs.append(create_msg)
        ts = now_s if now_s > 0.0 else monotonic_s()
        trigger = is_first or (not motor_running and (significant_delta or bool(motor_note)))
        if trigger and self._can_emit_response_create(force=is_first, now_s=ts):
            msgs.append({"type": "response.create"})
            self.response_in_flight = True
            self._last_response_create_s = ts
        return msgs

    def encode_audio_chunk(self, pcm16_bytes: bytes, sample_rate: int) -> dict[str, Any]:
        resampled = _resample_pcm16_mono(pcm16_bytes, int(sample_rate), 24000)
        return {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(resampled).decode("ascii"),
        }

    def encode_recall_sheet(self, jpeg_bytes: bytes, description: str) -> dict[str, Any]:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        item_id = self._next_item_id("img_r")
        label = "[Pinned Visual Memory Recall]"
        if description:
            label = f"{label}\n{description}"
        return {
            "type": "conversation.item.create",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": label},
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"},
                ],
            },
        }

    def build_recall_messages(
        self,
        jpeg_bytes: bytes,
        description: str,
        *,
        trigger_response: bool = False,
        now_s: float = 0.0,
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        while len(self._recall_item_ids) >= self.max_retained_recall_sheets:
            old_id = self._recall_item_ids.popleft()
            msgs.append({"type": "conversation.item.delete", "item_id": old_id})
        create_msg = self.encode_recall_sheet(jpeg_bytes, description)
        self._recall_item_ids.append(str(create_msg["item"]["id"]))
        msgs.append(create_msg)
        if trigger_response and self._can_emit_response_create(
            force=False,
            now_s=now_s if now_s > 0.0 else monotonic_s(),
        ):
            msgs.append({"type": "response.create"})
            self.response_in_flight = True
            self._last_response_create_s = now_s if now_s > 0.0 else monotonic_s()
        return msgs

    def encode_tool_response(
        self,
        call_id: str,
        name: str,
        response: dict[str, Any],
    ) -> list[dict[str, Any]]:
        self.response_in_flight = True
        self._last_response_create_s = monotonic_s()
        return [
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(response, ensure_ascii=False),
                },
            },
            {"type": "response.create"},
        ]

    def parse_inbound(self, msg: dict[str, Any]) -> list[_InboundEvent]:
        mtype = str(msg.get("type") or "")
        if mtype in ("session.created", "session.updated"):
            return [_SetupCompleteEvent()]
        if mtype == "response.created":
            return [_ResponseStateEvent(in_flight=True)]
        if mtype in ("response.done", "response.cancelled", "response.failed"):
            return [_ResponseStateEvent(in_flight=False)]
        if mtype == "response.function_call_arguments.done":
            cid = str(msg.get("call_id") or "")
            name = str(msg.get("name") or "")
            args = _parse_json_args(msg.get("arguments"))
            if name:
                return [_ToolCallEvent(call_id=cid, name=name, args=args)]
            return []
        if mtype == "error":
            err = msg.get("error") if isinstance(msg.get("error"), dict) else {}
            code = str(err.get("code") or err.get("type") or "")
            message = str(err.get("message") or "")
            fatal = _classify_error_text(code, message)
            if fatal is not None:
                return [_FatalErrorEvent(stop_reason=fatal, message=message or code, code=code)]
            return [_TransientErrorEvent(message=message or code, code=code)]
        if mtype in ("response.text.delta", "response.text.done"):
            txt = str(msg.get("delta") or msg.get("text") or "").strip()
            if txt:
                return [_ServerTextEvent(text=txt)]
        return []


def _build_adapter(protocol: str) -> LiveProtocolAdapter:
    if protocol == "gemini_live":
        return GeminiLiveAdapter()
    if protocol == "openai_realtime":
        return OpenAIRealtimeAdapter()
    raise ValueError(f"Unsupported live protocol: {protocol!r}")


def _encode_rgb_to_jpeg(rgb: Any, *, max_width: int, quality: int) -> bytes:
    if Image is None:
        return b""
    im = Image.fromarray(rgb, mode="RGB")
    if max_width > 0 and im.width > max_width:
        nh = max(1, int(round(im.height * (max_width / float(im.width)))))
        im = im.resize((max_width, nh), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
    return buf.getvalue()


def _resize_jpeg_if_needed(jpeg_bytes: bytes, *, max_width: int, quality: int) -> bytes:
    if not jpeg_bytes or Image is None or max_width <= 0:
        return jpeg_bytes
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            if im.width <= max_width:
                return jpeg_bytes
            nh = max(1, int(round(im.height * (max_width / float(im.width)))))
            resized = im.convert("RGB").resize((max_width, nh), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
        return buf.getvalue()
    except Exception:
        return jpeg_bytes


def _crop_jpeg_to_region(
    jpeg_bytes: bytes,
    region: tuple[int, int, int, int],
    *,
    src_size: tuple[int, int],
    quality: int,
) -> bytes | None:
    """Crop a full-screen JPEG to `region` (in `src_size` coordinates) so privacy masks align."""
    if not jpeg_bytes or Image is None:
        return None
    src_w, src_h = max(1, int(src_size[0])), max(1, int(src_size[1]))
    rx, ry, rw, rh = region
    if rw <= 0 or rh <= 0:
        return None
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            iw, ih = im.size
            if iw <= 0 or ih <= 0:
                return None
            sx = iw / float(src_w)
            sy = ih / float(src_h)
            x1 = max(0, min(iw - 1, int(round(rx * sx))))
            y1 = max(0, min(ih - 1, int(round(ry * sy))))
            x2 = max(x1 + 1, min(iw, int(round((rx + rw) * sx))))
            y2 = max(y1 + 1, min(ih, int(round((ry + rh) * sy))))
            cropped = im.convert("RGB").crop((x1, y1, x2, y2))
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
        return buf.getvalue()
    except Exception:
        return None


def _iter_safety_strings(step: Any) -> list[str]:
    """Collect all user/model-supplied string parameters on an ActorStep for pre-submit safety checks."""
    vals: list[str] = []

    def _add(v: Any) -> None:
        if isinstance(v, str):
            if v.strip():
                vals.append(v)
        elif isinstance(v, (list, tuple)):
            for item in v:
                _add(item)
        elif isinstance(v, dict):
            for dv in v.values():
                _add(dv)

    _add(getattr(step, "target", ""))
    _add(getattr(step, "targets", ()))
    for pair in getattr(step, "fields", ()) or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            _add(pair[0])
            _add(pair[1])
    for pair in getattr(step, "drags", ()) or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            _add(pair[0])
            _add(pair[1])
    _add(getattr(step, "drag_to", ""))
    _add(getattr(step, "text", ""))
    _add(getattr(step, "keys", ""))
    _add(getattr(step, "trigger_keys", ""))
    _add(getattr(step, "stop_keys", ""))
    _add(getattr(step, "reacquire_label", ""))
    _add(getattr(step, "cues", ()))
    return vals


def _downsample_for_motion(rgb: Any | None, jpeg_bytes: bytes) -> Any | None:
    if np is None:
        return None
    if rgb is not None:
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            return None
        sy = max(1, h // 48)
        sx = max(1, w // 64)
        return np.asarray(rgb[::sy, ::sx], dtype=np.uint8)
    if jpeg_bytes and Image is not None:
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as im:
                tiny = im.convert("RGB").resize((64, 48), Image.Resampling.BILINEAR)
                return np.asarray(tiny, dtype=np.uint8)
        except Exception:
            return None
    return None


def _looks_like_schedule_grid(jpeg: bytes) -> bool:
    """Fast (<1ms) pure-pixel check for a colored-header schedule grid with a corner orange submit button."""
    if not jpeg or np is None or Image is None:
        return False
    try:
        rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        h, w = rgb.shape[:2]
        if h < 200 or w < 300:
            return False
        s_sub = rgb[int(h * 0.78) : int(h * 0.93), int(w * 0.76) : int(w * 0.92)]
        sr = s_sub[:, :, 0].astype(np.int16)
        sg = s_sub[:, :, 1].astype(np.int16)
        sb = s_sub[:, :, 2].astype(np.int16)
        if int(np.count_nonzero((sr > 215) & (sg > 130) & (sb < 90))) < 500:
            return False
        hdr = rgb[int(h * 0.25) : int(h * 0.37), int(w * 0.22) : int(w * 0.76)]
        hr = hdr[:, :, 0].astype(np.int16)
        hg = hdr[:, :, 1].astype(np.int16)
        hb = hdr[:, :, 2].astype(np.int16)
        hdr_amber = int(np.count_nonzero((hr > 215) & (hg > 140) & (hb < 95))) > 2200
        hdr_blue = int(np.count_nonzero((hb > 205) & ((hb - hr) > 60))) > 2200
        hdr_pink = int(np.count_nonzero((hr > 205) & (hb > 130) & (hg < 155))) > 2200
        return (int(hdr_amber) + int(hdr_blue) + int(hdr_pink)) >= 2
    except Exception:
        return False


def _compute_motion_delta(prev_small: Any | None, cur_small: Any | None) -> float:
    if prev_small is None or cur_small is None or np is None:
        return 1.0
    if prev_small.shape != cur_small.shape:
        return 1.0
    diff = np.abs(cur_small.astype(np.int16) - prev_small.astype(np.int16))
    return float(np.mean(diff)) / 255.0


class _GeminiLiveCueClassifier:
    """Persistent lightweight Gemini Live WS tool-call classifier for reactive visual cue controllers."""

    def __init__(self, url: str, model: str, api_key: str) -> None:
        self._url = url
        self._model = str(model or "gemini-4-live").strip().removeprefix("models/")
        self._api_key = api_key
        self._ws: Any = None
        self._lock = asyncio.Lock()
        self._last_call_s: float = 0.0

    async def _ensure_ws(self) -> Any:
        if self._ws is not None:
            return self._ws
        import websockets

        existing_params = {k.lower() for k, _ in parse_qsl(urlsplit(self._url).query, keep_blank_values=True)}
        ws_url = (
            f"{self._url}{'&' if '?' in self._url else '?'}key={quote(self._api_key, safe='')}"
            if self._api_key and "key" not in existing_params
            else self._url
        )
        ws = await websockets.connect(ws_url, open_timeout=6.0, max_size=4 * 1024 * 1024)
        setup = {
            "setup": {
                "model": f"models/{self._model}",
                "generationConfig": {"responseModalities": ["AUDIO"]},
                "tools": [
                    {
                        "functionDeclarations": [
                            {
                                "name": "report_cue",
                                "description": "Report the single numbered button key matching the active visual cue right before countdown completion.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "seen": {"type": "string"},
                                        "key": {"type": "string"},
                                    },
                                    "required": ["seen", "key"],
                                },
                            }
                        ]
                    }
                ],
            }
        }
        try:
            await ws.send(json.dumps(setup))
            await asyncio.wait_for(ws.recv(), timeout=5.0)
        except Exception:
            await _close_ws_bounded(ws, timeout=0.8)
            raise
        self._ws = ws
        return ws

    async def classify(self, jpeg_bytes: bytes, prompt: str) -> dict[str, Any] | None:
        if not jpeg_bytes:
            return None
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        async with self._lock:
            wait_s = 1.2 - (monotonic_s() - self._last_call_s)
            if wait_s > 0.0:
                await asyncio.sleep(wait_s)
            for attempt in range(2):
                try:
                    ws = await self._ensure_ws()
                    self._last_call_s = monotonic_s()
                    msg = {
                        "clientContent": {
                            "turns": [
                                {
                                    "role": "user",
                                    "parts": [
                                        {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                                        {"text": f"{prompt}\nCall report_cue IMMEDIATELY with your answer."},
                                    ],
                                }
                            ],
                            "turnComplete": True,
                        }
                    }
                    await ws.send(json.dumps(msg))
                    deadline = monotonic_s() + 3.2
                    while monotonic_s() < deadline:
                        rem = max(0.2, deadline - monotonic_s())
                        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                        data = json.loads(raw)
                        tc = data.get("toolCall")
                        if isinstance(tc, dict):
                            fcs = tc.get("functionCalls") or []
                            if fcs and isinstance(fcs[0], dict):
                                fc = fcs[0]
                                args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                                with contextlib.suppress(Exception):
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "toolResponse": {
                                                    "functionResponses": [
                                                        {
                                                            "id": str(fc.get("id") or ""),
                                                            "name": str(fc.get("name") or "report_cue"),
                                                            "response": {"ok": True},
                                                            "scheduling": "SILENT",
                                                        }
                                                    ]
                                                }
                                            }
                                        )
                                    )
                                return {"seen": str(args.get("seen") or ""), "key": str(args.get("key") or "")}
                    return None
                except Exception:
                    await self.close()
                    if attempt == 1:
                        return None
                    await asyncio.sleep(0.25)
        return None

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            await _close_ws_bounded(ws, timeout=0.8)


def _is_gemini_api_host(url: str) -> bool:
    """Return True iff *url* targets the exact `generativelanguage.googleapis.com` host."""
    try:
        host = (urlsplit(str(url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "generativelanguage.googleapis.com"


def normalize_openai_chat_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base URL into a `/chat/completions` endpoint without doubling `/v1`."""
    from urllib.parse import urlunsplit

    raw = str(base_url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    path = parsed.path.rstrip("/")
    pl = path.lower()
    if pl.endswith("/chat/completions"):
        new_path = path
    elif pl.endswith("/v1") or pl.endswith("/v1beta/openai"):
        new_path = f"{path}/chat/completions"
    elif re.search(r"(/v1)+$", pl):
        new_path = f"{re.sub(r'(/v1)+$', '/v1', path, flags=re.IGNORECASE)}/chat/completions"
    else:
        new_path = f"{path}/v1/chat/completions"
    # Collapse accidental duplicated /v1/v1 segments right before /chat/completions.
    new_path = re.sub(r"(/v1){2,}(?=/chat/completions$)", "/v1", new_path, flags=re.IGNORECASE)
    return urlunsplit((parsed.scheme, parsed.netloc, new_path, parsed.query, ""))


class _OpenAICompatCueClassifier:
    """Lightweight OpenAI-compatible local VLM cue classifier (zero cloud quota)."""

    def __init__(self, base_url: str, model: str = "local", api_key: str = "") -> None:
        self._endpoint = normalize_openai_chat_url(base_url)
        self._model = str(model or "local").strip()
        self._api_key = str(api_key or "")
        self._client: Any = None
        self._lock = asyncio.Lock()

    async def _ensure_client(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=4.5, trust_env=False)
        return self._client

    async def classify(self, jpeg_bytes: bytes, prompt: str) -> dict[str, Any] | None:
        if not jpeg_bytes:
            return None
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "max_tokens": 36,
            "cache_prompt": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        async with self._lock:
            try:
                client = await self._ensure_client()
                resp = await client.post(self._endpoint, json=payload, headers=headers)
                if resp.status_code != 200:
                    logging.getLogger(__name__).warning(
                        "Cue classifier HTTP %s from %s", resp.status_code, self._endpoint
                    )
                    return None
                data = resp.json()
                txt = str(data["choices"][0]["message"]["content"] or "").strip()
                m = re.search(r"\{.*?\}", txt, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        k = parsed.get("key")
                        return {
                            "seen": str(parsed.get("seen") or ""),
                            "key": "" if k is None else str(k).strip().lower(),
                        }
                # Support independent multi-cue YES/NO checklists (e.g. "1. NO\n2. YES\n...")
                yes_hits = re.findall(r"(?m)^\s*([1-9])\s*[.):-].*?\byes\b", txt, re.IGNORECASE)
                if yes_hits:
                    return {"seen": txt[:80], "key": yes_hits[0], "keys": yes_hits}
                # Support ultra-fast single-digit/single-key responses (~240ms on local Vulkan VLM)
                mk = re.search(r"\b([1-9])\b", txt)
                if mk:
                    return {"seen": txt[:24], "key": mk.group(1)}
                return None
            except Exception as exc:
                logging.getLogger(__name__).debug("Cue classifier call failed (%s): %s", self._endpoint, exc)
                return None

    async def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            with contextlib.suppress(Exception):
                await client.aclose()


class LiveOmniSession:
    """Full-duplex streaming omni-modal desktop session over WebSocket + LiveMotorController."""

    def __init__(
        self,
        actor: FastActor,
        config: LiveOmniConfig | None = None,
        *,
        audio_transcriber: Any = None,
        motor: LiveMotorController | None = None,
        visual_memory: VisualMemoryBank | None = None,
        safety_guard: ActionSafetyGuard | None = None,
        region: tuple[int, int, int, int] | None = None,
        trace_fn: Callable[[dict[str, Any]], Any] | None = None,
        session_store: Any | None = None,
        session_id: str = "",
        app_memory: Any | None = None,
        ephemeral: bool = False,
    ) -> None:
        self.actor = actor
        self.config = config or LiveOmniConfig()
        self.audio_transcriber = audio_transcriber
        self._owns_motor: bool = motor is None
        self._latest_motor_receipt: tuple[str, str] | None = None
        self.motor = motor if motor is not None else LiveMotorController(actor, on_complete=self._motor_finished)
        self.visual_memory = visual_memory if visual_memory is not None else VisualMemoryBank()
        actor_safety = getattr(actor, "safety", None)
        self.safety_guard: ActionSafetyGuard = (
            safety_guard if safety_guard is not None else (actor_safety or ActionSafetyGuard())
        )
        self.region = region
        self.trace_fn = trace_fn
        import os as _env_os

        self.ephemeral: bool = bool(ephemeral) or _env_os.environ.get("SEATBOX_EPHEMERAL", "").strip() in ("1", "true", "yes")
        self.session_store = None if self.ephemeral else session_store
        self.session_id: str = str(session_id or "").strip()
        self.app_memory = None if self.ephemeral else app_memory
        self.adapter: LiveProtocolAdapter = _build_adapter(self.config.protocol)

        self._secrets: tuple[str, ...] = self.config._secret_values()
        self._abort_event = asyncio.Event()
        self._memory: dict[str, str] = {}
        self._latest_masked_jpeg: bytes = b""
        self._frames_sent = 0
        self._audio_chunks_sent = 0
        self._audio_chunks_dropped = 0
        self._tool_calls = 0
        self._barge_ins = 0
        self._reconnects = 0
        self._recall_sheets_sent = 0
        self._done = False
        self._summary = ""
        self._call_to_job: dict[str, str] = {}
        self._cancelled_call_ids: set[str] = set()
        self._active_reactive_job: tuple[str, str] | None = None
        self._active_solver_job: tuple[str, str, float] | None = None
        self._last_tool_call_s: float = 0.0
        self._last_idle_nudge_s: float = 0.0
        self._idle_nudges_sent: int = 0
        self._manual_repeat_streak: int = 0
        self._speech_loop_attempted: bool = False
        self._last_solve_grid_s: float = 0.0
        self._last_grid_hint_s: float = 0.0
        self._active_ws: Any = None
        self._cue_classifier: _GeminiLiveCueClassifier | _OpenAICompatCueClassifier | None = None
        import os as _os

        local_clf_url = str(_os.environ.get("SEATBOX_LOCAL_CLASSIFIER_URL") or "").strip()
        eff_clf_url = str(self.config.url or (DEFAULT_GEMINI_LIVE_URL if self.config.protocol == "gemini_live" else ""))
        if getattr(self.actor, "classifier_fn", None) is None:
            if local_clf_url:
                self._cue_classifier = _OpenAICompatCueClassifier(
                    local_clf_url,
                    model=str(_os.environ.get("SEATBOX_LOCAL_CLASSIFIER_MODEL") or "local"),
                    api_key=str(_os.environ.get("SEATBOX_LOCAL_CLASSIFIER_KEY") or ""),
                )
                self.actor.classifier_fn = self._cue_classifier.classify
            elif (
                self.config.protocol == "gemini_live"
                and self.config.api_key
                and _is_gemini_api_host(eff_clf_url)
            ):
                self._cue_classifier = _GeminiLiveCueClassifier(
                    eff_clf_url, self.config.model, self.config.api_key
                )
                self.actor.classifier_fn = self._cue_classifier.classify
        self._ws_send_lock = asyncio.Lock()
        self._closed: bool = False

    async def _splash_start_visible(self, jpeg: bytes) -> bool:
        """Return True when a lower-half 'Start' splash button is still on screen."""
        try:
            # Downscaled live-stream JPEGs (e.g. 1024x640 q70) can drop white-on-blue
            # splash buttons in FastOCR; capture a crisp full-res frame on this rare check.
            probe_jpeg = jpeg
            client = getattr(getattr(self, "actor", None), "client", None)
            if client is not None:
                eff_region = (
                    self.actor._resolve_effective_region(self.region)
                    if hasattr(self.actor, "_resolve_effective_region")
                    else self.region
                )
                if eff_region is None and callable(getattr(client, "capture", None)):
                    try:
                        next_fid = self.actor._next_frame_id() if hasattr(self.actor, "_next_frame_id") else 1
                        frame = await client.capture(next_fid, 1, scale=1.0, quality=92, overlay_cursor=False)
                        raw = bytes(getattr(frame, "jpeg_bytes", b"") or b"")
                        if raw:
                            probe_jpeg = self.actor._apply_privacy_mask(raw, eff_region)
                    except Exception:
                        pass
            from .fast_ocr import get_fast_ocr as _get_ocr

            ocr_inst = getattr(self.actor, "_fast_ocr", None) or _get_ocr()
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return False
            hit = ocr_inst.locate_targets(probe_jpeg, ["Start"])[0]
            return bool(hit is not None and hit.status == "found" and hit.point is not None and hit.point[1] >= 550)
        except Exception:
            return False

    def abort(self) -> None:
        """Request immediate session termination and motor cleanup."""
        self._abort_event.set()

    async def close(self) -> None:
        """Close resources owned by this session (closes internally created motor controller)."""
        self._closed = True
        if self._owns_motor:
            with contextlib.suppress(Exception):
                await self.motor.close("session_close")

    def _motor_finished(self, job_id: str, result: ActorRunResult | None) -> None:
        self._latest_motor_receipt = (job_id, _motor_feedback(result))
        self._trace(
            "motor_finished", job_id=job_id, ok=bool(result and result.ok),
            elapsed_ms=result.total_ms if result else None,
            clicks=result.clicks_executed if result else 0,
            status=result.status if result else "error",
            steps=[{"kind": step.kind, "status": step.status, "elapsed_ms": step.elapsed_ms}
                   for step in result.steps] if result else [],
        )

    def _trace(self, event: str, **values: Any) -> None:
        if self.trace_fn is None:
            return
        payload = {"event": event, "at_ms": round(monotonic_ms(), 2), **values}
        safe_payload = _scrub_obj(payload, self._secrets)
        try:
            self.trace_fn(safe_payload)
        except Exception as exc:
            _log.warning("LiveOmniSession trace_fn raised: %s", scrub_secrets(str(exc), secrets=self._secrets))

    def _scrub(self, text: str) -> str:
        return scrub_secrets(text, secrets=self._secrets)

    async def _send_json(self, ws: Any, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        async with self._ws_send_lock:
            await ws.send(raw)

    async def _capture_masked_frame(self) -> tuple[bytes, Any | None]:
        """Capture latest screen frame, downscale, and ALWAYS apply `actor._apply_privacy_mask`."""
        eff_region = (
            self.actor._resolve_effective_region(self.region)
            if hasattr(self.actor, "_resolve_effective_region")
            else self.region
        )
        overlay = getattr(self.actor, "overlay", None)
        ctx = overlay.self_masked() if overlay is not None else contextlib.nullcontext()
        client = self.actor.client
        await _ensure_client_ready(client)
        raw_rgb: Any | None = None
        raw_jpeg = b""
        mask_region: tuple[int, int, int, int] | None = eff_region

        async with ctx:
            if eff_region is None and callable(getattr(client, "capture_raw", None)):
                disp_w = int(getattr(client, "width", 0) or self.actor.display_size[0] or 1920)
                scale = min(1.0, float(self.config.max_width) / float(disp_w)) if self.config.max_width > 0 else 1.0
                frame = await client.capture_raw(scale=scale)
                raw_rgb = getattr(frame, "rgb", None)
                if raw_rgb is not None:
                    raw_jpeg = _encode_rgb_to_jpeg(
                        raw_rgb,
                        max_width=self.config.max_width,
                        quality=self.config.jpeg_quality,
                    )
            if not raw_jpeg:
                next_fid = self.actor._next_frame_id() if hasattr(self.actor, "_next_frame_id") else 1
                if eff_region is not None and callable(getattr(client, "capture_region", None)):
                    rx, ry, rw, rh = eff_region
                    frame = await client.capture_region(
                        next_fid, 1, rx, ry, rw, rh, quality=self.config.jpeg_quality
                    )
                    raw_jpeg = bytes(getattr(frame, "jpeg_bytes", b"") or b"")
                else:
                    disp_w = int(getattr(client, "width", 0) or self.actor.display_size[0] or 1920)
                    disp_h = int(getattr(client, "height", 0) or self.actor.display_size[1] or 1080)
                    scale = (
                        min(1.0, float(self.config.max_width) / float(disp_w))
                        if self.config.max_width > 0
                        else 1.0
                    )
                    frame = await client.capture(
                        next_fid, 1, scale=scale, quality=self.config.jpeg_quality, overlay_cursor=False
                    )
                    raw_jpeg = bytes(getattr(frame, "jpeg_bytes", b"") or b"")
                    if eff_region is not None:
                        cropped = _crop_jpeg_to_region(
                            raw_jpeg,
                            eff_region,
                            src_size=(disp_w, disp_h),
                            quality=self.config.jpeg_quality,
                        )
                        if cropped is not None:
                            raw_jpeg = cropped
                        else:
                            mask_region = None
                raw_jpeg = _resize_jpeg_if_needed(
                    raw_jpeg,
                    max_width=self.config.max_width,
                    quality=self.config.jpeg_quality,
                )

        masked_jpeg = self.actor._apply_privacy_mask(raw_jpeg, mask_region)
        self._latest_masked_jpeg = masked_jpeg
        # If privacy masking altered the frame, derive motion thumbnail from the masked JPEG
        motion_src_rgb = raw_rgb if (raw_rgb is not None and masked_jpeg == raw_jpeg) else None
        small_rgb = _downsample_for_motion(motion_src_rgb, masked_jpeg)
        return masked_jpeg, small_rgb

    async def _check_safety(self, steps: list[Any]) -> dict[str, Any] | None:
        guard = self.safety_guard
        if guard is None:
            return None
        for step in steps:
            for lbl in _iter_safety_strings(step):
                verdict = guard.inspect(target_label=lbl, action_type=step.kind)
                if not verdict.safe:
                    allowed, final_v = await guard.gate(
                        verdict,
                        overlay=getattr(self.actor, "overlay", None),
                        abort_event=self._abort_event,
                    )
                    if not allowed:
                        return {
                            "ok": False,
                            "error": "blocked_safety",
                            "review_prompt": final_v.to_review_prompt(),
                        }
        return None

    async def _execute_tool(
        self,
        ws: Any,
        ev: _ToolCallEvent,
        session_stop: asyncio.Event,
        conn_stop: asyncio.Event,
    ) -> None:
        t0 = monotonic_ms()
        self._tool_calls += 1
        self._last_tool_call_s = monotonic_s()
        name = ev.name
        args = ev.args
        call_id = ev.call_id
        response: dict[str, Any]
        should_stop_done = False

        try:
            if "_raw_arguments" in args:
                response = {"ok": False, "error": "invalid_json_arguments"}
            elif name == "act":
                raw_steps = args.get("steps")
                if not isinstance(raw_steps, list) or not raw_steps:
                    response = {"ok": False, "error": "missing_or_empty_steps"}
                else:
                    try:
                        parsed_steps = _validated_live_steps(raw_steps, self.region)
                    except Exception as exc:
                        response = {"ok": False, "error": f"invalid_steps:{self._scrub(str(exc))}"}
                    else:
                        if not parsed_steps:
                            response = {"ok": False, "error": "no_valid_steps"}
                        else:
                            blocked = await self._check_safety(parsed_steps)
                            if blocked is not None:
                                response = blocked
                            else:
                                replace = bool(args.get("replace", True))
                                step_kinds = [s.kind for s in parsed_steps]
                                has_reactive = any(k in _REACTIVE_STEP_KINDS for k in step_kinds)
                                only_wait = all(k == "wait_settle" for k in step_kinds)
                                autonomous_steps = [
                                    s
                                    for s in raw_steps
                                    if isinstance(s, dict)
                                    and (
                                        s.get("kind") in _AUTONOMOUS_CONTROLLER_KINDS
                                        or (
                                            s.get("kind") == "hold_and_track"
                                            and (bool(s.get("voice_targets")) or bool(s.get("release_on")))
                                        )
                                    )
                                ]
                                has_autonomous = bool(autonomous_steps)
                                reactive_kinds = tuple(sorted({str(s.get("kind")) for s in autonomous_steps})) if has_autonomous else ()
                                reactive_sig = (
                                    json.dumps(reactive_kinds)
                                    if has_autonomous
                                    else ""
                                )
                                is_realtime_profile = self.config.resolved_profile == "realtime"
                                # Reorder [autonomous_controller, click] -> [click, autonomous_controller] so a
                                # bundled Start click never sits behind a 300s continuous controller.
                                if is_realtime_profile and has_autonomous and self._tool_calls <= 3 and step_kinds and step_kinds[0] in _AUTONOMOUS_CONTROLLER_KINDS:
                                    late_clicks = [s for s in parsed_steps if s.kind == "click"]
                                    if late_clicks:
                                        parsed_steps = late_clicks + [s for s in parsed_steps if s.kind != "click"]
                                        step_kinds = [s.kind for s in parsed_steps]
                                # If Start was already clicked on an earlier turn, drop the redundant leading Start
                                # click so a bundled [click Start, <autonomous_controller>] never aborts with not_found.
                                if (
                                    is_realtime_profile
                                    and has_autonomous
                                    and len(parsed_steps) >= 2
                                    and parsed_steps[0].kind == "click"
                                    and "start" in str(getattr(parsed_steps[0], "target", "") or "").strip().lower()
                                    and self._latest_masked_jpeg
                                    and not await self._splash_start_visible(self._latest_masked_jpeg)
                                ):
                                    parsed_steps = parsed_steps[1:]
                                    step_kinds = [s.kind for s in parsed_steps]
                                st_before = self.motor.active_state()
                                active_is_autonomous = (
                                    bool(st_before["running"])
                                    and self._active_reactive_job is not None
                                    and self._active_reactive_job[0] == st_before["job_id"]
                                )
                                active_is_solver = (
                                    bool(st_before["running"])
                                    and self._active_solver_job is not None
                                    and self._active_solver_job[0] == st_before["job_id"]
                                    and (monotonic_s() - self._active_solver_job[2]) < 15.0
                                )
                                solver_sig = (
                                    json.dumps(sorted({k for k in step_kinds if k in _FINITE_SOLVER_KINDS}))
                                    if any(k in _FINITE_SOLVER_KINDS for k in step_kinds)
                                    else ""
                                )
                                active_kinds: list[str] = []
                                if active_is_autonomous and self._active_reactive_job is not None:
                                    with contextlib.suppress(Exception):
                                        parsed_ak = json.loads(self._active_reactive_job[1])
                                        if isinstance(parsed_ak, list):
                                            active_kinds = [str(x) for x in parsed_ak]
                                watch_hijack = (
                                    active_is_autonomous
                                    and reactive_kinds == ("watch_and_track",)
                                    and bool(active_kinds)
                                    and "watch_and_track" not in active_kinds
                                )
                                if (
                                    replace
                                    and active_is_solver
                                ):
                                    latency_ms = round(monotonic_ms() - t0, 3)
                                    response = {
                                        "ok": True,
                                        "status": "already_running",
                                        "job_id": st_before["job_id"],
                                        "step_count": len(parsed_steps),
                                        "step_kinds": step_kinds,
                                        "barge_in": False,
                                        "latency_ms": latency_ms,
                                        "silent": True,
                                        "note": (
                                            "Solver is still executing in background; wait silently "
                                            "for it to finish placing items and submitting."
                                        ),
                                    }
                                elif (
                                    replace
                                    and active_is_autonomous
                                    and (
                                        (reactive_sig and self._active_reactive_job == (st_before["job_id"], reactive_sig))
                                        or not has_autonomous
                                        or watch_hijack
                                    )
                                ):
                                    latency_ms = round(monotonic_ms() - t0, 3)
                                    response = {
                                        "ok": True,
                                        "status": "already_running",
                                        "job_id": st_before["job_id"],
                                        "step_count": len(parsed_steps),
                                        "step_kinds": step_kinds,
                                        "barge_in": False,
                                        "latency_ms": latency_ms,
                                        "silent": True,
                                        "note": (
                                            "Controller is already running in background; let it complete "
                                            "or call stop_current_action to cancel."
                                        ),
                                    }
                                elif any(
                                    isinstance(s, dict)
                                    and s.get("kind") == "hold_and_track"
                                    and not [str(v).strip() for v in (s.get("voice_targets") or []) if str(v).strip()]
                                    and not str(s.get("target") or "").strip()
                                    for s in raw_steps
                                ):
                                    latency_ms = round(monotonic_ms() - t0, 3)
                                    response = {
                                        "ok": False,
                                        "error": "missing_voice_targets",
                                        "latency_ms": latency_ms,
                                        "silent": False,
                                        "note": (
                                            "hold_and_track needs voice_targets: [\"<field1>\", \"<field2>\", ...] "
                                            "(or an explicit target) — re-send [click Start (if still visible), "
                                            "{\"kind\": \"hold_and_track\", \"voice_targets\": [...], "
                                            "\"release_on\": \"show everything|let go\", \"track_timeout_ms\": 300000}]."
                                        ),
                                    }
                                elif is_realtime_profile and (
                                    mismatch_note := _controller_goal_mismatch(
                                        step_kinds,
                                        str(getattr(self.actor, "_active_goal", "") or ""),
                                        used_speech_loop=self._speech_loop_attempted,
                                    )
                                ):
                                    latency_ms = round(monotonic_ms() - t0, 3)
                                    response = {
                                        "ok": False,
                                        "error": "controller_mismatch",
                                        "latency_ms": latency_ms,
                                        "silent": False,
                                        "note": mismatch_note,
                                    }
                                elif (
                                    is_realtime_profile
                                    and has_autonomous
                                    and step_kinds
                                    and step_kinds[0] in _AUTONOMOUS_CONTROLLER_KINDS
                                    and self._tool_calls <= 3
                                    and self._latest_masked_jpeg
                                    and await self._splash_start_visible(self._latest_masked_jpeg)
                                ):
                                    latency_ms = round(monotonic_ms() - t0, 3)
                                    response = {
                                        "ok": False,
                                        "error": "start_button_visible",
                                        "latency_ms": latency_ms,
                                        "note": (
                                            "A 'Start' button is still visible on the splash screen. "
                                            "Bundle [{\"kind\": \"click\", \"target\": \"Start\"}, "
                                            f"{{\"kind\": \"{step_kinds[0]}\", ...}}] in ONE act call!"
                                        ),
                                    }
                                elif (
                                    is_realtime_profile
                                    and not has_reactive
                                    and not has_autonomous
                                    and step_kinds
                                    and "solve_schedule_grid" not in step_kinds
                                    and any(k in ("drag", "drag_many", "click") for k in step_kinds)
                                    and self._latest_masked_jpeg
                                    and (
                                        self._last_solve_grid_s == 0.0
                                        or (monotonic_s() - self._last_solve_grid_s) >= 20.0
                                    )
                                    and _looks_like_schedule_grid(self._latest_masked_jpeg)
                                ):
                                    latency_ms = round(monotonic_ms() - t0, 3)
                                    response = {
                                        "ok": False,
                                        "error": "schedule_grid_visible",
                                        "latency_ms": latency_ms,
                                        "silent": False,
                                        "note": (
                                            "A colored-header schedule grid with bottom circular badges "
                                            "and a corner orange checkmark is visible. Immediately call "
                                            "{\"kind\": \"solve_schedule_grid\", \"track_timeout_ms\": 15000} "
                                            "instead of dragging or clicking manually!"
                                        ),
                                    }
                                else:
                                    before_interrupts = int(st_before["interrupt_count"])
                                    reason = "live_barge_in" if (replace and st_before["running"]) else "live_act"
                                    job_id = await self.motor.submit(
                                        parsed_steps,
                                        replace=replace,
                                        region=self.region,
                                        reason=reason,
                                    )
                                    self._active_reactive_job = (job_id, reactive_sig) if reactive_sig else None
                                    self._active_solver_job = (job_id, solver_sig, monotonic_s()) if solver_sig else None
                                    latency_ms = round(monotonic_ms() - t0, 3)
                                    st_after = self.motor.active_state()
                                    did_barge = int(st_after["interrupt_count"]) > before_interrupts
                                    if did_barge:
                                        self._barge_ins += 1
                                        self._trace(
                                            "live_barge_in",
                                            reason="act_replace",
                                            job_id=job_id,
                                            latency_ms=latency_ms,
                                            released=True,
                                        )
                                    if call_id:
                                        self._call_to_job[call_id] = job_id
                                        if len(self._call_to_job) > 128:
                                            oldest = next(iter(self._call_to_job))
                                            self._call_to_job.pop(oldest, None)
                                    # Handle race where toolCallCancellation arrived mid-submit
                                    if call_id and call_id in self._cancelled_call_ids:
                                        receipt = await self.motor.interrupt("tool_call_cancellation")
                                        self._active_reactive_job = None
                                        self._active_solver_job = None
                                        if receipt.interrupted:
                                            self._barge_ins += 1
                                            self._trace(
                                                "live_barge_in",
                                                reason="tool_call_cancellation",
                                                job_id=receipt.job_id,
                                                latency_ms=receipt.latency_ms,
                                                released=receipt.released,
                                            )
                                        return
                                    self._trace(
                                        "plan",
                                        ok=True,
                                        latency_ms=latency_ms,
                                        transport=self.config.protocol,
                                        tool="act",
                                        steps=step_kinds,
                                    )
                                    response = {
                                        "ok": True,
                                        "job_id": job_id,
                                        "step_count": len(parsed_steps),
                                        "step_kinds": step_kinds,
                                        "barge_in": did_barge,
                                        "latency_ms": latency_ms,
                                        "silent": True,
                                    }
                                    if has_reactive:
                                        self._manual_repeat_streak = 0
                                        if "speech_loop" in step_kinds:
                                            self._speech_loop_attempted = True
                                        if "solve_schedule_grid" in step_kinds:
                                            self._last_solve_grid_s = monotonic_s()
                                        response["status"] = "running_in_background"
                                        response["note"] = (
                                            "Reactive controller is actively running in background; "
                                            "do NOT re-call act for the same controller while running."
                                        )
                                    elif only_wait:
                                        response["note"] = (
                                            "Video/audio already stream continuously; emit concrete actions "
                                            "(click, draw_path, drag, fill_cells, etc.) instead of wait_settle."
                                        )
                                    elif step_kinds and all(
                                        k in ("click", "drag", "hotkey", "click_many", "drag_many")
                                        for k in step_kinds
                                    ):
                                        self._manual_repeat_streak += 1
                                        if step_kinds == ["hotkey"] and (self._tool_calls <= 5 or self._manual_repeat_streak >= 2):
                                            response["tip"] = (
                                                "Do not press hotkey manually! Immediately call the matching 60-FPS local "
                                                "controller instead: speech_loop (keys='enter', interval_ms=140, "
                                                "addressee='<your name>', stop_keys='space', repeat=10, track_timeout_ms=300000) "
                                                "for spoken word/name+stop commands, audio_trigger for heard melody/tune "
                                                "matching, rhythm_lanes for falling piano notes, watch_cue_bars for Ready->Play now "
                                                "countdown cue bars, or watch_and_track ONLY for identical objects physically shuffling."
                                            )
                                            response["silent"] = False
                                        elif (
                                            step_kinds == ["click"]
                                            and self._manual_repeat_streak >= 2
                                            and not self._speech_loop_attempted
                                            and any(
                                                t in str(getattr(self.actor, "_active_goal", "") or "").lower()
                                                for t in _CONTROLLER_GOAL_TERMS["speech_loop"][1]
                                            )
                                        ):
                                            response["tip"] = (
                                                "Do NOT click manually! Immediately call speech_loop "
                                                "(keys='enter', interval_ms=140, addressee='<your name>', "
                                                "stop_keys='space', repeat=10, track_timeout_ms=300000) now!"
                                            )
                                            response["silent"] = False
                                        elif self._manual_repeat_streak in (3, 6):
                                            response["tip"] = (
                                                "Repeated manual step detected: if a 60-FPS local controller matches "
                                                "this task, call it immediately instead of repeating manual drag/click/hotkey: "
                                                "speech_loop (pressing Enter/button repeatedly while listening for your name + stop phrase), "
                                                "watch_and_track (identical shuffling objects), audio_trigger (heard melody/tune matching), "
                                                "rhythm_lanes (falling piano notes), watch_cue_bars (Ready->Play now countdown bars), "
                                                "hold_and_track (hold/redact moving labeled fields), sort_topview (top-view conveyor sorting), "
                                                "bridge_gaps (draw bridges across gaps), select_by_speech (pick thumbnails by spoken time), "
                                                "solve_schedule_grid (colored-header schedule grid), match_silhouettes (dashed slots), "
                                                "or match_color_row (target dots above cycling bulbs)."
                                            )
                                            response["silent"] = False
                                    else:
                                        self._manual_repeat_streak = 0

            elif name == "stop_current_action":
                reason = str(args.get("reason") or "model_stop")
                reason_l = reason.lower()
                st_cur = self.motor.active_state()
                active_is_auto = (
                    bool(st_cur["running"])
                    and self._active_reactive_job is not None
                    and self._active_reactive_job[0] == st_cur["job_id"]
                )
                manual_override = any(
                    tok in reason_l for tok in ("manual", "click", "select", "switch", "previous", "next")
                )
                explicit_stop = (not manual_override) and any(
                    tok in reason_l
                    for tok in (
                        "user_said_stop",
                        "user_stop",
                        "user_barge",
                        "abort",
                        "cancel",
                        "barge",
                        "emergency",
                        "safety",
                        "done",
                        "complete",
                        "finished",
                        "exit",
                        "error",
                        "stuck",
                    )
                )
                if active_is_auto and not explicit_stop:
                    response = {
                        "ok": True,
                        "interrupted": False,
                        "status": "already_running",
                        "job_id": st_cur["job_id"],
                        "reason": reason,
                        "silent": True,
                        "note": (
                            "Autonomous reactive controller is running cleanly across levels; "
                            "wait for it to finish."
                        ),
                    }
                else:
                    receipt = await self.motor.interrupt(reason)
                    self._active_reactive_job = None
                    self._active_solver_job = None
                    if receipt.interrupted:
                        self._barge_ins += 1
                        self._trace(
                            "live_barge_in",
                            reason=receipt.reason,
                            job_id=receipt.job_id,
                            latency_ms=receipt.latency_ms,
                            released=receipt.released,
                        )
                    response = {
                        "ok": True,
                        "interrupted": receipt.interrupted,
                        "job_id": receipt.job_id,
                        "reason": receipt.reason,
                        "latency_ms": receipt.latency_ms,
                        "released": receipt.released,
                    }

            elif name == "memory_set":
                ks = normalize_key(args.get("key"))
                if not ks:
                    response = {"ok": False, "error": "invalid_key"}
                else:
                    val = args.get("value")
                    val_s = "" if val is None else str(val)[:400]
                    self._memory[ks] = val_s
                    while len(self._memory) > 64:
                        oldest = next(iter(self._memory))
                        self._memory.pop(oldest, None)
                    response = {"ok": True, "key": ks, "memory_count": len(self._memory)}

            elif name == "memory_delete":
                ks = normalize_key(args.get("key"))
                if not ks:
                    response = {"ok": False, "error": "invalid_key"}
                else:
                    del_text = self._memory.pop(ks, None) is not None
                    del_vis = self.visual_memory.delete(ks)
                    response = {
                        "ok": True,
                        "key": ks,
                        "deleted_text": del_text,
                        "deleted_visual": del_vis,
                    }

            elif name == "memory_pin_crop":
                ks = normalize_key(args.get("key"))
                box = args.get("box")
                note = str(args.get("note") or "")
                if not self._latest_masked_jpeg:
                    await self._capture_masked_frame()
                item = self.visual_memory.pin_crop(ks, self._latest_masked_jpeg, box, note=note)
                if item is None:
                    response = {"ok": False, "error": "invalid_crop_or_key"}
                else:
                    response = {
                        "ok": True,
                        "key": item.key,
                        "note": item.note,
                        "box": list(item.box_norm),
                        "visual_memory_keys": self.visual_memory.keys(),
                    }

            elif name == "memory_recall":
                raw_keys = args.get("keys")
                req_keys: list[str] | None
                if raw_keys is None:
                    req_keys = None
                elif isinstance(raw_keys, list):
                    req_keys = [str(k) for k in raw_keys if k is not None]
                else:
                    req_keys = [str(raw_keys)]
                sheet_jpeg = self.visual_memory.compose_recall_sheet(req_keys)
                desc = self.visual_memory.describe_items(req_keys)
                recalled_keys = [it.key for it in self.visual_memory.select_items(req_keys)]
                injected = False
                if sheet_jpeg:
                    for recall_msg in self.adapter.build_recall_messages(
                        sheet_jpeg,
                        desc,
                        trigger_response=False,
                        now_s=monotonic_s(),
                    ):
                        await self._send_json(ws, recall_msg)
                    self._recall_sheets_sent += 1
                    injected = True
                response = {
                    "ok": True,
                    "recalled_keys": recalled_keys,
                    "summary": desc,
                    "injected": injected,
                }

            elif name == "done":
                receipt = await self.motor.interrupt("session_done")
                self._done = True
                self._summary = str(args.get("summary") or "")
                should_stop_done = True
                latency_ms = round(monotonic_ms() - t0, 3)
                self._trace(
                    "plan",
                    ok=True,
                    latency_ms=latency_ms,
                    transport=self.config.protocol,
                    tool="done",
                    steps=[],
                )
                response = {
                    "ok": True,
                    "done": True,
                    "summary": self._summary,
                    "released": receipt.released,
                }

            else:
                response = {"ok": False, "error": f"unknown_tool:{name}"}

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            response = {"ok": False, "error": f"{type(exc).__name__}: {self._scrub(str(exc))}"}

        elapsed_ms = round(monotonic_ms() - t0, 3)
        self._trace(
            "live_tool_call",
            tool=name,
            call_id=call_id,
            ok=bool(response.get("ok", False)),
            error=str(response.get("error") or "")[:120],
            latency_ms=elapsed_ms,
        )

        if call_id and call_id in self._cancelled_call_ids and not should_stop_done:
            return

        for out_msg in self.adapter.encode_tool_response(call_id, name, response):
            with contextlib.suppress(Exception):
                await self._send_json(ws, out_msg)

        if should_stop_done:
            session_stop.set()
            conn_stop.set()

    async def _handle_cancellation(
        self,
        call_ids: tuple[str, ...],
        inflight_tasks: dict[str, asyncio.Task[Any]],
    ) -> None:
        active_job_id = self.motor.active_state().get("job_id")
        should_interrupt_motor = False
        for cid in call_ids:
            self._cancelled_call_ids.add(cid)
            task = inflight_tasks.pop(cid, None)
            if task is not None and not task.done():
                task.cancel()
            mapped_job = self._call_to_job.get(cid)
            if mapped_job is not None and mapped_job == active_job_id:
                should_interrupt_motor = True
        if should_interrupt_motor:
            receipt = await self.motor.interrupt("tool_call_cancellation")
            if receipt.interrupted:
                self._barge_ins += 1
                self._trace(
                    "live_barge_in",
                    reason="tool_call_cancellation",
                    job_id=receipt.job_id,
                    latency_ms=receipt.latency_ms,
                    released=receipt.released,
                )

    async def _run_connection(
        self,
        ws: Any,
        *,
        goal: str,
        system_instruction: str,
        audio_queue: asyncio.Queue[tuple[bytes, float]],
        session_stop: asyncio.Event,
        deadline_s: float,
        duration_limit: float,
    ) -> tuple[str, str | None, int | None, bool]:
        """Run one connected WebSocket lifecycle.

        Returns `(outcome, error_msg, close_code, should_retry)` where outcome is one of:
        `"done"`, `"aborted"`, `"timeout"`, `"go_away"`, `"fatal_error"`, `"disconnected"`, `"setup_timeout"`.
        """
        self.adapter.reset_connection_state()
        conn_stop = asyncio.Event()
        setup_ready = asyncio.Event()
        if not self.adapter.requires_setup_ack:
            setup_ready.set()

        tool_queue: asyncio.Queue[_ToolCallEvent] = asyncio.Queue()
        inflight_tool_tasks: dict[str, asyncio.Task[Any]] = {}
        tracked_tasks: set[asyncio.Task[Any]] = set()
        fatal_outcome: list[tuple[str, str]] = []
        go_away_flag = False
        close_exc_holder: list[BaseException] = []

        def _track(t: asyncio.Task[Any]) -> None:
            tracked_tasks.add(t)
            t.add_done_callback(tracked_tasks.discard)

        # Send initial setup message(s) immediately upon connect
        try:
            for msg in self.adapter.build_setup_messages(goal, system_instruction, self.config):
                await self._send_json(ws, msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return self._handle_close_exception(exc)

        async def _tool_worker() -> None:
            while not conn_stop.is_set() and not self._abort_event.is_set() and not session_stop.is_set():
                try:
                    ev = await asyncio.wait_for(tool_queue.get(), timeout=0.1)
                except TimeoutError:
                    continue
                except asyncio.CancelledError:
                    raise
                if ev.call_id and ev.call_id in self._cancelled_call_ids:
                    continue
                t = asyncio.create_task(
                    self._execute_tool(ws, ev, session_stop, conn_stop),
                    name=f"seatbox-live-tool-{ev.name}",
                )
                if ev.call_id:
                    inflight_tool_tasks[ev.call_id] = t
                try:
                    await t
                except asyncio.CancelledError:
                    cur = asyncio.current_task()
                    if cur is not None and cur.cancelling() > 0:
                        if not t.done():
                            t.cancel()
                            with contextlib.suppress(BaseException):
                                await t
                        raise
                    continue
                finally:
                    if ev.call_id:
                        inflight_tool_tasks.pop(ev.call_id, None)

        async def _reader_loop() -> None:
            nonlocal go_away_flag
            try:
                async for raw in ws:
                    if isinstance(raw, bytes):
                        raw_str = raw.decode("utf-8", errors="replace")
                    else:
                        raw_str = str(raw)
                    try:
                        parsed = json.loads(raw_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(parsed, dict):
                        continue

                    for ev in self.adapter.parse_inbound(parsed):
                        self.adapter.on_inbound_event(ev)
                        if isinstance(ev, _SetupCompleteEvent):
                            setup_ready.set()
                        elif isinstance(ev, _ToolCallEvent):
                            tool_queue.put_nowait(ev)
                        elif isinstance(ev, _ToolCallCancelEvent):
                            ct = asyncio.create_task(
                                self._handle_cancellation(ev.call_ids, inflight_tool_tasks),
                                name="seatbox-live-tool-cancel",
                            )
                            _track(ct)
                        elif isinstance(ev, _GoAwayEvent):
                            go_away_flag = True
                            conn_stop.set()
                            return
                        elif isinstance(ev, _FatalErrorEvent):
                            fatal_outcome.append((ev.stop_reason, self._scrub(ev.message)))
                            conn_stop.set()
                            return
                        elif isinstance(ev, _TransientErrorEvent):
                            _log.warning("Live protocol transient error: %s", self._scrub(ev.message))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                close_exc_holder.append(exc)
                conn_stop.set()
            else:
                conn_stop.set()

        reader_task = asyncio.create_task(_reader_loop(), name="seatbox-live-reader")
        tool_worker_task = asyncio.create_task(_tool_worker(), name="seatbox-live-tool-worker")

        async def _stop_early_tasks() -> None:
            conn_stop.set()
            early_tasks = [reader_task, tool_worker_task, *list(tracked_tasks)]
            for t in early_tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*early_tasks, return_exceptions=True)

        # Wait for setupComplete when required (Gemini Live)
        if not setup_ready.is_set():
            rem_deadline = deadline_s - monotonic_s()
            if rem_deadline <= 0.0:
                await _stop_early_tasks()
                return ("timeout", f"Session exceeded max_duration_s={duration_limit}", None, False)
            deadline_limited = rem_deadline <= self.config.setup_timeout_s
            rem_setup = min(self.config.setup_timeout_s, rem_deadline)
            setup_waiter = asyncio.create_task(setup_ready.wait(), name="seatbox-live-setup-wait")
            stop_waiter = asyncio.create_task(conn_stop.wait(), name="seatbox-live-stop-wait")
            abort_waiter = asyncio.create_task(self._abort_event.wait(), name="seatbox-live-abort-wait")
            try:
                done_set, pending_set = await asyncio.wait(
                    {setup_waiter, stop_waiter, abort_waiter},
                    timeout=rem_setup,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for p in (setup_waiter, stop_waiter, abort_waiter):
                    if not p.done():
                        p.cancel()
                await asyncio.gather(setup_waiter, stop_waiter, abort_waiter, return_exceptions=True)

            if not setup_ready.is_set():
                await _stop_early_tasks()
                if self._abort_event.is_set():
                    return ("aborted", None, None, False)
                if fatal_outcome:
                    sr, msg = fatal_outcome[0]
                    return (sr, msg, None, False)
                if close_exc_holder:
                    return self._handle_close_exception(close_exc_holder[0])
                if not done_set:
                    if deadline_limited or monotonic_s() >= deadline_s:
                        return ("timeout", f"Session exceeded max_duration_s={duration_limit}", None, False)
                    return (
                        "setup_timeout",
                        f"Timed out waiting for setupComplete after {self.config.setup_timeout_s}s",
                        None,
                        False,
                    )
                return self._handle_ws_eof(ws, default_reason="Connection closed before setupComplete")

        # Prime the live video buffer with Frame 1 before the post-setup goal prompt so Turn 1
        # never answers blind (especially on silent screens where Gemini Live sees realtimeInput.video).
        init_jpeg: bytes | None = None
        init_small: Any | None = None
        if self.adapter.requires_setup_ack and not self._done and not session_stop.is_set() and not conn_stop.is_set():
            try:
                init_jpeg, init_small = await self._capture_masked_frame()
                if init_jpeg and not self._done and not session_stop.is_set() and not conn_stop.is_set():
                    await self._send_json(ws, self.adapter.encode_video_frame(init_jpeg))
                    self._frames_sent += 1
                    host = (urlsplit(self.config.url).hostname or "").lower()
                    if host not in ("127.0.0.1", "localhost", "::1"):
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(conn_stop.wait(), timeout=0.35)
            except asyncio.CancelledError:
                await _stop_early_tasks()
                raise
            except Exception as exc:
                if self._done:
                    await _stop_early_tasks()
                    return ("done", None, 1000, False)
                _log.warning("Initial live frame prime failed: %s", self._scrub(str(exc)))
                init_jpeg, init_small = None, None

        if self._done:
            await _stop_early_tasks()
            return ("done", None, 1000, False)
        if self._abort_event.is_set():
            await _stop_early_tasks()
            return ("aborted", None, None, False)

        # Send post-setup goal prompt (e.g. Gemini clientContent)
        try:
            for post_msg in self.adapter.build_post_setup_messages(goal):
                if self._done or session_stop.is_set() or conn_stop.is_set():
                    break
                await self._send_json(ws, post_msg)
        except asyncio.CancelledError:
            await _stop_early_tasks()
            raise
        except Exception as exc:
            await _stop_early_tasks()
            if self._done:
                return ("done", None, 1000, False)
            return self._handle_close_exception(exc)

        if self._done:
            await _stop_early_tasks()
            return ("done", None, 1000, False)

        async def _video_pump() -> None:
            static_iv = 1.0 / max(0.1, float(self.config.fps_static))
            active_iv = 1.0 / max(0.1, float(self.config.fps_active))
            poll_iv = min(static_iv, active_iv)
            prev_small: Any | None = init_small
            last_send_s = monotonic_s() if init_jpeg else 0.0
            first_frame = not bool(init_jpeg)
            last_completed = int(self.motor.active_state().get("completed_count", 0))

            while not conn_stop.is_set() and not self._abort_event.is_set() and not session_stop.is_set():
                try:
                    jpeg, cur_small = await self._capture_masked_frame()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    _log.warning("Live video capture error: %s", self._scrub(str(exc)))
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(conn_stop.wait(), timeout=poll_iv)
                    continue

                if conn_stop.is_set() or self._abort_event.is_set() or session_stop.is_set():
                    return

                now = monotonic_s()
                mst = self.motor.active_state()
                motor_running = bool(mst.get("running", False))
                cur_completed = int(mst.get("completed_count", 0))
                motor_note: str | None = None
                receipt = self._latest_motor_receipt
                if not motor_running:
                    if receipt is not None:
                        motor_note = receipt[1]
                    elif not self._owns_motor and cur_completed > last_completed:
                        motor_note = _motor_feedback(mst.get("last_result"))
                    last_completed = cur_completed

                delta = _compute_motion_delta(prev_small, cur_small)
                significant_delta = (not first_frame) and (delta > self.config.motion_threshold)
                should_send = (
                    first_frame
                    or bool(motor_note)
                    or (significant_delta and (now - last_send_s) >= active_iv * 0.9)
                    or ((now - last_send_s) >= static_iv * 0.95)
                )

                if should_send and jpeg:
                    try:
                        out_msgs = self.adapter.build_video_messages(
                            jpeg,
                            is_first=first_frame,
                            significant_delta=significant_delta,
                            now_s=now,
                            motor_running=motor_running,
                            motor_note=motor_note,
                        )
                        for out_msg in out_msgs:
                            await self._send_json(ws, out_msg)
                        if receipt is not None and receipt == self._latest_motor_receipt and motor_note:
                            # An in-flight model response can suppress a text nudge.
                            # Keep the receipt pending until an actual update was sent.
                            if len(out_msgs) > 1 or self.config.protocol != "gemini_live":
                                self._latest_motor_receipt = None
                        self._frames_sent += 1
                        last_send_s = now
                        prev_small = cur_small
                        first_frame = False
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        close_exc_holder.append(exc)
                        conn_stop.set()
                        return

                if (
                    self.config.resolved_profile == "realtime"
                    and self.config.protocol == "gemini_live"
                    and not motor_running
                    and not self._done
                    and self._tool_calls >= 1
                    and jpeg
                    and np is not None
                    and Image is not None
                    and (now - self._last_solve_grid_s) >= 12.0
                    and (now - self._last_grid_hint_s) >= 8.0
                    and not getattr(self.adapter, "response_in_flight", False)
                    and _looks_like_schedule_grid(jpeg)
                ):
                    self._last_grid_hint_s = now
                    try:
                        grid_nudge = {
                            "clientContent": {
                                "turns": [{
                                    "role": "user",
                                    "parts": [{
                                        "text": (
                                            "Visual check: a colored-header schedule grid with bottom circular badges "
                                            "and a corner orange checkmark is visible. Call "
                                            "{\"kind\": \"solve_schedule_grid\", \"track_timeout_ms\": 15000} "
                                            "immediately instead of dragging badges manually!"
                                        ),
                                    }],
                                }],
                                "turnComplete": True,
                            }
                        }
                        if hasattr(self.adapter, "response_in_flight"):
                            self.adapter.response_in_flight = True
                        if hasattr(self.adapter, "_response_started_s"):
                            self.adapter._response_started_s = now
                        await self._send_json(ws, grid_nudge)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        close_exc_holder.append(exc)
                        conn_stop.set()
                        return

                if (
                    self.config.resolved_profile == "realtime"
                    and self.config.protocol == "gemini_live"
                    and not motor_running
                    and not self._done
                    and self._tool_calls >= 1
                    and self._idle_nudges_sent < 48
                    and not getattr(self.adapter, "response_in_flight", False)
                    and (now - self._last_tool_call_s) >= 5.0
                    and (now - self._last_idle_nudge_s) >= 7.0
                ):
                    self._last_idle_nudge_s = now
                    self._idle_nudges_sent += 1
                    try:
                        nudge = {
                            "clientContent": {
                                "turns": [{
                                    "role": "user",
                                    "parts": [{
                                        "text": (
                                            "No action taken for 8s. Inspect the current screen and continue immediately "
                                            "(fix any miss, retry any incomplete step, or finish the remaining item — "
                                            "never wait silently for a timer)."
                                        ),
                                    }],
                                }],
                                "turnComplete": True,
                            }
                        }
                        if hasattr(self.adapter, "response_in_flight"):
                            self.adapter.response_in_flight = True
                        if hasattr(self.adapter, "_response_started_s"):
                            self.adapter._response_started_s = now
                        await self._send_json(ws, nudge)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        close_exc_holder.append(exc)
                        conn_stop.set()
                        return

                rem_deadline = deadline_s - monotonic_s()
                if rem_deadline <= 0.0:
                    conn_stop.set()
                    return
                sleep_s = min(poll_iv, rem_deadline)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(conn_stop.wait(), timeout=sleep_s)

        async def _audio_pump() -> None:
            while not conn_stop.is_set() and not self._abort_event.is_set() and not session_stop.is_set():
                try:
                    pcm16, _mono_s = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
                except TimeoutError:
                    continue
                except asyncio.CancelledError:
                    raise
                if not pcm16:
                    continue
                try:
                    await self._send_json(
                        ws,
                        self.adapter.encode_audio_chunk(pcm16, self.config.audio_sample_rate),
                    )
                    self._audio_chunks_sent += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    close_exc_holder.append(exc)
                    conn_stop.set()
                    return

        video_task = asyncio.create_task(_video_pump(), name="seatbox-live-video-pump")
        audio_task = (
            asyncio.create_task(_audio_pump(), name="seatbox-live-audio-pump")
            if self.audio_transcriber is not None
            else None
        )

        # Wait until connection ends, session finishes, abort fires, or max_duration_s expires
        rem_s = max(0.0, deadline_s - monotonic_s())
        wait_tasks: list[asyncio.Task[Any]] = [
            asyncio.create_task(conn_stop.wait(), name="seatbox-wait-conn-stop"),
            asyncio.create_task(session_stop.wait(), name="seatbox-wait-sess-stop"),
            asyncio.create_task(self._abort_event.wait(), name="seatbox-wait-abort"),
        ]
        try:
            done_w, _ = await asyncio.wait(wait_tasks, timeout=rem_s, return_when=asyncio.FIRST_COMPLETED)
            timed_out = not done_w
        finally:
            for wt in wait_tasks:
                if not wt.done():
                    wt.cancel()
            await asyncio.gather(*wait_tasks, return_exceptions=True)

            # Cooperatively drain video_task first so in-flight capture_raw() completes cleanly
            # instead of triggering NativeWaylandClient._abort_proc() on CancelledError.
            conn_stop.set()
            if not video_task.done():
                await asyncio.wait({video_task}, timeout=0.5)
            to_cancel: list[asyncio.Task[Any]] = [
                reader_task,
                tool_worker_task,
                *list(tracked_tasks),
            ]
            if not video_task.done():
                to_cancel.insert(0, video_task)
            if audio_task is not None:
                to_cancel.append(audio_task)
            for t in to_cancel:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*to_cancel, return_exceptions=True)
            if video_task.done() and not video_task.cancelled():
                with contextlib.suppress(BaseException):
                    video_task.exception()

        if self._done:
            return ("done", None, 1000, False)
        if self._abort_event.is_set():
            return ("aborted", None, None, False)
        if fatal_outcome:
            sr, msg = fatal_outcome[0]
            return (sr, msg, None, False)
        if go_away_flag:
            return ("go_away", "Server requested goAway reconnect", 1012, True)
        if timed_out or monotonic_s() >= deadline_s:
            return ("timeout", f"Session exceeded max_duration_s={duration_limit}", None, False)
        if close_exc_holder:
            return self._handle_close_exception(close_exc_holder[0])
        return self._handle_ws_eof(ws, default_reason="WebSocket connection closed")

    def _handle_ws_eof(self, ws: Any, *, default_reason: str) -> tuple[str, str | None, int | None, bool]:
        raw_code = getattr(ws, "close_code", None)
        code = int(raw_code) if isinstance(raw_code, int) else 1006
        reason = str(getattr(ws, "close_reason", None) or "")
        is_fatal, stop_reason = _classify_ws_close(code, reason)
        err_detail = f"WebSocket closed ({code}): {reason}".strip() if reason else f"{default_reason} ({code})"
        return (stop_reason, self._scrub(err_detail), code, not is_fatal)

    def _handle_close_exception(self, exc: BaseException) -> tuple[str, str | None, int | None, bool]:
        rcvd = getattr(exc, "rcvd", None)
        if rcvd is not None:
            code = int(getattr(rcvd, "code", 1006))
            reason = str(getattr(rcvd, "reason", "") or "")
        else:
            code = 1006
            reason = str(exc)
        is_fatal, stop_reason = _classify_ws_close(code, reason)
        err_msg = self._scrub(f"WebSocket closed ({code}): {reason}".strip())
        return (stop_reason, err_msg, code, not is_fatal)

    async def run(
        self,
        goal: str,
        *,
        system_instruction: str | None = None,
        max_duration_s: float | None = None,
    ) -> LiveSessionResult:
        """Run a full-duplex Live omni-modal session until `done`, abort, timeout, or terminal error."""
        # Lazy import websockets only when connecting
        ws_mod = _import_websockets()

        t_start = monotonic_s()
        duration_limit = float(self.config.max_duration_s if max_duration_s is None else max_duration_s)
        deadline_s = t_start + max(0.0, duration_limit)
        if system_instruction is not None:
            sys_prompt = system_instruction
        elif self.config.resolved_profile == "desktop":
            from .prompt_registry import build_desktop_system_prompt

            sys_prompt, _ = build_desktop_system_prompt(goal=goal, profile="desktop")
        else:
            sys_prompt = LIVE_SYSTEM_PROMPT
        self._secrets = self.config._secret_values()
        spec = self.adapter.build_connect_spec(self.config)

        # Reset per-run state
        self._abort_event.clear()
        self._latest_masked_jpeg = b""
        self._frames_sent = 0
        self._audio_chunks_sent = 0
        self._audio_chunks_dropped = 0
        self._tool_calls = 0
        self._barge_ins = 0
        self._reconnects = 0
        self._recall_sheets_sent = 0
        self._done = False
        self._summary = ""
        self._latest_motor_receipt = None
        self._call_to_job.clear()
        self._cancelled_call_ids.clear()
        self._active_reactive_job = None
        self._active_solver_job = None
        self._last_tool_call_s = 0.0
        self._last_idle_nudge_s = 0.0
        self._idle_nudges_sent = 0
        self._manual_repeat_streak = 0
        self._speech_loop_attempted = False
        self._last_solve_grid_s = 0.0
        self._last_grid_hint_s = 0.0

        prev_goal = getattr(self.actor, "_active_goal", "")
        self.actor._active_goal = goal

        loop = asyncio.get_running_loop()
        audio_queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=64)
        pcm_cb: Callable[[bytes, float], None] | None = None

        if self.audio_transcriber is not None and callable(getattr(self.audio_transcriber, "subscribe_pcm", None)):

            def _enqueue(chunk: bytes, mono_s: float) -> None:
                if audio_queue.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        audio_queue.get_nowait()
                    self._audio_chunks_dropped += 1
                with contextlib.suppress(asyncio.QueueFull):
                    audio_queue.put_nowait((chunk, mono_s))

            def _on_pcm(chunk: bytes, mono_s: float) -> None:
                if not chunk or loop.is_closed():
                    return
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_enqueue, chunk, mono_s)

            pcm_cb = _on_pcm
            self.audio_transcriber.subscribe_pcm(pcm_cb)

        session_stop = asyncio.Event()
        stop_reason = "unknown"
        error_msg: str | None = None
        attempt = 0

        parsed_host = (urlsplit(spec.url).hostname or "").lower()
        is_loopback = parsed_host in ("127.0.0.1", "localhost", "::1")
        connect_params = _ws_connect_params(ws_mod.connect)

        try:
            while not self._abort_event.is_set() and not self._done:
                remaining_s = deadline_s - monotonic_s()
                if remaining_s <= 0.0:
                    stop_reason = "timeout"
                    error_msg = f"Session exceeded max_duration_s={duration_limit}"
                    break

                attempt += 1
                self._trace(
                    "live_connect",
                    protocol=self.config.protocol,
                    model=spec.model,
                    url=spec.sanitized_url,
                    attempt=attempt,
                )

                # Clear stale buffered PCM before each fresh connection
                while not audio_queue.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        audio_queue.get_nowait()

                connect_kwargs: dict[str, Any] = {
                    "additional_headers": spec.headers or None,
                    "open_timeout": min(self.config.setup_timeout_s, remaining_s),
                    "max_size": 8 * 1024 * 1024,
                }
                if "close_timeout" in connect_params:
                    connect_kwargs["close_timeout"] = 1.0
                if is_loopback and "proxy" in connect_params:
                    connect_kwargs["proxy"] = None

                ws = None

                async def _do_connect(_kwargs: dict[str, Any] = connect_kwargs) -> Any:
                    return await ws_mod.connect(spec.url, **_kwargs)

                connect_task = asyncio.create_task(
                    _do_connect(),
                    name="seatbox-live-connect",
                )
                abort_waiter = asyncio.create_task(
                    self._abort_event.wait(),
                    name="seatbox-live-connect-abort",
                )
                try:
                    done_c, _ = await asyncio.wait(
                        {connect_task, abort_waiter},
                        timeout=remaining_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if connect_task in done_c:
                        ws = connect_task.result()
                    else:
                        connect_task.cancel()
                        with contextlib.suppress(BaseException):
                            late_ws = await connect_task
                            if late_ws is not None:
                                await _close_ws_bounded(late_ws, timeout=0.5)
                        if self._abort_event.is_set():
                            stop_reason = "aborted"
                            error_msg = None
                        else:
                            stop_reason = "timeout"
                            error_msg = f"Session exceeded max_duration_s={duration_limit}"
                        break
                except asyncio.CancelledError:
                    if not connect_task.done():
                        connect_task.cancel()
                    with contextlib.suppress(BaseException):
                        late_ws = await connect_task
                        if late_ws is not None:
                            await _close_ws_bounded(late_ws, timeout=0.5)
                    raise
                except Exception as exc:
                    http_status = _extract_http_status(exc)
                    if http_status in (401, 403):
                        stop_reason = "auth_error"
                        error_msg = self._scrub(f"Handshake rejected with HTTP {http_status}")
                        self._trace(
                            "live_disconnect",
                            code=http_status,
                            reason=error_msg,
                            reconnects=self._reconnects,
                            will_reconnect=False,
                        )
                        break
                    if http_status == 429:
                        stop_reason = "quota_exhausted"
                        error_msg = self._scrub("Handshake rejected with HTTP 429 (quota/rate limit)")
                        self._trace(
                            "live_disconnect",
                            code=429,
                            reason=error_msg,
                            reconnects=self._reconnects,
                            will_reconnect=False,
                        )
                        break
                    if http_status is not None and 400 <= http_status < 500:
                        stop_reason = f"http_{http_status}"
                        error_msg = self._scrub(f"Handshake rejected with HTTP {http_status}")
                        self._trace(
                            "live_disconnect",
                            code=http_status,
                            reason=error_msg,
                            reconnects=self._reconnects,
                            will_reconnect=False,
                        )
                        break

                    # Transient connect/network error (5xx, OSError, timeout)
                    error_msg = self._scrub(f"{type(exc).__name__}: {exc}")
                    can_retry = (
                        self._reconnects < self.config.max_reconnects
                        and not self._abort_event.is_set()
                        and monotonic_s() < deadline_s
                    )
                    self._trace(
                        "live_disconnect",
                        code=http_status or 1006,
                        reason=error_msg,
                        reconnects=self._reconnects,
                        will_reconnect=can_retry,
                    )
                    if not can_retry:
                        stop_reason = "connection_error"
                        break
                    self._reconnects += 1
                    backoff = min(
                        self.config.reconnect_backoff_s * (2 ** (self._reconnects - 1)),
                        max(0.0, deadline_s - monotonic_s()),
                    )
                    if backoff > 0:
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(self._abort_event.wait(), timeout=backoff)
                    continue
                finally:
                    if not abort_waiter.done():
                        abort_waiter.cancel()
                    await asyncio.gather(abort_waiter, return_exceptions=True)

                self._active_ws = ws
                outcome = "error"
                conn_err: str | None = None
                close_code: int | None = None
                should_retry = False
                try:
                    outcome, conn_err, close_code, should_retry = await self._run_connection(
                        ws,
                        goal=goal,
                        system_instruction=sys_prompt,
                        audio_queue=audio_queue,
                        session_stop=session_stop,
                        deadline_s=deadline_s,
                        duration_limit=duration_limit,
                    )
                finally:
                    self._active_ws = None
                    # Always interrupt & release active motor holds BEFORE waiting on WS close
                    if outcome != "done":
                        with contextlib.suppress(Exception):
                            await self.motor.interrupt(f"live_{outcome}")
                    await _close_ws_bounded(ws, timeout=1.0)

                if outcome == "done":
                    stop_reason = "done"
                    error_msg = None
                    break

                can_retry = (
                    should_retry
                    and self._reconnects < self.config.max_reconnects
                    and not self._abort_event.is_set()
                    and monotonic_s() < deadline_s
                )
                self._trace(
                    "live_disconnect",
                    code=close_code,
                    reason=conn_err or outcome,
                    reconnects=self._reconnects,
                    will_reconnect=can_retry,
                )

                if not can_retry:
                    stop_reason = outcome
                    error_msg = conn_err
                    break

                self._reconnects += 1
                backoff = min(
                    self.config.reconnect_backoff_s * (2 ** (self._reconnects - 1)),
                    max(0.0, deadline_s - monotonic_s()),
                )
                if backoff > 0:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._abort_event.wait(), timeout=backoff)

        finally:
            if pcm_cb is not None and self.audio_transcriber is not None:
                unsub = getattr(self.audio_transcriber, "unsubscribe_pcm", None)
                if callable(unsub):
                    with contextlib.suppress(Exception):
                        unsub(pcm_cb)
            with contextlib.suppress(Exception):
                await self.motor.interrupt("session_finally")
            if not self._closed and not self.motor.active_state().get("closed"):
                with contextlib.suppress(Exception):
                    await _ensure_client_ready(getattr(self.actor, "client", None))
            if self._active_ws is not None:
                await _close_ws_bounded(self._active_ws, timeout=1.0)
                self._active_ws = None
            if self._cue_classifier is not None:
                with contextlib.suppress(Exception):
                    await self._cue_classifier.close()
            self.actor._active_goal = prev_goal

        elapsed_s = round(max(0.0, monotonic_s() - t_start), 4)
        ok = self._done and stop_reason == "done"
        if self.session_store is not None and self.session_id:
            with contextlib.suppress(Exception):
                self.session_store.append_turn(
                    self.session_id,
                    role="assistant",
                    provider=self.config.protocol,
                    model=spec.model,
                    goal=str(goal)[:200],
                    text=self._summary or (error_msg if error_msg else stop_reason),
                    receipt_status="ok" if ok else stop_reason,
                    verified=bool(ok),
                )
        self._trace(
            "live_done",
            ok=ok,
            done=self._done,
            stop_reason=stop_reason,
            elapsed_s=elapsed_s,
            frames_sent=self._frames_sent,
            audio_chunks_sent=self._audio_chunks_sent,
            tool_calls=self._tool_calls,
            barge_ins=self._barge_ins,
            reconnects=self._reconnects,
        )
        return LiveSessionResult(
            ok=ok,
            done=self._done,
            summary=self._summary,
            protocol=self.config.protocol,
            model=spec.model,
            elapsed_s=elapsed_s,
            frames_sent=self._frames_sent,
            audio_chunks_sent=self._audio_chunks_sent,
            tool_calls=self._tool_calls,
            barge_ins=self._barge_ins,
            reconnects=self._reconnects,
            stop_reason=stop_reason,
            error=self._scrub(error_msg) if error_msg else None,
            memory=dict(self._memory),
            visual_memory_keys=self.visual_memory.keys(),
            telemetry={
                "profile": self.config.resolved_profile,
                "transport": self.config.protocol,
                "capabilities": list(self.config.capabilities),
                "audio_chunks_dropped": self._audio_chunks_dropped,
                "recall_sheets_sent": self._recall_sheets_sent,
                "motor_state": self.motor.active_state(),
                "sanitized_url": spec.sanitized_url,
            },
        )
