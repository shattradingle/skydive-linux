"""Wire protocol adapters (Gemini Live & OpenAI Realtime) and event schemas for LiveOmniSession."""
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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qsl, quote, urlsplit

from .actor_types import ActorRunResult
from .keymap import parse_key_spec
from .planner_parsing import _parse_steps_list
from .reactive import KINDS as REACTIVE_KINDS
from .timing import monotonic_s

if TYPE_CHECKING:
    from .live_session import LiveOmniConfig

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


def _is_gemini_api_host(url: str) -> bool:
    """Return True iff *url* targets the exact `generativelanguage.googleapis.com` host."""
    try:
        host = (urlsplit(str(url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "generativelanguage.googleapis.com"

_log = logging.getLogger(__name__)

DEFAULT_GEMINI_LIVE_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-native-audio-preview-09-2025"
DEFAULT_OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime"
DEFAULT_OPENAI_MODEL = "gpt-realtime"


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


_GENERAL_REALTIME_TOOL_NAMES = frozenset({
    "track_object",
    "hold_and_track",
    "servo_target",
    "watch_trigger",
    "audio_trigger",
    "rhythm_lanes",
    "speech_loop",
    "select_by_speech",
})


def _general_realtime_tool_declarations() -> list[dict[str, Any]]:
    """Typed, domain-agnostic real-time controller tools shared across Live transports."""
    common_start = {
        "start_target": {
            "type": "string",
            "description": "Optional visible button label or @xy:X,Y to click right before starting (e.g. 'Start', 'Play').",
        },
        "timeout_ms": {
            "type": "number",
            "description": "Maximum runtime budget in milliseconds (default 300000 for continuous loops).",
        },
        "replace": {
            "type": "boolean",
            "description": "If true (default), interrupt any currently running motor job first.",
        },
    }
    return [
        {
            "name": "track_object",
            "description": (
                "Follow a moving target or identical object through motion at 60 FPS in the background. "
                "Leave target empty (or 'auto') to auto-latch onto the revealed/highlighted moving object; "
                "set follow_cursor=true to move the pointer along with it and click_after=true to click once motion settles."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Optional label or @xy:X,Y; omit or 'auto' for motion auto-latch."},
                    "follow_cursor": {"type": "boolean", "description": "Continuously move the pointer over the tracked object."},
                    "click_after": {"type": "boolean", "description": "Click the final tracked position after motion stops."},
                    "repeat": {"type": "integer", "description": "Number of reveal/motion/settle cycles to run."},
                    "watch_box": {"type": "array", "items": {"type": "number"}, "description": "Optional normalized [x1,y1,x2,y2] ROI."},
                    "settle_ms": {"type": "number", "description": "Quiet duration in ms that ends a motion burst."},
                    "idle_timeout_ms": {"type": "number", "description": "Max idle wait between cycles in ms."},
                    **common_start,
                },
            },
        },
        {
            "name": "hold_and_track",
            "description": (
                "Press and hold the pointer over a moving target region and follow it continuously at 60 FPS. "
                "Pass target for a single region, or voice_targets + optional release_on phrase to switch/release on live audio cues."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Visible label or @xy:X,Y for a single moving target."},
                    "voice_targets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Candidate labeled targets switched by spoken audio instructions.",
                    },
                    "release_on": {"type": "string", "description": "Optional pipe-separated spoken release phrases."},
                    "reacquire_label": {"type": "string", "description": "Optional OCR label used to reacquire the target."},
                    **common_start,
                },
            },
        },
        {
            "name": "servo_target",
            "description": "Continuously steer the pointer toward a moving visual target using closed-loop visual tracking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Target label or @xy:X,Y seed."},
                    "color": {"type": "array", "items": {"type": "integer"}, "description": "Optional RGB [r,g,b] color hint."},
                    "tolerance": {"type": "integer", "description": "Optional color tolerance."},
                    **common_start,
                },
            },
        },
        {
            "name": "watch_trigger",
            "description": (
                "Monitor a normalized [x1,y1,x2,y2] screen region at high frequency and fire a key press or click "
                "as soon as the region changes or matches trigger_color."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "watch_box": {"type": "array", "items": {"type": "number"}, "description": "Normalized [x1,y1,x2,y2] region."},
                    "keys": {"type": "string", "description": "Key or chord to press on trigger."},
                    "target": {"type": "string", "description": "Optional click target label or @xy:X,Y on trigger."},
                    "trigger_color": {"type": "array", "items": {"type": "integer"}, "description": "Optional RGB [r,g,b] match color."},
                    "threshold": {"type": "number", "description": "Change/match sensitivity threshold."},
                    "cooldown_ms": {"type": "number", "description": "Minimum ms between triggers."},
                    "repeat": {"type": "integer", "description": "Maximum number of triggers."},
                    **common_start,
                },
                "required": ["watch_box"],
            },
        },
        {
            "name": "audio_trigger",
            "description": (
                "Listen to live audio to capture a short reference melody or tonal motif, then press keys "
                "on each matching phrase repeat (supports transposition and silence reset)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "string", "description": "Key to press on each match (e.g. 'space')."},
                    "sample_notes": {"type": "integer", "description": "Number of sample notes to learn (-1 for auto-detect)."},
                    "transpose": {"type": "boolean", "description": "Match melodies transposed up or down in pitch."},
                    "reset_on_pause_ms": {"type": "integer", "description": "Pause duration in ms that starts a new sample motif."},
                    "repeat": {"type": "integer", "description": "Max triggers to fire."},
                    **common_start,
                },
            },
        },
        {
            "name": "rhythm_lanes",
            "description": (
                "Watch vertical lanes moving toward a horizontal key row and tap corresponding keys in real time "
                "when each item reaches the target line."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "string", "description": "Comma-separated primary lane keys (e.g. 'a,s,d,f,g,h,j,k,l,;')."},
                    "black_keys": {"type": "string", "description": "Optional secondary key mapping (e.g. '1:w,2:e,4:t,5:y,6:u')."},
                    "lead_ms": {"type": "number", "description": "Optional timing lead offset in ms."},
                    "repeat": {"type": "integer", "description": "Max notes/hits to execute."},
                    **common_start,
                },
            },
        },
        {
            "name": "speech_loop",
            "description": (
                "Press keys repeatedly at interval_ms while monitoring live audio, and immediately press stop_keys "
                "when hearing a stop command addressed to addressee."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "string", "description": "Key to press repeatedly (default 'enter')."},
                    "interval_ms": {"type": "number", "description": "Interval between repeated key presses in ms (default 140)."},
                    "addressee": {"type": "string", "description": "Name that must be addressed for a stop command to count."},
                    "stop_keys": {"type": "string", "description": "Key to press when stopped (default 'space')."},
                    "repeat": {"type": "integer", "description": "Number of loop rounds."},
                    **common_start,
                },
            },
        },
        {
            "name": "select_by_speech",
            "description": (
                "Monitor live audio for spoken references and select the matching visible item from a grid or sequence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repeat": {"type": "integer", "description": "Number of spoken selection rounds."},
                    **common_start,
                },
            },
        },
    ]


def _translate_realtime_tool_call(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Translate a top-level general real-time tool call into an equivalent `act` call."""
    if name not in _GENERAL_REALTIME_TOOL_NAMES:
        return name, args
    step: dict[str, Any] = {"kind": name}
    for k, v in args.items():
        if k in ("start_target", "replace"):
            continue
        if k == "timeout_ms":
            step["track_timeout_ms"] = v
        else:
            step[k] = v
    if name == "track_object" and "target" not in step:
        step["target"] = "auto"
    if "track_timeout_ms" not in step:
        step["track_timeout_ms"] = 300000
    steps: list[dict[str, Any]] = []
    start_target = str(args.get("start_target") or "").strip()
    if start_target:
        steps.append({"kind": "click", "target": start_target})
    steps.append(step)
    return "act", {"steps": steps, "replace": bool(args.get("replace", True))}


def live_tool_declarations(
    profile: Literal["desktop", "realtime"] = "realtime",
    *,
    include_arena: bool = True,
) -> list[dict[str, Any]]:
    """Return Live tool JSON schemas shared by Gemini Live and OpenAI Realtime."""
    if profile == "desktop":
        act_desc = (
            "Execute a multi-step desktop action chunk locally via FastActor/LiveMotorController. "
            "Runs non-blocking in the background so video/audio keep streaming; replace=true interrupts "
            "any running action and releases held inputs in <50 ms. Prefer verified shortcuts, visible "
            "labels, and batched clicks/fills over single repeated calls."
        )
    elif include_arena:
        act_desc = (
            "Execute a multi-step desktop action chunk locally via FastActor/LiveMotorController. "
            "Runs non-blocking in the background so video/audio keep streaming; replace=true interrupts "
            "any running action and releases held inputs in <50 ms. Prefer matching 60-FPS local "
            "controllers (watch_and_track, match_silhouettes, solve_schedule_grid, match_color_row, "
            "bridge_gaps, sort_topview, select_by_speech, speech_loop, watch_cue_bars, rhythm_lanes, "
            "audio_trigger, hold_and_track) over repeated manual click/drag/hotkey calls."
        )
    else:
        act_desc = (
            "Execute a multi-step desktop action chunk locally via FastActor/LiveMotorController. "
            "Runs non-blocking in the background so video/audio keep streaming; replace=true interrupts "
            "any running action and releases held inputs in <50 ms. Use this for clicks, fills, drags, "
            "hotkeys, scrolls, and typing; for continuous 60-FPS tracking, timing, or audio-driven loops, "
            "call the dedicated real-time tools directly (track_object, hold_and_track, servo_target, "
            "watch_trigger, audio_trigger, rhythm_lanes, speech_loop, select_by_speech) so their full "
            "parameter schemas apply."
        )
    decls: list[dict[str, Any]] = [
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
    if profile == "realtime" and not include_arena:
        # Expose typed, domain-agnostic real-time tools before `done`.
        decls = decls[:-1] + _general_realtime_tool_declarations() + decls[-1:]
    return decls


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
        "track_object",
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


def _motor_feedback(result: ActorRunResult | None, *, include_arena: bool = False) -> str:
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
        if include_arena and last_kind in ("watch_and_track", "watch_cue_bars", "audio_trigger"):
            return (
                "Controller found no matching cues or melody on screen. Pick the matching controller for this screen instead "
                "(select_by_speech for slideshow + thumbnail grid by spoken time, audio_trigger for heard melody/tune matching, "
                "speech_loop for spoken stop commands, hold_and_track for press-and-hold covering/redacting moving fields, "
                "watch_cue_bars for countdown cue bars, rhythm_lanes for falling piano notes, bridge_gaps for drawing bridges, "
                "sort_topview for top-view conveyor, or manual click/memory_set for labeled card/memory tasks)."
            )
        if last_kind in ("track_object", "watch_and_track", "watch_cue_bars", "audio_trigger"):
            return "Controller found no matching target or signal on screen. Inspect the current state and retry with explicit parameters or coordinates."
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
        for decl in live_tool_declarations(
            profile=config.resolved_profile,
            include_arena=config.is_arena_profile,
        ):
            d = dict(decl)
            if d.get("name") == "act" or d.get("name") in _GENERAL_REALTIME_TOOL_NAMES:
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
            for decl in live_tool_declarations(
                profile=config.resolved_profile,
                include_arena=config.is_arena_profile,
            )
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


