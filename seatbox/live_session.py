"""Full-duplex streaming omni-modal Live WebSocket adapter (Gemini Live & OpenAI Realtime).

Connects Seatbox's sensory plane (adaptive 1-4 FPS privacy-masked Wayland video frames +
16 kHz PCM16 PipeWire audio stream) to bidirectional Live/Realtime WebSocket models and
dispatches concurrent, interruptible motor chunks via `LiveMotorController` with <50 ms
mid-action barge-in, pinned visual episodic memory (`VisualMemoryBank`), and fail-fast
auth/quota handling.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

from .fast_actor import ActorRunResult, FastActor
from .live_runtime import LiveMotorController, _ensure_client_ready
from .safety_guard import ActionSafetyGuard
from .timing import monotonic_ms, monotonic_s
from .visual_memory import VisualMemoryBank, normalize_key

from .live_protocols import (
    DEFAULT_GEMINI_LIVE_URL as DEFAULT_GEMINI_LIVE_URL,
    DEFAULT_GEMINI_MODEL as DEFAULT_GEMINI_MODEL,
    DEFAULT_OPENAI_MODEL as DEFAULT_OPENAI_MODEL,
    _AUTONOMOUS_CONTROLLER_KINDS,
    _CONTROLLER_GOAL_TERMS,
    _FINITE_SOLVER_KINDS,
    _GENERAL_REALTIME_TOOL_NAMES,
    _REACTIVE_STEP_KINDS,
    _SENSITIVE_HEADER_KEYS,
    ConnectSpec,
    GeminiLiveAdapter,
    LiveProtocolAdapter,
    OpenAIRealtimeAdapter,
    _FatalErrorEvent,
    _GoAwayEvent,
    _SetupCompleteEvent,
    _ToolCallCancelEvent,
    _ToolCallEvent,
    _TransientErrorEvent,
    _build_adapter,
    _classify_error_text as _classify_error_text,
    _classify_ws_close,
    _close_ws_bounded,
    _controller_goal_mismatch,
    _extract_http_status,
    _motor_feedback,
    _scrub_obj,
    _translate_realtime_tool_call,
    _validated_live_steps,
    _ws_connect_params,
    live_tool_declarations,
    scrub_secrets,
)
from .live_classifiers import (
    _GeminiLiveCueClassifier,
    _OpenAICompatCueClassifier,
    _compute_motion_delta,
    _crop_jpeg_to_region,
    _downsample_for_motion,
    _encode_rgb_to_jpeg,
    _is_gemini_api_host,
    _iter_safety_strings,
    _looks_like_schedule_grid,
    _resize_jpeg_if_needed,
    normalize_openai_chat_url as normalize_openai_chat_url,
)

_log = logging.getLogger(__name__)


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
    "resolve_live_system_prompt",
    "scrub_secrets",
]



LIVE_SYSTEM_PROMPT = """You are Seatbox, a real-time Linux desktop automation agent receiving live screen video and live audio.

Tools:
- `act(steps, replace=true)`: execute a multi-step local action chunk asynchronously while video and audio keep streaming. `replace=true` interrupts any running action and releases held inputs in <50 ms. Coordinates use 0..1000 normalized `@xy:X,Y` or unique visible text labels.
  Step kinds:
  - `{"kind": "click", "target": "Label" | "@xy:500,740"}` (prefer unique visible text labels so OCR targets accurately; retry with `@xy:X,Y` if a label is ambiguous or missing) / `click_many` (`targets: [...]`)
  - `{"kind": "fill_many", "fields": [["Label", "value"]]}` / `fill_cells` (`fields: [["B2", "value"], ["@xy:X,Y", "value"]]`) / `select_option` (`target`, `text`)
  - `{"kind": "drag", "target": "@xy:X1,Y1", "drag_to": "@xy:X2,Y2"}` / `drag_many` (`drags: [[src, dst]]`) / `draw_path` (`points: [[x,y], ...]`) / `draw_paths`
  - `{"kind": "hotkey", "keys": "ctrl+s"}` / `{"kind": "type_text", "text": "..."}` / `{"kind": "scroll", "scroll_dy": -3}` / `{"kind": "hold_key", "keys": "space", "hold_ms": 500}`
- High-frequency real-time tools (all run non-blocking at 60 FPS in the background while video/audio stream; each accepts optional `start_target` to click a button right before starting and `timeout_ms`):
  - `track_object`: follow a moving target or identical object through motion (auto-latch when `target` is omitted/`"auto"`), optionally with `follow_cursor=true` and `click_after=true`.
  - `hold_and_track`: press and hold the pointer over a moving region (`target` or `voice_targets` + optional `release_on` phrase).
  - `servo_target`: continuously steer the pointer toward a moving visual target.
  - `watch_trigger`: monitor a normalized `watch_box` `[x1,y1,x2,y2]` and press `keys` or click `target` when it changes or matches `trigger_color`.
  - `audio_trigger`: listen to live audio for a short reference motif/melody and press `keys` on matching repeats (`transpose=true` matches pitch-shifted repeats).
  - `rhythm_lanes`: watch vertical lanes approaching a horizontal key row and tap `keys` (optional `black_keys`) as items reach the target line.
  - `speech_loop`: press `keys` repeatedly at `interval_ms` until hearing a stop command addressed to `addressee`, then press `stop_keys`.
  - `select_by_speech`: listen for spoken references and pick the matching item from a visible grid or sequence.
- `stop_current_action(reason)`: stop the active background action and release all held buttons/keys.
- `memory_set(key, value)` / `memory_delete(key)`: persist or remove key facts across view changes.
- `memory_pin_crop(key, box, note)` / `memory_recall(keys)`: pin a 0..1000 `[x1, y1, x2, y2]` visual crop and recall pinned crops when needed.
- `done(summary)`: call only after visually confirming the requested task is completely finished.

Rules:
- Read the live screen and audio carefully before acting; act immediately on new spoken instructions.
- Prefer the dedicated 60-FPS real-time tools above over slow manual frame-by-frame clicking/key-pressing whenever a task requires continuous tracking, rapid visual/audio timing, or spoken-command loops. Do not interrupt an active real-time tool with manual inputs while it is running.
- Batch consecutive predictable UI actions into one `act(steps=...)` call instead of single-step round trips.
- In spreadsheets and tables, match rows by their existing label column (never position alone) and avoid overwriting headers or label columns.
- Do not spam `wait_settle`; live video and audio stream continuously.
- Verify resulting screen state before calling `done(summary)`.
- Never click unrelated window chrome (close, quit, mute, settings) unless explicitly asked.
"""


def resolve_live_system_prompt(config: LiveOmniConfig, *, goal: str = "") -> str:
    """Select the system prompt for a live session.

    Defaults to the clean, general-purpose `LIVE_SYSTEM_PROMPT`. Benchmark-specific
    controller hints are only loaded when explicitly requested via
    `config.prompt_profile == "realtime-bench"` or `SEATBOX_PROMPT_PROFILE=arena`.
    """
    if config.resolved_profile == "desktop":
        from .prompt_registry import build_desktop_system_prompt

        sys_prompt, _ = build_desktop_system_prompt(goal=goal, profile="desktop")
        return sys_prompt
    env_profile = os.environ.get("SEATBOX_PROMPT_PROFILE", "").strip().lower()
    if config.prompt_profile == "realtime-bench" or env_profile in ("arena", "realtime-bench"):
        from .prompt_profiles_arena import ARENA_SYSTEM_PROMPT

        return ARENA_SYSTEM_PROMPT
    return LIVE_SYSTEM_PROMPT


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
    def is_arena_profile(self) -> bool:
        if self.resolved_profile == "desktop":
            return False
        env_profile = os.environ.get("SEATBOX_PROMPT_PROFILE", "").strip().lower()
        return self.prompt_profile == "realtime-bench" or env_profile in ("arena", "realtime-bench")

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
                    except Exception as exc:
                        _log.debug("ignored fallback error in live_session:%d: %s", 340, exc)
                        pass
            from .fast_ocr import get_fast_ocr as _get_ocr

            ocr_inst = getattr(self.actor, "_fast_ocr", None) or _get_ocr()
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return False
            hit = ocr_inst.locate_targets(probe_jpeg, ["Start"])[0]
            return bool(hit is not None and hit.status == "found" and hit.point is not None and hit.point[1] >= 550)
        except Exception as exc:
            _log.debug("ignored fallback error in live_session:%d: %s", 349, exc)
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
        self._latest_motor_receipt = (
            job_id,
            _motor_feedback(result, include_arena=self.config.is_arena_profile),
        )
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

    async def _capture_masked_frame(
        self,
        *,
        prev_small: Any | None = None,
        allow_skip: bool = False,
        motion_threshold: float = 0.0,
        last_send_s: float = 0.0,
        static_iv: float = 0.0,
        now_s: float = 0.0,
    ) -> tuple[bytes, Any | None]:
        """Capture latest screen frame, skipping JPEG encode/masking on static raw RGB polls."""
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
                    if allow_skip and prev_small is not None and (now_s - last_send_s) < static_iv * 0.95:
                        pre_small = _downsample_for_motion(raw_rgb, b"")
                        if _compute_motion_delta(prev_small, pre_small) <= motion_threshold:
                            return b"", pre_small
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
                verdict = guard.inspect(
                    target_label=lbl,
                    action_type=step.kind,
                    context={"session_id": id(self), "action_type": step.kind},
                )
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
                            "review_prompt": final_v.to_review_prompt(include_token=False),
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
            elif name == "act" or name in _GENERAL_REALTIME_TOOL_NAMES:
                if name in _GENERAL_REALTIME_TOOL_NAMES:
                    name, args = _translate_realtime_tool_call(name, args)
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
                                            s.get("kind") == "track_object"
                                            and str(s.get("target") or "").strip().lower() in ("", "auto", "@auto")
                                        )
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
                                is_arena_profile = self.config.is_arena_profile
                                # Reorder [autonomous_controller, click] -> [click, autonomous_controller] so a
                                # bundled Start click never sits behind a 300s continuous controller.
                                if is_arena_profile and has_autonomous and self._tool_calls <= 3 and step_kinds and step_kinds[0] in _AUTONOMOUS_CONTROLLER_KINDS:
                                    late_clicks = [s for s in parsed_steps if s.kind == "click"]
                                    if late_clicks:
                                        parsed_steps = late_clicks + [s for s in parsed_steps if s.kind != "click"]
                                        step_kinds = [s.kind for s in parsed_steps]
                                # If Start was already clicked on an earlier turn, drop the redundant leading Start
                                # click so a bundled [click Start, <autonomous_controller>] never aborts with not_found.
                                if (
                                    is_arena_profile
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
                                elif is_arena_profile and (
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
                                    is_arena_profile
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
                                    is_arena_profile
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
                                    elif is_arena_profile and step_kinds and all(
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
        trace_extra: dict[str, Any] = {}
        if response.get("error") == "blocked_safety" and isinstance(response.get("review_prompt"), dict):
            rp = response["review_prompt"]
            trace_extra = {
                "safety_term": str(rp.get("matched_term") or "")[:40],
                "safety_action": str(rp.get("action_type") or "")[:40],
                "safety_source": str(rp.get("source") or "")[:24],
            }
        self._trace(
            "live_tool_call",
            tool=name,
            call_id=call_id,
            ok=bool(response.get("ok", False)),
            error=str(response.get("error") or "")[:120],
            latency_ms=elapsed_ms,
            **trace_extra,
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
                mst_pre = self.motor.active_state()
                motor_running_pre = bool(mst_pre.get("running", False))
                has_pending_note = (
                    (not motor_running_pre)
                    and (
                        self._latest_motor_receipt is not None
                        or (not self._owns_motor and int(mst_pre.get("completed_count", 0)) > last_completed)
                    )
                )
                try:
                    jpeg, cur_small = await self._capture_masked_frame(
                        prev_small=prev_small,
                        allow_skip=(not first_frame and not has_pending_note),
                        motion_threshold=float(self.config.motion_threshold),
                        last_send_s=last_send_s,
                        static_iv=static_iv,
                        now_s=monotonic_s(),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    _log.warning("Live video capture error: %s", self._scrub(str(exc)))
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(conn_stop.wait(), timeout=poll_iv)
                    continue

                if not jpeg and not first_frame and not has_pending_note:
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
                        motor_note = _motor_feedback(
                            mst.get("last_result"),
                            include_arena=self.config.is_arena_profile,
                        )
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
                    self.config.is_arena_profile
                    and self.config.resolved_profile == "realtime"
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
                    self.config.is_arena_profile
                    and self.config.resolved_profile == "realtime"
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
                                            "No action taken for 5s. Inspect the current screen and continue immediately "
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
        else:
            sys_prompt = resolve_live_system_prompt(self.config, goal=goal)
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
