"""Split-brain Fast Actor: executes multi-step chunks locally via KV-cached VLM + settle + safety + overlay."""
from __future__ import annotations

import asyncio
import contextlib
import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .fast_ocr import FastOCR, get_fast_ocr
from .keymap import CHAR_TO_KEY, MOD_SHIFT, parse_key_spec
from .pointing import PointingResult, locate_target_zoom_refine, locate_targets_kv_cached
from .privacy_mask import PrivacyRedactionError, extract_window_privacy_rects, mask_jpeg_regions
from .reactive import KINDS as REACTIVE_KINDS
from .reactive import ReactiveControl
from .safety_guard import ActionSafetyGuard, SafetyVerdict
from .settle import SettleResult, wait_for_settle
from .takeover import PhysicalTakeoverGuard, TakeoverEvent
from .timing import monotonic_ms

_LAYOUT_SENSITIVE_CHARS = frozenset("/\\@#[]{}|~^`'\"<>?")
_NON_VISUAL_HOTKEY_CHORDS = frozenset({
    frozenset({"ctrl", "c"}),
    frozenset({"control", "c"}),
    frozenset({"super", "c"}),
    frozenset({"meta", "c"}),
    frozenset({"ctrl", "shift", "c"}),
    frozenset({"control", "shift", "c"}),
    frozenset({"ctrl", "insert"}),
    frozenset({"control", "insert"}),
})


def is_non_visual_hotkey(keys: str | list[str]) -> bool:
    """Return True for clipboard-copy hotkeys that intentionally do not change pixels (localdive #424)."""
    if isinstance(keys, str):
        parts = [p.strip().lower() for p in keys.replace("-", "+").split("+") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in keys if str(p).strip()]
    if not parts:
        return False
    norm = frozenset(parts)
    return norm in _NON_VISUAL_HOTKEY_CHORDS


_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DMY_MONTH_RE = re.compile(r"^(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})$")
_MDY_MONTH_RE = re.compile(r"^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$")
_MONTH_MAP: dict[str, str] = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}
_DATE_LABEL_RE = re.compile(r"\b(?:date|dob|birthday|birth\s*day)\b", re.IGNORECASE)
_XY_TARGET_RE = re.compile(r"^@xy:\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*$", re.IGNORECASE)
_EARLY_EXIT_RE = re.compile(
    r"\b(?:finish|quit|exit|leave|end|terminate|stop)\s+(?:now|early|session|run|meeting|activity)\b",
    re.IGNORECASE,
)
_PROTECTED_CHROME_RE = re.compile(
    r"\b(sound(?:\s*(?:on|off|an))?|muted?|unmute|exit|quit|leave\s+game|records|agent\s*guide)\b",
    re.IGNORECASE,
)


def normalize_date_input_value(
    label: str,
    value: str,
    *,
    locale_name: str | None = None,
) -> tuple[str, bool]:
    """Convert ISO or natural-language dates for HTML <input type='date'> into locale-ordered digits."""
    raw = str(value or "").strip()
    if not _DATE_LABEL_RE.search(str(label or "")):
        return value, False
    yyyy = mm = dd = ""
    m = _ISO_DATE_RE.match(raw)
    if m:
        yyyy, mm, dd = m.group(1), m.group(2), m.group(3)
    else:
        m2 = _DMY_MONTH_RE.match(raw)
        if m2 and m2.group(2).lower() in _MONTH_MAP:
            dd = f"{int(m2.group(1)):02d}"
            mm = _MONTH_MAP[m2.group(2).lower()]
            yyyy = m2.group(3)
        else:
            m3 = _MDY_MONTH_RE.match(raw)
            if m3 and m3.group(1).lower() in _MONTH_MAP:
                mm = _MONTH_MAP[m3.group(1).lower()]
                dd = f"{int(m3.group(2)):02d}"
                yyyy = m3.group(3)
    if not yyyy:
        return value, False
    loc = (
        locale_name
        if locale_name is not None
        else (os.environ.get("LC_TIME") or os.environ.get("LC_ALL") or os.environ.get("LANG") or "")
    ).strip().lower()
    if not loc or loc.startswith(("c", "posix", "en_us", "en-us")):
        return f"{mm}{dd}{yyyy}", True
    if loc.startswith(("ja", "zh", "ko", "hu", "lt", "sv")):
        return f"{yyyy}{mm}{dd}", True
    return f"{dd}{mm}{yyyy}", True


def _resolve_xy_target(label: str) -> PointingResult | None:
    """Resolve explicit '@xy:<nx>,<ny>' normalized 0..1000 coordinates for unlabeled canvases/cells."""
    m = _XY_TARGET_RE.match(str(label or "").strip())
    if not m:
        return None
    nx = max(0.0, min(1000.0, float(m.group(1))))
    ny = max(0.0, min(1000.0, float(m.group(2))))
    return PointingResult(
        status="found",
        point=(nx, ny),
        bbox=(max(0.0, nx - 12.0), max(0.0, ny - 12.0), min(1000.0, nx + 12.0), min(1000.0, ny + 12.0)),
        source="direct_xy",
        match_count=1,
        corroborated=True,
    )


def _is_non_us_xkb_layout() -> bool:
    layout = (os.environ.get("SKYDIVE_KB_LAYOUT") or os.environ.get("XKB_DEFAULT_LAYOUT") or "us").strip().lower()
    primary = layout.split(",", 1)[0].strip()
    return bool(primary and primary != "us")


def default_abort_file() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/skydive-run-{os.getuid()}")) / "skydive-abort"


@dataclass
class ActorStep:
    """Single declarative action inside a Fast Actor micro-plan chunk."""

    kind: str  # "click" | "click_many" | "fill_many" | "fill_cells" | "select_option" | "type_text" | "hotkey" | "key" | "drag" | "drag_many" | "track_object" | "watch_and_track" | "draw_path" | "hold_and_track" | "watch_trigger" | "hold_key" | "speech_loop" | "select_by_speech" | "audio_trigger" | "servo_target" | "scroll" | "wait_settle" | "annotate"
    target: str = ""
    targets: list[str] = field(default_factory=list)
    fields: list[tuple[str, str]] = field(default_factory=list)
    drags: list[tuple[str, str]] = field(default_factory=list)
    drag_to: str = ""
    drag_steps: int = 12
    drag_duration_ms: float = 110.0
    scroll_dx: float = 0.0
    scroll_dy: float = 0.0
    text: str = ""
    keys: str | list[str] = ""
    key_code: int = 0
    clear_first: bool = True
    commit_enter: bool = False
    instant_paste: bool | None = None
    click_offset: tuple[int, int] = (0, 0)
    region: tuple[int, int, int, int] | None = None  # optional (rx, ry, rw, rh) crop
    card_rect: tuple[int, int, int, int] | None = None
    click_delay_ms: float = 18.0
    wait_after: bool = False
    button: str = "left"  # "left" | "right" | "middle"
    click_count: int = 1
    zoom_refine: bool = False  # 2-pass HiDPI zoom-crop grounding (DeskDive #342)
    verify_effect: bool | None = None  # None -> inherit FastActor.verify_effects
    click_after: bool = True
    follow_cursor: bool = False
    track_timeout_ms: float = 9000.0
    settle_ms: float | None = None
    watch_box: tuple[float, float, float, float] | None = None
    repeat: int = 1
    idle_timeout_ms: float = 8000.0
    points: list[tuple[float, float]] = field(default_factory=list)
    paths: list[list[tuple[float, float]]] = field(default_factory=list)
    cues: list[dict[str, Any]] = field(default_factory=list)
    color: tuple[int, int, int] | None = None
    threshold: float = 0.08
    interval_ms: float = 180
    hold_ms: float = 300
    addressee: str = ""
    stop_keys: str = ""
    release_on: str = ""
    voice_targets: list[str] = field(default_factory=list)
    black_keys: str = ""
    sample_notes: int = 0
    transpose: bool = False
    reset_on_pause_ms: int = 0
    on_beat: bool = False
    start_xy: tuple[float, float] | None = None
    reacquire_label: str = ""
    baseline_mode: str = "auto"
    lead_ms: float = 80.0
    trigger_color: tuple[int, int, int] | None = None
    trigger_keys: str | list[str] = ""
    tolerance: int | None = None
    cooldown_ms: float = 250.0
    min_ratio: float | None = None


@dataclass
class StepOutcome:
    index: int
    kind: str
    status: str  # "ok" | "blocked_safety" | "aborted" | "steered" | "user_takeover" | "not_found" | "error"
    elapsed_ms: float
    detail: dict[str, Any] = field(default_factory=dict)
    verification_status: str = "completed_unverified"  # "verified" | "completed_unverified" | "unknown" | "failed"


@dataclass
class ActorRunResult:
    ok: bool
    status: str  # "completed" | "blocked_safety" | "aborted" | "steered" | "user_takeover" | "escalate_planner"
    steps: list[StepOutcome] = field(default_factory=list)
    total_ms: float = 0.0
    steering_message: str = ""
    clicks_executed: int = 0
    fast_ocr_hits: int = 0
    vlm_calls: int = 0
    kv_cache_hits: int = 0
    review_prompt: dict[str, Any] | None = None
    takeover: dict[str, Any] | None = None
    privacy_masked_rects: int = 0
    effect_warnings: list[dict[str, Any]] = field(default_factory=list)
    verified: bool = False
    verification_status: str = "completed_unverified"


class FastActor:
    """Executes multi-step micro-plans locally without bouncing back to a slow planner per click.

    Combines:
    - Self-masked Wayland capture (hides overlay during CAP so VLM never sees its own annotations)
    - KV-cached multi-target RX 6600 VLM grounding (`~710 ms` first click -> `~205 ms` subsequent clicks)
    - Real-time ActionSafetyGuard Review Pause before destructive clicks
    - CAP_DIFF settle-triggered waits (no blind sleep calls)
    - Instant abort (via `abort()` or `$XDG_RUNTIME_DIR/skydive-abort` hotkey file) and mid-flight `steer()`
    """

    def __init__(
        self,
        client: Any,
        *,
        overlay: Any = None,
        safety: ActionSafetyGuard | None = None,
        pointing_url: str | None = None,
        pointing_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        fast_ocr: FastOCR | None = None,
        use_fast_ocr: bool = True,
        abort_file: Path | None = None,
        display_size: tuple[int, int] | None = None,
        takeover_policy: str = "mouse_and_keyboard",
        verify_effects: bool = False,
        privacy_masking: bool = True,
        privacy_fail_closed: bool = False,
        protected_rects_fn: Any = None,
        scope_active_monitor: bool = True,
        guard_session_chrome: bool = True,
        audio_source: Any = None,
        classifier_fn: Any = None,
        auto_start_grounder: bool | None = None,
        grounder_idle_ttl_s: float = 300.0,
    ) -> None:
        self.client = client
        self.audio_source = audio_source
        self.classifier_fn = classifier_fn
        self.overlay = overlay
        self.safety = safety or ActionSafetyGuard(review_mode="block")
        self.pointing_url = pointing_url
        self.pointing_model = pointing_model
        self._http_client = http_client
        self._use_fast_ocr = use_fast_ocr
        self._fast_ocr = fast_ocr
        self.abort_file = abort_file or default_abort_file()
        self.display_size = display_size or (
            int(getattr(client, "width", 1920) or 1920),
            int(getattr(client, "height", 1080) or 1080),
        )
        self.takeover = PhysicalTakeoverGuard(getattr(client, "hypr", None), policy=takeover_policy)
        self.verify_effects = bool(verify_effects)
        self.privacy_masking = bool(privacy_masking)
        self.privacy_fail_closed = bool(privacy_fail_closed)
        self.protected_rects_fn = protected_rects_fn
        self.scope_active_monitor = bool(scope_active_monitor)
        self.guard_session_chrome = bool(guard_session_chrome)
        self._active_goal: str = ""
        self._abort_event = asyncio.Event()
        self._steering_queue: asyncio.Queue[str] = asyncio.Queue()
        self._frame_seq = 1
        self._last_hash = ""
        self._cap_diff_primed_geom: int | None = None
        self._privacy_masked_total = 0
        self._cached_name_box_pt: tuple[float, float] | None = None
        self.auto_start_grounder: bool = (
            bool(auto_start_grounder)
            if auto_start_grounder is not None
            else os.environ.get("SKYDIVE_AUTO_GROUNDER", "1").strip() not in ("0", "false", "no", "off")
        )
        self.grounder_idle_ttl_s: float = float(grounder_idle_ttl_s)
        self._grounder_boot_attempted: bool = False

    def _next_frame_id(self) -> int:
        fid = self._frame_seq
        self._frame_seq += 1
        return fid

    async def _ensure_local_grounder_if_needed(self) -> None:
        """Lazy-start local RX 6600 Vulkan grounder (:11480) on first visual miss with idle VRAM TTL."""
        from urllib.parse import urlsplit

        from .grounder_server import DEFAULT_PORT, ensure_grounder_running, touch_grounder_activity

        url = self.pointing_url or os.environ.get("SKYDIVE_POINTING_URL", f"http://127.0.0.1:{DEFAULT_PORT}")
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        port = parsed.port or DEFAULT_PORT
        if host not in ("127.0.0.1", "localhost"):
            return
        touch_grounder_activity(port)
        if not self.auto_start_grounder or self._http_client is not None or self._grounder_boot_attempted:
            return
        self._grounder_boot_attempted = True
        with contextlib.suppress(Exception):
            await asyncio.to_thread(
                ensure_grounder_running,
                host=host,
                port=port,
                idle_ttl_s=self.grounder_idle_ttl_s,
            )

    def abort(self) -> None:
        """Immediately abort the running micro-plan."""
        self._abort_event.set()

    def steer(self, message: str) -> None:
        """Inject a live mid-task steering instruction (redirects loop cleanly between steps)."""
        msg = str(message).strip()
        if msg:
            self._steering_queue.put_nowait(msg)

    def _check_external_abort(self) -> bool:
        if self._abort_event.is_set():
            return True
        if self.abort_file and self.abort_file.exists():
            self._abort_event.set()
            with contextlib.suppress(OSError):
                self.abort_file.unlink()
            return True
        return False

    def _pop_steering(self) -> str:
        try:
            return self._steering_queue.get_nowait()
        except asyncio.QueueEmpty:
            return ""

    def _resolve_effective_region(
        self,
        region: tuple[int, int, int, int] | None,
    ) -> tuple[int, int, int, int] | None:
        """Auto-scope to active monitor on multi-monitor Hyprland setups (DeskDive #372, Freefall #748)."""
        if region is not None or not self.scope_active_monitor:
            return region
        hypr = getattr(self.client, "hypr", None)
        if hypr is None or not getattr(hypr, "available", False):
            return None
        try:
            mons = hypr.monitors()
            if len(mons) > 1:
                return hypr.active_monitor_region()
        except Exception:
            return None
        return None

    def _apply_privacy_mask(
        self,
        jpeg_bytes: bytes,
        region: tuple[int, int, int, int] | None,
    ) -> bytes:
        """Auto-redact password managers, protected fields & non-allowlisted windows before OCR/VLM/MCP.

        Fail-closed when `privacy_fail_closed=True` or `SKYDIVE_PRIVACY_ALLOWLIST`/`SKYDIVE_PRIVACY_REQUIRED`
        is set: if window/field inspection fails or cannot verify safety (e.g. non-Hyprland Sway without
        `protected_rects_fn` or missing PIL), raises `PrivacyRedactionError` instead of leaking raw bytes.
        """
        if not self.privacy_masking or not jpeg_bytes:
            return jpeg_bytes
        require_mask = (
            self.privacy_fail_closed
            or bool(os.environ.get("SKYDIVE_PRIVACY_ALLOWLIST", "").strip())
            or os.environ.get("SKYDIVE_PRIVACY_REQUIRED", "").strip() in ("1", "true", "yes")
        )
        rects: list[tuple[int, int, int, int]] = []
        hypr = getattr(self.client, "hypr", None)
        hypr_ok = hypr is not None and bool(getattr(hypr, "available", False))
        had_provider = False

        if hypr_ok:
            had_provider = True
            try:
                mons = hypr.monitors()
                active_ws = {
                    int((m.get("activeWorkspace") or {}).get("id"))
                    for m in mons
                    if (m.get("activeWorkspace") or {}).get("id") is not None
                }
                rects.extend(
                    extract_window_privacy_rects(
                        hypr.clients(),
                        active_workspace_ids=active_ws or None,
                    )
                )
            except Exception as exc:
                if require_mask:
                    raise PrivacyRedactionError(f"hypr_privacy_scan_failed:{type(exc).__name__}") from exc
                return jpeg_bytes

        if callable(self.protected_rects_fn):
            had_provider = True
            try:
                extra_rects = self.protected_rects_fn()
                if extra_rects:
                    rects.extend(extra_rects)
            except Exception as exc:
                if require_mask:
                    raise PrivacyRedactionError(f"protected_rects_scan_failed:{type(exc).__name__}") from exc

        if not had_provider:
            if require_mask:
                raise PrivacyRedactionError("privacy_mask_required_but_no_window_or_field_scanner_available")
            return jpeg_bytes

        if not rects:
            return jpeg_bytes
        masked, count = mask_jpeg_regions(
            jpeg_bytes,
            rects,
            src_size=self.display_size,
            crop_bbox=region,
            fail_closed=require_mask,
        )
        self._privacy_masked_total += count
        return masked

    async def _capture_masked(
        self,
        *,
        region: tuple[int, int, int, int] | None = None,
        quality: int = 80,
        scale: float = 0.6667,
    ) -> bytes:
        """Capture frame while guaranteeing overlay is self-masked (`HIDE` -> `CAP` -> `SHOW`) and private windows redacted."""
        eff_region = self._resolve_effective_region(region)
        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
        async with ctx:
            if eff_region is not None:
                rx, ry, rw, rh = eff_region
                frame = await self.client.capture_region(
                    self._next_frame_id(), 1, rx, ry, rw, rh, quality=quality
                )
            else:
                frame = await self.client.capture(
                    self._next_frame_id(), 1, scale=scale, quality=quality, overlay_cursor=False
                )
            self._last_hash = getattr(frame, "frame_hash", "") or self._last_hash
            return self._apply_privacy_mask(frame.jpeg_bytes, eff_region)

    async def _prime_cap_diff_baseline(self) -> str:
        """Prime native CAP_DIFF baseline before a mutating action so the first full frame is never mistaken for an action effect."""
        if not hasattr(self.client, "capture_diff"):
            return self._last_hash
        cur_geom = getattr(self.client, "geometry_seq", None)
        if self._cap_diff_primed_geom is not None and self._cap_diff_primed_geom == cur_geom and self._last_hash:
            return self._last_hash
        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
        async with ctx:
            f = await self.client.capture_diff(
                self._next_frame_id(),
                1,
                quality=60,
                prev_hash=self._last_hash,
            )
        fhash = str(getattr(f, "frame_hash", "") or "")
        if fhash:
            self._last_hash = fhash
        self._cap_diff_primed_geom = getattr(f, "geometry_seq", cur_geom)
        return self._last_hash

    async def _verify_post_action_effect(self, *, should_verify: bool) -> dict[str, Any]:
        """Use native 6ms CAP_DIFF to verify click/type/drag actually changed pixels.

        Matches the exact `NativeWaylandClient.capture_diff` signature (no invalid `scale` kwarg),
        requires a primed baseline / differing hash rather than treating a first unprimed full frame
        as a verified effect, and returns an explicit `unknown` receipt on capture error instead of
        silently swallowing exceptions.
        """
        if not should_verify or not hasattr(self.client, "capture_diff"):
            return {}
        await asyncio.sleep(0.025)
        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
        prev_hash = self._last_hash
        prev_geom = self._cap_diff_primed_geom
        try:
            async with ctx:
                f = await self.client.capture_diff(
                    self._next_frame_id(),
                    1,
                    quality=60,
                    prev_hash=prev_hash,
                )
            diff_bytes = len(getattr(f, "jpeg_bytes", b"") or b"")
            fhash = str(getattr(f, "frame_hash", "") or "")
            f_geom = getattr(f, "geometry_seq", prev_geom)
            f_changed = bool(getattr(f, "changed", diff_bytes > 0))
            f_full = bool(getattr(f, "full_frame", False))
            # A first unprimed full frame or geometry reset cannot prove a post-action effect
            unprimed_full = (not prev_hash) and f_full
            geom_reset = (prev_geom is not None) and (f_geom is not None) and (f_geom != prev_geom)
            hash_changed = bool(prev_hash) and bool(fhash) and (fhash != prev_hash)
            changed = (
                not unprimed_full
                and not geom_reset
                and f_changed
                and (hash_changed or (not prev_hash and diff_bytes > 0) or (not fhash and diff_bytes > 0))
            )
            if fhash:
                self._last_hash = fhash
            self._cap_diff_primed_geom = f_geom
            info: dict[str, Any] = {
                "effect_verified": changed,
                "verification_status": "verified" if changed else "completed_unverified",
                "diff_bytes": diff_bytes,
            }
            if unprimed_full:
                info["post_action_warning"] = "unprimed_cap_diff_baseline"
                info["verification_status"] = "unknown"
            elif geom_reset:
                info["post_action_warning"] = "geometry_changed_rebaselined"
                info["verification_status"] = "unknown"
            elif not changed:
                info["post_action_warning"] = "no_visual_change_detected"
            return info
        except Exception as exc:
            return {
                "effect_verified": False,
                "verification_status": "unknown",
                "post_action_warning": f"capture_diff_error:{type(exc).__name__}",
                "error": str(exc),
            }

    def _resolve_deictic_cursor(
        self,
        region: tuple[int, int, int, int] | None,
    ) -> PointingResult | None:
        """Resolve '@cursor' / 'here' / 'this' to the user's live Hyprland pointer position (DeskDive #160)."""
        hypr = getattr(self.client, "hypr", None)
        pos = hypr.cursor_pos() if (hypr is not None and getattr(hypr, "available", False)) else None
        if pos is None:
            return None
        cx, cy = int(pos[0]), int(pos[1])
        if region is not None:
            rx, ry, rw, rh = region
            nx = max(0.0, min(1000.0, (cx - rx) / max(1, rw) * 1000.0))
            ny = max(0.0, min(1000.0, (cy - ry) / max(1, rh) * 1000.0))
        else:
            dw, dh = self.display_size
            nx = max(0.0, min(1000.0, cx / max(1, dw) * 1000.0))
            ny = max(0.0, min(1000.0, cy / max(1, dh) * 1000.0))
        return PointingResult(
            status="found",
            point=(nx, ny),
            bbox=(max(0.0, nx - 14.0), max(0.0, ny - 14.0), min(1000.0, nx + 14.0), min(1000.0, ny + 14.0)),
            source="deictic_cursor",
            match_count=1,
            corroborated=True,
        )

    def _norm_to_screen(
        self,
        pt: tuple[float, float],
        region: tuple[int, int, int, int] | None,
    ) -> tuple[int, int]:
        if region is not None:
            rx, ry, rw, rh = region
            sx = int(round(rx + (pt[0] / 1000.0) * rw))
            sy = int(round(ry + (pt[1] / 1000.0) * rh))
            return max(rx, min(rx + rw - 1, sx)), max(ry, min(ry + rh - 1, sy))
        dw, dh = self.display_size
        sx = int(round((pt[0] / 1000.0) * dw))
        sy = int(round((pt[1] / 1000.0) * dh))
        return max(0, min(dw - 1, sx)), max(0, min(dh - 1, sy))

    def _bbox_to_screen(
        self,
        bbox: tuple[float, float, float, float] | None,
        region: tuple[int, int, int, int] | None,
    ) -> tuple[float, float, float, float] | None:
        if bbox is None:
            return None
        x1, y1 = self._norm_to_screen((bbox[0], bbox[1]), region)
        x2, y2 = self._norm_to_screen((bbox[2], bbox[3]), region)
        return (float(x1), float(y1), float(x2), float(y2))

    async def _locate_batch(
        self,
        jpeg: bytes,
        labels: list[str],
        http: httpx.AsyncClient,
        *,
        region: tuple[int, int, int, int] | None = None,
        zoom_refine: bool = False,
    ) -> tuple[list[PointingResult | None], int, int, int]:
        """Resolve a batch of labels via Deictic Cursor -> Tier-1 FastOCR -> Tier-2 KV-cached VLM (+ optional zoom-crop)."""
        ocr_hits = 0
        vlm_calls = 0
        kv_hits = 0
        results: list[PointingResult | None] = [None] * len(labels)

        # Tier-0: Deictic cursor pointing ("@cursor") and explicit canvas coordinates ("@xy:x,y")
        for i, lbl in enumerate(labels):
            low = lbl.strip().lower()
            if low == "@cursor":
                results[i] = self._resolve_deictic_cursor(region)
            elif low.startswith("@xy:"):
                results[i] = _resolve_xy_target(lbl)

        need_ocr_idx = [i for i, r in enumerate(results) if r is None]
        if need_ocr_idx and self._use_fast_ocr:
            ocr_inst = self._fast_ocr if self._fast_ocr is not None else get_fast_ocr()
            if ocr_inst.available:
                sub_labels = [labels[i] for i in need_ocr_idx]
                sub_res = ocr_inst.locate_targets(jpeg, sub_labels)
                for idx_orig, r in zip(need_ocr_idx, sub_res, strict=True):
                    if r is not None:
                        results[idx_orig] = r
                        ocr_hits += 1

        missing_indices = [i for i, r in enumerate(results) if r is None]
        if missing_indices:
            await self._ensure_local_grounder_if_needed()
            missing_labels = [labels[i] for i in missing_indices]
            vlm_res = await locate_targets_kv_cached(
                jpeg,
                missing_labels,
                url=self.pointing_url,
                model=self.pointing_model,
                client=http,
                should_stop=lambda: (
                    self._check_external_abort()
                    or (not self._steering_queue.empty())
                    or self.takeover.check().detected
                ),
            )
            vlm_calls += len(missing_labels)
            if len(missing_labels) > 1:
                kv_hits += len(missing_labels) - 1
            for i_orig, r_vlm in zip(missing_indices, vlm_res, strict=True):
                if zoom_refine and r_vlm is not None and r_vlm.status == "found":
                    r_vlm = await locate_target_zoom_refine(
                        jpeg,
                        labels[i_orig],
                        coarse=r_vlm,
                        url=self.pointing_url,
                        model=self.pointing_model,
                        client=http,
                    )
                    vlm_calls += 1
                results[i_orig] = r_vlm
        return results, ocr_hits, vlm_calls, kv_hits

    async def _press_chord(self, keys: str | list[str], hold_ms: float = 5.0) -> None:
        mods, main_code = parse_key_spec(keys)
        if not mods and main_code is None:
            return
        mod_mask = 0
        pressed_mods: list[int] = []
        try:
            for code, mask in mods:
                mod_mask |= mask
                pressed_mods.append(code)
                await self.client.key(code, True)
            if mod_mask:
                await self.client.modifiers(mod_mask)
            if main_code is not None and not (len(mods) == 1 and mods[0][0] == main_code):
                try:
                    await self.client.key(main_code, True)
                    await asyncio.sleep(max(0.001, hold_ms / 1000.0))
                finally:
                    await self.client.key(main_code, False)
            elif hold_ms > 0:
                await asyncio.sleep(hold_ms / 1000.0)
        finally:
            first_exc: BaseException | None = None
            if mod_mask:
                try:
                    await self.client.modifiers(0)
                except BaseException as exc:
                    first_exc = exc
            for code in reversed(pressed_mods):
                try:
                    await self.client.key(code, False)
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            if first_exc is not None:
                raise first_exc

    async def _type_text(self, text: str, *, instant_paste: bool | None = None, char_delay_ms: float = 1.5) -> None:
        if not text:
            return
        all_mappable = all(ch in CHAR_TO_KEY for ch in text)
        # Non-US XKB layouts remap punctuation like '/' -> '#' (OpenSky #993); route via clipboard paste cleanly
        has_layout_risk = _is_non_us_xkb_layout() and any(ch in _LAYOUT_SENSITIVE_CHARS for ch in text)
        use_paste = (
            instant_paste
            if instant_paste is not None
            else ((not all_mappable) or has_layout_risk or len(text) >= 40)
        )
        if use_paste and hasattr(self.client, "clipboard_set"):
            prev_clip = self.client.clipboard_get() if hasattr(self.client, "clipboard_get") else None
            if self.client.clipboard_set(text):
                try:
                    await self._press_chord(["ctrl", "v"], hold_ms=6.0)
                    await asyncio.sleep(0.025)
                finally:
                    if prev_clip is not None and hasattr(self.client, "clipboard_get"):
                        if self.client.clipboard_get() == text:
                            self.client.clipboard_set(prev_clip)
                return
        for ch in text:
            mapping = CHAR_TO_KEY.get(ch)
            if not mapping:
                continue
            code, need_shift = mapping
            try:
                if need_shift:
                    await self.client.modifiers(MOD_SHIFT)
                try:
                    await self.client.key(code, True)
                finally:
                    await self.client.key(code, False)
            finally:
                if need_shift:
                    await self.client.modifiers(0)
            if char_delay_ms > 0:
                await asyncio.sleep(char_delay_ms / 1000.0)

    def _check_chrome_guard(
        self,
        label: str,
        res: PointingResult,
        jpeg: bytes | None = None,
    ) -> str:
        """Prevent accidental stray clicks on header/media/exit chrome controls unless explicitly requested."""
        if not self.guard_session_chrome or not self._active_goal:
            return ""
        goal_low = self._active_goal.lower()

        def _is_protected_text(txt: str, *, header: bool = True) -> str:
            # Session-ending controls can also appear in modal dialogs anywhere
            # on screen. A general request to finish work does not authorize exit.
            early = _EARLY_EXIT_RE.search(str(txt))
            if early:
                term = early.group().lower()
                if term not in goal_low or re.search(
                    r"\b(?:never|avoid|do not|don't|must not)\b[^.?!\n]{0,60}" + re.escape(term), goal_low,
                ):
                    return early.group()
            if not header:
                return ""
            m = _PROTECTED_CHROME_RE.search(str(txt or "").strip())
            if not m:
                return ""
            matched = m.group(1).strip()
            matched_low = matched.lower()
            # Never click a header audio toggle that is already on (clicking it mutes audio),
            # even if instructions mention "turn on sound". Only allow when clearly off/muted.
            if matched_low.startswith("sound"):
                if "off" in matched_low and any(k in goal_low for k in ("sound", "unmute", "audio")):
                    return ""
                if any(k in goal_low for k in ("mute", "silence", "turn off sound", "sound off")):
                    return ""
                return matched
            # Allow if the user goal explicitly asks for this control
            tok = matched_low.split()[0]
            if matched_low in goal_low or (tok in ("exit", "quit", "mute", "unmute", "records") and tok in goal_low):
                return ""
            return matched

        hit = _is_protected_text(label)
        if hit:
            return hit

        # Inspect just the neighborhood of a coordinate click, without sending
        # the crop to an external service. Media controls only apply in headers.
        if (
            jpeg
            and res.point is not None
            and str(label).strip().lower().startswith("@xy:")
            and self._use_fast_ocr
        ):
            try:
                import io as _io
                from PIL import Image as _Image  # type: ignore[import-not-found]

                with _Image.open(_io.BytesIO(jpeg)) as im:
                    w, h = im.size
                    px = int(round(res.point[0] * (w - 1) / 1000.0))
                    py = int(round(res.point[1] * (h - 1) / 1000.0))
                    crop = im.crop((max(0, px - 80), max(0, py - 24), min(w, px + 80), min(h, py + 24)))
                    # A solid patch cannot contain a text label. Avoid a
                    # blocking OCR subprocess on empty areas of a canvas.
                    if res.point[1] > 95.0 and all(lo == hi for lo, hi in crop.getextrema()):
                        return ""
                    ocr_inst = self._fast_ocr if self._fast_ocr is not None else get_fast_ocr()
                    if not ocr_inst.available:
                        return ""
                    buf = _io.BytesIO()
                    crop.save(buf, format="JPEG", quality=85)
                    snippet = ocr_inst.extract_text(buf.getvalue())
                    return _is_protected_text(snippet, header=res.point[1] <= 95.0)
            except Exception:
                return ""
        return ""

    async def _execute_click(
        self,
        label: str,
        res: PointingResult,
        region: tuple[int, int, int, int] | None,
        *,
        tag: str = "",
        color: str = "cyan",
        offset: tuple[int, int] = (0, 0),
        button: str = "left",
        click_count: int = 1,
    ) -> tuple[bool, SafetyVerdict | None]:
        screen_box = self._bbox_to_screen(res.bbox, region)
        verdict = self.safety.inspect(target_label=label, action_type="click")
        allowed, final_v = await self.safety.gate(
            verdict,
            overlay=self.overlay,
            bbox=screen_box,
            abort_event=self._abort_event,
        )
        if not allowed:
            return False, final_v

        assert res.point is not None
        sx, sy = self._norm_to_screen(res.point, region)
        dw, dh = self.display_size
        sx = max(0, min(dw - 1, sx + int(offset[0])))
        sy = max(0, min(dh - 1, sy + int(offset[1])))
        if self.overlay is not None:
            if screen_box is not None:
                await self.overlay.box(*screen_box, color=color, label=tag or label)
            await self.overlay.cursor(sx, sy)
        self.takeover.note_agent_move(sx, sy)
        await self.client.move_abs(sx, sy)
        await asyncio.sleep(0.002)
        btn = button if button in ("left", "right", "middle") else "left"
        for c_i in range(max(1, int(click_count))):
            try:
                await self.client.button(btn, True)
                await asyncio.sleep(0.002)
            finally:
                await self.client.button(btn, False)
            if c_i + 1 < click_count:
                await asyncio.sleep(0.04)
        return True, None

    async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
        """Execute a multi-step chunk locally; returns early on abort, steer, user takeover, safety block, or miss."""
        self._abort_event.clear()
        self._privacy_masked_total = 0
        self.takeover.reset()
        t_start = monotonic_ms()
        outcomes: list[StepOutcome] = []
        effect_warnings: list[dict[str, Any]] = []
        clicks = 0
        ocr_hits = 0
        vlm_calls = 0
        kv_hits = 0

        def _make_takeover_result(ev: TakeoverEvent) -> ActorRunResult:
            tk = {
                "reason": ev.reason,
                "delta_px": ev.delta_px,
                "cursor_pos": list(ev.cursor_pos) if ev.cursor_pos else None,
                "expected_pos": list(ev.expected_pos) if ev.expected_pos else None,
            }
            return ActorRunResult(
                ok=False,
                status="user_takeover",
                steps=outcomes,
                total_ms=round(monotonic_ms() - t_start, 2),
                clicks_executed=clicks,
                fast_ocr_hits=ocr_hits,
                vlm_calls=vlm_calls,
                kv_cache_hits=kv_hits,
                takeover=tk,
                privacy_masked_rects=self._privacy_masked_total,
                effect_warnings=effect_warnings,
            )

        own_http = self._http_client is None
        http = self._http_client or httpx.AsyncClient(trust_env=False, timeout=30.0)
        try:
            for idx, step in enumerate(steps):
                if self._check_external_abort():
                    if self.overlay is not None:
                        await self.overlay.status("paused", "Aborted by user override")
                    return ActorRunResult(
                        ok=False, status="aborted", steps=outcomes,
                        total_ms=round(monotonic_ms() - t_start, 2),
                        clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                        privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                    )

                tk_ev = self.takeover.check()
                if tk_ev.detected:
                    if self.overlay is not None:
                        await self.overlay.status("paused", "User took over — paused")
                    return _make_takeover_result(tk_ev)

                steer_msg = self._pop_steering()
                if steer_msg:
                    if self.overlay is not None:
                        await self.overlay.status("paused", f"Steering: {steer_msg}")
                    return ActorRunResult(
                        ok=True, status="steered", steps=outcomes,
                        total_ms=round(monotonic_ms() - t_start, 2),
                        steering_message=steer_msg,
                        clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                        privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                    )

                t_step = monotonic_ms()
                eff_region = self._resolve_effective_region(step.region)
                want_verify = self.verify_effects if step.verify_effect is None else bool(step.verify_effect)

                if step.kind in REACTIVE_KINDS:
                    reaction = await ReactiveControl(self, step, eff_region, http).run()
                    clicks += reaction.clicks
                    ocr_hits += reaction.metrics.get("ocr", 0)
                    vlm_calls += reaction.metrics.get("vlm", 0)
                    kv_hits += reaction.metrics.get("kv", 0)
                    outcomes.append(StepOutcome(
                        idx, step.kind, reaction.status, round(monotonic_ms() - t_step, 2), reaction.metrics,
                    ))
                    if reaction.status != "ok":
                        status = reaction.status
                        if status not in ("blocked_safety", "aborted", "steered", "user_takeover"):
                            status = "escalate_planner"
                        return ActorRunResult(
                            ok=status == "steered", status=status, steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2), clicks_executed=clicks,
                            fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            review_prompt=reaction.review, takeover=reaction.takeover,
                            steering_message=reaction.steering, privacy_masked_rects=self._privacy_masked_total,
                            effect_warnings=effect_warnings,
                        )
                elif step.kind in ("click", "click_many"):
                    labels = step.targets if step.kind == "click_many" else [step.target]
                    if self.overlay is not None:
                        desc = f"Burst {len(labels)} clicks" if len(labels) > 1 else f"Click: {labels[0]}"
                        await self.overlay.status("working", desc)

                    # Pure deictic single click ("click here") skips screen capture completely (<1 ms!)
                    click_jpeg: bytes | None = None
                    if len(labels) == 1 and labels[0].strip().lower() == "@cursor":
                        deictic_hit = self._resolve_deictic_cursor(eff_region)
                        results = [deictic_hit]
                    else:
                        click_jpeg = await self._capture_masked(region=eff_region)
                        results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                            click_jpeg, labels, http, region=eff_region, zoom_refine=step.zoom_refine,
                        )
                        ocr_hits += dh_ocr
                        vlm_calls += dh_vlm
                        kv_hits += dh_kv

                    for lbl, res in zip(labels, results, strict=True):
                        if self._check_external_abort():
                            return ActorRunResult(
                                ok=False, status="aborted", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        tk_mid = self.takeover.check()
                        if tk_mid.detected:
                            if self.overlay is not None:
                                await self.overlay.status("paused", "User took over — paused")
                            return _make_takeover_result(tk_mid)
                        steer_mid = self._pop_steering()
                        if steer_mid:
                            if self.overlay is not None:
                                await self.overlay.status("paused", f"Steering: {steer_mid}")
                            return ActorRunResult(
                                ok=True, status="steered", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                steering_message=steer_mid,
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        if res is None or res.status != "found" or res.point is None:
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="not_found",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={"target": lbl, "reason": res.reason if res else "not_found"},
                            ))
                            return ActorRunResult(
                                ok=False, status="escalate_planner", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        guard_frame = click_jpeg
                        if self.guard_session_chrome and self._active_goal and self._use_fast_ocr and (
                            lbl.lower().startswith("@xy:") and len(labels) > 1
                        ):
                            guard_frame = await self._capture_masked(region=eff_region)
                        chrome_hit = await asyncio.to_thread(self._check_chrome_guard, lbl, res, guard_frame)
                        if self._check_external_abort():
                            return ActorRunResult(
                                ok=False, status="aborted", steps=outcomes, clicks_executed=clicks,
                                total_ms=round(monotonic_ms() - t_start, 2),
                            )
                        if chrome_hit:
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="blocked_chrome",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={"target": lbl, "chrome_control": chrome_hit},
                            ))
                            return ActorRunResult(
                                ok=False, status="escalate_planner", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        ok_click, blocked_v = await self._execute_click(
                            lbl, res, eff_region,
                            offset=step.click_offset, button=step.button, click_count=step.click_count,
                        )
                        if not ok_click:
                            rp = blocked_v.to_review_prompt() if blocked_v else None
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="blocked_safety",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={
                                    "target": lbl,
                                    "matched_term": blocked_v.matched_term if blocked_v else "",
                                    "reason": blocked_v.reason if blocked_v else "blocked",
                                    "review_prompt": rp,
                                },
                            ))
                            return ActorRunResult(
                                ok=False, status="blocked_safety", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                review_prompt=rp,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        clicks += 1
                        if len(labels) > 1 and step.click_delay_ms > 0:
                            await asyncio.sleep(step.click_delay_ms / 1000.0)

                    if step.wait_after:
                        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                        async with ctx:
                            await wait_for_settle(
                                self.client,
                                frame_id_fn=self._next_frame_id,
                                prev_hash=self._last_hash,
                                require_change=False,
                                stable_frames=2,
                                settle_timeout_ms=600.0,
                            )

                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    if verify_info.get("post_action_warning"):
                        effect_warnings.append({"step": idx, "kind": step.kind, "targets": labels, **verify_info})
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"targets": labels, "clicks": len(labels), **verify_info},
                    ))

                elif step.kind == "fill_many":
                    field_labels = [lbl for lbl, _ in step.fields]
                    if self.overlay is not None:
                        await self.overlay.status("working", f"Fill {len(field_labels)} fields")
                    jpeg = await self._capture_masked(region=eff_region)
                    results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                        jpeg, field_labels, http, region=eff_region, zoom_refine=step.zoom_refine,
                    )
                    ocr_hits += dh_ocr
                    vlm_calls += dh_vlm
                    kv_hits += dh_kv

                    for (lbl, val), res in zip(step.fields, results, strict=True):
                        if self._check_external_abort():
                            return ActorRunResult(
                                ok=False, status="aborted", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            )
                        if res is None or res.status != "found" or res.point is None:
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="not_found",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={"target": lbl, "reason": res.reason if res else "not_found"},
                            ))
                            return ActorRunResult(
                                ok=False, status="escalate_planner", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            )
                        ok_click, blocked_v = await self._execute_click(
                            lbl, res, eff_region, color="green", offset=step.click_offset,
                        )
                        if not ok_click:
                            rp = blocked_v.to_review_prompt() if blocked_v else None
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="blocked_safety",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={"target": lbl, "reason": blocked_v.reason if blocked_v else "blocked", "review_prompt": rp},
                            ))
                            return ActorRunResult(
                                ok=False, status="blocked_safety", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                review_prompt=rp,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        clicks += 1
                        await asyncio.sleep(0.015)
                        typed_val, is_date_field = normalize_date_input_value(lbl, val)
                        if is_date_field:
                            await self._press_chord("left", hold_ms=4.0)
                            await self._press_chord("left", hold_ms=4.0)
                            await self._type_text(typed_val, instant_paste=False)
                        else:
                            if step.clear_first:
                                await self._press_chord(["ctrl", "a"], hold_ms=4.0)
                                await self._press_chord("backspace", hold_ms=4.0)
                            await self._type_text(typed_val, instant_paste=step.instant_paste)
                            if step.commit_enter:
                                await self._press_chord("return", hold_ms=4.0)
                        if step.click_delay_ms > 0:
                            await asyncio.sleep(step.click_delay_ms / 1000.0)

                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    if verify_info.get("post_action_warning"):
                        effect_warnings.append({"step": idx, "kind": step.kind, "fields": field_labels, **verify_info})
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"fields": field_labels, **verify_info},
                    ))

                elif step.kind == "fill_cells":
                    cell_labels = [lbl for lbl, _ in step.fields]
                    if self.overlay is not None:
                        await self.overlay.status("working", f"Fill {len(cell_labels)} cells")
                    jpeg = await self._capture_masked(region=eff_region, scale=1.0, quality=88)
                    a1_re = re.compile(r"^[A-Za-z]{1,2}\d{1,3}$")
                    a1_prefix_re = re.compile(r"^([A-Za-z]{1,2}\d{1,3})(?:\b|\s*[:(\-])")
                    def _extract_a1(label_s: str) -> str | None:
                        ls = label_s.strip()
                        if a1_re.match(ls):
                            return ls.upper()
                        m_pre = a1_prefix_re.match(ls)
                        if m_pre:
                            return m_pre.group(1).upper()
                        return None
                    has_a1 = any(_extract_a1(lbl) is not None for lbl in cell_labels)
                    name_box_pt: tuple[float, float] | None = None
                    if has_a1 and self._use_fast_ocr:
                        ocr_inst = self._fast_ocr if self._fast_ocr is not None else get_fast_ocr()
                        if ocr_inst.available:
                            try:
                                from PIL import Image as _PILImage

                                im_nb = _PILImage.open(io.BytesIO(jpeg)).convert("L")
                                nw_im, nh_im = max(1, im_nb.width), max(1, im_nb.height)
                                nb_words = ocr_inst._scan_gray_bytes(im_nb.tobytes(), nw_im, nh_im)
                                fx_hits = [w for w in nb_words if w.word.lower() in ("fx", "vx")]
                                for w in nb_words:
                                    wl = w.word.lower()
                                    if (a1_re.match(wl) or wl in ("al", "ai")) and any(
                                        abs(w.y1 - fx.y1) <= 18 and 30 <= (fx.x1 - w.x2) <= 220
                                        for fx in fx_hits
                                    ):
                                        name_box_pt = (
                                            (w.x1 + w.x2) * 500.0 / nw_im,
                                            (w.y1 + w.y2) * 500.0 / nh_im,
                                        )
                                        break
                                if name_box_pt is None and fx_hits:
                                    # Anchor directly left of the formula bar `fx` icon even if Name Box text OCR drops/garbles the cell ref
                                    fx0 = min(fx_hits, key=lambda w: w.y1)
                                    est_x_px = max(4.0, fx0.x1 - 165.0 * (nw_im / 1280.0))
                                    est_y_px = (fx0.y1 + fx0.y2) * 0.5
                                    name_box_pt = (
                                        est_x_px * 1000.0 / nw_im,
                                        est_y_px * 1000.0 / nh_im,
                                    )
                                if name_box_pt is not None:
                                    self._cached_name_box_pt = name_box_pt
                            except Exception:
                                name_box_pt = None
                    if has_a1 and name_box_pt is None and self._cached_name_box_pt is not None:
                        name_box_pt = self._cached_name_box_pt

                    non_a1 = [lbl for lbl in cell_labels if not (name_box_pt is not None and _extract_a1(lbl) is not None)]
                    non_a1_map: dict[str, PointingResult | None] = {}
                    if non_a1:
                        sub_res, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                            jpeg, non_a1, http, region=eff_region, zoom_refine=step.zoom_refine,
                        )
                        ocr_hits += dh_ocr
                        vlm_calls += dh_vlm
                        kv_hits += dh_kv
                        non_a1_map = dict(zip(non_a1, sub_res, strict=True))

                    for lbl, val in step.fields:
                        if self._check_external_abort():
                            return ActorRunResult(
                                ok=False, status="aborted", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            )
                        a1_ref = _extract_a1(lbl)
                        if name_box_pt is not None and a1_ref is not None:
                            # Jump straight to exact cell via Name Box -> zero pixel-offset error!
                            nb_res = PointingResult(
                                status="found",
                                point=name_box_pt,
                                bbox=(max(0.0, name_box_pt[0] - 12.0), max(0.0, name_box_pt[1] - 10.0), min(1000.0, name_box_pt[0] + 12.0), min(1000.0, name_box_pt[1] + 10.0)),
                                source="fast_ocr",
                                match_count=1,
                            )
                            ok_nb, blocked_v = await self._execute_click(
                                f"name_box:{a1_ref}", nb_res, eff_region, color="cyan",
                            )
                            if not ok_nb:
                                rp = blocked_v.to_review_prompt() if blocked_v else None
                                outcomes.append(StepOutcome(
                                    index=idx, kind=step.kind, status="blocked_safety",
                                    elapsed_ms=round(monotonic_ms() - t_step, 2),
                                    detail={"target": lbl, "reason": blocked_v.reason if blocked_v else "blocked", "review_prompt": rp},
                                ))
                                return ActorRunResult(
                                    ok=False, status="blocked_safety", steps=outcomes,
                                    total_ms=round(monotonic_ms() - t_start, 2),
                                    clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                    review_prompt=rp,
                                    privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                                )
                            clicks += 1
                            ocr_hits += 1
                            await asyncio.sleep(0.02)
                            await self._press_chord("ctrl+a", hold_ms=4.0)
                            await self._type_text(a1_ref, instant_paste=False)
                            await self._press_chord("return", hold_ms=5.0)
                            await asyncio.sleep(0.04)
                        else:
                            res = non_a1_map.get(lbl)
                            if res is None or res.status != "found" or res.point is None:
                                outcomes.append(StepOutcome(
                                    index=idx, kind=step.kind, status="not_found",
                                    elapsed_ms=round(monotonic_ms() - t_step, 2),
                                    detail={"target": lbl, "reason": res.reason if res else "not_found"},
                                ))
                                return ActorRunResult(
                                    ok=False, status="escalate_planner", steps=outcomes,
                                    total_ms=round(monotonic_ms() - t_start, 2),
                                    clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                )
                            ok_click, blocked_v = await self._execute_click(
                                lbl, res, eff_region, color="green", offset=step.click_offset,
                            )
                            if not ok_click:
                                rp = blocked_v.to_review_prompt() if blocked_v else None
                                outcomes.append(StepOutcome(
                                    index=idx, kind=step.kind, status="blocked_safety",
                                    elapsed_ms=round(monotonic_ms() - t_step, 2),
                                    detail={"target": lbl, "reason": blocked_v.reason if blocked_v else "blocked", "review_prompt": rp},
                                ))
                                return ActorRunResult(
                                    ok=False, status="blocked_safety", steps=outcomes,
                                    total_ms=round(monotonic_ms() - t_start, 2),
                                    clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                    review_prompt=rp,
                                    privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                                )
                            clicks += 1
                            await asyncio.sleep(0.025)
                        # Clear existing cell value safely without Ctrl+A sheet-wipe (prevents concatenation like "800100")
                        await self._press_chord("backspace", hold_ms=4.0)
                        if str(val) != "":
                            await self._type_text(str(val), instant_paste=False)
                        await self._press_chord("return", hold_ms=5.0)
                        await asyncio.sleep(max(0.025, step.click_delay_ms / 1000.0))

                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    if verify_info.get("post_action_warning"):
                        effect_warnings.append({"step": idx, "kind": step.kind, "fields": cell_labels, **verify_info})
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"cells": cell_labels, **verify_info},
                    ))

                elif step.kind == "select_option":
                    # Native dropdown selection: open target -> click option via FastOCR, else keyboard prefix + Return
                    option_text = str(step.text or "").strip()
                    if not step.target or not option_text:
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="error",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"error": "missing_target_or_option"},
                        ))
                        continue
                    if self.overlay is not None:
                        await self.overlay.status("working", f"Select '{option_text}' in {step.target}")
                    jpeg = await self._capture_masked(region=eff_region)
                    results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                        jpeg, [step.target], http, region=eff_region, zoom_refine=step.zoom_refine,
                    )
                    ocr_hits += dh_ocr
                    vlm_calls += dh_vlm
                    kv_hits += dh_kv
                    dd_res = results[0]
                    if dd_res is None or dd_res.status != "found" or dd_res.point is None:
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="not_found",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"target": step.target},
                        ))
                        return ActorRunResult(
                            ok=False, status="escalate_planner", steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                        )
                    ok_click, blocked_v = await self._execute_click(
                        step.target, dd_res, eff_region, color="cyan", offset=step.click_offset,
                    )
                    if not ok_click:
                        rp = blocked_v.to_review_prompt() if blocked_v else None
                        return ActorRunResult(
                            ok=False, status="blocked_safety", steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            review_prompt=rp,
                            privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                        )
                    clicks += 1
                    await asyncio.sleep(0.14)
                    # Try locating the rendered option directly via FastOCR on the open dropdown popup
                    jpeg_open = await self._capture_masked(region=eff_region)
                    opt_hit: PointingResult | None = None
                    if self._use_fast_ocr:
                        ocr_inst = self._fast_ocr if self._fast_ocr is not None else get_fast_ocr()
                        if ocr_inst.available:
                            opt_hit = ocr_inst.locate_targets(jpeg_open, [option_text])[0]
                            if opt_hit is not None:
                                ocr_hits += 1
                    method = "ocr_click"
                    if opt_hit is not None and opt_hit.status == "found" and opt_hit.point is not None:
                        ok_opt, _ = await self._execute_click(
                            option_text, opt_hit, eff_region, color="green",
                        )
                        if ok_opt:
                            clicks += 1
                    else:
                        # Keyboard type-ahead without spaces (spaces toggle/close native <select>!) + Return to commit
                        method = "keyboard_typeahead"
                        prefix = re.split(r"[\s'\"/]+", option_text)[0][:6]
                        if prefix:
                            await self._type_text(prefix, instant_paste=False, char_delay_ms=12.0)
                            await asyncio.sleep(0.04)
                        await self._press_chord("return", hold_ms=6.0)
                    await asyncio.sleep(0.04)
                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"target": step.target, "option": option_text, "method": method, **verify_info},
                    ))

                elif step.kind == "type_text":
                    if self.overlay is not None:
                        await self.overlay.status("working", f"Type: {step.text[:32]}")
                    await self._type_text(step.text, instant_paste=step.instant_paste)
                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    if verify_info.get("post_action_warning"):
                        effect_warnings.append({"step": idx, "kind": step.kind, "chars": len(step.text), **verify_info})
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"chars": len(step.text), **verify_info},
                    ))

                elif step.kind == "hotkey":
                    verdict = self.safety.inspect(target_label=step.target, action_type="key")
                    allowed, final_v = await self.safety.gate(verdict, overlay=self.overlay, abort_event=self._abort_event)
                    if not allowed:
                        rp = final_v.to_review_prompt()
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="blocked_safety",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"reason": final_v.reason, "review_prompt": rp},
                        ))
                        return ActorRunResult(
                            ok=False, status="blocked_safety", steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            review_prompt=rp,
                            privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                        )
                    non_vis = is_non_visual_hotkey(step.keys)
                    if want_verify and not non_vis and not self._last_hash:
                        await self._capture_masked(region=eff_region)
                    try:
                        await self._press_chord(step.keys)
                    except ValueError as exc:
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="invalid",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"keys": step.keys, "reason": str(exc)[:100]},
                        ))
                        return ActorRunResult(
                            ok=False, status="escalate_planner", steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                        )
                    if non_vis:
                        verify_info: dict[str, Any] = {"effect_verified": True, "verify_skipped": "non_visual_hotkey"}
                    else:
                        verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                        if verify_info.get("post_action_warning"):
                            effect_warnings.append({"step": idx, "kind": step.kind, "keys": step.keys, **verify_info})
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"keys": step.keys, **verify_info},
                    ))

                elif step.kind == "drag":
                    if self.overlay is not None:
                        await self.overlay.status("working", f"Drag: {step.target} -> {step.drag_to}")
                    jpeg = await self._capture_masked(region=eff_region)
                    pair = [step.target, step.drag_to]
                    results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                        jpeg, pair, http, region=eff_region, zoom_refine=step.zoom_refine,
                    )
                    ocr_hits += dh_ocr
                    vlm_calls += dh_vlm
                    kv_hits += dh_kv
                    src_res, dst_res = results[0], results[1]
                    if (
                        src_res is None or src_res.status != "found" or src_res.point is None
                        or dst_res is None or dst_res.status != "found" or dst_res.point is None
                    ):
                        missing = step.target if (src_res is None or src_res.status != "found") else step.drag_to
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="not_found",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"target": missing},
                        ))
                        return ActorRunResult(
                            ok=False, status="escalate_planner", steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                        )
                    verdict = self.safety.inspect(target_label=f"{step.target} {step.drag_to}", action_type="drag")
                    allowed, final_v = await self.safety.gate(verdict, overlay=self.overlay, abort_event=self._abort_event)
                    if not allowed:
                        rp = final_v.to_review_prompt()
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="blocked_safety",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"reason": final_v.reason, "review_prompt": rp},
                        ))
                        return ActorRunResult(
                            ok=False, status="blocked_safety", steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            review_prompt=rp,
                            privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                        )
                    sx1, sy1 = self._norm_to_screen(src_res.point, eff_region)
                    sx2, sy2 = self._norm_to_screen(dst_res.point, eff_region)
                    if self.overlay is not None:
                        sb1 = self._bbox_to_screen(src_res.bbox, eff_region)
                        sb2 = self._bbox_to_screen(dst_res.bbox, eff_region)
                        if sb1 is not None:
                            await self.overlay.box(*sb1, color="amber", label=step.target)
                        if sb2 is not None:
                            await self.overlay.box(*sb2, color="green", label=step.drag_to)
                        await self.overlay.cursor(sx1, sy1)
                    self.takeover.note_agent_move(sx1, sy1)
                    await self.client.move_abs(sx1, sy1)
                    await asyncio.sleep(0.01)
                    n_steps = max(2, int(step.drag_steps))
                    dt_s = max(0.002, (step.drag_duration_ms / 1000.0) / n_steps)
                    drag_takeover: TakeoverEvent | None = None
                    try:
                        await self.client.button("left", True)
                        await asyncio.sleep(0.015)
                        for s_i in range(1, n_steps + 1):
                            if self._check_external_abort():
                                break
                            tk_drag = self.takeover.check()
                            if tk_drag.detected:
                                drag_takeover = tk_drag
                                break
                            t_frac = s_i / n_steps
                            ix = int(round(sx1 + (sx2 - sx1) * t_frac))
                            iy = int(round(sy1 + (sy2 - sy1) * t_frac))
                            self.takeover.note_agent_move(ix, iy)
                            await self.client.move_abs(ix, iy)
                            if self.overlay is not None:
                                await self.overlay.cursor(ix, iy)
                            await asyncio.sleep(dt_s)
                    finally:
                        await self.client.button("left", False)
                    if drag_takeover is not None:
                        if self.overlay is not None:
                            await self.overlay.status("paused", "User took over during drag — released")
                        return _make_takeover_result(drag_takeover)
                    clicks += 1
                    await asyncio.sleep(0.035)
                    if step.wait_after:
                        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                        async with ctx:
                            await wait_for_settle(
                                self.client,
                                frame_id_fn=self._next_frame_id,
                                prev_hash=self._last_hash,
                                require_change=False,
                                stable_frames=2,
                                settle_timeout_ms=400.0,
                            )
                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    if verify_info.get("post_action_warning"):
                        effect_warnings.append({"step": idx, "kind": step.kind, "from": step.target, "to": step.drag_to, **verify_info})
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"from": [sx1, sy1], "to": [sx2, sy2], **verify_info},
                    ))

                elif step.kind == "drag_many":
                    pairs = [(a, b) for a, b in step.drags if a and b]
                    if not pairs:
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="ok",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"drags": 0},
                        ))
                        continue
                    if self.overlay is not None:
                        await self.overlay.status("working", f"Batch drag ({len(pairs)} items)")
                    flat_labels: list[str] = []
                    for src_lbl, dst_lbl in pairs:
                        flat_labels.append(src_lbl)
                        flat_labels.append(dst_lbl)
                    jpeg = await self._capture_masked(region=eff_region)
                    results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                        jpeg, flat_labels, http, region=eff_region, zoom_refine=step.zoom_refine,
                    )
                    ocr_hits += dh_ocr
                    vlm_calls += dh_vlm
                    kv_hits += dh_kv
                    resolved_pairs: list[tuple[str, str, PointingResult, PointingResult]] = []
                    for p_i, (src_lbl, dst_lbl) in enumerate(pairs):
                        src_r = results[p_i * 2]
                        dst_r = results[p_i * 2 + 1]
                        if (
                            src_r is None or src_r.status != "found" or src_r.point is None
                            or dst_r is None or dst_r.status != "found" or dst_r.point is None
                        ):
                            missing = src_lbl if (src_r is None or src_r.status != "found") else dst_lbl
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="not_found",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={"target": missing},
                            ))
                            return ActorRunResult(
                                ok=False, status="escalate_planner", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        resolved_pairs.append((src_lbl, dst_lbl, src_r, dst_r))

                    executed_drags = 0
                    for src_lbl, dst_lbl, src_r, dst_r in resolved_pairs:
                        if self._check_external_abort():
                            return ActorRunResult(
                                ok=False, status="aborted", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        verdict = self.safety.inspect(target_label=f"{src_lbl} {dst_lbl}", action_type="drag")
                        allowed, final_v = await self.safety.gate(verdict, overlay=self.overlay, abort_event=self._abort_event)
                        if not allowed:
                            rp = final_v.to_review_prompt()
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="blocked_safety",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={"reason": final_v.reason, "review_prompt": rp},
                            ))
                            return ActorRunResult(
                                ok=False, status="blocked_safety", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                review_prompt=rp,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        sx1, sy1 = self._norm_to_screen(src_r.point, eff_region)
                        sx2, sy2 = self._norm_to_screen(dst_r.point, eff_region)
                        if self.overlay is not None:
                            await self.overlay.cursor(sx1, sy1)
                        self.takeover.note_agent_move(sx1, sy1)
                        await self.client.move_abs(sx1, sy1)
                        await asyncio.sleep(0.01)
                        n_steps = max(2, int(step.drag_steps))
                        dt_s = max(0.002, (step.drag_duration_ms / 1000.0) / n_steps)
                        drag_tk: TakeoverEvent | None = None
                        try:
                            await self.client.button("left", True)
                            await asyncio.sleep(0.012)
                            for s_i in range(1, n_steps + 1):
                                if self._check_external_abort():
                                    break
                                tk_d = self.takeover.check()
                                if tk_d.detected:
                                    drag_tk = tk_d
                                    break
                                t_frac = s_i / n_steps
                                ix = int(round(sx1 + (sx2 - sx1) * t_frac))
                                iy = int(round(sy1 + (sy2 - sy1) * t_frac))
                                self.takeover.note_agent_move(ix, iy)
                                await self.client.move_abs(ix, iy)
                                await asyncio.sleep(dt_s)
                        finally:
                            await self.client.button("left", False)
                        if drag_tk is not None:
                            return _make_takeover_result(drag_tk)
                        clicks += 1
                        executed_drags += 1
                        await asyncio.sleep(0.03)
                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"drags": executed_drags, **verify_info},
                    ))

                elif step.kind == "watch_and_track" or (
                    step.kind == "track_object" and step.target.strip().lower() in ("@auto", "auto", "")
                ):
                    from collections import deque as _deque

                    import numpy as _np

                    from .tracking import analyze_reveal_and_motion_burst, decode_jpeg_gray

                    cycles_req = max(1, min(20, int(step.repeat or 1)))
                    first_timeout_ms = max(4000.0, float(step.track_timeout_ms or 18000.0))
                    if first_timeout_ms <= 9500.0:
                        first_timeout_ms = 18000.0
                    idle_ms = max(2500.0, float(step.idle_timeout_ms or 8000.0))
                    settle_ms = max(200.0, min(900.0, float(step.settle_ms if step.settle_ms is not None else 460.0)))
                    wb = step.watch_box if step.watch_box is not None else (0.0, 0.0, 1000.0, 1000.0)
                    cycle_reports: list[dict[str, Any]] = []

                    transient_skips = 0
                    while len(cycle_reports) < cycles_req:
                        cyc = len(cycle_reports) + 1
                        if self._check_external_abort():
                            return ActorRunResult(
                                ok=False, status="aborted", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        tk_cyc = self.takeover.check()
                        if tk_cyc.detected:
                            return _make_takeover_result(tk_cyc)
                        if self.overlay is not None:
                            await self.overlay.status("working", f"Watching & tracking cycle {cyc}/{cycles_req}")

                        cyc_t0 = monotonic_ms()
                        cyc_budget_ms = first_timeout_ms if cyc == 1 else max(idle_ms, first_timeout_ms)
                        burst_wait_ms = min(first_timeout_ms, 8000.0) if cyc == 1 else idle_ms
                        ring: _deque[Any] = _deque(maxlen=480)
                        move_flags: _deque[int] = _deque(maxlen=22)
                        prev_g: Any = None
                        mot: Any = None
                        burst_meta: dict[str, Any] = {}

                        _hypr_priv = getattr(self.client, "hypr", None)
                        raw_ok = (
                            eff_region is None
                            and not (self.privacy_masking and bool(_hypr_priv is not None and getattr(_hypr_priv, "available", False)))
                            and callable(getattr(self.client, "capture_raw", None))
                        )

                        async def _grab_half_gray() -> Any:
                            nonlocal raw_ok
                            if raw_ok:
                                try:
                                    rf = await self.client.capture_raw()
                                    rgb = _np.asarray(rf.rgb, dtype=_np.uint8)
                                    if rgb.ndim == 3 and rgb.shape[2] >= 3 and rgb.size > 0:
                                        sub = rgb[::2, ::2, :3]
                                        r_c = sub[:, :, 0].astype(_np.uint16)
                                        g_c = sub[:, :, 1].astype(_np.uint16)
                                        b_c = sub[:, :, 2].astype(_np.uint16)
                                        return ((77 * r_c + 150 * g_c + 29 * b_c + 128) >> 8).astype(_np.uint8)
                                    raw_ok = False
                                except Exception:
                                    raw_ok = False
                            if eff_region is not None:
                                rx, ry, rw, rh = eff_region
                                fi = await self.client.capture_region(self._next_frame_id(), 1, rx, ry, rw, rh, quality=65)
                            else:
                                fi = await self.client.capture(self._next_frame_id(), 1, scale=0.5, quality=65, overlay_cursor=False)
                            return decode_jpeg_gray(self._apply_privacy_mask(fi.jpeg_bytes, eff_region))

                        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                        async with ctx:
                            while (monotonic_ms() - cyc_t0) < burst_wait_ms:
                                if self._check_external_abort():
                                    break
                                try:
                                    gray = await _grab_half_gray()
                                except Exception:
                                    break
                                gh, gw = gray.shape[:2]
                                wx0 = max(0, min(gw - 2, int(round(wb[0] * (gw - 1) / 1000.0))))
                                wy0 = max(0, min(gh - 2, int(round(wb[1] * (gh - 1) / 1000.0))))
                                wx1 = max(wx0 + 2, min(gw, int(round(wb[2] * (gw - 1) / 1000.0))))
                                wy1 = max(wy0 + 2, min(gh, int(round(wb[3] * (gh - 1) / 1000.0))))
                                ring.append(gray)
                                if prev_g is not None and prev_g.shape == gray.shape:
                                    d = _np.abs(gray[wy0:wy1, wx0:wx1].astype(_np.int16) - prev_g[wy0:wy1, wx0:wx1].astype(_np.int16))
                                    mpx = int(_np.count_nonzero(d > 16))
                                    move_flags.append(1 if mpx >= 140 else 0)
                                    if len(move_flags) >= 20 and sum(move_flags) >= 16 and len(ring) >= 24:
                                        base_g = ring[-17]
                                        d_span = _np.abs(
                                            gray[wy0:wy1, wx0:wx1].astype(_np.int16)
                                            - base_g[wy0:wy1, wx0:wx1].astype(_np.int16)
                                        ) > 20
                                        xs_s = _np.nonzero(d_span)[1]
                                        if xs_s.size >= 220 and (int(xs_s.max()) - int(xs_s.min())) >= int((wx1 - wx0) * 0.14):
                                            analyzed = analyze_reveal_and_motion_burst(list(ring), watch_box=wb)
                                            if analyzed is not None:
                                                mot, burst_meta = analyzed
                                                break
                                            move_flags.clear()
                                prev_g = gray

                            if mot is None:
                                # No further motion burst -> multi-round sequence ended cleanly
                                break

                            settled = False
                            still_since_w: float | None = None
                            live_frames = 0
                            follow_moves = 0
                            last_follow_ms = 0.0
                            t_live0 = monotonic_ms()
                            while (monotonic_ms() - cyc_t0) < cyc_budget_ms + 12000.0:
                                if self._check_external_abort():
                                    break
                                try:
                                    gray = await _grab_half_gray()
                                    pt_now, _tmv, gmv = mot.update_gray(gray)
                                except Exception:
                                    break
                                live_frames += 1
                                now_ms = monotonic_ms()
                                if step.follow_cursor and (now_ms - last_follow_ms) >= 16.0:
                                    fx, fy = self._norm_to_screen(pt_now, eff_region)
                                    self.takeover.note_agent_move(fx, fy)
                                    await self.client.move_abs(fx, fy)
                                    last_follow_ms = now_ms
                                    follow_moves += 1
                                if gmv >= 1.5 or mot.last_roi_motion >= 0.08:
                                    still_since_w = None
                                else:
                                    if still_since_w is None:
                                        still_since_w = now_ms
                                    elif (now_ms - still_since_w) >= settle_ms:
                                        settled = True
                                        break

                        # Never click a stale estimate after timeout, cancellation or capture failure.
                        if not settled or self._check_external_abort():
                            break
                        if step.click_after and cycles_req > 1 and (monotonic_ms() - t_live0) < 900.0 and transient_skips < 20:
                            # Skip transient reveal/lift bursts (<0.9s) so they never waste a round slot.
                            transient_skips += 1
                            continue
                        takeover = self.takeover.check()
                        if takeover.detected:
                            return _make_takeover_result(takeover)
                        cur_pt = mot.point_norm
                        live_fps = round(live_frames / max(0.01, (monotonic_ms() - t_live0) / 1000.0), 1)
                        final_res = PointingResult(
                            status="found",
                            point=cur_pt,
                            bbox=(max(0.0, cur_pt[0] - 18.0), max(0.0, cur_pt[1] - 18.0), min(1000.0, cur_pt[0] + 18.0), min(1000.0, cur_pt[1] + 18.0)),
                            source="local_tracker",
                            match_count=1,
                            corroborated=True,
                        )
                        if step.click_after:
                            ok_click, blocked_v = await self._execute_click(
                                f"watch_tracked:{cyc}", final_res, eff_region, color="green",
                            )
                            if not ok_click:
                                rp = blocked_v.to_review_prompt() if blocked_v else None
                                return ActorRunResult(
                                    ok=False, status="blocked_safety", steps=outcomes,
                                    total_ms=round(monotonic_ms() - t_start, 2),
                                    clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                    review_prompt=rp,
                                )
                            clicks += 1
                        cycle_reports.append({
                            "cycle": cyc,
                            **burst_meta,
                            "final_point": list(cur_pt),
                            "live_frames": live_frames,
                            "live_fps": live_fps,
                            "follow_moves": follow_moves,
                            "clicked": step.click_after,
                        })
                        if cyc < cycles_req:
                            # Park pointer just outside the watch band to clear CSS :hover effects before next cycle
                            ux, uy = self._norm_to_screen((max(10.0, wb[0]), max(10.0, wb[1] - 40.0)), eff_region)
                            self.takeover.note_agent_move(ux, uy)
                            await self.client.move_abs(ux, uy)
                            await asyncio.sleep(1.05)

                    complete = len(cycle_reports) == cycles_req
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok" if complete else "not_found",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={
                            "cycles_requested": cycles_req,
                            "cycles_completed": len(cycle_reports),
                            "cycles": cycle_reports,
                        },
                    ))
                    if not complete:
                        return ActorRunResult(
                            ok=False, status="aborted" if self._check_external_abort() else "escalate_planner",
                            steps=outcomes, total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                        )

                elif step.kind == "track_object":
                    from .tracking import LocalMotionTracker

                    if self.overlay is not None:
                        await self.overlay.status("working", f"Tracking motion: {step.target}")
                    ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                    async with ctx:
                        if eff_region is not None:
                            rx, ry, rw, rh = eff_region
                            f0 = await self.client.capture_region(self._next_frame_id(), 1, rx, ry, rw, rh, quality=78)
                        else:
                            f0 = await self.client.capture(self._next_frame_id(), 1, scale=0.5, quality=78, overlay_cursor=False)
                        j0 = self._apply_privacy_mask(f0.jpeg_bytes, eff_region)
                        results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                            j0, [step.target], http, region=eff_region, zoom_refine=step.zoom_refine,
                        )
                        ocr_hits += dh_ocr
                        vlm_calls += dh_vlm
                        kv_hits += dh_kv
                        t_res = results[0]
                        if t_res is None or t_res.status != "found" or t_res.point is None:
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="not_found",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={"target": step.target},
                            ))
                            return ActorRunResult(
                                ok=False, status="escalate_planner", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                            )
                        start_pt = t_res.point
                        cur_pt = start_pt
                        frames_tracked = 1
                        saw_motion = False
                        still_since: float | None = None
                        t_track0 = monotonic_ms()
                        max_ms = max(400.0, float(step.track_timeout_ms))
                        settle_ms = max(150.0, float(step.settle_ms if step.settle_ms is not None else 650.0))
                        try:
                            tracker = LocalMotionTracker(j0, start_pt[0], start_pt[1])
                        except Exception:
                            tracker = None
                        if tracker is not None:
                            while (monotonic_ms() - t_track0) < max_ms:
                                if self._check_external_abort():
                                    break
                                if eff_region is not None:
                                    rx, ry, rw, rh = eff_region
                                    fi = await self.client.capture_region(self._next_frame_id(), 1, rx, ry, rw, rh, quality=65)
                                else:
                                    fi = await self.client.capture(self._next_frame_id(), 1, scale=0.5, quality=65, overlay_cursor=False)
                                frames_tracked += 1
                                try:
                                    new_pt, moved_px, _sc = tracker.update(fi.jpeg_bytes)
                                except Exception:
                                    break
                                cur_pt = new_pt
                                total_disp = abs(cur_pt[0] - start_pt[0]) + abs(cur_pt[1] - start_pt[1])
                                band_active = tracker.last_roi_motion >= 0.12
                                if moved_px >= 2.2 or total_disp >= 16.0:
                                    saw_motion = True
                                    still_since = None
                                elif saw_motion:
                                    if band_active:
                                        still_since = None
                                    else:
                                        now_ms = monotonic_ms()
                                        if still_since is None:
                                            still_since = now_ms
                                        elif (now_ms - still_since) >= settle_ms:
                                            break
                                await asyncio.sleep(0.001)

                    track_elapsed_ms = max(1.0, monotonic_ms() - t_track0)
                    final_res = PointingResult(
                        status="found",
                        point=cur_pt,
                        bbox=(max(0.0, cur_pt[0] - 18.0), max(0.0, cur_pt[1] - 18.0), min(1000.0, cur_pt[0] + 18.0), min(1000.0, cur_pt[1] + 18.0)),
                        source="local_tracker",
                        match_count=1,
                        corroborated=True,
                    )
                    if step.click_after:
                        ok_click, blocked_v = await self._execute_click(
                            f"tracked:{step.target}", final_res, eff_region, color="green",
                        )
                        if not ok_click:
                            rp = blocked_v.to_review_prompt() if blocked_v else None
                            return ActorRunResult(
                                ok=False, status="blocked_safety", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                                review_prompt=rp,
                            )
                        clicks += 1
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={
                            "start_point": list(start_pt),
                            "final_point": list(cur_pt),
                            "frames_tracked": frames_tracked,
                            "fps": round(frames_tracked / (track_elapsed_ms / 1000.0), 1),
                            "saw_motion": saw_motion,
                            "clicked": step.click_after,
                        },
                    ))

                elif step.kind == "scroll":
                    if step.target:
                        jpeg = await self._capture_masked(region=eff_region)
                        results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                            jpeg, [step.target], http, region=eff_region, zoom_refine=step.zoom_refine,
                        )
                        ocr_hits += dh_ocr
                        vlm_calls += dh_vlm
                        kv_hits += dh_kv
                        res = results[0]
                        if res is not None and res.status == "found" and res.point is not None:
                            sx, sy = self._norm_to_screen(res.point, eff_region)
                            self.takeover.note_agent_move(sx, sy)
                            await self.client.move_abs(sx, sy)
                            if self.overlay is not None:
                                await self.overlay.cursor(sx, sy)
                    await self.client.scroll(step.scroll_dx, step.scroll_dy)
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"dx": step.scroll_dx, "dy": step.scroll_dy},
                    ))

                elif step.kind == "wait_settle":
                    if self.overlay is not None:
                        await self.overlay.status("working", "Waiting for UI settle (CAP_DIFF)")
                    ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                    async with ctx:
                        sr: SettleResult = await wait_for_settle(
                            self.client,
                            frame_id_fn=self._next_frame_id,
                            prev_hash=self._last_hash,
                        )
                    if sr.saw_change and self.overlay is not None:
                        await self.overlay.clear_boxes()
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"settled": sr.settled, "polls": sr.polls, "diff_bytes": sr.diff_bytes_last},
                    ))

                elif step.kind == "annotate":
                    if self.overlay is not None and step.card_rect is not None:
                        await self.overlay.card(*step.card_rect, step.text)
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"text": step.text},
                    ))

                elif step.kind == "key":
                    verdict = self.safety.inspect(target_label=step.target, action_type="key")
                    allowed, final_v = await self.safety.gate(verdict, overlay=self.overlay, abort_event=self._abort_event)
                    if not allowed:
                        rp = final_v.to_review_prompt()
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="blocked_safety",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"reason": final_v.reason, "review_prompt": rp},
                        ))
                        return ActorRunResult(
                            ok=False, status="blocked_safety", steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            review_prompt=rp,
                            privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                        )
                    try:
                        await self.client.key(step.key_code, True)
                        await asyncio.sleep(0.002)
                    finally:
                        await self.client.key(step.key_code, False)
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"key_code": step.key_code},
                    ))

            if self.overlay is not None:
                await self.overlay.status("done", f"Completed {len(steps)} steps ({clicks} clicks)")
            any_verified = any(
                bool(o.detail.get("effect_verified")) or o.verification_status == "verified"
                for o in outcomes
            )
            all_verified = bool(outcomes) and any_verified and not effect_warnings and all(
                o.detail.get("effect_verified") is not False and o.verification_status != "unknown"
                for o in outcomes
            )
            v_status = "verified" if all_verified else ("unknown" if any(o.detail.get("verification_status") == "unknown" for o in outcomes) else "completed_unverified")
            return ActorRunResult(
                ok=True, status="completed", steps=outcomes,
                total_ms=round(monotonic_ms() - t_start, 2),
                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                privacy_masked_rects=self._privacy_masked_total, effect_warnings=effect_warnings,
                verified=all_verified,
                verification_status=v_status,
            )
        finally:
            if own_http:
                await http.aclose()
