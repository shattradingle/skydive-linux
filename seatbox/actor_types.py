"""Core data types and pure normalization helpers for FastActor."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .pointing import PointingResult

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
    layout = (os.environ.get("SEATBOX_KB_LAYOUT") or os.environ.get("XKB_DEFAULT_LAYOUT") or "us").strip().lower()
    primary = layout.split(",", 1)[0].strip()
    return bool(primary and primary != "us")


def default_abort_file() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/seatbox-run-{os.getuid()}")) / "seatbox-abort"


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
