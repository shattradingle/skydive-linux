"""Human-input conflict guard (Seatbox DesktopInput.InputGuard + HeldInputRelease)
and ClickPacing review gate.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from .timing import monotonic_ms

_log = logging.getLogger(__name__)


class UserInputConflict(RuntimeError):
    """Raised when human mouse/keyboard activity conflicts with an in-flight AI action."""


@dataclass
class QuietPeriods:
    pointer_ms: float = 450.0
    click_ms: float = 600.0
    keyboard_ms: float = 600.0
    drift_px: int = 18


@dataclass
class InputGuard:
    """Tracks synthetic pointer/key state and detects human takeover mid-action.

    - Records every synthetic button/key currently held so `release_all()` never leaves
      stuck modifier keys or mouse buttons on cancel/conflict.
    - Compares actual OS cursor position against expected synthetic cursor position
      before sensitive actions; if drifted beyond `drift_px`, marks a human conflict
      and enforces quiet period before resuming.
    """

    quiet: QuietPeriods = field(default_factory=QuietPeriods)
    expected_cursor: tuple[int, int] | None = None
    expected_window_addr: str | None = None
    held_buttons: set[str] = field(default_factory=set)
    held_keys: set[int] = field(default_factory=set)
    held_mods: int = 0
    last_human_event_ms: float = 0.0
    takeover_active: bool = False
    takeover_source: str = ""
    last_resumed_observation_id: str = ""
    enabled: bool = True

    def capabilities(
        self,
        *,
        hypr_available: bool = False,
        event_socket_available: bool = False,
        keyboard_signal: bool = False,
    ) -> dict[str, bool]:
        """Honestly report which human-takeover signals are active on this desktop."""
        return {
            "pointer_drift": bool(self.enabled and hypr_available),
            "focus_watch": bool(self.enabled and (hypr_available or event_socket_available)),
            "event_socket": bool(event_socket_available),
            "keyboard_signal": bool(self.enabled and keyboard_signal),
            "isolated_seat_recommended": not bool(keyboard_signal),
        }

    def mark_synthetic_cursor(self, x: int, y: int) -> None:
        self.expected_cursor = (int(x), int(y))

    def mark_synthetic_window(self, window_addr: str | None) -> None:
        self.expected_window_addr = str(window_addr) if window_addr else None

    def mark_human_activity(self, source: str = "pointer") -> None:
        self.last_human_event_ms = monotonic_ms()
        if source in ("keyboard", "focus"):
            self.takeover_active = True
            self.takeover_source = source

    def observe_hypr_event(self, event_name: str, event_data: str = "") -> bool:
        """Process a Hyprland socket2 event; returns True if it signals external human focus/workspace takeover."""
        if not self.enabled:
            return False
        ev = (event_name or "").strip().lower()
        if ev == "activewindowv2":
            addr = event_data.strip()
            if addr and not addr.startswith("0x"):
                addr = f"0x{addr}"
            if self.expected_window_addr and addr and addr.lower() != self.expected_window_addr.lower():
                self.mark_human_activity("focus")
                return True
        elif ev in ("workspace", "workspacev2", "focusedmon"):
            self.mark_human_activity("focus")
            return True
        return False

    def check_focus_integrity(self, actual_window_addr: str | None) -> bool:
        """Returns True if active window changed unexpectedly away from expected synthetic window."""
        if not self.enabled or not self.expected_window_addr or actual_window_addr is None:
            return False
        actual = str(actual_window_addr).strip()
        if actual.lower() != self.expected_window_addr.lower():
            self.mark_human_activity("focus")
            return True
        return False

    def check_cursor_drift(self, actual_pos: tuple[int, int] | None) -> bool:
        """Returns True if human moved the cursor away from expected synthetic position."""
        if not self.enabled or actual_pos is None or self.expected_cursor is None:
            return False
        dx = abs(actual_pos[0] - self.expected_cursor[0])
        dy = abs(actual_pos[1] - self.expected_cursor[1])
        if dx > self.quiet.drift_px or dy > self.quiet.drift_px:
            self.mark_human_activity("pointer")
            self.takeover_active = True
            self.takeover_source = "pointer"
            return True
        return False

    def resume_after_takeover(
        self,
        actual_pos: tuple[int, int] | None,
        observation_id: str,
        *,
        actual_window_addr: str | None = None,
    ) -> None:
        """Explicitly resume control against a fresh observation and synchronized cursor/window."""
        if not observation_id:
            raise ValueError("resume_after_takeover requires a fresh observation_id")
        self.takeover_active = False
        self.takeover_source = ""
        self.last_human_event_ms = 0.0
        self.last_resumed_observation_id = observation_id
        if actual_pos is not None:
            self.expected_cursor = (int(actual_pos[0]), int(actual_pos[1]))
        if actual_window_addr is not None:
            self.expected_window_addr = str(actual_window_addr) or None

    def is_in_quiet_period(self, kind: str = "pointer") -> bool:
        if not self.enabled or self.last_human_event_ms <= 0:
            return False
        window = {
            "pointer": self.quiet.pointer_ms,
            "click": self.quiet.click_ms,
            "keyboard": self.quiet.keyboard_ms,
        }.get(kind, self.quiet.pointer_ms)
        return (monotonic_ms() - self.last_human_event_ms) < window

    def check_or_raise(
        self,
        actual_pos: tuple[int, int] | None,
        kind: str = "pointer",
        *,
        actual_window_addr: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        if self.takeover_active:
            src = f" ({self.takeover_source})" if self.takeover_source else ""
            raise UserInputConflict(f"Human takeover active{src}; explicit resume with fresh observation required")
        if self.check_focus_integrity(actual_window_addr):
            raise UserInputConflict("External focus change detected; yielding control")
        if self.check_cursor_drift(actual_pos):
            raise UserInputConflict("Human moved pointer; yielding control")
        if self.is_in_quiet_period(kind):
            raise UserInputConflict(f"Human input quiet period active ({kind})")

    async def release_all(
        self,
        release_btn: Callable[[str], Awaitable[None]],
        release_key: Callable[[int], Awaitable[None]],
        clear_mods: Callable[[], Awaitable[None]],
    ) -> dict[str, int]:
        """Safely release all held synthetic mouse buttons, keys, and modifiers."""
        btns = list(self.held_buttons)
        keys = list(self.held_keys)
        self.held_buttons.clear()
        self.held_keys.clear()
        self.held_mods = 0
        errors = 0
        for b in btns:
            try:
                await release_btn(b)
            except Exception as exc:
                errors += 1
                _log.warning("Failed to release button %s: %s", b, exc)
        for k in keys:
            try:
                await release_key(k)
            except Exception as exc:
                errors += 1
                _log.warning("Failed to release key %s: %s", k, exc)
        try:
            await clear_mods()
        except Exception as exc:
            errors += 1
            _log.warning("Failed to clear modifiers: %s", exc)
        return {"buttons_released": len(btns), "keys_released": len(keys), "errors": errors}


@dataclass
class ClickPacing:
    """Optional pacing/review gate for clicks and drags (.present / .review / .monitor).

    When `mode == "review"`, risky actions pause up to `deadline_ms` and invoke `reviewer`
    (which returns True to allow or False to cancel). In `"monitor"` / `"fast"` mode,
    actions execute immediately without blocking.
    """

    mode: str = "monitor"  # "monitor" | "review"
    deadline_ms: float = 3000.0
    reviewer: Callable[[dict], Awaitable[bool]] | None = None

    async def gate(self, action: dict, *, force: bool = False) -> bool:
        if (not force and self.mode != "review") or self.reviewer is None:
            return True
        try:
            return bool(await asyncio.wait_for(self.reviewer(action), timeout=self.deadline_ms / 1000.0))
        except TimeoutError:
            return False
