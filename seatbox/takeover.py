"""Physical user takeover detection over Hyprland IPC (<0.5 ms, mouse + touchpad, zero root).

Addresses real-world Wayland takeover failures observed across competing agents:
- DeskDive #259: libinput/evdev misses Wayland touchpads or deadband misses slow deliberate motion.
- DeskDive #253: noisy sensors false-pause on idle when deadband/grace windows aren't tracked.
- DeskDive #370: MCP sessions need configurable intervention policy (`mouse_and_keyboard` | `keyboard_only` | `off`).
"""
from __future__ import annotations
import logging

import math
import time
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger(__name__)


@dataclass
class TakeoverEvent:
    detected: bool
    reason: str = ""
    delta_px: float = 0.0
    cursor_pos: tuple[int, int] | None = None
    expected_pos: tuple[int, int] | None = None


class PhysicalTakeoverGuard:
    """Detects when the human physically grabs the mouse/touchpad outside our injected moves."""

    def __init__(
        self,
        hypr: Any = None,
        *,
        policy: str = "mouse_and_keyboard",  # "mouse_and_keyboard" | "keyboard_only" | "off"
        deadband_px: float = 28.0,
        cumulative_px: float = 42.0,
        grace_ms: float = 120.0,
    ) -> None:
        self.hypr = hypr
        self.policy = policy if policy in ("mouse_and_keyboard", "keyboard_only", "off") else "mouse_and_keyboard"
        self.deadband_px = max(4.0, float(deadband_px))
        self.cumulative_px = max(self.deadband_px, float(cumulative_px))
        self.grace_ms = max(0.0, float(grace_ms))
        self._expected_pos: tuple[int, int] | None = None
        self._last_sample: tuple[int, int] | None = None
        self._last_inject_ts: float = 0.0
        self._accum_drift_px: float = 0.0

    def reset(self) -> None:
        """Capture baseline cursor position at the start of a chunk."""
        self._accum_drift_px = 0.0
        self._last_inject_ts = 0.0
        pos = self._read_cursor()
        self._expected_pos = pos
        self._last_sample = pos

    def note_agent_move(self, x: int, y: int) -> None:
        """Record an agent-injected pointer move so our own motion never triggers takeover."""
        self._expected_pos = (int(x), int(y))
        self._last_sample = (int(x), int(y))
        self._last_inject_ts = time.monotonic()
        self._accum_drift_px = 0.0

    def _read_cursor(self) -> tuple[int, int] | None:
        if self.hypr is None or not getattr(self.hypr, "available", False):
            return None
        try:
            pos = self.hypr.cursor_pos()
            if pos and len(pos) == 2:
                return int(pos[0]), int(pos[1])
        except Exception as exc:
            _log.debug("ignored fallback error in takeover:%d: %s", 69, exc)
            return None
        return None

    def check(self) -> TakeoverEvent:
        """Poll cursor position (<0.5 ms); catches both fast jerks and slow deliberate touchpad drags."""
        if self.policy != "mouse_and_keyboard":
            return TakeoverEvent(detected=False)
        pos = self._read_cursor()
        if pos is None:
            return TakeoverEvent(detected=False)
        if self._expected_pos is None:
            self._expected_pos = pos
            self._last_sample = pos
            return TakeoverEvent(detected=False, cursor_pos=pos)

        # Inside post-injection compositor settle grace window: allow pointer to arrive at expected_pos
        now = time.monotonic()
        dist_from_expected = math.hypot(pos[0] - self._expected_pos[0], pos[1] - self._expected_pos[1])
        if self._last_inject_ts > 0 and (now - self._last_inject_ts) * 1000.0 < self.grace_ms:
            if dist_from_expected <= self.deadband_px * 2.5:
                self._last_sample = pos
                return TakeoverEvent(detected=False, cursor_pos=pos, expected_pos=self._expected_pos)

        # Accumulate slow deliberate drift (solves DeskDive #259 slow touchpad motion!)
        if self._last_sample is not None:
            step_delta = math.hypot(pos[0] - self._last_sample[0], pos[1] - self._last_sample[1])
            if step_delta >= 3.0:
                self._accum_drift_px += step_delta
        self._last_sample = pos

        if dist_from_expected >= self.deadband_px or self._accum_drift_px >= self.cumulative_px:
            return TakeoverEvent(
                detected=True,
                reason="physical_pointer_takeover",
                delta_px=round(max(dist_from_expected, self._accum_drift_px), 1),
                cursor_pos=pos,
                expected_pos=self._expected_pos,
            )
        return TakeoverEvent(detected=False, delta_px=round(dist_from_expected, 1), cursor_pos=pos, expected_pos=self._expected_pos)
