"""Unit tests for Phase 5: Interactive Multi-Seat PiP Cockpit (CAP_DIFF streaming, click-in takeover, Baton Pass, trace export)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest

from seatbox.pip_cockpit import (
    MIDNIGHT_TEAL_CSS,
    PipCockpitController,
    PipSeatState,
    gtk_key_to_evdev,
    map_viewport_point,
)


@dataclass
class _FakeFrame:
    jpeg_bytes: bytes
    frame_hash: str
    width: int = 1920
    height: int = 1080


class _FakeSeatClient:
    def __init__(self, frames: list[_FakeFrame]) -> None:
        self.width = 1920
        self.height = 1080
        self._frames = list(frames)
        self.events: list[tuple[Any, ...]] = []

    async def capture(self, frame_id: int, gen: int, **kwargs: Any) -> _FakeFrame:
        return self._frames.pop(0)

    async def capture_diff(self, frame_id: int, gen: int, prev_hash: str = "", **kwargs: Any) -> _FakeFrame:
        f = self._frames.pop(0)
        if f.frame_hash == prev_hash:
            return _FakeFrame(jpeg_bytes=b"", frame_hash=prev_hash)
        return f

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append(("move", x, y))

    async def button(self, code: int, pressed: bool) -> None:
        self.events.append(("button", code, pressed))

    async def scroll(self, dx: float, dy: float) -> None:
        self.events.append(("scroll", dx, dy))

    async def key(self, code: int, pressed: bool) -> None:
        self.events.append(("key", code, pressed))


class _FakeBaton:
    def __init__(self) -> None:
        self.holds: list[tuple[str, str]] = []
        self.resumes: list[str] = []

    async def request_human(self, reason: str, note: str = "") -> dict[str, Any]:
        self.holds.append((reason, note))
        return {"ok": True, "state": "HUMAN_HOLD", "reason": reason}

    def resume_agent(self, observation_id: str) -> dict[str, Any]:
        self.resumes.append(observation_id)
        return {"ok": True, "state": "ACTIVE_AGENT", "observation_id": observation_id}


def test_viewport_mapping_and_key_translation() -> None:
    assert map_viewport_point(0, 0, 640, 360, 1920, 1080) == (0, 0)
    assert map_viewport_point(320, 180, 640, 360, 1920, 1080) == (960, 540)
    assert map_viewport_point(999, 999, 640, 360, 1920, 1080) == (1919, 1079)
    assert gtk_key_to_evdev("Return") is not None
    assert gtk_key_to_evdev("a", "a") is not None
    assert "#0A1317" in MIDNIGHT_TEAL_CSS and "#3EC6B8" in MIDNIGHT_TEAL_CSS


@pytest.mark.asyncio
async def test_pip_cockpit_cap_diff_skip_and_baton_takeover_forwarding() -> None:
    c1 = _FakeSeatClient([
        _FakeFrame(b"JPEG_1", "hash_a"),
        _FakeFrame(b"JPEG_1", "hash_a"),  # unchanged -> skipped by CAP_DIFF
        _FakeFrame(b"JPEG_2", "hash_b"),  # changed -> drawn
    ])
    b1 = _FakeBaton()
    c2 = _FakeSeatClient([_FakeFrame(b"JPEG_S2", "hash_s2")])

    ctrl = PipCockpitController([
        PipSeatState(seat_id="seat-1", wayland_display="wayland-10", client=c1, baton=b1),
        PipSeatState(seat_id="seat-2", wayland_display="wayland-11", client=c2),
    ])

    # Frame 1 draws; Frame 2 skips (0 B idle); Frame 3 draws
    assert await ctrl.poll_seat_frame(frame_id=1) == b"JPEG_1"
    assert await ctrl.poll_seat_frame(frame_id=2) is None
    assert await ctrl.poll_seat_frame(frame_id=3) == b"JPEG_2"
    assert ctrl.seats["seat-1"].drawn_frames == 2
    assert ctrl.seats["seat-1"].skipped_idle_frames == 1

    # While agent is active (no human_hold), PiP clicks/keys MUST NOT forward into the seat
    assert await ctrl.forward_pointer_button(1, True, 320, 180, 640, 360) is False
    assert await ctrl.forward_key("Return", True) is False
    assert c1.events == []

    # Take Over triggers Baton Hold and enables click/scroll/key forwarding
    res_take = await ctrl.take_over("seat-1")
    assert res_take["ok"] is True
    assert ctrl.seats["seat-1"].human_hold is True
    assert b1.holds == [("approval", "pip_cockpit_takeover")]

    assert await ctrl.forward_pointer_button(1, True, 320, 180, 640, 360) is True
    assert await ctrl.forward_pointer_button(1, False, 320, 180, 640, 360) is True
    assert await ctrl.forward_scroll(0.0, 3.0) is True
    assert await ctrl.forward_key("Return", True) is True
    assert ("move", 960, 540) in c1.events
    assert ("button", 272, True) in c1.events
    assert ("button", 272, False) in c1.events
    assert ("scroll", 0.0, 3.0) in c1.events

    # Hand Back passes latest observation_id to BatonController and disables forwarding
    res_back = await ctrl.hand_back("seat-1")
    assert res_back["ok"] is True
    assert ctrl.seats["seat-1"].human_hold is False
    assert len(b1.resumes) == 1 and b1.resumes[0].startswith("pip_seat-1_")
    assert await ctrl.forward_key("Return", True) is False

    # Multi-seat tab switching works cleanly
    assert ctrl.select_seat("seat-2") is not None
    assert await ctrl.poll_seat_frame(frame_id=1) == b"JPEG_S2"

    # Trace exports valid JSON & Markdown
    exported = json.loads(ctrl.export_trace_json())
    assert len(exported) >= 2
    assert "Human takeover active" in ctrl.export_trace_markdown()
