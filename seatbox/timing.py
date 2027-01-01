"""Seatbox-style AVASTiming 12-stage latency profiler, FrameSubmissionFence, and ObservationRegistry."""
from __future__ import annotations

import statistics
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any


def monotonic_s() -> float:
    return time.monotonic()


def monotonic_ms() -> float:
    return time.monotonic() * 1000.0


def epoch_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class FrameMeta:
    frame_id: int
    generation: int
    capture_epoch_ms: int
    capture_mono_ms: float
    width: int
    height: int
    src_width: int
    src_height: int
    cap_ms: float
    enc_ms: float
    frame_hash: str
    jpeg_bytes: bytes
    cursor_x: int = -1
    cursor_y: int = -1
    req_scale: float = 0.6667
    req_quality: int = 75
    output_scale: int = 1
    output_transform: int = 0
    output_name: str = ""
    geometry_seq: int = 1
    observation_id: str = ""
    changed: bool = True
    full_frame: bool = True
    diff_bbox: tuple[int, int, int, int] | None = None
    logical_diff_bbox: tuple[int, int, int, int] | None = None


class FrameSubmissionFence:
    """Rejects actions derived from stale frames.

    Whenever display geometry changes, human input interrupts, or an explicit reset occurs,
    `advance()` bumps `generation` and retires older capture timestamps so in-flight model
    commands referencing older frames are rejected before hitting the OS.
    """

    def __init__(self) -> None:
        self.generation: int = 1
        self.retired_capture_ms: int = 0
        self.latest_frame_id: int = 0

    def advance(self, retire_before_ms: int | None = None) -> int:
        self.generation += 1
        self.retired_capture_ms = retire_before_ms if retire_before_ms is not None else epoch_ms()
        return self.generation

    def is_valid(self, generation: int, capture_epoch_ms: int) -> bool:
        if generation != self.generation:
            return False
        if capture_epoch_ms < self.retired_capture_ms:
            return False
        return True

    def next_frame_id(self) -> int:
        self.latest_frame_id += 1
        return self.latest_frame_id


@dataclass(frozen=True)
class Observation:
    """Opaque observation handle binding capture, geometry, output, window, and AX revision."""

    observation_id: str
    session_id: str
    frame_id: int
    generation: int
    capture_epoch_ms: int
    capture_mono_ms: float
    src_width: int
    src_height: int
    output_scale: int
    output_transform: int
    output_name: str
    window_address: str
    window_class: str
    window_title: str
    window_rect: tuple[int, int, int, int] | None
    ax_revision: int


def _extract_window_rect(win: dict[str, Any] | None) -> tuple[int, int, int, int] | None:
    if not win:
        return None
    at = win.get("at")
    size = win.get("size")
    if isinstance(at, (list, tuple)) and len(at) == 2 and isinstance(size, (list, tuple)) and len(size) == 2:
        return (int(at[0]), int(at[1]), int(size[0]), int(size[1]))
    return None


class ObservationRegistry:
    """Tracks recent observations and validates them before mutations."""

    def __init__(self, fence: FrameSubmissionFence, session_id: str = "", maxlen: int = 128) -> None:
        self.fence = fence
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self._maxlen = max(8, maxlen)
        self._entries: OrderedDict[str, Observation] = OrderedDict()

    def record(
        self,
        frame: FrameMeta,
        *,
        window: dict[str, Any] | None = None,
        ax_revision: int = 0,
    ) -> Observation:
        obs_id = f"obs_{self.session_id}_{frame.generation}_{frame.frame_id}_{uuid.uuid4().hex[:6]}"
        obs = Observation(
            observation_id=obs_id,
            session_id=self.session_id,
            frame_id=frame.frame_id,
            generation=frame.generation,
            capture_epoch_ms=frame.capture_epoch_ms,
            capture_mono_ms=frame.capture_mono_ms,
            src_width=frame.src_width,
            src_height=frame.src_height,
            output_scale=frame.output_scale,
            output_transform=frame.output_transform,
            output_name=frame.output_name,
            window_address=str((window or {}).get("address") or ""),
            window_class=str((window or {}).get("class") or ""),
            window_title=str((window or {}).get("title") or ""),
            window_rect=_extract_window_rect(window),
            ax_revision=ax_revision,
        )
        frame.observation_id = obs_id
        self._entries[obs_id] = obs
        while len(self._entries) > self._maxlen:
            self._entries.popitem(last=False)
        return obs

    def get(self, observation_id: str) -> Observation | None:
        return self._entries.get(observation_id)

    def validate(
        self,
        observation_id: str,
        *,
        current_window: dict[str, Any] | None = None,
        current_geometry: tuple[int, int, int, int] | None = None,
        max_age_ms: float | None = None,
        current_ax_revision: int | None = None,
        require_title: bool = False,
    ) -> tuple[bool, str]:
        obs = self._entries.get(observation_id)
        if obs is None:
            return False, f"unknown_observation:{observation_id}"
        if not self.fence.is_valid(obs.generation, obs.capture_epoch_ms):
            return False, f"stale_observation:generation_{obs.generation}_vs_{self.fence.generation}"
        if max_age_ms is not None and (monotonic_ms() - obs.capture_mono_ms) > max_age_ms:
            return False, "expired_observation"
        if current_geometry is not None:
            cw, ch, cscale, ctrans = current_geometry
            if (obs.src_width, obs.src_height, obs.output_scale, obs.output_transform) != (cw, ch, cscale, ctrans):
                return False, "geometry_changed"
        if current_window is not None:
            cur_addr = str(current_window.get("address") or "")
            if obs.window_address:
                if cur_addr != obs.window_address:
                    return False, f"window_identity_changed:{obs.window_address}->{cur_addr}"
                cur_rect = _extract_window_rect(current_window)
                if obs.window_rect is not None and cur_rect is not None and cur_rect != obs.window_rect:
                    return False, f"window_moved_or_resized:{obs.window_rect}->{cur_rect}"
                if require_title:
                    cur_title = str(current_window.get("title") or "")
                    if cur_title != obs.window_title:
                        return False, f"window_title_changed:{obs.window_title!r}->{cur_title!r}"
            elif cur_addr:
                return False, f"window_appeared_since_observation:{cur_addr}"
        if current_ax_revision is not None and obs.ax_revision != current_ax_revision:
            return False, f"ax_revision_changed:{obs.ax_revision}_vs_{current_ax_revision}"
        return True, ""


@dataclass
class AVASTiming:
    """12-stage end-to-end latency profiler with bounded per-stage history."""

    max_samples: int = 500
    stages: dict[str, deque[float]] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    actions_executed: int = 0
    started_mono_ms: float = field(default_factory=monotonic_ms)

    def __post_init__(self) -> None:
        if not isinstance(self.stages, defaultdict):
            self.stages = defaultdict(lambda: deque(maxlen=self.max_samples), self.stages)

    def record(self, stage: str, ms: float) -> None:
        if ms >= 0:
            self.stages[stage].append(ms)

    def add_tokens(self, inp: int = 0, out: int = 0) -> None:
        self.input_tokens += inp
        self.output_tokens += out

    def record_action(self) -> None:
        self.actions_executed += 1

    def reset(self) -> None:
        self.stages.clear()
        self.input_tokens = 0
        self.output_tokens = 0
        self.actions_executed = 0
        self.started_mono_ms = monotonic_ms()

    def summary(self) -> dict[str, Any]:
        elapsed_s = max(0.001, (monotonic_ms() - self.started_mono_ms) / 1000.0)
        stage_stats = {}
        for k, vals in self.stages.items():
            if not vals:
                continue
            s = sorted(vals)
            p50 = statistics.median(s)
            p95 = s[min(len(s) - 1, int(len(s) * 0.95))]
            stage_stats[k] = {
                "count": len(s),
                "avg_ms": round(sum(s) / len(s), 2),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "min_ms": round(s[0], 2),
                "max_ms": round(s[-1], 2),
            }
        return {
            "elapsed_s": round(elapsed_s, 2),
            "actions_executed": self.actions_executed,
            "actions_per_min": round(self.actions_executed / elapsed_s * 60.0, 1),
            "tokens": {"input": self.input_tokens, "output": self.output_tokens},
            "stages": stage_stats,
        }
