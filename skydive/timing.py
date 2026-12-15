"""Skydive-style AVASTiming 12-stage latency profiler & FrameSubmissionFence."""
from __future__ import annotations

import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field


def monotonic_ms() -> float:
    return time.perf_counter() * 1000.0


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


class FrameSubmissionFence:
    """Prevents executing actions derived from stale frames (SkydiveFrameSubmissionFence parity).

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


@dataclass
class AVASTiming:
    """12-stage end-to-end latency profiler mirroring Skydive.AVASTiming.Stage."""

    stages: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    input_tokens: int = 0
    output_tokens: int = 0
    actions_executed: int = 0
    started_mono_ms: float = field(default_factory=monotonic_ms)

    def record(self, stage: str, ms: float) -> None:
        if ms >= 0:
            self.stages[stage].append(ms)

    def add_tokens(self, inp: int = 0, out: int = 0) -> None:
        self.input_tokens += inp
        self.output_tokens += out

    def record_action(self) -> None:
        self.actions_executed += 1

    def summary(self) -> dict:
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
