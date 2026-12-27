"""CAP_DIFF settle-triggered capture loop (replaces blind sleeps and heavy video streaming)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from .timing import FrameMeta, monotonic_ms


@dataclass
class SettleResult:
    """Outcome of waiting for UI redraw + quiet frame via native CAP_DIFF."""

    settled: bool
    saw_change: bool
    frame: FrameMeta | None
    elapsed_ms: float
    polls: int
    diff_bytes_last: int


async def wait_for_settle(
    client: Any,
    *,
    frame_id_fn: Any,
    generation: int = 1,
    quality: int = 75,
    prev_hash: str = "",
    require_change: bool = True,
    stable_frames: int = 2,
    change_timeout_ms: float = 1200.0,
    settle_timeout_ms: float = 2500.0,
    poll_interval_ms: float = 12.0,
) -> SettleResult:
    """Poll native 6 ms CAP_DIFF until UI finishes redrawing and emits `stable_frames` unchanged frames.

    If `require_change=True`, waits up to `change_timeout_ms` for at least one non-empty diff
    (so fast animations or page transitions register), then waits for `stable_frames` consecutive
    0-byte unchanged diffs before returning the settled frame.
    """
    t0 = monotonic_ms()
    cur_hash = prev_hash
    saw_change = not require_change
    quiet_streak = 0
    polls = 0
    last_frame: FrameMeta | None = None
    last_diff_bytes = 0

    while True:
        elapsed = monotonic_ms() - t0
        if elapsed >= settle_timeout_ms:
            return SettleResult(
                settled=False,
                saw_change=saw_change,
                frame=last_frame,
                elapsed_ms=round(elapsed, 2),
                polls=polls,
                diff_bytes_last=last_diff_bytes,
            )

        polls += 1
        frame = await client.capture_diff(
            frame_id=frame_id_fn(),
            generation=generation,
            quality=quality,
            prev_hash=cur_hash,
        )
        last_frame = frame
        last_diff_bytes = len(frame.jpeg_bytes)

        if frame.changed:
            saw_change = True
            quiet_streak = 0
            cur_hash = frame.frame_hash
        else:
            if not saw_change and elapsed >= change_timeout_ms:
                # UI never visually changed (e.g. already settled before we polled)
                saw_change = True
            if saw_change:
                quiet_streak += 1
                if quiet_streak >= max(1, stable_frames):
                    return SettleResult(
                        settled=True,
                        saw_change=saw_change,
                        frame=last_frame,
                        elapsed_ms=round(monotonic_ms() - t0, 2),
                        polls=polls,
                        diff_bytes_last=last_diff_bytes,
                    )

        if poll_interval_ms > 0:
            await asyncio.sleep(poll_interval_ms / 1000.0)
