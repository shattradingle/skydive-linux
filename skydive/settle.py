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
    timed_out_waiting_for_change: bool = False
    geometry_changed: bool = False
    baseline_hash: str = ""


async def prime_cap_diff_baseline(
    client: Any,
    *,
    frame_id: int,
    generation: int = 1,
    quality: int = 75,
) -> FrameMeta:
    """Prime native CAP_DIFF baseline before an action so the first full frame is never mistaken for an action effect."""
    return await client.capture_diff(
        frame_id=frame_id,
        generation=generation,
        quality=quality,
        prev_hash="",
    )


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
    prime_baseline: bool = False,
) -> SettleResult:
    """Poll native 6 ms CAP_DIFF until UI finishes redrawing and emits `stable_frames` unchanged frames.

    If `require_change=True`, waits up to `change_timeout_ms` for at least one real visual change
    (so fast animations or page transitions register), then waits for `stable_frames` consecutive
    unchanged diffs before returning the settled frame.

    NEVER reports `saw_change=True` on completely static frames after `change_timeout_ms` elapses:
    instead records `saw_change=False, timed_out_waiting_for_change=True` so callers cannot mistake
    a quiet screen for a verified post-action effect.
    """
    t0 = monotonic_ms()
    cur_hash = str(prev_hash or "")
    expected_geom = getattr(client, "geometry_seq", None)
    if prime_baseline and not cur_hash:
        prime_f = await prime_cap_diff_baseline(
            client,
            frame_id=frame_id_fn(),
            generation=generation,
            quality=quality,
        )
        cur_hash = str(getattr(prime_f, "frame_hash", "") or "")
        expected_geom = getattr(prime_f, "geometry_seq", expected_geom)

    baseline_hash = cur_hash
    observed_change = False
    ready_for_quiet = not require_change
    timed_out_change = False
    geometry_changed = False
    quiet_streak = 0
    polls = 0
    last_frame: FrameMeta | None = None
    last_diff_bytes = 0

    while True:
        elapsed = monotonic_ms() - t0
        if elapsed >= settle_timeout_ms:
            return SettleResult(
                settled=False,
                saw_change=observed_change,
                frame=last_frame,
                elapsed_ms=round(elapsed, 2),
                polls=polls,
                diff_bytes_last=last_diff_bytes,
                timed_out_waiting_for_change=timed_out_change or (require_change and not observed_change),
                geometry_changed=geometry_changed,
                baseline_hash=baseline_hash,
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

        frame_geom = getattr(frame, "geometry_seq", None)
        if expected_geom is not None and frame_geom is not None and frame_geom != expected_geom:
            # Rebaseline on full geometry reset rather than falsely treating a resize as verified click effect
            geometry_changed = True
            expected_geom = frame_geom
            cur_hash = str(getattr(frame, "frame_hash", "") or "")
            quiet_streak = 0
            if poll_interval_ms > 0:
                await asyncio.sleep(poll_interval_ms / 1000.0)
            continue

        frame_hash = str(getattr(frame, "frame_hash", "") or "")
        # A real change requires CAP_DIFF changed=True AND (when hashes exist) a hash differing from baseline/prev
        is_first_unprimed_full = (not cur_hash and bool(getattr(frame, "full_frame", False)))
        really_changed = (
            bool(frame.changed)
            and not is_first_unprimed_full
            and (not cur_hash or not frame_hash or frame_hash != cur_hash)
        )
        if is_first_unprimed_full and frame_hash:
            cur_hash = frame_hash
            baseline_hash = frame_hash

        if really_changed:
            observed_change = True
            ready_for_quiet = True
            quiet_streak = 0
            if frame_hash:
                cur_hash = frame_hash
        else:
            if not ready_for_quiet and elapsed >= change_timeout_ms:
                # Screen stayed static through change_timeout_ms: allow settle to exit,
                # but NEVER falsify `saw_change=True`.
                ready_for_quiet = True
                timed_out_change = True
            if ready_for_quiet:
                quiet_streak += 1
                if quiet_streak >= max(1, stable_frames):
                    return SettleResult(
                        settled=True,
                        saw_change=observed_change,
                        frame=last_frame,
                        elapsed_ms=round(monotonic_ms() - t0, 2),
                        polls=polls,
                        diff_bytes_last=last_diff_bytes,
                        timed_out_waiting_for_change=timed_out_change,
                        geometry_changed=geometry_changed,
                        baseline_hash=baseline_hash,
                    )

        if poll_interval_ms > 0:
            await asyncio.sleep(poll_interval_ms / 1000.0)
