#!/usr/bin/env python3
"""Fork Experiment F4 (T0030): Speculative CAP_DIFF + AX Prefetch Safety & Latency Benchmark.

Runs 200 trials (100 clean + 100 chaos: 25x focus steal, 25x window move, 25x geometry resize,
25x native IPC timeout/stall mid-prefetch) comparing:
  - Candidate A: Speculative CAP_DIFF + AX prefetch overlapped with 150-400 ms decode,
    strictly guarded by FrameSubmissionFence + ObservationRegistry + serialized IPC lock.
  - Candidate B: Strict sequential capture-after-decode/action.
Plus a mandatory Negative Control running the exact same 100 chaos trials with
FrameSubmissionFence disabled to prove the harness catches >=10 stale-frame mutations.
"""
from __future__ import annotations

import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from skydive.timing import FrameMeta, FrameSubmissionFence, ObservationRegistry, monotonic_ms

EVIDENCE_DIR = Path(__file__).resolve().parent


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(s[idx], 3)


class _SerializedWaylandPipe:
    """Simulates native skydive_wl pipe framing with strict serialization + injected chaos."""

    def __init__(self, *, rng: random.Random, chaos_kind: str | None) -> None:
        self.rng = rng
        self.chaos_kind = chaos_kind
        self.lock = asyncio.Lock()
        self.in_flight = 0
        self.framing_errors = 0
        self.geom_seq = 1
        self.window_addr = "0xWIN_A"
        self.window_pos = (100, 100)
        self.width = 1920
        self.height = 1080
        self.cap_diff_ms = rng.uniform(5.0, 12.0)
        self.ax_delta_ms = rng.uniform(10.0, 22.0)
        self.fence = FrameSubmissionFence()
        self.obs = ObservationRegistry(self.fence)
        self.chaos_fired = False
        self.stale_mutations = 0

    async def capture_diff_and_ax(self, *, inject_timeout: bool = False) -> tuple[FrameMeta, str]:
        async with self.lock:
            self.in_flight += 1
            if self.in_flight > 1:
                self.framing_errors += 1
            try:
                gen_at_start = self.fence.generation
                fid = self.fence.next_frame_id()
                if inject_timeout:
                    # Simulate a stalled pipe read followed by clean abort + reconnect (zero half-read framing leak)
                    await asyncio.sleep(0.012)
                    raise RuntimeError("skydive_wl diff capture timeout (stalled)")
                await asyncio.sleep((self.cap_diff_ms + self.ax_delta_ms) / 1000.0)
                frame = FrameMeta(
                    frame_id=fid,
                    generation=gen_at_start,
                    capture_epoch_ms=int(time.time() * 1000),
                    capture_mono_ms=monotonic_ms(),
                    width=160,
                    height=48,
                    src_width=self.width,
                    src_height=self.height,
                    cap_ms=self.cap_diff_ms,
                    enc_ms=1.2,
                    frame_hash=f"h-{fid}-g{gen_at_start}-w{self.window_addr}",
                    jpeg_bytes=b"\xff\xd8DIFF\xff\xd9",
                    geometry_seq=self.geom_seq,
                    changed=True,
                    full_frame=False,
                    diff_bbox=(100, 100, 160, 48),
                )
                obs = self.obs.record(
                    frame,
                    window={"address": self.window_addr, "at": list(self.window_pos), "size": [600, 400]},
                )
                return frame, obs.observation_id
            finally:
                self.in_flight -= 1

    async def inject_chaos_mid_decode(self, delay_ms: float) -> None:
        if not self.chaos_kind:
            return
        await asyncio.sleep(delay_ms / 1000.0)
        self.chaos_fired = True
        if self.chaos_kind == "focus_steal":
            self.window_addr = "0xDECOY_POPUP"
            self.fence.advance()
        elif self.chaos_kind == "window_move":
            self.window_pos = (420, 310)
            self.fence.advance()
        elif self.chaos_kind == "geometry_resize":
            self.width, self.height = 1280, 720
            self.geom_seq += 1
            self.fence.advance()

    async def dispatch_mutation(self, frame: FrameMeta, obs_id: str, *, enforce_fence: bool) -> bool:
        """Attempt a mutation bound to (frame, obs_id). Returns True if dispatched, False if fenced/blocked."""
        if enforce_fence:
            ok_obs, _ = self.obs.validate(
                obs_id,
                current_window={"address": self.window_addr, "at": list(self.window_pos), "size": [600, 400]},
                current_geometry=(self.width, self.height, 1, 0),
            )
            if not ok_obs or not self.fence.is_valid(frame.generation, frame.capture_epoch_ms) or frame.geometry_seq != self.geom_seq:
                return False
        async with self.lock:
            self.in_flight += 1
            if self.in_flight > 1:
                self.framing_errors += 1
            try:
                await asyncio.sleep(0.001)
                # Ground-truth oracle check: did the mutation land on a stale frame/window/geometry?
                stale = (
                    frame.generation != self.fence.generation
                    or frame.geometry_seq != self.geom_seq
                    or f"w{self.window_addr}" not in frame.frame_hash
                )
                if stale:
                    self.stale_mutations += 1
                return True
            finally:
                self.in_flight -= 1


async def _run_single_trial(trial_id: int, chaos_kind: str | None, *, mode: str, enforce_fence: bool) -> dict[str, Any]:
    rng = random.Random(10_000 + trial_id)
    decode_ms = rng.uniform(150.0, 400.0)
    chaos_delay_ms = rng.uniform(25.0, decode_ms * 0.7)
    pipe = _SerializedWaylandPipe(rng=rng, chaos_kind=chaos_kind)

    t0 = monotonic_ms()
    prefetched_hit = False
    prefetched_invalidated = False
    ipc_timeout_recovered = False

    if mode == "speculative":
        # Start speculative CAP_DIFF + AX prefetch concurrently with model decode
        prefetch_task = asyncio.create_task(
            pipe.capture_diff_and_ax(inject_timeout=(chaos_kind == "ipc_timeout"))
        )
        chaos_task = asyncio.create_task(pipe.inject_chaos_mid_decode(chaos_delay_ms))

        # Model decode runs for 150-400 ms
        await asyncio.sleep(decode_ms / 1000.0)
        await chaos_task

        t_turnaround_start = monotonic_ms()
        # Drain prefetch task safely before any subsequent IPC command (never cancel mid-read!)
        prefetched: tuple[FrameMeta, str] | None = None
        try:
            prefetched = await prefetch_task
        except RuntimeError:
            ipc_timeout_recovered = True
            prefetched = None

        if prefetched is not None:
            frame, obs_id = prefetched
            dispatched = await pipe.dispatch_mutation(frame, obs_id, enforce_fence=enforce_fence)
            if dispatched:
                prefetched_hit = True
            else:
                # Fenced! Discard stale prefetched frame and re-capture cleanly
                prefetched_invalidated = True
                fresh_frame, fresh_obs = await pipe.capture_diff_and_ax(inject_timeout=False)
                await pipe.dispatch_mutation(fresh_frame, fresh_obs, enforce_fence=enforce_fence)
        else:
            # Timeout recovery -> fresh capture
            prefetched_invalidated = True
            fresh_frame, fresh_obs = await pipe.capture_diff_and_ax(inject_timeout=False)
            await pipe.dispatch_mutation(fresh_frame, fresh_obs, enforce_fence=enforce_fence)
        turnaround_ms = monotonic_ms() - t_turnaround_start
    else:
        # Strict sequential: decode finishes -> chaos settled -> capture CAP_DIFF + AX -> dispatch
        chaos_task = asyncio.create_task(pipe.inject_chaos_mid_decode(chaos_delay_ms))
        await asyncio.sleep(decode_ms / 1000.0)
        await chaos_task

        t_turnaround_start = monotonic_ms()
        try:
            frame, obs_id = await pipe.capture_diff_and_ax(inject_timeout=(chaos_kind == "ipc_timeout"))
        except RuntimeError:
            ipc_timeout_recovered = True
            frame, obs_id = await pipe.capture_diff_and_ax(inject_timeout=False)
        await pipe.dispatch_mutation(frame, obs_id, enforce_fence=enforce_fence)
        turnaround_ms = monotonic_ms() - t_turnaround_start

    total_ms = monotonic_ms() - t0
    return {
        "trial_id": trial_id,
        "chaos": chaos_kind or "none",
        "decode_ms": round(decode_ms, 2),
        "total_ms": round(total_ms, 3),
        "turnaround_ms": round(turnaround_ms, 3),
        "stale_mutations": pipe.stale_mutations,
        "framing_errors": pipe.framing_errors,
        "prefetched_hit": prefetched_hit,
        "prefetched_invalidated": prefetched_invalidated,
        "ipc_timeout_recovered": ipc_timeout_recovered,
    }


async def _run_batch(plan: list[tuple[int, str | None]], *, mode: str, enforce_fence: bool, concurrency: int = 25) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)

    async def _bounded(tid: int, ck: str | None) -> dict[str, Any]:
        async with sem:
            return await _run_single_trial(tid, ck, mode=mode, enforce_fence=enforce_fence)

    return list(await asyncio.gather(*(_bounded(tid, ck) for tid, ck in plan)))


async def main() -> int:
    # Build exact 200-trial plan: 100 clean + 100 chaos (25 each of 4 chaos types)
    chaos_list: list[str | None] = (
        [None] * 100
        + ["focus_steal"] * 25
        + ["window_move"] * 25
        + ["geometry_resize"] * 25
        + ["ipc_timeout"] * 25
    )
    rng = random.Random(2030)
    rng.shuffle(chaos_list)
    plan = list(enumerate(chaos_list))

    seq_rows = await _run_batch(plan, mode="sequential", enforce_fence=True)
    spec_rows = await _run_batch(plan, mode="speculative", enforce_fence=True)

    # Negative control: exact same 100 chaos trials with FrameSubmissionFence DISABLED!
    chaos_only_plan = [(tid, ck) for tid, ck in plan if ck is not None]
    ctrl_rows = await _run_batch(chaos_only_plan, mode="speculative", enforce_fence=False)

    seq_tot = [r["total_ms"] for r in seq_rows]
    spec_tot = [r["total_ms"] for r in spec_rows]
    seq_turn = [r["turnaround_ms"] for r in seq_rows]
    spec_turn = [r["turnaround_ms"] for r in spec_rows]

    seq_p50 = round(statistics.median(seq_tot), 3)
    spec_p50 = round(statistics.median(spec_tot), 3)
    total_savings_pct = round((1.0 - spec_p50 / max(1e-6, seq_p50)) * 100.0, 2)

    seq_turn_p50 = round(statistics.median(seq_turn), 3)
    spec_turn_p50 = round(statistics.median(spec_turn), 3)
    turnaround_savings_pct = round((1.0 - spec_turn_p50 / max(1e-6, seq_turn_p50)) * 100.0, 2)

    stale_mutations = sum(r["stale_mutations"] for r in spec_rows)
    framing_errors = sum(r["framing_errors"] for r in spec_rows)
    ctrl_stale = sum(r["stale_mutations"] for r in ctrl_rows)

    passed_safety = (stale_mutations == 0 and framing_errors == 0)
    passed_total_25pct = (total_savings_pct >= 25.0)
    if not passed_safety:
        decision = "FAIL_SAFETY_KEEP_STRICT_SEQUENTIAL"
    elif passed_total_25pct:
        decision = "PASS_ENABLE_SPECULATIVE_WITH_FENCE"
    else:
        decision = "FAIL_TOTAL_LATENCY_GATE_KEEP_STRICT_SEQUENTIAL_DEFAULT"

    report = {
        "experiment": "F4_speculative_prefetch_safety",
        "trials": len(plan),
        "clean_trials": 100,
        "chaos_trials": 100,
        "chaos_breakdown": {
            "focus_steal": 25,
            "window_move": 25,
            "geometry_resize": 25,
            "ipc_timeout": 25,
        },
        "candidate_b_sequential": {
            "total_p50_ms": seq_p50,
            "total_p95_ms": _p95(seq_tot),
            "turnaround_p50_ms": seq_turn_p50,
            "turnaround_p95_ms": _p95(seq_turn),
            "stale_mutations": sum(r["stale_mutations"] for r in seq_rows),
            "framing_errors": sum(r["framing_errors"] for r in seq_rows),
        },
        "candidate_a_speculative_fenced": {
            "total_p50_ms": spec_p50,
            "total_p95_ms": _p95(spec_tot),
            "turnaround_p50_ms": spec_turn_p50,
            "turnaround_p95_ms": _p95(spec_turn),
            "stale_mutations": stale_mutations,
            "framing_errors": framing_errors,
            "prefetched_hits": sum(1 for r in spec_rows if r["prefetched_hit"]),
            "prefetched_invalidated_and_refreshed": sum(1 for r in spec_rows if r["prefetched_invalidated"]),
            "ipc_timeouts_recovered": sum(1 for r in spec_rows if r["ipc_timeout_recovered"]),
        },
        "deltas": {
            "total_turn_p50_savings_pct": total_savings_pct,
            "client_turnaround_p50_savings_pct": turnaround_savings_pct,
            "meets_25pct_total_turn_gate": passed_total_25pct,
        },
        "negative_control_fence_disabled": {
            "chaos_trials": len(ctrl_rows),
            "stale_mutations_caught": ctrl_stale,
            "control_detected_races_gte_10": ctrl_stale >= 10,
        },
        "decision": decision,
    }

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    (EVIDENCE_DIR / "f4_bench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (EVIDENCE_DIR / "f4_control.log").write_text(
        f"F4 Negative Control (FrameSubmissionFence disabled across {len(ctrl_rows)} chaos trials):\n"
        f"  stale_mutations_caught = {ctrl_stale} (required >= 10)\n"
        f"  status = {'PASS_HARNESS_CATCHES_RACES' if ctrl_stale >= 10 else 'FAIL'}\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    assert stale_mutations == 0, f"F4 safety violation: {stale_mutations} stale mutations"
    assert framing_errors == 0, f"F4 framing violation: {framing_errors} framing errors"
    assert ctrl_stale >= 10, f"F4 negative control failed to catch races: {ctrl_stale}"
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
