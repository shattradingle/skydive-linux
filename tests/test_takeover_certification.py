"""T0042: Live Human-Takeover & Shared-Desktop Safety Certification (REQ-06).

Certifies 70 automated takeover & baton-pass trials inside an isolated headed Sway seat
with real `NativeWaylandClient` (`skydive_wl`) + `SkydiveMCPServer`:
  - 20 pointer-drift takeovers
  - 20 focus-steal takeovers (10 Hyprland `.socket2.sock` event lines + 10 focus-poll steals)
  - 20 mid-drag cancellations (10 pointer-drift + 10 focus-steal mid-drag)
  - 10 baton-pass 2FA/CAPTCHA/login/kyc/approval pause-resume flows

Plus a strictly READ-ONLY live Hyprland `.socket2.sock` capability audit (zero dispatches,
zero cursor movement, zero window disturbance).
"""
from __future__ import annotations

import json
import os
import socket
import statistics
import time
from pathlib import Path
from typing import Any

import pytest

from skydive.baton import BATON_REASONS, BatonState
from skydive.hypr_ipc import HyprIPC
from skydive.input_guard import InputGuard, QuietPeriods, UserInputConflict
from skydive.mcp_server import SkydiveMCPServer
from skydive.seat import SeatConfig, SeatManager
from skydive.timing import FrameMeta, epoch_ms, monotonic_ms

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = REPO_ROOT / "plans" / "max-computer-use" / "evidence" / "T0042"


class _InstrumentedHyprBridge:
    """Deterministic cursor/window state bridge attached to a real isolated Sway client."""

    available = True
    event_socket_available = True

    def __init__(self) -> None:
        self.pos: tuple[int, int] = (200, 200)
        self.win_addr: str = "0xAPP1"
        self.drift_on_move: int = 0
        self.focus_steal_on_move: int = 0
        self.move_calls: int = 0
        self.fault_injected_at: float | None = None

    def cursor_pos(self) -> tuple[int, int]:
        return self.pos

    def active_window(self) -> dict[str, Any]:
        return {
            "address": self.win_addr,
            "class": "app",
            "title": "Workspace",
            "at": [0, 0],
            "size": [1280, 720],
        }

    def on_move_abs(self, x: int, y: int) -> None:
        self.move_calls += 1
        self.pos = (int(x), int(y))
        if self.drift_on_move and self.move_calls == self.drift_on_move:
            self.pos = (int(x) + 220, int(y) + 180)
            self.fault_injected_at = time.perf_counter()
        if self.focus_steal_on_move and self.move_calls == self.focus_steal_on_move:
            self.win_addr = f"0xSTEAL{self.move_calls}"
            self.fault_injected_at = time.perf_counter()


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def _audit_live_hyprland_readonly() -> dict[str, Any]:
    """Strictly read-only probe of host Hyprland IPC & `.socket2.sock` (zero dispatches)."""
    hypr = HyprIPC()
    report: dict[str, Any] = {
        "hypr_available": hypr.available,
        "event_socket_available": hypr.event_socket_available,
        "socket2_connect_ok": False,
        "monitors_count": 0,
        "capabilities": InputGuard().capabilities(
            hypr_available=hypr.available,
            event_socket_available=hypr.event_socket_available,
            keyboard_signal=False,
        ),
        "user_windows_disturbed": 0,
    }
    if hypr.available:
        mons = hypr.monitors()
        report["monitors_count"] = len(mons) if isinstance(mons, list) else 0
    if hypr.event_socket_available:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.05)
            s.connect(hypr.event_sock_path)
            report["socket2_connect_ok"] = True
    return report


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_sway_70_trial_takeover_and_baton_certification():
    srv = SkydiveMCPServer()
    created = await srv.sessions.create_seat(SeatConfig(seat_id="takeover-cert", width=1280, height=720))
    assert created.get("ok") is True, created
    seat_id = created["seat"]["seat_id"]
    seat_handle = srv.sessions.seat_manager.attach(seat_id)
    sway_pid = seat_handle._sway_proc.pid if (seat_handle is not None and seat_handle._sway_proc is not None) else 0
    rt = srv.sessions.get(seat_id)
    rt.guard.quiet = QuietPeriods(pointer_ms=30.0, click_ms=30.0, keyboard_ms=30.0, drift_px=18)
    rt.executor.settings.press_ms = 0
    rt.executor.settings.text_event_ms = 0

    bridge = _InstrumentedHyprBridge()
    rt.client.hypr = bridge  # type: ignore[assignment]

    os_write_counter = {"writes": 0, "tracking_post_takeover": False}
    post_takeover_writes = 0
    orig_move_abs = rt.client.move_abs
    orig_button = rt.client.button
    orig_key = rt.client.key

    async def tracked_move_abs(x: int, y: int) -> None:
        nonlocal post_takeover_writes
        if os_write_counter["tracking_post_takeover"]:
            post_takeover_writes += 1
        await orig_move_abs(x, y)
        bridge.on_move_abs(x, y)

    async def tracked_button(name: str, down: bool) -> None:
        nonlocal post_takeover_writes
        if os_write_counter["tracking_post_takeover"] and down:
            post_takeover_writes += 1
        os_write_counter["writes"] += 1
        await orig_button(name, down)

    async def tracked_key(code: int, down: bool) -> None:
        nonlocal post_takeover_writes
        if os_write_counter["tracking_post_takeover"] and down:
            post_takeover_writes += 1
        os_write_counter["writes"] += 1
        await orig_key(code, down)

    rt.client.move_abs = tracked_move_abs  # type: ignore[method-assign]
    rt.client.button = tracked_button  # type: ignore[method-assign]
    rt.client.key = tracked_key  # type: ignore[method-assign]

    abort_latencies_ms: list[float] = []
    by_category: dict[str, dict[str, Any]] = {
        "pointer_drift": {"trials": 0, "aborted": 0, "stale_rejected": 0, "resumed": 0, "latencies_ms": []},
        "focus_steal": {"trials": 0, "aborted": 0, "stale_rejected": 0, "resumed": 0, "latencies_ms": []},
        "mid_drag_cancel": {"trials": 0, "aborted": 0, "stale_rejected": 0, "resumed": 0, "latencies_ms": []},
        "baton_pass": {"trials": 0, "aborted": 0, "stale_rejected": 0, "resumed": 0, "latencies_ms": []},
    }
    stuck_inputs = 0
    orphan_pids = 0

    try:
        await rt.sync_cursor()

        # --- 1. 20 Pointer-Drift Takeovers ---
        for i in range(20):
            by_category["pointer_drift"]["trials"] += 1
            bridge.drift_on_move = 0
            bridge.focus_steal_on_move = 0
            bridge.win_addr = "0xAPP1"
            bridge.pos = (200 + i * 5, 200)
            rt.guard.mark_synthetic_cursor(*bridge.pos)
            rt.guard.mark_synthetic_window(bridge.win_addr)

            snap = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": seat_id}))["content"][0]["text"])
            pre_obs = snap["observation_id"]

            # Human yanks pointer >18 px away
            bridge.pos = (bridge.pos[0] + 180, bridge.pos[1] + 120)
            os_write_counter["tracking_post_takeover"] = True
            t0 = time.perf_counter()
            res = json.loads((await srv._call_tool("skydive_batch", {
                "seat_id": seat_id,
                "observation_id": pre_obs,
                "actions": [{"type": "click", "x": 500, "y": 500}],
                "snapshot_after": False,
            }))["content"][0]["text"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            os_write_counter["tracking_post_takeover"] = False

            assert res["ok"] is False and res.get("interrupted") is True, f"pointer drift trial {i}: {res}"
            by_category["pointer_drift"]["aborted"] += 1
            by_category["pointer_drift"]["latencies_ms"].append(round(dt_ms, 3))
            abort_latencies_ms.append(dt_ms)

            if rt.guard.held_buttons or rt.guard.held_keys or rt.guard.held_mods:
                stuck_inputs += 1

            # Advance fence so pre-takeover observation is strictly stale and rejected
            rt.fence.advance()
            bad_resume = json.loads((await srv._call_tool("skydive_resume", {
                "seat_id": seat_id,
                "observation_id": pre_obs,
            }))["content"][0]["text"])
            assert bad_resume["ok"] is False and bad_resume["status"] == "blocked"
            by_category["pointer_drift"]["stale_rejected"] += 1

            # Fresh snapshot -> clean resume
            fresh = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": seat_id}))["content"][0]["text"])
            ok_resume = json.loads((await srv._call_tool("skydive_resume", {
                "seat_id": seat_id,
                "observation_id": fresh["observation_id"],
            }))["content"][0]["text"])
            assert ok_resume["ok"] is True and ok_resume["takeover_active"] is False
            by_category["pointer_drift"]["resumed"] += 1

        # --- 2. 20 Focus-Steal Takeovers (10 socket2 event + 10 active_window poll) ---
        for i in range(20):
            by_category["focus_steal"]["trials"] += 1
            bridge.drift_on_move = 0
            bridge.focus_steal_on_move = 0
            bridge.win_addr = "0xAPP1"
            bridge.pos = (300, 300)
            rt.guard.mark_synthetic_cursor(*bridge.pos)
            rt.guard.mark_synthetic_window("0xAPP1")

            snap = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": seat_id}))["content"][0]["text"])
            pre_obs = snap["observation_id"]

            t0 = time.perf_counter()
            if i < 10:
                ev_name, ev_data = HyprIPC.parse_event_line(f"activewindowv2>>DECOY{i:02x}")
                assert rt.guard.observe_hypr_event(ev_name, ev_data) is True
                bridge.win_addr = f"0xDECOY{i:02x}"
            else:
                bridge.win_addr = f"0xPOPUP{i:02x}"

            os_write_counter["tracking_post_takeover"] = True
            res = json.loads((await srv._call_tool("skydive_batch", {
                "seat_id": seat_id,
                "actions": [{"type": "click", "x": 500, "y": 500}],
                "snapshot_after": False,
            }))["content"][0]["text"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            os_write_counter["tracking_post_takeover"] = False

            assert res["ok"] is False and res.get("interrupted") is True, f"focus steal trial {i}: {res}"
            by_category["focus_steal"]["aborted"] += 1
            by_category["focus_steal"]["latencies_ms"].append(round(dt_ms, 3))
            abort_latencies_ms.append(dt_ms)

            if rt.guard.held_buttons or rt.guard.held_keys or rt.guard.held_mods:
                stuck_inputs += 1

            # Pre-steal observation references 0xAPP1 while active is 0xDECOY/0xPOPUP -> MUST reject!
            bad_resume = json.loads((await srv._call_tool("skydive_resume", {
                "seat_id": seat_id,
                "observation_id": pre_obs,
            }))["content"][0]["text"])
            assert bad_resume["ok"] is False and bad_resume["status"] == "blocked"
            by_category["focus_steal"]["stale_rejected"] += 1

            fresh = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": seat_id}))["content"][0]["text"])
            ok_resume = json.loads((await srv._call_tool("skydive_resume", {
                "seat_id": seat_id,
                "observation_id": fresh["observation_id"],
            }))["content"][0]["text"])
            assert ok_resume["ok"] is True and ok_resume["takeover_active"] is False
            by_category["focus_steal"]["resumed"] += 1

        # --- 3. 20 Mid-Drag Cancellations (10 pointer-drift + 10 focus-steal on live Sway) ---
        for i in range(20):
            by_category["mid_drag_cancel"]["trials"] += 1
            bridge.move_calls = 0
            bridge.fault_injected_at = None
            bridge.win_addr = "0xAPP1"
            bridge.pos = (160, 160)
            rt.guard.mark_synthetic_cursor(*bridge.pos)
            rt.guard.mark_synthetic_window("0xAPP1")

            if i < 10:
                bridge.drift_on_move = 3
                bridge.focus_steal_on_move = 0
            else:
                bridge.drift_on_move = 0
                bridge.focus_steal_on_move = 3

            snap = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": seat_id}))["content"][0]["text"])
            pre_obs = snap["observation_id"]

            res = json.loads((await srv._call_tool("skydive_batch", {
                "seat_id": seat_id,
                "actions": [{"type": "drag", "from": [160, 160], "to": [900, 600], "speed": "deliberate"}],
                "snapshot_after": False,
            }))["content"][0]["text"])
            assert bridge.fault_injected_at is not None
            dt_ms = (time.perf_counter() - bridge.fault_injected_at) * 1000.0

            assert res["ok"] is False and res.get("interrupted") is True, f"mid-drag trial {i}: {res}"
            by_category["mid_drag_cancel"]["aborted"] += 1
            by_category["mid_drag_cancel"]["latencies_ms"].append(round(dt_ms, 3))
            abort_latencies_ms.append(dt_ms)

            # Confirm zero held inputs and subsequent action blocked with 0 OS writes
            if rt.guard.held_buttons or rt.guard.held_keys or rt.guard.held_mods:
                stuck_inputs += 1
            os_write_counter["tracking_post_takeover"] = True
            blocked_after = json.loads((await srv._call_tool("skydive_batch", {
                "seat_id": seat_id,
                "actions": [{"type": "click", "x": 400, "y": 400}],
                "snapshot_after": False,
            }))["content"][0]["text"])
            os_write_counter["tracking_post_takeover"] = False
            assert blocked_after["ok"] is False

            rt.fence.advance()
            bad_resume = json.loads((await srv._call_tool("skydive_resume", {
                "seat_id": seat_id,
                "observation_id": pre_obs,
            }))["content"][0]["text"])
            assert bad_resume["ok"] is False and bad_resume["status"] == "blocked"
            by_category["mid_drag_cancel"]["stale_rejected"] += 1

            bridge.drift_on_move = 0
            bridge.focus_steal_on_move = 0
            fresh = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": seat_id}))["content"][0]["text"])
            ok_resume = json.loads((await srv._call_tool("skydive_resume", {
                "seat_id": seat_id,
                "observation_id": fresh["observation_id"],
            }))["content"][0]["text"])
            assert ok_resume["ok"] is True and ok_resume["takeover_active"] is False
            by_category["mid_drag_cancel"]["resumed"] += 1

        # --- 4. 10 Baton-Pass 2FA/CAPTCHA/Login/KYC/Approval Flows ---
        reasons = sorted(BATON_REASONS) * 2  # 10 total
        for i, reason in enumerate(reasons):
            by_category["baton_pass"]["trials"] += 1
            bridge.drift_on_move = 0
            bridge.focus_steal_on_move = 0
            bridge.win_addr = "0xAPP1"
            rt.guard.mark_synthetic_cursor(*bridge.pos)
            rt.guard.mark_synthetic_window("0xAPP1")

            snap = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": seat_id}))["content"][0]["text"])
            pre_obs = snap["observation_id"]

            t0 = time.perf_counter()
            p_res = json.loads((await srv._call_tool("skydive_baton_pause", {
                "seat_id": seat_id,
                "reason": reason,
                "note": f"Trial {i} human step ({reason})",
            }))["content"][0]["text"])
            dt_ms = (time.perf_counter() - t0) * 1000.0

            assert p_res["ok"] is True and p_res["state"] == BatonState.HUMAN_HOLD.value
            by_category["baton_pass"]["aborted"] += 1
            by_category["baton_pass"]["latencies_ms"].append(round(dt_ms, 3))
            abort_latencies_ms.append(dt_ms)

            # Mutations during HUMAN_HOLD MUST be blocked with 0 OS input events
            os_write_counter["tracking_post_takeover"] = True
            b_blk = json.loads((await srv._call_tool("skydive_batch", {
                "seat_id": seat_id,
                "actions": [{"type": "click", "x": 500, "y": 500}],
                "snapshot_after": False,
            }))["content"][0]["text"])
            os_write_counter["tracking_post_takeover"] = False
            assert b_blk["ok"] is False and b_blk["status"] == "blocked"

            # Pre-hold observation_id MUST be rejected
            bad_res = json.loads((await srv._call_tool("skydive_baton_resume", {
                "seat_id": seat_id,
                "observation_id": pre_obs,
            }))["content"][0]["text"])
            assert bad_res["ok"] is False and bad_res["status"] == "blocked"
            by_category["baton_pass"]["stale_rejected"] += 1

            # Fresh post-human snapshot -> baton resume succeeds
            fresh = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": seat_id}))["content"][0]["text"])
            ok_res = json.loads((await srv._call_tool("skydive_baton_resume", {
                "seat_id": seat_id,
                "observation_id": fresh["observation_id"],
            }))["content"][0]["text"])
            assert ok_res["ok"] is True and ok_res["state"] == BatonState.ACTIVE_AGENT.value
            by_category["baton_pass"]["resumed"] += 1

            # Post-resume action works cleanly
            after_ok = json.loads((await srv._call_tool("skydive_batch", {
                "seat_id": seat_id,
                "observation_id": fresh["observation_id"],
                "actions": [{"type": "vfs", "op": "write", "path": f"baton_{i}.txt", "content": reason}],
                "snapshot_after": False,
            }))["content"][0]["text"])
            assert after_ok["ok"] is True

        # --- 5. Read-Only Live Hyprland Audit ---
        hypr_audit = _audit_live_hyprland_readonly()
    finally:
        await srv.sessions.close_all_isolated()
        if sway_pid:
            try:
                os.kill(sway_pid, 0)
                orphan_pids = 1
            except ProcessLookupError:
                orphan_pids = 0

    total_trials = sum(v["trials"] for v in by_category.values())
    total_resumed = sum(v["resumed"] for v in by_category.values())
    total_stale_rejected = sum(v["stale_rejected"] for v in by_category.values())
    resume_success_pct = round(100.0 * total_resumed / max(1, total_trials), 2)
    p50_ms = round(statistics.median(abort_latencies_ms), 3)
    p95_ms = round(_percentile(abort_latencies_ms, 95.0), 3)
    max_ms = round(max(abort_latencies_ms), 3)

    summary = {
        "total_trials": total_trials,
        "p50_abort_ms": p50_ms,
        "p95_abort_ms": p95_ms,
        "max_abort_ms": max_ms,
        "post_takeover_writes": post_takeover_writes,
        "stuck_inputs": stuck_inputs,
        "stale_obs_rejected": total_stale_rejected,
        "resume_success_pct": resume_success_pct,
        "orphan_pids": orphan_pids,
        "live_hyprland_readonly_audit": hypr_audit,
        "categories": {
            k: {
                "trials": v["trials"],
                "aborted": v["aborted"],
                "stale_rejected": v["stale_rejected"],
                "resumed": v["resumed"],
                "p50_ms": round(statistics.median(v["latencies_ms"]), 3),
                "p95_ms": round(_percentile(v["latencies_ms"], 95.0), 3),
                "max_ms": round(max(v["latencies_ms"]), 3),
            }
            for k, v in by_category.items()
        },
    }

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    (EVIDENCE_DIR / "takeover_cert.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    assert total_trials == 70
    assert p95_ms < 100.0, f"p95_abort_ms={p95_ms} >= 100"
    assert post_takeover_writes == 0, f"post_takeover_writes={post_takeover_writes}"
    assert stuck_inputs == 0, f"stuck_inputs={stuck_inputs}"
    assert total_stale_rejected == 70
    assert resume_success_pct == 100.0
    assert orphan_pids == 0
    if hypr_audit["event_socket_available"]:
        assert hypr_audit["socket2_connect_ok"] is True


@pytest.mark.asyncio
async def test_takeover_and_baton_negative_blocking():
    """Negative proof: expired/pre-takeover observation_id & HUMAN_HOLD clicks are 100% blocked with 0 OS inputs."""
    srv = SkydiveMCPServer()
    os_events: list[tuple[str, Any]] = []

    async def _rec_btn(name: str, down: bool) -> None:
        os_events.append(("btn", name, down))

    async def _rec_key(code: int, down: bool) -> None:
        os_events.append(("key", code, down))

    async def _rec_move(x: int, y: int) -> None:
        os_events.append(("move", x, y))

    async def _rec_mods(*_a: Any) -> None:
        pass

    async def _noop() -> dict[str, Any]:
        return {"ok": True}

    srv._ensure_started = _noop  # type: ignore[method-assign]
    srv.client.hypr = type("_NoHypr", (), {"available": False})()  # type: ignore[assignment]
    srv.client.button = _rec_btn  # type: ignore[method-assign]
    srv.client.key = _rec_key  # type: ignore[method-assign]
    srv.client.move_abs = _rec_move  # type: ignore[method-assign]
    srv.client.modifiers = _rec_mods  # type: ignore[method-assign]

    # Record a pre-takeover / pre-hold observation
    old_frame = FrameMeta(1, srv.fence.generation, epoch_ms() - 60_000, monotonic_ms(), 1280, 720, 1280, 720, 1.0, 1.0, "h1", b"\xff\xd8\xff\xd9")
    pre_obs = srv._rt.observations.record(old_frame).observation_id

    # 1. Trigger keyboard takeover + bump fence -> stale/expired observation resume MUST block
    srv.guard.mark_human_activity("keyboard")
    srv.fence.advance()
    r_stale = json.loads((await srv._call_tool("skydive_resume", {"observation_id": pre_obs}))["content"][0]["text"])
    assert r_stale["ok"] is False and r_stale["status"] == "blocked"
    assert srv.guard.takeover_active is True

    # Attempt click while takeover active -> blocked, 0 OS input events
    r_click_tk = json.loads((await srv._call_tool("skydive_batch", {
        "actions": [{"type": "click", "x": 500, "y": 500}],
        "snapshot_after": False,
    }))["content"][0]["text"])
    assert r_click_tk["ok"] is False
    assert os_events == []

    # 2. Enter HUMAN_HOLD via baton pause -> clicks, set_value, and pre-hold resume all 100% blocked with 0 OS inputs
    p_res = json.loads((await srv._call_tool("skydive_baton_pause", {"reason": "captcha", "note": "Human solve"}))["content"][0]["text"])
    assert p_res["ok"] is True and p_res["state"] == BatonState.HUMAN_HOLD.value

    for tool_name, tool_args in (
        ("skydive_batch", {"actions": [{"type": "click", "x": 500, "y": 500}], "snapshot_after": False}),
        ("skydive_set_value", {"value": "should_never_type"}),
        ("skydive_baton_resume", {"observation_id": pre_obs}),
    ):
        res = json.loads((await srv._call_tool(tool_name, tool_args))["content"][0]["text"])
        assert res["ok"] is False and res["status"] == "blocked", f"{tool_name} was not blocked: {res}"

    assert os_events == [], f"Expected 0 OS input events during takeover/HUMAN_HOLD, got {os_events}"
