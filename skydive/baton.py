"""Human-in-the-loop Baton Pass for manual login, 2FA, CAPTCHA, KYC, and approval gates (T0011).

Never attempts to bypass or click through human-only gates. Releases all inputs,
advances the frame fence, blocks agent mutations until the human completes the step,
and requires a fresh post-human observation_id to resume.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Any

from .timing import monotonic_ms

BATON_REASONS: frozenset[str] = frozenset({"login", "2fa", "captcha", "kyc", "approval"})


class BatonState(StrEnum):
    ACTIVE_AGENT = "ACTIVE_AGENT"
    HUMAN_HOLD = "HUMAN_HOLD"
    RESUMING = "RESUMING"


class BatonController:
    """Per-runtime human handoff state machine bound to executor, fence, and observations."""

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime
        self.state: BatonState = BatonState.ACTIVE_AGENT
        self.hold_reason: str = ""
        self.hold_note: str = ""
        self.hold_started_ms: float = 0.0
        self.hold_generation: int = 0
        self.handoff_count: int = 0

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "hold_active": self.state != BatonState.ACTIVE_AGENT,
            "reason": self.hold_reason,
            "note": self.hold_note,
            "hold_generation": self.hold_generation,
            "handoff_count": self.handoff_count,
            "hold_elapsed_ms": round(monotonic_ms() - self.hold_started_ms, 2) if self.state == BatonState.HUMAN_HOLD else 0.0,
        }

    def check_agent_allowed(self) -> tuple[bool, str]:
        if self.state != BatonState.ACTIVE_AGENT:
            return False, f"human_baton_hold:{self.hold_reason or 'manual_step'}"
        return True, ""

    async def request_human(self, reason: str, note: str = "") -> dict[str, Any]:
        clean_reason = (reason or "").strip().lower()
        if clean_reason not in BATON_REASONS:
            return {
                "ok": False,
                "status": "failed",
                "error": f"invalid_baton_reason:{reason!r}; expected one of {sorted(BATON_REASONS)}",
            }

        # Latch HUMAN_HOLD and advance the frame fence BEFORE awaiting release_all() so no
        # concurrent action can slip through while IPC release is in flight or fails.
        new_gen = self._rt.fence.advance()
        self.state = BatonState.HUMAN_HOLD
        self.hold_reason = clean_reason
        self.hold_note = str(note or "")[:500]
        self.hold_started_ms = monotonic_ms()
        self.hold_generation = new_gen
        self.handoff_count += 1

        release_error = ""
        try:
            released = await self._rt.executor.release_all()
        except Exception as exc:
            released = {"ok": False, "error": str(exc)}
            release_error = f"{type(exc).__name__}:{exc}"

        seat = getattr(self._rt, "seat", None)
        out: dict[str, Any] = {
            "ok": True,
            "status": "blocked",
            "state": self.state.value,
            "reason": "human_baton_hold",
            "baton_reason": clean_reason,
            "note": self.hold_note,
            "released": released,
            "generation": new_gen,
            "seat_id": getattr(seat, "seat_id", "host") if seat is not None else "host",
            "cdp_port": getattr(seat, "cdp_port", None) if seat is not None else None,
            "resume_requires": "fresh_observation_id",
        }
        if release_error:
            out["release_error"] = release_error
        return out

    def resume_agent(self, observation_id: str) -> dict[str, Any]:
        if not observation_id:
            return {"ok": False, "status": "blocked", "state": self.state.value, "error": "missing_observation_id"}
        obs_ok, obs_err = self._rt.validate_observation(str(observation_id))
        if not obs_ok:
            return {"ok": False, "status": "blocked", "state": self.state.value, "error": obs_err}

        self.state = BatonState.RESUMING
        res = self._rt.resume_after_takeover(str(observation_id))
        if not res.get("ok"):
            self.state = BatonState.HUMAN_HOLD
            return {"ok": False, "status": "blocked", "state": self.state.value, "error": res.get("error", "resume_failed")}

        self.state = BatonState.ACTIVE_AGENT
        prev_reason = self.hold_reason
        self.hold_reason = ""
        self.hold_note = ""
        self.hold_started_ms = 0.0
        return {
            "ok": True,
            "status": "resumed",
            "state": self.state.value,
            "previous_reason": prev_reason,
            "observation_id": str(observation_id),
            "cursor": res.get("cursor"),
        }
