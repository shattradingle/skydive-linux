"""Real-time Review Pause visual action guard for high-speed computer use."""
from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

# Irreversible / external-effect UI verbs that trigger a Review Pause before click/Enter.
DESTRUCTIVE_VERBS_RE = re.compile(
    r"\b("
    r"send|post|publish|tweet|reply|submit|deploy|merge|push|"
    r"delete|remove|erase|wipe|format|destroy|drop\s+(?:table|database|schema|index)|purge|reset|"
    r"pay|buy|purchase|checkout|place\s+order|confirm\s+order|transfer|wire|withdraw|"
    r"sign\s+out|log\s+out|close\s+account|cancel\s+subscription"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class SafetyVerdict:
    """Decision returned by ActionSafetyGuard before executing an input action."""

    safe: bool
    risk_level: str  # "safe" | "review" | "blocked"
    matched_term: str = ""
    source: str = ""
    reason: str = ""


class ActionSafetyGuard:
    """Fast local gate that triggers a Review Pause on irreversible UI targets.

    Zero latency overhead on benign clicks: checks the target description and any known
    AX/DOM/OCR label in microseconds via regex, only pausing when a destructive verb hits.
    """

    def __init__(
        self,
        *,
        pattern: re.Pattern[str] = DESTRUCTIVE_VERBS_RE,
        review_mode: str = "block",  # "block" | "countdown_cancel" | "callback"
        review_seconds: float = 3.0,
        approval_callback: Callable[[SafetyVerdict], Awaitable[bool]] | None = None,
    ) -> None:
        self.pattern = pattern
        self.review_mode = review_mode
        self.review_seconds = max(0.0, float(review_seconds))
        self.approval_callback = approval_callback

    def inspect(
        self,
        *,
        target_label: str = "",
        ax_label: str = "",
        ocr_text: str = "",
        action_type: str = "click",
    ) -> SafetyVerdict:
        """Inspect all available labels for a pending action in microseconds."""
        if action_type in ("move", "scroll", "sleep", "wait", "capture"):
            return SafetyVerdict(safe=True, risk_level="safe")
        for src, text in (("target", target_label), ("ax", ax_label), ("ocr", ocr_text)):
            if not text:
                continue
            m = self.pattern.search(text)
            if m:
                return SafetyVerdict(
                    safe=False,
                    risk_level="review",
                    matched_term=m.group(1).lower(),
                    source=src,
                    reason=f"destructive_action_detected:{m.group(1).lower()}",
                )
        return SafetyVerdict(safe=True, risk_level="safe")

    async def gate(
        self,
        verdict: SafetyVerdict,
        *,
        overlay: Any = None,
        bbox: tuple[float, float, float, float] | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> tuple[bool, SafetyVerdict]:
        """Enforce a Review Pause if `verdict.safe` is False. Returns (allowed, final_verdict)."""
        if verdict.safe:
            return True, verdict

        if overlay is not None:
            if bbox is not None:
                await overlay.box(*bbox, color="red", label=f"REVIEW PAUSE: {verdict.matched_term}")
            await overlay.status("review", f"Review Pause: blocked '{verdict.matched_term}' (requires confirmation)")

        if self.review_mode == "callback" and self.approval_callback is not None:
            approved = bool(await self.approval_callback(verdict))
            if approved:
                return True, SafetyVerdict(
                    safe=True,
                    risk_level="safe",
                    matched_term=verdict.matched_term,
                    source=verdict.source,
                    reason="approved_by_callback",
                )
            return False, SafetyVerdict(
                safe=False,
                risk_level="blocked",
                matched_term=verdict.matched_term,
                source=verdict.source,
                reason="denied_by_callback",
            )

        if self.review_mode == "countdown_cancel":
            # Hold visually for review_seconds, then fail-closed (never auto-executes destructive click).
            deadline = asyncio.get_running_loop().time() + self.review_seconds
            while asyncio.get_running_loop().time() < deadline:
                if abort_event is not None and abort_event.is_set():
                    break
                await asyncio.sleep(0.05)

        return False, SafetyVerdict(
            safe=False,
            risk_level="blocked",
            matched_term=verdict.matched_term,
            source=verdict.source,
            reason=f"review_pause_blocked:{verdict.matched_term}",
        )
