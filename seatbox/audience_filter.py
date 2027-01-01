"""Deterministic audience/background-speech gate preventing media or asides from steering runs."""
from __future__ import annotations

import re
from dataclasses import dataclass

_FILLER_TOK = (
    r"(?:uh+|um+|hmm+|hm+|oh+|ah+|er+|mm+|yeah+|yep|nope|okay|ok|cool|nice|huh|what|sorry|thanks|thank you|"
    r"mhm|uh-huh|you know|like|i mean|music|applause|laughter|\[[^\]]*\]|\([^)]*\))"
)
_FILLER_ONLY_RE = re.compile(rf"^{_FILLER_TOK}(?:[\s,]+{_FILLER_TOK})*[\s.!?]*$", re.IGNORECASE)

# Short pragmatic cues that suggest the speaker is talking to someone else or media, not commanding the desktop.
_ASIDE_PREFIX_RE = re.compile(
    r"^(?:wait\s+no\s+i'?m\s+talking\s+to|hold\s+on\s+(?:mom|dad|bro|dude|honey|babe)|"
    r"subscribe\s+to|welcome\s+back\s+to|hey\s+guys|in\s+today'?s\s+video|don'?t\s+forget\s+to\s+like)\b",
    re.IGNORECASE,
)

# High-signal command tokens that override conservative length filtering.
_SHORT_VALID_COMMANDS: frozenset[str] = frozenset({
    "stop", "halt", "abort", "pause", "resume", "continue", "back", "forward",
    "reload", "refresh", "undo", "redo", "save", "copy", "paste", "cut", "enter", "escape",
    "cancel", "yes", "no", "ok", "next", "previous",
    # Non-English ultra-short commands
    "para", "detener", "atrás", "arrête", "stopp", "zurück", "停止", "暂停", "继续", "返回", "刷新",
})


@dataclass(frozen=True)
class AudienceDecision:
    allow: bool
    reason: str  # "allow" | "empty" | "echo" | "low_confidence" | "filler" | "aside" | "too_short"
    cleaned_text: str


def filter_utterance(
    text: str,
    *,
    echo_gated: bool = False,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    duration_s: float | None = None,
    min_logprob: float = -1.1,
    max_no_speech_prob: float = 0.72,
    min_duration_s: float = 0.22,
) -> AudienceDecision:
    """Decide whether a transcribed mic utterance should steer the active Seatbox run."""
    cleaned = " ".join(str(text or "").strip().split())
    if not cleaned:
        return AudienceDecision(False, "empty", "")
    if echo_gated:
        return AudienceDecision(False, "echo", cleaned)
    if no_speech_prob is not None and float(no_speech_prob) >= max_no_speech_prob:
        return AudienceDecision(False, "low_confidence", cleaned)
    if avg_logprob is not None and float(avg_logprob) < min_logprob:
        return AudienceDecision(False, "low_confidence", cleaned)

    norm = cleaned.lower().rstrip(".!?,;:。！？")
    is_short_cmd = norm in _SHORT_VALID_COMMANDS

    if duration_s is not None and float(duration_s) < min_duration_s and not is_short_cmd:
        return AudienceDecision(False, "too_short", cleaned)
    if not is_short_cmd and _FILLER_ONLY_RE.match(cleaned):
        return AudienceDecision(False, "filler", cleaned)
    if _ASIDE_PREFIX_RE.search(cleaned):
        return AudienceDecision(False, "aside", cleaned)
    return AudienceDecision(True, "allow", cleaned)
