"""Conservative local control signals. A transcript can stop an action, never add one."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WordSpan:
    word: str
    start_mono_s: float
    end_mono_s: float


@dataclass(frozen=True, slots=True)
class SpeechEvent:
    seq: int
    onset: float
    received: float
    text: str
    partial: bool = False
    words: tuple[WordSpan, ...] = ()


_REPORT = re.compile(
    r"\b(?:said|says?|told|asked|wrote|reads?|quote[ds]?|repeat(?:ed)?|"
    r"word|phrase|pretend|imagine|suppose|example|if|when|unless|whether|heard|mention(?:ed)?)\b"
)
_NEGATIVE = re.compile(r"\b(?:don'?t|do not|doesn'?t|never|no need|not|shouldn'?t|can'?t|won'?t|isn'?t|without)\b")
_DIRECT = re.compile(r"(?:hey |ok(?:ay)? |now |please |can you |could you |would you |you need to )*")
_STOP = re.compile(r"(?:stop|pause|halt|cancel|hold (?:on|it)|wait|freeze|stand by)\b")
_QUOTE = re.compile(r'''"[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)'[^']+'(?!\w)''')


def addressed_stop(text: str, addressee: str = "", *, require_name: bool = False) -> bool:
    """Accept a direct imperative, rejecting quotes, negations and other people.

    A named listener may opt into strict addressing. Punctuation and capitalization
    are unreliable in incremental ASR, so a name outside a quote counts only at
    the start of a command (or in a trailing vocative).
    """
    name = " ".join(addressee.lower().split())
    clean = _QUOTE.sub(" ", text).replace("’", "'").lower().strip()
    for clause in re.split(r"[.!?;\n]+|\bbut\b", clean):
        if _NEGATIVE.search(clause) or _REPORT.search(clause) or any(ch in clause for ch in '"“”'):
            continue
        words = " ".join(re.findall(r"[\w']+", clause))
        words = _DIRECT.sub("", words, count=1)
        if not words:
            continue
        named = bool(name and (words.startswith(name + " ") or words.endswith(" " + name)))
        if require_name and not named:
            continue
        if name and words.startswith(name + " "):
            words = _DIRECT.sub("", words[len(name) + 1:], count=1)
        if name and words.endswith(" " + name):
            words = words[:-len(name) - 1]
        hit = _STOP.match(words)
        if hit:
            tail = words[hit.end():].strip()
            if not tail:
                return True
            tail_words = tail.split()
            allowed_words = {
                "now", "please", "immediately", "right", "the", "that", "this",
                "everything", "it", "all", "for", "there", "here", "already", "yet",
                "a", "second", "moment", "sec", "minute", "work", "action", "job",
            }
            if all(w in allowed_words or w.endswith("ing") for w in tail_words):
                return True
            if not name and re.match(r"(?:now|please|immediately|right|the|that|this|everything|it|all|for|there|[a-z]+ing)\b", tail):
                return True
    return False
