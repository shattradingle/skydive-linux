"""Speculative Thought-Stream Engine (`skydive` v0.6 Phase 3).

Scans streaming `TurnDelta(kind="thought")` chunks while a reasoning model is still thinking:
- **Tier A (Always ON, 0 side effects):** Detects referenced AX/DOM element IDs (`e12`) or unique
  quoted control names (`"Apply"`) in the live snapshot/digest and emits `PreGlide` hints so
  `skydive_overlay` smoothly glides the visual agent cursor toward `(x, y)` before confirmation
  (`0 ms` visual glide delay on click).
- **Tier B (Opt-in `allow_reversible_nav=False`, strictly reversible only):** Extracts ONLY
  completed, non-hedged (`not` containing maybe/or/wait/instead) reversible navigation intents
  (`focus_window` / `switch_tab` / `open_url`) with a deduplication key so confirmed steps never
  double-execute. Never dispatches clicks, typing, hotkeys, or destructive actions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_ELEM_ID_RE = re.compile(r"(?<![A-Za-z0-9_])e(\d{1,4})(?![A-Za-z0-9_])")
_QUOTED_LABEL_RE = re.compile(r'["“]([^"”\n]{2,48})["”]')
_HEDGE_RE = re.compile(
    r"\b(?:maybe|perhaps|might|could|or\s+maybe|wait|instead|actually|not\s+sure|alternatively|if\s+)\b",
    re.IGNORECASE,
)
_URL_COMMIT_RE = re.compile(
    r"(?:open|navigate\s+to|go\s+to)\s+(https?://[^\s\"'<>)\]]+)[.!\n]",
    re.IGNORECASE,
)
_FOCUS_COMMIT_RE = re.compile(
    r"(?:switch\s+to|focus)\s+(?:the\s+)?(?:window\s+|tab\s+)?[\"']?([A-Za-z0-9 ._-]{2,40})[\"']?[.!\n]",
    re.IGNORECASE,
)
_DIGEST_NODE_RE = re.compile(
    r"(?:^|\n)\s*\[?(e\d{1,4})\]?\s+[^\n@]*?[\"']([^\"'\n]{1,64})[\"'][^\n]*?@?\(?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class SpeculativeHint:
    kind: str  # "pre_glide" | "reversible_nav"
    target_id: str = ""
    label: str = ""
    x: float = 0.0
    y: float = 0.0
    action: str = ""  # "open_url" | "focus_window"
    value: str = ""
    dedup_key: str = ""


class ThoughtSpeculator:
    """Zero-side-effect Tier-A cursor pre-glider + opt-in Tier-B strictly reversible nav speculator."""

    def __init__(
        self,
        *,
        allow_reversible_nav: bool = False,
        max_buffer_chars: int = 8192,
    ) -> None:
        self.allow_reversible_nav = bool(allow_reversible_nav)
        self.max_buffer_chars = max(512, int(max_buffer_chars))
        self._buf: str = ""
        self._last_preglide_key: str = ""
        self._nav_dispatched: bool = False
        self._scanned_nav_pos: int = 0
        self.dispatched_dedup_keys: set[str] = set()

    def reset(self) -> None:
        self._buf = ""
        self._last_preglide_key = ""
        self._nav_dispatched = False
        self._scanned_nav_pos = 0
        self.dispatched_dedup_keys.clear()

    @staticmethod
    def _index_targets(
        *,
        targets: list[dict[str, Any]] | None = None,
        digest: str = "",
    ) -> tuple[dict[str, tuple[str, float, float]], dict[str, list[tuple[str, float, float]]]]:
        by_id: dict[str, tuple[str, float, float]] = {}
        by_label: dict[str, list[tuple[str, float, float]]] = {}

        if targets:
            for item in targets:
                if not isinstance(item, dict) or item.get("protected"):
                    continue
                x = item.get("x")
                y = item.get("y")
                if x is None or y is None:
                    box = item.get("bbox")
                    if isinstance(box, (list, tuple)) and len(box) == 4:
                        x = 0.5 * (float(box[0]) + float(box[2]))
                        y = 0.5 * (float(box[1]) + float(box[3]))
                if x is None or y is None:
                    continue
                fx, fy = float(x), float(y)
                tid = str(item.get("id") or "").strip()
                lbl = str(item.get("label") or item.get("name") or "").strip()
                if tid:
                    by_id[tid] = (lbl or tid, fx, fy)
                if lbl:
                    by_label.setdefault(lbl.lower(), []).append((tid or lbl, fx, fy))

        if digest:
            for m in _DIGEST_NODE_RE.finditer(digest):
                tid, lbl, xs, ys = m.group(1), m.group(2).strip(), float(m.group(3)), float(m.group(4))
                if tid not in by_id:
                    by_id[tid] = (lbl, xs, ys)
                by_label.setdefault(lbl.lower(), []).append((tid, xs, ys))

        return by_id, by_label

    def push_thought(
        self,
        chunk: str,
        *,
        targets: list[dict[str, Any]] | None = None,
        digest: str = "",
    ) -> list[SpeculativeHint]:
        if not chunk or len(self._buf) >= self.max_buffer_chars:
            return []
        self._buf += chunk[: self.max_buffer_chars - len(self._buf)]
        out: list[SpeculativeHint] = []

        # Tier A: Zero-side-effect cursor pre-glide
        by_id, by_label = self._index_targets(targets=targets, digest=digest)
        hint = self._find_latest_preglide(by_id, by_label)
        if hint is not None:
            key = f"{hint.target_id}:{round(hint.x)}:{round(hint.y)}"
            if key != self._last_preglide_key:
                self._last_preglide_key = key
                out.append(hint)

        # Tier B: Strictly reversible completed non-hedged navigation (opt-in)
        if self.allow_reversible_nav and not self._nav_dispatched:
            nav = self._scan_reversible_nav()
            if nav is not None:
                self._nav_dispatched = True
                self.dispatched_dedup_keys.add(nav.dedup_key)
                out.append(nav)

        return out

    def _find_latest_preglide(
        self,
        by_id: dict[str, tuple[str, float, float]],
        by_label: dict[str, list[tuple[str, float, float]]],
    ) -> SpeculativeHint | None:
        # 1. Prefer most recent explicit element ID (`e12`)
        best_id: str | None = None
        for m in _ELEM_ID_RE.finditer(self._buf):
            cand = f"e{m.group(1)}"
            if cand in by_id:
                best_id = cand
        if best_id is not None:
            lbl, x, y = by_id[best_id]
            return SpeculativeHint(kind="pre_glide", target_id=best_id, label=lbl, x=x, y=y)

        # 2. Fallback to most recent unique quoted control label (`"Apply"`)
        best_lbl: tuple[str, str, float, float] | None = None
        for m in _QUOTED_LABEL_RE.finditer(self._buf):
            q = m.group(1).strip()
            hits = by_label.get(q.lower())
            if hits and len(hits) == 1:
                tid, x, y = hits[0]
                best_lbl = (tid, q, x, y)
        if best_lbl is not None:
            tid, q, x, y = best_lbl
            return SpeculativeHint(kind="pre_glide", target_id=tid, label=q, x=x, y=y)
        return None

    def _scan_reversible_nav(self) -> SpeculativeHint | None:
        tail = self._buf[self._scanned_nav_pos :]
        # Require true sentence termination ('.' followed by whitespace/EOL, '!', or '\n')
        # so dots inside URLs like 'example.com' never fire early.
        term_matches = list(re.finditer(r"(?:\.(?=\s|$)|[!\n])", tail))
        if not term_matches:
            return None
        last_term = term_matches[-1].end()
        segment = tail[:last_term]
        self._scanned_nav_pos += last_term
        if _HEDGE_RE.search(segment):
            return None

        m_url = _URL_COMMIT_RE.search(segment)
        if m_url:
            url = m_url.group(1).rstrip(".,;:")
            return SpeculativeHint(
                kind="reversible_nav",
                action="open_url",
                value=url,
                dedup_key=f"open_url:{url.lower()}",
            )

        m_focus = _FOCUS_COMMIT_RE.search(segment)
        if m_focus:
            win = m_focus.group(1).strip()
            return SpeculativeHint(
                kind="reversible_nav",
                action="focus_window",
                value=win,
                dedup_key=f"focus_window:{win.lower()}",
            )
        return None

    def should_skip_confirmed(self, dedup_key: str) -> bool:
        """Return True if Tier B already executed this exact reversible nav step."""
        if dedup_key in self.dispatched_dedup_keys:
            self.dispatched_dedup_keys.discard(dedup_key)
            return True
        return False
