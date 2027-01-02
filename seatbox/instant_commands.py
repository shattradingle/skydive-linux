"""Sub-millisecond local command grammar (0 LLM calls, £0) routing straight into FastActor + HyprIPC."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fast_actor import ActorStep
from .keymap import CHAR_TO_KEY, MODIFIER_NAMES, NAMED_KEYS

# Exact natural-language shortcuts -> key chords (0 ms, no model)
_LOCALES_FILE = Path(__file__).resolve().parent / "locales" / "commands.json"


def _normalize_phrase(text: str) -> str:
    return " ".join(str(text or "").lower().replace("’", "'").replace("'", "").strip().rstrip(".!。！？").split())


def _load_locale_commands() -> tuple[dict[str, str], list[tuple[str, str]]]:
    shortcuts: dict[str, str] = {}
    scroll_prefixes: list[tuple[str, str]] = []
    try:
        data = json.loads(_LOCALES_FILE.read_text(encoding="utf-8"))
        for table in (data.get("shortcuts") or {}).values():
            if isinstance(table, dict):
                for phrase, chord in table.items():
                    norm = _normalize_phrase(phrase)
                    if norm and isinstance(chord, str):
                        shortcuts[norm] = chord
        for table in (data.get("scroll_prefixes") or {}).values():
            if isinstance(table, dict):
                for phrase, direction in table.items():
                    norm = _normalize_phrase(phrase)
                    if norm and direction in ("up", "down", "left", "right"):
                        scroll_prefixes.append((norm, direction))
    except (OSError, ValueError, TypeError) as exc:
        import logging

        logging.getLogger(__name__).warning("Failed to load locale commands from %s: %s", _LOCALES_FILE, exc)
    # Longest prefix first so specific CJK/locale phrases win over shorter stems.
    scroll_prefixes.sort(key=lambda item: len(item[0]), reverse=True)
    return shortcuts, scroll_prefixes


_LOCALE_SHORTCUTS, _LOCALE_SCROLL_PREFIXES = _load_locale_commands()

_SHORTCUT_PHRASES: dict[str, str] = {
    "next tab": "ctrl+tab",
    "previous tab": "ctrl+shift+tab",
    "prev tab": "ctrl+shift+tab",
    "new tab": "ctrl+t",
    "open new tab": "ctrl+t",
    "close tab": "ctrl+w",
    "reopen tab": "ctrl+shift+t",
    "reopen closed tab": "ctrl+shift+t",
    "reload": "ctrl+r",
    "refresh": "ctrl+r",
    "hard refresh": "ctrl+shift+r",
    "go back": "alt+left",
    "back": "alt+left",
    "go forward": "alt+right",
    "forward": "alt+right",
    "find": "ctrl+f",
    "open find": "ctrl+f",
    "address bar": "ctrl+l",
    "focus address bar": "ctrl+l",
    "zoom in": "ctrl+=",
    "zoom out": "ctrl+-",
    "reset zoom": "ctrl+0",
    "undo": "ctrl+z",
    "redo": "ctrl+shift+z",
    "copy": "ctrl+c",
    "paste": "ctrl+v",
    "cut": "ctrl+x",
    "select all": "ctrl+a",
    "save": "ctrl+s",
    "escape": "escape",
    "enter": "enter",
    "page down": "pagedown",
    "page up": "pageup",
    "go to top": "ctrl+home",
    "top of page": "ctrl+home",
    "go to bottom": "ctrl+end",
    "bottom of page": "ctrl+end",
    "fullscreen": "f11",
    "toggle fullscreen": "f11",
    "next window": "alt+tab",
}

_SCROLL_RE = re.compile(
    r"^(?:please\s+)?scroll\s+(up|down|left|right)(?:\s+(?:by\s+)?(\d+|a\s+little|a\s+lot|more))?$",
    re.IGNORECASE,
)
_PRESS_RE = re.compile(r"^(?:please\s+)?(?:press|hit|hotkey|key)\s+(.+)$", re.IGNORECASE)
_TYPE_RE = re.compile(r"^(?:please\s+)?type\s+(.+)$", re.IGNORECASE)
_CLICK_RE = re.compile(r"^(?:please\s+)?click(?:\s+on)?(?:\s+the)?\s+(.+)$", re.IGNORECASE)
_DBLCLICK_HERE_RE = re.compile(r"^(?:please\s+)?double[\s-]?click(?:\s+on)?\s+(?:here|this|that)$", re.IGNORECASE)
_RCLICK_HERE_RE = re.compile(r"^(?:please\s+)?right[\s-]?click(?:\s+on)?\s+(?:here|this|that)$", re.IGNORECASE)
_DRAG_RE = re.compile(r"^(?:please\s+)?drag\s+(.+?)\s+(?:to|onto|into)\s+(.+)$", re.IGNORECASE)
_DEICTIC_TARGETS = frozenset({"here", "this", "that", "under cursor", "under mouse", "at cursor", "@cursor"})


def _normalize_deictic(target: str) -> str:
    return "@cursor" if target.strip().lower() in _DEICTIC_TARGETS else target
_FILL_RE = re.compile(r"^(?:please\s+)?(?:fill|set|enter)\s+(.+?)\s+(?:with|to|as)\s+(.+)$", re.IGNORECASE)
_FOCUS_RE = re.compile(r"^(?:please\s+)?(?:focus|switch\s+to|go\s+to)\s+(.+)$", re.IGNORECASE)
_REPEAT_PHRASES = frozenset({"again", "one more", "a little more", "more", "repeat", "do that again"})


def _strip_quotes(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1].strip()
    return s


def _valid_chord(spec: str) -> bool:
    tokens = [t.strip().lower() for t in re.split(r"[+\s]+", spec.strip()) if t.strip()]
    if not tokens:
        return False
    for tok in tokens:
        if tok in MODIFIER_NAMES or tok in NAMED_KEYS or (len(tok) == 1 and tok in CHAR_TO_KEY):
            continue
        return False
    return True


@dataclass
class InstantPlan:
    """Result of parsing a natural-language command at <1 ms with zero LLM calls."""

    matched: bool
    kind: str = ""  # "shortcut" | "scroll" | "press" | "type" | "click" | "drag" | "fill" | "focus" | "repeat"
    steps: list[ActorStep] = field(default_factory=list)
    focus_target: str = ""
    summary: str = ""
    raw_command: str = ""


class InstantCommandRouter:
    """Deterministic sub-millisecond command parser matching everyday desktop actions without an LLM."""

    def __init__(self) -> None:
        self._last_plan: InstantPlan | None = None

    def parse(
        self,
        text: str,
        *,
        region: tuple[int, int, int, int] | None = None,
    ) -> InstantPlan:
        raw = " ".join(str(text or "").strip().split())
        if not raw:
            return InstantPlan(matched=False, raw_command="")
        low = raw.lower().rstrip(".!")
        if low.startswith("please "):
            low_clean = low[7:].strip()
        else:
            low_clean = low

        # 1. Repeat ("again", "a little more")
        if low_clean in _REPEAT_PHRASES and self._last_plan is not None:
            prev = self._last_plan
            return InstantPlan(
                matched=True,
                kind="repeat",
                steps=list(prev.steps),
                focus_target=prev.focus_target,
                summary=f"Repeat: {prev.summary}",
                raw_command=raw,
            )

        # 2. Exact built-in shortcuts ("next tab", "zoom in", "undo", ...) + multilingual tables
        norm_key = _normalize_phrase(low_clean)
        chord = _SHORTCUT_PHRASES.get(low_clean) or _LOCALE_SHORTCUTS.get(norm_key)
        if chord:
            plan = InstantPlan(
                matched=True,
                kind="shortcut",
                steps=[ActorStep(kind="hotkey", keys=chord, target=low_clean)],
                summary=f"Shortcut {low_clean} ({chord})",
                raw_command=raw,
            )
            self._last_plan = plan
            return plan

        # 2b. Multilingual / unspaced CJK scroll prefixes (e.g. "向下滚动", "desplazar abajo", "nach unten scrollen")
        for prefix, direction in _LOCALE_SCROLL_PREFIXES:
            if norm_key == prefix or norm_key.startswith(prefix):
                tail = norm_key[len(prefix):].strip()
                m_num = re.match(r"^(\d+)", tail)
                amount = max(1, min(20, int(m_num.group(1)))) if m_num else 4
                px = float(amount) * 40.0
                dx = px if direction == "right" else (-px if direction == "left" else 0.0)
                dy = px if direction == "down" else (-px if direction == "up" else 0.0)
                plan = InstantPlan(
                    matched=True,
                    kind="scroll",
                    steps=[ActorStep(kind="scroll", scroll_dx=dx, scroll_dy=dy, region=region)],
                    summary=f"Scroll {direction} ({int(px)}px)",
                    raw_command=raw,
                )
                self._last_plan = plan
                return plan

        # 3. Scroll ("scroll down", "scroll up 5", "scroll down a little")
        m_scroll = _SCROLL_RE.match(low_clean)
        if m_scroll:
            direction = m_scroll.group(1).lower()
            amt_raw = (m_scroll.group(2) or "").lower().strip()
            steps_mag = 3.0
            if amt_raw.isdigit():
                steps_mag = max(1.0, min(30.0, float(amt_raw)))
            elif amt_raw == "a little":
                steps_mag = 1.5
            elif amt_raw in ("a lot", "more"):
                steps_mag = 7.0
            px = steps_mag * 40.0
            dx, dy = 0.0, 0.0
            if direction == "down":
                dy = px
            elif direction == "up":
                dy = -px
            elif direction == "right":
                dx = px
            elif direction == "left":
                dx = -px
            plan = InstantPlan(
                matched=True,
                kind="scroll",
                steps=[ActorStep(kind="scroll", scroll_dx=dx, scroll_dy=dy, region=region)],
                summary=f"Scroll {direction} ({int(px)}px)",
                raw_command=raw,
            )
            self._last_plan = plan
            return plan

        # 4. Direct key / chord ("press ctrl+t", "hit enter", "press cmd+l")
        m_press = _PRESS_RE.match(raw)
        if m_press:
            chord_raw = _strip_quotes(m_press.group(1)).lower()
            chord_norm = "+".join(t for t in re.split(r"[+\s]+", chord_raw) if t)
            if _valid_chord(chord_norm):
                plan = InstantPlan(
                    matched=True,
                    kind="press",
                    steps=[ActorStep(kind="hotkey", keys=chord_norm, target=chord_norm)],
                    summary=f"Press {chord_norm}",
                    raw_command=raw,
                )
                self._last_plan = plan
                return plan

        # 5. Direct type ("type hello world")
        m_type = _TYPE_RE.match(raw)
        if m_type:
            payload = _strip_quotes(m_type.group(1))
            if payload:
                plan = InstantPlan(
                    matched=True,
                    kind="type",
                    steps=[ActorStep(kind="type_text", text=payload)],
                    summary=f"Type {len(payload)} chars",
                    raw_command=raw,
                )
                self._last_plan = plan
                return plan

        # 6. Drag ("drag Fix GPU cache to Drop Progress" or deictic "drag this to Done")
        m_drag = _DRAG_RE.match(raw)
        if m_drag:
            src = _normalize_deictic(_strip_quotes(m_drag.group(1)))
            dst = _normalize_deictic(_strip_quotes(m_drag.group(2)))
            if src and dst:
                plan = InstantPlan(
                    matched=True,
                    kind="drag",
                    steps=[ActorStep(kind="drag", target=src, drag_to=dst, region=region)],
                    summary=f"Drag '{src}' -> '{dst}'",
                    raw_command=raw,
                )
                self._last_plan = plan
                return plan

        # 6b. Deictic double-click / right-click here (DeskDive #160)
        if _DBLCLICK_HERE_RE.match(low_clean):
            plan = InstantPlan(
                matched=True,
                kind="click",
                steps=[ActorStep(kind="click", target="@cursor", button="left", click_count=2, region=region)],
                summary="Double-click at cursor",
                raw_command=raw,
            )
            self._last_plan = plan
            return plan
        if _RCLICK_HERE_RE.match(low_clean):
            plan = InstantPlan(
                matched=True,
                kind="click",
                steps=[ActorStep(kind="click", target="@cursor", button="right", click_count=1, region=region)],
                summary="Right-click at cursor",
                raw_command=raw,
            )
            self._last_plan = plan
            return plan

        # 7. Fill single field ("fill Subject with Q4 Summary")
        m_fill = _FILL_RE.match(raw)
        if m_fill:
            fld = _strip_quotes(m_fill.group(1))
            val = _strip_quotes(m_fill.group(2))
            if fld and val:
                plan = InstantPlan(
                    matched=True,
                    kind="fill",
                    steps=[ActorStep(kind="fill_many", fields=[(fld, val)], region=region)],
                    summary=f"Fill '{fld}'",
                    raw_command=raw,
                )
                self._last_plan = plan
                return plan

        # 8. Click ("click Apply Filter" or "click Views, Likes, Apply")
        m_click = _CLICK_RE.match(raw)
        if m_click:
            body = m_click.group(1).strip()
            # Multi-target comma list ("click Views, Likes, Apply") -> click_many burst!
            if "," in body and not (body.startswith('"') and body.endswith('"')):
                targets = [_strip_quotes(p) for p in body.split(",") if _strip_quotes(p)]
                if len(targets) >= 2:
                    plan = InstantPlan(
                        matched=True,
                        kind="click",
                        steps=[ActorStep(kind="click_many", targets=targets, region=region)],
                        summary=f"Burst click {len(targets)} targets",
                        raw_command=raw,
                    )
                    self._last_plan = plan
                    return plan
            target = _normalize_deictic(_strip_quotes(body))
            if target:
                plan = InstantPlan(
                    matched=True,
                    kind="click",
                    steps=[ActorStep(kind="click", target=target, region=region)],
                    summary="Click at cursor" if target == "@cursor" else f"Click '{target}'",
                    raw_command=raw,
                )
                self._last_plan = plan
                return plan

        # 9. Focus window ("focus firefox", "switch to terminal")
        m_focus = _FOCUS_RE.match(raw)
        if m_focus:
            win = _strip_quotes(m_focus.group(1))
            if win:
                plan = InstantPlan(
                    matched=True,
                    kind="focus",
                    focus_target=win,
                    summary=f"Focus window '{win}'",
                    raw_command=raw,
                )
                self._last_plan = plan
                return plan

        return InstantPlan(matched=False, raw_command=raw)


def describe_plan(plan: InstantPlan) -> list[dict[str, Any]]:
    """Serialize planned ActorSteps for dry-run / guide preview receipts."""
    out: list[dict[str, Any]] = []
    if plan.focus_target:
        out.append({"kind": "focus", "window": plan.focus_target})
    for st in plan.steps:
        d: dict[str, Any] = {"kind": st.kind}
        if st.target:
            d["target"] = st.target
        if st.targets:
            d["targets"] = list(st.targets)
        if st.fields:
            d["fields"] = [[k, v] for k, v in st.fields]
        if st.drag_to:
            d["drag_to"] = st.drag_to
        if st.text:
            d["text"] = st.text
        if st.keys:
            d["keys"] = st.keys
        if st.scroll_dx or st.scroll_dy:
            d["scroll"] = [st.scroll_dx, st.scroll_dy]
        out.append(d)
    return out
