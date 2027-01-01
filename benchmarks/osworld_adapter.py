"""OSWorld / cua-speedrun compatible `mm_agents` adapter wrapping Skydive action steps.

Translates Skydive JSON step lists (`click`, `fill_many`, `type_text`, `hotkey`, `scroll`, `drag`)
into pyautogui-compatible Python action strings expected by OSWorld's VM runner, so Skydive's
`steps_first` prompts, `AppMemoryStore`, and `SessionStore` can be evaluated without modifying
upstream OSWorld.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from skydive.app_memory import AppMemoryStore
from skydive.prompt_registry import build_desktop_system_prompt

_KEY_MAP = {
    "return": "enter",
    "escape": "esc",
    "super": "win",
    "control": "ctrl",
    "meta": "win",
}


def step_to_pyautogui(step: dict[str, Any], *, width: int = 1920, height: int = 1080) -> str | None:
    """Convert one Skydive step dict into a single deterministic pyautogui statement."""
    kind = str(step.get("kind") or step.get("tool") or "").strip().lower()

    def _xy(raw: Any) -> tuple[int, int] | None:
        if isinstance(raw, str) and raw.startswith("@xy:"):
            parts = raw[4:].split(",")
            if len(parts) == 2:
                try:
                    nx, ny = float(parts[0]), float(parts[1])
                    return (
                        max(0, min(width - 1, int(round(nx / 1000.0 * width)))),
                        max(0, min(height - 1, int(round(ny / 1000.0 * height)))),
                    )
                except ValueError:
                    return None
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            try:
                nx, ny = float(raw[0]), float(raw[1])
                if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                    return (int(round(nx * width)), int(round(ny * height)))
                return (
                    max(0, min(width - 1, int(round(nx / 1000.0 * width)))),
                    max(0, min(height - 1, int(round(ny / 1000.0 * height)))),
                )
            except (TypeError, ValueError):
                return None
        return None

    if kind == "click":
        xy = _xy(step.get("target") or step.get("point"))
        if xy is None:
            return None
        return f"pyautogui.click({xy[0]}, {xy[1]})"
    if kind == "double_click":
        xy = _xy(step.get("target") or step.get("point"))
        if xy is None:
            return None
        return f"pyautogui.doubleClick({xy[0]}, {xy[1]})"
    if kind == "type_text":
        text = str(step.get("text") or "")
        return f"pyautogui.write({text!r}, interval=0.01)"
    if kind == "hotkey":
        raw_keys = str(step.get("keys") or "").strip().lower()
        if not raw_keys:
            return None
        parts = [_KEY_MAP.get(k.strip(), k.strip()) for k in raw_keys.split("+") if k.strip()]
        if len(parts) == 1:
            return f"pyautogui.press({parts[0]!r})"
        args = ", ".join(repr(p) for p in parts)
        return f"pyautogui.hotkey({args})"
    if kind == "scroll":
        dy = int(step.get("scroll_dy") or 0)
        return f"pyautogui.scroll({dy * -120})"
    if kind == "drag":
        src = _xy(step.get("target"))
        dst = _xy(step.get("drag_to"))
        if src is None or dst is None:
            return None
        return f"pyautogui.moveTo({src[0]}, {src[1]}); pyautogui.dragTo({dst[0]}, {dst[1]}, duration=0.25)"
    if kind == "wait_settle":
        return "WAIT"
    return None


@dataclass
class OSWorldSkydiveAgent:
    """Thin OSWorld `mm_agents` wrapper delegating planning to a callable `planner_fn(prompt, obs)`."""

    planner_fn: Callable[[str, dict[str, Any]], str]
    width: int = 1920
    height: int = 1080
    memory_store: AppMemoryStore | None = None

    def reset(self) -> None:
        return None

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[str]]:
        app_class = str(obs.get("app_class") or "").strip()
        window_title = str(obs.get("window_title") or "").strip()
        digest = str(obs.get("accessibility_tree") or obs.get("digest") or "")[:4000]
        mem_block = ""
        if self.memory_store is not None and app_class:
            mem_block = self.memory_store.render_memory_block(app_class=app_class, query=instruction)
        prompt, _ = build_desktop_system_prompt(goal=instruction, window_title=window_title, digest=digest)
        if mem_block:
            prompt = f"{prompt}\n\n{mem_block}"

        raw = self.planner_fn(prompt, obs)
        actions: list[str] = []
        txt = str(raw or "").strip()
        start = txt.find("{")
        end = txt.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(txt[start : end + 1])
                if isinstance(obj, dict):
                    for s in obj.get("steps") or []:
                        if isinstance(s, dict):
                            cmd = step_to_pyautogui(s, width=self.width, height=self.height)
                            if cmd:
                                actions.append(cmd)
                    if obj.get("done") is True and not actions:
                        actions.append("DONE")
            except json.JSONDecodeError:
                pass
        return txt, actions
