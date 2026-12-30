"""Terminal/TUI Fast-Path Adapter.

Recognizes Linux terminal emulators (`kitty`, `foot`, `alacritty`, `wezterm`, `gnome-terminal`,
`xterm`, `konsole`, `ghostty`, `st`) and uses bracketed-paste-safe `ctrl+shift+v` /
`ctrl+shift+c` chords (NEVER `ctrl+v` or `ctrl+c` SIGINT) plus marker-based output verification.

Security invariants:
  - NEVER spawns arbitrary shells or bypasses `SecurityPolicy.allow_launch=False`.
  - Refuses `set_value` on terminal windows (`status="unsupported"`) rather than blindly sending
    `ctrl+a` + `backspace`.
"""
from __future__ import annotations

import asyncio
from typing import Any

from ..predicates import MAX_FILE_READ_BYTES, validate_readonly_path
from ..router import ActionContext
from ..timing import monotonic_ms

TERMINAL_WINDOW_CLASSES: frozenset[str] = frozenset({
    "kitty",
    "foot",
    "alacritty",
    "wezterm",
    "org.wezfurlong.wezterm",
    "gnome-terminal",
    "gnome-terminal-server",
    "xterm",
    "konsole",
    "ghostty",
    "st",
    "st-256color",
})

TERMINAL_SUPPORTED_INTENTS: frozenset[str] = frozenset({
    "paste",
    "clipboard_read",
    "terminal_run",
    "set_value",
})


def is_terminal_window(window: dict[str, Any] | None) -> bool:
    if not isinstance(window, dict) or not window:
        return False
    cls = str(window.get("class") or window.get("app_id") or "").strip().lower()
    if cls in TERMINAL_WINDOW_CLASSES:
        return True
    return any(tok == cls or cls.endswith(f".{tok}") for tok in TERMINAL_WINDOW_CLASSES)


class TerminalAdapter:
    """ActionRouter adapter for already-open Linux terminal windows using ctrl+shift+v/c."""

    name: str = "ipc_cli"

    def __init__(self, *, paste_settle_ms: float = 60.0) -> None:
        self.paste_settle_ms = float(paste_settle_ms)

    @staticmethod
    def _resolve_window(intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        if isinstance(ctx.window, dict) and ctx.window:
            return ctx.window
        if ctx.runtime is not None and getattr(ctx.runtime.client, "hypr", None) is not None:
            hypr = ctx.runtime.client.hypr
            if getattr(hypr, "available", False):
                return hypr.active_window() or {}
        return {}

    def supports(self, intent: dict[str, Any], ctx: ActionContext) -> bool:
        kind = str(intent.get("type") or "").strip().lower()
        if kind not in TERMINAL_SUPPORTED_INTENTS:
            return False
        win = self._resolve_window(intent, ctx)
        return is_terminal_window(win)

    async def _send_chord(self, executor: Any, chord: list[str]) -> None:
        await executor.press_chord(chord)

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        t0 = monotonic_ms()
        kind = str(intent.get("type") or "").strip().lower()
        win = self._resolve_window(intent, ctx)
        if not is_terminal_window(win):
            return {"ok": False, "status": "unsupported", "error": "active_window_not_terminal", "planner_calls": 0, "image_bytes": 0}

        # Strict negative guard: never blindly send ctrl+a + backspace to a terminal!
        if kind == "set_value":
            return {
                "ok": False,
                "status": "unsupported",
                "error": "terminal_not_editable_use_paste_or_terminal_run",
                "evidence": {"window_class": win.get("class", ""), "prevented_ctrl_a_backspace": True},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if ctx.runtime is None:
            return {"ok": False, "status": "unavailable", "error": "no_runtime", "planner_calls": 0, "image_bytes": 0}
        client = ctx.runtime.client
        executor = ctx.runtime.executor
        policy = getattr(executor, "policy", None)
        if policy is not None:
            allowed, reason = policy.check_command(intent)
            if not allowed:
                return {"ok": False, "status": "blocked", "error": f"policy_denied:{reason}"}
        if kind == "terminal_run" and policy is None:
            return {"ok": False, "status": "blocked", "error": "terminal_policy_required"}

        if kind == "paste":
            text = str(intent.get("text") or "")
            prev_clip = client.clipboard_get()
            if not client.clipboard_set(text):
                return {"ok": False, "status": "failed", "error": "clipboard_set_failed", "planner_calls": 0, "image_bytes": 0}
            try:
                await self._send_chord(executor, ["ctrl", "shift", "v"])
                if self.paste_settle_ms > 0:
                    await asyncio.sleep(self.paste_settle_ms / 1000.0)
            finally:
                if prev_clip is not None and client.clipboard_get() == text:
                    client.clipboard_set(prev_clip)
            return {
                "ok": True,
                "status": "completed_unverified",
                "evidence": {
                    "chord": "ctrl+shift+v",
                    "sigint_safe": True,
                    "char_count": len(text),
                    "elapsed_ms": round(monotonic_ms() - t0, 2),
                },
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if kind == "clipboard_read":
            copy_selection = intent.get("copy_selection", True)
            txt = client.clipboard_get()
            if copy_selection:
                before = txt
                await self._send_chord(executor, ["ctrl", "shift", "c"])
                # Clipboard ownership changes asynchronously. Returning the previous
                # contents as a new selection can disclose unrelated data.
                deadline = monotonic_ms() + 250
                while True:
                    await asyncio.sleep(0.025)
                    txt = client.clipboard_get()
                    if txt is not None and txt != before:
                        break
                    if monotonic_ms() >= deadline:
                        return {"ok": False, "status": "unverified", "error": "selection_copy_not_observed"}
            if txt is None:
                return {"ok": False, "status": "unavailable", "error": "clipboard_unavailable"}
            return {
                "ok": True,
                "status": "verified",
                "evidence": {"chord": "ctrl+shift+c" if copy_selection else "", "sigint_safe": True,
                             "text": txt, "char_count": len(txt)},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if kind == "terminal_run":
            command = str(intent.get("command") or intent.get("text") or "").strip()
            if not command:
                return {"ok": False, "status": "failed", "error": "terminal_run_requires_command", "planner_calls": 0, "image_bytes": 0}
            marker_file = intent.get("marker_file")
            before = None
            if marker_file:
                roots = policy.allowed_file_roots
                allowed, mf, reason = validate_readonly_path(marker_file, roots)
                if not allowed or mf is None:
                    return {"ok": False, "status": "blocked", "error": reason}
                try:
                    st = mf.stat()
                    before = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
                except FileNotFoundError:
                    pass
                except OSError:
                    return {"ok": False, "status": "failed", "error": "marker_stat_failed"}
            prev_clip = client.clipboard_get()
            if not client.clipboard_set(command):
                return {"ok": False, "status": "failed", "error": "clipboard_set_failed", "planner_calls": 0, "image_bytes": 0}
            try:
                await self._send_chord(executor, ["ctrl", "shift", "v"])
                if self.paste_settle_ms > 0:
                    await asyncio.sleep(self.paste_settle_ms / 1000.0)
                await self._send_chord(executor, ["enter"])
            finally:
                if prev_clip is not None and client.clipboard_get() == command:
                    client.clipboard_set(prev_clip)

            # A matching file left by an earlier command proves nothing about this invocation.
            expect_marker = str(intent.get("expect_marker") or "")
            if marker_file:
                timeout_s = float(intent.get("timeout_ms", 3000.0)) / 1000.0
                deadline = monotonic_ms() + timeout_s * 1000.0
                matched = False
                content = ""
                while monotonic_ms() <= deadline:
                    allowed, mf, reason = validate_readonly_path(marker_file, roots)
                    if not allowed or mf is None:
                        return {"ok": False, "status": "blocked", "error": reason}
                    try:
                        st = mf.stat()
                        current = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
                        if current != before and mf.is_file():
                            with mf.open("rb") as fh:
                                content = fh.read(MAX_FILE_READ_BYTES).decode("utf-8", errors="replace")
                            if not expect_marker or expect_marker in content:
                                matched = True
                                break
                    except OSError:
                        pass
                    await asyncio.sleep(0.02)
                return {
                    "ok": matched,
                    "status": "verified" if matched else "timed_out",
                    "evidence": {
                        "chord": "ctrl+shift+v+enter",
                        "sigint_safe": True,
                        "marker_matched": matched,
                        "output_len": len(content),
                    },
                    "error": "" if matched else f"terminal_marker_timeout:{expect_marker}",
                    "planner_calls": 0,
                    "image_bytes": 0,
                }

            return {
                "ok": True,
                "status": "executed_unverified",
                "evidence": {"chord": "ctrl+shift+v+enter", "sigint_safe": True},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        return {"ok": False, "status": "unsupported", "error": f"unsupported_terminal_intent:{kind}", "planner_calls": 0, "image_bytes": 0}
