"""Interactive desktop confirmation dialog helper with fail-closed headless fallback."""
from __future__ import annotations
import logging

import asyncio
import os
import shutil
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .safety_guard import SafetyVerdict

ApprovalHandler = Callable[["SafetyVerdict"], Awaitable[bool]]

_REGISTERED_HANDLER: ApprovalHandler | None = None


def register_approval_handler(handler: ApprovalHandler | None) -> None:
    """Register a UI approval handler (e.g., GTK4 inline banner in `pip_cockpit`)."""
    global _REGISTERED_HANDLER
    _REGISTERED_HANDLER = handler


def has_gui_session() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY"))


async def _zenity_confirm(title: str, body: str, *, timeout_s: float = 60.0) -> bool:
    zenity = shutil.which("zenity")
    if not zenity or not has_gui_session():
        return False
    try:
        proc = await asyncio.create_subprocess_exec(
            zenity,
            "--question",
            "--no-markup",
            f"--title={title}",
            f"--text={body}",
            "--ok-label=Approve once",
            "--cancel-label=Block",
            "--default-cancel",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            rc = await asyncio.wait_for(proc.wait(), timeout=max(1.0, float(timeout_s)))
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return False
        return rc == 0
    except OSError:
        return False


async def request_user_approval(
    verdict: SafetyVerdict,
    *,
    ui_callback: ApprovalHandler | None = None,
    timeout_s: float = 60.0,
) -> bool:
    """Prompt the user before a flagged destructive action. Always fails closed on cancel/timeout/no GUI."""
    handler = ui_callback or _REGISTERED_HANDLER
    if handler is not None:
        try:
            return bool(await asyncio.wait_for(handler(verdict), timeout=max(1.0, float(timeout_s))))
        except Exception as exc:
            _log.debug("ignored fallback error in confirm_ui:%d: %s", 67, exc)
            return False

    term = verdict.matched_term or "consequential action"
    target = (verdict.target_label or verdict.action_type or "screen target").strip()[:160]
    body = (
        f"Seatbox paused before a flagged action.\n\n"
        f"Action: {verdict.action_type}\n"
        f"Matched: {term}\n"
        f"Target: {target}\n\n"
        f"Allow this single action?"
    )
    return await _zenity_confirm("Seatbox Review Pause", body, timeout_s=timeout_s)
