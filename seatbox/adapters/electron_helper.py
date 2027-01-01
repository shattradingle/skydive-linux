"""Electron & WebView Hybrid Helper: CDP-first with active-window AT-SPI2 + adaptive slow-paste fallback (T0035)."""
from __future__ import annotations

import asyncio
import urllib.request
from typing import Any, Callable

from ..router import ActionContext, FALLTHROUGH_STATUSES
from ..timing import monotonic_ms
from .atspi_adapter import AtspiSemanticAdapter
from .browser_cdp import BrowserCdpAdapter, validate_cdp_url


def probe_cdp_port(cdp_url: str, *, timeout_s: float = 0.4) -> bool:
    """Quick loopback HTTP probe to check whether an Electron/Chromium CDP debug port is active."""
    ok, _ = validate_cdp_url(cdp_url)
    if not ok:
        return False
    base = cdp_url.strip().rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/json/version", timeout=timeout_s) as resp:
            return resp.status == 200
    except (OSError, ValueError):
        return False


class ElectronHybridHelper:
    """Coordinates CDP-first execution with scoped AT-SPI2 fallback & adaptive slow-paste settle."""

    def __init__(
        self,
        *,
        cdp_adapter: BrowserCdpAdapter | None = None,
        atspi_adapter: AtspiSemanticAdapter | None = None,
        paste_settle_max_ms: float = 250.0,
        paste_poll_ms: float = 15.0,
    ) -> None:
        self.cdp = cdp_adapter or BrowserCdpAdapter()
        self.atspi = atspi_adapter or AtspiSemanticAdapter()
        self.paste_settle_max_ms = float(paste_settle_max_ms)
        self.paste_poll_ms = float(paste_poll_ms)

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        """Try loopback CDP first if alive; otherwise fall back to active-window scoped AT-SPI2."""
        cdp_url = str(intent.get("cdp_url") or ctx.cdp_url or "").strip()
        if cdp_url and probe_cdp_port(cdp_url):
            res = await self.cdp.execute(intent, ctx)
            status = str(res.get("status") or "").lower()
            if res.get("ok") or status not in FALLTHROUGH_STATUSES:
                res.setdefault("evidence", {})
                res["evidence"]["electron_route"] = "cdp"
                return res

        # CDP unavailable or target absent in DOM -> fall back to active-window scoped AT-SPI2
        res_ax = await self.atspi.execute(intent, ctx)
        res_ax.setdefault("evidence", {})
        res_ax["evidence"]["electron_route"] = "atspi_fallback"
        return res_ax

    async def paste_with_adaptive_settle(
        self,
        text: str,
        *,
        set_clipboard: Callable[[str], bool],
        get_clipboard: Callable[[], str | None],
        send_paste: Callable[[], Any],
        read_field: Callable[[], Any],
        max_wait_ms: float | None = None,
    ) -> dict[str, Any]:
        """Paste into a slow Electron/WebView input and wait adaptively (up to 250 ms) before restoring clipboard.

        Prevents slow apps from reading restored stale clipboard data after Ctrl+V.
        """
        t0 = monotonic_ms()
        wait_budget = float(max_wait_ms if max_wait_ms is not None else self.paste_settle_max_ms)
        prev_clip = get_clipboard()
        if not set_clipboard(text):
            return {
                "ok": False,
                "status": "failed",
                "error": "clipboard_write_failed",
                "elapsed_ms": round(monotonic_ms() - t0, 2),
            }

        try:
            sent = send_paste()
            if asyncio.iscoroutine(sent):
                await sent

            deadline = monotonic_ms() + wait_budget
            polls = 0
            matched = False
            last_val = ""
            while True:
                polls += 1
                got = read_field()
                if asyncio.iscoroutine(got):
                    got = await got
                last_val = str(got or "")
                if last_val == text:
                    matched = True
                    break
                if monotonic_ms() >= deadline:
                    break
                await asyncio.sleep(max(0.005, self.paste_poll_ms / 1000.0))

            return {
                "ok": matched,
                "status": "verified" if matched else "unverified",
                "evidence": {
                    "exact_value_match": matched,
                    "polls": polls,
                    "settle_ms": round(monotonic_ms() - t0, 2),
                    "stale_clipboard_detected": bool(prev_clip and last_val == prev_clip and last_val != text),
                },
                "error": "" if matched else f"slow_paste_mismatch:got_len={len(last_val)}",
                "elapsed_ms": round(monotonic_ms() - t0, 2),
            }
        finally:
            # Restore prior clipboard ONLY AFTER target readback confirmed (or budget exhausted)
            if prev_clip is not None:
                set_clipboard(prev_clip)
