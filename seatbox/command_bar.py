"""Sleek dark-glass floating GTK3 desktop command/steering bar (`seatbox bar`) and headless-seat PiP viewer (`seatbox pip`)."""
from __future__ import annotations

import asyncio
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from .agenda import SteeringHub
from .chunk_planner import ChunkPlanner
from .fast_actor import default_abort_file
from .native_client import NativeWaylandClient
from .overlay import OverlayClient
from .pip_cockpit import run_pip_cockpit
from .safety_guard import ActionSafetyGuard


@dataclass
class ArmedReviewState:
    """Local 300ms-armed Review Pause confirmation gate immune to accidental clicks (DeskDive / Dive Makeup)."""

    instruction: str = ""
    mode: str = "live"
    approval_token: str = ""
    target: str = ""
    matched_term: str = ""
    arm_delay_ms: float = 300.0
    armed_at_monotonic: float = 0.0
    active: bool = False

    def open(
        self,
        *,
        instruction: str,
        mode: str,
        review_prompt: dict[str, Any],
        now: float | None = None,
    ) -> None:
        t_now = time.monotonic() if now is None else float(now)
        self.instruction = instruction
        self.mode = mode
        self.approval_token = str(review_prompt.get("approval_token") or "")
        self.target = str(review_prompt.get("target") or "")
        self.matched_term = str(review_prompt.get("matched_term") or "")
        self.armed_at_monotonic = t_now + (max(0.0, float(self.arm_delay_ms)) / 1000.0)
        self.active = bool(self.approval_token)

    def is_armed(self, *, now: float | None = None) -> bool:
        if not self.active or not self.approval_token:
            return False
        t_now = time.monotonic() if now is None else float(now)
        return t_now >= self.armed_at_monotonic

    def consume_approval(self, *, now: float | None = None) -> tuple[str, str, str] | None:
        """Consume and clear the pending approval if armed; returns `(instruction, mode, token)` or None."""
        if not self.is_armed(now=now):
            return None
        out = (self.instruction, self.mode, self.approval_token)
        self.clear()
        return out

    def clear(self) -> None:
        self.instruction = ""
        self.approval_token = ""
        self.target = ""
        self.matched_term = ""
        self.active = False


def run_command_bar(
    *,
    default_mode: str = "live",
    profile: str = "desktop",
    window_target: str = "",
    planner_url: str = "",
    planner_model: str = "",
    planner_api_key: str = "",
    use_overlay: bool = True,
    whisper_url: str = "",
) -> None:
    """Launch a floating Wayland text-command, PTT voice & mid-flight steering bar."""
    # Prevent GDK_SCALE=2 on HiDPI/Omarchy Hyprland setups from double-scaling the bar (OpenSky #984)
    os.environ.setdefault("GDK_SCALE", "1")
    os.environ.setdefault("GDK_DPI_SCALE", "1")
    if os.environ.get("SEATBOX_BAR_KEEP_GDK_SCALE", "").strip() not in ("1", "true", "yes"):
        os.environ["GDK_SCALE"] = "1"
    import gi

    gi.require_version("Gdk", "3.0")
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gdk, GLib, Gtk

    from .desktop_app import LocalWhisperPTT, format_receipt_status

    loop = asyncio.new_event_loop()
    client = NativeWaylandClient()
    overlay = OverlayClient() if use_overlay else None
    ptt = LocalWhisperPTT(whisper_url or None)
    planner = ChunkPlanner(
        client,
        overlay=overlay,
        safety=ActionSafetyGuard(review_mode="countdown_cancel", review_seconds=2.5),
        planner_url=planner_url or None,
        planner_api_key=planner_api_key or None,
        planner_model=planner_model or None,
        profile="realtime" if profile == "realtime" else "desktop",
        realtime=(profile == "realtime"),
    )
    state: dict[str, Any] = {"running": False, "last_esc": 0.0, "ready": False}
    review_state = ArmedReviewState(arm_delay_ms=300.0)

    def _bg_thread() -> None:
        asyncio.set_event_loop(loop)

        async def _boot() -> None:
            await client.start()
            if overlay is not None:
                await overlay.start()
            state["ready"] = True

        loop.run_until_complete(_boot())
        loop.run_forever()

    t = threading.Thread(target=_bg_thread, daemon=True)
    t.start()

    # Midnight Teal & Sand tokens (ui-craft compliant, 4pt/8pt spacing, >=12px floor, full states)
    css = b"""
    window { background-color: #0A1317; border: 1px solid #233742; border-radius: 12px; color: #EAF1F4; }
    entry {
      background-color: #192A32; color: #EAF1F4; border: 1px solid #2B4350;
      border-radius: 8px; padding: 8px 12px; font-size: 14px;
    }
    entry:focus { border: 2px solid #3EC6B8; }
    button {
      background-color: #192A32; color: #EAF1F4; border: 1px solid #2B4350;
      border-radius: 8px; padding: 8px 12px; font-weight: 500; font-size: 12px;
    }
    button:hover { background-color: #213742; border-color: #3EC6B8; }
    button:active { background-color: #142229; }
    button:focus { border: 2px solid #3EC6B8; }
    button:disabled { background-color: #111E24; color: #6B828E; border-color: #1D2E37; }
    button.stop-btn { background-color: #2A1418; color: #F9C5C7; border-color: #E56B6F; }
    button.stop-btn:hover { background-color: #3B1B20; }
    button.approve-btn { background-color: #3EC6B8; color: #071316; border-color: #3EC6B8; }
    button.approve-btn:hover { background-color: #54D4C7; }
    button.approve-btn:disabled { background-color: #111E24; color: #6B828E; border-color: #1D2E37; }
    box.review-strip {
      background-color: #261A12; border: 1px solid #E88D4F; border-radius: 8px; padding: 8px 12px;
    }
    label.review-lbl { color: #F7C6A1; font-size: 12px; font-weight: 500; }
    combobox button { padding: 4px 8px; }
    label.status-lbl { color: #9EB4BF; font-size: 12px; padding: 4px 4px; }
    """
    provider = Gtk.CssProvider()
    provider.load_from_data(css)
    Gtk.StyleContext.add_provider_for_screen(
        Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )

    win = Gtk.Window(title="Seatbox Bar")
    win.set_type_hint(Gdk.WindowTypeHint.DIALOG)
    win.set_decorated(False)
    win.set_keep_above(True)
    win.set_default_size(680, 108)
    win.set_size_request(520, 96)
    win.set_resizable(False)

    vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    vbox.set_margin_top(12)
    vbox.set_margin_bottom(8)
    vbox.set_margin_start(12)
    vbox.set_margin_end(12)

    steering_hub = SteeringHub()

    row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    entry = Gtk.Entry()
    entry.set_placeholder_text("Seatbox command or live steer (e.g. scroll down, click Apply, drag A to B)...")
    entry.set_hexpand(True)

    mode_combo = Gtk.ComboBoxText()
    for m_id, m_lbl in (("live", "Do it"), ("guide", "Show me"), ("dry_run", "Preview")):
        mode_combo.append(m_id, m_lbl)
    mode_combo.set_active_id(default_mode if default_mode in ("live", "dry_run", "guide") else "live")

    ptt_btn = Gtk.Button(label="Voice (CLI)")
    ptt_btn.set_sensitive(False)
    ptt_btn.set_tooltip_text(
        f"Local Whisper PTT ({ptt.base_url}) ready — inline mic button not yet wired; use `seatbox voice`"
        if ptt.is_available()
        else "Local Whisper (127.0.0.1:8093) offline — typing active"
    )

    stop_btn = Gtk.Button(label="Stop")
    stop_btn.get_style_context().add_class("stop-btn")

    status_lbl = Gtk.Label(label="Ready · Ctrl+Space toggle · Enter to run or steer mid-flight")
    status_lbl.get_style_context().add_class("status-lbl")
    status_lbl.set_xalign(0.0)

    review_strip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    review_strip.get_style_context().add_class("review-strip")
    review_lbl = Gtk.Label(label="")
    review_lbl.get_style_context().add_class("review-lbl")
    review_lbl.set_xalign(0.0)
    review_lbl.set_hexpand(True)
    approve_btn = Gtk.Button(label="Approve (arming...)")
    approve_btn.get_style_context().add_class("approve-btn")
    approve_btn.set_sensitive(False)
    deny_btn = Gtk.Button(label="Deny")
    deny_btn.get_style_context().add_class("stop-btn")
    review_strip.pack_start(review_lbl, True, True, 0)
    review_strip.pack_start(approve_btn, False, False, 0)
    review_strip.pack_start(deny_btn, False, False, 0)

    row.pack_start(entry, True, True, 0)
    row.pack_start(mode_combo, False, False, 0)
    row.pack_start(ptt_btn, False, False, 0)
    row.pack_start(stop_btn, False, False, 0)
    vbox.pack_start(row, False, False, 0)
    vbox.pack_start(review_strip, False, False, 0)
    vbox.pack_start(status_lbl, False, False, 0)
    win.add(vbox)

    def _set_status(msg: str) -> bool:
        status_lbl.set_text(msg)
        return False

    def _hide_review_strip() -> bool:
        review_state.clear()
        approve_btn.set_sensitive(False)
        approve_btn.set_label("Approve")
        review_strip.hide()
        return False

    def _arm_approve_button() -> bool:
        if review_state.is_armed():
            approve_btn.set_label("Approve")
            approve_btn.set_sensitive(True)
        return False

    def _show_review_strip(instruction: str, mode: str, rp: dict[str, Any]) -> bool:
        review_state.open(instruction=instruction, mode=mode, review_prompt=rp)
        term = review_state.matched_term or "sensitive action"
        tgt = review_state.target or instruction[:48]
        review_lbl.set_text(f"Review Pause ({term}): {tgt[:56]}")
        approve_btn.set_label("Approve (arming...)")
        approve_btn.set_sensitive(False)
        review_strip.show_all()
        GLib.timeout_add(int(review_state.arm_delay_ms), _arm_approve_button)
        return False

    def _run_instruction(text: str, mode: str, approval_token: str = "") -> None:
        state["running"] = True
        GLib.idle_add(_set_status, f"[{mode}] Running: {text}")

        async def _exec() -> None:
            try:
                reg = None
                if window_target and client.hypr.available:
                    w = client.hypr.find_window(window=window_target)
                    if w:
                        at, sz = w.get("at") or [0, 0], w.get("size") or [0, 0]
                        if int(sz[0]) > 0 and int(sz[1]) > 0:
                            reg = (int(at[0]), int(at[1]), int(sz[0]), int(sz[1]))
                if approval_token:
                    planner.safety.approval_token = approval_token
                res = await planner.execute(text, mode=mode, region=reg)
                if res.status == "blocked_safety" and res.review_prompt:
                    GLib.idle_add(_show_review_strip, text, mode, res.review_prompt)
                badge = format_receipt_status({
                    "status": res.status,
                    "verified": res.status == "verified",
                    "error": res.error,
                })
                summary = (
                    f"[{badge['badge']}] {res.status} ({res.route}, {res.total_ms:.0f} ms, {res.clicks_executed} clicks) — "
                    f"{res.reply or res.error}"
                )
                GLib.idle_add(_set_status, summary[:116])
            except Exception as exc:
                GLib.idle_add(_set_status, f"Error: {exc}")
            finally:
                planner.safety.approval_token = ""
                state["running"] = False

        asyncio.run_coroutine_threadsafe(_exec(), loop)

    def _do_abort(*_args: Any) -> None:
        planner.abort()
        p = default_abort_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{time.time():.6f}\n", encoding="utf-8")
        GLib.idle_add(_hide_review_strip)
        GLib.idle_add(_set_status, "Aborted — inputs released")

    def _on_approve(*_args: Any) -> None:
        consumed = review_state.consume_approval()
        if consumed is None or state["running"]:
            return
        instr, mode, token = consumed
        review_strip.hide()
        _run_instruction(instr, mode, approval_token=token)

    def _on_deny(*_args: Any) -> None:
        _hide_review_strip()
        if overlay is not None:
            asyncio.run_coroutine_threadsafe(overlay.clear(), loop)
        GLib.idle_add(_set_status, "Review denied — action blocked")

    def _on_activate(_widget: Any) -> None:
        text = entry.get_text().strip()
        if not text:
            return
        entry.set_text("")
        if state["running"]:
            async def _submit_busy() -> None:
                ev = await steering_hub.submit(text, mode=mode_combo.get_active_id() or "live")
                if ev.kind == "stopped_all":
                    _do_abort()
                elif ev.kind == "queued":
                    GLib.idle_add(_set_status, ev.detail)
                elif ev.kind == "dropped_previous":
                    GLib.idle_add(_set_status, ev.detail)
                else:
                    planner.steer(ev.task.goal if ev.task else text)
                    GLib.idle_add(_set_status, f"[{ev.kind}] {ev.detail}")

            asyncio.run_coroutine_threadsafe(_submit_busy(), loop)
            return
        _hide_review_strip()
        mode = mode_combo.get_active_id() or "live"
        asyncio.run_coroutine_threadsafe(steering_hub.submit(text, mode=mode), loop)
        _run_instruction(text, mode)

    def _on_key(_w: Any, ev: Any) -> bool:
        # Defect 5 fix: NEVER hijack Esc when idle unless explicitly double-tapped to dismiss a focused bar
        if ev.keyval == Gdk.KEY_Escape:
            if state["running"]:
                _do_abort()
                return True
            if review_state.active:
                _on_deny()
                return True
            now = time.monotonic()
            if (now - state["last_esc"]) < 0.55:
                Gtk.main_quit()
                return True
            state["last_esc"] = now
            GLib.idle_add(_set_status, "Idle · Press Esc again to hide bar")
            return False
        return False

    def _on_destroy(*_args: Any) -> None:
        async def _shutdown() -> None:
            if overlay is not None:
                await overlay.close()
            await client.close()
            loop.stop()

        asyncio.run_coroutine_threadsafe(_shutdown(), loop)
        Gtk.main_quit()

    entry.connect("activate", _on_activate)
    stop_btn.connect("clicked", _do_abort)
    approve_btn.connect("clicked", _on_approve)
    deny_btn.connect("clicked", _on_deny)
    win.connect("key-press-event", _on_key)
    win.connect("destroy", _on_destroy)
    win.show_all()
    review_strip.hide()
    entry.grab_focus()
    Gtk.main()


def run_seat_pip_viewer(
    wayland_display: str | list[str],
    *,
    width: int = 640,
    height: int = 440,
    fps: float = 30.0,
) -> None:
    """Open the interactive Multi-Seat PiP Cockpit (CAP_DIFF streaming + click-to-takeover + Baton Pass)."""
    run_pip_cockpit(wayland_display, width=width, height=height, fps=fps)
