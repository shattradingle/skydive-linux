"""Desktop input executor backed by the native Wayland client and clipboard."""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from .adapters.atspi_adapter import AtspiSemanticAdapter
from .adapters.browser_cdp import BrowserCdpAdapter
from .adapters.electron_helper import ElectronHybridHelper
from .adapters.terminal_adapter import TerminalAdapter, is_terminal_window
from .adapters.vision_pointing import VisionPointingAdapter
from .adapters.visual_tracker import VisualTrackerAdapter
from .ax_tree import ACTIONABLE_ROLES, TOGGLE_ROLES, AXTreeDiffer
from .contracts import (
    is_idempotent_recoverable,
    is_irreversible_action,
    make_batch_result,
    make_job_receipt,
    validate_action,
    validate_batch,
)
from .input_guard import ClickPacing, InputGuard, UserInputConflict
from .keymap import CHAR_TO_KEY, MOD_SHIFT, SYMBOLIC_HOTKEYS, parse_key_spec
from .native_client import NativeWaylandClient
from .navigation import _semantic_signature, run_scroll_until
from .policy import SecurityPolicy
from .predicates import PredicateContext, confirm_activation, evaluate_predicate, evaluate_predicate_sync, validate_predicate_spec
from .router import ActionContext, ActionRouter
from .seat_apps import SeatAppLauncher
from .timing import AVASTiming, FrameSubmissionFence, monotonic_ms
from .vfs import TaskVFS


_ROUTED_ACTIONS = frozenset({
    "select_option", "set_numeric", "grab_focus", "navigate", "read_value", "locate",
    "set_input_files", "terminal_run",
})


def _resolve_chord_spec(cmd: dict[str, Any], *, symbolic: bool = False) -> list[str] | str:
    """Resolve key/keys/name fields from a press or hotkey command into a chord spec."""
    raw = cmd.get("keys")
    if raw is None:
        raw = cmd.get("name") if symbolic and cmd.get("name") is not None else cmd.get("key")
    if raw is None and symbolic:
        raw = cmd.get("key")
    if isinstance(raw, list):
        parts = [str(k).strip() for k in raw if str(k).strip()]
        if not parts:
            return ""
        if symbolic and len(parts) == 1 and parts[0] in SYMBOLIC_HOTKEYS:
            return SYMBOLIC_HOTKEYS[parts[0]]
        return parts
    if isinstance(raw, str):
        if raw == " ":
            return " "
        val = raw.strip()
        if not val:
            return ""
        return SYMBOLIC_HOTKEYS.get(val, val) if symbolic else val
    return ""


class TextInputError(RuntimeError):
    """Raised when exact text delivery cannot be guaranteed."""


def can_type_via_keys(text: str) -> tuple[bool, list[str]]:
    """Return (all_mappable, unmappable_chars) for US QWERTY virtual-keyboard events."""
    bad: list[str] = []
    seen: set[str] = set()
    for ch in text:
        if ch not in CHAR_TO_KEY and ch not in seen:
            seen.add(ch)
            bad.append(ch)
    return len(bad) == 0, bad


@dataclass
class ExecutorSettings:
    cursor_speed: str = "fast"          # "deliberate" (2600) | "balanced" (5200) | "fast" | "instant"
    press_ms: float = 1.0               # key/button down->up hold duration
    text_event_ms: float = 0.25         # Seatbox default: 0.25ms per char
    instant_paste_threshold: int = 24   # use clipboard paste for strings >= N chars or non-ASCII
    clipboard_restore_delay_ms: float = 120.0  # allow slow Electron/XWayland apps to read Ctrl+V before restore
    prefer_atspi_direct: bool = True    # use direct AT-SPI EditableText/Action before keyboard/pointer fallback
    collapse_sleep_max_ms: float = 400.0
    coord_space: str = "normalized"     # "normalized" (0..1000) | "screen" (logical pixels)
    keep_below_menubar_px: int = 0
    avoid_dock_px: int = 0


class DesktopExecutor:
    """Executes Seatbox-style desktop actions with sub-millisecond Wayland virtual input."""

    def __init__(
        self,
        client: NativeWaylandClient,
        timing: AVASTiming | None = None,
        fence: FrameSubmissionFence | None = None,
        guard: InputGuard | None = None,
        pacing: ClickPacing | None = None,
        ax: AXTreeDiffer | None = None,
        vfs: TaskVFS | None = None,
        settings: ExecutorSettings | None = None,
        policy: SecurityPolicy | None = None,
        dom_provider: Any = None,
        cdp_url: str | None = None,
    ) -> None:
        self.client = client
        self.timing = timing or AVASTiming()
        self.fence = fence or FrameSubmissionFence()
        self.guard = guard or InputGuard()
        self.pacing = pacing or ClickPacing()
        self.ax = ax or AXTreeDiffer()
        self.vfs = vfs or TaskVFS()
        self.settings = settings or ExecutorSettings()
        self.policy = policy or SecurityPolicy()
        self.dom_provider = dom_provider
        self.cdp_url = cdp_url
        self.runtime: Any = None
        self.browser = BrowserCdpAdapter(policy=self.policy)
        atspi = AtspiSemanticAdapter(self.ax)
        self.electron = ElectronHybridHelper(cdp_adapter=self.browser, atspi_adapter=atspi)
        pointing = VisionPointingAdapter()
        self.router = ActionRouter([
            TerminalAdapter(), self.browser, atspi,
            VisualTrackerAdapter(pointing_adapter=pointing), pointing,
        ])
        self.cursor_x: int = client.width // 2
        self.cursor_y: int = client.height // 2
        self._synced_cursor: bool = False

    def _to_screen_xy(self, x: float, y: float, space: str | None = None) -> tuple[int, int]:
        mode = space or self.settings.coord_space
        w = max(1, self.client.width)
        h = max(1, self.client.height)
        if mode == "normalized":
            sx = int(round(max(0.0, min(1000.0, float(x))) / 1000.0 * (w - 1)))
            sy = int(round(max(0.0, min(1000.0, float(y))) / 1000.0 * (h - 1)))
        else:
            sx = int(round(max(0.0, min(float(w - 1), float(x)))))
            sy = int(round(max(0.0, min(float(h - 1), float(y)))))
        if self.settings.keep_below_menubar_px > 0:
            sy = max(sy, self.settings.keep_below_menubar_px)
        if self.settings.avoid_dock_px > 0:
            sy = min(sy, h - 1 - self.settings.avoid_dock_px)
        return sx, sy

    def _resolve_target_xy(self, cmd: dict[str, Any]) -> tuple[int, int] | None:
        if "element_id" in cmd and cmd["element_id"] is not None:
            node = self.ax.get_element(int(cmd["element_id"]))
            if node and node.center():
                return node.center()
            raise ValueError(f"AX element_id {cmd['element_id']} not found or has no bounds")
        if "x" in cmd and "y" in cmd:
            return self._to_screen_xy(cmd["x"], cmd["y"], cmd.get("coord_space"))
        return None

    def _active_window_addr(self) -> str | None:
        if not self.client.hypr.available:
            return None
        fn = getattr(self.client.hypr, "active_window", None)
        if not callable(fn):
            return None
        win = fn() or {}
        addr = str(win.get("address") or "").strip()
        return addr or None

    async def sync_after_focus(
        self,
        expected_addr: str | None = None,
        *,
        settle_ms: float = 40.0,
    ) -> dict[str, Any]:
        """Synchronize synthetic cursor & expected window after an intentional focus/workspace change."""
        active: dict[str, Any] = {}
        if self.client.hypr.available:
            if expected_addr and settle_ms > 0:
                deadline = monotonic_ms() + settle_ms
                while True:
                    cur = self._active_window_addr()
                    if not cur or cur.lower() == expected_addr.lower() or monotonic_ms() >= deadline:
                        break
                    await asyncio.sleep(0.005)
            pos_fn = getattr(self.client.hypr, "cursor_pos", None)
            pos = pos_fn() if callable(pos_fn) else None
            if pos is not None:
                self.cursor_x, self.cursor_y = int(pos[0]), int(pos[1])
                self.guard.mark_synthetic_cursor(self.cursor_x, self.cursor_y)
                self._synced_cursor = True
            win_fn = getattr(self.client.hypr, "active_window", None)
            active = (win_fn() or {}) if callable(win_fn) else {}
        win_addr = expected_addr or str(active.get("address") or "").strip() or None
        self.guard.mark_synthetic_window(win_addr)
        return {
            "cursor": [self.cursor_x, self.cursor_y],
            "active_window": (
                {"address": active.get("address"), "class": active.get("class"), "title": active.get("title")}
                if active
                else None
            ),
        }

    async def _guard_check(self, kind: str = "pointer", *, check_focus: bool = False) -> None:
        if not self.guard.enabled:
            return
        pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
        if pos is not None and not self._synced_cursor:
            self.cursor_x, self.cursor_y = pos
            self.guard.mark_synthetic_cursor(self.cursor_x, self.cursor_y)
            self._synced_cursor = True
        actual_win = self._active_window_addr() if (check_focus or self.guard.expected_window_addr) else None
        try:
            self.guard.check_or_raise(pos, kind=kind, actual_window_addr=actual_win)
        except UserInputConflict:
            await self.release_all()
            self.fence.advance()
            raise

    async def release_all(self) -> dict[str, int]:
        native_release = getattr(self.client, "release_all", None)
        proc_running = (not hasattr(self.client, "proc")) or (getattr(self.client, "proc", None) is not None)
        if callable(native_release) and proc_running:
            nb_guard = len(self.guard.held_buttons)
            nk_guard = len(self.guard.held_keys)
            had_mods = bool(self.guard.held_mods)
            try:
                res = (await native_release()) or {}
                self.guard.held_buttons.clear()
                self.guard.held_keys.clear()
                self.guard.held_mods = 0
                return {
                    "buttons": max(nb_guard, int(res.get("buttons_released", 0))),
                    "keys": max(nk_guard, int(res.get("keys_released", 0))),
                    "mods": 1 if (had_mods or bool(res.get("mods_cleared"))) else 0,
                }
            except (OSError, RuntimeError, ValueError):
                pass
        return await self.guard.release_all(
            release_btn=lambda b: self.client.button(b, False),
            release_key=lambda k: self.client.key(k, False),
            clear_mods=lambda: self.client.modifiers(0),
        )

    async def move_pointer(
        self,
        tx: int,
        ty: int,
        speed: str | None = None,
        *,
        poll_guard: bool = False,
        guard_kind: str = "pointer",
        check_focus: bool = False,
    ) -> None:
        sp = speed or self.settings.cursor_speed
        speed_px = {"deliberate": 2600.0, "balanced": 5200.0}.get(sp)
        if speed_px is None:
            if poll_guard:
                await self._guard_check(guard_kind, check_focus=check_focus)
            await self.client.move_abs(tx, ty)
            self.cursor_x, self.cursor_y = tx, ty
            self.guard.mark_synthetic_cursor(tx, ty)
            return

        ox, oy = self.cursor_x, self.cursor_y
        dist = math.hypot(tx - ox, ty - oy)
        if dist < 2.0:
            if poll_guard:
                await self._guard_check(guard_kind, check_focus=check_focus)
            await self.client.move_abs(tx, ty)
            self.cursor_x, self.cursor_y = tx, ty
            self.guard.mark_synthetic_cursor(tx, ty)
            return

        # Seatbox exact local move duration & critically-damped spring easing curve
        dur_s = (math.log1p(dist / 100.0) * 600.0 / 1.980028280789744) / speed_px
        steps = max(2, min(20, int(dur_s / 0.006)))
        step_sleep = dur_s / steps
        for i in range(1, steps + 1):
            if poll_guard:
                await self._guard_check(guard_kind, check_focus=check_focus)
            t = i / steps
            e = (1.0 - (1.0 + 7.0 * t) * math.exp(-7.0 * t)) / 0.9927049442755639
            nx = int(round(ox + (tx - ox) * e))
            ny = int(round(oy + (ty - oy) * e))
            await self.client.move_abs(nx, ny)
            self.cursor_x, self.cursor_y = nx, ny
            self.guard.mark_synthetic_cursor(nx, ny)
            if i < steps and step_sleep > 0.0005:
                await asyncio.sleep(step_sleep)

    async def type_text(self, text: str, instant_paste: bool | None = None) -> None:
        if not text:
            return
        all_mappable, bad_chars = can_type_via_keys(text)
        use_paste = instant_paste
        if use_paste is None:
            use_paste = (not all_mappable) or (len(text) >= self.settings.instant_paste_threshold)

        if not self.policy.allow_clipboard:
            if instant_paste or not all_mappable:
                raise TextInputError("clipboard_disabled_by_policy")
            use_paste = False

        if use_paste is False and not all_mappable:
            preview = ",".join(repr(c) for c in bad_chars[:4])
            raise TextInputError(f"unmappable_characters: cannot type {preview} via key events")

        if use_paste:
            window = await self._focused_window()
            chord = ["ctrl", "shift", "v"] if is_terminal_window(window) else ["ctrl", "v"]
            prev_clip = self.client.clipboard_get()
            if self.client.clipboard_set(text):
                try:
                    await self.press_chord(chord)
                    delay_s = max(0.0, self.settings.clipboard_restore_delay_ms / 1000.0)
                    if delay_s > 0:
                        await asyncio.sleep(delay_s)
                finally:
                    if prev_clip is not None and self.client.clipboard_get() == text:
                        self.client.clipboard_set(prev_clip)
                return
            if instant_paste is True or not all_mappable:
                raise TextInputError("clipboard_unavailable: cannot deliver exact text without clipboard")

        delay = max(0.0, self.settings.text_event_ms / 1000.0)
        deadline = asyncio.get_running_loop().time()
        for ch in text:
            mapping = CHAR_TO_KEY.get(ch)
            if not mapping:
                raise TextInputError(f"unmappable_characters: {ch!r}")
            code, need_shift = mapping
            if need_shift:
                await self.client.modifiers(MOD_SHIFT)
                self.guard.held_mods = MOD_SHIFT
            try:
                await self.client.key(code, True)
                self.guard.held_keys.add(code)
                try:
                    await self.client.key(code, False)
                finally:
                    self.guard.held_keys.discard(code)
            finally:
                if need_shift:
                    await self.client.modifiers(0)
                    self.guard.held_mods = 0
            if delay > 0:
                # Pace against an absolute deadline so event-loop wakeup rounding
                # does not accumulate once per character.
                deadline += delay
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining > 0:
                    await asyncio.sleep(remaining)

    async def press_chord(self, keys: list[str] | str, hold_ms: float | None = None) -> None:
        mods, main_code = parse_key_spec(keys)
        if not mods and main_code is None:
            raise ValueError(f"Empty key/hotkey specification: {keys!r}")
        mod_mask = 0
        pressed_mods: list[int] = []
        try:
            for code, mask in mods:
                mod_mask |= mask
                await self.client.key(code, True)
                self.guard.held_keys.add(code)
                pressed_mods.append(code)
            if mod_mask:
                await self.client.modifiers(mod_mask)
                self.guard.held_mods = mod_mask
            if main_code is not None and not (len(mods) == 1 and mods[0][0] == main_code):
                await self.client.key(main_code, True)
                self.guard.held_keys.add(main_code)
                try:
                    await asyncio.sleep((hold_ms if hold_ms is not None else self.settings.press_ms) / 1000.0)
                finally:
                    await self.client.key(main_code, False)
                    self.guard.held_keys.discard(main_code)
            elif hold_ms:
                await asyncio.sleep(hold_ms / 1000.0)
        finally:
            if mod_mask:
                await self.client.modifiers(0)
                self.guard.held_mods = 0
            for code in reversed(pressed_mods):
                await self.client.key(code, False)
                self.guard.held_keys.discard(code)

    async def _run_click(self, kind: str, cmd: dict[str, Any]) -> None:
        await self._guard_check("click")
        xy = self._resolve_target_xy(cmd)
        if xy is not None:
            await self.move_pointer(xy[0], xy[1], cmd.get("speed"))
        btn = str(cmd.get("button") or (
            "right" if kind == "right_click" else "middle" if kind == "middle_click" else "left"
        ))
        count = int(cmd.get("count") or (2 if kind == "double_click" else 1))
        for i in range(count):
            await self.client.button(btn, True)
            self.guard.held_buttons.add(btn)
            try:
                if self.settings.press_ms > 0:
                    await asyncio.sleep(self.settings.press_ms / 1000.0)
            finally:
                await self.client.button(btn, False)
                self.guard.held_buttons.discard(btn)
            if i + 1 < count:
                await asyncio.sleep(0.035)

    async def _run_drag(self, cmd: dict[str, Any]) -> None:
        await self._guard_check("click")
        frm = cmd.get("from") or [cmd.get("from_x", self.cursor_x), cmd.get("from_y", self.cursor_y)]
        to = cmd.get("to") or [cmd.get("to_x"), cmd.get("to_y")]
        fx, fy = self._to_screen_xy(frm[0], frm[1], cmd.get("coord_space"))
        tx, ty = self._to_screen_xy(to[0], to[1], cmd.get("coord_space"))
        btn = str(cmd.get("button", "left"))
        self.guard.mark_synthetic_window(self._active_window_addr())
        await self.move_pointer(fx, fy, "fast")
        await self.client.button(btn, True)
        self.guard.held_buttons.add(btn)
        try:
            await asyncio.sleep(0.02)
            await self.move_pointer(
                tx,
                ty,
                cmd.get("speed", "balanced"),
                poll_guard=True,
                guard_kind="click",
                check_focus=True,
            )
            await asyncio.sleep(0.02)
        finally:
            if btn in self.guard.held_buttons:
                await self.client.button(btn, False)
                self.guard.held_buttons.discard(btn)
            self.guard.mark_synthetic_window(None)

    async def _run_hold_or_release(self, kind: str, cmd: dict[str, Any]) -> None:
        down = kind == "hold"
        if down:
            await self._guard_check("click" if "button" in cmd else "keyboard")
        if "button" in cmd:
            b = str(cmd["button"])
            await self.client.button(b, down)
            (self.guard.held_buttons.add if down else self.guard.held_buttons.discard)(b)
        elif "key" in cmd:
            _, main_code = parse_key_spec(str(cmd["key"]))
            if main_code is not None:
                await self.client.key(main_code, down)
                (self.guard.held_keys.add if down else self.guard.held_keys.discard)(main_code)
        elif not down:
            await self.release_all()

    def _run_vfs(self, cmd: dict[str, Any], vfs: TaskVFS | None = None) -> dict[str, Any]:
        target_vfs = vfs if vfs is not None else self.vfs
        op = str(cmd.get("op", "list"))
        if op == "list":
            return {"ok": True, "files": target_vfs.list(str(cmd.get("prefix", "")))}
        if op == "read":
            return target_vfs.read(str(cmd["path"]), int(cmd.get("offset", 0)), int(cmd.get("limit", 200)))
        if op == "write":
            return target_vfs.write(str(cmd["path"]), str(cmd.get("content", "")))
        if op == "append":
            return target_vfs.append(str(cmd["path"]), str(cmd.get("content", "")))
        if op == "search":
            return {"ok": True, "hits": target_vfs.search(str(cmd.get("text", "")), int(cmd.get("limit", 20)))}
        if op == "patch":
            return target_vfs.patch(str(cmd["path"]), str(cmd["old"]), str(cmd["new"]))
        return {"ok": False, "error": f"unknown vfs op: {op}"}

    def _check_geometry(self) -> tuple[bool, str]:
        check_geom = getattr(self.client, "check_supported_geometry", None)
        if callable(check_geom):
            return check_geom()
        return True, ""

    def _preflight_set_value(
        self,
        target_val: str,
        *,
        app_filter: str | None,
        target_name: str | None,
        element_id: int | None,
        allow_unfocused_direct: bool = False,
    ) -> tuple[Any | None, dict[str, Any] | None]:
        def _fail(status: str, error: str) -> dict[str, Any]:
            return {
                "ok": False, "status": status, "type": "set_value",
                "predicate": "exact_value_match", "matched": False,
                "error": error, "value_length": len(target_val),
            }

        g_ok, g_err = self._check_geometry()
        if not g_ok:
            return None, _fail("unsupported", g_err)

        rb = self.ax.read_editable_value(
            app_filter=app_filter,
            target_name=target_name,
            element_id=element_id,
            require_focused=not allow_unfocused_direct,
        )
        if rb.status == "unavailable":
            return None, _fail("unsupported", rb.error or "readback_unavailable")
        if rb.status in ("absent", "ambiguous", "protected"):
            return None, _fail(rb.status, rb.error or rb.status)
        if rb.status == "inaccessible" or not rb.editable:
            return None, _fail("unsupported", rb.error or "target_not_editable")
        if not rb.focused and not allow_unfocused_direct:
            return None, _fail("blocked", "target_not_focused")
        return rb, None

    async def _replace_focused_field(self, cmd: dict[str, Any], text: str) -> None:
        """Prepare delivery before selecting the old value. Never delete it to prepare for a paste."""
        mappable, _ = can_type_via_keys(text)
        paste = cmd.get("instant_paste")
        if text and paste is None:
            paste = not mappable or len(text) >= self.settings.instant_paste_threshold
        if not self.policy.allow_clipboard:
            if not mappable or cmd.get("instant_paste"):
                raise TextInputError("clipboard_disabled_by_policy")
            paste = False
        if paste and text:
            async def replace():
                await self._guard_check("keyboard", check_focus=True)
                await self.press_chord(["ctrl", "a"])
                await self.press_chord(["ctrl", "v"])

            def read():
                post = self.ax.read_editable_value(
                    app_filter=cmd.get("app"), target_name=cmd.get("target") or cmd.get("name"),
                    element_id=cmd.get("element_id"), require_focused=False,
                )
                return post.value if post.status in ("ok", "empty") and not post.truncated else None

            result = await self.electron.paste_with_adaptive_settle(
                text, set_clipboard=self.client.clipboard_set, get_clipboard=self.client.clipboard_get,
                send_paste=replace, read_field=read,
            )
            if result["status"] != "failed":
                return  # Always perform the final independent readback, even after a slow paste.
            if cmd.get("instant_paste") or not mappable:
                raise TextInputError("clipboard_unavailable")
        if not mappable:
            raise TextInputError("unmappable_characters")
        await self.press_chord(["ctrl", "a"])
        if text:
            await self.type_text(text, instant_paste=False)
        else:
            await self.press_chord("backspace")

    async def _run_set_value(self, cmd: dict[str, Any], t0: float) -> dict[str, Any]:
        """Verified field replacement contract: observe -> resolve -> guard -> apply -> verify."""
        target_val = str(cmd["value"])
        target_name = cmd.get("target") or cmd.get("name")
        element_id = cmd.get("element_id")
        app_filter = cmd.get("app")
        verify_retries = max(1, int(cmd.get("verify_retries", 5)))
        verify_delay_s = max(0.0, float(cmd.get("verify_poll_ms", 15.0)) / 1000.0)
        want_direct = bool(self.settings.prefer_atspi_direct and cmd.get("prefer_atspi_direct", True))
        has_explicit_target = bool(target_name or element_id is not None or app_filter)

        await self._guard_check("keyboard")
        rb, err_res = self._preflight_set_value(
            target_val,
            app_filter=app_filter,
            target_name=target_name,
            element_id=element_id,
            allow_unfocused_direct=want_direct and has_explicit_target,
        )
        if err_res is not None:
            return err_res
        assert rb is not None

        if rb.value == target_val and not rb.truncated:
            return self._finish_action(t0, {
                "ok": True, "status": "verified", "type": "set_value", "route": "already_exact",
                "predicate": "exact_value_match", "matched": True,
                "skipped_write": True, "attempts": 0,
                "value_length": len(target_val), "exec_ms": round(monotonic_ms() - t0, 2),
            })

        await self._guard_check("keyboard")
        route = "keyboard_paste"
        used_direct = False
        if want_direct:
            direct = self.ax.set_editable_text(
                value=target_val,
                app_filter=app_filter,
                target_name=target_name,
                element_id=element_id,
                require_focused=not has_explicit_target,
            )
            if not direct.ok and direct.status != "unsupported":
                return {
                    "ok": False, "status": direct.status, "type": "set_value", "route": "atspi_editable_text",
                    "predicate": "exact_value_match", "matched": False,
                    "error": direct.error or direct.status, "value_length": len(target_val),
                }
            if direct.ok:
                used_direct = True
                route = "atspi_editable_text"

        if not used_direct:
            if not rb.focused:
                return {
                    "ok": False, "status": "blocked", "type": "set_value", "route": route,
                    "predicate": "exact_value_match", "matched": False,
                    "error": "target_not_focused", "value_length": len(target_val),
                }
            try:
                await self._replace_focused_field(cmd, target_val)
            except TextInputError as exc:
                return {
                    "ok": False, "status": "failed", "type": "set_value", "route": route,
                    "predicate": "exact_value_match", "matched": False,
                    "error": str(exc), "value_length": len(target_val),
                }

        matched = False
        attempts = 0
        last_status = "unverified"
        for attempt in range(1, verify_retries + 1):
            attempts = attempt
            post = self.ax.read_editable_value(
                app_filter=app_filter, target_name=target_name, element_id=element_id, require_focused=False,
            )
            last_status = post.status
            if post.status in ("ok", "empty") and not post.truncated and post.value == target_val:
                matched = True
                break
            if attempt < verify_retries and verify_delay_s > 0:
                await asyncio.sleep(verify_delay_s)

        dt = round(monotonic_ms() - t0, 2)
        if matched:
            return self._finish_action(t0, {
                "ok": True, "status": "verified", "type": "set_value", "route": route,
                "predicate": "exact_value_match", "matched": True,
                "skipped_write": False, "attempts": attempts,
                "value_length": len(target_val), "exec_ms": dt,
            })
        return {
            "ok": False, "status": "unverified", "type": "set_value", "route": route,
            "predicate": "exact_value_match", "matched": False,
            "skipped_write": False, "attempts": attempts,
            "readback_status": last_status, "value_length": len(target_val),
            "error": "readback_mismatch_or_unverified", "exec_ms": dt,
        }

    def _find_ax_matches(
        self,
        *,
        target: str | None = None,
        element_id: int | None = None,
        app_filter: str | None = None,
        prefer_actionable: bool = False,
    ) -> list[Any] | None:
        snapshot = self.ax.snapshot_atspi(app_filter=app_filter, disable_diff=True)
        if snapshot.get("mode") == "unavailable" or snapshot.get("truncated"):
            return None
        if element_id is not None:
            node = self.ax.get_element(int(element_id))
            return [node] if node is not None else []
        if not target:
            return []
        tl = target.strip().lower()
        nodes = self.ax.all_nodes()
        exact = [n for n in nodes if n.name.strip().lower() == tl]
        matches = exact or [n for n in nodes if tl in n.name.strip().lower()]
        if prefer_actionable and len(matches) > 1:
            actionable = [n for n in matches if n.role.lower() in ACTIONABLE_ROLES]
            if actionable:
                return actionable
        return matches

    @property
    def browser_url(self) -> str | None:
        seat = getattr(self.runtime, "seat", None)
        if seat is not None:
            port = getattr(seat, "cdp_port", None)
            return f"http://127.0.0.1:{int(port)}" if port else None
        return self.cdp_url

    def _predicate_context(self, *, prev_window_addr: str = "") -> PredicateContext:
        return PredicateContext(
            client=self.client,
            ax=self.ax,
            find_ax_matches=self._find_ax_matches,
            dom_provider=self.dom_provider,
            browser=self.browser,
            prev_window_addr=prev_window_addr,
            cdp_url=self.browser_url,
            allowed_file_roots=self.policy.allowed_file_roots,
        )

    def _eval_predicate(self, predicate: str, cmd: dict[str, Any], *, prev_window_addr: str = "") -> bool:
        ctx = self._predicate_context(prev_window_addr=prev_window_addr)
        return evaluate_predicate_sync(predicate, cmd, ctx)

    async def _eval_predicate_async(self, predicate: str, cmd: dict[str, Any], *, prev_window_addr: str = "") -> bool:
        ctx = self._predicate_context(prev_window_addr=prev_window_addr)
        return await evaluate_predicate(predicate, cmd, ctx)

    async def _run_activate(self, cmd: dict[str, Any], t0: float) -> dict[str, Any]:
        await self._guard_check("click")
        target = cmd.get("target") or cmd.get("name")
        element_id = cmd.get("element_id")
        app_filter = cmd.get("app")
        prev_win = self.client.hypr.active_window() if self.client.hypr.available else {}
        prev_addr = str(prev_win.get("address") or "")

        route = "pointer_click"
        if target or element_id is not None:
            matches = self._find_ax_matches(
                target=target, element_id=element_id, app_filter=app_filter, prefer_actionable=True,
            )
            if matches is None:
                return {"ok": False, "status": "unavailable", "type": "activate", "error": "incomplete_ax_snapshot"}
            if not matches:
                return {"ok": False, "status": "absent", "type": "activate", "error": f"target_absent:{target or element_id}"}
            if len(matches) > 1:
                return {"ok": False, "status": "ambiguous", "type": "activate", "match_count": len(matches), "error": f"target_ambiguous:{target}"}
            node = matches[0]
            if "disabled" in node.states:
                return {"ok": False, "status": "blocked", "type": "activate", "error": f"target_disabled:{node.name}"}
            center = node.center()
            used_direct = False
            if self.settings.prefer_atspi_direct and (cmd.get("prefer_semantic", False) or center is None):
                direct = self.ax.do_default_action(
                    app_filter=app_filter, target_name=target, element_id=element_id,
                )
                if not direct.ok and direct.status != "unsupported":
                    return {"ok": False, "status": direct.status, "type": "activate", "route": "atspi_action", "error": direct.error or direct.status}
                if direct.ok:
                    used_direct = True
                    route = "atspi_action"
            if not used_direct:
                if center is None:
                    return {"ok": False, "status": "unsupported", "type": "activate", "error": "target_has_no_valid_bounds"}
                await self._run_click("click", {"x": center[0], "y": center[1], "coord_space": "screen"})
        elif "x" in cmd and "y" in cmd:
            await self._run_click("click", cmd)
        else:
            return {"ok": False, "status": "failed", "type": "activate", "error": "activate requires target, element_id, or x/y"}

        result = {"ok": True, "status": "executed_unverified", "type": "activate", "route": route}
        await confirm_activation(cmd, result, self._predicate_context(prev_window_addr=prev_addr))
        result["exec_ms"] = round(monotonic_ms() - t0, 2)
        return self._finish_action(t0, result)

    async def _run_ensure_checked(self, cmd: dict[str, Any], t0: float) -> dict[str, Any]:
        await self._guard_check("click")
        target = cmd.get("target") or cmd.get("name")
        element_id = cmd.get("element_id")
        app_filter = cmd.get("app")
        desired = bool(cmd.get("checked", True))

        matches = self._find_ax_matches(target=target, element_id=element_id, app_filter=app_filter)
        if matches is None:
            return {"ok": False, "status": "unavailable", "type": "ensure_checked", "error": "incomplete_ax_snapshot"}
        if not matches:
            return {"ok": False, "status": "absent", "type": "ensure_checked", "error": f"target_absent:{target or element_id}"}
        if len(matches) > 1:
            return {"ok": False, "status": "ambiguous", "type": "ensure_checked", "match_count": len(matches), "error": f"target_ambiguous:{target}"}
        node = matches[0]
        if "disabled" in node.states:
            return {"ok": False, "status": "blocked", "type": "ensure_checked", "error": f"target_disabled:{node.name}"}

        if node.role.lower() not in TOGGLE_ROLES and "checked" not in node.states:
            return {"ok": False, "status": "unsupported", "type": "ensure_checked", "error": "not_toggleable"}
        is_checked = "checked" in node.states
        if is_checked == desired:
            return self._finish_action(t0, {
                "ok": True,
                "status": "verified",
                "type": "ensure_checked",
                "checked": desired,
                "skipped_click": True,
                "exec_ms": round(monotonic_ms() - t0, 2),
            })

        center = node.center()
        if center is None:
            return {"ok": False, "status": "unsupported", "type": "ensure_checked", "error": "target_has_no_valid_bounds"}
        await self._run_click("click", {"x": center[0], "y": center[1], "coord_space": "screen"})

        verify_retries = max(1, int(cmd.get("verify_retries", 5)))
        poll_s = max(0.002, float(cmd.get("verify_poll_ms", 15.0)) / 1000.0)
        for attempt in range(verify_retries):
            fresh = self._find_ax_matches(target=target, element_id=element_id, app_filter=app_filter)
            if (fresh and len(fresh) == 1 and fresh[0].native_key == node.native_key
                    and fresh[0].role == node.role and "disabled" not in fresh[0].states
                    and (fresh[0].role.lower() in TOGGLE_ROLES or "checked" in fresh[0].states)
                    and ("checked" in fresh[0].states) == desired):
                return self._finish_action(t0, {
                    "ok": True,
                    "status": "verified",
                    "type": "ensure_checked",
                    "checked": desired,
                    "skipped_click": False,
                    "attempts": attempt + 1,
                    "exec_ms": round(monotonic_ms() - t0, 2),
                })
            if attempt + 1 < verify_retries:
                await asyncio.sleep(poll_s)

        return {
            "ok": False,
            "status": "unverified",
            "type": "ensure_checked",
            "checked": not desired,
            "skipped_click": False,
            "error": "checked_state_did_not_converge",
        }

    async def _run_wait_until(self, cmd: dict[str, Any], t0: float) -> dict[str, Any]:
        predicate = str(cmd.get("predicate", ""))
        ok_p, err_p = validate_predicate_spec(predicate, cmd)
        if not ok_p:
            return {
                "ok": False,
                "status": "failed",
                "type": "wait_until",
                "predicate": predicate,
                "error": err_p,
            }
        timeout_ms = float(cmd.get("timeout_ms", 2000.0))
        poll_s = max(0.002, float(cmd.get("poll_ms", 50.0)) / 1000.0)
        prev_win = self.client.hypr.active_window() if self.client.hypr.available else {}
        prev_addr = str(prev_win.get("address") or "")
        deadline = monotonic_ms() + timeout_ms
        polls = 0
        while True:
            polls += 1
            if await self._eval_predicate_async(predicate, cmd, prev_window_addr=prev_addr):
                return self._finish_action(t0, {
                    "ok": True,
                    "status": "verified",
                    "type": "wait_until",
                    "predicate": predicate,
                    "polls": polls,
                    "exec_ms": round(monotonic_ms() - t0, 2),
                })
            if monotonic_ms() >= deadline:
                return {
                    "ok": False,
                    "status": "timed_out",
                    "type": "wait_until",
                    "predicate": predicate,
                    "polls": polls,
                    "error": f"wait_until_timed_out:{predicate}",
                }
            await asyncio.sleep(poll_s)

    async def _run_scroll_until(self, cmd: dict[str, Any], t0: float) -> dict[str, Any]:
        await self._guard_check("pointer")
        xy = self._resolve_target_xy(cmd)
        if xy is not None:
            await self.move_pointer(xy[0], xy[1], "fast")

        predicate = str(cmd.get("predicate") or "").strip()
        target = str(cmd.get("target") or cmd.get("name") or "").strip()
        selector = str(cmd.get("selector") or "").strip()
        if not predicate:
            if selector:
                predicate = "dom_selector_present"
            elif target:
                predicate = "ax_node_present"
            else:
                return {"ok": False, "status": "failed", "type": "scroll_until", "error": "scroll_until requires predicate, target, or selector"}

        pred_spec = dict(cmd)
        pred_spec["predicate"] = predicate
        ok_p, err_p = validate_predicate_spec(predicate, pred_spec)
        if not ok_p:
            return {"ok": False, "status": "failed", "type": "scroll_until", "error": err_p}

        prev_win = self.client.hypr.active_window() if self.client.hypr.available else {}
        prev_addr = str(prev_win.get("address") or "")

        async def _check() -> bool:
            return await self._eval_predicate_async(predicate, pred_spec, prev_window_addr=prev_addr)

        async def _scroll(dx: float, dy: float) -> None:
            await self.client.scroll(dx, dy)

        async def _sig() -> str:
            if callable(self.dom_provider):
                st = self.dom_provider(pred_spec)
                if asyncio.iscoroutine(st):
                    st = await st
                if isinstance(st, dict):
                    els = st.get("elements")
                    if isinstance(els, list):
                        return _semantic_signature(els)
                    return str(st.get("text") or "")[:512]
            self.ax.snapshot_atspi(app_filter=cmd.get("app"), disable_diff=True)
            return _semantic_signature(self.ax.all_nodes())

        frame_hash_fn = None
        if callable(getattr(self.client, "capture_diff", None)) and (
            not hasattr(self.client, "proc") or getattr(self.client, "proc", None) is not None
        ):
            async def _fhash() -> str:
                f = await self.client.capture_diff(self.fence.next_frame_id(), self.fence.generation, quality=70)
                return f.frame_hash
            frame_hash_fn = _fhash

        res = await run_scroll_until(
            check_fn=_check,
            scroll_fn=_scroll,
            signature_fn=_sig,
            frame_hash_fn=frame_hash_fn,
            direction=str(cmd.get("direction") or "down"),
            step_dy=float(cmd.get("step_dy", 5.0)),
            max_steps=int(cmd.get("max_steps", cmd.get("max_scrolls", 20))),
            stop_on_end=bool(cmd.get("stop_on_end", True)),
            settle_ms=float(cmd.get("settle_ms", 15.0)),
        )
        res["type"] = "scroll_until"
        res["predicate"] = predicate
        if res.get("ok"):
            return self._finish_action(t0, res)
        return res

    def _finish_action(self, t0: float, res: dict[str, Any]) -> dict[str, Any]:
        self.timing.record("execution", monotonic_ms() - t0)
        self.timing.record_action()
        return res

    def _authorize(self, cmd: dict[str, Any]) -> tuple[bool, str]:
        baton = getattr(self.runtime, "baton", None)
        if baton is not None:
            allowed, reason = baton.check_agent_allowed()
            if not allowed:
                return False, reason
        return self.policy.check_command(cmd, isolated=getattr(self.runtime, "seat", None) is not None)

    async def _focused_window(self) -> dict[str, Any] | None:
        seat = getattr(self.runtime, "seat", None)
        if seat is not None:
            return await asyncio.to_thread(seat.focused_window)
        if getattr(getattr(self.client, "hypr", None), "available", False):
            return self.client.hypr.active_window()
        return None

    async def _review_action(self, cmd: dict[str, Any]) -> dict[str, Any] | None:
        kind = str(cmd["type"]).strip().lower()
        irreversible = is_irreversible_action(cmd)
        if irreversible and self.pacing.mode == "review" and self.pacing.reviewer is None:
            return {"ok": False, "status": "blocked", "type": kind,
                    "cancelled": "irreversible_confirmation_required", "error": "irreversible_confirmation_required"}
        if irreversible or kind in ("click", "double_click", "right_click", "middle_click", "drag", "confirm"):
            if not await self.pacing.gate(cmd, force=irreversible):
                return {"ok": False, "status": "blocked", "type": kind, "cancelled": "click_pacing_rejected",
                        "error": "irreversible_action_rejected" if irreversible else "click_pacing_rejected"}
        return None

    async def _route(self, kind: str, cmd: dict[str, Any]) -> dict[str, Any]:
        seat = getattr(self.runtime, "seat", None)
        window = None
        if kind in ("terminal_run", "locate") or cmd.get("visual_target"):
            window = await self._focused_window()
        if kind not in ("locate", "read_value"):
            await self._guard_check("keyboard", check_focus=True)
        ctx = ActionContext(
            runtime=self.runtime or SimpleNamespace(executor=self, client=self.client, fence=self.fence, ax=self.ax),
            seat_id=getattr(seat, "seat_id", "host"),
            app_filter=cmd.get("app"), cdp_url=self.browser_url, window=window,
        )
        # A DOM selector or named semantic action must never degrade into a guessed click.
        mode = None if kind == "locate" or cmd.get("visual_target") else "semantic_only"
        intent = {k: v for k, v in cmd.items() if k != "window"}
        result = await self.router.execute(intent, ctx, mode=mode)
        result["type"] = kind
        return result

    async def execute(
        self,
        cmd: dict[str, Any],
        frame_gen: int | None = None,
        frame_epoch_ms: int | None = None,
        *,
        coord_space: str | None = None,
        cursor_speed: str | None = None,
        vfs: TaskVFS | None = None,
    ) -> dict[str, Any]:
        """Run a single action dict and record execution timing."""
        valid, reason = validate_action(cmd)
        if not valid:
            return {"ok": False, "status": "failed", "error": reason}
        if (
            frame_gen is not None
            and frame_epoch_ms is not None
            and not self.fence.is_valid(frame_gen, frame_epoch_ms)
        ):
            return {"ok": False, "skipped": "stale_frame"}
        if coord_space is not None or cursor_speed is not None:
            merged = dict(cmd)
            if coord_space is not None and "coord_space" not in merged:
                merged["coord_space"] = coord_space
            if cursor_speed is not None and "speed" not in merged:
                merged["speed"] = cursor_speed
            cmd = merged

        t0 = monotonic_ms()
        kind = str(cmd["type"]).strip().lower()

        pol_ok, pol_reason = self._authorize(cmd)
        if not pol_ok:
            return {"ok": False, "status": "blocked", "type": kind, "error": f"policy_denied:{pol_reason}"}

        if kind in ("move", "click", "double_click", "right_click", "middle_click", "drag", "scroll", "activate", "ensure_checked"):
            g_ok, g_err = self._check_geometry()
            if not g_ok:
                return {"ok": False, "status": "unsupported", "type": kind, "error": g_err}

        if (kind in _ROUTED_ACTIONS
                or (kind in ("activate", "click") and cmd.get("visual_target"))
                or (kind in ("set_value", "activate", "ensure_checked") and (
                    cmd.get("selector") or (self.browser_url and not cmd.get("app") and
                                             (cmd.get("name") or cmd.get("target")))))):
            return self._finish_action(t0, await self._route(kind, cmd))

        rejection = await self._review_action(cmd)
        if rejection is not None:
            return rejection

        if kind == "move":
            await self._guard_check("pointer")
            if cmd.get("relative"):
                await self.client.move_rel(float(cmd.get("dx", 0)), float(cmd.get("dy", 0)))
            else:
                xy = self._resolve_target_xy(cmd)
                if xy is None:
                    return {"ok": False, "error": "move requires x,y or element_id"}
                await self.move_pointer(xy[0], xy[1], cmd.get("speed"))
        elif kind in ("click", "double_click", "right_click", "middle_click"):
            await self._run_click(kind, cmd)
        elif kind == "drag":
            await self._run_drag(cmd)
        elif kind == "scroll":
            await self._guard_check("pointer")
            xy = self._resolve_target_xy(cmd)
            if xy is not None:
                await self.move_pointer(xy[0], xy[1], "fast")
            await self.client.scroll(float(cmd.get("dx", 0)), float(cmd.get("dy", 0)))
        elif kind == "text":
            if not cmd.get("_already_streamed"):
                await self._guard_check("keyboard")
                try:
                    await self.type_text(str(cmd.get("text", "")), cmd.get("instant_paste"))
                except TextInputError as exc:
                    return {"ok": False, "status": "failed", "type": kind, "error": str(exc)}
        elif kind == "paste":
            await self._guard_check("keyboard")
            try:
                await self.type_text(str(cmd.get("text", "")), instant_paste=True)
            except TextInputError as exc:
                return {"ok": False, "status": "failed", "type": kind, "error": str(exc)}
        elif kind == "text_append":
            await self._guard_check("keyboard")
            try:
                await self.type_text(str(cmd.get("text", "")), instant_paste=False)
            except TextInputError as exc:
                return {"ok": False, "status": "failed", "type": kind, "error": str(exc)}
        elif kind in ("press", "key"):
            await self._guard_check("keyboard")
            chord = _resolve_chord_spec(cmd, symbolic=False)
            if not chord:
                return {"ok": False, "status": "failed", "type": kind, "error": f"{kind} requires non-empty 'key' or 'keys'"}
            await self.press_chord(chord, cmd.get("ms"))
        elif kind == "hotkey":
            await self._guard_check("keyboard")
            chord = _resolve_chord_spec(cmd, symbolic=True)
            if not chord:
                return {"ok": False, "status": "failed", "type": kind, "error": "hotkey requires non-empty 'name', 'key', or 'keys'"}
            await self.press_chord(chord, cmd.get("ms"))
        elif kind in ("hold", "release"):
            await self._run_hold_or_release(kind, cmd)
        elif kind in ("sleep", "wait"):
            ms = min(float(cmd.get("ms", 100)), self.settings.collapse_sleep_max_ms)
            if ms > 0:
                await asyncio.sleep(ms / 1000.0)
        elif kind == "clipboard_read":
            text = self.client.clipboard_get()
            if text is None:
                return {"ok": False, "status": "unavailable", "type": kind, "error": "clipboard_unavailable"}
            return self._finish_action(t0, {"ok": True, "status": "verified", "type": kind, "text": text})
        elif kind == "focus_window":
            out = self.client.hypr.focus_window(
                address=cmd.get("address"),
                window_class=cmd.get("window_class") or cmd.get("class"),
                title=cmd.get("title"),
            )
            if out.get("ok"):
                win_addr = out.get("address") or (out.get("window") or {}).get("address") or self._active_window_addr()
                await self.sync_after_focus(win_addr)
            return self._finish_action(t0, out)
        elif kind == "switch_workspace":
            out = self.client.hypr.switch_workspace(cmd.get("workspace", 1))
            if out.get("ok"):
                await self.sync_after_focus(None)
            return self._finish_action(t0, out)
        elif kind == "launch":
            seat = getattr(self.runtime, "seat", None)
            if seat is not None:
                if self.browser_url:
                    return {"ok": False, "status": "blocked", "error": "browser_already_running"}
                launched = await asyncio.to_thread(
                    SeatAppLauncher(self.policy).launch_chromium, seat, url=cmd.get("url", "about:blank"),
                )
                return self._finish_action(t0, {
                    "ok": launched["ok"], "type": kind, "status": launched["status"],
                    **({"app": "chromium"} if launched["ok"] else {"error": launched["error"]}),
                })
            return self._finish_action(t0, self.client.hypr.launch(str(cmd.get("command", ""))))
        elif kind == "set_value":
            return await self._run_set_value(cmd, t0)
        elif kind == "activate":
            return await self._run_activate(cmd, t0)
        elif kind == "ensure_checked":
            return await self._run_ensure_checked(cmd, t0)
        elif kind == "wait_until":
            return await self._run_wait_until(cmd, t0)
        elif kind == "scroll_until":
            return await self._run_scroll_until(cmd, t0)
        elif kind == "vfs":
            return self._finish_action(t0, self._run_vfs(cmd, vfs=vfs))
        elif kind not in ("inspect", "stop", "finish", "confirm"):
            return {"ok": False, "error": f"unknown action type: {kind}"}

        dt = monotonic_ms() - t0
        return self._finish_action(t0, {"ok": True, "type": kind, "exec_ms": round(dt, 2)})

    async def execute_guarded(
        self,
        cmd: dict[str, Any],
        *,
        frame_gen: int | None = None,
        frame_epoch_ms: int | None = None,
        observation_in: str = "",
        refresh_fn: Any = None,
        max_idempotent_retries: int = 1,
        seat_id: str = "host",
        coord_space: str | None = None,
        cursor_speed: str | None = None,
        vfs: TaskVFS | None = None,
    ) -> dict[str, Any]:
        """Execute a single action with idempotent-only stale recovery, irreversible gating, and Contract v3 receipt."""
        t0 = monotonic_ms()
        irreversible = is_irreversible_action(cmd)
        can_retry = is_idempotent_recoverable(cmd) and max_idempotent_retries > 0 and callable(refresh_fn)
        pred_name = str(cmd.get("expect_predicate") or cmd.get("predicate") or "")
        retries = 0
        cur_gen = frame_gen
        cur_epoch = frame_epoch_ms
        obs_out = observation_in

        while True:
            try:
                res = await self.execute(
                    cmd,
                    frame_gen=cur_gen,
                    frame_epoch_ms=cur_epoch,
                    coord_space=coord_space,
                    cursor_speed=cursor_speed,
                    vfs=vfs,
                )
            except (TimeoutError, ConnectionError, OSError, RuntimeError) as exc:
                # Never auto-retry after an irreversible dispatch disconnects/times out!
                status = "unverified" if irreversible else "failed"
                return make_job_receipt(
                    ok=False,
                    status=status,
                    verified=False,
                    route=str(cmd.get("type") or "executor"),
                    observation_in=observation_in,
                    observation_out=obs_out,
                    predicate=pred_name,
                    elapsed_ms=monotonic_ms() - t0,
                    rolled_back=False,
                    seat_id=seat_id,
                    retries=retries,
                    error=f"dispatch_interrupted:{exc}",
                )

            is_stale = (
                not res.get("ok")
                and (
                    res.get("skipped") == "stale_frame"
                    or str(res.get("status") or "").lower() == "stale"
                    or "stale" in str(res.get("error") or "").lower()
                )
            )
            if is_stale and can_retry and retries < max_idempotent_retries:
                retries += 1
                refreshed = refresh_fn()
                if asyncio.iscoroutine(refreshed):
                    refreshed = await refreshed
                if isinstance(refreshed, dict):
                    cur_gen = refreshed.get("frame_gen", cur_gen)
                    cur_epoch = refreshed.get("frame_epoch_ms", cur_epoch)
                    obs_out = str(refreshed.get("observation_id") or obs_out)
                continue

            status = str(
                res.get("status")
                or ("executed_unverified" if res.get("ok") else ("blocked" if res.get("skipped") or res.get("cancelled") else "failed"))
            )
            if not res.get("ok") and irreversible and status in ("timed_out", "failed"):
                status = "unverified"
            return make_job_receipt(
                ok=bool(res.get("ok")),
                status=status,
                verified=bool(res.get("ok") and status == "verified"),
                route=str(res.get("route") or res.get("type") or cmd.get("type") or "executor"),
                observation_in=observation_in,
                observation_out=obs_out,
                predicate=str(res.get("predicate") or pred_name),
                planner_calls=int(res.get("planner_calls", 0) or 0),
                image_bytes=int(res.get("image_bytes", 0) or 0),
                elapsed_ms=monotonic_ms() - t0,
                rolled_back=False,
                seat_id=seat_id,
                retries=retries,
                error=str(res.get("error") or res.get("skipped") or res.get("cancelled") or ""),
                evidence={k: v for k, v in res.items() if k not in ("ok", "status", "error")},
            )

    async def execute_batch(
        self,
        actions: list[dict[str, Any]],
        *,
        frame_gen: int | None = None,
        frame_epoch_ms: int | None = None,
        coord_space: str | None = None,
        cursor_speed: str | None = None,
        vfs: TaskVFS | None = None,
    ) -> dict[str, Any]:
        """Preflight all actions then execute fail-fast, reporting exact prefix/suffix."""
        total = len(actions) if isinstance(actions, list) else 0
        valid, bad_idx, err = validate_batch(actions)
        if not valid:
            return make_batch_result(
                ok=False,
                status="failed",
                results=[],
                total_actions=total,
                failed_step=bad_idx,
                completed_prefix=0,
                error=f"preflight_failed at step {bad_idx}: {err}",
            )

        for idx, act in enumerate(actions):
            allowed, reason = self._authorize(act)
            if not allowed:
                return make_batch_result(
                    ok=False, status="blocked", results=[], total_actions=total,
                    failed_step=idx, completed_prefix=0, error=f"policy_denied:{reason}",
                )

        results: list[dict[str, Any]] = []
        all_verified = total > 0
        for idx, act in enumerate(actions):
            try:
                exec_kwargs: dict[str, Any] = {}
                if frame_gen is not None:
                    exec_kwargs["frame_gen"] = frame_gen
                if frame_epoch_ms is not None:
                    exec_kwargs["frame_epoch_ms"] = frame_epoch_ms
                if coord_space is not None:
                    exec_kwargs["coord_space"] = coord_space
                if cursor_speed is not None:
                    exec_kwargs["cursor_speed"] = cursor_speed
                if vfs is not None:
                    exec_kwargs["vfs"] = vfs
                res = await self.execute(act, **exec_kwargs)
            except UserInputConflict as exc:
                msg = str(exc)
                results.append({"ok": False, "status": "interrupted", "interrupted": True, "error": msg})
                return make_batch_result(
                    ok=False,
                    status="interrupted",
                    results=results,
                    total_actions=total,
                    failed_step=idx,
                    completed_prefix=idx,
                    error=msg,
                    interrupted=True,
                    reason=msg,
                )
            except (ValueError, TypeError, OSError, RuntimeError, OverflowError) as exc:
                msg = str(exc) if isinstance(exc, ValueError) else f"action_failed:{type(exc).__name__}"
                results.append({"ok": False, "status": "failed", "error": msg})
                return make_batch_result(
                    ok=False,
                    status="failed",
                    results=results,
                    total_actions=total,
                    failed_step=idx,
                    completed_prefix=idx,
                    error=msg,
                )
            results.append(res)
            if not res.get("ok"):
                step_status = str(res.get("status") or ("blocked" if res.get("skipped") or res.get("cancelled") else "failed"))
                err_msg = str(res.get("error") or res.get("skipped") or res.get("cancelled") or "action_failed")
                return make_batch_result(
                    ok=False,
                    status=step_status,
                    results=results,
                    total_actions=total,
                    failed_step=idx,
                    completed_prefix=idx,
                    error=err_msg,
                )
            if res.get("status") != "verified":
                all_verified = False

        final_status = "verified" if all_verified else "executed_unverified"
        return make_batch_result(
            ok=True,
            status=final_status,
            results=results,
            total_actions=total,
            completed_prefix=total,
        )
