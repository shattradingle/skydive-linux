"""Desktop input executor backed by the native Wayland client and clipboard."""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any

from .ax_tree import AXTreeDiffer
from .contracts import make_batch_result, validate_batch
from .input_guard import ClickPacing, InputGuard, UserInputConflict
from .keymap import CHAR_TO_KEY, MOD_SHIFT, SYMBOLIC_HOTKEYS, parse_key_spec
from .native_client import NativeWaylandClient
from .policy import SecurityPolicy
from .timing import AVASTiming, FrameSubmissionFence, monotonic_ms
from .vfs import TaskVFS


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
    text_event_ms: float = 0.25         # Skydive default: 0.25ms per char
    instant_paste_threshold: int = 24   # use clipboard paste for strings >= N chars or non-ASCII
    clipboard_restore_delay_ms: float = 120.0  # allow slow Electron/XWayland apps to read Ctrl+V before restore
    collapse_sleep_max_ms: float = 400.0
    coord_space: str = "normalized"     # "normalized" (0..1000) | "screen" (logical pixels)
    keep_below_menubar_px: int = 0
    avoid_dock_px: int = 0


class DesktopExecutor:
    """Executes Skydive-style desktop actions with sub-millisecond Wayland virtual input."""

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

    async def _guard_check(self, kind: str = "pointer") -> None:
        if not self.guard.enabled:
            return
        pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
        if pos is not None and not self._synced_cursor:
            self.cursor_x, self.cursor_y = pos
            self.guard.mark_synthetic_cursor(self.cursor_x, self.cursor_y)
            self._synced_cursor = True
        try:
            self.guard.check_or_raise(pos, kind=kind)
        except UserInputConflict:
            await self.release_all()
            self.fence.advance()
            raise

    async def release_all(self) -> dict[str, int]:
        return await self.guard.release_all(
            release_btn=lambda b: self.client.button(b, False),
            release_key=lambda k: self.client.key(k, False),
            clear_mods=lambda: self.client.modifiers(0),
        )

    async def move_pointer(self, tx: int, ty: int, speed: str | None = None) -> None:
        sp = speed or self.settings.cursor_speed
        speed_px = {"deliberate": 2600.0, "balanced": 5200.0}.get(sp)
        if speed_px is None:
            await self.client.move_abs(tx, ty)
            self.cursor_x, self.cursor_y = tx, ty
            self.guard.mark_synthetic_cursor(tx, ty)
            return

        ox, oy = self.cursor_x, self.cursor_y
        dist = math.hypot(tx - ox, ty - oy)
        if dist < 2.0:
            await self.client.move_abs(tx, ty)
            self.cursor_x, self.cursor_y = tx, ty
            self.guard.mark_synthetic_cursor(tx, ty)
            return

        # Skydive exact local move duration & critically-damped spring easing curve
        dur_s = (math.log1p(dist / 100.0) * 600.0 / 1.980028280789744) / speed_px
        steps = max(2, min(20, int(dur_s / 0.006)))
        step_sleep = dur_s / steps
        for i in range(1, steps + 1):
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

        if use_paste is False and not all_mappable:
            preview = ",".join(repr(c) for c in bad_chars[:4])
            raise TextInputError(f"unmappable_characters: cannot type {preview} via key events")

        if use_paste:
            prev_clip = self.client.clipboard_get()
            if self.client.clipboard_set(text):
                try:
                    await self.press_chord(["ctrl", "v"])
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
        spec = "+".join(keys) if isinstance(keys, list) else keys
        mods, main_code = parse_key_spec(spec)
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
        await self.move_pointer(fx, fy, "fast")
        await self.client.button(btn, True)
        self.guard.held_buttons.add(btn)
        try:
            await asyncio.sleep(0.02)
            await self.move_pointer(tx, ty, cmd.get("speed", "balanced"))
            await asyncio.sleep(0.02)
        finally:
            await self.client.button(btn, False)
            self.guard.held_buttons.discard(btn)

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
            app_filter=app_filter, target_name=target_name, element_id=element_id, require_focused=True,
        )
        if rb.status == "unavailable":
            return None, _fail("unsupported", rb.error or "readback_unavailable")
        if rb.status in ("absent", "ambiguous", "protected"):
            return None, _fail(rb.status, rb.error or rb.status)
        if rb.status == "inaccessible" or not rb.editable:
            return None, _fail("unsupported", rb.error or "target_not_editable")
        if not rb.focused:
            return None, _fail("blocked", "target_not_focused")
        return rb, None

    async def _run_set_value(self, cmd: dict[str, Any], t0: float) -> dict[str, Any]:
        """Verified field replacement contract: observe -> resolve -> guard -> apply -> verify."""
        target_val = str(cmd["value"])
        target_name = cmd.get("target") or cmd.get("name")
        element_id = cmd.get("element_id")
        app_filter = cmd.get("app")
        verify_retries = max(1, int(cmd.get("verify_retries", 5)))
        verify_delay_s = max(0.0, float(cmd.get("verify_poll_ms", 15.0)) / 1000.0)

        await self._guard_check("keyboard")
        rb, err_res = self._preflight_set_value(
            target_val, app_filter=app_filter, target_name=target_name, element_id=element_id,
        )
        if err_res is not None:
            return err_res
        assert rb is not None

        if rb.value == target_val and not rb.truncated:
            return self._finish_action(t0, {
                "ok": True, "status": "verified", "type": "set_value",
                "predicate": "exact_value_match", "matched": True,
                "skipped_write": True, "attempts": 0,
                "value_length": len(target_val), "exec_ms": round(monotonic_ms() - t0, 2),
            })

        await self._guard_check("keyboard")
        await self.press_chord(["ctrl", "a"])
        await self.press_chord("backspace")
        if target_val:
            try:
                await self.type_text(target_val, cmd.get("instant_paste"))
            except TextInputError as exc:
                return {
                    "ok": False, "status": "failed", "type": "set_value",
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
                "ok": True, "status": "verified", "type": "set_value",
                "predicate": "exact_value_match", "matched": True,
                "skipped_write": False, "attempts": attempts,
                "value_length": len(target_val), "exec_ms": dt,
            })
        return {
            "ok": False, "status": "unverified", "type": "set_value",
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
    ) -> list[Any]:
        self.ax.snapshot_atspi(app_filter=app_filter, disable_diff=True)
        if element_id is not None:
            node = self.ax.get_element(int(element_id))
            return [node] if node is not None else []
        if not target:
            return []
        tl = target.strip().lower()
        nodes = self.ax.all_nodes()
        exact = [n for n in nodes if n.name.strip().lower() == tl]
        if exact:
            return exact
        return [n for n in nodes if tl in n.name.strip().lower()]

    def _eval_predicate(self, predicate: str, cmd: dict[str, Any], *, prev_window_addr: str = "") -> bool:
        pred = predicate.strip().lower()
        target = cmd.get("target") or cmd.get("name")
        app_filter = cmd.get("app")
        if pred == "window_closed":
            if not self.client.hypr.available:
                return False
            if prev_window_addr:
                find_fn = getattr(self.client.hypr, "find_window", None)
                if callable(find_fn):
                    return find_fn(address=prev_window_addr) is None
            win = self.client.hypr.active_window()
            return not win
        if pred == "window_focused":
            win = self.client.hypr.active_window() if self.client.hypr.available else {}
            if not win or not target:
                return False
            tl = str(target).lower()
            return tl in str(win.get("class") or "").lower() or tl in str(win.get("title") or "").lower()
        if pred == "ax_node_present":
            matches = self._find_ax_matches(target=target, element_id=cmd.get("element_id"), app_filter=app_filter)
            return len(matches) > 0
        if pred == "ax_node_absent":
            matches = self._find_ax_matches(target=target, element_id=cmd.get("element_id"), app_filter=app_filter)
            return len(matches) == 0
        if pred == "ax_state_contains":
            want_state = str(cmd.get("state") or "").strip().lower()
            matches = self._find_ax_matches(target=target, element_id=cmd.get("element_id"), app_filter=app_filter)
            return len(matches) == 1 and want_state in matches[0].states
        if pred == "ax_value_equals":
            want_val = str(cmd.get("value", ""))
            rb = self.ax.read_editable_value(
                app_filter=app_filter, target_name=target, element_id=cmd.get("element_id"), require_focused=False,
            )
            return rb.status in ("ok", "empty") and not rb.truncated and rb.value == want_val
        return False

    async def _run_activate(self, cmd: dict[str, Any], t0: float) -> dict[str, Any]:
        await self._guard_check("click")
        target = cmd.get("target") or cmd.get("name")
        element_id = cmd.get("element_id")
        app_filter = cmd.get("app")
        prev_win = self.client.hypr.active_window() if self.client.hypr.available else {}
        prev_addr = str(prev_win.get("address") or "")

        if target or element_id is not None:
            matches = self._find_ax_matches(target=target, element_id=element_id, app_filter=app_filter)
            if not matches:
                return {"ok": False, "status": "absent", "type": "activate", "error": f"target_absent:{target or element_id}"}
            if len(matches) > 1:
                return {"ok": False, "status": "ambiguous", "type": "activate", "match_count": len(matches), "error": f"target_ambiguous:{target}"}
            node = matches[0]
            if "disabled" in node.states:
                return {"ok": False, "status": "blocked", "type": "activate", "error": f"target_disabled:{node.name}"}
            center = node.center()
            if center is None:
                return {"ok": False, "status": "unsupported", "type": "activate", "error": "target_has_no_valid_bounds"}
            await self._run_click("click", {"x": center[0], "y": center[1], "coord_space": "screen"})
        elif "x" in cmd and "y" in cmd:
            await self._run_click("click", cmd)
        else:
            return {"ok": False, "status": "failed", "type": "activate", "error": "activate requires target, element_id, or x/y"}

        expect_pred = cmd.get("expect_predicate")
        if expect_pred:
            timeout_ms = float(cmd.get("timeout_ms", 500.0))
            poll_s = max(0.002, float(cmd.get("poll_ms", 15.0)) / 1000.0)
            deadline = monotonic_ms() + timeout_ms
            while True:
                if self._eval_predicate(str(expect_pred), cmd, prev_window_addr=prev_addr):
                    return self._finish_action(t0, {
                        "ok": True,
                        "status": "verified",
                        "type": "activate",
                        "predicate": str(expect_pred),
                        "exec_ms": round(monotonic_ms() - t0, 2),
                    })
                if monotonic_ms() >= deadline:
                    return {
                        "ok": False,
                        "status": "unverified",
                        "type": "activate",
                        "predicate": str(expect_pred),
                        "error": f"post_condition_not_met:{expect_pred}",
                    }
                await asyncio.sleep(poll_s)

        return self._finish_action(t0, {
            "ok": True,
            "status": "executed_unverified",
            "type": "activate",
            "exec_ms": round(monotonic_ms() - t0, 2),
        })

    async def _run_ensure_checked(self, cmd: dict[str, Any], t0: float) -> dict[str, Any]:
        await self._guard_check("click")
        target = cmd.get("target") or cmd.get("name")
        element_id = cmd.get("element_id")
        app_filter = cmd.get("app")
        desired = bool(cmd.get("checked", True))

        matches = self._find_ax_matches(target=target, element_id=element_id, app_filter=app_filter)
        if not matches:
            return {"ok": False, "status": "absent", "type": "ensure_checked", "error": f"target_absent:{target or element_id}"}
        if len(matches) > 1:
            return {"ok": False, "status": "ambiguous", "type": "ensure_checked", "match_count": len(matches), "error": f"target_ambiguous:{target}"}
        node = matches[0]
        if "disabled" in node.states:
            return {"ok": False, "status": "blocked", "type": "ensure_checked", "error": f"target_disabled:{node.name}"}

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
            if len(fresh) == 1 and (("checked" in fresh[0].states) == desired):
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
        timeout_ms = float(cmd.get("timeout_ms", 2000.0))
        poll_s = max(0.002, float(cmd.get("poll_ms", 50.0)) / 1000.0)
        prev_win = self.client.hypr.active_window() if self.client.hypr.available else {}
        prev_addr = str(prev_win.get("address") or "")
        deadline = monotonic_ms() + timeout_ms
        polls = 0
        while True:
            polls += 1
            if self._eval_predicate(predicate, cmd, prev_window_addr=prev_addr):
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

    def _finish_action(self, t0: float, res: dict[str, Any]) -> dict[str, Any]:
        self.timing.record("execution", monotonic_ms() - t0)
        self.timing.record_action()
        return res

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
        kind = str(cmd.get("type", "")).lower()

        pol_ok, pol_reason = self.policy.check_action(kind)
        if not pol_ok:
            return {"ok": False, "status": "blocked", "type": kind, "error": f"policy_denied:{pol_reason}"}

        if kind in ("move", "click", "double_click", "right_click", "middle_click", "drag", "scroll", "activate", "ensure_checked"):
            g_ok, g_err = self._check_geometry()
            if not g_ok:
                return {"ok": False, "status": "unsupported", "type": kind, "error": g_err}

        if kind in ("click", "double_click", "right_click", "drag", "confirm") and not await self.pacing.gate(cmd):
            return {"ok": False, "cancelled": "click_pacing_rejected"}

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
            await self.press_chord(str(cmd.get("key", "")), cmd.get("ms"))
        elif kind == "hotkey":
            await self._guard_check("keyboard")
            name = str(cmd.get("name") or cmd.get("key") or "")
            await self.press_chord(SYMBOLIC_HOTKEYS.get(name, name))
        elif kind in ("hold", "release"):
            await self._run_hold_or_release(kind, cmd)
        elif kind in ("sleep", "wait"):
            ms = min(float(cmd.get("ms", 100)), self.settings.collapse_sleep_max_ms)
            if ms > 0:
                await asyncio.sleep(ms / 1000.0)
        elif kind == "clipboard_read":
            return self._finish_action(t0, {"ok": True, "type": "clipboard_read", "text": self.client.clipboard_get() or ""})
        elif kind == "focus_window":
            return self._finish_action(t0, self.client.hypr.focus_window(
                address=cmd.get("address"),
                window_class=cmd.get("window_class") or cmd.get("class"),
                title=cmd.get("title"),
            ))
        elif kind == "switch_workspace":
            return self._finish_action(t0, self.client.hypr.switch_workspace(cmd.get("workspace", 1)))
        elif kind == "launch":
            return self._finish_action(t0, self.client.hypr.launch(str(cmd.get("command", ""))))
        elif kind == "set_value":
            return await self._run_set_value(cmd, t0)
        elif kind == "activate":
            return await self._run_activate(cmd, t0)
        elif kind == "ensure_checked":
            return await self._run_ensure_checked(cmd, t0)
        elif kind == "wait_until":
            return await self._run_wait_until(cmd, t0)
        elif kind == "vfs":
            return self._finish_action(t0, self._run_vfs(cmd, vfs=vfs))
        elif kind not in ("inspect", "stop", "finish", "confirm"):
            return {"ok": False, "error": f"unknown action type: {kind}"}

        dt = monotonic_ms() - t0
        return self._finish_action(t0, {"ok": True, "type": kind, "exec_ms": round(dt, 2)})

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
            except ValueError as exc:
                msg = str(exc)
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
