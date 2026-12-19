"""Desktop input executor backed by the native Wayland client and clipboard."""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any

from .ax_tree import AXTreeDiffer
from .input_guard import ClickPacing, InputGuard, UserInputConflict
from .keymap import CHAR_TO_KEY, MOD_SHIFT, SYMBOLIC_HOTKEYS, parse_key_spec
from .native_client import NativeWaylandClient
from .timing import AVASTiming, FrameSubmissionFence, monotonic_ms
from .vfs import TaskVFS


@dataclass
class ExecutorSettings:
    cursor_speed: str = "fast"          # "deliberate" (2600) | "balanced" (5200) | "fast" | "instant"
    press_ms: float = 1.0               # key/button down->up hold duration
    text_event_ms: float = 0.25         # Skydive default: 0.25ms per char
    instant_paste_threshold: int = 24   # use clipboard paste for strings >= N chars or non-ASCII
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
    ) -> None:
        self.client = client
        self.timing = timing or AVASTiming()
        self.fence = fence or FrameSubmissionFence()
        self.guard = guard or InputGuard()
        self.pacing = pacing or ClickPacing()
        self.ax = ax or AXTreeDiffer()
        self.vfs = vfs or TaskVFS()
        self.settings = settings or ExecutorSettings()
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
        use_paste = instant_paste
        if use_paste is None:
            has_non_ascii = any(ch not in CHAR_TO_KEY for ch in text)
            use_paste = has_non_ascii or (len(text) >= self.settings.instant_paste_threshold)

        if use_paste:
            prev_clip = self.client.clipboard_get()
            if self.client.clipboard_set(text):
                await self.press_chord(["ctrl", "v"])
                await asyncio.sleep(0.015)
                if prev_clip is not None:
                    self.client.clipboard_set(prev_clip)
                return

        delay = max(0.0, self.settings.text_event_ms / 1000.0)
        deadline = asyncio.get_running_loop().time()
        for ch in text:
            mapping = CHAR_TO_KEY.get(ch)
            if not mapping:
                continue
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

    def _run_vfs(self, cmd: dict[str, Any]) -> dict[str, Any]:
        op = str(cmd.get("op", "list"))
        if op == "list":
            return {"ok": True, "files": self.vfs.list(str(cmd.get("prefix", "")))}
        if op == "read":
            return self.vfs.read(str(cmd["path"]), int(cmd.get("offset", 0)), int(cmd.get("limit", 200)))
        if op == "write":
            return self.vfs.write(str(cmd["path"]), str(cmd.get("content", "")))
        if op == "append":
            return self.vfs.append(str(cmd["path"]), str(cmd.get("content", "")))
        if op == "search":
            return {"ok": True, "hits": self.vfs.search(str(cmd.get("text", "")), int(cmd.get("limit", 20)))}
        if op == "patch":
            return self.vfs.patch(str(cmd["path"]), str(cmd["old"]), str(cmd["new"]))
        return {"ok": False, "error": f"unknown vfs op: {op}"}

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

        if kind in ("click", "double_click", "right_click", "drag", "confirm"):
            if not await self.pacing.gate(cmd):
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
                await self.type_text(str(cmd.get("text", "")), cmd.get("instant_paste"))
        elif kind == "paste":
            await self._guard_check("keyboard")
            await self.type_text(str(cmd.get("text", "")), instant_paste=True)
        elif kind == "text_append":
            await self._guard_check("keyboard")
            await self.type_text(str(cmd.get("text", "")), instant_paste=False)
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
        elif kind == "vfs":
            return self._finish_action(t0, self._run_vfs(cmd))
        elif kind not in ("inspect", "stop", "finish", "confirm"):
            return {"ok": False, "error": f"unknown action type: {kind}"}

        dt = monotonic_ms() - t0
        return self._finish_action(t0, {"ok": True, "type": kind, "exec_ms": round(dt, 2)})
