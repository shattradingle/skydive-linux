"""Window-scoped control layer combining the strongest ideas from:
- hypruse: Hyprland IPC window geometry, Lua send_shortcut (no global binds),
  workspace parking, hidden-workspace refusal, and XWayland focus caveats.
- freefall: private target-window boundary lock (`target_guard`) & `dry_run` preview.
- DeskDive / computer-use-linux: fast frame-hash `wait_for_change` verification.
"""
from __future__ import annotations

import asyncio
from typing import Any

from .ax_tree import AXTreeDiffer
from .contracts import CONTRACT_VERSION
from .executor import DesktopExecutor
from .native_client import HyprIPC, NativeWaylandClient
from .timing import FrameSubmissionFence, monotonic_ms


class WindowControlError(RuntimeError):
    """Raised when a window-targeted action is unsafe or impossible."""


def window_rect(win: dict[str, Any]) -> tuple[int, int, int, int]:
    at = win.get("at") or [0, 0]
    size = win.get("size") or [0, 0]
    return int(at[0]), int(at[1]), max(1, int(size[0])), max(1, int(size[1]))


def resolve_window_xy(
    win: dict[str, Any],
    x: float,
    y: float,
    coord_space: str = "normalized",
) -> tuple[int, int]:
    """Map window-local coordinates (0..1000 normalized or window px) to global layout px."""
    wx, wy, ww, wh = window_rect(win)
    if coord_space == "normalized":
        lx = max(0.0, min(1000.0, float(x))) / 1000.0 * (ww - 1)
        ly = max(0.0, min(1000.0, float(y))) / 1000.0 * (wh - 1)
        return wx + int(round(lx)), wy + int(round(ly))
    if coord_space == "window":
        return wx + int(round(float(x))), wy + int(round(float(y)))
    return int(round(float(x))), int(round(float(y)))


def guard_window_xy(win: dict[str, Any], sx: int, sy: int, margin: int = 0) -> None:
    """Refuse clicks/drags that would land outside the target window (`freefall --private`)."""
    wx, wy, ww, wh = window_rect(win)
    x0 = wx + margin
    y0 = wy + margin
    x1 = wx + ww - 1 - margin
    y1 = wy + wh - 1 - margin
    if not (x0 <= sx <= x1 and y0 <= sy <= y1):
        raise WindowControlError(
            f"target_guard refused ({sx},{sy}) outside window "
            f"{win.get('class') or win.get('address')} bounds [{x0},{y0}..{x1},{y1}]"
        )


def check_send_shortcut_safety(
    active_win: dict[str, Any],
    target_win: dict[str, Any],
    background: bool,
) -> tuple[bool, str]:
    """Apply hypruse's verified Hyprland/XWayland caveat before send_shortcut."""
    if not background:
        return True, ""
    if bool(active_win.get("xwayland")) and bool(target_win.get("xwayland")):
        if str(active_win.get("address")) != str(target_win.get("address")):
            return (
                False,
                "xwayland_bg_send_shortcut_refused: Hyprland delivers background keys between "
                "two XWayland windows to the focused one",
            )
    return True, ""


def plan_window_actions(
    win: dict[str, Any],
    actions: list[dict[str, Any]],
    coord_space: str = "normalized",
    target_guard: bool = True,
    ax: AXTreeDiffer | None = None,
) -> list[dict[str, Any]]:
    """Resolve every action to concrete global screen coords and validate guard bounds."""
    resolved: list[dict[str, Any]] = []
    for raw in actions:
        a = dict(raw)
        atype = str(a.get("type") or "").lower()
        space = a.get("coord_space", coord_space)
        if atype == "move" and a.get("relative"):
            if target_guard:
                raise WindowControlError("target_guard refused relative move without resolved window destination")
        elif atype in {"move", "click", "double_click", "right_click", "middle_click", "scroll"}:
            if "element_id" in a and a["element_id"] is not None:
                if ax is None:
                    if target_guard:
                        raise WindowControlError("target_guard refused element_id without AX tree to verify bounds")
                else:
                    node = ax.get_element(int(a["element_id"]))
                    center = node.center() if node else None
                    if center is None:
                        raise WindowControlError(f"target_guard refused unresolved element_id {a['element_id']}")
                    if target_guard:
                        guard_window_xy(win, center[0], center[1])
                    a.pop("element_id", None)
                    a["x"], a["y"] = center[0], center[1]
                    a["coord_space"] = "screen"
            elif "x" in a and "y" in a:
                sx, sy = resolve_window_xy(win, a["x"], a["y"], space)
                if target_guard:
                    guard_window_xy(win, sx, sy)
                a["x"] = sx
                a["y"] = sy
                a["coord_space"] = "screen"
            elif target_guard:
                raise WindowControlError(f"target_guard refused {atype} with omitted coordinates")
        elif atype == "drag":
            if "from" in a and isinstance(a["from"], (list, tuple)) and len(a["from"]) == 2:
                fx, fy = resolve_window_xy(win, a["from"][0], a["from"][1], space)
                if target_guard:
                    guard_window_xy(win, fx, fy)
                a["from"] = [fx, fy]
            elif "from_x" in a and "from_y" in a:
                fx, fy = resolve_window_xy(win, a["from_x"], a["from_y"], space)
                if target_guard:
                    guard_window_xy(win, fx, fy)
                a["from_x"], a["from_y"] = fx, fy
            elif target_guard:
                raise WindowControlError("drag requires 'from' or 'from_x'/'from_y' inside target window")

            if "to" in a and isinstance(a["to"], (list, tuple)) and len(a["to"]) == 2:
                tx, ty = resolve_window_xy(win, a["to"][0], a["to"][1], space)
                if target_guard:
                    guard_window_xy(win, tx, ty)
                a["to"] = [tx, ty]
            elif "to_x" in a and "to_y" in a:
                tx, ty = resolve_window_xy(win, a["to_x"], a["to_y"], space)
                if target_guard:
                    guard_window_xy(win, tx, ty)
                a["to_x"], a["to_y"] = tx, ty
            elif target_guard:
                raise WindowControlError("drag requires 'to' or 'to_x'/'to_y' inside target window")
            a["coord_space"] = "screen"
        resolved.append(a)
    return resolved


class WindowController:
    """High-level window-scoped capture + guarded action runner on top of skydive_wl."""

    def __init__(self, client: Any = None) -> None:
        self.client = client or NativeWaylandClient()
        self.hypr: HyprIPC = self.client.hypr
        self.fence = FrameSubmissionFence()
        self.executor = DesktopExecutor(client=self.client, fence=self.fence)
        self._started = False

    async def start(self) -> None:
        if not self._started:
            await self.client.start()
            self._started = True

    async def close(self) -> None:
        if self._started:
            await self.client.close()
            self._started = False

    def _require_window(self, target: str) -> dict[str, Any]:
        win = self.hypr.find_window(window=target)
        if not win:
            raise WindowControlError(f"window_not_found: {target}")
        return win

    async def capture_window(
        self,
        target: str,
        quality: int = 82,
        crop: list[float] | None = None,
        coord_space: str = "normalized",
        auto_fit: bool = True,
    ) -> dict[str, Any]:
        await self.start()
        win = self._require_window(target)
        fit_info = None
        if auto_fit and win.get("floating"):
            fit_info = self.hypr.fit_window(win)
            if fit_info.get("moved") or fit_info.get("resized"):
                await asyncio.sleep(0.05)
                win = self._require_window(str(win["address"]))

        visible, reason = self.hypr.is_window_visible(win)
        if not visible:
            return {"ok": False, "error": f"window_not_visible:{reason}", "window": win}

        wx, wy, ww, wh = window_rect(win)
        # Clip region to active output dimensions so CAP_REGION stays inside shm frame
        ox = max(0, wx)
        oy = max(0, wy)
        ow = min(ww - max(0, -wx), self.client.width - ox)
        oh = min(wh - max(0, -wy), self.client.height - oy)

        if crop and len(crop) == 4:
            cx, cy, cw, ch = [float(v) for v in crop]
            if cw <= 0 or ch <= 0:
                return {"ok": False, "error": "invalid_crop_size", "window": win}
            if coord_space == "normalized":
                rx = wx + int(round(cx / 1000.0 * ww))
                ry = wy + int(round(cy / 1000.0 * wh))
                rw = max(8, int(round(cw / 1000.0 * ww)))
                rh = max(8, int(round(ch / 1000.0 * wh)))
            else:
                rx, ry, rw, rh = wx + int(round(cx)), wy + int(round(cy)), int(round(cw)), int(round(ch))
            ox = max(0, rx)
            oy = max(0, ry)
            ow = min(rw - max(0, -rx), self.client.width - ox)
            oh = min(rh - max(0, -ry), self.client.height - oy)

        if ow <= 0 or oh <= 0:
            return {"ok": False, "error": "region_outside_output", "window": win}

        fid = self.fence.next_frame_id()
        frame = await self.client.capture_region(
            frame_id=fid,
            generation=self.fence.generation,
            rx=ox,
            ry=oy,
            rw=ow,
            rh=oh,
            quality=quality,
            overlay_cursor=False,
        )
        return {
            "ok": True,
            "window": {
                "address": win.get("address"),
                "class": win.get("class"),
                "title": win.get("title"),
                "at": [wx, wy],
                "size": [ww, wh],
                "workspace": (win.get("workspace") or {}).get("name"),
                "xwayland": bool(win.get("xwayland")),
                "floating": bool(win.get("floating")),
            },
            "region": [ox, oy, ow, oh],
            "fit": fit_info,
            "frame": frame,
        }

    async def wait_for_change(
        self,
        target: str,
        prev_hash: str,
        timeout_ms: float = 2000.0,
        poll_ms: float = 80.0,
    ) -> dict[str, Any]:
        deadline = monotonic_ms() + timeout_ms
        last_hash = prev_hash
        polls = 0
        while True:
            polls += 1
            res = await self.capture_window(target, quality=50, auto_fit=False)
            if not res.get("ok"):
                return {"ok": False, "changed": False, "polls": polls, "error": res.get("error")}
            h = res["frame"].frame_hash
            last_hash = h
            if h != prev_hash:
                return {"ok": True, "changed": True, "polls": polls, "hash": h}
            if monotonic_ms() >= deadline:
                return {"ok": True, "changed": False, "polls": polls, "hash": last_hash}
            await asyncio.sleep(poll_ms / 1000.0)

    async def _run_step(self, addr: str, win: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        stype = str(step.get("type") or "").lower()
        if stype == "shortcut":
            active_now = self.hypr.active_window()
            bg = str(active_now.get("address") or "") != addr
            safe, why = check_send_shortcut_safety(active_now, win, background=bg)
            if not safe:
                raise WindowControlError(why)
            out = self.hypr.send_shortcut(str(step.get("mods") or ""), str(step.get("key") or ""), address=addr)
            return {"type": "shortcut", **out}
        if stype == "wait_for_change":
            prev_h = str(step.get("prev_hash") or "")
            if not prev_h:
                snap = await self.capture_window(addr, quality=50, auto_fit=False)
                prev_h = snap["frame"].frame_hash if snap.get("ok") else ""
            out = await self.wait_for_change(addr, prev_hash=prev_h, timeout_ms=float(step.get("timeout_ms", 2000.0)))
            return {"type": "wait_for_change", **out}
        if stype in {"move", "click", "double_click", "right_click", "middle_click"} and "x" in step and "y" in step:
            # Compositor warp + 1px relative poke works reliably on XWayland and multi-monitor layouts.
            is_xwayland = bool(win.get("xwayland"))
            tx, ty = int(step["x"]), int(step["y"])
            self.hypr.move_cursor_abs(tx, ty)
            await self.client.move_rel(1, 0)
            await self.client.move_rel(-1, 0)
            await asyncio.sleep(0.055 if is_xwayland else 0.04)
            if is_xwayland and stype != "move":
                active_now = self.hypr.active_window() or {}
                active_addr = str(active_now.get("address") or "")
                if active_addr and active_addr != addr:
                    raise WindowControlError(f"window_focus_lost_after_warp:{active_addr}")
            self.executor.cursor_x, self.executor.cursor_y = tx, ty
            self.executor.guard.mark_synthetic_cursor(tx, ty)
            self.executor._synced_cursor = True
            if stype == "move":
                return {"type": "move", "x": step["x"], "y": step["y"], "ok": True}
            btn = "right" if stype == "right_click" else "middle" if stype == "middle_click" else "left"
            count = 2 if stype == "double_click" else 1
            r = await self.executor.execute({"type": "click", "button": btn, "count": count})
            return {"type": stype, "x": step["x"], "y": step["y"], **r}
        if stype == "text" and bool(win.get("xwayland")):
            # XWayland clipboard selection sync is asynchronous; guard focus and keep clipboard
            # alive long enough so XWayland never misses or double-pastes the selection.
            active_now = self.hypr.active_window() or {}
            active_addr = str(active_now.get("address") or "")
            if active_addr and active_addr != addr:
                raise WindowControlError(f"window_focus_lost_before_text:{active_addr}")
            orig_delay = self.executor.settings.clipboard_restore_delay_ms
            self.executor.settings.clipboard_restore_delay_ms = max(orig_delay, 180.0)
            try:
                return await self.executor.execute(step)
            finally:
                self.executor.settings.clipboard_restore_delay_ms = orig_delay
        return await self.executor.execute(step)

    async def act(
        self,
        target: str,
        actions: list[dict[str, Any]],
        coord_space: str = "normalized",
        dry_run: bool = False,
        target_guard: bool = True,
        auto_fit: bool = True,
        focus: bool = True,
        restore_focus: bool = False,
    ) -> dict[str, Any]:
        await self.start()
        win = self._require_window(target)
        prev_active = self.hypr.active_window()
        prev_addr = str(prev_active.get("address") or "")
        prev_ws = (prev_active.get("workspace") or {}).get("name")
        addr = str(win["address"])

        fit_info = None
        if auto_fit and win.get("floating") and not dry_run:
            fit_info = self.hypr.fit_window(win)
            if fit_info.get("moved") or fit_info.get("resized"):
                await asyncio.sleep(0.05)
                win = self._require_window(addr)

        if dry_run:
            plan = plan_window_actions(win, actions, coord_space=coord_space, target_guard=target_guard, ax=self.executor.ax)
            return {
                "contract_version": CONTRACT_VERSION,
                "ok": True,
                "dry_run": True,
                "window": {"address": addr, "class": win.get("class"), "at": win.get("at"), "size": win.get("size")},
                "planned_actions": plan,
            }

        visible, reason = self.hypr.is_window_visible(win)
        if focus and (not visible or prev_addr != addr):
            win_ws = (win.get("workspace") or {}).get("name")
            if not visible and win_ws:
                self.hypr.switch_workspace(win_ws)
                await asyncio.sleep(0.35)
            self.hypr.focus_window(address=addr)
            await asyncio.sleep(0.1)
            win = self._require_window(addr)
        elif not visible:
            raise WindowControlError(f"window_not_visible:{reason}")

        # Plan AFTER focus/fit so layout changes triggered by activation are respected.
        planned_rect = window_rect(win)
        plan = plan_window_actions(win, actions, coord_space=coord_space, target_guard=target_guard, ax=self.executor.ax)

        results: list[dict[str, Any]] = []
        failed_step: int | None = None
        failure_error = ""
        try:
            for idx, step in enumerate(plan):
                if target_guard and focus:
                    active_now = self.hypr.active_window()
                    active_addr = str(active_now.get("address") or "")
                    if active_addr and active_addr != addr:
                        failed_step = idx
                        failure_error = f"focus_lost_or_window_swapped:expected_{addr}_got_{active_addr}"
                        break
                    fresh_win = self.hypr.find_window(address=addr)
                    if not fresh_win or window_rect(fresh_win) != planned_rect:
                        failed_step = idx
                        failure_error = "window_moved_or_closed_before_step"
                        break
                step_res = await self._run_step(addr, win, step)
                results.append(step_res)
                if not step_res.get("ok"):
                    failed_step = idx
                    failure_error = str(step_res.get("error") or "step_failed")
                    break
        finally:
            await self.executor.release_all()
            if restore_focus and prev_addr and prev_addr != addr:
                if prev_ws:
                    self.hypr.switch_workspace(prev_ws)
                self.hypr.focus_window(address=prev_addr)

        if failed_step is not None:
            return {
                "contract_version": CONTRACT_VERSION,
                "ok": False,
                "status": "blocked" if "focus" in failure_error or "window" in failure_error else "failed",
                "error": failure_error,
                "failed_step": failed_step,
                "completed_prefix": failed_step,
                "skipped_suffix": max(0, len(plan) - failed_step),
                "rolled_back": False,
                "dry_run": False,
                "fit": fit_info,
                "results": results,
            }

        return {
            "contract_version": CONTRACT_VERSION,
            "ok": True,
            "status": "executed_unverified",
            "dry_run": False,
            "fit": fit_info,
            "results": results,
        }
