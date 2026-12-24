"""Persistent async client for skydive_wl (Wayland screencopy + virtual pointer/keyboard)
plus direct Hyprland Unix socket IPC (<0.5ms) and clipboard-backed instant paste.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .hypr_ipc import HyprIPC
from .timing import FrameMeta, monotonic_ms

__all__ = ["DEFAULT_WL_BIN", "HyprIPC", "NativeWaylandClient", "find_wl_binary"]

DEFAULT_WL_BIN = Path(__file__).resolve().parent.parent / "native" / "skydive_wl"
_PACKAGED_WL_BIN = Path(__file__).resolve().parent / "bin" / "skydive_wl"
_SYSTEM_WL_BINS = (Path("/usr/local/bin/skydive_wl"), Path("/usr/bin/skydive_wl"))
_log = logging.getLogger(__name__)


def find_wl_binary(binary_path: str | Path | None = None) -> tuple[Path, str]:
    """Resolve the native `skydive_wl` helper binary with deterministic precedence."""
    if binary_path is not None:
        return Path(binary_path), "explicit"
    env_val = os.environ.get("SKYDIVE_WL_BIN", "").strip()
    if env_val:
        return Path(env_val), "env"
    if DEFAULT_WL_BIN.exists():
        return DEFAULT_WL_BIN, "repo"
    if _PACKAGED_WL_BIN.exists():
        return _PACKAGED_WL_BIN, "package"
    which = shutil.which("skydive_wl")
    if which:
        return Path(which), "path"
    for candidate in _SYSTEM_WL_BINS:
        if candidate.exists():
            return candidate, "system"
    return DEFAULT_WL_BIN, "missing"


class NativeWaylandClient:
    """Persistent async bridge to the native C `skydive_wl` process."""

    def __init__(self, binary_path: str | Path | None = None) -> None:
        resolved, source = find_wl_binary(binary_path)
        self.binary_path = resolved
        self.binary_source = source
        self.proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self.width: int = 1920
        self.height: int = 1080
        self.output_scale: int = 1
        self.output_transform: int = 0
        self.output_name: str = ""
        self.geometry_seq: int = 1
        self._geom_initialized: bool = False
        self.on_geometry_change: Callable[[], None] | None = None
        self.on_restart: Callable[[], None] | None = None
        self.cmd_timeout_s: float = 5.0
        self.capture_timeout_s: float = 5.0
        self.has_screencopy: bool = False
        self.has_pointer: bool = False
        self.has_keyboard: bool = False
        self.hypr = HyprIPC()

    def _apply_geometry_header(self, hdr: dict[str, Any], *, initial: bool = False) -> bool:
        """Update cached output geometry from PING/CAP headers and notify fence on change."""
        new_w = int(hdr.get("out_w") or hdr.get("w") or hdr.get("src_w") or self.width)
        new_h = int(hdr.get("out_h") or hdr.get("h") or hdr.get("src_h") or self.height)
        new_scale = int(hdr.get("scale", self.output_scale) or 1)
        new_transform = int(hdr.get("transform", self.output_transform) or 0)
        new_name = str(hdr.get("output", self.output_name) or "")
        new_seq = int(hdr.get("geom_seq", self.geometry_seq) or self.geometry_seq)

        changed = (
            (new_w, new_h, new_scale, new_transform, new_name)
            != (self.width, self.height, self.output_scale, self.output_transform, self.output_name)
            or (new_seq != self.geometry_seq and self._geom_initialized)
        )
        self.width = new_w
        self.height = new_h
        self.output_scale = new_scale
        self.output_transform = new_transform
        self.output_name = new_name
        self.geometry_seq = new_seq
        was_init = self._geom_initialized
        self._geom_initialized = True
        if changed and not initial and (was_init or self.on_geometry_change is not None) and self.on_geometry_change is not None:
            self.on_geometry_change()
        return changed

    def current_geometry(self) -> tuple[int, int, int, int]:
        return (self.width, self.height, self.output_scale, self.output_transform)

    def check_supported_geometry(
        self,
        *,
        allow_scaled: bool = False,
        allow_rotated: bool = False,
    ) -> tuple[bool, str]:
        if not allow_scaled and self.output_scale != 1:
            return False, f"unsupported_output_scale:{self.output_scale}"
        if not allow_rotated and self.output_transform != 0:
            return False, f"unsupported_output_transform:{self.output_transform}"
        return True, ""

    async def start(self) -> dict[str, Any]:
        if self.proc and self.proc.returncode is None:
            return await self.ping()
        if not self.binary_path.exists():
            raise FileNotFoundError(
                f"skydive_wl binary not found at {self.binary_path} "
                "(build with `make -C native` or set SKYDIVE_WL_BIN)"
            )
        if not os.environ.get("WAYLAND_DISPLAY"):
            raise RuntimeError("no_wayland_display: WAYLAND_DISPLAY is not set")
        self.proc = await asyncio.create_subprocess_exec(
            str(self.binary_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=16 * 1024 * 1024,
        )
        info = await self.ping()
        self._apply_geometry_header(info, initial=True)
        self.has_screencopy = bool(info.get("has_screencopy"))
        self.has_pointer = bool(info.get("has_pointer"))
        self.has_keyboard = bool(info.get("has_keyboard"))
        return info

    async def close(self) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                await self._cmd("QUIT")
            except (OSError, RuntimeError, ValueError) as exc:
                _log.debug("QUIT failed during close: %s", exc)
            try:
                self.proc.terminate()
                await asyncio.wait_for(self.proc.wait(), timeout=1.0)
            except (OSError, TimeoutError) as exc:
                _log.debug("terminate/wait failed during close, killing: %s", exc)
                self.proc.kill()
        self.proc = None

    async def _abort_proc(self) -> None:
        proc = self.proc
        self.proc = None
        if proc and proc.returncode is None:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(OSError, TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=1.0)

    async def restart(self) -> dict[str, Any]:
        """Cleanly close and restart skydive_wl, notifying listeners to retire stale frames."""
        await self.close()
        info = await self.start()
        if self.on_restart is not None:
            self.on_restart()
        return info

    async def _cmd(self, line: str) -> dict[str, Any]:
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                raise RuntimeError("skydive_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            try:
                self.proc.stdin.write((line + "\n").encode("utf-8"))
                await asyncio.wait_for(self.proc.stdin.drain(), timeout=self.cmd_timeout_s)
                raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout=self.cmd_timeout_s)
            except TimeoutError as exc:
                await self._abort_proc()
                raise RuntimeError(f"skydive_wl command timeout (stalled): {line.split()[0]}") from exc
            except OSError as exc:
                await self._abort_proc()
                raise RuntimeError(f"skydive_wl pipe error: {exc}") from exc
            if not raw:
                await self._abort_proc()
                raise RuntimeError("skydive_wl closed stdout unexpectedly")
            return json.loads(raw.decode("utf-8"))

    async def ping(self) -> dict[str, Any]:
        info = await self._cmd("PING")
        if info.get("ok") and self._geom_initialized:
            self._apply_geometry_header(info)
        return info

    async def select_output(self, name: str) -> dict[str, Any]:
        """Switch active capture/input output by wl_output name (e.g. 'DP-2')."""
        clean = (name or "").strip()
        if not clean or any(ch.isspace() for ch in clean):
            raise ValueError(f"invalid output name: {name!r}")
        info = await self._cmd(f"OUTPUT {clean}")
        if not info.get("ok"):
            raise RuntimeError(f"OUTPUT failed: {info}")
        self._apply_geometry_header(info)
        return info

    async def _send_capture(
        self,
        cmd: str,
        frame_id: int,
        generation: int,
        cursor_x: int,
        cursor_y: int,
        label: str,
        *,
        req_scale: float = 0.6667,
        req_quality: int = 75,
    ) -> FrameMeta:
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                raise RuntimeError("skydive_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            t_mono = monotonic_ms()
            try:
                self.proc.stdin.write((cmd + "\n").encode("utf-8"))
                await asyncio.wait_for(self.proc.stdin.drain(), timeout=self.capture_timeout_s)
                raw_hdr = await asyncio.wait_for(self.proc.stdout.readline(), timeout=self.capture_timeout_s)
                if not raw_hdr:
                    await self._abort_proc()
                    raise RuntimeError(f"skydive_wl closed stdout during {label}")
                hdr = json.loads(raw_hdr.decode("utf-8"))
                if not hdr.get("ok"):
                    raise RuntimeError(f"skydive_wl {label} error: {hdr.get('error')}")
                jpg = await asyncio.wait_for(
                    self.proc.stdout.readexactly(int(hdr["bytes"])),
                    timeout=self.capture_timeout_s,
                )
            except TimeoutError as exc:
                await self._abort_proc()
                raise RuntimeError(f"skydive_wl {label} timeout (stalled)") from exc
            except asyncio.IncompleteReadError as exc:
                await self._abort_proc()
                raise RuntimeError(f"skydive_wl mid-frame disconnect during {label}: incomplete JPEG") from exc
            except OSError as exc:
                await self._abort_proc()
                raise RuntimeError(f"skydive_wl {label} pipe error: {exc}") from exc
            geom_changed = self._apply_geometry_header(hdr)
            effective_gen = generation + 1 if geom_changed else generation
            return FrameMeta(
                frame_id=frame_id,
                generation=effective_gen,
                capture_epoch_ms=int(hdr["ts_ms"]),
                capture_mono_ms=t_mono,
                width=int(hdr["w"]),
                height=int(hdr["h"]),
                src_width=int(hdr.get("out_w") or hdr["src_w"]),
                src_height=int(hdr.get("out_h") or hdr["src_h"]),
                cap_ms=float(hdr["cap_ms"]),
                enc_ms=float(hdr["enc_ms"]),
                frame_hash=str(hdr["hash"]),
                jpeg_bytes=jpg,
                cursor_x=cursor_x,
                cursor_y=cursor_y,
                req_scale=req_scale,
                req_quality=req_quality,
                output_scale=self.output_scale,
                output_transform=self.output_transform,
                output_name=self.output_name,
                geometry_seq=self.geometry_seq,
            )

    async def capture(
        self,
        frame_id: int,
        generation: int,
        scale: float = 0.6667,
        quality: int = 75,
        cursor_x: int = -1,
        cursor_y: int = -1,
        overlay_cursor: bool = True,
    ) -> FrameMeta:
        cmd = f"CAP {scale:.4f} {quality} {cursor_x} {cursor_y} {1 if overlay_cursor else 0}"
        return await self._send_capture(
            cmd, frame_id, generation, cursor_x, cursor_y, "capture",
            req_scale=scale, req_quality=quality,
        )

    async def capture_region(
        self,
        frame_id: int,
        generation: int,
        rx: int,
        ry: int,
        rw: int,
        rh: int,
        quality: int = 85,
        cursor_x: int = -1,
        cursor_y: int = -1,
        overlay_cursor: bool = False,
    ) -> FrameMeta:
        cmd = (
            f"CAP_REGION {int(rx)} {int(ry)} {int(rw)} {int(rh)} "
            f"{int(quality)} {int(cursor_x)} {int(cursor_y)} {1 if overlay_cursor else 0}"
        )
        return await self._send_capture(
            cmd, frame_id, generation, cursor_x, cursor_y, "region capture",
            req_scale=1.0, req_quality=quality,
        )

    async def move_abs(self, x: int, y: int) -> None:
        res = await self._cmd(f"MOVE {int(x)} {int(y)}")
        if not res.get("ok"):
            raise RuntimeError(f"MOVE failed: {res}")

    async def move_rel(self, dx: float, dy: float) -> None:
        res = await self._cmd(f"REL {dx:.3f} {dy:.3f}")
        if not res.get("ok"):
            raise RuntimeError(f"REL failed: {res}")

    async def button(self, name: str, down: bool) -> None:
        res = await self._cmd(f"BTN {name} {1 if down else 0}")
        if not res.get("ok"):
            raise RuntimeError(f"BTN failed: {res}")

    async def scroll(self, dx: float, dy: float) -> None:
        res = await self._cmd(f"SCROLL {dx:.3f} {dy:.3f}")
        if not res.get("ok"):
            raise RuntimeError(f"SCROLL failed: {res}")

    async def key(self, evdev_code: int, down: bool) -> None:
        res = await self._cmd(f"KEY {int(evdev_code)} {1 if down else 0}")
        if not res.get("ok"):
            raise RuntimeError(f"KEY failed: {res}")

    async def modifiers(self, depressed: int, latched: int = 0, locked: int = 0, group: int = 0) -> None:
        res = await self._cmd(f"MODS {int(depressed)} {int(latched)} {int(locked)} {int(group)}")
        if not res.get("ok"):
            raise RuntimeError(f"MODS failed: {res}")

    @staticmethod
    def clipboard_get() -> str | None:
        try:
            r = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, text=True, timeout=0.5)
            return r.stdout if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError) as exc:
            _log.debug("wl-paste failed: %s", exc)
            return None

    @staticmethod
    def clipboard_set(text: str) -> bool:
        try:
            # Detach stdout/stderr so wl-copy's background clipboard daemon never holds
            # an MCP stdio or subprocess capture pipe open.
            subprocess.run(
                ["wl-copy"],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                timeout=0.5,
                check=True,
            )
            return True
        except (OSError, subprocess.SubprocessError) as exc:
            _log.debug("wl-copy failed: %s", exc)
            return False
