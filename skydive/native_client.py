"""Persistent async client for skydive_wl (Wayland screencopy + virtual pointer/keyboard)
plus direct Hyprland Unix socket IPC (<0.5ms) and clipboard-backed instant paste.
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from .hypr_ipc import HyprIPC
from .timing import FrameMeta, monotonic_ms

__all__ = ["DEFAULT_WL_BIN", "HyprIPC", "NativeWaylandClient"]

DEFAULT_WL_BIN = Path(__file__).resolve().parent.parent / "native" / "skydive_wl"
_log = logging.getLogger(__name__)


class NativeWaylandClient:
    """Persistent async bridge to the native C `skydive_wl` process."""

    def __init__(self, binary_path: str | Path | None = None) -> None:
        self.binary_path = Path(binary_path) if binary_path else DEFAULT_WL_BIN
        self.proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self.width: int = 1920
        self.height: int = 1080
        self.has_screencopy: bool = False
        self.has_pointer: bool = False
        self.has_keyboard: bool = False
        self.hypr = HyprIPC()

    async def start(self) -> dict[str, Any]:
        if self.proc and self.proc.returncode is None:
            return await self.ping()
        if not self.binary_path.exists():
            raise FileNotFoundError(f"skydive_wl binary not found at {self.binary_path}")
        self.proc = await asyncio.create_subprocess_exec(
            str(self.binary_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=16 * 1024 * 1024,
        )
        info = await self.ping()
        self.width = int(info.get("w") or 1920)
        self.height = int(info.get("h") or 1080)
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

    async def _cmd(self, line: str) -> dict[str, Any]:
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                raise RuntimeError("skydive_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write((line + "\n").encode("utf-8"))
            await self.proc.stdin.drain()
            raw = await self.proc.stdout.readline()
            if not raw:
                raise RuntimeError("skydive_wl closed stdout unexpectedly")
            return json.loads(raw.decode("utf-8"))

    async def ping(self) -> dict[str, Any]:
        return await self._cmd("PING")

    async def _send_capture(
        self,
        cmd: str,
        frame_id: int,
        generation: int,
        cursor_x: int,
        cursor_y: int,
        label: str,
    ) -> FrameMeta:
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                raise RuntimeError("skydive_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            t_mono = monotonic_ms()
            self.proc.stdin.write((cmd + "\n").encode("utf-8"))
            await self.proc.stdin.drain()
            raw_hdr = await self.proc.stdout.readline()
            if not raw_hdr:
                raise RuntimeError(f"skydive_wl closed stdout during {label}")
            hdr = json.loads(raw_hdr.decode("utf-8"))
            if not hdr.get("ok"):
                raise RuntimeError(f"skydive_wl {label} error: {hdr.get('error')}")
            jpg = await self.proc.stdout.readexactly(int(hdr["bytes"]))
            return FrameMeta(
                frame_id=frame_id,
                generation=generation,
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
        return await self._send_capture(cmd, frame_id, generation, cursor_x, cursor_y, "capture")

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
        return await self._send_capture(cmd, frame_id, generation, cursor_x, cursor_y, "region capture")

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
            subprocess.run(["wl-copy"], input=text.encode("utf-8"), timeout=0.5, check=True)
            return True
        except (OSError, subprocess.SubprocessError) as exc:
            _log.debug("wl-copy failed: %s", exc)
            return False
