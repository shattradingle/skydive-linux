"""Persistent async client for skydive_wl (Wayland screencopy + virtual pointer/keyboard)
plus direct Hyprland Unix socket IPC (<0.5ms) and clipboard-backed instant paste.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
from pathlib import Path
from typing import Any

from .timing import FrameMeta, monotonic_ms

DEFAULT_WL_BIN = Path(__file__).resolve().parent.parent / "native" / "skydive_wl"


class HyprIPC:
    """Direct Unix-socket client for Hyprland IPC (no subprocess spawn)."""

    def __init__(self) -> None:
        sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE", "")
        xdg = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        self.sock_path = f"{xdg}/hypr/{sig}/.socket.sock" if sig else ""

    @property
    def available(self) -> bool:
        return bool(self.sock_path and os.path.exists(self.sock_path))

    def query(self, cmd: str) -> str:
        if not self.available:
            return ""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            s.connect(self.sock_path)
            s.sendall(cmd.encode("utf-8"))
            chunks: list[bytes] = []
            while True:
                buf = s.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
        return b"".join(chunks).decode("utf-8", errors="replace")

    def query_json(self, cmd: str) -> Any:
        raw = self.query(f"j/{cmd}")
        return json.loads(raw) if raw else None

    def cursor_pos(self) -> tuple[int, int] | None:
        raw = self.query("cursorpos").strip()
        if "," not in raw:
            return None
        try:
            a, b = raw.split(",", 1)
            return int(a.strip()), int(b.strip())
        except ValueError:
            return None

    def active_window(self) -> dict[str, Any]:
        return self.query_json("activewindow") or {}

    def clients(self) -> list[dict[str, Any]]:
        return self.query_json("clients") or []

    def monitors(self) -> list[dict[str, Any]]:
        return self.query_json("monitors") or []

    def dispatch(self, dispatcher: str, arg: str = "") -> str:
        return self.query(f"dispatch {dispatcher} {arg}".strip())

    def focus_window(self, address: str | None = None, window_class: str | None = None, title: str | None = None) -> dict[str, Any]:
        if address:
            out = self.dispatch("focuswindow", f"address:{address}")
            return {"ok": out.strip() == "ok", "reply": out.strip(), "address": address}
        for c in self.clients():
            cls = str(c.get("class") or "")
            ttl = str(c.get("title") or "")
            if window_class and window_class.lower() in cls.lower():
                out = self.dispatch("focuswindow", f"address:{c['address']}")
                return {"ok": out.strip() == "ok", "reply": out.strip(), "window": {"address": c["address"], "class": cls, "title": ttl}}
            if title and title.lower() in ttl.lower():
                out = self.dispatch("focuswindow", f"address:{c['address']}")
                return {"ok": out.strip() == "ok", "reply": out.strip(), "window": {"address": c["address"], "class": cls, "title": ttl}}
        return {"ok": False, "error": "window_not_found"}

    def switch_workspace(self, workspace: str | int) -> dict[str, Any]:
        out = self.dispatch("workspace", str(workspace))
        return {"ok": out.strip() == "ok", "reply": out.strip(), "workspace": str(workspace)}

    def launch(self, command: str) -> dict[str, Any]:
        out = self.dispatch("exec", command)
        return {"ok": out.strip() == "ok", "reply": out.strip(), "command": command}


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
            except Exception:
                pass
            try:
                self.proc.terminate()
                await asyncio.wait_for(self.proc.wait(), timeout=1.0)
            except Exception:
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
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                raise RuntimeError("skydive_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            cmd = f"CAP {scale:.4f} {quality} {cursor_x} {cursor_y} {1 if overlay_cursor else 0}\n"
            t_mono = monotonic_ms()
            self.proc.stdin.write(cmd.encode("utf-8"))
            await self.proc.stdin.drain()
            raw_hdr = await self.proc.stdout.readline()
            if not raw_hdr:
                raise RuntimeError("skydive_wl closed stdout during capture")
            hdr = json.loads(raw_hdr.decode("utf-8"))
            if not hdr.get("ok"):
                raise RuntimeError(f"skydive_wl capture error: {hdr.get('error')}")
            nbytes = int(hdr["bytes"])
            jpg = await self.proc.stdout.readexactly(nbytes)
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
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                raise RuntimeError("skydive_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            cmd = f"CAP_REGION {int(rx)} {int(ry)} {int(rw)} {int(rh)} {int(quality)} {int(cursor_x)} {int(cursor_y)} {1 if overlay_cursor else 0}\n"
            t_mono = monotonic_ms()
            self.proc.stdin.write(cmd.encode("utf-8"))
            await self.proc.stdin.drain()
            raw_hdr = await self.proc.stdout.readline()
            if not raw_hdr:
                raise RuntimeError("skydive_wl closed stdout during region capture")
            hdr = json.loads(raw_hdr.decode("utf-8"))
            if not hdr.get("ok"):
                raise RuntimeError(f"skydive_wl region capture error: {hdr.get('error')}")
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
        except Exception:
            return None

    @staticmethod
    def clipboard_set(text: str) -> bool:
        try:
            subprocess.run(["wl-copy"], input=text.encode("utf-8"), timeout=0.5, check=True)
            return True
        except Exception:
            return False
