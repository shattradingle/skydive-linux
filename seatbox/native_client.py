"""Persistent async client for seatbox_wl (Wayland screencopy + virtual pointer/keyboard)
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
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .hypr_ipc import HyprIPC
from .timing import FrameMeta, monotonic_ms

__all__ = ["DEFAULT_WL_BIN", "HyprIPC", "NativeWaylandClient", "find_wl_binary"]

DEFAULT_WL_BIN = Path(__file__).resolve().parent.parent / "native" / "seatbox_wl"
_PACKAGED_WL_BIN = Path(__file__).resolve().parent / "bin" / "seatbox_wl"
_SYSTEM_WL_BINS = (Path("/usr/local/bin/seatbox_wl"), Path("/usr/bin/seatbox_wl"))
_log = logging.getLogger(__name__)


def find_wl_binary(binary_path: str | Path | None = None, *, env: dict[str, str] | None = None) -> tuple[Path, str]:
    """Resolve the native `seatbox_wl` helper binary with deterministic precedence."""
    if binary_path is not None:
        return Path(binary_path), "explicit"
    env_val = (env if env is not None else os.environ).get("SEATBOX_WL_BIN", "").strip()
    if env_val:
        return Path(env_val), "env"
    if DEFAULT_WL_BIN.exists():
        return DEFAULT_WL_BIN, "repo"
    if _PACKAGED_WL_BIN.exists():
        return _PACKAGED_WL_BIN, "package"
    which = shutil.which("seatbox_wl")
    if which:
        return Path(which), "path"
    for candidate in _SYSTEM_WL_BINS:
        if candidate.exists():
            return candidate, "system"
    return DEFAULT_WL_BIN, "missing"


def _clipboard_get_with_env(env: dict[str, str] | None) -> str | None:
    try:
        kwargs: dict[str, Any] = {"capture_output": True, "timeout": 0.5}
        if env is not None:
            kwargs["env"] = env
        r = subprocess.run(["wl-paste", "--no-newline"], **kwargs)
        if r.returncode != 0:
            return None
        return r.stdout.decode("utf-8")
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError) as exc:
        _log.debug("wl-paste failed: %s", exc)
        return None


def _clipboard_set_with_env(env: dict[str, str] | None, text: str) -> bool:
    try:
        # Detach stdout/stderr so wl-copy's background clipboard daemon never holds
        # an MCP stdio or subprocess capture pipe open.
        kwargs: dict[str, Any] = {
            "input": text.encode("utf-8"),
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
            "timeout": 0.5,
            "check": True,
        }
        if env is not None:
            kwargs["env"] = env
        subprocess.run(["wl-copy"], **kwargs)
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        _log.debug("wl-copy failed: %s", exc)
        return False


class _EnvClipboardMethod:
    """Descriptor supporting both `NativeWaylandClient.clipboard_set(...)` and scoped `client.clipboard_set(...)`."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn

    def __get__(self, instance: Any, _owner: Any = None) -> Callable[..., Any]:
        env = getattr(instance, "env", None) if instance is not None else None
        return lambda *args, **kwargs: self._fn(env, *args, **kwargs)


class NativeWaylandClient:
    """Persistent async bridge to the native C `seatbox_wl` process."""

    def __init__(self, binary_path: str | Path | None = None, *, env: dict[str, str] | None = None) -> None:
        resolved, source = find_wl_binary(binary_path, env=env)
        self.binary_path = resolved
        self.binary_source = source
        self.env: dict[str, str] | None = dict(env) if env is not None else None
        self.proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._lifecycle = asyncio.Lock()
        self.width: int = 1920
        self.height: int = 1080
        self.buf_width: int = 1920
        self.buf_height: int = 1080
        self.logical_x: int = 0
        self.logical_y: int = 0
        self.output_scale: int = 1
        self.output_transform: int = 0
        self.output_name: str = ""
        self.geometry_seq: int = 1
        self._geom_initialized: bool = False
        self.on_geometry_change: Callable[[], None] | None = None
        self.on_restart: Callable[[], None] | None = None
        self._session_open = False
        self.cmd_timeout_s: float = 5.0
        self.capture_timeout_s: float = 5.0
        self.has_screencopy: bool = False
        self.has_pointer: bool = False
        self.has_keyboard: bool = False
        self._ring: Any = None
        self._stderr_lines: deque[str] = deque(maxlen=64)
        self._stderr_task: asyncio.Task[None] | None = None
        self.hypr = HyprIPC(env=self.env)

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_lines.append(text)
        except (asyncio.CancelledError, OSError):
            pass

    async def _stop_stderr_drain(self) -> None:
        task = self._stderr_task
        self._stderr_task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def recent_stderr(self, max_lines: int = 8) -> str:
        if not self._stderr_lines:
            return ""
        return " | ".join(list(self._stderr_lines)[-max_lines:])

    def attach_ring(self, ring: Any) -> None:
        """Attach an optional FrameRingBuffer for strict-matched ~0 ms cached capture reads."""
        self._ring = ring

    def detach_ring(self) -> None:
        self._ring = None

    def _apply_geometry_header(self, hdr: dict[str, Any], *, initial: bool = False) -> bool:
        """Update cached output geometry from PING/CAP headers and notify fence on change."""
        new_w = int(hdr.get("logical_w") or hdr.get("out_w") or hdr.get("w") or hdr.get("src_w") or self.width)
        new_h = int(hdr.get("logical_h") or hdr.get("out_h") or hdr.get("h") or hdr.get("src_h") or self.height)
        new_buf_w = int(hdr.get("buf_w") or hdr.get("src_w") or new_w)
        new_buf_h = int(hdr.get("buf_h") or hdr.get("src_h") or new_h)
        new_lx = int(hdr["logical_x"]) if hdr.get("logical_x") is not None else self.logical_x
        new_ly = int(hdr["logical_y"]) if hdr.get("logical_y") is not None else self.logical_y
        new_scale = int(hdr["scale"]) if hdr.get("scale") is not None else self.output_scale
        new_transform = int(hdr["transform"]) if hdr.get("transform") is not None else self.output_transform
        new_name = str(hdr.get("output", self.output_name) or "")
        new_seq = int(hdr.get("geom_seq", self.geometry_seq) or self.geometry_seq)

        changed = (
            (new_w, new_h, new_scale, new_transform, new_name)
            != (self.width, self.height, self.output_scale, self.output_transform, self.output_name)
            or (new_seq != self.geometry_seq and self._geom_initialized)
        )
        self.width = new_w
        self.height = new_h
        self.buf_width = new_buf_w
        self.buf_height = new_buf_h
        self.logical_x = new_lx
        self.logical_y = new_ly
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
        allow_scaled: bool = True,
        allow_rotated: bool = True,
    ) -> tuple[bool, str]:
        if self.output_scale <= 0 or (not allow_scaled and self.output_scale != 1):
            return False, f"unsupported_output_scale:{self.output_scale}"
        if self.output_transform < 0 or self.output_transform > 7:
            return False, f"unsupported_output_transform:{self.output_transform}"
        if not allow_rotated and self.output_transform != 0:
            return False, f"unsupported_output_transform:{self.output_transform}"
        return True, ""

    async def start(self) -> dict[str, Any]:
        async with self._lifecycle:
            return await self._start()

    async def _start(self) -> dict[str, Any]:
        if self.proc and self.proc.returncode is None:
            return await self.ping()
        if not self.binary_path.exists():
            raise FileNotFoundError(
                f"seatbox_wl binary not found at {self.binary_path} "
                "(build with `make -C native` or set SEATBOX_WL_BIN)"
            )
        active_env = self.env if self.env is not None else os.environ
        if not active_env.get("WAYLAND_DISPLAY"):
            raise RuntimeError("no_wayland_display: WAYLAND_DISPLAY is not set")
        self._stderr_lines.clear()
        await self._stop_stderr_drain()
        self.proc = await asyncio.create_subprocess_exec(
            str(self.binary_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self.env,
            limit=16 * 1024 * 1024,
        )
        if self.proc.stderr is not None:
            self._stderr_task = asyncio.create_task(self._drain_stderr(self.proc.stderr))
        try:
            info = await self.ping()
        except BaseException:
            await self._abort_proc()
            raise
        self._apply_geometry_header(info, initial=True)
        self.has_screencopy = bool(info.get("has_screencopy"))
        self.has_pointer = bool(info.get("has_pointer"))
        self.has_keyboard = bool(info.get("has_keyboard"))
        self._session_open = True
        return info

    @property
    def needs_recovery(self) -> bool:
        return self._session_open and (self.proc is None or self.proc.returncode is not None)

    async def prepare_capture(self) -> None:
        """Reconnect only on a new observation. Never retry an interrupted command."""
        if not self.needs_recovery:
            return
        async with self._lifecycle:
            if self.needs_recovery:
                await self._start()
                if self.on_restart is not None:
                    self.on_restart()

    async def close(self) -> None:
        async with self._lifecycle:
            self._session_open = False
            proc = self.proc
            try:
                if proc and proc.returncode is None:
                    with contextlib.suppress(OSError, RuntimeError, ValueError, TimeoutError):
                        await self._cmd("QUIT")
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
            finally:
                # Cancellation can also arrive while waiting for a capture to release the lock.
                await self._abort_proc()

    async def _abort_proc(self) -> None:
        proc = self.proc
        if proc and proc.returncode is None:
            # Let the native helper release held keys and buttons before escalating.
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.5)
            except TimeoutError:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(OSError, TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
        if self.proc is proc:
            self.proc = None
            await self._stop_stderr_drain()

    async def restart(self) -> dict[str, Any]:
        """Cleanly close and restart seatbox_wl, notifying listeners to retire stale frames."""
        await self.close()
        info = await self.start()
        if self.on_restart is not None:
            self.on_restart()
        return info

    @staticmethod
    def _wire_line(line: str) -> bytes:
        data = line.encode("utf-8")
        if not data or len(data) > 510 or any(c in data for c in (b"\n", b"\r", b"\x00")):
            raise ValueError("invalid_native_command")
        return data + b"\n"

    @staticmethod
    def _reply(raw: bytes) -> dict[str, Any]:
        reply = json.loads(raw)
        if not isinstance(reply, dict) or not isinstance(reply.get("ok"), bool):
            raise ValueError("malformed reply")
        return reply

    async def _cmd(self, line: str) -> dict[str, Any]:
        async with self._lock:
            proc = self.proc
            if not proc or proc.returncode is not None:
                raise RuntimeError("seatbox_wl process is not running")
            assert proc.stdin and proc.stdout
            command = self._wire_line(line)
            try:
                proc.stdin.write(command)
                await asyncio.wait_for(proc.stdin.drain(), timeout=self.cmd_timeout_s)
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=self.cmd_timeout_s)
                if raw:
                    return self._reply(raw)
            except (ValueError, RecursionError) as exc:
                await self._abort_proc()
                raise RuntimeError("seatbox_wl malformed command reply") from exc
            except asyncio.CancelledError:
                await self._abort_proc()
                raise
            except TimeoutError as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl command timeout (stalled): {line.split()[0]}") from exc
            except OSError as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl pipe error: {exc}") from exc
            await self._abort_proc()
            raise RuntimeError("seatbox_wl closed stdout unexpectedly")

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
            proc = self.proc
            if not proc or proc.returncode is not None:
                raise RuntimeError("seatbox_wl process is not running")
            assert proc.stdin and proc.stdout
            t_mono = monotonic_ms()
            command = self._wire_line(cmd)
            try:
                proc.stdin.write(command)
                await asyncio.wait_for(proc.stdin.drain(), timeout=self.capture_timeout_s)
                raw_hdr = await asyncio.wait_for(proc.stdout.readline(), timeout=self.capture_timeout_s)
                if not raw_hdr:
                    await self._abort_proc()
                    raise RuntimeError(f"seatbox_wl closed stdout during {label}")
                hdr = self._reply(raw_hdr)
                if not hdr.get("ok"):
                    raise RuntimeError(f"seatbox_wl {label} error: {hdr.get('error')}")
                nbytes = hdr["bytes"]
                if type(nbytes) is not int or nbytes < 0 or (nbytes == 0) != (hdr.get("changed") is False):
                    raise ValueError("invalid JPEG length")
                if nbytes > 0:
                    jpg = await asyncio.wait_for(
                        proc.stdout.readexactly(nbytes),
                        timeout=self.capture_timeout_s,
                    )
                else:
                    jpg = b""
            except (KeyError, ValueError, RecursionError) as exc:
                # Binary data may already follow an unusable header. Do not parse it as the next reply.
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl malformed {label} reply") from exc
            except asyncio.CancelledError:
                await self._abort_proc()
                raise
            except TimeoutError as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl {label} timeout (stalled)") from exc
            except asyncio.IncompleteReadError as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl mid-frame disconnect during {label}: incomplete JPEG") from exc
            except OSError as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl {label} pipe error: {exc}") from exc
            geom_changed = self._apply_geometry_header(hdr)
            effective_gen = generation + 1 if geom_changed else generation
            raw_bbox = hdr.get("bbox")
            diff_bbox = tuple(int(v) for v in raw_bbox) if isinstance(raw_bbox, list) and len(raw_bbox) == 4 else None
            raw_lbbox = hdr.get("logical_bbox")
            logical_diff_bbox = tuple(int(v) for v in raw_lbbox) if isinstance(raw_lbbox, list) and len(raw_lbbox) == 4 else None
            if "rx" in hdr and logical_diff_bbox is None:
                # Older daemons only report the requested origin and actual JPEG size.
                x = max(0, min(self.width - 1, int(hdr["rx"])))
                y = max(0, min(self.height - 1, int(hdr["ry"])))
                logical_diff_bbox = (
                    x, y,
                    min(self.width - x, max(1, round(hdr["w"] * self.width / hdr["src_w"]))),
                    min(self.height - y, max(1, round(hdr["h"] * self.height / hdr["src_h"]))),
                )
            return FrameMeta(
                frame_id=frame_id,
                generation=effective_gen,
                capture_epoch_ms=int(hdr["ts_ms"]),
                capture_mono_ms=t_mono,
                width=int(hdr["w"]),
                height=int(hdr["h"]),
                src_width=int(hdr.get("logical_w") or hdr.get("out_w") or hdr["src_w"]),
                src_height=int(hdr.get("logical_h") or hdr.get("out_h") or hdr["src_h"]),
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
                changed=bool(hdr.get("changed", True)),
                full_frame=bool(hdr.get("full_frame", True)),
                diff_bbox=diff_bbox,  # type: ignore[arg-type]
                logical_diff_bbox=logical_diff_bbox,  # type: ignore[arg-type]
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
        *,
        use_ring: bool = False,
        max_age_ms: float = 50.0,
    ) -> FrameMeta:
        if use_ring and self._ring is not None:
            cached = self._ring.latest(
                scale=scale,
                quality=quality,
                generation=generation,
                max_age_ms=max_age_ms,
                geometry_seq=self.geometry_seq,
            )
            if cached is not None:
                return cached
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

    async def capture_diff(
        self,
        frame_id: int,
        generation: int,
        quality: int = 80,
        cursor_x: int = -1,
        cursor_y: int = -1,
        overlay_cursor: bool = False,
        prev_hash: str = "",
    ) -> FrameMeta:
        suffix = f" {prev_hash.strip()}" if prev_hash and prev_hash.strip() else ""
        cmd = f"CAP_DIFF {int(quality)} {int(cursor_x)} {int(cursor_y)} {1 if overlay_cursor else 0}{suffix}"
        return await self._send_capture(
            cmd, frame_id, generation, cursor_x, cursor_y, "diff capture",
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
        if not name or any(c.isspace() for c in name):
            raise ValueError("invalid_button_name")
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

    async def release_all(self) -> dict[str, Any]:
        """Atomically release all held pointer buttons, keys, and modifiers inside seatbox_wl."""
        res = await self._cmd("RELEASE_ALL")
        if not res.get("ok"):
            raise RuntimeError(f"RELEASE_ALL failed: {res}")
        return res

    clipboard_get = _EnvClipboardMethod(_clipboard_get_with_env)
    clipboard_set = _EnvClipboardMethod(_clipboard_set_with_env)
