"""Persistent async client for seatbox_wl (Wayland screencopy + virtual pointer/keyboard)
plus direct Hyprland Unix socket IPC (<0.5ms) and clipboard-backed instant paste.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import mmap
import os
import shutil
import stat
import subprocess
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .hypr_ipc import HyprIPC
from .timing import FrameMeta, monotonic_ms

if TYPE_CHECKING:
    import numpy as np

__all__ = ["DEFAULT_WL_BIN", "HyprIPC", "NativeWaylandClient", "RawFrame", "find_wl_binary"]


@dataclass
class RawFrame:
    """Zero-copy SHM raw RGB24 frame with monotonic capture timestamp."""

    rgb: np.ndarray
    mono_ms: float
    width: int
    height: int

DEFAULT_WL_BIN = Path(__file__).resolve().parent.parent / "native" / "seatbox_wl"
_PACKAGED_WL_BIN = Path(__file__).resolve().parent / "bin" / "seatbox_wl"
_SYSTEM_WL_BINS = (Path("/usr/local/bin/seatbox_wl"), Path("/usr/bin/seatbox_wl"))
_log = logging.getLogger(__name__)


_CAP_RAW_UNSUPPORTED_TOKENS = (
    "unknown_cmd",
    "unknown",
    "not_implemented",
    "unrecognized",
    "unsupported_cmd",
)


def _is_valid_raw_shm_name(name: str) -> bool:
    return (
        bool(name)
        and name.startswith("seatbox-raw-")
        and "/" not in name
        and ".." not in name
        and "." not in name
        and "\x00" not in name
    )


def find_wl_binary(binary_path: str | Path | None = None) -> tuple[Path, str]:
    """Resolve the native `seatbox_wl` helper binary with deterministic precedence."""
    if binary_path is not None:
        return Path(binary_path), "explicit"
    env_val = os.environ.get("SEATBOX_WL_BIN", "").strip()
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
            "timeout": 2.0,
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
        resolved, source = find_wl_binary(binary_path)
        self.binary_path = resolved
        self.binary_source = source
        self.env: dict[str, str] | None = dict(env) if env is not None else None
        self.proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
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
        self.cmd_timeout_s: float = 5.0
        self.capture_timeout_s: float = 5.0
        self.has_screencopy: bool = False
        self.has_pointer: bool = False
        self.has_keyboard: bool = False
        self._ring: Any = None
        self._stderr_lines: deque[str] = deque(maxlen=64)
        self._stderr_task: asyncio.Task[None] | None = None
        self._cap_raw_unsupported: bool = False
        self._raw_fallback_seq: int = 0
        self._last_raw_shm: str | None = None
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
        async with self._start_lock:
            if self.proc is not None and self.proc.returncode is None:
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
            self._cap_raw_unsupported = False
            self._last_raw_shm = None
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
            info = await self.ping()
            self._apply_geometry_header(info, initial=True)
            self.has_screencopy = bool(info.get("has_screencopy"))
            self.has_pointer = bool(info.get("has_pointer"))
            self.has_keyboard = bool(info.get("has_keyboard"))
            return info

    def _unlink_raw_shm(self, pid: int | None = None) -> None:
        candidates: set[str] = set()
        if self._last_raw_shm:
            candidates.add(self._last_raw_shm.lstrip("/"))
            self._last_raw_shm = None
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
            candidates.add(f"seatbox-raw-{pid}")
        for name in candidates:
            if not _is_valid_raw_shm_name(name):
                continue
            with contextlib.suppress(FileNotFoundError, OSError):
                (Path("/dev/shm") / name).unlink()

    async def close(self) -> None:
        pid = getattr(self.proc, "pid", None) if self.proc is not None else None
        try:
            if self.proc and self.proc.returncode is None:
                try:
                    await self._cmd("QUIT")
                except (OSError, RuntimeError, ValueError) as exc:
                    _log.debug("QUIT failed during close: %s", exc)
                proc = self.proc
                if proc is not None and proc.returncode is None:
                    try:
                        proc.terminate()
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
                    except (OSError, TimeoutError) as exc:
                        _log.debug("terminate/wait failed during close, killing: %s", exc)
                        proc.kill()
            await self._stop_stderr_drain()
        finally:
            self.proc = None
            self._unlink_raw_shm(pid)

    async def _abort_proc(self) -> None:
        proc = self.proc
        pid = getattr(proc, "pid", None) if proc is not None else None
        self.proc = None
        try:
            if proc and proc.returncode is None:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(OSError, TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
            await self._stop_stderr_drain()
        finally:
            self._unlink_raw_shm(pid)

    async def restart(self) -> dict[str, Any]:
        """Cleanly close and restart seatbox_wl, notifying listeners to retire stale frames."""
        await self.close()
        info = await self.start()
        if self.on_restart is not None:
            self.on_restart()
        return info

    async def _cmd(self, line: str) -> dict[str, Any]:
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                raise RuntimeError("seatbox_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            try:
                self.proc.stdin.write((line + "\n").encode("utf-8"))
                await asyncio.wait_for(self.proc.stdin.drain(), timeout=self.cmd_timeout_s)
                raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout=self.cmd_timeout_s)
            except asyncio.CancelledError:
                await self._abort_proc()
                raise
            except TimeoutError as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl command timeout (stalled): {line.split()[0]}") from exc
            except OSError as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl pipe error: {exc}") from exc
            if not raw:
                await self._abort_proc()
                raise RuntimeError("seatbox_wl closed stdout unexpectedly")
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl stdout framing desync during {line.split()[0]}") from exc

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
                raise RuntimeError("seatbox_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            t_mono = monotonic_ms()
            try:
                self.proc.stdin.write((cmd + "\n").encode("utf-8"))
                await asyncio.wait_for(self.proc.stdin.drain(), timeout=self.capture_timeout_s)
                raw_hdr = await asyncio.wait_for(self.proc.stdout.readline(), timeout=self.capture_timeout_s)
                if not raw_hdr:
                    await self._abort_proc()
                    raise RuntimeError(f"seatbox_wl closed stdout during {label}")
                hdr = json.loads(raw_hdr.decode("utf-8"))
                if not isinstance(hdr, dict):
                    raise ValueError("capture header must be an object")
                if not hdr.get("ok"):
                    raise RuntimeError(f"seatbox_wl {label} error: {hdr.get('error')}")
                nbytes = hdr["bytes"]
                if type(nbytes) is not int or nbytes < 0:
                    raise ValueError("invalid payload length")
                if "changed" in hdr and (nbytes == 0) != (hdr.get("changed") is False):
                    raise ValueError("payload length mismatches changed flag")
                if nbytes > 0:
                    jpg = await asyncio.wait_for(
                        self.proc.stdout.readexactly(nbytes),
                        timeout=self.capture_timeout_s,
                    )
                else:
                    jpg = b""
            except asyncio.CancelledError:
                await self._abort_proc()
                raise
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, ValueError, RecursionError) as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl stdout framing desync during {label}") from exc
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

    async def _capture_raw_fallback(self, scale: float) -> RawFrame:
        import numpy as np
        from PIL import Image

        self._raw_fallback_seq += 1
        meta = await self.capture(
            frame_id=self._raw_fallback_seq,
            generation=1,
            scale=scale,
            quality=85,
            overlay_cursor=False,
        )
        with Image.open(io.BytesIO(meta.jpeg_bytes)) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
        h, w = int(arr.shape[0]), int(arr.shape[1])
        return RawFrame(rgb=arr, mono_ms=meta.capture_mono_ms, width=w, height=h)

    async def capture_raw(self, scale: float = 1.0) -> RawFrame:
        """Capture packed RGB24 directly via POSIX SHM (CAP_RAW), falling back to JPEG capture if unsupported."""
        if self._cap_raw_unsupported:
            return await self._capture_raw_fallback(scale)

        import numpy as np

        use_fallback = False
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                raise RuntimeError("seatbox_wl process is not running")
            assert self.proc.stdin and self.proc.stdout
            t_mono = monotonic_ms()
            cmd = f"CAP_RAW {float(scale):.4f}"
            try:
                self.proc.stdin.write((cmd + "\n").encode("utf-8"))
                await asyncio.wait_for(self.proc.stdin.drain(), timeout=self.capture_timeout_s)
                raw_hdr = await asyncio.wait_for(self.proc.stdout.readline(), timeout=self.capture_timeout_s)
                if not raw_hdr:
                    await self._abort_proc()
                    raise RuntimeError("seatbox_wl closed stdout during raw capture")
                hdr = json.loads(raw_hdr.decode("utf-8"))
            except asyncio.CancelledError:
                await self._abort_proc()
                raise
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                await self._abort_proc()
                raise RuntimeError("seatbox_wl stdout framing desync during raw capture") from exc
            except TimeoutError as exc:
                await self._abort_proc()
                raise RuntimeError("seatbox_wl raw capture timeout (stalled)") from exc
            except OSError as exc:
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl raw capture pipe error: {exc}") from exc

            if not isinstance(hdr, dict):
                await self._abort_proc()
                raise RuntimeError(f"seatbox_wl invalid CAP_RAW response type: {type(hdr).__name__}")

            if not hdr.get("ok"):
                err = str(hdr.get("error") or "")
                err_low = err.lower()
                if any(tok in err_low for tok in _CAP_RAW_UNSUPPORTED_TOKENS):
                    self._cap_raw_unsupported = True
                    use_fallback = True
                else:
                    raise RuntimeError(f"seatbox_wl raw capture error: {err}")
            else:
                try:
                    shm_raw = hdr["shm"]
                    raw_w = hdr["w"]
                    raw_h = hdr["h"]
                    raw_bytes = hdr["bytes"]
                    if not isinstance(shm_raw, str) or isinstance(raw_w, bool) or isinstance(raw_h, bool) or isinstance(raw_bytes, bool):
                        raise TypeError("malformed CAP_RAW header field types")
                    shm_name = shm_raw.lstrip("/")
                    w = int(raw_w)
                    h = int(raw_h)
                    nbytes = int(raw_bytes)
                except (TypeError, ValueError, KeyError) as exc:
                    await self._abort_proc()
                    raise RuntimeError(f"seatbox_wl invalid CAP_RAW metadata: {hdr}") from exc

                if not _is_valid_raw_shm_name(shm_name) or w <= 0 or h <= 0 or nbytes != w * h * 3:
                    await self._abort_proc()
                    raise RuntimeError(f"seatbox_wl invalid CAP_RAW metadata: {hdr}")

                self._last_raw_shm = shm_name
                shm_path = Path("/dev/shm") / shm_name
                fd = -1
                mm: mmap.mmap | None = None
                view: Any = None
                rgb: np.ndarray | None = None
                read_err: Exception | None = None
                try:
                    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                    fd = os.open(shm_path, open_flags)
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_size < nbytes:
                        raise ValueError(
                            f"invalid raw SHM file ({shm_path}): mode={oct(st.st_mode)} uid={st.st_uid} size={st.st_size} need={nbytes}"
                        )
                    mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
                    view = np.frombuffer(mm, dtype=np.uint8, count=nbytes).reshape((h, w, 3))
                    rgb = view.copy()
                except (OSError, ValueError, BufferError) as exc:
                    read_err = exc
                finally:
                    if view is not None:
                        del view
                    if mm is not None:
                        with contextlib.suppress(OSError, ValueError):
                            mm.close()
                    if fd >= 0:
                        with contextlib.suppress(OSError):
                            os.close(fd)
                if read_err is not None or rgb is None:
                    await self._abort_proc()
                    raise RuntimeError(f"seatbox_wl raw SHM read failed ({shm_path}): {read_err}") from read_err
                if "logical_w" in hdr or "out_w" in hdr:
                    self._apply_geometry_header(hdr)
                return RawFrame(rgb=rgb, mono_ms=t_mono, width=w, height=h)

        if use_fallback:
            return await self._capture_raw_fallback(scale)
        raise RuntimeError("seatbox_wl raw capture failed unexpectedly")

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
