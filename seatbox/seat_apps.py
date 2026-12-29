"""GPU-accelerated warm profile browser & GUI app launcher inside isolated seats."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from .policy import SecurityPolicy
from .seat import SeatHandle


def find_chromium_binary() -> str:
    """Resolve the configured executable or find a browser on PATH."""
    configured = os.environ.get("SEATBOX_CHROMIUM_BIN", "").strip()
    if configured:
        return shutil.which(configured) or ""
    for name in ("chromium", "chromium-browser", "google-chrome", "chrome"):
        executable = shutil.which(name)
        if executable:
            return executable
    return ""


def chromium_env_flags(env: dict[str, str] | None = None) -> list[str]:
    """Match software compositors. Disabling the sandbox requires an explicit CI opt-in."""
    source = env if env is not None else os.environ
    flags = []
    if source.get("SEATBOX_CHROMIUM_NO_SANDBOX", "").strip().lower() in ("1", "true", "yes"):
        flags.extend(["--no-sandbox", "--test-type", "--disable-infobars", "--disable-dev-shm-usage"])
    if source.get("WLR_RENDERER") == "pixman":
        # Chromium can leave a black surface on a live 1x -> 1.5x transition under pixman.
        flags.extend(["--disable-gpu", "--disable-features=WaylandFractionalScaleV1"])
    elif "--no-sandbox" in flags:
        flags.append("--disable-gpu")
    return flags


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_cdp_version(port: int, proc: subprocess.Popen[Any], timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.2, timeout_s)
    last_err = "timeout"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"chromium_exited_early:{proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.08)
    raise RuntimeError(f"cdp_ready_timeout:{last_err}")


def _kill_proc_group(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)


class SeatAppLauncher:
    """Launches allowlisted GUI apps & warm-profile headed Chromium strictly inside an isolated seat."""

    def __init__(self, policy: SecurityPolicy | None = None) -> None:
        self.policy = policy or SecurityPolicy()

    def launch_app(
        self,
        seat: SeatHandle,
        argv: list[str],
        *,
        allowlist: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        if not seat.is_healthy():
            return {"ok": False, "status": "unavailable", "error": f"seat_not_ready:{seat.seat_id}"}
        ok, reason = self.policy.check_seat_app(argv, allowlist=allowlist)
        if not ok:
            return {"ok": False, "status": "blocked", "error": f"policy_denied:{reason}"}
        exe = argv[0]
        if not os.path.isabs(exe):
            resolved = shutil.which(exe)
            if not resolved:
                return {"ok": False, "status": "unavailable", "error": f"app_not_found:{exe}"}
            argv = [resolved, *argv[1:]]
        elif not os.path.exists(exe):
            return {"ok": False, "status": "unavailable", "error": f"app_not_found:{exe}"}

        proc = subprocess.Popen(
            argv,
            env=dict(seat.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        seat.track_process(proc)
        return {"ok": True, "status": "ready", "pid": proc.pid, "seat_id": seat.seat_id, "app": Path(argv[0]).name}

    def launch_chromium(
        self,
        seat: SeatHandle,
        *,
        profile_dir: str | Path | None = None,
        cdp_port: int = 0,
        url: str = "about:blank",
        startup_timeout_s: float = 10.0,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        if not seat.is_healthy():
            return {"ok": False, "status": "unavailable", "error": f"seat_not_ready:{seat.seat_id}"}

        chrome = find_chromium_binary()
        if not chrome:
            return {"ok": False, "status": "unavailable", "error": "chromium_not_found"}

        ok_app, reason_app = self.policy.check_seat_app([chrome])
        if not ok_app:
            return {"ok": False, "status": "blocked", "error": f"policy_denied:{reason_app}"}

        prof = Path(profile_dir).expanduser() if profile_dir is not None else (seat.runtime_dir / "chromium-profile")
        ok_prof, reason_prof = self.policy.check_browser_profile_dir(prof)
        if not ok_prof:
            return {"ok": False, "status": "blocked", "error": f"policy_denied:{reason_prof}"}
        prof.mkdir(parents=True, exist_ok=True)

        port = int(cdp_port) if cdp_port and int(cdp_port) > 0 else _free_loopback_port()
        w = int(seat.output.get("w", 1280))
        h = int(seat.output.get("h", 720))
        argv = [
            chrome,
            "--ozone-platform=wayland",
            "--force-renderer-accessibility",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-sync",
            *chromium_env_flags(seat.env),
            f"--user-data-dir={prof}",
            f"--remote-debugging-port={port}",
            "--remote-debugging-address=127.0.0.1",
            f"--window-size={w},{h}",
            *(extra_args or []),
            url,
        ]
        proc = subprocess.Popen(
            argv,
            env=dict(seat.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        seat.track_process(proc)
        try:
            ver = _wait_cdp_version(port, proc, startup_timeout_s)
        except Exception as exc:
            _kill_proc_group(proc)
            return {"ok": False, "status": "unavailable", "error": f"chromium_start_failed:{exc}"}

        seat.register_browser(proc, port)
        return {
            "ok": True,
            "status": "ready",
            "seat_id": seat.seat_id,
            "pid": proc.pid,
            "cdp_port": port,
            "cdp_url": f"http://127.0.0.1:{port}",
            "profile_dir": str(prof),
            "version": ver,
        }
