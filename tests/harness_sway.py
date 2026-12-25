"""Private headless Sway + isolated D-Bus/AT-SPI multi-app oracle harness (T0002).

NEVER touches the host WAYLAND_DISPLAY, HYPRLAND_INSTANCE_SIGNATURE, DISPLAY,
DBUS_SESSION_BUS_ADDRESS, AT_SPI_BUS_ADDRESS, or host clipboard.
"""
from __future__ import annotations

import contextlib
import http.server
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

CHROMIUM_CANDIDATES = (
    "/home/zero/.opencode/bin/chromium",
    shutil.which("chromium") or "",
    shutil.which("google-chrome") or "",
)
TERMINAL_CANDIDATES = (
    shutil.which("alacritty") or "",
    shutil.which("kitty") or "",
    shutil.which("foot") or "",
)
ATSPI_CONF_CANDIDATES = (
    "/usr/share/defaults/at-spi2/accessibility.conf",
    "/usr/share/dbus-1/accessibility.conf",
)
ATSPI_REG_CANDIDATES = (
    "/usr/lib/at-spi2-registryd",
    "/usr/libexec/at-spi2-registryd",
    "/usr/lib/at-spi2-core/at-spi2-registryd",
)


def _first_existing(paths: tuple[str, ...]) -> str:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return ""


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class LocalFormCollector:
    """Loopback-only HTTP fixture serving a form and recording submitted JSON payloads."""

    def __init__(self, *, initial_value: str = "") -> None:
        self.initial_value = initial_value
        self.submissions: list[dict[str, Any]] = []
        self._event = threading.Event()
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> str:
        collector = self
        html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Skydive Form Oracle</title></head>
<body style="font-family:sans-serif;padding:40px">
  <form id="f" method="POST" action="/submit">
    <label for="q">Query</label>
    <input id="q" name="q" aria-label="Query" value="{collector.initial_value}" autofocus />
    <button id="sub" type="submit">Submit</button>
  </form>
  <script>
    document.getElementById('f').addEventListener('submit', async (e) => {{
      e.preventDefault();
      const val = document.getElementById('q').value;
      await fetch('/submit', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{value: val}})
      }});
      document.title = 'SUBMITTED:' + val;
    }});
  </script>
</body></html>""".encode("utf-8")

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n).decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    data = {"raw": raw}
                collector.submissions.append(data)
                collector._event.set()
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{port}/"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def wait_submission(self, timeout_s: float = 5.0) -> dict[str, Any] | None:
        if self._event.wait(timeout_s) and self.submissions:
            return self.submissions[-1]
        return None

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def __enter__(self) -> LocalFormCollector:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


class HeadlessSwayHarness:
    """Isolated headless Sway compositor with private D-Bus, AT-SPI2, and clipboard."""

    def __init__(
        self,
        *,
        width: int = 1920,
        height: int = 1080,
        scale: float = 1.0,
        transform: str = "normal",
        startup_timeout_s: float = 5.0,
        enable_atspi: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.scale = scale
        self.transform = transform
        self.startup_timeout_s = startup_timeout_s
        self.enable_atspi = enable_atspi

        self.runtime_dir: Path | None = None
        self.env: dict[str, str] = {}
        self.wayland_display: str = ""
        self.boot_ms: float = 0.0
        self._procs: list[subprocess.Popen[Any]] = []
        self._tracked_pids: list[int] = []
        self._started: bool = False

    def _base_env(self, runtime_dir: Path) -> dict[str, str]:
        env = dict(os.environ)
        for key in (
            "WAYLAND_DISPLAY",
            "HYPRLAND_INSTANCE_SIGNATURE",
            "SWAYSOCK",
            "I3SOCK",
            "DISPLAY",
            "DBUS_SESSION_BUS_ADDRESS",
            "AT_SPI_BUS_ADDRESS",
        ):
            env.pop(key, None)
        env["XDG_RUNTIME_DIR"] = str(runtime_dir)
        env["WLR_BACKENDS"] = "headless"
        env["WLR_LIBINPUT_NO_DEVICES"] = "1"
        env["XDG_SESSION_TYPE"] = "wayland"
        env["GDK_BACKEND"] = "wayland"
        env["QT_QPA_PLATFORM"] = "wayland"
        env["GTK_A11Y"] = "atspi"
        env["ACCESSIBILITY_ENABLED"] = "1"
        env["NO_AT_BRIDGE"] = "0"
        return env

    def spawn(
        self,
        argv: list[str],
        *,
        env_extra: dict[str, str] | None = None,
        stdout: Any = subprocess.DEVNULL,
        stderr: Any = subprocess.DEVNULL,
    ) -> subprocess.Popen[Any]:
        env = dict(self.env)
        if env_extra:
            env.update(env_extra)
        proc = subprocess.Popen(
            argv,
            env=env,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        self._procs.append(proc)
        self._tracked_pids.append(proc.pid)
        return proc

    def _wait_for_file(self, path: Path, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if path.exists():
                return True
            time.sleep(0.02)
        return path.exists()

    def start(self) -> HeadlessSwayHarness:
        if self._started:
            return self
        sway_bin = shutil.which("sway")
        if not sway_bin:
            raise RuntimeError("sway binary not found")

        t0 = time.perf_counter()
        self.runtime_dir = Path(tempfile.mkdtemp(prefix="skydive-sway-"))
        os.chmod(self.runtime_dir, 0o700)
        self.env = self._base_env(self.runtime_dir)

        try:
            # 1. Private D-Bus session bus
            dbus_bin = shutil.which("dbus-daemon")
            if dbus_bin:
                bus_sock = self.runtime_dir / "bus"
                bus_addr = f"unix:path={bus_sock}"
                self.spawn([dbus_bin, "--session", "--nofork", f"--address={bus_addr}"])
                if not self._wait_for_file(bus_sock, 2.0):
                    raise RuntimeError("private session dbus-daemon failed to bind socket")
                self.env["DBUS_SESSION_BUS_ADDRESS"] = bus_addr

                # 2. Private AT-SPI2 accessibility bus + registry
                atspi_conf = _first_existing(ATSPI_CONF_CANDIDATES)
                atspi_reg = _first_existing(ATSPI_REG_CANDIDATES)
                if self.enable_atspi and atspi_conf:
                    atspi_sock = self.runtime_dir / "atspi.sock"
                    atspi_addr = f"unix:path={atspi_sock}"
                    self.spawn([
                        dbus_bin,
                        f"--config-file={atspi_conf}",
                        "--nofork",
                        f"--address={atspi_addr}",
                    ])
                    if not self._wait_for_file(atspi_sock, 2.0):
                        raise RuntimeError("private AT-SPI dbus-daemon failed to bind socket")
                    self.env["AT_SPI_BUS_ADDRESS"] = atspi_addr
                    if atspi_reg:
                        self.spawn([atspi_reg])
                        time.sleep(0.08)

            # 3. Private headless Sway compositor
            cfg = self.runtime_dir / "sway.cfg"
            cfg.write_text(
                f"output HEADLESS-1 resolution {self.width}x{self.height} "
                f"scale {self.scale} transform {self.transform}\n"
                "focus_follows_mouse yes\n"
                "default_border none\n",
                encoding="utf-8",
            )
            sway_proc = self.spawn([sway_bin, "-c", str(cfg)])
            deadline = time.monotonic() + self.startup_timeout_s
            sock_path: Path | None = None
            while time.monotonic() < deadline:
                if sway_proc.poll() is not None:
                    raise RuntimeError(f"sway exited early with code {sway_proc.returncode}")
                matches = sorted(self.runtime_dir.glob("wayland-[0-9]*"))
                matches = [m for m in matches if not m.name.endswith(".lock")]
                if matches:
                    sock_path = matches[0]
                    break
                time.sleep(0.02)
            if sock_path is None:
                raise RuntimeError("timed out waiting for headless sway WAYLAND_DISPLAY socket")
            self.wayland_display = sock_path.name
            self.env["WAYLAND_DISPLAY"] = self.wayland_display
            sway_socks = sorted(self.runtime_dir.glob("sway-ipc.*.sock"))
            if sway_socks:
                self.env["SWAYSOCK"] = str(sway_socks[0])

            self.boot_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._started = True
            return self
        except BaseException:
            self.close()
            raise

    def launch_zenity_entry(self, *, entry_text: str = "", title: str = "Skydive Entry") -> subprocess.Popen[str]:
        zenity = shutil.which("zenity")
        if not zenity:
            raise RuntimeError("zenity not found")
        proc = subprocess.Popen(
            [zenity, "--entry", f"--title={title}", f"--entry-text={entry_text}"],
            env=dict(self.env),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        self._procs.append(proc)
        self._tracked_pids.append(proc.pid)
        return proc

    def launch_chromium(
        self,
        url: str,
        *,
        profile_dir: Path | None = None,
        cdp_port: int | None = None,
    ) -> tuple[subprocess.Popen[Any], int]:
        chrome = _first_existing(CHROMIUM_CANDIDATES)
        if not chrome:
            raise RuntimeError("chromium binary not found")
        assert self.runtime_dir is not None
        prof = profile_dir or (self.runtime_dir / "chromium-profile")
        prof.mkdir(parents=True, exist_ok=True)
        port = cdp_port if cdp_port is not None else _free_loopback_port()
        argv = [
            chrome,
            "--ozone-platform=wayland",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-sync",
            "--force-renderer-accessibility",
            f"--user-data-dir={prof}",
            f"--remote-debugging-port={port}",
            "--window-size=1280,720",
            url,
        ]
        proc = self.spawn(argv)
        return proc, port

    def launch_terminal_oracle(self, out_file: Path) -> subprocess.Popen[Any]:
        term = _first_existing(TERMINAL_CANDIDATES)
        if not term:
            raise RuntimeError("no Wayland terminal binary (alacritty/kitty/foot) found")
        script = f'IFS= read -r line; printf "%s" "$line" > {json.dumps(str(out_file))}'
        name = Path(term).name
        if name == "alacritty":
            argv = [term, "-e", "sh", "-c", script]
        elif name == "kitty":
            argv = [term, "--single-instance=no", "sh", "-c", script]
        else:
            argv = [term, "sh", "-c", script]
        return self.spawn(argv)

    def tracked_pids(self) -> list[int]:
        return list(self._tracked_pids)

    def any_tracked_alive(self) -> bool:
        return any(_pid_alive(pid) for pid in self._tracked_pids)

    def close(self) -> None:
        procs = list(reversed(self._procs))
        self._procs.clear()
        for p in procs:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(p.pid, signal.SIGTERM)
        deadline = time.monotonic() + 1.5
        for p in procs:
            rem = max(0.0, deadline - time.monotonic())
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=rem)
        for p in procs:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(p.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    p.wait(timeout=0.5)
        if self.runtime_dir is not None:
            shutil.rmtree(self.runtime_dir, ignore_errors=True)
        self._started = False

    def __enter__(self) -> HeadlessSwayHarness:
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.close()
