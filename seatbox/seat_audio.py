"""Private PipeWire graph for headless seats. No hardware or desktop session policy."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path


class PrivateAudio:
    """Run a per-seat Pulse socket, never a module on the desktop sound server.

    A PULSE_SINK on a shared graph can be rerouted by stream restore, including
    after the seat exits. Only the WirePlumber policy profile runs here. No
    hardware monitors are started, and ALSA fallback is a null device.
    """

    def __init__(self) -> None:
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._procs: list[subprocess.Popen[bytes]] = []
        self.env: dict[str, str] = {}

    def __enter__(self) -> PrivateAudio:
        if self._tmp:
            raise RuntimeError("Audio graph already open")
        try:
            self._tmp = tempfile.TemporaryDirectory(prefix="seatbox-audio-", dir="/tmp")
            root = Path(self._tmp.name)
            (root / "asound.conf").write_text("pcm.!default { type null }\n")
            self.env = {
                "PULSE_SERVER": f"unix:{root}/pulse/native",
                "PULSE_RUNTIME_PATH": str(root / "pulse"),
                "PIPEWIRE_RUNTIME_DIR": str(root),
                "PIPEWIRE_REMOTE": "pipewire-0",
                "ALSA_CONFIG_PATH": str(root / "asound.conf"),
            }
            server_env = {
                "PATH": os.environ.get("PATH", os.defpath),
                "HOME": str(root),
                "XDG_RUNTIME_DIR": str(root),
                "XDG_CONFIG_HOME": str(root / "config"),
                "XDG_STATE_HOME": str(root / "state"),
                **self.env,
            }
            for command, socket in (
                (["pipewire"], "pipewire-0"),
                (["wireplumber", "--profile=policy"], ""),
                (["pipewire-pulse"], "pulse/native"),
            ):
                proc = subprocess.Popen(
                    command, env=server_env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, start_new_session=True,
                )
                self._procs.append(proc)
                deadline = time.monotonic() + 4
                while socket and not (root / socket).is_socket():
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"Private {command[0]} did not start")
                    time.sleep(0.02)
            return self
        except BaseException:
            self.close()
            raise

    def check(self, sink: str) -> dict[str, int | str]:
        """Require a single named virtual sink and no other playback routes."""
        if not self._tmp or any(p.poll() is not None for p in self._procs):
            raise RuntimeError("Private audio server stopped")

        def query(kind: str) -> list[dict]:
            for attempt in range(3):
                raw = subprocess.check_output(
                    ["pactl", "--server", self.env["PULSE_SERVER"], "--format=json", "list", kind],
                    timeout=2, stderr=subprocess.DEVNULL,
                )
                if raw and raw.strip():
                    try:
                        return json.loads(raw)
                    except json.JSONDecodeError:
                        if attempt == 2:
                            raise
                elif attempt == 2:
                    return []
                time.sleep(0.05)
            return []

        sinks = query("sinks")
        if len(sinks) != 1 or sinks[0]["name"] != sink:
            raise RuntimeError("Expected exactly one isolated seat sink")
        index = sinks[0]["index"]
        streams = query("sink-inputs")
        if any(row["sink"] != index for row in streams):
            raise RuntimeError("Unexpected playback route")
        return {"sink": sink, "sink_count": len(sinks), "streams": len(streams)}

    def close(self) -> None:
        for proc in reversed(self._procs):
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        self._procs.clear()
        if self._tmp:
            self._tmp.cleanup()
            self._tmp = None
        self.env.clear()

    def __exit__(self, *exc: object) -> None:
        self.close()
