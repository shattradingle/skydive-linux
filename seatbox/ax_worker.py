"""Run libatspi in a separate process per seat.

libatspi caches its bus connection process-wide. Changing os.environ around a
call is insufficient and races other seats. Only the child imports the binding.
"""
from __future__ import annotations

import contextlib
import json
import socket
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from typing import Any

from .ax_tree import AXNode, AXTreeDiffer, ReadbackResult, SemanticActionResult

_OPERATIONS = frozenset({
    "snapshot_atspi", "read_editable_value", "set_editable_text", "do_default_action",
    "ensure_checked_state", "select_option", "set_numeric_value", "grab_focus", "reset",
    "privacy_nodes",
})


def _serve() -> None:
    tree = AXTreeDiffer()
    for line in sys.stdin.buffer:
        try:
            op, args, kwargs = json.loads(line)
            if op not in _OPERATIONS:
                raise ValueError("unknown_operation")
            result = getattr(tree, op)(*args, **kwargs)
            response = {"result": asdict(result) if is_dataclass(result) else result, "revision": tree.revision}
            if op == "snapshot_atspi":
                response["nodes"] = [asdict(n) for n in tree.all_nodes()]
            print(json.dumps(response, allow_nan=False), flush=True)
        except Exception as exc:
            # Never echo the command or an exception containing editable text.
            print(json.dumps({"error": type(exc).__name__}), flush=True)


class SeatAXTree(AXTreeDiffer):
    """Synchronous facade for the existing tree API. Never fall back to the host."""

    def __init__(self, seat: Any):
        super().__init__()
        self._seat = seat
        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._reader: Any = None
        self._closed = False
        self.set_desktop_provider(lambda: (None, None))

    def _start(self) -> None:
        env = self._seat.env
        address = getattr(self._seat, "atspi_address", "")
        if self._closed or not address or address != env.get("AT_SPI_BUS_ADDRESS") or not self._seat.is_healthy():
            raise OSError("private_atspi_unavailable")
        parent, child = socket.socketpair()
        try:
            with child:
                self._proc = subprocess.Popen(
                    [sys.executable, "-m", "seatbox.ax_worker"], env=env,
                    stdin=child, stdout=child, stderr=subprocess.DEVNULL, start_new_session=True,
                )
            self._seat.track_process(self._proc)
            parent.settimeout(5)
            self._sock = parent
            self._reader = parent.makefile("rb")
        except BaseException:
            parent.close()
            raise

    def close(self) -> None:
        self._closed = True
        if self._reader is not None:
            self._reader.close()
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        if self._proc is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=0.3)
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
            self._proc = None
        super().reset()

    def _request(self, op: str, *args: Any, **kwargs: Any) -> Any:
        if self._sock is None:
            self._start()
        assert self._sock is not None
        try:
            self._sock.sendall(json.dumps([op, args, kwargs], allow_nan=False).encode() + b"\n")
            reply = json.loads(self._reader.readline(16 * 1024 * 1024))
        except (OSError, ValueError) as exc:
            # An interrupted mutation may have been applied. Never retry or reuse IDs.
            self.close()
            raise OSError("private_atspi_disconnected") from exc
        if "error" in reply:
            raise OSError("private_atspi_" + reply["error"])
        self.revision = reply["revision"]
        if "nodes" in reply:
            self._id_to_node = {node["elem_id"]: AXNode(**node) for node in reply["nodes"]}
        return reply["result"]

    def snapshot_atspi(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return self._request("snapshot_atspi", *args, **kwargs)
        except OSError as exc:
            self.ingest_nodes([])
            return {"mode": "unavailable", "error": str(exc), "text": "", "count": 0}

    def privacy_nodes(self) -> list[dict[str, Any]]:
        if not getattr(self._seat, "atspi_address", ""):
            return []
        return self._request("privacy_nodes")

    def read_editable_value(self, *args: Any, **kwargs: Any) -> ReadbackResult:
        try:
            return ReadbackResult(**self._request("read_editable_value", *args, **kwargs))
        except OSError as exc:
            return ReadbackResult(status="unavailable", error=str(exc))

    def _mutate(self, op: str, *args: Any, **kwargs: Any) -> SemanticActionResult:
        try:
            return SemanticActionResult(**self._request(op, *args, **kwargs))
        except OSError as exc:
            return SemanticActionResult(status="failed", error=str(exc))

    def set_editable_text(self, *args: Any, **kwargs: Any) -> SemanticActionResult:
        return self._mutate("set_editable_text", *args, **kwargs)

    def do_default_action(self, *args: Any, **kwargs: Any) -> SemanticActionResult:
        return self._mutate("do_default_action", *args, **kwargs)

    def ensure_checked_state(self, *args: Any, **kwargs: Any) -> SemanticActionResult:
        return self._mutate("ensure_checked_state", *args, **kwargs)

    def select_option(self, *args: Any, **kwargs: Any) -> SemanticActionResult:
        return self._mutate("select_option", *args, **kwargs)

    def set_numeric_value(self, *args: Any, **kwargs: Any) -> SemanticActionResult:
        return self._mutate("set_numeric_value", *args, **kwargs)

    def grab_focus(self, *args: Any, **kwargs: Any) -> SemanticActionResult:
        return self._mutate("grab_focus", *args, **kwargs)

    def reset(self) -> None:
        if self._sock is not None:
            self._request("reset")
        super().reset()


if __name__ == "__main__":
    _serve()
