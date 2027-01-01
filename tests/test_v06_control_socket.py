"""Unit tests for Phase 6: Sub-1ms Hyprland Control Socket & abort-file fallback."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from seatbox.control_socket import (
    HYPR_BINDS_SNIPPET,
    ControlSocketServer,
    hyprland_abort_bind_configured,
    send_control_command,
)


@pytest.mark.asyncio
async def test_control_socket_sub_25ms_abort_and_steer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    sock_path = tmp_path / "seatbox-control.sock"
    aborted = False
    steers: list[str] = []

    async def _on_abort(_req: dict[str, Any]) -> dict[str, Any]:
        nonlocal aborted
        aborted = True
        return {"released": True}

    def _on_steer(req: dict[str, Any]) -> dict[str, Any]:
        steers.append(str(req.get("text") or ""))
        return {"queued": True}

    srv = ControlSocketServer(
        socket_path=sock_path,
        on_abort=_on_abort,
        on_steer=_on_steer,
        on_status=lambda _r: {"state": "running", "seat": "seat-1"},
    )
    await srv.start()
    try:
        assert (sock_path.stat().st_mode & 0o777) == 0o600

        res_steer = await asyncio.to_thread(
            send_control_command, "steer", text="actually click Cancel", socket_path=sock_path
        )
        assert res_steer["ok"] is True
        assert res_steer["via"] == "control_socket"
        assert steers == ["actually click Cancel"]

        res_abort = await asyncio.to_thread(send_control_command, "abort", socket_path=sock_path)
        assert res_abort["ok"] is True
        assert res_abort["released"] is True
        assert aborted is True
        assert res_abort["client_latency_ms"] < 25.0

        res_status = await asyncio.to_thread(send_control_command, "status", socket_path=sock_path)
        assert res_status["state"] == "running"
    finally:
        await srv.close()
    assert not sock_path.exists()


def test_abort_file_fallback_and_hypr_bind_detection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    missing_sock = tmp_path / "missing.sock"

    # Abort succeeds via abort-file fallback even when daemon socket isn't running
    res = send_control_command("abort", socket_path=missing_sock)
    assert res["ok"] is True
    assert res["via"] == "abort_file_fallback"
    assert (tmp_path / "seatbox-abort").is_file()

    # Non-abort fails honestly when socket is missing
    res_st = send_control_command("status", socket_path=missing_sock)
    assert res_st["ok"] is False

    # Hyprland bind detection
    cfg = tmp_path / "hyprland.conf"
    cfg.write_text("# empty\n", encoding="utf-8")
    assert hyprland_abort_bind_configured([cfg]) is False
    cfg.write_text(HYPR_BINDS_SNIPPET, encoding="utf-8")
    assert hyprland_abort_bind_configured([cfg]) is True
