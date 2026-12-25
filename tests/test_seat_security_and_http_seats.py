"""Security and contract regression tests for seat config validation, HTTP seat routing, and stderr draining."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from skydive.agent import AgentConfig, DEFAULT_MODEL, default_model_name
from skydive.mcp_server import SkydiveMCPServer, validate_tool_args
from skydive.native_client import NativeWaylandClient
from skydive.seat import SeatConfig, SeatManager, validate_seat_config
from skydive.server import create_app
from skydive.timing import FrameMeta


@pytest.mark.parametrize(
    "bad_transform",
    [
        "normal\nexec touch /tmp/skydive_pwned",
        "90; exec id",
        "../evil",
        "unknown",
        "",
    ],
)
def test_seat_config_rejects_sway_config_injection(bad_transform: str) -> None:
    cfg = SeatConfig(transform=bad_transform)
    ok, err = validate_seat_config(cfg)
    assert not ok
    assert "invalid_transform" in err

    mgr = SeatManager()
    res = mgr.create(cfg)
    assert res["ok"] is False
    assert res["status"] == "failed"
    assert "invalid_seat_config" in res["error"]


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"width": 100}, "invalid_width"),
        ({"height": 99999}, "invalid_height"),
        ({"scale": float("nan")}, "invalid_scale"),
        ({"scale": 0.0}, "invalid_scale"),
        ({"seat_id": "../escape"}, "invalid_seat_id"),
        ({"seat_id": "host"}, "invalid_seat_id"),
        ({"seat_id": "bad/slash"}, "invalid_seat_id"),
    ],
)
def test_seat_config_rejects_invalid_bounds_and_seat_ids(kwargs: dict, expected: str) -> None:
    ok, err = validate_seat_config(SeatConfig(**kwargs))
    assert not ok
    assert expected in err


def test_mcp_seat_create_schema_rejects_hostile_transform() -> None:
    ok, err = validate_tool_args("skydive_seat_create", {"transform": "normal\nexec id"})
    assert not ok
    assert "transform" in err


@pytest.mark.asyncio
async def test_mcp_seat_create_runtime_rejects_bad_seat_id() -> None:
    srv = SkydiveMCPServer()
    res = await srv._call_tool("skydive_seat_create", {"seat_id": "../../etc"})
    payload = json.loads(res["content"][0]["text"])
    assert payload["ok"] is False
    assert payload["status"] == "failed"
    assert "invalid_seat_config" in payload["error"]


def test_http_server_rejects_hostile_transform_and_unknown_seat_and_emits_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(enable_ring=False, auth_token="secret-tok")

    # Stub Wayland startup/capture so this unit test stays display-free
    fake_frame = FrameMeta(
        frame_id=1,
        generation=7,
        capture_epoch_ms=1000,
        capture_mono_ms=1.0,
        width=640,
        height=360,
        src_width=1280,
        src_height=720,
        cap_ms=1.2,
        enc_ms=0.8,
        frame_hash="deadbeef",
        jpeg_bytes=b"\xff\xd8\xff\xd9",
    )
    monkeypatch.setattr(NativeWaylandClient, "start", AsyncMock(return_value={"ok": True, "w": 1280, "h": 720}))
    monkeypatch.setattr(NativeWaylandClient, "capture", AsyncMock(return_value=fake_frame))
    monkeypatch.setattr(NativeWaylandClient, "close", AsyncMock(return_value=None))
    monkeypatch.setattr(NativeWaylandClient, "release_all", AsyncMock(return_value={"ok": True}))

    hdr = {"Authorization": "Bearer secret-tok"}
    with TestClient(app) as tc:
        # 1. Hostile transform blocked at Pydantic validation boundary (422)
        bad = tc.post("/seats", json={"transform": "normal\nexec id"}, headers=hdr)
        assert bad.status_code == 422

        # 2. /health includes auth_required
        h = tc.get("/health", headers=hdr)
        assert h.status_code == 200
        assert h.json()["auth_required"] is True

        # 3. /frame.jpg emits both X-Generation and legacy X-Frame-Gen + X-Seat-Id
        f = tc.get("/frame.jpg", headers=hdr)
        assert f.status_code == 200
        assert f.headers["X-Generation"] == "7"
        assert f.headers["X-Frame-Gen"] == "7"
        assert f.headers["X-Seat-Id"] == "host"

        # 4. Unknown seat_id on /frame.jpg and /batch returns 404
        assert tc.get("/frame.jpg?seat_id=missing_seat", headers=hdr).status_code == 404
        assert tc.post("/batch", json={"actions": [], "seat_id": "missing_seat"}, headers=hdr).status_code == 404

        # 5. Idle WS disconnect does not crash and reports error on unknown seat_id
        with tc.websocket_connect("/ws", headers=hdr) as ws:
            ws.send_json({"op": "snapshot", "seat_id": "missing_seat"})
            evt = ws.receive_json()
            assert evt["op"] == "error"
            assert "seat_not_found:missing_seat" in evt["error"]


@pytest.mark.asyncio
async def test_native_client_drains_large_stderr_without_deadlock(tmp_path: Path) -> None:
    fake_bin = tmp_path / "noisy_wl.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "sys.stderr.write(('WARN: noisy wayland log line\\n') * 5000)\n"
        "sys.stderr.flush()\n"
        "for line in sys.stdin:\n"
        "    cmd = line.strip()\n"
        "    if cmd == 'PING':\n"
        "        print(json.dumps({'ok': True, 'w': 1280, 'h': 720, 'has_screencopy': True}), flush=True)\n"
        "    elif cmd == 'QUIT':\n"
        "        print(json.dumps({'ok': True}), flush=True)\n"
        "        break\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    client = NativeWaylandClient(binary_path=fake_bin, env={"WAYLAND_DISPLAY": "wayland-test"})
    client.cmd_timeout_s = 3.0
    try:
        info = await asyncio.wait_for(client.start(), timeout=3.0)
        assert info["ok"] is True
        await asyncio.sleep(0.05)
        assert "noisy wayland log line" in client.recent_stderr()
    finally:
        await client.close()


def test_default_model_uses_env_or_neutral_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SKYDIVE_MODEL", raising=False)
    assert default_model_name() == DEFAULT_MODEL
    assert AgentConfig().model == DEFAULT_MODEL
    monkeypatch.setenv("SKYDIVE_MODEL", "custom/test-model")
    assert default_model_name() == "custom/test-model"
    assert AgentConfig().model == "custom/test-model"
