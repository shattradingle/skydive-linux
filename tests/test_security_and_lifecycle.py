"""PR 6 tests: security policy, credential binding, network auth, redaction, deadlines, restart, and disconnect cleanup."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from seatbox.agent import AgentConfig
from seatbox.executor import DesktopExecutor
from seatbox.input_guard import InputGuard
from seatbox.policy import SecurityPolicy, is_loopback_host, redact_for_log, validate_serve_binding
from seatbox.runtime import build_runtime
from seatbox.server import create_app
from seatbox.timing import AVASTiming, FrameSubmissionFence


class _FakeClient:
    width = 1920
    height = 1080

    class _Hypr:
        available = True

        def launch(self, cmd: str):
            return {"ok": True, "command": cmd}

        def cursor_pos(self):
            return None

        def active_window(self):
            return {}

    hypr = _Hypr()

    async def start(self):
        return {"ok": True, "w": 1920, "h": 1080}

    async def close(self):
        return None

    async def button(self, _b, _d):
        pass

    async def key(self, _k, _d):
        pass

    async def modifiers(self, _m):
        pass

    def clipboard_get(self):
        return "secret_clip"

    def clipboard_set(self, _t):
        return True


@pytest.mark.asyncio
async def test_policy_blocks_launch_and_clipboard_when_disallowed():
    policy = SecurityPolicy(allow_launch=False, allow_clipboard=False)
    ex = DesktopExecutor(_FakeClient(), fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), policy=policy)

    r_launch = await ex.execute({"type": "launch", "command": "id"})
    assert r_launch["ok"] is False
    assert r_launch["status"] == "blocked"
    assert "policy_denied" in r_launch["error"]

    r_clip = await ex.execute({"type": "clipboard_read"})
    assert r_clip["ok"] is False
    assert r_clip["status"] == "blocked"
    assert "policy_denied" in r_clip["error"]

    # Default policy denies launch too!
    ex_default = DesktopExecutor(_FakeClient(), fence=FrameSubmissionFence(), guard=InputGuard(enabled=False))
    r_def = await ex_default.execute({"type": "launch", "command": "echo hi"})
    assert r_def["ok"] is False and r_def["status"] == "blocked"


def test_agent_config_binds_env_credentials_only_to_matching_endpoint(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-123")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oa-secret-456")
    monkeypatch.delenv("SEATBOX_API_KEY", raising=False)
    monkeypatch.delenv("SEATBOX_API_BASE", raising=False)

    # Custom untrusted endpoint must NOT receive OPENROUTER_API_KEY or OPENAI_API_KEY!
    cfg_evil = AgentConfig(api_base="https://evil.example.com/v1")
    assert cfg_evil.api_key == "local"

    # Matching OpenRouter endpoint receives OPENROUTER_API_KEY
    cfg_or = AgentConfig(api_base="https://openrouter.ai/api/v1")
    assert cfg_or.api_key == "sk-or-secret-123"

    # Matching OpenAI endpoint receives OPENAI_API_KEY
    cfg_oa = AgentConfig(api_base="https://api.openai.com/v1")
    assert cfg_oa.api_key == "sk-oa-secret-456"


def test_serve_binding_requires_auth_for_non_loopback():
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("0.0.0.0") is False

    validate_serve_binding("127.0.0.1", allow_remote=False, auth_token="")
    with pytest.raises(ValueError, match="loopback|remote|auth"):
        validate_serve_binding("0.0.0.0", allow_remote=False, auth_token="")
    with pytest.raises(ValueError, match="auth|token"):
        validate_serve_binding("0.0.0.0", allow_remote=True, auth_token="")
    validate_serve_binding("0.0.0.0", allow_remote=True, auth_token="secret-token-xyz")


def test_http_and_ws_enforce_auth_token_origin_and_session_isolation(monkeypatch):
    monkeypatch.setattr("seatbox.native_client.NativeWaylandClient.start", AsyncMock(return_value={"ok": True, "w": 1920, "h": 1080}))
    monkeypatch.setattr("seatbox.native_client.NativeWaylandClient.close", AsyncMock())
    release_spy = AsyncMock(return_value={"buttons_released": 0, "keys_released": 0, "errors": 0})
    monkeypatch.setattr("seatbox.executor.DesktopExecutor.release_all", release_spy)

    app = create_app(enable_ring=False, auth_token="tok123")
    with TestClient(app) as tc:
        # Unauthenticated HTTP rejected with 401
        assert tc.get("/health").status_code == 401
        assert tc.get("/health", headers={"Authorization": "Bearer tok123"}).status_code == 200

        # Cross-origin WS rejected
        from starlette.websockets import WebSocketDisconnect

        with pytest.raises(WebSocketDisconnect) as exc_info, tc.websocket_connect(
            "/ws", headers={"Authorization": "Bearer tok123", "Origin": "https://evil.example"}
        ):
            pass
        assert exc_info.value.code == 4403

        # Two WS sessions have isolated VFS and release inputs on disconnect
        with tc.websocket_connect("/ws", headers={"Authorization": "Bearer tok123"}) as ws1:
            ws1.send_json({"op": "action", "command": {"type": "vfs", "op": "write", "path": "s1.txt", "content": "one"}})
            r1 = ws1.receive_json()
            assert r1["result"]["ok"] is True

        assert release_spy.await_count >= 1

        with tc.websocket_connect("/ws", headers={"Authorization": "Bearer tok123"}) as ws2:
            ws2.send_json({"op": "action", "command": {"type": "vfs", "op": "list"}})
            r2 = ws2.receive_json()
            assert r2["result"]["files"] == []


def test_redact_for_log_strips_secrets_and_field_values():
    raw = {
        "type": "set_value",
        "value": "my secret field",
        "text": "typed secret",
        "command": "curl -H 'Authorization: Bearer xyz'",
        "api_key": "sk-1234",
        "nested": {"password": "pw", "safe": 42},
    }
    redacted = redact_for_log(raw)
    text_dump = str(redacted)
    assert "my secret field" not in text_dump
    assert "typed secret" not in text_dump
    assert "sk-1234" not in text_dump
    assert "pw" not in text_dump
    assert redacted["nested"]["safe"] == 42


@pytest.mark.asyncio
async def test_native_client_timeout_mid_jpeg_disconnect_and_clean_restart():
    rt = build_runtime()
    client = rt.client
    assert rt.fence.generation == 1

    # Simulate a stalled capture subprocess (never responds to stdout.readline)
    class _StalledStream:
        async def readline(self):
            await asyncio.sleep(5.0)
            return b""

        async def readexactly(self, _n):
            raise asyncio.IncompleteReadError(b"\xff\xd8", 100)

    class _FakeStdin:
        def write(self, _b):
            pass

        async def drain(self):
            pass

    class _FakeProc:
        returncode = None
        stdin = _FakeStdin()
        stdout = _StalledStream()
        killed = False

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.killed = True
            self.returncode = -9

        async def wait(self):
            return self.returncode

    client.cmd_timeout_s = 0.05
    client.capture_timeout_s = 0.05
    fake_proc = _FakeProc()
    client.proc = fake_proc  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="timeout|stalled"):
        await client.capture(1, 1)
    assert client.proc is None
    assert fake_proc.killed or fake_proc.returncode is not None

    # A malformed line loses the boundary between a header and a pending JPEG.
    for malformed in (b"not-json\n", b"[]\n", b'{"ok":true}\n', b'{"ok":true,"bytes":-1}\n',
                      b'{"ok":true,"bytes":false}\n', b'{"ok":true,"bytes":0}\n'):
        malformed_proc = _FakeProc()
        malformed_proc.stdout = AsyncMock()
        malformed_proc.stdout.readline.return_value = malformed
        client.proc = malformed_proc
        with pytest.raises(RuntimeError, match="malformed"):
            await client.capture(1, 1)
        assert client.proc is None and malformed_proc.returncode is not None
    bad_command = _FakeProc()
    bad_command.stdout = AsyncMock()
    bad_command.stdout.readline.return_value = b'{"ok":"false"}\n'
    client.proc = bad_command
    with pytest.raises(RuntimeError, match="malformed"):
        await client.ping()
    assert client.proc is None and bad_command.returncode is not None

    # Simulate mid-JPEG disconnect (valid header, truncated JPEG bytes)
    class _MidDisconnectStream:
        def __init__(self):
            self._hdr_sent = False

        async def readline(self):
            if not self._hdr_sent:
                self._hdr_sent = True
                return b'{"ok":true,"w":10,"h":10,"src_w":10,"src_h":10,"ts_ms":1000,"cap_ms":1,"enc_ms":1,"hash":"a","bytes":500}\n'
            return b""

        async def readexactly(self, n):
            raise asyncio.IncompleteReadError(b"\xff\xd8", n)

    fake_proc2 = _FakeProc()
    fake_proc2.stdout = _MidDisconnectStream()  # type: ignore[assignment]
    client.proc = fake_proc2  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="disconnect|truncated|incomplete"):
        await client.capture(2, 1)
    assert client.proc is None

    # Cancellation while close waits on another command must still reap the helper.
    blocked_proc = _FakeProc()
    client.proc = blocked_proc
    async with client._lock:
        task = asyncio.create_task(client.close())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
    assert client.proc is None and blocked_proc.returncode == -15 and not blocked_proc.killed

    # Clean restart advances fence (retiring stale frame IDs)
    client.start = AsyncMock(return_value={"ok": True, "w": 1920, "h": 1080})  # type: ignore[method-assign]
    gen_before = rt.fence.generation
    info = await client.restart()
    assert info["ok"] is True
    assert rt.fence.generation == gen_before + 1


def test_timing_telemetry_is_bounded():
    t = AVASTiming(max_samples=20)
    for i in range(100):
        t.record("captureNative", float(i))
    assert t.summary()["stages"]["captureNative"]["count"] == 20
