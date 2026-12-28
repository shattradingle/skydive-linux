"""TDD tests for Phase 3 Task 8: Runner, CLI, MCP live transport, GPU toggle, and fail-fast preflight."""
from __future__ import annotations

import asyncio
import http
import http.server
import io
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import websockets
from PIL import Image, ImageDraw

from scripts import arena_proof, run_arena_all13
from skydive import cli
from skydive.mcp_server import SkydiveMCPServer, validate_tool_args


def _ws_url(server: Any) -> str:
    port = server.sockets[0].getsockname()[1]
    return f"ws://127.0.0.1:{port}"


def _make_jpeg_bytes(color: tuple[int, int, int], text_bar: bool = False) -> bytes:
    im = Image.new("RGB", (320, 200), color)
    if text_bar:
        dr = ImageDraw.Draw(im)
        dr.rectangle((40, 40, 280, 160), fill=(240, 240, 240))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class _FakeHttpServer:
    """In-process local HTTP chat-completions server for deterministic preflight tests."""

    def __init__(self, responses_by_model: dict[str, tuple[int, dict[str, Any]]]) -> None:
        self.responses_by_model = responses_by_model
        self.requests: list[dict[str, Any]] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _FakeHttpServer:
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                outer.requests.append({"path": self.path, "payload": payload})
                model = str(payload.get("model") or "")
                status, body = outer.responses_by_model.get(
                    model, (429, {"error": {"message": "rate limit exceeded", "type": "rate_limit_error"}})
                )
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(2)


class _DummyMCPClient:
    width = 320
    height = 200
    env: dict[str, str] = {}

    def __init__(self) -> None:
        self.hypr = SimpleNamespace(available=False)
        self._jpeg = _make_jpeg_bytes((24, 30, 48))
        self.events: list[tuple[str, Any]] = []

    async def start(self) -> dict[str, Any]:
        return {"ok": True, "w": self.width, "h": self.height}

    async def close(self) -> None:
        pass

    async def capture(self, *args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def capture_region(self, *args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append(("move_abs", (x, y)))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", (name, down)))

    async def key(self, code: int, down: bool) -> None:
        self.events.append(("key", (code, down)))

    async def scroll(self, dx: float, dy: float) -> None:
        self.events.append(("scroll", (dx, dy)))

    async def release_all(self) -> None:
        self.events.append(("release_all", None))


@pytest.mark.asyncio
async def test_preflight_aborts_immediately_when_all_models_return_429(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all HTTP models return 429, preflight fails in <1s with quota_exhausted and never launches seats."""
    secret = "sk-test-secret-do-not-leak-429"
    with _FakeHttpServer(
        {
            "primary-m": (429, {"error": {"message": "Quota exceeded"}}),
            "fallback-m": (429, {"error": {"message": "Rate limit exceeded"}}),
        }
    ) as srv:
        t0 = time.monotonic()
        res = await run_arena_all13.run_preflight_check(
            transport="http",
            planner_url=srv.base_url,
            planner_model="primary-m",
            planner_fallbacks=["fallback-m"],
            api_key=secret,
            timeout_s=5.0,
        )
        elapsed = time.monotonic() - t0

        assert elapsed < 1.0
        assert res.ok is False
        assert res.reason == "quota_exhausted"
        assert res.healthy_models == []
        assert res.failed_models == {"primary-m": "quota_exhausted", "fallback-m": "quota_exhausted"}
        assert secret not in json.dumps(res.to_dict())

        # Verify runner main_async aborts BEFORE launching any Sway/Chromium seat
        seat_launched = False

        def _forbid_seat(*args: Any, **kwargs: Any) -> Any:
            nonlocal seat_launched
            seat_launched = True
            raise AssertionError("SeatManager.create must not be called when preflight fails")

        monkeypatch.setattr(run_arena_all13.SeatManager, "create", _forbid_seat)
        monkeypatch.setenv("TEST_PREFLIGHT_KEY", secret)

        arena_dir = tmp_path / "arena"
        arena_dir.mkdir()
        (arena_dir / "README.md").write_text("| Skydive | 900 | 900 |\n", encoding="utf-8")
        out_dir = tmp_path / "out"

        args = SimpleNamespace(
            arena_dir=arena_dir,
            out_dir=out_dir,
            tasks=["C2"],
            planner_url=srv.base_url,
            live_url="",
            planner_model="primary-m",
            planner_fallbacks=["fallback-m"],
            planner_key_env="TEST_PREFLIGHT_KEY",
            pointing_url="http://127.0.0.1:11480",
            chromium="/usr/bin/true",
            width=1280,
            height=800,
            task_timeout=60,
            stream=False,
            resume=False,
            transport="http",
            use_gpu=False,
            preflight_check=True,
        )
        t1 = time.monotonic()
        rc = await run_arena_all13.main_async(args)
        assert time.monotonic() - t1 < 1.0
        assert rc != 0
        assert seat_launched is False
        manifest_path = out_dir / "manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["preflight"]["ok"] is False
        assert manifest["preflight"]["reason"] == "quota_exhausted"
        assert secret not in manifest_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_preflight_succeeds_when_fallback_model_is_available() -> None:
    """When primary returns 429 but fallback returns 200, preflight succeeds with healthy_models."""
    with _FakeHttpServer(
        {
            "primary-m": (429, {"error": {"message": "Rate limit exceeded"}}),
            "fallback-m": (
                200,
                {"id": "cmpl-1", "model": "fallback-m", "choices": [{"message": {"content": "ok"}}]},
            ),
        }
    ) as srv:
        t0 = time.monotonic()
        res = await run_arena_all13.run_preflight_check(
            transport="http",
            planner_url=srv.base_url,
            planner_model="primary-m",
            planner_fallbacks=["fallback-m"],
            api_key="test-key",
            timeout_s=5.0,
        )
        elapsed = time.monotonic() - t0

        assert elapsed < 1.0
        assert res.ok is True
        assert res.reason == "ok"
        assert res.healthy_models == ["fallback-m"]
        assert res.failed_models == {"primary-m": "quota_exhausted"}
        assert len(srv.requests) == 2


@pytest.mark.asyncio
async def test_live_preflight_fails_fast_on_401_and_1008_quota() -> None:
    """Loopback WS servers returning HTTP 401 or WS 1008 fail fast (<1s) with auth_error / quota_exhausted."""
    secret = "live-secret-key-999"

    # Case 1: HTTP 401 handshake rejection
    def _reject_401(connection: Any, request: Any) -> Any:
        return connection.respond(http.HTTPStatus.UNAUTHORIZED, "Invalid API key")

    async def _noop_ws(ws: Any) -> None:
        await ws.close()

    async with websockets.serve(_noop_ws, "127.0.0.1", 0, process_request=_reject_401) as srv_401:
        t0 = time.monotonic()
        res_401 = await run_arena_all13.run_preflight_check(
            transport="live-gemini",
            live_url=_ws_url(srv_401),
            planner_model="gemini-2.5-flash",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t0 < 1.0
        assert res_401.ok is False
        assert res_401.reason == "auth_error"
        assert secret not in json.dumps(res_401.to_dict())

    # Case 2: WS close code 1008 quota exceeded
    async def _close_1008(ws: Any) -> None:
        await ws.close(code=1008, reason="quota exceeded")

    async with websockets.serve(_close_1008, "127.0.0.1", 0) as srv_1008:
        t1 = time.monotonic()
        res_1008 = await run_arena_all13.run_preflight_check(
            transport="live-gemini",
            live_url=_ws_url(srv_1008),
            planner_model="gemini-2.5-flash",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t1 < 1.0
        assert res_1008.ok is False
        assert res_1008.reason == "quota_exhausted"

    # Case 3: Healthy Gemini Live setupComplete handshake closes cleanly and passes
    async def _healthy_gemini(ws: Any) -> None:
        raw = await ws.recv()
        msg = json.loads(raw)
        assert "setup" in msg
        await ws.send(json.dumps({"setupComplete": {}}))
        await ws.wait_closed()

    async with websockets.serve(_healthy_gemini, "127.0.0.1", 0) as srv_ok:
        t2 = time.monotonic()
        res_ok = await run_arena_all13.run_preflight_check(
            transport="live-gemini",
            live_url=_ws_url(srv_ok),
            planner_model="gemini-2.5-flash",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t2 < 1.0
        assert res_ok.ok is True
        assert res_ok.reason == "ok"
        assert res_ok.healthy_models == ["gemini-2.5-flash"]

    # Case 4: OpenAI Realtime WS close 4001 auth_error and HTTP 429 quota_exhausted
    async def _close_4001(ws: Any) -> None:
        await ws.close(code=4001, reason="invalid token")

    async with websockets.serve(_close_4001, "127.0.0.1", 0) as srv_4001:
        t3 = time.monotonic()
        res_4001 = await run_arena_all13.run_preflight_check(
            transport="live-openai",
            live_url=_ws_url(srv_4001),
            planner_model="gpt-realtime",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t3 < 1.0
        assert res_4001.ok is False
        assert res_4001.reason == "auth_error"

    def _reject_429(connection: Any, request: Any) -> Any:
        return connection.respond(http.HTTPStatus.TOO_MANY_REQUESTS, "Rate limit exceeded")

    async with websockets.serve(_noop_ws, "127.0.0.1", 0, process_request=_reject_429) as srv_429:
        t4 = time.monotonic()
        res_429 = await run_arena_all13.run_preflight_check(
            transport="live-openai",
            live_url=_ws_url(srv_429),
            planner_model="gpt-realtime",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t4 < 1.0
        assert res_429.ok is False
        assert res_429.reason == "quota_exhausted"


def test_arena_proof_accepts_live_session_result_manifest(tmp_path: Path) -> None:
    """arena_proof.verify_task() and summarize() validate a live-gemini task folder with streaming stats."""
    root = tmp_path / "sweep-live"
    root.mkdir()
    ref_text = (
        "# Reference\n"
        "| Agent | A1 | A2 | B1 | B2 | B3 | C1 | C2 | D1 | D2 | E1 | E2 | E3 | E4 | Mean |\n"
        "| Skydive | 900 | 800 | 800 | 800 | 800 | 800 | 900 | 900 | 900 | 800 | 900 | 800 | 800 | 838.5 |\n"
    )
    (root / "reference.md").write_text(ref_text, encoding="utf-8")

    manifest = {
        "tasks": ["C2"],
        "agent_commit": "deadbeef",
        "code": {},
        "native_sha256": "0" * 64,
        "arena_commit": "cafebabe",
        "arena_tree": {},
        "reference_sha256": arena_proof.digest(root / "reference.md"),
        "width": 1280,
        "height": 800,
        "chromium": "Chromium 135",
        "timeout": 1200,
        "model": "gemini-2.5-flash-native-audio-preview-09-2025",
        "fallback_models": [],
        "stream": False,
        "planner_host": None,
        "transport": "live-gemini",
        "use_gpu": True,
        "preflight": {"ok": True, "transport": "live-gemini", "reason": "ok", "healthy_models": ["gemini-2.5-flash-native-audio-preview-09-2025"]},
    }
    arena_proof.atomic(root / "manifest.json", manifest)

    code = "C2"
    folder = root / code
    folder.mkdir()

    # Official valid 5-round ladder export for C2 ("studio")
    shared = {"id": "studio", "lang": "en", "role": "agent", "mode": "ladder"}
    official = {
        **shared,
        "seed": "live-01",
        "initialLevel": "1",
        "complete": True,
        "valid": 5,
        "passed": 5,
        "average": 912,
        "rounds": [
            {**shared, "level": i + 1, "score": 910 + i, "voided": False, "pass": True}
            for i in range(5)
        ],
    }
    arena_proof.atomic(folder / "official.json", official)
    (folder / "prompt.txt").write_text("Complete the studio task accurately.", encoding="utf-8")
    (folder / "initial.jpg").write_bytes(_make_jpeg_bytes((20, 40, 80), text_bar=False))
    (folder / "final.jpg").write_bytes(_make_jpeg_bytes((20, 40, 80), text_bar=True))

    events = [
        {"event": "live_connect", "at_ms": 10.0, "protocol": "gemini_live", "model": manifest["model"], "attempt": 1},
        {"event": "plan", "at_ms": 120.5, "ok": True, "latency_ms": 18.4, "transport": "gemini_live", "tool": "act", "steps": ["click"]},
        {"event": "input", "at_ms": 125.0, "kind": "move", "xy": [420, 310]},
        {"event": "input", "at_ms": 127.0, "kind": "button", "name": "left", "down": True, "xy": [420, 310]},
        {"event": "input", "at_ms": 130.0, "kind": "button", "name": "left", "down": False, "xy": [420, 310]},
        {"event": "plan", "at_ms": 540.0, "ok": True, "latency_ms": 11.2, "transport": "gemini_live", "tool": "done", "steps": []},
        {"event": "live_done", "at_ms": 545.0, "ok": True, "done": True, "stop_reason": "done", "frames_sent": 14, "audio_chunks_sent": 42, "tool_calls": 2, "barge_ins": 1, "reconnects": 0},
    ]
    (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    computed = arena_proof.check_export(code, official)
    hashes = {p.name: arena_proof.digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    result = {
        "code": code,
        "task": arena_proof.TASKS[code],
        "status": "scored",
        "manifest": arena_proof.digest(root / "manifest.json"),
        "transport": "live-gemini",
        "use_gpu": True,
        "preflight": manifest["preflight"],
        "audio": {"sink_count": 1, "streams": 1},
        "plan_ms": [18.4, 11.2],
        "requests": 1,
        "connections_reused": 0,
        "models": {manifest["model"]: 1},
        "errors": {},
        "elapsed_s": 12.4,
        "frames_sent": 14,
        "audio_chunks_sent": 42,
        "tool_calls": 2,
        "barge_ins": 1,
        "reconnects": 0,
        "stop_reason": "done",
        "hashes": hashes,
        **computed,
    }
    arena_proof.atomic(folder / "result.json", result)

    verified = arena_proof.verify_task(root, code)
    assert verified["status"] == "scored"
    assert verified["complete"] is True
    assert verified["transport"] == "live-gemini"
    assert verified["frames_sent"] == 14
    assert verified["audio_chunks_sent"] == 42
    assert verified["barge_ins"] == 1

    summary = arena_proof.summarize(root)
    assert summary["verified"] == 1
    assert summary["missing"] == []
    assert summary["tasks"]["C2"]["transport"] == "live-gemini"
    assert summary["tasks"]["C2"]["use_gpu"] is True


@pytest.mark.asyncio
async def test_cli_and_mcp_expose_live_transport_option() -> None:
    """CLI arg parsing and MCP skydive_run_chunk / skydive_do accept live transport and reject invalid names."""
    # 1. skydive CLI parser (`skydive do`)
    cli_parser = cli.build_parser()
    parsed_default = cli_parser.parse_args(["do", "click Submit"])
    assert parsed_default.transport == "http"
    assert parsed_default.live_url == ""

    parsed_live = cli_parser.parse_args([
        "do", "click Submit", "--transport", "live-gemini", "--live-url", "ws://127.0.0.1:9123",
    ])
    assert parsed_live.transport == "live-gemini"
    assert parsed_live.live_url == "ws://127.0.0.1:9123"

    with pytest.raises(SystemExit):
        cli_parser.parse_args(["do", "click Submit", "--transport", "invalid-proto"])

    # 2. Arena runner CLI parser (`run_arena_all13.py`)
    runner_parser = run_arena_all13.build_parser()
    r_args = runner_parser.parse_args([
        "--arena-dir", "/tmp/arena",
        "--out-dir", "/tmp/out",
        "--transport", "live-gemini",
        "--live-url", "ws://127.0.0.1:9123",
        "--swiftshader",
        "--preflight-check",
    ])
    assert r_args.transport == "live-gemini"
    assert r_args.live_url == "ws://127.0.0.1:9123"
    assert r_args.use_gpu is False
    assert r_args.preflight_check is True

    r_gpu = runner_parser.parse_args([
        "--arena-dir", "/tmp/arena",
        "--out-dir", "/tmp/out",
        "--transport", "live-openai",
        "--gpu",
        "--no-preflight-check",
    ])
    assert r_gpu.transport == "live-openai"
    assert r_gpu.use_gpu is True
    assert r_gpu.preflight_check is False

    # 3. MCP schema validation accepts valid transports and rejects invalid transport names
    ok_valid, _ = validate_tool_args(
        "skydive_run_chunk",
        {"steps": [{"kind": "wait_settle"}], "transport": "live-gemini", "live_url": "ws://127.0.0.1:9123"},
    )
    assert ok_valid is True

    ok_bad, err_bad = validate_tool_args(
        "skydive_run_chunk",
        {"steps": [{"kind": "wait_settle"}], "transport": "grpc-invalid"},
    )
    assert ok_bad is False
    assert "transport" in err_bad

    # 4. MCP server call rejects invalid transport cleanly and routes valid live-gemini through LiveOmniSession
    srv = SkydiveMCPServer()
    srv._started = True
    dummy = _DummyMCPClient()
    srv._rt.client = dummy  # type: ignore[assignment]
    srv.client = dummy  # type: ignore[assignment]

    bad_res = await srv._call_tool(
        "skydive_run_chunk",
        {"steps": [{"kind": "wait_settle"}], "transport": "not-a-transport", "overlay": False},
    )
    bad_payload = json.loads(bad_res["content"][0]["text"])
    assert bad_payload["ok"] is False
    assert "invalid_arguments" in bad_payload["error"]

    # Default http transport stays 100% backward compatible
    http_res = await srv._call_tool(
        "skydive_run_chunk",
        {"steps": [{"kind": "scroll", "scroll_dy": -40.0}], "overlay": False, "use_fast_ocr": False},
    )
    http_payload = json.loads(http_res["content"][0]["text"])
    assert http_payload["ok"] is True
    assert ("scroll", (0.0, -40.0)) in dummy.events

    # Live transport dispatches to LiveOmniSession over loopback WS
    async def _gemini_done_server(ws: Any) -> None:
        raw = await ws.recv()
        assert "setup" in json.loads(raw)
        await ws.send(json.dumps({"setupComplete": {}}))
        # Read goal turn then issue a done tool call
        await asyncio.wait_for(ws.recv(), timeout=2.0)
        await ws.send(
            json.dumps({
                "toolCall": {
                    "functionCalls": [
                        {"id": "call-done-1", "name": "done", "args": {"summary": "live ok"}}
                    ]
                }
            })
        )
        resp_raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
        assert "toolResponse" in json.loads(resp_raw)
        await ws.wait_closed()

    async with websockets.serve(_gemini_done_server, "127.0.0.1", 0) as ws_srv:
        live_res = await srv._call_tool(
            "skydive_run_chunk",
            {
                "steps": [{"kind": "wait_settle"}],
                "transport": "live-gemini",
                "live_url": _ws_url(ws_srv),
                "overlay": False,
            },
        )
        live_payload = json.loads(live_res["content"][0]["text"])
        assert live_payload["ok"] is True
        assert live_payload["transport"] == "live-gemini"
        assert live_payload["done"] is True
        assert live_payload["summary"] == "live ok"
        assert live_payload["tool_calls"] >= 1

        # skydive_do also routes to LiveOmniSession when transport is live-gemini
        do_live_res = await srv._call_tool(
            "skydive_do",
            {
                "instruction": "finish cleanly",
                "transport": "live-gemini",
                "live_url": _ws_url(ws_srv),
                "overlay": False,
            },
        )
        do_live_payload = json.loads(do_live_res["content"][0]["text"])
        assert do_live_payload["ok"] is True
        assert do_live_payload["transport"] == "live-gemini"
        assert do_live_payload["done"] is True

    # skydive_do rejects invalid transport cleanly
    bad_do_res = await srv._call_tool(
        "skydive_do",
        {"instruction": "scroll down", "transport": "bad-transport", "overlay": False},
    )
    bad_do_payload = json.loads(bad_do_res["content"][0]["text"])
    assert bad_do_payload["ok"] is False
    assert "invalid_arguments" in bad_do_payload["error"]
