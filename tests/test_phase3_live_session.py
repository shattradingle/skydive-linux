"""TDD tests for Phase 3 Task 7: Full-Duplex Streaming Omni-Modal Live WebSocket Adapter."""
from __future__ import annotations

import asyncio
import base64
import builtins
import http
import io
import json
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import websockets
from PIL import Image, ImageDraw

from skydive.fast_actor import FastActor
from skydive.live_runtime import LiveMotorController
from skydive.live_session import (
    GeminiLiveAdapter,
    LiveOmniConfig,
    LiveOmniSession,
    LiveSessionResult,
    OpenAIRealtimeAdapter,
)
from skydive.native_client import RawFrame
from skydive.visual_memory import VisualMemoryBank


def _make_rgb(width: int = 240, height: int = 160, cx: int = 120, cy: int = 80) -> np.ndarray:
    im = Image.new("RGB", (width, height), (20, 24, 38))
    dr = ImageDraw.Draw(im)
    dr.rectangle((cx - 14, cy - 12, cx + 14, cy + 12), fill=(240, 82, 36))
    dr.line((cx - 6, cy, cx + 6, cy), fill=(255, 255, 255), width=3)
    return np.asarray(im, dtype=np.uint8)


def _encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class _InstrumentedSeat:
    """Mock Wayland seat recording exact chronological input events and held-input balances."""

    width = 240
    height = 160
    hypr = None

    def __init__(self, *, frame_delay_s: float = 0.004, with_release_all: bool = True) -> None:
        self._rgb = _make_rgb(self.width, self.height)
        self._jpeg = _encode_jpeg(self._rgb)
        self._frame_delay_s = frame_delay_s
        self.events: list[tuple[float, str, Any]] = []
        self.held_buttons: dict[str, int] = {}
        self.held_keys: dict[int, int] = {}
        self.held_mods: int = 0
        self.max_button_depth: int = 0
        self.max_key_depth: int = 0
        self.had_negative_balance: bool = False
        self.first_button_down = asyncio.Event()
        self.release_all_calls: int = 0
        if with_release_all:
            self.release_all = self._release_all_impl  # type: ignore[method-assign]

    async def capture_raw(self, scale: float = 1.0) -> RawFrame:
        await asyncio.sleep(self._frame_delay_s)
        return RawFrame(rgb=self._rgb, mono_ms=time.monotonic() * 1000.0, width=self.width, height=self.height)

    async def capture(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(self._frame_delay_s)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def capture_region(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(self._frame_delay_s)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append((time.monotonic(), "move_abs", (int(x), int(y))))

    async def button(self, name: str, down: bool) -> None:
        self.events.append((time.monotonic(), "button", (name, bool(down))))
        cur = self.held_buttons.get(name, 0)
        if down:
            cur += 1
            self.held_buttons[name] = cur
            self.max_button_depth = max(self.max_button_depth, cur)
            self.first_button_down.set()
        else:
            cur -= 1
            if cur < 0:
                self.had_negative_balance = True
            self.held_buttons[name] = cur

    async def key(self, code: int, down: bool) -> None:
        self.events.append((time.monotonic(), "key", (int(code), bool(down))))
        cur = self.held_keys.get(code, 0)
        if down:
            cur += 1
            self.held_keys[code] = cur
            self.max_key_depth = max(self.max_key_depth, cur)
        else:
            cur -= 1
            if cur < 0:
                self.had_negative_balance = True
            self.held_keys[code] = cur

    async def modifiers(self, mask: int) -> None:
        self.events.append((time.monotonic(), "modifiers", int(mask)))
        self.held_mods = int(mask)

    async def _release_all_impl(self) -> dict[str, Any]:
        self.release_all_calls += 1
        self.events.append((time.monotonic(), "release_all", None))
        for b in list(self.held_buttons):
            if self.held_buttons[b] > 0:
                self.held_buttons[b] = 0
        for k in list(self.held_keys):
            if self.held_keys[k] > 0:
                self.held_keys[k] = 0
        self.held_mods = 0
        return {"ok": True}

    def total_held_buttons(self) -> int:
        return sum(self.held_buttons.values())

    def total_held_keys(self) -> int:
        return sum(self.held_keys.values())


class _FakeAudioTranscriber:
    """Thread-safe fake matching SeatAudioTranscriber.subscribe_pcm / unsubscribe_pcm."""

    def __init__(self) -> None:
        self.subscribers: list[Any] = []
        self.unsubscribe_calls: int = 0

    def subscribe_pcm(self, cb: Any, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.subscribers.append(cb)

    def unsubscribe_pcm(self, cb: Any) -> None:
        self.unsubscribe_calls += 1
        if cb in self.subscribers:
            self.subscribers.remove(cb)

    def push_pcm(self, pcm16: bytes, mono_s: float | None = None) -> None:
        ts = time.monotonic() if mono_s is None else mono_s
        for cb in list(self.subscribers):
            cb(pcm16, ts)


def _server_url(server: Any) -> str:
    sock = server.sockets[0]
    host, port = sock.getsockname()[:2]
    return f"ws://{host}:{port}"


@pytest.mark.asyncio
async def test_gemini_live_loopback_streams_video_and_pcm_and_executes_barge_in_tool_calls():
    """Real loopback Gemini Live WS server: setup, JPEG+PCM streaming, <50ms mid-action barge-in, toolResponse, done."""
    seat = _InstrumentedSeat(frame_delay_s=0.004)
    actor = FastActor(seat)
    audio = _FakeAudioTranscriber()
    traces: list[dict[str, Any]] = []
    pcm_payload = (b"\x01\x02" * 320)  # exact 640-byte 20ms PCM16 chunk

    server_state: dict[str, Any] = {
        "setup_msg": None,
        "video_jpegs": [],
        "audio_chunks": [],
        "tool_responses": {},
    }

    async def _handler(ws: Any) -> None:
        raw_setup = await asyncio.wait_for(ws.recv(), timeout=2.0)
        setup_msg = json.loads(raw_setup)
        server_state["setup_msg"] = setup_msg
        await ws.send(json.dumps({"setupComplete": {}}))

        # Pump audio chunks once subscribed, while collecting realtimeInput frames + PCM
        got_video = asyncio.Event()
        got_audio = asyncio.Event()
        resp_events: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "realtimeInput" in msg:
                    for ch in msg["realtimeInput"].get("mediaChunks", []):
                        mime = str(ch.get("mimeType") or "")
                        data = base64.b64decode(ch["data"])
                        if mime.startswith("image/jpeg"):
                            server_state["video_jpegs"].append(data)
                            got_video.set()
                        elif mime.startswith("audio/pcm"):
                            server_state["audio_chunks"].append((mime, data))
                            got_audio.set()
                elif "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        server_state["tool_responses"][cid] = fr
                        ev = resp_events.get(cid)
                        if ev is not None:
                            ev.set()

        reader_task = asyncio.create_task(_reader())
        try:
            # Push PCM chunks from sync callback into live session
            for _ in range(3):
                audio.push_pcm(pcm_payload)
                await asyncio.sleep(0.01)

            await asyncio.wait_for(got_video.wait(), timeout=2.0)
            await asyncio.wait_for(got_audio.wait(), timeout=2.0)

            # 1) Send long hold_and_track tool call
            resp_events["call-hold-1"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-hold-1",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {
                                                "kind": "hold_and_track",
                                                "target": "@xy:500,500",
                                                "track_timeout_ms": 5000,
                                            }
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["call-hold-1"].wait(), timeout=2.0)

            # Wait until mouse left button is actually held, then wait 40 ms
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await asyncio.sleep(0.04)
            assert seat.total_held_buttons() == 1

            # 2) Send mid-action barge-in click tool call (900, 200 -> pixel 216, 32)
            resp_events["call-click-2"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-click-2",
                                    "name": "act",
                                    "args": {
                                        "steps": [{"kind": "click", "target": "@xy:900,200"}],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["call-click-2"].wait(), timeout=2.0)
            # Let replacement click complete
            await asyncio.sleep(0.05)

            # 3) Finish cleanly with done()
            resp_events["call-done-3"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-done-3",
                                    "name": "done",
                                    "args": {"summary": "barge-in click completed"},
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["call-done-3"].wait(), timeout=2.0)
            await asyncio.sleep(0.02)
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(server),
            model="gemini-2.5-flash-live-test",
            fps_static=2.0,
            fps_active=4.0,
            max_duration_s=10.0,
        )
        session = LiveOmniSession(actor, cfg, audio_transcriber=audio, trace_fn=traces.append)
        result = await session.run("Track target then click upper right")

    assert isinstance(result, LiveSessionResult)
    assert result.ok is True
    assert result.done is True
    assert result.stop_reason == "done"
    assert result.summary == "barge-in click completed"
    assert result.protocol == "gemini_live"
    assert result.frames_sent >= 1
    assert result.audio_chunks_sent >= 1
    assert result.tool_calls == 3
    assert result.barge_ins >= 1
    assert result.reconnects == 0
    assert result.error is None

    # Verify setup message & tool declarations
    setup = server_state["setup_msg"]["setup"]
    decl_names = {d["name"] for d in setup["tools"][0]["functionDeclarations"]}
    assert {
        "act",
        "stop_current_action",
        "memory_set",
        "memory_delete",
        "memory_pin_crop",
        "memory_recall",
        "done",
    }.issubset(decl_names)

    # Verify valid JPEG + exact PCM16 streamed
    with Image.open(io.BytesIO(server_state["video_jpegs"][0])) as im:
        assert im.size[0] > 0 and im.size[1] > 0
    assert any(mime == "audio/pcm;rate=16000" and raw == pcm_payload for mime, raw in server_state["audio_chunks"])

    # Verify <50ms barge-in receipt and strict chronological release-before-click-move ordering
    barge_resp = server_state["tool_responses"]["call-click-2"]["response"]
    assert barge_resp["ok"] is True
    assert barge_resp["barge_in"] is True
    assert barge_resp["latency_ms"] < 50.0, f"Barge-in latency {barge_resp['latency_ms']}ms >= 50ms"

    btn_events = [(i, ev) for i, ev in enumerate(seat.events) if ev[1] == "button"]
    assert [ev[2] for _, ev in btn_events] == [
        ("left", True),
        ("left", False),
        ("left", True),
        ("left", False),
    ]
    hold_release_idx = btn_events[1][0]
    click_press_idx = btn_events[2][0]
    click_moves = [
        i
        for i, ev in enumerate(seat.events)
        if ev[1] == "move_abs" and abs(ev[2][0] - 216) <= 2 and abs(ev[2][1] - 32) <= 2
    ]
    assert click_moves
    assert hold_release_idx < click_moves[0] < click_press_idx
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert not seat.had_negative_balance
    assert audio.unsubscribe_calls >= 1 and len(audio.subscribers) == 0

    # Verify arena_proof-compatible telemetry events
    event_names = {e["event"] for e in traces}
    assert {"live_connect", "plan", "live_tool_call", "live_barge_in", "live_done"}.issubset(event_names)
    plan_events = [e for e in traces if e["event"] == "plan" and e.get("ok")]
    assert plan_events and all(isinstance(e["latency_ms"], (int, float)) for e in plan_events)


@pytest.mark.asyncio
async def test_openai_realtime_loopback_protocol_and_clean_disconnect_release():
    """OpenAI Realtime WS loopback: session.update, audio/image streaming, tool call, abrupt disconnect releases holds."""
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    audio = _FakeAudioTranscriber()
    traces: list[dict[str, Any]] = []
    secret_key = "sk-test-openai-realtime-secret-987654"
    pcm_payload = b"\x05\x00" * 320

    server_state: dict[str, Any] = {
        "headers": {},
        "session_update": None,
        "audio_events": 0,
        "image_events": 0,
        "tool_outputs": [],
        "response_creates": 0,
    }

    async def _handler(ws: Any) -> None:
        req_headers = getattr(getattr(ws, "request", None), "headers", {})
        server_state["headers"] = {k.lower(): v for k, v in dict(req_headers).items()}

        got_setup = asyncio.Event()
        got_audio = asyncio.Event()
        got_image = asyncio.Event()
        got_tool_output = asyncio.Event()

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    server_state["session_update"] = msg
                    got_setup.set()
                elif mtype == "input_audio_buffer.append":
                    assert base64.b64decode(msg["audio"]) == pcm_payload
                    server_state["audio_events"] += 1
                    got_audio.set()
                elif mtype == "conversation.item.create":
                    item = msg.get("item", {})
                    if item.get("type") == "function_call_output":
                        server_state["tool_outputs"].append(item)
                        got_tool_output.set()
                    elif item.get("type") == "message":
                        for part in item.get("content", []):
                            if part.get("type") == "input_image" and str(part.get("image_url", "")).startswith(
                                "data:image/jpeg;base64,"
                            ):
                                server_state["image_events"] += 1
                                got_image.set()
                elif mtype == "response.create":
                    server_state["response_creates"] += 1

        reader_task = asyncio.create_task(_reader())
        try:
            await asyncio.wait_for(got_setup.wait(), timeout=2.0)
            for _ in range(3):
                audio.push_pcm(pcm_payload)
                await asyncio.sleep(0.01)

            await asyncio.wait_for(got_audio.wait(), timeout=2.0)
            await asyncio.wait_for(got_image.wait(), timeout=2.0)

            # Dispatch hold_and_track via OpenAI Realtime function_call_arguments.done
            await ws.send(
                json.dumps(
                    {
                        "type": "response.function_call_arguments.done",
                        "call_id": "fc_hold_1",
                        "name": "act",
                        "arguments": json.dumps(
                            {
                                "steps": [
                                    {
                                        "kind": "hold_and_track",
                                        "target": "@xy:500,500",
                                        "track_timeout_ms": 5000,
                                    }
                                ],
                                "replace": True,
                            }
                        ),
                    }
                )
            )
            await asyncio.wait_for(got_tool_output.wait(), timeout=2.0)
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await asyncio.sleep(0.025)
            assert seat.total_held_buttons() == 1

            # Abruptly drop WS mid-hold
            await ws.close(code=1011, reason="unexpected upstream drop")
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="openai_realtime",
            url=_server_url(server),
            model="gpt-realtime-test",
            api_key=secret_key,
            max_reconnects=0,
            max_duration_s=10.0,
        )
        assert secret_key not in repr(cfg)
        session = LiveOmniSession(actor, cfg, audio_transcriber=audio, trace_fn=traces.append)
        result = await session.run("Hold target cleanly")

    assert result.ok is False
    assert result.done is False
    assert result.protocol == "openai_realtime"
    assert result.frames_sent >= 1
    assert result.audio_chunks_sent >= 1
    assert result.tool_calls == 1
    assert server_state["headers"].get("authorization") == f"Bearer {secret_key}"
    assert server_state["headers"].get("openai-beta") == "realtime=v1"
    assert server_state["session_update"]["session"]["input_audio_format"] == "pcm16"
    assert server_state["tool_outputs"][0]["call_id"] == "fc_hold_1"
    assert server_state["response_creates"] >= 1

    # Verify button("left", False) AND release_all() ran cleanly with zero stuck inputs
    btn_events = [ev[2] for ev in seat.events if ev[1] == "button"]
    assert ("left", True) in btn_events
    assert ("left", False) in btn_events
    assert seat.release_all_calls >= 1
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert not seat.had_negative_balance
    assert audio.unsubscribe_calls >= 1 and len(audio.subscribers) == 0

    # Verify API key never leaked into traces or result.error
    dumped = json.dumps(traces) + str(result.error or "")
    assert secret_key not in dumped


@pytest.mark.asyncio
async def test_live_session_fails_fast_on_auth_or_quota_close_code():
    """WS close 1008 quota, HTTP 401/429 handshake rejections, and OpenAI quota error abort immediately with 0 retries."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)

    # Case 1: Immediate WS close code 1008 ("quota exceeded")
    connect_attempts_1008 = 0

    async def _close_1008(ws: Any) -> None:
        nonlocal connect_attempts_1008
        connect_attempts_1008 += 1
        await ws.close(code=1008, reason="quota exceeded for project")

    async with websockets.serve(_close_1008, "127.0.0.1", 0) as srv1:
        cfg1 = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(srv1),
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res1 = await LiveOmniSession(FastActor(seat), cfg1).run("Test 1008 fail-fast")

    assert res1.ok is False
    assert res1.reconnects == 0
    assert connect_attempts_1008 == 1
    assert res1.elapsed_s < 1.0
    assert res1.stop_reason == "quota_exhausted"

    # Case 2: HTTP 401 Unauthorized handshake rejection
    attempts_401 = 0

    def _reject_401(connection: Any, request: Any) -> Any:
        nonlocal attempts_401
        attempts_401 += 1
        return connection.respond(http.HTTPStatus.UNAUTHORIZED, "Invalid API key")

    async with websockets.serve(_close_1008, "127.0.0.1", 0, process_request=_reject_401) as srv2:
        cfg2 = LiveOmniConfig(
            protocol="openai_realtime",
            url=_server_url(srv2),
            api_key="sk-bad-key-should-not-leak",
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res2 = await LiveOmniSession(FastActor(seat), cfg2).run("Test 401 fail-fast")

    assert res2.ok is False
    assert res2.reconnects == 0
    assert attempts_401 == 1
    assert res2.elapsed_s < 1.0
    assert res2.stop_reason == "auth_error"
    assert "sk-bad-key-should-not-leak" not in str(res2.error or "")

    # Case 3: HTTP 429 Too Many Requests handshake rejection
    attempts_429 = 0

    def _reject_429(connection: Any, request: Any) -> Any:
        nonlocal attempts_429
        attempts_429 += 1
        return connection.respond(http.HTTPStatus.TOO_MANY_REQUESTS, "Rate limit exceeded")

    async with websockets.serve(_close_1008, "127.0.0.1", 0, process_request=_reject_429) as srv3:
        cfg3 = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(srv3),
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res3 = await LiveOmniSession(FastActor(seat), cfg3).run("Test 429 fail-fast")

    assert res3.ok is False
    assert res3.reconnects == 0
    assert attempts_429 == 1
    assert res3.elapsed_s < 1.0
    assert res3.stop_reason == "quota_exhausted"

    # Case 4: OpenAI Realtime protocol-level fatal quota error event
    attempts_oa_err = 0

    async def _openai_quota_err(ws: Any) -> None:
        nonlocal attempts_oa_err
        attempts_oa_err += 1
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # session.update
        await ws.send(
            json.dumps(
                {
                    "type": "error",
                    "error": {
                        "type": "insufficient_quota",
                        "code": "insufficient_quota",
                        "message": "You exceeded your current quota.",
                    },
                }
            )
        )
        await asyncio.sleep(0.5)

    async with websockets.serve(_openai_quota_err, "127.0.0.1", 0) as srv4:
        cfg4 = LiveOmniConfig(
            protocol="openai_realtime",
            url=_server_url(srv4),
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res4 = await LiveOmniSession(FastActor(seat), cfg4).run("Test OpenAI fatal error")

    assert res4.ok is False
    assert res4.reconnects == 0
    assert attempts_oa_err == 1
    assert res4.elapsed_s < 1.0
    assert res4.stop_reason == "quota_exhausted"


@pytest.mark.asyncio
async def test_live_session_memory_pin_crop_and_recall_and_privacy_mask():
    """memory_pin_crop + memory_recall injects recall sheet over WS, privacy mask runs on all frames, secrets scrubbed."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)
    traces: list[dict[str, Any]] = []
    secret_key = "AIzaSySuperSecretLiveKey99999"

    mask_calls = 0

    def _paint_privacy_mask(jpeg_bytes: bytes, region: Any) -> bytes:
        nonlocal mask_calls
        mask_calls += 1
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = im.convert("RGB")
        dr = ImageDraw.Draw(rgb)
        dr.rectangle((0, 0, 80, 60), fill=(255, 0, 255))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    actor._apply_privacy_mask = _paint_privacy_mask  # type: ignore[method-assign]

    server_state: dict[str, Any] = {
        "video_jpegs": [],
        "recall_jpegs": [],
        "recall_texts": [],
        "tool_responses": {},
    }

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))

        got_video = asyncio.Event()
        got_recall_sheet = asyncio.Event()
        resp_events: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "realtimeInput" in msg:
                    for ch in msg["realtimeInput"].get("mediaChunks", []):
                        if str(ch.get("mimeType", "")).startswith("image/jpeg"):
                            server_state["video_jpegs"].append(base64.b64decode(ch["data"]))
                            got_video.set()
                elif "clientContent" in msg:
                    for turn in msg["clientContent"].get("turns", []):
                        for part in turn.get("parts", []):
                            if "inlineData" in part and str(part["inlineData"].get("mimeType", "")).startswith(
                                "image/jpeg"
                            ):
                                server_state["recall_jpegs"].append(base64.b64decode(part["inlineData"]["data"]))
                                got_recall_sheet.set()
                            elif "text" in part and "Pinned Visual Memory" in str(part["text"]):
                                server_state["recall_texts"].append(str(part["text"]))
                elif "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        server_state["tool_responses"][cid] = fr["response"]
                        if cid in resp_events:
                            resp_events[cid].set()

        reader_task = asyncio.create_task(_reader())
        try:
            await asyncio.wait_for(got_video.wait(), timeout=2.0)

            async def _call(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
                resp_events[cid] = asyncio.Event()
                await ws.send(
                    json.dumps({"toolCall": {"functionCalls": [{"id": cid, "name": name, "args": args}]}})
                )
                await asyncio.wait_for(resp_events[cid].wait(), timeout=2.0)
                return server_state["tool_responses"][cid]

            r_set = await _call("c1", "memory_set", {"key": "rule1", "value": "prefer magenta"})
            assert r_set["ok"] is True

            r_pin = await _call(
                "c2",
                "memory_pin_crop",
                {"key": "masked_corner", "box": [0, 0, 300, 300], "note": "redacted corner"},
            )
            assert r_pin["ok"] is True

            r_rec = await _call("c3", "memory_recall", {"keys": ["masked_corner"]})
            assert r_rec["ok"] is True and r_rec["injected"] is True
            assert r_rec["recalled_keys"] == ["masked_corner"]
            await asyncio.wait_for(got_recall_sheet.wait(), timeout=2.0)

            # Pin and delete a temporary key (both text and visual)
            await _call("c4", "memory_set", {"key": "temp_k", "value": "ephemeral"})
            await _call("c5", "memory_pin_crop", {"key": "temp_k", "box": [100, 100, 300, 300], "note": "tmp"})
            r_del = await _call("c6", "memory_delete", {"key": "temp_k"})
            assert r_del["ok"] is True and r_del["deleted_text"] is True and r_del["deleted_visual"] is True

            await _call("c7", "done", {"summary": "memory and privacy verified"})
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        # Include ?key=... in URL too to assert URL secret scrubbing in traces
        url_with_key = f"{_server_url(server)}/?key={secret_key}"
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=url_with_key,
            api_key=secret_key,
            max_duration_s=10.0,
        )
        assert secret_key not in repr(cfg)
        bank = VisualMemoryBank(max_items=8)
        session = LiveOmniSession(actor, cfg, visual_memory=bank, trace_fn=traces.append)
        result = await session.run("Verify privacy masking and visual memory recall")

    assert result.ok is True and result.done is True
    assert result.memory == {"rule1": "prefer magenta"}
    assert result.visual_memory_keys == ["masked_corner"]
    assert mask_calls >= 1

    # Verify outbound video frame has privacy mask applied (magenta pixel at (10, 10))
    with Image.open(io.BytesIO(server_state["video_jpegs"][0])) as vid_im:
        r, g, b = vid_im.convert("RGB").getpixel((10, 10))
        assert r > 200 and g < 60 and b > 200, f"Outbound frame was not privacy-masked: {(r, g, b)}"

    # Verify recall sheet JPEG was transmitted over WS and contains the privacy-masked crop (magenta region)
    assert len(server_state["recall_jpegs"]) == 1
    assert any("masked_corner" in txt for txt in server_state["recall_texts"])
    with Image.open(io.BytesIO(server_state["recall_jpegs"][0])) as sheet_im:
        arr = np.asarray(sheet_im.convert("RGB"))
        magenta_pixels = int(np.sum((arr[:, :, 0] > 190) & (arr[:, :, 1] < 70) & (arr[:, :, 2] > 190)))
        assert magenta_pixels > 500, f"Recall sheet crop did not come from privacy-masked frame ({magenta_pixels} px)"

    # Verify API key never leaked into any trace event or error field
    all_trace_text = json.dumps(traces) + str(result.error or "")
    assert secret_key not in all_trace_text


@pytest.mark.asyncio
async def test_gemini_live_tool_call_cancellation_interrupts_motor():
    """Gemini Live toolCallCancellation mid-hold_and_track immediately interrupts motor and releases left button."""
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    traces: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))

        resp_done = asyncio.Event()

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        if fr.get("id") == "call-done-after-cancel":
                            resp_done.set()

        reader_task = asyncio.create_task(_reader())
        try:
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-hold-cancel",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {
                                                "kind": "hold_and_track",
                                                "target": "@xy:500,500",
                                                "track_timeout_ms": 5000,
                                            }
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await asyncio.sleep(0.025)
            assert seat.total_held_buttons() == 1

            # Send Gemini Live toolCallCancellation for the running motor job
            await ws.send(json.dumps({"toolCallCancellation": {"ids": ["call-hold-cancel"]}}))

            # Verify motor releases left button promptly (<150ms)
            deadline = time.monotonic() + 0.25
            while seat.total_held_buttons() > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.005)
            assert seat.total_held_buttons() == 0, "toolCallCancellation did not release held mouse button"

            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-done-after-cancel",
                                    "name": "done",
                                    "args": {"summary": "cancelled cleanly"},
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_done.wait(), timeout=2.0)
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(protocol="gemini_live", url=_server_url(server), max_duration_s=10.0)
        session = LiveOmniSession(actor, cfg, trace_fn=traces.append)
        result = await session.run("Cancel running hold via toolCallCancellation")

    assert result.ok is True and result.done is True
    assert result.barge_ins >= 1
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert not seat.had_negative_balance
    assert any(e["event"] == "live_barge_in" for e in traces)


@pytest.mark.asyncio
async def test_live_session_go_away_reconnects_and_releases_hold():
    """Gemini Live goAway releases active hold, reconnects within max_reconnects, and finishes cleanly."""
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    conn_count = 0

    async def _handler(ws: Any) -> None:
        nonlocal conn_count
        conn_count += 1
        cur_conn = conn_count
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))

        if cur_conn == 1:
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-hold-goaway",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {
                                                "kind": "hold_and_track",
                                                "target": "@xy:500,500",
                                                "track_timeout_ms": 5000,
                                            }
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await ws.send(json.dumps({"goAway": {"timeLeft": "0s"}}))
            await ws.close(code=1012, reason="service restart")
        else:
            # Verify hold was already released before reconnect completed
            assert seat.total_held_buttons() == 0
            resp_done = asyncio.Event()

            async def _reader() -> None:
                async for raw in ws:
                    msg = json.loads(raw)
                    if "toolResponse" in msg:
                        for fr in msg["toolResponse"].get("functionResponses", []):
                            if fr.get("id") == "call-done-reconn":
                                resp_done.set()

            rt = asyncio.create_task(_reader())
            try:
                await ws.send(
                    json.dumps(
                        {
                            "toolCall": {
                                "functionCalls": [
                                    {
                                        "id": "call-done-reconn",
                                        "name": "done",
                                        "args": {"summary": "recovered after goAway"},
                                    }
                                ]
                            }
                        }
                    )
                )
                await asyncio.wait_for(resp_done.wait(), timeout=2.0)
            finally:
                rt.cancel()
                await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(server),
            max_reconnects=2,
            reconnect_backoff_s=0.05,
            max_duration_s=10.0,
        )
        result = await LiveOmniSession(actor, cfg).run("Reconnect across goAway")

    assert result.ok is True and result.done is True
    assert result.reconnects == 1
    assert result.summary == "recovered after goAway"
    assert seat.total_held_buttons() == 0
    assert not seat.had_negative_balance


@pytest.mark.asyncio
async def test_lazy_websockets_import_raises_helpful_error(monkeypatch: pytest.MonkeyPatch):
    """Connecting without websockets installed raises a clear ImportError referencing skydive[live]."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    orig_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "websockets" or name.startswith("websockets."):
            raise ImportError("No module named 'websockets'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    cfg = LiveOmniConfig(protocol="gemini_live", url="ws://127.0.0.1:9")
    session = LiveOmniSession(FastActor(seat), cfg)
    with pytest.raises(ImportError, match=r"skydive\[live\]"):
        await session.run("Should fail with helpful ImportError")


def test_adapters_build_default_endpoints_and_scrub_keys():
    """Adapters construct default endpoints cleanly without exposing API keys in sanitized URLs."""
    g_cfg = LiveOmniConfig(protocol="gemini_live", api_key="SECRET_GEMINI_KEY")
    g_spec = GeminiLiveAdapter().build_connect_spec(g_cfg)
    assert "generativelanguage.googleapis.com" in g_spec.url
    assert "SECRET_GEMINI_KEY" in g_spec.url
    assert "SECRET_GEMINI_KEY" not in g_spec.sanitized_url

    o_cfg = LiveOmniConfig(protocol="openai_realtime", api_key="SECRET_OPENAI_KEY")
    o_spec = OpenAIRealtimeAdapter().build_connect_spec(o_cfg)
    assert "api.openai.com/v1/realtime" in o_spec.url
    assert o_spec.headers.get("Authorization") == "Bearer SECRET_OPENAI_KEY"
    assert o_spec.headers.get("OpenAI-Beta") == "realtime=v1"
    assert "SECRET_OPENAI_KEY" not in o_spec.sanitized_url
    assert LiveMotorController is not None


@pytest.mark.asyncio
async def test_stop_current_action_tool_and_normal_close_quota_reason():
    """stop_current_action interrupts hold cleanly with receipt; WS 1000 with quota reason fails fast."""
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    stop_receipt: dict[str, Any] = {}

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))
        resp_events: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        stop_receipt[cid] = fr["response"]
                        if cid in resp_events:
                            resp_events[cid].set()

        rt = asyncio.create_task(_reader())
        try:
            resp_events["h1"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "h1",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {
                                                "kind": "hold_and_track",
                                                "target": "@xy:500,500",
                                                "track_timeout_ms": 5000,
                                            }
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["h1"].wait(), timeout=2.0)
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            assert seat.total_held_buttons() == 1

            resp_events["s1"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "s1", "name": "stop_current_action", "args": {"reason": "user_said_stop"}}
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["s1"].wait(), timeout=2.0)
            assert seat.total_held_buttons() == 0

            # Close with 1000 carrying quota reason (ConnectionClosedOK path)
            await ws.close(code=1000, reason="quota exhausted on session")
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(server),
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res = await LiveOmniSession(actor, cfg).run("Stop action then quota close")

    assert stop_receipt["s1"]["interrupted"] is True
    assert stop_receipt["s1"]["released"] is True
    assert stop_receipt["s1"]["latency_ms"] < 50.0
    assert res.ok is False
    assert res.stop_reason == "quota_exhausted"
    assert res.reconnects == 0
    assert res.elapsed_s < 1.0
    assert seat.total_held_buttons() == 0
