from __future__ import annotations

import asyncio
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from skydive.chunk_planner import ChunkPlanner
from skydive.planner_transport import VisionTransport


class Screen:
    width, height = 320, 180
    hypr = None

    async def capture(self, *args, **kwargs):
        data = io.BytesIO()
        Image.new("RGB", (320, 180), (42, 45, 52)).save(data, format="JPEG")
        return SimpleNamespace(jpeg_bytes=data.getvalue(), frame_hash="a")


@pytest.mark.parametrize("stream", [False, True])
async def test_persistent_vision_loopback_across_calls(stream):
    requests = []

    class Server(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.client_address, payload))
            response = '{"done":true,"steps":[],"reply":"ok"}'
            if payload.get("stream"):
                events = [{"model": "vision", "choices": [{"delta": {"content": v}}]}
                          for v in (response[:12], response[12:])]
                body = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode()
                media = "text/event-stream"
            else:
                body = json.dumps({"model": "vision", "choices": [{"message": {"content": response}}]}).encode()
                media = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            traces = []
            url = f"http://127.0.0.1:{server.server_port}/v1"
            async with ChunkPlanner(Screen(), planner_url=url, planner_api_key="", realtime=True,
                                    stream_http=stream, trace_fn=traces.append) as planner:
                session = planner._session
                for _ in range(3):
                    result = await planner.execute("Assess all the visible controls and confirm the layout", max_rounds=1)
                    assert result.ok and result.reply == "ok"
                    assert planner.actor._http_client is session
            assert session.is_closed
            assert len(requests) == 3 and len({addr for addr, _ in requests}) == 1
            assert all(p["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;")
                       for _, p in requests)
            req = [t for t in traces if t["event"] == "request"]
            assert [e["connection_reused"] for e in req] == [False, True, True]
            assert all(e["model"] == "vision" and e["request_ms"] > 0 for e in req)
            assert all(("first_content_ms" in e) == stream for e in req)
            print(f"loopback stream={stream} image_requests={len(req)} connections=1")
        finally:
            server.shutdown()
            worker.join(2)


async def test_truncated_stream_rejected_even_with_valid_json():
    data = {"choices": [{"delta": {"content": '{"steps":[{"kind":"hotkey","keys":"enter"}]}'}}]}
    resp = httpx.Response(200, text=f"data: {json.dumps(data)}\n\n", headers={"content-type": "text/event-stream"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: resp)) as client:
        with pytest.raises(ValueError, match="truncated"):
            await VisionTransport(stream=True).send(client, "http://localhost/test", {}, {})


async def test_cancelled_request_rolls_back_prefix_and_keeps_borrowed_pool():
    started = asyncio.Event()

    async def block(request):
        started.set()
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(block)) as client:
        async with ChunkPlanner(Screen(), http_client=client, planner_url="http://localhost", planner_api_key="") as p:
            messages = []
            job = asyncio.create_task(p._plan_chunk_with_llm(
                "check layout", mode="live", region=None, history=[], http=client, messages=messages))
            await asyncio.wait_for(started.wait(), 1)
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await job
            assert [m["role"] for m in messages] == ["system"]
        assert not client.is_closed


async def test_rate_limit_does_not_stall_realtime_or_leak_request():
    calls = []

    def reject(request):
        calls.append(request)
        return httpx.Response(429, headers={"retry-after": "70"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as client:
        planner = ChunkPlanner(Screen(), http_client=client, planner_url="http://localhost",
                               planner_api_key="", realtime=True)
        result = await asyncio.wait_for(planner.execute("Inspect the current arrangement and report."), 1)
    assert not result.ok and "429" in result.error and len(calls) == 1
    assert "authorization" not in calls[0].headers


async def test_abort_while_planning_discards_late_actions():
    def abort(request):
        planner.abort()
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"steps":[{"kind":"hotkey","keys":"x"}]}'}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(abort)) as client:
        planner = ChunkPlanner(Screen(), http_client=client, planner_url="http://localhost", planner_api_key="")
        r = await planner.execute("Inspect the current arrangement and report.")
        assert not r.ok and r.status == "aborted"


async def test_gemini_openai_url_uses_native_generate_content_and_keeps_key_out_of_url():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), dict(request.headers), json.loads(request.content.decode())))
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-3.1-flash-lite",
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": '{"steps":[{"kind":"click","target":"Start"}],"done":false}'},
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "cachedContentTokenCount": 40,
                    "candidatesTokenCount": 18,
                },
            },
        )

    payload = {
        "model": "gemini-3.1-flash-lite",
        "temperature": 0.0,
        "max_tokens": 512,
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Be terse."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
                    {"type": "text", "text": "Click Start"},
                ],
            },
        ],
    }
    vt = VisionTransport(stream=False, timeout_s=10.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp, data = await vt.send(
            client,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            {"Authorization": "Bearer secret-test-key", "Content-Type": "application/json"},
            payload,
        )
    assert resp.status_code == 200
    assert len(seen) == 1
    req_url, req_headers, req_body = seen[0]
    assert req_url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent"
    assert "secret-test-key" not in req_url
    assert req_headers.get("x-goog-api-key") == "secret-test-key"
    assert req_body["generationConfig"]["responseMimeType"] == "application/json"
    assert req_body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert req_body["generationConfig"]["maxOutputTokens"] >= 2048
    assert req_body["contents"][0]["parts"][0]["inlineData"] == {"mimeType": "image/jpeg", "data": "AAAA"}
    assert data["choices"][0]["message"]["content"] == '{"steps":[{"kind":"click","target":"Start"}],"done":false}'
    assert data["usage"]["prompt_tokens"] == 120
    assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 40
    assert vt.last["transport"] == "gemini_native"


async def test_gemini_minimal_thinking_400_retries_once_at_low():
    levels: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        lvl = body["generationConfig"]["thinkingConfig"]["thinkingLevel"]
        levels.append(lvl)
        if lvl == "minimal":
            return httpx.Response(400, json={"error": {"code": 400, "message": "thinkingLevel minimal is not supported"}})
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-3.8-flash",
                "candidates": [{"content": {"parts": [{"text": '{"steps":[],"done":true}'}]}}],
            },
        )

    payload = {
        "model": "gemini-3.8-flash",
        "reasoning_effort": "minimal",
        "messages": [{"role": "user", "content": "hi"}],
    }
    vt = VisionTransport(stream=False, timeout_s=10.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp, data = await vt.send(
            client,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            {"Authorization": "Bearer secret", "Content-Type": "application/json"},
            payload,
        )
    assert resp.status_code == 200
    assert levels == ["minimal", "low"]
    assert data["choices"][0]["message"]["content"] == '{"steps":[],"done":true}'


def test_gemini_robotics_gets_thinking_level_and_token_headroom():
    from skydive.planner_transport import _openai_to_gemini_request

    _, _, body = _openai_to_gemini_request(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        {"Authorization": "Bearer secret"},
        {
            "model": "gemini-robotics-er-2-preview",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert body["generationConfig"]["maxOutputTokens"] >= 2048


def test_chunk_planner_default_repeat_for_continuous_controllers():
    from skydive.chunk_planner import _parse_steps_list

    steps = _parse_steps_list(
        [
            {"kind": "bridge_gaps", "track_timeout_ms": 300000},
            {"kind": "bridge_gaps", "repeat": 1, "track_timeout_ms": 1000},
            {"kind": "sort_topview", "track_timeout_ms": 300000},
        ],
        None,
    )
    assert [s.repeat for s in steps] == [200, 1, 60]
