"""Persistent HTTP vision transport for Chat Completions and optional SSE streams."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

import httpx


def pooled_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        trust_env=False, timeout=httpx.Timeout(45, connect=4),
        limits=httpx.Limits(max_connections=4, max_keepalive_connections=4, keepalive_expiry=90),
    )


async def _read_stream(resp: httpx.Response, first: Callable[[], None]) -> dict[str, Any]:
    """Consume through the terminal event so a truncated action never executes."""
    result: dict[str, Any] = {}
    parts: list[str] = []
    finished = False
    size = 0
    async for line in resp.aiter_lines():
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            finished = True
            continue
        if not body:
            continue
        packet = json.loads(body)
        if packet.get("error"):
            raise ValueError("planner stream error")
        for k in ("model", "usage"):
            if packet.get(k):
                result[k] = packet[k]
        for choice in packet.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            if choice.get("finish_reason") == "stop":
                finished = True
            elif choice.get("finish_reason"):
                raise ValueError("incomplete planner response")
            fragment = (choice.get("delta") or choice.get("message") or {}).get("content")
            if isinstance(fragment, str) and fragment:
                if not parts:
                    first()
                size += len(fragment)
                if size > 256_000:
                    raise ValueError("oversized planner response")
                parts.append(fragment)
    if not finished or not parts:
        raise ValueError("truncated planner stream")
    result["choices"] = [{"message": {"content": "".join(parts)}}]
    return result


class VisionTransport:
    """No credentials, prompts, screenshots or generated text are put in metrics."""

    def __init__(self, *, stream: bool = False, timeout_s: float = 60.0) -> None:
        self.stream = stream
        self.timeout_s = timeout_s
        self._last_connection: object | None = None
        self.last: dict[str, Any] = {}

    async def send(
        self, http: httpx.AsyncClient, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[httpx.Response, dict[str, Any]]:
        start = time.perf_counter()
        stats: dict[str, Any] = {"transport": "sse" if self.stream else "http"}
        self.last = stats

        def elapsed() -> float:
            return round((time.perf_counter() - start) * 1000, 2)

        def first() -> None:
            stats["first_content_ms"] = elapsed()

        try:
            async with asyncio.timeout(self.timeout_s):
                if self.stream:
                    async with http.stream("POST", url, headers=headers, json={**payload, "stream": True},
                                           timeout=self.timeout_s) as resp:
                        if resp.is_error:
                            await resp.aread()
                            data = {}
                        elif "text/event-stream" in resp.headers.get("content-type", "").lower():
                            data = await _read_stream(resp, first)
                        else:
                            await resp.aread()
                            try:
                                data = resp.json()
                            except (ValueError, json.JSONDecodeError) as exc:
                                raise ValueError("invalid_json_response") from exc
                            stats["transport"] = "http"
                else:
                    resp = await http.post(url, headers=headers, json=payload, timeout=self.timeout_s)
                    if resp.is_error:
                        data = {}
                    else:
                        try:
                            data = resp.json()
                        except (ValueError, json.JSONDecodeError) as exc:
                            raise ValueError("invalid_json_response") from exc
            conn = resp.extensions.get("network_stream")
            stats["connection_reused"] = conn is not None and conn is self._last_connection
            self._last_connection = conn
            stats["status"] = resp.status_code
            stats["model"] = str(data.get("model") or "")[:100]
            return resp, data
        finally:
            stats["request_ms"] = elapsed()
