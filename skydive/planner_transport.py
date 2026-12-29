"""Persistent HTTP vision transport for Chat Completions and optional SSE streams."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)


def _is_gemini_openai_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    return host == "generativelanguage.googleapis.com" and "/openai/" in path


def _openai_to_gemini_request(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Translate an OpenAI chat-completions payload to Google's native REST generateContent API.

    Preserves multi-turn contents, inline image/audio data URIs, JSON mode, and low-latency
    thinkingLevel control without exposing credentials in the URL.
    """
    model = str(payload.get("model") or "").strip().removeprefix("models/")
    parsed = urlsplit(url)
    scheme = parsed.scheme or "https"
    netloc = parsed.netloc or "generativelanguage.googleapis.com"
    native_url = f"{scheme}://{netloc}/v1beta/models/{model}:generateContent"

    native_headers: dict[str, str] = {"Content-Type": "application/json"}
    for k, v in (headers or {}).items():
        kl = k.lower()
        if kl == "authorization":
            token = str(v).strip()
            if token.lower().startswith("bearer "):
                token = token[7:].strip()
            if token:
                native_headers["x-goog-api-key"] = token
        elif kl != "content-type":
            native_headers[k] = v

    system_parts: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = []
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").lower()
        raw_content = msg.get("content")
        parts: list[dict[str, Any]] = []
        if isinstance(raw_content, str):
            if raw_content:
                parts.append({"text": raw_content})
        elif isinstance(raw_content, list):
            for item in raw_content:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "text":
                    txt = str(item.get("text") or "")
                    if txt:
                        parts.append({"text": txt})
                elif itype == "image_url":
                    uri = str((item.get("image_url") or {}).get("url") or "")
                    m = _DATA_URI_RE.match(uri)
                    if m:
                        parts.append({"inlineData": {"mimeType": m.group(1), "data": m.group(2)}})
                elif itype == "input_audio":
                    ia = item.get("input_audio") or {}
                    b64 = str(ia.get("data") or "")
                    fmt = str(ia.get("format") or "wav").lower()
                    if b64:
                        mime = "audio/wav" if fmt == "wav" else f"audio/{fmt}"
                        parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        if not parts:
            continue
        if role == "system":
            system_parts.extend(parts)
        else:
            g_role = "model" if role == "assistant" else "user"
            if contents and contents[-1]["role"] == g_role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": g_role, "parts": parts})

    gen_cfg: dict[str, Any] = {}
    if payload.get("temperature") is not None:
        gen_cfg["temperature"] = float(payload["temperature"])
    max_toks = payload.get("max_tokens")
    if max_toks is not None:
        # Gemini 3+/4+/robotics counts thought tokens inside maxOutputTokens; ensure enough headroom for JSON.
        gen_cfg["maxOutputTokens"] = max(int(max_toks), 2048) if any(s in model for s in ("gemini-3", "gemini-4", "gemini-robotics")) else int(max_toks)
    rf = payload.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_object":
        gen_cfg["responseMimeType"] = "application/json"

    eff = payload.get("reasoning_effort")
    if any(s in model for s in ("gemini-3", "gemini-4", "gemini-robotics")):
        lvl_map = {"none": "minimal", "minimal": "minimal", "low": "low", "medium": "medium", "high": "high"}
        lvl = lvl_map.get(str(eff or "minimal").strip().lower(), "minimal")
        gen_cfg["thinkingConfig"] = {"thinkingLevel": lvl}
    elif eff in ("none", "minimal") and "2.5" in model and "pro" not in model:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

    native_payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
    if system_parts:
        native_payload["systemInstruction"] = {"parts": system_parts}
    return native_url, native_headers, native_payload


def _gemini_to_openai_response(model: str, data: dict[str, Any]) -> dict[str, Any]:
    """Convert a native Gemini generateContent JSON response into OpenAI chat-completions shape."""
    text_parts: list[str] = []
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        cand = candidates[0] if isinstance(candidates[0], dict) else {}
        content = cand.get("content") if isinstance(cand.get("content"), dict) else {}
        for part in content.get("parts") or []:
            if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
    usage_meta = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    ptoks = int(usage_meta.get("promptTokenCount") or 0)
    ctoks = int(usage_meta.get("cachedContentTokenCount") or 0)
    otoks = int(usage_meta.get("candidatesTokenCount") or 0)
    return {
        "model": str(data.get("modelVersion") or model),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text_parts)}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": ptoks,
            "completion_tokens": otoks,
            "total_tokens": ptoks + otoks,
            "prompt_tokens_details": {"cached_tokens": ctoks},
        },
    }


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
                if _is_gemini_openai_url(url):
                    g_url, g_headers, g_payload = _openai_to_gemini_request(url, headers, payload)
                    resp = await http.post(g_url, headers=g_headers, json=g_payload, timeout=self.timeout_s)
                    # Some Gemini 3.7+/3.8 models reject thinkingLevel="minimal" with HTTP 400; retry once at "low".
                    tc = (g_payload.get("generationConfig") or {}).get("thinkingConfig")
                    if resp.status_code == 400 and isinstance(tc, dict) and tc.get("thinkingLevel") == "minimal":
                        err_low = resp.text.lower()
                        if "thinkinglevel" in err_low or "thinking" in err_low or "minimal" in err_low:
                            tc["thinkingLevel"] = "low"
                            resp = await http.post(g_url, headers=g_headers, json=g_payload, timeout=self.timeout_s)
                    stats["transport"] = "gemini_native"
                    if resp.is_error:
                        data = {}
                    else:
                        try:
                            raw_g = resp.json()
                        except (ValueError, json.JSONDecodeError) as exc:
                            raise ValueError("invalid_json_response") from exc
                        data = _gemini_to_openai_response(str(payload.get("model") or ""), raw_g)
                elif self.stream:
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
