"""Tests for T0004: per-task redacted JSONL telemetry, isolated metrics, and canary secret redaction."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from skydive.agent import AgentConfig, SkydiveAgent
from skydive.ax_tree import ReadbackResult, SemanticActionResult
from skydive.executor import ExecutorSettings
from skydive.runtime import build_runtime
from skydive.telemetry import TaskTrace
from skydive.timing import FrameMeta, monotonic_ms


def _frame(fid: int = 1, size: int = 1234) -> FrameMeta:
    return FrameMeta(
        fid, 1, 1000 + fid * 10, monotonic_ms(), 1280, 720, 1920, 1080, 1.5, 0.8, f"h{fid}", b"\xff\xd8" + b"A" * (size - 2)
    )


@pytest.mark.asyncio
async def test_sequential_agent_runs_on_shared_runtime_have_isolated_metrics_and_valid_jsonl(tmp_path):
    rt = build_runtime(exec_settings=ExecutorSettings(press_ms=0, text_event_ms=0, clipboard_restore_delay_ms=0))
    rt.guard.enabled = False
    rt.client.capture = AsyncMock(return_value=_frame(1, size=2048))  # type: ignore[method-assign]
    rt.client.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    rt.client.close = AsyncMock()  # type: ignore[method-assign]
    rt.client.key = AsyncMock()  # type: ignore[method-assign]
    rt.client.modifiers = AsyncMock()  # type: ignore[method-assign]

    trace1 = tmp_path / "run1.jsonl"
    trace2 = tmp_path / "run2.jsonl"

    def make_transport(turn_count: int, prompt_tok: int, comp_tok: int):
        calls = {"n": 0}

        def respond(_req):
            calls["n"] += 1
            if calls["n"] < turn_count:
                content = '{"type":"sleep","ms":1}\n'
            else:
                content = '{"type":"finish","reason":"done"}\n'
            ev = json.dumps({
                "choices": [{"delta": {"content": content}}],
                "usage": {"prompt_tokens": prompt_tok, "completion_tokens": comp_tok},
            })
            return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")

        return httpx.MockTransport(respond)

    # Run 1: 2 turns
    a1 = SkydiveAgent(config=AgentConfig(max_turns=3, settle_max_ms=0), runtime=rt)
    a1.capture_frame = AsyncMock(side_effect=[_frame(1, size=2048), _frame(2, size=2048)])  # type: ignore[method-assign]
    with patch("skydive.agent.httpx.AsyncClient", return_value=httpx.AsyncClient(transport=make_transport(2, 100, 20))):
        r1 = await a1.run("goal 1", trace_path=str(trace1))

    # Run 2: 1 turn on the SAME shared runtime -> metrics must NOT carry over from Run 1!
    a2 = SkydiveAgent(config=AgentConfig(max_turns=3, settle_max_ms=0), runtime=rt)
    a2.capture_frame = AsyncMock(return_value=_frame(3, size=512))  # type: ignore[method-assign]
    with patch("skydive.agent.httpx.AsyncClient", return_value=httpx.AsyncClient(transport=make_transport(1, 50, 10))):
        r2 = await a2.run("goal 2", trace_path=str(trace2))

    assert r1["metrics"]["vlm_calls"] == 2
    assert r1["metrics"]["image_bytes"] == 4096
    assert r1["metrics"]["tokens"] == {"input": 200, "output": 40}

    assert r2["metrics"]["vlm_calls"] == 1
    assert r2["metrics"]["image_bytes"] == 512
    assert r2["metrics"]["tokens"] == {"input": 50, "output": 10}
    assert r1["metrics"]["task_id"] != r2["metrics"]["task_id"]

    # Valid JSONL lines on disk with zero raw base64 blobs
    for p in (trace1, trace2):
        lines = p.read_text(encoding="utf-8").splitlines()
        assert len(lines) >= 3
        for ln in lines:
            rec = json.loads(ln)
            assert "ts_utc" in rec and "task_id" in rec and "kind" in rec
            assert "data:image/" not in ln


@pytest.mark.asyncio
async def test_trace_redacts_canary_secrets_across_set_value_text_launch_and_api_key(tmp_path):
    trace_file = tmp_path / "canary.jsonl"
    tr = TaskTrace(goal="secret test", trace_path=trace_file)

    tr.record_action(
        {"type": "set_value", "target": "Token", "value": "CANARY_PW_991"},
        {"ok": True, "status": "verified", "route": "atspi_editable_text", "exec_ms": 2.1},
        turn=1,
    )
    tr.record_action(
        {"type": "text", "text": "CANARY_PW_991"},
        {"ok": True, "type": "text", "exec_ms": 1.0},
        turn=1,
    )
    tr.record_action(
        {"type": "launch", "command": "curl -H 'Authorization: Bearer sk-secret-42'"},
        {"ok": False, "status": "blocked", "error": "policy_denied"},
        turn=2,
    )
    tr.record_event("auth_debug", {"api_key": "sk-secret-42", "image_url": {"url": "data:image/jpeg;base64,AAAA"}})

    raw_jsonl = trace_file.read_text(encoding="utf-8")
    summary_json = json.dumps(tr.summary())
    for canary in ("CANARY_PW_991", "sk-secret-42", "data:image/jpeg;base64,AAAA"):
        assert canary not in raw_jsonl
        assert canary not in summary_json

    assert tr.summary()["routes"]["atspi_editable_text"] == 1
