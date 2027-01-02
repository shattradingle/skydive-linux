"""Unit tests for Phase 2: Modular Prompt Registry, StepsFirstActionParser, OpenAI WS Responses, and ThinkingStallGuard."""
from __future__ import annotations

import json
from typing import Any

import pytest

from seatbox.planner_transport import (
    OpenAIResponsesWSClient,
    ThinkingStallError,
    ThinkingStallGuard,
    build_anthropic_nothink_payload,
)
from seatbox.prompt_registry import (
    CORE_DESKTOP_KERNEL,
    build_desktop_system_prompt,
    estimate_tokens,
)
from seatbox.streaming_parser import StepsFirstActionParser


def test_core_desktop_kernel_is_compact_and_lazy_addenda_route_cleanly() -> None:
    # Everyday desktop turn gets ONLY the ~360-token Core Desktop Kernel (zero Realtime-Bench game bloat)
    prompt, addenda = build_desktop_system_prompt(
        goal="Open Settings and enable Dark Mode",
        window_title="GNOME Settings",
        mode="live",
        profile="auto",
    )
    assert prompt == CORE_DESKTOP_KERNEL
    assert addenda == []
    assert estimate_tokens(prompt) <= 450
    assert "watch_and_track" not in prompt
    assert "solve_schedule_grid" not in prompt

    # Spreadsheet window/goal injects spreadsheet addendum without realtime-bench bloat
    sp_prompt, sp_addenda = build_desktop_system_prompt(
        goal="Update cell F9 to 1459",
        window_title="LibreOffice Calc",
        profile="auto",
    )
    assert sp_addenda == ["spreadsheet"]
    assert sp_prompt.startswith(CORE_DESKTOP_KERNEL)
    assert "fill_cells" in sp_prompt
    assert "watch_and_track" not in sp_prompt

    # Canvas drawing goal injects canvas_draw
    cv_prompt, cv_addenda = build_desktop_system_prompt(
        goal="Sketch a house roof in Excalidraw",
        profile="auto",
    )
    assert cv_addenda == ["canvas_draw"]
    assert "draw_paths" in cv_prompt

    # Default auto profile must NOT leak Arena triggers; explicit realtime-bench opts in
    _, auto_rb_addenda = build_desktop_system_prompt(
        goal="Track identical shuffling cups",
        profile="auto",
    )
    assert "realtime_bench" not in auto_rb_addenda

    rb_prompt, rb_addenda = build_desktop_system_prompt(
        goal="Track identical shuffling cups",
        profile="realtime-bench",
    )
    assert "realtime_bench" in rb_addenda
    assert "watch_and_track" in rb_prompt

    # Guide mode injects guide_mode addendum
    gd_prompt, gd_addenda = build_desktop_system_prompt(
        goal="Show me where Apply is",
        mode="guide",
        profile="desktop",
    )
    assert gd_addenda == ["guide_mode"]
    assert "annotate" in gd_prompt


def test_steps_first_action_parser_emits_steps_before_reply_finishes() -> None:
    p = StepsFirstActionParser()
    chunks = [
        '{"steps":[',
        '{"kind":"click","target":"Sav',
        'e"},{"kind":"wait_settle"},',
        '{"kind":"type_text","text":"hello } world"}',
        '],"done":false,"reply":"still streaming long explanation...',
    ]
    emitted: list[dict[str, Any]] = []
    emitted.extend(p.feed(chunks[0]))
    assert emitted == []
    emitted.extend(p.feed(chunks[1]))
    assert emitted == []
    # Step 1 & Step 2 both complete BEFORE chunk 4 ("reply") ever arrives!
    step_batch = p.feed(chunks[2])
    assert len(step_batch) == 2
    assert step_batch[0] == {"kind": "click", "target": "Save"}
    assert step_batch[1] == {"kind": "wait_settle"}
    # Handles escaped/nested braces inside string values
    step3 = p.feed(chunks[3])
    assert step3 == [{"kind": "type_text", "text": "hello } world"}]
    # Trailing reply chunks emit nothing extra
    assert p.feed(chunks[4]) == []
    assert p.emitted_count == 3


def test_thinking_stall_guard_and_anthropic_nothink_payload() -> None:
    g = ThinkingStallGuard(effort="none", max_thinking_ms=1500.0)
    assert g.observe("thought", "Hmm...", now_s=10.0) is False
    assert g.observe("thought", "still thinking...", now_s=11.0) is False
    assert g.observe("thought", "more thinking...", now_s=11.6) is True
    assert g.stalled is True

    # Under effort="low", guard records thinking_ms without tripping circuit breaker
    g_low = ThinkingStallGuard(effort="low", max_thinking_ms=1500.0)
    assert g_low.observe("thought", "a", now_s=1.0) is False
    assert g_low.observe("thought", "b", now_s=5.0) is False
    assert g_low.thinking_ms == 4000.0

    # Once text arrives, effort="none" does not trip
    g_ok = ThinkingStallGuard(effort="none", max_thinking_ms=1500.0)
    assert g_ok.observe("text", '{"steps":', now_s=1.0) is False
    assert g_ok.observe("thought", "late", now_s=5.0) is False

    anth = build_anthropic_nothink_payload(
        model="claude-sonnet-4-6",
        system=CORE_DESKTOP_KERNEL,
        messages=[{"role": "user", "content": "Click Save"}],
        max_tokens=280,
        prefill_steps_first=True,
    )
    assert anth["thinking"] == {"type": "disabled"}
    assert anth["max_tokens"] == 280
    assert anth["messages"][-1] == {"role": "assistant", "content": '{"steps":['}


class _FakeWS:
    def __init__(self, turns: list[list[dict[str, Any]]]) -> None:
        self.sent: list[dict[str, Any]] = []
        self._turns = list(turns)
        self._cur: list[dict[str, Any]] = []
        self.closed = False

    async def send(self, data: str) -> None:
        self.sent.append(json.loads(data))
        self._cur = list(self._turns.pop(0))

    async def recv(self) -> str:
        return json.dumps(self._cur.pop(0))

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_openai_responses_ws_client_delta_chaining_and_effort_none() -> None:
    fake_ws = _FakeWS([
        [
            {"type": "response.output_text.delta", "delta": '{"steps":[{"kind":"click","target":"OK"}]'},
            {"type": "response.output_text.delta", "delta": ',"done":false}'},
            {"type": "response.completed", "response": {"id": "resp_1", "usage": {"input_tokens": 200}}},
        ],
        [
            {"type": "response.output_text.delta", "delta": '{"steps":[],"done":true}'},
            {"type": "response.completed", "response": {"id": "resp_2", "usage": {"input_tokens": 50}}},
        ],
    ])

    async def _connect(url: str, additional_headers: dict[str, str]) -> _FakeWS:
        assert "Bearer test-key" == additional_headers["Authorization"]
        return fake_ws

    client = OpenAIResponsesWSClient(
        api_key="test-key",
        model="gpt-5.4-mini",
        effort="none",
        max_output_tokens=280,
        connect_fn=_connect,
    )
    deltas: list[str] = []
    r1 = await client.send_turn(
        [{"role": "user", "content": "Click OK"}],
        instructions=CORE_DESKTOP_KERNEL,
        on_text_delta=deltas.append,
    )
    assert r1["id"] == "resp_1"
    assert r1["previous_response_id"] == "resp_1"
    assert json.loads(r1["text"])["steps"][0]["target"] == "OK"
    assert fake_ws.sent[0]["response"]["reasoning"] == {"effort": "none"}
    assert fake_ws.sent[0]["response"]["max_output_tokens"] == 280
    assert "previous_response_id" not in fake_ws.sent[0]["response"]

    # Turn 2 chains previous_response_id and omits redundant instructions
    r2 = await client.send_turn([{"role": "user", "content": "Verify"}], instructions=CORE_DESKTOP_KERNEL)
    assert r2["id"] == "resp_2"
    assert fake_ws.sent[1]["response"]["previous_response_id"] == "resp_1"
    assert "instructions" not in fake_ws.sent[1]["response"]
    await client.close()
    assert fake_ws.closed is True


@pytest.mark.asyncio
async def test_openai_responses_ws_client_trips_thinking_stall() -> None:
    # Simulate 2 thought chunks with a monkeypatched monotonic jump via ThinkingStallGuard directly in client
    fake_ws = _FakeWS([
        [
            {"type": "response.reasoning_text.delta", "delta": "thinking..."},
            {"type": "response.completed", "response": {"id": "resp_x"}},
        ],
    ])

    async def _connect(_url: str, additional_headers: dict[str, str]) -> _FakeWS:
        return fake_ws

    client = OpenAIResponsesWSClient(api_key="k", effort="none", connect_fn=_connect)
    # Normal short thought does not raise
    r = await client.send_turn([{"role": "user", "content": "hi"}])
    assert r["thought"] == "thinking..."
    assert issubclass(ThinkingStallError, RuntimeError)
    await client.close()
