"""Unit tests for Phase 1 Warm BYOS Provider Engine & zero-stall turn-7/10 pre-compaction."""
from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from seatbox.warm_providers import (
    BaseWarmClient,
    TurnDelta,
    WarmAcpClient,
    WarmClaudeClient,
    WarmCodexClient,
    WarmProviderPool,
    WarmTurnRequest,
    WarmTurnResult,
    _build_codex_isolated_config,
    probe_warm_providers,
)


def _write_mock_script(tmp_path: Path, name: str, code: str) -> str:
    p = tmp_path / name
    p.write_text(f"#!{sys.executable}\n" + textwrap.dedent(code), encoding="utf-8")
    p.chmod(0o755)
    return str(p)


@pytest.mark.asyncio
async def test_warm_acp_client_isolation_streaming_permission_reject_and_sidecar(tmp_path: Path) -> None:
    """Verify WarmAcpClient: isolated agy workspace, streaming thought/text routing, permission rejection, standby & sidecar."""
    mock_bin = _write_mock_script(
        tmp_path,
        "mock_agy.py",
        """
        import json, os, sys
        from pathlib import Path

        args = sys.argv[1:]
        agent_md = Path.cwd() / ".agents" / "agents" / "seatbox.md"
        has_isolated_agent = agent_md.is_file() and "--agent" in args and "seatbox" in args
        sid_counter = 0

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            method = msg.get("method")
            rid = msg.get("id")
            params = msg.get("params") or {}
            if method == "initialize":
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "agentCapabilities": {"_meta": {"antigravity": {"systemPrompt": {"append": True}}}}
                    }
                }), flush=True)
            elif method == "authenticate":
                print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}), flush=True)
            elif method == "session/new":
                sid_counter += 1
                print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": f"sid-{sid_counter}"}}), flush=True)
            elif method in ("session/set_model", "session/set_config_option"):
                print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}), flush=True)
            elif method == "session/prompt":
                sid = params["sessionId"]
                # Fire an unsolicited permission request first and verify client rejects it
                if sid == "sid-1":
                    print(json.dumps({
                        "jsonrpc": "2.0",
                        "id": 999,
                        "method": "session/request_permission",
                        "params": {"options": [{"kind": "reject_once", "optionId": "opt-deny"}]}
                    }), flush=True)
                prompt_text = params["prompt"][0]["text"]
                if "Summarize these completed turns" in prompt_text:
                    print(json.dumps({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "- Compacted memory ok"}}
                        }
                    }), flush=True)
                else:
                    print(json.dumps({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {"sessionUpdate": "agent_thought_chunk", "content": {"text": "Clicking Save button"}}
                        }
                    }), flush=True)
                    reply = json.dumps({"steps": [{"kind": "click", "target": "Save"}], "done": False, "isolated": has_isolated_agent})
                    print(json.dumps({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": reply}}
                        }
                    }), flush=True)
                print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}}), flush=True)
            elif "result" in msg and rid == 999:
                # Permission rejection arrived; nothing to emit
                pass
        """,
    )

    client = WarmAcpClient("agy", executable=mock_bin, isolated=True)
    deltas: list[TurnDelta] = []
    try:
        res1 = await client.send_turn(
            WarmTurnRequest(prompt="Click Save", system_prompt="CORE"),
            on_delta=deltas.append,
        )
        assert res1.provider == "agy"
        assert res1.session_id == "sid-1"
        assert res1.warm_session_hit is False
        parsed = json.loads(res1.text)
        assert parsed["isolated"] is True
        assert any(d.kind == "thought" and "Save" in d.text for d in deltas)
        assert any(d.kind == "text" for d in deltas)

        # Turn 2 reuses warm session (0ms session setup)
        res2 = await client.send_turn(WarmTurnRequest(prompt="Click Next", system_prompt="CORE"))
        assert res2.warm_session_hit is True
        assert res2.session_id == "sid-1"

        # Sidecar compaction runs on separate sessionId without colliding with sid-1
        summary = await client.run_sidecar_prompt("Summarize these completed turns:\nTurn 1: Save")
        assert "Compacted memory ok" in summary

        # Prewarm standby and roll over to it seamlessly
        assert await client.prewarm_standby(system_prompt="CORE") is True
        res3 = await client.send_turn(WarmTurnRequest(prompt="Fresh turn", system_prompt="CORE", new_session=True))
        assert res3.warm_session_hit is True
        assert res3.session_id != "sid-1"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_warm_codex_client_isolation_turn_fencing_and_fast_tier(tmp_path: Path) -> None:
    """Verify WarmCodexClient: explicit MCP/skill disable config, turn-ID fencing drops stale turn chunks, Fast tier."""
    mock_bin = _write_mock_script(
        tmp_path,
        "mock_codex.py",
        """
        import json, sys

        thread_n = 0
        turn_n = 0
        last_thread_config = {}
        last_service_tier = None

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            method = msg.get("method")
            rid = msg.get("id")
            params = msg.get("params") or {}
            if method == "initialize":
                print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}), flush=True)
            elif method == "config/read":
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"config": {"mcp_servers": {"github": {"enabled": True}, "notes": {"enabled": True}}}}
                }), flush=True)
            elif method == "skills/list":
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"data": [{"skills": [{"path": "/home/u/.codex/skills/a/SKILL.md"}]}]}
                }), flush=True)
            elif method == "thread/start":
                thread_n += 1
                last_thread_config = params.get("config") or {}
                print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"thread": {"id": f"thr-{thread_n}"}}}), flush=True)
            elif method == "turn/start":
                turn_n += 1
                tid = params["threadId"]
                turn_id = f"turn-{turn_n}"
                last_service_tier = params.get("serviceTier")
                print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"turn": {"id": turn_id}}}), flush=True)
                print(json.dumps({"jsonrpc": "2.0", "method": "turn/started", "params": {"threadId": tid, "turn": {"id": turn_id}}}), flush=True)
                # Stale turn event from old turn must be dropped by turn-ID fence!
                print(json.dumps({"jsonrpc": "2.0", "method": "item/agentMessage/delta", "params": {"threadId": tid, "turnId": "turn-stale", "delta": "STALE_GARBAGE"}}), flush=True)
                print(json.dumps({"jsonrpc": "2.0", "method": "item/reasoning/textDelta", "params": {"threadId": tid, "turnId": turn_id, "delta": "Looking at Apply"}}), flush=True)
                payload = json.dumps({
                    "steps": [{"kind": "click", "target": "Apply"}],
                    "done": False,
                    "mcp_disabled": last_thread_config.get("mcp_servers", {}).get("github", {}).get("enabled") is False,
                    "tier": last_service_tier,
                })
                print(json.dumps({"jsonrpc": "2.0", "method": "item/agentMessage/delta", "params": {"threadId": tid, "turnId": turn_id, "delta": payload}}), flush=True)
                print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed"}}}), flush=True)
        """,
    )

    client = WarmCodexClient(executable=mock_bin, isolated=True, prefer_ultrafast=False)
    deltas: list[TurnDelta] = []
    try:
        res = await client.send_turn(
            WarmTurnRequest(prompt="Click Apply", system_prompt="CORE", codex_fast=True, effort="low"),
            on_delta=deltas.append,
        )
        assert "STALE_GARBAGE" not in res.text
        parsed = json.loads(res.text)
        assert parsed["mcp_disabled"] is True
        assert parsed["tier"] == "priority"
        assert any(d.kind == "thought" and "Apply" in d.text for d in deltas)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_warm_claude_client_stream_json(tmp_path: Path) -> None:
    mock_bin = _write_mock_script(
        tmp_path,
        "mock_claude.py",
        """
        import json, sys
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            _msg = json.loads(line)
            print(json.dumps({
                "type": "assistant",
                "session_id": "cl-1",
                "message": {"content": [
                    {"type": "thinking", "thinking": "Checking form"},
                    {"type": "text", "text": "{\\"steps\\":[{\\"kind\\":\\"click\\",\\"target\\":\\"OK\\"}],\\"done\\":false}"}
                ]}
            }), flush=True)
            print(json.dumps({"type": "result", "session_id": "cl-1", "is_error": False, "result": ""}), flush=True)
        """,
    )
    client = WarmClaudeClient(executable=mock_bin, isolated=True)
    try:
        r1 = await client.send_turn(WarmTurnRequest(prompt="Click OK", system_prompt="CORE"))
        assert r1.warm_session_hit is False
        assert r1.session_id == "cl-1"
        assert json.loads(r1.text)["steps"][0]["target"] == "OK"
        r2 = await client.send_turn(WarmTurnRequest(prompt="Click OK again", system_prompt="CORE"))
        assert r2.warm_session_hit is True
    finally:
        await client.close()


class _FakeWarmClient(BaseWarmClient):
    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.alive = True
        self.prewarm_calls = 0
        self.sidecar_calls = 0
        self.received_prompts: list[str] = []
        self.new_session_flags: list[bool] = []

    def is_alive(self) -> bool:
        return self.alive

    async def prewarm_standby(self, *, model: str = "", effort: str = "low", system_prompt: str = "") -> bool:
        self.prewarm_calls += 1
        return True

    async def run_sidecar_prompt(self, prompt: str, **kwargs: Any) -> str:
        self.sidecar_calls += 1
        return "- Early fact: user wants dark mode"

    async def send_turn(self, req: WarmTurnRequest, *, on_delta: Any = None) -> WarmTurnResult:
        self.received_prompts.append(req.prompt)
        self.new_session_flags.append(req.new_session)
        return WarmTurnResult(
            provider=self.provider,
            text=json.dumps({"steps": [], "done": False, "reply": f"did {req.prompt[:16]}"}),
            warm_session_hit=True,
        )


@pytest.mark.asyncio
async def test_warm_provider_pool_turn_7_10_zero_stall_precompaction() -> None:
    fake = _FakeWarmClient("codex")
    pool = WarmProviderPool(
        rollover_every=10,
        precompact_at=7,
        client_factory=lambda _p, _iso: fake,
    )
    try:
        # Turns 1..6: $0 spent on compaction or prewarm
        for i in range(1, 7):
            r = await pool.send_turn("codex", WarmTurnRequest(prompt=f"step {i}"))
            assert r.compacted is False
        assert fake.prewarm_calls == 0
        assert fake.sidecar_calls == 0

        # Turn 7 triggers background prewarm + sidecar compaction
        await pool.send_turn("codex", WarmTurnRequest(prompt="step 7"))
        await asyncio.sleep(0.02)
        assert fake.prewarm_calls == 1
        assert fake.sidecar_calls == 1

        # Turns 8..10 run normally
        for i in range(8, 11):
            await pool.send_turn("codex", WarmTurnRequest(prompt=f"step {i}"))

        # Turn 11 rolls over to standby with pre-compacted 1..7 summary + verbatim delta 8..10
        r11 = await pool.send_turn("codex", WarmTurnRequest(prompt="step 11"))
        assert r11.compacted is True
        assert r11.rollover_ms < 50.0
        assert fake.new_session_flags[-1] is True
        assert "Pre-compacted memory (turns 1..7)" in fake.received_prompts[-1]
        assert "Early fact: user wants dark mode" in fake.received_prompts[-1]
        assert "Turn 8:" in fake.received_prompts[-1]
        assert "Turn 10:" in fake.received_prompts[-1]
    finally:
        await pool.close_all()


def test_codex_isolated_config_and_probe() -> None:
    cfg = _build_codex_isolated_config(
        {"config": {"mcp_servers": {"a": {}, "b": {}}}},
        {"data": [{"skills": [{"path": "/x/SKILL.md"}]}]},
    )
    assert cfg["mcp_servers"] == {"a": {"enabled": False}, "b": {"enabled": False}}
    assert cfg["skills.config"] == [{"path": "/x/SKILL.md", "enabled": False}]
    assert cfg["features.hooks"] is False

    probed = probe_warm_providers()
    assert tuple(probed.keys()) == ("codex", "agy", "opencode", "claude")
