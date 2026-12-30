"""tests: HierarchicalPlanner + bounded visual-motor micro-loop split in SeatboxAgent."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from seatbox.agent import AgentConfig, SeatboxAgent
from seatbox.procedures import Procedure, ProcedureStep, ProcedureStore
from seatbox.router import ActionContext, ActionRouter
from seatbox.timing import FrameMeta, monotonic_ms


class _StatefulSemanticAdapter:
    """Deterministic semantic adapter simulating a form app that can experience UI drift."""

    name = "atspi_direct"

    def __init__(self) -> None:
        self.fields: dict[str, str] = {"Customer": ""}
        self.submit_label: str = "Submit"
        self.submitted: list[dict[str, str]] = []
        self.calls: list[dict[str, Any]] = []

    def supports(self, intent: dict[str, Any], _ctx: ActionContext) -> bool:
        return str(intent.get("type") or "").lower() in ("set_value", "activate", "ensure_checked")

    async def execute(self, intent: dict[str, Any], _ctx: ActionContext) -> dict[str, Any]:
        self.calls.append(dict(intent))
        kind = str(intent.get("type") or "").lower()
        target = str(intent.get("target") or intent.get("name") or "")
        if kind == "set_value":
            if target not in self.fields:
                return {"ok": False, "status": "absent", "error": f"field_absent:{target}"}
            val = str(intent.get("value") or "")
            self.fields[target] = val
            return {"ok": True, "status": "verified", "evidence": {"target": target, "value": val}}
        if kind == "activate":
            if target == self.submit_label:
                self.submitted.append(dict(self.fields))
                return {"ok": True, "status": "verified", "evidence": {"activated": target}}
            if intent.get("irreversible"):
                return {
                    "ok": False,
                    "status": "failed",
                    "irreversible": True,
                    "error": f"irreversible_action_failed:{target}",
                }
            return {"ok": False, "status": "absent", "error": f"button_absent:{target}"}
        return {"ok": False, "status": "unsupported", "error": f"unsupported:{kind}"}


def _make_dummy_frame(fid: int, h: str) -> FrameMeta:
    return FrameMeta(
        frame_id=fid,
        generation=1,
        capture_epoch_ms=1000 + fid * 10,
        capture_mono_ms=monotonic_ms(),
        width=640,
        height=360,
        src_width=1280,
        src_height=720,
        cap_ms=1.0,
        enc_ms=1.0,
        frame_hash=h,
        jpeg_bytes=b"\xff\xd8\xff\xe0MOCKJPEG\xff\xd9",
    )


def _sse_response(ndjson: str) -> httpx.Response:
    ev = json.dumps({"choices": [{"delta": {"content": ndjson}}]})
    return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")


@pytest.mark.asyncio
async def test_hierarchical_3run_compile_replay_and_drift_recovery(tmp_path: Path):
    """Run 1 verifies + compiles -> Run 2 replays at 0 VLM calls -> Run 3 drift replans in <=2 turns -> Run 4 0 VLM."""
    store = ProcedureStore(tmp_path / "procedures.json")
    adapter = _StatefulSemanticAdapter()
    router = ActionRouter([adapter])

    vlm_calls = 0

    def mock_vlm(req: httpx.Request) -> httpx.Response:
        nonlocal vlm_calls
        vlm_calls += 1
        body = json.loads(req.content.decode("utf-8"))
        user_text = ""
        for m in body.get("messages", []):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, list):
                    user_text = " ".join(p.get("text", "") for p in c if p.get("type") == "text")
                elif isinstance(c, str):
                    user_text = c
        # On Run 1: fill Customer='Alice' and click Submit
        if "drift" not in user_text.lower():
            return _sse_response(
                '{"type":"set_value","target":"Customer","value":"Alice"}\n'
                '{"type":"activate","target":"Submit"}\n'
                '{"type":"finish","reason":"submitted"}\n'
            )
        # On Run 3 (after button renamed to "Confirm Order"): recover in 1 turn!
        return _sse_response(
            '{"type":"set_value","target":"Customer","value":"Charlie"}\n'
            '{"type":"activate","target":"Confirm Order"}\n'
            '{"type":"finish","reason":"recovered_drift"}\n'
        )

    def make_agent() -> SeatboxAgent:
        ag = SeatboxAgent(
            config=AgentConfig(max_turns=10, micro_max_turns=6, settle_max_ms=0, stall_limit=3, max_replans=1),
            procedure_store=store,
            router=router,
        )
        ag.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
        ag.close = AsyncMock()  # type: ignore[method-assign]
        fid = 0

        async def _cap(high_res: bool = False) -> FrameMeta:
            nonlocal fid
            fid += 1
            return _make_dummy_frame(fid, f"h-{fid}")

        ag.capture_frame = _cap  # type: ignore[method-assign]
        return ag

    # --- RUN 1: Cold run via micro-loop + ActionRouter -> verifies & auto-compiles ---
    client1 = httpx.AsyncClient(transport=httpx.MockTransport(mock_vlm))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client1):
        r1 = await make_agent().run(
            "Submit customer ticket",
            procedure_name="submit_ticket",
            params={"customer": "Alice"},
            param_map={"Customer": "customer"},
            auto_compile=True,
            app_class="ticket_app",
            app_version="1.0",
        )
    assert r1["ok"] is True and r1["verified"] is True
    assert r1["route"] == "visual_micro_loop"
    assert r1["compiled_procedure"] == "submit_ticket"
    assert vlm_calls == 1
    assert adapter.submitted[-1]["Customer"] == "Alice"
    # Canary check: literal 'Alice' must NEVER appear in saved procedures.json!
    raw_store = (tmp_path / "procedures.json").read_text(encoding="utf-8")
    assert "Alice" not in raw_store

    # --- RUN 2: Compiled procedure replay with new parameter 'Bob' -> 0 VLM calls! ---
    vlm_before_r2 = vlm_calls
    client2 = httpx.AsyncClient(transport=httpx.MockTransport(mock_vlm))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client2):
        r2 = await make_agent().run(
            "Submit customer ticket",
            procedure_name="submit_ticket",
            params={"customer": "Bob"},
            app_class="ticket_app",
            app_version="1.0",
        )
    assert r2["ok"] is True and r2["verified"] is True
    assert r2["route"] == "procedure"
    assert r2["planner_calls"] == 0
    assert r2["metrics"]["vlm_calls"] == 0
    assert vlm_calls == vlm_before_r2  # ZERO VLM calls!
    assert adapter.submitted[-1]["Customer"] == "Bob"

    # --- RUN 3: UI Drift (button renamed 'Submit' -> 'Confirm Order') -> automatic replan in <=2 turns ---
    adapter.submit_label = "Confirm Order"
    vlm_before_r3 = vlm_calls
    client3 = httpx.AsyncClient(transport=httpx.MockTransport(mock_vlm))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client3):
        r3 = await make_agent().run(
            "Submit customer ticket",
            procedure_name="submit_ticket",
            params={"customer": "Charlie"},
            param_map={"Customer": "customer"},
            auto_compile=True,
            app_class="ticket_app",
            app_version="1.0",
        )
    assert r3["ok"] is True and r3["verified"] is True
    assert r3["drift_recovered"] is True
    assert r3["replan_count"] == 1
    assert r3["micro_turns"] <= 2
    assert vlm_calls - vlm_before_r3 <= 2
    assert r3["compiled_procedure"] == "submit_ticket"
    assert adapter.submitted[-1]["Customer"] == "Charlie"

    # --- RUN 4: Updated compiled procedure replays 'Confirm Order' at 0 VLM calls! ---
    vlm_before_r4 = vlm_calls
    r4 = await make_agent().run(
        "Submit customer ticket",
        procedure_name="submit_ticket",
        params={"customer": "Dana"},
        app_class="ticket_app",
        app_version="1.0",
    )
    assert r4["ok"] is True and r4["verified"] is True
    assert r4["route"] == "procedure"
    assert r4["planner_calls"] == 0
    assert vlm_calls == vlm_before_r4
    assert adapter.submitted[-1]["Customer"] == "Dana"


@pytest.mark.asyncio
async def test_hierarchical_intents_route_semantically_at_zero_vlm(tmp_path: Path):
    """Structured outcome intents dispatch through ActionRouter with 0 VLM calls and compile cleanly."""
    store = ProcedureStore(tmp_path / "proc_intents.json")
    adapter = _StatefulSemanticAdapter()
    router = ActionRouter([adapter])

    ag = SeatboxAgent(
        config=AgentConfig(max_turns=10, micro_max_turns=6, settle_max_ms=0),
        procedure_store=store,
        router=router,
    )
    ag.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    ag.close = AsyncMock()  # type: ignore[method-assign]

    res = await ag.run(
        "Quick semantic form",
        procedure_name="quick_form",
        intents=[
            {"type": "set_value", "target": "Customer", "value": "Eve"},
            {"type": "activate", "target": "Submit"},
        ],
        param_map={"Customer": "customer"},
        auto_compile=True,
        app_class="ticket_app",
        app_version="1.0",
    )
    assert res["ok"] is True and res["verified"] is True
    assert res["route"] == "semantic_router"
    assert res["planner_calls"] == 0
    assert res["metrics"]["vlm_calls"] == 0
    assert res["compiled_procedure"] == "quick_form"
    assert adapter.submitted[-1]["Customer"] == "Eve"


@pytest.mark.asyncio
async def test_hierarchical_negative_drift_replans_but_irreversible_never_retries_and_stall_bounds(tmp_path: Path):
    """Negative: recoverable drift replans (replan_count==1); irreversible NEVER retries (replan_count==0); stall bounds."""
    store = ProcedureStore(tmp_path / "proc_neg.json")
    adapter = _StatefulSemanticAdapter()
    router = ActionRouter([adapter])

    # 1. Irreversible procedure step failure -> MUST NOT replan or invoke VLM!
    irrev_proc = Procedure(
        name="danger_delete",
        app_class="admin",
        app_version="1.0",
        steps=[
            ProcedureStep(action_type="activate", target="Delete All", extra={"irreversible": True}),
        ],
    )
    store.save(irrev_proc)

    vlm_called = 0

    def fail_if_called(_req: httpx.Request) -> httpx.Response:
        nonlocal vlm_called
        vlm_called += 1
        return _sse_response('{"type":"finish","reason":"should_not_run"}\n')

    ag1 = SeatboxAgent(
        config=AgentConfig(max_turns=10, micro_max_turns=4, settle_max_ms=0, max_replans=1),
        procedure_store=store,
        router=router,
    )
    ag1.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    ag1.close = AsyncMock()  # type: ignore[method-assign]
    ag1.capture_frame = AsyncMock(return_value=_make_dummy_frame(1, "h1"))  # type: ignore[method-assign]

    client1 = httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client1):
        res_irrev = await ag1.run("Delete DB", procedure_name="danger_delete", app_class="admin", app_version="1.0")
    assert res_irrev["ok"] is False
    assert res_irrev["replan_count"] == 0
    assert vlm_called == 0  # NEVER retried or escalated to VLM!

    # 2. Irreversible semantic intent failure -> MUST NOT replan (replan_count==0, vlm_calls==0)
    res_intent_irrev = await ag1.run(
        "Delete DB intent",
        intents=[{"type": "activate", "target": "Delete All", "irreversible": True}],
    )
    assert res_intent_irrev["ok"] is False
    assert res_intent_irrev["replan_count"] == 0
    assert vlm_called == 0

    # 3. Stalled micro-loop terminates cleanly within micro_max_turns / stall_limit
    stall_calls = 0

    def respond_stall(_req: httpx.Request) -> httpx.Response:
        nonlocal stall_calls
        stall_calls += 1
        return _sse_response('{"type":"sleep","ms":1}\n')

    same_frame = _make_dummy_frame(1, "static_hash")
    ag2 = SeatboxAgent(
        config=AgentConfig(max_turns=20, micro_max_turns=6, settle_max_ms=0, stall_limit=3, max_replans=1),
        procedure_store=store,
        router=router,
    )
    ag2.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    ag2.close = AsyncMock()  # type: ignore[method-assign]
    ag2.capture_frame = AsyncMock(return_value=same_frame)  # type: ignore[method-assign]

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(respond_stall))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client2):
        res_stall = await ag2.run("Unfamiliar stalled UI")
    assert res_stall["ok"] is False
    assert res_stall["status"] == "blocked"
    assert "stall" in res_stall["reason"]
    assert res_stall["micro_turns"] <= 4  # Bounded well below max_turns=20!
    assert stall_calls <= 4

    # 4. Rollback toggle: enable_hierarchy=False bypasses ProcedureStore cleanly
    ok_proc = Procedure(
        name="simple_ok",
        app_class="ticket_app",
        app_version="1.0",
        steps=[ProcedureStep(action_type="activate", target="Submit")],
    )
    store.save(ok_proc)
    ag3 = SeatboxAgent(
        config=AgentConfig(enable_hierarchy=False, max_turns=2, settle_max_ms=0),
        procedure_store=store,
        router=router,
    )
    ag3.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    ag3.close = AsyncMock()  # type: ignore[method-assign]
    ag3.capture_frame = AsyncMock(return_value=same_frame)  # type: ignore[method-assign]
    bypass_calls = 0

    def respond_finish(_req: httpx.Request) -> httpx.Response:
        nonlocal bypass_calls
        bypass_calls += 1
        return _sse_response('{"type":"finish","reason":"direct_vlm"}\n')

    client3 = httpx.AsyncClient(transport=httpx.MockTransport(respond_finish))
    with patch("seatbox.agent.httpx.AsyncClient", return_value=client3):
        res_bypass = await ag3.run("Direct VLM", procedure_name="simple_ok")
    assert res_bypass["ok"] is True
    assert bypass_calls == 1
    assert "procedure" not in res_bypass


@pytest.mark.asyncio
async def test_agent_mixed_receipts_do_not_compile_and_cdp_is_scoped(tmp_path):
    from seatbox.planner import is_irreversible_command

    assert is_irreversible_command({"type": "terminal_run", "command": "example"})
    store = ProcedureStore(tmp_path / "procedures.json")
    ag = SeatboxAgent(procedure_store=store, cdp_url="http://127.0.0.1:9988")
    ag.start = AsyncMock()
    ag.close = AsyncMock()
    ag.executor.cdp_url = "http://127.0.0.1:9977"

    async def dispatch(cmd):
        assert ag.executor.browser_url == "http://127.0.0.1:9999"
        return {"ok": True, "status": "verified" if cmd["type"] == "read_value" else "executed_unverified"}

    ag.executor.execute = dispatch
    result = await ag.run(
        "Mixed", procedure_name="mixed", auto_compile=True, cdp_url="http://127.0.0.1:9999",
        intents=[{"type": "read_value", "target": "Label"}, {"type": "click", "x": 1, "y": 1}],
    )
    assert result["ok"] and not result["verified"] and not result.get("compiled_procedure")
    assert ag.executor.browser_url == "http://127.0.0.1:9977"
    assert not store.get("mixed")
    ag.close.assert_awaited_once()
    ag.start.reset_mock()
    with pytest.raises(OSError):
        await ag.run("Unwritable trace", trace_path=str(tmp_path))
    ag.start.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("procedure", [False, True])
@pytest.mark.parametrize("strict", [False, True])
async def test_dispatch_verification_policy_is_consistent(tmp_path, procedure, strict):
    store = ProcedureStore(tmp_path / "procs.json")
    if procedure:
        store.save(Procedure("submit", "demo", "1", [ProcedureStep("activate", "Submit")]))
    agent = SeatboxAgent(config=AgentConfig(require_verified=strict), procedure_store=store)
    agent.start, agent.close = AsyncMock(), AsyncMock()
    agent.executor.execute = AsyncMock(return_value={"ok": True, "status": "completed_unverified"})
    agent._run_visual_loop = AsyncMock(side_effect=AssertionError("must not repeat a dispatch"))
    result = await agent.run("submit", intents=[{"type": "activate", "target": "Submit"}])
    assert result["route"] == ("procedure" if procedure else "semantic_router")
    assert result["ok"] == result["finished"] == (not strict)
    assert not result["verified"]
    assert result["status"] == ("unverified" if strict else "executed_unverified")
    agent.executor.execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("procedure", [False, True])
@pytest.mark.parametrize("failure,budget,prefix", [
    ("protected", 1, False), ("ambiguous", 1, False), ("failed", 1, False),
    ("blocked", 1, False), ("unverified", 1, False), ("timed_out", 1, False),
    ("absent", 0, False), ("absent", 1, True),
])
async def test_unsafe_replan_never_starts_visual_loop(tmp_path, procedure, failure, budget, prefix):
    store = ProcedureStore(tmp_path / "procs.json")
    steps = [ProcedureStep("activate", "Save")]
    if prefix:
        steps.insert(0, ProcedureStep("activate", "Confirm", extra={"irreversible": True}))
    if procedure:
        store.save(Procedure("save", "demo", "1", steps))
    intents = [{"type": step.action_type, "target": step.target, **step.extra} for step in steps]
    agent = SeatboxAgent(config=AgentConfig(max_replans=budget), procedure_store=store)
    agent.start, agent.close = AsyncMock(), AsyncMock()
    agent._run_visual_loop = AsyncMock(side_effect=AssertionError("unsafe replan"))
    replies = [{"ok": True, "status": "verified"}] if prefix else []
    agent.executor.execute = AsyncMock(side_effect=[*replies, {"ok": False, "status": failure}])
    result = await agent.run("save", intents=intents)
    assert not result["ok"] and result["status"] == failure and result["replan_count"] == 0
    assert agent.executor.execute.await_count == len(steps)


@pytest.mark.asyncio
@pytest.mark.parametrize("procedure", [False, True])
async def test_irreversible_action_reviewed_once_before_adapter_dispatch(tmp_path, procedure):
    from seatbox.input_guard import ClickPacing

    store = ProcedureStore(tmp_path / "procs.json")
    if procedure:
        store.save(Procedure("submit", "demo", "1", [ProcedureStep("activate", "Submit", extra={"irreversible": True})]))
    reviewer = AsyncMock(return_value=False)
    adapter = _StatefulSemanticAdapter()
    agent = SeatboxAgent(procedure_store=store, router=ActionRouter([adapter]), pacing=ClickPacing(reviewer=reviewer))
    agent.start, agent.close = AsyncMock(), AsyncMock()
    agent._run_visual_loop = AsyncMock(side_effect=AssertionError("rejected"))
    result = await agent.run("submit", intents=[{"type": "activate", "target": "Submit", "irreversible": True}])
    assert result["status"] == "blocked" and not result["ok"]
    reviewer.assert_awaited_once()
    assert not adapter.calls


@pytest.mark.asyncio
async def test_guarded_statusless_action_is_not_verified():
    executor = SeatboxAgent().executor
    executor.execute = AsyncMock(return_value={"ok": True})
    result = await executor.execute_guarded({"type": "press", "key": "Tab"})
    assert result["status"] == "executed_unverified" and result["ok"] and not result["verified"]
