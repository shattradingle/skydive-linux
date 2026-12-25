"""T0031 tests: Guarded idempotent recovery, mandatory ClickPacing irreversible gate, and Contract v3 receipts."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from skydive.agent import AgentConfig, SkydiveAgent
from skydive.ax_tree import AXTreeDiffer
from skydive.contracts import CONTRACT_V3_VERSION, make_job_receipt
from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import ClickPacing, InputGuard
from skydive.router import ActionContext, ActionRouter
from skydive.timing import FrameMeta, FrameSubmissionFence, monotonic_ms

V3_RECEIPT_KEYS = {
    "contract_version",
    "ok",
    "status",
    "verified",
    "route",
    "observation_in",
    "observation_out",
    "predicate",
    "planner_calls",
    "image_bytes",
    "elapsed_ms",
    "rolled_back",
}


class _EditableHarness:
    width = 1280
    height = 720

    class _Hypr:
        available = True

        def active_window(self) -> dict[str, Any]:
            return {"address": "0x77", "class": "formapp", "title": "Order Form"}

        def cursor_pos(self) -> tuple[int, int]:
            return (200, 200)

    def __init__(self) -> None:
        self.hypr = self._Hypr()
        self.field_value = "old"
        self.click_count = 0
        self.raise_after_click = False
        self.last_pos = (0, 0)

    async def move_abs(self, x: int, y: int) -> None:
        self.last_pos = (x, y)

    async def button(self, name: str, down: bool) -> None:
        if down and name == "left":
            self.click_count += 1
            if self.raise_after_click:
                raise TimeoutError("simulated_ipc_disconnect_after_dispatch")

    async def key(self, _c: int, _d: bool) -> None:
        pass

    async def modifiers(self, _m: int) -> None:
        pass


def _make_ax(h: _EditableHarness) -> AXTreeDiffer:
    ax = AXTreeDiffer()

    def _provider(*, app_filter=None, disable_diff=False):
        _ = app_filter
        nodes = [
            {
                "native_key": "entry/name",
                "role": "text",
                "name": "Customer",
                "value": h.field_value,
                "states": ["sensitive", "editable", "focused"],
                "bounds": (100, 100, 200, 30),
            },
            {
                "native_key": "btn/submit",
                "role": "push button",
                "name": "Submit Order",
                "states": ["sensitive"],
                "bounds": (100, 160, 120, 32),
            },
        ]
        return ax.ingest_nodes(nodes, disable_diff=disable_diff)

    ax.set_snapshot_provider(_provider)
    orig_read = ax.read_editable_value

    def _read_val(**_kw):
        from types import SimpleNamespace
        return SimpleNamespace(ok=True, status="ok", value=h.field_value, focused=True, editable=True, truncated=False, role="text", name="Customer", error="")

    def _set_val(value: str, **_kw):
        from types import SimpleNamespace
        h.field_value = value
        return SimpleNamespace(ok=True, status="ok", route="atspi_editable_text", error="")

    ax.read_editable_value = _read_val  # type: ignore[method-assign]
    ax.set_editable_text = _set_val  # type: ignore[method-assign]
    _ = orig_read
    return ax


@pytest.mark.asyncio
async def test_guarded_stale_set_value_recovers_once_and_irreversible_gates_through_click_pacing():
    """Positive: stale set_value recovers once to verified; irreversible=True invokes ClickPacing.reviewer & emits v3 receipt."""
    h = _EditableHarness()
    ax = _make_ax(h)
    fence = FrameSubmissionFence()
    reviewed_actions: list[dict[str, Any]] = []
    allow_flag = {"allow": True}

    async def reviewer(action: dict[str, Any]) -> bool:
        reviewed_actions.append(dict(action))
        return allow_flag["allow"]

    pacing = ClickPacing(mode="monitor", reviewer=reviewer)
    ex = DesktopExecutor(
        h,  # type: ignore[arg-type]
        fence=fence,
        guard=InputGuard(enabled=False),
        pacing=pacing,
        ax=ax,
        settings=ExecutorSettings(press_ms=0),
    )

    # 1. Advance fence so generation=1 is stale, then run set_value with refresh_fn -> auto-recovers ONCE!
    stale_gen = fence.generation
    fence.advance()
    fresh_gen = fence.generation
    now_ms = int(time.time() * 1000)

    refresh_calls = 0

    async def refresh_fn() -> dict[str, Any]:
        nonlocal refresh_calls
        refresh_calls += 1
        return {"frame_gen": fresh_gen, "frame_epoch_ms": now_ms, "observation_id": "obs_fresh_2"}

    r_set = await ex.execute_guarded(
        {"type": "set_value", "target": "Customer", "value": "Zahin"},
        frame_gen=stale_gen,
        frame_epoch_ms=now_ms,
        observation_in="obs_stale_1",
        refresh_fn=refresh_fn,
    )
    assert r_set["contract_version"] == CONTRACT_V3_VERSION
    assert V3_RECEIPT_KEYS.issubset(r_set.keys())
    assert r_set["ok"] is True
    assert r_set["status"] == "verified"
    assert r_set["verified"] is True
    assert r_set["retries"] == 1
    assert refresh_calls == 1
    assert r_set["observation_in"] == "obs_stale_1"
    assert r_set["observation_out"] == "obs_fresh_2"
    assert h.field_value == "Zahin"

    # 2. irreversible=True MUST invoke ClickPacing.reviewer even when pacing.mode == "monitor"
    r_ok = await ex.execute_guarded(
        {"type": "activate", "target": "Submit Order", "irreversible": True},
        observation_in="obs_fresh_2",
    )
    assert r_ok["contract_version"] == CONTRACT_V3_VERSION
    assert V3_RECEIPT_KEYS.issubset(r_ok.keys())
    assert r_ok["ok"] is True
    assert len(reviewed_actions) == 1
    assert h.click_count == 1

    # 3. When ClickPacing.reviewer rejects -> blocked with 0 extra clicks!
    allow_flag["allow"] = False
    r_rej = await ex.execute_guarded(
        {"type": "activate", "target": "Submit Order", "irreversible": True},
        observation_in="obs_fresh_2",
    )
    assert r_rej["ok"] is False
    assert r_rej["status"] == "blocked"
    assert r_rej["rolled_back"] is False
    assert len(reviewed_actions) == 2
    assert h.click_count == 1  # ZERO extra click!

    # 4. Uniform receipt fields across make_job_receipt, execute_batch, ActionRouter, and SkydiveAgent
    r_batch = await ex.execute_batch([{"type": "set_value", "target": "Customer", "value": "Alice"}])
    assert V3_RECEIPT_KEYS.issubset(r_batch.keys())
    assert r_batch["contract_version"] == "2"  # v2 backward-compat preserved!

    r_direct = make_job_receipt(ok=True, status="verified", route="browser_cdp", observation_in="o1", observation_out="o2")
    assert r_direct["contract_version"] == CONTRACT_V3_VERSION
    assert V3_RECEIPT_KEYS.issubset(r_direct.keys())

    router = ActionRouter([])
    r_router = await router.execute({"type": "activate", "target": "X"}, ActionContext())
    assert V3_RECEIPT_KEYS.issubset(r_router.keys())

    f1 = FrameMeta(1, 1, 1000, monotonic_ms(), 640, 360, 1280, 720, 1.0, 1.0, "h1", b"\xff\xd8\xff\xd9")
    ag = SkydiveAgent(config=AgentConfig(max_turns=2, settle_max_ms=0))
    ag.start = AsyncMock(return_value={"ok": True})  # type: ignore[method-assign]
    ag.close = AsyncMock()  # type: ignore[method-assign]
    ag.capture_frame = AsyncMock(return_value=f1)  # type: ignore[method-assign]
    ev = json.dumps({"choices": [{"delta": {"content": '{"type":"finish","reason":"done"}\n'}}]})
    http_c = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")))
    with patch("skydive.agent.httpx.AsyncClient", return_value=http_c):
        r_agent = await ag.run("check v3 receipt keys")
    assert V3_RECEIPT_KEYS.issubset(r_agent.keys())


@pytest.mark.asyncio
async def test_guarded_negative_interrupted_irreversible_submit_never_auto_retries():
    """Negative: timeout/disconnect right after irreversible submit dispatch -> 0 automatic retries, status=='unverified', rolled_back==False."""
    h = _EditableHarness()
    h.raise_after_click = True
    ax = _make_ax(h)
    fence = FrameSubmissionFence()

    async def approve(_action: dict[str, Any]) -> bool:
        return True

    ex = DesktopExecutor(
        h,  # type: ignore[arg-type]
        fence=fence,
        guard=InputGuard(enabled=False),
        pacing=ClickPacing(mode="review", reviewer=approve),
        ax=ax,
        settings=ExecutorSettings(press_ms=0),
    )

    refresh_calls = 0

    async def refresh_fn() -> dict[str, Any]:
        nonlocal refresh_calls
        refresh_calls += 1
        return {"frame_gen": fence.generation, "frame_epoch_ms": int(time.time() * 1000), "observation_id": "obs_2"}

    # Dispatch irreversible submit -> disconnects immediately after click!
    res = await ex.execute_guarded(
        {"type": "activate", "target": "Submit Order", "irreversible": True},
        observation_in="obs_1",
        refresh_fn=refresh_fn,
        max_idempotent_retries=3,
    )
    assert res["contract_version"] == CONTRACT_V3_VERSION
    assert res["ok"] is False
    assert res["status"] == "unverified"
    assert res["verified"] is False
    assert res["rolled_back"] is False
    assert res["retries"] == 0
    assert h.click_count == 1  # Dispatched ONCE, NEVER double-submitted!
    assert refresh_calls == 0  # Refresh/retry NEVER invoked for irreversible op!

    # Even on a stale frame BEFORE dispatch, irreversible op MUST NOT auto-retry!
    h.raise_after_click = False
    stale_gen = fence.generation
    fence.advance()
    res_stale = await ex.execute_guarded(
        {"type": "activate", "target": "Submit Order", "irreversible": True},
        frame_gen=stale_gen,
        frame_epoch_ms=int(time.time() * 1000),
        observation_in="obs_stale",
        refresh_fn=refresh_fn,
        max_idempotent_retries=3,
    )
    assert res_stale["ok"] is False
    assert res_stale["retries"] == 0
    assert res_stale["rolled_back"] is False
    assert h.click_count == 1  # Still 1 — ZERO auto-retry!
    assert refresh_calls == 0
