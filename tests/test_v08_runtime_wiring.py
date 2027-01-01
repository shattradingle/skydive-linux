"""Tests for v0.8 runtime wiring: AppMemoryStore, SessionStore, 75% token rollover, ProfileStore, confirm_ui."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from seatbox.app_memory import AppMemoryStore
from seatbox.chunk_planner import ChunkPlanner
from seatbox.confirm_ui import register_approval_handler
from seatbox.provider_profiles import ProfileStore, ProviderProfile
from seatbox.safety_guard import ActionSafetyGuard, SafetyVerdict
from seatbox.session_store import SessionStore
from seatbox.warm_providers import BaseWarmClient, WarmProviderPool, WarmTurnRequest, WarmTurnResult


class _FakeWarmClient(BaseWarmClient):
    def __init__(self, provider: str, *, used_tokens: int = 0, window_tokens: int = 0) -> None:
        self.provider = provider
        self.used_tokens = used_tokens
        self.window_tokens = window_tokens
        self.requests: list[WarmTurnRequest] = []
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    async def prewarm_standby(self, *, model: str = "", effort: str = "low", system_prompt: str = "") -> bool:
        return True

    async def run_sidecar_prompt(self, prompt: str, *, system_prompt: str = "", model: str = "", effort: str = "low", timeout_s: float = 20.0) -> str:
        return "Summary of earlier turns"

    async def send_turn(self, req: WarmTurnRequest, *, on_delta=None) -> WarmTurnResult:
        self.requests.append(req)
        return WarmTurnResult(
            provider=self.provider,
            text=f'{{"done": true, "reply": "ok-{self.provider}", "steps": []}}',
            warm_session_hit=not req.new_session,
            context_used_tokens=self.used_tokens,
            context_window_tokens=self.window_tokens,
        )

    async def cancel_active_turn(self) -> None:
        return None

    async def close(self) -> None:
        self.alive = False


def test_app_memory_export_markdown(tmp_path: Path) -> None:
    store = AppMemoryStore(tmp_path / "mem.sqlite3")
    store.put_verified(app_class="firefox", kind="shortcut", key="new tab", value="ctrl+t")
    res = store.export_markdown(tmp_path / "md")
    mem_md = Path(res["memory_md"]).read_text(encoding="utf-8")
    assert "## firefox" in mem_md
    assert "ctrl+t" in mem_md
    assert Path(res["scratchpad_md"]).is_file()
    assert int(res["count"]) == 1


@pytest.mark.asyncio
async def test_warm_pool_token_rollover_at_75_percent(tmp_path: Path) -> None:
    fake = _FakeWarmClient("codex", used_tokens=8000, window_tokens=10000)
    sessions = SessionStore(tmp_path / "sessions.sqlite3")
    rec = sessions.create_session(title="test rollover", provider="codex")
    pool = WarmProviderPool(
        client_factory=lambda _p, _iso: fake,
        session_store=sessions,
        rollover_every=20,
        precompact_at=15,
        context_rollover_ratio=0.75,
    )
    r1 = await pool.send_turn("codex", WarmTurnRequest(prompt="turn 1", new_session=True), session_id=rec.session_id)
    assert r1.context_ratio == pytest.approx(0.8)
    assert pool.context_status("codex")["context_ratio"] == pytest.approx(0.8)

    r2 = await pool.send_turn("codex", WarmTurnRequest(prompt="turn 2", new_session=False), session_id=rec.session_id)
    assert fake.requests[1].new_session is True
    assert "turn 1" in fake.requests[1].prompt or "Recent delta turns" in fake.requests[1].prompt
    assert r2.rollover_ms >= 0.0


@pytest.mark.asyncio
async def test_chunk_planner_injects_app_memory_and_respects_ephemeral(tmp_path: Path) -> None:
    mem = AppMemoryStore(tmp_path / "mem.sqlite3")
    mem.put_verified(app_class="firefox", kind="shortcut", key="focus url bar", value="ctrl+l")
    fake_client = SimpleNamespace(
        width=1280,
        height=720,
        hypr=SimpleNamespace(available=False),
    )
    planner = ChunkPlanner(fake_client, app_memory=mem, ephemeral=False)
    block = planner._render_app_memory_block("focus url bar", digest="window: firefox")
    assert "ctrl+l" in block
    assert len(block) <= 850

    eph_planner = ChunkPlanner(fake_client, app_memory=mem, ephemeral=True)
    assert eph_planner.app_memory is None
    assert eph_planner._render_app_memory_block("focus url bar", digest="window: firefox") == ""


def test_profile_store_env_resolution(tmp_path: Path) -> None:
    pstore = ProfileStore(tmp_path / "profiles.json")
    pstore.upsert(ProviderProfile(name="work-codex", provider="codex", cli_home=str(tmp_path / "codex-work")))
    pool = WarmProviderPool(profile_store=pstore, profile_name="work-codex")
    env = pool._resolve_profile_env("codex")
    assert env is not None
    assert env["CODEX_HOME"] == str(tmp_path / "codex-work")
    assert pool._resolve_profile_env("claude") is None


@pytest.mark.asyncio
async def test_safety_guard_prompt_mode_fails_closed_and_approves_once() -> None:
    guard = ActionSafetyGuard(review_mode="prompt")
    v = guard.inspect(target_label="Delete all files", action_type="click")
    assert not v.safe

    async def _deny(_verdict: SafetyVerdict) -> bool:
        return False

    async def _approve(_verdict: SafetyVerdict) -> bool:
        return True

    register_approval_handler(_deny)
    try:
        allowed, out = await guard.gate(v)
        assert not allowed and out.reason == "denied_by_prompt"

        register_approval_handler(_approve)
        allowed, out = await guard.gate(v)
        assert allowed and out.reason == "approved_by_prompt"
    finally:
        register_approval_handler(None)


@pytest.mark.asyncio
async def test_safety_guard_prompt_mode_no_gui_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    register_approval_handler(None)
    guard = ActionSafetyGuard(review_mode="prompt")
    v = guard.inspect(target_label="Send email", action_type="click")
    allowed, out = await guard.gate(v)
    assert not allowed and out.reason == "denied_by_prompt"
    # Keep asyncio imported usage explicit
    await asyncio.sleep(0)
