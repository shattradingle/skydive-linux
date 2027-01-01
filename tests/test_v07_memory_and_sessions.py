"""Tests for FTS5/BM25 AppMemoryStore and persistent cross-provider SessionStore."""
from __future__ import annotations

from pathlib import Path

import pytest

from seatbox.app_memory import AppMemoryStore
from seatbox.session_store import SessionStore
from seatbox.warm_providers import BaseWarmClient, WarmProviderPool, WarmTurnRequest, WarmTurnResult


def test_app_memory_bm25_ranking_and_operator_safety(tmp_path: Path):
    store = AppMemoryStore(tmp_path / "mem.sqlite3")
    assert store.put_verified(app_class="libreoffice", kind="shortcut", key="export pdf", value="Ctrl+Shift+E")
    assert store.put_verified(app_class="libreoffice", kind="shortcut", key="command palette", value="Ctrl+K")
    assert store.put_verified(app_class="chromium", kind="shortcut", key="export bookmarks", value="Ctrl+Shift+O")

    hits = store.search_bm25("export pdf document", app_class="libreoffice")
    assert hits and hits[0].key == "export pdf"

    # Malformed FTS5 operators must not raise
    safe_hits = store.search_bm25('"export" OR NEAR(pdf, 5) NOT (((', app_class="libreoffice")
    assert any(h.key == "export pdf" for h in safe_hits)

    # Cross-app BM25 search returns matching facts across apps
    cross = store.search_bm25("export", limit=5)
    assert {f.app_class for f in cross} >= {"libreoffice", "chromium"}

    # Token-bounded render_memory_block with query
    block = store.render_memory_block(app_class="libreoffice", query="export pdf", max_tokens=200)
    assert "export pdf" in block and "Ctrl+Shift+E" in block
    assert len(block) <= 200 * 4


def test_session_store_persistence_search_redaction_and_ephemeral(tmp_path: Path):
    db = tmp_path / "sessions.sqlite3"
    s1 = SessionStore(db)
    rec = s1.create_session(session_id="sess-1", title="LibreOffice invoice", provider="codex", model="gpt-5")
    assert rec.session_id == "sess-1"
    s1.append_turn(
        "sess-1",
        role="assistant",
        provider="codex",
        model="gpt-5",
        goal="Update Q4 spreadsheet row",
        text="Updated cell F9 using token sk-abcdefghijklmnopqrstuvwxyz1234",
        receipt_status="verified",
        verified=True,
        summary="Spreadsheet updated except export.",
    )

    # Reopen from disk to prove restart continuity
    s2 = SessionStore(db)
    latest = s2.latest_session()
    assert latest is not None and latest.session_id == "sess-1"
    found = s2.search_turns("spreadsheet F9")
    assert found and found[0].session_id == "sess-1"
    assert "sk-abcdefghijklmnopqrstuvwxyz1234" not in found[0].text
    handoff = s2.build_handoff_context("sess-1", max_tokens=300)
    assert "prev_provider=codex" in handoff
    assert "Spreadsheet updated" in handoff
    assert len(handoff) <= 300 * 4

    # Ephemeral writes nothing to disk
    eph_path = tmp_path / "should_not_exist.sqlite3"
    eph = SessionStore(eph_path, ephemeral=True)
    eph.append_turn("tmp", role="user", text="hello")
    assert eph.latest_session() is not None
    assert not eph_path.exists()
    eph.close()

    assert s2.prune(max_age_days=0.0, max_sessions=1, now=9_999_999_999.0) == 1
    assert s2.list_sessions() == []


class _FakeWarmClient(BaseWarmClient):
    def __init__(self, name: str) -> None:
        self.name = name
        self.seen_prompts: list[str] = []
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    async def start(self) -> None:
        self.alive = True

    async def send_turn(self, req: WarmTurnRequest, *, on_delta=None) -> WarmTurnResult:
        self.seen_prompts.append(req.prompt)
        return WarmTurnResult(provider=self.name, text=f"{self.name}: done")

    async def cancel_active_turn(self) -> None:
        return None

    async def close(self) -> None:
        self.alive = False


@pytest.mark.asyncio
async def test_warm_pool_cross_provider_handoff_injects_session_context(tmp_path: Path):
    store = SessionStore(tmp_path / "handoff.sqlite3")
    clients: dict[str, _FakeWarmClient] = {}

    def _factory(provider: str, isolated: bool) -> BaseWarmClient:
        c = _FakeWarmClient(provider)
        clients[provider] = c
        return c

    pool = WarmProviderPool(client_factory=_factory, session_store=store)
    await pool.send_turn(
        "codex",
        WarmTurnRequest(prompt="Open invoice.ods and update cell C4"),
        session_id="job-42",
        goal_hint="Update invoice C4",
    )
    await pool.send_turn(
        "claude",
        WarmTurnRequest(prompt="Now export it as PDF"),
        session_id="job-42",
        goal_hint="Export invoice PDF",
    )

    assert "Continued Session job-42" not in clients["codex"].seen_prompts[0]
    assert "Continued Session job-42" in clients["claude"].seen_prompts[0]
    assert "prev_provider=codex" in clients["claude"].seen_prompts[0]
    assert len(store.get_turns("job-42")) == 2
    await pool.close_all()
