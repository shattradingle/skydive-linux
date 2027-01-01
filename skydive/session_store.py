"""Persistent SQLite session continuity store with FTS5/BM25 cross-session recall.

Survives process restarts and mid-task provider switches (`codex -> claude -> opencode -> api`).
Every persisted string passes through `redact_sensitive_text`. Supports `ephemeral=True` for
zero-disk-write runs.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .privacy_mask import redact_sensitive_text

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def default_session_db_path() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "skydive" / "sessions.sqlite3"


def _safe_fts_query(raw: str) -> str:
    seen: set[str] = set()
    terms: list[str] = []
    for tok in _FTS_TOKEN_RE.findall(str(raw or "").lower()):
        if tok in seen or tok in ("and", "or", "not", "near"):
            continue
        seen.add(tok)
        terms.append(f'"{tok}"*')
        if len(terms) >= 12:
            break
    return " OR ".join(terms)


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    title: str
    active_provider: str
    active_model: str
    profile: str
    workspace: str
    status: str
    created_at: float
    updated_at: float
    summary: str = ""


@dataclass(frozen=True)
class SessionTurn:
    turn_id: int
    session_id: str
    ts: float
    role: str
    provider: str
    model: str
    goal: str
    text: str
    actions: tuple[dict[str, Any], ...]
    receipt_status: str
    verified: bool


class SessionStore:
    """SQLite-backed session history and compact cross-provider handoff generator."""

    def __init__(self, db_path: str | Path | None = None, *, ephemeral: bool = False) -> None:
        self.ephemeral = bool(ephemeral)
        self._mem_conn: sqlite3.Connection | None = None
        if self.ephemeral:
            self.db_path: Path | None = None
            self._mem_conn = sqlite3.connect(":memory:")
        else:
            self.db_path = Path(db_path) if db_path is not None else default_session_db_path()
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fts_enabled = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        assert self.db_path is not None
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        conn = self._connect()
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    active_provider TEXT NOT NULL DEFAULT '',
                    active_model TEXT NOT NULL DEFAULT '',
                    profile TEXT NOT NULL DEFAULT 'desktop',
                    workspace TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    summary TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    role TEXT NOT NULL,
                    provider TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    goal TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL DEFAULT '',
                    actions_json TEXT NOT NULL DEFAULT '[]',
                    receipt_status TEXT NOT NULL DEFAULT '',
                    verified INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_turns_session ON session_turns(session_id, id)")
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS session_turns_fts USING fts5(
                        session_id UNINDEXED,
                        goal,
                        text,
                        content='session_turns',
                        content_rowid='id',
                        tokenize='porter unicode61'
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS session_turns_ai AFTER INSERT ON session_turns BEGIN
                        INSERT INTO session_turns_fts(rowid, session_id, goal, text)
                        VALUES (new.id, new.session_id, new.goal, new.text);
                    END
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS session_turns_ad AFTER DELETE ON session_turns BEGIN
                        INSERT INTO session_turns_fts(session_turns_fts, rowid, session_id, goal, text)
                        VALUES ('delete', old.id, old.session_id, old.goal, old.text);
                    END
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
        if not self.ephemeral:
            conn.close()

    def create_session(
        self,
        *,
        session_id: str | None = None,
        title: str = "",
        provider: str = "",
        model: str = "",
        profile: str = "desktop",
        workspace: str = "",
    ) -> SessionRecord:
        sid = (session_id or uuid.uuid4().hex[:12]).strip()
        now = time.time()
        clean_title = redact_sensitive_text(str(title or "").strip())[:160]
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sessions (
                        session_id, title, active_provider, active_model, profile, workspace, status, summary, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'active', '', ?, ?)
                    """,
                    (sid, clean_title, provider.strip(), model.strip(), profile.strip(), workspace.strip(), now, now),
                )
        finally:
            if not self.ephemeral:
                conn.close()
        rec = self.get_session(sid)
        assert rec is not None
        return rec

    def get_session(self, session_id: str) -> SessionRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT session_id, title, active_provider, active_model, profile, workspace, status, created_at, updated_at, summary
                FROM sessions WHERE session_id = ?
                """,
                (str(session_id or "").strip(),),
            ).fetchone()
        finally:
            if not self.ephemeral:
                conn.close()
        if row is None:
            return None
        return SessionRecord(*row)

    def latest_session(self) -> SessionRecord | None:
        rows = self.list_sessions(limit=1)
        return rows[0] if rows else None

    def list_sessions(self, *, limit: int = 20) -> list[SessionRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT session_id, title, active_provider, active_model, profile, workspace, status, created_at, updated_at, summary
                FROM sessions ORDER BY updated_at DESC LIMIT ?
                """,
                (max(1, min(200, int(limit))),),
            ).fetchall()
        finally:
            if not self.ephemeral:
                conn.close()
        return [SessionRecord(*r) for r in rows]

    def append_turn(
        self,
        session_id: str,
        *,
        role: str,
        text: str,
        provider: str = "",
        model: str = "",
        goal: str = "",
        actions: list[dict[str, Any]] | None = None,
        receipt_status: str = "",
        verified: bool = False,
        summary: str | None = None,
    ) -> int:
        sid = str(session_id or "").strip()
        if not sid:
            raise ValueError("session_id must be non-empty")
        if self.get_session(sid) is None:
            self.create_session(session_id=sid, title=goal or text[:80], provider=provider, model=model)
        now = time.time()
        clean_goal = redact_sensitive_text(str(goal or ""))[:500]
        clean_text = redact_sensitive_text(str(text or ""))[:4000]
        clean_actions_raw = json.dumps(actions or [], ensure_ascii=False)
        clean_actions = redact_sensitive_text(clean_actions_raw)
        clean_summary = redact_sensitive_text(str(summary))[:1000] if summary is not None else None

        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO session_turns (
                        session_id, ts, role, provider, model, goal, text, actions_json, receipt_status, verified
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        now,
                        str(role or "assistant").strip(),
                        str(provider or "").strip(),
                        str(model or "").strip(),
                        clean_goal,
                        clean_text,
                        clean_actions,
                        str(receipt_status or "").strip(),
                        1 if verified else 0,
                    ),
                )
                if clean_summary is not None:
                    conn.execute(
                        "UPDATE sessions SET active_provider = COALESCE(NULLIF(?, ''), active_provider), "
                        "active_model = COALESCE(NULLIF(?, ''), active_model), summary = ?, updated_at = ? WHERE session_id = ?",
                        (provider.strip(), model.strip(), clean_summary, now, sid),
                    )
                else:
                    conn.execute(
                        "UPDATE sessions SET active_provider = COALESCE(NULLIF(?, ''), active_provider), "
                        "active_model = COALESCE(NULLIF(?, ''), active_model), updated_at = ? WHERE session_id = ?",
                        (provider.strip(), model.strip(), now, sid),
                    )
                return int(cur.lastrowid or 0)
        finally:
            if not self.ephemeral:
                conn.close()

    def get_turns(self, session_id: str, *, limit: int = 20) -> list[SessionTurn]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id, session_id, ts, role, provider, model, goal, text, actions_json, receipt_status, verified
                FROM session_turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(session_id or "").strip(), max(1, min(200, int(limit)))),
            ).fetchall()
        finally:
            if not self.ephemeral:
                conn.close()
        out = [self._row_to_turn(r) for r in reversed(rows)]
        return out

    def search_turns(self, query: str, *, session_id: str = "", limit: int = 8) -> list[SessionTurn]:
        """Search past turns via FTS5 BM25 (with safe LIKE fallback)."""
        lim = max(1, min(100, int(limit)))
        fts_q = _safe_fts_query(query)
        if not fts_q:
            return []
        rows = []
        conn = self._connect()
        try:
            if self._fts_enabled:
                params: list[object] = [fts_q]
                extra = ""
                if session_id.strip():
                    extra = " AND t.session_id = ?"
                    params.append(session_id.strip())
                params.append(lim)
                try:
                    rows = conn.execute(
                        f"""
                        SELECT t.id, t.session_id, t.ts, t.role, t.provider, t.model, t.goal, t.text, t.actions_json, t.receipt_status, t.verified
                        FROM session_turns_fts f
                        JOIN session_turns t ON t.id = f.rowid
                        WHERE session_turns_fts MATCH ?{extra}
                        ORDER BY bm25(session_turns_fts), t.id DESC
                        LIMIT ?
                        """,
                        params,
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                toks = [t for t in _FTS_TOKEN_RE.findall(str(query or "").lower())][:6]
                if not toks:
                    return []
                clauses = " OR ".join(["(lower(goal) LIKE ? OR lower(text) LIKE ?)"] * len(toks))
                params = []
                for t in toks:
                    pat = f"%{t}%"
                    params.extend([pat, pat])
                extra = ""
                if session_id.strip():
                    extra = " AND session_id = ?"
                    params.append(session_id.strip())
                params.append(lim)
                rows = conn.execute(
                    f"""
                    SELECT id, session_id, ts, role, provider, model, goal, text, actions_json, receipt_status, verified
                    FROM session_turns
                    WHERE ({clauses}){extra}
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        finally:
            if not self.ephemeral:
                conn.close()
        return [self._row_to_turn(r) for r in rows]

    def build_handoff_context(self, session_id: str, *, max_tokens: int = 600, max_turns: int = 8) -> str:
        """Format compact checkpoint text for relaunches or mid-task provider switches."""
        rec = self.get_session(session_id)
        if rec is None:
            return ""
        turns = self.get_turns(session_id, limit=max_turns)
        if not turns and not rec.summary:
            return ""
        max_chars = max(128, int(max_tokens) * 4)
        header = f"[Continued Session {rec.session_id} | prev_provider={rec.active_provider or 'unknown'}]"
        parts: list[str] = [header]
        if rec.summary:
            parts.append(f"Summary: {rec.summary}")
        used = sum(len(p) + 1 for p in parts)
        for t in turns:
            badge = "verified" if t.verified else (t.receipt_status or "note")
            tag = f"{t.provider}/{t.model}".strip("/") if (t.provider or t.model) else t.role
            body = (t.text or t.goal).replace("\n", " ").strip()[:220]
            line = f"- [{tag} | {badge}] {body}"
            if used + len(line) + 1 > max_chars:
                break
            parts.append(line)
            used += len(line) + 1
        return "\n".join(parts)

    def delete_session(self, session_id: str) -> bool:
        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM session_turns WHERE session_id = ?", (str(session_id or "").strip(),))
                cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (str(session_id or "").strip(),))
                return bool(cur.rowcount and cur.rowcount > 0)
        finally:
            if not self.ephemeral:
                conn.close()

    def prune(self, *, max_age_days: float = 30.0, max_sessions: int = 200, now: float | None = None) -> int:
        t_now = time.time() if now is None else float(now)
        cutoff = t_now - max(0.0, float(max_age_days)) * 86400.0
        removed = 0
        conn = self._connect()
        try:
            with conn:
                old_ids = [
                    r[0]
                    for r in conn.execute("SELECT session_id FROM sessions WHERE updated_at < ?", (cutoff,)).fetchall()
                ]
                keep_ids = [
                    r[0]
                    for r in conn.execute(
                        "SELECT session_id FROM sessions ORDER BY updated_at DESC LIMIT ?",
                        (max(1, int(max_sessions)),),
                    ).fetchall()
                ]
                keep_set = set(keep_ids)
                overflow_ids = [
                    r[0]
                    for r in conn.execute("SELECT session_id FROM sessions").fetchall()
                    if r[0] not in keep_set
                ]
                for sid in set(old_ids) | set(overflow_ids):
                    conn.execute("DELETE FROM session_turns WHERE session_id = ?", (sid,))
                    cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (sid,))
                    removed += int(cur.rowcount or 0)
        finally:
            if not self.ephemeral:
                conn.close()
        return removed

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None

    @staticmethod
    def _row_to_turn(r: tuple) -> SessionTurn:
        try:
            raw_actions = json.loads(r[8]) if r[8] else []
            actions = tuple(a for a in raw_actions if isinstance(a, dict))
        except json.JSONDecodeError:
            actions = ()
        return SessionTurn(
            turn_id=int(r[0]),
            session_id=str(r[1]),
            ts=float(r[2]),
            role=str(r[3]),
            provider=str(r[4]),
            model=str(r[5]),
            goal=str(r[6]),
            text=str(r[7]),
            actions=actions,
            receipt_status=str(r[9]),
            verified=bool(r[10]),
        )
