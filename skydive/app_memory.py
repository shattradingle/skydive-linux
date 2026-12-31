"""Opt-in local SQLite App UI Memory for verified shortcuts, stable selectors, and quirks (Task 5)."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .privacy_mask import redact_sensitive_text


@dataclass(frozen=True)
class AppMemoryFact:
    fact_id: int
    app_class: str
    origin: str
    workspace: str
    locale: str
    kind: str  # "shortcut" | "selector" | "quirk"
    key: str
    value: str
    verified: bool
    expires_at: float


class AppMemoryStore:
    """Local SQLite store for verified app UI hints with TTL expiry, deletion, and <250-token rendering."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    app_class TEXT NOT NULL,
                    origin TEXT NOT NULL DEFAULT '',
                    workspace TEXT NOT NULL DEFAULT '',
                    locale TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 1,
                    expires_at REAL NOT NULL,
                    UNIQUE(app_class, origin, workspace, locale, kind, key)
                )
                """
            )

    def put_verified(
        self,
        *,
        app_class: str,
        kind: str,
        key: str,
        value: str,
        verified: bool = True,
        origin: str = "",
        workspace: str = "",
        locale: str = "",
        ttl_seconds: float = 86400.0 * 14,
    ) -> bool:
        """Store a verified UI hint; unconditionally rejects unverified facts and scrubs secret patterns."""
        if not verified:
            return False
        clean_app = str(app_class or "").strip().lower()
        clean_kind = str(kind or "").strip().lower()
        clean_key = redact_sensitive_text(str(key or "").strip())
        clean_val = redact_sensitive_text(str(value or "").strip())
        if not clean_app or clean_kind not in ("shortcut", "selector", "quirk") or not clean_key or not clean_val:
            return False
        exp = time.time() + max(1.0, float(ttl_seconds))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_memory (app_class, origin, workspace, locale, kind, key, value, verified, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(app_class, origin, workspace, locale, kind, key)
                DO UPDATE SET value=excluded.value, verified=1, expires_at=excluded.expires_at
                """,
                (clean_app, origin.strip().lower(), workspace.strip(), locale.strip().lower(), clean_kind, clean_key, clean_val, exp),
            )
        return True

    def query(
        self,
        *,
        app_class: str,
        origin: str = "",
        workspace: str = "",
        locale: str = "",
        now: float | None = None,
    ) -> list[AppMemoryFact]:
        t_now = time.time() if now is None else float(now)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, app_class, origin, workspace, locale, kind, key, value, verified, expires_at
                FROM app_memory
                WHERE app_class = ? AND verified = 1 AND expires_at > ?
                  AND (origin = '' OR origin = ?)
                  AND (workspace = '' OR workspace = ?)
                  AND (locale = '' OR locale = ?)
                ORDER BY id ASC
                """,
                (app_class.strip().lower(), t_now, origin.strip().lower(), workspace.strip(), locale.strip().lower()),
            ).fetchall()
        return [
            AppMemoryFact(
                fact_id=int(r[0]),
                app_class=str(r[1]),
                origin=str(r[2]),
                workspace=str(r[3]),
                locale=str(r[4]),
                kind=str(r[5]),
                key=str(r[6]),
                value=str(r[7]),
                verified=bool(r[8]),
                expires_at=float(r[9]),
            )
            for r in rows
        ]

    def delete(self, *, app_class: str, key: str | None = None) -> int:
        with self._connect() as conn:
            if key is not None:
                cur = conn.execute(
                    "DELETE FROM app_memory WHERE app_class = ? AND key = ?",
                    (app_class.strip().lower(), str(key).strip()),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM app_memory WHERE app_class = ?",
                    (app_class.strip().lower(),),
                )
            return int(cur.rowcount or 0)

    def prune_expired(self, *, now: float | None = None) -> int:
        t_now = time.time() if now is None else float(now)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM app_memory WHERE expires_at <= ?", (t_now,))
            return int(cur.rowcount or 0)

    def render_memory_block(
        self,
        *,
        app_class: str,
        origin: str = "",
        workspace: str = "",
        locale: str = "",
        max_tokens: int = 250,
    ) -> str:
        """Render optional `[App UI Memory]` hint block strictly bounded under `max_tokens` (~4 chars/token)."""
        facts = self.query(app_class=app_class, origin=origin, workspace=workspace, locale=locale)
        if not facts:
            return ""
        max_chars = max(64, int(max_tokens) * 4)
        lines = ["[App UI Memory] (hints only — revalidate against live screen):"]
        used = len(lines[0])
        for f in facts:
            line = f"- {f.kind}: {f.key} -> {f.value}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines) if len(lines) > 1 else ""
