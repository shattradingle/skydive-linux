"""Multi-seat session registry with per-seat locks, observations, and teardown."""
from __future__ import annotations

import logging
import os
from typing import Any

from .runtime import SeatboxRuntime, build_runtime
from .seat import SeatConfig, SeatManager


class SessionRegistry:
    """Maps `seat_id -> SeatboxRuntime` with `'host'` as the backward-compatible default."""

    def __init__(
        self,
        default_runtime: SeatboxRuntime,
        *,
        seat_manager: SeatManager | None = None,
    ) -> None:
        self.default_runtime = default_runtime
        self.seat_manager = seat_manager or SeatManager()
        self._runtimes: dict[str, SeatboxRuntime] = {"host": default_runtime}
        self._last_hashes: dict[str, str] = {"host": ""}

    def get(self, seat_id: str | None = None) -> SeatboxRuntime:
        key = (seat_id or "").strip() or "host"
        rt = self._runtimes.get(key)
        if rt is None:
            raise KeyError(f"seat_not_found:{key}")
        return rt

    def get_last_hash(self, seat_id: str | None = None) -> str:
        key = (seat_id or "").strip() or "host"
        return self._last_hashes.get(key, "")

    def set_last_hash(self, seat_id: str | None, value: str) -> None:
        key = (seat_id or "").strip() or "host"
        self._last_hashes[key] = value

    async def create_seat(self, config: SeatConfig | None = None) -> dict[str, Any]:
        res = self.seat_manager.create(config)
        if not res.get("ok"):
            return res
        handle = res["handle"]
        seat_id = handle.seat_id
        rt = build_runtime(seat=handle, policy=self.default_runtime.executor.policy)
        try:
            rt.acquire_owner(f"mcp-{os.getpid()}-{seat_id}")
            await rt.client.start()
            await rt.sync_cursor()
        except BaseException as exc:
            try:
                await rt.close()
            finally:
                self.seat_manager.stop(seat_id)
            if not isinstance(exc, Exception):
                raise
            return {"ok": False, "status": "unavailable", "error": f"seat_runtime_start_failed:{exc}"}
        self._runtimes[seat_id] = rt
        self._last_hashes[seat_id] = ""
        return {"ok": True, "status": "ready", "seat": handle.to_dict()}

    def list_seats(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [
            {
                "seat_id": "host",
                "backend": "host_session",
                "status": "ready",
                "owner_lock": str(self.default_runtime.owner.lock_path),
            }
        ]
        out.extend(self.seat_manager.list())
        return out

    async def close_seat(self, seat_id: str) -> dict[str, Any]:
        key = (seat_id or "").strip()
        if not key or key == "host":
            return {"ok": False, "status": "blocked", "error": "cannot_close_host_seat"}
        rt = self._runtimes.pop(key, None)
        self._last_hashes.pop(key, None)
        if rt is None:
            return {"ok": False, "status": "absent", "error": f"seat_not_found:{key}"}
        try:
            await rt.executor.release_all()
        except Exception as exc:
            logging.getLogger(__name__).warning("Could not release inputs for seat %s (%s)", key, type(exc).__name__)
        try:
            await rt.close()
        finally:
            stopped = self.seat_manager.stop(key)
        return stopped

    async def close_all_isolated(self) -> None:
        for sid in [k for k in list(self._runtimes.keys()) if k != "host"]:
            await self.close_seat(sid)
