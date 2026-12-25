"""Tests for T0012: Multi-seat SessionRegistry, per-seat locks, cross-seat observation blocking, and MCP seat tools."""
from __future__ import annotations

import json
import shutil

import pytest

from skydive.mcp_server import TOOLS, SkydiveMCPServer
from skydive.runtime import DesktopSessionOwner


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_two_isolated_seats_run_concurrently_block_cross_seat_obs_and_cleanup():
    if not shutil.which("sway"):
        pytest.skip("sway unavailable")

    tool_names = {t["name"] for t in TOOLS}
    assert {"skydive_seat_create", "skydive_seat_list", "skydive_seat_close"}.issubset(tool_names)

    srv = SkydiveMCPServer()
    try:
        r1 = json.loads((await srv._call_tool("skydive_seat_create", {"width": 1280, "height": 720, "seat_id": "seat_a"}))["content"][0]["text"])
        r2 = json.loads((await srv._call_tool("skydive_seat_create", {"width": 1280, "height": 720, "seat_id": "seat_b"}))["content"][0]["text"])
        assert r1["ok"] is True and r2["ok"] is True

        listed = json.loads((await srv._call_tool("skydive_seat_list", {}))["content"][0]["text"])
        ids = {s["seat_id"] for s in listed["seats"]}
        assert {"host", "seat_a", "seat_b"}.issubset(ids)

        # Independent locks: a competing owner on seat_a's lock path MUST fail!
        lock_a = r1["seat"]["owner_lock"]
        competing = DesktopSessionOwner(lock_path=lock_a)
        assert competing.try_acquire("intruder") is False

        # Independent snapshots & observations
        s_a = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": "seat_a"}))["content"][0]["text"])
        s_b = json.loads((await srv._call_tool("skydive_snapshot", {"seat_id": "seat_b"}))["content"][0]["text"])
        obs_a = s_a["observation_id"]
        obs_b = s_b["observation_id"]
        assert obs_a != obs_b

        # Negative: passing seat_a's observation_id to seat_b MUST be blocked!
        cross = json.loads((await srv._call_tool("skydive_batch", {
            "seat_id": "seat_b",
            "observation_id": obs_a,
            "actions": [{"type": "vfs", "op": "write", "path": "bad.txt", "content": "x"}],
            "snapshot_after": False,
        }))["content"][0]["text"])
        assert cross["ok"] is False and cross["status"] == "blocked"
        assert "unknown_observation" in cross["error"]

        # Positive: independent VFS + valid per-seat observations work cleanly
        ok_a = json.loads((await srv._call_tool("skydive_batch", {
            "seat_id": "seat_a",
            "observation_id": obs_a,
            "actions": [{"type": "vfs", "op": "write", "path": "a.txt", "content": "from_a"}],
            "snapshot_after": False,
        }))["content"][0]["text"])
        ok_b = json.loads((await srv._call_tool("skydive_batch", {
            "seat_id": "seat_b",
            "observation_id": obs_b,
            "actions": [{"type": "vfs", "op": "write", "path": "b.txt", "content": "from_b"}],
            "snapshot_after": False,
        }))["content"][0]["text"])
        assert ok_a["ok"] is True and ok_b["ok"] is True

        assert [f["path"] for f in srv.sessions.get("seat_a").vfs.list()] == ["a.txt"]
        assert [f["path"] for f in srv.sessions.get("seat_b").vfs.list()] == ["b.txt"]
        assert srv.vfs.list() == []  # host VFS untouched
    finally:
        await srv.sessions.close_all_isolated()

    # Shutdown cleaned up both isolated seats
    after = json.loads((await srv._call_tool("skydive_seat_list", {}))["content"][0]["text"])
    assert [s["seat_id"] for s in after["seats"]] == ["host"]
