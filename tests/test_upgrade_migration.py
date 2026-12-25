"""T0047: Upgrade, migration & rollback rehearsal from baseline a5dee90 (REQ-12)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from skydive.mcp_server import SkydiveMCPServer
from skydive.migrations import (
    TARGET_PROCEDURES_SCHEMA_VERSION,
    migrate_procedures_store,
    rollback_procedures_store,
)
from skydive.procedures import ProcedureRunner, ProcedureStore
from skydive.router import ActionContext, ActionRouter
from skydive.timing import FrameMeta, epoch_ms, monotonic_ms

REPO_ROOT = Path(__file__).resolve().parent.parent


def _legacy_v1_procedures_payload() -> dict[str, Any]:
    """Synthetic a5dee90-era v1 procedures.json with 3 saved procedures and non-zero success counts."""
    return {
        "invoice_submit_v1": {
            "name": "invoice_submit_v1",
            "app_class": "chromium",
            "app_version": "128.0",
            "prerequisites": [{"predicate": "selector_visible", "selector": "#inv_code"}],
            "steps": [
                {"action_type": "set_value", "target": "Invoice Code", "param_key": "code", "predicate": "", "extra": {}},
                {"action_type": "select_option", "target": "Currency", "param_key": "ccy", "predicate": "", "extra": {}},
                {"action_type": "activate", "target": "Submit Invoice", "param_key": "", "predicate": "", "extra": {}},
            ],
            "schema_version": "1",
            "success_count": 7,
            "drift_invalidated": False,
        },
        "gtk_pref_sync_v1": {
            "name": "gtk_pref_sync_v1",
            "app_class": "org.example.Prefs",
            "app_version": "4.14",
            "prerequisites": [],
            "steps": [
                {"action_type": "set_value", "target": "Profile Label", "param_key": "label", "predicate": "", "extra": {}},
                {"action_type": "ensure_checked", "target": "Auto Sync", "param_key": "sync", "predicate": "", "extra": {}},
                {"action_type": "activate", "target": "Apply", "param_key": "", "predicate": "", "extra": {}},
            ],
            "schema_version": "1",
            "success_count": 12,
            "drift_invalidated": False,
        },
        "catalog_filter_v1": {
            "name": "catalog_filter_v1",
            "app_class": "chromium",
            "app_version": "128.0",
            "prerequisites": [],
            "steps": [
                {"action_type": "set_value", "target": "Search Box", "param_key": "query", "predicate": "", "extra": {}},
                {"action_type": "activate", "target": "Run Filter", "param_key": "", "predicate": "", "extra": {}},
            ],
            "schema_version": "1",
            "success_count": 3,
            "drift_invalidated": False,
        },
    }


def _fake_frame(fid: int, gen: int = 1) -> FrameMeta:
    return FrameMeta(fid, gen, epoch_ms() + fid, monotonic_ms(), 1280, 720, 1920, 1080, 1.0, 1.0, f"fh-{fid}", b"\xff\xd8\xff\xd9")


async def _run_v2_mcp_client_sequence(srv: SkydiveMCPServer) -> dict[str, Any]:
    """Synthetic a5dee90-era v2 MCP client script: snapshot -> batch -> set_value -> resume."""
    r_snap = json.loads((await srv._call_tool("skydive_snapshot", {}))["content"][0]["text"])
    obs_id = r_snap["observation_id"]

    r_batch = json.loads((await srv._call_tool("skydive_batch", {
        "actions": [{"type": "vfs", "op": "write", "path": "upgrade_check.txt", "content": "ok-v2"}],
        "snapshot_after": False,
    }))["content"][0]["text"])

    r_set = json.loads((await srv._call_tool("skydive_set_value", {
        "target": "Invoice Code",
        "value": "INV-2026-café",
    }))["content"][0]["text"])

    r_resume = json.loads((await srv._call_tool("skydive_resume", {
        "observation_id": obs_id,
    }))["content"][0]["text"])

    return {
        "snapshot_seat": r_snap["seat_id"],
        "snapshot_has_obs": bool(obs_id),
        "batch_ok": r_batch["ok"],
        "batch_contract_version": r_batch["contract_version"],
        "set_value_ok": r_set["ok"],
        "set_value_status": r_set["status"],
        "resume_ok": r_resume["ok"],
    }


def _make_stub_mcp_server() -> SkydiveMCPServer:
    from skydive.ax_tree import ReadbackResult, SemanticActionResult

    srv = SkydiveMCPServer()
    srv._ensure_started = AsyncMock()
    srv.client.hypr = type("_H", (), {"available": False})()  # type: ignore[assignment]
    srv.client.capture = AsyncMock(return_value=_fake_frame(1, gen=1))  # type: ignore[method-assign]

    ax_box = {"v": ""}

    def _set_editable(value: str, **_kw: Any) -> SemanticActionResult:
        ax_box["v"] = value
        return SemanticActionResult(
            status="ok", ok=True, route="atspi_editable_text", role="text",
            name="Invoice Code", match_count=1, error="", evidence={},
        )

    def _read_editable(**_kw: Any) -> ReadbackResult:
        return ReadbackResult(
            status="ok", value=ax_box["v"], char_count=len(ax_box["v"]),
            truncated=False, focused=True, editable=True, role="text",
            name="Invoice Code", match_count=1, error="",
        )

    srv.ax.set_editable_text = _set_editable  # type: ignore[method-assign]
    srv.ax.read_editable_value = _read_editable  # type: ignore[method-assign]
    return srv


@pytest.mark.asyncio
async def test_upgrade_migration_idempotent_rollback_and_v2_client_parity(tmp_path: Path):
    """Positive: v1 store upgrades cleanly with .bak, executes at 0 VLM calls, double-run is no-op, rollback is byte-identical, symlink & v2 client work."""
    store_path = tmp_path / "procedures.json"
    original_payload = _legacy_v1_procedures_payload()
    original_bytes = (json.dumps(original_payload, indent=2) + "\n").encode("utf-8")
    store_path.write_bytes(original_bytes)

    # 1. Verify synthetic ~/.local/bin/skydive-style symlink -> repo bin/skydive
    fake_bin_dir = tmp_path / "local_bin"
    fake_bin_dir.mkdir()
    symlink_bin = fake_bin_dir / "skydive"
    symlink_bin.symlink_to(REPO_ROOT / "bin" / "skydive")
    sym_run = subprocess.run([str(symlink_bin), "--help"], capture_output=True, text=True, timeout=10)
    assert sym_run.returncode == 0 and "doctor" in sym_run.stdout and "proc" in sym_run.stdout

    # 2. Capture v2 MCP client script output BEFORE upgrade
    before_mcp = await _run_v2_mcp_client_sequence(_make_stub_mcp_server())
    assert before_mcp["batch_ok"] is True
    assert before_mcp["set_value_ok"] is True and before_mcp["set_value_status"] == "verified"
    assert before_mcp["resume_ok"] is True

    # 3. Migrate v1 -> v3
    m1 = migrate_procedures_store(store_path)
    assert m1["ok"] is True
    assert m1["status"] == "migrated"
    assert m1["migrated_count"] == 3
    assert m1["total_entries"] == 3
    assert m1["from_versions"] == ["1"]
    assert m1["target_version"] == TARGET_PROCEDURES_SCHEMA_VERSION
    assert m1["backup_path"] is not None
    bak_path = Path(m1["backup_path"])
    assert bak_path.exists()
    assert bak_path.read_bytes() == original_bytes
    assert not list(tmp_path.glob("*.tmp"))

    # 4. Verify all 3 procedures preserved (steps, prerequisites, success_count) and execute at 0 VLM calls
    store = ProcedureStore(store_path)
    assert store.list_names() == sorted(original_payload.keys())

    executed_calls: list[dict[str, Any]] = []

    class _RecordingAdapter:
        name = "browser_cdp"

        def supports(self, _intent: dict[str, Any], _ctx: ActionContext) -> bool:
            return True

        async def execute(self, intent: dict[str, Any], _ctx: ActionContext) -> dict[str, Any]:
            executed_calls.append(dict(intent))
            return {"ok": True, "status": "verified", "route": "browser_cdp", "planner_calls": 0}

    runner = ProcedureRunner(router=ActionRouter([_RecordingAdapter()]))
    cases = [
        ("invoice_submit_v1", "chromium", "128.0", {"code": "INV-99", "ccy": "GBP"}, 7),
        ("gtk_pref_sync_v1", "org.example.Prefs", "4.14", {"label": "Zürich", "sync": True}, 12),
        ("catalog_filter_v1", "chromium", "128.0", {"query": "sensor"}, 3),
    ]
    for pname, app_cls, app_ver, params, orig_count in cases:
        proc = store.get(pname)
        assert proc is not None
        assert proc.schema_version == TARGET_PROCEDURES_SCHEMA_VERSION
        assert proc.success_count == orig_count
        res = await runner.run(proc, params=params, current_app_class=app_cls, current_app_version=app_ver)
        assert res["ok"] is True and res["status"] == "verified"
        assert res["planner_calls"] == 0 and res["fallback_to_planner"] is False
        assert proc.success_count == orig_count + 1
    assert len(executed_calls) == 9  # 1 prerequisite + 3 + 3 + 2 steps

    # 5. Double-run migration -> strict idempotent no-op (no second backup, exact bytes unchanged)
    migrated_bytes = store_path.read_bytes()
    bak_files_before = list(tmp_path.glob("*.bak"))
    m2 = migrate_procedures_store(store_path)
    assert m2["ok"] is True
    assert m2["status"] == "noop"
    assert m2["already_current"] is True
    assert m2["migrated_count"] == 0
    assert m2["backup_path"] is None
    assert store_path.read_bytes() == migrated_bytes
    assert list(tmp_path.glob("*.bak")) == bak_files_before

    # 6. Verify v2 MCP client script runs identically AFTER upgrade
    after_mcp = await _run_v2_mcp_client_sequence(_make_stub_mcp_server())
    assert after_mcp == before_mcp

    # 7. Rollback from .bak -> byte-identical restoration of original v1 file
    rb = rollback_procedures_store(store_path, bak_path)
    assert rb["ok"] is True
    assert rb["status"] == "rolled_back"
    assert rb["restored_bytes"] == len(original_bytes)
    assert store_path.read_bytes() == original_bytes
    assert not list(tmp_path.glob("*.tmp"))


def test_upgrade_migration_negative_corrupt_store_preserved_untouched(tmp_path: Path):
    """Negative: truncated/corrupted JSON returns clean error, preserves exact original bytes untouched, and leaves 0 .tmp/.bak files."""
    cases = [
        ("truncated_json", b'{"invoice_submit_v1": {"name": "invoice_submit_v1", "steps": ['),
        ("non_object_root", b'["not", "a", "mapping"]\n'),
        ("invalid_entry", b'{"bad": {"name": "bad", "app_class": "chromium", "app_version": "1", "steps": [{"action_type": "activate", "extra": {"x": 100}}]}}'),
    ]
    for label, raw_bytes in cases:
        sub = tmp_path / label
        sub.mkdir()
        corrupt_path = sub / "procedures.json"
        corrupt_path.write_bytes(raw_bytes)

        res = migrate_procedures_store(corrupt_path)
        assert res["ok"] is False, f"{label}: expected failure, got {res}"
        assert res["status"] == "corrupt_store"
        assert res["backup_path"] is None
        assert res["error"]
        # Exact original corrupt bytes preserved untouched (never overwritten to {})
        assert corrupt_path.read_bytes() == raw_bytes
        # No .tmp or .bak leftovers
        assert not list(sub.glob("*.tmp")), f"{label}: leftover .tmp files"
        assert not list(sub.glob("*.bak")), f"{label}: unexpected .bak files"
