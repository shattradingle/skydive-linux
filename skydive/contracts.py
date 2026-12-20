"""Shared action validation, status contract (v2), and fail-fast batch semantics."""
from __future__ import annotations

import math
from typing import Any

CONTRACT_VERSION = "2"

SUPPORTED_ACTION_TYPES: frozenset[str] = frozenset({
    "move", "click", "double_click", "right_click", "middle_click",
    "drag", "scroll", "text", "paste", "text_append", "press", "key",
    "hotkey", "hold", "release", "sleep", "wait", "clipboard_read",
    "focus_window", "switch_workspace", "launch", "vfs",
    "inspect", "stop", "finish", "confirm",
    "set_value", "activate", "ensure_checked", "wait_until",
})

VALID_VFS_OPS: frozenset[str] = frozenset({"list", "read", "write", "append", "search", "patch"})
IRREVERSIBLE_ACTION_TYPES: frozenset[str] = frozenset({"launch", "submit"})
_COORD_FIELDS = ("x", "y", "dx", "dy", "from_x", "from_y", "to_x", "to_y")


def _is_finite_number(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v))


def _validate_kind_fields(kind: str, cmd: dict[str, Any]) -> tuple[bool, str]:
    if kind == "vfs":
        op = str(cmd.get("op", "list"))
        if op not in VALID_VFS_OPS:
            return False, f"unknown vfs op: {op}"
        if op in {"read", "write", "append", "patch"} and not cmd.get("path"):
            return False, f"vfs {op} requires 'path'"
        if op == "patch" and ("old" not in cmd or "new" not in cmd):
            return False, "vfs patch requires 'old' and 'new'"
        return True, ""
    if kind in {"text", "paste", "text_append"} and cmd.get("text") is not None and not isinstance(cmd["text"], str):
        return False, f"{kind} 'text' must be a string"
    if kind == "set_value" and not isinstance(cmd.get("value"), str):
        return False, "set_value requires string 'value'"
    if kind == "ensure_checked" and "checked" in cmd and not isinstance(cmd["checked"], bool):
        return False, "ensure_checked 'checked' must be a boolean"
    if kind == "wait_until" and (not isinstance(cmd.get("predicate"), str) or not cmd["predicate"].strip()):
        return False, "wait_until requires non-empty string 'predicate'"
    return True, ""


def validate_action(cmd: Any) -> tuple[bool, str]:
    """Preflight a single action dict before execution."""
    if not isinstance(cmd, dict):
        return False, "action must be a JSON object"
    raw_type = cmd.get("type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        return False, "action missing string 'type'"
    kind = raw_type.strip().lower()
    if kind not in SUPPORTED_ACTION_TYPES:
        return False, f"unknown action type: {kind}"
    for coord in _COORD_FIELDS:
        if cmd.get(coord) is not None and not _is_finite_number(cmd[coord]):
            return False, f"{kind} has non-finite coordinate '{coord}'"
    if ("x" in cmd) != ("y" in cmd):
        return False, f"{kind} requires both 'x' and 'y'"
    return _validate_kind_fields(kind, cmd)


def validate_batch(actions: Any) -> tuple[bool, int | None, str]:
    """Preflight every action in a batch before any side effect occurs."""
    if not isinstance(actions, list):
        return False, 0, "actions must be a list"
    for idx, act in enumerate(actions):
        ok, err = validate_action(act)
        if not ok:
            return False, idx, err
    return True, None, ""


def make_batch_result(
    *,
    ok: bool,
    status: str,
    results: list[dict[str, Any]],
    total_actions: int,
    failed_step: int | None = None,
    completed_prefix: int | None = None,
    error: str | None = None,
    interrupted: bool = False,
    reason: str | None = None,
) -> dict[str, Any]:
    """Build a uniform contract-v2 batch result across MCP, HTTP, and window runners."""
    if completed_prefix is None:
        completed_prefix = total_actions if ok else (failed_step if failed_step is not None else 0)
    if failed_step is not None and not ok:
        if len(results) <= failed_step:
            skipped_suffix = total_actions - completed_prefix
        else:
            skipped_suffix = max(0, total_actions - failed_step - 1)
    else:
        skipped_suffix = max(0, total_actions - completed_prefix)

    out: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "ok": ok,
        "status": status,
        "failed_step": failed_step,
        "completed_prefix": completed_prefix,
        "skipped_suffix": skipped_suffix,
        "rolled_back": False,
        "results": results,
    }
    if error:
        out["error"] = error
    if interrupted:
        out["interrupted"] = True
    if reason:
        out["reason"] = reason
    return out
