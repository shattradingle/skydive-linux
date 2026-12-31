"""Shared action validation, status contract (v2), and fail-fast batch semantics."""
from __future__ import annotations

import math
from typing import Any

from .predicates import validate_predicate_spec

CONTRACT_VERSION = "2"
CONTRACT_V3_VERSION = "3"

SUPPORTED_ACTION_TYPES: frozenset[str] = frozenset({
    "move", "click", "double_click", "right_click", "middle_click",
    "drag", "scroll", "text", "paste", "text_append", "press", "key",
    "hotkey", "hold", "release", "sleep", "wait", "clipboard_read",
    "focus_window", "switch_workspace", "launch", "vfs",
    "inspect", "stop", "finish", "confirm",
    "set_value", "activate", "ensure_checked", "wait_until",
    "select_option", "set_numeric", "grab_focus", "navigate", "read_value", "locate",
    "set_input_files", "terminal_run", "scroll_until",
    "cdp_extract_table", "cdp_batch_fill",
})

VALID_VFS_OPS: frozenset[str] = frozenset({"list", "read", "write", "append", "search", "patch"})
IRREVERSIBLE_ACTION_TYPES: frozenset[str] = frozenset({"launch", "submit", "delete", "send", "purchase"})
IDEMPOTENT_RECOVERY_ACTIONS: frozenset[str] = frozenset({"set_value", "ensure_checked"})
_COORD_FIELDS = ("x", "y", "dx", "dy", "from_x", "from_y", "to_x", "to_y")


def is_irreversible_action(cmd: dict[str, Any]) -> bool:
    """Return True when an action is irreversible and requires gating / zero automatic retries."""
    if not isinstance(cmd, dict):
        return False
    if bool(cmd.get("irreversible")):
        return True
    kind = str(cmd.get("type") or "").strip().lower()
    if kind in IRREVERSIBLE_ACTION_TYPES:
        return True
    if kind in ("press", "key") and str(cmd.get("key") or "").strip().lower() in ("enter", "return"):
        if bool(cmd.get("submit") or cmd.get("form_submit")):
            return True
    return False


def is_idempotent_recoverable(cmd: dict[str, Any]) -> bool:
    """Only readback-verified idempotent mutations (set_value, ensure_checked) may auto-retry once."""
    if not isinstance(cmd, dict) or is_irreversible_action(cmd):
        return False
    kind = str(cmd.get("type") or "").strip().lower()
    return kind in IDEMPOTENT_RECOVERY_ACTIONS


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
    if kind == "select_option" and not isinstance(cmd.get("option"), str) and not isinstance(cmd.get("index"), int):
        return False, "select_option requires string 'option' or int 'index'"
    if kind == "set_numeric" and not _is_finite_number(cmd.get("value")):
        return False, "set_numeric requires finite numeric 'value'"
    if kind == "wait_until":
        pred = cmd.get("predicate")
        if not isinstance(pred, str) or not pred.strip():
            return False, "wait_until requires non-empty string 'predicate'"
        return validate_predicate_spec(pred, cmd)
    if kind == "activate" and cmd.get("expect_predicate") is not None:
        exp = cmd.get("expect_predicate")
        if not isinstance(exp, str) or not exp.strip():
            return False, "activate 'expect_predicate' must be a non-empty string"
        return validate_predicate_spec(exp, cmd)
    if kind == "navigate" and (not isinstance(cmd.get("url"), str) or not cmd["url"].strip()):
        return False, "navigate requires non-empty string 'url'"
    if kind == "cdp_batch_fill":
        writes = cmd.get("writes")
        if not isinstance(writes, list) or not writes:
            return False, "cdp_batch_fill requires non-empty list 'writes'"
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
    route: str = "batch",
    observation_in: str = "",
    observation_out: str = "",
    predicate: str = "",
    planner_calls: int = 0,
    image_bytes: int = 0,
    elapsed_ms: float = 0.0,
) -> dict[str, Any]:
    """Build a uniform contract-v2 batch result with additive v3 receipt fields."""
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
        "verified": bool(ok and status == "verified"),
        "route": route,
        "observation_in": observation_in,
        "observation_out": observation_out,
        "predicate": predicate,
        "planner_calls": int(planner_calls),
        "image_bytes": int(image_bytes),
        "elapsed_ms": round(float(elapsed_ms), 3),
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


def make_job_receipt(
    *,
    ok: bool,
    status: str,
    route: str = "executor",
    verified: bool | None = None,
    observation_in: str = "",
    observation_out: str = "",
    predicate: str = "",
    planner_calls: int = 0,
    image_bytes: int = 0,
    elapsed_ms: float = 0.0,
    rolled_back: bool = False,
    seat_id: str = "host",
    retries: int = 0,
    error: str = "",
    reason: str = "",
    evidence: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Uniform Contract v3 transaction/job receipt across batch, agent, procedure, and router (T0031)."""
    is_verified = bool(ok and status == "verified") if verified is None else bool(verified)
    out: dict[str, Any] = {
        "contract_version": CONTRACT_V3_VERSION,
        "ok": bool(ok),
        "status": str(status),
        "verified": is_verified,
        "route": str(route or "none"),
        "seat_id": seat_id or "host",
        "observation_in": str(observation_in or ""),
        "observation_out": str(observation_out or ""),
        "predicate": str(predicate or ""),
        "planner_calls": int(planner_calls),
        "image_bytes": int(image_bytes),
        "elapsed_ms": round(float(elapsed_ms), 3),
        "rolled_back": bool(rolled_back),
        "retries": int(retries),
    }
    if evidence:
        out["evidence"] = dict(evidence)
    if error:
        out["error"] = str(error)
    if reason:
        out["reason"] = str(reason)
    if extra:
        for k, v in extra.items():
            if k not in out:
                out[k] = v
    return out


def make_v3_receipt(
    *,
    ok: bool,
    status: str,
    route: str,
    attempts: list[dict[str, Any]],
    planner_calls: int = 0,
    image_bytes: int = 0,
    seat_id: str = "host",
    evidence: dict[str, Any] | None = None,
    error: str = "",
    elapsed_ms: float = 0.0,
    observation_in: str = "",
    observation_out: str = "",
    predicate: str = "",
    rolled_back: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a uniform Contract v3 routed action receipt with cost & fallback provenance."""
    out: dict[str, Any] = {
        "contract_version": CONTRACT_V3_VERSION,
        "ok": ok,
        "status": status,
        "verified": bool(ok and status == "verified"),
        "route": route,
        "seat_id": seat_id or "host",
        "observation_in": str(observation_in or ""),
        "observation_out": str(observation_out or ""),
        "predicate": str(predicate or ""),
        "attempts": attempts,
        "planner_calls": int(planner_calls),
        "image_bytes": int(image_bytes),
        "elapsed_ms": round(float(elapsed_ms), 3),
        "rolled_back": bool(rolled_back),
        "evidence": dict(evidence) if evidence else {},
    }
    if error:
        out["error"] = error
    if extra:
        for k, v in extra.items():
            if k not in out:
                out[k] = v
    return out
