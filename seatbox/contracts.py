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
})

VALID_VFS_OPS: frozenset[str] = frozenset({"list", "read", "write", "append", "search", "patch"})
IRREVERSIBLE_ACTION_TYPES: frozenset[str] = frozenset({"launch", "terminal_run", "submit", "delete", "send", "purchase"})
IDEMPOTENT_RECOVERY_ACTIONS: frozenset[str] = frozenset({"set_value", "ensure_checked"})
_COORD_FIELDS = ("x", "y", "dx", "dy", "step_dy", "from_x", "from_y", "to_x", "to_y")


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


def is_irreversible_command(cmd: dict[str, Any], result: dict[str, Any] | None = None) -> bool:
    """True when an action must never be automatically retried/replanned on failure."""
    ctype = str(cmd.get("type") or "").strip().lower()
    if is_irreversible_action(cmd):
        return True
    if ctype in ("press", "key") and str(cmd.get("key") or "").strip().lower() in ("enter", "return"):
        return True
    if isinstance(result, dict):
        if bool(result.get("irreversible")):
            return True
        err = str(result.get("error") or result.get("reason") or result.get("skipped") or "")
        if "policy_denied" in err or "irreversible" in err:
            return True
    return False


def can_replan_after(status: str, *, irreversible: bool) -> bool:
    """Only pre-dispatch misses can safely hand control back to the planner."""
    return not irreversible and status in {"absent", "unsupported"}


def is_idempotent_recoverable(cmd: dict[str, Any]) -> bool:
    """Only readback-verified idempotent mutations (set_value, ensure_checked) may auto-retry once."""
    if not isinstance(cmd, dict) or is_irreversible_action(cmd):
        return False
    kind = str(cmd.get("type") or "").strip().lower()
    return kind in IDEMPOTENT_RECOVERY_ACTIONS


def _is_finite_number(v: Any) -> bool:
    try:
        return type(v) in (int, float) and math.isfinite(v)
    except OverflowError:
        return False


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
    if kind == "drag":
        for field in ("from", "to"):
            if field in cmd:
                pair = cmd[field]
                if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(map(_is_finite_number, pair)):
                    return False, f"drag '{field}' must be a finite x/y pair"
            elif field == "to" or f"{field}_x" in cmd or f"{field}_y" in cmd:
                if f"{field}_x" not in cmd or f"{field}_y" not in cmd:
                    return False, f"drag requires both '{field}_x' and '{field}_y'"
    if kind == "select_option":
        if "index" in cmd:
            if type(cmd["index"]) is not int or cmd["index"] < 0 or "option" in cmd:
                return False, "select_option requires one non-negative index or a string option"
        elif not isinstance(cmd.get("option"), str):
            return False, "select_option requires string 'option' or int 'index'"
    if kind in ("press", "key", "hotkey"):
        keys = cmd.get("keys") or cmd.get("key") or (cmd.get("name") if kind == "hotkey" else None)
        if isinstance(keys, str):
            keys = [keys]
        if not isinstance(keys, list) or not keys or any(not isinstance(k, str) or not k for k in keys):
            return False, f"{kind} requires a key or list of keys"
    if kind == "set_numeric" and not _is_finite_number(cmd.get("value")):
        return False, "set_numeric requires finite numeric 'value'"
    if kind == "set_input_files":
        files = cmd.get("files", cmd.get("path"))
        if isinstance(files, str):
            files = [files]
        if not isinstance(files, list) or not files or any(not isinstance(f, str) or not f.strip() for f in files):
            return False, "set_input_files requires a non-empty path or list of files"
    if kind == "terminal_run" and not str(cmd.get("command") or cmd.get("text") or "").strip():
        return False, "terminal_run requires 'command'"
    if kind == "locate" and not any(cmd.get(key) for key in ("description", "target", "visual_target")):
        return False, "locate requires a description or target"
    if kind == "scroll_until":
        if cmd.get("predicate"):
            return validate_predicate_spec(cmd["predicate"], cmd)
        if not (cmd.get("target") or cmd.get("selector")):
            return False, "scroll_until requires predicate, target, or selector"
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
        if coord in cmd and not _is_finite_number(cmd[coord]):
            return False, f"{kind} has non-finite coordinate '{coord}'"
    if ("x" in cmd) != ("y" in cmd):
        return False, f"{kind} requires both 'x' and 'y'"
    for key in ("timeout_ms", "poll_ms", "hold_ms", "duration_ms", "ms", "interval_ms", "settle_ms", "verify_poll_ms"):
        if key in cmd and (not _is_finite_number(cmd[key]) or not 0 <= cmd[key] <= 300_000):
            return False, f"{kind} invalid duration '{key}'"
    for key in ("frame", "iframe", "role", "target", "selector", "visual_target", "description", "app", "command", "url", "url_contains", "button", "name", "speed", "coord_space"):
        if key in cmd and cmd[key] is not None and not isinstance(cmd[key], str):
            return False, f"{kind} requires string '{key}'"
    for key in ("exact", "irreversible", "copy_selection"):
        if key in cmd and type(cmd[key]) is not bool:
            return False, f"{kind} requires boolean '{key}'"
    for key in ("element_id", "page_index", "limit", "offset"):
        if key in cmd and (type(cmd[key]) is not int or cmd[key] < 0):
            return False, f"{kind} invalid integer '{key}'"
    for key, maximum in (("count", 100), ("max_steps", 1000), ("max_scrolls", 1000), ("verify_retries", 100)):
        if key in cmd and (type(cmd[key]) is not int or not 1 <= cmd[key] <= maximum):
            return False, f"{kind} invalid repeat count '{key}'"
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
    if results:
        planner_calls = planner_calls or sum(int(step.get("planner_calls") or 0) for step in results)
        image_bytes = image_bytes or sum(int(step.get("image_bytes") or 0) for step in results)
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
    """Uniform Contract v3 transaction/job receipt across batch, agent, procedure, and router."""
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
