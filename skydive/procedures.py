"""Parameterized reusable desktop procedures without screenshots, input values, or fixed coordinates."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .contracts import CONTRACT_VERSION
from .executor import DesktopExecutor
from .input_guard import UserInputConflict
from .timing import monotonic_ms

_FORBIDDEN_COORD_KEYS = frozenset({"x", "y", "from", "to", "from_x", "from_y", "to_x", "to_y"})
_FORBIDDEN_IMAGE_KEYS = frozenset({"jpeg", "jpeg_b64", "image", "image_url", "screenshot", "pixels"})
_FORBIDDEN_LITERAL_KEYS = frozenset({"value", "text", "password", "secret"})
_ALLOWED_STEP_ACTIONS = frozenset({"set_value", "activate", "ensure_checked", "wait_until", "press", "hotkey"})


@dataclass
class ProcedureStep:
    action_type: str
    target: str = ""
    param_key: str = ""
    predicate: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Procedure:
    name: str
    app_class: str
    app_version: str
    steps: list[ProcedureStep]
    prerequisites: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = "1"
    success_count: int = 0
    drift_invalidated: bool = False


def validate_procedure(proc: Procedure) -> tuple[bool, str]:
    """Enforce no fixed coordinates, no screenshots, and no hardcoded input values."""
    if not proc.name or not proc.app_class or not proc.app_version:
        return False, "procedure requires name, app_class, and app_version"
    if not proc.steps:
        return False, "procedure requires at least one step"
    for idx, step in enumerate(proc.steps):
        atype = step.action_type.strip().lower()
        if atype not in _ALLOWED_STEP_ACTIONS:
            return False, f"step {idx}: unsupported procedure action {atype!r}"
        keys = {str(k).lower() for k in step.extra}
        if keys & _FORBIDDEN_COORD_KEYS:
            return False, f"step {idx}: fixed coordinates are forbidden in reusable procedures"
        if keys & _FORBIDDEN_IMAGE_KEYS:
            return False, f"step {idx}: screenshots/image data are forbidden in reusable procedures"
        if keys & _FORBIDDEN_LITERAL_KEYS:
            return False, f"step {idx}: literal input values are forbidden; use param_key"
        if atype == "set_value" and not step.param_key:
            return False, f"step {idx}: set_value requires param_key"
    return True, ""


class ProcedureStore:
    """JSON persistence for validated parameterized procedures."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _load_all(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    def save(self, proc: Procedure) -> None:
        ok, err = validate_procedure(proc)
        if not ok:
            raise ValueError(f"invalid procedure: {err}")
        data = self._load_all()
        data[proc.name] = asdict(proc)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, name: str) -> Procedure | None:
        raw = self._load_all().get(name)
        if not isinstance(raw, dict):
            return None
        steps = [ProcedureStep(**s) for s in raw.get("steps", [])]
        return Procedure(
            name=str(raw["name"]),
            app_class=str(raw["app_class"]),
            app_version=str(raw["app_version"]),
            steps=steps,
            prerequisites=list(raw.get("prerequisites", [])),
            schema_version=str(raw.get("schema_version", "1")),
            success_count=int(raw.get("success_count", 0)),
            drift_invalidated=bool(raw.get("drift_invalidated", False)),
        )

    def list_names(self) -> list[str]:
        return sorted(self._load_all().keys())


def _receipt(proc_name: str, t0: float, *, ok: bool, status: str, fallback: bool, **extra: Any) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "ok": ok,
        "status": status,
        "procedure": proc_name,
        "planner_calls": 0,
        "fallback_to_planner": fallback,
        "elapsed_ms": round(monotonic_ms() - t0, 2),
        **extra,
    }


def _build_step_command(step: ProcedureStep, params: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    cmd: dict[str, Any] = {"type": step.action_type, **step.extra}
    if step.target:
        cmd["target"] = step.target
    if step.predicate:
        key = "predicate" if step.action_type == "wait_until" else "expect_predicate"
        cmd[key] = step.predicate
    if not step.param_key:
        return cmd, ""
    if step.param_key not in params:
        return None, f"missing_param:{step.param_key}"
    pval = params[step.param_key]
    if step.action_type == "set_value":
        cmd["value"] = str(pval)
    elif step.action_type == "ensure_checked":
        cmd["checked"] = bool(pval)
    elif step.action_type == "press":
        cmd["key"] = str(pval)
    else:
        cmd["target"] = str(pval)
    return cmd, ""


class ProcedureRunner:
    """Replays parameterized procedures with zero planner calls, drift detection, and visible stop control."""

    def __init__(self, executor: DesktopExecutor) -> None:
        self.executor = executor

    def _check_preconditions(
        self,
        proc: Procedure,
        current_app_class: str,
        current_app_version: str,
    ) -> str:
        if proc.drift_invalidated or current_app_class != proc.app_class or current_app_version != proc.app_version:
            proc.drift_invalidated = True
            return f"app_mismatch:{current_app_class}@{current_app_version}_vs_{proc.app_class}@{proc.app_version}"
        for pre in proc.prerequisites:
            pred = str(pre.get("predicate", ""))
            if not pred or not self.executor._eval_predicate(pred, pre):
                proc.drift_invalidated = True
                return f"prerequisite_failed:{pred}"
        return ""

    async def run(
        self,
        proc: Procedure,
        *,
        params: dict[str, Any] | None = None,
        current_app_class: str,
        current_app_version: str,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        t0 = monotonic_ms()
        ok, err = validate_procedure(proc)
        if not ok:
            return _receipt(proc.name, t0, ok=False, status="failed", fallback=True, error=err)
        if cancel_event is not None and cancel_event.is_set():
            await self.executor.release_all()
            return _receipt(proc.name, t0, ok=False, status="interrupted", fallback=False, reason="cancelled_by_user")
        drift = self._check_preconditions(proc, current_app_class, current_app_version)
        if drift:
            return _receipt(proc.name, t0, ok=False, status="blocked", fallback=True, drift_reason=drift)

        results: list[dict[str, Any]] = []
        verified_steps = 0
        for idx, step in enumerate(proc.steps):
            if cancel_event is not None and cancel_event.is_set():
                await self.executor.release_all()
                return _receipt(
                    proc.name, t0, ok=False, status="interrupted", fallback=False,
                    completed_prefix=idx, skipped_suffix=len(proc.steps) - idx,
                    rolled_back=False, results=results, reason="cancelled_by_user",
                )
            cmd, cmd_err = _build_step_command(step, params or {})
            if cmd is None:
                return _receipt(proc.name, t0, ok=False, status="failed", fallback=True, error=cmd_err)
            try:
                res = await self.executor.execute(cmd)
            except UserInputConflict as exc:
                return _receipt(
                    proc.name, t0, ok=False, status="interrupted", fallback=False,
                    completed_prefix=idx, skipped_suffix=len(proc.steps) - idx,
                    rolled_back=False, reason=str(exc),
                )
            results.append(res)
            if not res.get("ok"):
                st = str(res.get("status") or "failed")
                if st in ("absent", "ambiguous", "unverified", "unsupported"):
                    proc.drift_invalidated = True
                return _receipt(
                    proc.name, t0, ok=False, status=st, fallback=True,
                    failed_step=idx, completed_prefix=idx, skipped_suffix=len(proc.steps) - idx - 1,
                    rolled_back=False, drift_reason=str(res.get("error") or st), results=results,
                )
            if res.get("status") == "verified":
                verified_steps += 1

        proc.success_count += 1
        final_status = "verified" if verified_steps == len(proc.steps) else "executed_unverified"
        return _receipt(
            proc.name, t0, ok=True, status=final_status, fallback=False,
            steps_verified=verified_steps, total_steps=len(proc.steps), results=results,
        )
