"""Unified Semantic Action Router with strict semantic-first fallback ladder.

Priority ladder:
  ipc_cli -> browser_cdp -> atspi_direct -> visual_tracked -> visual_pointed -> vlm_fallback

Ambiguity/Protection Stop Rule:
  If a higher-priority semantic adapter returns `ambiguous`, `protected`, `blocked`, or `failed`,
  routing HALTS immediately — NEVER silently falling through to blind pixel clicking.
  Fallthrough is ONLY allowed on `unsupported`, `absent`, or `unavailable`.
"""
from __future__ import annotations

import inspect
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .contracts import make_v3_receipt, validate_action
from .input_guard import UserInputConflict
from .predicates import PredicateContext, confirm_activation
from .timing import monotonic_ms

LADDER_ORDER: tuple[str, ...] = (
    "ipc_cli",
    "browser_cdp",
    "atspi_direct",
    "visual_tracked",
    "visual_pointed",
    "vlm_fallback",
)
_LADDER_INDEX: dict[str, int] = {name: i for i, name in enumerate(LADDER_ORDER)}

SEMANTIC_ADAPTERS: frozenset[str] = frozenset({"ipc_cli", "browser_cdp", "atspi_direct"})
VISUAL_ADAPTERS: frozenset[str] = frozenset({"visual_tracked", "visual_pointed", "vlm_fallback"})
VALID_ROUTER_MODES: frozenset[str] = frozenset({"auto", "semantic_only", "vlm_only"})

HALT_STATUSES: frozenset[str] = frozenset({"ambiguous", "protected", "blocked", "failed", "unverified"})
FALLTHROUGH_STATUSES: frozenset[str] = frozenset({"unsupported", "absent", "unavailable"})
SUCCESS_STATUSES: frozenset[str] = frozenset({"verified", "ok", "completed_unverified", "executed_unverified"})


@dataclass
class ActionContext:
    """Per-call execution context passed to every ActionAdapter."""

    seat_id: str = "host"
    app_filter: str | None = None
    window: dict[str, Any] | None = None
    cdp_url: str | None = None
    runtime: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ActionAdapter(Protocol):
    """Pluggable adapter interface for the semantic-first fallback ladder."""

    name: str

    def supports(self, intent: dict[str, Any], ctx: ActionContext) -> bool:
        ...

    def execute(self, intent: dict[str, Any], ctx: ActionContext) -> Any:
        ...


def _normalize_mode(mode: str | None) -> str:
    raw = mode if mode is not None else os.environ.get("SEATBOX_ROUTER_MODE", "auto")
    clean = (raw or "auto").strip().lower()
    if clean not in VALID_ROUTER_MODES:
        raise ValueError(f"invalid_router_mode:{raw!r}; expected one of {sorted(VALID_ROUTER_MODES)}")
    return clean


class ActionRouter:
    """Executes intents across registered ActionAdapters in strict semantic-first priority."""

    def __init__(
        self,
        adapters: Sequence[ActionAdapter] | None = None,
        *,
        mode: str | None = None,
        allow_unavailable_cdp_fallback: bool = False,
    ) -> None:
        self._allow_unavailable_cdp_fallback = allow_unavailable_cdp_fallback
        self._explicit_mode = _normalize_mode(mode) if mode is not None else None
        self._adapters: dict[str, ActionAdapter] = {}
        if adapters:
            for adapter in adapters:
                self.register(adapter)

    @property
    def mode(self) -> str:
        return self._explicit_mode if self._explicit_mode is not None else _normalize_mode(None)

    def register(self, adapter: ActionAdapter) -> None:
        name = str(getattr(adapter, "name", "") or "").strip()
        if not name:
            raise ValueError("adapter must define non-empty 'name'")
        self._adapters[name] = adapter

    def unregister(self, name: str) -> ActionAdapter | None:
        return self._adapters.pop(name, None)

    def get_adapter(self, name: str) -> ActionAdapter | None:
        return self._adapters.get(name)

    def ordered_adapters(self, *, mode: str | None = None) -> list[ActionAdapter]:
        eff_mode = _normalize_mode(mode) if mode is not None else self.mode
        items = list(self._adapters.values())
        items.sort(key=lambda a: (_LADDER_INDEX.get(a.name, 50), a.name))
        if eff_mode == "semantic_only":
            return [a for a in items if a.name in SEMANTIC_ADAPTERS]
        if eff_mode == "vlm_only":
            return [a for a in items if a.name in VISUAL_ADAPTERS]
        return items

    async def execute(
        self,
        intent: dict[str, Any],
        ctx: ActionContext | None = None,
        *,
        mode: str | None = None,
    ) -> dict[str, Any]:
        t0 = monotonic_ms()
        eff_ctx = ctx or ActionContext()
        eff_mode = _normalize_mode(mode) if mode is not None else self.mode

        valid, verr = validate_action(intent)
        if not valid:
            return make_v3_receipt(
                ok=False,
                status="failed",
                route="none",
                attempts=[],
                seat_id=eff_ctx.seat_id,
                error=verr,
                elapsed_ms=monotonic_ms() - t0,
            )

        executor = getattr(eff_ctx.runtime, "executor", None)
        policy = getattr(executor, "policy", None)
        if policy is not None:
            allowed, reason = policy.check_command(intent, isolated=getattr(eff_ctx.runtime, "seat", None) is not None)
            if not allowed:
                return make_v3_receipt(ok=False, status="blocked", route="none", attempts=[],
                                       seat_id=eff_ctx.seat_id, error=f"policy_denied:{reason}")
        baton = getattr(eff_ctx.runtime, "baton", None)
        if baton is not None:
            allowed, reason = baton.check_agent_allowed()
            if not allowed:
                return make_v3_receipt(ok=False, status="blocked", route="none", attempts=[],
                                       seat_id=eff_ctx.seat_id, error=reason)
        adapters = self.ordered_adapters(mode=eff_mode)
        attempts: list[dict[str, Any]] = []
        total_planner_calls = 0
        total_image_bytes = 0
        last_status = "unsupported"
        last_error = f"no_adapter_handled:{intent.get('type')}"

        review = getattr(executor, "_review_action", None)
        for adapter in adapters:
            if not adapter.supports(intent, eff_ctx):
                attempts.append({
                    "adapter": adapter.name,
                    "status": "unsupported",
                    "reason": "supports_false",
                    "elapsed_ms": 0.0,
                })
                continue

            if review is not None:
                rejection = await review(intent)
                if rejection is not None:
                    return make_v3_receipt(
                        ok=False, status="blocked", route="none", attempts=attempts, seat_id=eff_ctx.seat_id,
                        error=rejection["error"], extra={"cancelled": rejection["cancelled"]},
                    )
                review = None

            at0 = monotonic_ms()
            try:
                check = None
                if str(intent.get("type", "")).strip().lower() == "activate" and intent.get("expect_predicate"):
                    if executor is not None:
                        check = executor._predicate_context(prev_window_addr=executor._active_window_addr() or "")
                        if eff_ctx.cdp_url:
                            check.cdp_url = eff_ctx.cdp_url
                    else:
                        check = PredicateContext(
                            cdp_url=eff_ctx.cdp_url or getattr(adapter, "default_cdp_url", None),
                            browser=adapter if adapter.name == "browser_cdp" else None,
                            ax=getattr(adapter, "ax", None),
                        )
                raw_res = adapter.execute(intent, eff_ctx)
                res = await raw_res if inspect.isawaitable(raw_res) else raw_res
                if check is not None and isinstance(res, dict):
                    await confirm_activation(intent, res, check)
            except UserInputConflict:
                raise
            except Exception as exc:
                # Third-party errors can include selector text, local paths and DOM content.
                # A mutation may already have happened. Stop without trying another adapter.
                res = {"ok": False, "status": "failed", "error": f"{adapter.name}:{type(exc).__name__}"}
            a_ms = round(monotonic_ms() - at0, 3)

            if not isinstance(res, dict):
                res = {"ok": False, "status": "failed", "error": f"invalid_adapter_result:{type(res).__name__}"}

            status = str(res.get("status") or ("completed_unverified" if res.get("ok") else "failed")).strip().lower()
            err = str(res.get("error") or "")
            p_calls = int(res.get("planner_calls", 0) or 0)
            i_bytes = int(res.get("image_bytes", 0) or 0)
            total_planner_calls += p_calls
            total_image_bytes += i_bytes

            attempt_entry: dict[str, Any] = {
                "adapter": adapter.name,
                "status": status,
                "elapsed_ms": a_ms,
                "planner_calls": p_calls,
                "image_bytes": i_bytes,
            }
            if err:
                attempt_entry["error"] = err
            attempts.append(attempt_entry)

            if status in HALT_STATUSES:
                # Strict Ambiguity/Protection Stop Rule: NEVER fall through to blind pixel clicking!
                return make_v3_receipt(
                    ok=False,
                    status=status,
                    route=adapter.name,
                    attempts=attempts,
                    planner_calls=total_planner_calls,
                    image_bytes=total_image_bytes,
                    seat_id=eff_ctx.seat_id,
                    predicate=str(res.get("predicate") or ""),
                    evidence=res.get("evidence") if isinstance(res.get("evidence"), dict) else {},
                    error=err or f"{adapter.name}:{status}",
                    elapsed_ms=monotonic_ms() - t0,
                    extra={"router_mode": eff_mode},
                )

            if status in SUCCESS_STATUSES and res.get("ok") is True:
                final_status = "completed_unverified" if status == "ok" else status
                return make_v3_receipt(
                    ok=True,
                    status=final_status,
                    route=adapter.name,
                    attempts=attempts,
                    planner_calls=total_planner_calls,
                    image_bytes=total_image_bytes,
                    seat_id=eff_ctx.seat_id,
                    predicate=str(res.get("predicate") or ""),
                    evidence=res.get("evidence") if isinstance(res.get("evidence"), dict) else {},
                    elapsed_ms=monotonic_ms() - t0,
                    extra={"router_mode": eff_mode},
                )

            if status in SUCCESS_STATUSES:
                status = "failed"
                err = err or "adapter_returned_conflicting_status"
            if status in FALLTHROUGH_STATUSES:
                last_status = status
                if err:
                    last_error = err
                # A missing browser control must never redirect a named action
                # into another app. Electron can use its scoped AX provider
                # when there was no CDP connection to inspect in the first place.
                if (adapter.name == "browser_cdp" and not intent.get("visual_target")
                        and status in ("absent", "unavailable")
                        and not (status == "unavailable" and self._allow_unavailable_cdp_fallback)):
                    break
                continue

            # Unknown non-fallthrough status halts safely rather than clicking blindly
            return make_v3_receipt(
                ok=False,
                status=status,
                route=adapter.name,
                attempts=attempts,
                planner_calls=total_planner_calls,
                image_bytes=total_image_bytes,
                seat_id=eff_ctx.seat_id,
                evidence=res.get("evidence") if isinstance(res.get("evidence"), dict) else {},
                error=err or f"unexpected_status:{status}",
                elapsed_ms=monotonic_ms() - t0,
                extra={"router_mode": eff_mode},
            )

        return make_v3_receipt(
            ok=False,
            status=last_status,
            route="none",
            attempts=attempts,
            planner_calls=total_planner_calls,
            image_bytes=total_image_bytes,
            seat_id=eff_ctx.seat_id,
            error=last_error,
            elapsed_ms=monotonic_ms() - t0,
            extra={"router_mode": eff_mode},
        )
