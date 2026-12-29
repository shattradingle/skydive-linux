"""Hierarchical Planner + Bounded Visual-Motor Micro-Loop Orchestrator.

Execution order:
  1. Matching non-invalidated Procedure in ProcedureStore -> 0 VLM calls via ProcedureRunner.
  2. Structured semantic intents -> ActionRouter (0 VLM calls when handled semantically).
  3. Bounded visual-motor micro-loop (`micro_max_turns`, `stall_limit`, `max_replans`) ->
     routes semantic actions through ActionRouter when present, recovers from procedure drift
     in <=2 turns, NEVER auto-retries irreversible action failures, and optionally auto-compiles
     verified traces via TraceCompiler into ProcedureStore for future 0-VLM replay.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .compiler import CompileError, TraceCompiler
from .contracts import CONTRACT_VERSION, is_irreversible_action
from .procedures import Procedure, ProcedureRunner, ProcedureStore
from .router import ActionContext, ActionRouter
from .telemetry import TaskTrace
from .timing import monotonic_ms

SEMANTIC_INTENT_TYPES: frozenset[str] = frozenset({
    "set_value",
    "activate",
    "ensure_checked",
    "wait_until",
    "select_option",
    "set_numeric",
    "navigate",
    "grab_focus",
})


@dataclass
class HierarchicalConfig:
    micro_max_turns: int = 6
    stall_limit: int = 3
    max_replans: int = 1
    auto_compile: bool = False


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


class HierarchicalPlanner:
    """High-level outcome planner that tries compiled procedures & semantic routing before VLM."""

    def __init__(
        self,
        *,
        procedure_store: ProcedureStore | None = None,
        router: ActionRouter | None = None,
        compiler: TraceCompiler | None = None,
        config: HierarchicalConfig | None = None,
    ) -> None:
        self.procedure_store = procedure_store
        self.router = router
        self.compiler = compiler or TraceCompiler()
        self.config = config or HierarchicalConfig()

    def find_matching_procedure(
        self,
        *,
        procedure_name: str | None = None,
        app_class: str = "",
        goal: str = "",
    ) -> Procedure | None:
        """Return a matching non-invalidated procedure if one exists in ProcedureStore."""
        if self.procedure_store is None:
            return None
        if procedure_name:
            proc = self.procedure_store.get(procedure_name)
            if proc is not None and not proc.drift_invalidated:
                return proc
            return None
        # Fallback match: exact procedure name equals slugified goal, optionally filtered by app_class
        goal_l = (goal or "").strip().lower()
        for name in self.procedure_store.list_names():
            proc = self.procedure_store.get(name)
            if proc is None or proc.drift_invalidated:
                continue
            if app_class and proc.app_class and proc.app_class.lower() != app_class.lower():
                continue
            if name.lower() == goal_l:
                return proc
        return None

    async def execute_intents(
        self,
        intents: list[dict[str, Any]],
        *,
        ctx: ActionContext,
        executor: Any,
        trace: TaskTrace,
    ) -> dict[str, Any]:
        """Dispatch structured outcome-level intents via ActionRouter (or executor fallback)."""
        results: list[dict[str, Any]] = []
        total_planner_calls = 0
        total_image_bytes = 0
        routes_used: list[str] = []
        all_verified = bool(intents)

        for idx, intent in enumerate(intents):
            if self.router is not None:
                res = await self.router.execute(intent, ctx)
            else:
                res = await executor.execute(intent)
            results.append(res)
            trace.record_action(intent, res, turn=0)
            total_planner_calls += int(res.get("planner_calls", 0) or 0)
            total_image_bytes += int(res.get("image_bytes", 0) or 0)
            if res.get("route"):
                routes_used.append(str(res["route"]))
            if not res.get("ok"):
                return {
                    "ok": False,
                    "status": str(res.get("status") or "failed"),
                    "failed_index": idx,
                    "failed_intent": intent,
                    "failed_irreversible": is_irreversible_command(intent, res),
                    "error": str(res.get("error") or res.get("status") or "intent_failed"),
                    "results": results,
                    "planner_calls": total_planner_calls,
                    "image_bytes": total_image_bytes,
                    "routes": routes_used,
                }
            if res.get("status") != "verified":
                all_verified = False

        return {
            "ok": True,
            "status": "verified" if all_verified else "executed_unverified",
            "results": results,
            "planner_calls": total_planner_calls,
            "image_bytes": total_image_bytes,
            "routes": routes_used,
        }

    def maybe_compile_trace(
        self,
        trace: TaskTrace,
        *,
        procedure_name: str | None,
        app_class: str,
        app_version: str,
        param_map: dict[str, str] | None = None,
        prerequisites: list[dict[str, Any]] | None = None,
        canary_literals: tuple[str, ...] = (),
    ) -> str | None:
        """Attempt to distill a verified TaskTrace into ProcedureStore; return compiled name or None."""
        if self.procedure_store is None or not procedure_name:
            return None
        try:
            proc = self.compiler.compile_and_save(
                trace,
                self.procedure_store,
                name=procedure_name,
                app_class=app_class or "desktop",
                app_version=app_version or "1",
                param_map=param_map,
                prerequisites=prerequisites,
                canary_literals=canary_literals,
            )
            return proc.name
        except (CompileError, ValueError):
            return None

    async def run(
        self,
        agent: Any,
        goal: str,
        *,
        on_event: Any = None,
        trace: TaskTrace,
        procedure_name: str | None = None,
        params: dict[str, Any] | None = None,
        intents: list[dict[str, Any]] | None = None,
        auto_compile: bool = False,
        app_class: str = "",
        app_version: str = "",
        param_map: dict[str, str] | None = None,
        prerequisites: list[dict[str, Any]] | None = None,
        seat_id: str = "host",
        cdp_url: str | None = None,
        window: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run hierarchical execution: ProcedureStore -> ActionRouter intents -> bounded VLM micro-loop."""
        t0 = monotonic_ms()
        eff_params = dict(params or {})
        eff_auto_compile = bool(auto_compile or self.config.auto_compile)
        drift_note = ""
        replan_count = 0

        # ------------------------------------------------------------------
        # Tier 1: Matching non-invalidated Procedure in ProcedureStore (0 VLM)
        # ------------------------------------------------------------------
        matched_proc = self.find_matching_procedure(
            procedure_name=procedure_name,
            app_class=app_class,
            goal=goal,
        )
        if matched_proc is not None:
            runner = ProcedureRunner(executor=agent.executor, router=self.router)
            proc_ctx = ActionContext(
                seat_id=seat_id,
                window=window,
                cdp_url=cdp_url,
                runtime=agent._rt,
            )
            proc_res = await runner.run(
                matched_proc,
                params=eff_params,
                current_app_class=app_class or matched_proc.app_class,
                current_app_version=app_version or matched_proc.app_version,
                ctx=proc_ctx,
            )
            if self.procedure_store is not None:
                try:
                    self.procedure_store.save(matched_proc)
                except ValueError:
                    pass
            trace.record_event("procedure_attempt", {
                "procedure": matched_proc.name,
                "ok": proc_res.get("ok"),
                "status": proc_res.get("status"),
                "fallback_to_planner": proc_res.get("fallback_to_planner"),
            })
            if proc_res.get("ok"):
                status = proc_res["status"]
                trace.record_event("task_end", {"ok": True, "status": status, "route": "procedure", "attempts": 0})
                return {
                    "contract_version": CONTRACT_VERSION,
                    "ok": True,
                    "finished": True,
                    "verified": status == "verified",
                    "status": status,
                    "route": "procedure",
                    "procedure": matched_proc.name,
                    "compiled_procedure": None,
                    "planner_calls": 0,
                    "reason": f"procedure:{matched_proc.name}",
                    "blocker": "",
                    "attempts": 0,
                    "micro_turns": 0,
                    "replan_count": 0,
                    "drift_recovered": False,
                    "last_checked_state": {},
                    "last_results": proc_res.get("results", []),
                    "timing": agent.timing.summary(),
                    "metrics": trace.summary(),
                    "vfs_files": agent.vfs.list(),
                    "elapsed_ms": round(monotonic_ms() - t0, 2),
                }

            # Check if the failed procedure step was irreversible -> NEVER auto-replan!
            failed_step_idx = proc_res.get("failed_step")
            failed_step_irrev = False
            if isinstance(failed_step_idx, int) and 0 <= failed_step_idx < len(matched_proc.steps):
                fstep = matched_proc.steps[failed_step_idx]
                fcmd = {"type": fstep.action_type, **fstep.extra}
                fstep_res = None
                presults = proc_res.get("results")
                if isinstance(presults, list) and failed_step_idx < len(presults):
                    fstep_res = presults[failed_step_idx]
                failed_step_irrev = is_irreversible_command(fcmd, fstep_res or proc_res)
            if failed_step_irrev or not proc_res.get("fallback_to_planner"):
                status = str(proc_res.get("status") or "failed")
                reason = str(proc_res.get("drift_reason") or proc_res.get("error") or status)
                trace.record_event("task_end", {"ok": False, "status": status, "route": "procedure", "attempts": 0})
                return {
                    "contract_version": CONTRACT_VERSION,
                    "ok": False,
                    "finished": False,
                    "verified": False,
                    "status": status,
                    "route": "procedure",
                    "procedure": matched_proc.name,
                    "compiled_procedure": None,
                    "planner_calls": 0,
                    "reason": reason,
                    "blocker": reason,
                    "attempts": 0,
                    "micro_turns": 0,
                    "replan_count": 0,
                    "drift_recovered": False,
                    "last_checked_state": {},
                    "last_results": proc_res.get("results", []),
                    "timing": agent.timing.summary(),
                    "metrics": trace.summary(),
                    "vfs_files": agent.vfs.list(),
                    "elapsed_ms": round(monotonic_ms() - t0, 2),
                }

            # Recoverable drift (e.g., renamed button or version mismatch) -> count 1 replan and fall through
            if self.config.max_replans <= 0:
                status = str(proc_res.get("status") or "drift_invalidated")
                reason = str(proc_res.get("drift_reason") or proc_res.get("error") or "drift_replan_budget_exhausted")
                trace.record_event("task_end", {"ok": False, "status": status, "route": "procedure", "attempts": 0})
                return {
                    "contract_version": CONTRACT_VERSION,
                    "ok": False,
                    "finished": False,
                    "verified": False,
                    "status": status,
                    "route": "procedure",
                    "procedure": matched_proc.name,
                    "compiled_procedure": None,
                    "planner_calls": 0,
                    "reason": reason,
                    "blocker": reason,
                    "attempts": 0,
                    "micro_turns": 0,
                    "replan_count": 0,
                    "drift_recovered": False,
                    "last_checked_state": {},
                    "last_results": proc_res.get("results", []),
                    "timing": agent.timing.summary(),
                    "metrics": trace.summary(),
                    "vfs_files": agent.vfs.list(),
                    "elapsed_ms": round(monotonic_ms() - t0, 2),
                }
            replan_count = 1
            drift_note = (
                f"Previous procedure '{matched_proc.name}' invalidated due to drift "
                f"({proc_res.get('status')}: {proc_res.get('drift_reason') or proc_res.get('error', '')}). "
                "Inspect current UI and complete the goal."
            )

        # ------------------------------------------------------------------
        # Tier 2: Structured outcome-level intents via ActionRouter (0 VLM)
        # ------------------------------------------------------------------
        if intents and not drift_note:
            ctx = ActionContext(
                seat_id=seat_id,
                window=window,
                cdp_url=cdp_url,
                runtime=agent._rt,
            )
            ires = await self.execute_intents(intents, ctx=ctx, executor=agent.executor, trace=trace)
            if ires["ok"]:
                compiled_name: str | None = None
                if eff_auto_compile and ires["status"] == "verified":
                    compiled_name = self.maybe_compile_trace(
                        trace,
                        procedure_name=procedure_name,
                        app_class=app_class,
                        app_version=app_version,
                        param_map=param_map,
                        prerequisites=prerequisites,
                        canary_literals=tuple(str(v) for v in eff_params.values() if isinstance(v, str) and len(v) >= 3),
                    )
                trace.record_event("task_end", {"ok": True, "status": ires["status"], "route": "semantic_router", "attempts": 0})
                return {
                    "contract_version": CONTRACT_VERSION,
                    "ok": True,
                    "finished": True,
                    "verified": ires["status"] == "verified",
                    "status": ires["status"],
                    "route": "semantic_router",
                    "procedure": None,
                    "compiled_procedure": compiled_name,
                    "planner_calls": int(ires["planner_calls"]),
                    "reason": "semantic_intents_verified" if ires["status"] == "verified" else "intents_dispatched",
                    "blocker": "",
                    "attempts": 0,
                    "micro_turns": 0,
                    "replan_count": 0,
                    "drift_recovered": False,
                    "last_checked_state": {},
                    "last_results": ires["results"],
                    "timing": agent.timing.summary(),
                    "metrics": trace.summary(),
                    "vfs_files": agent.vfs.list(),
                    "elapsed_ms": round(monotonic_ms() - t0, 2),
                }
            if ires.get("failed_irreversible"):
                reason = str(ires.get("error") or ires["status"])
                trace.record_event("task_end", {"ok": False, "status": ires["status"], "route": "semantic_router", "attempts": 0})
                return {
                    "contract_version": CONTRACT_VERSION,
                    "ok": False,
                    "finished": False,
                    "verified": False,
                    "status": ires["status"],
                    "route": "semantic_router",
                    "procedure": None,
                    "compiled_procedure": None,
                    "planner_calls": int(ires["planner_calls"]),
                    "reason": reason,
                    "blocker": reason,
                    "attempts": 0,
                    "micro_turns": 0,
                    "replan_count": 0,
                    "drift_recovered": False,
                    "last_checked_state": {},
                    "last_results": ires["results"],
                    "timing": agent.timing.summary(),
                    "metrics": trace.summary(),
                    "vfs_files": agent.vfs.list(),
                    "elapsed_ms": round(monotonic_ms() - t0, 2),
                }
            # Recoverable semantic miss -> hand off to bounded visual-motor micro-loop
            if self.config.max_replans > 0:
                replan_count = 1
                drift_note = f"Semantic step {ires['failed_index']} failed ({ires['status']}: {ires['error']}). Recover via UI."

        # ------------------------------------------------------------------
        # Tier 3: Bounded Visual-Motor Micro-Loop
        # ------------------------------------------------------------------
        micro_goal = f"{goal}\n[Planner note: {drift_note}]" if drift_note else goal
        remaining_replans = max(0, self.config.max_replans - replan_count)
        micro_res = await agent._run_visual_loop(
            micro_goal,
            on_event=on_event,
            trace=trace,
            max_turns=min(agent.config.max_turns, self.config.micro_max_turns),
            stall_limit=self.config.stall_limit,
            max_replans=remaining_replans,
            seat_id=seat_id,
            cdp_url=cdp_url,
            window=window,
        )
        total_replans = replan_count + int(micro_res.get("replan_count", 0))
        micro_res["replan_count"] = total_replans
        micro_res["micro_turns"] = int(micro_res.get("attempts", 0))
        micro_res["planner_calls"] = int(micro_res.get("metrics", {}).get("vlm_calls", 0))
        micro_res["route"] = "visual_micro_loop"
        micro_res["procedure"] = matched_proc.name if matched_proc is not None else None
        micro_res["drift_recovered"] = bool(drift_note and micro_res.get("ok"))

        compiled_name = None
        if eff_auto_compile and micro_res.get("ok") and micro_res.get("verified"):
            compiled_name = self.maybe_compile_trace(
                trace,
                procedure_name=procedure_name,
                app_class=app_class,
                app_version=app_version,
                param_map=param_map,
                prerequisites=prerequisites,
                canary_literals=tuple(str(v) for v in eff_params.values() if isinstance(v, str) and len(v) >= 3),
            )
        micro_res["compiled_procedure"] = compiled_name
        return micro_res
