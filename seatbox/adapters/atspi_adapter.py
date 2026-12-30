"""Full Direct AT-SPI2 Semantic Adapter.

Supports zero-pixel, zero-keyboard, zero-clipboard mutations across:
  - `set_value`      -> Atspi.EditableText.set_text_contents + exact local text readback
  - `activate`       -> Atspi.Action.do_action(0)
  - `ensure_checked` -> Atspi.Action.do_action(0) + fresh checked-state readback
  - `select_option`  -> Atspi.Selection.select_child + is_child_selected readback
  - `set_numeric`    -> Atspi.Value.set_current_value + bounds guard + numeric readback
  - `grab_focus`     -> Atspi.Component.grab_focus + focused-state readback
"""
from __future__ import annotations

from typing import Any

from ..ax_tree import AXTreeDiffer, SemanticActionResult
from ..router import ActionContext

ATSPI_SUPPORTED_INTENTS: frozenset[str] = frozenset({
    "set_value",
    "read_value",
    "activate",
    "ensure_checked",
    "select_option",
    "set_numeric",
    "grab_focus",
})


class AtspiSemanticAdapter:
    """ActionRouter adapter executing direct AT-SPI2 semantic mutations with verified readback."""

    name: str = "atspi_direct"

    def __init__(self, ax: AXTreeDiffer | None = None) -> None:
        self.ax = ax

    def _resolve_ax(self, ctx: ActionContext) -> AXTreeDiffer | None:
        if self.ax is not None:
            return self.ax
        if ctx.runtime is not None and getattr(ctx.runtime, "ax", None) is not None:
            return ctx.runtime.ax
        return AXTreeDiffer()

    def supports(self, intent: dict[str, Any], ctx: ActionContext) -> bool:
        kind = str(intent.get("type") or "").strip().lower()
        if kind not in ATSPI_SUPPORTED_INTENTS:
            return False
        if intent.get("visual_target") or any(intent.get(k) is not None for k in (
            "selector", "page_index", "frame", "iframe", "url_contains",
        )):
            return False
        return self._resolve_ax(ctx) is not None

    @staticmethod
    def _wrap_result(res: SemanticActionResult) -> dict[str, Any]:
        return {
            "ok": res.ok,
            "status": res.status,
            "route": res.route or "atspi_direct",
            "role": res.role,
            "name": res.name,
            "match_count": res.match_count,
            "error": res.error,
            "evidence": dict(res.evidence),
            "planner_calls": 0,
            "image_bytes": 0,
        }

    @staticmethod
    def _node_has_degenerate_bounds(ax: AXTreeDiffer, *, target_name: str | None, element_id: int | None) -> bool:
        """Detect GTK4/Qt6 AT-SPI nodes reporting degenerate (0,0) bounds so callers never misclick (0,0)."""
        node = None
        if element_id is not None:
            node = ax.get_element(int(element_id))
        elif target_name:
            tl = str(target_name).strip().lower()
            for n in ax.all_nodes():
                if n.name.strip().lower() == tl:
                    node = n
                    break
        if node is None:
            return False
        if not getattr(node, "bounds_valid", True):
            return True
        b = getattr(node, "bounds", None)
        if b is None:
            return True
        x, y, w, h = b
        return (x == 0 and y == 0) or w <= 0 or h <= 0

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        ax = self._resolve_ax(ctx)
        if ax is None:
            return {"ok": False, "status": "unavailable", "error": "no_ax_tree", "planner_calls": 0, "image_bytes": 0}

        kind = str(intent.get("type") or "").strip().lower()
        app_filter = intent.get("app") or ctx.app_filter
        target_name = intent.get("target") or intent.get("name")
        element_id = intent.get("element_id")
        degenerate = self._node_has_degenerate_bounds(ax, target_name=target_name, element_id=element_id)

        if kind == "read_value":
            rb = ax.read_editable_value(
                app_filter=app_filter, target_name=target_name, element_id=element_id, require_focused=False,
            )
            if rb.truncated:
                return {"ok": False, "status": "failed", "error": "truncated_readback"}
            if rb.status not in ("ok", "empty"):
                return {"ok": False, "status": rb.status, "error": rb.error or "readback_unavailable"}
            return {"ok": True, "status": "verified", "evidence": {"value": rb.value, "char_count": rb.char_count}}

        if kind == "set_value":
            val = str(intent.get("value", ""))
            req_focused = bool(intent.get("require_focused", False))
            res = ax.set_editable_text(
                value=val,
                app_filter=app_filter,
                target_name=target_name,
                element_id=element_id,
                require_focused=req_focused,
            )
            if not res.ok:
                out = self._wrap_result(res)
                if degenerate and out["status"] == "unsupported":
                    out["evidence"]["degenerate_bounds"] = True
                    out["error"] = out["error"] or "degenerate_bounds_needs_window_crop"
                return out
            # Independent exact local readback before certifying status='verified'
            rb = ax.read_editable_value(
                app_filter=app_filter,
                target_name=target_name,
                element_id=element_id,
                require_focused=False,
            )
            if rb.status in ("ok", "empty") and not rb.truncated and rb.value == val:
                ev: dict[str, Any] = {
                    "exact_value_match": True,
                    "readback_status": rb.status,
                    "char_count": rb.char_count,
                }
                if degenerate:
                    ev["degenerate_bounds_bypassed"] = True
                return {
                    "ok": True,
                    "status": "verified",
                    "route": "atspi_editable_text",
                    "role": res.role,
                    "name": res.name,
                    "match_count": res.match_count,
                    "evidence": ev,
                    "planner_calls": 0,
                    "image_bytes": 0,
                }
            return {
                "ok": False,
                "status": "failed",
                "route": "atspi_editable_text",
                "role": res.role,
                "name": res.name,
                "error": f"value_readback_mismatch:status={rb.status}",
                "evidence": {"exact_value_match": False, "readback_status": rb.status},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if kind == "activate":
            res = ax.do_default_action(
                app_filter=app_filter,
                target_name=target_name,
                element_id=element_id,
            )
            if res.ok:
                res.status = "completed_unverified"
                res.evidence = {"dispatched": True, "role": res.role, "name": res.name}
                if degenerate:
                    res.evidence["degenerate_bounds_bypassed"] = True
            elif degenerate and res.status == "unsupported":
                res.evidence = {"degenerate_bounds": True, "never_click_origin": True}
                res.error = "degenerate_bounds_needs_window_crop"
            return self._wrap_result(res)

        if kind == "ensure_checked":
            checked = bool(intent.get("checked", True))
            res = ax.ensure_checked_state(
                checked=checked,
                app_filter=app_filter,
                target_name=target_name,
                element_id=element_id,
            )
            return self._wrap_result(res)

        if kind == "select_option":
            res = ax.select_option(
                option=intent.get("option"),
                index=intent.get("index"),
                app_filter=app_filter,
                target_name=target_name,
                element_id=element_id,
            )
            return self._wrap_result(res)

        if kind == "set_numeric":
            res = ax.set_numeric_value(
                value=float(intent["value"]),
                app_filter=app_filter,
                target_name=target_name,
                element_id=element_id,
            )
            return self._wrap_result(res)

        if kind == "grab_focus":
            res = ax.grab_focus(
                app_filter=app_filter,
                target_name=target_name,
                element_id=element_id,
            )
            return self._wrap_result(res)

        return {"ok": False, "status": "unsupported", "error": f"unsupported_intent:{kind}", "planner_calls": 0, "image_bytes": 0}
