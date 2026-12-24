"""AT-SPI2 + Hyprland Accessibility Tree extractor with stable compact element IDs,
structural diffing, and exact untrimmed local text readback.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger(__name__)

PROTECTED_ROLES: frozenset[str] = frozenset({"password text"})
PROTECTED_STATES: frozenset[str] = frozenset({"protected", "secret"})
EDITABLE_ROLES: frozenset[str] = frozenset({"entry", "text", "spin button", "combo box", "password text"})


@dataclass
class ReadbackResult:
    """Exact untrimmed local readback for an editable accessibility control."""

    status: str  # "ok" | "empty" | "protected" | "inaccessible" | "truncated" | "absent" | "ambiguous" | "unavailable"
    value: str | None = None
    char_count: int = 0
    truncated: bool = False
    focused: bool = False
    editable: bool = False
    role: str = ""
    name: str = ""
    bounds: tuple[int, int, int, int] | None = None
    bounds_valid: bool = False
    match_count: int = 1
    error: str = ""


@dataclass
class AXNode:
    elem_id: int
    native_key: str
    role: str
    name: str
    value: str
    states: tuple[str, ...]
    bounds: tuple[int, int, int, int] | None  # x, y, w, h
    depth: int
    raw_value: str | None = None
    protected: bool = False
    bounds_valid: bool = True

    def center(self) -> tuple[int, int] | None:
        if not self.bounds or not self.bounds_valid:
            return None
        x, y, w, h = self.bounds
        if w <= 0 or h <= 0:
            return None
        return (x + w // 2, y + h // 2)

    def render_line(self) -> str:
        indent = "  " * min(self.depth, 8)
        parts = [f"[{self.elem_id}] {self.role}"]
        if self.name:
            parts.append(f'"{self.name[:80]}"')
        if self.protected:
            parts.append("val=<protected>")
        elif self.value and self.value != self.name:
            parts.append(f"val={self.value[:60]!r}")
        if self.states:
            parts.append(f"({','.join(self.states)})")
        if self.bounds:
            x, y, w, h = self.bounds
            parts.append(f"@{x},{y},{w}x{h}")
        return indent + " ".join(parts)

    def signature(self) -> tuple:
        return (self.role, self.name, "<protected>" if self.protected else self.value, self.states, self.bounds)


INTERESTING_ROLES = {
    "push button", "toggle button", "check box", "radio button", "menu item",
    "menu", "menu bar", "text", "entry", "password text", "combo box",
    "link", "page tab", "list item", "table cell", "tree item", "slider",
    "spin button", "heading", "label", "frame", "dialog", "alert",
    "document web", "tool bar", "scroll bar", "icon", "image",
}

KEEP_STATES = {
    "focused", "selected", "checked", "expanded", "collapsed",
    "editable", "sensitive", "active", "pressed", "disabled",
    "protected", "secret", "showing", "visible",
}


def _is_protected(role: str, states: tuple[str, ...] | list[str]) -> bool:
    if role.lower() in PROTECTED_ROLES:
        return True
    return any(s.lower() in PROTECTED_STATES for s in states)


def _load_atspi() -> tuple[Any | None, str]:
    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
        return Atspi, ""
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        return None, str(exc)


def _iter_atspi_apps(desktop: Any, app_filter: str | None) -> Iterator[tuple[str, Any]]:
    n_apps = desktop.get_child_count()
    for i in range(n_apps):
        app = desktop.get_child_at_index(i)
        if not app:
            continue
        aname = (app.get_name() or "").strip()
        if app_filter and app_filter.lower() not in aname.lower():
            continue
        yield aname, app


def _extract_atspi_bounds(atspi_mod: Any, acc: Any, label: str = "") -> tuple[int, int, int, int] | None:
    try:
        ci = acc.get_component_iface()
        if ci:
            ext = ci.get_extents(atspi_mod.CoordType.SCREEN)
            if ext.width > 0 and ext.height > 0:
                return (int(ext.x), int(ext.y), int(ext.width), int(ext.height))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _log.debug("AT-SPI component iface failed at %s: %s", label, exc)
    return None


def _read_atspi_text(atspi_mod: Any, text_iface: Any, max_chars: int = 65536) -> tuple[str, int, bool]:
    """Read exact untrimmed text using explicit Atspi.Text.get_text to avoid PyGObject dispatch bug."""
    nch = int(text_iface.get_character_count())
    if nch <= 0:
        return "", 0, False
    truncated = nch > max_chars
    limit = min(nch, max_chars)
    text_cls = getattr(atspi_mod, "Text", None)
    get_text_fn = getattr(text_cls, "get_text", None) if text_cls is not None else None
    raw = get_text_fn(text_iface, 0, limit) if callable(get_text_fn) else text_iface.get_text(0, limit)
    return ("" if raw is None else str(raw)), nch, truncated


def _detect_degenerate_origin(bounds_list: list[tuple[int, int, int, int] | None]) -> bool:
    """Detect Sway/GTK AT-SPI sessions where every control reports origin (0, 0)."""
    non_null = [b for b in bounds_list if b is not None and b[2] > 0 and b[3] > 0]
    if len(non_null) < 2:
        return False
    return all(b[0] == 0 and b[1] == 0 for b in non_null)


def _node_to_readback(node: AXNode, *, require_focused: bool) -> ReadbackResult:
    focused = "focused" in node.states
    editable = ("editable" in node.states) or (node.role.lower() in EDITABLE_ROLES)
    if node.protected:
        return ReadbackResult(
            status="protected", value=None, focused=focused, editable=editable,
            role=node.role, name=node.name, bounds=node.bounds, bounds_valid=node.bounds_valid,
        )
    if not editable:
        return ReadbackResult(
            status="inaccessible", value=None, focused=focused, editable=False,
            role=node.role, name=node.name, bounds=node.bounds, bounds_valid=node.bounds_valid,
            error="not_editable",
        )
    val = "" if node.raw_value is None else node.raw_value
    return ReadbackResult(
        status="empty" if val == "" else "ok",
        value=val,
        char_count=len(val),
        focused=focused if not require_focused else focused,
        editable=True,
        role=node.role,
        name=node.name,
        bounds=node.bounds,
        bounds_valid=node.bounds_valid,
    )


def _read_editable_candidate(
    atspi_mod: Any,
    acc: Any,
    role: str,
    name: str,
    states: list[str],
    bounds: tuple[int, int, int, int] | None,
    max_chars: int,
) -> ReadbackResult:
    focused = "focused" in states
    if _is_protected(role, states):
        return ReadbackResult(
            status="protected", value=None, focused=focused, editable=True,
            role=role, name=name, bounds=bounds,
        )
    try:
        ti = acc.get_text_iface()
        if ti is None:
            return ReadbackResult(
                status="inaccessible", focused=focused, editable=True,
                role=role, name=name, bounds=bounds, error="no_text_interface",
            )
        val, nch, truncated = _read_atspi_text(atspi_mod, ti, max_chars=max_chars)
        st_label = "truncated" if truncated else ("empty" if nch == 0 else "ok")
        return ReadbackResult(
            status=st_label, value=val, char_count=nch, truncated=truncated,
            focused=focused, editable=True, role=role, name=name, bounds=bounds,
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _log.debug("AT-SPI editable readback failed for %s: %s", name, exc)
        return ReadbackResult(
            status="inaccessible", focused=focused, editable=True,
            role=role, name=name, bounds=bounds, error=str(exc),
        )


class AXTreeDiffer:
    """Maintains stable compact decimal IDs, structural diffs, and exact local readback."""

    def __init__(self, max_nodes: int = 500, max_depth: int = 16, max_children: int = 120) -> None:
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.max_children = max_children
        self._native_to_id: dict[str, int] = {}
        self._id_to_node: dict[int, AXNode] = {}
        self._next_id: int = 1
        self._prev_snapshot: dict[int, AXNode] = {}
        self.revision: int = 0
        self._exact_reader: Callable[..., ReadbackResult] | None = None
        self._snapshot_provider: Callable[..., dict[str, Any]] | None = None

    def set_exact_reader(self, reader: Callable[..., ReadbackResult] | None) -> None:
        """Inject a local exact-readback function (used by fixtures and custom app adapters)."""
        self._exact_reader = reader

    def set_snapshot_provider(self, provider: Callable[..., dict[str, Any]] | None) -> None:
        """Inject a snapshot provider for headless fixtures and custom desktop adapters."""
        self._snapshot_provider = provider

    def _alloc_id(self, native_key: str) -> int:
        if native_key in self._native_to_id:
            return self._native_to_id[native_key]
        eid = self._next_id
        self._next_id += 1
        self._native_to_id[native_key] = eid
        return eid

    def get_element(self, elem_id: int) -> AXNode | None:
        return self._id_to_node.get(elem_id)

    def all_nodes(self) -> list[AXNode]:
        return list(self._id_to_node.values())

    def reset(self) -> None:
        self._native_to_id.clear()
        self._id_to_node.clear()
        self._prev_snapshot.clear()
        self._next_id = 1
        self.revision = 0

    def ingest_nodes(self, raw_nodes: list[dict[str, Any]], disable_diff: bool = False, *, truncated: bool = False) -> dict[str, Any]:
        """Ingest raw node dicts, assign stable IDs, and return full render or structural diff."""
        was_truncated = truncated or len(raw_nodes) > self.max_nodes
        sliced = raw_nodes[: self.max_nodes]
        bounds_list = [tuple(r["bounds"]) if r.get("bounds") else None for r in sliced]
        degenerate_origins = _detect_degenerate_origin(bounds_list)
        current: dict[int, AXNode] = {}
        ordered: list[AXNode] = []

        for r, bnd in zip(sliced, bounds_list, strict=True):
            nk = str(r["native_key"])
            eid = self._alloc_id(nk)
            role = str(r.get("role", ""))
            states = tuple(sorted(str(s).lower() for s in r.get("states", ())))
            prot = bool(r.get("protected")) or _is_protected(role, states)
            raw_val_in = r.get("raw_value", r.get("value", ""))
            raw_val = None if prot else ("" if raw_val_in is None else str(raw_val_in))
            disp_val = "" if raw_val is None else raw_val.strip()
            b_valid = bool(bnd and bnd[2] > 0 and bnd[3] > 0 and not degenerate_origins)
            node = AXNode(
                elem_id=eid, native_key=nk, role=role,
                name=str(r.get("name", "")).strip(), value=disp_val,
                states=states, bounds=bnd, depth=int(r.get("depth", 0)),
                raw_value=raw_val, protected=prot, bounds_valid=b_valid,
            )
            current[eid] = node
            ordered.append(node)

        self._id_to_node = current
        self.revision += 1
        out = self._diff_or_full(current, ordered, disable_diff=disable_diff, bounds_valid=not degenerate_origins)
        out["truncated"] = was_truncated
        return out

    def _diff_or_full(
        self,
        current: dict[int, AXNode],
        ordered: list[AXNode],
        *,
        disable_diff: bool,
        bounds_valid: bool,
    ) -> dict[str, Any]:
        if disable_diff or not self._prev_snapshot:
            self._prev_snapshot = dict(current)
            return {
                "mode": "full", "revision": self.revision, "bounds_valid": bounds_valid,
                "count": len(ordered), "text": "\n".join(n.render_line() for n in ordered),
            }

        prev = self._prev_snapshot
        added = [n for eid, n in current.items() if eid not in prev]
        removed = [eid for eid in prev if eid not in current]
        changed = [n for eid, n in current.items() if eid in prev and prev[eid].signature() != n.signature()]
        self._prev_snapshot = dict(current)

        if not added and not removed and not changed:
            return {
                "mode": "diff", "revision": self.revision, "bounds_valid": bounds_valid,
                "unchanged": True, "count": len(ordered), "text": "(AX tree unchanged)",
            }

        lines: list[str] = []
        if added:
            lines.append("+ ADDED:")
            lines.extend("  " + n.render_line() for n in added)
        if changed:
            lines.append("~ CHANGED:")
            lines.extend("  " + n.render_line() for n in changed)
        if removed:
            lines.append("- REMOVED IDs: " + ",".join(str(x) for x in removed[:40]))
        return {
            "mode": "diff", "revision": self.revision, "bounds_valid": bounds_valid,
            "unchanged": False, "added": len(added), "changed": len(changed),
            "removed": len(removed), "count": len(ordered), "text": "\n".join(lines),
        }

    def read_from_snapshot(
        self,
        *,
        target_name: str | None = None,
        element_id: int | None = None,
        require_focused: bool = False,
    ) -> ReadbackResult:
        """Read exact untrimmed value from the latest ingested AX snapshot."""
        nodes = list(self._id_to_node.values())
        if element_id is not None:
            node = self._id_to_node.get(int(element_id))
            matches = [node] if node is not None else []
        elif target_name:
            tl = target_name.strip().lower()
            editable_nodes = [n for n in nodes if n.role.lower() in EDITABLE_ROLES or "editable" in n.states]
            matches = [n for n in editable_nodes if n.name.lower() == tl] or [n for n in editable_nodes if tl in n.name.lower()]
        else:
            matches = [n for n in nodes if "focused" in n.states and (n.role.lower() in EDITABLE_ROLES or "editable" in n.states)]

        if not matches:
            return ReadbackResult(status="absent", match_count=0, error="target_not_found")
        if len(matches) > 1:
            return ReadbackResult(status="ambiguous", match_count=len(matches), error="multiple_matching_targets")
        assert matches[0] is not None
        return _node_to_readback(matches[0], require_focused=require_focused)

    def read_editable_value(
        self,
        *,
        app_filter: str | None = None,
        target_name: str | None = None,
        element_id: int | None = None,
        require_focused: bool = True,
        max_chars: int = 65536,
    ) -> ReadbackResult:
        """Perform a fresh exact local readback of an editable field via AT-SPI2 (or injected reader)."""
        if self._exact_reader is not None:
            return self._exact_reader(
                app_filter=app_filter, target_name=target_name, element_id=element_id,
                require_focused=require_focused, max_chars=max_chars,
            )

        atspi_mod, err = _load_atspi()
        if atspi_mod is None:
            return ReadbackResult(status="unavailable", error=f"atspi_unavailable: {err}")
        desktop = atspi_mod.get_desktop(0)
        if not desktop:
            return ReadbackResult(status="unavailable", error="atspi_desktop_unavailable")

        target_native_key: str | None = None
        if element_id is not None:
            known = self._id_to_node.get(int(element_id))
            if known is None:
                return ReadbackResult(status="absent", match_count=0, error=f"element_id_not_found:{element_id}")
            target_native_key = known.native_key

        candidates: list[ReadbackResult] = []
        exact_candidates: list[ReadbackResult] = []
        all_bounds: list[tuple[int, int, int, int] | None] = []
        tl = target_name.strip().lower() if target_name else ""

        def walk(acc: Any, path: str, depth: int) -> None:
            if depth > self.max_depth or acc is None or len(candidates) >= 128:
                return
            try:
                role = (acc.get_role_name() or "").lower()
                name = (acc.get_name() or "").strip()
                native_key = f"{path}:{role}:{name[:32]}"
                states_set = acc.get_state_set()
                states = [st.value_nick.lower() for st in states_set.get_states()] if states_set else []
                bounds = _extract_atspi_bounds(atspi_mod, acc, name)
                if bounds:
                    all_bounds.append(bounds)
                editable = ("editable" in states) or (role in EDITABLE_ROLES)
                if target_native_key is not None:
                    if native_key == target_native_key:
                        if editable:
                            cand = _read_editable_candidate(atspi_mod, acc, role, name, states, bounds, max_chars)
                        else:
                            cand = ReadbackResult(
                                status="inaccessible", focused=("focused" in states), editable=False,
                                role=role, name=name, bounds=bounds, error="not_editable",
                            )
                        exact_candidates.append(cand)
                        candidates.append(cand)
                        return
                elif editable:
                    nl = name.lower()
                    if tl:
                        if nl == tl:
                            cand = _read_editable_candidate(atspi_mod, acc, role, name, states, bounds, max_chars)
                            exact_candidates.append(cand)
                            candidates.append(cand)
                        elif tl in nl:
                            candidates.append(_read_editable_candidate(atspi_mod, acc, role, name, states, bounds, max_chars))
                    elif "focused" in states or not require_focused:
                        candidates.append(_read_editable_candidate(atspi_mod, acc, role, name, states, bounds, max_chars))
                for idx in range(min(acc.get_child_count(), self.max_children)):
                    walk(acc.get_child_at_index(idx), f"{path}/{idx}", depth + 1)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _log.debug("AT-SPI editable walk failed at depth %d: %s", depth, exc)

        for aname, app in _iter_atspi_apps(desktop, app_filter):
            walk(app, f"app[{aname}]", 0)

        if exact_candidates:
            candidates = exact_candidates

        self.revision += 1
        if not candidates:
            return ReadbackResult(status="absent", match_count=0, error="no_matching_editable_node")
        if len(candidates) > 1:
            focused_only = [c for c in candidates if c.focused]
            if len(focused_only) == 1 and not target_name:
                candidates = focused_only
            else:
                return ReadbackResult(status="ambiguous", match_count=len(candidates), error="multiple_matching_editable_nodes")

        chosen = candidates[0]
        degenerate = _detect_degenerate_origin(all_bounds)
        chosen.bounds_valid = bool(chosen.bounds and chosen.bounds[2] > 0 and chosen.bounds[3] > 0 and not degenerate)
        return chosen

    def snapshot_atspi(self, app_filter: str | None = None, disable_diff: bool = False) -> dict[str, Any]:
        """Extract live AT-SPI2 accessibility tree on Linux (safe fallback if AT-SPI2 unavailable)."""
        if self._snapshot_provider is not None:
            return self._snapshot_provider(app_filter=app_filter, disable_diff=disable_diff)

        atspi_mod, err = _load_atspi()
        if atspi_mod is None:
            return {"mode": "unavailable", "error": err, "text": ""}
        desktop = atspi_mod.get_desktop(0)
        if not desktop:
            return {"mode": "empty", "count": 0, "text": ""}

        raw: list[dict[str, Any]] = []
        was_truncated = False

        def walk(acc: Any, path: str, depth: int) -> None:
            nonlocal was_truncated
            if len(raw) >= self.max_nodes:
                was_truncated = True
                return
            if depth > self.max_depth or acc is None:
                return
            try:
                role = (acc.get_role_name() or "").lower()
                name = (acc.get_name() or "").strip()
                states_set = acc.get_state_set()
                states = [st.value_nick.lower() for st in states_set.get_states() if st.value_nick.lower() in KEEP_STATES] if states_set else []
                prot = _is_protected(role, states)
                val = ""
                if not prot:
                    try:
                        ti = acc.get_text_iface()
                        if ti:
                            val, _, _ = _read_atspi_text(atspi_mod, ti, max_chars=4096)
                    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                        _log.debug("AT-SPI text iface failed at %s: %s", path, exc)
                bounds = _extract_atspi_bounds(atspi_mod, acc, path)
                if role in INTERESTING_ROLES and (name or val or bounds or prot):
                    raw.append({
                        "native_key": f"{path}:{role}:{name[:32]}",
                        "role": role, "name": name, "value": val,
                        "raw_value": None if prot else val,
                        "protected": prot, "states": states, "bounds": bounds, "depth": depth,
                    })
                child_count = acc.get_child_count()
                if child_count > self.max_children:
                    was_truncated = True
                for idx in range(min(child_count, self.max_children)):
                    if len(raw) >= self.max_nodes:
                        was_truncated = True
                        break
                    walk(acc.get_child_at_index(idx), f"{path}/{idx}", depth + 1)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _log.debug("AT-SPI node walk failed at %s: %s", path, exc)

        for aname, app in _iter_atspi_apps(desktop, app_filter):
            walk(app, f"app[{aname}]", 0)

        return self.ingest_nodes(raw, disable_diff=disable_diff, truncated=was_truncated)
