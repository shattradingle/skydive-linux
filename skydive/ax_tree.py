"""AT-SPI2 + Hyprland Accessibility Tree extractor with stable compact element IDs
and structural diffing with stable compact element IDs.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger(__name__)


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

    def center(self) -> tuple[int, int] | None:
        if not self.bounds:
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
        if self.value and self.value != self.name:
            parts.append(f"val={self.value[:60]!r}")
        if self.states:
            parts.append(f"({','.join(self.states)})")
        if self.bounds:
            x, y, w, h = self.bounds
            parts.append(f"@{x},{y},{w}x{h}")
        return indent + " ".join(parts)

    def signature(self) -> tuple:
        return (self.role, self.name, self.value, self.states, self.bounds)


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
}


class AXTreeDiffer:
    """Maintains stable compact decimal IDs and computes compact diffs between snapshots."""

    def __init__(self, max_nodes: int = 180) -> None:
        self.max_nodes = max_nodes
        self._native_to_id: dict[str, int] = {}
        self._id_to_node: dict[int, AXNode] = {}
        self._next_id: int = 1
        self._prev_snapshot: dict[int, AXNode] = {}

    def _alloc_id(self, native_key: str) -> int:
        if native_key in self._native_to_id:
            return self._native_to_id[native_key]
        eid = self._next_id
        self._next_id += 1
        self._native_to_id[native_key] = eid
        return eid

    def get_element(self, elem_id: int) -> AXNode | None:
        return self._id_to_node.get(elem_id)

    def reset(self) -> None:
        self._native_to_id.clear()
        self._id_to_node.clear()
        self._prev_snapshot.clear()
        self._next_id = 1

    def ingest_nodes(self, raw_nodes: list[dict[str, Any]], disable_diff: bool = False) -> dict[str, Any]:
        """Ingest raw node dicts, assign stable IDs, and return full render or structural diff."""
        current: dict[int, AXNode] = {}
        ordered: list[AXNode] = []

        for r in raw_nodes[: self.max_nodes]:
            nk = str(r["native_key"])
            eid = self._alloc_id(nk)
            node = AXNode(
                elem_id=eid,
                native_key=nk,
                role=str(r.get("role", "")),
                name=str(r.get("name", "")).strip(),
                value=str(r.get("value", "")).strip(),
                states=tuple(sorted(r.get("states", ()))),
                bounds=tuple(r["bounds"]) if r.get("bounds") else None,
                depth=int(r.get("depth", 0)),
            )
            current[eid] = node
            ordered.append(node)

        self._id_to_node = current

        if disable_diff or not self._prev_snapshot:
            self._prev_snapshot = dict(current)
            return {
                "mode": "full",
                "count": len(ordered),
                "text": "\n".join(n.render_line() for n in ordered),
            }

        prev = self._prev_snapshot
        added = [n for eid, n in current.items() if eid not in prev]
        removed = [eid for eid in prev if eid not in current]
        changed = [
            n for eid, n in current.items()
            if eid in prev and prev[eid].signature() != n.signature()
        ]
        self._prev_snapshot = dict(current)

        if not added and not removed and not changed:
            return {"mode": "diff", "unchanged": True, "count": len(ordered), "text": "(AX tree unchanged)"}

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
            "mode": "diff",
            "unchanged": False,
            "added": len(added),
            "changed": len(changed),
            "removed": len(removed),
            "count": len(ordered),
            "text": "\n".join(lines),
        }

    def snapshot_atspi(self, app_filter: str | None = None, disable_diff: bool = False) -> dict[str, Any]:
        """Extract live AT-SPI2 accessibility tree on Linux (safe fallback if AT-SPI2 unavailable)."""
        try:
            import gi
            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi
        except Exception as e:
            return {"mode": "unavailable", "error": str(e), "text": ""}

        raw: list[dict[str, Any]] = []
        desktop = Atspi.get_desktop(0)
        if not desktop:
            return {"mode": "empty", "count": 0, "text": ""}

        def walk(acc: Any, path: str, depth: int) -> None:
            if len(raw) >= self.max_nodes or depth > 10 or acc is None:
                return
            try:
                role = (acc.get_role_name() or "").lower()
                name = (acc.get_name() or "").strip()
                states_set = acc.get_state_set()
                states = []
                if states_set:
                    for st in states_set.get_states():
                        sn = st.value_nick.lower()
                        if sn in KEEP_STATES:
                            states.append(sn)
                val = ""
                try:
                    ti = acc.get_text_iface()
                    if ti:
                        nch = min(ti.get_character_count(), 120)
                        if nch > 0:
                            val = ti.get_text(0, nch) or ""
                except Exception as exc:
                    _log.debug("AT-SPI text iface failed at %s: %s", path, exc)
                bounds = None
                try:
                    ci = acc.get_component_iface()
                    if ci:
                        ext = ci.get_extents(Atspi.CoordType.SCREEN)
                        if ext.width > 0 and ext.height > 0:
                            bounds = (int(ext.x), int(ext.y), int(ext.width), int(ext.height))
                except Exception as exc:
                    _log.debug("AT-SPI component iface failed at %s: %s", path, exc)

                keep = (role in INTERESTING_ROLES and (name or val or bounds))
                if keep:
                    raw.append({
                        "native_key": f"{path}:{role}:{name[:32]}",
                        "role": role,
                        "name": name,
                        "value": val,
                        "states": states,
                        "bounds": bounds,
                        "depth": depth,
                    })

                n_children = min(acc.get_child_count(), 60)
                for idx in range(n_children):
                    if len(raw) >= self.max_nodes:
                        break
                    child = acc.get_child_at_index(idx)
                    walk(child, f"{path}/{idx}", depth + 1)
            except Exception as exc:
                _log.debug("AT-SPI node walk failed at %s: %s", path, exc)
                return

        n_apps = desktop.get_child_count()
        for i in range(n_apps):
            app = desktop.get_child_at_index(i)
            if not app:
                continue
            aname = (app.get_name() or "").strip()
            if app_filter and app_filter.lower() not in aname.lower():
                continue
            walk(app, f"app[{aname}]", 0)

        return self.ingest_nodes(raw, disable_diff=disable_diff)
