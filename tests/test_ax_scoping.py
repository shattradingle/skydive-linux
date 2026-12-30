"""Active-window scoped AT-SPI tree & focus-neighborhood compression tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from seatbox.ax_tree import AXTreeDiffer
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher, find_chromium_binary


class _StateSet:
    def __init__(self, states: tuple[str, ...]) -> None:
        self._objs = [SimpleNamespace(value_nick=s) for s in states]

    def get_states(self) -> list[Any]:
        return self._objs


class _SynNode:
    def __init__(
        self,
        role: str,
        name: str = "",
        *,
        pid: int = -1,
        states: tuple[str, ...] = ("visible", "showing", "sensitive"),
        text: str = "",
        bounds: tuple[int, int, int, int] | None = (10, 10, 120, 28),
        children: list[_SynNode] | None = None,
    ) -> None:
        self._role = role
        self._name = name
        self._pid = pid
        self._states = _StateSet(states)
        self._text = text
        self._bounds = bounds
        self.children: list[_SynNode] = list(children or [])

    def get_role_name(self) -> str:
        return self._role

    def get_name(self) -> str:
        return self._name

    def get_process_id(self) -> int:
        return self._pid

    def get_state_set(self) -> _StateSet:
        return self._states

    def get_child_count(self) -> int:
        return len(self.children)

    def get_child_at_index(self, idx: int) -> _SynNode | None:
        return self.children[idx] if 0 <= idx < len(self.children) else None

    def get_text_iface(self) -> Any:
        if not self._text:
            return None
        t = self._text
        return SimpleNamespace(get_character_count=lambda: len(t), get_text=lambda a, b: t[a:b])

    def get_component_iface(self) -> Any:
        if not self._bounds:
            return None
        x, y, w, h = self._bounds
        return SimpleNamespace(get_extents=lambda _ct: SimpleNamespace(x=x, y=y, width=w, height=h))


def _mock_atspi_mod() -> Any:
    return SimpleNamespace(
        CoordType=SimpleNamespace(SCREEN=0),
        Text=SimpleNamespace(get_text=lambda iface, a, b: iface.get_text(a, b)),
    )


def _build_2500_node_multiapp_tree() -> tuple[Any, _SynNode]:
    """Build a 2,500+ node Electron/browser multi-app tree:
    - Background app (pid=1001): 2,000 distractor nodes across 25 tabs/panels
    - Active app (pid=2002): 500+ nodes with an 18-level deep decorative wrapper chain
      containing the focused Search entry and primary dialog buttons, plus hidden/offscreen noise.
    """
    # Background app: 20 groups x 100 items = 2,000 distractor nodes BEFORE the active app!
    bg_groups: list[_SynNode] = []
    for g in range(20):
        items = [
            _SynNode("button", f"BG Tab {g} Action {i}", bounds=(10 + i, 20 + g, 80, 22))
            for i in range(99)
        ]
        bg_groups.append(_SynNode("panel", f"bg-group-{g}", children=items))
    bg_frame = _SynNode("frame", "Background Browser", states=("visible", "showing"), children=bg_groups)
    bg_app = _SynNode("application", "bg-chromium", pid=1001, states=(), children=[bg_frame])

    # Active app: 18 levels of decorative wrapper panels/sections/groupings -> deep focused dialog!
    focused_input = _SynNode(
        "entry", "Command Palette Input",
        states=("visible", "showing", "sensitive", "editable", "focused"),
        text="deploy prod",
        bounds=(400, 120, 320, 32),
    )
    btn_run = _SynNode(
        "button", "Run Command",
        states=("visible", "showing", "sensitive"),
        bounds=(730, 120, 90, 32),
        children=[_SynNode("label", "Run Command", bounds=(735, 125, 80, 20))],  # redundant child label
    )
    btn_cancel = _SynNode(
        "button", "Cancel",
        states=("visible", "showing", "sensitive"),
        bounds=(830, 120, 70, 32),
        children=[_SynNode("label", "Cancel", bounds=(835, 125, 60, 20))],
    )
    dialog_inner = _SynNode("dialog", "Quick Command Dialog", children=[focused_input, btn_run, btn_cancel])

    # Wrap dialog_inner in 18 decorative Electron DOM containers (depth >= 18!)
    wrapped: _SynNode = dialog_inner
    for lvl in range(18):
        role = ("panel", "section", "grouping", "filler")[lvl % 4]
        wrapped = _SynNode(role, "", bounds=None, children=[wrapped])

    # Hidden/offscreen noise inside active app (200 hidden nodes that should be pruned!)
    hidden_tree = _SynNode(
        "panel", "hidden-drawer",
        states=("hidden", "invisible"),
        children=[_SynNode("label", f"Hidden Row {i}", states=("hidden",)) for i in range(200)],
    )
    # Visible non-focused sidebar noise inside active app (300 low-priority labels)
    sidebar_groups: list[_SynNode] = []
    for sg in range(6):
        sidebar_groups.append(
            _SynNode(
                "panel", f"side-{sg}",
                children=[_SynNode("label", f"Sidebar Item {sg}-{i}", bounds=(10, 40 + i, 120, 18)) for i in range(50)],
            )
        )

    active_frame = _SynNode(
        "frame", "Active IDE Window",
        states=("visible", "showing", "active"),
        children=[hidden_tree, *sidebar_groups, wrapped],
    )
    active_app = _SynNode("application", "active-electron-ide", pid=2002, states=(), children=[active_frame])

    desktop = _SynNode("desktop frame", "desktop", states=(), children=[bg_app, active_app])
    return _mock_atspi_mod(), desktop


def _flat_dfs_char_count(desktop: _SynNode, max_nodes: int = 500) -> int:
    """Baseline flat DFS output size (what pre-snapshot_atspi emitted)."""
    lines: list[str] = []

    def walk(acc: _SynNode, depth: int) -> None:
        if len(lines) >= max_nodes:
            return
        if acc.get_role_name() in ("button", "entry", "label", "frame", "dialog"):
            lines.append("  " * min(depth, 8) + f"[{len(lines)+1}] {acc.get_role_name()} \"{acc.get_name()}\" @10,10,80x22")
        for i in range(min(acc.get_child_count(), 120)):
            if len(lines) >= max_nodes:
                break
            ch = acc.get_child_at_index(i)
            if ch is not None:
                walk(ch, depth + 1)

    walk(desktop, 0)
    return len("\n".join(lines))


def test_active_window_scoped_2500_node_tree_focus_neighborhood_and_speed():
    mod, desktop = _build_2500_node_multiapp_tree()
    flat_chars = _flat_dfs_char_count(desktop, max_nodes=500)

    ax = AXTreeDiffer(max_nodes=80, max_depth=16, max_children=120)
    ax.set_desktop_provider(lambda: (mod, desktop))

    snap = ax.snapshot_atspi(
        disable_diff=True,
        active_window_pid=2002,
        max_chars=1500,
    )

    assert snap["scoped_app"] == "active-electron-ide"
    assert snap["elapsed_ms"] < 40.0, f"Walk too slow: {snap['elapsed_ms']} ms"
    assert len(snap["text"]) <= 1500, f"Exceeded char budget: {len(snap['text'])}"
    assert snap["truncated"] is True  # sidebar noise was legitimately trimmed to budget
    assert snap["total_seen"] > 300
    assert snap["emitted"] == snap["count"] > 0

    # Deep depth-18 focused input and sibling buttons MUST be present; background app MUST be absent!
    txt = snap["text"]
    assert "Command Palette Input" in txt
    assert "Run Command" in txt
    assert "Cancel" in txt
    assert "BG Tab" not in txt
    assert "Hidden Row" not in txt
    # Redundant child labels duplicating parent button name were compressed
    assert txt.count("Run Command") == 1

    # >=50% fewer output chars/tokens than flat DFS
    assert len(txt) <= flat_chars * 0.5, f"Expected >=50% compression: scoped={len(txt)} vs flat={flat_chars}"


def test_missing_active_pid_or_xwayland_app_falls_back_cleanly():
    mod, desktop = _build_2500_node_multiapp_tree()
    ax = AXTreeDiffer(max_nodes=60, max_depth=16, max_children=120)
    ax.set_desktop_provider(lambda: (mod, desktop))

    # Active window PID/name missing from AT-SPI (e.g. raw SDL/XWayland window) -> clean desktop fallback
    snap = ax.snapshot_atspi(
        disable_diff=True,
        active_window_pid=999999,
        active_app_hint="raw-sdl-game",
    )
    assert snap["scoped_app"] == ""
    assert snap["mode"] == "full"
    assert snap["emitted"] == snap["count"] > 0
    assert snap["truncated"] is True
    assert snap["elapsed_ms"] >= 0.0
    # Focus-neighborhood prioritization still captures deep focused control even on fallback scan!
    assert "Command Palette Input" in snap["text"]


@pytest.mark.integration
def test_live_sway_chromium_active_window_scoped_snapshot():
    if not shutil.which("sway") or not find_chromium_binary():
        pytest.skip("sway or chromium not installed")
    try:
        import gi

        gi.require_version("Atspi", "2.0")
    except (ImportError, ValueError):
        pytest.skip("Atspi PyGObject unavailable")

    mgr = SeatManager()
    launcher = SeatAppLauncher()
    tmp = Path(tempfile.mkdtemp(prefix="seatbox-ax-scope-"))
    probe_script = tmp / "probe_ax.py"
    try:
        created = mgr.create(SeatConfig(seat_id="ax-scope-chrome", width=1280, height=720))
        assert created["ok"], created
        seat = mgr.attach("ax-scope-chrome")
        assert seat is not None

        html_url = (
            "data:text/html;charset=utf-8,"
            "<html><head><title>ScopedChrome</title></head><body>"
            "<input id='q' aria-label='Focused Query' autofocus value='hello'/>"
            "<button>Submit Form</button><button>Reset Form</button>"
            "</body></html>"
        )
        launched = launcher.launch_chromium(seat, url=html_url)
        assert launched["ok"], launched
        chrome_pid = int(launched["pid"])

        probe_script.write_text(
            f"""import json, time
from seatbox.ax_tree import AXTreeDiffer

ax = AXTreeDiffer(max_nodes=60)
deadline = time.monotonic() + 8.0
snap = {{}}
while time.monotonic() < deadline:
    snap = ax.snapshot_atspi(
        disable_diff=True,
        active_window_pid={chrome_pid},
        active_app_hint="chromium",
        max_chars=1500,
    )
    if "Focused Query" in snap.get("text", "") and "Submit Form" in snap.get("text", ""):
        break
    time.sleep(0.2)
print(json.dumps(snap))
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [sys.executable, str(probe_script)],
            env={**seat.env, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert res.returncode == 0, f"probe failed:\n{res.stdout}\n{res.stderr}"
        snap = json.loads(res.stdout.strip().splitlines()[-1])
        assert snap["scoped_app"] != "", snap
        assert len(snap["text"]) <= 1500
        assert "Focused Query" in snap["text"], snap["text"]
        assert "Submit Form" in snap["text"], snap["text"]
        assert snap["emitted"] == snap["count"] > 0
        assert snap["total_seen"] >= snap["emitted"]
    finally:
        mgr.stop("ax-scope-chrome")
        shutil.rmtree(tmp, ignore_errors=True)


def test_duplicate_application_names_preserve_both_protected_fields():
    ax = AXTreeDiffer()
    apps = [_SynNode("application", "Editor", pid=pid, children=[
        _SynNode("password text", "Password", bounds=(x, 15, 35, 12)),
    ]) for pid, x in [(115, 20), (116, 120)]]
    desktop = _SynNode("desktop", children=apps)
    ax.set_desktop_provider(lambda: (_mock_atspi_mod(), desktop))
    ax.snapshot_atspi()
    assert len({node.elem_id for node in ax.all_nodes() if node.protected}) == 2
    assert {n["bounds"] for n in ax.privacy_nodes()} == {(20, 15, 35, 12), (120, 15, 35, 12)}
    ax.set_desktop_provider(lambda: (None, None))
    assert ax.snapshot_atspi()["mode"] == "unavailable"
    assert not ax.all_nodes()


@pytest.mark.parametrize("result", [False, RuntimeError("private-field-value")])
def test_uncertain_atspi_dispatch_does_not_offer_another_route(result):
    calls = []

    def dispatch(*_args):
        calls.append(True)
        if isinstance(result, Exception):
            raise result
        return result

    field = _SynNode("entry", "Customer", states=("sensitive", "editable", "focused"))
    field.get_editable_text_iface = lambda: SimpleNamespace(set_text_contents=dispatch)
    button = _SynNode("push button", "Save")
    button.get_action_iface = lambda: SimpleNamespace(get_n_actions=lambda: 1, do_action=dispatch)
    desktop = _SynNode("desktop", children=[_SynNode("application", "Demo", children=[field, button])])
    ax = AXTreeDiffer()
    ax.set_desktop_provider(lambda: (_mock_atspi_mod(), desktop))
    write = ax.set_editable_text(value="sample", target_name="Customer")
    click = ax.do_default_action(target_name="Save")
    for response in (write, click):
        assert not response.ok and response.status == "failed"
        assert "private-field-value" not in response.error
    assert len(calls) == 2
