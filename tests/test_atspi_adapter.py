"""Full Direct AT-SPI2 Semantic Adapter unit + live headless Sway GTK4 tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat import SeatConfig, SeatManager


# ---------- Deterministic mock AT-SPI2 tree (exercises real PyGObject-style interface calls) ----------

class _MockStateSet:
    def __init__(self, states: set[str]) -> None:
        self._states = states

    def get_states(self) -> list[Any]:
        return [SimpleNamespace(value_nick=s) for s in sorted(self._states)]


class _MockNode:
    def __init__(
        self,
        role: str,
        name: str,
        *,
        states: set[str] | None = None,
        text: str = "",
        editable: bool = False,
        actionable: bool = False,
        selectable: bool = False,
        value_range: tuple[float, float, float] | None = None,
        focusable: bool = True,
        children: list[_MockNode] | None = None,
    ) -> None:
        self.role = role
        self.name = name
        self.states: set[str] = set(states if states is not None else {"sensitive", "visible", "showing"})
        self.text = text
        self.editable = editable
        self.actionable = actionable
        self.selectable = selectable
        self.value_range = list(value_range) if value_range is not None else None
        self.focusable = focusable
        self.children: list[_MockNode] = list(children or [])
        self.selected_indices: set[int] = set()
        self.action_count: int = 0

    def get_role_name(self) -> str:
        return self.role

    def get_name(self) -> str:
        return self.name

    def get_state_set(self) -> _MockStateSet:
        return _MockStateSet(self.states)

    def get_child_count(self) -> int:
        return len(self.children)

    def get_child_at_index(self, idx: int) -> _MockNode | None:
        return self.children[idx] if 0 <= idx < len(self.children) else None

    def get_text_iface(self) -> Any:
        if not self.editable and not self.text:
            return None
        node = self
        return SimpleNamespace(
            get_character_count=lambda: len(node.text),
            get_text=lambda a, b: node.text[a:b],
        )

    def get_editable_text_iface(self) -> Any:
        if not self.editable:
            return None
        node = self

        def _set(val: str) -> bool:
            node.text = val
            return True

        return SimpleNamespace(set_text_contents=_set)

    def get_action_iface(self) -> Any:
        if not self.actionable:
            return None
        node = self

        def _do(_idx: int) -> bool:
            node.action_count += 1
            if node.role in ("check box", "toggle button", "switch"):
                if "checked" in node.states:
                    node.states.remove("checked")
                else:
                    node.states.add("checked")
            return True

        return SimpleNamespace(get_n_actions=lambda: 1, do_action=_do)

    def get_selection_iface(self) -> Any:
        if not self.selectable:
            return None
        node = self

        def _select(idx: int) -> bool:
            if not (0 <= idx < len(node.children)):
                return False
            for _i, ch in enumerate(node.children):
                ch.states.discard("selected")
            node.selected_indices = {idx}
            node.children[idx].states.add("selected")
            return True

        return SimpleNamespace(
            select_child=_select,
            is_child_selected=lambda idx: idx in node.selected_indices,
        )

    def get_value_iface(self) -> Any:
        if self.value_range is None:
            return None
        node = self

        def _set(v: float) -> bool:
            assert node.value_range is not None
            node.value_range[2] = float(v)
            return True

        return SimpleNamespace(
            get_minimum_value=lambda: node.value_range[0],
            get_maximum_value=lambda: node.value_range[1],
            get_current_value=lambda: node.value_range[2],
            set_current_value=_set,
        )

    def get_component_iface(self) -> Any:
        if not self.focusable:
            return None
        node = self

        def _grab() -> bool:
            node.states.add("focused")
            return True

        return SimpleNamespace(grab_focus=_grab, get_extents=lambda _ct: SimpleNamespace(x=10, y=20, width=120, height=30))


def _make_mock_atspi_module() -> Any:
    return SimpleNamespace(
        CoordType=SimpleNamespace(SCREEN=0),
        Text=SimpleNamespace(get_text=lambda iface, a, b: iface.get_text(a, b)),
        EditableText=SimpleNamespace(set_text_contents=lambda iface, val: iface.set_text_contents(val)),
        Action=SimpleNamespace(
            get_n_actions=lambda iface: iface.get_n_actions(),
            do_action=lambda iface, idx: iface.do_action(idx),
        ),
        Selection=SimpleNamespace(
            select_child=lambda iface, idx: iface.select_child(idx),
            is_child_selected=lambda iface, idx: iface.is_child_selected(idx),
        ),
        Value=SimpleNamespace(
            get_minimum_value=lambda iface: iface.get_minimum_value(),
            get_maximum_value=lambda iface: iface.get_maximum_value(),
            get_current_value=lambda iface: iface.get_current_value(),
            set_current_value=lambda iface, v: iface.set_current_value(v),
        ),
        Component=SimpleNamespace(grab_focus=lambda iface: iface.grab_focus()),
    )


def _build_mock_ax() -> tuple[AXTreeDiffer, dict[str, _MockNode]]:
    entry = _MockNode("entry", "Username", states={"sensitive", "editable", "visible"}, text="old", editable=True)
    pwd = _MockNode("password text", "SecretPass", states={"sensitive", "editable", "protected"}, text="***", editable=True)
    chk = _MockNode("check box", "Enable Telemetry", states={"sensitive", "visible"}, actionable=True)
    chk_disabled = _MockNode("check box", "Locked Option", states={"disabled", "visible"}, actionable=True)
    opt_a = _MockNode("list item", "Alpha", states={"sensitive", "visible"})
    opt_b = _MockNode("list item", "Beta", states={"sensitive", "visible"})
    opt_c = _MockNode("list item", "Gamma", states={"sensitive", "visible"})
    listbox = _MockNode("list box", "Environment", states={"sensitive", "visible"}, selectable=True, children=[opt_a, opt_b, opt_c])
    slider = _MockNode("slider", "Volume", states={"sensitive", "visible"}, value_range=(0.0, 100.0, 25.0))
    btn = _MockNode("push button", "Apply", states={"sensitive", "visible"}, actionable=True)
    dup1 = _MockNode("push button", "Duplicate", states={"sensitive", "visible"}, actionable=True)
    dup2 = _MockNode("push button", "Duplicate", states={"sensitive", "visible"}, actionable=True)

    app = _MockNode("application", "demo-gtk", children=[entry, pwd, chk, chk_disabled, listbox, slider, btn, dup1, dup2])
    desktop = _MockNode("desktop frame", "desktop", children=[app])
    mod = _make_mock_atspi_module()
    ax = AXTreeDiffer()
    ax.set_desktop_provider(lambda: (mod, desktop))
    return ax, {
        "entry": entry, "pwd": pwd, "chk": chk, "chk_disabled": chk_disabled,
        "listbox": listbox, "slider": slider, "btn": btn,
    }


@pytest.mark.asyncio
async def test_truncated_readback_never_verifies_a_matching_prefix(monkeypatch):
    ax, _ = _build_mock_ax()
    monkeypatch.setattr(ax, "read_editable_value", lambda **kwargs: SimpleNamespace(
        status="ok", value="prefix", truncated=True, char_count=10,
    ))
    adapter = AtspiSemanticAdapter(ax=ax)
    for kind in ("read_value", "set_value"):
        result = await adapter.execute({"type": kind, "target": "Username", "value": "prefix"}, ActionContext())
        assert not result["ok"] and result["status"] == "failed"


@pytest.mark.asyncio
async def test_atspi_adapter_distinguishes_dispatch_from_readback():
    ax, nodes = _build_mock_ax()
    adapter = AtspiSemanticAdapter(ax=ax)
    router = ActionRouter([adapter])
    ctx = ActionContext(seat_id="unit-seat", app_filter="demo-gtk")

    # 1. set_value (EditableText + exact readback)
    r_val = await router.execute({"type": "set_value", "target": "Username", "value": "sample-αβγ"}, ctx)
    assert r_val["ok"] is True and r_val["status"] == "verified"
    assert r_val["route"] == "atspi_direct" and r_val["planner_calls"] == 0 and r_val["image_bytes"] == 0
    assert r_val["evidence"]["exact_value_match"] is True
    assert nodes["entry"].text == "sample-αβγ"

    # 2. ensure_checked (Action + fresh state readback; idempotent second call does 0 extra clicks)
    r_chk = await router.execute({"type": "ensure_checked", "target": "Enable Telemetry", "checked": True}, ctx)
    assert r_chk["ok"] is True and r_chk["status"] == "verified"
    assert r_chk["evidence"]["checked_state"] is True
    assert nodes["chk"].action_count == 1

    r_chk2 = await router.execute({"type": "ensure_checked", "target": "Enable Telemetry", "checked": True}, ctx)
    assert r_chk2["ok"] is True and r_chk2["status"] == "verified"
    assert r_chk2["evidence"]["already_satisfied"] is True
    assert nodes["chk"].action_count == 1

    # 3. select_option (Selection.select_child + is_child_selected readback)
    r_sel = await router.execute({"type": "select_option", "target": "Environment", "option": "Beta"}, ctx)
    assert r_sel["ok"] is True and r_sel["status"] == "verified"
    assert r_sel["evidence"]["selected_child"] == "Beta" and r_sel["evidence"]["selected_index"] == 1
    assert nodes["listbox"].selected_indices == {1}

    # 4. set_numeric (Value.set_current_value + bounds guard + numeric readback)
    r_num = await router.execute({"type": "set_numeric", "target": "Volume", "value": 72.5}, ctx)
    assert r_num["ok"] is True and r_num["status"] == "verified"
    assert r_num["evidence"]["numeric_value_match"] is True and r_num["evidence"]["value"] == 72.5
    assert nodes["slider"].value_range == [0.0, 100.0, 72.5]

    # 5. activate + grab_focus
    r_act = await router.execute({"type": "activate", "target": "Apply"}, ctx)
    assert r_act["ok"] is True and r_act["status"] == "completed_unverified" and not r_act["verified"] and nodes["btn"].action_count == 1

    r_foc = await router.execute({"type": "grab_focus", "target": "Username"}, ctx)
    assert r_foc["ok"] is True and r_foc["status"] == "verified" and "focused" in nodes["entry"].states


@pytest.mark.asyncio
async def test_atspi_adapter_negative_guards_zero_corruption():
    ax, nodes = _build_mock_ax()
    adapter = AtspiSemanticAdapter(ax=ax)

    class _NeverCallVision:
        name = "vlm_fallback"
        called = False

        def supports(self, _i: dict[str, Any], _c: ActionContext) -> bool:
            return True

        async def execute(self, _i: dict[str, Any], _c: ActionContext) -> dict[str, Any]:
            self.called = True
            return {"ok": True, "status": "verified"}

    vision = _NeverCallVision()
    router = ActionRouter([adapter, vision])
    ctx = ActionContext(app_filter="demo-gtk")

    # 1. Out-of-range slider value -> failed, original value 25.0 untouched
    r_oor = await router.execute({"type": "set_numeric", "target": "Volume", "value": 150.0}, ctx)
    assert r_oor["ok"] is False and r_oor["status"] == "failed" and "out_of_range" in r_oor["error"]
    assert nodes["slider"].value_range[2] == 25.0

    # 2. Disabled checkbox -> blocked, 0 actions
    r_dis = await router.execute({"type": "ensure_checked", "target": "Locked Option", "checked": True}, ctx)
    assert r_dis["ok"] is False and r_dis["status"] == "blocked"
    assert nodes["chk_disabled"].action_count == 0

    # 3. Protected password entry -> protected, value untouched
    r_pwd = await router.execute({"type": "set_value", "target": "SecretPass", "value": "leak"}, ctx)
    assert r_pwd["ok"] is False and r_pwd["status"] == "protected"
    assert nodes["pwd"].text == "***"

    # 4. Duplicate button label -> ambiguous, 0 fallthrough clicks
    r_dup = await router.execute({"type": "activate", "target": "Duplicate"}, ctx)
    assert r_dup["ok"] is False and r_dup["status"] == "ambiguous"

    # Strict stop rule: vision fallback was NEVER called on any of the 4 negative cases!
    assert vision.called is False


@pytest.mark.integration
def test_live_sway_gtk4_atspi_adapter_all_4_controls():
    if not shutil.which("sway"):
        pytest.skip("sway not installed")
    try:
        import gi

        gi.require_version("Gtk", "4.0")
        gi.require_version("Atspi", "2.0")
    except (ImportError, ValueError):
        pytest.skip("GTK4 or Atspi PyGObject bindings unavailable")

    mgr = SeatManager()
    created = mgr.create(SeatConfig(seat_id="atspi-gtk4", width=1280, height=720))
    assert created["ok"], created
    seat = mgr.attach("atspi-gtk4")
    assert seat is not None

    tmp = Path(tempfile.mkdtemp(prefix="seatbox-gtk4-fixture-"))
    state_file = tmp / "gtk_state.json"
    app_script = tmp / "gtk4_fixture.py"
    driver_script = tmp / "driver.py"

    # Real live GTK4 app exposing Entry, CheckButton, ListBox, SpinButton, and Push Button
    app_script.write_text(
        f"""import json, sys
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk, GLib

STATE_PATH = {str(state_file)!r}

class DemoApp(Gtk.Application):
    def __init__(self):
        super().__init__(application_id="org.seatbox.AtspiFixture")
        self.clicks = 0

    def dump(self, *_args):
        row = self.listbox.get_selected_row()
        selected = row.get_child().get_text() if row is not None else ""
        data = {{
            "entry": self.entry.get_text(),
            "checked": self.chk.get_active(),
            "selected": selected,
            "spin": self.spin.get_value(),
            "clicks": self.clicks,
        }}
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def do_activate(self):
        win = Gtk.ApplicationWindow(application=self, title="SeatboxGTK4Fixture")
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        win.set_child(box)

        self.entry = Gtk.Entry()
        self.entry.update_property([Gtk.AccessibleProperty.LABEL], ["Display Name"])
        self.entry.connect("changed", self.dump)
        box.append(self.entry)

        self.chk = Gtk.Switch()
        self.chk.update_property([Gtk.AccessibleProperty.LABEL], ["Agree Terms"])
        self.chk.connect("notify::active", self.dump)
        box.append(self.chk)

        self.no_act_chk = Gtk.CheckButton(label="Actionless Check")
        box.append(self.no_act_chk)

        self.listbox = Gtk.ListBox()
        self.listbox.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.listbox.update_property([Gtk.AccessibleProperty.LABEL], ["Region List"])
        for opt in ("North", "South", "West"):
            row = Gtk.ListBoxRow()
            row.set_child(Gtk.Label(label=opt))
            self.listbox.append(row)
        self.listbox.connect("row-selected", self.dump)
        box.append(self.listbox)

        adj = Gtk.Adjustment(value=10.0, lower=0.0, upper=100.0, step_increment=1.0, page_increment=10.0)
        self.spin = Gtk.SpinButton(adjustment=adj, climb_rate=1.0, digits=0)
        self.spin.update_property([Gtk.AccessibleProperty.LABEL], ["Retry Count"])
        self.spin.connect("value-changed", self.dump)
        box.append(self.spin)

        self.btn = Gtk.Button(label="Commit Now")
        def _on_click(_b):
            self.clicks += 1
            self.dump()
        self.btn.connect("clicked", _on_click)
        box.append(self.btn)

        self.dump()
        win.present()

app = DemoApp()
app.run([])
""",
        encoding="utf-8",
    )

    # Driver running inside the isolated seat's D-Bus/AT-SPI session (zero pointer/key/clipboard calls!)
    driver_script.write_text(
        """import asyncio, json, time
from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.router import ActionContext, ActionRouter

async def main():
    ax = AXTreeDiffer()
    router = ActionRouter([AtspiSemanticAdapter(ax=ax)])
    ctx = ActionContext(seat_id="atspi-gtk4", app_filter=None)

    # Wait for GTK4 app to register on the isolated seat's AT-SPI bus
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        snap = ax.snapshot_atspi(app_filter=None, disable_diff=True)
        if snap.get("count", 0) >= 4:
            break
        time.sleep(0.1)

    r_entry = await router.execute({"type": "set_value", "target": "Display Name", "value": "Seatbox-λ-42"}, ctx)
    r_chk = await router.execute({"type": "ensure_checked", "target": "Agree Terms", "checked": True}, ctx)
    r_chk_idem = await router.execute({"type": "ensure_checked", "target": "Agree Terms", "checked": True}, ctx)
    r_chk_unsup = await router.execute({"type": "ensure_checked", "target": "Actionless Check", "checked": True}, ctx)
    r_sel = await router.execute({"type": "select_option", "target": "Region List", "option": "South"}, ctx)
    r_num = await router.execute({"type": "set_numeric", "target": "Retry Count", "value": 45}, ctx)
    r_btn = await router.execute({"type": "activate", "target": "Commit Now"}, ctx)
    print(json.dumps({
        "entry": r_entry, "chk": r_chk, "chk_idem": r_chk_idem,
        "chk_unsup": r_chk_unsup, "sel": r_sel, "num": r_num, "btn": r_btn,
    }))

asyncio.run(main())
""",
        encoding="utf-8",
    )

    app_proc: subprocess.Popen[Any] | None = None
    try:
        app_proc = subprocess.Popen(
            [sys.executable, str(app_script)],
            env=dict(seat.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not state_file.exists():
            time.sleep(0.05)
        assert state_file.exists(), "GTK4 fixture did not launch"
        time.sleep(0.25)

        dr = subprocess.run(
            [sys.executable, str(driver_script)],
            env={**seat.env, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert dr.returncode == 0, f"driver failed (rc={dr.returncode}):\nSTDOUT:\n{dr.stdout}\nSTDERR:\n{dr.stderr}"
        out = json.loads(dr.stdout.strip().splitlines()[-1])
        for key in ("entry", "chk", "chk_idem", "sel", "num", "btn"):
            assert out[key]["ok"] is True, f"Live GTK4 {key} failed: {out[key]}"
            expected = "completed_unverified" if key == "btn" else "verified"
            assert out[key]["status"] == expected, out[key]
            assert out[key]["planner_calls"] == 0 and out[key]["image_bytes"] == 0
        assert out["chk_idem"]["evidence"]["already_satisfied"] is True
        # GTK4 CheckButton exposes 0 AT-SPI actions -> truthfully returns unsupported for router fallthrough
        assert out["chk_unsup"]["ok"] is False and out["chk_unsup"]["status"] == "unsupported"

        # Independent GTK4 application state oracle confirms real mutations occurred with 0 pointer/key/clipboard!
        # Poll briefly to absorb GTK4's 250ms GtkButton activate press-animation timer before clicked emits.
        oracle_deadline = time.monotonic() + 1.5
        final_state = json.loads(state_file.read_text(encoding="utf-8"))
        while time.monotonic() < oracle_deadline and final_state.get("clicks", 0) < 1:
            time.sleep(0.05)
            final_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert final_state["entry"] == "Seatbox-λ-42", final_state
        assert final_state["checked"] is True, final_state
        assert final_state["selected"] == "South", final_state
        assert final_state["spin"] == 45.0, final_state
        assert final_state["clicks"] == 1, final_state
    finally:
        if app_proc and app_proc.poll() is None:
            app_proc.terminate()
            try:
                app_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                app_proc.kill()
        mgr.stop("atspi-gtk4")
        shutil.rmtree(tmp, ignore_errors=True)


async def test_public_batch_select_numeric_focus_and_read_value():
    from seatbox.executor import DesktopExecutor

    ax, nodes = _build_mock_ax()
    client = SimpleNamespace(width=800, height=600, hypr=SimpleNamespace(available=False))
    executor = DesktopExecutor(client, ax=ax)
    result = await executor.execute_batch([
        {"type": "select_option", "target": "Environment", "option": "Beta"},
        {"type": "set_numeric", "target": "Volume", "value": 72.5},
        {"type": "grab_focus", "target": "Username"},
        {"type": "read_value", "target": "Username"},
    ])
    assert result["verified"], result
    assert all(r["route"] == "atspi_direct" for r in result["results"])
    assert result["results"][-1]["evidence"]["value"] == "old"
    assert nodes["listbox"].selected_indices == {1}
    assert nodes["slider"].value_range[-1] == 72.5
    assert "focused" in nodes["entry"].states
    denied = await executor.execute({"type": "read_value", "target": "SecretPass"})
    assert denied["status"] == "protected" and "value" not in denied["evidence"]
