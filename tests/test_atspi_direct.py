"""Unit + live headless-Sway tests for direct AT-SPI EditableText and Action.do_action fast path."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from seatbox.ax_tree import AXTreeDiffer, ReadbackResult, SemanticActionResult
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.timing import FrameSubmissionFence
from tests.harness_sway import HeadlessSwayHarness


class _CountingClient:
    width = 1920
    height = 1080

    class _Hypr:
        available = False

    hypr = _Hypr()

    def __init__(self) -> None:
        self.key_events = 0
        self.click_events = 0
        self.clip_writes = 0
        self.clip: str | None = "untouched_clip"

    async def move_abs(self, _x: int, _y: int) -> None:
        pass

    async def button(self, _n: str, down: bool) -> None:
        if down:
            self.click_events += 1

    async def key(self, _c: int, down: bool) -> None:
        if down:
            self.key_events += 1

    async def modifiers(self, _m: int) -> None:
        pass

    def clipboard_get(self) -> str | None:
        return self.clip

    def clipboard_set(self, text: str) -> bool:
        self.clip_writes += 1
        self.clip = text
        return True


@pytest.mark.asyncio
async def test_direct_editable_text_sets_unicode_with_zero_clipboard_or_keys():
    client = _CountingClient()
    ax = AXTreeDiffer()
    store = {"val": "old_text"}

    ax.set_exact_reader(lambda **_kw: ReadbackResult(
        status="empty" if store["val"] == "" else "ok",
        value=store["val"],
        char_count=len(store["val"]),
        focused=True,
        editable=True,
        role="entry",
        name="Query",
    ))

    def writer(*, value: str, **_kw):
        store["val"] = value
        return SemanticActionResult(status="ok", ok=True, route="atspi_editable_text", role="entry", name="Query", match_count=1)

    ax.set_editable_writer(writer)
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax)

    for target in ("café 東京", "Grüße", "  leading and trailing  ", ""):
        res = await ex.execute({"type": "set_value", "target": "Query", "value": target})
        assert res["ok"] is True
        assert res["status"] == "verified"
        assert res["route"] == "atspi_editable_text"
        assert store["val"] == target

    assert client.key_events == 0
    assert client.clip_writes == 0
    assert client.clip == "untouched_clip"


@pytest.mark.asyncio
async def test_direct_action_invoked_on_degenerate_bounds_and_prefer_semantic():
    client = _CountingClient()
    ax = AXTreeDiffer()
    activated: list[str] = []

    ax.set_snapshot_provider(lambda **_kw: ax.ingest_nodes([
        # Degenerate (0,0) origins for two controls -> bounds_valid == False
        {"native_key": "k1", "role": "push button", "name": "OK", "states": ["sensitive"], "bounds": (0, 0, 80, 30)},
        {"native_key": "k2", "role": "push button", "name": "Cancel", "states": ["sensitive"], "bounds": (0, 0, 80, 30)},
    ], disable_diff=True))

    def invoker(*, target_name=None, **_kw):
        activated.append(str(target_name))
        return SemanticActionResult(status="ok", ok=True, route="atspi_action", role="push button", name=str(target_name), match_count=1)

    ax.set_action_invoker(invoker)
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax)

    res = await ex.execute({"type": "activate", "target": "OK"})
    assert res["ok"] is True
    assert res["route"] == "atspi_action"
    assert activated == ["OK"]
    assert client.click_events == 0


@pytest.mark.asyncio
async def test_direct_path_refuses_protected_disabled_and_ambiguous_with_zero_fallback(monkeypatch):
    class _FakeState:
        def __init__(self, nicks):
            self._nicks = nicks

        def get_states(self):
            return [SimpleNamespace(value_nick=n) for n in self._nicks]

    class _FakeAcc:
        def __init__(self, role, name, states, children=()):
            self._role = role
            self._name = name
            self._states = states
            self._children = list(children)
            self.mutated = False

        def get_role_name(self):
            return self._role

        def get_name(self):
            return self._name

        def get_state_set(self):
            return _FakeState(self._states)

        def get_component_iface(self):
            return None

        def get_text_iface(self):
            return None

        def get_editable_text_iface(self):
            acc = self

            class _ET:
                def set_text_contents(self, _v):
                    acc.mutated = True
                    return True

            return _ET()

        def get_action_iface(self):
            acc = self

            class _Act:
                def get_n_actions(self):
                    return 1

                def do_action(self, _idx):
                    acc.mutated = True
                    return True

            return _Act()

        def get_child_count(self):
            return len(self._children)

        def get_child_at_index(self, i):
            return self._children[i]

    pw = _FakeAcc("password text", "Password", ("editable", "focused", "protected"))
    dis_btn = _FakeAcc("push button", "Submit", ("disabled",))
    dup1 = _FakeAcc("push button", "Delete", ("sensitive",))
    dup2 = _FakeAcc("push button", "Delete", ("sensitive",))
    app = _FakeAcc("application", "demo", (), children=(pw, dis_btn, dup1, dup2))
    desktop = _FakeAcc("desktop", "d", (), children=(app,))

    fake_atspi = SimpleNamespace(
        get_desktop=lambda _i: desktop,
        CoordType=SimpleNamespace(SCREEN=0),
        EditableText=SimpleNamespace(set_text_contents=lambda eti, v: eti.set_text_contents(v)),
        Action=SimpleNamespace(get_n_actions=lambda ai: ai.get_n_actions(), do_action=lambda ai, i: ai.do_action(i)),
    )
    monkeypatch.setattr("seatbox.ax_tree._load_atspi", lambda: (fake_atspi, ""))

    client = _CountingClient()
    ax = AXTreeDiffer()
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax)

    r_pw = await ex.execute({"type": "set_value", "target": "Password", "value": "secret"})
    assert r_pw["ok"] is False and r_pw["status"] == "protected"

    r_dis = await ex.execute({"type": "activate", "target": "Submit", "prefer_semantic": True})
    assert r_dis["ok"] is False and r_dis["status"] == "blocked"

    r_dup = await ex.execute({"type": "activate", "target": "Delete", "prefer_semantic": True})
    assert r_dup["ok"] is False and r_dup["status"] == "ambiguous"

    assert not (pw.mutated or dis_btn.mutated or dup1.mutated or dup2.mutated)
    assert client.key_events == 0 and client.click_events == 0 and client.clip_writes == 0


@pytest.mark.asyncio
async def test_lost_ax_worker_does_not_repeat_a_possible_mutation():
    client = _CountingClient()
    ax = AXTreeDiffer()
    ax.set_exact_reader(lambda **kwargs: ReadbackResult(
        status="ok", value="old", char_count=3, focused=True, editable=True, role="entry", name="Query",
    ))
    ax.set_editable_writer(lambda **kwargs: SemanticActionResult(
        status="failed", ok=False, route="atspi_editable_text", error="worker_lost",
    ))
    ax.set_action_invoker(lambda **kwargs: SemanticActionResult(
        status="failed", ok=False, route="atspi_action", error="worker_lost",
    ))
    ax.set_snapshot_provider(lambda **kwargs: ax.ingest_nodes([{"native_key": "btn", "role": "push button", "name": "Send",
                         "states": ["sensitive"], "bounds": (20, 30, 80, 30)}], disable_diff=True))
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax)
    for cmd in ({"type": "set_value", "target": "Query", "value": "new"},
                {"type": "activate", "target": "Send", "prefer_semantic": True}):
        result = await ex.execute(cmd)
        assert not result["ok"] and result["error"] == "worker_lost"
    assert client.click_events == client.clip_writes == client.key_events == 0


@pytest.mark.asyncio
async def test_fallback_to_keyboard_paste_when_editable_text_unsupported():
    client = _CountingClient()
    ax = AXTreeDiffer()
    store = {"val": "old"}

    async def fake_key(code: int, down: bool) -> None:
        if down:
            client.key_events += 1
            if code == 14:  # backspace
                store["val"] = ""
            elif code == 47:  # ctrl+v
                store["val"] = client.clip or ""

    client.key = fake_key  # type: ignore[method-assign]
    ax.set_exact_reader(lambda **_kw: ReadbackResult(
        status="empty" if store["val"] == "" else "ok",
        value=store["val"],
        char_count=len(store["val"]),
        focused=True,
        editable=True,
        role="entry",
        name="Box",
    ))
    ax.set_editable_writer(lambda **_kw: SemanticActionResult(status="unsupported", ok=False, error="no_editable_text_interface"))

    ex = DesktopExecutor(
        client,
        fence=FrameSubmissionFence(),
        guard=InputGuard(enabled=False),
        ax=ax,
        settings=ExecutorSettings(press_ms=0, text_event_ms=0, clipboard_restore_delay_ms=0),
    )
    res = await ex.execute({"type": "set_value", "target": "Box", "value": "café 東京"})
    assert res["ok"] is True
    assert res["status"] == "verified"
    assert res["route"] == "keyboard_paste"
    assert store["val"] == "café 東京"

    # A failed delivery must leave the existing field and selection untouched.
    client.clipboard_set = lambda _: False
    before = client.key_events
    rejected = await ex.execute({"type": "set_value", "target": "Box", "value": "新しい"})
    assert not rejected["ok"] and rejected["error"] == "clipboard_unavailable"
    assert client.key_events == before and store["val"] == "café 東京"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_sway_gtk_zenity_direct_atspi_set_value_and_action(monkeypatch):
    if not shutil.which("sway") or not shutil.which("zenity"):
        pytest.skip("sway or zenity unavailable")

    with HeadlessSwayHarness(width=1280, height=720, enable_atspi=True) as harness:
        for k, v in harness.env.items():
            monkeypatch.setenv(k, v)
        for k in ("HYPRLAND_INSTANCE_SIGNATURE", "DISPLAY"):
            monkeypatch.delenv(k, raising=False)

        # Verify direct AT-SPI in a clean subprocess bound strictly to harness AT_SPI_BUS_ADDRESS
        # (PyGObject Atspi caches the D-Bus connection per process).
        probe = r'''
import asyncio, json, time
from seatbox.ax_tree import AXTreeDiffer
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.timing import FrameSubmissionFence

class ZeroIOClient:
    width = 1280
    height = 720
    class _H:
        available = False
    hypr = _H()
    keys = 0
    clicks = 0
    clips = 0
    async def move_abs(self, x, y): pass
    async def button(self, n, d): self.clicks += 1
    async def key(self, c, d): self.keys += 1
    async def modifiers(self, m): pass
    def clipboard_get(self): return None
    def clipboard_set(self, t): self.clips += 1; return True

async def main():
    ax = AXTreeDiffer()
    client = ZeroIOClient()
    ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax)
    # Wait until zenity entry appears on AT-SPI
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        rb = ax.read_editable_value(app_filter="zenity", require_focused=False)
        if rb.status in ("ok", "empty"):
            break
        await asyncio.sleep(0.05)

    r1 = await ex.execute({"type": "set_value", "app": "zenity", "value": "café 東京"})
    r2 = await ex.execute({"type": "set_value", "app": "zenity", "value": "Grüße"})
    # Confirm dialog via direct Atspi.Action.do_action on OK button!
    r3 = await ex.execute({"type": "activate", "app": "zenity", "target": "OK", "prefer_semantic": True})
    print(json.dumps({"r1": r1, "r2": r2, "r3": r3, "keys": client.keys, "clicks": client.clicks, "clips": client.clips}))

asyncio.run(main())
'''
        zproc = harness.launch_zenity_entry(entry_text="initial_val", title="Direct")
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            env=dict(harness.env, PYTHONPATH=str(Path(__file__).resolve().parents[1])),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout.strip())
        out_gtk, _ = zproc.communicate(timeout=4.0)

        assert data["r1"]["ok"] is True and data["r1"]["status"] == "verified"
        assert data["r1"]["route"] == "atspi_editable_text"
        assert data["r2"]["ok"] is True and data["r2"]["status"] == "verified"
        assert data["r2"]["route"] == "atspi_editable_text"
        assert data["r3"]["ok"] is True and data["r3"]["route"] == "atspi_action"
        assert data["keys"] == 0 and data["clicks"] == 0 and data["clips"] == 0
        assert zproc.returncode == 0
        assert out_gtk.rstrip("\n") == "Grüße"
