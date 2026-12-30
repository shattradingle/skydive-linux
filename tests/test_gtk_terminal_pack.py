"""tests: Native GTK4/Qt6 degenerate-bounds hardening & Terminal/TUI ctrl+shift+v/c adapter (25 tasks + negative)."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.adapters.terminal_adapter import TerminalAdapter, is_terminal_window
from seatbox.ax_tree import AXTreeDiffer, SemanticActionResult
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.native_client import NativeWaylandClient
from seatbox.policy import SecurityPolicy
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat import SeatConfig, SeatManager
from seatbox.timing import FrameSubmissionFence

HAS_SWAY_GTK = bool(shutil.which("sway") and shutil.which("dbus-run-session"))
HAS_TERMINAL = bool(shutil.which("alacritty") or shutil.which("foot") or shutil.which("kitty"))


@pytest.mark.integration
@pytest.mark.skipif(not (HAS_SWAY_GTK and HAS_TERMINAL), reason="sway/dbus/terminal not installed")
@pytest.mark.asyncio
async def test_gtk4_and_terminal_25_tasks_live(tmp_path: Path):
    """25/25 live GTK4 (15 tasks) + Terminal/TUI (10 tasks) inside SeatManager: 0 (0,0) misclicks, 0 unintended SIGINTs."""
    mgr = SeatManager()
    seat_id = f"gtk-term-{os.getpid()}"
    try:
        mgr.create(SeatConfig(seat_id=seat_id, width=1280, height=720))
        seat = mgr.attach(seat_id)

        # ==================================================================
        # PART A: 15 Live GTK4 AT-SPI tasks inside isolated Sway seat
        # ==================================================================
        state_file = tmp_path / "gtk_pack_state.json"
        app_py = tmp_path / "gtk_pack_app.py"
        app_py.write_text(
            """import json, os, sys
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

state_path = sys.argv[1]

class PackApp(Gtk.Application):
    def do_activate(self):
        win = Gtk.ApplicationWindow(application=self, title="GTK4 Pack")
        win.set_default_size(420, 260)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        win.set_child(box)

        entry = Gtk.Entry()
        entry.update_property([Gtk.AccessibleProperty.LABEL], ["Display Name"])
        entry.set_text("init")
        box.append(entry)

        sw = Gtk.Switch()
        sw.update_property([Gtk.AccessibleProperty.LABEL], ["Auto Sync"])
        box.append(sw)

        btn = Gtk.Button(label="Commit")
        def on_click(_b):
            data = {"name": entry.get_text(), "sync": bool(sw.get_active())}
            tmp = state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, state_path)
        btn.connect("clicked", on_click)
        box.append(btn)
        win.present()

PackApp().run([])
""",
            encoding="utf-8",
        )

        driver_py = tmp_path / "gtk_pack_driver.py"
        driver_py.write_text(
            f"""import asyncio, json, subprocess, sys, time
from pathlib import Path
from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.router import ActionContext, ActionRouter

state_file = Path({str(state_file)!r})
app_proc = subprocess.Popen([sys.executable, {str(app_py)!r}, str(state_file)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

async def main():
    ax = AXTreeDiffer()
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        snap = ax.snapshot_atspi(disable_diff=True)
        if "Display Name" in snap.get("text", "") and "Commit" in snap.get("text", ""):
            break
        time.sleep(0.08)

    router = ActionRouter([AtspiSemanticAdapter(ax)])
    ctx = ActionContext(seat_id="gtk-pack")
    tasks_done = 0
    try:
        # 5 cycles x 3 verified semantic actions = 15 live GTK4 tasks (0 mouse clicks, 0 (0,0) misclicks!)
        cases = [
            ("Alpha", True),
            ("café 東京", False),
            ("Grüße 42", True),
            ("Final_User", False),
            ("Ready_OK", True),
        ]
        for name_v, sync_v in cases:
            state_file.unlink(missing_ok=True)
            r1 = await router.execute({{"type": "set_value", "target": "Display Name", "value": name_v}}, ctx)
            assert r1["ok"] and r1["status"] == "verified", r1
            tasks_done += 1
            r2 = await router.execute({{"type": "ensure_checked", "target": "Auto Sync", "checked": sync_v}}, ctx)
            assert r2["ok"] and r2["status"] == "verified", r2
            tasks_done += 1
            r3 = await router.execute({{"type": "activate", "target": "Commit"}}, ctx)
            assert r3["ok"] and r3["status"] == "completed_unverified", r3
            tasks_done += 1
            dl = time.monotonic() + 2.0
            while time.monotonic() < dl and not state_file.exists():
                time.sleep(0.04)
            st = json.loads(state_file.read_text(encoding="utf-8"))
            assert st == {{"name": name_v, "sync": sync_v}}, f"Oracle mismatch: {{st}}"
    finally:
        app_proc.terminate()
        try:
            app_proc.wait(timeout=3)
        except Exception:
            app_proc.kill()
    print(json.dumps({{"ok": True, "gtk_tasks": tasks_done}}))

asyncio.run(main())
""",
            encoding="utf-8",
        )

        r_gtk = subprocess.run(
            [sys.executable, str(driver_py)],
            env={**seat.env, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        assert r_gtk.returncode == 0, f"GTK4 pack failed:\n{r_gtk.stdout}\n{r_gtk.stderr}"
        gtk_out = json.loads(r_gtk.stdout.strip().splitlines()[-1])
        assert gtk_out["gtk_tasks"] == 15

        # ==================================================================
        # PART B: 10 Live Terminal/TUI tasks inside isolated Sway seat
        # (Real terminal + shell trap verifying 0 unintended SIGINTs!)
        # ==================================================================
        sigint_flag = tmp_path / "sigint_fired.txt"
        shell_rc = tmp_path / "term_shell.sh"
        shell_rc.write_text(
            f"#!/bin/sh\ntrap 'echo SIGINT > {sigint_flag}' INT\nexec sh -i\n",
            encoding="utf-8",
        )
        shell_rc.chmod(0o755)

        term_bin = shutil.which("alacritty") or shutil.which("foot") or shutil.which("kitty")
        assert term_bin is not None
        term_class = Path(term_bin).name
        if term_class == "alacritty":
            term_argv = [term_bin, "-e", str(shell_rc)]
        elif term_class == "foot":
            term_argv = [term_bin, str(shell_rc)]
        else:
            term_argv = [term_bin, str(shell_rc)]

        client = NativeWaylandClient(env=seat.env)
        await client.start()
        term_proc = subprocess.Popen(
            term_argv,
            env=dict(seat.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            # Wait for terminal window to map on headless Sway
            h0 = (await client.capture(1, 1, scale=0.5, quality=70, overlay_cursor=False)).frame_hash
            dl = time.monotonic() + 4.0
            while time.monotonic() < dl:
                f = await client.capture(2, 1, scale=0.5, quality=70, overlay_cursor=False)
                if f.frame_hash != h0:
                    break
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.25)

            fence = FrameSubmissionFence()
            ex = DesktopExecutor(
                client, fence=fence, guard=InputGuard(enabled=False),
                settings=ExecutorSettings(press_ms=2.0, text_event_ms=1.0),
                policy=SecurityPolicy(allow_launch=True, allowed_file_roots=(tmp_path,)),
            )
            ex.runtime = SimpleNamespace(client=client, fence=fence, executor=ex, seat=seat)
            assert is_terminal_window(seat.focused_window())

            term_tasks = 0
            for idx in range(1, 11):
                out_f = tmp_path / f"term_out_{idx}.txt"
                marker = f"TERM_OK_{idx}"
                cmd_str = f"echo {marker} > {out_f}"
                res = await ex.execute(
                    {
                        "type": "terminal_run",
                        "command": cmd_str,
                        "marker_file": str(out_f),
                        "expect_marker": marker,
                        "timeout_ms": 3000,
                    },
                )
                assert res["ok"] is True and res["status"] == "verified", f"Term task {idx} failed: {res}"
                assert res["evidence"]["chord"] == "ctrl+shift+v+enter"
                assert marker in out_f.read_text(encoding="utf-8")
                term_tasks += 1

            assert term_tasks == 10
            assert not sigint_flag.exists(), "Unintended SIGINT fired inside terminal!"
        finally:
            term_proc.terminate()
            try:
                term_proc.wait(timeout=3)
            except Exception:
                term_proc.kill()
            await client.close()
    finally:
        mgr.stop(seat_id)


@pytest.mark.asyncio
async def test_gtk_terminal_negative_chords_and_noneditable_set_value():
    """Negative: terminal paste uses ctrl+shift+v (not ctrl+v), copy uses ctrl+shift+c (not ctrl+c), set_value refuses safely; degenerate (0,0) bounds never click (0,0)."""
    assert is_terminal_window({"class": "Alacritty"}) is True
    assert is_terminal_window({"class": "kitty"}) is True
    assert is_terminal_window({"class": "foot"}) is True
    assert is_terminal_window({"class": "chromium"}) is False

    chords_sent: list[list[str]] = []
    clip = {"val": "orig_clip"}

    class _FakeClient:
        def clipboard_get(self) -> str:
            return clip["val"]

        def clipboard_set(self, txt: str) -> bool:
            clip["val"] = txt
            return True

    class _FakeExec:
        async def press_chord(self, chord: list[str]) -> None:
            chords_sent.append(list(chord))
            if list(chord) == ["ctrl", "shift", "c"]:
                clip["val"] = "fresh selection"

    rt = SimpleNamespace(client=_FakeClient(), executor=_FakeExec())
    t_adapter = TerminalAdapter(paste_settle_ms=0.0)
    router = ActionRouter([t_adapter])
    ctx = ActionContext(seat_id="term-neg", runtime=rt, window={"class": "kitty", "title": "zsh"})

    # 1. paste MUST dispatch ctrl+shift+v (NEVER ctrl+v!)
    r_paste = await router.execute({"type": "paste", "text": "echo hi"}, ctx)
    assert r_paste["ok"] is True and r_paste["status"] == "completed_unverified"
    assert chords_sent[-1] == ["ctrl", "shift", "v"]
    assert ["ctrl", "v"] not in chords_sent
    assert clip["val"] == "orig_clip"

    # 2. clipboard_read MUST dispatch ctrl+shift+c (NEVER ctrl+c SIGINT!)
    r_copy = await router.execute({"type": "clipboard_read"}, ctx)
    assert r_copy["ok"] is True and r_copy["status"] == "verified"
    assert chords_sent[-1] == ["ctrl", "shift", "c"]
    assert ["ctrl", "c"] not in chords_sent
    assert r_copy["evidence"]["text"] == "fresh selection"
    stale = await router.execute({"type": "clipboard_read"}, ctx)
    assert not stale["ok"] and stale["status"] == "unverified"
    assert "fresh selection" not in str(stale)
    clip["val"] = None
    missing = await router.execute({"type": "clipboard_read", "copy_selection": False}, ctx)
    assert not missing["ok"] and missing["status"] == "unavailable"

    # 3. set_value on a terminal MUST refuse safely (status=='unsupported') and send 0 keystrokes!
    chords_before = len(chords_sent)
    r_set = await router.execute({"type": "set_value", "target": "Terminal", "value": "rm -rf"}, ctx)
    assert r_set["ok"] is False
    assert r_set["status"] == "unsupported"
    assert len(chords_sent) == chords_before  # ZERO ctrl+a / backspace sent!

    # 4. GTK4/Qt6 degenerate (0,0) bounds node: bypasses via direct AT-SPI Action when supported,
    #    and returns degenerate_bounds_needs_window_crop (0 clicks at (0,0)) when unsupported!
    ax = AXTreeDiffer()
    ax.ingest_nodes([
        {"native_key": "gtk/b1", "role": "button", "name": "Save", "states": ["sensitive"], "bounds": (0, 0, 0, 0)},
        {"native_key": "gtk/b2", "role": "button", "name": "CustomCanvasBtn", "states": ["sensitive"], "bounds": (0, 0, 0, 0)},
    ], disable_diff=True)

    def _fake_do_action(**kw: Any) -> SemanticActionResult:
        if kw.get("target_name") == "Save":
            return SemanticActionResult(ok=True, status="ok", route="atspi_action", role="button", name="Save", match_count=1)
        return SemanticActionResult(ok=False, status="unsupported", route="atspi_action", role="button", name="CustomCanvasBtn", match_count=1, error="no_action")

    ax.do_default_action = _fake_do_action  # type: ignore[method-assign]
    atspi = AtspiSemanticAdapter(ax)
    r_b1 = await atspi.execute({"type": "activate", "target": "Save"}, ActionContext())
    assert r_b1["ok"] is True and r_b1["status"] == "completed_unverified"
    assert r_b1["evidence"].get("degenerate_bounds_bypassed") is True

    r_b2 = await atspi.execute({"type": "activate", "target": "CustomCanvasBtn"}, ActionContext())
    assert r_b2["ok"] is False and r_b2["status"] == "unsupported"
    assert r_b2["error"] == "degenerate_bounds_needs_window_crop"
    assert r_b2["evidence"].get("never_click_origin") is True


@pytest.mark.asyncio
async def test_terminal_rejects_stale_marker_and_preserves_a_new_clipboard(tmp_path):
    from unittest.mock import AsyncMock

    marker = tmp_path / "result"
    marker.write_text("old success")
    clip = {"value": "prior"}
    client = SimpleNamespace(
        clipboard_get=lambda: clip["value"],
        clipboard_set=lambda s: not clip.update(value=s),
        width=800, height=600, hypr=SimpleNamespace(available=False),
    )
    executor = DesktopExecutor(client, guard=InputGuard(enabled=False),
                               policy=SecurityPolicy(allow_launch=True, allowed_file_roots=(tmp_path,)))
    runtime = SimpleNamespace(client=client, executor=executor,
                              seat=SimpleNamespace(focused_window=lambda: {"class": "foot"}))
    executor.runtime = runtime
    executor.press_chord = AsyncMock(side_effect=lambda keys: clip.update(value="user copy"))
    ctx = ActionContext(runtime=runtime, window={"class": "foot"})
    result = await TerminalAdapter(paste_settle_ms=0).execute(
        {"type": "terminal_run", "command": "true", "marker_file": str(marker),
         "expect_marker": "success", "timeout_ms": 25}, ctx,
    )
    assert not result["ok"] and result["status"] == "timed_out"
    assert clip["value"] == "user copy"
    executor.press_chord.reset_mock()
    assert (await executor.execute({"type": "paste", "text": "example"}))["ok"]
    executor.press_chord.assert_awaited_once_with(["ctrl", "shift", "v"])
    assert clip["value"] == "user copy"
