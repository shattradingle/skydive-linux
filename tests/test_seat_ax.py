"""Verify accessibility across two independent D-Bus registries."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from seatbox.ax_worker import SeatAXTree
from seatbox.runtime import build_runtime
from seatbox.seat import SeatConfig, SeatManager


def test_no_private_bus_cannot_use_host(monkeypatch):
    monkeypatch.setattr("seatbox.ax_tree._load_atspi", lambda: pytest.fail("host AT-SPI used"))
    tree = SeatAXTree(SimpleNamespace(env={}, atspi_address=""))
    assert tree.snapshot_atspi()["mode"] == "unavailable"
    assert tree.read_editable_value().status == "unavailable"
    assert not tree.set_editable_text("no write").ok
    assert tree.privacy_nodes() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_two_private_accessibility_workers_cannot_cross_seats(monkeypatch):
    if not shutil.which("sway"):
        pytest.skip("requires sway")
    pytest.importorskip("gi")
    monkeypatch.setattr("seatbox.ax_tree._load_atspi", lambda: pytest.fail("host AT-SPI used"))
    manager = SeatManager()
    runtimes = []
    try:
        for label in ("FirstSeat", "OtherSeat"):
            created = manager.create(SeatConfig(width=640, height=480))
            assert created["ok"], created
            seat = created["handle"]
            assert seat.atspi_address
            rt = build_runtime(seat=seat)
            runtimes.append(rt)
            proc = subprocess.Popen(
                [sys.executable, "-c", """
import sys, gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk
app = Gtk.Application(application_id="org.seatbox." + sys.argv[1])
def show(app):
    window = Gtk.ApplicationWindow(application=app, title=sys.argv[1])
    window.set_child(Gtk.Button(label=sys.argv[1]))
    window.present()
app.connect("activate", show)
app.run([])
""", label],
                env=seat.env, start_new_session=True,
            )
            seat.track_process(proc)
        for rt, expected, absent in zip(runtimes, ("FirstSeat", "OtherSeat"), ("OtherSeat", "FirstSeat"), strict=True):
            for _ in range(80):
                snapshot = rt.ax.snapshot_atspi(disable_diff=True)
                if expected in snapshot["text"]:
                    break
                await asyncio.sleep(0.05)
            assert expected in snapshot["text"] and absent not in snapshot["text"], snapshot
            assert not rt.ax.do_default_action(target_name=absent).ok
            assert rt.ax.do_default_action(target_name=expected).ok
    finally:
        for rt in runtimes:
            rt.release_owner()
        manager.stop_all()
    assert all(not rt.seat.any_alive() for rt in runtimes)
