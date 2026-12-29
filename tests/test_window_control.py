from __future__ import annotations

import pytest

from seatbox.native_client import HyprIPC
from seatbox.window_control import (
    WindowControlError,
    check_send_shortcut_safety,
    guard_window_xy,
    plan_window_actions,
    resolve_window_xy,
)


def _sample_win(**overrides):
    w = {
        "address": "0x1234",
        "class": "robloxstudiobeta.exe",
        "title": "Roblox Studio",
        "at": [100, 50],
        "size": [1001, 501],
        "floating": True,
        "xwayland": True,
        "workspace": {"id": 1, "name": "1"},
        "monitor": 1,
    }
    w.update(overrides)
    return w


def test_resolve_window_xy_normalized_and_window_px():
    w = _sample_win()
    assert resolve_window_xy(w, 0, 0, "normalized") == (100, 50)
    assert resolve_window_xy(w, 500, 500, "normalized") == (600, 300)
    assert resolve_window_xy(w, 1000, 1000, "normalized") == (1100, 550)
    assert resolve_window_xy(w, 40, 20, "window") == (140, 70)
    assert resolve_window_xy(w, 999, 888, "screen") == (999, 888)


def test_guard_window_xy_refuses_outside():
    w = _sample_win()
    guard_window_xy(w, 100, 50)
    guard_window_xy(w, 1100, 550)
    with pytest.raises(WindowControlError, match="target_guard refused"):
        guard_window_xy(w, 99, 50)
    with pytest.raises(WindowControlError, match="target_guard refused"):
        guard_window_xy(w, 1101, 550)


def test_plan_window_actions_clamps_normalized_and_blocks_outside_screen():
    w = _sample_win()
    plan = plan_window_actions(w, [{"type": "click", "x": 500, "y": 500}])
    assert plan[0]["x"] == 600 and plan[0]["y"] == 300 and plan[0]["coord_space"] == "screen"
    with pytest.raises(WindowControlError):
        plan_window_actions(w, [{"type": "click", "x": 5, "y": 5, "coord_space": "screen"}])


def test_xwayland_bg_send_shortcut_refused():
    w1 = _sample_win(address="0x1", xwayland=True)
    w2 = _sample_win(address="0x2", xwayland=True)
    ok, why = check_send_shortcut_safety(w1, w2, background=True)
    assert not ok and "xwayland_bg_send_shortcut_refused" in why
    assert check_send_shortcut_safety(w1, w2, background=False)[0]
    assert check_send_shortcut_safety(w1, w1, background=True)[0]
    assert check_send_shortcut_safety(_sample_win(address="0x1", xwayland=False), w2, background=True)[0]


def test_fit_window_clamps_offscreen_floating_window():
    calls = []

    class FakeHypr(HyprIPC):
        def __init__(self):
            self.sock_path = ""

        def window_monitor(self, win):
            return {"id": 1, "x": 0, "y": 0, "width": 1920, "height": 1080, "reserved": [0, 0, 0, 46]}

        def move_window_px(self, address, x, y):
            calls.append(("move", address, x, y))
            return {"ok": True}

        def resize_window_px(self, address, w, h):
            calls.append(("resize", address, w, h))
            return {"ok": True}

    h = FakeHypr()
    w = _sample_win(at=[341, -105], size=[1280, 891], floating=True)
    res = h.fit_window(w, pad=16)
    assert res["ok"] and res["moved"] and not res["resized"]
    assert res["at"] == [341, 16]
    assert calls == [("move", "0x1234", 341, 16)]
