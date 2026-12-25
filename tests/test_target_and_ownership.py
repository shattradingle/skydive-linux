"""PR 4 tests: geometry change invalidation, observation IDs, window bounds/swap guards, ring matching, ownership, takeover resume."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from skydive.ax_tree import AXTreeDiffer
from skydive.frame_stream import FrameRingBuffer
from skydive.input_guard import InputGuard, QuietPeriods, UserInputConflict
from skydive.mcp_server import SkydiveMCPServer
from skydive.runtime import DesktopSessionOwner, build_runtime
from skydive.timing import FrameMeta, FrameSubmissionFence, ObservationRegistry, monotonic_ms
from skydive.window_control import WindowControlError, WindowController, plan_window_actions


def _frame(
    fid: int = 1,
    gen: int = 1,
    w: int = 1280,
    h: int = 720,
    src_w: int = 1920,
    src_h: int = 1080,
    req_scale: float = 0.6667,
    req_quality: int = 75,
    age_ms: float = 0.0,
    output_scale: int = 1,
    output_transform: int = 0,
) -> FrameMeta:
    return FrameMeta(
        frame_id=fid,
        generation=gen,
        capture_epoch_ms=1000 + fid * 10,
        capture_mono_ms=monotonic_ms() - age_ms,
        width=w,
        height=h,
        src_width=src_w,
        src_height=src_h,
        cap_ms=2.0,
        enc_ms=1.0,
        frame_hash=f"h{fid}",
        jpeg_bytes=b"\xff\xd8\xff\xd9",
        req_scale=req_scale,
        req_quality=req_quality,
        output_scale=output_scale,
        output_transform=output_transform,
    )


def test_geometry_change_advances_fence_and_updates_client_dimensions():
    rt = build_runtime()
    assert rt.fence.generation == 1
    assert (rt.client.width, rt.client.height) == (1920, 1080)

    # Simulate header received from skydive_wl after live resize 1920x1080 -> 1280x720
    changed = rt.client._apply_geometry_header({"out_w": 1280, "out_h": 720, "scale": 1, "transform": 0, "geom_seq": 2})
    assert changed is True
    assert (rt.client.width, rt.client.height) == (1280, 720)
    assert rt.fence.generation == 2
    # Normalized center (500, 500) must now map to (640, 360), not (960, 540)!
    sx, sy = rt.executor._to_screen_xy(500, 500, "normalized")
    assert abs(sx - 640) <= 1 and abs(sy - 360) <= 1


def test_unsupported_output_scale_or_transform_rejected():
    rt = build_runtime()
    # Valid HiDPI scale=2 and Wayland transforms 0..7 are supported by default since T0013
    rt.client._apply_geometry_header({"out_w": 1920, "out_h": 1080, "logical_w": 960, "logical_h": 540, "scale": 2, "transform": 0, "geom_seq": 2})
    assert rt.client.check_supported_geometry()[0] is True
    assert (rt.client.width, rt.client.height) == (960, 540)
    # Explicit opt-out flags still reject scaled/rotated outputs
    ok_opt, reason_opt = rt.client.check_supported_geometry(allow_scaled=False)
    assert ok_opt is False and "scale" in reason_opt

    # Invalid scale (<=0) and unmapped/corrupt transform (e.g. 99) MUST always be rejected
    rt.client._apply_geometry_header({"out_w": 1920, "out_h": 1080, "scale": 0, "transform": 0, "geom_seq": 3})
    ok_s, reason_s = rt.client.check_supported_geometry()
    assert ok_s is False and "scale" in reason_s

    rt.client._apply_geometry_header({"out_w": 1920, "out_h": 1080, "scale": 1, "transform": 99, "geom_seq": 4})
    ok_t, reason_t = rt.client.check_supported_geometry()
    assert ok_t is False and "transform" in reason_t


def test_observation_registry_rejects_stale_and_window_swap():
    fence = FrameSubmissionFence()
    reg = ObservationRegistry(fence=fence)
    obs = reg.record(
        frame=_frame(1, gen=1),
        window={"address": "0xAAA", "class": "editor", "title": "Doc", "at": [10, 10], "size": [400, 300]},
        ax_revision=1,
    )
    ok, _ = reg.validate(
        obs.observation_id,
        current_window={"address": "0xAAA", "class": "editor", "title": "Doc", "at": [10, 10], "size": [400, 300]},
        current_geometry=(1920, 1080, 1, 0),
    )
    assert ok is True

    # Same-size decoy window swap -> MUST reject!
    ok_swap, reason_swap = reg.validate(
        obs.observation_id,
        current_window={"address": "0xBBB", "class": "decoy", "title": "Doc", "at": [10, 10], "size": [400, 300]},
        current_geometry=(1920, 1080, 1, 0),
    )
    assert ok_swap is False and "window" in reason_swap

    # Moved window -> MUST reject!
    ok_move, reason_move = reg.validate(
        obs.observation_id,
        current_window={"address": "0xAAA", "class": "editor", "title": "Doc", "at": [200, 10], "size": [400, 300]},
        current_geometry=(1920, 1080, 1, 0),
    )
    assert ok_move is False and "moved" in reason_move

    # Resize / fence advance -> MUST reject!
    fence.advance()
    ok_gen, reason_gen = reg.validate(
        obs.observation_id,
        current_window={"address": "0xAAA", "class": "editor", "title": "Doc", "at": [10, 10], "size": [400, 300]},
        current_geometry=(1280, 720, 1, 0),
    )
    assert ok_gen is False and ("stale" in reason_gen or "geometry" in reason_gen)


def test_window_planner_rejects_omitted_coords_relative_move_and_unresolved_ax():
    win = {"address": "0x1", "class": "app", "at": [100, 50], "size": [400, 300]}
    with pytest.raises(WindowControlError, match="coordinates|omitted|target_guard"):
        plan_window_actions(win, [{"type": "click"}], target_guard=True)
    with pytest.raises(WindowControlError, match="relative|target_guard"):
        plan_window_actions(win, [{"type": "move", "relative": True, "dx": 10, "dy": 5}], target_guard=True)
    with pytest.raises(WindowControlError, match="element_id|ax|target_guard"):
        plan_window_actions(win, [{"type": "click", "element_id": 7}], target_guard=True)

    # With AX tree where element_id resolves inside window -> allowed and resolved to screen coords!
    ax = AXTreeDiffer()
    ax.ingest_nodes([
        {"native_key": "k1", "role": "push button", "name": "OK", "bounds": (150, 100, 80, 30)},
        {"native_key": "k2", "role": "push button", "name": "Outside", "bounds": (900, 900, 80, 30)},
    ])
    plan = plan_window_actions(win, [{"type": "click", "element_id": 1}], target_guard=True, ax=ax)
    assert plan[0]["x"] == 190 and plan[0]["y"] == 115 and plan[0]["coord_space"] == "screen"
    assert "element_id" not in plan[0]

    # AX element outside target window -> rejected!
    with pytest.raises(WindowControlError, match="target_guard"):
        plan_window_actions(win, [{"type": "click", "element_id": 2}], target_guard=True, ax=ax)


@pytest.mark.asyncio
async def test_window_controller_replans_after_focus_and_aborts_on_decoy_swap():
    class _FakeHypr:
        available = True

        def __init__(self) -> None:
            self.focused = "0xDEC0Y"
            self.moved_after_focus = False
            self.steal_focus_before_click = False

        def find_window(self, window=None, address=None, **_kwargs):
            key = address or window
            if key in ("target", "0xTGT"):
                at = [300, 200] if self.moved_after_focus else [100, 100]
                return {"address": "0xTGT", "class": "target", "title": "Target", "at": at, "size": [400, 300], "workspace": {"id": 1, "name": "1"}, "floating": False}
            return None

        def active_window(self):
            addr = "0xDEC0Y" if self.steal_focus_before_click else self.focused
            return {"address": addr, "class": "decoy" if addr == "0xDEC0Y" else "target", "workspace": {"id": 1, "name": "1"}}

        def is_window_visible(self, _win):
            return True, ""

        def focus_window(self, address=None, **_kwargs):
            self.focused = address or "0xTGT"
            self.moved_after_focus = True  # focusing shifted window position!
            return {"ok": True}

        def move_cursor_abs(self, _x, _y):
            return {"ok": True}

        def cursor_pos(self):
            return None

    class _FakeClient:
        width = 1920
        height = 1080

        def __init__(self):
            self.hypr = _FakeHypr()
            self.events = []

        async def start(self):
            return {"ok": True}

        async def close(self):
            return None

        async def move_rel(self, dx, dy):
            self.events.append(("rel", dx, dy))

        async def button(self, name, down):
            self.events.append(("btn", name, down))

        async def key(self, code, down):
            self.events.append(("key", code, down))

        async def modifiers(self, dep):
            self.events.append(("mods", dep))

    # Case 1: window moves when focused -> click lands at NEW center (300+200, 200+150)
    c1 = _FakeClient()
    wc1 = WindowController(client=c1)  # type: ignore[arg-type]
    res1 = await wc1.act("target", [{"type": "click", "x": 500, "y": 500}])
    assert res1["ok"] is True
    assert res1["results"][0]["x"] == 500 and res1["results"][0]["y"] == 350

    # Case 2: decoy steals focus right before step -> zero input in decoy!
    c2 = _FakeClient()
    wc2 = WindowController(client=c2)  # type: ignore[arg-type]
    orig_focus = c2.hypr.focus_window

    def focus_then_steal(**kw):
        out = orig_focus(**kw)
        c2.hypr.steal_focus_before_click = True
        return out

    c2.hypr.focus_window = focus_then_steal  # type: ignore[method-assign]
    res2 = await wc2.act("target", [{"type": "click", "x": 500, "y": 500}])
    assert res2["ok"] is False
    assert "focus" in res2["error"] or "window" in res2["error"]
    assert not any(e[0] in ("btn", "key") for e in c2.events)


def test_ring_buffer_matches_scale_quality_generation_and_age():
    fence = FrameSubmissionFence()
    ring = FrameRingBuffer(client=None, fence=fence, cursor_getter=lambda: (0, 0), scale=0.6667, quality=72)  # type: ignore[arg-type]
    ring.frames.append(_frame(1, gen=1, w=853, h=480, src_w=1280, src_h=720, req_scale=0.6667, req_quality=72, age_ms=10.0))

    # Matching scale/quality/gen/age -> hit
    assert ring.latest(scale=0.6667, quality=72, max_age_ms=250.0) is not None
    # Requesting scale=0.5 or scale=1.0 -> MUST NOT return 853x480!
    assert ring.latest(scale=0.5, quality=72, max_age_ms=250.0) is None
    assert ring.latest(scale=1.0, quality=72, max_age_ms=250.0) is None
    # Requesting different quality -> miss
    assert ring.latest(scale=0.6667, quality=90, max_age_ms=250.0) is None
    # Fence generation bumped -> miss
    fence.advance()
    assert ring.latest(scale=0.6667, quality=72, max_age_ms=250.0) is None


def test_desktop_session_owner_blocks_competing_client(tmp_path):
    lock_path = tmp_path / "skydive.lock"
    o1 = DesktopSessionOwner(lock_path=lock_path)
    o2 = DesktopSessionOwner(lock_path=lock_path)
    assert o1.try_acquire("session-1") is True
    assert o2.try_acquire("session-2") is False
    o1.release()
    assert o2.try_acquire("session-2") is True
    o2.release()


def test_takeover_stays_blocked_until_explicit_resume_with_fresh_observation():
    guard = InputGuard(quiet=QuietPeriods(pointer_ms=10, click_ms=10, keyboard_ms=10, drift_px=18))
    guard.mark_synthetic_cursor(100, 100)
    # Human moves cursor to (400, 400)
    with pytest.raises(UserInputConflict):
        guard.check_or_raise((400, 400), kind="click")
    # Even after quiet period passes, retrying at same new cursor stays blocked until explicit resume!
    guard.last_human_event_ms = monotonic_ms() - 1000.0
    with pytest.raises(UserInputConflict, match="resume|takeover"):
        guard.check_or_raise((400, 400), kind="click")

    # Explicit resume against fresh observation syncs cursor and clears takeover
    guard.resume_after_takeover((400, 400), observation_id="obs_fresh_1")
    guard.check_or_raise((400, 400), kind="click")


@pytest.mark.asyncio
async def test_mcp_snapshot_emits_observation_id_and_batch_rejects_stale_observation():
    server = SkydiveMCPServer()
    server._ensure_started = AsyncMock()
    server.client.capture = AsyncMock(return_value=_frame(1, gen=1))
    snap = await server._call_tool("skydive_snapshot", {})
    meta = json.loads(snap["content"][0]["text"])
    obs_id = meta["observation_id"]
    assert isinstance(obs_id, str) and obs_id

    # Advance fence (simulating display resize / takeover) -> batch referencing old observation_id must fail!
    server.fence.advance()
    res = await server._call_tool("skydive_batch", {
        "observation_id": obs_id,
        "actions": [{"type": "vfs", "op": "write", "path": "a.txt", "content": "x"}],
        "snapshot_after": False,
    })
    payload = json.loads(res["content"][0]["text"])
    assert payload["ok"] is False
    assert payload["status"] == "blocked"
    assert "observation" in payload["error"] or "stale" in payload["error"]
    assert server.vfs.list() == []
