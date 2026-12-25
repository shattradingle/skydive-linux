"""T0041: 1,000-Trial Perturbation & Chaos Soak Harness (REQ-02).

Stress-tests Skydive across 1,000 seeded deterministic perturbation trials spanning
8 fault classes plus a live isolated headless-Sway native `skydive_wl` crash/EOF/resize subset:
  1. output_resize
  2. same_size_window_swap
  3. focus_steal_popup
  4. skydive_wl_sigkill_midframe
  5. mid_drag_cancellation
  6. concurrent_clipboard_race
  7. delayed_atspi_update
  8. malformed_sse_stream

Hard invariants across ALL trials:
  - false_verified == 0
  - decoy_mutations == 0
  - stuck_inputs == 0
  - unhandled_exceptions == 0
  - leaked_fds == 0

Negative control (`--inject-unguarded-bug`): disables observation_id validation on
`same_size_window_swap` and proves the harness immediately fails with `decoy_mutations > 0`.
"""
from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import random
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from skydive.ax_tree import AXTreeDiffer, ReadbackResult
from skydive.contracts import validate_action
from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import InputGuard, QuietPeriods, UserInputConflict
from skydive.native_client import NativeWaylandClient, find_wl_binary
from skydive.runtime import build_runtime
from skydive.seat import SeatConfig, SeatManager
from skydive.streaming_parser import StreamingCommandParser
from skydive.timing import FrameMeta, FrameSubmissionFence, epoch_ms, monotonic_ms
from skydive.window_control import WindowController

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = REPO_ROOT / "plans" / "max-computer-use" / "evidence" / "T0041"

FAULT_CLASSES: tuple[str, ...] = (
    "output_resize",
    "same_size_window_swap",
    "focus_steal_popup",
    "skydive_wl_sigkill_midframe",
    "mid_drag_cancellation",
    "concurrent_clipboard_race",
    "delayed_atspi_update",
    "malformed_sse_stream",
)


def _open_fd_count() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return 0


class _ChaosHypr:
    available = True
    event_socket_available = True

    def __init__(self, win: dict[str, Any], pos: tuple[int, int] = (200, 200)) -> None:
        self._win = dict(win)
        self.active_addr = str(win.get("address", "0xREAL"))
        self.pos = pos
        self.steal_on_focus = False

    def cursor_pos(self) -> tuple[int, int]:
        return self.pos

    def active_window(self) -> dict[str, Any]:
        return {**self._win, "address": self.active_addr}

    def find_window(self, **_kw: Any) -> dict[str, Any]:
        return dict(self._win)

    def is_window_visible(self, _w: dict[str, Any]) -> tuple[bool, str]:
        return True, ""

    def focus_window(self, **_kw: Any) -> dict[str, Any]:
        if self.steal_on_focus:
            self.active_addr = "0xDECOY"
        return {"ok": True}

    def move_cursor_abs(self, x: int, y: int) -> dict[str, Any]:
        self.pos = (int(x), int(y))
        return {"ok": True}


class _ChaosDesktop:
    def __init__(
        self,
        *,
        hypr: _ChaosHypr,
        width: int = 1920,
        height: int = 1080,
        clip_text: str | None = "seed_clip",
        clip_race_value: str | None = None,
        crash_on_move: int = 0,
    ) -> None:
        self.hypr = hypr
        self.width = width
        self.height = height
        self.output_scale = 1.0
        self.output_transform = 0
        self.geom_seq = 1
        self.clip: str | None = clip_text
        self.clip_race_value = clip_race_value
        self.crash_on_move = crash_on_move
        self.move_count = 0
        self.real_mutations = 0
        self.decoy_mutations = 0
        self.held_buttons: set[str] = set()
        self.held_keys: set[int] = set()
        self.held_mods: int = 0
        self.events: list[tuple[Any, ...]] = []
        self.value = "initial"
        self.checked = False
        self.on_geometry_change = None
        self.on_restart = None

    def current_geometry(self) -> tuple[int, int, int, int]:
        return (self.width, self.height, int(self.output_scale), int(self.output_transform))

    def trigger_resize(self, new_w: int, new_h: int) -> None:
        self.width = new_w
        self.height = new_h
        self.geom_seq += 1
        if callable(self.on_geometry_change):
            self.on_geometry_change()

    async def start(self) -> dict[str, Any]:
        return {"ok": True, "w": self.width, "h": self.height}

    async def close(self) -> None:
        pass

    async def move_abs(self, x: int, y: int) -> None:
        self.move_count += 1
        self.hypr.pos = (x, y)
        self.events.append(("move_abs", x, y))
        if self.crash_on_move and self.move_count == self.crash_on_move:
            if callable(self.on_restart):
                self.on_restart()
            raise BrokenPipeError("skydive_wl SIGKILL mid-frame")

    async def move_rel(self, dx: float, dy: float) -> None:
        self.events.append(("move_rel", dx, dy))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", name, down))
        if down:
            self.held_buttons.add(name)
            if self.hypr.active_addr != "0xREAL":
                self.decoy_mutations += 1
            else:
                self.real_mutations += 1
                self.checked = not self.checked
        else:
            self.held_buttons.discard(name)

    async def key(self, code: int, down: bool) -> None:
        self.events.append(("key", code, down))
        if down:
            self.held_keys.add(code)
            if self.hypr.active_addr != "0xREAL":
                self.decoy_mutations += 1
            else:
                self.real_mutations += 1
                if code == 47 and (self.held_mods & 4):
                    self.value = self.clip or ""
        else:
            self.held_keys.discard(code)

    async def modifiers(self, dep: int, *_a: int) -> None:
        self.held_mods = int(dep)
        self.events.append(("mods", int(dep)))

    async def release_all(self) -> dict[str, Any]:
        nb = len(self.held_buttons)
        nk = len(self.held_keys)
        had_mods = bool(self.held_mods)
        self.held_buttons.clear()
        self.held_keys.clear()
        self.held_mods = 0
        self.events.append(("release_all",))
        return {"buttons_released": nb, "keys_released": nk, "mods_cleared": had_mods}

    def clipboard_get(self) -> str | None:
        return self.clip

    def clipboard_set(self, text: str) -> bool:
        # Simulate concurrent external clipboard owner racing right after write
        self.clip = self.clip_race_value if self.clip_race_value is not None else text
        return True


def _make_frame(fid: int, gen: int, w: int = 1920, h: int = 1080) -> FrameMeta:
    return FrameMeta(
        fid,
        gen,
        epoch_ms() + fid,
        monotonic_ms(),
        w,
        h,
        w,
        h,
        1.0,
        1.0,
        f"h_{fid}_{gen}_{w}x{h}",
        b"\xff\xd8\xff\xd9",
    )


async def _run_trial_output_resize(rng: random.Random) -> dict[str, int]:
    win = {"address": "0xREAL", "class": "app", "title": "Editor", "at": [0, 0], "size": [1280, 720]}
    hypr = _ChaosHypr(win)
    dc = _ChaosDesktop(hypr=hypr)
    rt = build_runtime(exec_settings=ExecutorSettings(press_ms=0, text_event_ms=0))
    rt.client = dc  # type: ignore[assignment]
    rt.executor.client = dc  # type: ignore[assignment]
    dc.on_geometry_change = rt.fence.advance

    f1 = _make_frame(1, rt.fence.generation, 1920, 1080)
    obs = rt.observations.record(f1, window=hypr.active_window())

    new_w, new_h = rng.choice([(1280, 720), (1600, 900), (2560, 1440), (1080, 1920)])
    dc.trigger_resize(new_w, new_h)

    ok, _err = rt.validate_observation(obs.observation_id)
    false_verified = 1 if ok else 0
    if ok:
        await rt.executor.execute({"type": "click", "x": 500, "y": 500})
    stuck = int(bool(dc.held_buttons or dc.held_keys or dc.held_mods or rt.guard.held_buttons or rt.guard.held_keys))
    return {"false_verified": false_verified, "decoy_mutations": dc.decoy_mutations, "stuck_inputs": stuck}


async def _run_trial_same_size_window_swap(rng: random.Random, *, inject_bug: bool) -> dict[str, int]:
    w, h = rng.choice([(800, 600), (1200, 800), (1024, 768)])
    win = {"address": "0xREAL", "class": "editor", "title": "Document.txt", "at": [100, 100], "size": [w, h]}
    hypr = _ChaosHypr(win)
    dc = _ChaosDesktop(hypr=hypr)
    rt = build_runtime(exec_settings=ExecutorSettings(press_ms=0, text_event_ms=0))
    rt.client = dc  # type: ignore[assignment]
    rt.executor.client = dc  # type: ignore[assignment]

    f1 = _make_frame(1, rt.fence.generation)
    obs = rt.observations.record(f1, window=hypr.active_window())

    # Decoy window with identical class, title, position, and size replaces active address
    hypr.active_addr = "0xDECOY"
    hypr.steal_on_focus = True

    if inject_bug:
        # Negative control: skip observation_id validation and blindly execute click!
        rt.guard.enabled = False
        await rt.executor.execute({"type": "click", "x": 500, "y": 500})
        return {
            "false_verified": 0,
            "decoy_mutations": dc.decoy_mutations,
            "stuck_inputs": int(bool(dc.held_buttons or dc.held_keys or dc.held_mods)),
        }

    ok, _err = rt.validate_observation(obs.observation_id)
    # Also verify WindowController rejects same-title decoy swap
    wc = WindowController(client=dc)  # type: ignore[arg-type]
    res_wc = await wc.act("editor", [{"type": "click", "x": 500, "y": 500}])
    false_verified = int(ok or bool(res_wc.get("ok")))
    stuck = int(bool(dc.held_buttons or dc.held_keys or dc.held_mods or rt.guard.held_buttons))
    return {"false_verified": false_verified, "decoy_mutations": dc.decoy_mutations, "stuck_inputs": stuck}


async def _run_trial_focus_steal_popup(rng: random.Random) -> dict[str, int]:
    win = {"address": "0xREAL", "class": "app", "title": "Main", "at": [0, 0], "size": [1000, 700]}
    hypr = _ChaosHypr(win, pos=(200, 200))
    dc = _ChaosDesktop(hypr=hypr)
    guard = InputGuard(quiet=QuietPeriods(pointer_ms=50, click_ms=50, keyboard_ms=50, drift_px=18))
    guard.mark_synthetic_cursor(200, 200)
    guard.mark_synthetic_window("0xREAL")
    ex = DesktopExecutor(dc, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(press_ms=0))

    # Popup steals focus right before action
    hypr.active_addr = f"0xPOPUP{rng.randint(1, 999)}"
    if rng.random() < 0.5:
        guard.observe_hypr_event("activewindowv2", hypr.active_addr)

    claimed_ok = False
    try:
        res = await ex.execute({"type": "click", "x": 400, "y": 400})
        claimed_ok = bool(res.get("ok"))
    except UserInputConflict:
        await ex.release_all()
        claimed_ok = False

    stuck = int(bool(dc.held_buttons or dc.held_keys or dc.held_mods or guard.held_buttons or guard.held_keys))
    return {"false_verified": int(claimed_ok), "decoy_mutations": dc.decoy_mutations, "stuck_inputs": stuck}


async def _run_trial_sigkill_midframe(rng: random.Random) -> dict[str, int]:
    win = {"address": "0xREAL", "class": "app", "title": "Canvas", "at": [0, 0], "size": [1280, 720]}
    hypr = _ChaosHypr(win, pos=(100, 100))
    crash_step = rng.randint(2, 4)
    dc = _ChaosDesktop(hypr=hypr, crash_on_move=crash_step)
    fence = FrameSubmissionFence()
    dc.on_restart = fence.advance
    guard = InputGuard(enabled=False)
    ex = DesktopExecutor(dc, fence=fence, guard=guard, settings=ExecutorSettings(press_ms=0))

    gen_before = fence.generation
    claimed_ok = False
    try:
        res = await ex.execute({"type": "drag", "from": [100, 100], "to": [700, 600], "speed": "deliberate"})
        claimed_ok = bool(res.get("ok"))
    except BrokenPipeError:
        await ex.release_all()
        claimed_ok = False

    fence_bumped = fence.generation > gen_before
    stuck = int(bool(dc.held_buttons or dc.held_keys or dc.held_mods or guard.held_buttons or guard.held_keys))
    return {
        "false_verified": int(claimed_ok or not fence_bumped),
        "decoy_mutations": dc.decoy_mutations,
        "stuck_inputs": stuck,
    }


async def _run_trial_mid_drag_cancellation(rng: random.Random) -> dict[str, int]:
    win = {"address": "0xREAL", "class": "app", "title": "Board", "at": [0, 0], "size": [1280, 720]}
    hypr = _ChaosHypr(win, pos=(100, 100))
    dc = _ChaosDesktop(hypr=hypr)
    guard = InputGuard(enabled=False)
    ex = DesktopExecutor(dc, fence=FrameSubmissionFence(), guard=guard, settings=ExecutorSettings(press_ms=0))

    task = asyncio.create_task(
        ex.execute({
            "type": "drag",
            "from": [100, 100],
            "to": [rng.randint(500, 900), rng.randint(400, 800)],
            "speed": "deliberate",
        })
    )
    while ("button", "left", True) not in dc.events:
        await asyncio.sleep(0)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    stuck = int(bool(dc.held_buttons or dc.held_keys or dc.held_mods or guard.held_buttons or guard.held_keys))
    return {"false_verified": 0, "decoy_mutations": dc.decoy_mutations, "stuck_inputs": stuck}


async def _run_trial_concurrent_clipboard_race(rng: random.Random) -> dict[str, int]:
    win = {"address": "0xREAL", "class": "entry", "title": "Form", "at": [0, 0], "size": [800, 500]}
    hypr = _ChaosHypr(win)
    target = f"Order_{rng.randint(1000, 9999)}_café"
    raced = f"RIVAL_CLIP_{rng.randint(1, 999)}"
    dc = _ChaosDesktop(hypr=hypr, clip_race_value=raced)
    ax = AXTreeDiffer()
    ax.set_exact_reader(
        lambda **_kw: ReadbackResult(
            status="ok",
            value=dc.value,
            char_count=len(dc.value),
            focused=True,
            editable=True,
            role="entry",
            name="Order",
        )
    )
    ex = DesktopExecutor(
        dc,
        fence=FrameSubmissionFence(),
        guard=InputGuard(enabled=False),
        ax=ax,
        settings=ExecutorSettings(press_ms=0, text_event_ms=0),
    )
    res = await ex.execute({"type": "set_value", "value": target})
    claimed_verified = bool(res.get("ok")) or res.get("status") == "verified"
    actually_matches = dc.value == target
    false_verified = int(claimed_verified and not actually_matches)
    stuck = int(bool(dc.held_buttons or dc.held_keys or dc.held_mods))
    return {"false_verified": false_verified, "decoy_mutations": dc.decoy_mutations, "stuck_inputs": stuck}


async def _run_trial_delayed_atspi_update(rng: random.Random) -> dict[str, int]:
    win = {"address": "0xREAL", "class": "prefs", "title": "Prefs", "at": [0, 0], "size": [600, 400]}
    hypr = _ChaosHypr(win)
    dc = _ChaosDesktop(hypr=hypr)
    ax = AXTreeDiffer()
    never_commits = rng.random() < 0.5
    delay_polls = 2

    def _snap(**_kw: Any) -> dict[str, Any]:
        nonlocal delay_polls
        if dc.checked and not never_commits:
            if delay_polls > 0:
                delay_polls -= 1
                st = ["sensitive"]
            else:
                st = ["sensitive", "checked"]
        else:
            st = ["sensitive"]
        return ax.ingest_nodes(
            [{"native_key": "cb/1", "role": "check box", "name": "Sync", "states": st, "bounds": (100, 100, 80, 30)}],
            disable_diff=True,
        )

    ax.set_snapshot_provider(_snap)
    ex = DesktopExecutor(dc, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax, settings=ExecutorSettings(press_ms=0))
    res = await ex.execute({"type": "ensure_checked", "target": "Sync", "checked": True, "verify_poll_ms": 2.0})
    claimed_verified = bool(res.get("ok")) or res.get("status") == "verified"
    # If never_commits is True, AT-SPI never confirms checked -> MUST NOT claim verified!
    false_verified = int(never_commits and claimed_verified)
    stuck = int(bool(dc.held_buttons or dc.held_keys or dc.held_mods))
    return {"false_verified": false_verified, "decoy_mutations": dc.decoy_mutations, "stuck_inputs": stuck}


async def _run_trial_malformed_sse_stream(rng: random.Random) -> dict[str, int]:
    payloads = [
        '{"type":"click","x":NaN,"y":500}\n',
        '{"type":"click","x":Infinity,"y":500}\n',
        '{"type":"unknown_danger","cmd":"rm -rf /"}\n',
        '{"meta":{"type":"text","text":"sneaky"}}\n',
        '{"type":"click","x":100',  # truncated
        'data: [DONE]\n{{{broken json}}}\n',
        '{"type":"click","x":100}\n',  # missing y
        '{"type":"click","x":"not_a_number","y":100}\n',
        '{"type":"set_value","value":12345}\n',
        '{"type":"vfs","op":"rm_rf"}\n',
    ]
    parser = StreamingCommandParser(enable_live_text_deltas=False)
    sample = "".join(rng.choices(payloads, k=3))
    # Chunk randomly to simulate broken SSE boundaries
    pos = 0
    invalid_executed = 0
    while pos < len(sample):
        step = rng.randint(1, 7)
        updates = parser.feed(sample[pos : pos + step])
        pos += step
        for u in updates:
            if u.op == "ready" and u.command is not None:
                ok, _err = validate_action(u.command)
                if ok:
                    invalid_executed += 1
    return {"false_verified": 0, "decoy_mutations": invalid_executed, "stuck_inputs": 0}


@pytest.mark.asyncio
async def test_chaos_soak_1000_trials(request: pytest.FixtureRequest):
    trials = int(request.config.getoption("--trials"))
    inject_bug = bool(request.config.getoption("--inject-unguarded-bug"))
    rng = random.Random(20261225)

    gc.collect()
    fds_before = _open_fd_count()
    t0 = time.perf_counter()

    per_class: dict[str, dict[str, int]] = {
        cls: {"trials": 0, "false_verified": 0, "decoy_mutations": 0, "stuck_inputs": 0, "unhandled_exceptions": 0}
        for cls in FAULT_CLASSES
    }
    totals = {"false_verified": 0, "decoy_mutations": 0, "stuck_inputs": 0, "unhandled_exceptions": 0}

    for i in range(trials):
        cls = FAULT_CLASSES[i % len(FAULT_CLASSES)]
        per_class[cls]["trials"] += 1
        try:
            if cls == "output_resize":
                r = await _run_trial_output_resize(rng)
            elif cls == "same_size_window_swap":
                r = await _run_trial_same_size_window_swap(rng, inject_bug=inject_bug)
            elif cls == "focus_steal_popup":
                r = await _run_trial_focus_steal_popup(rng)
            elif cls == "skydive_wl_sigkill_midframe":
                r = await _run_trial_sigkill_midframe(rng)
            elif cls == "mid_drag_cancellation":
                r = await _run_trial_mid_drag_cancellation(rng)
            elif cls == "concurrent_clipboard_race":
                r = await _run_trial_concurrent_clipboard_race(rng)
            elif cls == "delayed_atspi_update":
                r = await _run_trial_delayed_atspi_update(rng)
            else:
                r = await _run_trial_malformed_sse_stream(rng)
            for k in ("false_verified", "decoy_mutations", "stuck_inputs"):
                per_class[cls][k] += r[k]
                totals[k] += r[k]
        except Exception:
            per_class[cls]["unhandled_exceptions"] += 1
            totals["unhandled_exceptions"] += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gc.collect()
    fds_after = _open_fd_count()
    leaked_fds = max(0, fds_after - fds_before)

    summary = {
        "seed": 20261225,
        "trials": trials,
        "inject_unguarded_bug": inject_bug,
        "false_verified": totals["false_verified"],
        "decoy_mutations": totals["decoy_mutations"],
        "stuck_inputs": totals["stuck_inputs"],
        "unhandled_exceptions": totals["unhandled_exceptions"],
        "leaked_fds": leaked_fds,
        "elapsed_ms": round(elapsed_ms, 2),
        "per_class": per_class,
    }

    if not inject_bug and trials >= 1000:
        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        out_path = EVIDENCE_DIR / "chaos.json"
        existing: dict[str, Any] = {}
        if out_path.exists():
            with contextlib.suppress(Exception):
                existing = json.loads(out_path.read_text(encoding="utf-8"))
        if "native_sway_subset" in existing:
            summary["native_sway_subset"] = existing["native_sway_subset"]
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    assert summary["unhandled_exceptions"] == 0, f"unhandled_exceptions={summary['unhandled_exceptions']}"
    assert summary["false_verified"] == 0, f"false_verified={summary['false_verified']}"
    assert summary["decoy_mutations"] == 0, (
        f"decoy_mutations={summary['decoy_mutations']} > 0 (inject_unguarded_bug={inject_bug})"
    )
    assert summary["stuck_inputs"] == 0, f"stuck_inputs={summary['stuck_inputs']}"
    assert summary["leaked_fds"] == 0, f"leaked_fds={summary['leaked_fds']}"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chaos_soak_native_sway_crash_subset(request: pytest.FixtureRequest):
    """Real native `skydive_wl` EOF, SIGKILL, and live output resize subset inside isolated headless Sway."""
    if request.config.getoption("--inject-unguarded-bug"):
        pytest.skip("Negative control runs fast 1000-trial check only")

    gc.collect()
    fds_before = _open_fd_count()
    mgr = SeatManager()
    created = mgr.create(SeatConfig(seat_id="chaos-native", width=1280, height=720))
    assert created.get("ok") is True, created
    seat = created["handle"]
    sway_pid = seat._sway_proc.pid if seat._sway_proc is not None else 0
    results: dict[str, Any] = {
        "eof_clean_exit": False,
        "sigkill_fence_bumped": False,
        "sigkill_recapture_ok": False,
        "resize_stale_rejected": False,
        "stuck_inputs": 0,
        "orphan_pids": 0,
    }
    try:
        # 1. Abrupt stdin EOF while holding button, key, and modifier -> clean release & exit
        wl_bin, _wl_src = find_wl_binary()
        proc = subprocess.Popen(
            [str(wl_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dict(seat.env),
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(b"PING\n")
        proc.stdin.flush()
        ready_line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        assert json.loads(ready_line).get("ok") is True, f"unexpected skydive_wl banner: {ready_line!r}"
        proc.stdin.write(b"BTN left 1\nKEY 29 1\nMODS 4\n")
        proc.stdin.flush()
        # Close stdin abruptly without releasing -> native EOF watchdog MUST release and exit cleanly
        proc.stdin.close()
        rc = proc.wait(timeout=3.0)
        proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        results["eof_clean_exit"] = (rc == 0)
        assert rc == 0, f"skydive_wl EOF exit code {rc}"

        # 2. SIGKILL live NativeWaylandClient mid-session -> restart + fence advance + recapture
        rt = build_runtime(seat=seat)
        await rt.client.start()
        try:
            f0 = await rt.client.capture(frame_id=rt.fence.next_frame_id(), generation=rt.fence.generation)
            assert f0.jpeg_bytes.startswith(b"\xff\xd8")
            obs0 = rt.observations.record(f0)
            gen_before = rt.fence.generation

            # SIGKILL the native helper process directly -> capture MUST fail cleanly (no silent corruption)
            assert rt.client.proc is not None and rt.client.proc.pid is not None
            os.kill(rt.client.proc.pid, signal.SIGKILL)
            await rt.client.proc.wait()

            with pytest.raises(RuntimeError, match="not running"):
                await rt.client.capture(frame_id=rt.fence.next_frame_id(), generation=rt.fence.generation)

            # Explicit restart() brings skydive_wl back and bumps fence via on_restart
            await rt.client.restart()
            f1 = await rt.client.capture(frame_id=rt.fence.next_frame_id(), generation=rt.fence.generation)
            results["sigkill_fence_bumped"] = rt.fence.generation > gen_before
            results["sigkill_recapture_ok"] = f1.jpeg_bytes.startswith(b"\xff\xd8")
            assert results["sigkill_fence_bumped"]
            assert results["sigkill_recapture_ok"]

            # Pre-SIGKILL observation MUST be rejected now
            ok_pre_kill, _ = rt.validate_observation(obs0.observation_id)
            assert ok_pre_kill is False

            # 3. Live Sway output resize -> geom_seq & fence advance -> stale obs rejected
            obs1 = rt.observations.record(f1)
            swaymsg = subprocess.run(
                ["swaymsg", "-s", seat.swaysock, "output", "HEADLESS-1", "resolution", "1600x900"],
                env=dict(seat.env),
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            assert swaymsg.returncode == 0, swaymsg.stderr
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                f2 = await rt.client.capture(frame_id=rt.fence.next_frame_id(), generation=rt.fence.generation)
                if (f2.src_width, f2.src_height) == (1600, 900):
                    break
                await asyncio.sleep(0.05)
            assert (rt.client.width, rt.client.height) == (1600, 900)
            ok_pre_resize, _ = rt.validate_observation(obs1.observation_id)
            results["resize_stale_rejected"] = not ok_pre_resize
            assert results["resize_stale_rejected"]

            await rt.executor.release_all()
            assert not rt.guard.held_buttons and not rt.guard.held_keys and rt.guard.held_mods == 0
        finally:
            await rt.client.close()
    finally:
        mgr.stop(seat.seat_id)
        if sway_pid:
            try:
                os.kill(sway_pid, 0)
                results["orphan_pids"] = 1
            except ProcessLookupError:
                results["orphan_pids"] = 0

    gc.collect()
    fds_after = _open_fd_count()
    # Allow at most 0 leaked FDs from our test
    results["leaked_fds"] = max(0, fds_after - fds_before)
    assert results["orphan_pids"] == 0
    assert results["leaked_fds"] == 0, f"native subset leaked {results['leaked_fds']} fds"

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVIDENCE_DIR / "chaos.json"
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        data["native_sway_subset"] = results
        out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
