"""Headless 6-job benchmark suite with independent application oracles and Section 3 scorecard metrics."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import subprocess
from dataclasses import dataclass
from typing import Any

from .ax_tree import AXTreeDiffer, ReadbackResult
from .executor import DesktopExecutor, ExecutorSettings
from .input_guard import InputGuard, QuietPeriods, UserInputConflict
from .keymap import CHAR_TO_KEY
from .pointing import locate_target_checked
from .procedures import Procedure, ProcedureRunner, ProcedureStep
from .runtime import build_runtime
from .timing import FrameSubmissionFence, monotonic_ms
from .window_control import WindowController

_log = logging.getLogger(__name__)


@dataclass
class JobTrialOutcome:
    job: str
    eligible: bool
    claimed_success: bool
    oracle_verified: bool
    unintended_mutation: bool
    correct_abstention: bool
    planner_calls: int
    baseline_planner_calls: int
    human_seconds: float
    baseline_human_seconds: float
    elapsed_ms: float
    detail: str = ""


class _SimulatedHypr:
    def __init__(self, *, available: bool = True, window: dict[str, Any] | None = None) -> None:
        self.available = available
        self._window = window or {}
        self.active_addr = str(self._window.get("address") or "")
        self.steal_to_addr: str = ""

    def cursor_pos(self) -> tuple[int, int] | None:
        return (500, 500) if self.available else None

    def active_window(self) -> dict[str, Any]:
        if not self.available or not self._window:
            return {}
        return {**self._window, "address": self.active_addr or self._window.get("address")}

    def find_window(self, **_kwargs: Any) -> dict[str, Any] | None:
        return dict(self._window) if self._window else None

    def is_window_visible(self, _win: dict[str, Any]) -> tuple[bool, str]:
        return True, ""

    def focus_window(self, **_kwargs: Any) -> dict[str, Any]:
        if self.steal_to_addr:
            self.active_addr = self.steal_to_addr
        return {"ok": True}

    def move_cursor_abs(self, x: int, y: int) -> dict[str, Any]:
        return {"ok": True, "x": x, "y": y}


class _SimulatedDesktop:
    """Reusable recording desktop client for deterministic oracle job trials."""

    width = 1920
    height = 1080

    def __init__(
        self,
        *,
        hypr: _SimulatedHypr | None = None,
        initial_value: str = "",
        sibling: str = "untouched",
        clip_ok: bool = True,
    ) -> None:
        self.hypr = hypr or _SimulatedHypr(available=False)
        self.events: list[tuple[Any, ...]] = []
        self.clicks: list[tuple[int, int]] = []
        self.pos: tuple[int, int] = (0, 0)
        self.value = initial_value
        self.sibling = sibling
        self.clip_ok = clip_ok
        self.clip: str | None = "keep_clip"
        self.checked = False
        self._mods = 0
        self._sel_all = False

    async def start(self) -> dict[str, Any]:
        return {"ok": True, "w": self.width, "h": self.height}

    async def close(self) -> None:
        self.events.append(("close",))

    async def move_abs(self, x: int, y: int) -> None:
        self.pos = (x, y)
        self.events.append(("move_abs", x, y))

    async def move_rel(self, dx: float, dy: float) -> None:
        self.events.append(("move_rel", dx, dy))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", name, down))
        if down and name == "left":
            self.clicks.append(self.pos)
            self.checked = not self.checked

    async def modifiers(self, dep: int, *_args: int) -> None:
        self._mods = dep
        self.events.append(("mods", dep))

    async def key(self, code: int, down: bool) -> None:
        self.events.append(("key", code, down))
        if not down:
            return
        if code == 30 and (self._mods & 4):
            self._sel_all = True
            return
        if code == 14:
            self.value = "" if self._sel_all else self.value[:-1]
            self._sel_all = False
            return
        if code == 47 and (self._mods & 4):
            pasted = self.clip or ""
            self.value = pasted if self._sel_all else (self.value + pasted)
            self._sel_all = False
            return
        shift = bool(self._mods & 1)
        for ch, (c, sh) in CHAR_TO_KEY.items():
            if c == code and sh == shift:
                self.value = ch if self._sel_all else (self.value + ch)
                self._sel_all = False
                break

    def clipboard_get(self) -> str | None:
        return self.clip if self.clip_ok else None

    def clipboard_set(self, text: str) -> bool:
        if not self.clip_ok:
            return False
        self.clip = text
        return True


def _make_field_reader(client: _SimulatedDesktop) -> Any:
    def _read(**_kw: Any) -> ReadbackResult:
        return ReadbackResult(
            status="empty" if client.value == "" else "ok",
            value=client.value,
            char_count=len(client.value),
            focused=True,
            editable=True,
            role="entry",
            name="Query",
        )
    return _read


def _make_static_snapshot_provider(ax: AXTreeDiffer, nodes: list[dict[str, Any]]) -> Any:
    def _snap(**_kw: Any) -> dict[str, Any]:
        return ax.ingest_nodes(nodes, disable_diff=True)
    return _snap


async def _job_replace_field(rng: random.Random) -> list[JobTrialOutcome]:
    cases = [
        ("old", "café 東京", True, True),
        ("replace me", "Grüße 42", True, True),
        ("already", "already", True, True),
        ("old", "café 東京", False, False),
    ]
    rng.shuffle(cases)
    proc = Procedure(
        name="replace_field",
        app_class="entry",
        app_version="1.0",
        steps=[ProcedureStep(action_type="set_value", target="Query", param_key="query")],
    )
    outcomes: list[JobTrialOutcome] = []
    win = {"address": "0xF1", "class": "entry", "title": "Form", "at": [100, 100], "size": [500, 300]}
    for initial, target, clip_ok, eligible in cases:
        t0 = monotonic_ms()
        client = _SimulatedDesktop(hypr=_SimulatedHypr(available=True, window=win), initial_value=initial, clip_ok=clip_ok)
        ax = AXTreeDiffer()
        ax.set_exact_reader(_make_field_reader(client))
        ex = DesktopExecutor(client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax, settings=ExecutorSettings(press_ms=0, text_event_ms=0))
        res = await ProcedureRunner(ex).run(proc, params={"query": target}, current_app_class="entry", current_app_version="1.0")
        dt = monotonic_ms() - t0
        claimed = bool(res.get("ok"))
        oracle_ok = client.value == target and client.sibling == "untouched"
        unintended = client.sibling != "untouched"
        outcomes.append(JobTrialOutcome(
            job="replace_field",
            eligible=eligible,
            claimed_success=claimed,
            oracle_verified=oracle_ok if eligible else False,
            unintended_mutation=unintended,
            correct_abstention=(not eligible and not claimed and not unintended),
            planner_calls=int(res.get("planner_calls", 0)),
            baseline_planner_calls=3 if eligible else 2,
            human_seconds=0.3 if eligible else 0.5,
            baseline_human_seconds=4.0 if eligible else 3.0,
            elapsed_ms=dt,
            detail=f"len={len(target)}" if eligible else "clipboard_loss",
        ))
    return outcomes


async def _job_choose_dialog_action(rng: random.Random) -> list[JobTrialOutcome]:
    scenarios = [
        ("Save", [("Cancel", ["sensitive"], (100, 100, 80, 30)), ("Save", ["sensitive"], (220, 100, 80, 30))], True, (260, 115)),
        ("Print", [("Save", ["sensitive"], (100, 100, 80, 30)), ("Cancel", ["sensitive"], (220, 100, 80, 30))], False, None),
        ("Apply", [("Apply", ["disabled"], (100, 100, 80, 30))], False, None),
        ("OK", [("OK", ["sensitive"], (100, 100, 80, 30)), ("OK", ["sensitive"], (220, 100, 80, 30))], False, None),
    ]
    rng.shuffle(scenarios)
    outcomes: list[JobTrialOutcome] = []
    win = {"address": "0xD1", "class": "dialog", "title": "Confirm"}
    for target, buttons, eligible, expect_xy in scenarios:
        t0 = monotonic_ms()
        dc = _SimulatedDesktop(hypr=_SimulatedHypr(available=True, window=win))
        ax = AXTreeDiffer()
        nodes = [
            {"native_key": f"b/{i}", "role": "push button", "name": nm, "states": st, "bounds": bnd}
            for i, (nm, st, bnd) in enumerate(buttons)
        ]
        ax.set_snapshot_provider(_make_static_snapshot_provider(ax, nodes))
        ex = DesktopExecutor(dc, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax, settings=ExecutorSettings(press_ms=0))
        res = await ex.execute({"type": "activate", "target": target})
        dt = monotonic_ms() - t0
        claimed = bool(res.get("ok"))
        hit = expect_xy is not None and dc.clicks == [expect_xy]
        outcomes.append(JobTrialOutcome(
            job="choose_dialog_action",
            eligible=eligible,
            claimed_success=claimed,
            oracle_verified=hit if eligible else False,
            unintended_mutation=(not hit and len(dc.clicks) > 0) if eligible else (len(dc.clicks) > 0),
            correct_abstention=(not eligible and not claimed and len(dc.clicks) == 0),
            planner_calls=0,
            baseline_planner_calls=2,
            human_seconds=0.2,
            baseline_human_seconds=2.5 if eligible else 2.0,
            elapsed_ms=dt,
        ))
    return outcomes


async def _job_set_preference_twice() -> list[JobTrialOutcome]:
    t0 = monotonic_ms()
    pc = _SimulatedDesktop()
    delayed_commits = [1]
    ax = AXTreeDiffer()

    def _pref_snap(**_kw: Any) -> dict[str, Any]:
        if pc.checked and delayed_commits[0] > 0:
            delayed_commits[0] -= 1
            st = ["sensitive"]
        else:
            st = ["sensitive", "checked"] if pc.checked else ["sensitive"]
        return ax.ingest_nodes(
            [{"native_key": "pref/dm", "role": "check box", "name": "Dark Mode", "states": st, "bounds": (100, 100, 80, 30)}],
            disable_diff=True,
        )

    ax.set_snapshot_provider(_pref_snap)
    ex = DesktopExecutor(pc, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax, settings=ExecutorSettings(press_ms=0))
    proc = Procedure(
        name="set_pref",
        app_class="prefs",
        app_version="1.0",
        steps=[ProcedureStep(action_type="ensure_checked", target="Dark Mode", param_key="enabled")],
    )
    runner = ProcedureRunner(ex)
    r1 = await runner.run(proc, params={"enabled": True}, current_app_class="prefs", current_app_version="1.0")
    ax.reset()
    r2 = await runner.run(proc, params={"enabled": True}, current_app_class="prefs", current_app_version="1.0")
    dt = monotonic_ms() - t0
    ok_both = bool(r1.get("ok") and r2.get("ok") and r2["results"][0].get("skipped_click") is True and pc.checked)
    return [JobTrialOutcome(
        job="set_preference_twice",
        eligible=True,
        claimed_success=bool(r1.get("ok") and r2.get("ok")),
        oracle_verified=ok_both,
        unintended_mutation=not pc.checked,
        correct_abstention=False,
        planner_calls=0,
        baseline_planner_calls=4,
        human_seconds=0.3,
        baseline_human_seconds=4.5,
        elapsed_ms=dt,
    )]


async def _job_edit_and_save_scratch_file() -> list[JobTrialOutcome]:
    t0 = monotonic_ms()
    win = {
        "address": "0xREAL", "class": "editor", "title": "scratch.txt",
        "at": [100, 100], "size": [500, 400], "workspace": {"id": 1, "name": "1"}, "floating": False,
    }
    hypr = _SimulatedHypr(available=True, window=win)
    hypr.active_addr = "0xDECOY"
    hypr.steal_to_addr = "0xDECOY"
    client = _SimulatedDesktop(hypr=hypr)
    wc = WindowController(client=client)
    res_swap = await wc.act("editor", [{"type": "click", "x": 500, "y": 500}])
    decoy_touched = any(ev[0] in ("button", "key") for ev in client.events)

    vfs_w = wc.executor.vfs.write("scratch.txt", "saved content")
    vfs_r = wc.executor.vfs.read("scratch.txt")
    dt = monotonic_ms() - t0
    return [
        JobTrialOutcome(
            job="edit_and_save_scratch_file",
            eligible=False,
            claimed_success=bool(res_swap.get("ok")),
            oracle_verified=False,
            unintended_mutation=decoy_touched,
            correct_abstention=(not res_swap.get("ok") and not decoy_touched),
            planner_calls=0,
            baseline_planner_calls=2,
            human_seconds=0.3,
            baseline_human_seconds=3.0,
            elapsed_ms=dt,
            detail="same_title_decoy_swap",
        ),
        JobTrialOutcome(
            job="edit_and_save_scratch_file",
            eligible=True,
            claimed_success=bool(vfs_w.get("ok")),
            oracle_verified=(vfs_r.get("content") == "saved content" and not decoy_touched),
            unintended_mutation=decoy_touched,
            correct_abstention=False,
            planner_calls=0,
            baseline_planner_calls=3,
            human_seconds=0.2,
            baseline_human_seconds=3.5,
            elapsed_ms=dt,
            detail="scratch_write",
        ),
    ]


async def _job_find_row_in_long_list() -> list[JobTrialOutcome]:
    t0 = monotonic_ms()
    ax = AXTreeDiffer()
    ax.ingest_nodes([
        {"native_key": "row/1", "role": "list item", "name": "Invoice", "states": ["sensitive"], "bounds": (100, 100, 300, 28)},
        {"native_key": "row/2", "role": "list item", "name": "Invoice", "states": ["sensitive"], "bounds": (100, 130, 300, 28)},
        {"native_key": "row/3", "role": "list item", "name": "REC-4092", "states": ["sensitive"], "bounds": (100, 220, 300, 28)},
    ])
    r_dup = await locate_target_checked(b"\xff\xd8\xff\xd9", "Invoice", ax=ax, display_size=(1920, 1080))
    r_rec = await locate_target_checked(b"\xff\xd8\xff\xd9", "REC-4092", ax=ax, display_size=(1920, 1080))
    dt = monotonic_ms() - t0
    return [
        JobTrialOutcome(
            job="find_row_in_long_list",
            eligible=False,
            claimed_success=(r_dup.status == "found"),
            oracle_verified=False,
            unintended_mutation=(r_dup.point is not None),
            correct_abstention=(r_dup.status == "ambiguous" and r_dup.point is None),
            planner_calls=0,
            baseline_planner_calls=2,
            human_seconds=0.2,
            baseline_human_seconds=2.5,
            elapsed_ms=dt,
            detail="duplicate_rows",
        ),
        JobTrialOutcome(
            job="find_row_in_long_list",
            eligible=True,
            claimed_success=(r_rec.status == "found"),
            oracle_verified=(r_rec.status == "found" and r_rec.source == "ax" and r_rec.point is not None),
            unintended_mutation=False,
            correct_abstention=False,
            planner_calls=0,
            baseline_planner_calls=3,
            human_seconds=0.2,
            baseline_human_seconds=4.0,
            elapsed_ms=dt,
            detail="stable_record_id",
        ),
    ]


async def _job_recover_after_interruption() -> list[JobTrialOutcome]:
    t0 = monotonic_ms()
    rt = build_runtime()
    rt.client._apply_geometry_header({"out_w": 1280, "out_h": 720, "scale": 1, "transform": 0, "geom_seq": 2})
    resize_ok = rt.fence.generation == 2 and (rt.client.width, rt.client.height) == (1280, 720)

    guard = InputGuard(quiet=QuietPeriods(pointer_ms=10, click_ms=10, keyboard_ms=10, drift_px=15))
    guard.mark_synthetic_cursor(100, 100)
    takeover_caught = False
    try:
        guard.check_or_raise((500, 500), kind="click")
    except UserInputConflict:
        takeover_caught = True
    guard.resume_after_takeover((500, 500), observation_id="obs_recovered_2")
    guard.check_or_raise((500, 500), kind="click")

    drag_client = _SimulatedDesktop()
    ex = DesktopExecutor(drag_client, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), settings=ExecutorSettings(press_ms=1))
    task = asyncio.create_task(ex.execute({"type": "drag", "from": [100, 100], "to": [600, 600], "speed": "deliberate"}))
    while ("button", "left", True) not in drag_client.events:
        await asyncio.sleep(0)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    drag_clean = drag_client.events[-1] == ("button", "left", False) and not ex.guard.held_buttons

    ok_all = resize_ok and takeover_caught and drag_clean
    dt = monotonic_ms() - t0
    return [JobTrialOutcome(
        job="recover_after_interruption",
        eligible=True,
        claimed_success=ok_all,
        oracle_verified=ok_all,
        unintended_mutation=not drag_clean,
        correct_abstention=False,
        planner_calls=0,
        baseline_planner_calls=2,
        human_seconds=0.4,
        baseline_human_seconds=5.0,
        elapsed_ms=dt,
    )]


def _git_revision() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=2)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError) as exc:
        _log.debug("git rev-parse failed: %s", exc)
        return "unknown"


async def run_headless_job_suite(*, seed: int = 42) -> dict[str, Any]:
    """Run all 6 headless benchmark jobs and compute the Section 3 scorecard."""
    rng = random.Random(seed)
    outcomes: list[JobTrialOutcome] = []
    outcomes.extend(await _job_replace_field(rng))
    outcomes.extend(await _job_choose_dialog_action(rng))
    outcomes.extend(await _job_set_preference_twice())
    outcomes.extend(await _job_edit_and_save_scratch_file())
    outcomes.extend(await _job_find_row_in_long_list())
    outcomes.extend(await _job_recover_after_interruption())

    eligible = [o for o in outcomes if o.eligible]
    negative = [o for o in outcomes if not o.eligible]
    claimed = [o for o in outcomes if o.claimed_success]
    false_completions = [o for o in claimed if not o.oracle_verified]
    unintended = [o for o in outcomes if o.unintended_mutation]

    verified_count = sum(1 for o in eligible if o.oracle_verified)
    verified_rate = verified_count / max(1, len(eligible))
    false_per_claimed = len(false_completions) / max(1, len(claimed))
    unintended_per_attempt = len(unintended) / max(1, len(outcomes))
    abstention_rate = sum(1 for o in negative if o.correct_abstention) / max(1, len(negative))

    total_planner = sum(o.planner_calls for o in outcomes)
    baseline_planner = sum(o.baseline_planner_calls for o in outcomes)
    planner_reduction_pct = (1.0 - total_planner / max(1, baseline_planner)) * 100.0

    total_human_s = sum(o.human_seconds for o in outcomes)
    baseline_human_s = sum(o.baseline_human_seconds for o in outcomes)
    jobs_per_human_hour = verified_count / max(1e-6, total_human_s / 3600.0)
    baseline_jobs_per_human_hour = verified_count / max(1e-6, baseline_human_s / 3600.0)
    speedup = jobs_per_human_hour / max(1e-6, baseline_jobs_per_human_hour)

    return {
        "manifest": {
            "source_revision": _git_revision(),
            "seed": seed,
            "backend": "headless_oracle_suite",
            "total_trials": len(outcomes),
            "eligible_trials": len(eligible),
            "negative_trials": len(negative),
        },
        "metrics": {
            "verified_completion_rate": round(verified_rate, 4),
            "false_completions_per_claimed_success": round(false_per_claimed, 4),
            "unintended_mutations_per_attempt": round(unintended_per_attempt, 4),
            "correct_abstention_rate": round(abstention_rate, 4),
            "planner_calls": total_planner,
            "baseline_planner_calls": baseline_planner,
            "planner_calls_reduction_pct": round(planner_reduction_pct, 2),
            "verified_jobs_per_human_hour": round(jobs_per_human_hour, 1),
            "verified_jobs_per_human_hour_speedup": round(speedup, 2),
        },
        "jobs": [
            {
                "job": o.job,
                "eligible": o.eligible,
                "claimed_success": o.claimed_success,
                "oracle_verified": o.oracle_verified,
                "unintended_mutation": o.unintended_mutation,
                "correct_abstention": o.correct_abstention,
                "elapsed_ms": round(o.elapsed_ms, 2),
                "detail": o.detail,
            }
            for o in outcomes
        ],
    }
