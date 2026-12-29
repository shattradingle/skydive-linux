"""Verification predicate tests (AX, DOM, File, Process, Clipboard, all_of/any_of)."""
from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from seatbox.ax_tree import AXTreeDiffer
from seatbox.contracts import validate_action
from seatbox.policy import SecurityPolicy
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.predicates import MAX_FILE_READ_BYTES, validate_predicate_spec
from seatbox.timing import FrameSubmissionFence


class _MockClient:
    width = 1280
    height = 720

    class _Hypr:
        available = True

        def active_window(self) -> dict[str, Any]:
            return {"address": "0x10", "class": "browser", "title": "Portal"}

        def cursor_pos(self) -> tuple[int, int]:
            return (100, 100)

    def __init__(self) -> None:
        self.hypr = self._Hypr()
        self.clipboard_text = ""
        self.frame_hash_tick = 0

    def clipboard_get(self) -> str:
        return self.clipboard_text


@pytest.mark.asyncio
async def test_predicates_v2_dom_ax_file_process_clipboard_and_composites(tmp_path: Path):
    """DOM, AX, file, process, clipboard, and all_of/any_of return status=='verified' ONLY when exact condition flips."""
    client = _MockClient()
    ax = AXTreeDiffer()
    ax_state = {"selected_tier": "Free"}

    def _ax_provider(*, app_filter=None, disable_diff=False):
        _ = app_filter
        nodes = [
            {
                "native_key": "opt/free",
                "role": "menu item",
                "name": "Free",
                "states": ["sensitive", "selected"] if ax_state["selected_tier"] == "Free" else ["sensitive"],
                "bounds": (10, 10, 80, 24),
            },
            {
                "native_key": "opt/pro",
                "role": "menu item",
                "name": "Pro Plan",
                "states": ["sensitive", "selected"] if ax_state["selected_tier"] == "Pro Plan" else ["sensitive"],
                "bounds": (10, 40, 80, 24),
            },
        ]
        return ax.ingest_nodes(nodes, disable_diff=disable_diff)

    ax.set_snapshot_provider(_ax_provider)

    dom_state: dict[str, Any] = {
        "ok": True,
        "url": "https://app.local/step1",
        "text": "Loading...",
        "selectors": {"#spinner": True, "#receipt": False},
        "elements": [{"id": "spinner", "name": "Spinner", "value": ""}],
    }

    async def _dom_provider(_spec: dict[str, Any]) -> dict[str, Any]:
        return dict(dom_state)

    ex = DesktopExecutor(
        client,  # type: ignore[arg-type]
        fence=FrameSubmissionFence(),
        guard=InputGuard(enabled=False),
        ax=ax,
        settings=ExecutorSettings(press_ms=0),
        dom_provider=_dom_provider,
        policy=SecurityPolicy(allowed_file_roots=(tmp_path,)),
    )

    out_file = tmp_path / "export.csv"
    # Spawn a real short-lived subprocess for process_exited
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.06)"])

    async def _flip_states_later() -> None:
        await asyncio.sleep(0.04)
        ax_state["selected_tier"] = "Pro Plan"
        dom_state["url"] = "https://app.local/orders/42/confirmed"
        dom_state["text"] = "Order #42 confirmed!"
        dom_state["selectors"] = {"#spinner": False, "#receipt": True}
        dom_state["elements"] = [{"id": "receipt", "name": "Receipt", "value": "OK"}]
        out_file.write_text("id,status\n42,CONFIRMED\n", encoding="utf-8")
        client.clipboard_text = "ORDER-42-TOKEN"

    flipper = asyncio.create_task(_flip_states_later())
    try:
        # Composite all_of spanning DOM + AX + File + Clipboard + nested any_of (depth 2 <= 3)
        composite_cmd = {
            "type": "wait_until",
            "predicate": "all_of",
            "timeout_ms": 1500,
            "poll_ms": 10,
            "predicates": [
                {"predicate": "dom_selector_present", "selector": "#receipt"},
                {"predicate": "dom_selector_absent", "selector": "#spinner"},
                {"predicate": "dom_text_contains", "text": "Order #42 confirmed"},
                {"predicate": "dom_url_matches", "pattern": r"/orders/\d+/confirmed$"},
                {"predicate": "ax_selected_equals", "target": "Pro Plan", "value": "Pro Plan"},
                {"predicate": "file_exists_nonempty", "path": str(out_file)},
                {"predicate": "file_contains", "path": str(out_file), "text": "42,CONFIRMED"},
                {"predicate": "clipboard_contains", "text": "ORDER-42"},
                {
                    "predicate": "any_of",
                    "predicates": [
                        {"predicate": "dom_selector_present", "selector": "#never_exists"},
                        {"predicate": "file_exists", "path": str(out_file)},
                    ],
                },
            ],
        }
        ok_v, err_v = validate_action(composite_cmd)
        assert ok_v is True, f"valid composite rejected: {err_v}"

        res = await ex.execute(composite_cmd)
        assert res["ok"] is True
        assert res["status"] == "verified"
        assert res["polls"] >= 2  # waited for state flip, did NOT falsely pass on poll 1!

        # Real child process exit predicate
        res_proc = await ex.execute({
            "type": "wait_until",
            "predicate": "process_exited",
            "pid": proc.pid,
            "timeout_ms": 1500,
            "poll_ms": 10,
        })
        assert res_proc["ok"] is True and res_proc["status"] == "verified"
    finally:
        await flipper
        proc.wait(timeout=2)

    # Bounded read check: file_contains MUST only inspect first MAX_FILE_READ_BYTES (1 MiB)
    big_file = tmp_path / "big.txt"
    big_file.write_bytes(b"A" * (MAX_FILE_READ_BYTES + 128) + b"TAIL_PAST_1MB")
    res_big = await ex.execute({
        "type": "wait_until",
        "predicate": "file_contains",
        "path": str(big_file),
        "text": "TAIL_PAST_1MB",
        "timeout_ms": 25,
        "poll_ms": 5,
    })
    assert res_big["ok"] is False and res_big["status"] == "timed_out"


@pytest.mark.asyncio
async def test_predicates_v2_negative_invalid_specs_depth_and_animation_immunity():
    """Negative: unknown predicate & nesting depth >3 fail preflight; 16 ms animation NEVER falsely verifies."""
    # 1. Unknown predicate rejected at preflight
    ok1, err1 = validate_action({"type": "wait_until", "predicate": "magic_pixel_guess"})
    assert ok1 is False and "unknown_predicate" in err1

    # 2. Nesting depth > 3 rejected at preflight (depth 0 -> 1 -> 2 -> 3 -> 4 exceeds MAX_PREDICATE_DEPTH=3)
    deep_spec = {
        "type": "wait_until",
        "predicate": "all_of",
        "predicates": [
            {
                "predicate": "any_of",
                "predicates": [
                    {
                        "predicate": "all_of",
                        "predicates": [
                            {
                                "predicate": "any_of",
                                "predicates": [
                                    {"predicate": "window_closed"},
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }
    ok2, err2 = validate_action(deep_spec)
    assert ok2 is False and "predicate_depth_exceeded" in err2

    # 3. Bad file path / NUL byte / invalid regex / invalid pid rejected at preflight
    ok_nul, _ = validate_predicate_spec("file_exists", {"path": "/tmp/bad\x00path"})
    assert ok_nul is False
    ok_rx, err_rx = validate_predicate_spec("dom_url_matches", {"pattern": "[unclosed"})
    assert ok_rx is False and "invalid_regex" in err_rx
    ok_pid, _ = validate_predicate_spec("process_exited", {"pid": -5})
    assert ok_pid is False

    # 4. Animation immunity: spinning loader changing frame hash every 16 ms while target stays absent
    # MUST return status=="timed_out" (NEVER "verified")!
    client = _MockClient()
    ax = AXTreeDiffer()
    ax.set_snapshot_provider(lambda **_kw: ax.ingest_nodes([], disable_diff=True))

    async def _dom_animating(_spec: dict[str, Any]) -> dict[str, Any]:
        # Simulate DOM re-rendering spinner class/frame hash every call, but target #done stays absent
        client.frame_hash_tick += 1
        return {
            "ok": True,
            "url": "https://app.local/loading",
            "text": f"Spinning frame {client.frame_hash_tick}",
            "selectors": {"#spinner": True, "#done": False},
            "elements": [],
        }

    ex = DesktopExecutor(
        client,  # type: ignore[arg-type]
        fence=FrameSubmissionFence(),
        guard=InputGuard(enabled=False),
        ax=ax,
        dom_provider=_dom_animating,
    )

    stop_anim = asyncio.Event()

    async def _animate_16ms() -> None:
        while not stop_anim.is_set():
            client.frame_hash_tick += 1
            await asyncio.sleep(0.016)

    anim_task = asyncio.create_task(_animate_16ms())
    try:
        res_dom = await ex.execute({
            "type": "wait_until",
            "predicate": "dom_selector_present",
            "selector": "#done",
            "timeout_ms": 120,
            "poll_ms": 10,
        })
        assert res_dom["ok"] is False
        assert res_dom["status"] == "timed_out"
        assert res_dom["polls"] >= 4
        assert client.frame_hash_tick >= 6  # animation was actively firing during wait!

        res_ax = await ex.execute({
            "type": "wait_until",
            "predicate": "ax_node_present",
            "target": "DoneButton",
            "timeout_ms": 80,
            "poll_ms": 10,
        })
        assert res_ax["ok"] is False
        assert res_ax["status"] == "timed_out"
    finally:
        stop_anim.set()
        await anim_task
