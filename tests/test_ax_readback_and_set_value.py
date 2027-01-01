"""PR 5 tests: exact untrimmed AT-SPI readback, protected-field exclusion, degenerate bounds, and verified set_value."""
from __future__ import annotations

import random
from typing import Any

import pytest

from seatbox.ax_tree import AXTreeDiffer, ReadbackResult
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.input_guard import InputGuard
from seatbox.keymap import CHAR_TO_KEY
from seatbox.mcp_server import TOOLS
from seatbox.timing import FrameSubmissionFence


_CODE_TO_CHAR = {code: (ch_lo, ch_hi) for code, ch_lo, ch_hi in [
    (code, c, c) for c, (code, sh) in CHAR_TO_KEY.items() if not sh
]}


class SimulatedAppHarness:
    """Two-app fixture (e.g. GTK Zenity Entry + Web/Qt Form) with independent text oracle & AT-SPI mirror."""

    width = 1920
    height = 1080

    class _Hypr:
        available = True

        def __init__(self, app_class: str = "zenity") -> None:
            self.app_class = app_class
            self.addr = "0x111"

        def cursor_pos(self):
            return (500, 500)

        def active_window(self):
            return {"address": self.addr, "class": self.app_class, "title": "Entry", "at": [100, 100], "size": [400, 200]}

    def __init__(
        self,
        *,
        app_class: str = "zenity",
        initial_value: str = "",
        focused: bool = True,
        editable: bool = True,
        protected: bool = False,
        delayed_reads: int = 0,
        duplicate_label: bool = False,
        hidden: bool = False,
        atspi_available: bool = True,
    ) -> None:
        self.hypr = self._Hypr(app_class)
        self.value = initial_value
        self.committed_value = initial_value
        self.pending_value: str | None = None
        self.delayed_reads_left = delayed_reads
        self.focused = focused
        self.editable = editable
        self.protected = protected
        self.duplicate_label = duplicate_label
        self.hidden = hidden
        self.atspi_available = atspi_available
        self.clipboard: str | None = "orig_clip"
        self._mods = 0
        self.selected_all = False
        self.ctrl_a_count = 0
        self.enter_pressed = False
        self.write_events = 0

    async def move_abs(self, x: int, y: int) -> None:
        pass

    async def button(self, name: str, down: bool) -> None:
        pass

    async def modifiers(self, dep: int, *_args: int) -> None:
        self._mods = dep

    async def key(self, code: int, down: bool) -> None:
        if not down:
            return
        if code == 28:  # Enter
            self.enter_pressed = True
            return
        if code == 30 and (self._mods & 4):  # Ctrl+A
            self.ctrl_a_count += 1
            self.selected_all = True
            return
        if code == 14:  # BackSpace
            self.write_events += 1
            if self.selected_all:
                self._apply_mutation("")
                self.selected_all = False
            else:
                self._apply_mutation(self.value[:-1])
            return
        if code == 47 and (self._mods & 4):  # Ctrl+V
            self.write_events += 1
            pasted = self.clipboard or ""
            new_val = pasted if self.selected_all else (self.value + pasted)
            self.selected_all = False
            self._apply_mutation(new_val)
            return
        # Single ASCII char typing
        shift = bool(self._mods & 1)
        for ch, (c, need_sh) in CHAR_TO_KEY.items():
            if c == code and need_sh == shift:
                self.write_events += 1
                new_val = ch if self.selected_all else (self.value + ch)
                self.selected_all = False
                self._apply_mutation(new_val)
                break

    def _apply_mutation(self, new_val: str) -> None:
        self.value = new_val
        if self.delayed_reads_left > 0:
            self.pending_value = new_val
        else:
            self.committed_value = new_val

    def clipboard_get(self) -> str | None:
        return self.clipboard

    def clipboard_set(self, text: str) -> bool:
        self.clipboard = text
        return True

    def make_reader(self) -> Any:
        def reader(target_name: str | None = None, element_id: int | None = None, **_kw) -> ReadbackResult:
            if not self.atspi_available:
                return ReadbackResult(status="unavailable", error="atspi_bus_unavailable")
            if self.hidden:
                return ReadbackResult(status="absent", error="target_hidden_or_absent")
            if self.duplicate_label and target_name:
                return ReadbackResult(status="ambiguous", match_count=2, error="multiple_matching_fields")
            if self.protected:
                return ReadbackResult(status="protected", focused=self.focused, editable=self.editable, value=None)
            if not self.editable:
                return ReadbackResult(status="inaccessible", focused=self.focused, editable=False, value=None)
            if self.pending_value is not None:
                if self.delayed_reads_left > 0:
                    self.delayed_reads_left -= 1
                else:
                    self.committed_value = self.pending_value
                    self.pending_value = None
            val = self.committed_value
            return ReadbackResult(
                status="empty" if val == "" else "ok",
                value=val,
                char_count=len(val),
                focused=self.focused,
                editable=self.editable,
                role="entry",
                name=target_name or "Query",
                bounds=(0, 0, 200, 30),
                bounds_valid=False,  # Simulates Sway/Zenity (0,0) origin!
            )
        return reader


def test_ax_readback_preserves_whitespace_and_full_length_and_excludes_protected():
    ax = AXTreeDiffer()
    long_val = "  " + ("café 東京 " * 30) + "  "
    raw_nodes = [
        {"native_key": "k1", "role": "entry", "name": "Query", "value": long_val, "states": ["focused", "editable"], "bounds": (0, 0, 200, 30)},
        {"native_key": "k2", "role": "password text", "name": "Password", "value": "supersecret", "states": ["editable"], "bounds": (0, 0, 200, 30)},
        {"native_key": "k3", "role": "entry", "name": "Empty", "value": "", "states": ["editable"], "bounds": (0, 0, 200, 30)},
    ]
    ax.ingest_nodes(raw_nodes)
    assert ax.revision >= 1

    # Exact readback preserves leading/trailing whitespace and full >60 char length
    rb = ax.read_from_snapshot(target_name="Query")
    assert rb.status == "ok"
    assert rb.value == long_val
    assert rb.char_count == len(long_val)
    # Degenerate all-(0,0) origins across multiple controls -> bounds_valid must be False!
    assert rb.bounds_valid is False

    # Protected password field must NEVER expose its value!
    rb_pw = ax.read_from_snapshot(target_name="Password")
    assert rb_pw.status == "protected"
    assert rb_pw.value is None

    # Empty editable field -> status="empty", value=""
    rb_empty = ax.read_from_snapshot(target_name="Empty")
    assert rb_empty.status == "empty"
    assert rb_empty.value == ""


def test_atspi_text_extraction_prefers_explicit_interface_method():
    """Verify helper uses Atspi.Text.get_text(ti, 0, n) when PyGObject ti.get_text fails with TypeError."""
    from seatbox.ax_tree import _read_atspi_text

    class _FakeAtspiText:
        @staticmethod
        def get_text(ti, start, end):
            return ti._secret_buf[start:end]

    class _FakeAtspi:
        Text = _FakeAtspiText

    class _BuggyPyGObjectTextIface:
        _secret_buf = "  café 東京  "

        def get_character_count(self):
            return len(self._secret_buf)

        def get_text(self, *args):
            # Simulates PyGObject resolving Accessible.get_text instead of Text.get_text
            raise TypeError("Accessible.get_text() takes 1 positional argument but 3 were given")

    txt, nch, truncated = _read_atspi_text(_FakeAtspi, _BuggyPyGObjectTextIface(), max_chars=4096)
    assert txt == "  café 東京  "
    assert nch == len("  café 東京  ")
    assert truncated is False


@pytest.mark.asyncio
async def test_set_value_100_seeded_replacements_across_two_apps():
    rng = random.Random(2026)
    samples = [
        "Sky42",
        "café 東京",
        "hello world",
        "A+B=3",
        "Grüße",
        "  spaced  ",
        "line1\tcol2",
        "e\u0301 🚀 100%",
        "x" * 180,
        "",
    ]
    apps = ["zenity", "firefox"]
    for i in range(100):
        initial = rng.choice(samples)
        target = rng.choice(samples)
        app_cls = apps[i % 2]
        h = SimulatedAppHarness(app_class=app_cls, initial_value=initial, delayed_reads=(1 if i % 7 == 0 else 0))
        ax = AXTreeDiffer()
        ax.set_exact_reader(h.make_reader())
        ex = DesktopExecutor(h, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax, settings=ExecutorSettings(press_ms=0, text_event_ms=0))

        res = await ex.execute({"type": "set_value", "value": target})
        assert res["ok"] is True, (i, initial, target, res)
        assert res["status"] == "verified"
        assert res["predicate"] == "exact_value_match"
        assert res["matched"] is True
        # Independent app oracle must equal exact target!
        assert h.value == target
        # Must NEVER press Enter automatically!
        assert h.enter_pressed is False
        # Telemetry must NOT leak raw field value!
        assert "value" not in res
        assert res["value_length"] == len(target)
        # Idempotency: when already exact, zero write events!
        if initial == target:
            assert res.get("skipped_write") is True
            assert h.write_events == 0


@pytest.mark.asyncio
async def test_set_value_refuses_unfocused_protected_ambiguous_hidden_and_no_atspi():
    # 1. Protected field -> blocked/unsupported, ZERO Ctrl+A!
    h_pw = SimulatedAppHarness(initial_value="secret", protected=True)
    ax = AXTreeDiffer()
    ax.set_exact_reader(h_pw.make_reader())
    ex = DesktopExecutor(h_pw, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax)
    res_pw = await ex.execute({"type": "set_value", "value": "new"})
    assert res_pw["ok"] is False and res_pw["status"] in ("protected", "unsupported", "blocked")
    assert h_pw.ctrl_a_count == 0

    # 2. Unfocused field -> NEVER sends Ctrl+A!
    h_uf = SimulatedAppHarness(initial_value="keep", focused=False)
    ax2 = AXTreeDiffer()
    ax2.set_exact_reader(h_uf.make_reader())
    ex2 = DesktopExecutor(h_uf, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax2)
    res_uf = await ex2.execute({"type": "set_value", "value": "new"})
    assert res_uf["ok"] is False and h_uf.ctrl_a_count == 0

    # 3. Duplicate labels -> ambiguous, ZERO input!
    h_dup = SimulatedAppHarness(duplicate_label=True)
    ax3 = AXTreeDiffer()
    ax3.set_exact_reader(h_dup.make_reader())
    ex3 = DesktopExecutor(h_dup, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax3)
    res_dup = await ex3.execute({"type": "set_value", "target": "Name", "value": "Ada"})
    assert res_dup["ok"] is False and res_dup["status"] == "ambiguous"
    assert h_dup.ctrl_a_count == 0

    # 4. Hidden/absent field -> absent, ZERO input!
    h_hid = SimulatedAppHarness(hidden=True)
    ax4 = AXTreeDiffer()
    ax4.set_exact_reader(h_hid.make_reader())
    ex4 = DesktopExecutor(h_hid, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax4)
    res_hid = await ex4.execute({"type": "set_value", "value": "Ada"})
    assert res_hid["ok"] is False and res_hid["status"] == "absent"
    assert h_hid.ctrl_a_count == 0

    # 5. Unavailable AT-SPI bus -> unsupported/unverified, ZERO input!
    h_bus = SimulatedAppHarness(atspi_available=False)
    ax5 = AXTreeDiffer()
    ax5.set_exact_reader(h_bus.make_reader())
    ex5 = DesktopExecutor(h_bus, fence=FrameSubmissionFence(), guard=InputGuard(enabled=False), ax=ax5)
    res_bus = await ex5.execute({"type": "set_value", "value": "Ada"})
    assert res_bus["ok"] is False and res_bus["status"] in ("unsupported", "unverified")
    assert h_bus.ctrl_a_count == 0


def test_mcp_exposes_set_value_tool():
    names = {t["name"] for t in TOOLS}
    assert "seatbox_set_value" in names
