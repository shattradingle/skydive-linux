"""Unit tests for v0.5 prefix-cache multi-turn ChunkPlanner and competitor-mined polish upgrades."""
from __future__ import annotations

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from skydive import tracking as skydive_tracking
from skydive.chunk_planner import (
    ChunkPlanner,
    extract_prompt_cache_usage,
    prune_prefix_messages,
)
from skydive.command_bar import ArmedReviewState
from skydive.connect import connect_host
from skydive.fast_actor import (
    ActorStep,
    FastActor,
    _resolve_xy_target,
    is_non_visual_hotkey,
    normalize_date_input_value,
)
from skydive.overlay import OverlayClient


@dataclass
class _FakeFrame:
    frame_id: int
    generation: int
    cap_ms: float
    enc_ms: float
    width: int
    height: int
    frame_hash: str
    jpeg_bytes: bytes


def _fake_jpeg(color: tuple[int, int, int] = (20, 28, 44)) -> bytes:
    im = Image.new("RGB", (320, 200), color)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


class _FakeClient:
    def __init__(self, *, same_hash: bool = True) -> None:
        self.display_size = (1920, 1080)
        self.hypr = type("FakeHypr", (), {"available": False})()
        self.same_hash = same_hash
        self.calls: list[tuple[Any, ...]] = []
        self._jpeg = _fake_jpeg()
        self._n = 0

    async def capture(self, frame_id: int, generation: int, **kwargs: Any) -> _FakeFrame:
        self._n += 1
        h = "static-hash" if self.same_hash else f"h-{self._n}"
        return _FakeFrame(
            frame_id=frame_id,
            generation=generation,
            cap_ms=2.0,
            enc_ms=1.0,
            width=320,
            height=200,
            frame_hash=h,
            jpeg_bytes=self._jpeg,
        )

    async def capture_diff(self, frame_id: int, generation: int, prev_hash: str = "", **kwargs: Any) -> _FakeFrame:
        self._n += 1
        if self.same_hash:
            return _FakeFrame(
                frame_id=frame_id,
                generation=generation,
                cap_ms=2.0,
                enc_ms=0.0,
                width=320,
                height=200,
                frame_hash=prev_hash or "static-hash",
                jpeg_bytes=b"",
            )
        return _FakeFrame(
            frame_id=frame_id,
            generation=generation,
            cap_ms=2.0,
            enc_ms=1.0,
            width=320,
            height=200,
            frame_hash=f"changed-{self._n}",
            jpeg_bytes=self._jpeg,
        )

    async def capture_region(self, frame_id: int, generation: int, x: int, y: int, w: int, h: int, **kwargs: Any) -> _FakeFrame:
        return await self.capture(frame_id, generation)

    async def move_abs(self, x: int, y: int) -> None:
        self.calls.append(("move_abs", x, y))

    async def button(self, btn: str, down: bool) -> None:
        self.calls.append(("button", btn, down))

    async def key(self, code: int, down: bool) -> None:
        self.calls.append(("key", code, down))

    async def modifiers(self, mask: int) -> None:
        self.calls.append(("modifiers", mask))

    async def scroll(self, dx: float, dy: float) -> None:
        self.calls.append(("scroll", dx, dy))


class _FakeOverlay:
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def self_masked(self) -> Any:
        import contextlib
        return contextlib.nullcontext()

    async def status(self, state: str, text: str) -> None:
        self.events.append(("status", state, text))

    async def box(self, x1: float, y1: float, x2: float, y2: float, *, color: str = "cyan", label: str = "") -> None:
        self.events.append(("box", x1, y1, x2, y2, color, label))

    async def card(self, x: float, y: float, w: float, h: float, text: str) -> None:
        self.events.append(("card", x, y, w, h, text))

    async def arrow(self, x1: float, y1: float, x2: float, y2: float, *, color: str = "white", label: str = "") -> None:
        self.events.append(("arrow", x1, y1, x2, y2, color, label))

    async def cursor(self, x: float, y: float) -> None:
        self.events.append(("cursor", x, y))

    async def clear(self) -> None:
        self.events.append(("clear",))

    async def clear_boxes(self) -> None:
        self.events.append(("clear_boxes",))


def test_prune_prefix_messages_preserves_text_and_caps_images() -> None:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(1, 5):
        msgs.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,IMG{i}"}},
                {"type": "text", "text": f"round {i}"},
            ],
        })
        msgs.append({"role": "assistant", "content": f"reply {i}"})

    pruned = prune_prefix_messages(msgs, max_in_prefix_images=2)
    img_urls = [
        p["image_url"]["url"]
        for m in pruned
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert img_urls == ["data:image/jpeg;base64,IMG3", "data:image/jpeg;base64,IMG4"]
    # Text turns remain intact in original order
    user_texts = [
        p["text"]
        for m in pruned
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "text"
    ]
    assert "round 1" in user_texts and "round 4" in user_texts
    assert any("omitted to preserve KV prefix cache" in t for t in user_texts)


def test_extract_prompt_cache_usage_variants() -> None:
    assert extract_prompt_cache_usage({"usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 750}}}) == (1000, 750)
    assert extract_prompt_cache_usage({"usage": {"prompt_tokens": 800, "prompt_cache_hit_tokens": 500}}) == (800, 500)
    assert extract_prompt_cache_usage({"timings": {"prompt_n": 200, "cache_n": 600}}) == (800, 600)


@pytest.mark.asyncio
async def test_chunk_planner_prefix_cache_multiturn_retry_and_smart_reflect() -> None:
    seen_payloads: list[dict[str, Any]] = []
    responses = [
        # Round 1: malformed JSON -> should retry once cleanly (MiniSkydive #95)
        {"choices": [{"message": {"content": "NOT JSON AT ALL"}}], "usage": {"prompt_tokens": 400, "prompt_tokens_details": {"cached_tokens": 0}}},
        # Round 1 retry: scroll (nav-only -> should not count as stall)
        {"choices": [{"message": {"content": json.dumps({"done": False, "reply": "Scrolling", "steps": [{"kind": "scroll", "scroll_dy": 120}]})}}], "usage": {"prompt_tokens": 450, "prompt_tokens_details": {"cached_tokens": 350}}},
        # Round 2: click missing target -> escalate_planner (stall #1)
        {"choices": [{"message": {"content": json.dumps({"done": False, "reply": "Try A", "steps": [{"kind": "hotkey", "keys": "ctrl+f"}]})}}], "usage": {"prompt_tokens": 600, "prompt_tokens_details": {"cached_tokens": 450}}},
        # Round 3: identical step with warning -> stall #2 -> injects [Reflect] into Round 4
        {"choices": [{"message": {"content": json.dumps({"done": False, "reply": "Try A again", "steps": [{"kind": "hotkey", "keys": "ctrl+f"}]})}}], "usage": {"prompt_tokens": 750, "prompt_tokens_details": {"cached_tokens": 550}}},
        # Round 4: done
        {"choices": [{"message": {"content": json.dumps({"done": True, "reply": "Finished cleanly", "steps": []})}}], "usage": {"prompt_tokens": 900, "prompt_tokens_details": {"cached_tokens": 700}}},
    ]

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        idx = min(len(seen_payloads) - 1, len(responses) - 1)
        return httpx.Response(200, json=responses[idx])

    client = _FakeClient(same_hash=True)
    overlay = _FakeOverlay()
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        planner = ChunkPlanner(
            client,
            overlay=overlay,
            planner_url="http://127.0.0.1:9999/v1",
            planner_model="mock-vlm",
            http_client=http,
            use_fast_ocr=False,
            verify_effects=True,
            conversation_mode="prefix_cache",
            max_in_prefix_images=2,
            smart_reflect=True,
            context_digest_fn=lambda _reg: "TAB: Job Application | FIELDS: Name, Email",
        )
        res = await planner.execute("Fill out the job application form carefully", max_rounds=6)

    assert res.ok is True
    assert res.status == "completed"
    assert res.reply == "Finished cleanly"
    assert res.conversation_mode == "prefix_cache"
    assert res.rounds_executed == 4
    assert res.prompt_tokens == 3100
    assert res.cached_prompt_tokens == 2050
    assert res.kv_cache_hit_rate > 0.65
    assert res.reflection_triggers == 1

    # Round 4 outbound payload must cap images to <= 2 and include both digest and [Reflect]
    last_msgs = seen_payloads[-1]["messages"]
    last_imgs = [
        p for m in last_msgs if isinstance(m.get("content"), list) for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert len(last_imgs) == 2
    last_user_txt = " ".join(
        p["text"] for p in last_msgs[-1]["content"] if isinstance(p, dict) and p.get("type") == "text"
    )
    assert "Structured UI digest:" in last_user_txt
    assert "[Reflect]" in last_user_txt


@pytest.mark.asyncio
async def test_non_visual_hotkey_exempt_from_no_change_warning() -> None:
    assert is_non_visual_hotkey("ctrl+c") is True
    assert is_non_visual_hotkey(["ctrl", "shift", "c"]) is True
    assert is_non_visual_hotkey("ctrl+v") is False
    assert is_non_visual_hotkey("ctrl+l") is False

    client = _FakeClient(same_hash=True)
    actor = FastActor(client, use_fast_ocr=False, verify_effects=True)
    res_copy = await actor.run_chunk([ActorStep(kind="hotkey", keys="ctrl+c")])
    assert res_copy.ok is True
    assert res_copy.effect_warnings == []
    assert res_copy.steps[0].detail.get("verify_skipped") == "non_visual_hotkey"

    res_find = await actor.run_chunk([ActorStep(kind="hotkey", keys="ctrl+f")])
    assert res_find.ok is True
    assert len(res_find.effect_warnings) == 1
    assert res_find.effect_warnings[0]["post_action_warning"] == "no_visual_change_detected"


def test_connect_host_json_and_codex_toml_preserve_existing(tmp_path: Path) -> None:
    # 1. Claude Code JSON preserves existing servers and keys
    claude_cfg = tmp_path / ".claude.json"
    claude_cfg.write_text(json.dumps({"apiKey": "keep-me", "mcpServers": {"other": {"command": "foo"}}}), encoding="utf-8")
    r1 = connect_host("claude-code", config_path=claude_cfg, command="/usr/bin/skydive", args=["mcp"])
    assert r1["ok"] is True
    loaded = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert loaded["apiKey"] == "keep-me"
    assert loaded["mcpServers"]["other"] == {"command": "foo"}
    assert loaded["mcpServers"]["skydive"] == {"command": "/usr/bin/skydive", "args": ["mcp"]}

    # 2. Codex TOML appends cleanly and updates idempotently
    codex_cfg = tmp_path / "config.toml"
    codex_cfg.write_text('model = "gpt-5"\n\n[mcp_servers.other]\ncommand = "bar"\n', encoding="utf-8")
    connect_host("codex", config_path=codex_cfg, command="/usr/bin/skydive", args=["mcp"])
    connect_host("codex", config_path=codex_cfg, command="/opt/skydive", args=["mcp"])
    txt = codex_cfg.read_text(encoding="utf-8")
    assert txt.count("[mcp_servers.skydive]") == 1
    assert 'command = "/opt/skydive"' in txt
    assert "[mcp_servers.other]" in txt


def test_armed_review_state_300ms_delay_and_single_use() -> None:
    st = ArmedReviewState(arm_delay_ms=300.0)
    st.open(
        instruction="click Send Report",
        mode="live",
        review_prompt={"approval_token": "tok-123", "target": "Send Report", "matched_term": "send"},
        now=10.0,
    )
    assert st.active is True
    assert st.is_armed(now=10.15) is False
    assert st.consume_approval(now=10.29) is None
    assert st.is_armed(now=10.31) is True
    consumed = st.consume_approval(now=10.35)
    assert consumed == ("click Send Report", "live", "tok-123")
    # One-time use: second consume returns None
    assert st.consume_approval(now=10.40) is None


@pytest.mark.asyncio
async def test_overlay_client_arrow_command_and_guide_arrow() -> None:
    sent: list[str] = []
    oc = OverlayClient(binary="/nonexistent")

    async def _fake_send(cmd: str, *, wait_ack: bool = False) -> None:
        sent.append(cmd)

    oc._send = _fake_send  # type: ignore[method-assign]
    await oc.arrow(100.4, 200.2, 310.6, 250.8, color="white", label="Click here")
    await oc.clear_arrows()
    assert sent[0] == "ARROW 100 200 311 251 white Click here"
    assert sent[1] == "CLEAR_ARROWS"


def test_tracking_optional_numpy_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(skydive_tracking, "np", None)
    assert skydive_tracking.tracking_backend() == "unavailable"
    with pytest.raises(RuntimeError, match="No tracking backend available"):
        skydive_tracking.TargetTemplate(_fake_jpeg(), 500.0, 500.0)


def test_normalize_date_input_value_locales_and_non_dates() -> None:
    assert normalize_date_input_value("Start Date", "2027-03-18", locale_name="en_GB.UTF-8") == ("18032027", True)
    assert normalize_date_input_value("Start Date", "2027-03-18", locale_name="en_US.UTF-8") == ("03182027", True)
    assert normalize_date_input_value("Start Date", "2027-03-18", locale_name="") == ("03182027", True)
    assert normalize_date_input_value("Date of Birth", "1999-12-05", locale_name="ja_JP.UTF-8") == ("19991205", True)
    assert normalize_date_input_value("DOB", "2000-01-09", locale_name="fr_FR.UTF-8") == ("09012000", True)
    # Non-date labels or non-ISO values must pass through untouched
    assert normalize_date_input_value("Full Name", "2027-03-18", locale_name="en_GB.UTF-8") == ("2027-03-18", False)
    assert normalize_date_input_value("Start Date", "March 18, 2027", locale_name="en_GB.UTF-8") == ("18032027", True)
    assert normalize_date_input_value("Earliest start date", "18 March 2027", locale_name="en_GB.UTF-8") == ("18032027", True)
    assert normalize_date_input_value("Start Date", "ASAP", locale_name="en_GB.UTF-8") == ("ASAP", False)


@pytest.mark.asyncio
async def test_fast_actor_direct_xy_target_and_fill_many_date_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    hit = _resolve_xy_target("@xy:500,250")
    assert hit is not None
    assert hit.status == "found"
    assert hit.source == "direct_xy"
    assert hit.point == (500.0, 250.0)

    clamped = _resolve_xy_target("@xy:1500,0")
    assert clamped is not None
    assert clamped.point == (1000.0, 0.0)
    assert _resolve_xy_target("@xy:bad") is None

    client = _FakeClient(same_hash=False)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"choices": [{"message": {"content": "not found"}}]}))
    ) as mock_http:
        actor = FastActor(
            client,
            http_client=mock_http,
            use_fast_ocr=False,
            verify_effects=False,
            privacy_masking=False,
        )
        res = await actor.run_chunk([ActorStep(kind="click", target="@xy:500,250")])
        assert res.ok is True
        assert res.clicks_executed == 1
        assert res.vlm_calls == 0
        assert res.fast_ocr_hits == 0
        assert ("move_abs", 960, 270) in client.calls

        # Verify fill_many date field resets cursor with left,left and types locale digits
        monkeypatch.setenv("LANG", "en_GB.UTF-8")
        monkeypatch.delenv("LC_TIME", raising=False)
        monkeypatch.delenv("LC_ALL", raising=False)
        chords: list[Any] = []
        typed: list[tuple[str, bool | None]] = []

        async def _rec_chord(spec: Any, *, hold_ms: float = 4.0) -> None:
            chords.append(spec)

        async def _rec_type(text: str, *, instant_paste: bool | None = None) -> None:
            typed.append((text, instant_paste))

        monkeypatch.setattr(actor, "_press_chord", _rec_chord)
        monkeypatch.setattr(actor, "_type_text", _rec_type)

        from skydive.pointing import PointingResult

        async def _fake_locate_batch(
            jpeg: bytes, labels: list[str], http: Any, **kwargs: Any
        ) -> tuple[list[PointingResult | None], int, int, int]:
            return [PointingResult(status="found", point=(300.0, 400.0), source="ocr") for _ in labels], len(labels), 0, 0

        monkeypatch.setattr(actor, "_locate_batch", _fake_locate_batch)
        res_date = await actor.run_chunk([
            ActorStep(kind="fill_many", fields=[("Start Date", "2027-03-18")])
        ])
        assert res_date.ok is True
        assert chords == ["left", "left"]
        assert typed == [("18032027", False)]


@pytest.mark.asyncio
async def test_chunk_planner_http_transient_retry_and_live_last_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    import skydive.chunk_planner as cp_mod

    async def _fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(cp_mod.asyncio, "sleep", _fast_sleep)

    attempts = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, text="rate limited")
        if attempts == 2:
            return httpx.Response(503, text="upstream busy")
        if attempts == 3:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps({"done": False, "reply": "Clicked canvas", "steps": [{"kind": "click", "target": "@xy:250,500"}]})}}],
                    "usage": {"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 250}},
                },
            )
        return httpx.Response(500, text="fatal error on round 2")

    client = _FakeClient(same_hash=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        planner = ChunkPlanner(
            client,
            planner_url="http://127.0.0.1:9999/v1",
            planner_model="mock-vlm",
            http_client=http,
            use_fast_ocr=False,
            verify_effects=False,
            privacy_masking=False,
        )
        res = await planner.execute("Complete the canvas workflow and finish", max_rounds=3)

    assert attempts == 4  # 2 transient retries + round 1 success + round 2 fatal 500
    assert res.ok is False
    assert res.status == "error"
    # last_telemetry stayed synced from round 1 + round 2 attempt
    assert planner.last_telemetry["rounds_executed"] == 2
    assert planner.last_telemetry["planner_calls"] == 2
    assert planner.last_telemetry["clicks_executed"] == 1
    assert planner.last_telemetry["prompt_tokens"] == 500
    assert planner.last_telemetry["cached_prompt_tokens"] == 250
    assert planner.last_telemetry["kv_cache_hit_rate"] == 0.5


@pytest.mark.asyncio
async def test_chunk_planner_codex_cli_args_and_reply_history(monkeypatch: pytest.MonkeyPatch) -> None:
    import skydive.chunk_planner as cp_mod

    seen_cmds: list[list[str]] = []
    round_replies = [
        json.dumps({"done": False, "reply": "Remembered applicant email alice@example.com", "steps": [{"kind": "click", "target": "@xy:500,500"}]}),
        json.dumps({"done": True, "reply": "All done", "steps": []}),
    ]

    class _FakeProc:
        def __init__(self, out_txt: str) -> None:
            self.returncode = 0
            self._out = out_txt.encode("utf-8")

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, b""

    async def _fake_exec(*cmd: str, **kwargs: Any) -> _FakeProc:
        seen_cmds.append(list(cmd))
        # Image path passed to -i must exist during execution
        img_idx = cmd.index("-i") + 1
        assert Path(cmd[img_idx]).is_file()
        return _FakeProc(round_replies[min(len(seen_cmds) - 1, len(round_replies) - 1)])

    monkeypatch.setattr(cp_mod, "detect_cli_planner", lambda _pref: ("codex", "/usr/bin/codex"))
    monkeypatch.setattr(cp_mod.asyncio, "create_subprocess_exec", _fake_exec)

    client = _FakeClient(same_hash=False)
    planner = ChunkPlanner(
        client,
        planner_url="",
        planner_cli="codex",
        use_fast_ocr=False,
        verify_effects=False,
        privacy_masking=False,
    )
    res = await planner.execute("Read tab 1 and fill tab 2", max_rounds=4)

    assert res.ok is True
    assert res.route == "cli_planner"
    assert len(seen_cmds) == 2

    # Verify exact codex exec low-latency flags and '--' separator before prompt
    cmd1 = seen_cmds[0]
    assert cmd1[:7] == ["/usr/bin/codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-i"]
    assert "--ignore-user-config" in cmd1
    assert "--effort" in cmd1 and cmd1[cmd1.index("--effort") + 1] == "low"
    assert "--disable" in cmd1 and cmd1[cmd1.index("--disable") + 1] == "hooks"
    assert cmd1[-2] == "--"
    img_path_1 = Path(cmd1[7])
    assert not img_path_1.exists()  # temp screenshot cleaned up

    # Round 2 prompt must include Round 1's reply snippet in history
    prompt2 = seen_cmds[1][-1]
    assert "Remembered applicant email alice@example.com" in prompt2


def test_extract_json_object_multi_brace_and_codex_fallback() -> None:
    from skydive.chunk_planner import _extract_json_object

    noisy = (
        'hook: SessionStart {"event": "start"}\n'
        'codex\n'
        '{"done": false, "reply": "ok", "steps": [{"kind": "click", "target": "Save"}]}\n'
        'hook: Stop {"status": "done"}\n'
    )
    parsed = _extract_json_object(noisy)
    assert parsed is not None
    assert parsed["done"] is False
    assert parsed["steps"][0]["target"] == "Save"


@pytest.mark.asyncio
async def test_codex_cli_falls_back_on_unexpected_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    import skydive.chunk_planner as cp_mod

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, rc: int, out_txt: str, err_txt: str = "") -> None:
            self.returncode = rc
            self._out = out_txt.encode("utf-8")
            self._err = err_txt.encode("utf-8")

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, self._err

    async def _fake_exec(*cmd: str, **kwargs: Any) -> _FakeProc:
        seen_cmds.append(list(cmd))
        if "--ignore-user-config" in cmd:
            return _FakeProc(2, "", "error: unexpected argument '--ignore-user-config' found")
        return _FakeProc(0, json.dumps({"done": True, "reply": "ok", "steps": []}))

    monkeypatch.setattr(cp_mod, "detect_cli_planner", lambda _pref: ("codex", "/usr/bin/codex"))
    monkeypatch.setattr(cp_mod.asyncio, "create_subprocess_exec", _fake_exec)

    client = _FakeClient(same_hash=False)
    planner = ChunkPlanner(
        client,
        planner_url="",
        planner_cli="codex",
        use_fast_ocr=False,
        verify_effects=False,
        privacy_masking=False,
    )
    res = await planner.execute("Read tab 1 and finish the task", max_rounds=2)
    assert res.ok is True
    assert res.route == "cli_planner"
    assert len(seen_cmds) == 2
    assert "--ignore-user-config" in seen_cmds[0]
    assert "--ignore-user-config" not in seen_cmds[1]


def test_prune_prefix_messages_sliding_window_and_alternation() -> None:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(1, 16):
        msgs.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,IMG{i}"}},
                {"type": "text", "text": f"Round {i}"},
            ],
        })
        if i == 3:
            # Simulate a duplicate consecutive user message
            msgs.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,IMG3B"}},
                    {"type": "text", "text": "Round 3 retry"},
                ],
            })
        if i < 15:
            msgs.append({"role": "assistant", "content": json.dumps({"done": False, "reply": f"Note {i}", "steps": []})})

    pruned = prune_prefix_messages(msgs, max_in_prefix_images=1, max_prefix_turns=5, flatten_text_only=True)
    assert pruned[0]["role"] == "system"
    roles = [m["role"] for m in pruned[1:]]
    assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1))
    assert roles[0] == "user" and roles[-1] == "user"
    assert len(pruned) <= 1 + 5 * 2 + 1
    assert isinstance(pruned[1]["content"], str)
    assert "[Earlier turn notes:" in pruned[1]["content"]
    # Only the latest user message retains an image_url
    imgs = [
        p for m in pruned if isinstance(m.get("content"), list) for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert len(imgs) == 1
    assert imgs[0]["image_url"]["url"] == "data:image/jpeg;base64,IMG15"


@pytest.mark.asyncio
async def test_chunk_planner_http_400_compaction_and_audio_context() -> None:
    seen_reqs: list[list[dict[str, Any]]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        msgs = body["messages"]
        seen_reqs.append(msgs)
        # Reject long non-flattened multi-turn payload on round 3 to trigger automatic 400 compaction recovery
        if len(msgs) >= 6 and any(isinstance(m.get("content"), list) for m in msgs[1:-1]):
            return httpx.Response(400, text="prefix too long or invalid multimodal list")
        if len(seen_reqs) <= 2:
            return httpx.Response(200, json={
                "choices": [{"message": {"content": json.dumps({"done": False, "reply": f"Step {len(seen_reqs)}", "steps": [{"kind": "click", "target": "@xy:100,100"}]})}}],
            })
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({"done": True, "reply": "Recovered after 400", "steps": []})}}],
        })

    client = _FakeClient(same_hash=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        planner = ChunkPlanner(
            client,
            planner_url="http://127.0.0.1:9999/v1",
            planner_model="mock-vlm",
            http_client=http,
            use_fast_ocr=False,
            verify_effects=False,
            privacy_masking=False,
            max_in_prefix_images=1,
            max_prefix_turns=10,
            audio_context_fn=lambda: "[+2.1s] Update Summit views to 4500",
        )
        res = await planner.execute("Follow live instructions and finish", max_rounds=4)

    assert res.ok is True
    assert res.reply == "Recovered after 400"
    # Verify audio transcript was injected into turn prompt
    first_user_txt = " ".join(p["text"] for p in seen_reqs[0][1]["content"] if p.get("type") == "text")
    assert "[Live Audio Transcript]:" in first_user_txt
    assert "Update Summit views to 4500" in first_user_txt
    # Verify 400 triggered compacted retry (4 requests for 3 rounds)
    assert len(seen_reqs) == 4
    assert isinstance(seen_reqs[-1][1]["content"], str)


@pytest.mark.asyncio
async def test_fast_actor_drag_many_and_track_object_decoy_crossing() -> None:
    import math
    from PIL import ImageDraw

    def _cup_frame(positions: list[tuple[int, int]]) -> bytes:
        im = Image.new("RGB", (320, 200), (15, 65, 45))
        dr = ImageDraw.Draw(im)
        for cx, cy in positions:
            dr.polygon([(cx - 10, cy + 12), (cx + 10, cy + 12), (cx + 7, cy - 10), (cx - 7, cy - 10)], fill=(195, 35, 35), outline=(240, 200, 60))
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    seq_frames: list[bytes] = []
    # Cup 0 starts at (80, 110), moves smoothly to (240, 110) while identical decoy moves (240->80), then settles for 6 frames
    for i in range(13):
        t = min(1.0, i / 8.0)
        tx = int(80 + 160 * t)
        ty = int(110 - 20 * math.sin(math.pi * t))
        dx = int(240 - 160 * t)
        dy = int(110 + 20 * math.sin(math.pi * t))
        seq_frames.append(_cup_frame([(tx, ty), (160, 110), (dx, dy)]))

    class _MovingClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__(same_hash=False)
            self._idx = 0

        async def capture(self, frame_id: int, generation: int, **kwargs: Any) -> _FakeFrame:
            jpg = seq_frames[min(self._idx, len(seq_frames) - 1)]
            self._idx += 1
            return _FakeFrame(frame_id=frame_id, generation=generation, cap_ms=1.0, enc_ms=1.0, width=320, height=200, frame_hash=f"f{self._idx}", jpeg_bytes=jpg)

    client = _MovingClient()
    actor = FastActor(client, use_fast_ocr=False, verify_effects=False, privacy_masking=False)

    # 1. drag_many batches multiple drags in a single chunk
    res_drag = await actor.run_chunk([
        ActorStep(kind="drag_many", drags=[("@xy:100,200", "@xy:300,400"), ("@xy:500,600", "@xy:700,800")], drag_steps=2, drag_duration_ms=5.0)
    ])
    assert res_drag.ok is True
    assert res_drag.clicks_executed == 2
    assert res_drag.steps[0].detail["drags"] == 2

    # 2. track_object tracks moving cup past identical decoy and clicks final landed spot (~750, 550)
    client._idx = 0
    client.calls.clear()
    res_track = await actor.run_chunk([
        ActorStep(kind="track_object", target="@xy:250,550", click_after=True, settle_ms=50.0, track_timeout_ms=1500.0)
    ])
    assert res_track.ok is True
    assert res_track.clicks_executed == 1
    det = res_track.steps[0].detail
    assert det["saw_motion"] is True
    assert abs(det["final_point"][0] - 752.0) < 25.0


def test_seat_audio_transcriber_ring_buffer_window() -> None:
    from skydive.audio_stream import SeatAudioTranscriber

    tr = SeatAudioTranscriber("unit_seat")
    tr._record_line("First update: Summit views 4500")
    tr._record_line("Second update: Sunrise likes 99")
    assert tr.utterances_transcribed == 2
    txt = tr.recent_transcript(max_chars=500, window_s=60.0)
    assert "Summit views 4500" in txt
    assert "Sunrise likes 99" in txt
    assert len(tr.recent_transcript(max_chars=24, window_s=60.0)) <= 24
    # Before start: empty overrides; once started: exports PULSE_SINK + host audio runtime dirs
    assert tr.env_overrides == {}
    tr._started = True
    ov = tr.env_overrides
    assert ov["PULSE_SINK"] == tr.sink_name
    assert "PIPEWIRE_RUNTIME_DIR" in ov or "PULSE_SERVER" in ov


def test_browser_cdp_snapshot_js_sanitizes_wrapped_labels_and_viewport() -> None:
    from skydive.adapters.browser_cdp import _DOM_SNAPSHOT_JS

    assert "cloneNode(true)" in _DOM_SNAPSHOT_JS
    assert "input, select, textarea, button, option" in _DOM_SNAPSHOT_JS
    assert "in_viewport: inViewport" in _DOM_SNAPSHOT_JS


@pytest.mark.asyncio
async def test_fast_actor_fill_cells_no_ctrl_a_and_select_option_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    from skydive.pointing import PointingResult

    client = _FakeClient(same_hash=False)
    actor = FastActor(client, use_fast_ocr=False, verify_effects=False, privacy_masking=False)
    chords: list[Any] = []
    typed: list[tuple[str, bool | None]] = []

    async def _rec_chord(spec: Any, *, hold_ms: float = 4.0) -> None:
        chords.append(spec)

    async def _rec_type(text: str, *, instant_paste: bool | None = None, char_delay_ms: float = 1.5) -> None:
        typed.append((text, instant_paste))

    async def _fake_locate_batch(
        jpeg: bytes, labels: list[str], http: Any, **kwargs: Any
    ) -> tuple[list[PointingResult | None], int, int, int]:
        return [PointingResult(status="found", point=(320.0, 280.0), source="direct_xy") for _ in labels], 0, 0, 0

    monkeypatch.setattr(actor, "_press_chord", _rec_chord)
    monkeypatch.setattr(actor, "_type_text", _rec_type)
    monkeypatch.setattr(actor, "_locate_batch", _fake_locate_batch)

    # 1. fill_cells must NEVER send Ctrl+A (which wipes spreadsheets) and MUST commit with Return
    res_cells = await actor.run_chunk([
        ActorStep(kind="fill_cells", fields=[("@xy:320,280", "4500"), ("@xy:420,280", "")])
    ])
    assert res_cells.ok is True
    assert res_cells.clicks_executed == 2
    assert ["ctrl", "a"] not in chords
    # Wave 4A clears cell value with Backspace before typing non-empty values (prevents concatenation without Ctrl+A)
    assert chords == ["backspace", "return", "backspace", "return"]
    assert typed == [("4500", False)]

    # 2. select_option fallback types first-word prefix (no space!) + Return
    chords.clear()
    typed.clear()
    res_sel = await actor.run_chunk([
        ActorStep(kind="select_option", target="Highest level of education", text="Master's degree")
    ])
    assert res_sel.ok is True
    assert res_sel.steps[0].detail["method"] == "keyboard_typeahead"
    assert typed == [("Master", False)]
    assert chords == ["return"]


def test_local_motion_tracker_in_place_reveal_handoff() -> None:
    """Target changes appearance in-place (e.g. cup lowering over ball) then translates right."""
    import io
    from PIL import Image, ImageDraw
    from skydive.tracking import LocalMotionTracker

    def _frame(cx: int, cy: int, show_ball: bool) -> bytes:
        im = Image.new("RGB", (320, 200), (20, 24, 30))
        d = ImageDraw.Draw(im)
        if show_ball:
            # Lifted cup high + bright ball underneath at (cx, cy)
            d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(255, 220, 40))
            d.rectangle((cx - 16, cy - 42, cx + 16, cy - 16), fill=(190, 60, 60))
        else:
            # Closed cup covering (cx, cy)
            d.rectangle((cx - 16, cy - 16, cx + 16, cy + 16), fill=(190, 60, 60), outline=(240, 200, 180))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    f0 = _frame(80, 110, show_ball=True)
    tr = LocalMotionTracker(f0, 80 * 1000.0 / 319.0, 110 * 1000.0 / 199.0, radius=16, search_radius=45)
    # 3 stationary frames after cup lowers onto ball -> in-place appearance handoff re-anchors template
    for _ in range(3):
        tr.update(_frame(80, 110, show_ball=False))
    # Now closed cup translates smoothly from x=80 -> x=240
    for step in range(1, 17):
        nx, _ny = tr.update(_frame(80 + step * 10, 110, show_ball=False))[0]
    assert abs(nx - (240 * 1000.0 / 319.0)) < 25.0


@pytest.mark.asyncio
async def test_coordinate_grid_and_audio_delta_banner() -> None:
    from skydive.audio_stream import SeatAudioTranscriber
    from skydive.chunk_planner import draw_coordinate_grid

    # 1. draw_coordinate_grid returns a valid JPEG of identical dimensions with visual ticks drawn
    import io
    from PIL import Image

    im = Image.new("RGB", (320, 200), (30, 30, 30))
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=85)
    raw_jpg = b.getvalue()
    gridded = draw_coordinate_grid(raw_jpg)
    assert gridded != raw_jpg
    with Image.open(io.BytesIO(gridded)) as out_im:
        assert out_im.size == (320, 200)

    # 2. SeatAudioTranscriber.pop_new_utterances returns only unread lines
    tr = SeatAudioTranscriber("delta_test")
    tr._record_line("Put views into B2")
    assert "Put views into B2" in tr.pop_new_utterances()
    assert tr.pop_new_utterances() == ""
    tr._record_line("Actually update budget column too")
    delta = tr.pop_new_utterances()
    assert "budget column" in delta
    assert "B2" not in delta

    # 3. ChunkPlanner highlights newly arrived utterances with [NEW SPOKEN INSTRUCTION]
    seen_texts: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        last_msg = body["messages"][-1]["content"]
        txt = "\n".join(p.get("text", "") for p in last_msg if isinstance(p, dict)) if isinstance(last_msg, list) else str(last_msg)
        seen_texts.append(txt)
        if len(seen_texts) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"done": False, "reply": "ok", "steps": [{"kind": "click", "target": "@xy:100,100"}]})}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"done": True, "reply": "done", "steps": []})}}]})

    calls = 0

    def _audio_fn() -> str:
        nonlocal calls
        calls += 1
        return "[+2.0s] Fill views" if calls == 1 else "[+2.0s] Fill views\n[+6.0s] Change budget to 500"

    client = _FakeClient(same_hash=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        planner = ChunkPlanner(
            client,
            planner_url="http://127.0.0.1:9999/v1",
            planner_model="mock-vlm",
            http_client=http,
            use_fast_ocr=False,
            verify_effects=False,
            privacy_masking=False,
            audio_context_fn=_audio_fn,
        )
        res = await planner.execute("Complete spreadsheet report", max_rounds=3)

    assert res.ok is True
    assert "[NEW SPOKEN INSTRUCTION" in seen_texts[0]
    assert "Change budget to 500" in seen_texts[1]
    assert "[NEW SPOKEN INSTRUCTION" in seen_texts[1]


def test_multi_object_tracker_crossing_occlusion_and_reveal_burst() -> None:
    """Verify MultiObjectMotionTracker survives full crossing overlap & analyze_reveal_and_motion_burst skips title fades."""
    import math
    import numpy as np
    from PIL import Image, ImageDraw
    from skydive.tracking import MultiObjectMotionTracker, analyze_reveal_and_motion_burst

    def _render_gray(
        positions: list[tuple[int, int]],
        *,
        lifted_idx: int | None = None,
        banner_alpha: int = 0,
    ) -> np.ndarray:
        im = Image.new("L", (400, 260), 42)
        d = ImageDraw.Draw(im)
        # Draw a distracting border frame below the objects
        d.rectangle((10, 225, 390, 240), fill=95)
        for idx, (cx, cy) in enumerate(positions):
            if idx == lifted_idx:
                # Reveal ball at resting slot + lifted cup above
                d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=235)
                d.polygon([(cx - 10, cy - 26), (cx + 10, cy - 26), (cx + 7, cy - 48), (cx - 7, cy - 48)], fill=175, outline=240)
            else:
                d.polygon([(cx - 10, cy + 11), (cx + 10, cy + 11), (cx + 7, cy - 11), (cx - 7, cy - 11)], fill=175, outline=240)
                d.line((cx - 9, cy + 5, cx + 9, cy + 5), fill=245, width=3)
        if banner_alpha > 0:
            # Earlier title fade in center (must NOT fool reveal detector!)
            d.rectangle((140, 140, 260, 175), fill=42 + banner_alpha)
        return np.asarray(im, dtype=np.uint8)

    slots = [(90, 165), (200, 165), (310, 165)]
    # 1. Direct MultiObjectMotionTracker test: Cup 0 (left) and Cup 2 (right) swap right across stationary Cup 1!
    g0 = _render_gray(slots)
    mot = MultiObjectMotionTracker(
        g0,
        slots[0][0] * 1000.0 / 399.0,
        slots[0][1] * 1000.0 / 259.0,
        watch_box=(20.0, 400.0, 980.0, 900.0),
        radius=14,
    )
    assert mot.track_count == 3
    for step in range(1, 21):
        t = step / 20.0
        x0 = int(round(90 + 220 * t))
        y0 = int(round(165 - 8 * math.sin(math.pi * t)))
        x2 = int(round(310 - 220 * t))
        y2 = int(round(165 + 8 * math.sin(math.pi * t)))
        mot.update_gray(_render_gray([(x0, y0), (200, 165), (x2, y2)]))
    fx, _fy = mot.point_norm
    assert abs(fx - (310 * 1000.0 / 399.0)) < 35.0

    # 2. Full ring-buffer Reveal + Motion Burst analysis:
    #    frames 0..14: earlier banner fade in center
    #    frames 15..22: quiet
    #    frames 23..40: Cup 2 (right, x=310) lifts to reveal pearl and lowers
    #    frames 41..47: quiet resting state (k_onset)
    #    frames 48..67: Cup 2 swaps to Cup 0's slot (x=90) while Cup 0 moves to x=310
    ring: list[np.ndarray] = []
    for k in range(15):
        ring.append(_render_gray(slots, banner_alpha=int(60 * math.sin(math.pi * k / 14.0))))
    for _ in range(8):
        ring.append(_render_gray(slots))
    for _ in range(18):
        ring.append(_render_gray(slots, lifted_idx=2))
    for _ in range(7):
        ring.append(_render_gray(slots))
    for step in range(1, 21):
        t = step / 20.0
        x0 = int(round(90 + 220 * t))
        y0 = int(round(165 - 10 * math.sin(math.pi * t)))
        x2 = int(round(310 - 220 * t))
        y2 = int(round(165 + 10 * math.sin(math.pi * t)))
        ring.append(_render_gray([(x0, y0), (200, 165), (x2, y2)]))

    res = analyze_reveal_and_motion_burst(ring, watch_box=(20.0, 350.0, 980.0, 920.0))
    assert res is not None
    tracker, meta = res
    assert meta["peers"] == 3
    # Target started at right slot (~777) and ended at left slot (~225)
    assert abs(meta["start_point"][0] - (310 * 1000.0 / 399.0)) < 55.0
    assert abs(tracker.point_norm[0] - (90 * 1000.0 / 399.0)) < 45.0


def test_fast_ocr_rejects_embedded_single_word_prose() -> None:
    """Single-word targets like 'Start' must not misfire on body prose ('Rounds start automatically')."""
    from skydive.fast_ocr import OCRWord, _match_phrase

    prose = [
        OCRWord((1, 1, 1), "rounds", 100, 200, 155, 218),
        OCRWord((1, 1, 1), "start", 162, 200, 198, 218),
        OCRWord((1, 1, 1), "automatically", 205, 200, 305, 218),
    ]
    hit = _match_phrase(prose, ["start"], 1280, 800, require_isolated_single=True)
    assert hit is None

    # Isolated standalone button label 'Start' IS accepted cleanly
    btn = [OCRWord((2, 1, 1), "start", 590, 600, 645, 622)]
    hit2 = _match_phrase(prose + btn, ["start"], 1280, 800, require_isolated_single=True)
    assert hit2 is not None
    assert hit2.point is not None
    assert hit2.point[1] > 700.0
