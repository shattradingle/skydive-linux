"""T0028 tests: Diff-crop & adaptive visual context compression in SkydiveAgent."""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
import pytest
from PIL import Image

from skydive.agent import AgentConfig, SkydiveAgent
from skydive.executor import DesktopExecutor, ExecutorSettings
from skydive.input_guard import InputGuard
from skydive.runtime import SkydiveRuntime
from skydive.timing import AVASTiming, FrameMeta, FrameSubmissionFence, ObservationRegistry, monotonic_ms
from skydive.vfs import TaskVFS
from skydive.ax_tree import AXTreeDiffer

EVIDENCE_DIR = Path(__file__).resolve().parent.parent / "plans" / "max-computer-use" / "evidence" / "T0028"


def _encode_jpeg(arr: np.ndarray, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_textured_desktop(w: int = 1280, h: int = 720) -> np.ndarray:
    """Realistic rich-texture desktop frame (~90 KB JPEG) so full vs dirty-crop ratio is authentic."""
    rng = np.random.default_rng(2028)
    bg = rng.integers(30, 210, size=(h, w, 3), dtype=np.uint8)
    # Add a clean dialog panel in the center
    bg[160:560, 320:960] = np.array([238, 240, 244], dtype=np.uint8)
    return bg


class _SimulatedDiffClient:
    """Mock Wayland client implementing realistic full CAP and native CAP_DIFF dirty-rect crops."""

    width = 1280
    height = 720

    class _Hypr:
        available = True

        def __init__(self) -> None:
            self.window = {"address": "0xAA", "class": "settings", "title": "Preferences"}

        def active_window(self) -> dict[str, Any]:
            return dict(self.window)

        def cursor_pos(self) -> tuple[int, int]:
            return (640, 360)

    def __init__(self) -> None:
        self.hypr = self._Hypr()
        self.base_img = _make_textured_desktop(self.width, self.height)
        self.current_img = self.base_img.copy()
        self.prev_diff_img: np.ndarray | None = None
        self.current_hash = "hash_turn_0"
        self.prev_diff_hash = ""
        self.clicks: list[tuple[int, int]] = []
        self.last_pos = (0, 0)
        self.cap_full_calls = 0
        self.cap_diff_calls = 0

    def mutate_rect(self, x: int, y: int, w: int, h: int, color: tuple[int, int, int], tag: str) -> None:
        self.current_img[y : y + h, x : x + w] = np.array(color, dtype=np.uint8)
        self.current_hash = f"hash_{tag}"

    async def start(self) -> dict[str, Any]:
        return {"ok": True, "w": self.width, "h": self.height}

    async def close(self) -> None:
        return None

    async def move_abs(self, x: int, y: int) -> None:
        self.last_pos = (int(x), int(y))

    async def button(self, _btn: str, down: bool) -> None:
        if down:
            self.clicks.append(self.last_pos)

    async def key(self, _code: int, _down: bool) -> None:
        return None

    async def modifiers(self, _mask: int) -> None:
        return None

    async def release_all(self) -> dict[str, Any]:
        return {"ok": True}

    async def capture(
        self,
        frame_id: int,
        generation: int,
        scale: float = 0.6667,
        quality: int = 82,
        **_kw: Any,
    ) -> FrameMeta:
        self.cap_full_calls += 1
        img = self.current_img
        if 0 < scale < 0.99:
            nw, nh = max(1, int(self.width * scale)), max(1, int(self.height * scale))
            img = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
        jpg = _encode_jpeg(img, quality=quality)
        return FrameMeta(
            frame_id=frame_id,
            generation=generation,
            capture_epoch_ms=1000 + frame_id * 10,
            capture_mono_ms=monotonic_ms(),
            width=img.shape[1],
            height=img.shape[0],
            src_width=self.width,
            src_height=self.height,
            cap_ms=2.0,
            enc_ms=3.0,
            frame_hash=self.current_hash,
            jpeg_bytes=jpg,
            changed=True,
            full_frame=True,
        )

    async def capture_diff(
        self,
        frame_id: int,
        generation: int,
        quality: int = 82,
        prev_hash: str = "",
        **_kw: Any,
    ) -> FrameMeta:
        self.cap_diff_calls += 1
        force_full = (
            self.prev_diff_img is None
            or prev_hash == "__force_full__"
            or (prev_hash and prev_hash != self.prev_diff_hash)
        )
        if force_full:
            self.prev_diff_img = self.current_img.copy()
            self.prev_diff_hash = self.current_hash
            jpg = _encode_jpeg(self.current_img, quality=quality)
            return FrameMeta(
                frame_id=frame_id,
                generation=generation,
                capture_epoch_ms=1000 + frame_id * 10,
                capture_mono_ms=monotonic_ms(),
                width=self.width,
                height=self.height,
                src_width=self.width,
                src_height=self.height,
                cap_ms=2.0,
                enc_ms=3.0,
                frame_hash=self.current_hash,
                jpeg_bytes=jpg,
                changed=True,
                full_frame=True,
            )

        diff_mask = np.any(self.current_img != self.prev_diff_img, axis=2)
        if not np.any(diff_mask):
            return FrameMeta(
                frame_id=frame_id,
                generation=generation,
                capture_epoch_ms=1000 + frame_id * 10,
                capture_mono_ms=monotonic_ms(),
                width=0,
                height=0,
                src_width=self.width,
                src_height=self.height,
                cap_ms=1.5,
                enc_ms=0.0,
                frame_hash=self.current_hash,
                jpeg_bytes=b"",
                changed=False,
                full_frame=False,
            )

        ys, xs = np.where(diff_mask)
        x0 = max(0, int(xs.min()) - 8)
        y0 = max(0, int(ys.min()) - 8)
        x1 = min(self.width, int(xs.max()) + 9)
        y1 = min(self.height, int(ys.max()) + 9)
        bw, bh = x1 - x0, y1 - y0
        self.prev_diff_img = self.current_img.copy()
        self.prev_diff_hash = self.current_hash
        crop = self.current_img[y0:y1, x0:x1]
        jpg = _encode_jpeg(crop, quality=quality)
        return FrameMeta(
            frame_id=frame_id,
            generation=generation,
            capture_epoch_ms=1000 + frame_id * 10,
            capture_mono_ms=monotonic_ms(),
            width=bw,
            height=bh,
            src_width=self.width,
            src_height=self.height,
            cap_ms=1.8,
            enc_ms=0.6,
            frame_hash=self.current_hash,
            jpeg_bytes=jpg,
            changed=True,
            full_frame=False,
            diff_bbox=(x0, y0, bw, bh),
            logical_diff_bbox=(x0, y0, bw, bh),
        )


def _make_runtime(client: _SimulatedDiffClient) -> SkydiveRuntime:
    fence = FrameSubmissionFence()
    guard = InputGuard(enabled=False)
    timing = AVASTiming()
    ax = AXTreeDiffer()
    vfs = TaskVFS()
    ex = DesktopExecutor(client, fence=fence, guard=guard, ax=ax, vfs=vfs, settings=ExecutorSettings(press_ms=0))  # type: ignore[arg-type]
    return SkydiveRuntime(
        client=client, fence=fence, guard=guard, timing=timing, ax=ax, vfs=vfs, executor=ex,
        observations=ObservationRegistry(fence),
    )  # type: ignore[arg-type]


def _sse_response(ndjson: str) -> httpx.Response:
    ev = json.dumps({"choices": [{"delta": {"content": ndjson}}]})
    return httpx.Response(200, text=f"data: {ev}\n\ndata: [DONE]\n\n")


@pytest.mark.asyncio
async def test_diff_crop_6turn_workflow_cuts_bytes_70pct_and_preserves_full_coords():
    """6-turn simulated dialog cuts transmitted JPEG bytes >=70% vs full-frame-every-turn and keeps exact coords."""
    # 5 small UI updates across 6 turns (turn 4 is intentionally unchanged -> 0 bytes!)
    turn_mutations: dict[int, tuple[int, int, int, int, tuple[int, int, int], str] | None] = {
        1: (360, 220, 180, 32, (255, 255, 220), "t1_focus_name"),
        2: (360, 280, 160, 32, (220, 255, 220), "t2_check_opt"),
        3: None,  # unchanged before turn 4!
        4: (360, 340, 170, 34, (220, 235, 255), "t4_toggle_mode"),
        5: (740, 480, 120, 36, (60, 140, 240), "t5_apply_ready"),
    }
    # Expected full-display normalized clicks on turns 1..5 -> finish on turn 6
    target_clicks_norm = [
        (350, 330),
        (345, 410),
        (345, 410),  # no-op wait on turn 3
        (350, 495),
        (625, 690),  # Apply button center: (800/1280*1000=625, 498/720*1000=691.7)
    ]

    async def run_6turn(*, use_diff_crops: bool) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[int, int]]]:
        client = _SimulatedDiffClient()
        rt = _make_runtime(client)
        seen_requests: list[dict[str, Any]] = []
        turn_no = 0

        def mock_vlm(req: httpx.Request) -> httpx.Response:
            nonlocal turn_no
            turn_no += 1
            body = json.loads(req.content.decode("utf-8"))
            last_msg = body["messages"][-1]["content"]
            texts = [p["text"] for p in last_msg if p.get("type") == "text"]
            imgs = [p["image_url"]["url"] for p in last_msg if p.get("type") == "image_url"]
            seen_requests.append({"turn": turn_no, "text": "\n".join(texts), "image_count": len(imgs)})

            mut = turn_mutations.get(turn_no)
            if mut is not None:
                client.mutate_rect(*mut)
            if turn_no == 6:
                return _sse_response('{"type":"finish","reason":"dialog_applied"}\n')
            if turn_no == 3:
                return _sse_response('{"type":"sleep","ms":1}\n')
            nx, ny = target_clicks_norm[turn_no - 1]
            return _sse_response(f'{{"type":"click","x":{nx},"y":{ny}}}\n')

        agent = SkydiveAgent(
            config=AgentConfig(
                max_turns=6,
                scale=1.0,  # same native quality comparison against full-frame baseline
                quality=82,
                settle_max_ms=0,
                stall_limit=3,
                use_diff_crops=use_diff_crops,
            ),
            runtime=rt,
        )
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_vlm))
        with patch("skydive.agent.httpx.AsyncClient", return_value=http_client):
            res = await agent.run("Configure dialog and click Apply")
        return res, seen_requests, list(client.clicks)

    res_full, reqs_full, clicks_full = await run_6turn(use_diff_crops=False)
    res_diff, reqs_diff, clicks_diff = await run_6turn(use_diff_crops=True)

    assert res_full["ok"] is True and res_diff["ok"] is True
    assert len(reqs_full) == 6 and len(reqs_diff) == 6

    full_bytes = int(res_full["metrics"]["image_bytes"])
    diff_bytes = int(res_diff["metrics"]["image_bytes"])
    reduction_pct = round((1.0 - diff_bytes / max(1, full_bytes)) * 100.0, 2)

    assert diff_bytes <= 0.30 * full_bytes, (
        f"Expected >=70% byte reduction, got {reduction_pct}% ({diff_bytes} vs {full_bytes})"
    )
    # Turn breakdown in diff mode: 1 full frame (turn 1) + 4 dirty crops (turns 2,3,5,6) + 1 unchanged (turn 4)
    assert res_diff["metrics"]["full_frames"] == 1
    assert res_diff["metrics"]["diff_crops"] == 4
    assert res_diff["metrics"]["unchanged_turns"] == 1
    # Unchanged turn 4 attaches ZERO images and explicitly tells the model display is unchanged
    assert reqs_diff[3]["image_count"] == 0
    assert "display unchanged" in reqs_diff[3]["text"].lower()
    # Diff-crop turns carry explicit full-display 0..1000 bbox metadata
    assert "Diff crop only" in reqs_diff[1]["text"]
    assert "normalized 0..1000" in reqs_diff[1]["text"]
    # Exact full-display coordinates preserved identically between full and diff modes!
    assert clicks_diff == clicks_full
    assert clicks_diff[-1] == (int(round(625 * 1279 / 1000)), int(round(690 * 719 / 1000)))

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    proof = {
        "ok": True,
        "turns": 6,
        "full_baseline_bytes": full_bytes,
        "diff_crop_bytes": diff_bytes,
        "ratio": round(diff_bytes / max(1, full_bytes), 4),
        "reduction_pct": reduction_pct,
        "full_frames": res_diff["metrics"]["full_frames"],
        "diff_crops": res_diff["metrics"]["diff_crops"],
        "unchanged_turns": res_diff["metrics"]["unchanged_turns"],
        "clicks_exact_match": clicks_diff == clicks_full,
        "last_click_px": list(clicks_diff[-1]),
    }
    (EVIDENCE_DIR / "diff_ctx.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")


@pytest.mark.asyncio
async def test_diff_crop_negative_escalates_full_frame_on_window_switch_and_stall():
    """Negative: window focus switch and stall turn MUST auto-escalate to full-frame image."""
    client = _SimulatedDiffClient()
    rt = _make_runtime(client)
    seen: list[dict[str, Any]] = []
    turn_no = 0

    def mock_vlm(req: httpx.Request) -> httpx.Response:
        nonlocal turn_no
        turn_no += 1
        body = json.loads(req.content.decode("utf-8"))
        last_msg = body["messages"][-1]["content"]
        text = "\n".join(p["text"] for p in last_msg if p.get("type") == "text")
        imgs = [p["image_url"]["url"] for p in last_msg if p.get("type") == "image_url"]
        seen.append({"turn": turn_no, "text": text, "image_count": len(imgs)})

        if turn_no == 1:
            # Small local edit -> Turn 2 should be a diff_crop
            client.mutate_rect(360, 220, 120, 30, (255, 250, 200), "small_edit")
            return _sse_response('{"type":"click","x":350,"y":330}\n')
        if turn_no == 2:
            # Simulate active-window switch -> Turn 3 MUST auto-escalate to FULL frame!
            client.hypr.window = {"address": "0xBB", "class": "confirm_modal", "title": "Confirm Dialog"}
            client.mutate_rect(400, 240, 80, 25, (200, 230, 255), "modal_open")
            return _sse_response('{"type":"click","x":350,"y":330}\n')
        if turn_no == 3:
            # Do NOT change screen -> Turn 4 is unchanged (0 bytes), repeated_unchanged=1
            return _sse_response('{"type":"sleep","ms":1}\n')
        if turn_no == 4:
            # Stall again -> End of Turn 4 has repeated_unchanged>=1 -> Turn 5 MUST escalate to FULL frame!
            return _sse_response('{"type":"sleep","ms":1}\n')
        return _sse_response('{"type":"finish","reason":"recovered_after_full_refresh"}\n')

    agent = SkydiveAgent(
        config=AgentConfig(max_turns=6, scale=1.0, quality=82, settle_max_ms=0, stall_limit=4, use_diff_crops=True),
        runtime=rt,
    )
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_vlm))
    with patch("skydive.agent.httpx.AsyncClient", return_value=http_client):
        res = await agent.run("Test window switch and stall full-frame escalation")

    assert res["ok"] is True
    assert len(seen) == 5
    # Turn 1: initial full frame
    assert seen[0]["image_count"] == 1
    # Turn 2: diff crop
    assert seen[1]["image_count"] == 1 and "Diff crop only" in seen[1]["text"]
    # Turn 3: auto-escalated FULL frame after window focus switch!
    assert seen[2]["image_count"] == 1
    assert "Full-frame refresh (window focus switch)" in seen[2]["text"]
    assert "Diff crop only" not in seen[2]["text"]
    # Turn 4: unchanged -> 0 images
    assert seen[3]["image_count"] == 0
    assert "display unchanged" in seen[3]["text"].lower()
    # Turn 5: auto-escalated FULL frame after stall turn!
    assert seen[4]["image_count"] == 1
    assert "Full-frame refresh (stall refresh)" in seen[4]["text"]
    assert res["metrics"]["full_frames"] == 3  # turn 1 + turn 3 (window switch) + turn 5 (stall refresh)
    assert res["metrics"]["diff_crops"] == 1
    assert res["metrics"]["unchanged_turns"] == 1
