"""Skydive-Linux realtime streaming vision-action loop.

Mirrors OpenAI Skydive's low-latency architecture:
- Persistent native Wayland capture (~9ms) with in-band cursor compositing
- ActionSettler (frame-hash settle barrier instead of dumb sleeps)
- SSE token streaming -> StreamingCommandParser -> live incremental execution
- FrameSubmissionFence + InputGuard human-interrupt safety
- AVASTiming multi-stage latency telemetry
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
from dataclasses import dataclass
from typing import Any

import httpx

from .ax_tree import AXTreeDiffer
from .executor import DesktopExecutor, ExecutorSettings
from .input_guard import ClickPacing, InputGuard, UserInputConflict
from .native_client import NativeWaylandClient
from .streaming_parser import StreamingCommandParser
from .timing import AVASTiming, FrameMeta, FrameSubmissionFence, monotonic_ms
from .vfs import TaskVFS

SYSTEM_PROMPT = """You are Skydive-Linux, an ultra-fast real-time computer-use agent operating a Linux desktop.
You receive a live screenshot (with a cyan/white crosshair showing the current pointer position), active window metadata, and optional incremental accessibility tree diffs.

Output ONLY newline-delimited JSON action objects (NDJSON) — no markdown, no prose.
Coordinates are normalized 0..1000 (x: 0 left -> 1000 right, y: 0 top -> 1000 bottom). You may also target `element_id` from the AX tree.

Available actions:
{"type":"move","x":500,"y":500}
{"type":"click","x":500,"y":500,"button":"left"}
{"type":"click","element_id":12}
{"type":"double_click","x":500,"y":500}
{"type":"right_click","x":500,"y":500}
{"type":"drag","from":[100,100],"to":[400,400]}
{"type":"scroll","x":500,"y":500,"dx":0,"dy":-3}
{"type":"text","text":"hello world"}
{"type":"press","key":"enter"}
{"type":"hotkey","name":"addressBar"}
{"type":"hotkey","key":"ctrl+l"}
{"type":"sleep","ms":150}
{"type":"vfs","op":"write","path":"notes.txt","content":"..."}
{"type":"inspect"}
{"type":"finish","reason":"done"}

Batch related deterministic actions (e.g. click input -> type text -> press enter) in one turn so they execute back-to-back at hundreds of actions/minute. Emit {"type":"finish","reason":"..."} as soon as the goal is complete.
"""


@dataclass
class AgentConfig:
    api_base: str = ""
    api_key: str = ""
    model: str = "deepseek/deepseek-v4.1-flash-1214"
    scale: float = 0.6667
    quality: int = 82  # Skydive default: 1 - pow(0.18, 1.0) = 0.82
    max_turns: int = 30
    settle_poll_ms: float = 25.0
    settle_max_ms: float = 180.0
    include_ax: bool = True
    live_text_streaming: bool = True
    history_window: int = 6

    def __post_init__(self) -> None:
        if not self.api_base:
            self.api_base = os.environ.get("SKYDIVE_API_BASE", "http://127.0.0.1:8795/v1")
        if not self.api_key:
            self.api_key = (
                os.environ.get("SKYDIVE_API_KEY")
                or os.environ.get("OPENROUTER_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or "local"
            )


class SkydiveAgent:
    def __init__(
        self,
        config: AgentConfig | None = None,
        exec_settings: ExecutorSettings | None = None,
        pacing: ClickPacing | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.client = NativeWaylandClient()
        self.timing = AVASTiming()
        self.fence = FrameSubmissionFence()
        self.guard = InputGuard()
        self.ax = AXTreeDiffer()
        self.vfs = TaskVFS()
        self.executor = DesktopExecutor(
            client=self.client,
            timing=self.timing,
            fence=self.fence,
            guard=self.guard,
            pacing=pacing or ClickPacing(),
            ax=self.ax,
            vfs=self.vfs,
            settings=exec_settings or ExecutorSettings(),
        )

    async def start(self) -> dict[str, Any]:
        info = await self.client.start()
        pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
        if pos:
            self.executor.cursor_x, self.executor.cursor_y = pos
            self.guard.mark_synthetic_cursor(*pos)
            self.executor._synced_cursor = True
        return info

    async def close(self) -> None:
        await self.executor.release_all()
        await self.client.close()

    async def capture_frame(self, high_res: bool = False) -> FrameMeta:
        t0 = monotonic_ms()
        scale = 1.0 if high_res else self.config.scale
        quality = 85 if high_res else self.config.quality
        fid = self.fence.next_frame_id()
        frame = await self.client.capture(
            frame_id=fid,
            generation=self.fence.generation,
            scale=scale,
            quality=quality,
            cursor_x=self.executor.cursor_x,
            cursor_y=self.executor.cursor_y,
            overlay_cursor=False,  # we composite crisp AI cursor in-band
        )
        self.timing.record("captureToReady", monotonic_ms() - t0)
        self.timing.record("captureNative", frame.cap_ms)
        self.timing.record("encodeTurboJPEG", frame.enc_ms)
        return frame

    async def settle_after_action(self, prev_hash: str) -> FrameMeta:
        """ActionSettler: wait minimally until the screen updates (or cap at settle_max_ms)."""
        deadline = monotonic_ms() + self.config.settle_max_ms
        last_frame: FrameMeta | None = None
        while True:
            await asyncio.sleep(self.config.settle_poll_ms / 1000.0)
            frame = await self.capture_frame(high_res=False)
            last_frame = frame
            if frame.frame_hash != prev_hash or monotonic_ms() >= deadline:
                return last_frame

    def _build_turn_user_content(self, goal: str, frame: FrameMeta, turn: int, last_results: list[dict], ax_text: str) -> list[dict]:
        win = self.client.hypr.active_window() if self.client.hypr.available else {}
        win_desc = f"{win.get('class', '?')} — {win.get('title', '?')}" if win else "unknown"
        b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")
        meta = (
            f"Goal: {goal}\n"
            f"Turn: {turn} | Display: {frame.src_width}x{frame.src_height} | "
            f"Cursor: ({self.executor.cursor_x},{self.executor.cursor_y}) | Active: {win_desc}"
        )
        if last_results:
            meta += "\nLast results: " + json.dumps(last_results[-6:], separators=(",", ":"))
        if ax_text:
            meta += "\nAX:\n" + ax_text[:2500]
        return [
            {"type": "text", "text": meta},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}},
        ]

    async def run(self, goal: str, on_event: Any = None) -> dict[str, Any]:
        await self.start()
        history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        last_results: list[dict[str, Any]] = []
        high_res_next = False
        finished_reason = ""
        frame = await self.capture_frame(high_res=False)

        try:
            async with httpx.AsyncClient(timeout=60.0) as http:
                for turn in range(1, self.config.max_turns + 1):
                    if high_res_next:
                        frame = await self.capture_frame(high_res=True)
                        high_res_next = False

                    ax_text = ""
                    if self.config.include_ax:
                        ax_snap = self.ax.snapshot_atspi(disable_diff=(turn == 1))
                        ax_text = ax_snap.get("text", "")

                    user_content = self._build_turn_user_content(goal, frame, turn, last_results, ax_text)
                    turn_msgs = [history[0]] + history[-(self.config.history_window * 2):] + [
                        {"role": "user", "content": user_content}
                    ]

                    parser = StreamingCommandParser(enable_live_text_deltas=self.config.live_text_streaming)
                    assistant_raw: list[str] = []
                    turn_results: list[dict[str, Any]] = []
                    stop_now = False

                    t_send = monotonic_ms()
                    first_tok_recorded = False

                    payload = {
                        "model": self.config.model,
                        "messages": turn_msgs,
                        "stream": True,
                        "temperature": 0.1,
                        "max_tokens": 512,
                    }
                    headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}

                    async with http.stream(
                        "POST", f"{self.config.api_base.rstrip('/')}/chat/completions", json=payload, headers=headers
                    ) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                ev = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            usage = ev.get("usage")
                            if usage:
                                self.timing.add_tokens(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
                            choices = ev.get("choices") or []
                            if not choices:
                                continue
                            delta_txt = (choices[0].get("delta") or {}).get("content") or ""
                            if not delta_txt:
                                continue
                            if not first_tok_recorded:
                                self.timing.record("sendToFirstToken", monotonic_ms() - t_send)
                                first_tok_recorded = True
                            assistant_raw.append(delta_txt)

                            if stop_now:
                                continue

                            for upd in parser.feed(delta_txt):
                                if upd.op == "delta" and upd.kind == "text" and upd.text_delta:
                                    await self.executor.execute(
                                        {"type": "text_append", "text": upd.text_delta},
                                        frame_gen=frame.generation,
                                        frame_epoch_ms=frame.capture_epoch_ms,
                                    )
                                elif upd.op == "ready" and upd.command:
                                    cmd = upd.command
                                    if on_event:
                                        on_event({"turn": turn, "cmd": cmd})
                                    ctype = str(cmd.get("type", "")).lower()
                                    if ctype in ("finish", "stop"):
                                        finished_reason = str(cmd.get("reason", "finished"))
                                        stop_now = True
                                        break
                                    if ctype == "inspect":
                                        high_res_next = True
                                        turn_results.append({"ok": True, "type": "inspect"})
                                        continue
                                    try:
                                        res = await self.executor.execute(
                                            cmd,
                                            frame_gen=frame.generation,
                                            frame_epoch_ms=frame.capture_epoch_ms,
                                        )
                                        turn_results.append(res)
                                    except UserInputConflict as e:
                                        turn_results.append({"ok": False, "conflict": str(e)})
                                        break

                    # Compact text-only history (don't keep old base64 images in context!)
                    history.append({"role": "user", "content": f"[Turn {turn} frame {frame.frame_id}]"})
                    history.append({"role": "assistant", "content": "".join(assistant_raw)})
                    last_results = turn_results

                    if stop_now:
                        break

                    # Settle and grab next frame
                    frame = await self.settle_after_action(frame.frame_hash)

            return {
                "ok": True,
                "finished": bool(finished_reason),
                "reason": finished_reason or "max_turns_reached",
                "timing": self.timing.summary(),
                "vfs_files": self.vfs.list(),
            }
        finally:
            await self.close()
