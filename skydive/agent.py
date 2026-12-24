"""Skydive-Linux realtime streaming vision-action loop.

Turn-based model requests with streamed action execution:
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

from .contracts import CONTRACT_VERSION, validate_action
from .executor import ExecutorSettings
from .input_guard import ClickPacing, UserInputConflict
from .policy import redact_for_log, resolve_api_key, validate_api_endpoint
from .runtime import SkydiveRuntime, build_runtime
from .streaming_parser import StreamingCommandParser
from .timing import FrameMeta, monotonic_ms

SYSTEM_PROMPT = """You are a computer-use agent controlling a Linux desktop.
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
{"type":"set_value","value":"exact field value"}  (replaces focused editable field and verifies exact value via AT-SPI before any Enter)
{"type":"activate","target":"Apply","expect_predicate":"window_closed"}  (clicks unique enabled control and optionally verifies predicate)
{"type":"ensure_checked","target":"Enable option","checked":true}  (idempotent verified checkbox toggle)
{"type":"wait_until","predicate":"ax_node_present","target":"Save","timeout_ms":2000}
{"type":"press","key":"enter"}
{"type":"hotkey","name":"addressBar"}
{"type":"hotkey","key":"ctrl+l"}
{"type":"sleep","ms":150}
{"type":"vfs","op":"write","path":"notes.txt","content":"..."}
{"type":"inspect"}  (request full resolution)
{"type":"inspect","ax":true}  (request accessibility IDs)
{"type":"inspect","crop":[100,200,300,400]}  (native detail, normalized x,y,width,height)
After inspect, end the turn. Always use full-display coordinates, even when viewing a crop. Only use IDs provided by the AX tree.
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
    settle_poll_ms: float = 2.0
    settle_max_ms: float = 50.0
    include_ax: bool = False
    allow_ax_inspect: bool = True
    live_text_streaming: bool = False
    require_verified: bool = False
    history_window: int = 6
    stall_limit: int = 3
    max_replans: int = 1
    allowed_api_hosts: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.live_text_streaming:
            raise ValueError(
                "live_text_streaming is disabled because mutating commands must be buffered until validated"
            )
        if not self.api_base:
            self.api_base = os.environ.get("SKYDIVE_API_BASE", "http://127.0.0.1:8795/v1")
        self.api_key = resolve_api_key(self.api_base, self.api_key)
        ep_ok, ep_err = validate_api_endpoint(self.api_base, self.allowed_api_hosts)
        if not ep_ok:
            raise ValueError(ep_err)


class SkydiveAgent:
    def __init__(
        self,
        config: AgentConfig | None = None,
        exec_settings: ExecutorSettings | None = None,
        pacing: ClickPacing | None = None,
        runtime: SkydiveRuntime | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self._owns_runtime = runtime is None
        self._rt = runtime if runtime is not None else build_runtime(exec_settings=exec_settings, pacing=pacing)
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor

    async def start(self) -> dict[str, Any]:
        if not self._owns_runtime:
            await self._rt.sync_cursor()
            return {"ok": True, "shared_runtime": True}
        self._rt.acquire_owner(f"agent-{os.getpid()}-{id(self)}")
        try:
            info = await self.client.start()
            await self._rt.sync_cursor()
            return info
        except BaseException:
            self._rt.release_owner()
            raise

    async def close(self) -> None:
        await self.executor.release_all()
        if self._owns_runtime:
            try:
                await self.client.close()
            finally:
                self._rt.release_owner()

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

    async def settle_after_action(self, prev_hash: str, first: FrameMeta | None = None) -> FrameMeta:
        """Capture immediately and only poll if the display is still unchanged."""
        deadline = monotonic_ms() + self.config.settle_max_ms
        frame = first or await self.capture_frame()
        while prev_hash and frame.frame_hash == prev_hash and monotonic_ms() < deadline:
            await asyncio.sleep(self.config.settle_poll_ms / 1000)
            frame = await self.capture_frame()
        return frame

    async def inspect(self, cmd: dict, frame: FrameMeta) -> tuple[FrameMeta, str]:
        crop = cmd.get("crop")
        if isinstance(crop, list) and len(crop) == 4 and all(type(v) in (int, float) for v in crop):
            x, y, w, h = crop
            if 0 <= x < x + w <= 1000 and 0 <= y < y + h <= 1000:
                sx, sy = frame.src_width / 1000, frame.src_height / 1000
                region = await self.client.capture_region(
                    self.fence.next_frame_id(), self.fence.generation,
                    int(x * sx), int(y * sy), max(1, int(w * sx)), max(1, int(h * sy)),
                    cursor_x=self.executor.cursor_x, cursor_y=self.executor.cursor_y,
                )
                return region, f"Native crop [x,y,w,h] {crop} in full-display 0..1000 coordinates."
        return await self.capture_frame(high_res=True), "Full resolution"

    def _build_turn_user_content(self, goal: str, frame: FrameMeta, turn: int, last_results: list[dict], ax_text: str, detail: str = "") -> list[dict]:
        win = self.client.hypr.active_window() if self.client.hypr.available else {}
        win_desc = f"{win.get('class', '?')} — {win.get('title', '?')}" if win else "unknown"
        b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")
        meta = (
            f"Goal: {goal}\n"
            f"Turn: {turn} | Display: {frame.src_width}x{frame.src_height} | "
            f"Cursor: ({self.executor.cursor_x},{self.executor.cursor_y}) | Active: {win_desc}"
        )
        if detail:
            meta += "\n" + detail
        if last_results:
            meta += "\nLast results: " + json.dumps(last_results[-6:], separators=(",", ":"))
        if ax_text:
            meta += "\nAX:\n" + ax_text[:2500]
        return [
            {"type": "text", "text": meta},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high" if detail else "low"}},
        ]

    async def _stream_turn(
        self,
        http: httpx.AsyncClient,
        turn: int,
        turn_msgs: list[dict[str, Any]],
        frame: FrameMeta,
        ax_text: str,
        on_event: Any,
    ) -> dict[str, Any]:
        # Always buffer mutating commands until complete and validated; never dispatch raw deltas.
        parser = StreamingCommandParser(enable_live_text_deltas=False)
        assistant_raw: list[str] = []
        turn_results: list[dict[str, Any]] = []
        pending: asyncio.Task | None = None
        inspect_cmd = None
        stop_now = False
        interrupted = False
        failed_status = ""
        failed_reason = ""
        failed_cmd_type = ""
        failed_irreversible = False
        finished_reason = ""
        verified_any = False
        first_tok_recorded = False
        first_action = True
        t_send = monotonic_ms()

        payload = {
            "model": self.config.model,
            "messages": turn_msgs,
            "stream": True,
            "temperature": 0.1,
            "max_tokens": 512,
        }
        headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}

        try:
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
                    if stop_now or inspect_cmd is not None:
                        continue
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

                    updates = parser.feed(delta_txt)
                    for index, upd in enumerate(updates):
                        if upd.op == "begin":
                            if on_event:
                                on_event({"turn": turn, "event": "command_begin", "command_id": upd.command_id})
                            continue
                        if upd.op == "cancelled":
                            if on_event:
                                on_event({"turn": turn, "event": "command_cancelled", "command_id": upd.command_id})
                            continue
                        if upd.op != "ready":
                            continue
                        # Drain native IPC before another action; cancelling a half-read JPEG corrupts framing.
                        if pending is not None:
                            await pending
                            pending = None
                        if not upd.command:
                            continue
                        cmd = upd.command
                        if on_event:
                            on_event(redact_for_log({"turn": turn, "cmd": cmd}))
                        ctype = str(cmd.get("type", "")).lower()
                        valid_cmd, val_err = validate_action(cmd)
                        if not valid_cmd:
                            turn_results.append({"ok": False, "status": "failed", "type": ctype, "error": val_err})
                            failed_status = "failed"
                            failed_reason = val_err
                            stop_now = True
                            break
                        if ctype in ("finish", "stop"):
                            finished_reason = str(cmd.get("reason", "finished"))
                            stop_now = True
                            break
                        if ctype == "inspect":
                            inspect_cmd = cmd
                            turn_results.append({"ok": True, "type": "inspect"})
                            break
                        if "element_id" in cmd and not ax_text:
                            turn_results.append({"ok": False, "status": "blocked", "error": "Request fresh AX data first"})
                            failed_status = "blocked"
                            failed_reason = "missing_ax_snapshot"
                            break
                        if first_action:
                            self.timing.record("sendToFirstAction", monotonic_ms() - t_send)
                            first_action = False
                        try:
                            res = await self.executor.execute(
                                cmd, frame_gen=frame.generation, frame_epoch_ms=frame.capture_epoch_ms,
                            )
                        except UserInputConflict as e:
                            interrupted = stop_now = True
                            finished_reason = f"interrupted: {e}"
                            break
                        if upd.op == "ready":
                            turn_results.append(res)
                            if not res.get("ok"):
                                failed_status = str(
                                    res.get("status")
                                    or ("blocked" if res.get("skipped") or res.get("cancelled") else "failed")
                                )
                                failed_reason = str(
                                    res.get("error") or res.get("skipped") or res.get("cancelled") or "action_failed"
                                )
                                failed_cmd_type = ctype
                                failed_irreversible = bool(
                                    cmd.get("irreversible")
                                    or ctype in ("launch",)
                                    or (ctype in ("press", "key") and str(cmd.get("key", "")).lower() in ("enter", "return"))
                                    or "policy_denied" in failed_reason
                                )
                                stop_now = True
                                break
                            if res.get("status") == "verified":
                                verified_any = True
                            if (index == len(updates) - 1 and turn < self.config.max_turns
                                    and ctype not in ("wait", "sleep", "vfs")):
                                pending = asyncio.create_task(self.capture_frame())
        except BaseException:
            if pending is not None:
                await pending
            raise

        return {
            "raw": "".join(assistant_raw),
            "results": turn_results,
            "pending": pending,
            "inspect_cmd": inspect_cmd,
            "stop_now": stop_now,
            "interrupted": interrupted,
            "failed_status": failed_status,
            "failed_reason": failed_reason,
            "failed_cmd_type": failed_cmd_type,
            "failed_irreversible": failed_irreversible,
            "verified_any": verified_any,
            "finished_reason": finished_reason,
        }

    async def run(self, goal: str, on_event: Any = None) -> dict[str, Any]:
        await self.start()
        prompt = SYSTEM_PROMPT
        if not self.config.allow_ax_inspect:
            prompt = "\n".join(line for line in prompt.splitlines() if '"ax":true' not in line)
        history: list[dict[str, Any]] = [{"role": "system", "content": prompt}]
        last_results: list[dict[str, Any]] = []
        finished_reason = ""
        interrupted = False
        failed_status = ""
        failed_reason = ""
        verified_any = False
        replan_count = 0
        attempts = 0
        repeated_unchanged = 0
        prev_sig: tuple[str, int] | None = None
        last_checked_state: dict[str, Any] = {}
        pending: asyncio.Task | None = None
        detail = ""
        request_ax = False
        try:
            frame = await self.capture_frame()
            async with httpx.AsyncClient(timeout=60.0) as http:
                for turn in range(1, self.config.max_turns + 1):
                    attempts = turn
                    ax_text = ""
                    if self.config.include_ax or request_ax:
                        ax_snap = self.ax.snapshot_atspi(disable_diff=(turn == 1 or request_ax))
                        ax_text = ax_snap.get("text", "")
                    request_ax = False
                    last_checked_state = {
                        "turn": turn,
                        "frame_id": frame.frame_id,
                        "frame_hash": frame.frame_hash,
                        "generation": frame.generation,
                        "ax_revision": getattr(self.ax, "revision", 0),
                    }
                    user_content = self._build_turn_user_content(goal, frame, turn, last_results, ax_text, detail)
                    start = max(1, len(history) - self.config.history_window * 2)
                    turn_msgs = [history[0], *history[start:], {"role": "user", "content": user_content}]

                    outcome = await self._stream_turn(http, turn, turn_msgs, frame, ax_text, on_event)
                    pending = outcome["pending"]
                    inspect_cmd = outcome["inspect_cmd"]
                    stop_now = outcome["stop_now"]
                    interrupted = outcome["interrupted"]
                    finished_reason = outcome["finished_reason"]
                    failed_status = outcome["failed_status"]
                    failed_reason = outcome["failed_reason"]
                    if outcome["verified_any"]:
                        verified_any = True

                    # Keep history text-only instead of retaining old base64 screenshots.
                    history.append({"role": "user", "content": f"[Turn {turn} frame {frame.frame_id}]"})
                    history.append({"role": "assistant", "content": outcome["raw"]})
                    last_results = outcome["results"]

                    # Allow at most one automatic replan on a recoverable, non-irreversible failure.
                    recoverable_fail = (
                        bool(failed_status)
                        and not interrupted
                        and not outcome.get("failed_irreversible", False)
                        and (
                            failed_status in ("absent", "unverified")
                            or "stale" in failed_reason
                            or "focus" in failed_reason
                            or "timed_out" in failed_status
                        )
                    )
                    if recoverable_fail and replan_count < self.config.max_replans and turn < self.config.max_turns:
                        replan_count += 1
                        failed_status = ""
                        failed_reason = ""
                        stop_now = False

                    if stop_now or turn == self.config.max_turns:
                        break

                    if inspect_cmd is not None:
                        request_ax = self.config.allow_ax_inspect and bool(inspect_cmd.get("ax"))
                        frame, detail = await self.inspect(inspect_cmd, frame)
                    else:
                        first = await pending if pending is not None else None
                        pending = None
                        if first and (monotonic_ms() - first.capture_mono_ms > 40
                                      or first.generation != self.fence.generation):
                            first = None
                        baseline = frame.frame_hash if not detail and first else ""
                        frame = await self.settle_after_action(baseline, first)
                        detail = ""

                    sig = (frame.frame_hash, getattr(self.ax, "revision", 0))
                    if sig == prev_sig and not outcome["verified_any"] and inspect_cmd is None:
                        repeated_unchanged += 1
                    else:
                        repeated_unchanged = 0
                    prev_sig = sig
                    if self.config.stall_limit > 0 and repeated_unchanged >= self.config.stall_limit:
                        failed_status = "blocked"
                        failed_reason = "stalled_unchanged_state"
                        break

            if interrupted:
                status = "interrupted"
                ok = False
                finished = False
                reason = finished_reason or "interrupted"
            elif failed_status:
                status = failed_status
                ok = False
                finished = False
                reason = failed_reason or failed_status
            elif finished_reason:
                if verified_any:
                    status = "verified"
                    ok = True
                    finished = True
                elif self.config.require_verified:
                    status = "unverified"
                    ok = False
                    finished = False
                else:
                    status = "executed_unverified"
                    ok = True
                    finished = True
                reason = finished_reason
            else:
                status = "timed_out"
                ok = False
                finished = False
                reason = "max_turns_reached"

            return {
                "contract_version": CONTRACT_VERSION,
                "ok": ok,
                "finished": finished,
                "verified": status == "verified",
                "status": status,
                "reason": reason,
                "blocker": "" if ok else reason,
                "attempts": attempts,
                "replan_count": replan_count,
                "last_checked_state": last_checked_state,
                "last_results": last_results,
                "timing": self.timing.summary(),
                "vfs_files": self.vfs.list(),
            }
        finally:
            try:
                if pending is not None:
                    await pending
            finally:
                await self.close()
