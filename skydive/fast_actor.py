"""Split-brain Fast Actor: executes multi-step chunks locally via KV-cached VLM + settle + safety + overlay."""
from __future__ import annotations

import asyncio
import contextlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .fast_ocr import FastOCR, get_fast_ocr
from .pointing import PointingResult, locate_targets_kv_cached
from .safety_guard import ActionSafetyGuard, SafetyVerdict
from .settle import SettleResult, wait_for_settle
from .timing import monotonic_ms


def default_abort_file() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/skydive-run-{os.getuid()}")) / "skydive-abort"


@dataclass
class ActorStep:
    """Single declarative action inside a Fast Actor micro-plan chunk."""

    kind: str  # "click" | "click_many" | "type_text" | "key" | "wait_settle" | "annotate"
    target: str = ""
    targets: list[str] = field(default_factory=list)
    text: str = ""
    key_code: int = 0
    region: tuple[int, int, int, int] | None = None  # optional (rx, ry, rw, rh) crop
    card_rect: tuple[int, int, int, int] | None = None
    click_delay_ms: float = 18.0
    wait_after: bool = False


@dataclass
class StepOutcome:
    index: int
    kind: str
    status: str  # "ok" | "blocked_safety" | "aborted" | "steered" | "not_found" | "error"
    elapsed_ms: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActorRunResult:
    ok: bool
    status: str  # "completed" | "blocked_safety" | "aborted" | "steered" | "escalate_planner"
    steps: list[StepOutcome] = field(default_factory=list)
    total_ms: float = 0.0
    steering_message: str = ""
    clicks_executed: int = 0
    fast_ocr_hits: int = 0
    vlm_calls: int = 0
    kv_cache_hits: int = 0


class FastActor:
    """Executes multi-step micro-plans locally without bouncing back to a slow planner per click.

    Combines:
    - Self-masked Wayland capture (hides overlay during CAP so VLM never sees its own annotations)
    - KV-cached multi-target RX 6600 VLM grounding (`~710 ms` first click -> `~205 ms` subsequent clicks)
    - Real-time ActionSafetyGuard Review Pause before destructive clicks
    - CAP_DIFF settle-triggered waits (no blind sleep calls)
    - Instant abort (via `abort()` or `$XDG_RUNTIME_DIR/skydive-abort` hotkey file) and mid-flight `steer()`
    """

    def __init__(
        self,
        client: Any,
        *,
        overlay: Any = None,
        safety: ActionSafetyGuard | None = None,
        pointing_url: str | None = None,
        pointing_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        fast_ocr: FastOCR | None = None,
        use_fast_ocr: bool = True,
        abort_file: Path | None = None,
        display_size: tuple[int, int] | None = None,
    ) -> None:
        self.client = client
        self.overlay = overlay
        self.safety = safety or ActionSafetyGuard(review_mode="block")
        self.pointing_url = pointing_url
        self.pointing_model = pointing_model
        self._http_client = http_client
        self._use_fast_ocr = use_fast_ocr
        self._fast_ocr = fast_ocr
        self.abort_file = abort_file or default_abort_file()
        self.display_size = display_size or (
            int(getattr(client, "width", 1920) or 1920),
            int(getattr(client, "height", 1080) or 1080),
        )
        self._abort_event = asyncio.Event()
        self._steering_queue: asyncio.Queue[str] = asyncio.Queue()
        self._frame_seq = 1
        self._last_hash = ""

    def _next_frame_id(self) -> int:
        fid = self._frame_seq
        self._frame_seq += 1
        return fid

    def abort(self) -> None:
        """Immediately abort the running micro-plan."""
        self._abort_event.set()

    def steer(self, message: str) -> None:
        """Inject a live mid-task steering instruction (redirects loop cleanly between steps)."""
        msg = str(message).strip()
        if msg:
            self._steering_queue.put_nowait(msg)

    def _check_external_abort(self) -> bool:
        if self._abort_event.is_set():
            return True
        if self.abort_file and self.abort_file.exists():
            self._abort_event.set()
            with contextlib.suppress(OSError):
                self.abort_file.unlink()
            return True
        return False

    def _pop_steering(self) -> str:
        try:
            return self._steering_queue.get_nowait()
        except asyncio.QueueEmpty:
            return ""

    async def _capture_masked(
        self,
        *,
        region: tuple[int, int, int, int] | None = None,
        quality: int = 80,
    ) -> bytes:
        """Capture frame while guaranteeing overlay is self-masked (`HIDE` -> `CAP` -> `SHOW`)."""
        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
        async with ctx:
            if region is not None:
                rx, ry, rw, rh = region
                frame = await self.client.capture_region(
                    self._next_frame_id(), 1, rx, ry, rw, rh, quality=quality
                )
            else:
                frame = await self.client.capture(
                    self._next_frame_id(), 1, scale=0.6667, quality=quality, overlay_cursor=False
                )
            self._last_hash = getattr(frame, "frame_hash", "") or self._last_hash
            return frame.jpeg_bytes

    def _norm_to_screen(
        self,
        pt: tuple[float, float],
        region: tuple[int, int, int, int] | None,
    ) -> tuple[int, int]:
        if region is not None:
            rx, ry, rw, rh = region
            sx = int(round(rx + (pt[0] / 1000.0) * rw))
            sy = int(round(ry + (pt[1] / 1000.0) * rh))
            return max(rx, min(rx + rw - 1, sx)), max(ry, min(ry + rh - 1, sy))
        dw, dh = self.display_size
        sx = int(round((pt[0] / 1000.0) * dw))
        sy = int(round((pt[1] / 1000.0) * dh))
        return max(0, min(dw - 1, sx)), max(0, min(dh - 1, sy))

    def _bbox_to_screen(
        self,
        bbox: tuple[float, float, float, float] | None,
        region: tuple[int, int, int, int] | None,
    ) -> tuple[float, float, float, float] | None:
        if bbox is None:
            return None
        x1, y1 = self._norm_to_screen((bbox[0], bbox[1]), region)
        x2, y2 = self._norm_to_screen((bbox[2], bbox[3]), region)
        return (float(x1), float(y1), float(x2), float(y2))

    async def _execute_click(
        self,
        label: str,
        res: PointingResult,
        region: tuple[int, int, int, int] | None,
        *,
        tag: str = "",
    ) -> tuple[bool, SafetyVerdict | None]:
        screen_box = self._bbox_to_screen(res.bbox, region)
        verdict = self.safety.inspect(target_label=label, action_type="click")
        allowed, final_v = await self.safety.gate(
            verdict,
            overlay=self.overlay,
            bbox=screen_box,
            abort_event=self._abort_event,
        )
        if not allowed:
            return False, final_v

        assert res.point is not None
        sx, sy = self._norm_to_screen(res.point, region)
        if self.overlay is not None:
            if screen_box is not None:
                await self.overlay.box(*screen_box, color="cyan", label=tag or label)
            await self.overlay.cursor(sx, sy)
        await self.client.move_abs(sx, sy)
        await asyncio.sleep(0.002)
        await self.client.button("left", True)
        await asyncio.sleep(0.002)
        await self.client.button("left", False)
        return True, None

    async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
        """Execute a multi-step chunk locally; returns early on abort, steer, safety block, or miss."""
        self._abort_event.clear()
        t_start = monotonic_ms()
        outcomes: list[StepOutcome] = []
        clicks = 0
        ocr_hits = 0
        vlm_calls = 0
        kv_hits = 0

        own_http = self._http_client is None
        http = self._http_client or httpx.AsyncClient(trust_env=False, timeout=30.0)
        try:
            for idx, step in enumerate(steps):
                if self._check_external_abort():
                    if self.overlay is not None:
                        await self.overlay.status("paused", "Aborted by user override")
                    return ActorRunResult(
                        ok=False, status="aborted", steps=outcomes,
                        total_ms=round(monotonic_ms() - t_start, 2),
                        clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                    )

                steer_msg = self._pop_steering()
                if steer_msg:
                    if self.overlay is not None:
                        await self.overlay.status("paused", f"Steering: {steer_msg}")
                    return ActorRunResult(
                        ok=True, status="steered", steps=outcomes,
                        total_ms=round(monotonic_ms() - t_start, 2),
                        steering_message=steer_msg,
                        clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                    )

                t_step = monotonic_ms()
                if step.kind in ("click", "click_many"):
                    labels = step.targets if step.kind == "click_many" else [step.target]
                    if self.overlay is not None:
                        desc = f"Burst {len(labels)} clicks" if len(labels) > 1 else f"Click: {labels[0]}"
                        await self.overlay.status("working", desc)

                    jpeg = await self._capture_masked(region=step.region)
                    # Tier 1 (18-38 ms whole-screen): in-process libtesseract.so.5 OCR index
                    results: list[PointingResult | None] = [None] * len(labels)
                    if self._use_fast_ocr:
                        ocr_inst = self._fast_ocr if self._fast_ocr is not None else get_fast_ocr()
                        if ocr_inst.available:
                            results = ocr_inst.locate_targets(jpeg, labels)
                            ocr_hits += sum(1 for r in results if r is not None)

                    # Tier 2 (RX 6600 KV-cached VLM): ONLY for targets OCR couldn't resolve (icons/graphics)
                    missing_indices = [i for i, r in enumerate(results) if r is None]
                    if missing_indices:
                        missing_labels = [labels[i] for i in missing_indices]
                        vlm_res = await locate_targets_kv_cached(
                            jpeg,
                            missing_labels,
                            url=self.pointing_url,
                            model=self.pointing_model,
                            client=http,
                        )
                        vlm_calls += len(missing_labels)
                        if len(missing_labels) > 1:
                            kv_hits += len(missing_labels) - 1
                        for i_orig, r_vlm in zip(missing_indices, vlm_res, strict=True):
                            results[i_orig] = r_vlm

                    for lbl, res in zip(labels, results, strict=True):
                        if self._check_external_abort():
                            return ActorRunResult(
                                ok=False, status="aborted", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            )
                        if res is None or res.status != "found" or res.point is None:
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="not_found",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={"target": lbl, "reason": res.reason if res else "not_found"},
                            ))
                            return ActorRunResult(
                                ok=False, status="escalate_planner", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            )
                        ok_click, blocked_v = await self._execute_click(lbl, res, step.region)
                        if not ok_click:
                            outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="blocked_safety",
                                elapsed_ms=round(monotonic_ms() - t_step, 2),
                                detail={
                                    "target": lbl,
                                    "matched_term": blocked_v.matched_term if blocked_v else "",
                                    "reason": blocked_v.reason if blocked_v else "blocked",
                                },
                            ))
                            return ActorRunResult(
                                ok=False, status="blocked_safety", steps=outcomes,
                                total_ms=round(monotonic_ms() - t_start, 2),
                                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                            )
                        clicks += 1
                        if len(labels) > 1 and step.click_delay_ms > 0:
                            await asyncio.sleep(step.click_delay_ms / 1000.0)

                    if step.wait_after:
                        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                        async with ctx:
                            await wait_for_settle(
                                self.client,
                                frame_id_fn=self._next_frame_id,
                                prev_hash=self._last_hash,
                                require_change=False,
                                stable_frames=2,
                                settle_timeout_ms=600.0,
                            )

                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"targets": labels, "clicks": len(labels)},
                    ))

                elif step.kind == "wait_settle":
                    if self.overlay is not None:
                        await self.overlay.status("working", "Waiting for UI settle (CAP_DIFF)")
                    ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                    async with ctx:
                        sr: SettleResult = await wait_for_settle(
                            self.client,
                            frame_id_fn=self._next_frame_id,
                            prev_hash=self._last_hash,
                        )
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"settled": sr.settled, "polls": sr.polls, "diff_bytes": sr.diff_bytes_last},
                    ))

                elif step.kind == "annotate":
                    if self.overlay is not None and step.card_rect is not None:
                        await self.overlay.card(*step.card_rect, step.text)
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"text": step.text},
                    ))

                elif step.kind == "key":
                    verdict = self.safety.inspect(target_label=step.target, action_type="key")
                    allowed, final_v = await self.safety.gate(verdict, overlay=self.overlay, abort_event=self._abort_event)
                    if not allowed:
                        outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="blocked_safety",
                            elapsed_ms=round(monotonic_ms() - t_step, 2),
                            detail={"reason": final_v.reason},
                        ))
                        return ActorRunResult(
                            ok=False, status="blocked_safety", steps=outcomes,
                            total_ms=round(monotonic_ms() - t_start, 2),
                            clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
                        )
                    await self.client.key(step.key_code, True)
                    await asyncio.sleep(0.002)
                    await self.client.key(step.key_code, False)
                    outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - t_step, 2),
                        detail={"key_code": step.key_code},
                    ))

            if self.overlay is not None:
                await self.overlay.status("done", f"Completed {len(steps)} steps ({clicks} clicks)")
            return ActorRunResult(
                ok=True, status="completed", steps=outcomes,
                total_ms=round(monotonic_ms() - t_start, 2),
                clicks_executed=clicks, fast_ocr_hits=ocr_hits, vlm_calls=vlm_calls, kv_cache_hits=kv_hits,
            )
        finally:
            if own_http:
                await http.aclose()
