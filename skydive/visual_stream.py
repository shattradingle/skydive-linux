"""Non-blocking visual event ring buffer for capturing transient UI changes during LLM latency.

Runs continuously in the background while a planner LLM is thinking, detects visual change
spikes (flash reveals, transient overlays, brief animations), and builds a compact labeled
timeline contact-strip JPEG ONLY when transient states occurred that are no longer visible
in the current screenshot (zero overhead on static screens).
"""
from __future__ import annotations

import asyncio
import contextlib
import io
from collections import deque
from dataclasses import dataclass
from typing import Any

from .timing import monotonic_ms

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]


@dataclass
class VisualKeyframe:
    """Single timestamped transient frame captured by VisualEventStream."""

    mono_ms: float
    jpeg_bytes: bytes
    change_score: float
    frame_hash: str = ""
    gray_thumb: Any = None
    tag: str = ""


def decode_gray_thumb(jpeg: bytes, size: tuple[int, int] = (160, 90)) -> Any:
    """Decode JPEG bytes into a tiny grayscale uint8 NumPy thumbnail for sub-ms diffing."""
    if not jpeg or np is None or Image is None:
        return None
    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            g = im.convert("L").resize(size, Image.Resampling.BILINEAR)
            return np.asarray(g, dtype=np.uint8)
    except Exception:
        return None


def frame_change_score(thumb_a: Any, thumb_b: Any) -> float:
    """Compute a normalized [0.0, 1.0] visual change score sensitive to localized flash regions."""
    if thumb_a is None or thumb_b is None or np is None:
        return 0.0
    if thumb_a.shape != thumb_b.shape:
        return 1.0
    diff = np.abs(thumb_a.astype(np.int16) - thumb_b.astype(np.int16))
    mae = float(diff.mean()) / 255.0
    changed_frac = float(np.count_nonzero(diff > 22)) / float(diff.size)
    return min(1.0, 0.45 * mae + 0.55 * changed_frac)


def compose_keyframe_strip(
    keyframes: list[VisualKeyframe],
    *,
    now_mono_ms: float | None = None,
    max_frames: int = 6,
    tile_width: int = 440,
) -> bytes:
    """Compose up to `max_frames` transient keyframes into a crisp timestamped strip or 2-row grid JPEG."""
    if not keyframes or Image is None:
        return b""
    now_ms = monotonic_ms() if now_mono_ms is None else float(now_mono_ms)
    chosen = keyframes[-max(1, int(max_frames)) :]
    eff_tw = min(int(tile_width), 360) if len(chosen) > 3 else int(tile_width)
    tiles: list[Any] = []
    banner_h = 22
    for idx, kf in enumerate(chosen, start=1):
        try:
            with Image.open(io.BytesIO(kf.jpeg_bytes)) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if w <= 0 or h <= 0:
                    continue
                tw = max(160, eff_tw)
                th = max(90, int(round(h * (tw / float(w)))))
                resized = rgb.resize((tw, th), Image.Resampling.BILINEAR)
                tile = Image.new("RGB", (tw, th + banner_h), (14, 18, 24))
                tile.paste(resized, (0, banner_h))
                if ImageDraw is not None:
                    draw = ImageDraw.Draw(tile)
                    age_s = max(0.0, (now_ms - kf.mono_ms) / 1000.0)
                    tag_str = f" [{kf.tag}]" if kf.tag else ""
                    label = f"#{idx} T-{age_s:.1f}s{tag_str}"
                    bg = (48, 28, 8) if kf.tag else (12, 22, 32)
                    fg = (255, 210, 60) if kf.tag else (0, 245, 255)
                    draw.rectangle([(0, 0), (tw - 1, banner_h - 1)], fill=bg)
                    draw.text((8, 5), label, fill=fg)
                tiles.append(tile)
        except Exception:
            continue
    if not tiles:
        return b""
    gap = 4
    cols = 3 if len(tiles) > 3 else len(tiles)
    rows = (len(tiles) + cols - 1) // cols
    cell_w = max(t.size[0] for t in tiles)
    cell_h = max(t.size[1] for t in tiles)
    total_w = cols * cell_w + gap * (cols - 1)
    total_h = rows * cell_h + gap * (rows - 1)
    canvas = Image.new("RGB", (total_w, total_h), (0, 200, 220))
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas.paste(t, (c * (cell_w + gap), r * (cell_h + gap)))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=78)
    return buf.getvalue()


class VisualEventStream:
    """Async background capture stream recording transient UI changes while the planner is blocked."""

    def __init__(
        self,
        client: Any,
        *,
        overlay: Any = None,
        region: tuple[int, int, int, int] | None = None,
        target_fps: float = 6.0,
        change_threshold: float = 0.025,
        min_event_gap_ms: float = 450.0,
        maxlen: int = 24,
        scale: float = 0.5,
        quality: int = 65,
        mask_fn: Any = None,
    ) -> None:
        self.client = client
        self.overlay = overlay
        self.region = region
        self.target_fps = max(1.0, min(20.0, float(target_fps)))
        self.change_threshold = max(0.005, float(change_threshold))
        self.min_event_gap_ms = max(100.0, float(min_event_gap_ms))
        self.scale = float(scale)
        self.quality = int(quality)
        self.mask_fn = mask_fn
        self._keyframes: deque[VisualKeyframe] = deque(maxlen=max(4, int(maxlen)))
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._paused = False
        self._frame_seq = 500_000
        self._last_thumb: Any = None
        self._last_hash: str = ""
        self._last_saved_mono_ms: float = 0.0
        self.frames_sampled: int = 0
        self.events_recorded: int = 0

    @property
    def running(self) -> bool:
        return self._running

    def pause(self) -> None:
        """Pause background sampling (e.g., while FastActor owns the Wayland capture pipe)."""
        self._paused = True

    def resume(self) -> None:
        """Resume background sampling (e.g., while planner LLM is thinking)."""
        self._paused = False

    def note_reference_frame(self, jpeg: bytes, *, mono_ms: float | None = None, frame_hash: str = "") -> None:
        """Set the baseline frame from the latest planner turn so only subsequent changes trigger events."""
        thumb = decode_gray_thumb(jpeg)
        if thumb is not None:
            self._last_thumb = thumb
        if frame_hash:
            self._last_hash = frame_hash
        self._last_saved_mono_ms = monotonic_ms() if mono_ms is None else float(mono_ms)

    def push_frame(self, jpeg: bytes, *, mono_ms: float | None = None, frame_hash: str = "") -> bool:
        """Ingest one frame synchronously (used by the async loop and unit tests). Returns True if saved."""
        if not jpeg:
            return False
        now_ms = monotonic_ms() if mono_ms is None else float(mono_ms)
        self.frames_sampled += 1
        thumb = decode_gray_thumb(jpeg)
        if self._last_thumb is None:
            self._last_thumb = thumb
            self._last_hash = frame_hash
            return False

        if thumb is not None:
            score = frame_change_score(self._last_thumb, thumb)
        else:
            score = 1.0 if (frame_hash and self._last_hash and frame_hash != self._last_hash) else 0.0

        self._last_thumb = thumb if thumb is not None else self._last_thumb
        if frame_hash:
            self._last_hash = frame_hash

        if score >= self.change_threshold and (now_ms - self._last_saved_mono_ms) >= self.min_event_gap_ms:
            self._keyframes.append(
                VisualKeyframe(
                    mono_ms=now_ms,
                    jpeg_bytes=jpeg,
                    change_score=score,
                    frame_hash=frame_hash,
                    gray_thumb=thumb,
                )
            )
            self._last_saved_mono_ms = now_ms
            self.events_recorded += 1
            return True
        return False

    def pop_transient_keyframes(
        self,
        current_jpeg: bytes,
        *,
        max_frames: int = 3,
        min_diff_from_current: float = 0.022,
        dedupe_diff: float = 0.018,
        pinned_mono_ms: list[float] | None = None,
        pin_tag: str = "VOICE ONSET",
    ) -> list[VisualKeyframe]:
        """Drain buffered keyframes and return transient frames materially different from `current_jpeg`.

        When `pinned_mono_ms` timestamps (e.g. speech onsets) are supplied, the keyframe visible at or
        nearest each timestamp is preserved and tagged even under frame-budget pruning.
        """
        raw = list(self._keyframes)
        self._keyframes.clear()
        if not raw:
            return []
        cur_thumb = decode_gray_thumb(current_jpeg)
        distinct: list[VisualKeyframe] = []
        for kf in raw:
            if cur_thumb is not None and kf.gray_thumb is not None:
                if frame_change_score(kf.gray_thumb, cur_thumb) < min_diff_from_current:
                    continue
                if distinct and distinct[-1].gray_thumb is not None:
                    if frame_change_score(distinct[-1].gray_thumb, kf.gray_thumb) < dedupe_diff:
                        # Keep the stronger change peak
                        if kf.change_score > distinct[-1].change_score:
                            distinct[-1] = kf
                        continue
            distinct.append(kf)

        pinned_indices: set[int] = set()
        if pinned_mono_ms and distinct:
            for ts_ms in pinned_mono_ms:
                # Prefer the latest keyframe at or before onset (+150ms jitter), else nearest overall
                before = [i for i, kf in enumerate(distinct) if kf.mono_ms <= ts_ms + 150.0]
                if before:
                    best_i = max(before, key=lambda i: distinct[i].mono_ms)
                else:
                    best_i = min(range(len(distinct)), key=lambda i: abs(distinct[i].mono_ms - ts_ms))
                if abs(distinct[best_i].mono_ms - ts_ms) <= 4500.0:
                    distinct[best_i].tag = pin_tag
                    pinned_indices.add(best_i)

        limit = max(1, int(max_frames))
        if len(distinct) <= limit:
            return distinct
        # Keep pinned frames first, then fill remaining slots by highest novelty in chronological order
        keep = set(sorted(pinned_indices)[-limit:])
        remaining = limit - len(keep)
        if remaining > 0:
            others = [i for i in range(len(distinct)) if i not in keep]
            ranked = sorted(others, key=lambda i: distinct[i].change_score, reverse=True)[:remaining]
            keep.update(ranked)
        return [distinct[i] for i in sorted(keep)]

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._paused = False
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            task = self._task
            self._task = None
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
            except (TimeoutError, asyncio.CancelledError, Exception):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _loop(self) -> None:
        period = 1.0 / self.target_fps
        while self._running:
            if self._paused:
                await asyncio.sleep(0.04)
                continue
            t0 = monotonic_ms()
            try:
                self._frame_seq += 1
                if self.region is not None:
                    rx, ry, rw, rh = self.region
                    frame = await self.client.capture_region(
                        self._frame_seq, 1, rx, ry, rw, rh, quality=self.quality
                    )
                else:
                    frame = await self.client.capture(
                        self._frame_seq,
                        1,
                        scale=self.scale,
                        quality=self.quality,
                        overlay_cursor=False,
                    )
                if not self._paused:
                    jpeg = getattr(frame, "jpeg_bytes", b"")
                    self.push_frame(
                        self.mask_fn(jpeg, self.region) if self.mask_fn else jpeg,
                        mono_ms=monotonic_ms(),
                        frame_hash=str(getattr(frame, "frame_hash", "") or ""),
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(0.1)
            elapsed_s = (monotonic_ms() - t0) / 1000.0
            sleep_s = period - elapsed_s
            if sleep_s > 0.002:
                await asyncio.sleep(sleep_s)
