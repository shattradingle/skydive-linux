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
    max_frames: int = 3,
    tile_width: int = 480,
) -> bytes:
    """Compose up to `max_frames` transient keyframes into a crisp timestamped horizontal strip JPEG."""
    if not keyframes or Image is None:
        return b""
    now_ms = monotonic_ms() if now_mono_ms is None else float(now_mono_ms)
    chosen = keyframes[-max(1, int(max_frames)) :]
    tiles: list[Any] = []
    banner_h = 22
    for kf in chosen:
        try:
            with Image.open(io.BytesIO(kf.jpeg_bytes)) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if w <= 0 or h <= 0:
                    continue
                tw = max(160, int(tile_width))
                th = max(90, int(round(h * (tw / float(w)))))
                resized = rgb.resize((tw, th), Image.Resampling.BILINEAR)
                tile = Image.new("RGB", (tw, th + banner_h), (14, 18, 24))
                tile.paste(resized, (0, banner_h))
                if ImageDraw is not None:
                    draw = ImageDraw.Draw(tile)
                    age_s = max(0.0, (now_ms - kf.mono_ms) / 1000.0)
                    label = f"T-{age_s:.1f}s (transient delta {kf.change_score:.2f})"
                    draw.rectangle([(0, 0), (tw - 1, banner_h - 1)], fill=(12, 22, 32))
                    draw.text((8, 5), label, fill=(0, 245, 255))
                tiles.append(tile)
        except Exception:
            continue
    if not tiles:
        return b""
    gap = 4
    total_w = sum(t.size[0] for t in tiles) + gap * (len(tiles) - 1)
    max_h = max(t.size[1] for t in tiles)
    canvas = Image.new("RGB", (total_w, max_h), (0, 200, 220))
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.size[0] + gap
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
    ) -> list[VisualKeyframe]:
        """Drain buffered keyframes and return only transient frames materially different from `current_jpeg`."""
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

        limit = max(1, int(max_frames))
        if len(distinct) <= limit:
            return distinct
        # Keep the top-`limit` highest-novelty frames in chronological order
        ranked = sorted(range(len(distinct)), key=lambda i: distinct[i].change_score, reverse=True)[:limit]
        return [distinct[i] for i in sorted(ranked)]

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._paused = False
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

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
