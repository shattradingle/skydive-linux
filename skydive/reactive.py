"""Bounded, cancellable screen/audio actions executed between planner turns."""
from __future__ import annotations

import asyncio
import contextlib
import io
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .keymap import MODIFIER_NAMES, parse_key_spec
from .speech_control import addressed_stop

KINDS = frozenset({
    "draw_path",
    "draw_paths",
    "hold_and_track",
    "watch_trigger",
    "watch_cue_bars",
    "rhythm_lanes",
    "hold_key",
    "speech_loop",
    "select_by_speech",
    "audio_trigger",
    "servo_target",
})


@dataclass
class Reaction:
    status: str = "ok"
    metrics: dict[str, Any] = field(default_factory=dict)
    clicks: int = 0
    review: dict[str, Any] | None = None
    takeover: dict[str, Any] | None = None
    steering: str = ""


def _coords(value: Any, count: int) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError("invalid coordinate count")
    values = tuple(float(v) for v in value)
    if not all(0 <= v <= 1000 for v in values):
        raise ValueError("coordinates must be in 0..1000")
    return values


def _box(value: Any) -> tuple[float, ...]:
    x, y, right, bottom = _coords(value, 4)
    if right <= x or bottom <= y:
        raise ValueError("empty watch box")
    return x, y, right, bottom


def _normalize_key_specs(raw: Any) -> list[str | list[str]]:
    """Normalize string/list/tuple trigger_keys into a list of key-chord specs accepted by parse_key_spec."""
    if not raw:
        return []
    if isinstance(raw, str):
        if raw == " ":
            return [" "]
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, (list, tuple)):
        parts: list[str] = []
        for p in raw:
            if p is None:
                continue
            sp = str(p)
            if sp == " ":
                parts.append(" ")
            elif sp.strip():
                parts.append(sp.strip())
        if not parts:
            return []
        # Treat ['ctrl', 's'] / ('shift', 'a') as a single chord when leading tokens are modifiers
        if len(parts) >= 2 and all(p.lower() in MODIFIER_NAMES for p in parts[:-1]):
            chord = ["space" if p == " " else p for p in parts]
            return [chord]
        return parts
    raise ValueError("invalid trigger_keys")


def _encode_rgb_jpeg(rgb: Any, quality: int = 85) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class VisualCue:
    """Edge-triggered ROI watcher. Rearm only after a quiet frame."""

    def __init__(
        self,
        box: Any,
        threshold: float = 0.06,
        color: Any = None,
        tolerance: int = 54,
        baseline_mode: str = "auto",
    ) -> None:
        self.box = _box(box)
        if not 0 < threshold <= 1:
            raise ValueError("invalid changed-pixel fraction")
        self.threshold = float(threshold)
        mode = str(baseline_mode or "auto").strip().lower()
        if mode not in ("auto", "diff", "color"):
            raise ValueError(f"invalid baseline_mode: {baseline_mode!r}")
        self.baseline_mode = mode
        self.color = _coords(color, 3) if color is not None else None
        if self.color and max(self.color) > 255:
            raise ValueError("invalid RGB")
        if self.baseline_mode == "color" and self.color is None:
            raise ValueError("color baseline_mode requires an RGB color")
        self.tolerance = max(1, min(120, int(tolerance)))
        self.prev = None
        self.baseline = None
        self.armed = True

    def update(self, rgb: Any) -> bool:
        import numpy as np

        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = self.box
        left, top = int(x1 * w / 1000), int(y1 * h / 1000)
        roi = rgb[top:math.ceil(y2 * h / 1000), left:math.ceil(x2 * w / 1000)]
        if not roi.size:
            return False
        if self.color is not None:
            roi_i = roi.astype(np.int16)
            active = np.all(np.abs(roi_i - np.asarray(self.color, dtype=np.int16)) <= self.tolerance, axis=2)
            fraction = np.count_nonzero(active) / active.size
            if fraction < self.threshold * 0.5:
                self.armed = True
        elif self.baseline_mode == "diff":
            roi_i = roi.astype(np.int16)
            prev, self.prev = self.prev, roi_i
            if prev is None or prev.shape != roi_i.shape:
                return False
            active = np.max(np.abs(roi_i - prev), axis=2) >= self.tolerance
            fraction = np.count_nonzero(active) / active.size
            if fraction < self.threshold * 0.5:
                self.armed = True
        else:
            # Auto-calibrated background baseline with slow EMA strictly while quiet/untriggered
            roi_f = roi.astype(np.float32)
            if self.baseline is None or self.baseline.shape != roi_f.shape:
                self.baseline = roi_f
                return False
            active = np.max(np.abs(roi_f - self.baseline), axis=2) >= self.tolerance
            fraction = np.count_nonzero(active) / active.size
            if fraction < self.threshold * 0.5:
                self.armed = True
                self.baseline = 0.98 * self.baseline + 0.02 * roi_f
        if fraction >= self.threshold and self.armed:
            self.armed = False
            return True
        return False


class ReactiveControl:
    """One action only. Every input still goes through the actor's safety policy."""

    def __init__(self, actor: Any, step: Any, region: Any, http: Any):
        self.actor = actor
        self.step = step
        self.region = region
        self.http = http
        self.source = actor.audio_source
        self.result = Reaction()
        self.start = time.monotonic()
        self.seq = 0
        raw_timeout_ms = float(step.track_timeout_ms)
        self.deadline = (
            self.start + max(0.01, min(360.0, raw_timeout_ms / 1000.0))
            if math.isfinite(raw_timeout_ms)
            else self.start
        )
        self._raw_unavailable = not callable(getattr(actor.client, "capture_raw", None))
        self._frame_shape: tuple[int, int] | None = None

    def interrupted(self) -> bool:
        if self.actor._check_external_abort():
            self.result.status = "aborted"
            return True
        event = self.actor.takeover.check()
        if event.detected:
            self.result.status = "user_takeover"
            self.result.takeover = {"reason": event.reason, "delta_px": event.delta_px}
            return True
        message = self.actor._pop_steering()
        if message:
            self.result.status, self.result.steering = "steered", message
            return True
        return False

    async def delay(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        abort_ev = getattr(self.actor, "_abort_event", None)
        while not self.interrupted():
            remaining = end - time.monotonic()
            if remaining <= 0:
                return True
            slice_s = min(remaining, 0.016)
            if isinstance(abort_ev, asyncio.Event):
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(abort_ev.wait(), timeout=slice_s)
            else:
                await asyncio.sleep(slice_s)
        return False

    async def run(self) -> Reaction:
        try:
            step = self.step
            if not math.isfinite(float(step.track_timeout_ms)):
                raise ValueError("track_timeout_ms must be finite")
            action = "drag" if step.kind in {"draw_path", "draw_paths", "hold_and_track"} else "key"
            texts = [
                step.target,
                str(getattr(step, "reacquire_label", "") or ""),
                str(step.keys),
                str(getattr(step, "trigger_keys", "")),
                step.stop_keys,
            ] + [str(v) for v in (getattr(step, "voice_targets", ()) or ())] + [str(c.get("keys", "")) for c in step.cues]
            for text in texts:
                if not text:
                    continue
                verdict = self.actor.safety.inspect(target_label=text, action_type=action)
                ok, final = await self.actor.safety.gate(
                    verdict, overlay=self.actor.overlay, abort_event=self.actor._abort_event,
                )
                if not ok:
                    return Reaction("blocked_safety", review=final.to_review_prompt())
            if not self.interrupted():
                await getattr(self, step.kind)()
        except (ValueError, TypeError, ImportError, IndexError, KeyError, AttributeError) as exc:
            self.result.status = "invalid"
            self.result.metrics["reason"] = str(exc)[:100]
        return self.result

    async def move(self, point: tuple[int, int]) -> None:
        self.actor.takeover.note_agent_move(*point)
        await self.actor.client.move_abs(*point)

    async def capture(self, *, scale: float | None = None) -> bytes:
        if scale is not None:
            return await self.actor._capture_masked(region=self.region, quality=78, scale=scale)
        return await self.actor._capture_masked(region=self.region, quality=78)

    def _encode_masked_jpeg(self, rgb: Any, quality: int = 85) -> bytes:
        jpeg = _encode_rgb_jpeg(rgb, quality=quality)
        mask_fn = getattr(self.actor, "_apply_privacy_mask", None)
        if callable(mask_fn):
            jpeg = mask_fn(jpeg, self.region)
        return jpeg

    def _needs_jpeg_for_target(self, label: str) -> bool:
        """Return True if resolving `label` or checking chrome-guard requires an encoded JPEG."""
        from .fast_actor import _resolve_xy_target

        low = str(label or "").strip().lower()
        hit = None
        if low == "@cursor":
            hit = self.actor._resolve_deictic_cursor(self.region)
        elif low.startswith("@xy:"):
            hit = _resolve_xy_target(label)
        if hit is None or hit.point is None:
            return True
        if (
            low.startswith("@xy:")
            and hit.point[1] <= 95.0
            and getattr(self.actor, "guard_session_chrome", False)
        ):
            return True
        return False

    async def capture_rgb(self) -> tuple[Any, float, bool]:
        """Capture uint8 RGB array via zero-copy capture_raw() when available, else fallback to JPEG capture()."""
        rgb, ts, used_raw, _ = await self._capture_rgb_opt_jpeg(need_jpeg=False)
        return rgb, ts, used_raw

    async def _capture_rgb_opt_jpeg(self, *, need_jpeg: bool) -> tuple[Any, float, bool, bytes]:
        import numpy as np
        from PIL import Image

        client = self.actor.client
        if not self._raw_unavailable:
            raw_fn = getattr(client, "capture_raw", None)
            if callable(raw_fn):
                ctx = self.actor.overlay.self_masked() if self.actor.overlay is not None else contextlib.nullcontext()
                try:
                    async with ctx:
                        raw = await raw_fn()
                    rgb = np.asarray(raw.rgb, dtype=np.uint8)
                    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.size == 0:
                        self._raw_unavailable = True
                    else:
                        if rgb.shape[2] > 3:
                            rgb = rgb[:, :, :3]
                        if self.region is not None:
                            rx, ry, rw, rh = self.region
                            dw, dh = self.actor.display_size
                            fh, fw = rgb.shape[:2]
                            x0 = max(0, min(fw - 1, int(round(rx * fw / max(1, dw)))))
                            y0 = max(0, min(fh - 1, int(round(ry * fh / max(1, dh)))))
                            x1 = max(x0 + 1, min(fw, int(round((rx + rw) * fw / max(1, dw)))))
                            y1 = max(y0 + 1, min(fh, int(round((ry + rh) * fh / max(1, dh)))))
                            rgb = rgb[y0:y1, x0:x1]
                        if self._frame_shape is None:
                            self._frame_shape = (rgb.shape[0], rgb.shape[1])
                        elif (rgb.shape[0], rgb.shape[1]) != self._frame_shape:
                            th, tw = self._frame_shape
                            rgb = np.asarray(
                                Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.BILINEAR),
                                dtype=np.uint8,
                            )
                        raw_mono = getattr(raw, "mono_ms", None)
                        ts = float(raw_mono) / 1000.0 if (raw_mono is not None and float(raw_mono) > 0.0) else time.monotonic()
                        jpeg = self._encode_masked_jpeg(rgb) if need_jpeg else b""
                        return rgb, ts, True, jpeg
                except Exception:
                    self._raw_unavailable = True

        jpeg = await self.capture(scale=1.0 if self._frame_shape is not None else None)
        ts = time.monotonic()
        with Image.open(io.BytesIO(jpeg)) as im:
            im_rgb = im.convert("RGB")
            if self._frame_shape is not None and (im_rgb.height, im_rgb.width) != self._frame_shape:
                th, tw = self._frame_shape
                im_rgb = im_rgb.resize((tw, th), Image.Resampling.BILINEAR)
            rgb = np.asarray(im_rgb, dtype=np.uint8)
        if self._frame_shape is None:
            self._frame_shape = (rgb.shape[0], rgb.shape[1])
        return rgb, ts, False, jpeg

    def _norm_to_screen_f(self, pt: tuple[float, float]) -> tuple[float, float]:
        if self.region is not None:
            rx, ry, rw, rh = self.region
            return rx + (pt[0] / 1000.0) * rw, ry + (pt[1] / 1000.0) * rh
        dw, dh = self.actor.display_size
        return (pt[0] / 1000.0) * dw, (pt[1] / 1000.0) * dh

    def _clamp_screen(self, x: float, y: float) -> tuple[int, int]:
        if self.region is not None:
            rx, ry, rw, rh = self.region
            return max(rx, min(rx + rw - 1, round(x))), max(ry, min(ry + rh - 1, round(y)))
        dw, dh = self.actor.display_size
        return max(0, min(dw - 1, round(x))), max(0, min(dh - 1, round(y)))

    async def _try_reacquire(
        self,
        tracker: Any,
        frame_rgb: Any,
        *,
        reacquire_label: str = "",
    ) -> tuple[tuple[float, float], float] | None:
        """Attempt fast coarse-to-fine full-frame template search, then optional FastOCR re-acquisition."""
        if hasattr(tracker, "_search_reacquire"):
            pos, score, gray, rgb = await asyncio.to_thread(
                tracker._search_reacquire, frame_rgb, min_score=0.62,
            )
            if pos is not None:
                pt = tracker.reset_position_px(pos[0], pos[1], gray=gray, rgb=rgb, score=score)
                return pt, score
            tracker._prev_gray = gray
        else:
            hit = tracker.reacquire(frame_rgb, min_score=0.62)
            if hit is not None:
                return hit
        label = str(reacquire_label or "").strip()
        if not label:
            return None
        from .fast_ocr import get_fast_ocr

        ocr_inst = self.actor._fast_ocr
        if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
            ocr_inst = get_fast_ocr()
        if ocr_inst is None or not getattr(ocr_inst, "available", False):
            return None
        try:
            raw_jpeg = await asyncio.to_thread(_encode_rgb_jpeg, frame_rgb)
            mask_fn = getattr(self.actor, "_apply_privacy_mask", None)
            jpeg = mask_fn(raw_jpeg, self.region) if callable(mask_fn) else raw_jpeg
            res_list = await asyncio.to_thread(ocr_inst.locate_targets, jpeg, [label])
        except Exception:
            return None
        res = res_list[0] if res_list else None
        if res is None or res.status != "found" or res.point is None:
            return None
        pt = tracker.reset_position_norm(*res.point, frame_or_jpeg=frame_rgb, score=1.0, refresh_template=True)
        return pt, 1.0

    async def target(self, jpeg: bytes, *, rgb: Any = None) -> Any:
        if not jpeg and rgb is not None and self._needs_jpeg_for_target(self.step.target):
            jpeg = self._encode_masked_jpeg(rgb)
        hits, ocr, vlm, kv = await self.actor._locate_batch(jpeg, [self.step.target], self.http, region=self.region)
        self.result.metrics.update(ocr=ocr, vlm=vlm, kv=kv)
        hit = hits[0]
        if not hit or hit.status != "found" or hit.point is None:
            self.result.status = "not_found"
            return None
        if (
            not jpeg
            and rgb is not None
            and hit.point[1] <= 95.0
            and getattr(self.actor, "guard_session_chrome", False)
        ):
            jpeg = self._encode_masked_jpeg(rgb)
        if self.actor._check_chrome_guard(self.step.target, hit, jpeg):
            self.result.status = "blocked_chrome"
            return None
        return hit

    async def draw_path(self) -> None:
        path = self.step.points
        if not 2 <= len(path) <= 512:
            raise ValueError("draw_path needs 2..512 points")
        points = [self.actor._norm_to_screen(_coords(p, 2), self.region) for p in path]
        lengths = [math.dist(a, b) for a, b in zip(points, points[1:], strict=False)]
        total = sum(lengths)
        if total <= 0:
            raise ValueError("empty stroke")
        duration = min(10, max(0.01, self.step.drag_duration_ms / 1000))
        await self.move(points[0])
        if self.interrupted():
            return
        client = self.actor.client
        try:
            await client.button("left", True)
            t = time.monotonic()
            travelled = 0.0
            moves = 0
            for idx, length in enumerate(lengths):
                x, y = points[idx]
                dx, dy = points[idx + 1][0] - x, points[idx + 1][1] - y
                count = max(1, math.ceil(duration * 120 * length / total))
                for i in range(1, count + 1):
                    f = i / count
                    due = t + duration * (travelled + length * f) / total
                    if not await self.delay(due - time.monotonic()):
                        return
                    await self.move((round(x + dx * f), round(y + dy * f)))
                    moves += 1
                travelled += length
            self.result.metrics.update(points=len(points), moves=moves, distance_px=round(total, 1))
        finally:
            await client.button("left", False)

    async def draw_paths(self) -> None:
        """Execute multiple freehand polylines back-to-back in a single turn."""
        raw_paths = list(getattr(self.step, "paths", ()) or ())
        if not raw_paths:
            if self.step.points:
                raw_paths = [self.step.points]
            else:
                raise ValueError("draw_paths needs at least one path")
        if len(raw_paths) > 16:
            raise ValueError("too many paths")
        orig_points = self.step.points
        drawn = 0
        try:
            for path in raw_paths:
                if self.interrupted():
                    break
                self.step.points = path
                await self.draw_path()
                drawn += 1
                if drawn < len(raw_paths):
                    if not await self.delay(0.03):
                        break
            self.result.metrics["strokes"] = drawn
        finally:
            self.step.points = orig_points

    async def rhythm_lanes(self) -> None:
        """High-FPS multi-lane visual arrival & key-highlight echo controller.

        Works on any falling-note / keyboard rhythm interface:
        - Auto-calibrates keyboard bounds (x0..x1, strike_y) from low-saturation key pixels inside
          optional `watch_box` (or the lower half of the screen).
        - Maps `keys` (comma-separated white/main lane keys) and optional `black_keys`
          (comma-separated `boundary_idx:key`, e.g. `1:w,2:e,4:t,5:y,6:u,8:o,9:p`).
        - Triggers keys at <20ms latency when falling bright/chromatic notes reach `strike_y`.
        - Records partner key highlights when keys glow without falling notes above them, and
          replays the recorded sequence whenever wide horizontal echo bars cross `strike_y`.
        """
        import numpy as np

        step = self.step
        raw_keys = step.keys if isinstance(step.keys, str) else ",".join(str(k) for k in (step.keys or []))
        white_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        if not white_keys:
            raise ValueError("rhythm_lanes requires comma-separated keys")
        for k in white_keys:
            if parse_key_spec(k)[1] is None:
                raise ValueError(f"invalid lane key: {k!r}")

        black_specs: list[tuple[int, str]] = []
        raw_bk = str(getattr(step, "black_keys", "") or "").strip()
        if raw_bk:
            for item in raw_bk.split(","):
                item = item.strip()
                if not item or ":" not in item:
                    continue
                idx_s, k_s = item.split(":", 1)
                b_idx = int(idx_s.strip())
                k_clean = k_s.strip()
                if parse_key_spec(k_clean)[1] is None:
                    raise ValueError(f"invalid black key: {k_clean!r}")
                black_specs.append((b_idx, k_clean))

        def _calibrate_lanes(rgb: Any) -> tuple[int, int, int, int, list[dict[str, Any]]] | None:
            arr = rgb.astype(np.float32)
            h, w = arr.shape[:2]
            if step.watch_box is not None:
                bx0, by0, bx1, by1 = _box(step.watch_box)
                x0 = int(round(bx0 * (w - 1) / 1000.0))
                x1 = int(round(bx1 * (w - 1) / 1000.0))
                y0 = int(round(by0 * (h - 1) / 1000.0))
                y1 = int(round(by1 * (h - 1) / 1000.0))
            else:
                sat = arr.max(axis=2) - arr.min(axis=2)
                lum = arr.mean(axis=2)
                y_s0, y_s1 = int(h * 0.76), int(h * 0.96)
                strip = (sat[y_s0:y_s1, :] < 55) & (lum[y_s0:y_s1, :] > 35)
                cols = np.nonzero(strip.mean(axis=0) > 0.45)[0]
                if cols.size < max(80, int(w * 0.2)):
                    return None
                x0, x1 = int(cols[0]), int(cols[-1])
                row_m = lum[:, x0:x1].mean(axis=1)
                ys0, ys1 = int(h * 0.58), int(h * 0.85)
                y0 = ys0 + int(np.argmax(np.diff(row_m[ys0:ys1])))
                y1 = min(h - 1, y0 + max(80, int(h * 0.23)))
            span_w = x1 - x0
            if span_w < len(white_keys) * 16 or y0 < 40:
                return None
            nw = len(white_keys)
            kw = span_w / float(nw)
            lanes: list[dict[str, Any]] = []
            for i, k in enumerate(white_keys):
                cx = x0 + (i + 0.5) * kw
                lanes.append({
                    "key": k,
                    "is_black": False,
                    "lx0": max(x0, int(cx - kw * 0.24)),
                    "lx1": min(x1, int(cx + kw * 0.24)),
                    "kx0": max(x0, int(cx - kw * 0.22)),
                    "kx1": min(x1, int(cx + kw * 0.22)),
                    "ky0": min(y1 - 4, y0 + int((y1 - y0) * 0.65)),
                    "ky1": min(y1, y0 + int((y1 - y0) * 0.90)),
                })
            for b_idx, k in black_specs:
                if 1 <= b_idx < nw:
                    cx = x0 + b_idx * kw
                    lanes.append({
                        "key": k,
                        "is_black": True,
                        "lx0": max(x0, int(cx - kw * 0.16)),
                        "lx1": min(x1, int(cx + kw * 0.16)),
                        "kx0": max(x0, int(cx - kw * 0.14)),
                        "kx1": min(x1, int(cx + kw * 0.14)),
                        "ky0": y0 + int((y1 - y0) * 0.15),
                        "ky1": y0 + int((y1 - y0) * 0.48),
                    })
            return x0, x1, y0, y1, lanes

        cal = None
        cal_rgb = None
        frames = hits = echoed = 0
        # Wait up to 12s for keyboard to appear (e.g. after countdown)
        cal_deadline = min(self.deadline, self.start + 12.0)
        while time.monotonic() < cal_deadline and not self.interrupted():
            rgb, _, _ = await self.capture_rgb()
            frames += 1
            cal = _calibrate_lanes(rgb)
            if cal is not None:
                cal_rgb = rgb
                break
            await asyncio.sleep(0.04)
        if cal is None or cal_rgb is None:
            self.result.status = "timeout"
            return

        x0, x1, strike_y, kb_y1, lanes = cal
        n_lanes = len(lanes)
        strip_y0 = max(0, strike_y - 22)
        strip_y1 = max(strip_y0 + 4, strike_y - 3)
        base_strip = cal_rgb[strip_y0:strip_y1, :, :].astype(np.float32)
        key_base: list[Any] = [
            cal_rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32) for ln in lanes
        ]
        lane_armed = [True] * n_lanes
        lane_last_fire = [0.0] * n_lanes
        key_lit_armed = [True] * n_lanes
        echo_armed = True
        echo_last_fire = 0.0
        echo_queue: deque[str] = deque(maxlen=64)
        last_key_record_s = 0.0
        min_gap_s = max(0.015, min(0.18, float(step.cooldown_ms or 75.0) / 1000.0))
        max_hits = max(1, min(1000, int(step.repeat or 500)))

        while time.monotonic() < self.deadline and not self.interrupted():
            rgb, _, _ = await self.capture_rgb()
            now = time.monotonic()
            frames += 1
            strip = rgb[strip_y0:strip_y1, :, :].astype(np.float32)
            if base_strip is None or base_strip.shape != strip.shape:
                base_strip = strip.copy()
                for i, ln in enumerate(lanes):
                    key_base[i] = rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32)
                await asyncio.sleep(0.002)
                continue

            diff = np.max(np.abs(strip - base_strip), axis=2)
            # Check for wide horizontal echo line spanning >= 60% of keyboard width
            full_band = diff[:, x0:x1] > 38.0
            row_coverage = float(np.max(full_band.mean(axis=1))) if full_band.size else 0.0
            if row_coverage >= 0.58:
                if echo_armed and echo_queue and (now - echo_last_fire) >= min_gap_s:
                    echo_armed = False
                    echo_last_fire = now
                    ek = echo_queue.popleft()
                    await self.actor._press_chord(ek, hold_ms=18.0)
                    hits += 1
                    echoed += 1
                    if hits >= max_hits:
                        break
                # Suppress per-lane falling triggers while the horizontal echo bar crosses
                await asyncio.sleep(0.002)
                continue
            elif row_coverage < 0.25:
                echo_armed = True

            # Check per-lane falling notes (prioritize black keys if centered on boundary)
            active_lanes: list[tuple[int, float]] = []
            for i, ln in enumerate(lanes):
                patch = diff[:, ln["lx0"]:ln["lx1"]]
                if not patch.size:
                    continue
                frac = float(np.mean(patch > 42.0))
                if frac < 0.12:
                    lane_armed[i] = True
                elif frac >= 0.34 and lane_armed[i] and (now - lane_last_fire[i]) >= min_gap_s:
                    active_lanes.append((i, frac))

            # If a black-key lane fired, suppress immediately adjacent white-key overlap on the same frame
            fired_black_centers = [
                (lanes[i]["lx0"] + lanes[i]["lx1"]) * 0.5 for i, _ in active_lanes if lanes[i]["is_black"]
            ]
            for i, _frac in active_lanes:
                ln = lanes[i]
                if not ln["is_black"] and fired_black_centers:
                    w_mid = (ln["lx0"] + ln["lx1"]) * 0.5
                    if any(abs(w_mid - bc) < (x1 - x0) / float(len(white_keys)) * 0.55 for bc in fired_black_centers):
                        continue
                lane_armed[i] = False
                lane_last_fire[i] = now
                await self.actor._press_chord(ln["key"], hold_ms=18.0)
                hits += 1
                if hits >= max_hits:
                    break
            if hits >= max_hits:
                break

            # Slowly adapt background baseline ONLY when no falling note is present in strip
            if row_coverage < 0.06:
                base_strip = 0.985 * base_strip + 0.015 * strip

            # Record partner key highlights (when no falling note fired recently in that lane)
            if not active_lanes and row_coverage < 0.10:
                for i, ln in enumerate(lanes):
                    if now - lane_last_fire[i] < 0.35:
                        continue
                    kp = rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32)
                    if not kp.size or key_base[i] is None or key_base[i].shape != kp.shape:
                        continue
                    kdiff = float(np.mean(np.abs(kp - key_base[i])))
                    # Strong chromatic/brightness highlight shift on key surface
                    if kdiff < 12.0:
                        key_lit_armed[i] = True
                        key_base[i] = 0.98 * key_base[i] + 0.02 * kp
                    elif kdiff >= 28.0 and key_lit_armed[i]:
                        key_lit_armed[i] = False
                        # Reset stale echo queue if a long pause (>3.5s) separated partner phrases
                        if echo_queue and last_key_record_s > 0.0 and (now - last_key_record_s) > 3.5:
                            echo_queue.clear()
                        echo_queue.append(ln["key"])
                        last_key_record_s = now

            await asyncio.sleep(0.002)

        self.result.metrics.update(frames=frames, fired=hits, echoed=echoed, lanes=n_lanes)
        if not hits and self.result.status == "ok":
            self.result.status = "timeout"

    async def watch_cue_bars(self) -> None:
        """60 FPS shrinking countdown cue-bar watcher with async fast-VLM action classification.

        Watches the upper cue-bar band for appearing/shrinking warm countdown bars (supports
        1 or 2 independent simultaneous bars). The instant a bar appears (~1.5-2.5s before
        completion), launches a non-blocking async classification call (`actor.classifier_fn`)
        on the current scene frame to pick the right key, then fires that key with <20ms
        precision the moment the bar reaches completion.
        """
        import numpy as np

        step = self.step
        clf = getattr(self.actor, "classifier_fn", None)
        if clf is None:
            raise ValueError("watch_cue_bars requires a planner classifier_fn")
        valid_keys = [k.strip() for k in (str(step.keys or "1,2,3,4,5")).split(",") if k.strip()]
        for k in valid_keys:
            if parse_key_spec(k)[1] is None:
                raise ValueError(f"invalid cue key: {k!r}")
        valid_set = set(valid_keys)
        wb = _box(step.watch_box) if step.watch_box is not None else (200.0, 120.0, 800.0, 320.0)
        goal_hint = str(getattr(self.actor, "_active_goal", "") or "").strip()
        clf_prompt = (
            f"Instructions:\n{goal_hint}\n\n"
            f"A countdown cue bar is currently active on screen. Look at the animated scene and visible "
            f"action buttons at the bottom. Which single key from {valid_keys} matches the action that is "
            f"preparing / about to happen right now (ignore distractors)? "
            f'Return ONLY JSON: {{"key": "<one of {valid_keys} or none>"}}'
        )
        max_hits = max(1, min(200, int(step.repeat or 60)))
        frames = hits = 0
        # Track up to 2 horizontal cue-bar clusters (left/center vs right, or single center)
        bars: dict[int, dict[str, Any]] = {}
        next_bar_id = 1
        pending_tasks: set[asyncio.Task[Any]] = set()

        async def _classify_bar(bar_obj: dict[str, Any], jpeg: bytes) -> None:
            try:
                ans = await clf(jpeg, clf_prompt)
                k = str((ans or {}).get("key") or "").strip().lower()
                if k in valid_set:
                    bar_obj["key"] = k
            except Exception:
                pass

        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                rgb, _, _ = await self.capture_rgb()
                now = time.monotonic()
                frames += 1
                h, w = rgb.shape[:2]
                x0 = int(round(wb[0] * (w - 1) / 1000.0))
                y0 = int(round(wb[1] * (h - 1) / 1000.0))
                x1 = int(round(wb[2] * (w - 1) / 1000.0))
                y1 = int(round(wb[3] * (h - 1) / 1000.0))
                band = rgb[y0:y1, x0:x1]
                if not band.size:
                    await asyncio.sleep(0.01)
                    continue
                # Detect bright warm/amber/yellow/cyan progress bar strokes (high chroma or bright warm bar)
                r_c = band[:, :, 0].astype(np.int16)
                g_c = band[:, :, 1].astype(np.int16)
                b_c = band[:, :, 2].astype(np.int16)
                warm = (r_c > 185) & (g_c > 145) & (b_c < 165) & ((r_c - b_c) > 45)
                # Find horizontal contiguous runs (1 or 2 separate cue pills)
                col_any = np.any(warm, axis=0)
                # Bridge small <=6px gaps inside one bar
                runs: list[tuple[int, int]] = []
                st = None
                gap = 0
                for ci, v in enumerate(col_any):
                    if v:
                        if st is None:
                            st = ci
                        gap = 0
                    elif st is not None:
                        gap += 1
                        if gap > 8:
                            end = ci - gap
                            if end - st >= 3:
                                runs.append((x0 + st, x0 + end))
                            st = None
                            gap = 0
                if st is not None:
                    end = len(col_any) - gap
                    if end - st >= 3:
                        runs.append((x0 + st, x0 + end))

                matched_ids: set[int] = set()
                for rx0, rx1 in runs:
                    rw = rx1 - rx0
                    # Match to existing bar by left anchor rx0 (bars shrink from right to left!) or overlap
                    best_id = None
                    best_dist = 90
                    for bid, bobj in bars.items():
                        if bid in matched_ids:
                            continue
                        dist = abs(rx0 - bobj["x0"])
                        if dist < best_dist:
                            best_dist = dist
                            best_id = bid
                    if best_id is not None:
                        matched_ids.add(best_id)
                        bobj = bars[best_id]
                        bobj["last_seen"] = now
                        bobj["width"] = rw
                        bobj["peak_w"] = max(bobj["peak_w"], rw)
                        bobj["misses"] = 0
                    elif rw >= 35:
                        # Brand-new countdown bar appeared! Launch async VLM classifier immediately.
                        bid = next_bar_id
                        next_bar_id += 1
                        bobj = {
                            "x0": rx0,
                            "width": rw,
                            "peak_w": rw,
                            "started": now,
                            "last_seen": now,
                            "misses": 0,
                            "key": None,
                        }
                        bars[bid] = bobj
                        matched_ids.add(bid)
                        jpeg = self._encode_masked_jpeg(rgb, quality=80)
                        t = asyncio.create_task(_classify_bar(bobj, jpeg))
                        pending_tasks.add(t)
                        t.add_done_callback(pending_tasks.discard)

                # Fire any tracked bar that has finished shrinking (vanished or <= 4px after peaking >= 35px)
                done_ids: list[int] = []
                for bid, bobj in list(bars.items()):
                    if bid not in matched_ids:
                        bobj["misses"] += 1
                        if bobj["misses"] >= 1:
                            done_ids.append(bid)
                    elif bobj["peak_w"] >= 35 and bobj["width"] <= max(4, int(bobj["peak_w"] * 0.04)) and (now - bobj["started"]) >= 0.15:
                        done_ids.append(bid)

                for bid in done_ids:
                    bobj = bars.pop(bid, None)
                    if not bobj or (now - bobj["started"]) < 0.15:
                        continue
                    chosen = bobj.get("key")
                    if chosen and chosen in valid_set:
                        await self.actor._press_chord(chosen, hold_ms=18.0)
                        hits += 1
                        if hits >= max_hits:
                            break
                if hits >= max_hits:
                    break
                await asyncio.sleep(0.004)
        finally:
            for t in list(pending_tasks):
                if not t.done():
                    t.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            self.result.metrics.update(frames=frames, fired=hits)
        if not hits and self.result.status == "ok":
            self.result.status = "timeout"

    def speech(self) -> list[Any]:
        if self.source is None:
            return []
        events = self.source.speech_since(self.seq)
        if events:
            self.seq = events[-1].seq
        return [e for e in events if e.received >= self.start and e.onset >= self.start - 0.25]

    async def _hold_and_track_voice_switched(self, voice_targets: list[str]) -> None:
        """Continuously hold & track moving labeled elements, switching or releasing on live speech."""
        import numpy as np

        from .fast_ocr import get_fast_ocr
        from .tracking import LocalMotionTracker

        targets = [t.strip() for t in voice_targets if str(t).strip()]
        release_terms = [
            t.strip().casefold()
            for t in (self.step.release_on or "show everything|let go|release").split("|")
            if t.strip()
        ]
        orig_partial = getattr(self.source, "partial_interval_s", None)
        if isinstance(orig_partial, (int, float)) and orig_partial > 0.18:
            self.source.partial_interval_s = 0.18

        client = self.actor.client
        held = False
        active_label = ""
        tracker: Any = None
        last_ocr_s = 0.0
        frames = lost = switches = reacquires = 0

        def _parse_voice_intent(text: str) -> tuple[str, str]:
            low = text.casefold()
            # Find the latest mention among release phrases and target labels
            best_pos = -1
            best_kind = ""
            best_val = ""
            for r in release_terms:
                pos = low.rfind(r)
                if pos > best_pos:
                    best_pos, best_kind, best_val = pos, "release", r
            for tgt in targets:
                pos = low.rfind(tgt.casefold())
                if pos > best_pos:
                    # Reject explicit negation right before the target label
                    pre = low[max(0, pos - 24) : pos]
                    if any(neg in pre for neg in ("don't ", "do not ", "avoid ", "not ", "never ")):
                        continue
                    best_pos, best_kind, best_val = pos, "target", tgt
            return best_kind, best_val

        def _locate_label_field(rgb: Any, label: str) -> tuple[float, float] | None:
            ocr_inst = self.actor._fast_ocr
            if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
                ocr_inst = get_fast_ocr()
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return None
            jpeg = self._encode_masked_jpeg(rgb, quality=85)
            # Search in the playfield below the top header (y > 140 norm) to avoid header title mentions!
            res_list = ocr_inst.locate_targets(jpeg, [label])
            hit = res_list[0] if res_list else None
            if hit is not None and hit.status == "found" and hit.point is not None and hit.point[1] > 180.0:
                nx, ny = hit.point
                # If a bright value field sits immediately below the label text, aim at its center.
                h, w = rgb.shape[:2]
                px = int(round(nx * (w - 1) / 1000.0))
                py = int(round(ny * (h - 1) / 1000.0))
                y_lo = min(h - 1, py + max(10, int(h * 0.025)))
                y_hi = min(h, py + max(30, int(h * 0.075)))
                x_lo = max(0, px - max(20, int(w * 0.03)))
                x_hi = min(w, px + max(20, int(w * 0.03)))
                if y_hi > y_lo and x_hi > x_lo:
                    patch = rgb[y_lo:y_hi, x_lo:x_hi]
                    if float(np.mean(patch)) > 190.0:
                        ny = min(980.0, ny + 48.0)
                return (nx, ny)
            # Fallback: crop below header (top 19% masked) so header title can't cause duplicate-match suppression!
            h, w = rgb.shape[:2]
            y_cut = int(round(h * 0.19))
            masked = rgb.copy()
            masked[:y_cut, :, :] = 18
            jpeg2 = self._encode_masked_jpeg(masked, quality=85)
            res2 = ocr_inst.locate_targets(jpeg2, [label])
            hit2 = res2[0] if res2 else None
            if hit2 is not None and hit2.status == "found" and hit2.point is not None and hit2.point[1] > 190.0:
                nx, ny = hit2.point
                px = int(round(nx * (w - 1) / 1000.0))
                py = int(round(ny * (h - 1) / 1000.0))
                y_lo = min(h - 1, py + max(10, int(h * 0.025)))
                y_hi = min(h, py + max(30, int(h * 0.075)))
                x_lo = max(0, px - max(20, int(w * 0.03)))
                x_hi = min(w, px + max(20, int(w * 0.03)))
                if y_hi > y_lo and x_hi > x_lo and float(np.mean(rgb[y_lo:y_hi, x_lo:x_hi])) > 190.0:
                    ny = min(980.0, ny + 48.0)
                return (nx, ny)
            return None

        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                for ev in self.speech():
                    kind, val = _parse_voice_intent(ev.text)
                    if kind == "release":
                        if held:
                            await client.button("left", False)
                            held = False
                        active_label = ""
                        tracker = None
                        switches += 1
                    elif kind == "target" and val.casefold() != active_label.casefold():
                        if held:
                            await client.button("left", False)
                            held = False
                        active_label = val
                        tracker = None
                        switches += 1

                frame_rgb, _, _ = await self.capture_rgb()
                frames += 1
                now = time.monotonic()

                if not active_label:
                    await asyncio.sleep(0.015)
                    continue

                if tracker is None:
                    if now - last_ocr_s < 0.07:
                        await asyncio.sleep(0.01)
                        continue
                    last_ocr_s = now
                    pt = await asyncio.to_thread(_locate_label_field, frame_rgb, active_label)
                    if pt is None:
                        await asyncio.sleep(0.01)
                        continue
                    tracker = LocalMotionTracker(
                        frame_rgb, *pt, radius=24, min_score=0.40, allow_in_place_handoff=False,
                    )
                    lost = 0
                    await self.move(self.actor._norm_to_screen(pt, self.region))
                    if not held and not self.interrupted():
                        await client.button("left", True)
                        held = True
                    continue

                point, _, score = tracker.update(frame_rgb)
                if score < 0.40:
                    lost += 1
                    if lost >= 2 and (now - last_ocr_s) >= 0.08:
                        last_ocr_s = now
                        pt = await asyncio.to_thread(_locate_label_field, frame_rgb, active_label)
                        if pt is not None:
                            tracker = LocalMotionTracker(
                                frame_rgb, *pt, radius=24, min_score=0.40, allow_in_place_handoff=False,
                            )
                            point = pt
                            lost = 0
                            reacquires += 1
                            await self.move(self.actor._norm_to_screen(point, self.region))
                        elif lost >= 6:
                            if held:
                                await client.button("left", False)
                                held = False
                            tracker = None
                else:
                    lost = 0
                    await self.move(self.actor._norm_to_screen(point, self.region))
                await asyncio.sleep(0.002)
        finally:
            if held:
                await client.button("left", False)
            if isinstance(orig_partial, (int, float)):
                self.source.partial_interval_s = orig_partial
            self.result.metrics.update(frames=frames, switches=switches, reacquires=reacquires)

    async def hold_and_track(self, *, reacquire_label: str | None = None) -> None:
        voice_targets = list(getattr(self.step, "voice_targets", ()) or ())
        if voice_targets and self.source is not None:
            await self._hold_and_track_voice_switched(voice_targets)
            return
        from .tracking import LocalMotionTracker

        label = str(self.step.reacquire_label if reacquire_label is None else (reacquire_label or ""))
        need_jpeg = self._needs_jpeg_for_target(self.step.target)
        init_rgb, _, used_raw, init_jpeg = await self._capture_rgb_opt_jpeg(need_jpeg=need_jpeg)
        hit = await self.target(init_jpeg, rgb=init_rgb)
        if not hit or self.interrupted() or time.monotonic() >= self.deadline:
            return
        min_track_score = 0.4
        tracker = LocalMotionTracker(
            init_rgb, *hit.point, radius=24, min_score=min_track_score, allow_in_place_handoff=False,
        )
        await self.move(self.actor._norm_to_screen(hit.point, self.region))
        if self.interrupted():
            return
        frames = lost = reacquires = 0
        client = self.actor.client
        try:
            await client.button("left", True)
            while time.monotonic() < self.deadline and not self.interrupted():
                release_terms = [t.strip().casefold() for t in (self.step.release_on or "").split("|") if t.strip()]
                events = self.speech()
                if any(
                    any(term in e.text.casefold() for term in release_terms)
                    or addressed_stop(e.text, self.step.addressee)
                    or (not release_terms and not e.partial and time.monotonic() - self.start >= 1.2 and e.text.strip())
                    for e in events
                ):
                    self.result.status = "interrupted"
                    break
                frame_rgb, _, _ = await self.capture_rgb()
                point, _, score = tracker.update(frame_rgb)
                frames += 1
                if score < min_track_score:
                    lost += 1
                    if lost >= 2:
                        reacquired = await self._try_reacquire(tracker, frame_rgb, reacquire_label=label)
                        if reacquired is not None:
                            point, score = reacquired
                            lost = 0
                            reacquires += 1
                            if self.interrupted() or time.monotonic() >= self.deadline:
                                break
                            await self.move(self.actor._norm_to_screen(point, self.region))
                        elif lost >= 5:
                            self.result.status = "lost"
                            break
                else:
                    lost = 0
                    if self.interrupted() or time.monotonic() >= self.deadline:
                        break
                    await self.move(self.actor._norm_to_screen(point, self.region))
                await asyncio.sleep(0.001)
        finally:
            await client.button("left", False)
            self.result.metrics.update(
                frames=frames,
                fps=round(frames / max(.001, time.monotonic() - self.start), 2),
                reacquires=reacquires,
                used_raw=used_raw,
            )

    async def servo_target(
        self,
        start_xy: tuple[float, float] | None = None,
        *,
        watch_box: Any = None,
        lead_ms: float | None = None,
        trigger_color: Any = None,
        trigger_keys: str | list[str] | tuple[str, ...] | None = None,
        track_timeout_ms: float | None = None,
        repeat: int | None = None,
        cooldown_ms: float | None = None,
        min_ratio: float | None = None,
        tolerance: int | None = None,
        reacquire_label: str | None = None,
        baseline_mode: str | None = None,
    ) -> None:
        from .tracking import LocalMotionTracker

        s = self.step
        eff_timeout_ms = float(track_timeout_ms if track_timeout_ms is not None else s.track_timeout_ms)
        if not math.isfinite(eff_timeout_ms):
            raise ValueError("track_timeout_ms must be finite")
        deadline = self.start + max(0.01, min(60.0, eff_timeout_ms / 1000.0))
        eff_watch_box = watch_box if watch_box is not None else s.watch_box
        raw_lead_ms = float(lead_ms if lead_ms is not None else s.lead_ms)
        if not math.isfinite(raw_lead_ms):
            raise ValueError("lead_ms must be finite")
        eff_lead_ms = max(0.0, min(1000.0, raw_lead_ms))
        eff_trigger_color = (
            trigger_color
            if trigger_color is not None
            else (s.trigger_color if s.trigger_color is not None else s.color)
        )
        raw_tkeys = trigger_keys if trigger_keys is not None else (s.trigger_keys if s.trigger_keys else s.keys)
        key_specs = _normalize_key_specs(raw_tkeys)
        for ks in key_specs:
            if parse_key_spec(ks)[1] is None:
                raise ValueError(f"invalid trigger key: {ks!r}")
        eff_repeat = max(1, min(256, int(repeat if repeat is not None else s.repeat)))
        raw_cooldown_ms = float(cooldown_ms if cooldown_ms is not None else s.cooldown_ms)
        if not math.isfinite(raw_cooldown_ms):
            raise ValueError("cooldown_ms must be finite")
        eff_cooldown_s = max(0.0, raw_cooldown_ms / 1000.0)
        eff_min_ratio = float(min_ratio if min_ratio is not None else (s.min_ratio if s.min_ratio is not None else 0.06))
        eff_tolerance = int(tolerance if tolerance is not None else (s.tolerance if s.tolerance is not None else 65))
        eff_label = str(reacquire_label if reacquire_label is not None else s.reacquire_label)
        eff_baseline_mode = str(baseline_mode if baseline_mode is not None else s.baseline_mode)

        cue: VisualCue | None = None
        if eff_watch_box is not None and key_specs:
            cue = VisualCue(
                eff_watch_box,
                threshold=eff_min_ratio,
                color=eff_trigger_color,
                tolerance=eff_tolerance,
                baseline_mode=eff_baseline_mode,
            )

        explicit_xy = start_xy if start_xy is not None else s.start_xy
        if explicit_xy is None and not s.target and s.points:
            explicit_xy = s.points[0]
        if explicit_xy is not None:
            start_pt: tuple[float, float] = _coords(explicit_xy, 2)  # type: ignore[assignment]
            init_rgb, init_ts, used_raw, _ = await self._capture_rgb_opt_jpeg(need_jpeg=False)
        elif s.target:
            need_jpeg = self._needs_jpeg_for_target(s.target)
            init_rgb, init_ts, used_raw, init_jpeg = await self._capture_rgb_opt_jpeg(need_jpeg=need_jpeg)
            hit = await self.target(init_jpeg, rgb=init_rgb)
            if not hit or self.interrupted() or time.monotonic() >= deadline:
                return
            start_pt = hit.point
        else:
            raise ValueError("servo_target requires target or start_xy")

        if self.interrupted() or time.monotonic() >= deadline:
            return

        min_track_score = 0.4
        tracker = LocalMotionTracker(
            init_rgb, *start_pt, radius=24, min_score=min_track_score, allow_in_place_handoff=False,
        )
        if cue is not None and eff_trigger_color is None:
            # Seed auto-baseline with initial quiet frame so first cue frame can fire immediately
            cue.update(init_rgb)

        prev_sx, prev_sy = self._norm_to_screen_f(start_pt)
        prev_ts = init_ts
        prev_now = time.monotonic()
        vel_t = 0.0
        vel_hist: deque[tuple[float, float, float]] = deque([(0.0, prev_sx, prev_sy)])
        vel_window_s = 0.045
        dup_grace_s = 0.05
        vx = vy = 0.0
        vel_samples = 0
        lead_s = eff_lead_ms / 1000.0
        frames = lost = reacquires = fired = 0
        last_fire = 0.0
        alpha = 0.45  # ~3-frame EMA smoothing factor

        await self.move(self._clamp_screen(prev_sx, prev_sy))

        try:
            while time.monotonic() < deadline and not self.interrupted():
                frame_rgb, frame_ts, _ = await self.capture_rgb()
                now = time.monotonic()
                frames += 1

                # Track target position & update EMA velocity
                point, _, score = tracker.update(frame_rgb)
                reacquired_jump = False
                if score < min_track_score:
                    lost += 1
                    if lost >= 2:
                        reacquired = await self._try_reacquire(tracker, frame_rgb, reacquire_label=eff_label)
                        if reacquired is not None:
                            point, score = reacquired
                            lost = 0
                            reacquires += 1
                            reacquired_jump = True
                        elif lost >= 5:
                            self.result.status = "lost"
                            break
                else:
                    lost = 0

                if score >= min_track_score:
                    cur_sx, cur_sy = self._norm_to_screen_f(point)
                    if reacquired_jump:
                        vx = vy = 0.0
                        vel_samples = 0
                        prev_sx, prev_sy = cur_sx, cur_sy
                        prev_ts, prev_now = frame_ts, now
                        vel_t = 0.0
                        vel_hist.clear()
                        vel_hist.append((0.0, cur_sx, cur_sy))
                    else:
                        raw_dt = frame_ts - prev_ts
                        wall_dt = now - prev_now
                        dt = raw_dt if 0.0 < raw_dt <= 0.5 else wall_dt
                        if dt > 0.5:
                            # Long pause: reset baseline without spiking velocity
                            vx = vy = 0.0
                            vel_samples = 0
                            prev_sx, prev_sy = cur_sx, cur_sy
                            prev_ts, prev_now = frame_ts, now
                            vel_t = 0.0
                            vel_hist.clear()
                            vel_hist.append((0.0, cur_sx, cur_sy))
                        elif dt >= 0.001:
                            is_dup = (
                                tracker.last_scene_motion == 0.0
                                and math.hypot(cur_sx - prev_sx, cur_sy - prev_sy) < 0.5
                            )
                            if not (is_dup and dt < dup_grace_s):
                                vel_t += dt
                                vel_hist.append((vel_t, cur_sx, cur_sy))
                                while len(vel_hist) > 2 and (vel_t - vel_hist[1][0]) >= vel_window_s:
                                    vel_hist.popleft()
                                base_t, base_x, base_y = vel_hist[0]
                                span = vel_t - base_t
                                if span >= 0.001:
                                    inst_vx = max(-6000.0, min(6000.0, (cur_sx - base_x) / span))
                                    inst_vy = max(-6000.0, min(6000.0, (cur_sy - base_y) / span))
                                    if vel_samples == 0:
                                        vx, vy = inst_vx, inst_vy
                                    else:
                                        vx = alpha * inst_vx + (1.0 - alpha) * vx
                                        vy = alpha * inst_vy + (1.0 - alpha) * vy
                                    vel_samples += 1
                                prev_sx, prev_sy = cur_sx, cur_sy
                                prev_ts, prev_now = frame_ts, now

                    aim_pt = self._clamp_screen(cur_sx + vx * lead_s, cur_sy + vy * lead_s)
                    if self.interrupted() or time.monotonic() >= deadline:
                        break
                    await self.move(aim_pt)

                # Check visual alignment cue and fire trigger_keys with <30ms latency
                if cue is not None and cue.update(frame_rgb):
                    if fired == 0 or (now - last_fire) >= eff_cooldown_s:
                        if self.interrupted() or time.monotonic() >= deadline:
                            break
                        last_fire = now
                        self.result.metrics["decision_ms"] = round((time.monotonic() - now) * 1000.0, 2)
                        for ks in key_specs:
                            await self.actor._press_chord(ks, hold_ms=4.0)
                        fired += 1
                        if fired >= eff_repeat:
                            break
                await asyncio.sleep(0.001)
            if cue is not None and fired == 0 and self.result.status == "ok":
                self.result.status = "timeout"
        finally:
            self.result.metrics.update(
                frames=frames,
                fps=round(frames / max(.001, time.monotonic() - self.start), 2),
                fired=fired,
                reacquires=reacquires,
                used_raw=used_raw,
                vx_px_s=round(vx, 2),
                vy_px_s=round(vy, 2),
                lead_ms=round(eff_lead_ms, 1),
            )

    async def hold_key(self) -> None:
        mods, key = parse_key_spec(self.step.keys)
        if mods or key is None:
            raise ValueError("hold_key requires a single ordinary key")
        try:
            await self.actor.client.key(key, True)
            await self.delay(max(0.005, min(5, self.step.hold_ms / 1000)))
        finally:
            await self.actor.client.key(key, False)

    async def watch_trigger(self) -> None:
        s = self.step
        configs = s.cues or [{"watch_box": s.watch_box, "keys": s.keys, "color": s.color}]
        if len(configs) > 24:
            raise ValueError("too many cues")
        default_tol = int(s.tolerance if s.tolerance is not None else 54)
        cues = [
            (
                VisualCue(
                    c["watch_box"],
                    float(s.threshold if c.get("threshold") is None else c["threshold"]),
                    c.get("color"),
                    tolerance=int(default_tol if c.get("tolerance") is None else c["tolerance"]),
                    baseline_mode=str(c.get("baseline_mode") or s.baseline_mode or "auto"),
                ),
                c.get("keys", s.keys),
            )
            for c in configs
        ]
        click = any(not keys for _, keys in cues)
        if click and (not s.target or len(cues) != 1):
            raise ValueError("supply keys or one explicit click target")
        init_jpeg = await self.capture() if click else b""
        hit = await self.target(init_jpeg) if click else None
        if click and not hit:
            return
        for _, keys in cues:
            if keys and parse_key_spec(keys)[1] is None:
                raise ValueError("invalid trigger key")
        last = [0.0] * len(cues)
        frames = fired = 0
        used_raw = False
        while time.monotonic() < self.deadline and not self.interrupted():
            rgb, _, raw_ok = await self.capture_rgb()
            used_raw = used_raw or raw_ok
            sampled = time.monotonic()
            frames += 1
            for i, (cue, keys) in enumerate(cues):
                if not cue.update(rgb) or sampled - last[i] < max(0.04, s.interval_ms / 1000):
                    continue
                if self.interrupted() or time.monotonic() >= self.deadline:
                    break
                last[i] = sampled
                self.result.metrics["decision_ms"] = round((time.monotonic() - sampled) * 1000, 2)
                if keys:
                    await self.actor._press_chord(keys)
                else:
                    if self.actor._check_chrome_guard(s.target, hit, init_jpeg):
                        self.result.status = "blocked_chrome"
                        return
                    ok, blocked = await self.actor._execute_click(s.target, hit, self.region)
                    if not ok:
                        self.result.status = "blocked_safety"
                        self.result.review = blocked.to_review_prompt() if blocked else None
                        return
                    self.result.clicks += 1
                fired += 1
                if fired >= max(1, min(256, s.repeat)):
                    break
            if fired >= max(1, min(256, s.repeat)) or self.result.status != "ok":
                break
            await asyncio.sleep(0.001)
        self.result.metrics.update(frames=frames, fired=fired, used_raw=used_raw)
        if not fired and self.result.status == "ok":
            self.result.status = "timeout"

    async def select_by_speech(self) -> None:
        """Locate an item referred to in speech when earlier previews reappear."""
        from .fast_actor import _resolve_xy_target
        from .visual_timeline import VisualTimeline

        if not callable(getattr(self.source, "speech_since", None)):
            raise ValueError("select_by_speech requires timestamped speech")
        # When local masking is enabled, store only signatures of masked views.
        self._raw_unavailable |= self.actor.privacy_masking
        memory = VisualTimeline()
        frames = requests = 0
        while time.monotonic() < self.deadline and not self.interrupted():
            rgb, sampled, _ = await self.capture_rgb()
            for event in self.speech():
                if not event.partial:
                    memory.hear(event.text, event.onset, event.received)
                    requests += 1
            frames += 1
            selection = memory.update(rgb, sampled)
            if selection is not None:
                label = "@xy:{:.3f},{:.3f}".format(*selection.point)
                hit = _resolve_xy_target(label)
                if hit is None:
                    raise ValueError("Invalid visual match")
                jpeg = self._encode_masked_jpeg(rgb)
                if await asyncio.to_thread(self.actor._check_chrome_guard, label, hit, jpeg):
                    self.result.status = "blocked_chrome"
                    return
                if self.interrupted() or time.monotonic() >= self.deadline:
                    break
                ok, blocked = await self.actor._execute_click(label, hit, self.region)
                if not ok:
                    self.result.status = "blocked_safety"
                    self.result.review = blocked.to_review_prompt() if blocked else None
                    return
                memory.clear(time.monotonic())
                self.result.clicks += 1
                self.result.metrics.update(match_error=round(selection.distance, 2),
                                           margin=round(selection.margin, 2))
                if self.result.clicks >= max(1, min(128, self.step.repeat)):
                    break
            if not await self.delay(.05):
                break
        self.result.metrics.update(frames=frames, utterances=requests)
        if not self.result.clicks and self.result.status == "ok":
            self.result.status = "timeout"

    async def speech_loop(self) -> None:
        step = self.step
        if self.source is None or not step.keys or parse_key_spec(step.keys)[1] is None:
            raise ValueError("speech_loop needs live audio and a key")
        if step.stop_keys and parse_key_spec(step.stop_keys)[1] is None:
            raise ValueError("unknown stop key")
        orig_partial = getattr(self.source, "partial_interval_s", None)
        if isinstance(orig_partial, (int, float)) and orig_partial > 0.18:
            self.source.partial_interval_s = 0.18
        cycles_target = max(1, min(32, int(step.repeat or 1)))
        cycles_done = 0
        next_press = self.start
        count = 0
        ignore_before = self.start - 0.25
        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                stopped_this_cycle = False
                for event in self.speech():
                    if event.onset < ignore_before:
                        continue
                    # Avoid committing to unfinished negations or quotes.
                    if event.partial and not step.addressee:
                        continue
                    if addressed_stop(event.text, step.addressee, require_name=False):
                        delay = (time.monotonic() - event.received) * 1000
                        if step.stop_keys:
                            await self.actor._press_chord(step.stop_keys)
                        cycles_done += 1
                        self.result.metrics.update(
                            reaction_ms=round(delay, 2),
                            stopped=True,
                            presses=count,
                            cycles=cycles_done,
                        )
                        if cycles_done >= cycles_target:
                            self.result.status = "interrupted"
                            return
                        stopped_this_cycle = True
                        # Wait cleanly through automatic inter-round transition before resuming next cycle.
                        if not await self.delay(4.8):
                            return
                        ignore_before = time.monotonic() - 0.1
                        self.speech()  # drain any stale transition speech
                        next_press = time.monotonic()
                        break
                if stopped_this_cycle:
                    continue
                if time.monotonic() >= next_press:
                    await self.actor._press_chord(step.keys)
                    count += 1
                    next_press = time.monotonic() + max(0.08, step.interval_ms / 1000)
                await asyncio.sleep(0.01)
            self.result.metrics.update(presses=count, stopped=cycles_done > 0, cycles=cycles_done)
        finally:
            if isinstance(orig_partial, (int, float)):
                self.source.partial_interval_s = orig_partial

    async def audio_trigger(self) -> None:
        import statistics

        from .audio_dsp import matches_phrase

        dsp = getattr(self.source, "dsp", None)
        step = self.step
        if dsp is None or parse_key_spec(step.keys)[1] is None:
            raise ValueError("audio_trigger needs a DSP source and a key")
        length = int(step.sample_notes)
        if not -1 <= length <= 32:
            raise ValueError("invalid sample length")
        auto_length = length < 0
        reset_on_pause_ms = int(getattr(step, "reset_on_pause_ms", 0) or 0)
        if reset_on_pause_ms < 0:
            raise ValueError("invalid reset_on_pause_ms")
        pause_s = reset_on_pause_ms / 1000.0
        on_beat = bool(getattr(step, "on_beat", False))
        notes: list[int] = []
        ref_levels: list[float] = []
        relearning = False
        resets = 0
        seq = hits = 0
        reference: list[int] = []
        target_len = 0 if auto_length else length
        last_ts: float | None = None
        playback_seen = 0
        # Include notes from up to 2.5s before step start when learning a sample phrase so we don't miss its attack.
        cutoff = self.start - 2.5 if (length != 0) else self.start
        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                for event in dsp.since(seq):
                    seq = event.seq
                    if event.timestamp < cutoff:
                        continue
                    if length != 0:
                        ev_midi = getattr(event, "midi", None)
                        ev_lvl = float(getattr(event, "level", 0.0) or 0.0)
                        ev_ts = float(event.timestamp)
                        learning = (target_len == 0) or (len(reference) < target_len) or relearning
                        if learning:
                            if ev_midi is None:
                                # Non-tonal speech/noise clears any incomplete musical reference buffer.
                                reference.clear()
                                ref_levels.clear()
                                last_ts = ev_ts
                                continue
                            gap = (ev_ts - last_ts) if last_ts is not None else 0.0
                            if auto_length and len(reference) >= 3 and gap >= 0.90:
                                # Silence gap after a clean tonal phrase locks in auto-detected phrase length.
                                target_len = len(reference)
                                if relearning:
                                    resets += 1
                                    self.result.metrics["reference_resets"] = resets
                                    relearning = False
                                notes.clear()
                                playback_seen = 0
                                # Process this post-gap event as the first playback note below.
                                learning = False
                            else:
                                if reference and gap >= 0.95:
                                    reference.clear()
                                    ref_levels.clear()
                                reference.append(int(ev_midi))
                                if ev_lvl > 0.0:
                                    ref_levels.append(ev_lvl)
                                last_ts = ev_ts
                                if target_len > 0 and len(reference) == target_len:
                                    if relearning:
                                        resets += 1
                                        self.result.metrics["reference_resets"] = resets
                                        relearning = False
                                    notes.clear()
                                    playback_seen = 0
                                continue

                        # Playback phase
                        gap = (ev_ts - last_ts) if last_ts is not None else 0.0
                        # Only treat a silence pause or speech burst as a mid-stream reference change
                        # once playback has actually started (so the post-sample silence gap never resets).
                        if pause_s > 0.0 and playback_seen >= max(1, len(reference)) and (
                            gap >= pause_s or ev_midi is None
                        ):
                            relearning = True
                            reference.clear()
                            ref_levels.clear()
                            notes.clear()
                            playback_seen = 0
                            if auto_length:
                                target_len = 0
                            if ev_midi is not None:
                                reference.append(int(ev_midi))
                                if ev_lvl > 0.0:
                                    ref_levels.append(ev_lvl)
                            last_ts = ev_ts
                            continue
                        last_ts = ev_ts
                        if ev_midi is None:
                            continue
                        # General lead-melody level gating: ignore quiet background accompaniment notes
                        # when lead amplitude was measured during the clean sample phrase.
                        if ref_levels and ev_lvl > 0.0:
                            ref_med = statistics.median(ref_levels)
                            if ev_lvl < 0.45 * ref_med:
                                continue
                        notes.append(int(ev_midi))
                        playback_seen += 1
                        if not matches_phrase(notes, reference, transpose=step.transpose):
                            continue
                        notes.clear()
                    beat_aligned = False
                    if on_beat:
                        beat_fn = getattr(dsp, "beat_phase", None)
                        if callable(beat_fn):
                            est = beat_fn(now_s=time.monotonic())
                            if est is not None and est.confidence >= 0.45 and est.bpm > 0.0:
                                beat_aligned = True
                                wait_s = est.next_beat_s - time.monotonic()
                                if wait_s > 0.0:
                                    remaining = self.deadline - time.monotonic()
                                    if remaining <= 0.0:
                                        break
                                    if not await self.delay(min(wait_s, remaining)):
                                        return
                                    if time.monotonic() >= self.deadline:
                                        break
                                self.result.metrics.update(
                                    beat_bpm=est.bpm,
                                    beat_confidence=round(est.confidence, 3),
                                )
                    if self.interrupted():
                        return
                    if time.monotonic() >= self.deadline:
                        break
                    await self.actor._press_chord(step.keys)
                    fired_at = time.monotonic()
                    hits += 1
                    self.result.metrics.update(
                        fired=hits,
                        latency_ms=round((fired_at - event.timestamp) * 1000, 2),
                    )
                    if hits >= max(1, min(step.repeat, 128)):
                        return
                    if beat_aligned:
                        if not length:
                            for stale in dsp.since(seq):
                                if stale.timestamp <= fired_at:
                                    seq = stale.seq
                                else:
                                    break
                        break
                if time.monotonic() >= self.deadline:
                    break
                await asyncio.sleep(0.004)
            if self.result.status == "ok" and not hits:
                self.result.status = "timeout"
        finally:
            if hits:
                self.result.metrics["fired"] = hits
