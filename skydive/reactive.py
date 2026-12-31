"""Bounded, cancellable screen/audio actions executed between planner turns."""
from __future__ import annotations

import asyncio
import contextlib
import io
import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .keymap import MODIFIER_NAMES, parse_key_spec
from .speech_control import addressed_stop

KINDS = frozenset({
    "draw_path",
    "draw_paths",
    "bridge_gaps",
    "sort_topview",
    "match_color_row",
    "match_silhouettes",
    "solve_schedule_grid",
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
            action = "drag" if step.kind in {"draw_path", "draw_paths", "bridge_gaps", "sort_topview", "hold_and_track"} else "key"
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

    async def bridge_gaps(self) -> None:
        """60 FPS visual-servo bridge builder for scrolling platformers with open gaps.

        Detects solid bright cool-toned lower-playfield platform columns vs dark open gaps,
        traces upward from the lower body to find each bank's exact flat top lip (immune to
        previously drawn strokes, airborne objects, or steep arcs), and draws a single flat
        low-ink line (or gentle straight ramp when bank heights differ) across every unbridged
        gap that has both left and right banks visible.
        """
        import numpy as np

        step = self.step
        client = self.actor.client
        max_strokes = max(1, min(300, int(step.repeat or 200)))
        frames = drawn = 0
        last_draw_s = 0.0
        # Keep short per-gap cooldown so compositor renders each new bridge before re-checking
        recent_mid_xs: deque[tuple[float, float]] = deque(maxlen=16)
        last_gap_mid_x: float | None = None
        same_gap_attempts = 0
        last_erase_s = -10.0
        last_bridge_info: tuple[float, float, float, float] | None = None
        last_motion_rgb: Any = None
        last_progress_s = time.monotonic()
        stuck_repairs = 0

        async def _erase_behind_strokes(rgb: Any, gx0_norm: float) -> bool:
            """Reclaim spent ink by erasing old cyan strokes located safely behind the current gap."""
            h, w = rgb.shape[:2]
            x_limit = max(60, int(round((gx0_norm - 35.0) * (w - 1) / 1000.0)))
            y_lo, y_hi = int(h * 0.25), int(h * 0.80)
            sub = rgb[y_lo:y_hi, 12:x_limit]
            if not sub.size:
                return False
            st_m = (sub[:, :, 0] > 195) & (sub[:, :, 1] > 220) & (sub[:, :, 2] > 235)
            ys_s, xs_s = np.nonzero(st_m)
            if xs_s.size < 80:
                return False
            # Group stroke pixels into coarse horizontal sweeps along existing old strokes
            x_min_px = 12 + int(xs_s.min())
            x_max_px = 12 + int(xs_s.max())
            if x_max_px - x_min_px < 24:
                return False
            y_bins: list[float] = []
            for frac in (0.2, 0.5, 0.8):
                q_x = int(xs_s.min() + (xs_s.max() - xs_s.min()) * frac)
                band = ys_s[np.abs(xs_s - q_x) <= 25]
                if band.size:
                    y_bins.append(float(y_lo + np.median(band)))
            if not y_bins:
                return False
            y_start = y_bins[0] * 1000.0 / max(1, h - 1)
            y_end = y_bins[-1] * 1000.0 / max(1, h - 1)
            x0_n = max(12.0, float(x_min_px) * 1000.0 / max(1, w - 1))
            x1_n = min(max(20.0, gx0_norm - 30.0), float(x_max_px) * 1000.0 / max(1, w - 1))
            if x1_n - x0_n < 15.0:
                return False
            await self.actor._press_chord("e", hold_ms=14.0)
            await asyncio.sleep(0.05)
            try:
                for sweep_i in range(2):
                    ya = y_start + (y_end - y_start) * (0.0 if sweep_i == 0 else 1.0)
                    yb = y_end if sweep_i == 0 else y_start
                    p_a = self.actor._norm_to_screen((x0_n, ya), self.region)
                    p_b = self.actor._norm_to_screen((x1_n, yb), self.region)
                    await self.move(p_a)
                    await client.button("left", True)
                    try:
                        for k in range(1, 5):
                            if self.interrupted():
                                break
                            u = k / 4.0
                            await self.move((int(round(p_a[0] + (p_b[0] - p_a[0]) * u)), int(round(p_a[1] + (p_b[1] - p_a[1]) * u))))
                            await asyncio.sleep(0.025)
                    finally:
                        await client.button("left", False)
            finally:
                await asyncio.sleep(0.04)
                await self.actor._press_chord("e", hold_ms=14.0)
                await asyncio.sleep(0.05)
            return True

        def _detect_shield_bars(rgb: Any) -> list[tuple[float, float, float, float]]:
            """Detect thin horizontal glowing warm/orange warning bars (e.g. falling-hazard shields)."""
            import cv2

            h, w = rgb.shape[:2]
            if h < 120 or w < 200:
                return []
            r = rgb[:, :, 0].astype(np.int16)
            g = rgb[:, :, 1].astype(np.int16)
            b = rgb[:, :, 2].astype(np.int16)
            # Warm amber/orange dashed warning line (excludes darker sky and cool ice)
            warm = ((r > 190) & (g > 110) & ((r - b) > 75)).astype(np.uint8)
            warm[: int(h * 0.24), :] = 0
            warm[int(h * 0.68) :, :] = 0
            closed = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((3, 18), np.uint8))
            num, _lbl, stats, _cents = cv2.connectedComponentsWithStats(closed)
            bars: list[tuple[float, float, float, float]] = []
            min_w = max(75, int(round(w * 0.065)))
            for idx in range(1, num):
                x, y, cw, ch, _area = stats[idx]
                if cw < min_w or ch > 16:
                    continue
                sub_w = warm[y : y + ch, x : x + cw]
                raw_cnt = int(sub_w.sum())
                if raw_cnt < max(120, cw * 2):
                    continue
                # Reject fat orange object clusters (e.g. fish icons: h=21..30, raw/w=10..14, med_h=12..15, blobs=1..3)
                # Real horizontal dashed warning bars are thin (raw/w ~4, med_h ~5-6) with >=5 dashes
                if (raw_cnt / float(cw)) > 6.5:
                    continue
                col_sums = sub_w.sum(axis=0)
                act = col_sums[col_sums > 0]
                if act.size == 0 or float(np.median(act)) > 8.5:
                    continue
                n_raw, _rl, rs, _rc = cv2.connectedComponentsWithStats(sub_w)
                n_dashes = sum(1 for k in range(1, n_raw) if int(rs[k, cv2.CC_STAT_AREA]) >= 15)
                if n_dashes < 5:
                    continue
                cy = y + 0.5 * ch
                # Skip if a bright cyan stroke already spans this warning line
                sy0 = max(0, int(cy) - 14)
                sy1 = min(h, int(cy) + 15)
                patch = rgb[sy0:sy1, max(0, x) : min(w, x + cw)]
                if patch.size:
                    st_m = (patch[:, :, 0] > 195) & (patch[:, :, 1] > 220) & (patch[:, :, 2] > 235)
                    if float(st_m.any(axis=0).mean()) >= 0.55:
                        continue
                ov = max(12, int(round(w * 0.012)))
                x_s = max(10.0, float(x - ov)) * 1000.0 / max(1, w - 1)
                x_e = min(float(w - 10), float(x + cw + ov)) * 1000.0 / max(1, w - 1)
                y_n = float(max(20, cy)) * 1000.0 / max(1, h - 1)
                bars.append((x_s, y_n, x_e, y_n))
            return bars

        def _detect_unbridged_gaps(rgb: Any) -> list[tuple[float, float, float, float]]:
            h, w = rgb.shape[:2]
            if h < 120 or w < 200:
                return []
            r = rgb[:, :, 0].astype(np.int16)
            g = rgb[:, :, 1].astype(np.int16)
            b = rgb[:, :, 2].astype(np.int16)
            # Solid cool-cyan lower platform fill (handles vertical brightness gradients
            # while rejecting dark purple sky/mountains and sitting above the bottom waterline)
            ice_fill = ((g - r) > 28) & ((b - g) > 15) & (b > 110)
            y_lo, y_hi = int(h * 0.82), int(h * 0.88)
            col_ice = ice_fill[y_lo:y_hi, :].mean(axis=0) > 0.55
            min_plat_w = max(14, int(round(w * 0.025)))
            runs: list[tuple[int, int]] = []
            st: int | None = None
            for x in range(w):
                if col_ice[x] and st is None:
                    st = x
                elif not col_ice[x] and st is not None:
                    if x - st >= min_plat_w:
                        runs.append((st, x - 1))
                    st = None
            if st is not None and w - st >= min_plat_w:
                runs.append((st, w - 1))
            if len(runs) < 2:
                return []
            scan_y0 = int(h * 0.42)
            plats: list[tuple[int, int, int]] = []
            for sx0, sx1 in runs:
                pad = min(8, (sx1 - sx0) // 4)
                mx0, mx1 = sx0 + pad, sx1 - pad
                if mx1 <= mx0:
                    continue
                ice_row = ice_fill[scan_y0:y_hi, mx0:mx1].mean(axis=1) > 0.50
                top_y = y_hi
                gap_run = 0
                for off_y in range(len(ice_row) - 1, -1, -1):
                    if ice_row[off_y]:
                        top_y = scan_y0 + off_y
                        gap_run = 0
                    else:
                        gap_run += 1
                        if gap_run >= 5:
                            break
                # Include thin bright snow/highlight cap immediately above the solid body.
                # Measure at BOTH left and right gap-lip bands separately so mid-bank props
                # (igloos, characters, signs) never pull the landing height below the rim.
                def _cap_top_for_span(xa: int, xb: int) -> int:
                    ct = top_y
                    if xb <= xa:
                        return ct
                    for sy in range(top_y - 1, max(scan_y0, top_y - 22), -1):
                        row = rgb[sy, xa:xb]
                        if ((row[:, 0] > 205) & (row[:, 1] > 210) & (row[:, 2] > 225)).mean() > 0.50:
                            ct = sy
                        else:
                            break
                    return ct

                edge_w = max(8, min(36, (mx1 - mx0) // 3))
                left_lip_y = _cap_top_for_span(mx0, min(mx1, mx0 + edge_w))
                right_lip_y = _cap_top_for_span(max(mx0, mx1 - edge_w), mx1)
                plats.append((sx0, sx1, left_lip_y, right_lip_y))

            min_gap_w = max(16, int(round(w * 0.02)))
            max_gap_w = int(round(w * 0.48))
            gaps: list[tuple[float, float, float, float]] = []
            for (_lx0, lx1, _ll, ly), (rx0, _rx1, ry, _rr) in zip(plats, plats[1:]):
                gw = rx0 - lx1
                if gw < min_gap_w or gw > max_gap_w:
                    continue
                # Check if a bright stroke already spans the gap AND meets both bank lips within 28px
                gx0_px = lx1 + 2
                gx1_px = rx0 - 2
                span_w = gx1_px - gx0_px
                if span_w > 6:
                    xs_line = np.arange(gx0_px, gx1_px, dtype=np.int32)
                    frac = (xs_line - float(lx1)) / max(1.0, float(rx0 - lx1))
                    ys_line = np.rint(ly + (ry - ly) * frac).astype(np.int32)
                    half_band = max(20, int(round(h * 0.035)))
                    cov = np.zeros(span_w, dtype=bool)
                    end_ok = np.zeros(span_w, dtype=bool)
                    for col_i, (xc, yc) in enumerate(zip(xs_line, ys_line)):
                        y0c = max(0, int(yc) - half_band)
                        y1c = min(h, int(yc) + half_band + 1)
                        strip = rgb[y0c:y1c, int(xc)]
                        if strip.size:
                            sm = (strip[:, 0] > 195) & (strip[:, 1] > 220) & (strip[:, 2] > 235)
                            if sm.any():
                                cov[col_i] = True
                                y_near = y0c + float(np.median(np.where(sm)[0]))
                                end_ok[col_i] = abs(y_near - float(yc)) <= 28.0
                    k_end = max(6, span_w // 5)
                    cov_mean = float(cov.mean())
                    if cov_mean >= 0.72 or (
                        cov_mean >= 0.58
                        and float(end_ok[:k_end].mean()) >= 0.45
                        and float(end_ok[-k_end:].mean()) >= 0.45
                    ):
                        continue
                # Overlap slightly onto both banks so walker never falls into seam
                ov = max(8, int(round(w * 0.012)))
                x_start = max(10.0, float(lx1 - ov)) * 1000.0 / max(1, w - 1)
                x_end = min(float(w - 10), float(rx0 + ov)) * 1000.0 / max(1, w - 1)
                y_start = float(max(20, ly - 1)) * 1000.0 / max(1, h - 1)
                y_end = float(max(20, ry - 1)) * 1000.0 / max(1, h - 1)
                gaps.append((x_start, y_start, x_end, y_end))
            return gaps

        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                rgb, _, _ = await self.capture_rgb()
                now = time.monotonic()
                frames += 1
                while recent_mid_xs and (now - recent_mid_xs[0][0]) > 1.8:
                    recent_mid_xs.popleft()
                if (now - last_draw_s) < 0.28:
                    await asyncio.sleep(0.03)
                    continue
                # Prioritize horizontal hazard-shield bars (falling ice warns ~3s ahead)
                shields = _detect_shield_bars(rgb)
                gaps = shields if shields else _detect_unbridged_gaps(rgb)
                if not gaps:
                    # Detect stalled character on an existing slightly-low bridge lip and repair it gently
                    h_s, w_s = rgb.shape[:2]
                    play_sub = rgb[int(h_s * 0.62) : int(h_s * 0.82), int(w_s * 0.05) : int(w_s * 0.95)]
                    if last_motion_rgb is not None and last_motion_rgb.shape == play_sub.shape:
                        d_play = float(np.mean(np.abs(play_sub.astype(np.int16) - last_motion_rgb.astype(np.int16))))
                        if d_play > 1.2:
                            last_progress_s = now
                            stuck_repairs = 0
                            last_motion_rgb = play_sub.copy()
                    else:
                        last_motion_rgb = play_sub.copy()
                        last_progress_s = now
                    if (
                        last_bridge_info is not None
                        and stuck_repairs < 2
                        and (now - last_progress_s) >= 4.2
                        and (now - last_erase_s) >= 3.0
                    ):
                        lg0, lgy0, lg1, lgy1 = last_bridge_info
                        # Erase the right-hand lip of the previous stroke and redraw slightly higher (shallower ramp)
                        lift_n = 7.0 + 4.0 * stuck_repairs
                        await self.actor._press_chord("e", hold_ms=14.0)
                        await asyncio.sleep(0.05)
                        try:
                            pa = self.actor._norm_to_screen((max(15.0, lg0 + 10.0), lgy0), self.region)
                            pb = self.actor._norm_to_screen((min(985.0, lg1 + 10.0), lgy1), self.region)
                            await self.move(pa)
                            await client.button("left", True)
                            try:
                                for k in range(1, 5):
                                    if self.interrupted():
                                        break
                                    u = k / 4.0
                                    await self.move((int(round(pa[0] + (pb[0] - pa[0]) * u)), int(round(pa[1] + (pb[1] - pa[1]) * u))))
                                    await asyncio.sleep(0.025)
                            finally:
                                await client.button("left", False)
                        finally:
                            await asyncio.sleep(0.04)
                            await self.actor._press_chord("e", hold_ms=14.0)
                            await asyncio.sleep(0.05)
                        new_y0 = max(20.0, lgy0 - lift_n)
                        new_y1 = max(20.0, lgy1 - lift_n)
                        n_pts = 5
                        rpts = [
                            self.actor._norm_to_screen(
                                (lg0 + (lg1 - lg0) * i / (n_pts - 1), new_y0 + (new_y1 - new_y0) * i / (n_pts - 1)),
                                self.region,
                            )
                            for i in range(n_pts)
                        ]
                        await self.move(rpts[0])
                        await client.button("left", True)
                        try:
                            for p in rpts[1:]:
                                if self.interrupted():
                                    break
                                await self.move(p)
                                await asyncio.sleep(0.022)
                        finally:
                            await client.button("left", False)
                        last_erase_s = time.monotonic()
                        last_progress_s = last_erase_s
                        stuck_repairs += 1
                        drawn += 1
                        last_draw_s = last_erase_s
                        continue
                    await asyncio.sleep(0.04)
                    continue
                last_progress_s = now
                # Draw the leftmost unbridged gap (or active shield) first
                gx0, gy0, gx1, gy1 = gaps[0]
                mid_x = 0.5 * (gx0 + gx1)
                cooldown_x = 35.0 if not shields else 22.0
                if any(abs(mid_x - pmx) < cooldown_x for _pt, pmx in recent_mid_xs):
                    await asyncio.sleep(0.04)
                    continue
                # If the exact same bridge gap failed to fill twice in a row (likely out of ink),
                # toggle Erase ('e'), clear spent strokes behind the left bank, and toggle back.
                if not shields and last_gap_mid_x is not None and abs(mid_x - last_gap_mid_x) < 42.0:
                    same_gap_attempts += 1
                else:
                    last_gap_mid_x = mid_x if not shields else last_gap_mid_x
                    same_gap_attempts = 1 if not shields else 0
                if not shields and same_gap_attempts >= 1 and (now - last_erase_s) >= 2.6:
                    # Reclaim spent ink proactively when a gap stays open or top-left ink pill is low (<25%)
                    h_i, w_i = rgb.shape[:2]
                    bar = rgb[int(h_i * 0.172) : int(h_i * 0.185), int(w_i * 0.095) : int(w_i * 0.265)]
                    low_bar = bool(bar.size and float(((bar[:, :, 2] > 180) & (bar[:, :, 1] > 160)).mean()) < 0.25)
                    if same_gap_attempts >= 2 or low_bar:
                        if await _erase_behind_strokes(rgb, gx0):
                            last_erase_s = time.monotonic()
                            same_gap_attempts = 0
                            last_draw_s = last_erase_s - 0.10
                            continue
                n_pts = 5
                pts = [
                    self.actor._norm_to_screen(
                        (gx0 + (gx1 - gx0) * i / (n_pts - 1), gy0 + (gy1 - gy0) * i / (n_pts - 1)),
                        self.region,
                    )
                    for i in range(n_pts)
                ]
                await self.move(pts[0])
                await client.button("left", True)
                try:
                    for p in pts[1:]:
                        if self.interrupted():
                            break
                        await self.move(p)
                        await asyncio.sleep(0.022)
                finally:
                    await client.button("left", False)
                drawn += 1
                last_draw_s = time.monotonic()
                if not shields:
                    last_bridge_info = (gx0, gy0, gx1, gy1)
                    stuck_repairs = 0
                recent_mid_xs.append((last_draw_s, mid_x))
                if drawn >= max_strokes:
                    break
        finally:
            await client.button("left", False)
            self.result.metrics.update(frames=frames, bridges=drawn)
        if not drawn and self.result.status == "ok":
            self.result.status = "timeout"

    async def match_color_row(self) -> None:
        """General visual matcher for a row of small target swatches above clickable color-cycling buttons.

        Detects saturated circular target indicators (upper band) and larger clickable buttons (lower band)
        left-to-right, then clicks each mismatched button until its core hue/RGB matches the corresponding target.
        """
        import cv2
        import numpy as np

        def _detect_row_pass(
            rgb: Any,
            *,
            y_fracs: tuple[float, float],
            x_fracs: tuple[float, float],
            sat_min: int,
            val_min: int,
            aspect_tol: float,
            small_range: tuple[int, int],
            big_min: int,
            close_k: int = 0,
        ) -> tuple[list[tuple[float, float, Any]], list[tuple[float, float, Any]]]:
            h, w = rgb.shape[:2]
            y0, y1 = int(h * y_fracs[0]), int(h * y_fracs[1])
            x0, x1 = int(w * x_fracs[0]), int(w * x_fracs[1])
            sub = rgb[y0:y1, x0:x1]
            if sub.size == 0:
                return [], []
            hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
            mask = ((hsv[:, :, 1] > sat_min) & (hsv[:, :, 2] > val_min)).astype(np.uint8)
            if close_k > 0:
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
            num, _lbl, stats, cents = cv2.connectedComponentsWithStats(mask)
            small: list[tuple[float, float, Any]] = []
            big: list[tuple[float, float, Any]] = []
            for i in range(1, num):
                area = int(stats[i, cv2.CC_STAT_AREA])
                cw, ch = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
                if cw < 12 or ch < 12 or abs(cw - ch) > max(cw, ch) * aspect_tol:
                    continue
                cx, cy = float(cents[i, 0]) + x0, float(cents[i, 1]) + y0
                rr = max(4, min(cw, ch) // 3)
                patch = rgb[max(0, int(cy - rr)) : min(h, int(cy + rr)), max(0, int(cx - rr)) : min(w, int(cx + rr))].astype(np.float32)
                sat = patch.max(axis=2) - patch.min(axis=2)
                valid = sat > 45
                col = patch[valid].mean(axis=0) if valid.any() else patch.mean(axis=(0, 1))
                # Store normalized circular HSV hue [0..180) so bulb glow/specular whiteness never skews matching
                hsv_p = cv2.cvtColor(np.uint8([[col.clip(0, 255).astype(np.uint8)]]), cv2.COLOR_RGB2HSV)[0, 0]
                hue_v = float(hsv_p[0])
                if small_range[0] <= area <= small_range[1]:
                    small.append((cx, cy, hue_v))
                elif area >= big_min:
                    big.append((cx, cy, hue_v))

            def _cluster_rows(items: list[tuple[float, float, Any]], tol_y: float = 18.0) -> list[list[tuple[float, float, Any]]]:
                if not items:
                    return []
                by_y = sorted(items, key=lambda t: t[1])
                rows: list[list[tuple[float, float, Any]]] = [[by_y[0]]]
                for it in by_y[1:]:
                    if abs(it[1] - rows[-1][-1][1]) <= tol_y:
                        rows[-1].append(it)
                    else:
                        rows.append([it])
                return [sorted(r, key=lambda t: t[0]) for r in rows]

            big_rows = _cluster_rows(big)
            if not big_rows:
                return [], []
            big_row = max(big_rows, key=lambda r: (len(r), r[0][1]))
            big_y = float(np.mean([t[1] for t in big_row]))
            # Filter small circles to horizontal row bands strictly above the bulb row (rejects header icons/emojis)
            small_rows = [r for r in _cluster_rows(small) if float(np.mean([t[1] for t in r])) < big_y - 40.0]
            if not small_rows:
                return [], big_row
            exact_matches = [r for r in small_rows if len(r) == len(big_row)]
            if exact_matches:
                small_row = max(exact_matches, key=lambda r: float(np.mean([t[1] for t in r])))
            else:
                small_row = max(small_rows, key=lambda r: (len(r), float(np.mean([t[1] for t in r]))))
            return small_row, big_row

        def _detect_row(rgb: Any) -> tuple[list[tuple[float, float, Any]], list[tuple[float, float, Any]]]:
            sm, bg = _detect_row_pass(
                rgb,
                y_fracs=(0.22, 0.78),
                x_fracs=(0.16, 0.84),
                sat_min=85,
                val_min=155,
                aspect_tol=0.45,
                small_range=(320, 2200),
                big_min=2800,
            )
            if sm and len(sm) == len(bg) and len(sm) >= 2:
                return sm, bg
            # Fallback pass for dim/low-sat bulbs, wide rows, specular white centers, or 2200..2800 area dead zone
            sm2, bg2 = _detect_row_pass(
                rgb,
                y_fracs=(0.18, 0.82),
                x_fracs=(0.10, 0.90),
                sat_min=55,
                val_min=115,
                aspect_tol=0.55,
                small_range=(280, 2250),
                big_min=2251,
                close_k=11,
            )
            if sm2 and len(sm2) == len(bg2) and len(sm2) >= 2:
                return sm2, bg2
            return sm, bg

        def _color_match(a: float, b: float) -> bool:
            d = abs(float(a) - float(b)) % 180.0
            return min(d, 180.0 - d) <= 12.0

        clicks = 0
        max_clicks = 32
        targets: list[tuple[float, float, Any]] = []
        bulbs: list[tuple[float, float, Any]] = []
        # Poll briefly in case match_color_row fired right during a fade/transition onto the color row
        wait_end = min(self.deadline, time.monotonic() + 2.5)
        while time.monotonic() < wait_end and not self.interrupted():
            rgb0, _, _ = await self.capture_rgb()
            targets, bulbs = _detect_row(rgb0)
            if targets and len(targets) == len(bulbs) and len(targets) >= 2:
                break
            await asyncio.sleep(0.08)
        if not targets or len(targets) != len(bulbs):
            self.result.status = "not_found"
            self.result.metrics.update(targets=len(targets), bulbs=len(bulbs))
            return

        client = self.actor.client
        for idx in range(len(targets)):
            t_col = targets[idx][2]
            bx, by, b_col = bulbs[idx]
            attempts = 0
            while not _color_match(t_col, b_col) and attempts < 6 and clicks < max_clicks and not self.interrupted():
                await self.move((int(round(bx)), int(round(by))))
                await client.button("left", True)
                await asyncio.sleep(0.025)
                await client.button("left", False)
                clicks += 1
                attempts += 1
                # Wait for Wayland compositor + CSS glow transition so we never read a stale pre-click bulb color
                await asyncio.sleep(0.24)
                rgb_n, _, _ = await self.capture_rgb()
                tgts_n, bulbs_n = _detect_row(rgb_n)
                if len(tgts_n) != len(targets) or len(bulbs_n) != len(bulbs):
                    break
                t_col = tgts_n[idx][2]
                bx, by, b_col = bulbs_n[idx]
        self.result.metrics.update(matched=len(targets), clicks=clicks)

    async def match_silhouettes(self) -> None:
        """General visual matcher dragging colored bottom icon cards onto matching gray top silhouettes.

        Detects saturated rectangular cards in the lower band, isolates each card icon against its
        smooth gradient background, isolates each neutral-gray silhouette directly above it, solves
        optimal one-to-one pairing via soft-blur IoU + cosine similarity (Hungarian assignment), and
        drags every card onto its matched silhouette in a single fast pass.
        """
        import cv2
        import numpy as np
        from .tracking import _hungarian_min_cost

        def _pad_sq(crop: Any, size: int = 48) -> Any:
            ch, cw = crop.shape
            side = max(ch, cw)
            sq = np.zeros((side, side), np.uint8)
            oy, ox = (side - ch) // 2, (side - cw) // 2
            sq[oy : oy + ch, ox : ox + cw] = crop
            return cv2.resize(sq.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)

        def _extract_pairs(rgb: Any) -> tuple[list[tuple[int, int, int, int]], list[Any], list[Any]]:
            h, w = rgb.shape[:2]
            y0b, y1b, x0, x1 = int(h * 0.62), int(h * 0.89), int(w * 0.14), int(w * 0.86)
            sub_b = rgb[y0b:y1b, x0:x1]
            if sub_b.size == 0:
                return [], [], []
            hsv_b = cv2.cvtColor(sub_b, cv2.COLOR_RGB2HSV)
            card_m = ((hsv_b[:, :, 1] > 70) & (hsv_b[:, :, 2] > 95)).astype(np.uint8)
            card_m = cv2.morphologyEx(card_m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            n, _lbl, st, _ct = cv2.connectedComponentsWithStats(card_m)
            cards: list[tuple[int, int, int, int]] = []
            for i in range(1, n):
                a = int(st[i, cv2.CC_STAT_AREA])
                cw, ch = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
                if a > 5000 and ch > 100 and cw > 60:
                    cards.append((x0 + int(st[i, cv2.CC_STAT_LEFT]), y0b + int(st[i, cv2.CC_STAT_TOP]), cw, ch))
            cards.sort(key=lambda b: b[0])
            if len(cards) < 2:
                return [], [], []
            cm: list[Any] = []
            sm: list[Any] = []
            y0t, y1t = int(h * 0.345), int(h * 0.560)
            for bx, by, bw, bh in cards:
                px, py = max(6, bw // 10), max(12, bh // 7)
                cp = rgb[by + py : by + bh - py, bx + px : bx + bw - px]
                if cp.size == 0:
                    return [], [], []
                bg_row = np.median(np.concatenate([cp[:, :4, :], cp[:, -4:, :]], axis=1).astype(np.float32), axis=1)
                diff = np.linalg.norm(cp.astype(np.float32) - bg_row[:, None, :], axis=2)
                cmask = (diff > 36.0).astype(np.uint8)
                cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                ys, xs = np.where(cmask > 0)
                cm.append(_pad_sq(cmask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]) if xs.size >= 50 else np.zeros((48, 48), np.float32))

                spx = max(12, bw // 7)
                sp = rgb[y0t:y1t, bx + spx : bx + bw - spx]
                if sp.size == 0:
                    return [], [], []
                shsv = cv2.cvtColor(sp, cv2.COLOR_RGB2HSV)
                slum = sp.mean(axis=2).astype(np.float32)
                bg_l = float(np.percentile(slum, 25))
                smask = ((shsv[:, :, 1] < 58) & (slum > bg_l + 18.0)).astype(np.uint8)
                smask = cv2.morphologyEx(smask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                sys_i, sxs_i = np.where(smask > 0)
                sm.append(_pad_sq(smask[sys_i.min() : sys_i.max() + 1, sxs_i.min() : sxs_i.max() + 1]) if sxs_i.size >= 40 else np.zeros((48, 48), np.float32))
            return cards, cm, sm

        def _sim(a: Any, b: Any) -> float:
            ab = cv2.GaussianBlur(a, (5, 5), 1.3)
            bb = cv2.GaussianBlur(b, (5, 5), 1.3)
            na, nb = float(np.linalg.norm(ab)), float(np.linalg.norm(bb))
            cos = float(np.sum(ab * bb) / (na * nb)) if na > 1e-4 and nb > 1e-4 else 0.0
            inter = float(np.sum(np.minimum(a, b)))
            union = float(np.sum(np.maximum(a, b)))
            iou = inter / union if union > 1e-4 else 0.0
            return 0.50 * iou + 0.50 * cos

        cards: list[tuple[int, int, int, int]] = []
        cm: list[Any] = []
        sm: list[Any] = []
        slot_cy = 0
        # Park pointer off the card/slot area so the cursor never corrupts icon masks
        await self.move((10, 10))
        await asyncio.sleep(0.05)
        wait_end = min(self.deadline, time.monotonic() + 2.5)
        while time.monotonic() < wait_end and not self.interrupted():
            rgb0, _, _ = await self.capture_rgb()
            slot_cy = int(round(rgb0.shape[0] * 0.452))
            cards, cm, sm = _extract_pairs(rgb0)
            if len(cards) >= 2:
                # Settle briefly so CSS entrance fade finishes before computing silhouette masks
                await asyncio.sleep(0.18)
                rgb0, _, _ = await self.capture_rgb()
                cards2, cm2, sm2 = _extract_pairs(rgb0)
                if len(cards2) >= len(cards):
                    cards, cm, sm = cards2, cm2, sm2
                break
            await asyncio.sleep(0.08)
        if len(cards) < 2:
            self.result.status = "not_found"
            self.result.metrics.update(cards=len(cards))
            return

        n = len(cards)
        cost = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                cost[i, j] = 1.0 - _sim(cm[i], sm[j])
        pairs = _hungarian_min_cost(cost)
        client = self.actor.client
        dragged = 0
        for ci, sj in sorted(pairs):
            if self.interrupted():
                break
            bx, by, bw, bh = cards[ci]
            sx_b, _sy_b, sw_b, _sh_b = cards[sj]
            p_src = (bx + bw // 2, by + bh // 2)
            p_dst = (sx_b + sw_b // 2, slot_cy)
            await self.move(p_src)
            await client.button("left", True)
            await asyncio.sleep(0.03)
            try:
                for step_i in range(1, 6):
                    if self.interrupted():
                        break
                    u = step_i / 5.0
                    await self.move((int(round(p_src[0] + (p_dst[0] - p_src[0]) * u)), int(round(p_src[1] + (p_dst[1] - p_src[1]) * u))))
                    await asyncio.sleep(0.018)
            finally:
                await client.button("left", False)
            dragged += 1
            await asyncio.sleep(0.09)
        self.result.metrics.update(matched=n, dragged=dragged)

    async def solve_schedule_grid(self) -> None:
        """General visual constraint-grid solver: inspects each tray item's notes panel, solves placement, and submits.

        Detects colored stage header columns, left-hand time row labels, circular bottom tray badges,
        and the corner orange submit checkmark. Clicks each badge sequentially to read its right-side
        constraint panel (required/forbidden time chips with red diagonal strike detection + colored
        stage pills), runs an exact backtracking CSP assignment placing every badge into an open
        constraint-satisfying cell, verifies tray clearance, and clicks the checkmark button.
        """
        import re as _re

        import cv2
        import numpy as np
        from PIL import Image

        from .fast_ocr import get_fast_ocr

        ocr_inst = getattr(self.actor, "_fast_ocr", None)
        if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
            ocr_inst = get_fast_ocr()

        def _ocr_crop(arr: Any, scale: int = 2) -> str:
            if ocr_inst is None or not getattr(ocr_inst, "available", False) or arr.size == 0:
                return ""
            im = Image.fromarray(arr, mode="RGB")
            if scale > 1:
                im = im.resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            return str(ocr_inst.extract_text(buf.getvalue()) or "").strip()

        def _detect_grid(rgb: Any) -> tuple[list[tuple[int, int, int, str]], list[tuple[int, str]], list[tuple[int, int]], tuple[int, int] | None]:
            h, w = rgb.shape[:2]
            hy0, hy1, hx0, hx1 = int(h * 0.25), int(h * 0.37), int(w * 0.22), int(w * 0.76)
            hdr = rgb[hy0:hy1, hx0:hx1]
            rr, gg, bb = hdr[:, :, 0].astype(np.int16), hdr[:, :, 1].astype(np.int16), hdr[:, :, 2].astype(np.int16)
            stage_masks = {
                "sun": ((rr > 215) & (gg > 140) & (bb < 95)).astype(np.uint8),
                "moon": ((bb > 205) & ((bb - rr) > 60)).astype(np.uint8),
                "star": ((rr > 205) & (bb > 130) & (gg < 155)).astype(np.uint8),
            }
            cols: list[tuple[int, int, int, str]] = []
            for sname, m in stage_masks.items():
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                n, _lbl, st, _ct = cv2.connectedComponentsWithStats(m)
                for i in range(1, n):
                    if int(st[i, cv2.CC_STAT_AREA]) > 2500 and int(st[i, cv2.CC_STAT_WIDTH]) > 80:
                        cols.append((hx0 + int(st[i, 0]) + int(st[i, 2]) // 2, hy0 + int(st[i, 1]) + int(st[i, 3]) // 2, int(st[i, 2]), sname))
            cols.sort(key=lambda c: c[0])
            if not cols:
                return [], [], [], None

            tx1 = max(20, cols[0][0] - cols[0][2] // 2 - 6)
            tx0 = max(0, tx1 - int(w * 0.12))
            ty0, ty1 = int(h * 0.36), int(h * 0.82)
            t_sub = rgb[ty0:ty1, tx0:tx1]
            t_br = (t_sub.mean(axis=2) > 165).astype(np.uint8)
            row_sum = t_br.sum(axis=1)
            rows: list[tuple[int, str]] = []
            in_r = False
            ry_s = 0
            for y, v in enumerate(row_sum):
                if v >= 10 and not in_r:
                    in_r = True
                    ry_s = y
                elif v < 10 and in_r:
                    if y - ry_s >= 10:
                        cy = ty0 + (ry_s + y) // 2
                        crop = t_sub[max(0, ry_s - 6) : min(t_sub.shape[0], y + 6), :]
                        txt = _ocr_crop(crop, scale=2)
                        m_h = _re.search(r"(18|20|22|00|02|16|14)", txt)
                        rows.append((cy, m_h.group(1) if m_h else txt))
                    in_r = False
            if in_r and len(row_sum) - ry_s >= 10:
                cy = ty0 + (ry_s + len(row_sum)) // 2
                crop = t_sub[max(0, ry_s - 6) : len(row_sum), :]
                txt = _ocr_crop(crop, scale=2)
                m_h = _re.search(r"(18|20|22|00|02|16|14)", txt)
                rows.append((cy, m_h.group(1) if m_h else txt))

            by0, by1, bx0, bx1 = int(h * 0.80), int(h * 0.93), int(w * 0.24), int(w * 0.76)
            b_sub = rgb[by0:by1, bx0:bx1]
            lum = b_sub.mean(axis=2)
            bg_l = float(np.percentile(lum, 20))
            mid = lum[int(b_sub.shape[0] * 0.30) : int(b_sub.shape[0] * 0.72), :]
            col_on = (mid > bg_l + 55.0).mean(axis=0) > 0.35
            badges: list[tuple[int, int]] = []
            in_b = False
            sx = 0
            for x, v in enumerate(col_on):
                if v and not in_b:
                    in_b = True
                    sx = x
                elif not v and in_b:
                    bw = x - sx
                    if 40 <= bw <= 115:
                        badges.append((bx0 + (sx + x) // 2, by0 + b_sub.shape[0] // 2))
                    elif bw > 115:
                        k = max(2, int(round(bw / 86.0)))
                        for j in range(k):
                            badges.append((bx0 + int(sx + (j + 0.5) * bw / k), by0 + b_sub.shape[0] // 2))
                    in_b = False
            if in_b and len(col_on) - sx >= 40:
                bw = len(col_on) - sx
                badges.append((bx0 + (sx + len(col_on)) // 2, by0 + b_sub.shape[0] // 2))

            sy0, sy1, sx0, sx1 = int(h * 0.78), int(h * 0.93), int(w * 0.76), int(w * 0.92)
            s_sub = rgb[sy0:sy1, sx0:sx1]
            sm = (s_sub[:, :, 0].astype(np.int16) > 215) & (s_sub[:, :, 1].astype(np.int16) > 130) & (s_sub[:, :, 2].astype(np.int16) < 90)
            ys, xs = np.where(sm)
            submit_xy = (sx0 + int(xs.mean()), sy0 + int(ys.mean())) if xs.size > 500 else None
            return cols, rows, badges, submit_xy

        def _badge_vec(rgb: Any, cx: int, cy: int, r: int = 28) -> Any:
            crop = rgb[max(0, cy - r) : cy + r, max(0, cx - r) : cx + r]
            if crop.size == 0:
                return np.zeros((320, 3), dtype=np.float32)
            small = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
            yy, xx = np.ogrid[:24, :24]
            mask = (xx - 11.5) ** 2 + (yy - 11.5) ** 2 <= 10.5**2
            return small[mask]

        def _parse_notes(rgb: Any, badge_vecs: list[Any]) -> dict[str, Any]:
            h, w = rgb.shape[:2]
            ny0, ny1, nx0, nx1 = int(h * 0.31), int(h * 0.74), int(w * 0.72), int(w * 0.92)
            notes = rgb[ny0:ny1, nx0:nx1]
            res: dict[str, Any] = {
                "req_times": set(),
                "forb_times": set(),
                "req_stages": set(),
                "forb_stages": set(),
                "rels": [],  # list of (direction, exact_k_or_None, target_badge_idx, negated)
            }
            if notes.size == 0:
                return res
            rr, gg, bb = notes[:, :, 0].astype(np.int16), notes[:, :, 1].astype(np.int16), notes[:, :, 2].astype(np.int16)
            red_m = (rr > 185) & ((rr - gg) > 95) & ((rr - bb) > 95)
            # Split notes vertically into chip bands so a slash on a time chip never poisons a stage pill below it
            row_act = ((notes.mean(axis=2) > 95) | red_m).sum(axis=1) > 10
            bands: list[tuple[int, int]] = []
            in_a = False
            a0 = 0
            for yi, v in enumerate(row_act):
                if v and not in_a:
                    in_a = True
                    a0 = yi
                elif not v and in_a:
                    if yi - a0 >= 14:
                        bands.append((a0, yi))
                    in_a = False
            if in_a and len(row_act) - a0 >= 14:
                bands.append((a0, len(row_act)))

            _hr_re = _re.compile(r"\b(18|20|22|00|02|16|14)\s*[:.]?\s*(?:00|50|60|80)\b", _re.I)

            def _norm_digits(s: str) -> str:
                return s.lower().translate(str.maketrans({"o": "0", "z": "2", "s": "5", "i": "1", "l": "1"}))

            for y0b, y1b in bands:
                band = notes[y0b:y1b, :]
                br, bg, bbl = band[:, :, 0].astype(np.int16), band[:, :, 1].astype(np.int16), band[:, :, 2].astype(np.int16)
                b_red = (br > 185) & ((br - bg) > 95) & ((br - bbl) > 95)
                has_slash = int(np.count_nonzero(b_red)) >= 120
                sun_n = int(np.count_nonzero((br > 215) & (bg > 140) & (bbl < 95)))
                moon_n = int(np.count_nonzero((bbl > 205) & ((bbl - br) > 60)))
                star_n = int(np.count_nonzero((br > 205) & (bbl > 130) & (bg < 155)))
                stage_hit = ""
                if sun_n > 1000:
                    stage_hit = "sun"
                elif moon_n > 1000:
                    stage_hit = "moon"
                elif star_n > 1000:
                    stage_hit = "star"
                if stage_hit:
                    if has_slash:
                        res["forb_stages"].add(stage_hit)
                    else:
                        res["req_stages"].add(stage_hit)
                    continue
                # Inpaint diagonal red slash cleanly to local pill background before 3x OCR,
                # and match only the leading hour digits of HH:MM so ':00' is never parsed as midnight!
                clean = cv2.inpaint(band, b_red.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA) if b_red.any() else band
                hits_hr = _hr_re.findall(_norm_digits(_ocr_crop(clean, scale=3)))
                if not hits_hr and b_red.any():
                    hits_hr = _hr_re.findall(_norm_digits(_ocr_crop(band, scale=3)))
                for hr in hits_hr:
                    if has_slash:
                        res["forb_times"].add(hr)
                    else:
                        res["req_times"].add(hr)

            # Parse ALL relative constraints ('before'/'after'/'exactly K slot(s) before/after [badge icon]')
            # by finding each circular badge icon blob inside notes (excluding header & stage pills),
            # then OCR'ing the dark-background text strictly to its left or above it without icon glare.
            if badge_vecs:
                rel_y0 = int(h * 0.36)
                sub_i = rgb[rel_y0:ny1, nx0:nx1]
                if sub_i.size:
                    ihsv = cv2.cvtColor(sub_i, cv2.COLOR_RGB2HSV)
                    cm = ((ihsv[:, :, 1] > 45) & (ihsv[:, :, 2] > 120)).astype(np.uint8)
                    cm = cv2.morphologyEx(cm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                    ni, _il, ist, _ic = cv2.connectedComponentsWithStats(cm)
                    icons: list[tuple[int, int, int, int]] = []
                    for ii in range(1, ni):
                        a = int(ist[ii, cv2.CC_STAT_AREA])
                        cw_i, ch_i = int(ist[ii, cv2.CC_STAT_WIDTH]), int(ist[ii, cv2.CC_STAT_HEIGHT])
                        if 400 <= a <= 3200 and 22 <= cw_i <= 65 and 22 <= ch_i <= 65 and abs(cw_i - ch_i) <= 14:
                            icons.append((
                                nx0 + int(ist[ii, 0]) + cw_i // 2,
                                rel_y0 + int(ist[ii, 1]) + ch_i // 2,
                                cw_i,
                                ch_i,
                            ))
                    icons.sort(key=lambda it: it[1])
                    for icx, icy, cw_i, ch_i in icons:
                        ir = max(12, min(cw_i, ch_i) // 2)
                        # Check red diagonal slash strictly over this relative-constraint card
                        card = rgb[max(ny0, icy - ir - 52) : min(ny1, icy + ir + 8), nx0:nx1]
                        cr, cg, cb = card[:, :, 0].astype(np.int16), card[:, :, 1].astype(np.int16), card[:, :, 2].astype(np.int16)
                        c_red = (cr > 185) & ((cr - cg) > 95) & ((cr - cb) > 95)
                        negated = int(np.count_nonzero(c_red)) >= 120
                        # 1) Inline text strictly left of icon (e.g. "Before [icon]")
                        left_crop = rgb[max(ny0, icy - ir - 4) : min(ny1, icy + ir + 4), nx0 : max(nx0 + 1, icx - ir - 4)]
                        # 2) Stacked text strictly above icon (e.g. "Exactly 3 slot(s)\nbefore")
                        above_crop = rgb[max(ny0, icy - ir - 56) : max(ny0 + 1, icy - ir - 2), nx0:nx1]
                        txt_parts: list[str] = []
                        if above_crop.shape[0] >= 12 and above_crop.shape[1] >= 20:
                            txt_parts.append(_ocr_crop(above_crop, scale=3))
                        if left_crop.shape[0] >= 12 and left_crop.shape[1] >= 24:
                            txt_parts.append(_ocr_crop(left_crop, scale=3))
                        ntxt = " ".join(txt_parts).replace("\n", " ").lower()
                        m_dir = _re.search(r"\b(before|after|bef\w*|aft\w*)\b", ntxt)
                        if not m_dir:
                            continue
                        direction = "before" if m_dir.group(1).startswith("bef") else "after"
                        exact_k: int | None = None
                        m_ex = _re.search(r"ex\w*\s*([1-9il|])", ntxt)
                        if m_ex:
                            ch_k = m_ex.group(1)
                            exact_k = 1 if ch_k in ("i", "l", "|") else int(ch_k)
                        iv = _badge_vec(rgb, icx, icy, r=ir)
                        best_j = int(np.argmin([float(np.mean(np.abs(iv - bv))) for bv in badge_vecs]))
                        res["rels"].append((direction, exact_k, best_j, negated))
            return res

        cols: list[tuple[int, int, int, str]] = []
        rows: list[tuple[int, str]] = []
        badges: list[tuple[int, int]] = []
        submit_xy: tuple[int, int] | None = None
        await self.move((10, 10))
        await asyncio.sleep(0.05)
        wait_end = min(self.deadline, time.monotonic() + 2.5)
        while time.monotonic() < wait_end and not self.interrupted():
            rgb0, _, _ = await self.capture_rgb()
            cols, rows, badges, submit_xy = _detect_grid(rgb0)
            if len(cols) >= 2 and len(rows) >= 2 and len(badges) >= 2:
                break
            await asyncio.sleep(0.08)
        if not cols or not rows or not badges:
            self.result.status = "not_found"
            self.result.metrics.update(cols=len(cols), rows=len(rows), badges=len(badges))
            return

        client = self.actor.client
        # Snapshot clean circular RGB signatures for every tray badge BEFORE clicking so relative constraints match 100%
        rgb_base, _, _ = await self.capture_rgb()
        badge_vecs = [_badge_vec(rgb_base, bx, by, r=28) for bx, by in badges]
        constraints: list[dict[str, Any]] = []
        for bx, by in badges:
            if self.interrupted():
                break
            await self.move((bx, by))
            await client.button("left", True)
            await asyncio.sleep(0.025)
            await client.button("left", False)
            await asyncio.sleep(0.16)
            await self.move((10, 10))
            await asyncio.sleep(0.04)
            rgb_n, _, _ = await self.capture_rgb()
            constraints.append(_parse_notes(rgb_n, badge_vecs))

        slots: list[tuple[int, int, str, str]] = [
            (c_x, r_y, r_hr, s_name)
            for c_x, _c_y, _c_w, s_name in cols
            for r_y, r_hr in rows
        ]
        row_idx_by_hr = {r_hr: ri for ri, (_ry, r_hr) in enumerate(rows)}
        n_b = len(badges)
        n_s = len(slots)

        def _pen(bi: int, si: int) -> int:
            con = constraints[bi]
            hr, stg = slots[si][2], slots[si][3]
            p = 0
            if con["req_times"] and hr not in con["req_times"]:
                p += 10
            if hr in con["forb_times"]:
                p += 10
            if con["req_stages"] and stg not in con["req_stages"]:
                p += 10
            if stg in con["forb_stages"]:
                p += 10
            return p

        def _rel_pen(bi: int, si: int) -> int:
            ri_b = row_idx_by_hr.get(slots[si][2], -1)
            if ri_b < 0:
                return 0
            p = 0
            # Outgoing constraints from bi -> bj
            for rel_t in constraints[bi].get("rels", []):
                direction, exact_k, bj = rel_t[0], rel_t[1], rel_t[2]
                negated = bool(rel_t[3]) if len(rel_t) > 3 else False
                if bj in cur_assign and bj != bi:
                    ri_j = row_idx_by_hr.get(slots[cur_assign[bj]][2], -1)
                    if ri_j >= 0:
                        diff_r = ri_j - ri_b
                        if direction == "before":
                            ok = (diff_r == exact_k) if exact_k is not None else (diff_r > 0)
                        else:
                            ok = (-diff_r == exact_k) if exact_k is not None else (diff_r < 0)
                        if negated:
                            ok = not ok
                        if not ok:
                            p += 14
            # Incoming constraints from already-assigned bk -> bi
            for bk, sk in cur_assign.items():
                if bk == bi:
                    continue
                ri_k = row_idx_by_hr.get(slots[sk][2], -1)
                if ri_k < 0:
                    continue
                for rel_t in constraints[bk].get("rels", []):
                    direction, exact_k, bj = rel_t[0], rel_t[1], rel_t[2]
                    negated = bool(rel_t[3]) if len(rel_t) > 3 else False
                    if bj == bi:
                        diff_r = ri_b - ri_k
                        if direction == "before":
                            ok = (diff_r == exact_k) if exact_k is not None else (diff_r > 0)
                        else:
                            ok = (-diff_r == exact_k) if exact_k is not None else (diff_r < 0)
                        if negated:
                            ok = not ok
                        if not ok:
                            p += 14
            return p

        # Order most-constrained items first for instant optimal CSP backtracking (<1 ms)
        order = sorted(
            range(n_b),
            key=lambda bi: (
                len(constraints[bi]["req_times"]) * 3
                + len(constraints[bi]["req_stages"]) * 3
                + len(constraints[bi].get("rels", [])) * 3
                + len(constraints[bi]["forb_times"])
                + len(constraints[bi]["forb_stages"])
            ),
            reverse=True,
        )
        best_cost = 10**9
        best_assign: dict[int, int] = {}
        cur_assign: dict[int, int] = {}
        used: set[int] = set()
        nodes = 0

        def _dfs(pos: int, acc: int) -> None:
            nonlocal best_cost, best_assign, nodes
            nodes += 1
            if acc >= best_cost or nodes > 12000:
                return
            if pos == n_b:
                best_cost = acc
                best_assign = dict(cur_assign)
                return
            bi = order[pos]
            cands = sorted((si for si in range(n_s) if si not in used), key=lambda si: _pen(bi, si) + _rel_pen(bi, si))
            for si in cands:
                p = _pen(bi, si) + _rel_pen(bi, si)
                if acc + p >= best_cost:
                    break
                used.add(si)
                cur_assign[bi] = si
                _dfs(pos + 1, acc + p)
                cur_assign.pop(bi, None)
                used.remove(si)
                if best_cost == 0:
                    return

        _dfs(0, 0)
        if len(best_assign) < n_b:
            used_fb: set[int] = set()
            for bi in range(n_b):
                if bi not in best_assign:
                    si = next((s_i for s_i in range(n_s) if s_i not in used_fb), 0)
                    best_assign[bi] = si
                    used_fb.add(si)

        # Also deselect the last inspected badge so placement clicks always select cleanly
        if not self.interrupted():
            await self.move((160, 260))
            await client.button("left", True)
            await asyncio.sleep(0.02)
            await client.button("left", False)
            await asyncio.sleep(0.04)

        placed = 0
        # Because removing a badge re-centers the bottom tray AND the DOM flight/slide animation
        # takes ~200-350 ms, wait until BOTH (a) badge count drops to <= n_b - bi AND
        # (b) rem_badges[0][0] stops sliding (|dx| <= 4 px across consecutive reads) so we click
        # dead-center instead of hitting the old gap mid-transition!
        for bi in range(n_b):
            if self.interrupted():
                break
            expected_rem = n_b - bi
            rem_badges: list[tuple[int, int]] = []
            prev_bx: int | None = None
            stable_n = 0
            poll_end = min(self.deadline, time.monotonic() + (0.25 if bi == 0 else 0.70))
            while not self.interrupted():
                rgb_p, _, _ = await self.capture_rgb()
                _, _, rem_badges, _ = _detect_grid(rgb_p)
                if len(rem_badges) <= expected_rem and rem_badges:
                    cur_bx = int(rem_badges[0][0])
                    if bi == 0:
                        break
                    if prev_bx is not None and abs(cur_bx - prev_bx) <= 4:
                        stable_n += 1
                        if stable_n >= 1:
                            break
                    else:
                        stable_n = 0
                    prev_bx = cur_bx
                elif not rem_badges and time.monotonic() >= poll_end:
                    break
                if time.monotonic() >= poll_end:
                    break
                await asyncio.sleep(0.04)
            if not rem_badges:
                break
            bx, by = rem_badges[0]
            sx, sy = slots[best_assign[bi]][0], slots[best_assign[bi]][1]
            await self.move((bx, by))
            await client.button("left", True)
            await asyncio.sleep(0.030)
            await client.button("left", False)
            await asyncio.sleep(0.085)
            await self.move((sx, sy))
            await client.button("left", True)
            await asyncio.sleep(0.030)
            await client.button("left", False)
            await asyncio.sleep(0.20)
            placed += 1

        # Verify tray is empty before submitting; place any remaining unplaced badge into an open slot
        used_slots = {best_assign[i] for i in range(min(placed, n_b)) if i in best_assign}
        for _retry in range(n_b):
            if self.interrupted():
                break
            rgb_chk, _, _ = await self.capture_rgb()
            _, _, rem_b, _ = _detect_grid(rgb_chk)
            if not rem_b:
                break
            open_si = next((si for si in range(n_s) if si not in used_slots), None)
            if open_si is None:
                break
            bx, by = rem_b[0]
            sx, sy = slots[open_si][0], slots[open_si][1]
            await self.move((bx, by))
            await client.button("left", True)
            await asyncio.sleep(0.030)
            await client.button("left", False)
            await asyncio.sleep(0.085)
            await self.move((sx, sy))
            await client.button("left", True)
            await asyncio.sleep(0.030)
            await client.button("left", False)
            await asyncio.sleep(0.24)
            used_slots.add(open_si)
            placed += 1

        if submit_xy is not None and not self.interrupted():
            await asyncio.sleep(0.10)
            await self.move(submit_xy)
            await client.button("left", True)
            await asyncio.sleep(0.03)
            await client.button("left", False)
        self.result.metrics.update(badges=n_b, placed=placed, penalty=best_cost, submitted=submit_xy is not None)

    async def sort_topview(self) -> None:
        """60 FPS orthographic top-view visual-servo pick-and-place sorting controller.

        Generic controller for 3D manipulation apps that expose a right-side orthographic
        top-down drag viewport with a horizontal moving track/belt, colored items, labeled
        destination bins (A/B/C), color-to-bin rule pills (which may hide after an initial
        reveal window), and an Open/Closed + Height readout:
        - Auto-calibrates the neutral orthographic panel, dark belt bounds, and A/B/C bin centers.
        - Caches dot-anchored color->bin rules at the start of every round before they hide.
        - Tracks moving items & belt speed, listens for live spoken reroute/hold commands,
          leads the gripper over the target item, lowers with S until the crosshair turns green
          (or low clearance), closes with Space, lifts with W, carries to the target bin
          (respecting any temporary spoken override), lowers briefly, and releases with Space.
        """
        import re as _re
        import numpy as np
        from PIL import Image
        from .fast_ocr import get_fast_ocr

        client = self.actor.client
        ocr_inst = getattr(self.actor, "_fast_ocr", None)
        if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
            ocr_inst = get_fast_ocr()
        _, w_key = parse_key_spec("w")
        _, s_key = parse_key_spec("s")
        _, space_key = parse_key_spec("space")
        if w_key is None or s_key is None or space_key is None:
            raise ValueError("sort_topview requires w, s, and space key codes")

        max_drops = max(1, min(120, int(self.step.repeat or 60)))
        frames = drops = 0
        cur_level = ""
        cached_rules: dict[str, str] = {}
        last_ocr_s = 0.0
        last_status_s = 0.0
        status_open: bool | None = None
        status_holding = False
        height_cm: int | None = None
        geom: dict[str, Any] | None = None

        await_override = False
        override_bin: str | None = None
        override_wait_started = 0.0
        last_speech_recv = 0.0
        prev_item_xs: dict[str, tuple[float, float]] = {}
        est_vx_px_s = 12.0
        prev_item_luma: dict[str, float] = {}
        flash_first_color: str | None = None
        flash_watch_until = 0.0

        def _find_topview_geom(rgb: Any) -> dict[str, Any] | None:
            h, w = rgb.shape[:2]
            if h < 200 or w < 300:
                return None
            rx0, rx1 = int(w * 0.68), int(w * 0.99)
            ry0, ry1 = int(h * 0.38), int(h * 0.78)
            sub = rgb[ry0:ry1, rx0:rx1]
            light = (sub[:, :, 0] > 210) & (sub[:, :, 1] > 210) & (sub[:, :, 2] > 210)
            lrows = np.where(light.mean(axis=1) > 0.50)[0]
            if len(lrows) < max(40, int(h * 0.075)):
                return None
            py0, py1 = int(lrows[0]) + ry0, int(lrows[-1]) + ry0
            lcols = np.where(light[lrows[0] : lrows[-1] + 1, :].mean(axis=0) > 0.35)[0]
            if len(lcols) < max(80, int(w * 0.09)):
                return None
            px0, px1 = int(lcols[0]) + rx0, int(lcols[-1]) + rx0
            panel = rgb[py0:py1, px0:px1]
            dark = panel.max(axis=2) < 95
            brows = np.where(dark.mean(axis=1) > 0.40)[0]
            if len(brows) < 8:
                return None
            by0, by1 = int(brows[0]) + py0, int(brows[-1]) + py0
            ph = max(1, py1 - py0)
            bh = by1 - by0
            # Reject corrupted mid-transition belt detections (must sit below the robot base and match belt thickness)
            if bh < 18 or bh > int(ph * 0.48) or by0 < py0 + int(ph * 0.22) or by0 > py0 + int(ph * 0.68):
                return None
            bcols = np.where(dark[brows[0] : brows[-1] + 1, :].mean(axis=0) > 0.40)[0]
            if len(bcols) < 50:
                return None
            bx0, bx1 = int(bcols[0]) + px0, int(bcols[-1]) + px0
            # Locate 3 destination bin labels below the belt
            bins: dict[str, tuple[int, int]] = {}
            bl_y0 = min(py1 - 2, by1 + max(10, int((py1 - by1) * 0.16)))
            bl_y1 = max(bl_y0 + 1, py1 - max(4, int((py1 - by1) * 0.06)))
            below = rgb[bl_y0:bl_y1, bx0:bx1]
            if below.size:
                dlet = below.mean(axis=2) < 205
                cs = dlet.sum(axis=0) > max(3, int(below.shape[0] * 0.10))
                runs: list[tuple[int, int]] = []
                st_i: int | None = None
                for xi in range(len(cs)):
                    if cs[xi] and st_i is None:
                        st_i = xi
                    elif not cs[xi] and st_i is not None:
                        if xi - st_i >= 2:
                            runs.append((st_i + bx0, xi - 1 + bx0))
                        st_i = None
                if st_i is not None and len(cs) - st_i >= 2:
                    runs.append((st_i + bx0, len(cs) - 1 + bx0))
                # Merge split glyphs (e.g. faded "C" split into two strokes) within 8px
                merged: list[tuple[int, int]] = []
                for a, b in runs:
                    if merged and a - merged[-1][1] <= 8:
                        merged[-1] = (merged[-1][0], b)
                    else:
                        merged.append((a, b))
                runs = merged
                if len(runs) == 3:
                    ry_vals = np.where(dlet.any(axis=1))[0]
                    bin_y = bl_y0 + int(ry_vals.mean()) if len(ry_vals) else (by1 + py1) // 2
                    for lbl, (a, b) in zip(("A", "B", "C"), runs):
                        bins[lbl] = ((a + b) // 2, bin_y)
            if len(bins) != 3:
                bw = bx1 - bx0
                by_def = by1 + int((py1 - by1) * 0.50)
                bins = {
                    "A": (bx0 + int(bw * 0.29), by_def),
                    "B": (bx0 + int(bw * 0.50), by_def),
                    "C": (bx0 + int(bw * 0.70), by_def),
                }
            return {"panel": (px0, py0, px1, py1), "belt": (bx0, by0, bx1, by1), "bins": bins}

        def _crop_jpeg(arr: Any, scale: int = 1) -> bytes:
            im = Image.fromarray(arr, mode="RGB")
            if scale > 1:
                im = im.resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            return buf.getvalue()

        def _read_rules_and_level(rgb: Any, py1: int) -> tuple[str, dict[str, str]]:
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return "", {}
            h, w = rgb.shape[:2]
            lvl_crop = rgb[int(h * 0.11) : int(h * 0.18), int(w * 0.02) : int(w * 0.20)]
            lvl_txt = ocr_inst.extract_text(_crop_jpeg(lvl_crop)) if lvl_crop.size else ""
            m_lv = _re.search(r"\bl\s*([1-9sio])\b", lvl_txt, _re.I)
            _lv_map = {"s": "5", "i": "1", "o": "0"}
            lv_ch = _lv_map.get(m_lv.group(1).lower(), m_lv.group(1)) if m_lv else ""
            lvl = f"L{lv_ch}" if lv_ch in "123456789" else ""
            rcrop = rgb[py1 : min(int(h * 0.92), py1 + int(h * 0.19)), int(w * 0.70) : int(w * 0.99)]
            rules: dict[str, str] = {}
            if rcrop.size:
                import cv2

                panel_txt = ocr_inst.extract_text(_crop_jpeg(rcrop)).lower()
                if "hidden" in panel_txt or "from memory" in panel_txt:
                    return lvl, {}
                rr = rcrop[:, :, 0].astype(np.int16)
                gg = rcrop[:, :, 1].astype(np.int16)
                bb = rcrop[:, :, 2].astype(np.int16)
                masks = {
                    "red": (rr > 165) & ((rr - gg) > 70) & ((rr - bb) > 70),
                    "blue": (bb > 165) & ((bb - rr) > 70) & ((bb - gg) > 15),
                    "green": (gg > 150) & ((gg - rr) > 45) & ((gg - bb) > 35),
                    "yellow": (rr > 155) & (gg > 135) & (bb < 130) & ((rr - bb) > 55) & ((gg - bb) > 45),
                }
                for cname, m in masks.items():
                    # Require a compact circular color dot (rejects thin lines of yellow warning text).
                    num, _lbl, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8))
                    best_dot: tuple[int, int, int] | None = None
                    for idx_c in range(1, num):
                        area_c = int(stats[idx_c, cv2.CC_STAT_AREA])
                        cw_c = int(stats[idx_c, cv2.CC_STAT_WIDTH])
                        ch_c = int(stats[idx_c, cv2.CC_STAT_HEIGHT])
                        if area_c < 90 or cw_c < 8 or ch_c < 8:
                            continue
                        aspect = max(cw_c / float(ch_c), ch_c / float(cw_c))
                        if aspect > 2.2:
                            continue
                        if best_dot is None or area_c > best_dot[0]:
                            best_dot = (area_c, int(round(cents[idx_c, 0])), int(round(cents[idx_c, 1])))
                    if best_dot is None:
                        continue
                    _area_d, cx, cy = best_dot
                    x0 = min(rcrop.shape[1] - 8, cx + 10)
                    x1 = min(rcrop.shape[1], cx + 110)
                    y0 = max(0, cy - 13)
                    y1 = min(rcrop.shape[0], cy + 13)
                    sub = rcrop[y0:y1, x0:x1]
                    if sub.size == 0:
                        continue
                    txt = ocr_inst.extract_text(_crop_jpeg(sub, scale=3)).strip().lower()
                    m_let = _re.search(r"([abc])\s*$", txt)
                    if m_let:
                        rules[cname] = m_let.group(1).upper()
            return lvl, rules

        def _read_status(rgb: Any) -> tuple[bool | None, bool, int | None]:
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return None, False, None
            h, w = rgb.shape[:2]
            scrop = rgb[int(h * 0.915) : int(h * 0.992), int(w * 0.70) : int(w * 0.99)]
            if scrop.size == 0:
                return None, False, None
            txt = ocr_inst.extract_text(_crop_jpeg(scrop)).lower()
            holding = "holding" in txt
            is_open: bool | None = True if "open" in txt else (False if ("closed" in txt or holding) else None)
            m_h = _re.search(r"height\s*(\d{1,3})", txt)
            h_cm = int(m_h.group(1)) if m_h else None
            return is_open, holding, h_cm

        def _detect_items(rgb: Any, belt: tuple[int, int, int, int]) -> list[tuple[str, float, float, int, float]]:
            import cv2

            bx0, by0, bx1, by1 = belt
            sx0 = bx0 + max(16, int((bx1 - bx0) * 0.13))
            sx1 = max(sx0 + 1, bx1 - 6)
            sy0 = max(0, by0 - 2)
            sub = rgb[sy0 : by1 + 2, sx0:sx1]
            if sub.size == 0:
                return []
            rr = sub[:, :, 0].astype(np.int16)
            gg = sub[:, :, 1].astype(np.int16)
            bb = sub[:, :, 2].astype(np.int16)
            luma = (rr + gg + bb).astype(np.float32) / 3.0
            # Strict chromatic thresholds reject the cyan crosshair/robot-arm glare (b-g ~ 18 vs real blue ~ 88)
            masks = {
                "red": (rr > 150) & ((rr - gg) > 60) & ((rr - bb) > 60),
                "blue": (bb > 140) & ((bb - rr) > 65) & ((bb - gg) > 40),
                "green": (gg > 130) & ((gg - rr) > 35) & ((gg - bb) > 30),
                "yellow": (rr > 155) & (gg > 135) & (bb < 130) & ((rr - bb) > 55) & ((gg - bb) > 45),
            }
            out: list[tuple[str, float, float, int, float]] = []
            for cname, m in masks.items():
                num, lbl, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8))
                for idx in range(1, num):
                    area = int(stats[idx, cv2.CC_STAT_AREA])
                    cw = int(stats[idx, cv2.CC_STAT_WIDTH])
                    ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
                    if area < 24 or cw < 5 or ch < 5:
                        continue
                    cx = float(cents[idx, 0]) + sx0
                    cy = float(cents[idx, 1]) + sy0
                    lum = float(luma[lbl == idx].mean())
                    out.append((cname, cx, cy, area, lum))
            out.sort(key=lambda it: it[1], reverse=True)
            return out

        def _crosshair_green(rgb: Any, panel: tuple[int, int, int, int]) -> bool:
            px0, py0, px1, py1 = panel
            sub = rgb[py0:py1, px0:px1]
            if sub.size == 0:
                return False
            rr = sub[:, :, 0].astype(np.int16)
            gg = sub[:, :, 1].astype(np.int16)
            bb = sub[:, :, 2].astype(np.int16)
            # Tight neon-lime crosshair threshold + reject large solid green blocks (which are ~200+ filled px)
            lime = (gg > 205) & ((gg - rr) > 85) & ((gg - bb) > 55)
            cnt = int(np.count_nonzero(lime))
            return 14 <= cnt <= 190

        def _consume_speech() -> None:
            nonlocal await_override, override_bin, override_wait_started, last_speech_recv, flash_watch_until
            for ev in self.speech():
                if ev.received <= last_speech_recv:
                    continue
                last_speech_recv = ev.received
                raw_t = str(ev.text or "").strip()
                t = raw_t.lower()
                if not t:
                    continue
                if any(p in t for p in ("hang on", "wait a second", "wait a sec", "wait a moment", "hold on", "hold it", "hold that", "keep holding", "keep the grip", "gripper closed", "grip or closed", "don't drop", "do not drop", "wait for", "wait until", "pause")):
                    await_override = True
                    override_bin = None
                    override_wait_started = time.monotonic()
                if "flash" in t or "flashed first" in t:
                    flash_watch_until = time.monotonic() + 8.0
                # Strip filler phrases like "a second"/"a moment" so English article "a" never maps to Bin A
                t_clean = _re.sub(
                    r"\ba\s+(?:second|sec|moment|bit|min|minute|little|part|block|box|cyl|cylinder|item|drop|bin)\b",
                    " ",
                    t,
                )
                m_pos = _re.search(
                    r"\b(left|far\s+left|first|middle|center|centre|second|right|far\s+right|third)\s+(?:bin|bay|slot|box|one)\b",
                    t_clean,
                )
                m_pos_in = _re.search(
                    r"\b(?:in|into|to|put\s+in|place.*?\bin|send\s+to|drop\s+in)\s+(?:the\s+)?(left|middle|center|centre|right)\b",
                    t_clean,
                )
                m_bin = _re.search(r"\b(?:bin|bay|slot|box|to|in|into|put\s+in|send\s+to|drop\s+in)\s+(?:bin\s+)?([abc]|alpha|bravo|charlie)\b", t_clean)
                _POS_BIN = {
                    "left": "A", "far left": "A", "first": "A",
                    "middle": "B", "center": "B", "centre": "B", "second": "B",
                    "right": "C", "far right": "C", "third": "C",
                }
                if m_pos:
                    pk = _re.sub(r"\s+", " ", m_pos.group(1))
                    override_bin = _POS_BIN[pk]
                    await_override = False
                elif m_pos_in:
                    override_bin = _POS_BIN[m_pos_in.group(1)]
                    await_override = False
                elif m_bin:
                    tok = m_bin.group(1)
                    override_bin = {"alpha": "A", "bravo": "B", "charlie": "C"}.get(tok, tok.upper())
                    await_override = False
                elif await_override:
                    m_phon = _re.search(r"\b(alpha|bravo|charlie|bee|see)\b", t_clean)
                    if m_phon:
                        override_bin = {"alpha": "A", "bravo": "B", "charlie": "C", "bee": "B", "see": "C"}[m_phon.group(1)]
                        await_override = False
                    else:
                        m_cap = _re.search(r"(?:^|[\s,])([ABC])(?:[\s,.\?!]|$)", raw_t)
                        if m_cap:
                            override_bin = m_cap.group(1).upper()
                            await_override = False
                        else:
                            m_lone = _re.search(r"\b([bc])\b", t_clean)
                            if m_lone:
                                override_bin = m_lone.group(1).upper()
                                await_override = False

        last_drag_xy: list[int | None] = [None, None]

        async def _drag_topview(tx: float, ty: float, steps: int = 5, dwell_s: float = 0.025) -> None:
            pt_end = (int(round(tx)), int(round(ty)))
            h_s = int(getattr(client, "height", 800) or 800)
            w_s = int(getattr(client, "width", 1280) or 1280)
            pt_end = (max(0, min(w_s - 1, pt_end[0])), max(0, min(h_s - 1, pt_end[1])))
            if geom is not None:
                px0, py0, px1, py1 = geom["panel"]
                sx = max(px0 + 4, min(px1 - 4, pt_end[0]))
                sy = max(py0 + 4, min(py1 - 4, pt_end[1]))
            else:
                sx, sy = pt_end
            # Perform a real multi-step pointer-held drag from the previous position so IK/drag handlers track smoothly
            if last_drag_xy[0] is not None and last_drag_xy[1] is not None:
                x_prev, y_prev = int(last_drag_xy[0]), int(last_drag_xy[1])
                if geom is not None:
                    px0, py0, px1, py1 = geom["panel"]
                    x_prev = max(px0 + 4, min(px1 - 4, x_prev))
                    y_prev = max(py0 + 4, min(py1 - 4, y_prev))
            else:
                x_prev, y_prev = sx, sy
            await self.move((x_prev, y_prev))
            await client.button("left", True)
            try:
                n_st = max(2, steps)
                for si in range(1, n_st + 1):
                    u = si / float(n_st)
                    mx = int(round(x_prev + (sx - x_prev) * u))
                    my = int(round(y_prev + (sy - y_prev) * u))
                    await asyncio.sleep(0.016)
                    await self.move((mx, my))
                if dwell_s > 0.0:
                    await self.delay(dwell_s)
            finally:
                await client.button("left", False)
            last_drag_xy[0], last_drag_xy[1] = sx, sy

        async def _hold_key_s(code: int, dur_s: float) -> None:
            await client.key(code, True)
            try:
                await self.delay(dur_s)
            finally:
                await client.key(code, False)

        s_down = False
        w_down = False
        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                _consume_speech()
                rgb, _, _ = await self.capture_rgb()
                now = time.monotonic()
                frames += 1

                if geom is None:
                    g_new = _find_topview_geom(rgb)
                    if g_new is not None:
                        geom = g_new
                if geom is None:
                    await asyncio.sleep(0.08)
                    continue

                if (now - last_ocr_s) >= (0.45 if not cached_rules else 1.2):
                    last_ocr_s = now
                    lvl, rules = await asyncio.to_thread(_read_rules_and_level, rgb, geom["panel"][3])
                    if lvl and lvl != cur_level:
                        cur_level = lvl
                        cached_rules = {}
                        await_override = False
                        override_bin = None
                        flash_first_color = None
                        prev_item_xs.clear()
                        prev_item_luma.clear()
                        status_open = None
                        # Ensure gripper starts high & reset cleanly at every new level transition
                        last_drag_xy = [None, None]
                        await _hold_key_s(w_key, 0.35)
                    # Only fill missing color rules so a fading/hidden-rules frame never corrupts cached truth
                    for rc_k, rc_v in rules.items():
                        if rc_k not in cached_rules:
                            cached_rules[rc_k] = rc_v

                if (now - last_status_s) >= 0.40:
                    last_status_s = now
                    so, shold, hc = await asyncio.to_thread(_read_status, rgb)
                    if so is not None:
                        status_open = so
                    status_holding = shold
                    if hc is not None:
                        height_cm = hc

                items = _detect_items(rgb, geom["belt"])
                for cname, cx, _cy, _area, lum in items:
                    prev = prev_item_xs.get(cname)
                    if prev is not None and (now - prev[0]) > 0.05 and cx > prev[1]:
                        v = (cx - prev[1]) / (now - prev[0])
                        if 1.0 <= v <= 60.0:
                            est_vx_px_s = 0.6 * v + 0.4 * est_vx_px_s
                    prev_item_xs[cname] = (now, cx)
                    pl = prev_item_luma.get(cname)
                    if now < flash_watch_until and flash_first_color is None and pl is not None and (lum - pl) > 30.0:
                        flash_first_color = cname
                    prev_item_luma[cname] = lum

                if not items:
                    await asyncio.sleep(0.05)
                    continue

                bx0, by0, bx1, by1 = geom["belt"]
                belt_mid_y = 0.5 * (by0 + by1)
                # Urgency-first: if any item approaches the right exit ledge, rescue it before mid-belt items
                danger_x = bx0 + 0.62 * (bx1 - bx0)
                chosen = None
                if items and items[0][1] >= danger_x:
                    chosen = items[0]
                if chosen is None and flash_first_color:
                    chosen = next((it for it in items if it[0] == flash_first_color), None)
                    if chosen is None:
                        flash_first_color = None
                if chosen is None:
                    chosen = next((it for it in items if it[0] in cached_rules), items[0])
                cname, cx, cy, _area, _lum = chosen

                # Ensure gripper is open before descending onto belt
                if status_open is False:
                    await self.actor._press_chord("space", hold_ms=25.0)
                    status_open = True
                    await asyncio.sleep(0.06)
                # Clear any stale override that arrived after the previous drop before starting a new grasp
                _consume_speech()
                if override_bin and not await_override:
                    override_bin = None

                # Approach with belt-velocity lead along belt direction and let IK settle over target
                lead_px = min(28.0, est_vx_px_s * 0.55 + 10.0)
                tx = min(float(bx1 - 6), cx + lead_px)
                await _drag_topview(tx, belt_mid_y, steps=6, dwell_s=0.14)
                if self.interrupted():
                    break

                # Descend with S while holding the top-view pointer continuously on the moving item until green lock
                t_low0 = time.monotonic()
                track_x = cx
                px0_p, py0_p, px1_p, py1_p = geom["panel"]
                cur_dx = int(round(max(px0_p + 4, min(px1_p - 4, tx))))
                cur_dy = int(round(max(py0_p + 4, min(py1_p - 4, belt_mid_y))))
                await self.move((cur_dx, cur_dy))
                await client.button("left", True)
                await client.key(s_key, True)
                s_down = True
                try:
                    while time.monotonic() - t_low0 < 2.25 and not self.interrupted():
                        _consume_speech()
                        rgb2, _, _ = await self.capture_rgb()
                        # Require >=0.55s descent before trusting green lock so mid-air green objects never abort KeyS
                        if (time.monotonic() - t_low0) >= 0.55 and _crosshair_green(rgb2, geom["panel"]):
                            break
                        its2 = _detect_items(rgb2, geom["belt"])
                        cands = [it for it in its2 if it[0] == cname and abs(it[1] - track_x) <= 50.0]
                        if cands:
                            match2 = min(cands, key=lambda it: abs(it[1] - track_x))
                            track_x = match2[1]
                            desc_lead = min(14.0, est_vx_px_s * 0.25 + 3.0)
                            ntx = int(round(max(px0_p + 4, min(px1_p - 4, min(float(bx1 - 6), match2[1] + desc_lead)))))
                            if abs(ntx - cur_dx) >= 3:
                                cur_dx = ntx
                                await self.move((cur_dx, cur_dy))
                        await asyncio.sleep(0.045)
                finally:
                    await client.key(s_key, False)
                    s_down = False
                    await client.button("left", False)
                last_drag_xy[0], last_drag_xy[1] = cur_dx, cur_dy
                if self.interrupted():
                    break

                # Close gripper and lift cleanly above belt, then confirm we actually grabbed an item
                await self.actor._press_chord("space", hold_ms=30.0)
                status_open = False
                await _hold_key_s(w_key, 0.58)
                if self.interrupted():
                    break
                await asyncio.sleep(0.06)
                rgb_chk, _, _ = await self.capture_rgb()
                so_chk, got_item, _hc_chk = await asyncio.to_thread(_read_status, rgb_chk)
                status_holding = got_item
                if so_chk is False and not got_item:
                    # Confirmed empty closed grab: re-open and retry immediately instead of wasting a bin trip
                    await self.actor._press_chord("space", hold_ms=25.0)
                    status_open = True
                    continue

                # Remember whether a spoken override arrived while carrying; wait if a spoken
                # hold/reroute instruction is pending OR live speech started during carry!
                async def _wait_hold_if_needed() -> None:
                    nonlocal await_override
                    _consume_speech()
                    act_fn = getattr(self.source, "speech_activity", None) if self.source is not None else None
                    if not await_override and callable(act_fn):
                        is_act, onset_s = act_fn()
                        if (is_act or (onset_s > 0.0 and (time.monotonic() - onset_s) < 2.6)) and override_bin is None:
                            # Wait briefly for an in-flight voice clip/transcript (e.g. "Hold on..." -> "Bin B")
                            w_end = min(self.deadline, max(time.monotonic() + 0.6, onset_s + 3.8))
                            while override_bin is None and time.monotonic() < w_end and not self.interrupted():
                                _consume_speech()
                                if await_override:
                                    break
                                is_a2, onset2 = act_fn()
                                if not is_a2 and onset2 <= onset_s and (time.monotonic() - onset_s) >= 2.6:
                                    break
                                await asyncio.sleep(0.05)
                    if await_override:
                        w_end = min(self.deadline, override_wait_started + 7.5)
                        while await_override and time.monotonic() < w_end and not self.interrupted():
                            _consume_speech()
                            await asyncio.sleep(0.05)
                        await_override = False

                await _wait_hold_if_needed()
                dest_lbl = override_bin or cached_rules.get(cname, "B")
                override_bin = None
                if flash_first_color == cname:
                    flash_first_color = None
                bin_xy = geom["bins"].get(dest_lbl) or geom["bins"].get("B")
                if bin_xy is not None:
                    # Hold pointer over destination bin long enough for MuJoCo IK arm to finish traveling from belt
                    await _drag_topview(float(bin_xy[0]), float(bin_xy[1]), steps=12, dwell_s=1.05)
                    await _wait_hold_if_needed()
                    if override_bin and override_bin != dest_lbl:
                        dest_lbl = override_bin
                        override_bin = None
                        new_xy = geom["bins"].get(dest_lbl)
                        if new_xy is not None:
                            await _drag_topview(float(new_xy[0]), float(new_xy[1]), steps=10, dwell_s=0.85)
                    await _hold_key_s(s_key, 0.35)
                    await self.actor._press_chord("space", hold_ms=35.0)
                    status_open = True
                    drops += 1
                    await asyncio.sleep(0.08)
                    await _hold_key_s(w_key, 0.52)
                if drops >= max_drops:
                    break
        finally:
            if s_down:
                await client.key(s_key, False)
            if w_down:
                await client.key(w_key, False)
            await client.button("left", False)
            self.result.metrics.update(frames=frames, drops=drops, rules=dict(cached_rules))
        if not drops and self.result.status == "ok":
            self.result.status = "timeout"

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
                y_s0, y_s1 = int(h * 0.76), int(h * 0.95)
                # Detect bright neutral white-key columns (excludes darker side curtains/borders)
                strip = (sat[y_s0:y_s1, :] < 55) & (lum[y_s0:y_s1, :] > 175)
                cols = np.nonzero(strip.mean(axis=0) > 0.40)[0]
                if cols.size < max(80, int(w * 0.2)):
                    # Fallback for lower-luminance keyboards
                    strip = (sat[y_s0:y_s1, :] < 55) & (lum[y_s0:y_s1, :] > 85)
                    cols = np.nonzero(strip.mean(axis=0) > 0.45)[0]
                if cols.size < max(80, int(w * 0.2)):
                    return None
                x0, x1 = int(cols[0]), int(cols[-1])
                row_m = lum[:, x0:x1].mean(axis=1)
                ys0, ys1 = int(h * 0.58), int(h * 0.85)
                y0 = ys0 + int(np.argmax(np.diff(row_m[ys0:ys1]))) + 1
                y1 = min(h - 1, y0 + max(80, int(h * 0.23)))
            span_w = x1 - x0
            if span_w < len(white_keys) * 16 or y0 < 40:
                return None
            nw = len(white_keys)
            kw = span_w / float(nw)
            lanes: list[dict[str, Any]] = []
            for i, k in enumerate(white_keys):
                cx_rel = (i + 0.5) * kw
                cx = x0 + cx_rel
                lanes.append({
                    "key": k,
                    "is_black": False,
                    "cx_rel": cx_rel,
                    "kx0": max(x0, int(cx - kw * 0.22)),
                    "kx1": min(x1, int(cx + kw * 0.22)),
                    "ky0": min(y1 - 4, y0 + int((y1 - y0) * 0.65)),
                    "ky1": min(y1, y0 + int((y1 - y0) * 0.90)),
                })
            for b_idx, k in black_specs:
                if 1 <= b_idx < nw:
                    cx_rel = b_idx * kw
                    cx = x0 + cx_rel
                    lanes.append({
                        "key": k,
                        "is_black": True,
                        "cx_rel": cx_rel,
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
        kw = (x1 - x0) / float(len(white_keys))
        min_run_px = max(14, int(round(kw * 0.24)))
        strip_y0 = max(0, strike_y - 22)
        strip_y1 = max(strip_y0 + 4, strike_y - 6)
        base_strip = cal_rgb[strip_y0:strip_y1, x0:x1, :].astype(np.float32)
        key_base: list[Any] = [
            cal_rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32) for ln in lanes
        ]
        lane_armed = [True] * n_lanes
        lane_off_frames = [3] * n_lanes
        lane_last_fire = [0.0] * n_lanes
        part_armed = [True] * n_lanes
        part_off_frames = [3] * n_lanes
        key_lit_armed = [True] * n_lanes
        echo_armed = True
        echo_off_frames = 5
        echo_last_fire = 0.0
        echo_queue: deque[str] = deque(maxlen=64)
        echo_played_since_partner = False
        last_part_s = 0.0
        min_gap_s = max(0.13, min(0.22, float(step.cooldown_ms or 140.0) / 1000.0))
        echo_min_gap_s = max(0.21, min_gap_s)
        max_hits = max(1, min(1000, int(step.repeat or 500)))

        def _nearest_lane_idx(cx_rel: float) -> int:
            return min(range(n_lanes), key=lambda idx: abs(lanes[idx]["cx_rel"] - cx_rel))

        def _find_block_lanes(mask: Any, *, min_w: int | None = None) -> set[int]:
            thresh_w = min_run_px if min_w is None else min_w
            col_active = mask.mean(axis=0) > 0.42
            out: set[int] = set()
            st_i: int | None = None
            for ci, v in enumerate(col_active):
                if v and st_i is None:
                    st_i = ci
                elif not v and st_i is not None:
                    if ci - st_i >= thresh_w:
                        out.add(_nearest_lane_idx((st_i + ci) * 0.5))
                    st_i = None
            if st_i is not None and len(col_active) - st_i >= thresh_w:
                out.add(_nearest_lane_idx((st_i + len(col_active)) * 0.5))
            return out

        while time.monotonic() < self.deadline and not self.interrupted():
            rgb, _, _ = await self.capture_rgb()
            now = time.monotonic()
            frames += 1
            h_f, w_f = rgb.shape[:2]
            if strike_y >= h_f or x1 > w_f:
                await asyncio.sleep(0.01)
                continue

            # Ignore inter-round / results modals covering the keyboard (white keys darken sharply)
            kb_sample = rgb[min(h_f - 1, strike_y + 100):min(h_f, kb_y1), x0:x1]
            if kb_sample.size and float(np.mean(kb_sample)) < 95.0:
                echo_queue.clear()
                echo_played_since_partner = False
                for i in range(n_lanes):
                    lane_armed[i] = True
                    lane_off_frames[i] = 3
                    part_armed[i] = True
                    part_off_frames[i] = 3
                echo_armed = True
                echo_off_frames = 5
                await asyncio.sleep(0.02)
                continue

            strip = rgb[strip_y0:strip_y1, x0:x1, :].astype(np.float32)
            if base_strip is None or base_strip.shape != strip.shape:
                base_strip = strip.copy()
                for i, ln in enumerate(lanes):
                    key_base[i] = rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32)
                await asyncio.sleep(0.002)
                continue

            r_c, g_c, b_c = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
            sat_c = strip.max(axis=2) - strip.min(axis=2)
            diff_l = np.max(np.abs(strip - base_strip), axis=2)

            # Detect optional right-panel amber/gold status badge ("Listen" turn) without catching dark red curtains
            listen_active = False
            if w_f >= 640 and h_f >= 400:
                rp = rgb[int(h_f * 0.29):int(h_f * 0.36), int(w_f * 0.855):int(w_f * 0.955)]
                if rp.size:
                    r_rp = rp[:, :, 0].astype(np.int16)
                    g_rp = rp[:, :, 1].astype(np.int16)
                    b_rp = rp[:, :, 2].astype(np.int16)
                    gold_px = int(np.count_nonzero((r_rp > 180) & (g_rp > 140) & (b_rp < 130) & ((r_rp - b_rp) > 60)))
                    cyan_px = int(np.count_nonzero((b_rp > 170) & (g_rp > 160) & ((b_rp - r_rp) > 40)))
                    listen_active = gold_px >= 80 and gold_px > cyan_px * 2

            # 1. Detect horizontal echo bars spanning >=65% of keyboard width (modals already excluded above)
            line_pix = ((b_c > 102.0) & (r_c > 80.0) & (diff_l > 26.0)) | (diff_l > 42.0)
            row_cov = line_pix.mean(axis=1)
            max_cov = float(row_cov.max()) if row_cov.size else 0.0
            if max_cov >= 0.65:
                echo_off_frames = 0
                if echo_armed and echo_queue and not listen_active and (now - echo_last_fire) >= echo_min_gap_s:
                    echo_armed = False
                    echo_last_fire = now
                    ek = echo_queue.popleft()
                    echo_played_since_partner = True
                    # Prevent post-echo hit-burst/glow on the echoed key from triggering a duplicate cool-lane press
                    for li, ln in enumerate(lanes):
                        if ln["key"] == ek:
                            lane_armed[li] = False
                            lane_off_frames[li] = 0
                            lane_last_fire[li] = now
                    await self.actor._press_chord(ek, hold_ms=16.0)
                    hits += 1
                    echoed += 1
                    if hits >= max_hits:
                        break
                await asyncio.sleep(0.002)
                continue
            elif max_cov < 0.20:
                echo_off_frames += 1
                if echo_off_frames >= 5:
                    echo_armed = True

            # 2. Color-separated contiguous falling blocks:
            #    - Cool/blue/cyan/violet blocks -> player's own notes (press exact centroid lane)
            #    - Warm/amber/gold blocks -> partner demonstration notes (record into echo_queue, DO NOT press)
            #    Skip cool detection while an echo bar is entering OR right after an echo press (hit-burst glow).
            echo_glow_active = echo_last_fire > 0.0 and (now - echo_last_fire) < 0.34
            cool_mask = (b_c > 170.0) & ((b_c - r_c) > 10.0) & (sat_c > 42.0)
            warm_mask = (r_c > 185.0) & ((r_c - b_c) > 48.0)
            exit_run_px = max(6, min_run_px // 3)
            cool_lanes = set() if (max_cov >= 0.45 or listen_active or echo_glow_active) else _find_block_lanes(cool_mask)
            cool_occ = set() if (max_cov >= 0.45 or listen_active or echo_glow_active) else _find_block_lanes(cool_mask, min_w=exit_run_px)
            warm_lanes = _find_block_lanes(warm_mask)
            warm_occ = _find_block_lanes(warm_mask, min_w=exit_run_px)

            # Fallback for non-color-coded monochrome/neutral falling tiles ONLY when not in partner/Listen/echo mode
            if not cool_lanes and not warm_lanes and not warm_occ and not listen_active and not echo_glow_active and max_cov < 0.45:
                gen_mask = (diff_l > 48.0) & (sat_c > 48.0) & (strip.max(axis=2) > 170.0)
                cool_lanes = _find_block_lanes(gen_mask)
                cool_occ = _find_block_lanes(gen_mask, min_w=exit_run_px)

            for i in range(n_lanes):
                if i not in cool_occ:
                    lane_off_frames[i] += 1
                    if lane_off_frames[i] >= 3:
                        lane_armed[i] = True
                else:
                    lane_off_frames[i] = 0
                if i in cool_lanes and lane_armed[i] and (now - lane_last_fire[i]) >= min_gap_s:
                    lane_armed[i] = False
                    lane_off_frames[i] = 0
                    lane_last_fire[i] = now
                    await self.actor._press_chord(lanes[i]["key"], hold_ms=16.0)
                    hits += 1
                    if hits >= max_hits:
                        break
            if hits >= max_hits:
                break

            for i in range(n_lanes):
                if i not in warm_occ:
                    part_off_frames[i] += 1
                    if part_off_frames[i] >= 3:
                        part_armed[i] = True
                else:
                    part_off_frames[i] = 0
                if i in warm_lanes and part_armed[i]:
                    part_armed[i] = False
                    part_off_frames[i] = 0
                    if echo_played_since_partner or (echo_queue and last_part_s > 0.0 and (now - last_part_s) > 3.5):
                        echo_queue.clear()
                        echo_played_since_partner = False
                    echo_queue.append(lanes[i]["key"])
                    last_part_s = now

            if max_cov < 0.06 and not cool_lanes and not warm_lanes:
                base_strip = 0.985 * base_strip + 0.015 * strip

            # Secondary partner highlight observer (only if partner highlights keys directly without falling blocks)
            if not cool_lanes and not warm_lanes and max_cov < 0.10:
                lit_now: list[int] = []
                for i, ln in enumerate(lanes):
                    if now - lane_last_fire[i] < 0.35:
                        continue
                    kp = rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32)
                    if not kp.size or key_base[i] is None or key_base[i].shape != kp.shape:
                        continue
                    kdiff = float(np.mean(np.abs(kp - key_base[i])))
                    if kdiff < 12.0:
                        key_lit_armed[i] = True
                        key_base[i] = 0.98 * key_base[i] + 0.02 * kp
                    elif kdiff >= 28.0 and key_lit_armed[i]:
                        if (now - last_part_s) > 0.35 or last_part_s == 0.0:
                            lit_now.append(i)
                if 1 <= len(lit_now) <= 2:
                    for i in lit_now:
                        key_lit_armed[i] = False
                        if echo_played_since_partner or (echo_queue and last_part_s > 0.0 and (now - last_part_s) > 3.5):
                            echo_queue.clear()
                            echo_played_since_partner = False
                        echo_queue.append(lanes[i]["key"])
                        last_part_s = now

            await asyncio.sleep(0.002)

        self.result.metrics.update(frames=frames, fired=hits, echoed=echoed, lanes=n_lanes)
        if not hits and self.result.status == "ok":
            self.result.status = "timeout"

    async def watch_cue_bars(self) -> None:
        """60 FPS two-phase countdown cue-bar watcher with async fast-VLM action classification.

        Tracks thin horizontal progress bars (warning/amber phase -> active/cyan phase) in the
        upper cue-bar band (supporting 1 or 2 simultaneous bars and horizontal layout shifts):
        1. When a warm preparation bar appears, captures a 2-frame motion strip ~0.40s into the
           preparation window so the async fast-VLM classifier sees the full anticipation animation.
        2. Fires the classified key with <16ms precision the instant a new active/cyan bar appears
           (or as soon as the in-flight classifier completes if it finishes slightly after onset).
        """
        import numpy as np
        from PIL import Image

        step = self.step
        clf = getattr(self.actor, "classifier_fn", None)
        if clf is None:
            raise ValueError("watch_cue_bars requires a planner classifier_fn")
        valid_keys = [k.strip() for k in (str(step.keys or "1,2,3,4,5")).split(",") if k.strip()]
        for k in valid_keys:
            if parse_key_spec(k)[1] is None:
                raise ValueError(f"invalid cue key: {k!r}")
        valid_set = set(valid_keys)
        # Default tightly to the pure horizontal progress-bar row (excludes header text above!)
        wb = _box(step.watch_box) if step.watch_box is not None else (200.0, 246.0, 800.0, 268.0)
        goal_hint = str(getattr(self.actor, "_active_goal", "") or "").strip()
        max_hits = max(1, min(200, int(step.repeat or 60)))
        frames = hits = 0
        pending_tasks: set[asyncio.Task[Any]] = set()
        ready_queue: deque[dict[str, Any]] = deque(maxlen=8)

        def _find_h_runs(mask: Any, x_off: int, *, min_w: int = 8) -> list[tuple[int, int]]:
            col_any = np.any(mask, axis=0)
            runs: list[tuple[int, int]] = []
            st_i: int | None = None
            gap = 0
            for ci, v in enumerate(col_any):
                if v:
                    if st_i is None:
                        st_i = ci
                    gap = 0
                elif st_i is not None:
                    gap += 1
                    if gap > 10:
                        end = ci - gap
                        if end - st_i >= min_w:
                            runs.append((x_off + st_i, x_off + end))
                        st_i = None
                        gap = 0
            if st_i is not None:
                end = len(col_any) - gap
                if end - st_i >= min_w:
                    runs.append((x_off + st_i, x_off + end))
            return runs

        def _make_cue_jpeg(rgb_now: Any) -> bytes:
            # Crop tightly to the active animation stage (excludes top countdown bar, bottom filmstrip & buttons)
            # and apply contrast/brightness lift for low-contrast silhouettes.
            from PIL import ImageEnhance

            h_p, w_p = rgb_now.shape[:2]
            y_top = int(h_p * 0.265)
            y_bot = int(h_p * 0.725)
            x_left = int(w_p * 0.04)
            x_right = int(w_p * 0.96)
            im_b = Image.fromarray(rgb_now[y_top:y_bot, x_left:x_right], mode="RGB").resize((640, 224), Image.Resampling.BILINEAR)
            if float(np.asarray(im_b).mean()) < 105.0:
                im_b = ImageEnhance.Brightness(im_b).enhance(1.45)
                im_b = ImageEnhance.Contrast(im_b).enhance(1.30)
            buf = io.BytesIO()
            im_b.save(buf, format="JPEG", quality=86)
            raw_j = buf.getvalue()
            mask_fn = getattr(self.actor, "_apply_privacy_mask", None)
            return mask_fn(raw_j, self.region) if callable(mask_fn) else raw_j

        def _read_button_legend(rgb_now: Any) -> str:
            """Read bottom numbered button word labels left-to-right via local FastOCR (0 hardcoding)."""
            try:
                from PIL import ImageOps, ImageStat

                from .fast_ocr import get_fast_ocr

                ocr = getattr(self.actor, "_fast_ocr", None)
                if ocr is None and getattr(self.actor, "_use_fast_ocr", True):
                    ocr = get_fast_ocr()
                if ocr is None or not getattr(ocr, "available", False):
                    return ""
                h_p, w_p = rgb_now.shape[:2]
                sub = Image.fromarray(rgb_now[int(h_p * 0.895) : int(h_p * 0.96), :], mode="RGB").convert("L")
                if not sub.size[0] or not sub.size[1]:
                    return ""
                if float(ImageStat.Stat(sub).mean[0]) < 128.0:
                    sub = ImageOps.invert(sub)
                sw, sh = sub.size
                if max(sw, sh) < 320:
                    sc = 2
                    sw, sh = sw * sc, sh * sc
                    sub = sub.resize((sw, sh), Image.Resampling.BICUBIC)
                raw_words = ocr._scan_gray_bytes(sub.tobytes(), sw, sh)
                cand = [x for x in raw_words if len(x.word) >= 3 and x.word.isalpha()]
                if len(cand) >= 2:
                    hs = sorted(max(1, x.y2 - x.y1) for x in cand)
                    med_h = hs[len(hs) // 2]
                    cand = [x for x in cand if (x.y2 - x.y1) >= 0.65 * med_h]
                    cand.sort(key=lambda x: x.x1)
                if len(cand) >= 2:
                    pairs = [f"{valid_keys[i]}: {w.word.capitalize()}" for i, w in enumerate(cand[: len(valid_keys)])]
                    return ", ".join(pairs)
            except Exception:
                return ""
            return ""

        cached_legend: str = ""
        last_legend_s: float = 0.0

        def _cue_signature(rgb_a: Any, rgb_b: Any) -> Any:
            """Extract an in-memory normalized motion/glyph patch signature (only for static-bg scenes)."""
            if rgb_a is None or rgb_b is None or rgb_a.shape != rgb_b.shape:
                return None
            h_p, w_p = rgb_b.shape[:2]
            ya, yb = int(h_p * 0.28), int(h_p * 0.72)
            xa, xb = int(w_p * 0.08), int(w_p * 0.92)
            diff = np.abs(rgb_b[ya:yb, xa:xb].astype(np.int16) - rgb_a[ya:yb, xa:xb].astype(np.int16)).max(axis=2)
            # Reject scrolling-camera backgrounds where >18% of pixels change globally
            if float(np.mean(diff > 28)) > 0.18:
                return None
            ys, xs = np.nonzero(diff > 32)
            if ys.size < 45:
                return None
            cy_c = int(np.median(ys))
            cx_c = int(np.median(xs))
            half = max(36, int(round(min(h_p, w_p) * 0.085)))
            y0c = max(0, cy_c - half)
            y1c = min(diff.shape[0], cy_c + half)
            x0c = max(0, cx_c - half)
            x1c = min(diff.shape[1], cx_c + half)
            if (y1c - y0c) < 20 or (x1c - x0c) < 20:
                return None
            crop = diff[y0c:y1c, x0c:x1c].astype(np.uint8)
            small = np.asarray(Image.fromarray(crop, mode="L").resize((20, 20), Image.Resampling.BILINEAR), dtype=np.float32)
            vec = small.reshape(-1)
            norm = float(np.linalg.norm(vec))
            return (vec / norm) if norm > 1e-4 else None

        cue_sig_cache: list[tuple[Any, str]] = []

        _GENERAL_ACTION_VISUAL_HINTS: dict[str, str] = {
            "jump": "character leaping/airborne high above ground or upward chevron",
            "leap": "character leaping/airborne high above ground or upward chevron",
            "hop": "character leaping/airborne high above ground or upward chevron",
            "crash": "falling object/pot mid-air or orange shatter starburst",
            "drop": "falling object/pot mid-air or orange shatter starburst",
            "fall": "falling object/pot mid-air or orange shatter starburst",
            "smash": "falling object/pot mid-air or orange shatter starburst",
            "break": "falling object/pot mid-air or orange shatter starburst",
            "meow": "white sound/speech burst lines near character head or mouth",
            "bark": "white sound/speech burst lines near character head or mouth",
            "talk": "white sound/speech burst lines near character head or mouth",
            "shout": "white sound/speech burst lines near character head or mouth",
            "call": "white sound/speech burst lines near character head or mouth",
            "bell": "bicycle/rider silhouette or concentric white ringing wave circles",
            "ring": "bicycle/rider silhouette or concentric white ringing wave circles",
            "bike": "bicycle/rider silhouette or concentric white ringing wave circles",
            "honk": "approaching vehicle/car silhouette",
            "splash": "flat blue-grey oval water puddle or splash on the ground",
            "water": "flat blue-grey oval water puddle or splash on the ground",
            "puddle": "flat blue-grey oval water puddle or splash on the ground",
            "step": "ground puddle or footstep marker",
        }

        prev_yes_set: set[str] = set()
        last_fired_at: dict[str, float] = {}

        async def _classify_cue(entry: dict[str, Any], rgb_a: Any, rgb_b: Any, exclude_keys: list[str]) -> None:
            nonlocal cached_legend, last_legend_s, prev_yes_set
            sig = _cue_signature(rgb_a, rgb_b) if not exclude_keys else None
            if sig is not None and cue_sig_cache:
                best_sim, best_key = max(((float(np.dot(sig, cs)), ck) for cs, ck in cue_sig_cache), default=(0.0, ""))
                if best_sim >= 0.88 and best_key in valid_set:
                    entry["key"] = best_key
                    entry["done"].set()
                    return
            now_l = time.monotonic()
            if not cached_legend or (now_l - last_legend_s) >= 2.5:
                leg = await asyncio.to_thread(_read_button_legend, rgb_b)
                if leg:
                    cached_legend = leg
                last_legend_s = now_l
            parsed_pairs: list[tuple[str, str]] = []
            if cached_legend:
                for chunk in cached_legend.split(","):
                    if ":" in chunk:
                        kp, wp = chunk.split(":", 1)
                        kp_c, wp_c = kp.strip().lower(), wp.strip().lower()
                        if kp_c in valid_set and wp_c:
                            parsed_pairs.append((kp_c, wp_c))
            if parsed_pairs:
                check_lines = []
                for kp_c, wp_c in parsed_pairs:
                    if kp_c in exclude_keys:
                        continue
                    hint = _GENERAL_ACTION_VISUAL_HINTS.get(wp_c, f"{wp_c} visual cue")
                    check_lines.append(f"{kp_c}. {hint}: ?")
                if not check_lines:
                    check_lines = [f"{kp_c}. {_GENERAL_ACTION_VISUAL_HINTS.get(wp_c, wp_c)}: ?" for kp_c, wp_c in parsed_pairs]
                prompt = (
                    "Ignore flat static background scenery, windows, and sky. "
                    "Multiple cues can appear together — answer YES or NO independently for EACH line:\n"
                    + "\n".join(check_lines)
                )
            else:
                excl = f" Ignore any already-queued action ({', '.join(exclude_keys)})." if exclude_keys else ""
                prompt = (
                    f"Button keys: {valid_keys}. "
                    f"Look for the active visual cue/anticipation indicator.{excl} "
                    f"Reply with ONLY the single matching button key ({', '.join(valid_keys)}) or 0 for none."
                )
            try:
                jpeg = await asyncio.to_thread(_make_cue_jpeg, rgb_b)
                ans = await clf(jpeg, prompt)
                ans_dict = ans if isinstance(ans, dict) else {}
                raw_keys = ans_dict.get("keys")
                chosen_k = ""
                if isinstance(raw_keys, list) and raw_keys:
                    cands = [str(x).strip().lower() for x in raw_keys if str(x).strip().lower() in valid_set]
                    entry["all_yes"] = cands
                    non_excl = [x for x in cands if x not in exclude_keys]
                    pool = non_excl or cands
                    # When multiple cues appear simultaneously, prefer newly-appearing ones (absent from prior frame),
                    # breaking ties by least-recently-fired so overlapping cues don't collapse onto the lowest key number.
                    fresh = [x for x in pool if x not in prev_yes_set]
                    rank_pool = fresh or pool
                    chosen_k = min(rank_pool, key=lambda x: last_fired_at.get(x, 0.0)) if rank_pool else ""
                    prev_yes_set = set(cands)
                if not chosen_k:
                    k = str(ans_dict.get("key") or "").strip().lower()
                    if k in valid_set:
                        chosen_k = k
                if chosen_k in valid_set:
                    entry["key"] = chosen_k
                    if sig is not None and len(cue_sig_cache) < 24:
                        cue_sig_cache.append((sig, chosen_k))
            except Exception:
                pass
            finally:
                entry["done"].set()

        prev_warm_count = 0
        prev_cyan_count = 0
        prev_cyan_centers: list[float] = []
        last_warm_spawn_s = 0.0
        last_cyan_fire_s = 0.0
        last_cue_activity_s = time.monotonic()
        awaiting_fire: deque[tuple[float, dict[str, Any]]] = deque(maxlen=6)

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
                r_c = band[:, :, 0].astype(np.int16)
                g_c = band[:, :, 1].astype(np.int16)
                b_c = band[:, :, 2].astype(np.int16)
                warm = (r_c > 185) & (g_c > 145) & (b_c < 165) & ((r_c - b_c) > 45)
                cyan = (g_c > 180) & (b_c > 160) & (r_c < 175) & ((g_c - r_c) > 30)
                # Reject full-screen warm/amber or sepia transition overlays (e.g. countdown leader cards)
                if np.any(warm):
                    ya_bg = max(0, y0 - 40)
                    yb_bg = max(ya_bg + 1, y0 - 8)
                    bg_strip = rgb[ya_bg:yb_bg, x0:x1]
                    if bg_strip.size:
                        br_c = bg_strip[:, :, 0].astype(np.int16)
                        bg_c = bg_strip[:, :, 1].astype(np.int16)
                        bb_c = bg_strip[:, :, 2].astype(np.int16)
                        bg_warm = (br_c > 155) & (bg_c > 125) & (bb_c < 150) & ((br_c - bb_c) > 35)
                        pill_luma = float(np.median(0.299 * br_c + 0.587 * bg_c + 0.114 * bb_c))
                        pill_sepia = float(np.mean((br_c > 75) & (bg_c > 60) & ((br_c - bb_c) > 22)))
                        mid_sepia = float(np.mean((br_c > 85) & (bg_c > 70) & (bb_c < 120) & ((br_c - bb_c) > 25)))
                        if (
                            float(np.mean(bg_warm)) > 0.35
                            or (pill_sepia > 0.45 and pill_luma > 68.0)
                            or (mid_sepia > 0.30 and float(np.mean(br_c)) > 82.0)
                        ):
                            warm = np.zeros_like(warm, dtype=bool)
                warm_runs = _find_h_runs(warm, x0, min_w=10)
                cyan_runs = _find_h_runs(cyan, x0, min_w=16)
                warm_cnt = len(warm_runs)
                cyan_cnt = len(cyan_runs)

                # Spawn a new pre-cue entry whenever warm bar count increases (handles 0->1 and 1->2!)
                max_warm_w = max((rx1 - rx0 for rx0, rx1 in warm_runs), default=0)
                if warm_cnt > prev_warm_count and (now - last_warm_spawn_s) >= 0.25:
                    for _ in range(warm_cnt - prev_warm_count):
                        entry: dict[str, Any] = {
                            "started": now,
                            "rgb_start": rgb.copy(),
                            "peak_w": max_warm_w,
                            "launched": False,
                            "key": None,
                            "done": asyncio.Event(),
                        }
                        ready_queue.append(entry)
                    last_warm_spawn_s = now
                if warm_cnt > 0 and ready_queue:
                    ready_queue[-1]["peak_w"] = max(ready_queue[-1]["peak_w"], max_warm_w)

                # Launch async classification early (~0.06-0.10s into warm bar) so the result lands
                # BEFORE cyan onset even on fast L4/L5 lead times (0.80-0.95s) and avoids -np 1 queueing!
                for entry in list(ready_queue):
                    shrinking_fast = warm_cnt > 0 and entry["peak_w"] >= 60 and max_warm_w < entry["peak_w"] * 0.85
                    elapsed_w = now - entry["started"]
                    if not entry["launched"] and (elapsed_w >= 0.10 or shrinking_fast or (elapsed_w >= 0.06 and entry.get("rgb_start") is not None)):
                        if elapsed_w < 0.10 and not shrinking_fast:
                            # Check if clear scene motion is already visible between start and now
                            ha = entry["rgb_start"].shape[0]
                            diff_mean = float(np.mean(np.abs(rgb[int(ha*0.24):int(ha*0.72), ::4].astype(np.int16) - entry["rgb_start"][int(ha*0.24):int(ha*0.72), ::4].astype(np.int16))))
                            if diff_mean < 0.8:
                                continue
                        entry["launched"] = True
                        excl = [
                            e["key"]
                            for e in list(ready_queue) + [x[1] for x in awaiting_fire]
                            if e is not entry and e.get("key")
                        ]
                        t = asyncio.create_task(_classify_cue(entry, entry["rgb_start"], rgb.copy(), excl))
                        pending_tasks.add(t)
                        t.add_done_callback(pending_tasks.discard)
                        entry["rgb_start"] = None

                # Prune stale unconsumed warm entries older than 5s
                while ready_queue and (now - ready_queue[0]["started"]) > 5.0:
                    ready_queue.popleft()

                # Trigger exact active firing on any new CYAN bar (handles 0->1, 1->2, and simultaneous swap!)
                cyan_centers = [0.5 * (rx0 + rx1) for rx0, rx1 in cyan_runs]
                new_cyan_n = max(
                    cyan_cnt - prev_cyan_count,
                    sum(1 for cx in cyan_centers if all(abs(cx - px) > 70.0 for px in prev_cyan_centers))
                    if prev_cyan_centers
                    else cyan_cnt,
                )
                if new_cyan_n > 0 and (now - last_cyan_fire_s) >= 0.12:
                    for _ in range(new_cyan_n):
                        if ready_queue:
                            ent = ready_queue.popleft()
                            if not ent["launched"]:
                                ent["launched"] = True
                                excl = [
                                    e["key"]
                                    for e in list(ready_queue) + [x[1] for x in awaiting_fire]
                                    if e is not ent and e.get("key")
                                ]
                                t = asyncio.create_task(_classify_cue(ent, ent["rgb_start"], rgb.copy(), excl))
                                pending_tasks.add(t)
                                t.add_done_callback(pending_tasks.discard)
                                ent["rgb_start"] = None
                            awaiting_fire.append((now, ent))
                        else:
                            ent = {
                                "started": now,
                                "rgb_start": None,
                                "peak_w": 0,
                                "launched": True,
                                "key": None,
                                "done": asyncio.Event(),
                            }
                            excl = [
                                e["key"]
                                for e in list(ready_queue) + [x[1] for x in awaiting_fire]
                                if e is not ent and e.get("key")
                            ]
                            t = asyncio.create_task(_classify_cue(ent, rgb.copy(), rgb.copy(), excl))
                            pending_tasks.add(t)
                            t.add_done_callback(pending_tasks.discard)
                            awaiting_fire.append((now, ent))
                    last_cyan_fire_s = now
                    last_cue_activity_s = now
                elif warm_cnt == 0 and prev_warm_count > 0 and cyan_cnt == 0 and ready_queue:
                    # 1-phase shrinking warm bar finished without a cyan phase
                    ent = ready_queue.popleft()
                    if not ent["launched"] and ent.get("rgb_start") is not None:
                        ent["launched"] = True
                        t = asyncio.create_task(_classify_cue(ent, ent["rgb_start"], rgb.copy(), []))
                        pending_tasks.add(t)
                        t.add_done_callback(pending_tasks.discard)
                        ent["rgb_start"] = None
                    awaiting_fire.append((now, ent))
                prev_warm_count = warm_cnt
                prev_cyan_count = cyan_cnt
                prev_cyan_centers = cyan_centers

                # Fire any cyan-triggered entries whose classification is ready (within 1.25s active window)
                still_waiting: deque[tuple[float, dict[str, Any]]] = deque()
                while awaiting_fire:
                    onset_s, ent = awaiting_fire.popleft()
                    if ent["done"].is_set():
                        chosen = ent.get("key")
                        all_yes = ent.get("all_yes") or []
                        if (
                            chosen
                            and chosen == getattr(self, "_last_cue_key", "")
                            and (now - getattr(self, "_last_cue_key_s", 0.0)) < 0.90
                            and len(all_yes) > 1
                        ):
                            alt = next((k for k in all_yes if k != chosen and k in valid_set), None)
                            if alt:
                                chosen = alt
                        if chosen and chosen in valid_set and (now - onset_s) <= 1.25:
                            await self.actor._press_chord(chosen, hold_ms=16.0)
                            self._last_cue_key = chosen
                            self._last_cue_key_s = now
                            last_fired_at[chosen] = now
                            hits += 1
                            last_cue_activity_s = now
                            if hits >= max_hits:
                                break
                    elif (now - onset_s) <= 1.15:
                        still_waiting.append((onset_s, ent))
                awaiting_fire = still_waiting
                if hits >= max_hits:
                    break
                if (now - last_cue_activity_s) >= 22.0 and not ready_queue and not awaiting_fire:
                    self.result.status = "not_found"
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
            for t in (
                self.step.release_on
                or "show everything|let go|release|stop hiding|stop covering|unmask|all clear"
            ).split("|")
            if t.strip()
        ]
        orig_partial = getattr(self.source, "partial_interval_s", None)
        if isinstance(orig_partial, (int, float)) and orig_partial > 0.09:
            self.source.partial_interval_s = 0.09

        client = self.actor.client
        held = False
        active_label = ""
        cur_pt: tuple[float, float] | None = None
        card_rgb_ref: Any = None
        label_colors: dict[str, Any] = {}
        last_intent_onset = -1e9
        last_release_recv = -1e9
        vx_norm = 0.0
        last_pt_t = 0.0
        last_ocr_s = 0.0
        ocr_in_flight = False
        frames = lost = switches = reacquires = 0

        _NEG_OR_REL_RE = (
            "don't ", "do not ", "avoid ", "not ", "never ",
            "let go of ", "stop covering ", "stop hiding ", "unmask ", "release ",
        )

        def _parse_voice_intent(text: str) -> tuple[str, str]:
            low = text.casefold()
            # Find the latest mention among release phrases and target labels (supports full or leading keyword match)
            best_pos = -1
            best_kind = ""
            best_val = ""
            for r in release_terms:
                pos = low.rfind(r)
                if pos > best_pos:
                    best_pos, best_kind, best_val = pos, "release", r
            for tgt in targets:
                tl = tgt.casefold()
                cand_phrases = [tl]
                parts_w = tl.split()
                if parts_w:
                    first_w = parts_w[0]
                    last_w = parts_w[-1]
                    if len(first_w) >= 5 and first_w not in cand_phrases:
                        cand_phrases.append(first_w)
                    if len(last_w) >= 5 and last_w not in cand_phrases:
                        cand_phrases.append(last_w)
                for ph in cand_phrases:
                    pos = low.rfind(ph)
                    if pos > best_pos:
                        pre = low[max(0, pos - 28) : pos]
                        if any(neg in pre for neg in _NEG_OR_REL_RE):
                            continue
                        best_pos, best_kind, best_val = pos, "target", tgt
            # Also learn newly spoken target fields dynamically if omitted from initial voice_targets
            if best_kind != "target":
                _FILLER_TGT = {
                    "it", "that", "this", "them", "everything", "all", "both", "none",
                    "nothing", "screen", "camera", "view", "feed", "stream", "video", "audio",
                    "field", "card", "box", "one", "up", "now", "again",
                }
                for m_dyn in re.finditer(
                    r"\b(?:hide|cover|mask|redact|protect|block|blur)\s+(?:the\s+|my\s+|their\s+|that\s+|this\s+)?([a-z][a-z ]{2,22}?)(?=[.,!?;:]|\s+(?:now|please|again|and|or|then|too|for|from|on|in|quickly|fast)\b|$)",
                    low,
                ):
                    cand = re.sub(r"\s+", " ", m_dyn.group(1)).strip()
                    if not cand or cand in _FILLER_TGT or any(w in _FILLER_TGT for w in cand.split() if len(cand.split()) == 1):
                        continue
                    pos = m_dyn.start(1)
                    if pos > best_pos:
                        pre = low[max(0, pos - 28) : pos]
                        if any(neg in pre for neg in _NEG_OR_REL_RE):
                            continue
                        best_pos, best_kind, best_val = pos, "target", cand.capitalize()
            return best_kind, best_val

        def _find_card_by_color(rgb: Any, ref_col: Any, label_key: str) -> tuple[float, float] | None:
            """Locate a previously learned colored card anywhere in the playfield without OCR."""
            if ref_col is None:
                return None
            # Reject ambiguous matches if another cached label has nearly the same RGB color
            for ok, ocol in label_colors.items():
                if ok != label_key and ocol is not None and float(np.max(np.abs(ocol - ref_col))) < 35.0:
                    return None
            h, w = rgb.shape[:2]
            y0, y1 = int(h * 0.19), int(h * 0.88)
            x0, x1 = int(w * 0.04), int(w * 0.96)
            patch = rgb[y0:y1, x0:x1].astype(np.float32)
            match = np.max(np.abs(patch - ref_col[None, None, :]), axis=2) < 42.0
            # Find row band with the largest horizontal run of matching card color
            row_cnt = match.sum(axis=1)
            ys = np.nonzero(row_cnt >= 40)[0]
            if ys.size < 16:
                return None
            # Pick largest contiguous y-band (one card)
            best_y0 = best_y1 = int(ys[0])
            cur_y0 = cur_y1 = int(ys[0])
            for yv in ys[1:]:
                yv_i = int(yv)
                if yv_i - cur_y1 <= 12:
                    cur_y1 = yv_i
                else:
                    if (cur_y1 - cur_y0) > (best_y1 - best_y0):
                        best_y0, best_y1 = cur_y0, cur_y1
                    cur_y0 = cur_y1 = yv_i
            if (cur_y1 - cur_y0) > (best_y1 - best_y0):
                best_y0, best_y1 = cur_y0, cur_y1
            if (best_y1 - best_y0) < 16:
                return None
            col_cnt = match[best_y0 : best_y1 + 1].sum(axis=0)
            xs = np.nonzero(col_cnt >= max(8, (best_y1 - best_y0) // 3))[0]
            if xs.size < 45:
                return None
            cx_px = x0 + 0.5 * float(xs[0] + xs[-1])
            card_h = float(best_y1 - best_y0)
            cy_px = y0 + 0.5 * float(best_y0 + best_y1) + min(22.0, max(10.0, 0.14 * card_h))
            return (cx_px * 1000.0 / max(1, w - 1), min(980.0, cy_px * 1000.0 / max(1, h - 1)))

        def _measure_card_color(rgb: Any, nx: float, ny: float) -> Any:
            """Sample the bright chromatic header band of a labeled card (never dark background or white body)."""
            h, w = rgb.shape[:2]
            px = int(round(nx * (w - 1) / 1000.0))
            py = int(round(ny * (h - 1) / 1000.0))
            # Search upward from the white value body to hit the card's colored header stripe
            y0 = max(int(h * 0.19), py - 78)
            y1 = min(h - 2, py + 4)
            x0 = max(4, px - 65)
            x1 = min(w - 4, px + 65)
            if y1 <= y0 or x1 <= x0:
                return None
            patch = rgb[y0:y1, x0:x1].astype(np.float32)
            lum = patch.mean(axis=2)
            sat = patch.max(axis=2) - patch.min(axis=2)
            chrom = (lum > 115.0) & (sat > 22.0)
            if int(np.count_nonzero(chrom)) < 25:
                return None
            return np.median(patch[chrom], axis=0).astype(np.float32)

        def _track_card_around_mask(rgb: Any, pred_x: float, pred_y: float, ref_col: Any) -> tuple[float, float] | None:
            """Locate a colored card horizontally even when a cursor-attached mask occludes its center."""
            if ref_col is None:
                return None
            h, w = rgb.shape[:2]
            px = int(round(pred_x * (w - 1) / 1000.0))
            py = int(round(pred_y * (h - 1) / 1000.0))
            # Extend upward to capture the card header band even when pred_y sits on the white value body
            y0 = max(int(h * 0.19), py - 78)
            y1 = min(h - 2, py + 32)
            x0 = max(0, px - 260)
            x1 = min(w, px + 260)
            if y1 - y0 < 12 or x1 - x0 < 40:
                return None
            patch = rgb[y0:y1, x0:x1].astype(np.float32)
            dist = np.max(np.abs(patch - ref_col[None, None, :]), axis=2)
            match = dist < 42.0
            col_cnt = match.sum(axis=0)
            active_cols = col_cnt >= 6
            # Pick the longest contiguous horizontal run (bridging small mask gaps <=16px) so stray pixels never skew center
            runs: list[tuple[int, int]] = []
            st_i: int | None = None
            gap = 0
            for ci, v in enumerate(active_cols):
                if v:
                    if st_i is None:
                        st_i = ci
                    gap = 0
                elif st_i is not None:
                    gap += 1
                    # Bridge across a wide cursor-attached privacy mask (~240px) so the left/right card slivers
                    # stay fused into ONE full-width span instead of ping-ponging between edges.
                    if gap > 280:
                        runs.append((st_i, ci - gap))
                        st_i = None
                        gap = 0
            if st_i is not None:
                runs.append((st_i, len(active_cols) - gap - 1))
            if not runs:
                return None
            bx0, bx1 = max(runs, key=lambda r_pair: r_pair[1] - r_pair[0])
            if (bx1 - bx0) < 16:
                return None
            cx_px = x0 + 0.5 * float(bx0 + bx1)
            ys = np.nonzero(match[:, bx0 : bx1 + 1].sum(axis=1) >= 10)[0]
            if ys.size:
                card_h = float(ys[-1] - ys[0])
                cy_px = y0 + 0.5 * (float(ys[0]) + float(ys[-1])) + min(22.0, max(10.0, 0.14 * card_h))
            else:
                cy_px = float(py)
            return (cx_px * 1000.0 / max(1, w - 1), min(980.0, cy_px * 1000.0 / max(1, h - 1)))

        def _locate_label_field(rgb: Any, label: str) -> tuple[float, float] | None:
            ocr_inst = self.actor._fast_ocr
            if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
                ocr_inst = get_fast_ocr()
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return None
            # Single pass on header-masked view (avoids top-title collision & halves CPU load!)
            h, w = rgb.shape[:2]
            y_cut = int(round(h * 0.19))
            masked = rgb.copy()
            masked[:y_cut, :, :] = 18
            jpeg2 = self._encode_masked_jpeg(masked, quality=85)
            # Card headers have a value line directly underneath; disable paragraph-wrap rejection here.
            res2 = ocr_inst.locate_targets(jpeg2, [label], require_isolated_single=False)
            hit2 = res2[0] if res2 else None
            if hit2 is not None and hit2.status == "found" and hit2.point is not None and hit2.point[1] > 190.0:
                nx, ny = hit2.point
                px = int(round(nx * (w - 1) / 1000.0))
                py = int(round(ny * (h - 1) / 1000.0))
                y_lo = min(h - 1, py + max(8, int(h * 0.015)))
                y_hi = min(h, py + max(48, int(h * 0.095)))
                x_lo = max(0, px - max(30, int(w * 0.045)))
                x_hi = min(w, px + max(30, int(w * 0.045)))
                if y_hi > y_lo and x_hi > x_lo:
                    sub_box = rgb[y_lo:y_hi, x_lo:x_hi]
                    bright = (sub_box[:, :, 0] > 235) & (sub_box[:, :, 1] > 235) & (sub_box[:, :, 2] > 235)
                    bys = np.nonzero(bright.sum(axis=1) >= max(12, sub_box.shape[1] // 3))[0]
                    if bys.size >= 8:
                        ny = min(980.0, (y_lo + 0.5 * (float(bys[0]) + float(bys[-1]))) * 1000.0 / max(1, h - 1))
                    elif float(np.mean(sub_box)) > 190.0:
                        ny = min(980.0, ny + 48.0)
                return (nx, ny)
            return None

        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                for ev in self.speech():
                    kind, val = _parse_voice_intent(ev.text)
                    if kind == "release":
                        if ev.received < last_release_recv - 0.02:
                            continue
                        last_release_recv = max(last_release_recv, ev.received)
                        last_intent_onset = max(last_intent_onset, ev.onset)
                        if held:
                            await client.button("left", False)
                            held = False
                        active_label = ""
                        cur_pt = None
                        card_rgb_ref = None
                        vx_norm = 0.0
                        switches += 1
                    elif kind == "target" and val.casefold() != active_label.casefold():
                        if ev.onset < last_intent_onset - 0.05:
                            continue
                        last_intent_onset = max(last_intent_onset, ev.onset)
                        if held:
                            await client.button("left", False)
                            held = False
                        active_label = val
                        cur_pt = None
                        card_rgb_ref = None
                        vx_norm = 0.0
                        switches += 1

                frame_rgb, _, _ = await self.capture_rgb()
                frames += 1
                now = time.monotonic()

                if not active_label:
                    await asyncio.sleep(0.015)
                    continue

                if cur_pt is None:
                    lk = active_label.casefold()
                    pt: tuple[float, float] | None = None
                    if lk in label_colors:
                        pt = _find_card_by_color(frame_rgb, label_colors[lk], lk)
                        if pt is not None:
                            card_rgb_ref = label_colors[lk]
                    if pt is None:
                        if ocr_in_flight or (now - last_ocr_s) < 0.18:
                            await asyncio.sleep(0.015)
                            continue
                        ocr_in_flight = True
                        try:
                            pt = await asyncio.to_thread(_locate_label_field, frame_rgb, active_label)
                        finally:
                            ocr_in_flight = False
                            last_ocr_s = time.monotonic()
                        if pt is None:
                            await asyncio.sleep(0.015)
                            continue
                        card_rgb_ref = _measure_card_color(frame_rgb, pt[0], pt[1])
                        if card_rgb_ref is not None:
                            label_colors[lk] = card_rgb_ref
                    await asyncio.sleep(0.04)
                    frame2, _, _ = await self.capture_rgb()
                    now2 = time.monotonic()
                    pt2 = _track_card_around_mask(frame2, pt[0], pt[1], card_rgb_ref)
                    if pt2 is not None and (now2 - now) > 0.005:
                        dt0 = now2 - now
                        vx_norm = max(-450.0, min(450.0, (pt2[0] - pt[0]) / dt0))
                        cur_pt = (pt2[0], pt[1])
                    else:
                        cur_pt = pt
                        vx_norm = 0.0
                    last_pt_t = now2
                    lost = 0
                    await self.move(self.actor._norm_to_screen(cur_pt, self.region))
                    if not held and not self.interrupted():
                        await client.button("left", True)
                        held = True
                    continue

                dt = max(0.004, min(0.15, now - last_pt_t))
                pred_x = max(15.0, min(985.0, cur_pt[0] + vx_norm * dt))
                pred_y = cur_pt[1]
                tracked = _track_card_around_mask(frame_rgb, pred_x, pred_y, card_rgb_ref)
                if tracked is not None:
                    new_vx = (tracked[0] - cur_pt[0]) / dt
                    if abs(new_vx) <= 500.0:
                        vx_norm = 0.65 * new_vx + 0.35 * vx_norm
                    cur_pt = (tracked[0], 0.35 * tracked[1] + 0.65 * cur_pt[1])
                    last_pt_t = now
                    lost = 0
                    # Velocity lead cancels ~48ms capture+Wayland+canvas compositor lag on moving cards
                    lead_x = cur_pt[0] + (vx_norm * 0.048 if abs(vx_norm) > 35.0 else 0.0)
                    aim_pt = (max(15.0, min(985.0, lead_x)), cur_pt[1])
                    await self.move(self.actor._norm_to_screen(aim_pt, self.region))
                else:
                    lost += 1
                    # Try instant full-playfield color re-lock BEFORE coasting/releasing the mask!
                    lk = active_label.casefold()
                    col_relock = _find_card_by_color(frame_rgb, card_rgb_ref, lk) if card_rgb_ref is not None else None
                    if col_relock is not None:
                        new_vx = (col_relock[0] - cur_pt[0]) / dt
                        if abs(new_vx) <= 500.0:
                            vx_norm = 0.55 * new_vx + 0.45 * vx_norm
                        cur_pt = (col_relock[0], 0.35 * col_relock[1] + 0.65 * cur_pt[1])
                        last_pt_t = now
                        lost = 0
                        lead_x = cur_pt[0] + (vx_norm * 0.048 if abs(vx_norm) > 35.0 else 0.0)
                        await self.move(self.actor._norm_to_screen((max(15.0, min(985.0, lead_x)), cur_pt[1]), self.region))
                    elif lost <= 7 and abs(vx_norm) > 1.0:
                        cur_pt = (pred_x, pred_y)
                        last_pt_t = now
                        await self.move(self.actor._norm_to_screen(cur_pt, self.region))
                    elif not ocr_in_flight and (now - last_ocr_s) >= 0.22:
                        if held:
                            await client.button("left", False)
                            held = False
                            await asyncio.sleep(0.03)
                            frame_rgb, _, _ = await self.capture_rgb()
                            now = time.monotonic()
                        ocr_in_flight = True
                        try:
                            pt = await asyncio.to_thread(_locate_label_field, frame_rgb, active_label)
                        finally:
                            ocr_in_flight = False
                            last_ocr_s = time.monotonic()
                        if pt is not None:
                            new_col = _measure_card_color(frame_rgb, pt[0], pt[1])
                            if new_col is not None:
                                card_rgb_ref = new_col
                                label_colors[active_label.casefold()] = new_col
                            cur_pt = pt
                            last_pt_t = time.monotonic()
                            lost = 0
                            reacquires += 1
                            await self.move(self.actor._norm_to_screen(cur_pt, self.region))
                            if not self.interrupted():
                                await client.button("left", True)
                                held = True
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
        # Guard against mistaken arming on non-slideshow screens: exit cleanly if no preview appears.
        no_preview_limit_s = max(14.0, min(30.0, float(self.step.idle_timeout_ms or 16000.0) / 1000.0))
        saw_preview = False
        while time.monotonic() < self.deadline and not self.interrupted():
            rgb, sampled, _ = await self.capture_rgb()
            for event in self.speech():
                if not event.partial:
                    memory.hear(event.text, event.onset, event.received)
                    requests += 1
            frames += 1
            selection = memory.update(rgb, sampled)
            if memory.history:
                saw_preview = True
            elif not saw_preview and not self.result.clicks and (time.monotonic() - self.start) >= no_preview_limit_s:
                self.result.status = "not_found"
                break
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
        import re as _re

        step = self.step
        if self.source is None or not step.keys or parse_key_spec(step.keys)[1] is None:
            raise ValueError("speech_loop needs live audio and a key")
        if step.stop_keys and parse_key_spec(step.stop_keys)[1] is None:
            raise ValueError("unknown stop key")
        # Guard against inverted/duplicate loop key matching stop_keys (e.g. model passing "space" for both)
        loop_key = str(step.keys or "").strip()
        if step.stop_keys and loop_key.lower() == str(step.stop_keys).strip().lower():
            loop_key = "return" if str(step.stop_keys).strip().lower() == "space" else loop_key
        eff_addressee = str(step.addressee or "").strip()
        if eff_addressee.casefold() in ("<your name>", "your name", "agent", "you", "player", "name", "none", ""):
            eff_addressee = ""
        if not eff_addressee:
            goal_txt = str(getattr(self.actor, "_active_goal", "") or "")
            m_addr = _re.search(
                r"\b(?:you are|you're|your name is|called|respond to|act as)\s+([A-Z][a-z]{1,15})\b",
                goal_txt,
            )
            if m_addr:
                eff_addressee = m_addr.group(1)
        if not eff_addressee:
            try:
                from .fast_ocr import get_fast_ocr
                ocr_s = getattr(self.actor, "_fast_ocr", None) or (get_fast_ocr() if getattr(self.actor, "_use_fast_ocr", True) else None)
                if ocr_s is not None and getattr(ocr_s, "available", False):
                    rgb_i, _, _ = await self.capture_rgb()
                    scr_txt = ocr_s.extract_text(self._encode_masked_jpeg(rgb_i, quality=85))
                    m_scr = _re.search(r"\b(?:you are|you're|your name is)\s+([A-Z]?[a-z]{2,15})\b", scr_txt, _re.I)
                    if m_scr:
                        eff_addressee = m_scr.group(1).strip(".,!?;:").capitalize()
            except Exception:
                pass
        orig_partial = getattr(self.source, "partial_interval_s", None)
        if isinstance(orig_partial, (int, float)) and orig_partial > 0.12:
            self.source.partial_interval_s = 0.12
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
                    # Avoid committing to unfinished negations or quotes when addressee is unknown.
                    if event.partial and not eff_addressee:
                        continue
                    if addressed_stop(event.text, eff_addressee, require_name=False):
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
                    await self.actor._press_chord(loop_key)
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
        locked_sample = False
        consec_tonal = 0
        max_consec_tonal = 0
        no_sample_limit_s = max(
            14.0, min(30.0, float(getattr(step, "idle_timeout_ms", 0) or 18000.0) / 1000.0)
        )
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
                        if ev_midi is None:
                            consec_tonal = 0
                        else:
                            consec_tonal += 1
                            if consec_tonal > max_consec_tonal:
                                max_consec_tonal = consec_tonal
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
                                locked_sample = True
                                if relearning:
                                    resets += 1
                                    self.result.metrics["reference_resets"] = resets
                                    relearning = False
                                notes.clear()
                                playback_seen = 0
                                # Process this post-gap event as the first playback note below.
                                learning = False
                            else:
                                if reference and (gap >= 0.95 or (len(reference) < 3 and gap >= 0.55)):
                                    reference.clear()
                                    ref_levels.clear()
                                reference.append(int(ev_midi))
                                if ev_lvl > 0.0:
                                    ref_levels.append(ev_lvl)
                                last_ts = ev_ts
                                if target_len > 0 and len(reference) == target_len:
                                    locked_sample = True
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
                        note_m = int(ev_midi)
                        # Octave-fold rare bass subharmonic pulls on loud lead notes back into lead register
                        if reference and ref_levels and ev_lvl >= 0.65 * statistics.median(ref_levels):
                            ref_lo = min(reference)
                            while note_m <= ref_lo - 10:
                                note_m += 12
                        notes.append(note_m)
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
                if length != 0 and not hits:
                    elapsed_s = time.monotonic() - self.start
                    # Keep listening longer when a real tonal stream is present (e.g. late entry mid-round),
                    # while still bailing fast on non-tonal speech/misroutes.
                    eff_limit_s = max(no_sample_limit_s, 45.0) if max_consec_tonal >= 3 else no_sample_limit_s
                    if (not locked_sample and elapsed_s >= eff_limit_s) or (
                        elapsed_s >= eff_limit_s + 10.0
                    ):
                        self.result.status = "not_found"
                        self.result.metrics["no_sample"] = True
                        break
                await asyncio.sleep(0.004)
            if self.result.status == "ok" and not hits:
                self.result.status = "timeout"
        finally:
            if hits:
                self.result.metrics["fired"] = hits
