"""Bounded, cancellable screen/audio actions executed between planner turns."""
from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .keymap import MODIFIER_NAMES, parse_key_spec
from .speech_control import addressed_stop

from .reactive_bench import ReactiveBenchMixin, _box, _coords

_log = logging.getLogger(__name__)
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


class ReactiveControl(ReactiveBenchMixin):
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
        except Exception as exc:
            _log.debug("ignored fallback error in reactive:%d: %s", 381, exc)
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
        # Guard against mistaken arming on non-slideshow or pre-start static screens.
        no_preview_limit_s = max(14.0, min(30.0, float(self.step.idle_timeout_ms or 16000.0) / 1000.0))
        no_static_limit_s = max(18.0, min(35.0, no_preview_limit_s + 10.0))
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
            elapsed_s = time.monotonic() - self.start
            if not self.result.clicks and (
                (not saw_preview and elapsed_s >= no_preview_limit_s)
                or (not requests and len(memory.history) <= 1 and elapsed_s >= no_static_limit_s)
            ):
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
            except Exception as exc:
                _log.debug("ignored fallback error in reactive:%d: %s", 1297, exc)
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
