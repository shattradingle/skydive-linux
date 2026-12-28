"""Bounded, cancellable screen/audio actions executed between planner turns."""
from __future__ import annotations

import asyncio
import io
import math
import time
from dataclasses import dataclass, field
from typing import Any

from .keymap import parse_key_spec
from .speech_control import addressed_stop

KINDS = frozenset({"draw_path", "hold_and_track", "watch_trigger", "hold_key", "speech_loop", "audio_trigger"})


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


class VisualCue:
    """Edge-triggered ROI watcher. Rearm only after a quiet frame."""

    def __init__(self, box: Any, threshold: float, color: Any = None, tolerance: int = 54) -> None:
        self.box = _box(box)
        if not 0 < threshold <= 1:
            raise ValueError("invalid changed-pixel fraction")
        self.threshold = threshold
        self.color = _coords(color, 3) if color is not None else None
        if self.color and max(self.color) > 255:
            raise ValueError("invalid RGB")
        self.tolerance = max(1, min(120, tolerance))
        self.prev = None
        self.armed = True

    def update(self, rgb: Any) -> bool:
        import numpy as np

        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = self.box
        left, top = int(x1 * w / 1000), int(y1 * h / 1000)
        roi = rgb[top:math.ceil(y2 * h / 1000), left:math.ceil(x2 * w / 1000)].astype(np.int16)
        if not roi.size:
            return False
        if self.color is not None:
            active = np.all(np.abs(roi - np.asarray(self.color, dtype=np.int16)) <= self.tolerance, axis=2)
        else:
            prev, self.prev = self.prev, roi
            if prev is None or prev.shape != roi.shape:
                return False
            active = np.max(np.abs(roi - prev), axis=2) >= self.tolerance
        fraction = np.count_nonzero(active) / active.size
        if fraction < self.threshold * 0.5:
            self.armed = True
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
        self.deadline = self.start + max(0.01, min(60, step.track_timeout_ms / 1000))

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
        while not self.interrupted():
            remaining = end - time.monotonic()
            if remaining <= 0:
                return True
            await asyncio.sleep(min(remaining, 0.016))
        return False

    async def run(self) -> Reaction:
        try:
            step = self.step
            action = "drag" if step.kind in {"draw_path", "hold_and_track"} else "key"
            for text in [step.target, str(step.keys), step.stop_keys] + [str(c.get("keys", "")) for c in step.cues]:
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

    async def capture(self) -> bytes:
        return await self.actor._capture_masked(region=self.region, quality=78)

    async def target(self, jpeg: bytes) -> Any:
        hits, ocr, vlm, kv = await self.actor._locate_batch(jpeg, [self.step.target], self.http, region=self.region)
        self.result.metrics.update(ocr=ocr, vlm=vlm, kv=kv)
        hit = hits[0]
        if not hit or hit.status != "found" or hit.point is None:
            self.result.status = "not_found"
            return None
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

    def speech(self) -> list[Any]:
        if self.source is None:
            return []
        events = self.source.speech_since(self.seq)
        if events:
            self.seq = events[-1].seq
        return [e for e in events if e.received >= self.start and e.onset >= self.start - 0.25]

    async def hold_and_track(self) -> None:
        from .tracking import LocalMotionTracker

        jpeg = await self.capture()
        hit = await self.target(jpeg)
        if not hit or self.interrupted() or time.monotonic() >= self.deadline:
            return
        tracker = LocalMotionTracker(jpeg, *hit.point, radius=24)
        await self.move(self.actor._norm_to_screen(hit.point, self.region))
        frames = lost = 0
        client = self.actor.client
        try:
            if self.interrupted():
                return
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
                frame = await self.capture()
                point, _, score = tracker.update(frame)
                frames += 1
                if score < 0.4:
                    lost += 1
                    if lost >= 5:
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
            self.result.metrics.update(frames=frames, fps=round(frames / max(.001, time.monotonic() - self.start), 2))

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
        import numpy as np
        from PIL import Image

        s = self.step
        configs = s.cues or [{"watch_box": s.watch_box, "keys": s.keys, "color": s.color}]
        if len(configs) > 24:
            raise ValueError("too many cues")
        cues = [(VisualCue(c["watch_box"], float(c.get("threshold", s.threshold)), c.get("color")),
                 c.get("keys", s.keys)) for c in configs]
        click = any(not keys for _, keys in cues)
        if click and (not s.target or len(cues) != 1):
            raise ValueError("supply keys or one explicit click target")
        hit = await self.target(await self.capture()) if click else None
        if click and not hit:
            return
        for _, keys in cues:
            if keys and parse_key_spec(keys)[1] is None:
                raise ValueError("invalid trigger key")
        last = [0.0] * len(cues)
        frames = fired = 0
        while time.monotonic() < self.deadline and not self.interrupted():
            jpeg = await self.capture()
            sampled = time.monotonic()
            with Image.open(io.BytesIO(jpeg)) as im:
                rgb = np.asarray(im.convert("RGB"))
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
                    if self.actor._check_chrome_guard(s.target, hit, jpeg):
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
        self.result.metrics.update(frames=frames, fired=fired)
        if not fired and self.result.status == "ok":
            self.result.status = "timeout"

    async def speech_loop(self) -> None:
        step = self.step
        if self.source is None or not step.keys or parse_key_spec(step.keys)[1] is None:
            raise ValueError("speech_loop needs live audio and a key")
        if step.stop_keys and parse_key_spec(step.stop_keys)[1] is None:
            raise ValueError("unknown stop key")
        next_press = self.start
        count = 0
        while time.monotonic() < self.deadline and not self.interrupted():
            for event in self.speech():
                # Avoid committing to unfinished negations or quotes.
                if event.partial and not step.addressee:
                    continue
                if addressed_stop(event.text, step.addressee, require_name=False):
                    delay = (time.monotonic() - event.received) * 1000
                    if step.stop_keys:
                        await self.actor._press_chord(step.stop_keys)
                    self.result.status = "interrupted"
                    self.result.metrics.update(reaction_ms=round(delay, 2), stopped=True, presses=count)
                    return
            if time.monotonic() >= next_press:
                await self.actor._press_chord(step.keys)
                count += 1
                next_press = time.monotonic() + max(0.08, step.interval_ms / 1000)
            await asyncio.sleep(0.01)
        self.result.metrics.update(presses=count, stopped=False)

    async def audio_trigger(self) -> None:
        from .audio_dsp import detect_reference_change, matches_phrase

        dsp = getattr(self.source, "dsp", None)
        step = self.step
        if dsp is None or parse_key_spec(step.keys)[1] is None:
            raise ValueError("audio_trigger needs a DSP source and a key")
        length = int(step.sample_notes)
        if not 0 <= length <= 32:
            raise ValueError("invalid sample length")
        reset_on_pause_ms = int(getattr(step, "reset_on_pause_ms", 0) or 0)
        if reset_on_pause_ms < 0:
            raise ValueError("invalid reset_on_pause_ms")
        pause_s = reset_on_pause_ms / 1000.0
        on_beat = bool(getattr(step, "on_beat", False))
        notes: list[int] = []
        phrase_events: list[Any] = []
        relearning = False
        resets = 0
        seq = hits = 0
        reference: list[int] = []
        # Include notes from up to 2.5s before step start when learning a sample phrase so we don't miss its attack.
        cutoff = self.start - 2.5 if length else self.start
        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                for event in dsp.since(seq):
                    seq = event.seq
                    if event.timestamp < cutoff:
                        continue
                    if length:
                        if event.midi is None:
                            continue
                        if pause_s > 0.0:
                            if phrase_events:
                                gap_s = float(event.timestamp) - float(phrase_events[-1].timestamp)
                                if gap_s >= pause_s:
                                    notes.clear()
                                    if len(reference) < length:
                                        reference.clear()
                                        phrase_events.clear()
                                    else:
                                        relearning = True
                                        phrase_events = [phrase_events[-1]]
                                elif not relearning:
                                    phrase_events = [phrase_events[-1]]
                            phrase_events.append(event)
                        if len(reference) < length:
                            reference.append(int(event.midi))
                            continue
                        if relearning:
                            new_ref = detect_reference_change(
                                phrase_events,
                                silence_gap_s=pause_s,
                                min_notes=length,
                            )
                            if new_ref is not None:
                                reference = new_ref[:length]
                                notes.clear()
                                phrase_events = [event]
                                relearning = False
                                resets += 1
                                self.result.metrics["reference_resets"] = resets
                            continue
                        notes.append(int(event.midi))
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
