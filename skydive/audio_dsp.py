"""Streaming pitch, onset and rhythm analysis. Only NumPy is needed for DSP."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from threading import Lock

import numpy as np


@dataclass(frozen=True, slots=True)
class AudioEvent:
    seq: int
    timestamp: float  # monotonic clock, seconds at the centre of the analysis window
    hz: float
    level: float
    flux: float
    tonal: bool

    @property
    def midi(self) -> int | None:
        return round(69 + 12 * math.log2(self.hz / 440)) if self.tonal and self.hz > 0 else None


def estimate_bpm(times: list[float]) -> float | None:
    """Robust inter-onset tempo for a predominantly regular pulse."""
    if len(times) < 4:
        return None
    gaps = np.diff(times[-17:])
    gaps = gaps[(gaps >= 0.18) & (gaps <= 1.5)]
    if len(gaps) < 3:
        return None
    median = float(np.median(gaps))
    # Ignore isolated missed/extra onsets and decline irregular speech.
    regular = gaps[np.abs(gaps - median) < median * 0.12]
    if len(regular) < max(3, len(gaps) * 0.6):
        return None
    return round(60.0 / float(np.mean(regular)), 2)


def matches_phrase(notes: list[int], reference: list[int], *, transpose: bool = False) -> bool:
    """Compare the most recent complete phrase, preserving every interval."""
    if not reference or len(notes) < len(reference):
        return False
    recent = notes[-len(reference):]
    offset = recent[0] - reference[0] if transpose else 0
    return all(n == r + offset for n, r in zip(recent, reference, strict=True))


class AudioDSP:
    """Single-writer, multiple-reader spectral flux and pitch event stream.

    Buffer boundaries do not need to align to the 10 ms hop. Time is derived
    from the supplied end of the input block, never ASR completion time.
    """

    def __init__(self, sample_rate: int = 16000, *, floor: float = 0.005, history: int = 256) -> None:
        if sample_rate < 8000 or history < 1:
            raise ValueError("invalid sample rate or history")
        self.rate = sample_rate
        self.hop = round(0.01 * sample_rate)
        self.width = 4 * self.hop
        self.floor = floor
        self._window = np.hanning(self.width).astype(np.float32)
        self._nfft = 1 << (2 * self.width - 1).bit_length()
        self._buffer = np.empty(0, dtype=np.float32)
        self._prev: np.ndarray | None = None
        self._flux: deque[float] = deque(maxlen=32)
        self._last_onset = -math.inf
        self._events: deque[AudioEvent] = deque(maxlen=history)
        self._lock = Lock()
        self._seq = 0
        self._pending: tuple[float, float, float] | None = None
        self._last_level = 0.0
        self._last_end: float | None = None

    def _pitch(self, mag: np.ndarray) -> tuple[float, bool]:
        low = max(1, round(65 * self._nfft / self.rate))
        high = min(len(mag) - 1, round(2200 * self._nfft / self.rate))
        peak = int(np.argmax(mag[low:high])) + low
        # A strong second harmonic should not move the pitch up an octave.
        for div in (3, 2):
            i = round(peak / div)
            if i >= low and mag[i] > 0.38 * mag[peak] and mag[i] >= max(mag[i - 1], mag[i + 1]):
                peak = i
                break
        a, b, c = np.log(mag[peak - 1:peak + 2] + 1e-8)
        correction = float(0.5 * (a - c) / min(-1e-8, a - 2 * b + c))
        hz = (peak + max(-0.5, min(0.5, correction))) * self.rate / self._nfft
        local = mag[max(0, peak - 3):peak + 4]
        tonal = float(local @ local) > 0.36 * float(mag @ mag)
        return round(hz, 2), tonal

    def feed(self, samples: np.ndarray, *, end_time: float | None = None) -> list[AudioEvent]:
        chunk = np.asarray(samples, dtype=np.float32)
        if chunk.ndim != 1 or not np.isfinite(chunk).all():
            raise ValueError("expected finite mono float samples")
        if not chunk.size:
            return []
        end = time.monotonic() if end_time is None else end_time
        start = end - len(chunk) / self.rate
        if self._last_end is not None and abs(start - self._last_end) > 0.15:
            self._buffer = np.empty(0, dtype=np.float32)
            self._prev = None
            self._flux.clear()
            self._pending = None
            self._last_level = 0
        self._last_end = end
        buf = np.concatenate((self._buffer, chunk))
        events = []
        pos = 0
        while pos + self.width <= len(buf):
            x = buf[pos:pos + self.width]
            ts = end - (len(buf) - pos - self.width / 2) / self.rate
            pos += self.hop
            level = math.sqrt(float(x @ x) / self.width)
            prev_level, self._last_level = self._last_level, level
            if self._pending and ts - self._pending[0] >= 0.019:
                onset, strength, rise = self._pending
                self._pending = None
                hz, tonal = self._pitch(np.abs(np.fft.rfft(x * self._window, n=self._nfft)))
                self._seq += 1
                events.append(AudioEvent(self._seq, onset, hz, max(level, strength), rise, tonal))
            if level < self.floor:
                self._prev = None
                self._flux.append(0.0)
                continue
            mag = np.abs(np.fft.rfft(x * self._window, n=self._nfft))
            flux = 1.0 if self._prev is None else float(
                np.maximum(0, mag - self._prev).sum() / (mag.sum() + 1e-9)
            )
            self._prev = mag
            threshold = max(0.22, (float(np.median(self._flux)) * 2.8) if self._flux else 0)
            self._flux.append(flux)
            if ts - self._last_onset < 0.085 or flux < threshold or level < prev_level * 0.96:
                continue
            self._last_onset = ts
            # The first transient window may contain only a few cycles. Refine
            # pitch two hops later while keeping the original attack timestamp.
            self._pending = (ts, level, flux)
        self._buffer = buf[pos:].copy()
        with self._lock:
            self._events.extend(events)
        return events

    def since(self, seq: int = 0) -> list[AudioEvent]:
        with self._lock:
            return [e for e in self._events if e.seq > seq]

    def summary(self, window_s: float = 5.0) -> str:
        cutoff = time.monotonic() - window_s
        events = [e for e in self.since() if e.timestamp >= cutoff]
        if not events:
            return ""
        bpm = estimate_bpm([e.timestamp for e in events])
        tonal = [e for e in events if e.tonal]
        if bpm is None and len(tonal) < 3:
            return ""
        return f"Audio onsets={len(events)} BPM={bpm or '?'} recent MIDI pitches={[e.midi for e in tonal[-16:]]}"
