"""Streaming pitch, onset, melody contour and beat-phase analysis. Pure NumPy DSP."""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any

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


@dataclass(frozen=True, slots=True)
class PitchFrame:
    time_s: float
    midi: float
    hz: float
    confidence: float


@dataclass(frozen=True, slots=True)
class BeatEstimate:
    bpm: float
    next_beat_s: float
    confidence: float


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


def matches_phrase(
    notes: list[int],
    reference: list[int],
    *,
    transpose: bool = False,
    allow_mid_reset: bool = True,
) -> bool:
    """Compare the most recent complete phrase, preserving every interval.

    When ``allow_mid_reset`` is True (default), any suffix of ``notes`` matching
    ``reference`` succeeds (allowing a phrase to restart mid-stream). When False,
    ``notes`` must end on an exact phrase-length boundary.
    """
    if not reference or len(notes) < len(reference):
        return False
    if not allow_mid_reset and len(notes) % len(reference) != 0:
        return False
    recent = notes[-len(reference):]
    offset = recent[0] - reference[0] if transpose else 0
    return all(n == r + offset for n, r in zip(recent, reference, strict=True))


def detect_reference_change(
    events: Sequence[Any],
    silence_gap_s: float = 1.0,
    min_notes: int = 3,
) -> list[int] | None:
    """Detect a sustained silence gap followed by a new reference note phrase.

    Scans pitched events (``event.midi is not None``) in chronological order,
    locates the most recent inter-note gap ``>= silence_gap_s`` after at least
    one earlier note, and returns the post-gap MIDI sequence once at least
    ``min_notes`` pitched notes have arrived.
    """
    if silence_gap_s <= 0 or min_notes < 1:
        raise ValueError("silence_gap_s must be > 0 and min_notes >= 1")
    tonal = [e for e in events if getattr(e, "midi", None) is not None]
    if len(tonal) < min_notes + 1:
        return None
    gap_idx = -1
    for i in range(1, len(tonal)):
        if float(tonal[i].timestamp) - float(tonal[i - 1].timestamp) >= silence_gap_s:
            gap_idx = i
    if gap_idx < 0:
        return None
    tail = [int(e.midi) for e in tonal[gap_idx:]]
    if len(tail) < min_notes:
        return None
    return tail


class AudioDSP:
    """Single-writer, multiple-reader spectral flux, YIN melody contour, and beat-phase tracker.

    Buffer boundaries do not need to align to the 10 ms hop. Time is derived
    from the supplied end of the input block, never ASR completion time.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        *,
        floor: float = 0.005,
        history: int = 256,
        contour_history: int = 2048,
    ) -> None:
        if sample_rate < 8000 or history < 1 or contour_history < 1:
            raise ValueError("invalid sample rate or history")
        self.rate = sample_rate
        self.hop = round(0.01 * sample_rate)
        self.width = 4 * self.hop
        self.floor = floor
        self._window = np.hanning(self.width).astype(np.float32)
        self._nfft = 1 << (2 * self.width - 1).bit_length()
        # Zero-phase 6th-order Butterworth high-pass filter (fc = 235 Hz) for lead-melody isolation
        self._hpf_pad = self.width // 4
        self._hpf_nfft = 1 << (self.width + 2 * self._hpf_pad - 1).bit_length()
        hpf_freqs = np.fft.rfftfreq(self._hpf_nfft, d=1.0 / self.rate)
        r6 = (hpf_freqs / 235.0) ** 6
        self._hpf_gain = (r6 / (1.0 + r6)).astype(np.float32)
        # FFT size for exact linear autocorrelation in YIN (width + width//2)
        self._yin_nfft = 1 << (self.width + self.width // 2 - 1).bit_length()
        # Precomputed candidate BPM grid (60..180 BPM, 0.5 BPM step) for sliding-window beat lock
        self._bpm_grid = np.linspace(60.0, 180.0, 241, dtype=np.float64)
        self._period_grid = 60.0 / self._bpm_grid

        self._buffer = np.empty(0, dtype=np.float32)
        self._prev: np.ndarray | None = None
        self._prev_hp: np.ndarray | None = None
        self._flux: deque[float] = deque(maxlen=32)
        self._flux_hp: deque[float] = deque(maxlen=32)
        self._last_onset = -math.inf
        self._events: deque[AudioEvent] = deque(maxlen=history)
        self._contour: deque[PitchFrame] = deque(maxlen=contour_history)
        self._onsets: deque[float] = deque(maxlen=64)
        self._lock = Lock()
        self._seq = 0
        self._pending: tuple[float, float, float] | None = None
        self._last_level = 0.0
        self._last_hp_level = 0.0
        self._writer_last_end: float | None = None
        self._last_end: float | None = None

    def _highpass(self, x: np.ndarray) -> np.ndarray:
        pad = self._hpf_pad
        padded = np.pad(x, (pad, pad), mode="reflect")
        spec = np.fft.rfft(padded, n=self._hpf_nfft)
        filtered = np.fft.irfft(spec * self._hpf_gain, n=self._hpf_nfft)
        return filtered[pad:pad + self.width].astype(np.float32, copy=False)

    def _yin_pitch(
        self,
        x: np.ndarray,
        *,
        f_min: float = 65.0,
        f_max: float = 2200.0,
        threshold: float = 0.18,
    ) -> tuple[float, float]:
        """Pure-NumPy YIN pitch estimator with CMNDF and parabolic lag interpolation."""
        n = len(x)
        w = n // 2
        sig = x.astype(np.float64) - float(np.mean(x))
        sq = sig * sig
        cs = np.empty(n + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(sq, out=cs[1:])
        e0 = float(cs[w])
        if e0 < 1e-12:
            return 0.0, 0.0

        m = self._yin_nfft
        a_fft = np.fft.rfft(sig[:w], n=m)
        b_fft = np.fft.rfft(sig, n=m)
        ac = np.fft.irfft(np.conj(a_fft) * b_fft, n=m)[: w + 1]
        e_tau = cs[w : 2 * w + 1] - cs[: w + 1]
        diff = np.maximum(0.0, e0 + e_tau - 2.0 * ac)
        diff[0] = 0.0

        cmndf = np.ones(w + 1, dtype=np.float64)
        running = np.cumsum(diff[1:])
        taus = np.arange(1, w + 1, dtype=np.float64)
        valid = running > 1e-12
        cmndf[1:] = np.where(valid, diff[1:] * taus / np.where(valid, running, 1.0), 1.0)

        tau_min = max(2, int(math.floor(self.rate / f_max)))
        tau_max = min(w - 1, int(math.ceil(self.rate / f_min)))
        if tau_min >= tau_max:
            return 0.0, 0.0

        sub = cmndf[tau_min : tau_max + 1]
        below = np.flatnonzero(sub < threshold)
        if below.size:
            tau = int(below[0]) + tau_min
            while tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
        else:
            tau = int(np.argmin(sub)) + tau_min

        best_val = float(cmndf[tau])
        tau_refined = float(tau)
        if 1 <= tau < w:
            a, b, c = float(cmndf[tau - 1]), float(cmndf[tau]), float(cmndf[tau + 1])
            denom = a - 2.0 * b + c
            if denom > 1e-12:
                delta = max(-0.5, min(0.5, 0.5 * (a - c) / denom))
                tau_refined = tau + delta
        hz = self.rate / tau_refined if tau_refined > 0.0 else 0.0
        conf = max(0.0, min(1.0, 1.0 - best_val))
        return hz, conf

    def _has_fundamental_support(self, mag: np.ndarray, hz: float, *, f_low: float = 65.0) -> bool:
        """Require a genuine spectral peak near the estimated f0 to reject phantom chord subharmonics."""
        if hz <= 0.0:
            return False
        idx = int(round(hz * self._nfft / self.rate))
        if idx < 1 or idx >= len(mag) - 1:
            return False
        low_bin = max(1, int(round(f_low * self._nfft / self.rate)))
        high_bin = min(len(mag) - 1, int(round(2200.0 * self._nfft / self.rate)))
        if high_bin < low_bin:
            return False
        peak_band = float(np.max(mag[low_bin : high_bin + 1]))
        if peak_band <= 1e-12:
            return False
        lo = max(1, idx - 2)
        hi = min(len(mag) - 2, idx + 2)
        best = 0.0
        for k in range(lo, hi + 1):
            if mag[k] >= mag[k - 1] and mag[k] >= mag[k + 1] and mag[k] > best:
                best = float(mag[k])
        return best >= 0.15 * peak_band

    def _estimate_pitch(
        self,
        x: np.ndarray,
        mag_full: np.ndarray,
        x_hp: np.ndarray,
        mag_hp: np.ndarray,
        full_rms: float,
        hp_rms: float,
    ) -> tuple[float, float, bool]:
        """Extract dominant lead-melody pitch, suppressing low chord accompaniment when upper lead is present."""
        hz_full, conf_full = self._yin_pitch(x, f_min=65.0, f_max=2200.0)
        has_full_support = self._has_fundamental_support(mag_full, hz_full, f_low=65.0)
        if not has_full_support:
            conf_full *= 0.2

        hz, conf = hz_full, conf_full
        if hp_rms >= max(self.floor * 0.8, 0.20 * full_rms):
            hz_hp, conf_hp = self._yin_pitch(x_hp, f_min=220.0, f_max=2200.0)
            if not self._has_fundamental_support(mag_hp, hz_hp, f_low=220.0):
                conf_hp *= 0.2
            if conf_hp >= 0.65:
                # Preserve a solo low-register note whose upper harmonics happen to be periodic.
                ratio = (hz_hp / hz_full) if hz_full > 0.0 else 0.0
                harm_k = round(ratio)
                is_harmonic_of_clean_bass = (
                    has_full_support
                    and 0.0 < hz_full < 235.0
                    and hp_rms < 0.85 * full_rms
                    and conf_full >= 0.88
                    and conf_full >= conf_hp - 0.05
                    and harm_k >= 2
                    and abs(ratio - harm_k) <= 0.04 * harm_k
                )
                if not is_harmonic_of_clean_bass:
                    hz, conf = hz_hp, conf_hp

        tonal = hz >= 60.0 and conf >= 0.65
        return round(hz, 2), conf, tonal

    def feed(self, samples: np.ndarray, *, end_time: float | None = None) -> list[AudioEvent]:
        chunk = np.asarray(samples, dtype=np.float32)
        if chunk.ndim != 1 or not np.isfinite(chunk).all():
            raise ValueError("expected finite mono float samples")
        if not chunk.size:
            return []
        end = time.monotonic() if end_time is None else float(end_time)
        start = end - len(chunk) / self.rate
        if self._writer_last_end is not None and abs(start - self._writer_last_end) > 0.15:
            self._buffer = np.empty(0, dtype=np.float32)
            self._prev = None
            self._prev_hp = None
            self._flux.clear()
            self._flux_hp.clear()
            self._pending = None
            self._last_level = 0.0
            self._last_hp_level = 0.0
        self._writer_last_end = end
        buf = np.concatenate((self._buffer, chunk))
        events: list[AudioEvent] = []
        contour_frames: list[PitchFrame] = []
        new_onsets: list[float] = []
        pos = 0
        while pos + self.width <= len(buf):
            x = buf[pos : pos + self.width]
            ts = end - (len(buf) - pos - self.width / 2) / self.rate
            pos += self.hop
            level = math.sqrt(float(x @ x) / self.width)
            prev_level, self._last_level = self._last_level, level

            x_hp: np.ndarray | None = None
            hp_level = 0.0
            mag: np.ndarray | None = None
            mag_hp: np.ndarray | None = None

            if level >= self.floor:
                mag = np.abs(np.fft.rfft(x * self._window, n=self._nfft))
                x_hp = self._highpass(x)
                hp_level = math.sqrt(float(x_hp @ x_hp) / self.width)
                mag_hp = np.abs(np.fft.rfft(x_hp * self._window, n=self._nfft))

            prev_hp_level, self._last_hp_level = self._last_hp_level, hp_level

            pitch_result: tuple[float, float, bool] | None = None
            if level >= self.floor and mag is not None and x_hp is not None and mag_hp is not None:
                pitch_result = self._estimate_pitch(x, mag, x_hp, mag_hp, level, hp_level)
                hz_c, conf_c, _ = pitch_result
                if hz_c >= 60.0 and conf_c >= 0.45:
                    midi_f = 69.0 + 12.0 * math.log2(hz_c / 440.0)
                    contour_frames.append(PitchFrame(ts, round(midi_f, 4), hz_c, round(conf_c, 4)))

            if self._pending and ts - self._pending[0] >= 0.029:
                onset, strength, rise = self._pending
                self._pending = None
                if pitch_result is not None:
                    hz, _, tonal = pitch_result
                else:
                    hz, tonal = 0.0, False
                self._seq += 1
                events.append(AudioEvent(self._seq, onset, hz, max(level, strength), rise, tonal))

            if level < self.floor or mag is None or mag_hp is None:
                self._prev = None
                self._prev_hp = None
                self._flux.append(0.0)
                self._flux_hp.append(0.0)
                continue

            flux_full = 1.0 if self._prev is None else float(
                np.maximum(0.0, mag - self._prev).sum() / (mag.sum() + 1e-9)
            )
            self._prev = mag
            thresh_full = max(0.22, (float(np.median(self._flux)) * 2.8) if self._flux else 0.0)
            self._flux.append(flux_full)

            hp_active = hp_level >= max(self.floor, 0.25 * level)
            if not hp_active:
                flux_hp = 0.0
            elif self._prev_hp is None:
                flux_hp = 1.0
            else:
                flux_hp = float(np.maximum(0.0, mag_hp - self._prev_hp).sum() / (mag_hp.sum() + 1e-9))
            self._prev_hp = mag_hp
            thresh_hp = max(0.28, (float(np.median(self._flux_hp)) * 2.8) if self._flux_hp else 0.0)
            self._flux_hp.append(flux_hp)

            if ts - self._last_onset < 0.085:
                continue
            full_onset = flux_full >= thresh_full and level >= prev_level * 0.96
            hp_onset = (
                hp_level >= max(self.floor * 1.5, 0.30 * level)
                and flux_hp >= thresh_hp
                and hp_level >= prev_hp_level * 0.92
            )
            if not (full_onset or hp_onset):
                continue

            self._last_onset = ts
            new_onsets.append(ts)
            # The first transient window may overlap the previous note or attack transient.
            # Refine pitch three hops later while keeping the original attack timestamp.
            self._pending = (ts, level, max(flux_full, flux_hp))

        self._buffer = buf[pos:].copy()
        with self._lock:
            self._events.extend(events)
            self._contour.extend(contour_frames)
            self._onsets.extend(new_onsets)
            self._last_end = end
        return events

    def since(self, seq: int = 0) -> list[AudioEvent]:
        with self._lock:
            return [e for e in self._events if e.seq > seq]

    def pitch_contour(self, window_s: float = 4.0) -> list[PitchFrame]:
        """Return recent PitchFrame estimates within the trailing ``window_s`` seconds."""
        if window_s <= 0.0:
            return []
        with self._lock:
            if not self._contour:
                return []
            ref = self._last_end if self._last_end is not None else self._contour[-1].time_s
            cutoff = ref - float(window_s)
            return [f for f in self._contour if f.time_s >= cutoff]

    def beat_phase(self, now_s: float | None = None) -> BeatEstimate:
        """Estimate live tempo (60-180 BPM) and project the next beat onto ``now_s``.

        Uses recency-weighted phase coherence + IOI matching over a sliding onset
        window followed by linear regression on the consistent trailing beat cluster
        so abrupt tempo shifts lock within ~4-6 beats.
        """
        with self._lock:
            ref_end = self._last_end
            onsets_all = list(self._onsets)
        now = float(now_s) if now_s is not None else (ref_end if ref_end is not None else time.monotonic())
        if len(onsets_all) < 3:
            return BeatEstimate(bpm=0.0, next_beat_s=now, confidence=0.0)

        # Keep recent onsets up to now within a 6.5 s sliding window (at most 16 onsets).
        recent = [t for t in onsets_all if now - 6.5 <= t <= now + 0.05][-16:]
        if len(recent) < 3:
            return BeatEstimate(bpm=0.0, next_beat_s=now, confidence=0.0)

        t_arr = np.asarray(recent, dtype=np.float64)
        m = len(t_arr)
        idx_back = np.arange(m - 1, -1, -1, dtype=np.float64)
        w = np.exp(-idx_back / 3.5)
        w_sum = float(np.sum(w))

        # Vectorized phase coherence R(P) over 60-180 BPM grid
        rel = t_arr - t_arr[-1]
        periods = self._period_grid  # shape (G,)
        phases = (2.0 * np.pi) * (rel[:, None] / periods[None, :])  # (m, G)
        phasor = np.sum(w[:, None] * np.exp(1j * phases), axis=0)
        r_score = np.abs(phasor) / w_sum

        # Vectorized recency-weighted consecutive IOI match I(P) to reject double-tempo harmonics
        gaps = np.diff(t_arr)  # (m-1,)
        u = np.exp(-np.arange(m - 2, -1, -1, dtype=np.float64) / 3.5)
        u_sum = float(np.sum(u))
        sigma = 0.08 * periods[None, :]
        ioi_kern = np.exp(-0.5 * ((gaps[:, None] - periods[None, :]) / sigma) ** 2)
        i_score = np.sum(u[:, None] * ioi_kern, axis=0) / u_sum

        combined = 0.55 * r_score + 0.45 * i_score
        best_idx = int(np.argmax(combined))
        coarse_period = float(periods[best_idx])

        # Extract the trailing cluster of onsets consistent with coarse_period (handles tempo shifts cleanly)
        cluster = [float(t_arr[-1])]
        skipped = 0
        for i in range(m - 2, -1, -1):
            dt = cluster[-1] - float(t_arr[i])
            if dt <= 0.0:
                continue
            mult = round(dt / coarse_period)
            if 1 <= mult <= 2 and abs(dt - mult * coarse_period) <= 0.16 * mult * coarse_period:
                cluster.append(float(t_arr[i]))
                skipped = 0
            elif dt < 0.84 * coarse_period and skipped == 0:
                # Skip an isolated offbeat subdivision without breaking the trailing beat cluster
                skipped += 1
                continue
            else:
                break
        cluster.reverse()

        if len(cluster) >= 3:
            c_arr = np.asarray(cluster, dtype=np.float64)
            # Assign integer beat indices along the consistent trailing cluster
            beat_idx = np.zeros(len(c_arr), dtype=np.float64)
            for i in range(1, len(c_arr)):
                step = max(1, round((c_arr[i] - c_arr[i - 1]) / coarse_period))
                beat_idx[i] = beat_idx[i - 1] + step
            # Recency-weighted least-squares fit: t(n) = anchor + period * n
            cw = np.exp(-np.arange(len(c_arr) - 1, -1, -1, dtype=np.float64) / 4.0)
            cw_sum = float(np.sum(cw))
            n_mean = float(np.sum(cw * beat_idx)) / cw_sum
            t_mean = float(np.sum(cw * c_arr)) / cw_sum
            dn = beat_idx - n_mean
            denom = float(np.sum(cw * dn * dn))
            if denom > 1e-9:
                period = float(np.sum(cw * dn * (c_arr - t_mean))) / denom
                period = max(60.0 / 180.0, min(60.0 / 60.0, period))
                anchor = t_mean - period * n_mean
            else:
                period = coarse_period
                anchor = float(c_arr[-1])
            # Confidence from cluster phase coherence & residual timing accuracy
            c_phases = (2.0 * np.pi) * ((c_arr - anchor) / period)
            c_r = float(abs(np.sum(cw * np.exp(1j * c_phases)))) / cw_sum
            c_gaps = np.diff(c_arr) / np.maximum(1.0, np.diff(beat_idx))
            c_ioi = float(np.mean(np.exp(-0.5 * ((c_gaps - period) / (0.08 * period)) ** 2)))
            support = min(1.0, (len(c_arr) - 1) / 3.0)
            conf = (0.55 * c_r + 0.45 * c_ioi) * support
        else:
            period = coarse_period
            phi = float(np.angle(phasor[best_idx]))
            anchor = float(t_arr[-1]) + (phi / (2.0 * np.pi)) * period
            conf = float(combined[best_idx]) * min(1.0, (m - 1) / 4.0)

        # Decay confidence if beats stopped arriving for > 2.5 periods
        silence = max(0.0, now - float(t_arr[-1]))
        if silence > 2.5 * period:
            conf *= math.exp(-(silence - 2.5 * period) / (2.0 * period))
        conf = max(0.0, min(1.0, conf))

        k = math.floor((now - anchor) / period) + 1
        next_beat = anchor + k * period
        return BeatEstimate(
            bpm=round(60.0 / period, 2),
            next_beat_s=round(next_beat, 6),
            confidence=round(conf, 4),
        )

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
