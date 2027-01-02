from __future__ import annotations

import asyncio
import math
import time
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from seatbox.audio_dsp import (
    AudioDSP,
    BeatEstimate,
    PitchFrame,
    detect_reference_change,
    matches_phrase,
)
from seatbox.chunk_planner import _parse_steps_list
from seatbox.fast_actor import ActorStep, FastActor


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _synth_melody_over_pad(
    notes: list[int],
    *,
    rate: int = 16000,
    note_step_s: float = 0.45,
    note_dur_s: float = 0.30,
    start_s: float = 0.25,
    lead_amp: float = 0.42,
    pad_amp: float = 0.14,
) -> np.ndarray:
    """Synthesize harmonic-rich lead melody over a continuous C3+G3 bass pad."""
    total_s = start_s + len(notes) * note_step_s + 0.25
    n = int(round(total_s * rate))
    t = np.arange(n, dtype=np.float64) / rate

    # Continuous softer C3 (130.81 Hz) + G3 (196.00 Hz) bass pad with gentle 2nd harmonic
    c3 = _midi_to_hz(48)
    g3 = _midi_to_hz(55)
    sig = pad_amp * (
        0.60 * np.sin(2 * np.pi * c3 * t)
        + 0.15 * np.sin(2 * np.pi * 2 * c3 * t)
        + 0.55 * np.sin(2 * np.pi * g3 * t)
        + 0.12 * np.sin(2 * np.pi * 2 * g3 * t)
    )

    for idx, midi in enumerate(notes):
        t0 = start_s + idx * note_step_s
        t1 = t0 + note_dur_s
        i0 = int(round(t0 * rate))
        i1 = min(n, int(round(t1 * rate)))
        local_t = np.arange(i1 - i0, dtype=np.float64) / rate
        # Smooth 8 ms attack and 15 ms release envelope
        env = np.ones_like(local_t)
        atk = max(1, int(0.008 * rate))
        rel = max(1, int(0.015 * rate))
        env[:atk] = np.linspace(0.0, 1.0, atk)
        env[-rel:] = np.linspace(1.0, 0.0, rel)
        f0 = _midi_to_hz(midi)
        tone = (
            1.00 * np.sin(2 * np.pi * f0 * local_t)
            + 0.45 * np.sin(2 * np.pi * 2 * f0 * local_t)
            + 0.22 * np.sin(2 * np.pi * 3 * f0 * local_t)
        )
        sig[i0:i1] += lead_amp * env * (tone / 1.4)

    return sig.astype(np.float32)


def _synth_pulse_train(
    beat_times: list[float],
    *,
    total_s: float,
    rate: int = 16000,
    pulse_dur_s: float = 0.055,
    freq_hz: float = 330.0,
) -> np.ndarray:
    n = int(round(total_s * rate))
    sig = np.zeros(n, dtype=np.float64)
    plen = int(round(pulse_dur_s * rate))
    local_t = np.arange(plen, dtype=np.float64) / rate
    env = np.exp(-local_t / 0.018)
    env[: max(1, int(0.003 * rate))] *= np.linspace(0.0, 1.0, max(1, int(0.003 * rate)))
    pulse = 0.65 * env * np.sin(2 * np.pi * freq_hz * local_t)
    for bt in beat_times:
        i0 = int(round(bt * rate))
        i1 = min(n, i0 + plen)
        if i1 > i0 >= 0:
            sig[i0:i1] += pulse[: i1 - i0]
    return sig.astype(np.float32)


class _DummySeat:
    width, height = 240, 140
    hypr = None

    def __init__(self) -> None:
        self.keys: list[tuple[int, bool]] = []
        self.key_times: list[tuple[int, bool, float]] = []

    async def key(self, k: int, down: bool) -> None:
        self.keys.append((k, down))
        self.key_times.append((k, down, time.monotonic()))


def test_yin_melody_tracks_lead_note_over_low_chord_accompaniment():
    rate = 16000
    target = [72, 76, 79, 81, 79]  # C5-E5-G5-A5-G5
    distractor = [72, 76, 79, 80, 79]  # 1-semitone-off (G#5 instead of A5)

    pcm = _synth_melody_over_pad(target, rate=rate)
    dsp = AudioDSP(rate)
    chunk = 480  # 30 ms chunks
    for i in range(0, len(pcm), chunk):
        end = min(len(pcm), i + chunk)
        dsp.feed(pcm[i:end], end_time=end / rate)

    events = [e for e in dsp.since() if e.midi is not None]
    extracted_notes = [e.midi for e in events]
    assert extracted_notes == target

    # Pitch contour returns PitchFrame sequence covering the exact melody notes
    contour = dsp.pitch_contour(window_s=4.0)
    assert contour
    assert all(isinstance(f, PitchFrame) for f in contour)
    assert all(0.0 <= f.confidence <= 1.0 and f.hz > 0.0 for f in contour)
    # Collapse consecutive rounded MIDI values in high-confidence contour frames
    strong = [round(f.midi) for f in contour if f.confidence >= 0.7]
    collapsed: list[int] = []
    for m in strong:
        if not collapsed or collapsed[-1] != m:
            collapsed.append(m)
    assert collapsed == target

    # Also verify legato transitions over a louder C3+G3 bass pad (zero silence between lead notes)
    legato_pcm = _synth_melody_over_pad(
        target, rate=rate, note_step_s=0.45, note_dur_s=0.45, lead_amp=0.35, pad_amp=0.22
    )
    legato_dsp = AudioDSP(rate)
    for i in range(0, len(legato_pcm), 320):
        end = min(len(legato_pcm), i + 320)
        legato_dsp.feed(legato_pcm[i:end], end_time=end / rate)
    assert [e.midi for e in legato_dsp.since() if e.midi is not None] == target

    # Phrase matching accepts exact melody and rejects 1-semitone-off distractor
    assert matches_phrase(extracted_notes, target)
    assert not matches_phrase(extracted_notes, distractor)
    assert not matches_phrase(extracted_notes, distractor, transpose=True)

    # allow_mid_reset flag preserves default True and enforces boundary alignment when False
    assert matches_phrase([60, *target], target, allow_mid_reset=True)
    assert not matches_phrase([60, *target], target, allow_mid_reset=False)
    assert matches_phrase(target, target, allow_mid_reset=False)


def test_beat_phase_tracker_locks_150bpm_and_handles_tempo_shift():
    rate = 16000
    # Phase 1: 8 beats at 120 BPM (period = 0.500 s), starting at t = 0.200 s
    beats_120 = [0.200 + 0.500 * k for k in range(8)]  # 0.2 .. 3.7
    # Phase 2: shift cleanly to 150 BPM (period = 0.400 s) starting at t = 4.100 s
    beats_150 = [4.100 + 0.400 * k for k in range(8)]  # 4.1 .. 6.9
    all_beats = beats_120 + beats_150
    total_s = 7.15
    pcm = _synth_pulse_train(all_beats, total_s=total_s, rate=rate)

    dsp = AudioDSP(rate)
    chunk = 320  # 20 ms chunks

    # Feed through end of 120 BPM section (t = 3.90 s; true next 120 BPM beat would be 4.20 s)
    split_sample = int(round(3.90 * rate))
    for i in range(0, split_sample, chunk):
        end = min(split_sample, i + chunk)
        dsp.feed(pcm[i:end], end_time=end / rate)

    est_120 = dsp.beat_phase()
    assert isinstance(est_120, BeatEstimate)
    assert abs(est_120.bpm - 120.0) <= 2.0
    assert est_120.confidence > 0.5
    assert abs(est_120.next_beat_s - 4.200) <= 0.025

    # Feed through end of 150 BPM section (t = 7.15 s; true next 150 BPM beat is 7.300 s)
    for i in range(split_sample, len(pcm), chunk):
        end = min(len(pcm), i + chunk)
        dsp.feed(pcm[i:end], end_time=end / rate)

    est_150 = dsp.beat_phase()
    assert isinstance(est_150, BeatEstimate)
    assert abs(est_150.bpm - 150.0) <= 2.0
    assert est_150.confidence > 0.5
    assert abs(est_150.next_beat_s - 7.300) <= 0.025

    # Explicit now_s projection advances to the next beat on the same timeline
    est_future = dsp.beat_phase(now_s=7.400)
    assert abs(est_future.next_beat_s - 7.700) <= 0.025


async def test_audio_trigger_detects_new_reference_phrase_after_pause():
    # Direct unit test of detect_reference_change
    base = 100.0
    ev = [
        SimpleNamespace(seq=1, timestamp=base + 0.0, midi=72),
        SimpleNamespace(seq=2, timestamp=base + 0.2, midi=76),
        SimpleNamespace(seq=3, timestamp=base + 0.4, midi=79),
        SimpleNamespace(seq=4, timestamp=base + 1.9, midi=74),
        SimpleNamespace(seq=5, timestamp=base + 2.1, midi=77),
        SimpleNamespace(seq=6, timestamp=base + 2.3, midi=81),
    ]
    assert detect_reference_change(ev[:3], silence_gap_s=1.0, min_notes=3) is None
    assert detect_reference_change(ev[:5], silence_gap_s=1.0, min_notes=3) is None
    assert detect_reference_change(ev, silence_gap_s=1.0, min_notes=3) == [74, 77, 81]

    # End-to-end audio_trigger test with reset_on_pause_ms=1000:
    # Ref A -> Match A (FIRES #1) -> 1.5s pause + Ref B -> Distractor A (NO FIRE) -> Match B (FIRES #2)
    t0 = time.monotonic()
    timeline = [
        # Ref A
        SimpleNamespace(seq=1, timestamp=t0 + 0.00, midi=72),
        SimpleNamespace(seq=2, timestamp=t0 + 0.20, midi=76),
        SimpleNamespace(seq=3, timestamp=t0 + 0.40, midi=79),
        # Match A (gap 0.40s < 1.0s) -> fire #1
        SimpleNamespace(seq=4, timestamp=t0 + 0.80, midi=72),
        SimpleNamespace(seq=5, timestamp=t0 + 1.00, midi=76),
        SimpleNamespace(seq=6, timestamp=t0 + 1.20, midi=79),
        # 1.5s pause (2.70 - 1.20 = 1.50s >= 1.0s) + Ref B
        SimpleNamespace(seq=7, timestamp=t0 + 2.70, midi=74),
        SimpleNamespace(seq=8, timestamp=t0 + 2.90, midi=77),
        SimpleNamespace(seq=9, timestamp=t0 + 3.10, midi=81),
        # Distractor of old A (gap 0.40s < 1.0s) -> must NOT fire
        SimpleNamespace(seq=10, timestamp=t0 + 3.50, midi=72),
        SimpleNamespace(seq=11, timestamp=t0 + 3.70, midi=76),
        SimpleNamespace(seq=12, timestamp=t0 + 3.90, midi=79),
        # Match B (gap 0.40s < 1.0s) -> fire #2
        SimpleNamespace(seq=13, timestamp=t0 + 4.30, midi=74),
        SimpleNamespace(seq=14, timestamp=t0 + 4.50, midi=77),
        SimpleNamespace(seq=15, timestamp=t0 + 4.70, midi=81),
    ]

    class StagedDSP:
        def __init__(self) -> None:
            self.released = 0

        def since(self, seq: int = 0):
            return [e for e in timeline[: self.released] if e.seq > seq]

    dsp = StagedDSP()
    seat = _DummySeat()
    actor = FastActor(seat, audio_source=SimpleNamespace(dsp=dsp))
    step = ActorStep(
        "audio_trigger",
        keys="space",
        sample_notes=3,
        repeat=2,
        reset_on_pause_ms=1000,
        track_timeout_ms=2000,
    )
    task = asyncio.create_task(actor.run_chunk([step]))

    # Stage 1: Ref A + Match A -> should fire exactly once
    dsp.released = 6
    await asyncio.sleep(0.04)
    assert seat.keys == [(57, True), (57, False)]

    # Stage 2: 1.5s pause + Ref B + Distractor A -> must NOT fire on old A!
    dsp.released = 12
    await asyncio.sleep(0.04)
    assert seat.keys == [(57, True), (57, False)]

    # Stage 3: Match B -> MUST fire second time and complete
    dsp.released = 15
    result = await asyncio.wait_for(task, timeout=1.0)
    assert result.ok
    assert seat.keys == [(57, True), (57, False), (57, True), (57, False)]


async def test_audio_trigger_lead_level_gating_speech_relearn_and_auto_length():
    t0 = time.monotonic()
    # Sample (5 lead notes, lvl=0.09), 1.8s post-sample gap (must NOT wipe sample!),
    # playback with interleaved quiet bass notes (lvl=0.02 < 0.45*0.09) + transposed match,
    # then spoken non-tonal burst + new 4-note sample + 1.5s post-sample gap + match!
    timeline = [
        SimpleNamespace(seq=1, timestamp=t0 + 0.00, midi=64, level=0.09),
        SimpleNamespace(seq=2, timestamp=t0 + 0.30, midi=71, level=0.09),
        SimpleNamespace(seq=3, timestamp=t0 + 0.60, midi=69, level=0.09),
        SimpleNamespace(seq=4, timestamp=t0 + 0.90, midi=68, level=0.09),
        SimpleNamespace(seq=5, timestamp=t0 + 1.20, midi=64, level=0.09),
        # 1.8s silence gap before playback begins
        SimpleNamespace(seq=6, timestamp=t0 + 3.00, midi=69, level=0.085),
        SimpleNamespace(seq=7, timestamp=t0 + 3.15, midi=47, level=0.019),  # quiet bass filler
        SimpleNamespace(seq=8, timestamp=t0 + 3.30, midi=76, level=0.085),
        SimpleNamespace(seq=9, timestamp=t0 + 3.45, midi=52, level=0.018),  # quiet bass filler
        SimpleNamespace(seq=10, timestamp=t0 + 3.60, midi=74, level=0.085),
        SimpleNamespace(seq=11, timestamp=t0 + 3.90, midi=73, level=0.085),
        SimpleNamespace(seq=12, timestamp=t0 + 4.20, midi=69, level=0.085),  # +5 transposed match #1!
        # Spoken announcement (non-tonal + noisy speech)
        SimpleNamespace(seq=13, timestamp=t0 + 5.00, midi=None, level=0.12),
        SimpleNamespace(seq=14, timestamp=t0 + 5.20, midi=58, level=0.15),
        SimpleNamespace(seq=15, timestamp=t0 + 5.40, midi=None, level=0.11),
        # New 4-note sample phrase
        SimpleNamespace(seq=16, timestamp=t0 + 6.00, midi=72, level=0.09),
        SimpleNamespace(seq=17, timestamp=t0 + 6.30, midi=74, level=0.09),
        SimpleNamespace(seq=18, timestamp=t0 + 6.60, midi=76, level=0.09),
        SimpleNamespace(seq=19, timestamp=t0 + 6.90, midi=79, level=0.09),
        # 1.5s silence gap before resumed playback
        SimpleNamespace(seq=20, timestamp=t0 + 8.40, midi=70, level=0.085),
        SimpleNamespace(seq=21, timestamp=t0 + 8.70, midi=72, level=0.085),
        SimpleNamespace(seq=22, timestamp=t0 + 9.00, midi=74, level=0.085),
        SimpleNamespace(seq=23, timestamp=t0 + 9.30, midi=77, level=0.085),  # -2 transposed match #2!
    ]

    class FeedDSP:
        def since(self, seq: int = 0):
            return [e for e in timeline if e.seq > seq]

    seat = _DummySeat()
    actor = FastActor(seat, audio_source=SimpleNamespace(dsp=FeedDSP()))
    step = ActorStep(
        "audio_trigger",
        keys="space",
        sample_notes=-1,
        transpose=True,
        reset_on_pause_ms=1000,
        repeat=2,
        track_timeout_ms=1000,
    )
    res = await actor.run_chunk([step])
    assert res.ok
    assert seat.keys == [(57, True), (57, False), (57, True), (57, False)]
    assert res.steps[0].detail.get("reference_resets") == 1


async def test_audio_trigger_on_beat_alignment_and_cancellation():
    # Verify _parse_steps_list wires reset_on_pause_ms and on_beat
    parsed = _parse_steps_list(
        [{"kind": "audio_trigger", "keys": "space", "sample_notes": 4, "reset_on_pause_ms": 1200, "on_beat": True}],
        None,
    )
    assert len(parsed) == 1
    assert parsed[0].reset_on_pause_ms == 1200
    assert parsed[0].on_beat is True

    # 1. Beat alignment: firing waits until next_beat_s
    target_beat = time.monotonic() + 0.10

    class BeatDSP:
        def since(self, seq: int = 0):
            return [SimpleNamespace(seq=1, timestamp=time.monotonic(), midi=69)] if seq == 0 else []

        def beat_phase(self, now_s: float | None = None) -> BeatEstimate:
            return BeatEstimate(bpm=120.0, next_beat_s=target_beat, confidence=0.92)

    seat = _DummySeat()
    actor = FastActor(seat, audio_source=SimpleNamespace(dsp=BeatDSP()))
    step = ActorStep("audio_trigger", keys="space", on_beat=True, repeat=1, track_timeout_ms=600)
    res = await actor.run_chunk([step])
    assert res.ok
    assert seat.keys == [(57, True), (57, False)]
    press_time = seat.key_times[0][2]
    assert press_time >= target_beat - 0.010
    assert abs(press_time - target_beat) <= 0.045

    # 2. Cancellation safety while waiting for a future beat
    far_beat = time.monotonic() + 2.0

    class SlowBeatDSP:
        def since(self, seq: int = 0):
            return [SimpleNamespace(seq=1, timestamp=time.monotonic(), midi=69)] if seq == 0 else []

        def beat_phase(self, now_s: float | None = None) -> BeatEstimate:
            return BeatEstimate(bpm=60.0, next_beat_s=far_beat, confidence=0.9)

    seat2 = _DummySeat()
    actor2 = FastActor(seat2, audio_source=SimpleNamespace(dsp=SlowBeatDSP()))
    step2 = ActorStep("audio_trigger", keys="space", on_beat=True, repeat=1, track_timeout_ms=3000)
    task = asyncio.create_task(actor2.run_chunk([step2]))
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # No stuck key pressed before cancellation
    assert seat2.keys == []
    assert math.isfinite(far_beat)


def test_solo_bass_with_strong_second_harmonic_stays_in_bass_octave():
    rate = 16000
    f0 = _midi_to_hz(48)  # C3 = 130.81 Hz
    n = int(round(0.65 * rate))
    sig = np.zeros(n, dtype=np.float64)
    i0 = int(round(0.10 * rate))
    i1 = int(round(0.50 * rate))
    local_t = np.arange(i1 - i0, dtype=np.float64) / rate
    env = np.ones_like(local_t)
    atk = max(1, int(0.008 * rate))
    rel = max(1, int(0.015 * rate))
    env[:atk] = np.linspace(0.0, 1.0, atk)
    env[-rel:] = np.linspace(1.0, 0.0, rel)
    # Strong 2nd harmonic (C4 = 261.63 Hz) that easily passes the 235 Hz HPF with high conf_hp
    tone = 1.00 * np.sin(2 * np.pi * f0 * local_t) + 1.20 * np.sin(2 * np.pi * 2 * f0 * local_t)
    sig[i0:i1] = 0.45 * env * (tone / 2.2)
    pcm = sig.astype(np.float32)

    dsp = AudioDSP(rate)
    chunk = 320
    for i in range(0, len(pcm), chunk):
        end = min(len(pcm), i + chunk)
        dsp.feed(pcm[i:end], end_time=end / rate)

    events = [e for e in dsp.since() if e.midi is not None]
    assert [e.midi for e in events] == [48]
    sustain = [round(f.midi) for f in dsp.pitch_contour(window_s=2.0) if 0.13 <= f.time_s <= 0.47 and f.confidence >= 0.7]
    assert sustain and all(m == 48 for m in sustain)


async def test_audio_trigger_on_beat_low_confidence_timeout_and_null_parse():
    # JSON null for reset_on_pause_ms must not raise TypeError
    parsed = _parse_steps_list(
        [{"kind": "audio_trigger", "keys": "space", "reset_on_pause_ms": None, "on_beat": True}],
        None,
    )
    assert len(parsed) == 1
    assert parsed[0].reset_on_pause_ms == 0
    assert parsed[0].on_beat is True

    # 1. Low-confidence (< 0.45) beat estimate must NOT delay onto a phantom future beat
    class LowConfBeatDSP:
        def since(self, seq: int = 0):
            return [SimpleNamespace(seq=1, timestamp=time.monotonic(), midi=69)] if seq == 0 else []

        def beat_phase(self, now_s: float | None = None) -> BeatEstimate:
            return BeatEstimate(bpm=60.0, next_beat_s=time.monotonic() + 2.0, confidence=0.30)

    seat = _DummySeat()
    actor = FastActor(seat, audio_source=SimpleNamespace(dsp=LowConfBeatDSP()))
    step = ActorStep("audio_trigger", keys="space", on_beat=True, repeat=1, track_timeout_ms=400)
    t_start = time.monotonic()
    res = await actor.run_chunk([step])
    elapsed = time.monotonic() - t_start
    assert res.ok
    assert seat.keys == [(57, True), (57, False)]
    assert elapsed < 0.20
    assert "beat_bpm" not in res.steps[0].detail

    # 2. Deadline expiry during beat wait with 0 hits must report status == "timeout"
    class DeadlineBeatDSP:
        def since(self, seq: int = 0):
            return [SimpleNamespace(seq=1, timestamp=time.monotonic(), midi=69)] if seq == 0 else []

        def beat_phase(self, now_s: float | None = None) -> BeatEstimate:
            return BeatEstimate(bpm=60.0, next_beat_s=time.monotonic() + 2.0, confidence=0.92)

    seat2 = _DummySeat()
    actor2 = FastActor(seat2, audio_source=SimpleNamespace(dsp=DeadlineBeatDSP()))
    step2 = ActorStep("audio_trigger", keys="space", on_beat=True, repeat=1, track_timeout_ms=60)
    res2 = await actor2.run_chunk([step2])
    assert not res2.ok
    assert res2.steps[0].status == "timeout"
    assert seat2.keys == []


async def test_audio_trigger_on_beat_batched_events_do_not_cascade():
    t0 = time.monotonic()
    first_beat = t0 + 0.08
    events = [
        SimpleNamespace(seq=1, timestamp=t0 + 0.00, midi=69),
        SimpleNamespace(seq=2, timestamp=t0 + 0.01, midi=69),
        SimpleNamespace(seq=3, timestamp=t0 + 0.02, midi=69),
    ]

    class BatchedBeatDSP:
        def __init__(self) -> None:
            self.next_beat = first_beat

        def since(self, seq: int = 0):
            return [e for e in events if e.seq > seq]

        def beat_phase(self, now_s: float | None = None) -> BeatEstimate:
            return BeatEstimate(bpm=120.0, next_beat_s=self.next_beat, confidence=0.92)

    dsp = BatchedBeatDSP()
    seat = _DummySeat()
    actor = FastActor(seat, audio_source=SimpleNamespace(dsp=dsp))
    step = ActorStep("audio_trigger", keys="space", on_beat=True, repeat=2, track_timeout_ms=500)
    task = asyncio.create_task(actor.run_chunk([step]))

    # Wait past the first beat; batched events #2 and #3 must NOT cascade into a second fire
    await asyncio.sleep(0.14)
    assert seat.keys == [(57, True), (57, False)]
    assert not task.done()

    # Now a genuinely new event arrives after the first fire and aligns to the next beat
    now = time.monotonic()
    dsp.next_beat = now + 0.06
    events.append(SimpleNamespace(seq=4, timestamp=now, midi=69))
    res = await asyncio.wait_for(task, timeout=0.5)
    assert res.ok
    assert seat.keys == [(57, True), (57, False), (57, True), (57, False)]


@pytest.mark.asyncio
async def test_audio_trigger_bails_not_found_without_melody(monkeypatch):
    import seatbox.reactive as reactive_mod
    from seatbox.live_session import _motor_feedback

    now = [100.0]
    monkeypatch.setattr(reactive_mod, "time", SimpleNamespace(monotonic=lambda: now[0]))

    class SpeechOnlyDSP:
        def __init__(self) -> None:
            self.calls = 0

        def since(self, seq: int = 0):
            self.calls += 1
            now[0] += 5.0
            # Non-tonal speech burst (midi=None) must never lock a sample or keep waiting 300s
            return [SimpleNamespace(seq=self.calls, timestamp=now[0], midi=None, level=0.4)]

    seat = _DummySeat()
    actor = FastActor(seat, audio_source=SimpleNamespace(dsp=SpeechOnlyDSP()))
    step = ActorStep(
        "audio_trigger",
        keys="space",
        sample_notes=-1,
        transpose=True,
        reset_on_pause_ms=1000,
        repeat=10,
        track_timeout_ms=300000,
    )
    res = await actor.run_chunk([step])
    assert not res.ok
    assert res.steps[0].status == "not_found"
    assert '"no_sample": true' in res.steps[0].detail or "no_sample" in res.steps[0].detail
    assert seat.keys == []
    assert now[0] - 100.0 < 30.0

    # Also verify a real sample phrase that locks before the limit does NOT falsely bail early
    # when hits fire shortly after (even if clock reaches no_sample_limit_s on playback).
    now2 = [200.0]
    monkeypatch.setattr(reactive_mod, "time", SimpleNamespace(monotonic=lambda: now2[0]))

    class RealMelodyDSP:
        def __init__(self) -> None:
            self.step = 0

        def since(self, seq: int = 0):
            self.step += 1
            if self.step == 1:
                now2[0] = 205.0
                return [
                    SimpleNamespace(seq=1, timestamp=201.0, midi=60, level=0.8),
                    SimpleNamespace(seq=2, timestamp=201.3, midi=62, level=0.8),
                    SimpleNamespace(seq=3, timestamp=201.6, midi=64, level=0.8),
                    # Silence gap locks auto_length=3 and starts playback
                    SimpleNamespace(seq=4, timestamp=203.0, midi=60, level=0.8),
                    SimpleNamespace(seq=5, timestamp=203.3, midi=62, level=0.8),
                ]
            if self.step == 2:
                now2[0] = 220.0  # Past 18s no_sample_limit_s, but sample IS locked (<28s)
                return [SimpleNamespace(seq=6, timestamp=219.9, midi=64, level=0.8)]
            return []

    seat2 = _DummySeat()
    actor2 = FastActor(seat2, audio_source=SimpleNamespace(dsp=RealMelodyDSP()))
    res2 = await actor2.run_chunk([ActorStep("audio_trigger", keys="space", sample_notes=-1, repeat=1, track_timeout_ms=300000)])
    assert res2.ok
    assert seat2.keys == [(57, True), (57, False)]

    fb_default = _motor_feedback(res)
    assert "select_by_speech" not in fb_default
    fb = _motor_feedback(res, include_arena=True)
    assert "select_by_speech" in fb

    # Late mid-round music entry: >=3 consecutive tonal notes must NOT falsely bail at 14s
    now3 = [300.0]
    monkeypatch.setattr(reactive_mod, "time", SimpleNamespace(monotonic=lambda: now3[0]))

    class LateEntryMelodyDSP:
        def __init__(self) -> None:
            self.step = 0

        def since(self, seq: int = 0):
            self.step += 1
            if self.step == 1:
                now3[0] = 316.0  # Past 14s non-tonal limit while listening to tonal playback
                return [
                    SimpleNamespace(seq=1, timestamp=301.0, midi=60, level=0.8),
                    SimpleNamespace(seq=2, timestamp=301.3, midi=62, level=0.8),
                    SimpleNamespace(seq=3, timestamp=301.6, midi=64, level=0.8),
                    SimpleNamespace(seq=4, timestamp=303.0, midi=60, level=0.8),
                    SimpleNamespace(seq=5, timestamp=303.3, midi=62, level=0.8),
                ]
            if self.step == 2:
                now3[0] = 335.0  # Past old 24s zero-hit cutoff, still <45s tonal limit
                return [SimpleNamespace(seq=6, timestamp=334.9, midi=64, level=0.8)]
            return []

    seat3 = _DummySeat()
    actor3 = FastActor(seat3, audio_source=SimpleNamespace(dsp=LateEntryMelodyDSP()))
    res3 = await actor3.run_chunk([ActorStep("audio_trigger", keys="space", sample_notes=-1, repeat=1, track_timeout_ms=300000)])
    assert res3.ok
    assert seat3.keys == [(57, True), (57, False)]
