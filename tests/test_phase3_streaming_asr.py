"""Phase 3 Task 2 tests: unified monotonic clock, PCM tap, VAD, word-timestamped streaming ASR."""
from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import skydive.audio_stream as audio_stream_mod
from skydive.audio_stream import SeatAudioTranscriber, SpeechEvent, WordSpan
from skydive.timing import monotonic_ms, monotonic_s
from skydive.vad import VoiceActivityDetector


def _make_voiced_pcm16(duration_s: float, *, rate: int = 16000, amp: float = 0.25) -> bytes:
    """Synthesize a voiced speech-band harmonic signal as 16 kHz mono s16le PCM bytes."""
    n = int(round(duration_s * rate))
    t = np.arange(n, dtype=np.float32) / float(rate)
    # Fundamental 180 Hz + speech formants (540, 1080, 1800 Hz)
    sig = (
        0.50 * np.sin(2.0 * math.pi * 180.0 * t)
        + 0.30 * np.sin(2.0 * math.pi * 540.0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 1080.0 * t)
        + 0.05 * np.sin(2.0 * math.pi * 1800.0 * t)
    )
    sig = np.clip(sig * amp, -1.0, 1.0)
    return (sig * 32767.0).astype("<i2").tobytes()


def _make_silence_pcm16(duration_s: float, *, rate: int = 16000) -> bytes:
    n = int(round(duration_s * rate))
    return bytes(n * 2)


def test_unified_monotonic_clock_matches_time_monotonic_within_2ms() -> None:
    t_ref = time.monotonic()
    ms_val = monotonic_ms()
    s_val = monotonic_s()
    assert abs(ms_val / 1000.0 - t_ref) < 0.002
    assert abs(s_val - t_ref) < 0.002


def test_pcm_subscriber_receives_20ms_sample_clocked_chunks() -> None:
    tr = SeatAudioTranscriber("pcm_tap_test")
    received: list[tuple[bytes, float, float]] = []
    bad_calls = 0

    def _bad_cb(chunk: bytes, end_mono_s: float) -> None:
        nonlocal bad_calls
        bad_calls += 1
        raise RuntimeError("subscriber boom")

    def _good_cb(chunk: bytes, end_mono_s: float) -> None:
        received.append((chunk, end_mono_s, time.monotonic()))

    tr.subscribe_pcm(_bad_cb)
    tr.subscribe_pcm(_good_cb)

    # Feed 6 real-time-paced 20 ms chunks (including one split across irregular write sizes)
    raw_120ms = _make_voiced_pcm16(0.12)
    assert len(raw_120ms) == 6 * 640

    # First two chunks split irregularly (300 + 340 + 640) at ~20 ms intervals
    t0 = time.monotonic()
    tr.ingest_pcm(raw_120ms[:300])
    assert len(received) == 0  # waiting for full 640-byte 20 ms frame
    time.sleep(0.020)
    tr.ingest_pcm(raw_120ms[300:640])
    for idx in range(1, 6):
        target_t = t0 + (idx + 1) * 0.020
        rem = target_t - time.monotonic()
        if rem > 0:
            time.sleep(rem)
        tr.ingest_pcm(raw_120ms[idx * 640 : (idx + 1) * 640])

    assert bad_calls == 6
    assert len(received) == 6
    for chunk, end_mono_s, wall_s in received:
        assert len(chunk) == 640
        assert abs(end_mono_s - wall_s) < 0.020

    # Timestamps must be strictly monotonic and ~20 ms sample-clocked
    for i in range(1, len(received)):
        dt = received[i][1] - received[i - 1][1]
        assert dt > 0.0
        assert 0.015 <= dt <= 0.025

    # Unsubscribe stops further delivery
    tr.unsubscribe_pcm(_good_cb)
    tr.ingest_pcm(_make_silence_pcm16(0.04))
    assert len(received) == 6

    # Simulate an 80 ms CPU stall followed by a 4-chunk burst from the OS pipe:
    # sample-clocked timestamps must stay within ±20 ms of true monotonic audio time.
    tr_burst = SeatAudioTranscriber("pcm_burst_test")
    burst_ts: list[float] = []
    tr_burst.subscribe_pcm(lambda _c, ts: burst_ts.append(ts))
    base_t = time.monotonic()
    chunk = _make_silence_pcm16(0.02)
    # Chunk 0 arrives on time at base_t + 0.020
    tr_burst.ingest_pcm(chunk, recv_mono_s=base_t + 0.020)
    # Chunks 1..4 arrive in a single burst after an 80 ms stall at base_t + 0.100
    for _ in range(4):
        tr_burst.ingest_pcm(chunk, recv_mono_s=base_t + 0.100)
    # Chunk 5 arrives back on time at base_t + 0.120
    tr_burst.ingest_pcm(chunk, recv_mono_s=base_t + 0.120)
    assert len(burst_ts) == 6
    for idx, ts in enumerate(burst_ts):
        true_end = base_t + (idx + 1) * 0.020
        assert abs(ts - true_end) < 0.020
        if idx > 0:
            assert ts > burst_ts[idx - 1]

    # Async/coroutine callback safely handled without crashing PCM ingest loop
    async def _async_cb(c: bytes, ts: float) -> None:
        return None

    tr_burst.subscribe_pcm(_async_cb)
    assert tr_burst.ingest_pcm(chunk, recv_mono_s=base_t + 0.140) == 1


def test_vad_separates_silence_from_voice_and_emits_word_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    vad = VoiceActivityDetector()
    silence = np.zeros(320, dtype=np.float32)
    rng = np.random.default_rng(42)
    low_noise = (rng.standard_normal(320) * 0.0003).astype(np.float32)
    voiced_bytes = _make_voiced_pcm16(0.02, amp=0.25)
    voiced = np.frombuffer(voiced_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    assert vad.is_speech(silence) < 0.2
    assert vad.is_speech(low_noise) < 0.2
    assert vad.is_speech(voiced) > 0.6
    # Non-speech signals and malformed inputs stay well below speech threshold
    white_noise = (rng.standard_normal(320) * 0.03).astype(np.float32)
    t_axis = np.arange(320, dtype=np.float32) / 16000.0
    hum_50hz = (0.2 * np.sin(2.0 * math.pi * 50.0 * t_axis)).astype(np.float32)
    tone_6khz = (0.2 * np.sin(2.0 * math.pi * 6000.0 * t_axis)).astype(np.float32)
    assert vad.is_speech(white_noise) < 0.35
    assert vad.is_speech(hum_50hz) < 0.2
    assert vad.is_speech(tone_6khz) < 0.2
    assert vad.is_speech(np.zeros(0, dtype=np.float32)) == 0.0
    assert vad.is_speech(np.array([np.nan] * 320, dtype=np.float32)) == 0.0
    # Missing ONNX path falls back deterministically to spectral backend
    vad_missing = VoiceActivityDetector(model_path="/nonexistent/silero_vad.onnx")
    assert vad_missing.backend == "spectral"
    assert vad_missing.is_speech(voiced) > 0.6

    # Mock WhisperModel with artificial 120 ms decode delay and word timestamps
    seen_kwargs: list[dict] = []

    class _DelayedWordModel:
        def transcribe(self, samples, **kwargs):
            seen_kwargs.append(kwargs)
            time.sleep(0.12)
            seg = SimpleNamespace(
                text=" hello world",
                words=[
                    SimpleNamespace(word=" hello", start=0.02, end=0.14),
                    SimpleNamespace(word=" world", start=0.16, end=0.30),
                ],
            )
            return [seg], SimpleNamespace(language="en")

    monkeypatch.setattr(audio_stream_mod, "_get_whisper_model", lambda *a, **kw: _DelayedWordModel())

    tr = SeatAudioTranscriber("word_span_test", silence_gap_s=0.10, min_utterance_s=0.10, streaming_partial=False)
    tr._decoder = threading.Thread(target=tr._decode_loop, daemon=True)
    tr._decoder.start()
    try:
        # Feed 240 ms of voiced speech then 120 ms of silence at known onset
        feed_end = time.monotonic()
        utterance = _make_voiced_pcm16(0.24) + _make_silence_pcm16(0.12)
        expected_onset = feed_end - 0.36
        tr.ingest_pcm(utterance, recv_mono_s=feed_end)

        deadline = time.monotonic() + 2.0
        while not tr.speech_since() and time.monotonic() < deadline:
            time.sleep(0.005)

        events = tr.speech_since()
        assert len(events) == 1
        ev = events[0]
        assert isinstance(ev, SpeechEvent)
        assert ev.text == "hello world"
        assert ev.partial is False
        assert seen_kwargs and seen_kwargs[0].get("word_timestamps") is True
        assert len(ev.words) == 2
        w0, w1 = ev.words
        assert isinstance(w0, WordSpan)
        assert w0.word == "hello"
        assert w1.word == "world"
        # Word spans must align to audio onset, NOT decode finish (120 ms later)
        assert abs(w0.start_mono_s - (expected_onset + 0.02)) < 0.020
        assert abs(w0.end_mono_s - (expected_onset + 0.14)) < 0.020
        assert abs(w1.start_mono_s - (expected_onset + 0.16)) < 0.020
        assert abs(w1.end_mono_s - (expected_onset + 0.30)) < 0.020
        assert (ev.received - w0.start_mono_s) >= 0.10
    finally:
        tr.close()

    # Graceful fallback when model.transcribe doesn't accept word_timestamps or returns no .words
    class _LegacyModel:
        def transcribe(self, samples, language="en", beam_size=1, vad_filter=True, condition_on_previous_text=False):
            return [SimpleNamespace(text=" legacy ok")], SimpleNamespace(language="en")

    monkeypatch.setattr(audio_stream_mod, "_get_whisper_model", lambda *a, **kw: _LegacyModel())
    tr2 = SeatAudioTranscriber("legacy_test", min_utterance_s=0.10)
    samples = np.frombuffer(_make_voiced_pcm16(0.20), dtype=np.int16).astype(np.float32) / 32768.0
    text, words = tr2._transcribe_samples(samples, onset_mono_s=10.0)
    assert text == "legacy ok"
    assert words == ()


def test_partial_speech_latency_under_150ms_with_fast_transcriber(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify lowered streaming defaults
    defaults = SeatAudioTranscriber("defaults_check")
    assert defaults.partial_interval_s == pytest.approx(0.35)
    assert defaults.silence_gap_s == pytest.approx(0.20)
    assert defaults.min_utterance_s == pytest.approx(0.18)

    class _FastModel:
        def transcribe(self, samples, **kwargs):
            seg = SimpleNamespace(
                text=" stop",
                words=[SimpleNamespace(word=" stop", start=0.0, end=0.08)],
            )
            return [seg], SimpleNamespace(language="en")

    monkeypatch.setattr(audio_stream_mod, "_get_whisper_model", lambda *a, **kw: _FastModel())

    tr = SeatAudioTranscriber(
        "fast_partial",
        partial_interval_s=0.08,
        min_utterance_s=0.06,
        silence_gap_s=0.16,
        streaming_partial=True,
    )
    tr._decoder = threading.Thread(target=tr._decode_loop, daemon=True)
    tr._decoder.start()
    try:
        voiced = _make_voiced_pcm16(0.10)
        t_onset = time.monotonic()
        # Stream 5 x 20 ms chunks in real time (100 ms total)
        for i in range(5):
            chunk_end = t_onset + (i + 1) * 0.020
            rem = chunk_end - time.monotonic()
            if rem > 0:
                time.sleep(rem)
            tr.ingest_pcm(voiced[i * 640 : (i + 1) * 640])

        deadline = time.monotonic() + 1.0
        while not tr.speech_since() and time.monotonic() < deadline:
            time.sleep(0.002)

        t_arrived = time.monotonic()
        events = tr.speech_since()
        assert events, "expected partial SpeechEvent"
        ev = events[0]
        assert ev.partial is True
        assert ev.text == "stop"
        assert len(ev.words) == 1
        assert ev.words[0].word == "stop"
        assert abs(ev.onset - t_onset) < 0.020
        assert (ev.received - ev.onset) < 0.150
        assert (t_arrived - t_onset) < 0.150
    finally:
        tr.close()
