import os
import subprocess
import threading
import time

import pytest

from seatbox.audio_stream import SeatAudioTranscriber, audio_asr_available
from seatbox.speech_control import addressed_stop

np = pytest.importorskip("numpy")
from seatbox.audio_dsp import AudioDSP, estimate_bpm, matches_phrase


def test_dsp_irregular_packets_attack_not_release_and_timing():
    rate = 16000
    t = np.arange(rate * 3) / rate
    x = np.sin(2 * np.pi * 440 * t) * ((t % 0.5 > 0.1) & (t % 0.5 < 0.3)) * 0.45
    d = AudioDSP(rate)
    for i in range(0, len(x), 313):
        d.feed(x[i:i + 313], end_time=min(len(x), i + 313) / rate)
    events = d.since()
    assert len(events) == 6
    assert all(e.midi == 69 and abs(e.hz - 440) < 2 for e in events)
    assert all(abs(e.timestamp - 0.1 - n * 0.5) < 0.015 for n, e in enumerate(events))
    assert estimate_bpm([e.timestamp for e in events]) == pytest.approx(120, abs=1)
    assert d.since(4) == events[4:]
    assert not d.feed(np.zeros(rate))
    with pytest.raises(ValueError):
        d.feed(np.array([0.0, np.nan]))


def test_pitch_offsets_require_complete_exact_match():
    # Compare artificial integer labels, no audio generation required.
    assert matches_phrase([1, 7, 9, 8], [7, 9, 8])
    assert not matches_phrase([8, 10, 9], [7, 9, 8])
    assert matches_phrase([8, 10, 9], [7, 9, 8], transpose=True)
    assert not matches_phrase([8, 10, 10], [7, 9, 8], transpose=True)
    assert not matches_phrase([8, 10], [7, 9, 8], transpose=True)
    assert not matches_phrase([], [])
    assert estimate_bpm([1, 2]) is None


@pytest.mark.parametrize("text", [
    "He said the word stop.", "Pat stop, you're in the way.", "Alex don't stop.",
    "Alex, do not stop.", 'She said “Alex, stop.”', "If Alex says stop, ignore that.",
    "Is it time to stop?", "Stop, Chris!", "Stop the other team.", "We can continue.",
    "Alex will stop soon", "Alex, don't you dare stop", "Alex, non-stop service",
])
def test_ignore_indirect_speech(text):
    assert not addressed_stop(text, "Alex", require_name=True)


@pytest.mark.parametrize("text", [
    "Hey Alex, please stop.", "Alex stop printing", "Alex, stop!", "Pause now Alex.",
    "Alex, hold on.", "Alex, could you stop now?", "Pat, carry on. Alex, stop!",
])
def test_stop_imperatives(text):
    assert addressed_stop(text, "Alex", require_name=True)
    assert addressed_stop("Stop right there")
    assert not addressed_stop("Don't stop")
    assert not addressed_stop("Stop, Chris!", "Alex")


def test_audio_decode_queue_is_bounded_and_preserves_onsets(monkeypatch):
    a = SeatAudioTranscriber("test")
    now = time.monotonic()
    for n in range(8):
        a._enqueue(now - 1, n, partial=False)
    a._enqueue(now - 1, 9, partial=True)
    assert a.dropped_utterances == 2
    assert [p[1] for p in a._pending] == list(range(2, 8))
    monkeypatch.setattr(a, "_transcribe_samples", lambda sample: str(sample))
    a._decoder = threading.Thread(target=a._decode_loop, daemon=True)
    a._decoder.start()
    try:
        deadline = time.monotonic() + 2
        while a.utterances_transcribed < 6 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert len(a.speech_since()) == 6
        assert len(a.speech_since(5)) == 1
        assert all(e.onset == now - 1 and e.received >= now for e in a.speech_since())
        assert a.recent_events()[0][0] == now - 1
        assert not a.decode_errors
    finally:
        a.close()


@pytest.mark.integration
def test_private_audio_playback_has_one_sink_and_no_hardware():
    if not audio_asr_available()["ok"]:
        pytest.skip("missing local audio dependencies")
    a = SeatAudioTranscriber("proof")
    try:
        assert a.start()["ok"]
        assert a.graph.check(a.sink_name)["sink_count"] == 1
        assert a.env_overrides["PULSE_SERVER"] != os.environ.get("PULSE_SERVER")
        # Silence only, with no route to the host.
        p = subprocess.Popen(
            ["pacat", "--playback", "--rate=16000", "--channels=1", "--latency-msec=30"],
            env={**os.environ, **a.env_overrides}, stdin=subprocess.PIPE,
        )
        try:
            p.stdin.write(bytes(8000))
            p.stdin.flush()
            time.sleep(0.15)
            assert a.graph.check(a.sink_name)["streams"] == 1
            assert a.samples_captured > 0
        finally:
            p.terminate()
            p.wait(timeout=3)
            p.stdin.close()
    finally:
        a.close()
    assert not a.graph.env
