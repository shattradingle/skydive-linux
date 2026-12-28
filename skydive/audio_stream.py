"""Silent per-seat PipeWire/PulseAudio loopback capture + local faster-whisper live ASR.

Creates an isolated `module-null-sink` per Sway seat (`PULSE_SINK=<sink>`) so apps inside
the seat emit zero sound on host speakers while Skydive transcribes spoken audio in real time
and injects it into ChunkPlanner via `audio_context_fn`.
"""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_]+")

_MODEL_LOCK = threading.Lock()
_SHARED_MODELS: dict[tuple[str, str, str], Any] = {}


def _get_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    key = (model_name, device, compute_type)
    with _MODEL_LOCK:
        cached = _SHARED_MODELS.get(key)
        if cached is not None:
            return cached
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        try:
            model = WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=True)
        except Exception:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
        _SHARED_MODELS[key] = model
        return model


def audio_asr_available() -> dict[str, Any]:
    """Check whether silent PipeWire loopback + local faster-whisper ASR are available."""
    pactl = shutil.which("pactl") or ""
    parec = shutil.which("parec") or ""
    has_fw = False
    try:
        import faster_whisper  # noqa: F401
        has_fw = True
    except ImportError:
        has_fw = False
    return {
        "ok": bool(pactl and parec and has_fw and np is not None),
        "pactl": bool(pactl),
        "parec": bool(parec),
        "faster_whisper": has_fw,
        "numpy": np is not None,
    }


class SeatAudioTranscriber:
    """Captures isolated silent seat audio via PipeWire null-sink and transcribes locally on CPU."""

    def __init__(
        self,
        seat_id: str,
        *,
        model_name: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        rms_threshold: float = 0.008,
        silence_gap_s: float = 0.28,
        max_utterance_s: float = 2.6,
        min_utterance_s: float = 0.25,
        streaming_partial: bool = True,
        partial_interval_s: float = 1.0,
    ) -> None:
        safe = _SAFE_ID_RE.sub("_", str(seat_id or "default")).strip("_")[:32] or "default"
        self.sink_name = f"skydive_seat_{safe}"
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.rms_threshold = float(rms_threshold)
        self.silence_gap_s = float(silence_gap_s)
        self.max_utterance_s = float(max_utterance_s)
        self.min_utterance_s = float(min_utterance_s)
        self.streaming_partial = bool(streaming_partial)
        self.partial_interval_s = max(0.4, float(partial_interval_s))
        self._module_id: str = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._buf_lock = threading.Lock()
        self._lines: deque[tuple[float, str]] = deque(maxlen=64)
        self._partial_line: tuple[float, str] | None = None
        self._last_read_seq = 0
        self._t0 = time.monotonic()
        self._started = False
        self.utterances_transcribed = 0

    @property
    def env_overrides(self) -> dict[str, str]:
        if not self._started:
            return {}
        env: dict[str, str] = {"PULSE_SINK": self.sink_name}
        # Isolated Sway seats override XDG_RUNTIME_DIR; pass host Pulse/PipeWire socket explicitly
        host_xdg = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        pulse_srv = os.environ.get("PULSE_SERVER", "").strip()
        if not pulse_srv:
            sock = Path(host_xdg) / "pulse" / "native"
            if sock.exists():
                pulse_srv = f"unix:{sock}"
        if pulse_srv:
            env["PULSE_SERVER"] = pulse_srv
        if host_xdg and Path(host_xdg).exists():
            env["PIPEWIRE_RUNTIME_DIR"] = host_xdg
        return env

    def start(self) -> dict[str, Any]:
        avail = audio_asr_available()
        if not avail["ok"]:
            return {"ok": False, "error": "audio_asr_unavailable", "detail": avail}
        try:
            # Preload WhisperModel once before audio starts streaming
            _get_whisper_model(self.model_name, self.device, self.compute_type)
            out = subprocess.check_output(
                [
                    "pactl",
                    "load-module",
                    "module-null-sink",
                    f"sink_name={self.sink_name}",
                    f"sink_properties=device.description=SkydiveSeat_{self.sink_name}",
                ],
                text=True,
                stderr=subprocess.PIPE,
                timeout=5.0,
            ).strip()
            self._module_id = out
        except Exception as exc:
            return {"ok": False, "error": f"null_sink_failed:{exc}"}

        try:
            self._proc = subprocess.Popen(
                [
                    "parec",
                    "-d",
                    f"{self.sink_name}.monitor",
                    "--format=s16le",
                    "--rate=16000",
                    "--channels=1",
                    "--latency-msec=40",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            self.close()
            return {"ok": False, "error": f"parec_failed:{exc}"}

        self._t0 = time.monotonic()
        self._stop_ev.clear()
        self._started = True
        self._thread = threading.Thread(target=self._capture_loop, name=f"audio-{self.sink_name}", daemon=True)
        self._thread.start()
        return {"ok": True, "sink_name": self.sink_name, "module_id": self._module_id}

    def _transcribe_samples(self, samples: Any) -> str:
        if np is None or len(samples) < int(16000 * self.min_utterance_s):
            return ""
        model = _get_whisper_model(self.model_name, self.device, self.compute_type)
        with _MODEL_LOCK:
            segs, _info = model.transcribe(
                samples,
                language="en",
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segs if s.text and s.text.strip()).strip()
        return text

    def _record_line(self, text: str) -> None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return
        now = time.monotonic()
        with self._buf_lock:
            self.utterances_transcribed += 1
            self._lines.append((now, cleaned))
            self._partial_line = None

    def _set_partial_line(self, text: str) -> None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return
        now = time.monotonic()
        with self._buf_lock:
            self._partial_line = (now, cleaned)

    def recent_events(self, *, window_s: float = 90.0) -> list[tuple[float, float, str]]:
        """Return timestamped (mono_ts, rel_s, text) utterances for cross-modal alignment."""
        now = time.monotonic()
        with self._buf_lock:
            return [
                (ts, round(ts - self._t0, 2), txt)
                for ts, txt in self._lines
                if (now - ts) <= window_s
            ]

    def pop_new_utterances(self, *, max_chars: int = 800) -> str:
        """Return only utterances transcribed since the last call to pop_new_utterances()."""
        with self._buf_lock:
            total = self.utterances_transcribed
            unread = total - self._last_read_seq
            if unread <= 0 or not self._lines:
                return ""
            take = min(unread, len(self._lines))
            recent = list(self._lines)[-take:]
            self._last_read_seq = total
        joined = "\n".join(f"[+{ts - self._t0:.1f}s] {txt}" for ts, txt in recent)
        return joined[-max_chars:] if len(joined) > max_chars else joined

    def _capture_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None and np is not None
        chunk_bytes = 1600  # 50 ms @ 16 kHz mono s16le for low-latency VAD
        speech_chunks: list[Any] = []
        speech_dur = 0.0
        silence_dur = 0.0
        last_partial_dur = 0.0
        stdout = self._proc.stdout

        while not self._stop_ev.is_set():
            raw = stdout.read(chunk_bytes)
            if not raw:
                break
            n_samp = len(raw) // 2
            if n_samp <= 0:
                continue
            arr = np.frombuffer(raw[: n_samp * 2], dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(arr * arr)))
            dur = n_samp / 16000.0
            if rms >= self.rms_threshold:
                speech_chunks.append(arr)
                speech_dur += dur
                silence_dur = 0.0
            elif speech_chunks:
                speech_chunks.append(arr)
                speech_dur += dur
                silence_dur += dur

            if (
                self.streaming_partial
                and speech_chunks
                and silence_dur < self.silence_gap_s
                and speech_dur < self.max_utterance_s
                and (speech_dur - last_partial_dur) >= self.partial_interval_s
            ):
                last_partial_dur = speech_dur
                partial_audio = np.concatenate(speech_chunks)
                with contextlib.suppress(Exception):
                    ptxt = self._transcribe_samples(partial_audio)
                    if ptxt:
                        self._set_partial_line(ptxt)

            if speech_chunks and (
                silence_dur >= self.silence_gap_s or speech_dur >= self.max_utterance_s
            ):
                hit_max = speech_dur >= self.max_utterance_s and silence_dur < self.silence_gap_s
                audio = np.concatenate(speech_chunks)
                # Preserve 250ms tail overlap when splitting continuous speech mid-sentence
                tail = audio[-4000:].copy() if (hit_max and len(audio) > 4000) else None
                speech_chunks.clear()
                if tail is not None:
                    speech_chunks.append(tail)
                    speech_dur = len(tail) / 16000.0
                else:
                    speech_dur = 0.0
                silence_dur = 0.0
                last_partial_dur = 0.0
                with contextlib.suppress(Exception):
                    txt = self._transcribe_samples(audio)
                    if txt:
                        self._record_line(txt)
                    else:
                        with self._buf_lock:
                            self._partial_line = None

    def recent_transcript(self, *, max_chars: int = 1200, window_s: float = 90.0) -> str:
        """Return recent spoken transcript lines within `window_s` seconds, capped to `max_chars`."""
        now = time.monotonic()
        with self._buf_lock:
            rows = [
                f"[+{ts - self._t0:.1f}s] {txt}"
                for ts, txt in self._lines
                if (now - ts) <= window_s
            ]
            if self._partial_line is not None and (now - self._partial_line[0]) <= 6.0:
                pts, ptxt = self._partial_line
                rows.append(f"[+{pts - self._t0:.1f}s live] {ptxt}")
        if not rows:
            return ""
        joined = "\n".join(rows)
        if len(joined) > max_chars:
            joined = joined[-max_chars:]
        return joined

    def close(self) -> None:
        self._stop_ev.set()
        if self._proc is not None:
            with contextlib.suppress(Exception):
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            with contextlib.suppress(Exception):
                if self._proc.poll() is None:
                    self._proc.kill()
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._module_id:
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["pactl", "unload-module", self._module_id],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
            self._module_id = ""
        self._started = False
