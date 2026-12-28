"""Voice Activity Detection (VAD) with optional Silero-VAD ONNX and deterministic spectral fallback."""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

DEFAULT_VAD_ONNX = "/data/models/skydive/silero_vad.onnx"


class VoiceActivityDetector:
    """Computes speech probability in ``[0.0, 1.0]`` for 16 kHz (or 8 kHz) mono float32 PCM.

    If a Silero-VAD ONNX model exists at ``model_path``, ``SKYDIVE_VAD_ONNX``, or
    ``/data/models/skydive/silero_vad.onnx`` and ``onnxruntime`` is installed, uses
    the ONNX model on CPU. Otherwise uses a deterministic zero-dependency
    spectral-flatness + speech-band energy detector so it works cleanly offline everywhere.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        model_path: str | None = None,
        energy_threshold: float = 0.008,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.energy_threshold = max(1e-5, float(energy_threshold))
        self.model_path = model_path or os.environ.get("SKYDIVE_VAD_ONNX") or DEFAULT_VAD_ONNX
        self.backend: str = "spectral"
        self._session: Any = None
        self._onnx_version: int = 0
        self._onnx_window: int = 512 if self.sample_rate >= 16000 else 256
        self._state: np.ndarray | None = None
        self._h: np.ndarray | None = None
        self._c: np.ndarray | None = None
        self._onnx_buf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._last_onnx_prob: float = 0.0
        self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        if not self.model_path or not os.path.isfile(self.model_path):
            return
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                self.model_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            input_names = {inp.name for inp in session.get_inputs()}
            if {"input", "state", "sr"}.issubset(input_names):
                self._onnx_version = 5
            elif {"input", "h", "c", "sr"}.issubset(input_names):
                self._onnx_version = 4
            else:
                return
            self._session = session
            self.backend = "onnx"
            self.reset()
        except Exception:
            self._session = None
            self._onnx_version = 0
            self.backend = "spectral"

    def reset(self) -> None:
        """Reset internal recurrent VAD state between utterances."""
        self._onnx_buf = np.zeros(0, dtype=np.float32)
        self._last_onnx_prob = 0.0
        if self._onnx_version == 5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
        elif self._onnx_version == 4:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def _onnx_prob(self, x: np.ndarray) -> float:
        assert self._session is not None
        self._onnx_buf = np.concatenate((self._onnx_buf, x)) if self._onnx_buf.size else x.copy()
        win = self._onnx_window
        sr_arr = np.array(self.sample_rate, dtype=np.int64)
        prob = self._last_onnx_prob
        if self._onnx_buf.size < win:
            # Pad leading context so a single short chunk still yields a probability
            frame = np.pad(self._onnx_buf, (win - self._onnx_buf.size, 0)).reshape(1, win)
            prob = self._run_onnx_frame(frame, sr_arr)
        else:
            offset = 0
            while offset + win <= self._onnx_buf.size:
                frame = self._onnx_buf[offset : offset + win].reshape(1, win)
                prob = self._run_onnx_frame(frame, sr_arr)
                offset += win
            self._onnx_buf = self._onnx_buf[offset:]
        self._last_onnx_prob = prob
        return prob

    def _run_onnx_frame(self, frame: np.ndarray, sr_arr: np.ndarray) -> float:
        assert self._session is not None
        if self._onnx_version == 5:
            assert self._state is not None
            out, state_n = self._session.run(
                None,
                {"input": frame, "state": self._state, "sr": sr_arr},
            )
            self._state = state_n
            return float(np.clip(float(np.asarray(out).reshape(-1)[0]), 0.0, 1.0))
        assert self._h is not None and self._c is not None
        out, hn, cn = self._session.run(
            None,
            {"input": frame, "h": self._h, "c": self._c, "sr": sr_arr},
        )
        self._h = hn
        self._c = cn
        return float(np.clip(float(np.asarray(out).reshape(-1)[0]), 0.0, 1.0))

    def _spectral_prob(self, x: np.ndarray) -> float:
        x = x - float(np.mean(x))
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < 1e-6:
            return 0.0

        db_above = 20.0 * math.log10(rms / self.energy_threshold)
        clamped_db = max(-60.0, min(60.0, db_above))
        energy_score = 1.0 / (1.0 + math.exp(-0.35 * clamped_db))

        # Compute averaged power spectrum on 512-pt (or next power-of-2 up to 2048) Hann FFT
        n = x.size
        if n <= 2048:
            n_fft = max(512, 1 << (n - 1).bit_length())
            window = np.hanning(n).astype(np.float32)
            spec = np.fft.rfft(x * window, n=n_fft)
            power = (spec.real * spec.real + spec.imag * spec.imag) + 1e-12
        else:
            n_fft = 512
            window = np.hanning(n_fft).astype(np.float32)
            n_frames = n // n_fft
            frames = x[: n_frames * n_fft].reshape(n_frames, n_fft) * window
            spec = np.fft.rfft(frames, n=n_fft, axis=1)
            power = np.mean(spec.real * spec.real + spec.imag * spec.imag, axis=0) + 1e-12

        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(self.sample_rate))
        non_dc = power[freqs >= 40.0]
        speech_band = power[(freqs >= 80.0) & (freqs <= 3800.0)]
        if non_dc.size == 0 or speech_band.size == 0:
            return 0.0

        total_power = float(np.sum(non_dc))
        speech_ratio = float(np.sum(speech_band)) / max(total_power, 1e-12)

        # Wiener entropy (spectral flatness) within the speech band: low for harmonic voice, high for noise
        geo_mean = float(np.exp(np.mean(np.log(speech_band))))
        arith_mean = float(np.mean(speech_band))
        flatness = min(1.0, max(0.0, geo_mean / max(arith_mean, 1e-12)))

        band_score = min(1.0, max(0.0, (speech_ratio - 0.25) / 0.50))
        tonality_score = min(1.0, max(0.0, (0.65 - flatness) / 0.45))
        spectral_score = band_score * (0.20 + 0.80 * tonality_score)

        prob = energy_score * spectral_score
        return float(min(1.0, max(0.0, prob)))

    def is_speech(self, pcm_f32: np.ndarray) -> float:
        """Return estimated speech probability in ``[0.0, 1.0]`` for a float32 PCM chunk."""
        arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if arr.size < 16 or not np.all(np.isfinite(arr)):
            return 0.0
        if self._session is not None:
            try:
                return self._onnx_prob(arr)
            except Exception:
                pass
        return self._spectral_prob(arr)
