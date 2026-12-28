"""Generic UI target tracking with OpenCV fast path and pure-NumPy/PIL fallback (T0023)."""

from __future__ import annotations

import io
import math
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]


def tracking_backend() -> str:
    """Return active visual template tracking backend: 'cv2' | 'numpy' | 'unavailable'."""
    if np is None:
        return "unavailable"
    if cv2 is not None:
        return "cv2"
    if Image is not None:
        return "numpy"
    return "unavailable"


def _next_fft_len(n: int) -> int:
    """Smallest 2/3/5-smooth length >= n to avoid large power-of-2 FFT padding overhead."""
    if n <= 1:
        return 1
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p3 = p5
        while p3 < best:
            p2 = p3
            while p2 < n:
                p2 <<= 1
            if p2 < best:
                best = p2
            p3 *= 3
        p5 *= 5
    return best


def _sliding_sums_2d(arr: np.ndarray, th: int, tw: int) -> tuple[np.ndarray, np.ndarray]:
    """Separable exact sliding-window sum and sum-of-squares (int32 fast path when overflow-free)."""
    h, w = arr.shape
    oh = h - th + 1

    sum_dtype = np.int32 if max(h, w * th) * 255 < 2_000_000_000 else np.int64
    img_s = arr.astype(sum_dtype, copy=False)
    cs_v = np.empty((h + 1, w), dtype=sum_dtype)
    cs_v[0] = 0
    np.cumsum(img_s, axis=0, out=cs_v[1:])
    v_sum = cs_v[th:] - cs_v[:-th]
    cs_h = np.empty((oh, w + 1), dtype=sum_dtype)
    cs_h[:, 0] = 0
    np.cumsum(v_sum, axis=1, out=cs_h[:, 1:])
    win_sum = cs_h[:, tw:] - cs_h[:, :-tw]

    sq_dtype = np.int32 if max(h, w * th) * 65025 < 2_000_000_000 else np.int64
    img_sq = arr.astype(sq_dtype, copy=False)
    img_sq = img_sq * img_sq
    csq_v = np.empty((h + 1, w), dtype=sq_dtype)
    csq_v[0] = 0
    np.cumsum(img_sq, axis=0, out=csq_v[1:])
    v_sq = csq_v[th:] - csq_v[:-th]
    csq_h = np.empty((oh, w + 1), dtype=sq_dtype)
    csq_h[:, 0] = 0
    np.cumsum(v_sq, axis=1, out=csq_h[:, 1:])
    win_sq = csq_h[:, tw:] - csq_h[:, :-tw]
    return win_sum, win_sq


def _ncc_2d_numpy(
    image: np.ndarray,
    template: np.ndarray,
    *,
    t_zero: np.ndarray | None = None,
    t_energy: float | None = None,
    f_tmpl: np.ndarray | None = None,
    fft_shape: tuple[int, int] | None = None,
    min_score: float | None = None,
) -> np.ndarray:
    """Exact zero-mean normalized cross-correlation (equivalent to cv2.TM_CCOEFF_NORMED)."""
    ih, iw = image.shape
    th, tw = template.shape
    oh, ow = ih - th + 1, iw - tw + 1
    if oh <= 0 or ow <= 0:
        return np.empty((0, 0), dtype=np.float32)

    if t_zero is None:
        tmpl = template.astype(np.float32, copy=False)
        t_zero = tmpl - np.float32(tmpl.mean())
    if t_energy is None:
        t_energy = float(np.sum(t_zero * t_zero, dtype=np.float64))
    if t_energy <= 1e-9:
        return np.zeros((oh, ow), dtype=np.float32)

    img_f32 = image.astype(np.float32, copy=False)
    if oh * ow <= 256:
        windows = np.lib.stride_tricks.sliding_window_view(img_f32, (th, tw))
        num = np.einsum("ijkl,kl->ij", windows, t_zero)
    else:
        if fft_shape is not None and f_tmpl is not None:
            fh, fw = fft_shape
        else:
            fh = _next_fft_len(ih + th - 1)
            fw = _next_fft_len(iw + tw - 1)
            f_tmpl = np.fft.rfft2(t_zero[::-1, ::-1], s=(fh, fw))
        f_img = np.fft.rfft2(img_f32, s=(fh, fw))
        corr_full = np.fft.irfft2(f_img * f_tmpl, s=(fh, fw))
        num = corr_full[th - 1 : th - 1 + oh, tw - 1 : tw - 1 + ow]

    n_pix = float(th * tw)
    out = np.zeros((oh, ow), dtype=np.float32)

    if min_score is not None and min_score > 0.0:
        # Exact sparse evaluation: any match with win_var >= 0.54 (std >= 0.02) and score >= min_score
        # satisfies num > 0.5 * sqrt(t_energy). Eliminates flat-background FFT noise and bounds SAT
        # strictly to the candidate bounding box (100% lossless vs full-frame SAT).
        num_floor = 0.5 * math.sqrt(t_energy)
        pos_ys, pos_xs = np.nonzero(num > num_floor)
        if pos_ys.size == 0:
            return out
        y0 = int(pos_ys.min())
        y1 = int(pos_ys.max()) + th
        x0 = int(pos_xs.min())
        x1 = int(pos_xs.max()) + tw
        win_sum, win_sq = _sliding_sums_2d(image[y0:y1, x0:x1], th, tw)

        ry = pos_ys - y0
        rx = pos_xs - x0
        n_pos = num[pos_ys, pos_xs].astype(np.float64, copy=False)
        ws_pos = win_sum[ry, rx].astype(np.float64, copy=False)
        wsq_pos = win_sq[ry, rx].astype(np.float64, copy=False)
        wvar = np.maximum(0.0, wsq_pos - (ws_pos * ws_pos) / n_pix)
        denom_sq = t_energy * wvar
        thresh = float(min_score * min_score)
        keep = (denom_sq > 1e-12) & ((n_pos * n_pos) >= thresh * denom_sq)
        if np.any(keep):
            ky = pos_ys[keep]
            kx = pos_xs[keep]
            sc = n_pos[keep] / np.sqrt(denom_sq[keep])
            out[ky, kx] = np.clip(sc, -1.0, 1.0).astype(np.float32)
        return out

    win_sum, win_sq = _sliding_sums_2d(image, th, tw)
    ws_f = win_sum.astype(np.float64)
    win_var = win_sq - (ws_f * ws_f) / n_pix
    np.maximum(win_var, 0.0, out=win_var)
    denom = np.sqrt(win_var * t_energy)
    np.divide(num, denom, out=out, where=denom > 1e-6, casting="unsafe")
    np.clip(out, -1.0, 1.0, out=out)
    return out


def _ncc_color_patch_numpy(region: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Exact multi-channel TM_CCOEFF_NORMED on a small refinement patch."""
    reg = region.astype(np.float64, copy=False)
    tmpl = template.astype(np.float64, copy=False)
    rh, rw, _ = reg.shape
    th, tw, _ = tmpl.shape
    oh, ow = rh - th + 1, rw - tw + 1
    if oh <= 0 or ow <= 0:
        return np.empty((0, 0), dtype=np.float32)

    t_means = tmpl.mean(axis=(0, 1), keepdims=True)
    t_zero = tmpl - t_means
    t_energy = float(np.sum(t_zero * t_zero))
    if t_energy <= 1e-9:
        return np.zeros((oh, ow), dtype=np.float32)

    # sliding_window_view on (rh, rw, 3) with window (th, tw, 3) -> (oh, ow, 1, th, tw, 3)
    wins = np.lib.stride_tricks.sliding_window_view(reg, (th, tw, 3))[:, :, 0]
    w_means = wins.mean(axis=(2, 3), keepdims=True)
    w_zero = wins - w_means
    num = np.sum(w_zero * t_zero[None, None, :, :, :], axis=(2, 3, 4))
    w_energy = np.sum(w_zero * w_zero, axis=(2, 3, 4))
    denom = np.sqrt(t_energy * np.maximum(0.0, w_energy))
    out = np.zeros((oh, ow), dtype=np.float32)
    valid = denom > 1e-6
    out[valid] = np.clip(num[valid] / denom[valid], -1.0, 1.0).astype(np.float32)
    return out


def _rgb_to_gray_u8(arr: np.ndarray) -> np.ndarray:
    # Fast integer BT.601 luminance: (77*R + 150*G + 29*B + 128) >> 8
    r = arr[:, :, 0].astype(np.uint16)
    g = arr[:, :, 1].astype(np.uint16)
    b = arr[:, :, 2].astype(np.uint16)
    return ((77 * r + 150 * g + 29 * b + 128) >> 8).astype(np.uint8)


def _downscale_area_u8(gray: np.ndarray, step: int) -> np.ndarray:
    if step <= 1:
        return gray
    h, w = gray.shape
    nh, nw = max(1, h // step), max(1, w // step)
    if Image is not None:
        return np.asarray(Image.fromarray(gray).resize((nw, nh), Image.Resampling.BOX), dtype=np.uint8)
    trimmed = gray[: nh * step, : nw * step]
    return trimmed.reshape(nh, step, nw, step).mean(axis=(1, 3)).astype(np.uint8)


class TargetTemplate:
    """Track a small visual target across same-sized JPEG frames.

    Coordinates use a 0..1000 normalized canvas. ``radius`` controls the
    template crop around the supplied center.
    """

    def __init__(self, jpeg: bytes, x: float, y: float, radius: int = 36, *, backend: str | None = None):
        eff_backend = backend or tracking_backend()
        if eff_backend not in ("cv2", "numpy"):
            raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
        if eff_backend == "cv2" and cv2 is None:
            raise RuntimeError("cv2 backend requested but cv2 is not installed")
        if eff_backend == "numpy" and Image is None:
            raise RuntimeError("numpy backend requested but PIL is not installed")
        self._backend = eff_backend

        frame = self._decode(jpeg)
        if not isinstance(radius, int) or radius < 2:
            raise ValueError("radius must be an integer of at least 2")
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            raise ValueError("x and y must be normalized to 0..1000")
        self._geometry = frame.shape[:2]
        px, py = round(x * (frame.shape[1] - 1) / 1000), round(y * (frame.shape[0] - 1) / 1000)
        x0, x1 = px - radius, px + radius + 1
        y0, y1 = py - radius, py + radius + 1
        if x0 < 0 or y0 < 0 or x1 > frame.shape[1] or y1 > frame.shape[0]:
            raise ValueError("template crop is clipped by frame boundary")
        template = frame[y0:y1, x0:x1].copy()
        gray = self._to_gray(template)
        if float(gray.std()) < 4.0:
            raise ValueError("template is too flat")
        self._template = template
        self._gray = gray
        # Coarse-to-fine pyramid: prefer 4x (if texture survives), then 2x, else 1x.
        self._step = 1
        self._search = gray
        if radius >= 16:
            small4 = self._downscale_gray(gray, 4)
            if float(small4.std()) >= 0.75 * float(gray.std()):
                self._search = small4
                self._step = 4
            elif self._backend == "numpy":
                small2 = self._downscale_gray(gray, 2)
                if float(small2.std()) >= 0.72 * float(gray.std()):
                    self._search = small2
                    self._step = 2

        # Precompute NumPy FFT of search template for fixed frame geometry (~2x faster per find())
        self._np_t_zero: np.ndarray | None = None
        self._np_t_energy: float | None = None
        self._np_f_tmpl: np.ndarray | None = None
        self._np_fft_shape: tuple[int, int] | None = None
        if self._backend == "numpy":
            sh, sw = self._search.shape
            ih = max(1, self._geometry[0] // self._step)
            iw = max(1, self._geometry[1] // self._step)
            t_f32 = self._search.astype(np.float32)
            self._np_t_zero = t_f32 - np.float32(t_f32.mean())
            self._np_t_energy = float(np.sum(self._np_t_zero * self._np_t_zero, dtype=np.float64))
            if (ih - sh + 1) * (iw - sw + 1) > 256:
                fh = _next_fft_len(ih + sh - 1)
                fw = _next_fft_len(iw + sw - 1)
                self._np_fft_shape = (fh, fw)
                self._np_f_tmpl = np.fft.rfft2(self._np_t_zero[::-1, ::-1], s=(fh, fw))

    @property
    def backend(self) -> str:
        return self._backend

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        if self._backend == "cv2":
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return _rgb_to_gray_u8(frame)

    def _downscale_gray(self, gray: np.ndarray, step: int) -> np.ndarray:
        if step <= 1:
            return gray
        if self._backend == "cv2":
            return cv2.resize(gray, None, fx=1.0 / step, fy=1.0 / step, interpolation=cv2.INTER_AREA)
        return _downscale_area_u8(gray, step)

    def _decode(self, jpeg: bytes) -> np.ndarray:
        if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
            raise ValueError("frame must be JPEG bytes")
        if self._backend == "cv2":
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                raise ValueError("invalid JPEG frame")
            return frame
        assert Image is not None
        try:
            with Image.open(io.BytesIO(jpeg)) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"invalid JPEG frame: {exc}") from exc
        if arr.size == 0:
            raise ValueError("invalid JPEG frame")
        return arr

    def find(self, jpeg: bytes) -> tuple[float, float] | None:
        frame = self._decode(jpeg)
        if frame.shape[:2] != self._geometry:
            raise ValueError("frame geometry changed")
        th, tw = self._gray.shape
        step = self._step

        if self._backend == "cv2":
            small = frame if step == 1 else cv2.resize(
                frame, None, fx=1.0 / step, fy=1.0 / step, interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            scores = cv2.matchTemplate(gray, self._search, cv2.TM_CCOEFF_NORMED)
        else:
            full_gray = _rgb_to_gray_u8(frame)
            gray = full_gray if step == 1 else _downscale_area_u8(full_gray, step)
            scores = _ncc_2d_numpy(
                gray,
                self._search,
                t_zero=self._np_t_zero,
                t_energy=self._np_t_energy,
                f_tmpl=self._np_f_tmpl,
                fft_shape=self._np_fft_shape,
                min_score=0.68,
            )

        if scores.size == 0:
            return None

        match: tuple[float, float] | None = None
        match_px: tuple[int, int] | None = None
        # Bound work on repetitive backgrounds. Reject unresolved candidates.
        for _ in range(16):
            if self._backend == "cv2":
                _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            else:
                flat_idx = int(np.argmax(scores))
                y, x = divmod(flat_idx, scores.shape[1])
                peak = float(scores[y, x])
            if peak < 0.70:
                return match
            dx, dy = max(1, tw // (4 * step)), max(1, th // (4 * step))
            scores[max(0, y - dy) : y + dy + 1, max(0, x - dx) : x + dx + 1] = -1.0
            left, top = max(0, x * step - step), max(0, y * step - step)
            region = frame[top : y * step + th + step, left : x * step + tw + step]
            if region.shape[0] < th or region.shape[1] < tw:
                continue

            if self._backend == "cv2":
                refined = cv2.matchTemplate(region, self._template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (rx, ry) = cv2.minMaxLoc(refined)
            else:
                refined = _ncc_color_patch_numpy(region, self._template)
                if refined.size == 0:
                    continue
                r_idx = int(np.argmax(refined))
                ry, rx = divmod(r_idx, refined.shape[1])
                score = float(refined[ry, rx])

            if score < 0.86:
                continue
            crop = region[ry : ry + th, rx : rx + tw]
            l1 = (
                float(cv2.norm(crop, self._template, cv2.NORM_L1))
                if self._backend == "cv2"
                else float(np.abs(crop.astype(np.int16) - self._template.astype(np.int16)).sum())
            )
            if l1 > 22.0 * crop.size:
                continue
            cx, cy = left + rx + tw // 2, top + ry + th // 2
            if match_px is not None:
                # Adjacent coarse peak converging to the same physical target is not a duplicate;
                # any distinct second peak (>= half-template away) IS genuinely ambiguous -> reject!
                if abs(cx - match_px[0]) <= tw // 2 and abs(cy - match_px[1]) <= th // 2:
                    continue
                return None
            match_px = (cx, cy)
            match = cx * 1000.0 / (frame.shape[1] - 1), cy * 1000.0 / (frame.shape[0] - 1)
        return match


class TrackedTarget:
    """One model selection followed by fresh, single-use visual click proposals."""

    def __init__(self, frame: Any, point: tuple[float, float], radius: int = 16, *, window_id: str | None = None, backend: str | None = None):
        self.point = point
        self._template = TargetTemplate(frame.jpeg_bytes, *point, radius=radius, backend=backend)
        self._generation = frame.generation
        self._geometry = frame.src_width, frame.src_height
        self._output_scale = getattr(frame, "output_scale", 1)
        self._output_transform = getattr(frame, "output_transform", 0)
        self._window_id = window_id
        self._last_id = frame.frame_id
        self._last_hash = None
        self.needs_reacquire: bool = False

    @property
    def backend(self) -> str:
        return self._template.backend

    @classmethod
    async def acquire(cls, frame: Any, description: str, radius: int = 16, *, window_id: str | None = None, backend: str | None = None):
        from .pointing import locate_target
        point = await locate_target(frame.jpeg_bytes, description)
        return cls(frame, point, radius, window_id=window_id, backend=backend)

    @staticmethod
    async def capture(agent: Any):
        """Omit both cursors so the pointer cannot obscure the target.

        Use 0.5x (640x360 on 1280x720) so capture hits the exact 2:1 SWAR box
        filter and avoids the ~30px centering drift measured at 480x270.
        """
        return await agent.client.capture(
            agent.fence.next_frame_id(),
            agent.fence.generation,
            scale=0.5,
            quality=86,
            overlay_cursor=False,
        )

    def propose(self, frame: Any, *, window_id: str | None = None) -> dict[str, Any] | None:
        """Require a new capture, unchanged geometry/output/window identity, and changed display."""
        if (
            frame.generation != self._generation
            or (frame.src_width, frame.src_height) != self._geometry
            or getattr(frame, "output_scale", 1) != self._output_scale
            or getattr(frame, "output_transform", 0) != self._output_transform
            or (self._window_id is not None and window_id is not None and window_id != self._window_id)
        ):
            self.needs_reacquire = True
            return None
        if frame.frame_id <= self._last_id or not frame.frame_hash or frame.frame_hash == self._last_hash:
            return None
        self._last_id = frame.frame_id
        try:
            point = self._template.find(frame.jpeg_bytes)
        except ValueError:
            self.needs_reacquire = True
            return None
        if point is None:
            self.needs_reacquire = True
            return None
        self.needs_reacquire = False
        self._last_hash = frame.frame_hash
        return {"type": "click", "x": point[0], "y": point[1]}


class LocalMotionTracker:
    """High-FPS local-window visual tracker with velocity prediction for moving UI objects.

    Unlike full-frame template matching (which rejects visually identical twins like multiple
    cups/cards/icons), this searches a small local neighborhood around the constant-velocity
    predicted position, running in ~2-5 ms/frame in pure NumPy or OpenCV.
    """

    def __init__(
        self,
        jpeg: bytes,
        x: float,
        y: float,
        *,
        radius: int = 20,
        search_radius: int = 58,
        min_score: float = 0.45,
        backend: str | None = None,
    ) -> None:
        eff_backend = backend or tracking_backend()
        if eff_backend not in ("cv2", "numpy"):
            raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
        self._backend = eff_backend
        frame = self._decode_gray(jpeg)
        h, w = frame.shape[:2]
        self._geometry = (h, w)
        px = int(round(max(0.0, min(1000.0, float(x))) * (w - 1) / 1000.0))
        py = int(round(max(0.0, min(1000.0, float(y))) * (h - 1) / 1000.0))
        r = max(6, min(int(radius), px, py, w - 1 - px, h - 1 - py))
        if r < 6:
            raise ValueError("target too close to frame border for local motion tracking")
        tmpl = frame[py - r : py + r + 1, px - r : px + r + 1].copy()
        self._radius = r
        self._search_radius = max(r + 8, int(search_radius))
        self._min_score = float(min_score)
        self._tmpl = tmpl
        self._cx = float(px)
        self._cy = float(py)
        self._start_cx = float(px)
        self._start_cy = float(py)
        self._vx = 0.0
        self._vy = 0.0
        self._last_score = 1.0
        self._prev_gray: np.ndarray | None = frame
        self._pre_motion = True
        self._in_place_stable_frames = 0
        self._last_scene_motion = 0.0

    def _decode_gray(self, jpeg: bytes) -> np.ndarray:
        if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
            raise ValueError("frame must be JPEG bytes")
        if self._backend == "cv2":
            arr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if arr is None or arr.size == 0:
                raise ValueError("invalid JPEG frame")
            return arr
        assert Image is not None
        with Image.open(io.BytesIO(jpeg)) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8)

    @property
    def point_norm(self) -> tuple[float, float]:
        h, w = self._geometry
        return (
            round(self._cx * 1000.0 / max(1, w - 1), 2),
            round(self._cy * 1000.0 / max(1, h - 1), 2),
        )

    @property
    def last_score(self) -> float:
        return self._last_score

    @property
    def last_scene_motion(self) -> float:
        """Mean absolute pixel delta (0..255) across the frame on the most recent update."""
        return self._last_scene_motion

    def update(self, jpeg: bytes) -> tuple[tuple[float, float], float, float]:
        """Track target into the next frame. Returns ((nx, ny), moved_px, match_score)."""
        gray = self._decode_gray(jpeg)
        h, w = gray.shape[:2]
        if (h, w) != self._geometry:
            raise ValueError("frame geometry changed")
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff_full = np.abs(gray.astype(np.int16) - self._prev_gray.astype(np.int16))
            self._last_scene_motion = float(np.mean(diff_full))
        else:
            diff_full = None
            self._last_scene_motion = 0.0

        r = self._radius
        th, tw = self._tmpl.shape
        speed = math.hypot(self._vx, self._vy)
        sr = max(self._search_radius, int(round(1.9 * speed + 44)))
        pred_x = max(float(r), min(float(w - 1 - r), self._cx + self._vx))
        pred_y = max(float(r), min(float(h - 1 - r), self._cy + self._vy))

        x0 = max(0, int(round(pred_x)) - sr - r)
        y0 = max(0, int(round(pred_y)) - sr - r)
        x1 = min(w, int(round(pred_x)) + sr + r + 1)
        y1 = min(h, int(round(pred_y)) + sr + r + 1)
        crop = gray[y0:y1, x0:x1]
        if crop.shape[0] < th or crop.shape[1] < tw:
            self._prev_gray = gray
            return self.point_norm, 0.0, 0.0

        if self._backend == "cv2":
            scores = cv2.matchTemplate(crop, self._tmpl, cv2.TM_CCOEFF_NORMED)
        else:
            scores = _ncc_2d_numpy(crop, self._tmpl)
        if scores.size == 0:
            self._prev_gray = gray
            return self.point_norm, 0.0, 0.0

        # Apply mild proximity prior around velocity-predicted center so crossing identical objects don't swap IDs
        oh, ow = scores.shape
        ys = (np.arange(oh, dtype=np.float32) + (y0 + r) - pred_y) / float(sr)
        xs = (np.arange(ow, dtype=np.float32) + (x0 + r) - pred_x) / float(sr)
        dist2 = ys[:, None] * ys[:, None] + xs[None, :] * xs[None, :]
        weighted = scores - 0.14 * dist2
        flat_idx = int(np.argmax(weighted))
        ry, rx = divmod(flat_idx, ow)
        raw_score = float(scores[ry, rx])
        self._last_score = raw_score

        # Pre-motion in-place appearance handoff (e.g. cup lowering onto ball or card flipping face-down)
        if self._pre_motion and raw_score < 0.72:
            cxi = max(r, min(w - 1 - r, int(round(self._cx))))
            cyi = max(r, min(h - 1 - r, int(round(self._cy))))
            local_diff = (
                float(np.mean(diff_full[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]))
                if diff_full is not None
                else 0.0
            )
            if local_diff < 4.5:
                self._in_place_stable_frames += 1
            else:
                self._in_place_stable_frames = 0
            # Re-anchor template once in-place cover/flip animation settles (or if match dropped sharply in place)
            if self._in_place_stable_frames >= 2 or (raw_score < self._min_score and local_diff < 12.0):
                fresh = gray[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]
                if fresh.shape == self._tmpl.shape:
                    self._tmpl = fresh.copy()
                    self._last_score = 1.0
                    self._in_place_stable_frames = 0
                    self._prev_gray = gray
                    return self.point_norm, 0.0, 1.0

        if raw_score < self._min_score:
            # Decay velocity gently on momentary occlusion without jumping away
            self._vx *= 0.5
            self._vy *= 0.5
            self._prev_gray = gray
            return self.point_norm, 0.0, raw_score

        new_cx = float(x0 + rx + r)
        new_cy = float(y0 + ry + r)
        dx = new_cx - self._cx
        dy = new_cy - self._cy
        moved_px = math.hypot(dx, dy)
        total_disp = math.hypot(new_cx - self._start_cx, new_cy - self._start_cy)
        if moved_px >= 3.2 or total_disp >= 12.0:
            self._pre_motion = False
            self._in_place_stable_frames = 0
        self._vx = 0.50 * dx + 0.50 * self._vx
        self._vy = 0.50 * dy + 0.50 * self._vy
        self._cx = new_cx
        self._cy = new_cy
        # Slowly adapt template when match is strong and nearly stationary
        if raw_score >= 0.85 and moved_px < 4.0:
            cxi = max(r, min(w - 1 - r, int(round(new_cx))))
            cyi = max(r, min(h - 1 - r, int(round(new_cy))))
            patch = gray[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]
            if patch.shape == self._tmpl.shape:
                self._tmpl = (0.85 * self._tmpl.astype(np.float32) + 0.15 * patch.astype(np.float32)).astype(np.uint8)
        self._prev_gray = gray
        return self.point_norm, moved_px, raw_score
