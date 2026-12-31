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


def _ncc_zero_lag(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation between two identically shaped arrays (2D or 3D)."""
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    if af.ndim == 3:
        az = af - af.mean(axis=(0, 1), keepdims=True)
        bz = bf - bf.mean(axis=(0, 1), keepdims=True)
    else:
        az = af - float(af.mean())
        bz = bf - float(bf.mean())
    denom = math.sqrt(float(np.sum(az * az)) * float(np.sum(bz * bz)))
    if denom <= 1e-6:
        return 0.0
    return float(max(-1.0, min(1.0, float(np.sum(az * bz)) / denom)))


def _decode_rgb_u8(frame_or_jpeg: bytes | np.ndarray, *, backend: str) -> np.ndarray | None:
    """Extract canonical RGB uint8 (H, W, 3) array when color data is present, else None."""
    if isinstance(frame_or_jpeg, np.ndarray):
        if frame_or_jpeg.size == 0:
            raise ValueError("empty frame array")
        if frame_or_jpeg.ndim == 3 and frame_or_jpeg.shape[2] >= 3:
            return frame_or_jpeg[:, :, :3].astype(np.uint8, copy=False)
        if frame_or_jpeg.ndim == 2:
            return None
        raise ValueError("unsupported frame array shape")
    if not isinstance(frame_or_jpeg, (bytes, bytearray)) or not frame_or_jpeg:
        raise ValueError("frame must be JPEG bytes")
    if backend == "cv2":
        bgr = cv2.imdecode(np.frombuffer(frame_or_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("invalid JPEG frame")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    assert Image is not None
    with Image.open(io.BytesIO(frame_or_jpeg)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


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
        jpeg: bytes | np.ndarray,
        x: float,
        y: float,
        *,
        radius: int = 20,
        search_radius: int = 58,
        min_score: float = 0.45,
        allow_in_place_handoff: bool = True,
        backend: str | None = None,
    ) -> None:
        eff_backend = backend or tracking_backend()
        if eff_backend not in ("cv2", "numpy"):
            raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
        self._backend = eff_backend
        rgb = _decode_rgb_u8(jpeg, backend=eff_backend)
        frame = _rgb_to_gray_u8(rgb) if rgb is not None else self._to_gray(jpeg)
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
        self._allow_in_place_handoff = bool(allow_in_place_handoff)
        self._tmpl = tmpl
        self._tmpl_rgb: np.ndarray | None = (
            rgb[py - r : py + r + 1, px - r : px + r + 1].copy() if rgb is not None else None
        )
        self._cx = float(px)
        self._cy = float(py)
        self._start_cx = float(px)
        self._start_cy = float(py)
        self._vx = 0.0
        self._vy = 0.0
        self._last_score = 1.0
        self._prev_gray: np.ndarray | None = frame
        self._pre_motion = bool(allow_in_place_handoff)
        self._in_place_stable_frames = 0
        self._last_scene_motion = 0.0
        self._last_roi_motion = 0.0

    def _to_gray(self, frame_or_jpeg: bytes | np.ndarray) -> np.ndarray:
        if isinstance(frame_or_jpeg, np.ndarray):
            if frame_or_jpeg.size == 0:
                raise ValueError("empty frame array")
            if frame_or_jpeg.ndim == 2:
                return frame_or_jpeg.astype(np.uint8, copy=False)
            if frame_or_jpeg.ndim == 3 and frame_or_jpeg.shape[2] >= 3:
                return _rgb_to_gray_u8(frame_or_jpeg[:, :, :3])
            raise ValueError("unsupported frame array shape")
        return self._decode_gray(frame_or_jpeg)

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

    @property
    def last_roi_motion(self) -> float:
        """Mean absolute pixel delta (0..255) across the target's horizontal motion band."""
        return self._last_roi_motion

    def update(self, jpeg: bytes | np.ndarray) -> tuple[tuple[float, float], float, float]:
        """Track target into the next frame. Returns ((nx, ny), moved_px, match_score)."""
        gray = self._to_gray(jpeg)
        h, w = gray.shape[:2]
        if (h, w) != self._geometry:
            raise ValueError("frame geometry changed")
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff_full = np.abs(gray.astype(np.int16) - self._prev_gray.astype(np.int16))
            self._last_scene_motion = float(np.mean(diff_full))
            band_y0 = max(0, int(round(self._cy)) - self._radius * 3)
            band_y1 = min(h, int(round(self._cy)) + self._radius * 3 + 1)
            self._last_roi_motion = float(np.mean(diff_full[band_y0:band_y1, :]))
        else:
            diff_full = None
            self._last_scene_motion = 0.0
            self._last_roi_motion = 0.0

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
        if self._allow_in_place_handoff and self._pre_motion and raw_score < 0.72:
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
            # Re-anchor template once in-place cover/flip animation settles (reject flat empty background)
            if self._in_place_stable_frames >= 2 or (raw_score < self._min_score and local_diff < 12.0):
                fresh = gray[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]
                if fresh.shape == self._tmpl.shape and float(fresh.std()) >= 6.0:
                    self._tmpl = fresh.copy()
                    if isinstance(jpeg, np.ndarray) and jpeg.ndim == 3 and jpeg.shape[2] >= 3:
                        self._tmpl_rgb = jpeg[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1, :3].astype(
                            np.uint8, copy=True
                        )
                    else:
                        self._tmpl_rgb = None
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

        fx, fy = float(rx), float(ry)
        if 0 < rx < ow - 1:
            a, b, c = float(scores[ry, rx - 1]), raw_score, float(scores[ry, rx + 1])
            den = a - 2.0 * b + c
            if den < -1e-6:
                fx += max(-0.5, min(0.5, 0.5 * (a - c) / den))
        if 0 < ry < oh - 1:
            a, b, c = float(scores[ry - 1, rx]), raw_score, float(scores[ry + 1, rx])
            den = a - 2.0 * b + c
            if den < -1e-6:
                fy += max(-0.5, min(0.5, 0.5 * (a - c) / den))

        new_cx = float(x0) + fx + float(r)
        new_cy = float(y0) + fy + float(r)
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
                if (
                    self._tmpl_rgb is not None
                    and isinstance(jpeg, np.ndarray)
                    and jpeg.ndim == 3
                    and jpeg.shape[2] >= 3
                ):
                    patch_rgb = jpeg[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1, :3]
                    if patch_rgb.shape == self._tmpl_rgb.shape:
                        self._tmpl_rgb = (
                            0.85 * self._tmpl_rgb.astype(np.float32) + 0.15 * patch_rgb.astype(np.float32)
                        ).astype(np.uint8)
        self._prev_gray = gray
        return self.point_norm, moved_px, raw_score

    def reset_position_px(
        self,
        cx: float,
        cy: float,
        *,
        gray: np.ndarray | None = None,
        rgb: np.ndarray | None = None,
        score: float = 1.0,
        refresh_template: bool = False,
    ) -> tuple[float, float]:
        """Re-anchor tracker at full-frame pixel coordinates and clear stale velocity."""
        h, w = self._geometry
        r = self._radius
        self._cx = max(float(r), min(float(w - 1 - r), float(cx)))
        self._cy = max(float(r), min(float(h - 1 - r), float(cy)))
        self._vx = 0.0
        self._vy = 0.0
        self._pre_motion = False
        self._in_place_stable_frames = 0
        self._last_score = float(score)
        if gray is not None:
            if refresh_template:
                cxi = max(r, min(w - 1 - r, int(round(self._cx))))
                cyi = max(r, min(h - 1 - r, int(round(self._cy))))
                patch = gray[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]
                if patch.shape == self._tmpl.shape and float(patch.std()) >= 4.0:
                    self._tmpl = patch.copy()
                    if rgb is not None and rgb.ndim == 3 and rgb.shape[2] >= 3:
                        patch_rgb = rgb[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1, :3]
                        self._tmpl_rgb = patch_rgb.astype(np.uint8, copy=True) if patch_rgb.shape == (*self._tmpl.shape, 3) else None
                    else:
                        self._tmpl_rgb = None
            self._prev_gray = gray
        return self.point_norm

    def reset_position_norm(
        self,
        nx: float,
        ny: float,
        frame_or_jpeg: bytes | np.ndarray | None = None,
        *,
        score: float = 1.0,
        refresh_template: bool = False,
    ) -> tuple[float, float]:
        """Re-anchor tracker at 0..1000 normalized coordinates."""
        h, w = self._geometry
        cx = max(0.0, min(1000.0, float(nx))) * (w - 1) / 1000.0
        cy = max(0.0, min(1000.0, float(ny))) * (h - 1) / 1000.0
        rgb = _decode_rgb_u8(frame_or_jpeg, backend=self._backend) if frame_or_jpeg is not None else None
        gray = (
            _rgb_to_gray_u8(rgb)
            if rgb is not None
            else (self._to_gray(frame_or_jpeg) if frame_or_jpeg is not None else None)
        )
        return self.reset_position_px(cx, cy, gray=gray, rgb=rgb, score=score, refresh_template=refresh_template)

    def _search_reacquire(
        self,
        frame_or_jpeg: bytes | np.ndarray,
        *,
        region_px: tuple[int, int, int, int] | None = None,
        min_score: float = 0.62,
    ) -> tuple[tuple[float, float] | None, float, np.ndarray, np.ndarray | None]:
        """Pure (non-mutating) coarse-to-fine re-acquisition search safe to run off the event loop."""
        rgb = _decode_rgb_u8(frame_or_jpeg, backend=self._backend)
        gray = _rgb_to_gray_u8(rgb) if rgb is not None else self._to_gray(frame_or_jpeg)
        if gray.shape[:2] != self._geometry:
            raise ValueError("frame geometry changed")
        hit = coarse_to_fine_template_search(
            rgb if (rgb is not None and self._tmpl_rgb is not None) else gray,
            self._tmpl,
            template_rgb=self._tmpl_rgb,
            frame_gray=gray,
            region_px=region_px,
            min_score=min_score,
            backend=self._backend,
        )
        if hit is None:
            return None, 0.0, gray, rgb
        return hit[0], hit[1], gray, rgb

    def reacquire(
        self,
        frame_or_jpeg: bytes | np.ndarray,
        *,
        region_px: tuple[int, int, int, int] | None = None,
        min_score: float = 0.62,
    ) -> tuple[tuple[float, float], float] | None:
        """Run fast coarse-to-fine full-frame/region template search to recover from abrupt jumps."""
        pos, score, gray, rgb = self._search_reacquire(
            frame_or_jpeg,
            region_px=region_px,
            min_score=min_score,
        )
        if pos is None:
            self._prev_gray = gray
            return None
        pt = self.reset_position_px(pos[0], pos[1], gray=gray, rgb=rgb, score=score)
        return pt, score


def coarse_to_fine_template_search(
    frame_or_jpeg: bytes | np.ndarray,
    template_gray: np.ndarray,
    *,
    template_rgb: np.ndarray | None = None,
    frame_gray: np.ndarray | None = None,
    region_px: tuple[int, int, int, int] | None = None,
    min_score: float = 0.62,
    coarse_step: int = 4,
    max_candidates: int = 5,
    backend: str | None = None,
) -> tuple[tuple[float, float], float] | None:
    """Fast coarse-to-fine full-frame or region NCC template search.

    Uses grayscale coarse search with optional 3-channel RGB fine refinement and interior texture
    verification to reject same-silhouette false positives.
    Returns ((cx_px, cy_px), score) in full-frame pixel coordinates, or None when below `min_score`.
    """
    eff = backend or tracking_backend()
    if eff not in ("cv2", "numpy"):
        raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
    rgb = _decode_rgb_u8(frame_or_jpeg, backend=eff) if template_rgb is not None else None
    if frame_gray is not None:
        gray = frame_gray.astype(np.uint8, copy=False)
    elif rgb is not None:
        gray = _rgb_to_gray_u8(rgb)
    elif isinstance(frame_or_jpeg, np.ndarray):
        gray = (
            frame_or_jpeg.astype(np.uint8, copy=False)
            if frame_or_jpeg.ndim == 2
            else _rgb_to_gray_u8(frame_or_jpeg[:, :, :3])
        )
    else:
        gray = decode_jpeg_gray(frame_or_jpeg, backend=eff)
    h, w = gray.shape[:2]
    th, tw = template_gray.shape[:2]
    if th < 4 or tw < 4 or float(template_gray.std()) < 3.0:
        return None
    if region_px is not None:
        rx0 = max(0, min(w, int(region_px[0])))
        ry0 = max(0, min(h, int(region_px[1])))
        rx1 = max(rx0, min(w, int(region_px[2])))
        ry1 = max(ry0, min(h, int(region_px[3])))
    else:
        rx0, ry0, rx1, ry1 = 0, 0, w, h
    roi = gray[ry0:ry1, rx0:rx1]
    rgb_roi = rgb[ry0:ry1, rx0:rx1] if rgb is not None else None
    if roi.shape[0] < th or roi.shape[1] < tw:
        return None

    use_color = (
        rgb_roi is not None
        and template_rgb is not None
        and template_rgb.shape == (th, tw, 3)
    )
    t_std = float(template_gray.std())
    step = 1
    tmpl_s = template_gray
    for cand_step in (int(coarse_step), 2):
        if cand_step <= 1 or min(th, tw) < cand_step * 5:
            continue
        ts = (
            cv2.resize(template_gray, None, fx=1.0 / cand_step, fy=1.0 / cand_step, interpolation=cv2.INTER_AREA)
            if eff == "cv2"
            else _downscale_area_u8(template_gray, cand_step)
        )
        if ts.shape[0] >= 4 and ts.shape[1] >= 4 and float(ts.std()) >= 0.55 * t_std:
            step = cand_step
            tmpl_s = ts
            break

    if step > 1:
        roi_s = (
            cv2.resize(roi, None, fx=1.0 / step, fy=1.0 / step, interpolation=cv2.INTER_AREA)
            if eff == "cv2"
            else _downscale_area_u8(roi, step)
        )
    else:
        roi_s = roi
    if roi_s.shape[0] < tmpl_s.shape[0] or roi_s.shape[1] < tmpl_s.shape[1]:
        step = 1
        roi_s = roi
        tmpl_s = template_gray

    coarse_floor = max(0.35, float(min_score) - 0.18)
    if eff == "cv2":
        coarse_scores = cv2.matchTemplate(roi_s, tmpl_s, cv2.TM_CCOEFF_NORMED)
    else:
        coarse_scores = _ncc_2d_numpy(roi_s, tmpl_s, min_score=coarse_floor)
    if coarse_scores.size == 0:
        return None

    sh, sw = coarse_scores.shape
    work = coarse_scores.copy()
    nms_x = max(2, tmpl_s.shape[1] // 2)
    nms_y = max(2, tmpl_s.shape[0] // 2)
    best: tuple[tuple[float, float], float] | None = None
    best_score = -1.0
    pad = step + 3
    my, mx = th // 4, tw // 4
    ih, iw = th - 2 * my, tw - 2 * mx
    inner_floor = max(0.35, float(min_score) - 0.25)
    for _ in range(max(1, int(max_candidates))):
        flat_idx = int(np.argmax(work))
        cy_s, cx_s = divmod(flat_idx, sw)
        peak = float(work[cy_s, cx_s])
        if peak < coarse_floor:
            break
        work[
            max(0, cy_s - nms_y) : min(sh, cy_s + nms_y + 1),
            max(0, cx_s - nms_x) : min(sw, cx_s + nms_x + 1),
        ] = -1.0
        left = max(0, cx_s * step - pad)
        top = max(0, cy_s * step - pad)
        right = min(roi.shape[1], cx_s * step + tw + pad)
        bottom = min(roi.shape[0], cy_s * step + th + pad)
        patch = roi[top:bottom, left:right]
        if patch.shape[0] < th or patch.shape[1] < tw:
            continue
        if eff == "cv2":
            fine = cv2.matchTemplate(patch, template_gray, cv2.TM_CCOEFF_NORMED)
        else:
            fine = _ncc_2d_numpy(patch, template_gray)
        if fine.size == 0:
            continue
        f_idx = int(np.argmax(fine))
        fy, fx = divmod(f_idx, fine.shape[1])
        gray_score = float(fine[fy, fx])
        if gray_score < float(min_score):
            continue
        if use_color:
            assert rgb_roi is not None and template_rgb is not None
            crop_rgb = rgb_roi[top + fy : top + fy + th, left + fx : left + fx + tw]
            if crop_rgb.shape != template_rgb.shape:
                continue
            score = _ncc_zero_lag(crop_rgb, template_rgb)
            if score < float(min_score):
                continue
        else:
            score = gray_score
        if ih >= 6 and iw >= 6:
            if use_color:
                assert template_rgb is not None
                t_in = template_rgb[my : my + ih, mx : mx + iw]
                if float(t_in.std(axis=(0, 1)).max()) >= 6.0:
                    c_in = crop_rgb[my : my + ih, mx : mx + iw]
                    if _ncc_zero_lag(c_in, t_in) < inner_floor:
                        continue
            else:
                t_in = template_gray[my : my + ih, mx : mx + iw]
                if float(t_in.std()) >= 6.0:
                    c_in = patch[fy + my : fy + my + ih, fx + mx : fx + mx + iw]
                    if _ncc_zero_lag(c_in, t_in) < inner_floor:
                        continue
        if score > best_score:
            best_score = score
            cx_full = float(rx0 + left + fx) + (tw - 1) * 0.5
            cy_full = float(ry0 + top + fy) + (th - 1) * 0.5
            best = ((cx_full, cy_full), score)

    if best is None or best_score < float(min_score):
        return None
    return best


def decode_jpeg_gray(jpeg: bytes, *, backend: str | None = None) -> np.ndarray:
    """Decode JPEG bytes into a 2D uint8 grayscale NumPy array."""
    eff = backend or tracking_backend()
    if eff not in ("cv2", "numpy"):
        raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
    if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
        raise ValueError("frame must be JPEG bytes")
    if eff == "cv2":
        arr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None or arr.size == 0:
            raise ValueError("invalid JPEG frame")
        return arr
    assert Image is not None
    with Image.open(io.BytesIO(jpeg)) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _hungarian_min_cost(cost: np.ndarray) -> list[tuple[int, int]]:
    """Exact Kuhn-Munkres minimum-cost bipartite assignment for small matrices (zero external deps)."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    transposed = False
    work = cost
    if n > m:
        work = cost.T
        n, m = m, n
        transposed = True
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int32)
    way = np.zeros(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row = work[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = float(row[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            r, c = int(p[j] - 1), j - 1
            out.append((c, r) if transposed else (r, c))
    return out


class MultiObjectMotionTracker:
    """High-FPS multi-object visual tracker for moving UI elements with identical peers.

    Automatically discovers visually similar sibling objects inside `watch_box`, runs a single
    precomputed-FFT 2x-pyramid NCC pass per frame (~1 ms in pure NumPy), solves optimal
    velocity-predicted Hungarian assignment, and coasts cleanly through brief occlusions/crossings.
    """

    def __init__(
        self,
        frame_or_jpeg: bytes | np.ndarray,
        x: float,
        y: float,
        *,
        watch_box: tuple[float, float, float, float] | None = None,
        roi_px: tuple[int, int, int, int] | None = None,
        radius: int | None = None,
        max_peers: int = 12,
        peer_threshold: float = 0.85,
        backend: str | None = None,
    ) -> None:
        eff_backend = backend or tracking_backend()
        if eff_backend not in ("cv2", "numpy"):
            raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
        self._backend = eff_backend
        gray = (
            frame_or_jpeg
            if isinstance(frame_or_jpeg, np.ndarray)
            else decode_jpeg_gray(frame_or_jpeg, backend=eff_backend)
        )
        h, w = gray.shape[:2]
        self._geometry = (h, w)

        r = int(radius) if radius is not None else max(12, min(18, int(round(min(h, w) * 0.038))))
        px = max(r, min(w - 1 - r, int(round(max(0.0, min(1000.0, float(x))) * (w - 1) / 1000.0))))
        py = max(r, min(h - 1 - r, int(round(max(0.0, min(1000.0, float(y))) * (h - 1) / 1000.0))))
        if r < 6 or py - r < 0 or px - r < 0 or py + r + 1 > h or px + r + 1 > w:
            raise ValueError("target too close to frame border for multi-object tracking")

        if roi_px is not None:
            rx0, ry0, rx1, ry1 = roi_px
        elif watch_box is not None:
            rx0 = int(round(max(0.0, min(1000.0, watch_box[0])) * (w - 1) / 1000.0))
            ry0 = int(round(max(0.0, min(1000.0, watch_box[1])) * (h - 1) / 1000.0))
            rx1 = int(round(max(0.0, min(1000.0, watch_box[2])) * (w - 1) / 1000.0))
            ry1 = int(round(max(0.0, min(1000.0, watch_box[3])) * (h - 1) / 1000.0))
        else:
            rx0, ry0, rx1, ry1 = 0, 0, w, h

        rx0 = max(0, min(rx0, px - r))
        ry0 = max(0, min(ry0, py - r))
        rx1 = min(w, max(rx1, px + r + 1))
        ry1 = min(h, max(ry1, py + r + 1))
        self._rx0, self._ry0, self._rx1, self._ry1 = rx0, ry0, rx1, ry1
        self._r = r
        self._tmpl = gray[py - r : py + r + 1, px - r : px + r + 1].copy()
        t_stat = self._tmpl.astype(np.float32)
        self._tmpl_mean = float(t_stat.mean())
        self._tmpl_std = float(t_stat.std())
        # With cv2 available, full-resolution (step=1) NCC runs in ~1.4 ms on a half-res ROI and
        # preserves vertical separation between crossing foreground/background objects.
        # On pure-NumPy fallback, retain 2x pyramid only when texture survives box downsampling.
        roughness = np.abs(np.diff(self._tmpl.astype(np.int16), axis=1)).mean()
        self._step = 1 if (self._backend == "cv2" or r < 10 or roughness >= 0.65 * self._tmpl.std()) else 2
        self._t2 = _downscale_area_u8(self._tmpl, self._step) if self._step > 1 else self._tmpl
        roi = gray[ry0:ry1, rx0:rx1]
        roi2 = _downscale_area_u8(roi, self._step) if self._step > 1 else roi

        self._t2_zero: np.ndarray | None = None
        self._t2_energy: float | None = None
        self._fft_shape: tuple[int, int] | None = None
        self._f_tmpl: np.ndarray | None = None
        if self._backend == "numpy":
            t_f32 = self._t2.astype(np.float32)
            self._t2_zero = t_f32 - np.float32(t_f32.mean())
            self._t2_energy = float(np.sum(self._t2_zero * self._t2_zero, dtype=np.float64))
            fh = _next_fft_len(roi2.shape[0] + self._t2.shape[0] - 1)
            fw = _next_fft_len(roi2.shape[1] + self._t2.shape[1] - 1)
            self._fft_shape = (fh, fw)
            self._f_tmpl = np.fft.rfft2(self._t2_zero[::-1, ::-1], s=(fh, fw))

        self._prev_roi = roi.copy()
        self._last_roi_motion = 0.0
        self._last_group_motion_px = 0.0
        self._max_group_disp = 0.0
        self._max_group_x_disp = 0.0
        self._matched_moving_frames = 0
        self._target_last_score = 1.0

        peaks = self._detect(gray, min_score=float(peer_threshold), max_peaks=max(2, int(max_peers) + 2), photo_strict=True)
        best_i = -1
        best_d = 1e9
        for i, (dx, dy, _sc) in enumerate(peaks):
            d = math.hypot(dx - px, dy - py)
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0 and best_d <= r * 1.5:
            t0 = peaks.pop(best_i)
            cx0, cy0 = t0[0], t0[1]
            peer_scores = [t0[2]]
        else:
            cx0, cy0 = float(px), float(py)
            peer_scores = [0.95]

        self._tracks: list[dict[str, float]] = [
            {"cx": cx0, "cy": cy0, "sx": cx0, "sy": cy0, "vx": 0.0, "vy": 0.0, "occ": 0.0, "score": peer_scores[0]}
        ]
        for dx, dy, sc in peaks:
            if len(self._tracks) >= max_peers:
                break
            if all(math.hypot(dx - tr["cx"], dy - tr["cy"]) >= r * 1.6 for tr in self._tracks):
                self._tracks.append(
                    {"cx": dx, "cy": dy, "sx": dx, "sy": dy, "vx": 0.0, "vy": 0.0, "occ": 0.0, "score": sc}
                )
                peer_scores.append(sc)
        # Adaptive detection threshold: rejects static border/background noise while keeping
        # 3D perspective-scaled (0.86x..1.14x) and partially occluded moving peers locked.
        self._detect_thresh = min(0.58, max(0.52, min(peer_scores) * 0.62))

    @property
    def track_count(self) -> int:
        return len(self._tracks)

    @property
    def detect_threshold(self) -> float:
        return self._detect_thresh

    @property
    def last_roi_motion(self) -> float:
        return self._last_roi_motion

    @property
    def last_group_motion_px(self) -> float:
        return self._last_group_motion_px

    @property
    def max_group_disp(self) -> float:
        return self._max_group_disp

    @property
    def max_group_x_disp(self) -> float:
        return self._max_group_x_disp

    @property
    def matched_moving_frames(self) -> int:
        return self._matched_moving_frames

    @property
    def target_last_score(self) -> float:
        return self._target_last_score

    @property
    def point_norm(self) -> tuple[float, float]:
        h, w = self._geometry
        tr = self._tracks[0]
        return (
            round(tr["cx"] * 1000.0 / max(1, w - 1), 2),
            round(tr["cy"] * 1000.0 / max(1, h - 1), 2),
        )

    def _detect(
        self,
        gray: np.ndarray,
        *,
        min_score: float,
        max_peaks: int = 16,
        photo_strict: bool | None = False,
    ) -> list[tuple[float, float, float]]:
        roi = gray[self._ry0 : self._ry1, self._rx0 : self._rx1]
        roi2 = _downscale_area_u8(roi, self._step) if self._step > 1 else roi
        if roi2.shape[0] < self._t2.shape[0] or roi2.shape[1] < self._t2.shape[1]:
            return []
        if self._backend == "cv2":
            scores = cv2.matchTemplate(roi2, self._t2, cv2.TM_CCOEFF_NORMED)
            # Vectorized C++ photometric mask rejects affine-invariant NCC false peaks (e.g. flat borders/shadows)
            # in ~0.4 ms before peak scanning, keeping the loop at 3..7 real peaks and 50+ FPS!
            if photo_strict is not None and self._tmpl_std >= 6.0:
                rf = roi2.astype(np.float32)
                th_k, tw_k = self._t2.shape
                # Anchor boxFilter at top-left (0, 0) via slice offset so it matches matchTemplate output exactly
                mu = cv2.boxFilter(rf, -1, (tw_k, th_k), normalize=True, borderType=cv2.BORDER_REPLICATE)
                mu2 = cv2.boxFilter(rf * rf, -1, (tw_k, th_k), normalize=True, borderType=cv2.BORDER_REPLICATE)
                oy, ox = th_k // 2, tw_k // 2
                sh_s, sw_s = scores.shape
                mu_v = mu[oy : oy + sh_s, ox : ox + sw_s]
                var_v = np.maximum(0.0, mu2[oy : oy + sh_s, ox : ox + sw_s] - mu_v * mu_v)
                std_v = np.sqrt(var_v)
                if self._step == 1:
                    lo_s, hi_s = (0.45, 1.25) if photo_strict else (0.40, 1.75)
                    dm_lim = max(24.0, 0.55 * self._tmpl_std) if photo_strict else max(34.0, 0.85 * self._tmpl_std)
                else:
                    lo_s, hi_s = (0.45, 1.35) if photo_strict else (0.38, 1.85)
                    dm_lim = max(28.0, 0.65 * self._tmpl_std) if photo_strict else max(38.0, 0.95 * self._tmpl_std)
                bad = ~((std_v >= lo_s * self._tmpl_std) & (std_v <= hi_s * self._tmpl_std) & (np.abs(mu_v - self._tmpl_mean) <= dm_lim))
                scores[bad] = -1.0
        else:
            scores = _ncc_2d_numpy(
                roi2,
                self._t2,
                t_zero=self._t2_zero,
                t_energy=self._t2_energy,
                f_tmpl=self._f_tmpl,
                fft_shape=self._fft_shape,
                min_score=min_score,
            )
        if scores.size == 0:
            return []
        sh, sw = scores.shape
        th2, tw2 = self._t2.shape
        if self._step == 1:
            nms_rx = max(6, int(round(self._r * 1.1)))
            nms_ry = max(3, int(round(self._r * 0.45)))
            sidelobe_rx = max(22.0, float(self._r) * 1.6)
            sidelobe_ry = max(8.0, float(self._r) * 0.65)
        else:
            nms_rx = max(4, int(round(self._r * 0.78)))
            nms_ry = nms_rx
            sidelobe_rx = max(24.0, float(self._r) * 2.2)
            sidelobe_ry = sidelobe_rx
        sc_work = scores.copy()
        out: list[tuple[float, float, float]] = []
        attempts = 0
        max_attempts = max_peaks if (self._backend == "cv2" and photo_strict is not None) else max(max_peaks * 3, 24)
        while len(out) < max_peaks and attempts < max_attempts:
            attempts += 1
            idx = int(np.argmax(sc_work))
            y2, x2 = divmod(idx, sw)
            val = float(sc_work[y2, x2])
            if val < min_score:
                break
            fx2, fy2 = float(x2), float(y2)
            if 0 < x2 < sw - 1:
                a, b, c = float(scores[y2, x2 - 1]), val, float(scores[y2, x2 + 1])
                den = a - 2.0 * b + c
                if den < -1e-6:
                    fx2 += max(-0.5, min(0.5, 0.5 * (a - c) / den))
            if 0 < y2 < sh - 1:
                a, b, c = float(scores[y2 - 1, x2]), val, float(scores[y2 + 1, x2])
                den = a - 2.0 * b + c
                if den < -1e-6:
                    fy2 += max(-0.5, min(0.5, 0.5 * (a - c) / den))
            cx = self._rx0 + (fx2 + tw2 * 0.5) * self._step
            cy = self._ry0 + (fy2 + th2 * 0.5) * self._step
            sc_work[
                max(0, y2 - nms_ry) : min(sh, y2 + nms_ry + 1),
                max(0, x2 - nms_rx) : min(sw, x2 + nms_rx + 1),
            ] = -1.0
            # Reject weaker template sidelobe peaks sitting near an already-accepted stronger peak
            if any(abs(cx - ox) < sidelobe_rx and abs(cy - oy) < sidelobe_ry and val < ov - 0.16 for ox, oy, ov in out):
                continue
            # NumPy fallback still filters photometrically per peak; cv2 already masked via boxFilter above
            if self._backend != "cv2" and photo_strict is not None and not self._photo_ok_gray(gray, cx, cy, strict=photo_strict):
                continue
            out.append((cx, cy, val))
        return out

    def _photo_ok_gray(self, gray: np.ndarray, cx_p: float, cy_p: float, *, strict: bool = False) -> bool:
        """Per-frame photometric consistency check rejecting flat border/shadow NCC false peaks."""
        if self._tmpl_std < 6.0:
            return True
        r = self._r
        qx, qy = int(round(cx_p)), int(round(cy_p))
        p = gray[qy - r : qy + r + 1, qx - r : qx + r + 1]
        if p.shape != self._tmpl.shape:
            return False
        pf = p.astype(np.float32)
        sr = float(pf.std()) / self._tmpl_std
        dm = abs(float(pf.mean()) - self._tmpl_mean)
        if strict:
            return 0.45 <= sr <= 1.25 and dm <= max(24.0, 0.55 * self._tmpl_std)
        return 0.40 <= sr <= 1.75 and dm <= max(34.0, 0.85 * self._tmpl_std)

    def update_gray(self, gray: np.ndarray) -> tuple[tuple[float, float], float, float]:
        """Track target & siblings into next grayscale frame. Returns ((nx, ny), target_moved_px, group_moved_px)."""
        if gray.shape[:2] != self._geometry:
            raise ValueError("frame geometry changed")
        roi = gray[self._ry0 : self._ry1, self._rx0 : self._rx1]
        self._last_roi_motion = float(np.mean(np.abs(roi.astype(np.int16) - self._prev_roi.astype(np.int16))))
        self._prev_roi = roi.copy()
        if self._last_roi_motion < 0.025:
            for tr in self._tracks:
                tr["vx"] *= 0.2
                tr["vy"] *= 0.2
            self._last_group_motion_px = 0.0
            return self.point_norm, 0.0, 0.0

        dets = self._detect(gray, min_score=self._detect_thresh, max_peaks=len(self._tracks) + 4, photo_strict=False)
        n_tr = len(self._tracks)
        n_dt = len(dets)
        merged = n_dt < n_tr
        max_mv = 0.0
        tgt_mv = 0.0
        if n_dt == 0:
            for tr in self._tracks:
                tr["occ"] += 1.0
                if tr["occ"] <= 8.0:
                    tr["cx"] = max(self._rx0 + self._r, min(self._rx1 - self._r, tr["cx"] + tr["vx"]))
                    tr["cy"] = max(self._ry0 + self._r, min(self._ry1 - self._r, tr["cy"] + tr["vy"]))
                    tr["vx"] *= 0.90
                    tr["vy"] *= 0.90
                else:
                    tr["vx"] *= 0.5
                    tr["vy"] *= 0.5
            self._last_group_motion_px = 0.0
            return self.point_norm, 0.0, 0.0

        big = 1e5
        cost = np.full((n_tr, n_dt), big, dtype=np.float64)
        for i, tr in enumerate(self._tracks):
            px = tr["cx"] + tr["vx"]
            py = tr["cy"] + tr["vy"]
            spd = math.hypot(tr["vx"], tr["vy"])
            # Tighter gate for stationary tracks prevents jumping onto passing occluders even when detections aren't merged
            if spd < 1.8 and tr["occ"] <= 10.0:
                gate = 12.0 if merged else 13.0
            else:
                gate = max(35.0, 2.5 * spd + 25.0)
            for j, (dx, dy, sc) in enumerate(dets):
                dp = math.hypot(dx - px, dy - py)
                if dp <= gate:
                    # Anisotropic arc distance: during horizontal crossings of elliptical/2.5D swaps,
                    # vertical separation (~18-24 px half-res) cleanly distinguishes front vs back arcs
                    # even when horizontal speed fluctuates or a frame drops.
                    if abs(tr["vx"]) > 2.5 and abs(tr["vy"]) < 6.0:
                        if tr["occ"] <= 8.0 and (
                            abs(dy - tr["cy"]) > 8.5
                            or abs(dy - py) > 8.5
                            or (dx - tr["cx"]) * tr["vx"] < -15.0
                        ):
                            continue
                        c = math.hypot(dx - px, 2.8 * (dy - py)) + (1.0 - sc) * 3.0
                        if abs(dy - tr["cy"]) > 11.0:
                            c += 95.0
                        if (dx - tr["cx"]) * tr["vx"] < -18.0:
                            c += 110.0
                    else:
                        c = dp + (1.0 - sc) * 3.0
                    # Guard against backward opposite-direction snaps while emerging from occlusion
                    if tr["occ"] >= 1.0 and abs(tr["vx"]) > 6.0 and (dx - tr["cx"]) * tr["vx"] < -40.0:
                        c += 90.0
                    cost[i, j] = c

        pairs = _hungarian_min_cost(cost)
        matched: set[int] = set()
        for i, j in pairs:
            if cost[i, j] >= big * 0.5:
                continue
            matched.add(i)
            tr = self._tracks[i]
            dx, dy, sc = dets[j]
            mvx = dx - tr["cx"]
            mvy = dy - tr["cy"]
            mv = math.hypot(mvx, mvy)
            if mv > max_mv:
                max_mv = mv
            if i == 0:
                tgt_mv = mv
                self._target_last_score = sc
            # Blend velocity more gently when re-acquiring after occlusion to avoid jump spikes
            alpha = 0.35 if tr["occ"] >= 1.0 else 0.68
            tr["vx"] = alpha * mvx + (1.0 - alpha) * tr["vx"]
            new_vy = alpha * mvy + (1.0 - alpha) * tr["vy"]
            tr["vy"] = max(-9.0, min(9.0, new_vy)) if tr["occ"] >= 1.0 else new_vy
            tr["cx"] = dx
            tr["cy"] = dy
            tr["occ"] = 0.0
            tr["score"] = sc
            disp = math.hypot(dx - tr["sx"], dy - tr["sy"])
            if disp > self._max_group_disp:
                self._max_group_disp = disp
            x_disp = abs(dx - tr["sx"])
            if x_disp > self._max_group_x_disp:
                self._max_group_x_disp = x_disp

        if max_mv >= 1.2 and matched:
            self._matched_moving_frames += 1

        for i, tr in enumerate(self._tracks):
            if i not in matched:
                tr["occ"] += 1.0
                spd = math.hypot(tr["vx"], tr["vy"])
                max_occ = 14.0 if merged else 10.0
                if spd < 1.5:
                    # Pin stationary occluded tracks at their resting position instead of drifting
                    if tr["occ"] <= max_occ:
                        tr["vx"] *= 0.5
                        tr["vy"] *= 0.5
                elif tr["occ"] <= max_occ:
                    tr["cx"] = max(self._rx0 + self._r, min(self._rx1 - self._r, tr["cx"] + tr["vx"]))
                    tr["cy"] = max(self._ry0 + self._r, min(self._ry1 - self._r, tr["cy"] + tr["vy"]))
                    decay = 0.99 if merged else 0.96
                    tr["vx"] *= decay
                    tr["vy"] *= decay
                else:
                    tr["vx"] *= 0.5
                    tr["vy"] *= 0.5
        self._last_group_motion_px = max_mv
        return self.point_norm, tgt_mv, max_mv

    def update(self, jpeg: bytes) -> tuple[tuple[float, float], float, float]:
        return self.update_gray(decode_jpeg_gray(jpeg, backend=self._backend))


def analyze_reveal_and_motion_burst(
    frames: list[np.ndarray],
    *,
    watch_box: tuple[float, float, float, float] | None = None,
    backend: str | None = None,
) -> tuple[MultiObjectMotionTracker, dict[str, Any]] | None:
    """Given a ring-buffer of grayscale frames ending in a motion burst, auto-latch the revealed object.

    General-purpose spatiotemporal detector:
    1. Rewinds to `k_onset` (the last quiet frame immediately before sustained motion began).
    2. Isolates the active moving band via multi-frame pixel-change persistence (immune to 1-frame HUD swaps).
    3. Walks backwards before `k_onset` to isolate the most recent transient reveal/highlight event
       (automatically excluding earlier countdowns, title fades, or prior-round animations).
    4. Anchors a `MultiObjectMotionTracker` at the revealed object's resting position on `k_onset`,
       replays `k_onset+1..end`, and rejects static fade/countdown false positives unless genuine
       matched object translation occurred.
    """
    n = len(frames)
    if n < 24:
        return None
    h, w = frames[-1].shape[:2]
    wb = watch_box if watch_box is not None else (0.0, 0.0, 1000.0, 1000.0)
    wx0 = max(0, min(w - 2, int(round(max(0.0, min(1000.0, wb[0])) * (w - 1) / 1000.0))))
    wy0 = max(0, min(h - 2, int(round(max(0.0, min(1000.0, wb[1])) * (h - 1) / 1000.0))))
    wx1 = max(wx0 + 2, min(w, int(round(max(0.0, min(1000.0, wb[2])) * (w - 1) / 1000.0))))
    wy1 = max(wy0 + 2, min(h, int(round(max(0.0, min(1000.0, wb[3])) * (h - 1) / 1000.0))))

    k_onset = max(0, n - 28)
    quiet_run = 0
    for i in range(n - 2, 0, -1):
        di = np.abs(frames[i][wy0:wy1, wx0:wx1].astype(np.int16) - frames[i - 1][wy0:wy1, wx0:wx1].astype(np.int16))
        if int(np.count_nonzero(di > 16)) < 90:
            quiet_run += 1
            if quiet_run >= 2:
                k_onset = i
                break
        else:
            quiet_run = 0

    onset_g = frames[k_onset]
    hit_cnt = np.zeros((wy1 - wy0, wx1 - wx0), dtype=np.int16)
    for i in range(k_onset + 1, n):
        di = np.abs(frames[i][wy0:wy1, wx0:wx1].astype(np.int16) - frames[i - 1][wy0:wy1, wx0:wx1].astype(np.int16))
        hit_cnt += di > 16
    ys_m, _xs_m = np.nonzero(hit_cnt >= 3)
    if ys_m.size < 50:
        ys_m, _xs_m = np.nonzero(hit_cnt >= 1)
    by0 = max(wy0, wy0 + int(ys_m.min()) - 28) if ys_m.size else wy0
    by1 = min(wy1, wy0 + int(ys_m.max()) + 28) if ys_m.size else wy1

    # Pad slightly upwards to capture vertical lift/flip reveal above the resting band
    rev_y0 = max(wy0, by0 - 52)
    rev_y1 = min(wy1, by1 + 12)

    rev_frames: list[tuple[int, int, np.ndarray]] = []
    in_event = False
    for i in range(k_onset - 1, max(-1, k_onset - 150), -1):
        diff_ev = np.abs(
            frames[i][rev_y0:rev_y1, wx0:wx1].astype(np.int16)
            - onset_g[rev_y0:rev_y1, wx0:wx1].astype(np.int16)
        )
        chg = int(np.count_nonzero(diff_ev > 20))
        if not in_event:
            if chg >= 160:
                in_event = True
                rev_frames.append((chg, i, diff_ev))
        else:
            if chg < 110:
                break
            rev_frames.append((chg, i, diff_ev))

    if not rev_frames:
        return None

    rev_frames.sort(key=lambda item: item[0], reverse=True)
    peak_diff = rev_frames[0][2]
    mask = peak_diff > 22
    col_sum = mask.sum(axis=0).astype(np.float64)
    k_win = max(12, min(36, (wx1 - wx0) // 16))
    ksum = np.convolve(col_sum, np.ones(k_win, dtype=np.float64), mode="same")
    best_x_rel = int(np.argmax(ksum))
    rx_est = float(wx0 + best_x_rel)

    row_med = np.median(onset_g[by0:by1, wx0:wx1], axis=1, keepdims=True)
    fg = np.abs(onset_g[by0:by1, wx0:wx1].astype(np.float32) - row_med)
    x_lo = max(0, best_x_rel - 20)
    x_hi = min(wx1 - wx0, best_x_rel + 21)
    row_prof = fg[:, x_lo:x_hi].mean(axis=1)
    ry_est = float(by0 + int(np.argmax(row_prof)))
    y_lo = max(0, int(ry_est - by0) - 20)
    y_hi = min(by1 - by0, int(ry_est - by0) + 21)
    sub = fg[y_lo:y_hi, x_lo:x_hi]
    if sub.size > 0:
        sub_w = np.maximum(0.0, sub - np.percentile(sub, 50))
        if float(sub_w.sum()) > 1e-3:
            yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
            ry_est = float(by0 + (yy * sub_w).sum() / sub_w.sum())
            rx_est = float(wx0 + (xx * sub_w).sum() / sub_w.sum())

    nx_est = rx_est * 1000.0 / max(1, w - 1)
    ny_est = ry_est * 1000.0 / max(1, h - 1)
    roi_px = (wx0, max(wy0, by0 - 32), wx1, min(wy1, by1 + 32))
    try:
        tracker = MultiObjectMotionTracker(onset_g, nx_est, ny_est, roi_px=roi_px, backend=backend)
    except ValueError:
        return None

    for i in range(k_onset + 1, n):
        tracker.update_gray(frames[i])

    # Reject non-translational title/countdown fades and pure vertical reveal/celebration lifts:
    # require genuine matched object displacement AND horizontal translation (for multi-object peers)!
    if tracker.max_group_disp < 12.0 or tracker.matched_moving_frames < 5:
        return None
    if tracker.track_count >= 2 and tracker.max_group_x_disp < 14.0:
        return None
    if tracker.track_count == 1 and (tracker.matched_moving_frames < 6 or tracker.target_last_score < 0.74):
        return None

    return tracker, {
        "peers": tracker.track_count,
        "detect_threshold": round(tracker.detect_threshold, 3),
        "start_point": [round(nx_est, 2), round(ny_est, 2)],
        "replay_frames": n - 1 - k_onset,
        "max_group_disp": round(tracker.max_group_disp, 1),
    }
