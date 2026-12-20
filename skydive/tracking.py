"""Optional generic UI target tracking using OpenCV template matching."""

from __future__ import annotations

import cv2
import numpy as np


class TargetTemplate:
    """Track a small visual target across same-sized JPEG frames.

    Coordinates use a 0..1000 normalized canvas. ``radius`` controls the
    template crop around the supplied center.
    """

    def __init__(self, jpeg: bytes, x: float, y: float, radius: int = 36):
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
        gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        if float(gray.std()) < 4.0:
            raise ValueError("template is too flat")
        self._template = template
        self._gray = gray
        # Keep full resolution for fine texture that disappears at quarter scale.
        self._step = 1
        self._search = gray
        if radius >= 16:
            small = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
            if small.std() >= .75 * gray.std():
                self._search = small
                self._step = 4

    @staticmethod
    def _decode(jpeg: bytes) -> np.ndarray:
        if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
            raise ValueError("frame must be JPEG bytes")
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ValueError("invalid JPEG frame")
        return frame

    def find(self, jpeg: bytes) -> tuple[float, float] | None:
        frame = self._decode(jpeg)
        if frame.shape[:2] != self._geometry:
            raise ValueError("frame geometry changed")
        th, tw = self._gray.shape
        step = self._step
        small = frame if step == 1 else cv2.resize(
            frame, None, fx=1/step, fy=1/step, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(gray, self._search, cv2.TM_CCOEFF_NORMED)
        match = None
        # Bound work on repetitive backgrounds. Reject unresolved candidates.
        for _ in range(16):
            _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            if peak < .70:
                return match
            dx, dy = max(1, tw // (4 * step)), max(1, th // (4 * step))
            scores[max(0, y-dy):y+dy+1, max(0, x-dx):x+dx+1] = -1
            left, top = max(0, x*step-step), max(0, y*step-step)
            region = frame[top:y*step+th+step, left:x*step+tw+step]
            if region.shape[0] < th or region.shape[1] < tw:
                continue
            refined = cv2.matchTemplate(region, self._template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (rx, ry) = cv2.minMaxLoc(refined)
            if score < .86:
                continue
            crop = region[ry:ry+th, rx:rx+tw]
            if cv2.norm(crop, self._template, cv2.NORM_L1) > 22 * crop.size:
                continue
            if match is not None:
                return None
            cx, cy = left + rx + tw // 2, top + ry + th // 2
            match = cx * 1000 / (frame.shape[1]-1), cy * 1000 / (frame.shape[0]-1)
        return None


class TrackedTarget:
    """One model selection followed by fresh, single-use visual click proposals."""

    def __init__(self, frame, point, radius=16, *, window_id: str | None = None):
        self.point = point
        self._template = TargetTemplate(frame.jpeg_bytes, *point, radius=radius)
        self._generation = frame.generation
        self._geometry = frame.src_width, frame.src_height
        self._output_scale = getattr(frame, "output_scale", 1)
        self._output_transform = getattr(frame, "output_transform", 0)
        self._window_id = window_id
        self._last_id = frame.frame_id
        self._last_hash = None
        self.needs_reacquire: bool = False

    @classmethod
    async def acquire(cls, frame, description, radius=16, *, window_id: str | None = None):
        from .pointing import locate_target
        point = await locate_target(frame.jpeg_bytes, description)
        return cls(frame, point, radius, window_id=window_id)

    @staticmethod
    async def capture(agent):
        """Omit both cursors so the pointer cannot obscure the target.

        Use 0.5x (640x360 on 1280x720) so capture hits the exact 2:1 SWAR box
        filter and avoids the ~30px centering drift measured at 480x270.
        """
        return await agent.client.capture(agent.fence.next_frame_id(), agent.fence.generation,
                                          scale=.5, quality=86, overlay_cursor=False)

    def propose(self, frame, *, window_id: str | None = None):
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
        point = self._template.find(frame.jpeg_bytes)
        if point is None:
            self.needs_reacquire = True
            return None
        self.needs_reacquire = False
        self._last_hash = frame.frame_hash
        return dict(type="click", x=point[0], y=point[1])
