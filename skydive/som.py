"""Set-of-Mark (SoM) merger combining DOM, AT-SPI, OCR, and icon proposals with generation-bound IDs (Task 2)."""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]


@dataclass(frozen=True)
class SomElement:
    som_id: int
    observation_generation: int
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    center: tuple[int, int]
    role: str
    label: str
    source: str  # "dom" | "atspi" | "ocr" | "icon"
    stable_key: str = ""


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = float(aw * ah + bw * bh) - inter
    return inter / max(1.0, union)


class SetOfMarkIndex:
    """Generation-bound `#1..#N` target index with overlap suppression that preserves nested controls."""

    def __init__(self, *, observation_generation: int, elements: list[SomElement]) -> None:
        self.observation_generation = int(observation_generation)
        self._by_id: dict[int, SomElement] = {el.som_id: el for el in elements}
        self.elements: list[SomElement] = list(elements)

    def resolve(self, som_id: int, *, current_generation: int) -> tuple[SomElement | None, str]:
        if int(current_generation) != self.observation_generation:
            return None, f"stale_som_generation:{current_generation}_vs_{self.observation_generation}"
        el = self._by_id.get(int(som_id))
        if el is None:
            return None, f"unknown_som_id:{som_id}"
        return el, ""

    def render_overlay_jpeg(self, jpeg_bytes: bytes, *, quality: int = 82) -> bytes:
        """Render compact `#1..#N` SoM tags onto a copy of `jpeg_bytes` in memory."""
        if not jpeg_bytes or not self.elements or Image is None or ImageDraw is None:
            return jpeg_bytes
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = im.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        for el in self.elements:
            x, y, w, h = el.bbox
            draw.rectangle([x, y, x + w, y + h], outline=(62, 198, 184), width=2)
            tag = f"#{el.som_id}"
            tw = 8 + len(tag) * 7
            draw.rectangle([x, max(0, y - 16), x + tw, max(16, y)], fill=(10, 19, 23))
            draw.text((x + 3, max(0, y - 14)), tag, fill=(234, 241, 244))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=int(quality))
        return buf.getvalue()


def build_som_index(
    *,
    observation_generation: int,
    dom_elements: list[dict[str, Any]] = (),  # type: ignore[assignment]
    ax_nodes: list[Any] = (),  # type: ignore[assignment]
    ocr_boxes: list[dict[str, Any]] = (),  # type: ignore[assignment]
    icon_boxes: list[Any] = (),  # type: ignore[assignment]
    iou_threshold: float = 0.72,
) -> SetOfMarkIndex:
    """Merge DOM, AT-SPI, OCR, and icon proposals in priority order, deduplicating high-IoU duplicates while keeping nested controls."""
    raw_candidates: list[tuple[tuple[int, int, int, int], str, str, str, str]] = []

    for el in dom_elements or []:
        b = el.get("bounds") or el.get("rect")
        if isinstance(b, (list, tuple)) and len(b) == 4:
            box = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            if box[2] > 0 and box[3] > 0:
                raw_candidates.append((box, str(el.get("role") or el.get("tag") or "control"), str(el.get("name") or ""), "dom", str(el.get("id") or "")))

    for n in ax_nodes or []:
        b = getattr(n, "bounds", None)
        if isinstance(b, (list, tuple)) and len(b) == 4 and getattr(n, "bounds_valid", True):
            box = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            if box[2] > 0 and box[3] > 0:
                raw_candidates.append((box, str(getattr(n, "role", "control")), str(getattr(n, "name", "")), "atspi", str(getattr(n, "native_key", ""))))

    for ob in ocr_boxes or []:
        b = ob.get("bbox")
        if isinstance(b, (list, tuple)) and len(b) == 4:
            box = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            if box[2] > 0 and box[3] > 0:
                raw_candidates.append((box, "text", str(ob.get("text") or ""), "ocr", ""))

    for ic in icon_boxes or []:
        b = getattr(ic, "bbox", None) if not isinstance(ic, dict) else ic.get("bbox")
        if isinstance(b, (list, tuple)) and len(b) == 4:
            box = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            if box[2] > 0 and box[3] > 0:
                role = str(getattr(ic, "kind", "icon") if not isinstance(ic, dict) else ic.get("kind", "icon"))
                raw_candidates.append((box, role, "", "icon", ""))

    accepted: list[SomElement] = []
    next_id = 1
    for box, role, label, source, stable_key in raw_candidates:
        is_dup = False
        for prev in accepted:
            iou = _bbox_iou(box, prev.bbox)
            # Suppress near-identical boxes; preserve genuinely nested controls (low IoU because child area << parent area)
            if iou >= float(iou_threshold):
                is_dup = True
                break
        if is_dup:
            continue
        x, y, w, h = box
        accepted.append(
            SomElement(
                som_id=next_id,
                observation_generation=int(observation_generation),
                bbox=box,
                center=(x + w // 2, y + h // 2),
                role=role,
                label=label,
                source=source,
                stable_key=stable_key,
            )
        )
        next_id += 1

    return SetOfMarkIndex(observation_generation=observation_generation, elements=accepted)
