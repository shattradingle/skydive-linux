"""Pinned visual episodic memory bank for cross-turn visual crop recall.

Stores normalized screen crops (from ungridded, privacy-masked captures) as compact
aspect-preserving 180x180 RGB thumbnails with FIFO eviction and renders labeled
multi-column contact-sheet JPEGs for planner recall across view/tab transitions.
"""
from __future__ import annotations
import logging

import io
import math
import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .timing import monotonic_ms

_log = logging.getLogger(__name__)

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]


@dataclass
class VisualMemoryItem:
    """Single pinned visual crop stored in VisualMemoryBank."""

    key: str
    jpeg_bytes: bytes
    note: str = ""
    box_norm: tuple[float, float, float, float] = (0.0, 0.0, 1000.0, 1000.0)
    mono_ms: float = 0.0


def _parse_box_norm(box_norm: Any) -> tuple[float, float, float, float] | None:
    """Validate, order, and clamp a normalized [x1, y1, x2, y2] box in 0..1000."""
    if not isinstance(box_norm, (list, tuple)) or len(box_norm) != 4:
        return None
    vals: list[float] = []
    for v in box_norm:
        if isinstance(v, bool) or v is None:
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv):
            return None
        vals.append(fv)
    x1, x2 = (vals[0], vals[2]) if vals[0] <= vals[2] else (vals[2], vals[0])
    y1, y2 = (vals[1], vals[3]) if vals[1] <= vals[3] else (vals[3], vals[1])
    x1 = max(0.0, min(1000.0, x1))
    x2 = max(0.0, min(1000.0, x2))
    y1 = max(0.0, min(1000.0, y1))
    y2 = max(0.0, min(1000.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _sanitize_text(text: str, max_chars: int) -> str:
    """Collapse whitespace, strip ASCII control chars (\\x00-\\x1f, \\x7f), and truncate."""
    cleaned = _CTRL_RE.sub("", " ".join(text.split()))
    return " ".join(cleaned.split())[:max_chars].strip()


def normalize_key(key: Any) -> str:
    """Normalize a visual memory key: strip ASCII control chars, collapse whitespace, cap at 64 chars."""
    if not isinstance(key, str):
        return ""
    return _sanitize_text(key, 64)


def _truncate_label(text: str, max_chars: int) -> str:
    cleaned = _CTRL_RE.sub("", " ".join(str(text or "").split()))
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 3)] + "..."


def _draw_text_safe(
    draw: Any,
    xy: tuple[int, int],
    text: str,
    fill: tuple[int, int, int],
) -> None:
    try:
        draw.text(xy, text, fill=fill)
    except UnicodeEncodeError:
        safe = text.encode("latin-1", "replace").decode("latin-1")
        draw.text(xy, safe, fill=fill)


class VisualMemoryBank:
    """Bounded FIFO visual episodic memory bank with labeled contact-sheet recall."""

    def __init__(self, max_items: int = 12, *, thumb_size: int = 180) -> None:
        self.max_items = max(0, int(max_items))
        self.thumb_size = max(32, min(512, int(thumb_size)))
        self._items: OrderedDict[str, VisualMemoryItem] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def keys(self) -> list[str]:
        """Return pinned keys in oldest-to-newest order."""
        return list(self._items.keys())

    def list_items(self) -> list[VisualMemoryItem]:
        """Return pinned VisualMemoryItem objects in oldest-to-newest order."""
        return list(self._items.values())

    def get(self, key: str) -> VisualMemoryItem | None:
        """Fetch a single pinned item by key."""
        ks = normalize_key(key)
        if not ks:
            return None
        return self._items.get(ks)

    def delete(self, key: str) -> bool:
        """Remove a pinned item if present; returns True if deleted."""
        ks = normalize_key(key)
        if not ks:
            return False
        return self._items.pop(ks, None) is not None

    def clear(self) -> None:
        """Remove all pinned items."""
        self._items.clear()

    def pin_crop(
        self,
        key: str,
        jpeg: bytes,
        box_norm: Sequence[float],
        note: str = "",
    ) -> VisualMemoryItem | None:
        """Crop a normalized [x1, y1, x2, y2] box (0..1000) from `jpeg` and pin its thumbnail.

        Returns the stored VisualMemoryItem, or None if the key, box, or JPEG is invalid.
        """
        if self.max_items <= 0 or Image is None:
            return None
        ks = normalize_key(key)
        if not ks:
            return None
        if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
            return None
        box = _parse_box_norm(box_norm)
        if box is None:
            return None

        try:
            with Image.open(io.BytesIO(jpeg)) as im:
                rgb = im.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                return None
            x1, y1, x2, y2 = box
            px1 = max(0, min(w - 1, int(math.floor(x1 * w / 1000.0))))
            py1 = max(0, min(h - 1, int(math.floor(y1 * h / 1000.0))))
            px2 = max(0, min(w, int(math.ceil(x2 * w / 1000.0))))
            py2 = max(0, min(h, int(math.ceil(y2 * h / 1000.0))))
            if px2 <= px1 or py2 <= py1:
                return None

            crop = rgb.crop((px1, py1, px2, py2))
            cw, ch = crop.size
            if cw <= 0 or ch <= 0:
                return None

            scale = min(self.thumb_size / float(cw), self.thumb_size / float(ch))
            nw = max(1, min(self.thumb_size, int(round(cw * scale))))
            nh = max(1, min(self.thumb_size, int(round(ch * scale))))
            resampling = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.BICUBIC
            resized = crop.resize((nw, nh), resampling)

            canvas = Image.new("RGB", (self.thumb_size, self.thumb_size), (16, 20, 26))
            ox = (self.thumb_size - nw) // 2
            oy = (self.thumb_size - nh) // 2
            canvas.paste(resized, (ox, oy))

            buf = io.BytesIO()
            canvas.save(buf, format="JPEG", quality=85)
            thumb_jpeg = buf.getvalue()
        except Exception as exc:
            _log.debug("ignored fallback error in visual_memory:%d: %s", 195, exc)
            return None

        clean_note = _sanitize_text(str(note or ""), 120)
        item = VisualMemoryItem(
            key=ks,
            jpeg_bytes=thumb_jpeg,
            note=clean_note,
            box_norm=box,
            mono_ms=monotonic_ms(),
        )
        if ks in self._items:
            self._items[ks] = item
            self._items.move_to_end(ks)
        else:
            self._items[ks] = item
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return item

    def select_items(self, keys: Sequence[str] | None = None) -> list[VisualMemoryItem]:
        """Select all items (when keys is None) or matching items in requested order."""
        if self.max_items <= 0:
            return []
        if keys is None:
            return list(self._items.values())
        seen: set[str] = set()
        selected: list[VisualMemoryItem] = []
        for k in keys:
            ks = normalize_key(k)
            if not ks or ks in seen:
                continue
            item = self._items.get(ks)
            if item is not None:
                seen.add(ks)
                selected.append(item)
        return selected

    def describe_items(self, keys: Sequence[str] | None = None) -> str:
        """Return a compact text listing of pinned visual crops and notes."""
        items = self.select_items(keys)
        if not items:
            return ""
        lines: list[str] = []
        for it in items:
            if it.note:
                lines.append(f"- [{it.key}]: {it.note}")
            else:
                lines.append(f"- [{it.key}]")
        return "\n".join(lines)

    def compose_recall_sheet(
        self,
        keys: Sequence[str] | None = None,
        *,
        max_cols: int = 4,
    ) -> bytes:
        """Render a labeled multi-column contact-sheet JPEG for pinned crops (or b"" if empty)."""
        if self.max_items <= 0 or Image is None:
            return b""
        selected = self.select_items(keys)
        if not selected:
            return b""

        header_h = 34
        cell_w = self.thumb_size
        cell_h = header_h + self.thumb_size
        max_chars = max(10, (cell_w - 12) // 6)
        tiles: list[Any] = []

        for item in selected:
            try:
                with Image.open(io.BytesIO(item.jpeg_bytes)) as im:
                    thumb = im.convert("RGB")
                if thumb.size != (self.thumb_size, self.thumb_size):
                    thumb = thumb.resize((self.thumb_size, self.thumb_size), Image.Resampling.BILINEAR)
            except Exception as exc:
                _log.debug("ignored fallback error in visual_memory:%d: %s", 271, exc)
                continue
            tile = Image.new("RGB", (cell_w, cell_h), (14, 18, 24))
            tile.paste(thumb, (0, header_h))
            if ImageDraw is not None:
                draw = ImageDraw.Draw(tile)
                draw.rectangle([(0, 0), (cell_w - 1, header_h - 1)], fill=(12, 22, 32))
                draw.line([(0, header_h - 1), (cell_w - 1, header_h - 1)], fill=(0, 180, 210), width=1)
                key_lbl = f"[{_truncate_label(item.key, max(8, max_chars - 2))}]"
                _draw_text_safe(draw, (6, 4), key_lbl, fill=(0, 245, 255))
                if item.note:
                    note_lbl = _truncate_label(item.note, max_chars)
                    _draw_text_safe(draw, (6, 18), note_lbl, fill=(230, 238, 246))
            tiles.append(tile)

        if not tiles:
            return b""

        n = len(tiles)
        col_cap = max(1, int(max_cols))
        if n == 1:
            cols = 1
        elif n in (2, 3):
            cols = min(col_cap, n)
        elif n == 4:
            cols = min(col_cap, 2)
        elif n in (5, 6):
            cols = min(col_cap, 3)
        else:
            cols = min(col_cap, 4)
        rows = (n + cols - 1) // cols

        gap = 4
        total_w = cols * cell_w + gap * (cols - 1)
        total_h = rows * cell_h + gap * (rows - 1)
        canvas = Image.new("RGB", (total_w, total_h), (0, 180, 210))
        blank_tile = Image.new("RGB", (cell_w, cell_h), (14, 18, 24))

        for idx in range(rows * cols):
            r, c = divmod(idx, cols)
            x = c * (cell_w + gap)
            y = r * (cell_h + gap)
            canvas.paste(tiles[idx] if idx < n else blank_tile, (x, y))

        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=84)
        return buf.getvalue()
