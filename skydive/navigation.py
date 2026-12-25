"""Dense UI, Virtualized Scrolling & Long-List Navigation Engine (T0037).

Provides:
  - `scroll_until`: bounded scroll loop (`max_steps`) with dual semantic-tree + frame-hash
    end-of-scroll detection (halts after 2 consecutive unchanged steps -> `status='absent'`).
  - `VirtualizedListMatcher`: deduplicates recycled DOM/AX rows by stable record ID or full
    row text, rejecting duplicates (`status='ambiguous'`) with 0 clicks.
  - `split_toolbar_tiles` / `locate_in_toolbar_tiles`: splits wide icon toolbars into crisp
    1:1 native tiles for `VisionPointingAdapter`, deduplicating overlapping seam hits.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

from .timing import monotonic_ms

MAX_ALLOWED_SCROLL_STEPS = 100


def _semantic_signature(items: list[dict[str, Any]] | list[Any]) -> str:
    h = hashlib.blake2b(digest_size=12)
    for item in items:
        if isinstance(item, dict):
            key = f"{item.get('id', '')}|{item.get('record_id', '')}|{item.get('name', '')}|{item.get('text', '')}"
        else:
            key = f"{getattr(item, 'native_key', '')}|{getattr(item, 'name', '')}|{getattr(item, 'value', '')}"
        h.update(key.encode("utf-8", errors="replace"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass
class VirtualizedListMatcher:
    """Deduplicates recycled virtualized-list rows by stable record ID or normalized row text."""

    seen_ids: set[str] = field(default_factory=set)
    seen_texts: set[str] = field(default_factory=set)
    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    @staticmethod
    def row_key(row: dict[str, Any]) -> tuple[str, str]:
        rid = str(row.get("record_id") or row.get("data_id") or row.get("id") or "").strip()
        txt = " ".join(str(row.get("text") or row.get("name") or "").split()).strip()
        return rid, txt

    def ingest_visible_rows(self, rows: list[dict[str, Any]]) -> int:
        """Ingest currently visible viewport rows, returning count of newly discovered unique rows."""
        added = 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            rid, txt = self.row_key(row)
            key = f"id:{rid}" if rid else f"txt:{txt.lower()}"
            if not rid and not txt:
                continue
            if rid:
                self.seen_ids.add(rid)
            if txt:
                self.seen_texts.add(txt)
            if key not in self.records:
                added += 1
            self.records[key] = dict(row)
        return added

    def find_in_visible(
        self,
        rows: list[dict[str, Any]],
        *,
        record_id: str | None = None,
        text: str | None = None,
        exact: bool = False,
    ) -> dict[str, Any]:
        """Locate a strictly unique matching row in the current visible viewport."""
        self.ingest_visible_rows(rows)
        matches: list[dict[str, Any]] = []
        want_id = str(record_id or "").strip()
        want_txt = " ".join(str(text or "").split()).strip().lower()

        seen_dedup: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            rid, rtxt = self.row_key(row)
            dkey = f"id:{rid}" if rid else f"txt:{rtxt.lower()}"
            if dkey in seen_dedup:
                continue
            hit = False
            if want_id and rid == want_id:
                hit = True
            elif want_txt:
                rl = rtxt.lower()
                hit = (rl == want_txt) if exact else (want_txt in rl)
            if hit:
                seen_dedup.add(dkey)
                matches.append(row)

        if not matches:
            return {"ok": False, "status": "absent", "match_count": 0, "row": None}
        if len(matches) > 1:
            return {"ok": False, "status": "ambiguous", "match_count": len(matches), "row": None}
        return {"ok": True, "status": "found", "match_count": 1, "row": matches[0]}


async def run_scroll_until(
    *,
    check_fn: Callable[[], Any],
    scroll_fn: Callable[[float, float], Any],
    signature_fn: Callable[[], Any],
    frame_hash_fn: Callable[[], Any] | None = None,
    direction: str = "down",
    step_dy: float = 5.0,
    max_steps: int = 20,
    stop_on_end: bool = True,
    settle_ms: float = 15.0,
) -> dict[str, Any]:
    """Bounded deterministic scroll-until-predicate with dual semantic + frame-hash end detection."""
    t0 = monotonic_ms()
    eff_max = max(1, min(MAX_ALLOWED_SCROLL_STEPS, int(max_steps)))
    dir_l = (direction or "down").strip().lower()
    mag = abs(float(step_dy or 5.0))
    dx, dy = {
        "down": (0.0, -mag),
        "up": (0.0, mag),
        "right": (mag, 0.0),
        "left": (-mag, 0.0),
    }.get(dir_l, (0.0, -mag))

    async def _call(fn: Callable[..., Any], *args: Any) -> Any:
        r = fn(*args)
        if inspect.isawaitable(r):
            return await r
        return r

    # Check before scrolling (0 scrolls needed if already visible!)
    if await _call(check_fn):
        return {
            "ok": True,
            "status": "verified",
            "steps": 0,
            "end_reached": False,
            "elapsed_ms": round(monotonic_ms() - t0, 2),
        }

    prev_sem = str(await _call(signature_fn))
    prev_fhash = str(await _call(frame_hash_fn)) if callable(frame_hash_fn) else ""
    unchanged_streak = 0

    for step in range(1, eff_max + 1):
        await _call(scroll_fn, dx, dy)
        if settle_ms > 0:
            await asyncio.sleep(settle_ms / 1000.0)

        if await _call(check_fn):
            return {
                "ok": True,
                "status": "verified",
                "steps": step,
                "end_reached": False,
                "elapsed_ms": round(monotonic_ms() - t0, 2),
            }

        cur_sem = str(await _call(signature_fn))
        cur_fhash = str(await _call(frame_hash_fn)) if callable(frame_hash_fn) else ""
        sem_same = cur_sem == prev_sem
        frame_same = (cur_fhash == prev_fhash) if callable(frame_hash_fn) else True

        if sem_same and frame_same:
            unchanged_streak += 1
        else:
            unchanged_streak = 0
        prev_sem = cur_sem
        prev_fhash = cur_fhash

        if stop_on_end and unchanged_streak >= 2:
            return {
                "ok": False,
                "status": "absent",
                "steps": step,
                "end_reached": True,
                "error": "scroll_end_reached_target_absent",
                "elapsed_ms": round(monotonic_ms() - t0, 2),
            }

    return {
        "ok": False,
        "status": "absent",
        "steps": eff_max,
        "end_reached": False,
        "error": f"scroll_max_steps_reached:{eff_max}",
        "elapsed_ms": round(monotonic_ms() - t0, 2),
    }


def split_toolbar_tiles(
    toolbar_rect: tuple[int, int, int, int],
    display_size: tuple[int, int],
    *,
    tile_w: int = 240,
    overlap_px: int = 32,
) -> list[tuple[int, int, int, int]]:
    """Split a wide dense toolbar rect into crisp overlapping 1:1 native tiles."""
    rx, ry, rw, rh = (int(v) for v in toolbar_rect)
    dw, dh = max(1, int(display_size[0])), max(1, int(display_size[1]))
    x0 = max(0, min(dw - 1, rx))
    y0 = max(0, min(dh - 1, ry))
    x_end = max(x0 + 1, min(dw, rx + rw))
    h = max(16, min(dh - y0, rh))
    total_w = x_end - x0

    tw = max(32, int(tile_w))
    ov = max(0, min(tw // 2, int(overlap_px)))
    if total_w <= tw:
        return [(x0, y0, total_w, h)]

    tiles: list[tuple[int, int, int, int]] = []
    step = max(16, tw - ov)
    cur = x0
    while cur < x_end:
        w = min(tw, x_end - cur)
        if w < 16 and tiles:
            break
        tiles.append((cur, y0, w, h))
        if cur + w >= x_end:
            break
        cur += step
    return tiles


async def locate_in_toolbar_tiles(
    description: str,
    toolbar_rect: tuple[int, int, int, int],
    display_size: tuple[int, int],
    *,
    pointing_adapter: Any,
    runtime: Any,
    tile_w: int = 240,
    overlap_px: int = 32,
    dedup_px: int = 12,
    provider: str | None = None,
) -> dict[str, Any]:
    """Run VisionPointingAdapter across crisp 1:1 toolbar tiles and deduplicate seam overlaps."""
    tiles = split_toolbar_tiles(toolbar_rect, display_size, tile_w=tile_w, overlap_px=overlap_px)
    hits: list[tuple[int, int, dict[str, Any]]] = []
    total_bytes = 0
    total_planner_calls = 0

    for tile in tiles:
        loc = await pointing_adapter.locate(
            description,
            runtime=runtime,
            crop_rect=tile,
            provider=provider,
        )
        total_bytes += int(loc.get("image_bytes", 0) or 0)
        total_planner_calls += int(loc.get("planner_calls", 0) or 0)
        st = str(loc.get("status") or "")
        if st == "ambiguous":
            return {
                "ok": False,
                "status": "ambiguous",
                "screen_point": None,
                "tiles_scanned": len(tiles),
                "match_count": int(loc.get("match_count", 2)),
                "image_bytes": total_bytes,
                "planner_calls": total_planner_calls,
                "reason": "ambiguous_in_toolbar_tile",
            }
        if loc.get("ok") and st == "found" and loc.get("screen_point") is not None:
            sx, sy = int(loc["screen_point"][0]), int(loc["screen_point"][1])
            # Deduplicate identical icon hit detected inside overlapping tile margins
            if not any(abs(sx - hx) <= dedup_px and abs(sy - hy) <= dedup_px for hx, hy, _ in hits):
                hits.append((sx, sy, loc))

    if not hits:
        return {
            "ok": False,
            "status": "absent",
            "screen_point": None,
            "tiles_scanned": len(tiles),
            "match_count": 0,
            "image_bytes": total_bytes,
            "planner_calls": total_planner_calls,
            "reason": f"toolbar_icon_absent:{description}",
        }
    if len(hits) > 1:
        return {
            "ok": False,
            "status": "ambiguous",
            "screen_point": None,
            "tiles_scanned": len(tiles),
            "match_count": len(hits),
            "image_bytes": total_bytes,
            "planner_calls": total_planner_calls,
            "reason": f"toolbar_icon_ambiguous:{description}:count={len(hits)}",
        }

    sx, sy, best = hits[0]
    return {
        "ok": True,
        "status": "found",
        "screen_point": [sx, sy],
        "point": best.get("point"),
        "tiles_scanned": len(tiles),
        "match_count": 1,
        "image_bytes": total_bytes,
        "planner_calls": total_planner_calls,
    }
