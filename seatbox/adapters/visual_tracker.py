"""Visual Template Tracker Adapter for ActionRouter.

Sits directly ahead of `visual_pointed` in the semantic-first fallback ladder:
  - Acquires a visual target ONCE via `VisionPointingAdapter` (or explicit `seed()`)
  - Caches a `TrackedTarget` keyed by `(seat_id, window_addr, description)`
  - Subsequent repeat clicks run sub-15 ms template tracking (`cv2` or pure-NumPy/PIL)
    with `planner_calls = 0`
  - Immediately invalidates on `needs_reacquire=True`, window swap, geometry/generation
    change, or duplicate distractor patches — emitting 0 clicks on uncertainty.
"""
from __future__ import annotations

from typing import Any

from ..router import ActionContext
from ..timing import monotonic_ms
from ..tracking import TrackedTarget, tracking_backend


class VisualTrackerAdapter:
    """ActionRouter adapter for zero-VLM repeat visual clicks with strict identity guards."""

    name: str = "visual_tracked"

    def __init__(
        self,
        *,
        pointing_adapter: Any = None,
        radius: int = 18,
        capture_scale: float = 0.5,
        capture_quality: int = 86,
        backend: str | None = None,
        auto_reacquire: bool = True,
    ) -> None:
        self.pointing_adapter = pointing_adapter
        self.radius = int(radius)
        self.capture_scale = float(capture_scale)
        self.capture_quality = int(capture_quality)
        self.backend = backend
        self.auto_reacquire = bool(auto_reacquire)
        self._cache: dict[tuple[str, str, str], TrackedTarget] = {}

    @staticmethod
    def _window_id(intent: dict[str, Any], ctx: ActionContext) -> str:
        win = intent.get("window") if isinstance(intent.get("window"), dict) else ctx.window
        if isinstance(win, dict) and win.get("address"):
            return str(win["address"])
        if ctx.runtime is not None and getattr(ctx.runtime.client, "hypr", None) is not None:
            hypr = ctx.runtime.client.hypr
            if getattr(hypr, "available", False):
                aw = hypr.active_window() or {}
                if aw.get("address"):
                    return str(aw["address"])
        return "default"

    @staticmethod
    def _target_desc(intent: dict[str, Any]) -> str:
        return str(intent.get("visual_target") or intent.get("description") or intent.get("target") or "").strip()

    def cache_key(self, seat_id: str, window_id: str, description: str) -> tuple[str, str, str]:
        return (seat_id or "host", window_id or "default", description.strip().lower())

    def seed(self, *, seat_id: str, window_id: str, description: str, frame: Any, point: tuple[float, float]) -> TrackedTarget:
        tracked = TrackedTarget(frame, point, radius=self.radius, window_id=window_id, backend=self.backend)
        self._cache[self.cache_key(seat_id, window_id, description)] = tracked
        return tracked

    def invalidate(self, *, seat_id: str | None = None, window_id: str | None = None, description: str | None = None) -> int:
        removed = 0
        for k in list(self._cache.keys()):
            if seat_id is not None and k[0] != seat_id:
                continue
            if window_id is not None and k[1] != window_id:
                continue
            if description is not None and k[2] != description.strip().lower():
                continue
            self._cache.pop(k, None)
            removed += 1
        return removed

    def supports(self, intent: dict[str, Any], ctx: ActionContext) -> bool:
        if tracking_backend() == "unavailable":
            return False
        kind = str(intent.get("type") or "").strip().lower()
        if kind not in ("activate", "click"):
            return False
        desc = self._target_desc(intent)
        if not desc or ctx.runtime is None:
            return False
        # Only intercept when explicitly a visual target or already tracked in cache
        win_id = self._window_id(intent, ctx)
        key = self.cache_key(ctx.seat_id, win_id, desc)
        return bool(intent.get("visual_target") or key in self._cache)

    async def _capture_tracking_frame(self, runtime: Any) -> Any:
        return await runtime.client.capture(
            runtime.fence.next_frame_id(),
            runtime.fence.generation,
            scale=self.capture_scale,
            quality=self.capture_quality,
            overlay_cursor=False,
        )

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        if ctx.runtime is None:
            return {"ok": False, "status": "unavailable", "error": "no_runtime", "planner_calls": 0, "image_bytes": 0}
        desc = self._target_desc(intent)
        if not desc:
            return {"ok": False, "status": "unsupported", "error": "no_visual_target", "planner_calls": 0, "image_bytes": 0}

        win_id = self._window_id(intent, ctx)
        key = self.cache_key(ctx.seat_id, win_id, desc)
        frame = await self._capture_tracking_frame(ctx.runtime)
        img_bytes = len(frame.jpeg_bytes)

        cached = self._cache.get(key)
        if cached is not None:
            t0 = monotonic_ms()
            proposal = cached.propose(frame, window_id=win_id)
            track_ms = round(monotonic_ms() - t0, 3)
            if proposal is not None:
                click_res = await ctx.runtime.executor.execute({
                    "type": "click",
                    "x": proposal["x"],
                    "y": proposal["y"],
                    "coord_space": "normalized",
                })
                if not click_res.get("ok"):
                    return {
                        "ok": False,
                        "status": str(click_res.get("status") or "failed"),
                        "error": str(click_res.get("error") or "tracked_click_failed"),
                        "planner_calls": 0,
                        "image_bytes": img_bytes,
                    }
                return {
                    "ok": True,
                    "status": "completed_unverified",
                    "evidence": {
                        "cache_hit": True,
                        "backend": cached.backend,
                        "track_ms": track_ms,
                        "point": [round(float(proposal["x"]), 2), round(float(proposal["y"]), 2)],
                        "window_id": win_id,
                    },
                    "planner_calls": 0,
                    "image_bytes": img_bytes,
                }
            # Track lost / invalidated -> clear stale cache immediately
            self._cache.pop(key, None)
            if not self.auto_reacquire or self.pointing_adapter is None:
                return {
                    "ok": False,
                    "status": "unsupported",
                    "error": "tracker_needs_reacquire",
                    "evidence": {"needs_reacquire": True, "track_ms": track_ms},
                    "planner_calls": 0,
                    "image_bytes": img_bytes,
                }

        # Cold acquisition (or auto-reacquire after invalidation) via VisionPointingAdapter
        if not self.auto_reacquire or self.pointing_adapter is None:
            return {
                "ok": False,
                "status": "unsupported",
                "error": "tracker_cold_no_auto_acquire",
                "planner_calls": 0,
                "image_bytes": img_bytes,
            }

        win = intent.get("window") if isinstance(intent.get("window"), dict) else ctx.window
        crop_arg = intent.get("crop_rect")
        crop_rect = tuple(int(v) for v in crop_arg) if isinstance(crop_arg, (list, tuple)) and len(crop_arg) == 4 else None
        loc = await self.pointing_adapter.locate(
            desc,
            runtime=ctx.runtime,
            window=win,
            crop_rect=crop_rect,
            corroborate=bool(intent.get("corroborate", False)),
            provider=intent.get("provider"),
            url=getattr(self.pointing_adapter, "url", None),
            model=intent.get("model"),
        )
        total_bytes = img_bytes + int(loc.get("image_bytes", 0))
        p_calls = int(loc.get("planner_calls", 0))
        if not loc.get("ok") or loc.get("status") != "found" or loc.get("point") is None:
            return {
                "ok": False,
                "status": str(loc.get("status") or "absent"),
                "error": str(loc.get("reason") or "tracker_acquire_failed"),
                "evidence": {"acquired": False, "match_count": loc.get("match_count", 0)},
                "planner_calls": p_calls,
                "image_bytes": total_bytes,
            }

        pt = (float(loc["point"][0]), float(loc["point"][1]))
        # Seed TrackedTarget from the same pre-click frame so subsequent repeat clicks use 0 VLM calls!
        seeded = False
        try:
            self.seed(seat_id=ctx.seat_id, window_id=win_id, description=desc, frame=frame, point=pt)
            seeded = True
        except ValueError:
            # Template clipped by edge or too flat -> still dispatch valid located click without caching
            seeded = False

        sx, sy = loc["screen_point"]
        click_res = await ctx.runtime.executor.execute({"type": "click", "x": sx, "y": sy, "coord_space": "screen"})
        if not click_res.get("ok"):
            return {
                "ok": False,
                "status": str(click_res.get("status") or "failed"),
                "error": str(click_res.get("error") or "acquired_click_failed"),
                "planner_calls": p_calls,
                "image_bytes": total_bytes,
            }

        return {
            "ok": True,
            "status": "completed_unverified",
            "evidence": {
                "cache_hit": False,
                "acquired": True,
                "seeded": seeded,
                "backend": self.backend or tracking_backend(),
                "point": [round(pt[0], 2), round(pt[1], 2)],
                "screen_point": [sx, sy],
                "window_id": win_id,
            },
            "planner_calls": p_calls,
            "image_bytes": total_bytes,
        }
