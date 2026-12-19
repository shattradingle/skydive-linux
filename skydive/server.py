"""Local HTTP + WebSocket Skydive-Linux control daemon (FastAPI/Uvicorn, 127.0.0.1 only)."""
from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from . import __version__
from .frame_stream import FrameRingBuffer
from .input_guard import UserInputConflict
from .runtime import build_runtime


class BatchRequest(BaseModel):
    actions: list[dict[str, Any]]
    coord_space: str = "normalized"
    snapshot_after: bool = False


class DaemonState:
    def __init__(self) -> None:
        self._rt = build_runtime()
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor
        self.ring = FrameRingBuffer(
            client=self.client,
            fence=self.fence,
            cursor_getter=lambda: (self.executor.cursor_x, self.executor.cursor_y),
            target_fps=15.0,
        )
        self.info: dict[str, Any] = {}


def create_app(enable_ring: bool = False) -> FastAPI:
    state = DaemonState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.info = await state.client.start()
        await state._rt.sync_cursor()
        if enable_ring:
            await state.ring.start()
        try:
            yield
        finally:
            await state.ring.stop()
            await state.executor.release_all()
            await state.client.close()

    app = FastAPI(title="skydive-linux", version=__version__, lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "wayland": state.info, "timing": state.timing.summary()}

    @app.get("/frame.jpg")
    async def get_frame(scale: float = 0.6667, quality: int = 75) -> Response:
        f = state.ring.latest() if enable_ring else None
        if f is None:
            f = await state.client.capture(
                frame_id=state.fence.next_frame_id(),
                generation=state.fence.generation,
                scale=scale,
                quality=quality,
                cursor_x=state.executor.cursor_x,
                cursor_y=state.executor.cursor_y,
                overlay_cursor=False,
            )
        return Response(
            content=f.jpeg_bytes,
            media_type="image/jpeg",
            headers={
                "X-Frame-Id": str(f.frame_id),
                "X-Frame-Gen": str(f.generation),
                "X-Frame-Hash": f.frame_hash,
                "X-Cap-Ms": f"{f.cap_ms:.2f}",
                "X-Enc-Ms": f"{f.enc_ms:.2f}",
            },
        )

    @app.get("/ax")
    async def get_ax(app_name: str | None = None, disable_diff: bool = False) -> dict[str, Any]:
        return state.ax.snapshot_atspi(app_filter=app_name, disable_diff=disable_diff)

    @app.post("/batch")
    async def run_batch(req: BatchRequest) -> dict[str, Any]:
        results = []
        interrupted: str | None = None
        for act in req.actions:
            try:
                results.append(await state.executor.execute(act, coord_space=req.coord_space))
            except UserInputConflict as exc:
                interrupted = str(exc)
                results.append({"ok": False, "interrupted": True, "error": interrupted})
                break
        out: dict[str, Any] = {"ok": interrupted is None, "results": results}
        if interrupted:
            out["interrupted"] = True
            out["reason"] = interrupted
        if req.snapshot_after:
            f = await state.client.capture(
                frame_id=state.fence.next_frame_id(),
                generation=state.fence.generation,
                scale=0.6667,
                quality=75,
                cursor_x=state.executor.cursor_x,
                cursor_y=state.executor.cursor_y,
                overlay_cursor=False,
            )
            out["frame"] = {
                "frame_id": f.frame_id,
                "hash": f.frame_hash,
                "jpeg_b64": base64.b64encode(f.jpeg_bytes).decode("ascii"),
            }
        return out

    @app.websocket("/ws")
    async def ws_control(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError as exc:
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "error", "error": f"invalid_json: {exc}"})
                    continue
                op = msg.get("op", "action")
                if op == "snapshot":
                    f = await state.client.capture(
                        frame_id=state.fence.next_frame_id(),
                        generation=state.fence.generation,
                        scale=float(msg.get("scale", 0.6667)),
                        quality=int(msg.get("quality", 75)),
                        cursor_x=state.executor.cursor_x,
                        cursor_y=state.executor.cursor_y,
                        overlay_cursor=False,
                    )
                    await ws.send_json({
                        "envelope": "skydive_v1_event",
                        "op": "frame",
                        "frame_id": f.frame_id,
                        "gen": f.generation,
                        "input_video_capture_ntp_ms": f.capture_epoch_ms,
                        "hash": f.frame_hash,
                        "cap_ms": f.cap_ms,
                        "enc_ms": f.enc_ms,
                        "jpeg_b64": base64.b64encode(f.jpeg_bytes).decode("ascii"),
                    })
                elif op == "action":
                    try:
                        res = await state.executor.execute(msg.get("command") or {})
                    except UserInputConflict as exc:
                        res = {"ok": False, "interrupted": True, "error": str(exc)}
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "computer.command.results", "result": res})
                elif op == "timing":
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "telemetry.frame", "timing": state.timing.summary()})
        except WebSocketDisconnect:
            pass

    return app
