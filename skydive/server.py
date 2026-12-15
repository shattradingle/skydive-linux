"""Local HTTP + WebSocket Skydive-Linux control daemon (FastAPI/Uvicorn, 127.0.0.1 only)."""
from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from .ax_tree import AXTreeDiffer
from .executor import DesktopExecutor, ExecutorSettings
from .frame_stream import FrameRingBuffer
from .input_guard import ClickPacing, InputGuard
from .native_client import NativeWaylandClient
from .timing import AVASTiming, FrameSubmissionFence
from .vfs import TaskVFS


class BatchRequest(BaseModel):
    actions: list[dict[str, Any]]
    coord_space: str = "normalized"
    snapshot_after: bool = False


class DaemonState:
    def __init__(self) -> None:
        self.client = NativeWaylandClient()
        self.timing = AVASTiming()
        self.fence = FrameSubmissionFence()
        self.guard = InputGuard()
        self.ax = AXTreeDiffer()
        self.vfs = TaskVFS()
        self.executor = DesktopExecutor(
            client=self.client,
            timing=self.timing,
            fence=self.fence,
            guard=self.guard,
            pacing=ClickPacing(),
            ax=self.ax,
            vfs=self.vfs,
            settings=ExecutorSettings(),
        )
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
        if enable_ring:
            await state.ring.start()
        try:
            yield
        finally:
            await state.ring.stop()
            await state.executor.release_all()
            await state.client.close()

    app = FastAPI(title="skydive-linux", version="0.1.0", lifespan=lifespan)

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
        state.executor.settings.coord_space = req.coord_space
        results = []
        for act in req.actions:
            results.append(await state.executor.execute(act))
        out: dict[str, Any] = {"ok": True, "results": results}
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
                msg = json.loads(raw)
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
                    res = await state.executor.execute(msg.get("command") or {})
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "computer.command.results", "result": res})
                elif op == "timing":
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "telemetry.frame", "timing": state.timing.summary()})
        except WebSocketDisconnect:
            pass

    return app
