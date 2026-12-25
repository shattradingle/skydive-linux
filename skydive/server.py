"""Local HTTP + WebSocket Skydive-Linux control daemon (FastAPI/Uvicorn, 127.0.0.1 only)."""
from __future__ import annotations

import base64
import hmac
import json
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from . import __version__
from .contracts import make_batch_result
from .frame_stream import FrameRingBuffer
from .hub import SwarmSeatHub
from .input_guard import UserInputConflict
from .policy import SecurityPolicy, is_allowed_ws_origin
from .runtime import build_runtime
from .seat import SeatConfig
from .vfs import TaskVFS


class BatchRequest(BaseModel):
    actions: list[dict[str, Any]]
    coord_space: str = "normalized"
    snapshot_after: bool = False
    observation_id: str | None = None


class ResumeRequest(BaseModel):
    observation_id: str


class BatonPauseRequest(BaseModel):
    reason: str
    note: str = ""


class SeatCreateRequest(BaseModel):
    owner_id: str = "http_client"
    seat_id: str | None = None
    width: int = 1280
    height: int = 720
    scale: float = 1.0
    transform: str = "normal"
    enable_atspi: bool = True
    wait_timeout_s: float = 0.0


class DaemonState:
    def __init__(self, policy: SecurityPolicy | None = None, hub: SwarmSeatHub | None = None) -> None:
        self._rt = build_runtime(policy=policy)
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor
        self.hub = hub or SwarmSeatHub()
        self.ring = FrameRingBuffer(
            client=self.client,
            fence=self.fence,
            cursor_getter=lambda: (self.executor.cursor_x, self.executor.cursor_y),
            target_fps=15.0,
        )
        self.info: dict[str, Any] = {}


def create_app(
    enable_ring: bool = False,
    auth_token: str | None = None,
    policy: SecurityPolicy | None = None,
    hub: SwarmSeatHub | None = None,
) -> FastAPI:
    state = DaemonState(policy=policy, hub=hub)

    def _check_http_auth(request: Request) -> None:
        if not auth_token:
            return
        hdr = request.headers.get("authorization", "")
        if not hdr.startswith("Bearer ") or not hmac.compare_digest(hdr[7:], auth_token):
            state.executor.policy.record_audit_event(
                "http_auth_failed",
                {"path": str(request.url.path), "authorization": hdr},
            )
            raise HTTPException(status_code=401, detail="unauthorized")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state._rt.acquire_owner(f"http-{os.getpid()}-{id(_app)}")
        try:
            state.info = await state.client.start()
            await state._rt.sync_cursor()
            if enable_ring:
                await state.ring.start()
            await state.hub.start_reaper()
            yield
        finally:
            await state.hub.close_all()
            await state.ring.stop()
            await state.executor.release_all()
            try:
                await state.client.close()
            finally:
                state._rt.release_owner()

    app = FastAPI(title="skydive-linux", version=__version__, lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        return {"ok": True, "wayland": state.info, "timing": state.timing.summary()}

    @app.get("/frame.jpg")
    async def get_frame(request: Request, scale: float = 0.6667, quality: int = 75, max_age_ms: float = 250.0) -> Response:
        _check_http_auth(request)
        f = (
            state.ring.latest(scale=scale, quality=quality, max_age_ms=max_age_ms, generation=state.fence.generation)
            if enable_ring
            else None
        )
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
            state.timing.record("captureNative", f.cap_ms)
            state.timing.record("encodeTurboJPEG", f.enc_ms)
        win = state.client.hypr.active_window() if state.client.hypr.available else None
        obs = state._rt.observations.record(f, window=win, ax_revision=getattr(state.ax, "revision", 0))
        return Response(
            content=f.jpeg_bytes,
            media_type="image/jpeg",
            headers={
                "X-Observation-Id": obs.observation_id,
                "X-Frame-Id": str(f.frame_id),
                "X-Frame-Gen": str(f.generation),
                "X-Frame-Hash": f.frame_hash,
                "X-Cap-Ms": f"{f.cap_ms:.2f}",
                "X-Enc-Ms": f"{f.enc_ms:.2f}",
            },
        )

    @app.get("/ax")
    async def get_ax(request: Request, app_name: str | None = None, disable_diff: bool = False) -> dict[str, Any]:
        _check_http_auth(request)
        return state.ax.snapshot_atspi(app_filter=app_name, disable_diff=disable_diff)

    @app.post("/resume")
    async def resume(req: ResumeRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        async with state._rt.owner._async_lock:
            return state._rt.resume_after_takeover(req.observation_id)

    @app.get("/baton/status")
    async def baton_status(request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        assert state._rt.baton is not None
        return {"ok": True, **state._rt.baton.status()}

    @app.post("/baton/pause")
    async def baton_pause(req: BatonPauseRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        async with state._rt.owner._async_lock:
            assert state._rt.baton is not None
            return await state._rt.baton.request_human(req.reason, req.note)

    @app.post("/baton/resume")
    async def baton_resume(req: ResumeRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        async with state._rt.owner._async_lock:
            assert state._rt.baton is not None
            return state._rt.baton.resume_agent(req.observation_id)

    @app.post("/seats")
    async def hub_create_seat(req: SeatCreateRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        cfg = SeatConfig(
            seat_id=req.seat_id,
            width=req.width,
            height=req.height,
            scale=req.scale,
            transform=req.transform,
            enable_atspi=req.enable_atspi,
        )
        res = await state.hub.acquire_seat(req.owner_id, config=cfg, wait_timeout_s=req.wait_timeout_s)
        return {k: v for k, v in res.items() if k != "handle"}

    @app.get("/seats")
    async def hub_list_seats(request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        return await state.hub.list_seats()

    @app.delete("/seats/{seat_id}")
    async def hub_delete_seat(seat_id: str, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        return await state.hub.release_seat(seat_id)

    @app.post("/batch")
    async def run_batch(req: BatchRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        async with state._rt.owner._async_lock:
            assert state._rt.baton is not None
            b_ok, b_err = state._rt.baton.check_agent_allowed()
            if not b_ok:
                return make_batch_result(
                    ok=False,
                    status="blocked",
                    results=[],
                    total_actions=len(req.actions),
                    failed_step=0,
                    completed_prefix=0,
                    error=b_err,
                    reason="human_baton_hold",
                )
            if req.observation_id:
                obs_ok, obs_err = state._rt.validate_observation(req.observation_id)
                if not obs_ok:
                    return make_batch_result(
                        ok=False,
                        status="blocked",
                        results=[],
                        total_actions=len(req.actions),
                        failed_step=0,
                        completed_prefix=0,
                        error=obs_err,
                    )
            out = await state.executor.execute_batch(req.actions, coord_space=req.coord_space)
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
                win = state.client.hypr.active_window() if state.client.hypr.available else None
                obs = state._rt.observations.record(f, window=win, ax_revision=getattr(state.ax, "revision", 0))
                out["frame"] = {
                    "observation_id": obs.observation_id,
                    "frame_id": f.frame_id,
                    "generation": f.generation,
                    "hash": f.frame_hash,
                    "jpeg_b64": base64.b64encode(f.jpeg_bytes).decode("ascii"),
                }
            return out

    @app.websocket("/ws")
    async def ws_control(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        if not is_allowed_ws_origin(origin):
            state.executor.policy.record_audit_event("ws_origin_denied", {"origin": origin or ""})
            await ws.close(code=4403, reason="disallowed_origin")
            return
        if auth_token:
            hdr = ws.headers.get("authorization", "")
            if not hdr.startswith("Bearer ") or not hmac.compare_digest(hdr[7:], auth_token):
                state.executor.policy.record_audit_event("ws_auth_failed", {"authorization": hdr})
                await ws.close(code=4401, reason="unauthorized")
                return
        await ws.accept()
        session_vfs = TaskVFS()
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    def _reject_const(tok: str) -> Any:
                        raise ValueError(f"non_standard_json_constant:{tok}")

                    msg = json.loads(raw, parse_constant=_reject_const)
                except (json.JSONDecodeError, ValueError) as exc:
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "error", "error": f"invalid_json: {exc}"})
                    continue
                if not isinstance(msg, dict):
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "error", "error": "invalid_payload_type"})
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
                    win = state.client.hypr.active_window() if state.client.hypr.available else None
                    obs = state._rt.observations.record(f, window=win, ax_revision=getattr(state.ax, "revision", 0))
                    await ws.send_json({
                        "envelope": "skydive_v1_event",
                        "op": "frame",
                        "observation_id": obs.observation_id,
                        "frame_id": f.frame_id,
                        "gen": f.generation,
                        "input_video_capture_ntp_ms": f.capture_epoch_ms,
                        "hash": f.frame_hash,
                        "cap_ms": f.cap_ms,
                        "enc_ms": f.enc_ms,
                        "jpeg_b64": base64.b64encode(f.jpeg_bytes).decode("ascii"),
                    })
                elif op == "resume":
                    obs_id = str(msg.get("observation_id") or "")
                    async with state._rt.owner._async_lock:
                        res = state._rt.resume_after_takeover(obs_id)
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "resume.result", "result": res})
                elif op == "action":
                    obs_id = msg.get("observation_id")
                    cmd = msg.get("command") or {}
                    async with state._rt.owner._async_lock:
                        assert state._rt.baton is not None
                        b_ok, b_err = state._rt.baton.check_agent_allowed()
                        if not b_ok:
                            await ws.send_json({
                                "envelope": "skydive_v1_event",
                                "op": "computer.command.results",
                                "result": {"ok": False, "status": "blocked", "error": b_err, "reason": "human_baton_hold"},
                            })
                            continue
                        if obs_id:
                            obs_ok, obs_err = state._rt.validate_observation(str(obs_id))
                            if not obs_ok:
                                await ws.send_json({
                                    "envelope": "skydive_v1_event",
                                    "op": "computer.command.results",
                                    "result": {"ok": False, "status": "blocked", "error": obs_err},
                                })
                                continue
                        try:
                            res = await state.executor.execute(cmd, vfs=session_vfs)
                        except UserInputConflict as exc:
                            res = {"ok": False, "status": "interrupted", "interrupted": True, "error": str(exc)}
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "computer.command.results", "result": res})
                elif op == "timing":
                    await ws.send_json({"envelope": "skydive_v1_event", "op": "telemetry.frame", "timing": state.timing.summary()})
        except WebSocketDisconnect:
            pass
        finally:
            await state.executor.release_all()

    return app
