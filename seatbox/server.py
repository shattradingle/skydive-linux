"""Local HTTP + WebSocket Seatbox control daemon (FastAPI/Uvicorn, 127.0.0.1 only)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import __version__
from .contracts import make_batch_result
from .frame_stream import FrameRingBuffer
from .hub import SwarmSeatHub
from .input_guard import UserInputConflict
from .policy import SecurityPolicy, is_allowed_ws_origin
from .privacy_mask import outbound_jpeg
from .runtime import SeatboxRuntime, build_runtime
from .seat import SeatConfig, SeatHandle, validate_seat_config
from .vfs import TaskVFS


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class BatchRequest(_Request):
    actions: list[dict[str, Any]]
    coord_space: Literal["normalized", "screen"] = "normalized"
    cursor_speed: Literal["fast", "balanced", "deliberate", "instant"] | None = None
    snapshot_after: bool = False
    observation_id: str | None = None
    seat_id: str | None = None


class ResumeRequest(_Request):
    observation_id: str
    seat_id: str | None = None


class BatonPauseRequest(_Request):
    reason: str
    note: str = ""
    seat_id: str | None = None


class SeatCreateRequest(_Request):
    owner_id: str = "http_client"
    seat_id: str | None = None
    width: int = 1280
    height: int = 720
    scale: float = 1.0
    transform: str = "normal"
    enable_atspi: bool = True
    wait_timeout_s: float = Field(default=0.0, ge=0, le=300)

    @model_validator(mode="after")
    def _validate_seat_fields(self) -> SeatCreateRequest:
        cfg = SeatConfig(
            seat_id=self.seat_id,
            width=self.width,
            height=self.height,
            scale=self.scale,
            transform=self.transform,
            enable_atspi=self.enable_atspi,
        )
        ok, err = validate_seat_config(cfg)
        if not ok:
            raise ValueError(f"invalid_seat_config:{err}")
        return self


class DaemonState:
    def __init__(self, policy: SecurityPolicy | None = None, hub: SwarmSeatHub | None = None) -> None:
        self._rt = build_runtime(policy=policy)
        self._policy = self._rt.executor.policy
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor
        self.hub = hub or SwarmSeatHub()
        self._seat_runtimes: dict[str, SeatboxRuntime] = {}
        self._seat_rt_lock = asyncio.Lock()
        self.hub.on_release = self.close_seat_runtime
        self.ring = FrameRingBuffer(
            client=self.client,
            fence=self.fence,
            cursor_getter=lambda: (self.executor.cursor_x, self.executor.cursor_y),
            target_fps=15.0,
            quality=75,
            # Protect cached pixels while their corresponding controls are still present.
            prepare_frame=lambda f: replace(f, jpeg_bytes=outbound_jpeg(self._rt, f)[0]),
        )
        self.info: dict[str, Any] = {}

    @asynccontextmanager
    async def use_runtime(self, seat_id: str | None) -> AsyncIterator[tuple[SeatboxRuntime, str]]:
        if seat_id is not None and (not isinstance(seat_id, str) or not seat_id or seat_id != seat_id.strip()):
            raise KeyError("invalid_seat_id")
        key = seat_id or "host"
        if key == "host":
            yield self._rt, "host"
            return
        async with self.hub.lease(key) as handle:
            yield await self._resolve_seat(key, handle), key

    async def _resolve_seat(self, key: str, handle: SeatHandle) -> SeatboxRuntime:
        async with self._seat_rt_lock:
            rt = self._seat_runtimes.get(key)
            if rt is not None and rt.seat is not handle:
                self._seat_runtimes.pop(key)
                with contextlib.suppress(Exception):
                    await rt.close()
                rt = None
            if rt is None:
                rt = build_runtime(policy=self._policy, seat=handle)
                rt.acquire_owner(f"http-{os.getpid()}-{key}")
                try:
                    await rt.client.start()
                    await rt.sync_cursor()
                except BaseException:
                    await rt.close()
                    raise
                self._seat_runtimes[key] = rt
            return rt

    async def close_seat_runtime(self, seat: SeatHandle) -> None:
        async with self._seat_rt_lock:
            rt = self._seat_runtimes.get(seat.seat_id)
            if rt is None or rt.seat is not seat:
                return
            del self._seat_runtimes[seat.seat_id]
        if rt is not None:
            with contextlib.suppress(Exception):
                await rt.executor.release_all()
            with contextlib.suppress(Exception):
                await rt.close()

    async def close_all_seat_runtimes(self) -> None:
        async with self._seat_rt_lock:
            items = list(self._seat_runtimes.items())
            self._seat_runtimes.clear()
        for _sid, rt in items:
            with contextlib.suppress(Exception):
                await rt.executor.release_all()
            with contextlib.suppress(Exception):
                await rt.close()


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
            if enable_ring and state._policy.allow_observe and state._policy.allow_image_egress:
                await state.ring.start()
            await state.hub.start_reaper()
            yield
        finally:
            await state.close_all_seat_runtimes()
            await state.hub.close_all()
            await state.ring.stop()
            try:
                await state.executor.release_all()
            finally:
                await state._rt.close()

    def _require_observe(*, image: bool = False) -> None:
        if not state._policy.allow_observe:
            raise HTTPException(status_code=403, detail="observation_disabled_by_policy")
        if image and not state._policy.allow_image_egress:
            raise HTTPException(status_code=403, detail="image_egress_disabled_by_policy")

    @asynccontextmanager
    async def _http_runtime(seat_id: str | None) -> AsyncIterator[tuple[SeatboxRuntime, str]]:
        async with contextlib.AsyncExitStack() as stack:
            try:
                runtime = await stack.enter_async_context(state.use_runtime(seat_id))
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
            yield runtime

    app = FastAPI(title="seatbox", version=__version__, lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        return {
            "ok": True,
            "auth_required": bool(auth_token),
            "wayland": state.info,
            "timing": state.timing.summary(),
        }

    @app.get("/frame.jpg")
    async def get_frame(
        request: Request,
        scale: float = Query(0.6667, gt=0, le=1),
        quality: int = Query(75, ge=1, le=100),
        max_age_ms: float = Query(250.0, ge=0, le=60_000),
        seat_id: str | None = None,
    ) -> Response:
        _check_http_auth(request)
        _require_observe(image=True)
        async with _http_runtime(seat_id) as (rt, seat_key):
            f = (
                state.ring.latest(scale=scale, quality=quality, max_age_ms=max_age_ms, generation=rt.fence.generation)
                if (enable_ring and seat_key == "host")
                else None
            )
            cached = f is not None
            if not cached or rt.client.needs_recovery:
                cached = False
                await rt.client.prepare_capture()
                f = await rt.client.capture(
                    frame_id=rt.fence.next_frame_id(),
                    generation=rt.fence.generation,
                    scale=scale,
                    quality=quality,
                    cursor_x=rt.executor.cursor_x,
                    cursor_y=rt.executor.cursor_y,
                    overlay_cursor=False,
                )
                rt.timing.record("captureNative", f.cap_ms)
                rt.timing.record("encodeTurboJPEG", f.enc_ms)
            win = rt.client.hypr.active_window() if rt.client.hypr.available else None
            obs = rt.observations.record(f, window=win, ax_revision=getattr(rt.ax, "revision", 0))
            return Response(
                content=f.jpeg_bytes if cached else outbound_jpeg(rt, f)[0],
                media_type="image/jpeg",
                headers={
                    "X-Seat-Id": seat_key,
                    "X-Observation-Id": obs.observation_id,
                    "X-Frame-Id": str(f.frame_id),
                    "X-Generation": str(f.generation),
                    "X-Frame-Gen": str(f.generation),
                    "X-Frame-Hash": f.frame_hash,
                    "X-Cap-Ms": f"{f.cap_ms:.2f}",
                    "X-Enc-Ms": f"{f.enc_ms:.2f}",
                },
            )

    @app.get("/ax")
    async def get_ax(
        request: Request,
        app_name: str | None = None,
        disable_diff: bool = False,
        seat_id: str | None = None,
    ) -> dict[str, Any]:
        _check_http_auth(request)
        _require_observe()
        async with _http_runtime(seat_id) as (rt, _seat_key):
            return rt.ax.snapshot_atspi(app_filter=app_name, disable_diff=disable_diff)

    @app.post("/resume")
    async def resume(req: ResumeRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        async with _http_runtime(req.seat_id) as (rt, _seat_key):
            async with rt.owner._async_lock:
                return rt.resume_after_takeover(req.observation_id)

    @app.get("/baton/status")
    async def baton_status(request: Request, seat_id: str | None = None) -> dict[str, Any]:
        _check_http_auth(request)
        async with _http_runtime(seat_id) as (rt, _seat_key):
            assert rt.baton is not None
            return {"ok": True, **rt.baton.status()}

    @app.post("/baton/pause")
    async def baton_pause(req: BatonPauseRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        async with _http_runtime(req.seat_id) as (rt, _seat_key):
            async with rt.owner._async_lock:
                assert rt.baton is not None
                return await rt.baton.request_human(req.reason, req.note)

    @app.post("/baton/resume")
    async def baton_resume(req: ResumeRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        async with _http_runtime(req.seat_id) as (rt, _seat_key):
            async with rt.owner._async_lock:
                assert rt.baton is not None
                return rt.baton.resume_agent(req.observation_id)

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
        result = await state.hub.release_seat(seat_id)
        if result.get("status") == "busy":
            raise HTTPException(status_code=409, detail=result["error"])
        return result

    @app.post("/batch")
    async def run_batch(req: BatchRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        if req.snapshot_after:
            _require_observe(image=True)
        async with _http_runtime(req.seat_id) as (rt, seat_key):
            async with rt.owner._async_lock:
                assert rt.baton is not None
                b_ok, b_err = rt.baton.check_agent_allowed()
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
                    obs_ok, obs_err = rt.validate_observation(req.observation_id)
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
                out = await rt.executor.execute_batch(
                    req.actions, coord_space=req.coord_space, cursor_speed=req.cursor_speed,
                )
                if req.snapshot_after:
                    try:
                        await rt.client.prepare_capture()
                        f = await rt.client.capture(
                            frame_id=rt.fence.next_frame_id(),
                            generation=rt.fence.generation,
                            scale=0.6667,
                            quality=75,
                            cursor_x=rt.executor.cursor_x,
                            cursor_y=rt.executor.cursor_y,
                            overlay_cursor=False,
                        )
                        win = rt.client.hypr.active_window() if rt.client.hypr.available else None
                        obs = rt.observations.record(f, window=win, ax_revision=getattr(rt.ax, "revision", 0))
                        out["frame"] = {
                            "seat_id": seat_key,
                            "observation_id": obs.observation_id,
                            "frame_id": f.frame_id,
                            "generation": f.generation,
                            "hash": f.frame_hash,
                            "jpeg_b64": base64.b64encode(outbound_jpeg(rt, f)[0]).decode("ascii"),
                        }
                    except (OSError, RuntimeError, ValueError) as exc:
                        out["snapshot_error"] = type(exc).__name__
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
        session_vfs: dict[str, tuple[SeatboxRuntime, TaskVFS]] = {}
        mutated_runtimes: dict[str, SeatboxRuntime] = {}

        async def handle_message(msg: dict[str, Any], rt: SeatboxRuntime, seat_key: str) -> dict[str, Any]:
            op = msg.get("op", "action")
            if op == "snapshot":
                if not state._policy.allow_observe or not state._policy.allow_image_egress:
                    return {"envelope": "seatbox_v1_event", "op": "error", "error": "image_egress_disabled_by_policy"}
                scale, quality = msg.get("scale", 0.6667), msg.get("quality", 75)
                if not (type(scale) in (int, float) and 0 < scale <= 1 and type(quality) is int and 1 <= quality <= 100):
                    return {"envelope": "seatbox_v1_event", "op": "error", "error": "invalid_capture_settings"}
                await rt.client.prepare_capture()
                f = await rt.client.capture(
                    frame_id=rt.fence.next_frame_id(),
                    generation=rt.fence.generation,
                    scale=scale,
                    quality=quality,
                    cursor_x=rt.executor.cursor_x,
                    cursor_y=rt.executor.cursor_y,
                    overlay_cursor=False,
                )
                win = rt.client.hypr.active_window() if rt.client.hypr.available else None
                obs = rt.observations.record(f, window=win, ax_revision=getattr(rt.ax, "revision", 0))
                return {
                    "envelope": "seatbox_v1_event",
                    "op": "frame",
                    "seat_id": seat_key,
                    "observation_id": obs.observation_id,
                    "frame_id": f.frame_id,
                    "gen": f.generation,
                    "input_video_capture_ntp_ms": f.capture_epoch_ms,
                    "hash": f.frame_hash,
                    "cap_ms": f.cap_ms,
                    "enc_ms": f.enc_ms,
                    "jpeg_b64": base64.b64encode(outbound_jpeg(rt, f)[0]).decode("ascii"),
                }
            elif op == "resume":
                obs_id = str(msg.get("observation_id") or "")
                async with rt.owner._async_lock:
                    res = rt.resume_after_takeover(obs_id)
                return {"envelope": "seatbox_v1_event", "op": "resume.result", "result": res}
            elif op == "action":
                obs_id = msg.get("observation_id")
                cmd = msg.get("command") or {}
                async with rt.owner._async_lock:
                    assert rt.baton is not None
                    b_ok, b_err = rt.baton.check_agent_allowed()
                    if not b_ok:
                        return {
                            "envelope": "seatbox_v1_event",
                            "op": "computer.command.results",
                            "result": {"ok": False, "status": "blocked", "error": b_err, "reason": "human_baton_hold"},
                        }
                    if obs_id:
                        obs_ok, obs_err = rt.validate_observation(str(obs_id))
                        if not obs_ok:
                            return {
                                "envelope": "seatbox_v1_event",
                                "op": "computer.command.results",
                                "result": {"ok": False, "status": "blocked", "error": obs_err},
                            }
                    mutated_runtimes[seat_key] = rt
                    if seat_key not in session_vfs or session_vfs[seat_key][0] is not rt:
                        session_vfs[seat_key] = (rt, TaskVFS())
                    try:
                        res = await rt.executor.execute(cmd, vfs=session_vfs[seat_key][1])
                    except (TypeError, ValueError, OverflowError, IndexError):
                        res = {"ok": False, "status": "failed", "error": "invalid_action"}
                    except UserInputConflict as exc:
                        res = {"ok": False, "status": "interrupted", "interrupted": True, "error": str(exc)}
                return {"envelope": "seatbox_v1_event", "op": "computer.command.results", "result": res}
            elif op == "timing":
                return {"envelope": "seatbox_v1_event", "op": "telemetry.frame", "timing": rt.timing.summary()}
            else:
                return {"envelope": "seatbox_v1_event", "op": "error", "error": "unknown_operation"}

        try:
            while True:
                raw = await ws.receive_text()
                try:
                    def _reject_const(tok: str) -> Any:
                        raise ValueError(f"non_standard_json_constant:{tok}")

                    msg = json.loads(raw, parse_constant=_reject_const)
                except (ValueError, RecursionError) as exc:
                    await ws.send_json({"envelope": "seatbox_v1_event", "op": "error", "error": f"invalid_json: {exc}"})
                    continue
                if not isinstance(msg, dict):
                    await ws.send_json({"envelope": "seatbox_v1_event", "op": "error", "error": "invalid_payload_type"})
                    continue
                try:
                    async with state.use_runtime(msg.get("seat_id")) as (rt, seat_key):
                        reply = await handle_message(msg, rt, seat_key)
                except KeyError as exc:
                    reply = {"envelope": "seatbox_v1_event", "op": "error", "error": str(exc).strip("'")}
                except (RuntimeError, OSError) as exc:
                    reply = {"envelope": "seatbox_v1_event", "op": "error", "error": type(exc).__name__}
                await ws.send_json(reply)
        except WebSocketDisconnect:
            pass
        finally:
            for rt in mutated_runtimes.values():
                async with rt.owner._async_lock:
                    with contextlib.suppress(Exception):
                        await rt.executor.release_all()

    return app
