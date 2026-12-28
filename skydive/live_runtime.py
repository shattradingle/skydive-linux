"""Concurrent motor controller with <50 ms barge-in and strict input-release barrier."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .fast_actor import ActorRunResult, ActorStep
from .timing import monotonic_ms

__all__ = ["InterruptReceipt", "LiveMotorController"]

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InterruptReceipt:
    """Outcome of interrupting the active motor job (or confirming idle state)."""

    interrupted: bool
    job_id: str | None
    reason: str
    latency_ms: float
    released: bool


class LiveMotorController:
    """Manages a single background FastActor motor task with serialized <50 ms barge-in.

    Concurrency invariants:
    - All state transitions (`submit`, `interrupt`, `close`) are serialized through
      `_transition_lock` so at most one motor task executes at any instant.
    - On `submit(steps, replace=True)`, any running task is cancelled and its `finally:`
      release (plus optional `client.release_all()` safety barrier) MUST complete before
      the replacement task is spawned, guaranteeing release-before-next-press.
    - On `submit(steps, replace=False)`, callers wait outside `_transition_lock` for the
      active job to finish before spawning sequentially, so urgent `interrupt()` or
      `replace=True` barge-ins are never blocked behind queued callers.
    """

    def __init__(
        self,
        actor: Any,
        *,
        on_complete: Callable[[str, ActorRunResult | None], Any] | None = None,
        release_timeout_s: float = 0.25,
    ) -> None:
        self.actor = actor
        self._on_complete = on_complete
        self._release_timeout_s = max(0.01, float(release_timeout_s))
        self._transition_lock = asyncio.Lock()
        self._job_seq: int = 0
        self._active_task: asyncio.Task[ActorRunResult | None] | None = None
        self._active_job_id: str | None = None
        self._active_started_mono_ms: float | None = None
        self._active_step_kinds: list[str] = []
        self._active_cancelling: bool = False
        self._cancelling_job_id: str | None = None
        self._last_result: ActorRunResult | None = None
        self._last_error: str | None = None
        self._interrupt_count: int = 0
        self._completed_count: int = 0
        self._closed: bool = False
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def _prepare_steps(
        self,
        steps: list[ActorStep],
        region: tuple[int, int, int, int] | None,
    ) -> list[ActorStep]:
        prepared: list[ActorStep] = []
        for step in steps:
            if region is not None and getattr(step, "region", None) is None and dataclasses.is_dataclass(step):
                prepared.append(dataclasses.replace(step, region=region))
            else:
                prepared.append(step)
        return prepared

    def _clear_active_if(self, task: asyncio.Task[Any]) -> None:
        if self._active_task is task:
            self._active_task = None
            self._active_job_id = None
            self._active_started_mono_ms = None
            self._active_step_kinds = []
            self._active_cancelling = False

    def _consume_done_task(self, task: asyncio.Task[Any]) -> None:
        if not task.done() or task.cancelled():
            return
        with contextlib.suppress(BaseException):
            task.exception()

    def _reap_done_task_locked(self) -> None:
        task = self._active_task
        if task is not None and task.done():
            self._consume_done_task(task)
            self._clear_active_if(task)

    def _track_background_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(t)
            self._consume_done_task(t)

        task.add_done_callback(_done)

    async def _safe_release_all(self) -> bool | None:
        """Invoke client.release_all() safety barrier when available.

        Returns True on success (or when native client already terminated its helper),
        False on failure/timeout, or None when the client exposes no release_all() method.
        """
        client = getattr(self.actor, "client", None)
        if client is None:
            return None
        release_fn = getattr(client, "release_all", None)
        if not callable(release_fn):
            return None
        if hasattr(client, "proc") and getattr(client, "proc", None) is None:
            # NativeWaylandClient already aborted skydive_wl; Wayland compositor dropped virtual inputs.
            return True
        try:
            res = release_fn()
            if inspect.isawaitable(res):
                await asyncio.wait_for(res, timeout=self._release_timeout_s)
            return True
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            _log.warning("LiveMotorController release_all() safety barrier failed: %s", exc)
            return False

    def _schedule_orphan_cleanup(self, task: asyncio.Task[Any], job_id: str | None) -> None:
        """Ensure a cancelled motor task finishes unwinding and releases inputs even if caller was cancelled."""

        async def _cleanup() -> None:
            if not task.done():
                done, _ = await asyncio.wait({task}, timeout=self._release_timeout_s)
                if task in done:
                    self._consume_done_task(task)
                else:
                    self._track_background_task(task)
            else:
                self._consume_done_task(task)
            async with self._transition_lock:
                if job_id is not None and self._cancelling_job_id == job_id and self._active_task in (None, task):
                    await self._safe_release_all()
                    self._clear_active_if(task)
                    self._cancelling_job_id = None
                    self._interrupt_count += 1

        cleanup_task = asyncio.create_task(_cleanup())
        self._track_background_task(cleanup_task)

    async def _invoke_on_complete(self, job_id: str, result: ActorRunResult | None) -> None:
        cb = self._on_complete
        if cb is None:
            return
        try:
            maybe_coro = cb(job_id, result)
            if inspect.isawaitable(maybe_coro):
                await maybe_coro
        except Exception as exc:
            _log.warning("LiveMotorController on_complete callback failed for %s: %s", job_id, exc)

    async def _run_job(self, job_id: str, steps: list[ActorStep]) -> ActorRunResult | None:
        result: ActorRunResult | None = None
        error_msg: str | None = None
        cancelled = False
        try:
            result = await self.actor.run_chunk(steps)
            return result
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as exc:
            if self._cancelling_job_id == job_id:
                cancelled = True
                return None
            error_msg = f"{type(exc).__name__}: {exc}"
            _log.warning("LiveMotorController job %s raised %s", job_id, error_msg)
            return None
        finally:
            was_cancelled = cancelled or (self._cancelling_job_id == job_id)
            is_current = self._active_job_id == job_id
            if is_current:
                self._active_task = None
                self._active_job_id = None
                self._active_started_mono_ms = None
                self._active_step_kinds = []
                self._active_cancelling = False
                if not was_cancelled:
                    if error_msg is not None:
                        self._last_error = error_msg
                    else:
                        self._last_result = result
                        self._last_error = None
                        self._completed_count += 1
            if not was_cancelled and is_current and self._on_complete is not None:
                await self._invoke_on_complete(job_id, result)

    def _spawn_job_locked(self, steps: list[ActorStep]) -> str:
        self._job_seq += 1
        job_id = f"motor-{self._job_seq}"
        self._active_job_id = job_id
        self._active_started_mono_ms = monotonic_ms()
        self._active_step_kinds = [str(getattr(s, "kind", "")) for s in steps]
        self._active_cancelling = False
        self._active_task = asyncio.create_task(self._run_job(job_id, steps), name=f"skydive-{job_id}")
        return job_id

    async def _cancel_and_release_locked(self, *, reason: str) -> InterruptReceipt:
        t0 = monotonic_ms()
        task = self._active_task
        job_id = self._active_job_id
        if task is None or task.done():
            self._reap_done_task_locked()
            return InterruptReceipt(
                interrupted=False,
                job_id=None,
                reason=reason,
                latency_ms=round(monotonic_ms() - t0, 3),
                released=True,
            )

        self._cancelling_job_id = job_id
        if not self._active_cancelling:
            self._active_cancelling = True
            abort_fn = getattr(self.actor, "abort", None)
            if callable(abort_fn):
                with contextlib.suppress(Exception):
                    abort_fn()
            task.cancel()

        try:
            # Use asyncio.wait (not wait_for) so timeout/caller-cancel NEVER sends a second
            # cancel() that could abort the motor task's finally: input release mid-flight.
            done, _pending = await asyncio.wait({task}, timeout=self._release_timeout_s)
        except asyncio.CancelledError:
            self._schedule_orphan_cleanup(task, job_id)
            raise

        task_unwound = task in done
        if task_unwound:
            self._consume_done_task(task)
        else:
            self._track_background_task(task)

        try:
            rel_status = await self._safe_release_all()
        except asyncio.CancelledError:
            self._schedule_orphan_cleanup(task, job_id)
            raise

        self._clear_active_if(task)
        if self._cancelling_job_id == job_id:
            self._cancelling_job_id = None
        self._interrupt_count += 1

        released = task_unwound if rel_status is None else bool(rel_status)
        return InterruptReceipt(
            interrupted=True,
            job_id=job_id,
            reason=reason,
            latency_ms=round(monotonic_ms() - t0, 3),
            released=released,
        )

    async def submit(
        self,
        steps: list[ActorStep],
        *,
        replace: bool = True,
        region: tuple[int, int, int, int] | None = None,
        reason: str = "replace",
    ) -> str:
        """Submit a motor chunk for concurrent background execution and return its job_id.

        - `replace=True` (default): cancels any active job, awaits its input-release barrier,
          spawns the new job in a background task, and returns immediately without waiting
          for the new job to finish.
        - `replace=False`: waits for any active job to finish (outside `_transition_lock` so
          urgent `interrupt()` / `replace=True` barge-ins still succeed in <50 ms), then
          spawns the new job and returns its job_id.
        """
        prepared = self._prepare_steps(steps, region)
        while True:
            async with self._transition_lock:
                if self._closed:
                    raise RuntimeError("LiveMotorController is closed")
                if replace:
                    if self._active_task is not None and not self._active_task.done():
                        await self._cancel_and_release_locked(reason=reason)
                    else:
                        self._reap_done_task_locked()
                    return self._spawn_job_locked(prepared)
                active = self._active_task
                if active is None or active.done():
                    self._reap_done_task_locked()
                    return self._spawn_job_locked(prepared)
            # Yield lock while waiting so replace=True / interrupt() / close() are never starved.
            await asyncio.wait({active})

    async def interrupt(self, reason: str = "interrupt") -> InterruptReceipt:
        """Cancel any active motor job, await its release barrier, and return an InterruptReceipt."""
        async with self._transition_lock:
            return await self._cancel_and_release_locked(reason=reason)

    async def wait_current(self, timeout: float | None = None) -> ActorRunResult | None:
        """Await completion of the currently active motor task (if any)."""
        task = self._active_task
        if task is None:
            return None
        done, _pending = await asyncio.wait({task}, timeout=timeout)
        if not done:
            raise TimeoutError(f"LiveMotorController.wait_current timed out after {timeout}s")
        if task.cancelled():
            return None
        exc = task.exception()
        if exc is not None:
            return None
        return task.result()

    async def close(self, reason: str = "close") -> InterruptReceipt:
        """Interrupt any active job, mark controller closed, and reject future submit() calls."""
        async with self._transition_lock:
            self._closed = True
            return await self._cancel_and_release_locked(reason=reason)

    def active_state(self) -> dict[str, Any]:
        """Return a snapshot of current controller execution state and counters."""
        running = self._active_task is not None and not self._active_task.done()
        return {
            "running": running,
            "job_id": self._active_job_id if running else None,
            "started_mono_ms": self._active_started_mono_ms if running else None,
            "step_kinds": list(self._active_step_kinds) if running else [],
            "last_result": self._last_result,
            "last_error": self._last_error,
            "interrupt_count": self._interrupt_count,
            "completed_count": self._completed_count,
            "closed": self._closed,
        }
