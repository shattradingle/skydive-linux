"""Nested Pause/Resume Task Agenda & Utterance-Generation-Fenced SteeringHub (`skydive` v0.6 Phase 4).

Supports natural mid-flight task management:
- Interrupt an active task with a new goal (pushes active task + working memory snapshot onto LIFO stack,
  runs the interruption, then automatically resumes the paused task).
- `"scratch that"` / `"cancel that"` -> drops the active task and immediately resumes the top paused task.
- `"don't do the previous task"` / `"drop previous"` -> discards the top paused task while keeping active task running.
- `"after that, <X>"` / `"queue: <X>"` -> appends `<X>` to the post-success FIFO queue.
- `"actually, <X>"` / `"make it <X>"` -> steers the active task in-place without pausing it.
- `SteeringHub`: monotonic `generation` fencing ensures any plan generated under an older generation is
  discarded before OS input mutations if a newer steer/interrupt/cancel arrived while planning.
"""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

_SCRATCH_RE = re.compile(
    r"^(?:actually\s+)?(?:scratch\s+that|never\s*mind\s+that|drop\s+this|cancel\s+this\s+task)\s*[.!?]*$",
    re.IGNORECASE,
)
_DROP_PREV_RE = re.compile(
    r"^(?:don'?t\s+do\s+the\s+previous\s+task|drop\s+the\s+previous\s+task|forget\s+the\s+previous\s+task|skip\s+previous)\s*[.!?]*$",
    re.IGNORECASE,
)
_QUEUE_RE = re.compile(
    r"^(?:after\s+that|then\s+after|queue(?:\s+this)?|next\s+task)\s*[,:\-]\s*(.+)$",
    re.IGNORECASE,
)
_STEER_INPLACE_RE = re.compile(
    r"^(?:actually|wait|make\s+it|change\s+(?:it|that)\s+to|instead)\s*[,:\-]?\s+(.+)$",
    re.IGNORECASE,
)
_STOP_ALL_RE = re.compile(r"^(?:stop|abort|halt|cancel\s+everything|stop\s+all)\s*[.!?]*$", re.IGNORECASE)


@dataclass
class AgendaTask:
    goal: str
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    mode: str = "live"
    working_memory: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.monotonic)
    paused_count: int = 0
    steers: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class AgendaEvent:
    kind: Literal[
        "started",
        "steered",
        "interrupted",
        "queued",
        "scratched",
        "dropped_previous",
        "resumed",
        "completed",
        "stopped_all",
    ]
    generation: int
    task: AgendaTask | None = None
    detail: str = ""


class TaskAgenda:
    """In-memory nested pause/resume task stack + post-completion queue."""

    def __init__(self) -> None:
        self.active: AgendaTask | None = None
        self.paused_stack: list[AgendaTask] = []
        self.queued: deque[AgendaTask] = deque()

    def status(self) -> dict[str, Any]:
        return {
            "active": self.active.goal if self.active else "",
            "active_id": self.active.task_id if self.active else "",
            "paused_count": len(self.paused_stack),
            "paused": [t.goal for t in reversed(self.paused_stack)],
            "queued_count": len(self.queued),
            "queued": [t.goal for t in self.queued],
        }

    def start_or_submit(
        self,
        utterance: str,
        *,
        mode: str = "live",
        active_memory: dict[str, Any] | None = None,
    ) -> tuple[str, AgendaTask | None, str]:
        """Classify and apply an incoming user command/steer against the agenda.

        Returns `(action_kind, target_task, detail)`.
        """
        raw = " ".join(str(utterance or "").strip().split())
        if not raw:
            return "noop", self.active, ""

        # 1. Stop / cancel everything
        if _STOP_ALL_RE.match(raw):
            self.active = None
            self.paused_stack.clear()
            self.queued.clear()
            return "stopped_all", None, "Cleared active, paused, and queued tasks"

        # 2. Scratch that -> drop active, resume previous paused task if any
        if _SCRATCH_RE.match(raw):
            dropped = self.active
            self.active = None
            if self.paused_stack:
                resumed = self.paused_stack.pop()
                self.active = resumed
                return "resumed", resumed, f"Scratched '{dropped.goal if dropped else ''}' -> resuming '{resumed.goal}'"
            return "scratched", dropped, f"Scratched '{dropped.goal if dropped else ''}'"

        # 3. Drop previous paused task while keeping current task running
        if _DROP_PREV_RE.match(raw):
            if self.paused_stack:
                discarded = self.paused_stack.pop()
                return "dropped_previous", self.active, f"Dropped paused task '{discarded.goal}'"
            return "dropped_previous", self.active, "No paused task to drop"

        # 4. Queue after current task ("after that, open Maps")
        m_q = _QUEUE_RE.match(raw)
        if m_q:
            q_goal = m_q.group(1).strip()
            task = AgendaTask(goal=q_goal, mode=mode)
            if self.active is None:
                self.active = task
                return "started", task, f"Started '{q_goal}'"
            self.queued.append(task)
            return "queued", task, f"Queued '{q_goal}' (#{len(self.queued)})"

        # 5. If idle -> start new task
        if self.active is None:
            task = AgendaTask(goal=raw, mode=mode)
            self.active = task
            return "started", task, f"Started '{raw}'"

        # 6. Explicit in-place steer ("actually, make it about ownership")
        m_st = _STEER_INPLACE_RE.match(raw)
        if m_st:
            steer_txt = m_st.group(1).strip()
            self.active.steers.append(steer_txt)
            self.active.goal = f"{self.active.goal} (update: {steer_txt})"
            return "steered", self.active, f"Steered active task: {steer_txt}"

        # 7. Default while busy -> nested interruption (pause active on LIFO stack, run new task)
        paused = self.active
        paused.paused_count += 1
        if active_memory is not None:
            paused.working_memory = dict(active_memory)
        self.paused_stack.append(paused)
        interrupt_task = AgendaTask(goal=raw, mode=mode)
        self.active = interrupt_task
        return (
            "interrupted",
            interrupt_task,
            f"Paused '{paused.goal}' -> running interruption '{raw}'",
        )

    def complete_active(self) -> tuple[str, AgendaTask | None, str]:
        """Mark active task done and return next task to run (LIFO paused stack before FIFO queue)."""
        finished = self.active
        self.active = None
        if self.paused_stack:
            nxt = self.paused_stack.pop()
            self.active = nxt
            return "resumed", nxt, f"Completed '{finished.goal if finished else ''}' -> resuming '{nxt.goal}'"
        if self.queued:
            nxt = self.queued.popleft()
            self.active = nxt
            return "started", nxt, f"Completed '{finished.goal if finished else ''}' -> starting queued '{nxt.goal}'"
        return "completed", finished, f"Completed '{finished.goal if finished else ''}'"


SubscriberFn = Callable[[AgendaEvent], Awaitable[None] | None]


class SteeringHub:
    """Thread/async-safe steering hub combining `TaskAgenda` with monotonic generation fencing."""

    def __init__(self) -> None:
        self.agenda = TaskAgenda()
        self._generation: int = 0
        self._subscribers: list[SubscriberFn] = []
        self._lock = asyncio.Lock()

    @property
    def generation(self) -> int:
        return self._generation

    def is_current(self, gen: int) -> bool:
        return int(gen) == self._generation

    def subscribe(self, fn: SubscriberFn) -> None:
        if fn not in self._subscribers:
            self._subscribers.append(fn)

    def unsubscribe(self, fn: SubscriberFn) -> None:
        if fn in self._subscribers:
            self._subscribers.remove(fn)

    async def _publish(self, ev: AgendaEvent) -> None:
        for fn in list(self._subscribers):
            res = fn(ev)
            if asyncio.iscoroutine(res):
                await res

    async def submit(
        self,
        utterance: str,
        *,
        mode: str = "live",
        active_memory: dict[str, Any] | None = None,
    ) -> AgendaEvent:
        async with self._lock:
            kind, task, detail = self.agenda.start_or_submit(
                utterance, mode=mode, active_memory=active_memory
            )
            if kind in ("started", "steered", "interrupted", "scratched", "resumed", "stopped_all"):
                self._generation += 1
            ev = AgendaEvent(
                kind=kind if kind != "noop" else "steered",  # type: ignore[arg-type]
                generation=self._generation,
                task=task,
                detail=detail,
            )
        if kind != "noop":
            await self._publish(ev)
        return ev

    async def complete_active(self) -> AgendaEvent:
        async with self._lock:
            kind, task, detail = self.agenda.complete_active()
            self._generation += 1
            ev = AgendaEvent(
                kind=kind,  # type: ignore[arg-type]
                generation=self._generation,
                task=task,
                detail=detail,
            )
        await self._publish(ev)
        return ev

    async def stop_all(self) -> AgendaEvent:
        return await self.submit("stop all")
