"""Unit tests for Phase 4: Nested TaskAgenda and generation-fenced SteeringHub."""
from __future__ import annotations

import pytest

from skydive.agenda import AgendaEvent, SteeringHub


@pytest.mark.asyncio
async def test_nested_interrupt_resume_scratch_drop_and_queue() -> None:
    hub = SteeringHub()
    events: list[AgendaEvent] = []
    hub.subscribe(events.append)

    # 1. Start task A
    e1 = await hub.submit("Draw a house")
    assert e1.kind == "started"
    assert hub.agenda.active is not None
    assert hub.agenda.active.goal == "Draw a house"
    g1 = e1.generation

    # 2. Queue task C for after current work
    e_q = await hub.submit("after that, open Maps")
    assert e_q.kind == "queued"
    assert hub.agenda.status()["queued"] == ["open Maps"]
    assert e_q.generation == g1  # queueing does NOT invalidate active plan generation!

    # 3. Interrupt with task B (pauses A with its working memory snapshot)
    e2 = await hub.submit("Open Calculator", active_memory={"roof_color": "red"})
    assert e2.kind == "interrupted"
    assert e2.generation > g1
    assert hub.is_current(g1) is False
    assert hub.agenda.active is not None and hub.agenda.active.goal == "Open Calculator"
    assert len(hub.agenda.paused_stack) == 1
    assert hub.agenda.paused_stack[0].working_memory == {"roof_color": "red"}

    # 4. In-place steer modifies B without pausing it
    e3 = await hub.submit("actually, compute 57 * 8")
    assert e3.kind == "steered"
    assert "57 * 8" in (hub.agenda.active.goal if hub.agenda.active else "")
    assert len(hub.agenda.paused_stack) == 1

    # 5. Complete B -> auto-resumes A (LIFO before FIFO queue C)
    e4 = await hub.complete_active()
    assert e4.kind == "resumed"
    assert e4.task is not None and e4.task.goal == "Draw a house"
    assert e4.task.working_memory == {"roof_color": "red"}

    # 6. Interrupt A with D, then "scratch that" -> drops D and resumes A immediately
    await hub.submit("Check weather")
    assert hub.agenda.active is not None and hub.agenda.active.goal == "Check weather"
    e5 = await hub.submit("scratch that")
    assert e5.kind == "resumed"
    assert hub.agenda.active is not None and hub.agenda.active.goal == "Draw a house"

    # 7. Interrupt A with E, then "don't do the previous task" -> drops A, keeps E
    await hub.submit("Open Terminal")
    e6 = await hub.submit("don't do the previous task")
    assert e6.kind == "dropped_previous"
    assert hub.agenda.paused_stack == []
    assert hub.agenda.active is not None and hub.agenda.active.goal == "Open Terminal"

    # 8. Complete E -> drains FIFO queued task C ("open Maps")
    e7 = await hub.complete_active()
    assert e7.kind == "started"
    assert e7.task is not None and e7.task.goal == "open Maps"

    # 9. Stop all clears everything
    e8 = await hub.stop_all()
    assert e8.kind == "stopped_all"
    assert hub.agenda.active is None
    assert hub.agenda.paused_stack == []
    assert len(hub.agenda.queued) == 0
    assert len(events) >= 8
