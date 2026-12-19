"""Shared runtime bundle for SkydiveAgent, MCP server, and HTTP daemon."""
from __future__ import annotations

from dataclasses import dataclass

from .ax_tree import AXTreeDiffer
from .executor import DesktopExecutor, ExecutorSettings
from .input_guard import ClickPacing, InputGuard
from .native_client import NativeWaylandClient
from .timing import AVASTiming, FrameSubmissionFence
from .vfs import TaskVFS


@dataclass
class SkydiveRuntime:
    client: NativeWaylandClient
    timing: AVASTiming
    fence: FrameSubmissionFence
    guard: InputGuard
    ax: AXTreeDiffer
    vfs: TaskVFS
    executor: DesktopExecutor

    async def sync_cursor(self) -> None:
        pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
        if pos:
            self.executor.cursor_x, self.executor.cursor_y = pos
            self.guard.mark_synthetic_cursor(*pos)
            self.executor._synced_cursor = True


def build_runtime(
    exec_settings: ExecutorSettings | None = None,
    pacing: ClickPacing | None = None,
) -> SkydiveRuntime:
    client = NativeWaylandClient()
    timing = AVASTiming()
    fence = FrameSubmissionFence()
    guard = InputGuard()
    ax = AXTreeDiffer()
    vfs = TaskVFS()
    executor = DesktopExecutor(
        client=client,
        timing=timing,
        fence=fence,
        guard=guard,
        pacing=pacing or ClickPacing(),
        ax=ax,
        vfs=vfs,
        settings=exec_settings or ExecutorSettings(),
    )
    return SkydiveRuntime(
        client=client,
        timing=timing,
        fence=fence,
        guard=guard,
        ax=ax,
        vfs=vfs,
        executor=executor,
    )
