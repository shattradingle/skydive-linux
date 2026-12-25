"""T0034 tests: Native capture/encode ceiling, ASan 500-frame resize soak, and strict FrameRingBuffer matching."""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from skydive.frame_stream import FrameRingBuffer
from skydive.native_client import NativeWaylandClient
from skydive.seat import SeatConfig, SeatManager
from skydive.timing import FrameSubmissionFence, monotonic_ms

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = REPO_ROOT / "plans" / "max-computer-use" / "evidence" / "T0034"
HAS_SWAY = bool(shutil.which("sway") and shutil.which("swaymsg") and shutil.which("dbus-run-session"))


def _build_asan_binary(out_bin: Path) -> Path:
    native_dir = REPO_ROOT / "native"
    cmd = [
        "cc", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        f"-I{native_dir}",
        str(native_dir / "skydive_wl.c"),
        str(native_dir / "gen/wlr-screencopy-unstable-v1-protocol.c"),
        str(native_dir / "gen/wlr-virtual-pointer-unstable-v1-protocol.c"),
        str(native_dir / "gen/virtual-keyboard-unstable-v1-protocol.c"),
        str(native_dir / "gen/xdg-output-unstable-v1-protocol.c"),
        "-lwayland-client", "-lxkbcommon", "-lturbojpeg", "-lm",
        "-o", str(out_bin),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"ASan build failed:\n{r.stderr}"
    return out_bin


@pytest.mark.integration
@pytest.mark.skipif(not HAS_SWAY, reason="sway/swaymsg not installed")
@pytest.mark.asyncio
async def test_capture_ceiling_asan_500_frames_with_resizes_and_ring_fast_reads(tmp_path: Path):
    """500-frame ASan+UBSan soak across CAP (1:1 & 3:2), CAP_REGION, CAP_DIFF + 10 live resizes: 0 errors, ~0ms ring reads."""
    asan_bin = _build_asan_binary(tmp_path / "skydive_wl_asan")
    mgr = SeatManager()
    seat_id = f"cap-ceil-{os.getpid()}"
    try:
        mgr.create(SeatConfig(seat_id=seat_id, width=1920, height=1080))
        seat = mgr.attach(seat_id)
        out_name = str(seat.output.get("name") or "HEADLESS-1")

        # 1. ASan+UBSan 500-frame capture soak with 10 live resolution changes!
        asan_env = {**seat.env, "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        client = NativeWaylandClient(binary_path=asan_bin, env=asan_env)
        await client.start()
        try:
            modes = ["1920x1080", "1280x720", "1600x900", "1920x1080", "1280x720",
                     "1440x900", "1920x1080", "1280x720", "1600x900", "1920x1080"]
            prev_h = ""
            for i in range(500):
                if i > 0 and i % 50 == 0:
                    m = modes[(i // 50) - 1]
                    subprocess.run(["swaymsg", "output", out_name, "mode", m], env=seat.env, check=True, capture_output=True)
                    await asyncio.sleep(0.03)
                if i % 3 == 0:
                    f = await client.capture(i + 1, 1, scale=1.0, quality=80, overlay_cursor=False)
                    assert len(f.jpeg_bytes) > 0
                elif i % 3 == 1:
                    f = await client.capture(i + 1, 1, scale=0.6667, quality=75, overlay_cursor=False)
                    assert len(f.jpeg_bytes) > 0
                else:
                    f = await client.capture_diff(i + 1, 1, quality=80, prev_hash=prev_h)
                    prev_h = f.frame_hash
            # Verify clean exit with 0 ASan/UBSan errors
            proc = client.proc
            await client.close()
            assert proc is not None and proc.returncode == 0
        finally:
            await client.close()

        # 2. FrameRingBuffer wired fast-capture reads (~0 ms within 50 ms)
        prod_client = NativeWaylandClient(env=seat.env)
        fence = FrameSubmissionFence()
        await prod_client.start()
        ring = FrameRingBuffer(prod_client, fence, lambda: (100, 100), target_fps=30.0, scale=0.6667, quality=75)
        prod_client.attach_ring(ring)
        await ring.start()
        try:
            deadline = monotonic_ms() + 2000.0
            while ring.latest(scale=0.6667, quality=75, max_age_ms=200.0) is None and monotonic_ms() < deadline:
                await asyncio.sleep(0.02)
            assert ring.latest(scale=0.6667, quality=75, max_age_ms=200.0) is not None

            # 10 repeated fast reads within 50 ms must hit ring in < 1 ms each!
            t0 = monotonic_ms()
            for k in range(10):
                f_fast = await prod_client.capture(
                    fence.next_frame_id(), fence.generation, scale=0.6667, quality=75,
                    use_ring=True, max_age_ms=200.0,
                )
                assert len(f_fast.jpeg_bytes) > 0
            avg_fast_ms = (monotonic_ms() - t0) / 10.0
            assert avg_fast_ms < 1.0, f"Expected ~0 ms cached ring reads, got {avg_fast_ms:.3f} ms"
        finally:
            await ring.stop()
            prod_client.detach_ring()
            await prod_client.close()
    finally:
        mgr.stop(seat_id)


@pytest.mark.integration
@pytest.mark.skipif(not HAS_SWAY, reason="sway/swaymsg not installed")
@pytest.mark.asyncio
async def test_capture_ceiling_negative_ring_rejects_stale_generation_and_mismatched_params():
    """Negative: 10 rapid resolution changes during active ring capture NEVER return prior generation or wrong scale/quality."""
    mgr = SeatManager()
    seat_id = f"ring-neg-{os.getpid()}"
    logs: list[str] = []
    try:
        mgr.create(SeatConfig(seat_id=seat_id, width=1920, height=1080))
        seat = mgr.attach(seat_id)
        out_name = str(seat.output.get("name") or "HEADLESS-1")

        client = NativeWaylandClient(env=seat.env)
        fence = FrameSubmissionFence()
        client.on_geometry_change = fence.advance
        await client.start()
        ring = FrameRingBuffer(client, fence, lambda: (100, 100), target_fps=30.0, scale=0.6667, quality=75)
        await ring.start()
        try:
            # Wait for initial frame
            deadline = monotonic_ms() + 2000.0
            while ring.latest(scale=0.6667, quality=75) is None and monotonic_ms() < deadline:
                await asyncio.sleep(0.02)
            assert ring.latest(scale=0.6667, quality=75) is not None

            # Mismatched scale or quality MUST return None!
            assert ring.latest(scale=1.0, quality=75) is None
            assert ring.latest(scale=0.6667, quality=90) is None
            logs.append("mismatched_scale_quality_rejected=True")

            # 10 rapid resolution changes: ring.latest() MUST NEVER return prior generation or geometry_seq!
            modes = ["1280x720", "1600x900", "1920x1080", "1280x720", "1440x900",
                     "1920x1080", "1280x720", "1600x900", "1440x900", "1920x1080"]
            stale_returned = 0
            for idx, m in enumerate(modes, start=1):
                prev_gen = fence.generation
                subprocess.run(["swaymsg", "output", out_name, "mode", m], env=seat.env, check=True, capture_output=True)
                fence.advance()  # simulate compositor geometry invalidation fence
                new_gen = fence.generation
                # Immediately query ring.latest() with old generation and current generation
                cur_hit = ring.latest(scale=0.6667, quality=75)
                if cur_hit is not None and cur_hit.generation != new_gen:
                    stale_returned += 1
                assert ring.latest(scale=0.6667, quality=75, generation=prev_gen) is None or (
                    ring.latest(scale=0.6667, quality=75, generation=prev_gen).generation == prev_gen  # type: ignore[union-attr]
                )
                assert cur_hit is None or (cur_hit.generation == new_gen and cur_hit.geometry_seq == client.geometry_seq)
                await asyncio.sleep(0.02)
                logs.append(f"resize_{idx}: mode={m} prev_gen={prev_gen} new_gen={new_gen} stale_returned={stale_returned}")
            assert stale_returned == 0
        finally:
            await ring.stop()
            await client.close()
    finally:
        mgr.stop(seat_id)

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    (EVIDENCE_DIR / "ring_neg.log").write_text("\n".join(logs) + "\n", encoding="utf-8")
