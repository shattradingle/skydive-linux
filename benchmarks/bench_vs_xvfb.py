#!/usr/bin/env python3
"""Measure static and changing GTK frames and click-to-visible-update latency.

All capture backends see the same numbered scene. Capture-only timing excludes
the deliberate redraw and verification. Click timing includes decoding and
checking the new target on every backend. No frame is accepted on hash alone.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import math
import os
import random
import resource
import select
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seatbox.native_client import NativeWaylandClient
from seatbox.timing import monotonic_ms

CLK_TCK = float(os.sysconf("SC_CLK_TCK"))


def _read_rss_mb(pid: int) -> float:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return 0.0
    try:
        for ln in status_path.read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                kb = float(ln.split()[1])
                return round(kb / 1024.0, 2)
    except OSError:
        return 0.0
    return 0.0


def _read_proc_cpu_ms(pid: int) -> float:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        rparen = raw.rfind(")")
        fields = raw[rparen + 2 :].split()
        utime = int(fields[11])
        stime = int(fields[12])
        return (utime + stime) * 1000.0 / CLK_TCK
    except (OSError, IndexError, ValueError):
        return 0.0


def _children_cpu_ms() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (ru.ru_utime + ru.ru_stime) * 1000.0


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(p * len(sorted_vals)) - 1))
    return float(sorted_vals[idx])


def _run_gtk_scene(mode: str, width: int, height: int, seed: int) -> None:
    """Real GTK3 fullscreen scene used identically on Wayland and X11."""
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk

    window = Gtk.Window()
    window.set_decorated(False)
    window.set_default_size(width, height)
    window.move(0, 0)
    window.fullscreen()
    area = Gtk.DrawingArea()
    window.add(area)
    area.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)

    rng = random.Random(seed)
    point = [rng.randrange(100, width - 100), rng.randrange(100, height - 100)]

    sequence = 0
    pending = False

    def request_frame(_source, _condition):
        nonlocal sequence, pending
        line = sys.stdin.buffer.readline()
        if not line:
            Gtk.main_quit()
            return False
        sequence = int(line)
        pending = True
        area.queue_draw()
        return True

    def painted(number):
        print(number, flush=True)
        return False

    def draw(_widget, ctx):
        nonlocal pending
        if mode == "static":
            # Realistic desktop-like UI pattern (panels, grid, text blocks) so JPEG size is non-trivial
            ctx.set_source_rgb(0.06, 0.08, 0.11)
            ctx.paint()
            ctx.set_source_rgb(0.10, 0.13, 0.18)
            ctx.rectangle(24, 24, width - 48, 56)
            ctx.fill()
            cols = 4
            cw = (width - 24 * (cols + 1)) / cols
            for i in range(cols):
                x = 24 + i * (cw + 24)
                ctx.set_source_rgb(0.11 + 0.02 * i, 0.14, 0.20)
                ctx.rectangle(x, 104, cw, height - 128)
                ctx.fill()
                for row in range(12):
                    ry = 130 + row * 42
                    if ry + 26 < height - 40:
                        ctx.set_source_rgb(0.18, 0.24, 0.34)
                        ctx.rectangle(x + 16, ry, cw - 32, 22)
                        ctx.fill()
                        ctx.set_source_rgb(0.25 + 0.15 * ((i + row) % 3), 0.58, 0.85)
                        ctx.rectangle(x + 22, ry + 6, (cw - 60) * (0.35 + 0.05 * ((row * 3 + i + sequence) % 10)), 10)
                        ctx.fill()
            ctx.set_source_rgb(0.92, 0.95, 0.98)
            ctx.set_font_size(22)
            ctx.move_to(44, 60)
            ctx.show_text(f"seatbox benchmark scene  |  {width}x{height}  |  deterministic GTK3 canvas")
            # Distinct marker in every frame, decoded from the returned JPEG.
            for bit in range(16):
                color = 1.0 if ((sequence | 0x8000) >> bit) & 1 else 0.0
                ctx.set_source_rgb(color, color, color)
                ctx.rectangle(width - 304 + bit * 16, 40, 16, 16)
                ctx.fill()
            if pending:
                pending = False
                # Leave the compositor time to present before beginning the timed call.
                GLib.timeout_add(45, painted, sequence)
        else:
            ctx.set_source_rgb(0.05, 0.06, 0.08)
            ctx.paint()
            ctx.set_source_rgb(1.0, 0.0, 0.0)
            ctx.rectangle(point[0] - 32, point[1] - 32, 64, 64)
            ctx.fill()

    def click(widget, event):
        if mode != "target":
            return
        if abs(event.x - point[0]) > 34 or abs(event.y - point[1]) > 34:
            print(f"miss {event.x:.1f} {event.y:.1f} vs {point[0]} {point[1]}", flush=True)
            return
        ox, oy = point
        w = max(width, widget.get_allocated_width())
        h = max(height, widget.get_allocated_height())
        while abs(point[0] - ox) < 110 and abs(point[1] - oy) < 110:
            point[0] = rng.randrange(80, w - 80)
            point[1] = rng.randrange(80, h - 80)
        widget.queue_draw()
        print(f"hit {point[0]} {point[1]}", flush=True)

    if mode == "static":
        GLib.io_add_watch(sys.stdin.fileno(), GLib.IO_IN | GLib.IO_HUP, request_frame)
    area.connect("draw", draw)
    area.connect("button-press-event", click)
    window.show_all()
    Gtk.main()


def _detect_red_box_px(jpeg_bytes: bytes) -> tuple[float, float] | None:
    from PIL import Image, ImageChops

    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    r, g, _ = im.split()
    box = ImageChops.subtract(r, g).point(lambda p: 255 if p > 160 else 0).getbbox()
    if not box:
        return None
    left, top, right, bottom = box
    return ((left + right) / 2.0, (top + bottom) / 2.0)


def _start_sway(stack: AsyncExitStack, runtime: Path, width: int, height: int, refresh_hz: int) -> tuple[subprocess.Popen[Any], dict[str, str]]:
    env = dict(os.environ)
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET", "SWAYSOCK", "HYPRLAND_INSTANCE_SIGNATURE"):
        env.pop(k, None)
    env.update(
        XDG_RUNTIME_DIR=str(runtime),
        WLR_BACKENDS="headless",
        WLR_RENDERER="pixman",
        WLR_LIBINPUT_NO_DEVICES="1",
        GDK_BACKEND="wayland",
        NO_AT_BRIDGE="1",
    )
    cfg = runtime / "sway.cfg"
    cfg.write_text("default_border none\nfocus_follows_mouse yes\n", encoding="utf-8")
    proc = subprocess.Popen(
        ["sway", "-c", str(cfg)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    stack.callback(_kill_pg, proc)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"sway_exited:{proc.returncode}")
        sock = next((p for p in runtime.glob("wayland-[0-9]*") if p.is_socket()), None)
        ipc = next((p for p in runtime.glob("sway-ipc.*.sock") if p.is_socket()), None)
        if sock and ipc:
            break
        time.sleep(0.02)
    else:
        raise RuntimeError("sway_socket_timeout")
    env["WAYLAND_DISPLAY"] = sock.name
    env["SWAYSOCK"] = str(ipc)
    mode_cmd = f"output HEADLESS-1 mode --custom {width}x{height}@{refresh_hz}Hz"
    subprocess.run(["swaymsg", "-s", str(ipc), "-r", mode_cmd], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    outs = json.loads(subprocess.check_output(["swaymsg", "-s", str(ipc), "-t", "get_outputs"], timeout=5))
    cm = outs[0]["current_mode"]
    if cm["width"] != width or cm["height"] != height or cm["refresh"] != refresh_hz * 1000:
        raise RuntimeError(f"unexpected_sway_mode:{cm}")
    return proc, env


def _start_xvfb(stack: AsyncExitStack, width: int, height: int) -> tuple[subprocess.Popen[Any], dict[str, str], str]:
    env = dict(os.environ)
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET", "SWAYSOCK", "HYPRLAND_INSTANCE_SIGNATURE", "XAUTHORITY"):
        env.pop(k, None)
    env.update(GDK_BACKEND="x11", NO_AT_BRIDGE="1")
    # The server reserves its own free display. Never race another display's socket.
    proc = subprocess.Popen(
        ["Xvfb", "-displayfd", "1", "-screen", "0", f"{width}x{height}x24", "-nolisten", "tcp"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    stack.callback(_kill_pg, proc)
    assert proc.stdout
    if not select.select([proc.stdout], [], [], 5)[0] or not (number := proc.stdout.readline().strip()).isdigit():
        raise RuntimeError("xvfb_start_failed")
    disp = f":{int(number)}"
    env["DISPLAY"] = disp
    return proc, env, disp


def _kill_pg(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, 15)
            proc.wait(timeout=2.0)
        except (ProcessLookupError, OSError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, 9)
                proc.wait(timeout=1.0)
            except (ProcessLookupError, OSError, subprocess.TimeoutExpired):
                return


def _build_xshm_bench(build_dir: Path) -> Path:
    src = Path(__file__).resolve().parent / "xshm_bench.c"
    out = build_dir / "xshm_bench"
    subprocess.run(
        [
            "gcc", "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror",
            str(src), "-o", str(out),
            "-lX11", "-lXext", "-lXtst", "-lturbojpeg",
        ],
        check=True,
        timeout=30,
    )
    return out


Capture = Callable[[], Awaitable[bytes]]
Click = Callable[[int, int], Awaitable[None]]


async def _stop_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        try:
            proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=2)
        except TimeoutError:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            await proc.wait()


async def _spawn(stack: AsyncExitStack, env: dict[str, str], *args: str) -> asyncio.subprocess.Process:
    child = await asyncio.create_subprocess_exec(
        *args, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    stack.push_async_callback(_stop_process, child)
    return child


async def _line(proc: asyncio.subprocess.Process, cmd: str | None = None) -> str:
    assert proc.stdin is not None and proc.stdout is not None
    async with asyncio.timeout(5):
        if cmd is not None:
            proc.stdin.write(f"{cmd}\n".encode("ascii"))
            await proc.stdin.drain()
        reply = await proc.stdout.readline()
    if not reply:
        raise RuntimeError("child_closed_stdout")
    return reply.decode("ascii").strip()


def _decode_sequence(jpeg: bytes, width: int, height: int) -> int:
    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as image:
        if image.size != (width, height) or image.format != "JPEG":
            raise RuntimeError(f"wrong_frame_format:{image.size}:{image.format}")
        rgb = image.convert("RGB")
        code = sum((rgb.getpixel((width - 296 + bit * 16, 48))[0] > 127) << bit for bit in range(16))
    if not code & 0x8000:
        raise RuntimeError("scene_marker_missing")
    return code & 0x7FFF


async def _measure(
    rows: list[dict[str, Any]], benchmark: str, name: str, width: int, height: int, n: int,
    server_pid: int, daemon_pid: int | None, scene: asyncio.subprocess.Process,
    capture: Capture, click: Click | None = None,
) -> None:
    """One timer and one verification path shared by every stack."""
    def cpu_ms() -> float:
        return _read_proc_cpu_ms(server_pid) + (_read_proc_cpu_ms(daemon_pid) if daemon_pid else _children_cpu_ms())

    async def paint(sequence: int) -> None:
        if await _line(scene, str(sequence)) != str(sequence):
            raise RuntimeError("scene_ack_mismatch")

    position = None
    if click is not None:
        await asyncio.sleep(0.5)
        position = _detect_red_box_px(await capture())
        if position is None:
            raise RuntimeError(f"{name}:missing_initial_target")
    elif benchmark != "capture_static_diff":
        await paint(0)

    samples = []
    cpu_start = 0.0
    for index in range(-2, n + 1):
        # Three unrecorded warmups. Each measured changing frame differs from its predecessor.
        if index == 1:
            cpu_start = cpu_ms()
        marker: int | str = 0
        if benchmark == "capture_changing":
            marker = index if index >= 1 else index + 4
            await paint(marker)

        if click is not None:
            assert position is not None
            t0 = monotonic_ms()
            await click(round(position[0]), round(position[1]))
            reply = (await _line(scene)).split()
            if len(reply) != 3 or reply[0] != "hit":
                raise RuntimeError(f"{name}:click_missed:{reply}")
            expected = (int(reply[1]), int(reply[2]))
            while True:
                frame = await capture()
                observed = _detect_red_box_px(frame)
                if observed and math.dist(observed, expected) <= 3 and math.dist(observed, position) > 40:
                    break
                if monotonic_ms() - t0 > 3000:
                    raise RuntimeError(f"{name}:target_not_repainted")
            elapsed = monotonic_ms() - t0
            position = observed
            marker = f"{round(observed[0])}x{round(observed[1])}"
        else:
            t0 = monotonic_ms()
            frame = await capture()
            elapsed = monotonic_ms() - t0
            if benchmark == "capture_static_diff":
                if frame:
                    raise RuntimeError("static_diff_returned_pixels")
            else:
                observed_seq = _decode_sequence(frame, width, height)
                if observed_seq != marker:
                    raise RuntimeError(f"{name}:stale_frame:expected={marker},actual={observed_seq}")
                marker = observed_seq

        if index >= 1:
            samples.append({
                "benchmark": benchmark, "stack": name, "resolution": f"{width}x{height}",
                "sample_idx": index, "latency_ms": round(elapsed, 3), "output_bytes": len(frame),
                "changed": int(benchmark in ("capture_changing", "click_e2e")), "observed": marker,
            })
    cpu = round((cpu_ms() - cpu_start) * 50 / n, 2)
    server_rss = _read_rss_mb(server_pid)
    daemon_rss = _read_rss_mb(daemon_pid) if daemon_pid else 0
    for sample in samples:
        sample.update(server_rss_mb=server_rss, daemon_rss_mb=daemon_rss, cpu_50f_ms=cpu)
    rows.extend(samples)
    latencies = sorted(float(sample["latency_ms"]) for sample in samples)
    print(f"{benchmark:20s} {name:33s} {width}x{height}  p50={statistics.median(latencies):.2f} ms  "
          f"p95={_percentile(latencies, 0.95):.2f} ms  n={len(samples)}", flush=True)


async def _run_stack(
    rows: list[dict[str, Any]], backend: str, width: int, height: int, n: int,
    build_dir: Path, xshm_binary: Path, *, hz: int = 0, clicks: bool = False,
) -> None:
    async with AsyncExitStack() as stack:
        if hz:
            runtime = stack.enter_context(tempfile.TemporaryDirectory(dir=build_dir))
            server, env = _start_sway(stack, Path(runtime), width, height, hz)
        else:
            server, env, _ = _start_xvfb(stack, width, height)
        scene = await _spawn(stack, env, sys.executable, "-B", __file__, "_scene",
                             "target" if clicks else "static", str(width), str(height), "45")
        daemon_pid = None
        capture: Capture
        click: Click | None = None
        if backend == "seatbox":
            name = f"seatbox_wl_click_e2e_{hz}hz" if clicks else f"seatbox_wl_cap_{hz}hz"
            client = NativeWaylandClient(env=env)
            await client.start()
            stack.push_async_callback(client.close)
            assert client.proc
            daemon_pid = client.proc.pid
            fid = 0

            async def native_capture() -> bytes:
                nonlocal fid
                fid += 1
                return (await client.capture(fid, 1, scale=1.0, quality=75, overlay_cursor=False)).jpeg_bytes

            async def native_click(x: int, y: int) -> None:
                await client.move_abs(x, y)
                await client.button("left", True)
                await client.button("left", False)

            capture, click = native_capture, native_click
        elif backend == "xshm":
            name = "xvfb_xtest_xshm_click_e2e" if clicks else "xvfb_xshm_turbojpeg"
            xshm = await _spawn(stack, env, str(xshm_binary))
            daemon_pid = xshm.pid

            async def shm_capture() -> bytes:
                assert xshm.stdout
                header = await _line(xshm, "CAP 75")
                if not header.startswith("OK "):
                    raise RuntimeError(f"xshm_capture_failed:{header}")
                return await asyncio.wait_for(xshm.stdout.readexactly(int(header.split()[1])), 5)

            async def shm_click(x: int, y: int) -> None:
                if await _line(xshm, f"CLICK {x} {y}") != "OK":
                    raise RuntimeError("xshm_click_failed")

            capture, click = shm_capture, shm_click
        else:
            commands = {
                "grim": (f"grim_jpeg_{hz}hz", ["grim", "-t", "jpeg", "-q", "75", "-"]),
                "import": ("xvfb_import_jpeg", ["import", "-window", "root", "-quality", "75", "jpg:-"]),
                "ffmpeg": ("xvfb_ffmpeg_x11grab", [
                    "ffmpeg", "-loglevel", "error", "-f", "x11grab", "-draw_mouse", "0",
                    "-video_size", f"{width}x{height}", "-i", env.get("DISPLAY", ""),
                    "-frames:v", "1", "-q:v", "6", "-f", "image2pipe", "-vcodec", "mjpeg", "-",
                ]),
            }
            name, command = commands[backend]
            if clicks:
                name = f"xvfb_xdotool_{backend}_click_e2e"

            async def tool_capture() -> bytes:
                return subprocess.check_output(command, env=env, timeout=15)

            async def tool_click(x: int, y: int) -> None:
                subprocess.run(
                    ["xdotool", "mousemove", "--sync", str(x), str(y), "mousedown", "1", "mouseup", "1"],
                    env=env, check=True, timeout=5,
                )

            capture, click = tool_capture, tool_click

        async def measure(benchmark: str, label: str, grab: Capture, send: Click | None = None) -> None:
            await _measure(rows, benchmark, label, width, height, n, server.pid, daemon_pid, scene, grab, send)

        if clicks:
            await measure("click_e2e", name, capture, click)
        else:
            await measure("capture_static", name, capture)
            if backend == "seatbox" and hz == 165:
                baseline = await client.capture_diff(1, 1, quality=75, prev_hash="")

                async def static_diff() -> bytes:
                    nonlocal fid
                    fid += 1
                    diff = await client.capture_diff(fid, 1, quality=75, prev_hash=baseline.frame_hash)
                    if diff.changed or diff.frame_hash != baseline.frame_hash:
                        raise RuntimeError("unexpected_static_change")
                    return diff.jpeg_bytes

                await measure("capture_static_diff", f"seatbox_wl_cap_diff_{hz}hz", static_diff)
            await measure("capture_changing", name, capture)
        if backend == "xshm":
            assert xshm.stdin
            xshm.stdin.write(b"QUIT\n")
            await xshm.stdin.drain()
            if await asyncio.wait_for(xshm.wait(), 3):
                raise RuntimeError("xshm_exit_failed")


async def run_all(n: int, csv_out: Path) -> None:
    rows: list[dict[str, Any]] = []
    stacks = (("seatbox", 165), ("seatbox", 60), ("xshm", 0), ("grim", 165), ("import", 0), ("ffmpeg", 0))
    with tempfile.TemporaryDirectory(prefix="seatbox-bench-") as temp:
        build_dir = Path(temp)
        xshm_binary = _build_xshm_bench(build_dir)
        for width, height in ((1280, 720), (1920, 1080)):
            for backend, hz in stacks:
                await _run_stack(rows, backend, width, height, n, build_dir, xshm_binary, hz=hz)
        for backend, hz in stacks:
            if backend != "grim":
                await _run_stack(rows, backend, 1280, 720, n, build_dir, xshm_binary, hz=hz, clicks=True)

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} raw samples to {csv_out}", flush=True)



def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "_scene":
        _run_gtk_scene(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", type=int, default=50, help="Steady-state samples per stack (>=50 recommended)")
    parser.add_argument("--csv-out", default=str(REPO_ROOT / "docs/benchmarks/seatbox_vs_xvfb_raw.csv"))
    args = parser.parse_args()
    if not 1 <= args.n < 32768:
        parser.error("-n must be 1..32767")
    asyncio.run(run_all(args.n, Path(args.csv_out)))


if __name__ == "__main__":
    main()
