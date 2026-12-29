#!/usr/bin/env python3
"""Reproducible head-to-head benchmark:
  seatbox_wl (Headless Sway 165Hz & 60Hz) vs grim vs persistent XShmGetImage+XTest (C99)
  vs Xvfb + import vs Xvfb + ffmpeg x11grab.

Measures on the exact same live GTK3 scene at 1280x720 and 1920x1080 (N >= 50 steady-state samples):
  1. Full-frame capture latency (p50 / p95 / p99 ms) & output JPEG bytes
  2. Static-screen dirty-rect no-op (seatbox_wl CAP_DIFF: 0 JPEG bytes vs full re-encode)
  3. End-to-end click -> compositor/X11 redraw -> verified pixel change latency (1280x720, N >= 50)
  4. Resident memory (VmRSS MB) & CPU time (user+sys ms per 50 frames)

Writes raw per-sample CSV to docs/benchmarks/seatbox_vs_xvfb_raw.csv.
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
import statistics
import subprocess
import sys
import tempfile
import time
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


def _find_free_x_display(start: int = 81) -> int:
    for d in range(start, start + 50):
        if not Path(f"/tmp/.X{d}-lock").exists() and not Path(f"/tmp/.X11-unix/X{d}").exists():
            return d
    raise RuntimeError("no_free_x_display")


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
    from gi.repository import Gdk, Gtk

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

    def draw(_widget, ctx):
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
                        ctx.rectangle(x + 22, ry + 6, (cw - 60) * (0.35 + 0.05 * ((row * 3 + i) % 10)), 10)
                        ctx.fill()
            ctx.set_source_rgb(0.92, 0.95, 0.98)
            ctx.set_font_size(22)
            ctx.move_to(44, 60)
            ctx.show_text(f"seatbox benchmark scene  |  {width}x{height}  |  deterministic GTK3 canvas")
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
        print("hit", flush=True)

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


def _start_sway(runtime: Path, width: int, height: int, refresh_hz: int) -> tuple[subprocess.Popen[Any], dict[str, str]]:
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
    deadline = time.monotonic() + 5.0
    sock: Path | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"sway_exited:{proc.returncode}")
        socks = [p for p in sorted(runtime.glob("wayland-[0-9]*")) if not p.name.endswith(".lock")]
        if socks:
            sock = socks[0]
            break
        time.sleep(0.02)
    if sock is None:
        raise RuntimeError("sway_socket_timeout")
    env["WAYLAND_DISPLAY"] = sock.name
    ipc = next(runtime.glob("sway-ipc.*.sock"))
    env["SWAYSOCK"] = str(ipc)
    mode_cmd = f"output HEADLESS-1 mode --custom {width}x{height}@{refresh_hz}Hz"
    subprocess.run(["swaymsg", "-s", str(ipc), "-r", mode_cmd], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    outs = json.loads(subprocess.check_output(["swaymsg", "-s", str(ipc), "-t", "get_outputs"], timeout=5))
    cm = outs[0]["current_mode"]
    if cm["width"] != width or cm["height"] != height or cm["refresh"] != refresh_hz * 1000:
        raise RuntimeError(f"unexpected_sway_mode:{cm}")
    return proc, env


def _start_xvfb(width: int, height: int) -> tuple[subprocess.Popen[Any], dict[str, str], str]:
    disp_num = _find_free_x_display()
    disp = f":{disp_num}"
    env = dict(os.environ)
    for k in ("WAYLAND_DISPLAY", "WAYLAND_SOCKET", "SWAYSOCK", "HYPRLAND_INSTANCE_SIGNATURE"):
        env.pop(k, None)
    env.update(DISPLAY=disp, GDK_BACKEND="x11", NO_AT_BRIDGE="1")
    proc = subprocess.Popen(
        ["Xvfb", disp, "-screen", "0", f"{width}x{height}x24", "-nolisten", "tcp"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    sock = Path(f"/tmp/.X11-unix/X{disp_num}")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not sock.exists():
        time.sleep(0.02)
    if not sock.exists():
        raise RuntimeError("xvfb_socket_timeout")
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


def _xshm_capture(proc: subprocess.Popen[bytes], quality: int = 75) -> bytes:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(f"CAP {quality}\n".encode("ascii"))
    proc.stdin.flush()
    hdr = proc.stdout.readline().decode("ascii", errors="replace").strip()
    if not hdr.startswith("OK "):
        raise RuntimeError(f"xshm_cap_failed:{hdr}")
    nbytes = int(hdr.split()[1])
    data = proc.stdout.read(nbytes)
    if len(data) != nbytes:
        raise RuntimeError(f"xshm_short_read:{len(data)}/{nbytes}")
    return data


def _xshm_click(proc: subprocess.Popen[bytes], x: int, y: int) -> None:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(f"CLICK {x} {y}\n".encode("ascii"))
    proc.stdin.flush()
    hdr = proc.stdout.readline().decode("ascii", errors="replace").strip()
    if hdr != "OK":
        raise RuntimeError(f"xshm_click_failed:{hdr}")


async def bench_sway_captures(
    width: int, height: int, refresh_hz: int, n: int, rows: list[dict[str, Any]], *, include_grim: bool
) -> None:
    res_label = f"{width}x{height}"
    with tempfile.TemporaryDirectory(prefix="seatbox-b-") as rt:
        sway_proc, env = _start_sway(Path(rt), width, height, refresh_hz)
        scene_proc = subprocess.Popen(
            [sys.executable, "-B", __file__, "_scene", "static", str(width), str(height), "45"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        nc = NativeWaylandClient(env=env)
        try:
            await asyncio.sleep(0.55)
            if scene_proc.poll() is not None:
                raise RuntimeError(f"sway_scene_exited:{scene_proc.returncode}")
            await nc.start()
            assert nc.proc is not None and nc.proc.pid is not None
            wl_pid = nc.proc.pid

            # Warmup 5 full frames
            for i in range(5):
                await nc.capture(i + 1, 1, scale=1.0, quality=75, overlay_cursor=False)

            # 1. seatbox_wl CAP (full-frame JPEG q75, scale=1.0)
            sway_cpu0 = _read_proc_cpu_ms(sway_proc.pid)
            wl_cpu0 = _read_proc_cpu_ms(wl_pid)
            cap_samples: list[tuple[float, int]] = []
            for i in range(n):
                t0 = monotonic_ms()
                f = await nc.capture(100 + i, 1, scale=1.0, quality=75, overlay_cursor=False)
                dt = monotonic_ms() - t0
                cap_samples.append((dt, len(f.jpeg_bytes)))
            cpu_50f = round(((_read_proc_cpu_ms(sway_proc.pid) - sway_cpu0) + (_read_proc_cpu_ms(wl_pid) - wl_cpu0)) * (50.0 / n), 2)
            srv_rss = _read_rss_mb(sway_proc.pid)
            dmn_rss = _read_rss_mb(wl_pid)
            stack_name = f"seatbox_wl_cap_{refresh_hz}hz"
            for idx, (dt, nbytes) in enumerate(cap_samples, 1):
                rows.append({
                    "benchmark": "capture_full",
                    "stack": stack_name,
                    "resolution": res_label,
                    "sample_idx": idx,
                    "latency_ms": round(dt, 3),
                    "output_bytes": nbytes,
                    "changed": 1,
                    "server_rss_mb": srv_rss,
                    "daemon_rss_mb": dmn_rss,
                    "cpu_50f_ms": cpu_50f,
                })
            print(
                f"  {stack_name:28s} {res_label}: p50={statistics.median(x[0] for x in cap_samples):.2f} ms "
                f"p95={_percentile(sorted(x[0] for x in cap_samples), 0.95):.2f} ms "
                f"bytes={int(statistics.median(x[1] for x in cap_samples))} rss={srv_rss}+{dmn_rss} MB cpu50={cpu_50f} ms",
                flush=True,
            )

            # 2. seatbox_wl CAP_DIFF (static screen -> 0 JPEG bytes)
            if refresh_hz == 165:
                f0 = await nc.capture_diff(1000, 1, quality=75, prev_hash="")
                prev_h = f0.frame_hash
                sway_cpu0 = _read_proc_cpu_ms(sway_proc.pid)
                wl_cpu0 = _read_proc_cpu_ms(wl_pid)
                diff_samples: list[tuple[float, int, int]] = []
                for i in range(n):
                    t0 = monotonic_ms()
                    fd = await nc.capture_diff(1001 + i, 1, quality=75, prev_hash=prev_h)
                    dt = monotonic_ms() - t0
                    diff_samples.append((dt, len(fd.jpeg_bytes), 1 if fd.changed else 0))
                    prev_h = fd.frame_hash
                cpu_50f_d = round(((_read_proc_cpu_ms(sway_proc.pid) - sway_cpu0) + (_read_proc_cpu_ms(wl_pid) - wl_cpu0)) * (50.0 / n), 2)
                srv_rss_d = _read_rss_mb(sway_proc.pid)
                dmn_rss_d = _read_rss_mb(wl_pid)
                for idx, (dt, nbytes, chg) in enumerate(diff_samples, 1):
                    rows.append({
                        "benchmark": "capture_static_diff",
                        "stack": "seatbox_wl_cap_diff_165hz",
                        "resolution": res_label,
                        "sample_idx": idx,
                        "latency_ms": round(dt, 3),
                        "output_bytes": nbytes,
                        "changed": chg,
                        "server_rss_mb": srv_rss_d,
                        "daemon_rss_mb": dmn_rss_d,
                        "cpu_50f_ms": cpu_50f_d,
                    })
                print(
                    f"  {'seatbox_wl_cap_diff_165hz':28s} {res_label}: p50={statistics.median(x[0] for x in diff_samples):.2f} ms "
                    f"bytes={int(statistics.median(x[1] for x in diff_samples))} unchanged={sum(1 for x in diff_samples if x[1] == 0)}/{n} cpu50={cpu_50f_d} ms",
                    flush=True,
                )

            # 3. grim baseline on the exact same headless Sway compositor
            if include_grim:
                for _ in range(3):
                    subprocess.run(["grim", "-t", "jpeg", "-q", "75", "-"], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
                sway_cpu0 = _read_proc_cpu_ms(sway_proc.pid)
                child_cpu0 = _children_cpu_ms()
                grim_samples: list[tuple[float, int]] = []
                for _ in range(n):
                    t0 = monotonic_ms()
                    r = subprocess.run(["grim", "-t", "jpeg", "-q", "75", "-"], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
                    dt = monotonic_ms() - t0
                    grim_samples.append((dt, len(r.stdout)))
                cpu_50f_g = round(((_read_proc_cpu_ms(sway_proc.pid) - sway_cpu0) + (_children_cpu_ms() - child_cpu0)) * (50.0 / n), 2)
                srv_rss_g = _read_rss_mb(sway_proc.pid)
                stack_g = f"grim_jpeg_{refresh_hz}hz"
                for idx, (dt, nbytes) in enumerate(grim_samples, 1):
                    rows.append({
                        "benchmark": "capture_full",
                        "stack": stack_g,
                        "resolution": res_label,
                        "sample_idx": idx,
                        "latency_ms": round(dt, 3),
                        "output_bytes": nbytes,
                        "changed": 1,
                        "server_rss_mb": srv_rss_g,
                        "daemon_rss_mb": 0.0,
                        "cpu_50f_ms": cpu_50f_g,
                    })
                print(
                    f"  {stack_g:28s} {res_label}: p50={statistics.median(x[0] for x in grim_samples):.2f} ms "
                    f"p95={_percentile(sorted(x[0] for x in grim_samples), 0.95):.2f} ms "
                    f"bytes={int(statistics.median(x[1] for x in grim_samples))} rss={srv_rss_g} MB cpu50={cpu_50f_g} ms",
                    flush=True,
                )
        finally:
            await nc.close()
            _kill_pg(scene_proc)
            _kill_pg(sway_proc)


def bench_xvfb_captures(width: int, height: int, n: int, rows: list[dict[str, Any]], xshm_bin: Path) -> None:
    res_label = f"{width}x{height}"
    xvfb_proc, env, disp = _start_xvfb(width, height)
    scene_proc = subprocess.Popen(
        [sys.executable, "-B", __file__, "_scene", "static", str(width), str(height), "45"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    xshm_proc: subprocess.Popen[bytes] | None = None
    try:
        time.sleep(0.65)
        if scene_proc.poll() is not None:
            raise RuntimeError(f"xvfb_scene_exited:{scene_proc.returncode}")

        # 0. Persistent C99 XShmGetImage + libturbojpeg (steelman X11 daemon)
        xshm_proc = subprocess.Popen(
            [str(xshm_bin)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        for _ in range(5):
            _xshm_capture(xshm_proc, 75)
        x_cpu0 = _read_proc_cpu_ms(xvfb_proc.pid)
        d_cpu0 = _read_proc_cpu_ms(xshm_proc.pid)
        xshm_samples: list[tuple[float, int]] = []
        for _ in range(n):
            t0 = monotonic_ms()
            jb = _xshm_capture(xshm_proc, 75)
            dt = monotonic_ms() - t0
            xshm_samples.append((dt, len(jb)))
        cpu_50f_x = round(((_read_proc_cpu_ms(xvfb_proc.pid) - x_cpu0) + (_read_proc_cpu_ms(xshm_proc.pid) - d_cpu0)) * (50.0 / n), 2)
        srv_rss_x = _read_rss_mb(xvfb_proc.pid)
        dmn_rss_x = _read_rss_mb(xshm_proc.pid)
        for idx, (dt, nbytes) in enumerate(xshm_samples, 1):
            rows.append({
                "benchmark": "capture_full",
                "stack": "xvfb_xshm_turbojpeg",
                "resolution": res_label,
                "sample_idx": idx,
                "latency_ms": round(dt, 3),
                "output_bytes": nbytes,
                "changed": 1,
                "server_rss_mb": srv_rss_x,
                "daemon_rss_mb": dmn_rss_x,
                "cpu_50f_ms": cpu_50f_x,
            })
        print(
            f"  {'xvfb_xshm_turbojpeg':28s} {res_label}: p50={statistics.median(x[0] for x in xshm_samples):.2f} ms "
            f"p95={_percentile(sorted(x[0] for x in xshm_samples), 0.95):.2f} ms "
            f"bytes={int(statistics.median(x[1] for x in xshm_samples))} rss={srv_rss_x}+{dmn_rss_x} MB cpu50={cpu_50f_x} ms",
            flush=True,
        )
        if xshm_proc.stdin is not None:
            xshm_proc.stdin.write(b"QUIT\n")
            xshm_proc.stdin.flush()
        xshm_proc.wait(timeout=2.0)
        xshm_proc = None

        # 1. Xvfb + ImageMagick import (JPEG q75)
        for _ in range(3):
            subprocess.run(["import", "-window", "root", "-quality", "75", "jpg:-"], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
        x_cpu0 = _read_proc_cpu_ms(xvfb_proc.pid)
        c_cpu0 = _children_cpu_ms()
        imp_samples: list[tuple[float, int]] = []
        for _ in range(n):
            t0 = monotonic_ms()
            r = subprocess.run(["import", "-window", "root", "-quality", "75", "jpg:-"], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
            dt = monotonic_ms() - t0
            imp_samples.append((dt, len(r.stdout)))
        cpu_50f_i = round(((_read_proc_cpu_ms(xvfb_proc.pid) - x_cpu0) + (_children_cpu_ms() - c_cpu0)) * (50.0 / n), 2)
        srv_rss_i = _read_rss_mb(xvfb_proc.pid)
        for idx, (dt, nbytes) in enumerate(imp_samples, 1):
            rows.append({
                "benchmark": "capture_full",
                "stack": "xvfb_import_jpeg",
                "resolution": res_label,
                "sample_idx": idx,
                "latency_ms": round(dt, 3),
                "output_bytes": nbytes,
                "changed": 1,
                "server_rss_mb": srv_rss_i,
                "daemon_rss_mb": 0.0,
                "cpu_50f_ms": cpu_50f_i,
            })
        print(
            f"  {'xvfb_import_jpeg':28s} {res_label}: p50={statistics.median(x[0] for x in imp_samples):.2f} ms "
            f"p95={_percentile(sorted(x[0] for x in imp_samples), 0.95):.2f} ms "
            f"bytes={int(statistics.median(x[1] for x in imp_samples))} rss={srv_rss_i} MB cpu50={cpu_50f_i} ms",
            flush=True,
        )

        # 2. Xvfb + ffmpeg x11grab single-frame JPEG
        ff_cmd = [
            "ffmpeg", "-loglevel", "error", "-f", "x11grab",
            "-video_size", f"{width}x{height}", "-i", disp,
            "-frames:v", "1", "-q:v", "6", "-f", "image2pipe", "-vcodec", "mjpeg", "-",
        ]
        for _ in range(3):
            subprocess.run(ff_cmd, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
        x_cpu0 = _read_proc_cpu_ms(xvfb_proc.pid)
        c_cpu0 = _children_cpu_ms()
        ff_samples: list[tuple[float, int]] = []
        for _ in range(n):
            t0 = monotonic_ms()
            r = subprocess.run(ff_cmd, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
            dt = monotonic_ms() - t0
            ff_samples.append((dt, len(r.stdout)))
        cpu_50f_f = round(((_read_proc_cpu_ms(xvfb_proc.pid) - x_cpu0) + (_children_cpu_ms() - c_cpu0)) * (50.0 / n), 2)
        srv_rss_f = _read_rss_mb(xvfb_proc.pid)
        for idx, (dt, nbytes) in enumerate(ff_samples, 1):
            rows.append({
                "benchmark": "capture_full",
                "stack": "xvfb_ffmpeg_x11grab",
                "resolution": res_label,
                "sample_idx": idx,
                "latency_ms": round(dt, 3),
                "output_bytes": nbytes,
                "changed": 1,
                "server_rss_mb": srv_rss_f,
                "daemon_rss_mb": 0.0,
                "cpu_50f_ms": cpu_50f_f,
            })
        print(
            f"  {'xvfb_ffmpeg_x11grab':28s} {res_label}: p50={statistics.median(x[0] for x in ff_samples):.2f} ms "
            f"p95={_percentile(sorted(x[0] for x in ff_samples), 0.95):.2f} ms "
            f"bytes={int(statistics.median(x[1] for x in ff_samples))} rss={srv_rss_f} MB cpu50={cpu_50f_f} ms",
            flush=True,
        )
    finally:
        _kill_pg(xshm_proc)
        _kill_pg(scene_proc)
        _kill_pg(xvfb_proc)


async def bench_sway_click_e2e(refresh_hz: int, n: int, rows: list[dict[str, Any]]) -> None:
    width, height = 1280, 720
    with tempfile.TemporaryDirectory(prefix="seatbox-c-") as rt:
        sway_proc, env = _start_sway(Path(rt), width, height, refresh_hz)
        app = await asyncio.create_subprocess_exec(
            sys.executable, "-B", __file__, "_scene", "target", str(width), str(height), "45",
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        nc = NativeWaylandClient(env=env)
        try:
            await asyncio.sleep(0.6)
            await nc.start()
            assert nc.proc is not None and nc.proc.pid is not None
            wl_pid = nc.proc.pid
            frame_id = 1
            frame = await nc.capture(frame_id, 1, scale=1.0, quality=75, overlay_cursor=False)
            assert app.stdout is not None

            samples: list[tuple[float, int]] = []
            sway_cpu0 = _read_proc_cpu_ms(sway_proc.pid)
            wl_cpu0 = _read_proc_cpu_ms(wl_pid)
            for i in range(n + 2):
                pos = _detect_red_box_px(frame.jpeg_bytes)
                if pos is None:
                    raise RuntimeError(f"sway_target_missing_at_{i}")
                px = int(round(pos[0]))
                py = int(round(pos[1]))
                prev_hash = frame.frame_hash

                t0 = monotonic_ms()
                await nc.move_abs(px, py)
                await nc.button("left", True)
                await nc.button("left", False)
                hit = await asyncio.wait_for(app.stdout.readline(), timeout=2.0)
                if hit != b"hit\n":
                    raise RuntimeError(f"sway_click_miss:{hit!r}")
                # Poll compositor until pixel change is visible
                deadline = monotonic_ms() + 1000.0
                while True:
                    frame_id += 1
                    frame = await nc.capture(frame_id, 1, scale=1.0, quality=75, overlay_cursor=False)
                    if frame.frame_hash != prev_hash:
                        break
                    if monotonic_ms() > deadline:
                        raise RuntimeError("sway_pixel_change_timeout")
                dt = monotonic_ms() - t0
                if i >= 2:
                    samples.append((dt, len(frame.jpeg_bytes)))
            cpu_50f = round(((_read_proc_cpu_ms(sway_proc.pid) - sway_cpu0) + (_read_proc_cpu_ms(wl_pid) - wl_cpu0)) * (50.0 / (n + 2)), 2)
            srv_rss = _read_rss_mb(sway_proc.pid)
            dmn_rss = _read_rss_mb(wl_pid)
            stack_name = f"seatbox_wl_click_e2e_{refresh_hz}hz"
            for idx, (dt, nbytes) in enumerate(samples, 1):
                rows.append({
                    "benchmark": "click_e2e",
                    "stack": stack_name,
                    "resolution": "1280x720",
                    "sample_idx": idx,
                    "latency_ms": round(dt, 3),
                    "output_bytes": nbytes,
                    "changed": 1,
                    "server_rss_mb": srv_rss,
                    "daemon_rss_mb": dmn_rss,
                    "cpu_50f_ms": cpu_50f,
                })
            print(
                f"  {stack_name:28s} 1280x720: p50={statistics.median(x[0] for x in samples):.2f} ms "
                f"p95={_percentile(sorted(x[0] for x in samples), 0.95):.2f} ms rss={srv_rss}+{dmn_rss} MB cpu50={cpu_50f} ms",
                flush=True,
            )
        finally:
            await nc.close()
            if app.returncode is None:
                try:
                    os.killpg(app.pid, 15)
                    await asyncio.wait_for(app.wait(), timeout=2.0)
                except (ProcessLookupError, OSError, TimeoutError):
                    try:
                        os.killpg(app.pid, 9)
                    except (ProcessLookupError, OSError):
                        pass
            _kill_pg(sway_proc)


def bench_xvfb_xshm_click_e2e(n: int, rows: list[dict[str, Any]], xshm_bin: Path) -> None:
    width, height = 1280, 720
    xvfb_proc, env, _disp = _start_xvfb(width, height)
    app = subprocess.Popen(
        [sys.executable, "-B", __file__, "_scene", "target", str(width), str(height), "45"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    xshm_proc: subprocess.Popen[bytes] | None = None
    try:
        time.sleep(0.75)
        assert app.stdout is not None
        xshm_proc = subprocess.Popen(
            [str(xshm_bin)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        frame = _xshm_capture(xshm_proc, 75)
        x_cpu0 = _read_proc_cpu_ms(xvfb_proc.pid)
        d_cpu0 = _read_proc_cpu_ms(xshm_proc.pid)
        samples: list[tuple[float, int]] = []
        for i in range(n + 2):
            pos = _detect_red_box_px(frame)
            if pos is None:
                raise RuntimeError(f"xshm_target_missing_at_{i}")
            t0 = monotonic_ms()
            _xshm_click(xshm_proc, int(round(pos[0])), int(round(pos[1])))
            hit = app.stdout.readline()
            if hit != b"hit\n":
                raise RuntimeError(f"xshm_click_miss:{hit!r}")
            deadline = monotonic_ms() + 2000.0
            while True:
                nxt = _xshm_capture(xshm_proc, 75)
                npos = _detect_red_box_px(nxt)
                if npos is not None and (abs(npos[0] - pos[0]) > 40 or abs(npos[1] - pos[1]) > 40):
                    frame = nxt
                    break
                if monotonic_ms() > deadline:
                    raise RuntimeError("xshm_pixel_change_timeout")
            dt = monotonic_ms() - t0
            if i >= 2:
                samples.append((dt, len(frame)))
        cpu_50f = round(((_read_proc_cpu_ms(xvfb_proc.pid) - x_cpu0) + (_read_proc_cpu_ms(xshm_proc.pid) - d_cpu0)) * (50.0 / (n + 2)), 2)
        srv_rss = _read_rss_mb(xvfb_proc.pid)
        dmn_rss = _read_rss_mb(xshm_proc.pid)
        stack_name = "xvfb_xtest_xshm_click_e2e"
        for idx, (dt, nbytes) in enumerate(samples, 1):
            rows.append({
                "benchmark": "click_e2e",
                "stack": stack_name,
                "resolution": "1280x720",
                "sample_idx": idx,
                "latency_ms": round(dt, 3),
                "output_bytes": nbytes,
                "changed": 1,
                "server_rss_mb": srv_rss,
                "daemon_rss_mb": dmn_rss,
                "cpu_50f_ms": cpu_50f,
            })
        print(
            f"  {stack_name:28s} 1280x720: p50={statistics.median(x[0] for x in samples):.2f} ms "
            f"p95={_percentile(sorted(x[0] for x in samples), 0.95):.2f} ms rss={srv_rss}+{dmn_rss} MB cpu50={cpu_50f} ms",
            flush=True,
        )
        if xshm_proc.stdin is not None:
            xshm_proc.stdin.write(b"QUIT\n")
            xshm_proc.stdin.flush()
        xshm_proc.wait(timeout=2.0)
        xshm_proc = None
    finally:
        _kill_pg(xshm_proc)
        _kill_pg(app)
        _kill_pg(xvfb_proc)


def bench_xvfb_click_e2e(capture_tool: str, n: int, rows: list[dict[str, Any]]) -> None:
    width, height = 1280, 720
    xvfb_proc, env, disp = _start_xvfb(width, height)
    app = subprocess.Popen(
        [sys.executable, "-B", __file__, "_scene", "target", str(width), str(height), "45"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        time.sleep(0.75)
        assert app.stdout is not None

        def grab() -> bytes:
            if capture_tool == "import":
                r = subprocess.run(["import", "-window", "root", "-quality", "75", "jpg:-"], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
                return r.stdout
            r = subprocess.run(
                [
                    "ffmpeg", "-loglevel", "error", "-f", "x11grab",
                    "-video_size", f"{width}x{height}", "-i", disp,
                    "-frames:v", "1", "-q:v", "6", "-f", "image2pipe", "-vcodec", "mjpeg", "-",
                ],
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            return r.stdout

        frame = grab()
        x_cpu0 = _read_proc_cpu_ms(xvfb_proc.pid)
        c_cpu0 = _children_cpu_ms()
        samples: list[tuple[float, int]] = []
        for i in range(n + 2):
            pos = _detect_red_box_px(frame)
            if pos is None:
                raise RuntimeError(f"xvfb_target_missing_at_{i}")
            t0 = monotonic_ms()
            subprocess.run(
                ["xdotool", "mousemove", "--sync", str(int(round(pos[0]))), str(int(round(pos[1]))), "click", "1"],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            hit = app.stdout.readline()
            if hit != b"hit\n":
                raise RuntimeError(f"xvfb_click_miss:{hit!r}")
            deadline = monotonic_ms() + 2000.0
            while True:
                nxt = grab()
                npos = _detect_red_box_px(nxt)
                if npos is not None and (abs(npos[0] - pos[0]) > 40 or abs(npos[1] - pos[1]) > 40):
                    frame = nxt
                    break
                if monotonic_ms() > deadline:
                    raise RuntimeError("xvfb_pixel_change_timeout")
            dt = monotonic_ms() - t0
            if i >= 2:
                samples.append((dt, len(frame)))
        cpu_50f = round(((_read_proc_cpu_ms(xvfb_proc.pid) - x_cpu0) + (_children_cpu_ms() - c_cpu0)) * (50.0 / (n + 2)), 2)
        srv_rss = _read_rss_mb(xvfb_proc.pid)
        stack_name = f"xvfb_xdotool_{capture_tool}_click_e2e"
        for idx, (dt, nbytes) in enumerate(samples, 1):
            rows.append({
                "benchmark": "click_e2e",
                "stack": stack_name,
                "resolution": "1280x720",
                "sample_idx": idx,
                "latency_ms": round(dt, 3),
                "output_bytes": nbytes,
                "changed": 1,
                "server_rss_mb": srv_rss,
                "daemon_rss_mb": 0.0,
                "cpu_50f_ms": cpu_50f,
            })
        print(
            f"  {stack_name:28s} 1280x720: p50={statistics.median(x[0] for x in samples):.2f} ms "
            f"p95={_percentile(sorted(x[0] for x in samples), 0.95):.2f} ms rss={srv_rss} MB cpu50={cpu_50f} ms",
            flush=True,
        )
    finally:
        _kill_pg(app)
        _kill_pg(xvfb_proc)


async def run_all(n: int, csv_out: Path) -> None:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="seatbox-xshm-") as build_dir:
        xshm_bin = _build_xshm_bench(Path(build_dir))
        for width, height in ((1280, 720), (1920, 1080)):
            print(f"=== Full-frame & static diff captures @ {width}x{height} (N={n}) ===", flush=True)
            await bench_sway_captures(width, height, 165, n, rows, include_grim=True)
            await bench_sway_captures(width, height, 60, n, rows, include_grim=False)
            bench_xvfb_captures(width, height, n, rows, xshm_bin)

        print(f"=== End-to-end click -> redraw -> verified pixel change @ 1280x720 (N={n}) ===", flush=True)
        await bench_sway_click_e2e(165, n, rows)
        await bench_sway_click_e2e(60, n, rows)
        bench_xvfb_xshm_click_e2e(n, rows, xshm_bin)
        bench_xvfb_click_e2e("import", n, rows)
        bench_xvfb_click_e2e("ffmpeg", n, rows)

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "benchmark",
        "stack",
        "resolution",
        "sample_idx",
        "latency_ms",
        "output_bytes",
        "changed",
        "server_rss_mb",
        "daemon_rss_mb",
        "cpu_50f_ms",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} raw samples to {csv_out}", flush=True)


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "_scene":
        _run_gtk_scene(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", type=int, default=50, help="Steady-state samples per stack (>=50 recommended)")
    parser.add_argument("--csv-out", default=str(REPO_ROOT / "docs/benchmarks/seatbox_vs_xvfb_raw.csv"))
    args = parser.parse_args()
    if args.n < 1:
        parser.error("-n must be >= 1")
    asyncio.run(run_all(args.n, Path(args.csv_out)))


if __name__ == "__main__":
    main()
