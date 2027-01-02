#!/usr/bin/env python3
"""Self-contained live smoke test for `docker run --rm ghcr.io/zerofd/seatbox`.

Boots an isolated headless Sway seat, launches a real native GTK3 window inside the seat,
connects the compiled C99 `seatbox_wl` daemon, captures real JPEG frames, verifies 0-byte
static CAP_DIFF, clicks the live GTK3 button via Wayland virtual pointer, verifies both the
app click callback and live CAP_DIFF dirty-rect change, sends a keypress + RELEASE_ALL,
and prints verified JSON metrics in under 5 seconds.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "seatbox").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from seatbox import __version__  # noqa: E402
from seatbox.native_client import NativeWaylandClient  # noqa: E402
from seatbox.seat import SeatConfig, SeatManager  # noqa: E402
from seatbox.timing import monotonic_ms  # noqa: E402


def _run_gtk_demo_app(width: int, height: int) -> int:
    """Minimal real native GTK3 Wayland window with a centered clickable target."""
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, Gtk

    window = Gtk.Window(title="seatbox-smoke")
    window.set_decorated(False)
    window.set_default_size(width, height)
    window.fullscreen()

    state = {"clicked": False}
    area = Gtk.DrawingArea()
    area.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
    window.add(area)

    bx0, by0, bw, bh = width // 2 - 180, height // 2 - 60, 360, 120

    def on_draw(_widget, ctx):
        ctx.set_source_rgb(0.06, 0.08, 0.11)
        ctx.paint()
        if state["clicked"]:
            ctx.set_source_rgb(0.18, 0.68, 0.34)
        else:
            ctx.set_source_rgb(0.16, 0.42, 0.84)
        ctx.rectangle(bx0, by0, bw, bh)
        ctx.fill()
        ctx.set_source_rgb(0.95, 0.97, 1.0)
        ctx.set_font_size(24)
        label = "Clicked (seatbox_wl)" if state["clicked"] else "Click target"
        ctx.move_to(bx0 + 36, by0 + 70)
        ctx.show_text(label)

    def on_button_press(widget, event):
        if bx0 <= event.x <= bx0 + bw and by0 <= event.y <= by0 + bh:
            state["clicked"] = True
            widget.queue_draw()
            print("CLICKED", flush=True)

    area.connect("draw", on_draw)
    area.connect("button-press-event", on_button_press)
    window.show_all()
    print("READY", flush=True)
    Gtk.main()
    return 0


async def run_smoke() -> dict[str, object]:
    os.environ.setdefault("WLR_BACKENDS", "headless")
    os.environ.setdefault("WLR_RENDERER", "pixman")
    os.environ.setdefault("WLR_LIBINPUT_NO_DEVICES", "1")

    t_total = time.perf_counter()
    mgr = SeatManager()
    nc: NativeWaylandClient | None = None
    app: asyncio.subprocess.Process | None = None
    try:
        created = mgr.create(SeatConfig(seat_id="docker-smoke", width=1280, height=720, enable_atspi=False, use_gpu=False))
        if not created.get("ok"):
            raise RuntimeError(f"seat_create_failed:{created}")
        seat = mgr.attach("docker-smoke")
        assert seat is not None
        seat.env.setdefault("WLR_RENDERER", "pixman")

        app_env = dict(seat.env)
        app_env["GDK_BACKEND"] = "wayland"
        app_env["NO_AT_BRIDGE"] = "1"
        app = await asyncio.create_subprocess_exec(
            sys.executable, "-B", __file__, "--gui-app", "1280", "720",
            env=app_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        assert app.stdout is not None
        ready_line = await asyncio.wait_for(app.stdout.readline(), timeout=5.0)
        if ready_line.strip() != b"READY":
            raise RuntimeError(f"gtk_demo_failed_to_start:{ready_line!r}")

        nc = NativeWaylandClient(env=seat.env)
        ping = await nc.start()
        if not (nc.has_screencopy and nc.has_pointer and nc.has_keyboard):
            raise RuntimeError(f"missing_wlroots_protocols:{ping}")

        # Let Sway present the initial GTK3 frame, then run warmup + 5 steady-state captures
        await asyncio.sleep(0.15)
        await nc.capture(1, 1, scale=1.0, quality=75, overlay_cursor=False)
        cap_times: list[float] = []
        last_frame = None
        for idx in range(5):
            t0 = monotonic_ms()
            last_frame = await nc.capture(idx + 2, 1, scale=1.0, quality=75, overlay_cursor=False)
            cap_times.append(monotonic_ms() - t0)
        assert last_frame is not None and len(last_frame.jpeg_bytes) > 0

        # Static CAP_DIFF check (must emit 0 JPEG bytes on unchanged GTK3 frame)
        d0 = await nc.capture_diff(10, 1, quality=75, prev_hash="")
        t_diff = monotonic_ms()
        d1 = await nc.capture_diff(11, 1, quality=75, prev_hash=d0.frame_hash)
        diff_ms = round(monotonic_ms() - t_diff, 2)
        if d1.changed or len(d1.jpeg_bytes) != 0:
            raise RuntimeError(f"static_cap_diff_unexpected:changed={d1.changed},bytes={len(d1.jpeg_bytes)}")

        # Click the live GTK3 button via virtual pointer and verify BOTH app callback + pixel CAP_DIFF
        t_in = monotonic_ms()
        await nc.move_abs(640, 360)
        await nc.button("left", True)
        await nc.button("left", False)
        clicked_line = await asyncio.wait_for(app.stdout.readline(), timeout=3.0)
        gui_button_clicked = clicked_line.strip() == b"CLICKED"
        if not gui_button_clicked:
            raise RuntimeError(f"gtk_button_click_missed:{clicked_line!r}")

        diff_after = None
        deadline = monotonic_ms() + 1500.0
        frame_id = 12
        while monotonic_ms() < deadline:
            frame_id += 1
            cand = await nc.capture_diff(frame_id, 1, quality=75, prev_hash=d0.frame_hash)
            if cand.changed and len(cand.jpeg_bytes) > 0:
                diff_after = cand
                break
        if diff_after is None:
            raise RuntimeError("cap_diff_did_not_detect_gtk_redraw")
        click_to_diff_ms = round(monotonic_ms() - t_in, 2)

        await nc.key(28, True)   # KEY_ENTER
        await nc.key(28, False)
        rel = await nc.release_all()

        return {
            "ok": True,
            "version": __version__,
            "seat_backend": seat.backend,
            "gui_app": "gtk3-wayland",
            "gui_button_clicked": gui_button_clicked,
            "resolution": f"{nc.width}x{nc.height}",
            "protocols": {
                "screencopy": nc.has_screencopy,
                "virtual_pointer": nc.has_pointer,
                "virtual_keyboard": nc.has_keyboard,
            },
            "seat_boot_ms": seat.boot_ms,
            "capture_p50_ms": round(statistics.median(cap_times), 2),
            "jpeg_bytes": len(last_frame.jpeg_bytes),
            "diff_ms": diff_ms,
            "diff_bytes": len(d1.jpeg_bytes),
            "click_to_diff_ms": click_to_diff_ms,
            "diff_after_click_changed": diff_after.changed,
            "diff_after_click_bytes": len(diff_after.jpeg_bytes),
            "diff_after_click_bbox": list(diff_after.diff_bbox) if diff_after.diff_bbox else None,
            "released_on_cleanup": {"buttons": rel.get("buttons", 0), "keys": rel.get("keys", 0)},
            "total_elapsed_s": round(time.perf_counter() - t_total, 2),
        }
    finally:
        if nc is not None:
            await nc.close()
        if app is not None and app.returncode is None:
            try:
                os.killpg(app.pid, 15)
                await asyncio.wait_for(app.wait(), timeout=2.0)
            except (ProcessLookupError, OSError, TimeoutError):
                try:
                    os.killpg(app.pid, 9)
                except (ProcessLookupError, OSError):
                    pass
        mgr.stop("docker-smoke")


def main() -> int:
    if len(sys.argv) >= 4 and sys.argv[1] == "--gui-app":
        return _run_gtk_demo_app(int(sys.argv[2]), int(sys.argv[3]))
    try:
        res = asyncio.run(run_smoke())
        print(json.dumps(res, indent=2), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
