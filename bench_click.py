"""Run pixel-to-click trials only inside a private headless Sway compositor."""
import argparse
import asyncio
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from bench_latency import report
from skydive.agent import SkydiveAgent
from skydive.timing import monotonic_ms


def target():
    if not os.environ.get("SKYDIVE_TEST_DISPLAY") == os.environ.get("WAYLAND_DISPLAY") or not os.environ.get("SKYDIVE_TEST_DISPLAY"):
        raise RuntimeError("Private benchmark display required")
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk, Gdk

    window = Gtk.Window()
    window.fullscreen()
    area = Gtk.DrawingArea()
    window.add(area)
    area.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
    rng = random.Random(45)
    point = (200, 200)

    def draw(widget, ctx):
        ctx.set_source_rgb(0, 0, 0)
        ctx.paint()
        ctx.set_source_rgb(1, 0, 0)
        ctx.rectangle(point[0]-30, point[1]-30, 60, 60)
        ctx.fill()

    def click(widget, event):
        nonlocal point
        if abs(event.x-point[0]) > 30 or abs(event.y-point[1]) > 30:
            print("miss", flush=True)
            return
        x, y = point
        while abs(point[0]-x) < 90 and abs(point[1]-y) < 90:
            point = rng.randrange(60, widget.get_allocated_width()-60), rng.randrange(60, widget.get_allocated_height()-60)
        widget.queue_draw()
        print("hit", flush=True)

    area.connect("draw", draw)
    area.connect("button-press-event", click)
    window.show_all()
    Gtk.main()


async def check_encoder(agent):
    """Exercise exact JPEG reuse on the stationary target before timing clicks."""
    async def capture(x=100, quality=75, scale=.6667):
        return await agent.client.capture(
            agent.fence.next_frame_id(), agent.fence.generation, scale=scale,
            quality=quality, cursor_x=x, cursor_y=120, overlay_cursor=False,
        )

    initial = await capture()
    times = []
    for _ in range(30):
        repeat = await capture()
        if repeat.jpeg_bytes != initial.jpeg_bytes:
            raise RuntimeError("Stationary frame changed")
        times.append(repeat.enc_ms)
    report("stationary_frame_processing", times)
    moved = await capture(x=300)
    if moved.frame_hash != initial.frame_hash or moved.jpeg_bytes == initial.jpeg_bytes:
        raise RuntimeError("Incorrect cursor or pre-cursor hash")
    if (await capture(x=300, quality=40)).jpeg_bytes == moved.jpeg_bytes:
        raise RuntimeError("Quality change ignored")
    if (await capture(scale=1)).width == initial.width:
        raise RuntimeError("Scale change ignored")
    await agent.client.capture_region(agent.fence.next_frame_id(), agent.fence.generation,
                                      0, 0, 128, 128)
    if (await capture()).jpeg_bytes != initial.jpeg_bytes:
        raise RuntimeError("Failed to reproduce original frame after crop")


async def trials(pipe, count):
    from PIL import Image, ImageChops
    agent = SkydiveAgent()
    await agent.start()
    try:
        await check_encoder(agent)
        frame = await agent.capture_frame()
        samples = []
        for i in range(count + 1):
            start = monotonic_ms()
            r, g, b = Image.open(io.BytesIO(frame.jpeg_bytes)).convert("RGB").split()
            box = ImageChops.subtract(r, g).point(lambda p: 255 if p > 175 else 0).getbbox()
            if not box:
                raise RuntimeError("missing target")
            x, y, right, bottom = box
            res = await agent.executor.execute(dict(type="click", x=500*(x+right)/frame.width,
                                                    y=500*(y+bottom)/frame.height))
            assert res["ok"], res
            prev = frame.frame_hash
            frame = await agent.settle_after_action(prev)
            elapsed = monotonic_ms() - start
            hit = await asyncio.wait_for(pipe.readline(), 2)
            if hit != b"hit\n" or frame.frame_hash == prev:
                raise RuntimeError((i, hit, "unchanged" if frame.frame_hash == prev else "changed"))
            samples.append(elapsed)
        report("verified_click_to_next_frame_including_detection", samples[1:])
    finally:
        await agent.close()


async def main(count=100, refresh=None):
    with tempfile.TemporaryDirectory(prefix="skydive-test-") as runtime:
        for key in ("DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET", "SWAYSOCK", "HYPRLAND_INSTANCE_SIGNATURE"):
            os.environ.pop(key, None)
        os.environ.update(XDG_RUNTIME_DIR=runtime, WLR_BACKENDS="headless", WLR_RENDERER="pixman",
                          GDK_BACKEND="wayland", NO_AT_BRIDGE="1", WLR_LIBINPUT_NO_DEVICES="1")
        with subprocess.Popen(["sway", "-c", "/dev/null"], stdout=subprocess.DEVNULL) as sway:
            try:
                for _ in range(100):
                    sockets = [p for p in Path(runtime).glob("wayland-*") if p.is_socket()]
                    if sockets:
                        break
                    await asyncio.sleep(.03)
                else:
                    raise RuntimeError("Headless display unavailable")
                os.environ["WAYLAND_DISPLAY"] = str(sockets[0])
                os.environ["SKYDIVE_TEST_DISPLAY"] = str(sockets[0])
                if refresh is not None:
                    ipc = next(Path(runtime).glob("sway-ipc*.sock"))
                    command = ["swaymsg", "-s", str(ipc), "-r"]
                    mode = f"output HEADLESS-1 mode --custom 1280x720@{refresh}Hz"
                    subprocess.run([*command, mode], check=True, stdout=subprocess.PIPE)
                    outputs = json.loads(subprocess.check_output([*command, "-t", "get_outputs"]))
                    current = outputs[0]["current_mode"]
                    if current["refresh"] != refresh * 1000:
                        raise RuntimeError(f"Unexpected headless mode {current}")
                    print("headless_mode", current, flush=True)
                app = await asyncio.create_subprocess_exec(sys.executable, "-B", __file__, "target",
                                                           stdout=asyncio.subprocess.PIPE)
                try:
                    await asyncio.sleep(.7)
                    await trials(app.stdout, count)
                finally:
                    if app.returncode is None:
                        app.terminate()
                    await app.wait()
            finally:
                sway.terminate()


if __name__ == "__main__":
    if sys.argv[1:] == ["target"]:
        target()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("-n", type=int, default=100)
        parser.add_argument("--refresh", type=int, help="Headless refresh rate in Hz at 1280x720")
        args = parser.parse_args()
        asyncio.run(main(args.n, args.refresh))
