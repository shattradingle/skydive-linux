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

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.bench_latency import report
from seatbox.agent import SeatboxAgent
from seatbox.timing import monotonic_ms


def target():
    if not os.environ.get("SEATBOX_TEST_DISPLAY") == os.environ.get("WAYLAND_DISPLAY") or not os.environ.get("SEATBOX_TEST_DISPLAY"):
        raise RuntimeError("Private benchmark display required")
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk, Gdk

    window = Gtk.Window()
    window.fullscreen()
    area = Gtk.DrawingArea()
    window.add(area)
    area.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
    seed = os.environ.get("SEATBOX_TEST_SEED")
    rng = random.Random(int(seed) if seed else 45)
    point = (rng.randrange(90, 1190), rng.randrange(90, 630)) if seed else (200, 200)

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
    reg1 = await agent.client.capture_region(agent.fence.next_frame_id(), agent.fence.generation,
                                             0, 0, 128, 128)
    reg2 = await agent.client.capture_region(agent.fence.next_frame_id(), agent.fence.generation,
                                             0, 0, 128, 128)
    if reg2.jpeg_bytes != reg1.jpeg_bytes:
        raise RuntimeError("Stationary region frame changed")
    if (await capture()).jpeg_bytes != initial.jpeg_bytes:
        raise RuntimeError("Failed to reproduce original frame after crop")


async def trials(pipe, count, track=False):
    from PIL import Image, ImageChops
    agent = SeatboxAgent()
    await agent.start()
    try:
        await check_encoder(agent)
        if track:
            from seatbox.tracking import TrackedTarget

            async def capture():
                return await TrackedTarget.capture(agent)

            frame = await capture()
            acquisition = monotonic_ms()
            tracker = await TrackedTarget.acquire(frame, "red square")
            print("model_point", tracker.point, "acquisition_ms", round(monotonic_ms() - acquisition, 2))
            frame = await capture()
        else:
            frame = await agent.capture_frame()
        samples, detection = [], []
        for i in range(count + 1):
            start = monotonic_ms()
            if track:
                cmd = tracker.propose(frame)
                if cmd is None:
                    raise RuntimeError(f"Missing or ambiguous target at trial {i}")
            else:
                r, g, _ = Image.open(io.BytesIO(frame.jpeg_bytes)).convert("RGB").split()
                box = ImageChops.subtract(r, g).point(lambda p: 255 if p > 175 else 0).getbbox()
                if not box:
                    raise RuntimeError("missing target")
                left, top, right, bottom = box
                x, y = 500*(left+right)/frame.width, 500*(top+bottom)/frame.height
                cmd = dict(type="click", x=x, y=y)
            detection.append(monotonic_ms() - start)
            res = await agent.executor.execute(cmd,
                                               frame_gen=frame.generation,
                                               frame_epoch_ms=frame.capture_epoch_ms)
            if not res["ok"]:
                raise RuntimeError(res)
            prev = frame.frame_hash
            if track:
                deadline = monotonic_ms() + agent.config.settle_max_ms
                frame = await capture()
                while frame.frame_hash == prev and monotonic_ms() < deadline:
                    frame = await capture()
            else:
                frame = await agent.settle_after_action(prev)
            hit = await asyncio.wait_for(pipe.readline(), 2)
            if hit != b"hit\n" or frame.frame_hash == prev:
                raise RuntimeError((i, hit, "unchanged" if frame.frame_hash == prev else "changed"))
            if track and i == 0:
                print("first_verified_click_ms", round(monotonic_ms() - acquisition, 2))
            samples.append(monotonic_ms() - start)
        report("detection", detection[1:])
        report("verified_click_to_next_frame_including_detection", samples[1:])
    finally:
        await agent.close()


async def main(count=100, refresh=None, track=False, seed=None):
    if seed is not None and refresh is None:
        raise ValueError("Use --refresh to set the seeded 1280x720 canvas")
    os.environ["SEATBOX_TEST_SEED"] = "" if seed is None else str(seed)
    with tempfile.TemporaryDirectory(prefix="seatbox-test-") as runtime:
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
                os.environ["SEATBOX_TEST_DISPLAY"] = str(sockets[0])
                if refresh is not None:
                    ipc = next(Path(runtime).glob("sway-ipc*.sock"))
                    command = ["swaymsg", "-s", str(ipc), "-r"]
                    mode = f"output HEADLESS-1 mode --custom 1280x720@{refresh}Hz"
                    subprocess.run([*command, mode], check=True, stdout=subprocess.PIPE, timeout=5)
                    outputs = json.loads(subprocess.check_output([*command, "-t", "get_outputs"], timeout=5))
                    current = outputs[0]["current_mode"]
                    if current["refresh"] != refresh * 1000:
                        raise RuntimeError(f"Unexpected headless mode {current}")
                    print("headless_mode", current, flush=True)
                app = await asyncio.create_subprocess_exec(sys.executable, "-B", __file__, "target",
                                                           stdout=asyncio.subprocess.PIPE)
                try:
                    await asyncio.sleep(.7)
                    await trials(app.stdout, count, track)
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
        parser.add_argument("--track", action="store_true", help="Acquire with local Qwen and track visually")
        parser.add_argument("--seed", type=int, help="Randomize initial position and subsequent moves")
        args = parser.parse_args()
        if args.n < 1:
            parser.error("-n must be positive")
        asyncio.run(main(args.n, args.refresh, args.track, args.seed))
