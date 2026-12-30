"""Native C ASan+UBSan hardening (odd-width CAP_DIFF, JSON escaping, downscale_3to2) and pointing cleanup."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from seatbox.pointing import locate_target_ocr

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = REPO_ROOT / "native"

_C_UNIT_HARNESS = r"""
#define main seatbox_wl_main
#include "seatbox_wl.c"
#undef main

#include <assert.h>

int main(void) {
    /* 1. Odd-width (1277px) stride CAP_DIFF row scan on 4-byte-only aligned odd rows (UBSan check!) */
    const uint32_t sw = 1277;
    const uint32_t sh = 5;
    const size_t row_bytes = (size_t)sw * 4;
    uint8_t *prev = (uint8_t *)calloc(sh, row_bytes);
    uint8_t *cur = (uint8_t *)calloc(sh, row_bytes);
    assert(prev && cur);

    /* Mutate odd row y=1 (base offset = 5108, NOT 8-byte aligned!) at x=5 and x=1276 (odd tail) */
    uint8_t *row1 = cur + 1 * row_bytes;
    assert(((uintptr_t)row1 % 8U) == 4U);
    row1[5 * 4 + 0] = 0xAA;
    row1[1276 * 4 + 2] = 0xBB;

    uint32_t min_x = sw, max_x = 0;
    scan_diff_row_bounds(row1, prev + 1 * row_bytes, sw, &min_x, &max_x);
    assert(min_x == 5);
    assert(max_x == 1276);

    /* Also verify single-pixel diff at odd index on odd row y=3 */
    uint8_t *row3 = cur + 3 * row_bytes;
    row3[13 * 4 + 1] = 0x55;
    min_x = sw; max_x = 0;
    scan_diff_row_bounds(row3, prev + 3 * row_bytes, sw, &min_x, &max_x);
    assert(min_x == 13);
    assert(max_x == 13);

    free(prev);
    free(cur);

    /* Every byte in the previously skipped columns, unaligned tails and tiny frames. */
    uint8_t sample[133] = {0};
    for (size_t len = 1; len < sizeof(sample); ++len) {
        uint64_t before = fast_frame_hash(sample + 1, len);
        for (size_t i = 1; i <= len; ++i) {
            sample[i] = 0x80;
            assert(before != fast_frame_hash(sample + 1, len));
            sample[i] = 0;
        }
    }
    size_t size = 1920 * 1080 * 4;
    uint8_t *pixels = calloc(1, size);
    assert(pixels);
    uint64_t blank = fast_frame_hash(pixels, size);
    for (size_t x = 0; x < size / 4; ++x) {
        if (x % 16 >= 2) pixels[x * 4 + 2] = 255;
    }
    assert(fast_frame_hash(pixels, size) != blank);
    free(pixels);

    AppState st = { .screencopy_ver = 3 };
    sc_linux_dmabuf(&st, NULL, 0, 1920, 1080);
    sc_buffer_done(&st, NULL);
    assert(st.cap_failed && !st.cap_pending_copy);
    st.cap_failed = false;
    sc_buffer(&st, NULL, WL_SHM_FORMAT_RGB565, 200, 100, 400);
    assert(!st.cap_w);
    sc_buffer(&st, NULL, WL_SHM_FORMAT_XRGB8888, 200, 100, 800);
    sc_buffer(&st, NULL, WL_SHM_FORMAT_RGB565, 100, 200, 200);
    assert(st.cap_w == 200 && st.cap_format == WL_SHM_FORMAT_XRGB8888);
    assert(!ensure_shm_buffer(&st, UINT32_MAX, 1, 0, 0));
    assert(!setup_virtual_keyboard(&st) && !st.vkbd);

    /* A changed frame must re-encode into the same allocated output buffer. */
    st.tj = tjInitCompress();
    assert(st.tj);
    for (int i = 0; i < 2; ++i) {
        assert(ensure_work_buf(&st, 1024));
        memset(st.work_buf, 255 * i, 1024);
        unsigned char *old_jpeg = st.cache.jpeg;
        assert(compress_with_cache(&st, 16, 16, 0, 0, false, TJPF_BGRX, 80, 1024, 1));
        assert(st.cache.jpeg_size && (!i || old_jpeg == st.cache.jpeg));
        assert(st.cache.pixels[0] == 255 * i);
    }
    tjDestroy(st.tj);
    tjFree(st.cache.jpeg);
    free(st.cache.pixels);
    free(st.work_buf);

    /* 2. Adversarial JSON escaping for output names & error strings */
    const char *evil = "DP-\"1\\\n\t\r\b\f\x07" "end";
    char escaped[256];
    json_escape_str(evil, escaped, sizeof(escaped));
    printf("{\"output\":\"%s\",\"odd_w\":%u,\"ok\":true}\n", escaped, sw);
    return 0;
}
"""


def test_native_startup_aborts_on_a_silent_compositor(native_asan: Path):
    # A connected socket with no events isolates the compositor timeout from client timeouts.
    server, client = socket.socketpair()
    with server, client:
        proc = subprocess.run(
            [native_asan], input=b"PING\nQUIT\n", capture_output=True, timeout=6,
            env={**os.environ, "WAYLAND_SOCKET": str(client.fileno())}, pass_fds=(client.fileno(),),
        )
    assert proc.returncode == 1 and b"stalled" in proc.stderr and not proc.stdout
    assert b"Sanitizer" not in proc.stderr


def test_native_c_asan_ubsan_odd_width_cap_diff_and_json_escape(tmp_path: Path, native_asan: Path):
    """Compiles seatbox_wl.c + unit harness with -fsanitize=address,undefined -fno-sanitize-recover=all and verifies odd-width CAP_DIFF & JSON escaping."""
    native_dir = native_asan.parent
    harness_c = tmp_path / "test_wl_ubsan.c"
    harness_bin = tmp_path / "test_wl_ubsan"
    harness_c.write_text(_C_UNIT_HARNESS, encoding="utf-8")

    proto_srcs = [str(p) for p in sorted((native_dir / "gen").glob("*-protocol.c"))]
    cc = os.environ.get("CC", "gcc")
    compile_cmd = [
        cc,
        "-O1", "-g", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        f"-I{native_dir}",
        str(harness_c),
        *proto_srcs,
        "-o", str(harness_bin),
        "-lwayland-client", "-lturbojpeg", "-lxkbcommon", "-lm",
    ]
    cr = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=60)
    assert cr.returncode == 0, f"UBSan harness compile failed:\n{cr.stdout}\n{cr.stderr}"

    rr = subprocess.run(
        [str(harness_bin)],
        env={**os.environ, "ASAN_OPTIONS": "detect_leaks=1", "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rr.returncode == 0, f"UBSan/ASan harness failed:\n{rr.stdout}\n{rr.stderr}"
    assert "runtime error:" not in rr.stderr and "AddressSanitizer" not in rr.stderr

    parsed = json.loads(rr.stdout.strip())
    assert parsed["ok"] is True
    assert parsed["odd_w"] == 1277
    assert parsed["output"] == 'DP-"1\\\n\t\r\b\f\x07end'


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_asan_ubsan_seatbox_wl_odd_width_cap_diff_under_sway(native_asan: Path):
    """Runs the live ASan+UBSan seatbox_wl_asan daemon inside an isolated headless Sway seat at odd width 1277x720."""
    if not shutil.which("sway"):
        pytest.skip("sway not installed")
    asan_bin = native_asan

    from seatbox.native_client import NativeWaylandClient
    from seatbox.seat import SeatConfig, SeatManager

    mgr = SeatManager()
    sid = f"ubsan-odd-{os.getpid()}"
    created = mgr.create(SeatConfig(seat_id=sid, width=1277, height=720, enable_atspi=False))
    assert created["ok"], created
    seat = mgr.attach(sid)
    assert seat is not None
    client = NativeWaylandClient(
        env={**seat.env, "SEATBOX_WL_BIN": str(asan_bin), "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"},
    )
    try:
        info = await client.start()
        assert info["ok"] is True
        assert client.proc and Path(f"/proc/{client.proc.pid}/exe").resolve() == asan_bin
        for coords, expected in [
            ((-20, -10, 32, 32), (0, 0, 32, 32)),
            ((25, 20, 2, 3), (25, 20, 16, 16)),
            ((1300, 718, 32, 32), (1276, 718, 1, 2)),
        ]:
            frame = await client.capture_region(1, 1, *coords)
            assert frame.logical_diff_bbox == expected
            assert (frame.width, frame.height) == expected[2:]
        d1 = await client.capture_diff(1, 1, quality=75)
        assert d1.full_frame is True and d1.src_width == 1277 and d1.src_height == 720
        d2 = await client.capture_diff(2, 1, quality=75, prev_hash=d1.frame_hash)
        assert d2.changed is False and d2.full_frame is False and len(d2.jpeg_bytes) == 0
        initial = await client.capture_diff(3, 1, cursor_x=50, cursor_y=50, prev_hash=d2.frame_hash)
        moved = await client.capture_diff(4, 1, cursor_x=150, cursor_y=150, prev_hash=initial.frame_hash)
        assert moved.changed and moved.frame_hash != initial.frame_hash
        x, y, w, h = moved.logical_diff_bbox
        assert x <= 40 and y <= 40 and x + w > 160 and y + h > 160
        same = await client.capture_diff(5, 1, cursor_x=150, cursor_y=150, prev_hash=moved.frame_hash)
        assert not same.changed and same.frame_hash == moved.frame_hash
        cleared = await client.capture_diff(6, 1, prev_hash=same.frame_hash)
        assert cleared.changed and cleared.frame_hash == d1.frame_hash
        assert seat._sway_proc is not None
        seat._sway_proc.terminate()
        await asyncio.to_thread(seat._sway_proc.wait, timeout=5)
        with pytest.raises(RuntimeError):
            await client.move_abs(10, 10)
    finally:
        await client.close()
        mgr.stop_all()


def test_pointing_jargon_cleaned_and_mocked_job_suite_removed():
    """Verifies internal fork jargon removed from pointing.py, C hardening holds, and mocked job_suite.py is gone."""
    doc = locate_target_ocr.__doc__ or ""
    assert "F3-winning" not in doc and "F3" not in doc

    c_src = (NATIVE_DIR / "seatbox_wl.c").read_text(encoding="utf-8")
    assert "Exact 3:2 SWAR area filter" not in c_src
    assert "(const uint64_t *)cur_row" not in c_src
    assert "(const uint64_t *)prev_row" not in c_src

    assert not (REPO_ROOT / "seatbox" / "job_suite.py").exists()
    assert not (REPO_ROOT / "bench_jobs.py").exists()


@pytest.mark.integration
async def test_diff_identity_after_repeated_full_screen_transitions(native_asan: Path):
    """A forgotten A baseline cannot match the last frame of A, B, C, B, C."""
    if not shutil.which("sway"):
        pytest.skip("sway not installed")
    pytest.importorskip("gi")
    from seatbox.native_client import NativeWaylandClient
    from seatbox.seat import SeatConfig, SeatManager

    manager = SeatManager()
    seat = manager.create(SeatConfig(width=800, height=600, enable_atspi=False))["handle"]
    client = NativeWaylandClient(native_asan, env=seat.env)
    try:
        proc = subprocess.Popen([sys.executable, "-c", """
import gi, sys
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk, GLib
app = Gtk.Application(application_id="org.seatbox.FrameFixture")
def show(app):
    window = Gtk.ApplicationWindow(application=app)
    window.set_decorated(False)
    window.fullscreen()
    css = Gtk.CssProvider()
    Gtk.StyleContext.add_provider_for_display(window.get_display(), css, 800)
    def paint(*_):
        color = sys.stdin.readline().strip()
        if not color:
            app.quit()
            return False
        css.load_from_data(("window { background: " + color + "; }").encode())
        return True
    GLib.io_add_watch(sys.stdin.fileno(), GLib.IO_IN, paint)
    window.present()
app.connect("activate", show)
app.run([])
"""], stdin=subprocess.PIPE, env=seat.env, start_new_session=True)
        seat.track_process(proc)
        await client.start()
        from io import BytesIO

        from PIL import Image

        hashes = []
        assert proc.stdin
        for channel in (0, 1, 2, 1, 2):
            proc.stdin.write((b"red\n", b"lime\n", b"blue\n")[channel])
            proc.stdin.flush()
            for _ in range(80):
                f = await client.capture(1, 1, scale=1, overlay_cursor=False)
                with Image.open(BytesIO(f.jpeg_bytes)) as image:
                    if image.getpixel((400, 300))[channel] > 235:
                        break
                await asyncio.sleep(0.025)
            else:
                pytest.fail("GTK fixture failed to paint the expected color")
            d = await client.capture_diff(1, 1, prev_hash=hashes[-1] if hashes else "")
            assert d.full_frame and d.changed and d.frame_hash == f.frame_hash
            hashes.append(d.frame_hash)
        assert len(set(hashes)) == 3 and hashes[1:3] == hashes[3:5]
        recovered = await client.capture_diff(1, 1, prev_hash=hashes[0])
        assert recovered.changed and recovered.full_frame and recovered.frame_hash == hashes[-1]
        proc.stdin.close()
    finally:
        await client.close()
        manager.stop_all()
