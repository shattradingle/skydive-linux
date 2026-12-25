"""T0053: Native C ASan+UBSan hardening (odd-width CAP_DIFF, JSON escaping, downscale_3to2), pointing cleanup, and mock-benchmark quarantine."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from skydive.job_suite import run_headless_job_suite
from skydive.pointing import locate_target_ocr

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = REPO_ROOT / "native"

_C_UNIT_HARNESS = r"""
#define main skydive_wl_main
#include "skydive_wl.c"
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

    /* 2. Adversarial JSON escaping for output names & error strings */
    const char *evil = "DP-\"1\\\n\t\r\b\f\x07" "end";
    char escaped[256];
    json_escape_str(evil, escaped, sizeof(escaped));
    printf("{\"output\":\"%s\",\"odd_w\":%u,\"ok\":true}\n", escaped, sw);
    return 0;
}
"""


def test_native_c_asan_ubsan_odd_width_cap_diff_and_json_escape(tmp_path: Path):
    """Compiles skydive_wl.c + unit harness with -fsanitize=address,undefined -fno-sanitize-recover=all and verifies odd-width CAP_DIFF & JSON escaping."""
    # Ensure generated protocol headers exist and build official ASan target
    mk = subprocess.run(["make", "-C", str(NATIVE_DIR), "asan"], capture_output=True, text=True, timeout=60)
    assert mk.returncode == 0, f"make asan failed:\n{mk.stdout}\n{mk.stderr}"
    assert (NATIVE_DIR / "skydive_wl_asan").exists()

    harness_c = tmp_path / "test_wl_ubsan.c"
    harness_bin = tmp_path / "test_wl_ubsan"
    harness_c.write_text(_C_UNIT_HARNESS, encoding="utf-8")

    proto_srcs = [str(p) for p in sorted((NATIVE_DIR / "gen").glob("*-protocol.c"))]
    cc = os.environ.get("CC", "gcc")
    compile_cmd = [
        cc,
        "-O1", "-g", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        f"-I{NATIVE_DIR}",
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
async def test_live_asan_ubsan_skydive_wl_odd_width_cap_diff_under_sway():
    """Runs the live ASan+UBSan skydive_wl_asan daemon inside an isolated headless Sway seat at odd width 1277x720."""
    if not shutil.which("sway"):
        pytest.skip("sway not installed")
    asan_bin = NATIVE_DIR / "skydive_wl_asan"
    if not asan_bin.exists():
        subprocess.run(["make", "-C", str(NATIVE_DIR), "asan"], check=True, timeout=60)

    from skydive.native_client import NativeWaylandClient
    from skydive.seat import SeatConfig, SeatManager

    mgr = SeatManager()
    sid = f"ubsan-odd-{os.getpid()}"
    created = mgr.create(SeatConfig(seat_id=sid, width=1277, height=720, enable_atspi=False))
    assert created["ok"], created
    seat = mgr.attach(sid)
    assert seat is not None
    client = NativeWaylandClient(
        env={**seat.env, "SKYDIVE_WL_BIN": str(asan_bin), "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"},
    )
    try:
        info = await client.start()
        assert info["ok"] is True
        d1 = await client.capture_diff(1, 1, quality=75)
        assert d1.full_frame is True and d1.src_width == 1277 and d1.src_height == 720
        d2 = await client.capture_diff(2, 1, quality=75, prev_hash=d1.frame_hash)
        assert d2.changed is False and d2.full_frame is False and len(d2.jpeg_bytes) == 0
    finally:
        await client.close()
        mgr.stop_all()


@pytest.mark.asyncio
async def test_pointing_jargon_cleaned_and_job_suite_mock_quarantined():
    """Verifies internal fork jargon removed from pointing.py and mocked speedup theater removed from job_suite.py."""
    doc = locate_target_ocr.__doc__ or ""
    assert "F3-winning" not in doc and "F3" not in doc

    c_src = (NATIVE_DIR / "skydive_wl.c").read_text(encoding="utf-8")
    assert "Exact 3:2 SWAR area filter" not in c_src
    assert "(const uint64_t *)cur_row" not in c_src
    assert "(const uint64_t *)prev_row" not in c_src

    report = await run_headless_job_suite(seed=42)
    assert report["manifest"]["simulated_only"] is True
    assert report["manifest"]["benchmark_valid"] is False
    assert report["metrics"]["verified_jobs_per_human_hour"] is None
    assert "verified_jobs_per_human_hour_speedup" not in report["metrics"]
    assert "planner_calls_reduction_pct" not in report["metrics"]
