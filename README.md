# seatbox

[![CI](https://github.com/zerofd/seatbox/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zerofd/seatbox/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/zerofd/seatbox)](https://github.com/zerofd/seatbox/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Low-latency Wayland/wlroots computer-use engine: a standalone 1,790-line C99 daemon (`native/seatbox_wl.c`, `-Werror`) paired with an optional Python MCP server, semantic action router, and isolated headless Sway seats.** Runs on **macOS, GNOME, KDE, and headless Linux servers** via Docker or private Sway seats — without taking over your mouse or clipboard.

> Technical writeup: **[Driving Linux GUIs at 165 Hz in 1,790 Lines of C99](https://zerofd.github.io/seatbox/)** · Architecture & design notes: **[DESIGN.md](DESIGN.md)**

![seatbox vs Xvfb real Chromium + Shadow DOM + SQLite live demo](docs/media/seatbox-real-app-demo.gif)

*Unedited captures from real Chromium (`1280x720`) driving a local controlled-state + Shadow DOM + SQLite web app. Left: headless Sway `165 Hz` + `seatbox_wl` + semantic CDP -> compiled secret-free procedure -> **0-VLM replay** (`3.82 ms` capture p50, `0 B` static `CAP_DIFF`, `266.0 ms` 10-step workflow, `2/2` SQLite rows verified out-of-band). Right: `Xvfb + import + xdotool` running the identical 2-ticket workflow (`31.81 ms` capture p50 — `8.3x` slower, `75,801 B` static re-encode, `1,204.9 ms` total). Raw trace: [real_app_demo_trace.jsonl](docs/benchmarks/real_app_demo_trace.jsonl) · Verifier: `python3 scripts/verify_demo_trace.py`.*

## 1-Command Try-It (macOS, GNOME, KDE, Linux Servers)

Runs completely self-contained with **zero host Wayland** — boots an isolated headless Sway seat, launches a real native **GTK3 Wayland window** inside it, connects `seatbox_wl`, captures JPEG frames, proves `0`-byte static `CAP_DIFF`, clicks the live GTK3 button via `zwlr_virtual_pointer_v1`, verifies both the app click callback and live `CAP_DIFF` dirty bounding box, and prints verified JSON metrics in under 5 seconds (published as `linux/amd64`; on Apple Silicon macOS pass `--platform linux/amd64`):

```bash
docker run --rm --platform linux/amd64 ghcr.io/zerofd/seatbox
```

Or run the stdio MCP server directly from the container:

```bash
docker run --rm -i --platform linux/amd64 ghcr.io/zerofd/seatbox seatbox mcp
```

## Two Layers (Use the C Daemon Standalone or the Full Stack)

- **Layer 1 — Standalone C99 Wayland daemon ([`native/seatbox_wl.c`](native/seatbox_wl.c), 1,790 LOC, zero Python required):** talks `zwlr_screencopy_v1`, `zwlr_virtual_pointer_v1`, `zwp_virtual_keyboard_v1`, and `zxdg_output_v1` over a simple stdin/stdout JSON+binary protocol (`PING`, `CAP`, `CAP_DIFF`, `CAP_REGION`, `MOVE_ABS`, `BTN`, `KEY`, `RELEASE_ALL`). Drive it from C, Rust, Go, Node, or Python.
- **Layer 2 — Python control plane (`seatbox/`):** optional stdio MCP server (19 tools), local HTTP/WS daemon, semantic-first `ActionRouter` (IPC/terminal -> Chromium CDP -> AT-SPI2 -> OCR/tracking -> VLM fallback), compiled 0-VLM `ProcedureRunner`, and multi-seat headless Sway lifecycle (`seatbox/seat.py`, `seatbox/hub.py`). Evaluation/RL replay harnesses live separately under `benchmarks/`.

## Native Build (3 Lines on Linux)

```bash
sudo apt-get install -y gcc make pkg-config libwayland-dev wayland-protocols libwayland-bin libxkbcommon-dev libturbojpeg0-dev sway dbus wl-clipboard
make -C native -j4 all
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -e '.[all]' && seatbox doctor --json
```

Prebuilt `seatbox_wl-linux-x86_64` binaries, Python wheels, and `SHA256SUMS.txt` are attached to every [GitHub Release](https://github.com/zerofd/seatbox/releases). Put `seatbox_wl` on `PATH` or set `SEATBOX_WL_BIN=/path/to/seatbox_wl`. For AT-SPI2 bindings via distro packages (`python3-gi`, `gir1.2-atspi-2.0`), create the venv with `--system-site-packages`.

## Head-to-Head Benchmark: `seatbox_wl` vs Persistent `XShmGetImage` vs `grim` vs `Xvfb`

**Hardware & methodology:** AMD Ryzen 5 5600 (6C/12T), Linux, matched deterministic GTK3 fullscreen scenes on Wayland (`WLR_BACKENDS=headless`, `WLR_RENDERER=pixman`) and X11 (`Xvfb -screen 0 WxHx24`), `N=50` steady-state samples per stack after warmup. Includes both **stock CLI baselines** (`grim`, `Xvfb + import`, `Xvfb + ffmpeg`, `xdotool`) and a **persistent C99 X11 steelman** ([`benchmarks/xshm_bench.c`](benchmarks/xshm_bench.c), `-O3 -Werror`, persistent `XShmGetImage` + `libturbojpeg` + `XTest`). Every number below is recomputed from [docs/benchmarks/seatbox_vs_xvfb_raw.csv](docs/benchmarks/seatbox_vs_xvfb_raw.csv) (`950` raw rows) and verified in CI by `python3 scripts/verify_benchmarks.py`.

![seatbox_wl vs persistent XShm vs grim vs Xvfb measured latency chart](docs/media/seatbox-vs-xvfb-chart.png)

### Full-Frame Capture & Static Dirty-Rect Diff (`N=50` each)

| Resolution | Stack | p50 | p95 | p99 | Median Bytes | RSS (Srv+Daemon) | CPU / 50f | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `1280x720` | `Xvfb + XShmGetImage` (C99) | **2.54 ms** | **2.99 ms** | 3.42 ms | 67,469 B | 57.7 MB | 110.0 ms | Persistent C99 MIT-SHM + TurboJPEG (unpaced Xvfb) |
| `1280x720` | **`seatbox_wl CAP_DIFF` (Sway 165Hz)** | **5.95 ms** | **7.38 ms** | 7.69 ms | **0 B** | 53.5 MB | **70.0 ms** | `50/50` unchanged frames, zero JPEG bytes |
| `1280x720` | **`seatbox_wl CAP` (Sway 165Hz)** | **6.10 ms** | **7.27 ms** | 7.40 ms | 67,494 B | 50.0 MB | **90.0 ms** | Reused `memfd` SHM + `JpegCache` (165 Hz frame clock) |
| `1280x720` | `grim -t jpeg -q 75` (Sway 165Hz) | 15.41 ms | 20.90 ms | 22.44 ms | 83,714 B | 35.3 MB | 692.9 ms | New Wayland conn + SHM alloc per frame |
| `1280x720` | `seatbox_wl CAP` (Sway 60Hz) | 16.25 ms | 17.50 ms | 18.37 ms | 67,494 B | 50.4 MB | 100.0 ms | Paced by 60 Hz compositor (~16.67 ms/frame) |
| `1280x720` | `Xvfb + import` (JPEG q75) | 41.00 ms | 44.23 ms | 45.24 ms | 48,859 B | 49.2 MB | 2,293.1 ms | `6.7x` slower than `seatbox_wl`, `25x` more CPU |
| `1280x720` | `Xvfb + ffmpeg x11grab` | 160.92 ms | 187.07 ms | 201.96 ms | 73,080 B | 49.2 MB | 4,648.1 ms | Process startup + probe per frame |
| `1920x1080` | `Xvfb + XShmGetImage` (C99) | **5.36 ms** | **7.66 ms** | 8.38 ms | 112,493 B | 72.1 MB | 250.0 ms | Unpaced Xvfb, re-encodes every frame (`6.2x` CPU vs diff) |
| `1920x1080` | **`seatbox_wl CAP_DIFF` (Sway 165Hz)** | **5.99 ms** | **6.41 ms** | 6.69 ms | **0 B** | 84.8 MB | **40.0 ms** | `50/50` unchanged frames, `6.2x` less CPU than `XShm` |
| `1920x1080` | **`seatbox_wl CAP` (Sway 165Hz)** | **6.04 ms** | **6.98 ms** | 7.26 ms | 112,397 B | 76.9 MB | **90.0 ms** | `12.2x` faster than Xvfb `import`, `3.0x` vs `grim` |
| `1920x1080` | `seatbox_wl CAP` (Sway 60Hz) | 16.15 ms | 18.25 ms | 18.62 ms | 112,397 B | 76.8 MB | 180.0 ms | Paced by 60 Hz compositor |
| `1920x1080` | `grim -t jpeg -q 75` (Sway 165Hz) | 17.88 ms | 20.10 ms | 21.07 ms | 145,098 B | 48.9 MB | 927.8 ms | `3.0x` slower, `10.3x` more CPU |
| `1920x1080` | `Xvfb + import` (JPEG q75) | 73.54 ms | 99.50 ms | 104.15 ms | 74,639 B | 54.9 MB | 4,558.6 ms | `12.2x` slower, `51x` more CPU |
| `1920x1080` | `Xvfb + ffmpeg x11grab` | 122.22 ms | 133.87 ms | 168.57 ms | 117,993 B | 54.9 MB | 4,911.8 ms | `20.2x` slower, `55x` more CPU |

### End-to-End Click -> Redraw -> Verified Pixel Change (`1280x720`, moving target, 0 cache hits, `N=50`)

Every trial moves the target to a new seeded position so `JpegCache` misses on 100% of frames and TurboJPEG re-encodes every frame:

| Stack | p50 | p95 | p99 | Median Bytes | RSS (Srv+Daemon) | CPU / 50f | Speedup vs Xvfb+import |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`seatbox_wl` (Sway 60Hz)** | **8.79 ms** | **10.56 ms** | 22.00 ms | 15,638 B | 50.2 MB | **182.7 ms** | **18.4x** (`2.6x` vs XShm) |
| **`seatbox_wl` (Sway 165Hz)** | **9.52 ms** | **10.93 ms** | 11.51 ms | 15,638 B | 50.4 MB | **201.9 ms** | **17.0x** (`2.4x` vs XShm) |
| `Xvfb + XTest + XShm` (C99) | 23.02 ms | 24.70 ms | 25.82 ms | 15,638 B | 62.0 MB | 298.1 ms | `7.0x` (persistent X11 C99) |
| `Xvfb + xdotool + import` | 161.89 ms | 173.21 ms | 176.20 ms | 6,218 B | 51.4 MB | 2,338.3 ms | `1.0x` (stock CLI baseline) |
| `Xvfb + xdotool + ffmpeg` | 285.42 ms | 337.74 ms | 357.45 ms | 12,200 B | 51.2 MB | 4,868.6 ms | `0.6x` |

*Reading the XShm vs Wayland tradeoff honestly:* On raw unpaced static-frame grabs, persistent C99 `Xvfb + XShmGetImage` beats Sway's compositor frame clock (`2.54 ms` vs `6.10 ms` at 720p; `5.36 ms` vs `6.04 ms` at 1080p) because `Xvfb` has no vsync pacing. On static screens `seatbox_wl CAP_DIFF` emits **`0 B`** at `6.2x` lower CPU (`40.0 ms` vs `250.0 ms` at 1080p), and on live **click -> GTK3 redraw -> verified pixel change**, `seatbox_wl` is still **`2.4x` faster** than persistent C99 `Xvfb + XTest + XShm` (`9.52 ms` vs `23.02 ms`) because Wayland frame callbacks present immediately whereas GTK3's X11 frame clock ticks on a fixed ~16.7 ms cadence under `Xvfb`.

**Reproduce & verify locally:**

```bash
# Re-run the full N=50 Sway vs persistent XShm vs grim vs Xvfb benchmark on your machine
python3 benchmarks/bench_vs_xvfb.py -n 50

# Recompute all tables from raw CSV and assert exact match to README.md (stdlib only)
python3 scripts/verify_benchmarks.py --print-table
python3 scripts/verify_demo_trace.py

# Additional harnesses (see EVALUATION.md)
python3 benchmarks/bench_latency.py -n 100 --diff --json
python3 benchmarks/bench_click.py -n 50 --refresh 165 --seed 45
python3 benchmarks/bench_rl_scorecard.py --capture-on-step --json-out replay.json
```

## Where Seatbox Loses or Ties (When NOT to Use This)

- **Raw unpaced static capture on X11:** If you only need raw unpaced full-frame screenshots of an X11 app and are willing to run a custom C `XShmGetImage` daemon, `Xvfb + XShmGetImage` grabs a static 720p frame in `2.54 ms` (`5.36 ms` at 1080p) vs `~6.0 ms` on 165 Hz Sway. Seatbox wins on Wayland-native apps/HiDPI, `0 B` static `CAP_DIFF` CPU savings, click-to-redraw latency (`9.52 ms` vs `23.02 ms`), and semantic routing.
- **VLM inference still dominates any visual fallback turn:** Dropping capture and input overhead from ~160 ms to ~6–9 ms removes desktop I/O drag, but invoking a local VLM (~300–500 ms per pointing call on consumer GPUs in informal local runs) or a cloud VLM (`1–3 s`) still dominates total step time. Semantic routing (CDP, AT-SPI2) and 0-VLM compiled procedures (`seatbox proc`) are what actually cut turn latency.
- **Higher idle RAM than bare `Xvfb` at 1080p:** Holding persistent Wayland SHM, previous-frame diff, and TurboJPEG cache buffers in RAM puts `Sway + seatbox_wl` at `76.9–84.8 MB` RSS at `1920x1080` vs `54.9 MB` for idle `Xvfb` (and `72.1 MB` for `Xvfb + XShmGetImage`).
- **Driving a user's live GNOME Mutter or KDE KWin desktop:** `seatbox_wl` uses `zwlr_screencopy_v1`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1`. Mutter and KWin do not expose wlroots screencopy/virtual-input globals — on GNOME, KDE, or macOS, use Seatbox's isolated headless Sway seats (native or via Docker) rather than attaching to the host session.
- **Pure browser-only scraping or X11-only legacy apps:** If your workload never leaves Chromium and never needs native Linux apps (GTK/Qt/Electron/OS dialogs/canvas) or human baton handoff, use Playwright directly. If a legacy app refuses Wayland/XWayland, use `Xvfb`.
- **Desktop isolation ≠ kernel sandboxing:** Headless Sway seats isolate displays, D-Bus/AT-SPI2 registries, and clipboards under the current Unix user. For untrusted workloads, wrap the seat inside Docker/namespaces (`Dockerfile` included).

## Architecture

Seatbox splits desktop control into four layers so routine UI mutations skip full-screen VLM calls while every input stays fenced and verifiable:

1. **Control Plane (`seatbox/mcp_server.py`, `seatbox/server.py`, `seatbox/cli.py`)** — 19 stdio MCP tools, local HTTP/WS daemon, and CLI backed by monotonic `observation_id` / `FrameSubmissionFence` checks, human-takeover `InputGuard`, and baton pauses (`login`, `2fa`, `captcha`, `kyc`, `approval`).
2. **Semantic-First ActionRouter (`seatbox/router.py`, `seatbox/adapters/`)** — Ordered ladder: direct IPC/terminal -> Chromium CDP DOM (including open Shadow DOM, same-origin iframes, controlled inputs) -> AT-SPI2 -> template tracking / local Tesseract OCR -> presence-first VLM pointing, plus secret-free parameterized procedure compilation and 0-VLM replay (`seatbox/compiler.py`, `seatbox/procedures.py`).
3. **Persistent C99 Wayland Daemon (`native/seatbox_wl.c`)** — Standalone 1,790-line binary with one `wl_display` connection and one reused `memfd_create`/`wl_shm_pool` buffer; all 8 `wl_output` transforms + `zxdg_output_v1` HiDPI scaling; branchless SWAR 3:2 downscaling (`downscale_3to2`); alignment-safe 64-bit `CAP_DIFF` dirty-rect scanning (`scan_diff_row_bounds`); `memcmp`-guarded `JpegCache`; and an EOF/signal watchdog (`release_all_inputs`) so crashes never leave stuck keys or buttons.
4. **Isolated Headless Sway Seats (`seatbox/seat.py`, `seatbox/hub.py`)** — Per-seat headless Sway compositors with private D-Bus, AT-SPI2, and clipboards under memory and concurrency caps.

See [docs/CONTRACT_V3.md](docs/CONTRACT_V3.md) for the full 19-tool MCP schema and [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for diagnostics.

## Tests

```bash
python -m pip install -e '.[all,dev]'
make -C native clean && make -C native -j4 all && make -C native asan
ruff check seatbox tests
python3 scripts/verify_benchmarks.py && python3 scripts/verify_demo_trace.py
python3 -m pytest -q -m "not integration"
python3 -m pytest -q -rs -m integration
```

## Changelog & License

- Release history: [CHANGELOG.md](CHANGELOG.md)
- License: [MIT](LICENSE) (vendored Wayland XML protocol specs under `native/protocols/` retain their upstream notices)
