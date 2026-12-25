# skydive-linux

[![CI](https://github.com/shattradingle/skydive-linux/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shattradingle/skydive-linux/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Low-latency Wayland/wlroots computer-use engine, semantic action router, and stdio MCP server built on a persistent C99 capture/input daemon (`skydive_wl`).

![skydive-linux architecture, measured latencies, and live capture proof](docs/media/skydive-architecture-benchmarks.png)

## Quick Start

Requires Linux, Python 3.11+, and a wlroots compositor exposing `zwlr_screencopy_v1`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1` (e.g., Hyprland or private headless Sway).

### 1. Build the C99 Wayland daemon and install

```bash
# Debian / Ubuntu build dependencies
sudo apt-get install gcc make pkg-config libwayland-dev wayland-protocols \
  libwayland-bin libxkbcommon-dev libturbojpeg0-dev

# Build native/skydive_wl (-O3 -Wall -Wextra -Werror)
make -C native -j4 all

# Install Python package + optional browser/tracking extras
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[all]'
skydive doctor --json
```

If running an installed wheel outside the checkout, put `native/skydive_wl` on `PATH` or set `SKYDIVE_WL_BIN=/path/to/skydive_wl`. For isolated headless Sway seats, install `sway`, `dbus`, and `wl-clipboard`. For AT-SPI2 bindings via distro packages (`python3-gi`, `gir1.2-atspi-2.0`), create the venv with `--system-site-packages`.

### 2. CLI overview (`skydive --help`)

```text
usage: skydive [-h] {bench,cap,ax,run,doctor,mcp,win,proc,serve} ...

Wayland/wlroots computer-use engine and MCP server

positional arguments:
  {bench,cap,ax,run,doctor,mcp,win,proc,serve}
    bench               Benchmark native Wayland capture, TurboJPEG, HyprIPC,
                        and streaming parser
    cap                 Capture one JPEG frame
    ax                  Dump compact AT-SPI2 accessibility tree
    run                 Run real-time streaming CUA loop for a goal
    doctor              Check Wayland capture/input, Hyprland IPC, clipboard,
                        and optional deps
    mcp                 Run stdio MCP server
    win                 Window-scoped capture, fit, and guarded actions
                        (Hyprland)
    proc                List or replay saved 0-VLM parameterized procedures
    serve               Run local HTTP + WebSocket Skydive daemon (127.0.0.1)

options:
  -h, --help            show this help message and exit
```

### 3. Capture a frame or start the MCP server

```bash
skydive cap capture.jpg
skydive mcp
```

## Architecture

Skydive splits desktop control into four layers so routine UI mutations avoid unnecessary full-screen VLM round-trips while keeping every input fenced and verifiable:

1. **Control Plane (`skydive/mcp_server.py`, `skydive/server.py`, `skydive/cli.py`)** — Exposes 19 stdio MCP tools, a local HTTP/WebSocket daemon, and a CLI backed by monotonic `observation_id` / frame generation fences, human-takeover `InputGuard`, and human-in-the-loop baton pauses (`login`, `2fa`, `captcha`, `kyc`, `approval`).
2. **Semantic-First ActionRouter (`skydive/router.py`, `skydive/adapters/`)** — Routes actions down an ordered ladder: direct IPC / terminal fast path -> Chromium CDP DOM -> AT-SPI2 `EditableText`/`Action`/`Selection`/`Value` -> visual template tracking / local Tesseract OCR / VLM pointing, plus secret-free parameterized procedure replay (`skydive/procedures.py`).
3. **Persistent C99 Wayland Daemon (`native/skydive_wl.c`)** — Keeps one Wayland connection and one reused `memfd_create`/`wl_shm_pool` buffer alive across frames; handles all 8 `wl_output` transforms and `zxdg_output_v1` HiDPI scaling; implements branchless SWAR 3:2 / 2:1 downscaling, alignment-safe 64-bit `CAP_DIFF` dirty-rect scanning, `memcmp`-guarded TurboJPEG cache reuse, in-band cursor crosshair compositing, and an EOF/signal watchdog (`release_all_inputs`) so crashes never leave stuck keys or buttons.
4. **Isolated Headless Sway Seats (`skydive/seat.py`, `skydive/hub.py`)** — Spawns per-seat headless Sway compositors with private D-Bus/AT-SPI2 registries and clipboards under memory and concurrency caps, isolating unattended automation from the host desktop.

See [docs/CONTRACT_V3.md](docs/CONTRACT_V3.md) for the full 19-tool MCP schema, HTTP/WS routes, and receipt contract, and [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for operator diagnostics.

## Benchmarks

**Test hardware & environment:** AMD Ryzen 5 5600 (6C/12T), AMD RX 6600 (Vulkan RADV for local VLM tests), Linux, private headless Sway (`WLR_BACKENDS=headless`, `WLR_RENDERER=pixman`) at `1920x1080@165Hz` and `1280x720@165Hz` (and default `1920x1080@60Hz` for refresh-pacing comparison).

**Reproduce locally:**

```bash
# Native capture & diff latency inside a private 165 Hz headless Sway session
python3 bench_latency.py -n 100 --diff --json

# End-to-end click -> compositor redraw -> verified next frame (1280x720@165Hz)
python3 bench_click.py -n 50 --refresh 165 --seed 45

# Desktop task replay harness (24 real Linux tasks across Terminal/SQLite, Chromium, GTK4, LibreOffice)
python3 bench_rl_scorecard.py --capture-on-step --json-out replay.json
```

| Workload | Scope & Config | Samples | p50 | p95 | Notes |
|---|---|---:|---:|---:|---|
| Stationary TurboJPEG cache reuse | `memcmp`-verified repeat frame (`bench_click.py`) | 30 | **0.33 ms** | 1.00 ms | Reuses cached JPEG bytes on static pixels |
| `skydive_snapshot` (MCP) | `1920x1080` -> `1280x720` SWAR 3:2 + TurboJPEG, 165 Hz Sway | 100 | **6.01 ms** | 7.80 ms | Paced by 165 Hz compositor cadence (~6.06 ms/frame) |
| `CAP_DIFF` (static scene) | 64-bit dirty-rect scan + hash check, 165 Hz Sway | 100 | **6.02 ms** | 7.83 ms | `100/100` unchanged frames, `0` JPEG bytes emitted |
| `CAP` (`cap_full`, 60 Hz Sway) | `1920x1080` -> `1280x720` q75, default 60 Hz Sway | 100 | **16.24 ms** | 22.80 ms | Paced by 60 Hz frame interval (~16.67 ms/frame) |
| Click -> verified next frame | Move + click + settle + RGB target detect, `1280x720@165Hz` | 50 | **12.45 ms** | 13.28 ms | Includes 2.49 ms p50 target detection (~2 compositor frames) |
| `grim -t jpeg -q 75` baseline | Subprocess per capture on same `1920x1080@165Hz` Sway | 20 | **18.62 ms** | 25.33 ms | Reconnects Wayland + reallocates SHM per frame |
| Local VLM pointing (Vulkan RADV) | AMD RX 6600, `llama.cpp` Vulkan RADV + GBNF grammar | 20 targets (500+ runs) | **316–464 ms** | — | `20/20` target hits, hang-free after migrating off ROCm `gfx1032` |

Additional measurement scope, integration suite commands, and chaos soak instructions are documented in [EVALUATION.md](EVALUATION.md).

## Tests

```bash
# Build release + ASan/UBSan native binaries (-Werror)
make -C native clean && make -C native -j4 all && make -C native asan

# Display-free unit test suite (includes compiled C ASan/UBSan odd-width CAP_DIFF & JSON escape checks)
python3 -m pytest -q -m "not integration"

# Integration suite on private headless Sway (see .github/workflows/ci.yml)
python3 -m pytest -q -rs -m integration
```

## Known Limitations

- **VLM inference remains the end-to-end bottleneck:** Cutting capture and input overhead to ~6–12 ms removes desktop I/O drag, but any step that invokes a local (316–464 ms p50 on RX 6600) or remote vision model is still dominated by model inference latency. Semantic adapters (CDP, AT-SPI2, terminal) and compiled procedures are the primary way to avoid per-step VLM latency.
- **Wayland / wlroots compositor scope:** `skydive_wl` relies on `zwlr_screencopy_v1`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1`. It targets wlroots compositors (Sway, Hyprland, and compatible compositors) and does not support X11, GNOME Mutter, or KDE KWin without wlroots protocol support.
- **Shared-desktop caveats vs. isolated seats:** Wayland does not expose global host keystrokes to unprivileged clients, so keyboard-takeover detection on a shared desktop is limited; `InputGuard` tracks pointer drift and active-window focus changes. Use isolated headless Sway seats (`skydive_seat_create`) for unattended automation, noting that seats provide desktop/clipboard isolation within the current Unix user rather than kernel container/sandbox isolation.
- **Compositor refresh pacing:** `zwlr_screencopy_v1` waits for compositor frame presentation, so minimum capture latency tracks the active output refresh rate (~16.7 ms at 60 Hz, ~6.1 ms at 165 Hz).
- **3:2 SWAR downscaler approximation:** `downscale_3to2` uses a branchless overlapping 2x2 SWAR kernel rather than exact 3:2 box-filter area weights for speed; use `CAP_REGION` (`crop`) for 1:1 native-sharpness pixel inspection on small text.

## Changelog & License

- Release history: [CHANGELOG.md](CHANGELOG.md)
- License: [MIT](LICENSE) (vendored Wayland XML protocol specs under `native/protocols/` retain their upstream notices)
