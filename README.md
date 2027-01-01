# skydive-linux

[![CI](https://github.com/zerofd/seatbox/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zerofd/seatbox/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Low-latency Wayland/wlroots computer-use engine, isolated multi-seat runtime, and stdio MCP server built on a persistent C99 capture and input daemon (`skydive_wl`).

![skydive-linux architecture, measured latencies, and live capture proof](docs/media/skydive-architecture-benchmarks.png)

## What It Does

- Captures frames and injects pointer/keyboard input through one persistent C99 daemon (`native/skydive_wl.c`) over `zwlr_screencopy_v1`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1`.
- Routes desktop actions down a semantic-first ladder: IPC / terminal, Chromium CDP DOM, AT-SPI2 accessibility, template tracking / local OCR / local VLM pointing, and parameterized zero-VLM procedures.
- Spawns isolated headless Sway seats (`skydive_seat_create`) with private D-Bus/AT-SPI2 registries and clipboards so agents don't hijack your mouse or focus.
- Runs full-duplex live audio/video sessions (`live-gemini`, `live-openai`) and local 60-FPS controllers for timed or moving interfaces.
- Supports warm CLI providers (`codex`, `claude`, `agy`, `opencode`, plus CLI/API presets for `cursor`, `grok`, `kiro`, `pi`, Ollama, LM Studio, Groq, OpenRouter, OpenAI, Anthropic, Gemini), OS keyring storage via `secret-tool`, persistent SQLite sessions, FTS5/BM25 app UI memory, and optional built-in `faster-whisper` voice (`skydive[voice]`).

## Quick Start

Requires Linux, Python 3.11+, and a wlroots compositor (Hyprland, Sway, or private headless Sway).

### One-command install

```bash
./scripts/install-linux.sh           # add --voice for local faster-whisper, --hyprland-bind for hotkeys
skydive doctor --json
```

### Manual install

```bash
# Debian / Ubuntu build deps
sudo apt-get install gcc make pkg-config libwayland-dev wayland-protocols \
  libwayland-bin libxkbcommon-dev libturbojpeg0-dev

make -C native -j4 all
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install -e '.[all]'   # or '.[all,voice]' for local faster-whisper
skydive doctor --json
```

If running a wheel outside the checkout, put `native/skydive_wl` on `PATH` or set `SKYDIVE_WL_BIN=/path/to/skydive_wl`.

### Common commands

```bash
skydive cap capture.jpg              # single frame
skydive mcp                          # stdio MCP server (22 tools)
skydive serve --port 8799            # local HTTP + WebSocket daemon
skydive do "open calculator"         # local grammar or split-brain planner
skydive bar                          # floating Wayland command + steering bar
skydive pip wayland-2                # PiP viewer for an isolated Sway seat
skydive desktop --offline-demo       # zero-account offline draft exercise
skydive providers list               # detected CLIs, API presets, saved profiles
skydive voice status                 # local STT / capture / TTS status
skydive sessions list                # saved persistent sessions
skydive connect claude               # register MCP server in host config
```

## Architecture

1. **Control plane (`skydive/mcp_server.py`, `skydive/server.py`, `skydive/cli.py`)** - 22 stdio MCP tools, HTTP/WS server, monotonic `observation_id` fences, `InputGuard` takeover detection, and baton pauses for `login`, `2fa`, `captcha`, `kyc`, and `approval`.
2. **Semantic router (`skydive/router.py`, `skydive/adapters/`)** - IPC/terminal, Chromium CDP, AT-SPI2, visual tracking, local OCR, VLM pointing, and zero-VLM procedure replay.
3. **Persistent C99 daemon (`native/skydive_wl.c`)** - Reused `memfd_create`/`wl_shm_pool` buffers, all 8 `wl_output` transforms, HiDPI scaling, SWAR downscaling, 64-bit `CAP_DIFF` dirty-rect scanning, `memcmp`-guarded TurboJPEG cache reuse, and an EOF/signal watchdog (`release_all_inputs`) so crashes don't leave stuck keys.
4. **Isolated seats (`skydive/seat.py`, `skydive/hub.py`)** - Per-seat headless Sway compositors with private D-Bus/AT-SPI2 and clipboards under memory and concurrency caps.
5. **Memory, sessions, providers, voice (`skydive/app_memory.py`, `skydive/session_store.py`, `skydive/warm_providers.py`, `skydive/provider_profiles.py`, `skydive/voice_engine.py`)** - SQLite FTS5/BM25 UI memory (verified-only, TTL, secret-scrubbed), restart/provider-switch session handoff, Linux `secret-tool` keyring storage, and optional local STT/TTS.

Full API schema and receipt contract: [docs/CONTRACT_V3.md](docs/CONTRACT_V3.md). Troubleshooting: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Benchmarks

### Native Wayland I/O

Measured on AMD Ryzen 5 5600, RX 6600 (Vulkan RADV for local VLM tests), headless Sway (`WLR_BACKENDS=headless`, `WLR_RENDERER=pixman`).

```bash
python3 bench_latency.py -n 100 --diff --json
python3 bench_click.py -n 50 --refresh 165 --seed 45
python3 bench_rl_scorecard.py --capture-on-step --json-out replay.json
python3 bench_models.py --providers codex,claude,agy,opencode --md docs/MODELS.md
python3 bench_screenspot.py --dataset screenspot.jsonl --profile qwen3vl-2b
```

| Workload | Scope & Config | Samples | p50 | p95 | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Stationary JPEG cache reuse | `memcmp`-verified repeat frame (`bench_click.py`) | 30 | **0.33 ms** | 1.00 ms | Reuses cached JPEG bytes on static pixels |
| `skydive_snapshot` (MCP) | `1920x1080` -> `1280x720` SWAR 3:2 + TurboJPEG, 165 Hz Sway | 100 | **6.01 ms** | 7.80 ms | Paced by 165 Hz compositor cadence |
| `CAP_DIFF` (static scene) | 64-bit dirty-rect scan + hash check, 165 Hz Sway | 100 | **6.02 ms** | 7.83 ms | `100/100` unchanged, `0` JPEG bytes emitted |
| `CAP` (`cap_full`, 60 Hz Sway) | `1920x1080` -> `1280x720` q75, default 60 Hz Sway | 100 | **16.24 ms** | 22.80 ms | Paced by 60 Hz frame interval |
| Click -> verified next frame | Move + click + settle + RGB detect, `1280x720@165Hz` | 50 | **12.45 ms** | 13.28 ms | Includes 2.49 ms p50 target detection |
| `grim -t jpeg -q 75` baseline | Subprocess per capture on same `1920x1080@165Hz` Sway | 20 | **18.62 ms** | 25.33 ms | Reconnects Wayland + reallocates SHM per frame |
| Local VLM pointing (Vulkan RADV) | RX 6600, `llama.cpp` Vulkan RADV + GBNF | 20 targets (500+ runs) | **316-464 ms** | - | `20/20` target hits |

### Real-Time Arena (`e6e7c86` baseline)

Three consecutive clean-checkout 13-task sweeps on commit **`e6e7c86`** (tag `v0.5-certified-789`), `gemini-4-live` over `live-gemini`, frozen Arena `ea8252910bd0`, `arena_proof.py --require-all` exit `0` on all three:

| Sweep | All-13 | Core-5 | Valid | Flags |
| --- | ---: | ---: | ---: | --- |
| `cert-61` | **774.2** | 663.4 | 13/13 | none |
| `cert-62` | **799.4** | 726.2 | 13/13 | none |
| `cert-63` | **794.6** | 704.6 | 13/13 | none |
| **3-sweep mean** | **789.41** | **698.07** | **39/39** | none |

Per-task breakdown and synthetic transfer results: [docs/BENCHMARKS_ARENA.md](docs/BENCHMARKS_ARENA.md). Note: these scores are strictly for `e6e7c86`; later `v0.6`/`v0.7` desktop additions haven't been re-run on Arena yet.

More evaluation notes: [EVALUATION.md](EVALUATION.md).

## How It Compares

| Feature | `skydive-linux` | `BUADive` | `Freefall` |
| --- | --- | --- | --- |
| Target OS | Linux (Wayland / wlroots) | Windows, macOS, Linux | macOS |
| Isolated headless multi-seat | Yes (`SwarmSeatHub` / Sway) | No (single desktop) | No |
| MCP + HTTP/WS server | Yes (22 tools) | No | No |
| Full-duplex live AV + 60-FPS controllers | Yes (Arena **789.4** on `e6e7c86`) | Planned in `DIVE5.md` | No |
| Built-in cross-platform tray / notch app | No (Wayland overlay/bar) | Yes (Rust) | Yes |
| Local sub-1B trained grounder weights | Pluggable (`dive-vision-0.8b`, `qwen3vl-2b/4b`, `showui-2b`) | Ships `Dive-Vision-0.8B` | No |

If you want a packaged Windows/macOS voice companion, use `BUADive`. If you want fast Linux/Wayland automation, isolated seats, MCP, or real-time live audio/video control, use `skydive-linux`.

## Tests

```bash
make -C native clean && make -C native -j4 all && make -C native asan
python3 -m pytest -q -m "not integration"
python3 -m pytest -q -rs -m integration
```

## Known Limitations

- **Model latency still dominates end-to-end steps.** Desktop I/O is ~6-12 ms; any step calling a local or remote VLM waits on inference. Prefer CDP, AT-SPI2, terminal IPC, or saved procedures where possible.
- **wlroots compositors only.** Requires `zwlr_screencopy_v1`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1` (Sway, Hyprland, etc.). No X11, GNOME Mutter, or KDE KWin support.
- **Shared-desktop input guard.** Wayland blocks unprivileged global keystroke capture, so on a shared host `InputGuard` watches pointer drift and focus changes. Use isolated headless Sway seats for unattended runs (note: user-level desktop isolation, not kernel/container sandboxing).
- **Compositor refresh pacing.** `zwlr_screencopy_v1` waits for frame presentation (~16.7 ms at 60 Hz, ~6.1 ms at 165 Hz).
- **3:2 SWAR downscaler.** Uses an overlapping 2x2 kernel for speed rather than exact box filtering. Pass `crop` (`CAP_REGION`) for 1:1 text inspection.
- **v0.6/v0.7 not yet re-run on Arena.** Benchmark numbers in `docs/BENCHMARKS_ARENA.md` are from `e6e7c86`.

## Changelog & License

- Release history: [CHANGELOG.md](CHANGELOG.md)
- License: [MIT](LICENSE) (vendored Wayland XML protocol specs under `native/protocols/` keep their upstream notices)
