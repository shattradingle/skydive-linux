# Seatbox

[![CI](https://github.com/zerofd/seatbox/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zerofd/seatbox/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/zerofd/seatbox)](https://github.com/zerofd/seatbox/releases)
[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Seatbox gives an automation client a Linux desktop it can observe and control. Start a private Sway session to run GUI tests without moving the pointer on your own desktop. Use Chromium’s DOM or Linux accessibility APIs to interact with named controls, and Wayland capture and input for the rest.

![A GTK app opens a CSV, then Chromium records the consignment](docs/media/seatbox-real-app-demo.gif)

The demo opens a manifest through GTK’s file chooser, reads the reference via AT-SPI, fills a Chromium form and checks the saved SQLite row. Both apps are local test fixtures. The six captures have captions and playback delays for readability. [Trace](docs/benchmarks/real_app_demo_trace.jsonl) · [Reproduce the demo](EVALUATION.md#cross-application-demo)

## Try the container

The published Linux image starts headless Sway, captures a GTK window, checks that an unchanged frame sends zero JPEG bytes, clicks a button and verifies both the app callback and the changed pixels. Docker supplies the Linux environment on macOS. Keep the platform flag on Apple Silicon.

```sh
docker run --rm --platform linux/amd64 ghcr.io/zerofd/seatbox
```

To test this checkout, build the image first.

```sh
docker build --platform linux/amd64 -t seatbox:local .
docker run --rm --platform linux/amd64 seatbox:local
```

## Install from source on Linux

Run these commands from the repository root on Ubuntu 24.04 with Python 3.11 or later. The C daemon can run on its own. Python adds the seat manager, accessibility and browser adapters, MCP and HTTP servers. The wheel and native executable are distributed separately on [GitHub Releases](https://github.com/zerofd/seatbox/releases).

```sh
sudo apt-get install -y gcc make pkg-config libwayland-dev wayland-protocols \
  libwayland-bin libxkbcommon-dev libturbojpeg0-dev sway dbus wl-clipboard \
  python3-venv python3-gi gir1.2-atspi-2.0 at-spi2-core
make -C native -j4 all
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install -e '.[all,dev]'
export SEATBOX_WL_BIN="$PWD/native/seatbox_wl"
```

For a release install on Ubuntu 24.04 x86-64, download the wheel, `seatbox_wl-linux-x86_64` and `SHA256SUMS.txt` together. Verify them with `sha256sum -c SHA256SUMS.txt`, install the wheel in your virtual environment and run `install -m 755 seatbox_wl-linux-x86_64 "$VIRTUAL_ENV/bin/seatbox_wl"`. Leave `SEATBOX_WL_BIN` unset for PATH discovery or point it at the absolute path of the executable.

Run `seatbox doctor --json` to inspect the current session. Without a compatible Wayland desktop it can report missing host control. The private seat below starts its own compositor. Run as a regular user.

## Capture a private desktop with Python

This writes a raw JPEG of a new, empty 1280 × 720 desktop to the current directory. Keep raw captures local when working with sensitive content.

```python
import asyncio
from pathlib import Path

from seatbox.native_client import NativeWaylandClient
from seatbox.seat import SeatConfig, SeatManager


async def main():
    manager = SeatManager()
    result = manager.create(SeatConfig(width=1280, height=720))
    if not result["ok"]:
        raise RuntimeError(result["error"])
    try:
        client = NativeWaylandClient(env=result["handle"].env)
        try:
            await client.start()
            frame = await client.capture(1, 1, scale=1.0, overlay_cursor=False)
            Path("seat.jpg").write_bytes(frame.jpeg_bytes)
        finally:
            await client.close()
    finally:
        manager.stop_all()


asyncio.run(main())
```

## Connect an MCP client

Install Chromium and make the virtual environment’s `seatbox` command available to your MCP client. Set `SEATBOX_CHROMIUM_BIN` to the absolute path of the browser if needed. This stdio configuration enables browser launch inside private seats.

```json
{"mcpServers":{"seatbox":{"command":"seatbox","args":["mcp","--allow-seat-browser"]}}}
```

After initialization, send these `tools/call` parameters in order. Inspect the batch receipt and snapshot before closing the seat.

```json
{"name":"seatbox_seat_create","arguments":{"seat_id":"demo","width":1280,"height":720}}
```

```json
{"name":"seatbox_batch","arguments":{"seat_id":"demo","actions":[{"type":"launch","app":"chromium"},{"type":"navigate","url":"about:blank"}]}}
```

```json
{"name":"seatbox_seat_close","arguments":{"seat_id":"demo"}}
```

The server exposes ten tools by default. `seatbox mcp --all-tools` adds procedures, pointing, window control, subtasks and diagnostics. Omitting `seat_id` targets the host. Use a fresh `observation_id` to guard actions against stale snapshots. See the [API contract](docs/CONTRACT_V3.md) and [troubleshooting guide](docs/TROUBLESHOOTING.md).

**Trust boundary.** A private seat separates the display, input, clipboard and session bus. Apps still run under your account with access to files and the network. Give control only to trusted clients. Image masking relies on what apps expose to accessibility services and can miss secrets. Use disposable data and a separate account or container for untrusted workloads.

## Use the native protocol directly

Inside a disposable wlroots session, this moves that session’s pointer. The daemon reads one command per line and writes a JSON reply for each request.

```sh
printf 'PING\nMOVE 240 160\nQUIT\n' | ./native/seatbox_wl
```

For a screenshot send `CAP 1.0 80 -1 -1 0` followed by a newline. Read the JSON header, then exactly `bytes` bytes of JPEG before reading another reply. `CAP_DIFF 80 -1 -1 0` establishes a reference. Append the returned hash on subsequent requests to receive a changed rectangle or zero JPEG bytes for an unchanged screen. See [how capture works](DESIGN.md).

## Measured latency

Median / p95 in milliseconds on a Ryzen 5 5600, with 50 measured trials per cell. Changing scenes require a new JPEG every time. Static captures allow Seatbox to reuse a cached JPEG. Click timing includes decoding the image and finding the next target. Xvfb runs unpaced. These results depend on the machine, workload and compositor.

| Stack | Changing 1080p | Static 1080p | Click to pixels at 720p |
|---|---:|---:|---:|
| Seatbox · 165 Hz | 6.63 / 7.30 | 2.16 / 2.62 | 12.38 / 12.77 |
| Seatbox · 60 Hz | 6.38 / 6.71 | 6.30 / 6.99 | 16.35 / 16.79 |
| Xvfb · XShm + TurboJPEG | 4.56 / 4.71 | 4.19 / 4.44 | 15.49 / 19.58 |

![Capture and click latency across persistent and command-line backends](docs/media/seatbox-vs-xvfb-chart.svg)

[Raw samples](docs/benchmarks/seatbox_vs_xvfb_raw.csv) · [Method, dependencies and reproduction](EVALUATION.md#comparing-capture-backends) · [Benchmark verifier](scripts/verify_benchmarks.py)
