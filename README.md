# Seatbox

[![CI](https://github.com/zerofd/seatbox/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zerofd/seatbox/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/zerofd/seatbox)](https://github.com/zerofd/seatbox/releases)
[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Skydive-style computer use for Linux.**

Give your agent its own desktop. It can open files, switch between apps and fill out forms while you keep using your mouse and keyboard.

Seatbox is an independent, open-source project inspired by [OpenAI’s Skydive](https://openai.com/index/meet-skydive/). Bring your own agent and connect it over [MCP](#connect-an-mcp-client) or [Python](#capture-a-private-desktop-with-python).

![A GTK app opens a CSV, then Chromium records the consignment](docs/media/seatbox-real-app-demo.gif)

Here, Seatbox opens a CSV in a GTK app, reads shipment `NW-8419` and books a pickup in Chromium. The script checks the carrier’s SQLite database to make sure the booking went through exactly once. Both apps run locally as test fixtures.

[Replay the demo](EVALUATION.md#cross-application-demo) · [Inspect the trace](docs/benchmarks/real_app_demo_trace.jsonl) · [See the benchmarks](#measured-latency)

## How it works

A *seat* is a separate Wayland desktop running under Sway. It works on a Linux server without a monitor. Each seat has its own pointer, keyboard, clipboard and session bus.

Seatbox can find a button by its label through Linux accessibility APIs (AT-SPI) or use a DOM selector in Chromium. For a canvas or a custom control, the agent can take a screenshot and click by coordinates. Each action returns a receipt so you can tell whether Seatbox sent the input or verified the result.

## Try the container

This runs a smoke test. Seatbox starts Sway, captures a GTK window and clicks a button. The test checks that the app received the click, that the pixels changed and that an unchanged frame sends zero JPEG bytes. On macOS, Docker runs the Linux desktop. Keep the platform flag on Apple Silicon.

```sh
docker run --rm --platform linux/amd64 ghcr.io/zerofd/seatbox
```

To test this checkout, build the image first.

```sh
docker build --platform linux/amd64 -t seatbox:local .
docker run --rm --platform linux/amd64 seatbox:local
```

## Install from source on Linux

On Ubuntu 24.04, run the following from the repository root with Python 3.11 or later. If you only need Wayland capture and input, you can stop after `make`. The Python package adds private seats, browser and accessibility controls, and the MCP and HTTP servers.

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

Run `seatbox doctor --json` as a regular user. If your current desktop doesn’t support capture or input, you can still try the private seat below. It starts its own compositor.

### Install a release instead

The examples below use the source checkout. For a packaged version on Ubuntu 24.04 x86-64, install the system dependencies above and create a virtual environment. Download the wheel, `seatbox_wl-linux-x86_64` and `SHA256SUMS.txt` from the same [GitHub release](https://github.com/zerofd/seatbox/releases). Check that release’s documentation for the tools and flags it supports.

In the download directory, with the virtual environment active, run the following.

```sh
sha256sum -c SHA256SUMS.txt &&
  python -m pip install seatbox-*.whl &&
  install -m 755 seatbox_wl-linux-x86_64 "${VIRTUAL_ENV:?Activate your virtual environment}/bin/seatbox_wl"
```

Run `unset SEATBOX_WL_BIN` if you previously pointed it at a source build. For browser control, also install Chromium and run `python -m pip install 'playwright>=1.51'`.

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

This example gives an MCP client permission to launch Chromium inside a private seat. Install Chromium and put your virtual environment’s `seatbox` command on the client’s `PATH`. If Seatbox can’t find the browser, set `SEATBOX_CHROMIUM_BIN` to its absolute path.

```json
{"mcpServers":{"seatbox":{"command":"seatbox","args":["mcp","--allow-seat-browser"]}}}
```

Once the client connects, send these `tools/call` arguments in order. The first call creates a desktop named `demo`. The second opens Chromium and returns a screenshot and action results. The last closes the desktop.

**Keep `seat_id` in each call.** If you omit it from an action, Seatbox targets your host desktop.

```json
{"name":"seatbox_seat_create","arguments":{"seat_id":"demo","width":1280,"height":720}}
```

```json
{"name":"seatbox_batch","arguments":{"seat_id":"demo","actions":[{"type":"launch","app":"chromium"},{"type":"navigate","url":"about:blank"}]}}
```

```json
{"name":"seatbox_seat_close","arguments":{"seat_id":"demo"}}
```

For actions that depend on what you just saw, pass the latest `observation_id` to guard against stale screenshots. The server exposes ten tools by default. Run `seatbox mcp --all-tools` to add procedures, pointing, window control, subtasks and diagnostics.

[API contract](docs/CONTRACT_V3.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

### What a seat can access

Apps in a private seat still run under your user account. They can reach your files and the network. Only connect trusted clients. Screenshot masking depends on what apps expose through accessibility APIs and can miss secrets. Use disposable data and a separate account or container for untrusted workloads.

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
