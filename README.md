# skydive-linux

Skydive captures a Wayland desktop and sends pointer and keyboard input through compositor protocols. It exposes those operations through a CLI, a stdio MCP server, and a local HTTP/WebSocket service. It can also use Chromium's DevTools Protocol and Linux accessibility APIs to read or change application state.

Run Skydive on an existing wlroots compositor or start a private headless Sway session for automation. Sway sessions have their own display and clipboard. Treat them as desktop isolation within the current Unix account.

## Build and run

You need Linux, Python 3.11 or newer, and a compositor that exposes the Wayland protocols required for capture and virtual input. On Debian or Ubuntu, install the native build dependencies:

```bash
sudo apt-get install gcc make pkg-config libwayland-dev wayland-protocols \
  libwayland-bin libxkbcommon-dev libturbojpeg0-dev
make -C native -j4
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[all]'
skydive doctor --json
```

From a supported Wayland session, capture a frame or start the MCP server:

```bash
skydive cap capture.jpg
skydive mcp
```

The native executable is built separately from the Python package. To use an installed wheel outside the checkout, put `skydive_wl` on `PATH` or set `SKYDIVE_WL_BIN` to its absolute path.

For private sessions, install `sway`, `dbus`, and `wl-clipboard`. Browser automation needs Chromium or Chrome and the `browser` extra, which is included in `all`. Set `SKYDIVE_CHROMIUM_BIN` if the browser executable is outside `PATH`. AT-SPI requires PyGObject and the Atspi introspection typelib. When using distro packages such as `python3-gi` and `gir1.2-atspi-2.0`, create the virtual environment with the system Python and `--system-site-packages`. Local OCR needs `tesseract-ocr`.

## Tests and evaluation

```bash
python -m pip install pytest pytest-asyncio
python -m pytest -q -m 'not integration'
```

See [Evaluation](EVALUATION.md) for the integration environment, benchmark commands, and measurement scope. See the [API contract](docs/CONTRACT_V3.md) and [troubleshooting guide](docs/TROUBLESHOOTING.md) for protocol details and known limitations.

## License

MIT. The vendored Wayland protocol definitions carry their own notices.
