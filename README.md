# skydive-linux

Ultra-low-latency Linux/Wayland computer-use engine modeled on our static reverse engineering of OpenAI `Skydive.app` (`26.1213.1002518`) + `@oai/sky` (`0.8.6`).

## Measured Performance (Hyprland 1920×1080 → 1280×720 JPEG q75)
- **Steady-state capture + downscale + AI cursor composite + FNV-1a hash + TurboJPEG + IPC:** **7.6 ms avg** (`5.88 ms` min, **131.5 FPS**, `72.5 KB`/frame) — **12× faster** than spawning `grim` (`96 ms`).
- **Wayland virtual pointer/keyboard input:** **<0.2 ms** via persistent `zwlr_virtual_pointer_v1` & `zwp_virtual_keyboard_v1` (zero root / `sudo` / `/dev/uinput` required).
- **Hyprland Unix-socket IPC:** **0.05 ms** (`50 µs`).
- **Incremental token-streamed command parser:** **0.057 ms** per 4-command stream.

## Architecture (Skydive Parity)
- `native/skydive_wl.c` — Persistent C Wayland daemon reusing a single `memfd` `wl_shm` buffer (`zwlr_screencopy_manager_v1`), SIMD `libturbojpeg`, in-band AI cursor compositing, fast FNV-1a frame hashing, `zwlr_virtual_pointer_v1` (absolute + relative/pointer-lock + smooth scroll), and `zwp_virtual_keyboard_v1` (XKB keymap).
- `skydive/streaming_parser.py` — Incremental SSE token parser (`begin` / `delta` / `ready` / `cancelled`) that starts typing live characters (`text_append`) while model tokens are still streaming.
- `skydive/executor.py` — High-speed action executor (`move`, `click`, `double_click`, `right_click`, `drag`, `scroll`, `text`, `press`, `hold`, `release`, `hotkey`, `sleep`, `vfs`, `inspect`, `finish`), `CursorSpeed` smoothstep interpolation, clipboard-backed instant paste with save/restore, and normalized `0..1000` or AX `element_id` targeting.
- `skydive/input_guard.py` — Human-input conflict detector (`InputGuard` cursor-drift & quiet periods), `HeldInputRelease` (guarantees zero stuck keys/buttons on abort), and `ClickPacing` review gate.
- `skydive/timing.py` — `FrameSubmissionFence` (rejects stale-frame actions) + `AVASTiming` multi-stage latency profiler.
- `skydive/ax_tree.py` — AT-SPI2 accessibility extractor with stable compact decimal element IDs and structural diffing (`+ ADDED` / `~ CHANGED` / `- REMOVED`).
- `skydive/frame_stream.py` — Continuous background `FrameRingBuffer` with sub-10ms visual change wakeups.
- `skydive/vfs.py` — In-memory per-task scratchpad VFS (`list`/`read`/`write`/`append`/`search`/`patch`).
- `skydive/mcp_server.py` & `skydive/server.py` — Stdio MCP server (`skydive_snapshot`, `skydive_batch`, `skydive_ax_state`, `skydive_timing`) and local HTTP/WebSocket daemon (`127.0.0.1:8799`).

## Usage
```bash
# Build native Wayland engine
make -C native

# Benchmark capture + TurboJPEG + HyprIPC + streaming parser
skydive bench

# Capture a single frame with cursor overlay
skydive cap /tmp/out.jpg

# Dump compact AT-SPI2 tree
skydive ax

# Run real-time streaming CUA agent (uses or-pin :8795 by default)
skydive run "open a new browser tab and search for hyprland"

# Run stdio MCP server for any AI agent
skydive mcp

# Run local HTTP + WebSocket daemon
skydive serve --port 8799 --ring
```

## Latency controls and checks

Snapshots and standalone turns default to vision. For accessibility IDs use
`skydive_snapshot(include_ax=true)`, `skydive_ax`, or `skydive run --ax`.
The agent can request one detailed observation with
`{"type":"inspect","ax":true}`. Use `--no-ax` to disable that request too.
For small text, `{"type":"inspect","crop":[100,200,300,400]}` returns a
native-resolution region. Coordinates remain relative to the entire display.

Default clicks and key chords hold for 1 ms. For applications that sample
input less frequently, increase `ExecutorSettings.press_ms`. Typing uses
cumulative deadlines to limit timer drift. The native helper still captures
every requested frame. It reuses the last full JPEG only when dimensions,
pixel format, quality and every pixel after cursor compositing match.

Ordinary batches capture immediately and poll for a changed frame for up to
50 ms plus the final capture. Set `settle_ms` higher for slow apps or zero
for one capture. Batches containing only waits, sleeps, clipboard reads or
VFS actions default to one capture. An explicit `settle_ms` overrides this.
A changed hash alone cannot establish task completion.
The agent overlaps a post-action capture with streamed responses. Its model
still receives one image per request. Check `sendToFirstAction` for elapsed
time to the first executable command, including provider latency.

Run from the repository root after building the native helper.

- `python3 bench_latency.py -n 30` measures live in-process MCP snapshots,
  empty batches and scripted zero-wait SSE turns on the current desktop.
  The HTTP transport stays in memory. No screenshots are saved or sent.
- `python3 bench_click.py -n 100` creates a private headless Sway display.
  Requires Sway, GTK 3, PyGObject, Pycairo and Pillow. Each timed trial starts
  with an available JPEG, locates a red square, clicks it and captures the
  changed display. The target app confirms each hit. The first trial warms up.
  Add `--refresh 165` to test a 1280×720 headless output at 165 Hz.
  Before timing, the benchmark checks stationary JPEGs, cursor movement,
  quality, scaling and a region capture. Stationary processing excludes the
  compositor wait and IPC. Neither benchmark includes AI inference.

### Local vision benchmark

`bench_vision.py` times the first response text and first complete coordinate
pair for a single red square on a black background. It never captures or
controls the desktop. It scores normalized 0–1000 coordinates against the
original 60-pixel target. This tests pointing only, outside the agent loop.

For Ollama, serve on 127.0.0.1:11479, pull `qwen3-vl:2b-instruct` on that
instance and run `python3 bench_vision.py -n 20`. For the tested RX 6600
setup, the following launches the bundled llama-server directly using the
downloaded Instruct weights. Adapt the library and model paths for other
installations. The gfx1030 override is specific to this ROCm setup.

```bash
(
  export HSA_OVERRIDE_GFX_VERSION=10.3.0
  export LD_LIBRARY_PATH=/usr/lib/ollama:/usr/lib/ollama/rocm_v7_2
  export GGML_BACKEND_PATH=/usr/lib/ollama/rocm_v7_2/libggml-hip.so
  cd /data/zero/skydive-models/blobs || exit 1
  /usr/lib/ollama/llama-server --host 127.0.0.1 --port 11480 \
    -m sha256-bd2179e37645d5435e0214e5399e5997408a7e9685ba527cbb60726e6a32fd99 \
    --mmproj sha256-4dc7bc5863d7fc3ad784acf677f72f009ab5fd3758855f1996b678b621817190 \
    --alias qwen3-vl:2b-instruct -c 2048 -np 1 -ngl 99 \
    --image-min-tokens 16 --image-max-tokens 256
)
```

In another terminal, run `python3 bench_vision.py --llama --seed 1000 -n 20`.
Use `--input-size 224` to downsample the same scenes. Change the seed for
fresh trials since repeated images can benefit from server caching.

### Model-guided repeat clicks

With the llama-server above running, install the optional tracking dependencies
(`python3 -m pip install opencv-python-headless numpy` in your environment).
Run the isolated GTK target in headless Sway with a randomized start.

```bash
python3 bench_click.py --track --refresh 165 --seed 17 -n 100
```

The local model selects a box on the first 480×270 capture. The benchmark
times acquisition and the first verified click separately. Repeat timing
includes visual matching, input, a changed frame and a GTK hit acknowledgement.
Each click moves the target. Change the seed to avoid repeating a cached prompt.
Without `--track`, the benchmark uses its original color detector.

For an opt-in Python workflow, call `await TrackedTarget.capture(agent)` from
`skydive.tracking`, then `await TrackedTarget.acquire(frame, description)`.
Pass a **fresh** capture to `tracker.propose(frame)` before each action. Stop
on `None` or a geometry error. Pass approved proposals to the agent executor
with the same frame's generation and capture timestamp. The tracker never
clicks by itself. It assumes a visually distinct target whose appearance and
scale stay constant. A changed frame alone cannot confirm task success.
Verify the application's response before repeating. Model selection can miss,
and a visually similar control can be mistaken for the target. The default
agent does not enable tracking.
