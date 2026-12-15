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
