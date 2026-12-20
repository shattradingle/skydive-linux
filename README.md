# skydive-linux

A low-latency Wayland/wlroots computer-use engine and MCP server, written in C and Python. No root, no `/dev/uinput`, no spawning `grim` per screenshot.

Tested on Hyprland and headless Sway.

## Why

Most Linux desktop automation tools shell out to `grim` for every frame (~95 ms) and block on accessibility tree dumps before asking a model what to click. `skydive-linux` keeps one C daemon (`native/skydive_wl.c`) connected over Wayland reusing a single `memfd` `wl_shm` buffer, `libturbojpeg`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1`. Python talks to it over stdin/stdout pipes.

## What's fast (and what isn't)

Measured on Hyprland (1920x1080 -> 1280x720 JPEG):

- Capture + downscale + cursor overlay + FNV-1a hash + TurboJPEG + IPC: ~6-8 ms on an idle display (~131 FPS ceiling, ~12x faster than `grim`).
- Virtual pointer / keyboard dispatch: <0.2 ms.
- Hyprland Unix-socket IPC: ~0.05 ms.
- Verified click-to-changed-frame loop in headless Sway at 165 Hz: 12.1-12.3 ms median (p95 12.6-12.9 ms), excluding AI inference.
- Optional template-tracked repeat clicks after initial model selection: 6.4-13.1 ms median at 165 Hz (500/500 across 5 random seeds).

The actual bottleneck for general-purpose computer use is still model inference latency, not desktop capture or input. See the local vision numbers below.

## Layout

- `native/skydive_wl.c` - persistent Wayland daemon (screencopy, SWAR 3:2/2:1 downscale, in-band cursor drawing, exact pixel-match JPEG cache, live output geometry/scale/transform tracking, virtual pointer/keyboard).
- `skydive/contracts.py` - shared v2 action validation, truthful status vocabulary (`verified`, `executed_unverified`, `blocked`, `failed`, `interrupted`, `timed_out`), and fail-fast batch semantics.
- `skydive/policy.py` - scoped capability policy (launch disabled by default), endpoint-bound credentials, loopback/auth binding guards, and log redaction.
- `skydive/runtime.py` - shared runtime wiring (daemon client, executor, guard, fence, observations, cross-process desktop ownership lock, AX, VFS, timing).
- `skydive/executor.py` - action dispatch (including verified `set_value`, `activate`, `ensure_checked`, `wait_until`), complete-command text delivery with clipboard ownership safety, `finally` input release.
- `skydive/input_guard.py` - yields when human mouse movement is detected and requires explicit resume with a fresh observation; tracks and releases held buttons/keys/modifiers on abort.
- `skydive/timing.py` - stale-frame fence, opaque `ObservationRegistry`, and bounded stage latency recorder.
- `skydive/streaming_parser.py` - incremental SSE JSON/NDJSON parser (buffers mutations by default until complete and validated).
- `skydive/ax_tree.py` - opt-in AT-SPI2 extractor with explicit `Atspi.Text.get_text` exact untrimmed readback, protected-field exclusion, and degenerate-bounds detection.
- `skydive/hypr_ipc.py` & `skydive/window_control.py` - Hyprland IPC, window-scoped capture, fit, post-focus re-planning, and active-window swap guards.
- `skydive/pointing.py` & `skydive/tracking.py` - presence-first pointing (`found`/`absent`/`ambiguous`/`error`), AX preference, window-crop remapping, and identity-guarded OpenCV template tracking.
- `skydive/procedures.py` & `skydive/job_suite.py` - parameterized reusable workflows (zero coordinates/screenshots/values) with drift invalidation and a 6-job headless oracle benchmark suite.
- `skydive/mcp_server.py` & `skydive/server.py` - stdio MCP server and localhost HTTP/WS daemon (`127.0.0.1:8799`, optional `--allow-remote --auth-token`).
- `skydive/doctor.py` - capability probe (`skydive doctor --json`) with degraded capability diagnostics.

## Build and run

System dependencies (Debian/Ubuntu names): `gcc`, `make`, `pkg-config`, `libwayland-dev`, `wayland-protocols`, `libwayland-bin`, `libxkbcommon-dev`, `libturbojpeg0-dev`.

```bash
# Clean parallel build (regenerates Wayland protocols via wayland-scanner)
make -C native clean && make -C native -j4 all

# Clean editable or wheel install (set SKYDIVE_WL_BIN if invoking outside checkout)
pip install -e .

# Run display-free unit tests vs headless Sway integration tests
pytest -q -m "not integration"
pytest -q -m integration

# Verify compositor protocols, IPC, clipboard, and optional deps
skydive doctor --json

# Run stdio MCP server
skydive mcp

# Run localhost HTTP + WebSocket server
skydive serve --port 8799 --ring

# Single screenshot with cursor overlay
skydive cap /tmp/out.jpg

# Window-scoped capture and dry-run action check (Hyprland)
skydive win cap <window> /tmp/win.jpg
skydive win act <window> '[{"type":"click","x":500,"y":500}]' --dry-run

# Run the streaming agent against any OpenAI-compatible endpoint
SKYDIVE_API_BASE=http://127.0.0.1:8080/v1 SKYDIVE_API_KEY=local \
  skydive run "open a terminal and run ls"
```

## Notes on behavior and safety

- Requires a wlroots compositor exposing `zwlr_screencopy_manager_v1`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1`. `skydive doctor --json` reports `full_control`, `read_only`, or `unavailable`.
- Only 32-bit `XRGB8888`, `ARGB8888`, `XBGR8888`, and `ABGR8888` SHM formats are accepted; anything else returns `unsupported_shm_format`.
- Exact 3:2 (1920x1080 -> 1280x720) and 2:1 downscales use a branchless SWAR area average so 1 px lines survive (~0.69 ms in a standalone microbenchmark vs ~0.75 ms nearest-neighbor and ~5.9 ms general bilinear, and ~11% smaller JPEGs on a typical desktop). Other ratios fall back to nearest-neighbor.
- The native helper caches the last full or region JPEG and skips re-encoding only when dimensions, region origin, pixel format, quality, and all post-cursor bytes match.
- `skydive serve` binds `127.0.0.1` only. The `launch` action runs arbitrary commands through Hyprland `exec`, so keep MCP and HTTP endpoints local to trusted callers.
- `skydive win act` checks action coordinates against the target window bounds by default (`move`, clicks, `scroll`, `drag` with either `from`/`to` or `from_x`/`from_y`/`to_x`/`to_y`) and blocks background `send_shortcut` between two XWayland windows.
- `skydive_run_subtask` reuses the MCP server's running daemon instead of spawning a second Wayland client.
- Accessibility extraction is opt-in (`include_ax=true`, `skydive ax`, or `skydive run --ax`). `{"type":"inspect","crop":[x,y,w,h]}` returns a native-resolution crop while keeping full-display 0..1000 coordinates.
- Default press hold is 1 ms (`ExecutorSettings.press_ms`). Batches capture immediately and poll up to 50 ms for a hash change; wait/sleep/clipboard/VFS-only batches take one capture unless `settle_ms` is set explicitly.

## Benchmarks

Run from the repo root after `make -C native`:

- `python3 bench_latency.py -n 30` - in-process MCP snapshots, empty batches, and scripted SSE turns against your current desktop (no screenshots saved or sent).
- `python3 bench_click.py -n 100` - private headless Sway compositor with a GTK 3 target (needs `sway`, GTK 3, PyGObject, Pycairo, Pillow). Add `--refresh 165` for a 1280x720 165 Hz output. Checks stationary JPEG reuse, cursor move, quality, scale, and region capture before timing.
- `python3 bench_vision.py --llama --seed 1000 -n 20` - times local `llama-server` pointing on seeded synthetic scenes without touching the desktop.

### Local pointing benchmarks (RX 6600)

`skydive.pointing.locate_target()` defaults to a GBNF grammar forcing bare `[x1,y1,x2,y2]` output (configurable via `SKYDIVE_POINTING_URL` and `SKYDIVE_POINTING_MODEL`; pass `use_grammar=False` to turn it off). Cache-free (`cache_prompt: false`, disjoint seeds) results on an RX 6600:

| Backend / model | Format / image | Suite | Wall p50 | Wall p95 | Prompt | Decode | Hits |
|---|---|---|---:|---:|---:|---:|---:|
| ROCm `qwen3-vl:2b-instruct` (F16 mmproj) | fenced JSON bbox (41-44 tok) | distractors (480x270) | 504.8 ms | 566.9 ms | 148.9 ms | 329.9 ms | 20/20 |
| ROCm `qwen3-vl:2b-instruct` (F16 mmproj) | fenced JSON bbox (44 tok) | UI buttons (800x450) | 654.2 ms | 801.0 ms | 260.2 ms | 361.6 ms | 20/20 |
| Vulkan RADV `qwen3-vl:2b-instruct` (F16 mmproj) | GBNF `[x1,y1,x2,y2]` (18 tok) | distractors (480x270) | 319.3 ms | 332.7 ms | 168.0 ms | 138.7 ms | 20/20 |
| Vulkan RADV `qwen3-vl:2b-instruct` (F16 mmproj) | GBNF `[x1,y1,x2,y2]` (18 tok) | UI buttons (640x360) | 439.5 ms | 448.5 ms | 274.2 ms | 143.1 ms | 20/20 |
| Vulkan RADV `qwen3-vl:2b-instruct` (Q8_0 mmproj) | GBNF `[x1,y1,x2,y2]` (18 tok) | UI buttons (480x270) | 316.2 ms | 346.6 ms | 160.3 ms | 142.9 ms | 20/20 |
| Vulkan RADV `qwen3-vl:2b-instruct` (Q8_0 mmproj) | GBNF `[x1,y1,x2,y2]` (18 tok) | UI buttons (800x450) | 464.1 ms | 572.8 ms | 292.3 ms | 143.0 ms | 20/20 |
| Vulkan RADV `qwen3-vl:2b-instruct` (Q8_0 mmproj) | bracketless `csv4` (16 tok) | UI buttons (640x360) | 509.0 ms | 632.8 ms | 283.9 ms | 180.4 ms | 5/20 |
| Vulkan RADV `Holo-3.1-0.8B` `Q4_K_M` | GBNF `{"x":int,"y":int}` | distractors / UI | 215.9-254.7 ms | 278.3-345.6 ms | 124.5-161.6 ms | 68.3-73.6 ms | 0-3/20 |

On RX 6600 (`gfx1032`), use a Vulkan RADV build of `llama.cpp` (`b13494`+) instead of ROCm with `HSA_OVERRIDE_GFX_VERSION=10.3.0`. The ROCm override occasionally hung in uninterruptible driver sleep (`D<l`) and spiked UI p95 to 2672 ms; Vulkan ran 500+ requests without a hang and stayed at 448-573 ms p95. Leave `-fa` off (slower decode on both backends here), and keep `--image-max-tokens` at 256 or higher for UI targets (128 dropped accuracy to 13-16/20).

```bash
LD_LIBRARY_PATH="$LLAMA_VULKAN_DIR" "$LLAMA_VULKAN_DIR/llama-server" \
  --host 127.0.0.1 --port 11480 \
  -m "$MODEL_GGUF" --mmproj "$MMPROJ_GGUF" \
  --alias qwen3-vl:2b-instruct -c 2048 -np 1 -ngl 99 \
  --image-min-tokens 16 --image-max-tokens 256
```

### Model-guided repeat clicks (opt-in)

With `opencv-python-headless` and `numpy` installed (`pip install -e ".[tracking]"`):

```bash
python3 bench_click.py --track --refresh 165 --seed 17 -n 100
```

`TrackedTarget.capture()` uses `scale=0.5` (640x360 on 1280x720) so it hits the exact 2:1 SWAR box filter; 480x270 showed 30-34 px centering drift on 2 of 3 random starts and missed on a 60x60 target. With 0.5x on Vulkan RADV + `Q8_0` mmproj, seeds 17, 42, 99, 123, and 256 all passed 100/100 verified clicks (`525-650 ms` warm acquisition, `6.4-13.1 ms` median repeat loop at 165 Hz).

In Python, call `TrackedTarget.capture(agent)` and `TrackedTarget.acquire(frame, description)`, then pass each fresh frame to `tracker.propose(frame)` and stop on `None` or a geometry error. The tracker assumes a distinct target whose appearance and scale don't change, and a frame hash change alone does not prove task success. The default agent leaves tracking off.

## License

MIT
