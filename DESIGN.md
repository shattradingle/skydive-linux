# Why seatbox is built like this

The standard Linux computer-use setup shells out to `grim`, `ydotool`, and a VLM on every turn. That burns 20–40 ms per screenshot just reconnecting to Wayland and reallocating shared memory, invites focus races on multi-window desktops, and spends 400 ms–2 s in a vision model for clicks that CDP or AT-SPI2 could have resolved deterministically in a few milliseconds.

I built `seatbox` to get desktop I/O out of the critical path and keep vision models as a fallback instead of the default loop.

## Why a persistent C99 daemon instead of `grim` + `ydotool`

Shelling out to `grim` and `ydotool` would have meant zero C code to maintain, and I looked at that first. It broke down immediately on three fronts:

- **Per-frame reconnect and SHM churn.** On my Ryzen 5 5600 benchmark setup, `grim -t jpeg -q 75` under 165 Hz headless Sway sits at `17.88 ms` p50 at `1920x1080` (`15.41 ms` at `1280x720`), whereas `native/seatbox_wl.c` hits `6.04 ms` at `1080p` and `6.10 ms` at `720p` by holding a single `wl_display` connection and reusing one `memfd_create` / `wl_shm_pool` backing buffer across frames. Even against a persistent C99 `XShmGetImage + XTest` baseline on `Xvfb` (`benchmarks/xshm_bench.c`), `seatbox_wl` is `2.4x` faster on click-to-redraw E2E (`9.52 ms` vs `23.02 ms`) and burns `6.2x` less CPU on static 1080p `CAP_DIFF` (`40.0 ms` vs `250.0 ms`).
- **No static-screen short circuit.** An agent waiting on a page load or spinner shouldn't re-encode unchanged 1080p frames. `seatbox_wl` keeps the previous frame in memory for `CAP_DIFF` dirty-rect scanning (`0` JPEG bytes on static screens) and runs an O(1) hash pre-filter + `memcmp`-verified `JpegCache` (`compress_with_cache()`) before calling TurboJPEG.
- **Input isolation.** `ydotool` talks to `/dev/uinput`, requires root/uinput privileges, and injects globally instead of per seat. Using Wayland's `zwlr_virtual_pointer_v1` and `zwp_virtual_keyboard_v1` keeps synthetic input bound to the target seat's compositor.

`native/seatbox_wl.c` (1,790 lines of C99 compiled with `-Wall -Wextra -Werror`) also handles all 8 `wl_output` transforms, `zxdg_output_v1` logical coordinates for HiDPI scaling, and in-band cursor crosshair compositing.

One deliberate shortcut inside the C daemon is `downscale_3to2()`. For the `1920x1080 -> 1280x720` default capture path, I skipped an exact area-weighted 3:2 box filter in favor of an overlapping 2x2 branchless SWAR average (`avg_px()`). Exact 3:2 resampling makes tiny UI text slightly crisper, but the SWAR kernel runs in ~0.7 ms at 1080p in plain C99 with no SIMD intrinsics; whenever an agent actually needs 1:1 sharpness on small text, it calls `CAP_REGION` (`crop`) at native resolution instead.

## Keeping the VLM out of routine clicks

Fast pixels only remove desktop I/O overhead — they don't fix a 1-second vision call on every button click. The Python side is split so deterministic paths run first and visual pointing only runs when nothing structured knows the target:

- **Fenced observations (`seatbox/timing.py`, `seatbox/mcp_server.py`, `seatbox/server.py`).** Every snapshot returned across the 19 stdio MCP tools or the local HTTP/WS server carries a monotonic `observation_id` and compositor generation tracked by `FrameSubmissionFence`. If the UI shifts between planning and dispatch, a stale click gets rejected instead of hitting whatever slid under the cursor.
- **Semantic-first ladder (`seatbox/router.py`, `seatbox/adapters/`).** `ActionRouter` walks downward in determinism: direct IPC/terminal -> Chromium CDP DOM (`browser_cdp.py`, covering open Shadow DOM, same-origin iframes, and React controlled inputs) -> AT-SPI2 (`atspi_adapter.py`) -> template tracking (`tracking.py`) and local Tesseract OCR -> VLM pointing. Once a trace succeeds and verifies, `compiler.py` and `procedures.py` can compile it into a secret-free parameterized procedure that replays with zero VLM calls.
- **Private headless Sway seats (`seatbox/seat.py`, `seatbox/hub.py`).** Each seat boots its own `sway` (`WLR_BACKENDS=headless`, `WLR_RENDERER=pixman`) with an isolated D-Bus session, AT-SPI2 registry, and clipboard so background runs never fight my pointer or clobber my clipboard.

## Wayland and headless-browser failure modes that forced rewrites

A few real failures shaped the current daemon and seat launcher far more than the initial design did.

**Odd-width `CAP_DIFF` rows tripped UBSan.** `CAP_DIFF` compares 32-bit BGRA rows 8 bytes at a time to find the dirty bounding box without encoding static frames. My first pass cast `cur_row + x` straight to `const uint64_t *`. Standard `1920x1080` and `1280x720` strides are multiples of 8 bytes, so x86-64 quietly masked the undefined behavior. Running an odd-width output (`1277px`, stride `5108` bytes) under `-fsanitize=address,undefined -fno-sanitize-recover=all` blew up on every odd row. `scan_diff_row_bounds()` now reads 8-byte chunks via `memcpy` (which GCC/Clang lower to a single unaligned `mov` on x86-64 with zero UB) and handles the odd trailing 4-byte pixel separately. Both the unit harness (`tests/test_native_c_hardening.py`) and a live `1277x720` `seatbox_wl_asan` check (`make -C native asan`) stay in CI.

**SIGKILLing Python mid-chord left keys and mouse buttons stuck.** `zwp_virtual_keyboard_v1` and `zwlr_virtual_pointer_v1` hold pressed state inside the compositor until explicit release events arrive. Early runs where the Python client died mid-drag or mid-`Ctrl+L` left modifiers permanently wedged on the seat. `seatbox_wl.c` now maintains `held_btns[MAX_HELD_BTNS]` (16), `held_keys[MAX_HELD_KEYS]` (32), and the active modifier masks (`held_mods_dep`/`lat`/`loc`/`grp`). On stdin EOF, `SIGTERM`/`SIGINT`, `RELEASE_ALL`, or virtual-pointer rebind, `release_all_inputs()` emits synthetic release events for everything still down, clears modifiers, and runs `wl_display_roundtrip()` before teardown.

**Chromium's `--no-sandbox` infobar shifted visual coordinates by ~36 px in CI.** Headless Sway CI launches Chrome-for-Testing inside containers where sandboxing is disabled. Passing bare `--no-sandbox` made Chromium render its top warning banner (~36 px tall). Because CDP DOM rectangles are viewport-relative while `zwlr_screencopy_v1` captures the whole window surface including browser chrome, visual clicks aimed at CDP boxes missed vertically by one bar height. `chromium_env_flags()` in `seatbox/seat_apps.py` now gates `--no-sandbox` behind opt-in `SEATBOX_CHROMIUM_NO_SANDBOX=1` and pairs it with `--test-type --disable-infobars`, keeping normal seats sandboxed and CI visual/DOM coordinate spaces aligned.

## Things I ripped out or kept optional

- **ROCm (`gfx1032`) for local RX 6600 pointing.** ROCm was my first local GPU backend for `llama.cpp`, and sustained multi-turn pointing loops triggered intermittent GPU hangs on my RX 6600 (`gfx1032`). Switching to Vulkan RADV with GBNF-constrained JSON output stopped the hangs in local testing (keeping visual fallback latency around ~300–500 ms locally, outside the committed Sway-vs-Xvfb CSV).
- **`numpy` and `opencv-python-headless` in the base wheel.** Requiring OpenCV in base dependencies dragged ~60 MB of wheels into a clean install just to run `seatbox doctor` or `seatbox mcp`. `seatbox/tracking.py` imports `numpy`, `cv2`, and `PIL` lazily and falls back gracefully, so the base install only needs `httpx`, `fastapi`, `pydantic`, and `uvicorn`.
