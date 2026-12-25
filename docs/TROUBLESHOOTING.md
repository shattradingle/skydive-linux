# Skydive-Linux Troubleshooting & Operator Runbook

Run `skydive doctor --json` first. The report shows the active capture and input capabilities along with optional features.

## 1. Native Wayland Binary (`binary`)
- **`binary_missing_run_make_C_native`** or **`binary_outdated_missing_cap_diff_rebuild_native`**:
  ```bash
  make -C native clean && make -C native -j4 all
  ```
  If invoking `skydive` outside the repo checkout, set `SKYDIVE_WL_BIN=/path/to/native/skydive_wl` or install it on `PATH`.
- **`unsupported_shm_format`**: compositor advertised a non-32-bit pixel format. Supported formats are `XRGB8888`, `ARGB8888`, `XBGR8888`, `ABGR8888`.
- **Rotated / HiDPI displays**: `skydive_wl` binds `zxdg_output_manager_v1` and handles fractional scales (`1.5×`, `2×`) and rotations (`0..7`) automatically; pass `OUTPUT <name>` on multi-monitor setups.

## 2. Desktop Ownership & Human Takeover
- **`desktop_owner_busy`**: another Skydive MCP/HTTP/agent process holds the per-display `DesktopSessionOwner` flock (`$XDG_RUNTIME_DIR/skydive-owner-<WAYLAND_DISPLAY>.lock`). Either stop the competing process or spawn an isolated seat (`skydive_seat_create`) to give each automation process a separate display and clipboard.
- **`Human takeover active; explicit resume with fresh observation required`**: `InputGuard` detected pointer drift (`>18 px`), focus change, or keyboard activity and released all held inputs. Call `skydive_snapshot()` for a fresh `observation_id`, then call `skydive_resume(observation_id=...)`.
- **`human_baton_hold`**: a human baton pause (`login`/`2fa`/`captcha`/`kyc`/`approval`) is active. After the human finishes the step, capture a fresh `skydive_snapshot()` and call `skydive_baton_resume(observation_id=...)`.
- **`keyboard_takeover_signal_unavailable_use_isolated_seat`**: on shared Hyprland desktops, Wayland does not expose global human keystrokes to unprivileged clients. Prefer isolated Sway seats (`skydive_seat_create`) for unattended background automation.

## 3. Private Sway sessions (`isolated_seat` / `SwarmSeatHub`)
- **`isolated_seat_unavailable_install_sway_dbus`**: install `sway`, `dbus`, and `wl-clipboard`. Check the reported render node and the seat environment if a workload requires GPU acceleration.
- **`status="busy"` or `status="unavailable", error="insufficient_memory"`**: `SwarmSeatHub` caps concurrent seats (`max_seats=2` default) and requires `MemAvailable >= min_free_mb` to prevent OOM. Close idle seats via `skydive_seat_close` or `DELETE /seats/{seat_id}`.

## 4. Browser CDP & Security Policy (`browser_cdp`)
- **`browser_cdp_unavailable_install_chromium_playwright`**: install Chromium or Chrome and run `python -m pip install -e ".[browser]"`. Set `SKYDIVE_CHROMIUM_BIN` when the executable is outside `PATH`.
- **`policy_denied` on CDP URL**: `BrowserCdpAdapter` only connects to loopback (`127.0.0.1`, `localhost`, `[::1]`) and enforces `SecurityPolicy.allowed_domains` and `allowed_upload_dirs` (blocking `~/.ssh`, `/etc`, personal `~/.config/chromium`).
- **React / Shadow DOM / iframes**: `BrowserCdpAdapter` automatically handles Shadow DOM, same-origin iframes, and React controlled inputs via native value setters + `input`/`change` events.

## 5. AT-SPI2, GTK4/Qt6 & Terminal (`atspi`)
- **`atspi_bus_unavailable`**: ensure `AT_SPI_BUS_ADDRESS` or `DBUS_SESSION_BUS_ADDRESS` is set and `at-spi2-registryd` is running (isolated Sway seats provision a private D-Bus + AT-SPI2 registry automatically).
- **Degenerate `(0,0)` bounds on GTK4/Qt6**: `AtspiSemanticAdapter` bypasses screen coordinates completely via direct `EditableText` / `Action` / `Selection` / `Value` interfaces whenever possible; if an element lacks direct action interfaces and reports `(0,0)` bounds, it returns `degenerate_bounds_needs_window_crop` rather than clicking `(0,0)`.
- **Terminals / TUIs**: `TerminalAdapter` uses `ctrl+shift+v` / `ctrl+shift+c` (never `ctrl+c` which sends `SIGINT`) and refuses `set_value` on non-editable terminal surfaces.

## 6. Visual Pointing & Tracking (`pointing` / `tracking`)
- **`:11480` unreachable**: `VisionPointingAdapter` falls back automatically to local Tesseract OCR when Tesseract and the local OCR fallback are available. Set `SKYDIVE_GROUNDER_URL` to configure a different grounding endpoint.
- **OpenCV (`cv2`) absent**: `skydive.tracking` uses its pure-NumPy/PIL bbox-bounded sparse SAT backend automatically (`tracking.backend="numpy"`).
