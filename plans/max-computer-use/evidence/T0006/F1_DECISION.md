# Fork Experiment F1 Decision — Isolated Headed Seat Architecture

- **Date:** 2026-12-24
- **Verdict:** **PASS — Select Candidate A (`sway_headless_private_dbus_atspi_clipboard`)**
- **Raw Data:** [f1_bench.json](file:///home/zero/code/skydive-linux/plans/max-computer-use/evidence/T0006/f1_bench.json), [isolation_check.log](file:///home/zero/code/skydive-linux/plans/max-computer-use/evidence/T0006/isolation_check.log)

## Measured Results (5 Cold Boots, 1920×1080)

| Metric | Gate Threshold | Candidate A (Private Headless Sway) | Candidate B (Hyprland Special Workspace) |
|---|---|---|---|
| Cold boot latency (median / max) | `< 2,000 ms` | **203.0 ms** / **204.3 ms** (PASS — 10× under cap) | 0 ms (shares host compositor) |
| `skydive_wl` capture p50 / p95 | `<= 20 ms` | **15.98 ms** / **16.62 ms** (60 Hz headless Sway) | ~6.2 ms / ~8.8 ms (165 Hz host) |
| Headed Chromium WebGL 2.0 | Hardware GPU works | **PASS — Real AMD RX 6600 (`radeonsi navi23 ACO`)** | Works, shares host GPU session |
| Clipboard isolation (`wl-copy 'seat_secret_f1'`) | Host clipboard untouched | **100% isolated (`clip_isolated=true`)** | **FAILS** (shared Wayland clipboard) |
| Focus / input contention | Zero host hijack | **100% isolated (`host_focus_intact=true`, user moved host mouse freely during run)** | **FAILS** (steals focus/pointer on shared seat) |
| Memory footprint | Bounded | **~115 MB** (Sway+D-Bus+AT-SPI), **~637 MB** with Chromium | Shared |

## Branch Selection for Phase 2 (`T0009`–`T0012`)
Proceed directly with **Candidate A** as planned:
- `T0009` (`skydive/seat.py`): spawn private `WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 sway` + private `dbus-daemon` session bus + private AT-SPI2 bus/registry + private `XDG_RUNTIME_DIR`.
- `T0010` (`skydive/seat_apps.py`): launch headed Chromium with `--ozone-platform=wayland --force-renderer-accessibility --user-data-dir=<profile> --remote-debugging-port=<loopback_port>` (automatically accelerates on AMD RX 6600 via Mesa/ANGLE without extra hacks).
- No fallback to Candidate B required.
