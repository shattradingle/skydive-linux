# Phase 1 Integration Gate & Frozen Day-1 Baseline Scorecard (`T0008`)

- **Date:** 2026-12-24
- **Git Base Revision:** `869bc00` (+ Phase 1 `T0001`–`T0008` deliverables)
- **Raw Scorecard JSON:** [scorecard.json](file:///home/zero/code/skydive-linux/plans/max-computer-use/evidence/T0008/scorecard.json)
- **Status:** **PASS — Phase 2 (`T0009`–`T0016`) UNBLOCKED**

## Frozen Baseline Metrics (Denominator for Weeks 3–13)

| Metric | Observed Value | Notes |
|---|---:|---|
| Headless 6-Job Oracle Suite (`verified_rate`) | **1.0000 (100%)** | `false_verified_rate = 0.0`, `unintended_mutation_rate = 0.0` |
| Live `DP-2` Full-Frame Capture (`p50 / p95`) | **7.39 ms / 12.64 ms** | `1920x1080` → `1280x720` JPEG (`q=82`, 100 samples; `T0001` cold-desktop run was `6.17 / 8.8 ms`) |
| Average Full-Frame JPEG Size (`image_bytes`) | **122,638 B** (~120 KB) | Baseline denominator for `REQ-03` (`>=70%` byte reduction target) |
| Full Repo Test Suite (`pytest -q`) | **178 passed, 2 skipped, 0 failed** | `make -C native -j4` clean `-Werror`, `0` orphan Sway PIDs |

## Architectural Forks Decided in Phase 1
1. **Fork F1 (`T0006`) — Isolated Headed Seat:** **PASS Candidate A (`sway_headless_private_dbus_atspi_clipboard`)**
   - 5 cold boots: **`203.0 ms` median** (`204.3 ms` max, 10× faster than 2 s cap)
   - Real hardware **WebGL 2.0 on AMD Radeon RX 6600** (`radeonsi navi23 ACO`)
   - **100% clipboard & focus isolation** (`~115 MB` Sway stack RSS, `~637 MB` with Chromium)
2. **Fork F2 (`T0007`) — Browser Fast Path:** **PASS Candidate A (`warm_headed_chromium_cdp`)**
   - **`20/20` (100%)** local web flows (Unicode, Shadow DOM, delayed async, modals, below-fold scroll)
   - **`30.12 ms` p50 / `48.77 ms` p95 / `0` image bytes** — **15.9× faster** than Chromium AT-SPI walk (`479.4 ms`) and **21.0× faster** than Pixel+VLM (`1.21 MB`)

## Phase 1 Deliverables Certified
- `T0001`: Committed clean baseline (`869bc00`), editable venv import, `bench_jobs.py`
- `T0002`: Private headless-Sway multi-app oracle harness (GTK4 Zenity + Chromium CDP + Alacritty PTY)
- `T0003`: Direct AT-SPI `EditableText.set_text_contents` + `Action.do_action` + GTK4 `"button"` role fix (0 keys/clicks/clipboard)
- `T0004`: Per-task redacted JSONL telemetry (`skydive/telemetry.py`, 0 canary leaks)
- `T0005`: `InputGuard` v2 (mid-drag `<100 ms` abort, HyprIPC `.socket2.sock` parser, focus/keyboard lockout, `doctor` capabilities)
- `T0006`–`T0008`: Fork F1 & F2 decisions + Phase 1 Gate certified.
