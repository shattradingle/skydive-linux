# Changelog

All notable changes to `seatbox` are documented in this file.

## Unreleased

- Fixed frame identity, dirty rectangles, cursor updates, output changes, SHM negotiation, key tracking and native client shutdown.
- Connected semantic actions, browser launch and tracking to the public executor. Tightened verification of action results and procedure replay.
- Moved client-selected file roots, uploads, CDP and model configuration to server settings. MCP exposes ten tools by default. Pass `--all-tools` to enable the extended catalog.
- Scoped accessibility to each seat and expanded protected-field handling for outbound frames. Pillow is a runtime dependency.
- Replaced the demo and benchmark evidence with cross-application readbacks, changing scenes, identical click checks and reproducible verification scripts.

## [v0.4.2] - 2026-12-29

### Added
- **Persistent C99 `XShmGetImage + XTest` Baseline (`benchmarks/xshm_bench.c`):** Added an `-O3 -Werror` persistent MIT-SHM + `libturbojpeg` + `XTest` X11 benchmark alongside stock CLI tools in `benchmarks/bench_vs_xvfb.py` (`950` raw samples in `docs/benchmarks/seatbox_vs_xvfb_raw.csv`).
- **Live GTK3 Wayland App in Docker Smoke (`Dockerfile`, `scripts/docker_smoke.py`):** Container image now includes GTK3 + AT-SPI2 and launches a real native GTK3 window inside the headless Sway seat, proving virtual-pointer click delivery and live `CAP_DIFF` dirty-rect change detection alongside `0`-byte static `CAP_DIFF`.

### Changed
- **Slimmer Runtime Package (`benchmarks/rl_env.py`, `benchmarks/rl_tasks/`):** Moved the 24-task evaluation harness out of the runtime `seatbox` wheel into `benchmarks/`.

## [v0.4.1] - 2026-12-27

### Fixed
- **Release Workflow & Container Metadata (`.github/workflows/release.yml`, `Dockerfile`, `README.md`):** Parameterized GHCR image and changelog URLs from `GITHUB_REPOSITORY` / `GITHUB_REPOSITORY_OWNER` and rebuilt release wheel + OCI image labels under `zerofd`.

## [v0.4.0] - 2026-12-27

### Added
- **Zero-Friction Container & Releases (`Dockerfile`, `scripts/docker_smoke.py`, `.github/workflows/release.yml`):** Multi-stage container shipping headless Sway + `-Werror` C99 `seatbox_wl` + Python runtime (`docker run --rm ghcr.io/zerofd/seatbox` runs self-contained on macOS, GNOME, KDE, and Linux servers with zero host Wayland), live-tested in GitHub Actions CI, plus prebuilt `seatbox_wl-linux-x86_64`, wheel, and `SHA256SUMS.txt` release artifacts.
- **Head-to-Head Benchmark Suite (`benchmarks/bench_vs_xvfb.py`, `docs/benchmarks/seatbox_vs_xvfb_raw.csv`, `scripts/verify_benchmarks.py`):** Reproducible `N=50` comparison of `seatbox_wl` (headless Sway 165Hz & 60Hz) vs `grim` vs `Xvfb + import` vs `Xvfb + ffmpeg x11grab` across `1280x720`, `1920x1080`, `0`-byte static `CAP_DIFF`, moving-target click-to-redraw E2E latency, RSS, and CPU/50 frames, with zero-dep stdlib verification in CI.
- **Real-App Side-by-Side Demo & Trace Verifier (`docs/media/seatbox-real-app-demo.gif`, `docs/benchmarks/real_app_demo_trace.jsonl`, `scripts/verify_demo_trace.py`):** Live Chromium + Shadow DOM + SQLite run comparing `seatbox` semantic CDP -> `TraceCompiler` -> 0-VLM `ProcedureRunner` replay against `Xvfb + import + xdotool`.

### Changed
- **Repository Layout (`benchmarks/`):** Moved root `bench_*.py` harnesses under `benchmarks/` with updated imports, tests, docs, and CI paths.

## [v0.3.0] - 2026-12-25

### Added
- **Isolated Headless Sway Seats & Swarm Hub (`seatbox/seat.py`, `seatbox/hub.py`, `seatbox/session_registry.py`):** Per-seat headless Sway compositors with private D-Bus/AT-SPI2 registries, clipboards, concurrency limits, memory headroom checks, and crash reaping.
- **Semantic-First ActionRouter (`seatbox/router.py`, `seatbox/adapters/`):** Ordered fallback routing across IPC/terminal, Chromium CDP DOM (including Shadow DOM, same-origin iframes, and React controlled inputs), direct AT-SPI2 `EditableText`/`Action`/`Selection`/`Value`, visual template tracking (OpenCV or pure-NumPy/PIL fallback), local Tesseract OCR, and presence-first VLM pointing (`found`/`absent`/`ambiguous`).
- **Parameterized Procedures & Trace Compiler (`seatbox/procedures.py`, `seatbox/compiler.py`):** Secret-free, coordinate-free reusable desktop procedures with version drift invalidation and zero-VLM replay.
- **Safety & Contract v3 (`seatbox/contracts.py`, `seatbox/baton.py`, `seatbox/privacy_mask.py`, `seatbox/input_guard.py`):** Uniform Contract v3 receipts, human-in-the-loop baton pauses (`login`/`2fa`/`captcha`/`kyc`/`approval`), password/2FA visual redaction prior to VLM egress, and per-display ownership locks.
- **Real Linux Task Harness (`seatbox/rl_env.py`, `seatbox/rl_tasks/catalog.py`, `benchmarks/bench_rl_scorecard.py`):** 24 real Linux application tasks (Terminal/SQLite, Chromium, GTK4, LibreOffice) graded by out-of-band state verifiers.
- **CI Integration & Visual Proof:** Added top-level `permissions: contents: read`, and weekly scheduled CI runs alongside headless Sway multi-resolution integration testing.

### Fixed
- **C99 Daemon Hardening (`native/seatbox_wl.c`):** Replaced unaligned `uint64_t *` casts in `CAP_DIFF` row scanning with alignment-safe `memcpy` (`scan_diff_row_bounds`), verified under `-fsanitize=address,undefined -fno-sanitize-recover=all` on odd-width (`1277px`) strides; added JSON string escaping (`json_escape_str`) for output names and error messages; clarified `downscale_3to2` SWAR kernel comments; added EOF/signal input release watchdog (`release_all_inputs`).
- **UTF-8 SSE & AT-SPI Reliability:** Repaired multi-byte UTF-8 SSE chunk-split corruption in streaming parser and worked around PyGObject `Atspi.Text.get_text` binding edge cases.
- **Packaging & Test Portability:** Removed runtime `setuptools` import requirement from `tests/test_packaging_and_discovery.py` so display-free unit tests pass cleanly in minimal Python 3.12+ CI environments.
- **Cleanup:** Removed mocked in-memory `job_suite.py` and `bench_jobs.py` in favor of real headless Sway benchmarks and the real Linux app harness; generalized MCP server docstring across clients.
