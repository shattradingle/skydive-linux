# Changelog

All notable changes to `skydive-linux` are documented in this file.

## [v0.3.0] - 2026-12-25

### Added
- **Isolated Headless Sway Seats & Swarm Hub (`skydive/seat.py`, `skydive/hub.py`, `skydive/session_registry.py`):** Per-seat headless Sway compositors with private D-Bus/AT-SPI2 registries, clipboards, concurrency limits, memory headroom checks, and crash reaping.
- **Semantic-First ActionRouter (`skydive/router.py`, `skydive/adapters/`):** Ordered fallback routing across IPC/terminal, Chromium CDP DOM (including Shadow DOM, same-origin iframes, and React controlled inputs), direct AT-SPI2 `EditableText`/`Action`/`Selection`/`Value`, visual template tracking (OpenCV or pure-NumPy/PIL fallback), local Tesseract OCR, and presence-first VLM pointing (`found`/`absent`/`ambiguous`).
- **Parameterized Procedures & Trace Compiler (`skydive/procedures.py`, `skydive/compiler.py`):** Secret-free, coordinate-free reusable desktop procedures with version drift invalidation and zero-VLM replay.
- **Safety & Contract v3 (`skydive/contracts.py`, `skydive/baton.py`, `skydive/privacy_mask.py`, `skydive/input_guard.py`):** Uniform Contract v3 receipts, human-in-the-loop baton pauses (`login`/`2fa`/`captcha`/`kyc`/`approval`), password/2FA visual redaction prior to VLM egress, and per-display ownership locks.
- **Real Linux Task Harness (`skydive/rl_env.py`, `skydive/rl_tasks/catalog.py`, `bench_rl_scorecard.py`):** 24 real Linux application tasks (Terminal/SQLite, Chromium, GTK4, LibreOffice) graded by out-of-band state verifiers.
- **CI Integration & Visual Proof:** Added `docs/media/skydive-architecture-benchmarks.png`, top-level `permissions: contents: read`, and weekly scheduled CI runs alongside headless Sway multi-resolution integration testing.

### Fixed
- **C99 Daemon Hardening (`native/skydive_wl.c`):** Replaced unaligned `uint64_t *` casts in `CAP_DIFF` row scanning with alignment-safe `memcpy` (`scan_diff_row_bounds`), verified under `-fsanitize=address,undefined -fno-sanitize-recover=all` on odd-width (`1277px`) strides; added JSON string escaping (`json_escape_str`) for output names and error messages; clarified `downscale_3to2` SWAR kernel comments; added EOF/signal input release watchdog (`release_all_inputs`).
- **UTF-8 SSE & AT-SPI Reliability:** Repaired multi-byte UTF-8 SSE chunk-split corruption in streaming parser and worked around PyGObject `Atspi.Text.get_text` binding edge cases.
- **Packaging & Test Portability:** Removed runtime `setuptools` import requirement from `tests/test_packaging_and_discovery.py` so display-free unit tests pass cleanly in minimal Python 3.12+ CI environments.
- **Cleanup:** Removed mocked in-memory `skydive/job_suite.py` and `bench_jobs.py` in favor of real headless Sway benchmarks and the real Linux app harness; scrubbed client-specific wording from MCP server docstring.
