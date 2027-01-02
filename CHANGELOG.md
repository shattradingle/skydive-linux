# Changelog

All notable changes to `seatbox` (formerly `skydive-linux`) are documented in this file.

## [v0.7.0] - 2027-01-01

### Added
- **Package & Binary Rename (`skydive` → `seatbox`):** Renamed Python package, CLI (`seatbox`), native binaries (`native/seatbox_wl`, `native/seatbox_overlay`), SHM prefixes (`seatbox-raw-`), and `SEATBOX_*` environment variables.
- **Linux Installer & Desktop Integration:** Added `scripts/install-linux.sh` (`--dry-run`, `--voice`, `--hyprland-bind`), `seatbox connect`, `seatbox control`, `seatbox install-hypr-binds`, `seatbox providers`, `seatbox voice`, `seatbox sessions`, `seatbox memory`, `seatbox models`, and `seatbox desktop`.
- **Memory, Sessions & BYO Providers:** Added SQLite FTS5/BM25 app memory (`seatbox/app_memory.py`), persistent cross-provider sessions (`seatbox/session_store.py`), OS keyring secret storage via `secret-tool` (`seatbox/keyring_store.py`), warm CLI providers (`seatbox/warm_providers.py`), and pinned SHA-256 local grounder model packs (`seatbox/model_manager.py`).
- **Voice, Multi-Locale & Demo Media:** Added optional `faster-whisper` local voice (`seatbox[voice]`), bundled locale command tables (`seatbox/locales/commands.json`), `docs/MODELS.md`, `docs/BENCHMARKS_ARENA.md`, and `docs/media/seatbox-demo.gif`.

### Fixed
- **Security & Hardening:** Enforced exact hostname checks before attaching Gemini Live API keys in `seatbox/live_session.py`, added profile allowlist/traversal guards to `model_manager.remove_pack()`, added `--no-markup` to `zenity` confirmation prompts, added baton check to `seatbox_run_subtask`, and expanded upload deny list in `seatbox/policy.py`.
- **Cue Classifier, Doctor, Voice & Installer:** Fixed `/v1` & `/v1beta/openai` URL normalization with `trust_env=False` and failure logging in `_OpenAICompatCueClassifier` and `bench_screenspot.py`; closed leaked setup WS on timeout; fixed `seatbox doctor` `available` vs `installed` key mismatch; fixed unawaited `transcribe_wav()` and piped `piper` playback in `seatbox/voice_engine.py`; fixed `install-linux.sh` (`wl-copy`/`wl-paste`, `seatbox_overlay` symlink, quoted `Exec=`, `--prefix` guard, `SC1087`).
- **CI & Docs:** Added `libcairo2-dev`, wheel ZIP inspection, and wheel-isolated `pytest` (`--override-ini=pythonpath=`) to CI; bumped `__version__` to `0.7.0`; refreshed `docs/media/seatbox-architecture-benchmarks.png` and `README.md` (`seatbox connect claude-code`, Arena `E3` observer cursor-leak A/B).

## [v0.6.0] - 2026-12-31

### Added
- Desktop/realtime profile split, strict verification contract, fail-closed privacy masking, unified Door 1 cockpit, Try Offline demo, PiP cockpit, private Unix control socket, and warm BYOS provider pool.

## [v0.5.0] - 2026-12-30

### Added
- Full-duplex live audio/video sessions (`live-gemini`, `live-openai`), 60-FPS local reactive controllers, `FastOCR` (`libtesseract`), `ChunkPlanner`, floating Wayland command bar, and self-masking C99 `zwlr_layer_shell_v1` overlay (`e6e7c86`, tagged `v0.5-certified-789`).

## [v0.3.0] - 2026-12-25 *(published as `skydive-linux`)*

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
