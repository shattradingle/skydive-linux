# skydive-linux

A high-speed, verified Wayland/wlroots computer-use engine, isolated multi-seat runtime, semantic action router, and MCP server written in C and Python. No root, no `/dev/uinput`, no `grim` subprocesses.

Tested on live Hyprland and isolated headless Sway (AMD RX 6600 hardware WebGL 2.0 + Wayland SHM).

## Why v3 is fast

Capture latency stopped being the bottleneck once `native/skydive_wl.c` hit ~6–7 ms. v3 attacks the real 10×–50× bottleneck — **eliminating unnecessary VLM turns and full-frame image uploads** — through a strict semantic ladder:

```text
Compiled 0-VLM Procedures -> Warm Browser CDP (0 img bytes) -> Direct AT-SPI2 -> NumPy Visual Tracker -> Crop Pointing -> CAP_DIFF VLM Fallback
```

And every unattended run can execute inside an **isolated headed Sway seat** (`skydive_seat_create` / `SwarmSeatHub`) with its own Wayland display, D-Bus/AT-SPI2 registry, GPU acceleration (`/dev/dri/renderD128`), and private clipboard — zero contention with the user's cursor, focus, or clipboard.

## Verified Benchmarks (Phases 1–6)

All numbers below come from reproducible suites in this repo (recorded under `plans/max-computer-use/evidence/`):

| Benchmark / Gate | Measured Result | Evidence |
|---|---|---|
| **Day-1 Native Capture (`1920x1080 -> 1280x720`)** | **`7.39 ms` p50 / `12.64 ms` p95** (`122,638` avg bytes) | `evidence/T0008/scorecard.json` |
| **Native Dirty-Rect Capture (`CAP_DIFF`, moving 60×40 patch)** | **`4.55 ms` p50**, **`99.49%` byte reduction** (`2,156` vs `419,827` B); static frames `0` B | `evidence/T0014/cap_diff.json` |
| **Isolated Headed Sway Seat Boot (AMD RX 6600 WebGL 2.0)** | **`203.0 ms` median cold boot**, `0` desktop/clipboard hijack | `evidence/T0006/F1_DECISION.md` |
| **Semantic Router Efficiency Gate (20 mixed live tasks)** | **`20/20` (100%)**, **`8.33×` wall speedup**, **`100%` VLM call reduction** (`0` vs `15`) | `evidence/T0024/PHASE3_SCORECARD.md` |
| **Compiled Workflows & Diff-Crop Gate (30 live runs)** | **`30/30` (100%)**, **`93.33%` fewer planner calls**, **`83.18%` fewer visual bytes**, `0` canary leaks | `evidence/T0032/PHASE4_SCORECARD.md` |
| **Phase 5 Multi-App Stress Gate (2 concurrent seats)** | **`100/100` (100%)** in **`7.62 s`** (`25` Chromium, `25` Electron, `25` GTK4, `25` Terminal), `0` false verified, `0` orphans | `evidence/T0040/PHASE5_SCORECARD.md` |
| **1,000-Trial Chaos Soak + Live Sway Crash/EOF Subset** | **`1,000/1,000`** across 8 fault classes: `0` false verified, `0` decoy mutations, `0` stuck inputs, `0` leaked FDs | `evidence/T0041/CHAOS_REPORT.md` |
| **Live Human-Takeover & Baton Certification** | **`70/70`** passed: **`0.16 ms` p50 / `14.33 ms` p95** abort (`<100 ms`), `0` post-takeover writes, `100%` resume | `evidence/T0042/TAKEOVER_CERT.md` |

## Architecture Layout

- `native/skydive_wl.c` — persistent Wayland C daemon: `zwlr_screencopy_manager_v1`, `zxdg_output_manager_v1` (fractional HiDPI `1.5×`/`2×` & transforms `0..7`), `CAP_DIFF` dirty-rect encoder, SWAR downscale, `O(1)` hash-prefiltered JPEG cache, EOF/SIGINT/SIGTERM modifier-release watchdog (`RELEASE_ALL`).
- `skydive/seat.py`, `skydive/seat_apps.py`, `skydive/session_registry.py`, `skydive/hub.py` — isolated headed Sway seats, GPU warm-profile Chromium launcher, multi-seat MCP registry, and bounded `SwarmSeatHub` (`max_seats`, `/proc/meminfo` RAM guard, crash reaper).
- `skydive/router.py` & `skydive/adapters/` — `ActionRouter` ladder across `BrowserCdpAdapter` (Shadow DOM, iframes, React inputs, upload policy), `ElectronHybridHelper`, `AtspiSemanticAdapter` (direct `EditableText`/`Action`/`Selection`/`Value` + `(0,0)` bounds safety), `TerminalAdapter` (`ctrl+shift+v/c`), `VisualTrackerAdapter` (pure-NumPy/PIL sparse SAT ~5.9 ms or OpenCV), and `VisionPointingAdapter` (local OCR + optional VLM grounder).
- `skydive/procedures.py`, `skydive/compiler.py`, `skydive/planner.py` — atomic `ProcedureStore`, `ProcedureRunner`, `TraceCompiler` (distills verified `TaskTrace` JSONL into secret-free 0-VLM procedures), and `HierarchicalPlanner`.
- `skydive/predicates.py`, `skydive/navigation.py`, `skydive/privacy_mask.py` — Verification Predicate Library v2 (`all_of`/`any_of`, DOM/AX/file/process/clipboard), virtualized `scroll_until` + dense toolbar tiling, and solid black-box password masking before VLM egress.
- `skydive/baton.py`, `skydive/input_guard.py`, `skydive/policy.py`, `skydive/contracts.py` — Human Baton Pass (`login`/`2fa`/`captcha`/`kyc`/`approval`), `InputGuard` v2 (pointer drift, focus watch, mid-drag abort), `SecurityPolicy` (domain/app/upload allowlists, redacted JSONL audit log), and frozen Contract v3.
- `skydive/mcp_server.py`, `skydive/server.py`, `skydive/cli.py`, `skydive/doctor.py` — 19-tool stdio MCP server, FastAPI HTTP/WS + `/seats` + `/baton/*` daemon, CLI, and Doctor v2.

## Build, Install & Verify

System dependencies (Debian/Ubuntu): `gcc`, `make`, `pkg-config`, `libwayland-dev`, `wayland-protocols`, `libwayland-bin`, `libxkbcommon-dev`, `libturbojpeg0-dev` (plus `sway`, `wl-clipboard`, `dbus-x11`, `at-spi2-core`, `tesseract-ocr` for isolated seats, AT-SPI2, and local OCR).

```bash
# 1. Clean parallel native build (-O3 -Wall -Wextra -Werror)
make -C native clean && make -C native -j4 all

# 2. Editable install with optional extras: [bench], [tracking], [browser], [all]
pip install -e ".[all]"

# 3. Probe all 9 capability groups (exits 1 if unavailable)
skydive doctor --json

# 4. Run display-free unit tests, integration tests, or 1,000-trial chaos soak
pytest -q -m "not integration"
pytest -q -m integration
pytest -q tests/test_chaos_soak.py --trials=1000

# 5. Compare benchmark runs against the frozen Day-1 baseline (CI perf gate)
python3 bench_report.py \
  --baseline plans/max-computer-use/evidence/T0008/scorecard.json \
  --current plans/max-computer-use/evidence/T0040/4app_stress.json

# 6. Run MCP server, HTTP/WS hub, or replay/compile 0-VLM procedures
skydive mcp
skydive serve --port 8799 --ring
skydive proc list
skydive proc compile /path/to/trace.jsonl --name my_flow --app-class chromium --app-version 1.0
```

## Documentation

- [Contract v3 Specification (`docs/CONTRACT_V3.md`)](docs/CONTRACT_V3.md) — frozen schemas for all 19 MCP tools (`skydive_snapshot`, `skydive_batch`, `skydive_windows`, `skydive_focus`, `skydive_ax`, `skydive_run_subtask`, `skydive_set_value`, `skydive_resume`, `skydive_baton_pause`, `skydive_baton_resume`, `skydive_seat_create`, `skydive_seat_list`, `skydive_seat_close`, `skydive_dom`, `skydive_locate`, `skydive_procedure_list`, `skydive_procedure_save`, `skydive_procedure_run`, `skydive_timing`), HTTP/WS routes, CLI subcommands, and v2 shims.
- [Troubleshooting & Operator Runbook (`docs/TROUBLESHOOTING.md`)](docs/TROUBLESHOOTING.md) — `skydive doctor --json` degraded codes, isolated seats, CDP/AT-SPI/terminal edge cases, and recovery.

## License

MIT
