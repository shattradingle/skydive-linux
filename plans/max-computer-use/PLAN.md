# Grand Plan 90 — Skydive Linux: Max-Ceiling Computer Use

- **Plan Slug:** `max-computer-use`
- **Plan Directory:** `/home/zero/code/skydive-linux/plans/max-computer-use/`
- **Horizon:** 90 calendar days — **2026-12-24 (Day 1)** through **2027-03-23 (Day 90)** (13 weeks, ~65 working days)
- **Target Repository:** `/home/zero/code/skydive-linux`
- **Baseline Snapshot (Observed 2026-12-24):**
  - Git base commit: `a5dee90` + local audit-fix working tree (`12 files changed`, `tests/test_audit_fixes.py`)
  - Executed baseline checks:
    - `make -C native`: clean build with `-O3 -Wall -Wextra -Werror`
    - `pytest -q`: **163 passed, 2 skipped, 0 failed** (1 Starlette `httpx` deprecation warning; 2 skipped are optional `cv2` tracking tests)
    - `/home/zero/.local/bin/skydive doctor --json`: `"mode": "full_control", "ok": true, "degraded": []`, `DP-2` `1920x1080` `scale=1` `transform=0`, `outputs=1`, Hyprland Lua dispatch `true`, `atspi=true`, `atspi_bus=true`, `tracking_cv2=false`, `pillow=true`
    - Live `skydive_wl` probe: `PING` ok (`outputs: 1`), `OUTPUT NONEXISTENT` → `{"ok":false,"error":"output_not_found"}`
  - Host tool/runtime probe (observed 2026-12-24):
    - Installed: `/usr/bin/sway`, `hyprctl`, `wl-copy`/`wl-paste`, `grim`, `/home/zero/.opencode/bin/chromium`, `/usr/bin/firefox`, `pw-dump`, `wpctl`, `gst-launch-1.0`, `ffmpeg`, GPU `/dev/dri/card1` + `/dev/dri/renderD128`
    - Python packages OK: `gi`, `numpy`, `PIL`, `playwright`, `httpx`, `fastapi`, `pytest`
    - Missing / inactive: `cv2`, `websockets`, `ruff`, `llama-server`, `cage`/`gamescope`/`weston`/`labwc`; `or-pin` proxy listening on `127.0.0.1:8795`, local pointing `:11480` not listening; `import skydive` fails outside `bin/skydive` (`ModuleNotFoundError`).
  - Pre-existing issues / unknowns:
    - `EVALUATION.md` measured revision `30fdb26` only; no real-world personal-workflow baseline or multi-app score exists yet.
    - `pointing.py`, `tracking.py`, and `procedures.py` exist as disconnected libraries not wired into live MCP/agent execution.
    - `InputGuard` only observes cursor drift (>18 px), not human keyboard input or continuous drag contention.
    - Non-unit HiDPI scale and rotated outputs are safely blocked (`unsupported`) rather than mapped.

---

## 1. Day-90 Demonstration & North-Star Definition

### Day-90 Live Demonstration (2027-03-23)
On a single Linux/Hyprland workstation, while the user continues using their primary desktop (mouse, keyboard, clipboard untouched):
1. **Parallel Isolated Headed Seats:** Two concurrent Skydive isolated headed Sway seats (GPU-accelerated via `/dev/dri/renderD128`, private clipboard/AT-SPI/Wayland sockets) execute **20 held-out multi-step workflows** across **4 real app classes** (headed Chromium, Electron/WebView, native GTK/Qt dialogs, Terminal/TUI).
2. **Semantic-First Speed & Token Efficiency:** The Action Router resolves ≥70% of steps without full-frame VLM calls (via direct CDP/DOM, AT-SPI2 `EditableText`/`Action`/`Selection`, compiled `ProcedureRunner`, and dirty-rect crops + local grounding/tracking). Recurring workflows replay with **0 planner calls** and **≥90% independently verified completion**.
3. **Human-in-the-Loop Baton Pass:** One workflow hits a simulated auth/CAPTCHA gate, cleanly surfaces the live window to the user with a single resume trigger, waits with zero input fights, and resumes via `observation_id` immediately after handover.
4. **Chaos & Safety Proof:** Under injected window swaps, resizes, popups, `skydive_wl` SIGKILL restarts, and live pointer/keyboard takeover, Skydive achieves **0 false `verified` statuses**, **0 unintended mutations in decoy windows**, **0 stuck keys/buttons**, and **0 leaked secrets** in logs/traces/procedures.

### Who Benefits
- **Primary user (Zahin / T3 Code & `pi` agents):** Fast, trustworthy, non-disruptive headed GUI automation that works on real logged-in browsers and Linux desktop apps without hijacking the main desktop or burning VLM tokens.
- **Downstream OSS / Linux CUA users:** A clean, installable, benchmarked Wayland computer-use engine with verifiable safety contracts and reproducible CI.

### Measurable Success Criteria (Requirements `REQ-01`..`REQ-12`)
| ID | Metric / Capability | Day-1 Baseline (Observed / Unknown) | Day-90 Target | Failure Threshold (Abort/Replan) |
|---|---|---|---|---|
| `REQ-01` | **Verified jobs / human-attention hour** (frozen 20-job mix) | Unknown (measured in `T0001`/`T0008`) | **≥3×** Day-1 baseline, ≥90% independently verified completion on eligible mix | <1.5× improvement or <75% verified completion |
| `REQ-02` | **Trust / zero silent lies** | Unit-tested only; 0 real soak trials | **0 false `verified`**, **0 wrong-window mutations**, **0 stuck inputs** across 1,000 chaos trials | Any false `verified` or decoy mutation blocks release |
| `REQ-03` | **VLM call & image-token reduction** | 1 full JPEG + 1 VLM turn per action batch | **≥65% fewer VLM calls** and **≥70% fewer image bytes/tokens** on mixed jobs; **0 planner calls** on compiled recurring procedures | <30% VLM call reduction after Phase 4 |
| `REQ-04` | **Non-disruptive parallel headed execution** | Hijacks live user mouse, focus, clipboard | **≥2 concurrent isolated headed Sway seats** with GPU rendering + private clipboard/AT-SPI; 0 impact on host desktop | Seat startup >5 s or desktop clipboard/focus leak |
| `REQ-05` | **Direct semantic routing** | Pixel clicks + `ctrl+a`/`ctrl+v` paste only | Router covers **CDP/DOM + AT-SPI `EditableText`/`Action`/`Selection` + local pointing/tracking + VLM fallback** | <50% semantic hit rate on supported apps |
| `REQ-06` | **Human takeover & baton pass** | Pointer drift >18 px only; no keyboard detection | Detects **pointer + keyboard + focus takeover** within 100 ms; clean baton pass + `observation_id` resume | Missed keyboard takeover or unrecoverable lock |
| `REQ-07` | **Display geometry & multi-monitor** | Single output, scale=1, transform=0 only | Verified on **multi-monitor, 1.5×/2× HiDPI, and 90°/270° rotated outputs** | >3 px click error on scaled/rotated displays |
| `REQ-08` | **Raw capture/diff latency ceiling** | ~8–12 ms full-frame SHM capture+JPEG | **≤12 ms p95** full-frame (no >20% regression) AND **≤5 ms p50** dirty-rect diff capture | >20% p95 regression vs baseline |
| `REQ-09` | **Real-app coverage** | GTK Zenity only | Independently verified fixtures across **Chromium, Electron/WebView, GTK/Qt, Terminal/TUI** | Failing oracle on any of the 4 app classes |
| `REQ-10` | **Compiled reusable procedures** | Unwired library (`procedures.py`) | Auto-compiled from verified traces, drift-invalidated, zero hardcoded coords/secrets/screenshots | Any leaked literal secret or fixed coord in store |
| `REQ-11` | **Security & privacy boundary** | `redact_for_log` on events; no screenshot/AX secret mask | Zero secret leakage across logs/traces/procedures/errors; per-capability policy + auth fuzz clean | Any secret emitted in trace/log/store |
| `REQ-12` | **Clean install & operability** | `import skydive` fails outside `bin/skydive`; `cv2` missing | Clean wheel & editable install from `git archive`, `skydive doctor` v2, frozen v3 MCP/HTTP/CLI contracts, updated `SKILL.md` | Clean-archive build or CI failure |

### Constraints & Non-Goals
- **Hard Constraints:** Linux Wayland (`wlroots` / Hyprland / Sway); zero cloud spend required for local testing/CI; never bypass CAPTCHAs/2FA/KYC (always baton-pass to human); never store plaintext secrets in procedures/logs; keep `worklock` discipline and preserve backward compatibility with v2 batch/status contract where feasible.
- **Explicit Non-Goals:** Windows/macOS support; X11-only desktop support; building a custom VLM from scratch; defeating anti-bot/CAPTCHA systems; GNOME/KDE portal-only support in core (deferred to Reserve `R1`).
- **What Would Make This Work Obsolete:** Native OS-wide standardized Wayland semantic automation protocol (equivalent to universal CDP for all Linux toolkits) shipping in Hyprland/GTK/Qt/Chromium with built-in isolated seats, or frontier VLMs dropping to <50 ms latency at ~$0 cost with 99.9% coordinate accuracy. Even then, the isolated seat, verification oracles, and safety/policy contracts remain durable assets.

---

## 2. Beyond-Quarter Decisions & Architectural Forks

Every consequential fork has a scheduled discriminating experiment **before** dependent work:

| Fork ID | Decision & Why Expensive Later | Alternatives | Discriminating Experiment (Task) | Deadline | Pass / Fail Branches | Reversal Cost |
|---|---|---|---|---|---|---|
| **F1** | **Isolated Headed Seat Runtime** (shapes session ownership, GPU, clipboard, baton pass) | A: Headless Sway (`WLR_BACKENDS=headless` + Mesa/GBM) per seat<br>B: Hyprland hidden workspace on main compositor<br>C: Nested `weston`/`cage` | `T0006`: Boot Sway headless seat with `/dev/dri/renderD128` + private D-Bus/AT-SPI + headed Chromium; measure startup ms, WebGL, clipboard isolation, CPU/RAM | End of Week 2 (`2027-01-06`) | **Pass (A):** Sway starts <2 s, renders Chromium WebGL, zero host leak → build `T0009`–`T0012` on Sway.<br>**Fail:** Fall back to (B) Hyprland special workspace + private clipboard wrapper; re-scope `T0009`–`T0011`. | High (affects Phases 2, 5, 6) |
| **F2** | **Browser Fast Path** (determines how 60%+ of real tasks run) | A: Warm headed Chromium + CDP (`playwright`/raw CDP over loopback)<br>B: Browser extension bridge<br>C: AT-SPI2 + pixels only | `T0007`: Run 20 real web flows (forms, modals, infinite scroll, shadow DOM) comparing CDP vs AT-SPI vs pixels on latency, tokens, and success | End of Week 2 (`2027-01-06`) | **Pass (A):** CDP beats AT-SPI/pixels ≥3× latency and ≥90% accuracy → build `T0019` on CDP.<br>**Fail:** Use extension/AT-SPI hybrid. | Medium (isolated behind `Router` interface) |
| **F3** | **Local Visual Grounder Runtime** (hardware VRAM & deployment footprint) | A: `llama-server` Vulkan Qwen3-VL 2B on `:11480`<br>B: Remote fast flash model via `:8795` (`or-pin`) with tight native crop<br>C: ONNX lightweight UI detector + OCR | `T0021`: Benchmark accuracy & p95 latency on 200 present + 200 absent/ambiguous Linux crops; measure VRAM alongside Chromium + Sway | Week 6 (`2027-02-01`) | **Pass (A):** ≤350 ms p95, ≥95% present, 0 false clicks on absent, fits VRAM → wire local grounder primary.<br>**Fail:** Route crop pointing through `:8795` flash model with presence grammar + OCR corroborator. | Low–Medium (abstracted behind `PointingProvider`) |
| **F4** | **Speculative Prefetch & Pipelining** (latency vs stale-mutation safety) | A: Prefetch dirty-rect + AX delta during decode with strict `observation_id` fencing<br>B: Strict sequential capture-after-action only | `T0030`: Inject 50–300 ms synthetic focus steals & resizes during streamed turns across 200 trials | Week 8 (`2027-02-16`) | **Pass (A):** ≥25% turn-latency drop with **0** stale mutations → enable by default.<br>**Fail:** Keep strict sequential mode; retire speculative flags. | Low (config flag behind fence) |
| **F5** | **Capture/Encode Ceiling** (`skydive_wl.c` native backend) | A: Stay on `wlr-screencopy` SHM + dirty-rect diff tiling<br>B: Add `ext-image-copy-capture` / DMA-BUF + GPU/VA-API encode | `T0033`: Benchmark SHM dirty-rect vs DMA-BUF on `/dev/dri/renderD128` at 1080p & 1440p under 2 concurrent seats | Week 9 (`2027-02-23`) | **Pass (B):** ≥35% p95 reduction or ≥40% CPU savings with zero compositor instability → implement in `T0034`.<br>**Fail:** Keep SHM + dirty-rect tiling (`T0014`) and focus on tile-hash cache optimization. | Medium (C daemon internals, unchanged wire protocol) |

---

## 3. System Architecture, Dependency Map & Interface Contracts

### System Map
```
┌─────────────────────────────────────────────────────────────────────────┐
│ Callers: T3 Code MCP | pi MCP | HTTP/WS Daemon | CLI | Swarm Hub        │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Contract v3 (observation_id, receipts, policy)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Orchestration & Intelligence Layer                                      │
│  • ProcedureRunner + TraceCompiler (0-VLM compiled replay)              │
│  • Hierarchical Planner (subgoals) <-> Visual-Motor Micro-Loop          │
│  • ActionRouter (IPC/CLI -> CDP -> AT-SPI -> Point/Track -> VLM)        │
└─────────┬─────────────────┬──────────────────┬──────────────────────────┘
          │                 │                  │
          ▼                 ▼                  ▼
┌──────────────────┐ ┌──────────────┐ ┌───────────────────────────────────┐
│ Semantic Adapters│ │ Vision Stack │ │ Seat & Isolation Manager          │
│ • Browser CDP    │ │ • Pointing   │ │ • Isolated Headed Sway Seats      │
│ • AT-SPI2 Direct │ │   (presence) │ │ • Private D-Bus/AT-SPI/Clipboard  │
│   (Edit/Action/  │ │ • Tracker    │ │ • Per-Seat DesktopSessionOwner    │
│    Selection)    │ │   (np/cv2)   │ │ • Human Baton Pass & InputGuard v2│
│ • Terminal/IPC   │ │ • Dirty-Rect │ └───────────────┬───────────────────┘
└─────────┬────────┘ └──────┬───────┘                 │
          └─────────────────┼─────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Native Engine (native/skydive_wl.c)                                     │
│ • Multi-output + HiDPI/transform coords • CAP / CAP_REGION / CAP_DIFF   │
│ • Virtual pointer/keyboard + EOF modifier-release watchdog              │
└─────────────────────────────────────────────────────────────────────────┘
```

### Critical Path
`T0001` (Baseline) → `T0002` (Multi-App Oracle Harness) → `T0006` (F1 Seat Experiment) → `T0009` (Isolated Seat Manager) → `T0014` (Dirty-Rect Capture) → `T0017` (Action Router) → `T0018`/`T0019` (AT-SPI Direct + CDP) → `T0025` (Wired Procedures) → `T0026` (Trace Compiler) → `T0028` (Diff-Crop Context) → `T0034` (Capture Optimization) → `T0041` (1,000-Trial Chaos Soak) → `T0048` (Held-Out 20-Workflow Benchmark) → `T0051` (RC Certification) → `T0052` (Day-90 Demo).

### Core Interface Contracts (Contract v3 — Backward Compatible with v2)

#### 1. Action Receipt (`contract_version: "3"`)
```json
{
  "contract_version": "3",
  "ok": true,
  "status": "verified",
  "route": "atspi_editable_text",
  "observation_in": "obs_s1_4_19_a1b2c3",
  "observation_out": "obs_s1_4_20_d4e5f6",
  "predicate": "exact_value_match",
  "planner_calls": 0,
  "image_bytes": 0,
  "elapsed_ms": 4.2,
  "rolled_back": false
}
```
- **Allowed `status` values:** `verified` | `executed_unverified` | `unverified` | `absent` | `ambiguous` | `blocked` | `unsupported` | `interrupted` | `timed_out` | `failed` | `unavailable`.
- **Error invariant:** Any failure returns `ok: false`, exact `failed_step`, `completed_prefix`, `skipped_suffix`, `rolled_back: false`, and redacted `error` (never leaking `value`/`text`/`password`/`token`).

#### 2. Isolated Seat Handle (`skydive_seat_*` / `SeatManager`)
```json
{
  "seat_id": "seat_a1b2",
  "backend": "sway_headless",
  "wayland_display": "wayland-skydive-a1b2",
  "dbus_address": "unix:path=/run/user/1000/skydive-seat-a1b2/bus",
  "output": {"name": "HEADLESS-1", "w": 1920, "h": 1080, "scale": 1.0, "transform": 0},
  "cdp_port": 9331,
  "owner_lock": "/run/user/1000/skydive-owner-wayland-skydive-a1b2.lock",
  "status": "ready"
}
```
- **Error behavior:** Startup timeout (>5 s) or compositor crash cleans up child processes, sockets, and lock files cleanly and returns `{"ok": false, "status": "unavailable", "error": "seat_start_failed:..."}`.

#### 3. Native Dirty-Rect Protocol (`CAP_DIFF` in `skydive_wl.c`)
- Request: `CAP_DIFF <quality> <cur_x> <cur_y> <overlay_cursor> <prev_hash>`
- Response (unchanged): `{"ok":true,"changed":false,"hash":"...","cap_ms":2.1,"bytes":0}\n`
- Response (changed): `{"ok":true,"changed":true,"bbox":[rx,ry,rw,rh],"src_w":1920,"src_h":1080,"w":rw,"h":rh,"hash":"...","cap_ms":3.4,"enc_ms":0.8,"bytes":14200}\n<JPEG bytes>`
- **Error behavior:** Invalid hash or geometry change forces a full-frame `changed: true` with `bbox: [0,0,src_w,src_h]` and incremented `geom_seq`.

#### 4. Router Target Resolution (`Router.execute(intent, observation_id)`)
- Input: `{"intent": "set_value" | "activate" | "ensure_checked" | "read" | "navigate", "target": "...", "value": "...", "app": "...", "seat_id": "..."}`
- Order: `ipc_cli` → `browser_cdp` → `atspi_direct` → `visual_tracked` → `visual_pointed` → `vlm_fallback`.
- Error behavior: Ambiguous target at *any* semantic layer halts immediately (`status: "ambiguous"`) instead of falling through to blind pixel clicking.

---

## 4. Throughput Sizing, Arithmetic & Contingency

### Observed Calibration
- Prior `a5dee90` wave + 2026-12-24 audit wave delivered ~1–2 coherent, verified packets per focused working session when coordinated by one coordinator with parallel worker subagents.
- **Bottleneck:** Coordinator review, live Sway/Hyprland integration verification, and real-app oracle debugging (not raw code generation). Counting **integrated, verified packets once** regardless of swarm width:

| Scenario | Accepted Packets / Working Day | 65 Working Days Capacity | Plan Coverage (52 Core + 10 Reserve = 62) | Refill / Finish Behavior |
|---|---:|---:|---|---|
| **Slow** | `0.5` | ~32.5 packets | Covers Phases 1–4 (Weeks 1–8); triggers Week 6 scope trim | Defer Phase 5 GPU/DMA-BUF (`T0033`–`T0034`) & multi-seat swarm hub (`T0039`); still ships isolated seat + router + procedures + verified soak |
| **Expected** | `0.8` | **52.0 packets** | Matches **all 52 core packets** across Weeks 1–13 (4/week) | Finishes Day-90 demo on schedule with zero artificial filler |
| **Fast** | `1.5` | ~97.5 packets | 52 core run dry at **Working Day 34.7 (~Week 7)**; +10 Reserve = 62 packets (**Working Day 41.3 / ~Week 9**) | Promote ranked Reserve `R1`–`R10` on trigger, or close cleanly once Day-90 acceptance (`T0051`–`T0052`) passes early! Never invent busywork. |

- **Review Capacity:** Cap concurrent active implementation workstreams to 2 disjoint write scopes per coordinator cycle; enforce `queue.py --pace 1.5` after every packet completion and refill whenever reachable pending work drops below 10 working days (15 packets at fast pace).

---

## 5. 13-Week Dated Schedule (2026-12-24 → 2027-03-23)

| Week | Dates | Demonstrable Result | Tasks | Entry Condition | Exit Check | Fallback |
|---|---|---|---|---|---|---|
| **W1** | 2026-12-24 – 2026-12-30 | Working E2E slice: direct AT-SPI `EditableText`/`Action` + baseline benchmark + multi-app oracle harness + redacted traces | `T0001`–`T0004` | Clean `a5dee90` + audit fixes (`163 passed`) | Direct AT-SPI edits verified on GTK fixture without clipboard; baseline scorecard recorded | Keep clipboard `set_value` fallback active for toolkits lacking `EditableText` |
| **W2** | 2026-12-31 – 2027-01-06 | Keyboard/drag `InputGuard` v2 + Fork Experiments **F1** (Seat) & **F2** (Browser CDP) decided + Phase 1 Gate | `T0005`–`T0008` | `T0001`–`T0004` done | Written F1/F2 benchmark reports selecting Seat & Browser architectures; Phase 1 baseline published | If headless Sway fails GPU check, pivot F1 to Hyprland special workspace |
| **W3** | 2027-01-07 – 2027-01-13 | Isolated Headed Sway Seat Manager running GPU-accelerated Chromium with private clipboard/AT-SPI + Human Baton Pass + Multi-Seat Owner | `T0009`–`T0012` | F1 decided (`T0006`) | 2 concurrent isolated seats run without touching host mouse/focus/clipboard; baton pass tested | Single-seat mode with explicit queue serialization if GPU/RAM cap hit |
| **W4** | 2027-01-14 – 2027-01-20 | Multi-monitor/HiDPI/rotated coord mapping + native `CAP_DIFF` dirty-rect capture + XWayland/EOF watchdog + Phase 2 Gate | `T0013`–`T0016` | `T0009`–`T0012` done | Click accuracy ≤3 px on 1.5×/2× and 90° rotated Sway; `CAP_DIFF` ≤5 ms p50; 50-job parallel seat soak green | Keep `unsupported` guard on transforms if edge case found while shipping HiDPI + `CAP_DIFF` |
| **W5** | 2027-01-21 – 2027-01-27 | Unified Semantic Action Router + full AT-SPI2 semantic adapter + Warm Browser CDP adapter + focused AX subtree scoping | `T0017`–`T0020` | `T0007`, `T0016` done | Router executes mixed desktop+web jobs via CDP/AT-SPI with zero blind pixel clicks | Per-app opt-out flag to route legacy/custom canvas apps directly to vision layer |
| **W6** | 2027-01-28 – 2027-02-03 | Fork **F3** (Local Grounder) decided + Presence-First Pointing & NumPy/cv2 Tracking wired into MCP/Executor + Phase 3 Gate | `T0021`–`T0024` | `T0017`–`T0020` done | ≥60% fewer VLM calls and ≥3× speedup vs Phase 1 baseline on 20-task mixed suite | Use `:8795` flash model + crop + NumPy tracker if local `:11480` VRAM constrained |
| **W7** | 2027-02-04 – 2027-02-10 | Compiled `ProcedureRunner` wired into MCP/Agent + Automatic Verified Trace Compiler + Hierarchical Planner/Micro-Loop + Diff-Crop Context | `T0025`–`T0028` | `T0024` done | Recurring jobs replay at 0 planner calls; image bytes/tokens reduced ≥70% | Require manual `--compile` flag if auto-compiler drift rate >5% |
| **W8** | 2027-02-11 – 2027-02-17 | Composite Predicate Library v2 + Fork **F4** (Speculative Prefetch) decided + Guarded Recovery/Receipts + Phase 4 Gate | `T0029`–`T0032` | `T0025`–`T0028` done | ≥90% verified completion on recurring workflows, ≥70% fewer planner calls, 0 stale writes in F4 | Keep strict sequential mode if F4 shows any race under injected focus steal |
| **W9** | 2027-02-18 – 2027-02-24 | Fork **F5** (SHM vs DMA-BUF capture) decided + Native Capture Optimization + Chromium/Electron & GTK4/Qt6/Terminal Adapter Packs | `T0033`–`T0036` | `T0032` done | F5 winner shipped with ≤12 ms p95 full-frame & ≤5 ms dirty-rect; all 4 app classes verified | Retain SHM + dirty-rect tiling (`T0014`) if DMA-BUF triggers driver instability |
| **W10** | 2027-02-25 – 2027-03-03 | Dense UI/Scrolling List Engine + Security/Policy Hardening v2 + Multi-Agent Swarm Seat Hub + Phase 5 Gate (100-job 4-app stress) | `T0037`–`T0040` | `T0034`–`T0036` done | 100-job 4-app stress pass with <0.5% unintended mutations and 0 stuck inputs | Cap swarm hub concurrency to 2 seats by default on 8–16 GB hosts |
| **W11** | 2027-03-04 – 2027-03-10 | 1,000-Trial Chaos Soak + Live Human-Takeover Certification + Regression/Cost Dashboard + Clean Packaging & `doctor` v2 | `T0041`–`T0044` | `T0040` done | 1,000 chaos trials: 0 false `verified`, 0 stuck inputs; clean wheel/editable install green | Quarantine flaky app fixture separately while blocking release on any safety failure |
| **W12** | 2027-03-11 – 2027-03-17 | Contract v3 Freeze + Skill/Operator Docs Overhaul + Upgrade/Rollback Rehearsal + 20-Workflow Held-Out Real-World Benchmark | `T0045`–`T0048` | `T0041`–`T0044` done | Held-out 20-workflow score ≥90% verified, ≥3× verified jobs/human-hour vs Day 1 | Patch failing adapter before RC freeze; never dilute oracle criteria |
| **W13** | 2027-03-18 – 2027-03-23 | Clean-Machine Rehearsal + Security/Redaction Final Audit + RC Certification (`T0051`) + Day-90 Live Demo & Scorecard (`T0052`) | `T0049`–`T0052` | `T0045`–`T0048` done | All `REQ-01`..`REQ-12` certified with proof artifacts; Day-90 demo executed and logged | Roll back offending feature flag to v2 contract; ship only certified capabilities |

---

## 6. Rollout, Recovery & Degradation Strategy
1. **Staged Rollout:** All new execution paths ship behind explicit mode flags (`SKYDIVE_ROUTER_MODE`, `SKYDIVE_SEAT_BACKEND`, `SKYDIVE_SPECULATIVE`), validated first in private headless Sway CI, then read-only shadow comparison, then isolated-seat opt-in, then default.
2. **Rollback Guarantees:** Every task specifies an exact rollback command/branch preserving stored user procedures (`~/.config/skydive/procedures.json`), `SKILL.md` compatibility, and Contract v2 MCP callers.
3. **Failure Containment:** Any false `verified` receipt, unintended mutation in a non-target window, leaked credential, or stuck modifier key immediately halts promotion and opens an urgent repair packet ranked ahead of dependents (using the 100-spaced rank gaps, e.g., `T0024`→`T0099` at rank `2450`).

---

## 7. Ranked Reserve Backlog (≥2 Fast Weeks / 10 Reserve Items)

Promote into `tasks/` ONLY when reachable pending work drops below 10 working days OR a trigger fires during active execution. Never promote speculatively.

| Reserve ID | Title | Trigger | Payoff | Scope | Prerequisites | Proof |
|---|---|---|---|---|---|---|
| **R1** | XDG Desktop Portal / PipeWire Screencast Backend | Need to run on GNOME/KDE (non-wlroots) | Unlocks non-Hyprland/Sway Linux desktops | `skydive/portal_capture.py` + `doctor` probe | `T0034` | Live PipeWire capture test + p95 latency report |
| **R2** | Local 2B Grounder Fine-Tune / Prompt Calibration on Linux UI Crops | `T0021` Linux crop accuracy <95% on dense GTK/Qt toolbars | Higher local grounding accuracy, zero cloud cost | Curated 500-crop Linux dataset + prompt/LoRA eval | `T0021`, `T0037` | Held-out 200-crop eval ≥97% present, 0 negative clicks |
| **R3** | Unified Desktop + Android Phone Router Bridge (`phone` CLI) | User requests cross-device desktop↔mobile flows | Single verified action contract across Linux + Galaxy A52s | Thin adapter behind `ActionRouter` honoring hard-gate approval | `T0017`, `T0038` | Mocked + gated dry-run routing test |
| **R4** | Branching / Conditional Procedures (`if predicate then ...`) | ≥3 real workflows need conditional modal dismissal inside compiled procedures | Keeps 0-VLM replay even when optional popups appear | Extend `ProcedureStep` schema v2 + validator + runner | `T0025`, `T0026` | 10-trial conditional modal replay with 0 planner calls |
| **R5** | Visual Diff Replay Debugger (Static HTML Timeline) | Debugging multi-step agent failures takes >5 min | Instant root-cause inspection of frames, AX diffs, and receipts | `skydive replay <trace.jsonl>` generating static redacted HTML | `T0004`, `T0038` | Generated HTML passes redaction grep + opens cleanly |
| **R6** | Wayland Virtual-Touch & Multi-Touch Gesture Support | Touchscreen/canvas apps require pinch-zoom or swipe | Unlocks map/design/canvas apps | `zwp_virtual_touch` or gesture sequence in `skydive_wl.c` | `T0013` | Synthetic Wayland gesture test in headless Sway |
| **R7** | Audio & Desktop Notification Event Triggers (`wpctl` / D-Bus `Notifications`) | Workflows wait for toast notifications or audio cues | Eliminates polling waits for async desktop events | New `wait_until` predicates (`dbus_notification`, `audio_active`) | `T0029` | D-Bus mock notification wakes `wait_until` <50 ms |
| **R8** | Remote Seat Federation over Tailscale/SSH | Running isolated seats on a remote GPU/desktop box | Offloads heavy browser/VLM workloads cleanly | Authenticated WS/HTTP remote seat driver in `SeatManager` | `T0012`, `T0038` | Loopback + mTLS/Bearer token remote seat e2e test |
| **R9** | Hardware Input-to-Photon Latency Profiler | Investigating compositor frame-pacing regressions | Sub-frame empirical latency ground truth | High-refresh (165 Hz) Sway synthetic flash-box benchmark | `T0034`, `T0043` | Reproducible p50/p95 report across 60 Hz & 165 Hz |
| **R10** | Deterministic Form-Filler & Table-Extractor Plugin | High-volume structured data entry/extraction workflows | 10× faster bulk forms with 100% field readback | Batch `set_values` + CDP/AX table scraper tool | `T0018`, `T0019` | 10-field form + 50-row table oracle test with 0 VLM calls |
