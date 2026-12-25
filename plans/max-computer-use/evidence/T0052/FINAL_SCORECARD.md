# Skydive Linux — Day-90 Final Before/After Scorecard & Handoff (`T0052`)

- **Certified Revision:** `94490d4` (`v0.3.0-rc1`, local only — zero public push)
- **Plan Window:** `2026-12-24` → `2027-03-23` (**54/54 packets done — `QUEUE EMPTY`**)
- **Day-90 Live Demo:** **`PASS`** in `2.38 s` · `host_canary_intact=True` · `orphan_sway_pids=0` · all 4 pillars verified
- **Full Test Suite:** **`273 passed, 2 skipped, 1 warning in 163.47s (0:02:43)`** · Native `all` + `asan` (`-Werror`) clean · `combo-slop` clean

---

## 1. Day-1 (`a5dee90` / `T0008`) vs Day-90 (`v0.3.0-rc1` / `T0052`) Scorecard

| Req | Metric / Capability | Day-1 Baseline (`a5dee90` / `T0008`) | Day-90 Certified (`v0.3.0-rc1`) | Target | Status |
|---|---|---|---|---|---|
| `REQ-01` | Held-Out 20-Workflow Verified Completion | Simulated unit suite only | **`19/20` (`95.0%`)** unseen held-out in **`6.18 s` wall** (`T0048`, `11,068` verified jobs/wall-hour; hardcoded `0.01s/wf` `human_attention_s` removed); **`24/24`** real Linux RL oracle-replay sanity check (`T0054`, no live VLM) | `>=90%`, truthful metric | **PASS** |
| `REQ-02` | Trust & Zero Silent Lies (1,000 Chaos Trials) | Unit tests only; `0` real soak trials | **`1,000/1,000`** chaos soak (`T0041`): **`0` false verified**, **`0` decoy mutations**, **`0` stuck inputs** | `0 / 0 / 0` | **PASS** |
| `REQ-03` | Dirty-Rect Bytes Reduction & 0-VLM Compiled Replay | Full-frame SHM (`122,638 B` ref); `T0008` `vlm_calls=0` | **`CAP_DIFF` `-99.49%`** patch bytes (`T0014`); **`0` planner calls** on compiled replays (`T0032`/`T0052`). *(Note: `T0048` `vlm_calls=1` / `458.9 B` reflects scripted handlers, not an autonomous VLM loop.)* | `-70%` bytes, `0` replay | **PASS** |
| `REQ-04` | Parallel Isolated Headed GPU Sway Seats | Hijacked live host mouse, focus, clipboard | **`2` concurrent GPU Sway seats** (`SwarmSeatHub` + `/dev/dri/renderD128`), private clipboard/AT-SPI, **`host_canary_intact=True`**, `0` orphan PIDs | `>=2` seats, `0` host leak | **PASS** |
| `REQ-05` | Unified Semantic Action Router | Pixel clicks + clipboard paste only | 5-layer `ActionRouter`: IPC/CLI → Browser CDP → AT-SPI2 direct → local crop pointing / NumPy tracker → VLM fallback; ambiguous halts with `0` clicks | Semantic-first, fail-closed | **PASS** |
| `REQ-06` | Human Takeover (<100 ms) & Baton Pass | Pointer drift only; no keyboard/focus lockout | **`70/70`** certified (`T0042`): **`p50=0.207 ms`, `p95=14.608 ms`**, `0` post-takeover writes, `70/70` stale obs blocked | `<100 ms` abort, baton resume | **PASS** |
| `REQ-07` | Multi-Monitor, HiDPI & Rotated Geometry | Single output, `scale=1`, `transform=0` only | Verified `1.0x`/`1.5x`/`2.0x` HiDPI, `0°`/`90°`/`270°` rotation, and dual outputs at **`<=3 px`** click accuracy (`T0013`) | `<=3 px` | **PASS** |
| `REQ-08` | Native Capture/Diff Latency & C Hardening | `p50=7.39 ms`, `p95=12.64 ms` full SHM; no diff; C UB on odd-width | Moving-patch `CAP_DIFF` **`4.55 ms` p50** (`-99.5%` bytes), `<1 ms` ring reads (`T0034`), UBSan/ASan-clean odd-width `CAP_DIFF` & JSON escaping (`T0053`) | `<=12 ms` p95, `<=5 ms` diff | **PASS** |
| `REQ-09` | 4-App Coverage & Verifiable RL Harness | GTK Zenity only | **`100/100` (`100%`)** 4-app stress (`T0040`: Chromium/Electron/GTK4/Terminal) + **`24/24`** real Linux RL oracle-replay sanity check (`T0054`, **`15.43 ms` p50** / **`16.78 ms` p95** with `capture_on_step=True` screencopy+hash; `~0.004 ms` dispatch-only without capture; **no live VLM evaluated**) | All 4 app classes verified | **PASS** |
| `REQ-10` | Compiled Parameterized Procedures | Unwired `procedures.py` | `TraceCompiler` + `ProcedureRunner` wired into MCP/CLI/Agent; `0` coords/screenshots/secrets, drift invalidates & falls back (`T0025`/`T0026`) | `0` leaks, drift-safe | **PASS** |
| `REQ-11` | Security, Privacy & Secret Redaction | `redact_for_log` only; no screenshot mask | **`0` canary leaks** across 10 surfaces, **`0` policy bypasses**, **`100.0%`** auth/origin enforcement, visual `(0,0,0)` password masking, **`0` `shell=True`** (`T0050`) | `0` leaks, `0` bypasses | **PASS** |
| `REQ-12` | Clean Install, Packaging, Contracts & Docs | `import skydive` failed outside `bin/skydive`; stale `SKILL.md` | Clean `git archive HEAD` build (`-Werror`), offline PEP 517 wheel in isolated venv, `doctor` v2 (9 groups), Contract v3 (19 MCP tools), `SKILL.md` parity, idempotent migration + `.bak` rollback (`T0044`–`T0049`) | Clean archive + zero drift | **PASS** |

---

## 2. Honest Known Limits & Deferred Reserve Backlog

### Known Limits (Transparently Recorded)
1. **GTK4 `Gtk.CheckButton` AT-SPI2 toggle gap (`HO-13`):** On the unseen held-out benchmark (`T0048`), `HO-13`'s `Gtk.CheckButton` returned `ok=False` under GTK4 AT-SPI2 (`19/20 = 95.0%` verified, `0` false verified — Skydive honestly refused to claim verification). `Gtk.Switch` and `Gtk.Entry`/`Gtk.Button` verified 100%.
2. **Optional `cv2` tracking dependency:** Two optional OpenCV tracking unit tests skip when `opencv-python` is not installed; the NumPy NCC tracker (`backend="numpy"`) runs by default with `<15 ms` median tracking time.
3. **wlroots-first compositor scope:** Native `skydive_wl` targets `wlroots` compositors (Hyprland, Sway, headless Sway). GNOME/KDE portal-only desktops remain deferred to Reserve `R1`.
4. **No live VLM `pass@1` evaluation yet:** `bench_rl_scorecard.py` currently runs 3 deterministic scripted harness checks (`scripted_oracle_replay`, `scripted_ablation_replay`, `blind_click_negative_control`) across 24 real Linux tasks (`0` paid API spend) to validate the environment and out-of-band verifiers end-to-end. Real autonomous VLM `pass@1` evaluation requires plugging in external VLM endpoints.

### Ranked Reserve Backlog (`R1`–`R10`, Optional Next Quarter)
- **R1:** XDG Desktop Portal / PipeWire screencast backend (GNOME/KDE)
- **R2:** Local 2B grounder fine-tune / prompt calibration on Linux UI crops
- **R3:** Unified Desktop + Android Phone Router bridge (`phone` CLI, approval-gated)
- **R4:** Branching / conditional compiled procedures (`if predicate then ...`)
- **R5:** Static redacted HTML visual diff replay debugger (`skydive replay <trace.jsonl>`)
- **R6:** Wayland virtual-touch & multi-touch gesture support (`zwp_virtual_touch`)
- **R7:** Audio & D-Bus notification event triggers (`wait_until` predicates)
- **R8:** Remote seat federation over Tailscale/SSH with Bearer/mTLS auth
- **R9:** Hardware input-to-photon latency profiler (60 Hz & 165 Hz Sway flash-box)
- **R10:** Deterministic form-filler & table-extractor plugin
