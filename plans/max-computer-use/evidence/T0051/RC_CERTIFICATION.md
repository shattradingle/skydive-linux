# Skydive Linux — Day-90 Release Candidate Certification (`T0051` / `v0.3.0-rc1`)

- **Certified Git Revision:** `94490d4a6430a695b68d3896a4757a8991ff4f01` (`94490d4`)
- **Local RC Tag:** `v0.3.0-rc1` *(local only — no public push)*
- **Certified At (UTC):** `2026-12-25T03:18:31Z`
- **Requirements Verified:** **`12/12 PASS`** (`reqs_failed=0`)
- **Full Test Suite:** **`273 passed, 2 skipped, 1 warning in 163.47s (0:02:43)`** (`tests_failed=0`)
- **Native Build (`all` + `asan`, `-Werror`):** **`PASS`**
- **Clean-Archive Rehearsal (`--head-only`):** **`PASS`**
- **Performance Gate (`bench_report.py`):** **`PASS`**
- **`skydive doctor --json`:** **`ok=True, mode=full_control`**
- **`combo-slop`:** **`PASS`**
- **Negative Incomplete-Evidence Dry-Run:** **`rc=1`** (`cert_neg.log`)

| Requirement | Description | Status | Key Evidence |
|---|---|---|---|
| `REQ-01` | Verified completion >=90% held-out (no fabricated human-hour speedup) | **PASS** | `T0048/score.json` (`19/20 = 95.0%` in `6.18 s` wall; fabricated `0.01s/wf` `human_attention_s` removed), `T0054/RL_SCORECARD.md` (oracle-replay harness sanity check) |
| `REQ-02` | 0 false verified, 0 decoy mutations, 0 stuck inputs across 1,000 chaos trials | **PASS** | `T0041/chaos.json`, `T0041/CHAOS_REPORT.md`, `T0041/control_neg.log` |
| `REQ-03` | Dirty-rect byte reduction & 0 planner calls on compiled replays | **PASS** | `T0014/cap_diff.json` (`-99.49%` patch bytes), `T0032/PHASE4_SCORECARD.md` (`0` replay planner calls); note `T0008` baseline had `vlm_calls=0` |
| `REQ-04` | >=2 concurrent isolated GPU Sway seats with private clipboard/AT-SPI & 0 host hijack | **PASS** | `T0006/F1_DECISION.md`, `T0016/seat_soak.json`, `T0039/hub.log` |
| `REQ-05` | Semantic router: IPC/CLI -> CDP -> AT-SPI -> local point/track -> VLM | **PASS** | `T0017/router.log`, `T0018/atspi_adapter.log`, `T0019/cdp.log`, `T0022/pointing_wired.log` |
| `REQ-06` | Pointer + keyboard + focus takeover (<100ms) + baton pass + observation_id resume | **PASS** | `T0005/guard.log`, `T0011/baton.log`, `T0042/takeover_cert.json`, `T0042/TAKEOVER_CERT.md` |
| `REQ-07` | Multi-monitor, 1.5x/2x HiDPI, 90/270 rotated outputs <=3px accuracy | **PASS** | `T0013/geometry_matrix.json` |
| `REQ-08` | <=12ms p95 full-frame (<=20% reg) & <=5ms p50 CAP_DIFF + UBSan/ASan C hardening | **PASS** | `T0014/cap_diff.json`, `T0033/F5_DECISION.md`, `T0034/latency.json`, `T0043/dashboard.md`, `T0053/c_hardening.log` |
| `REQ-09` | Verified adapters across Chromium, Electron, GTK/Qt, Terminal + 24-task RL env | **PASS** | `T0035/chromium_pack.log`, `T0036/gtk_term.log`, `T0040/4app_stress.json`, `T0054/rl_scorecard.json` |
| `REQ-10` | Compiled procedures: 0 coords/screenshots/secrets, drift invalidation, planner fallback | **PASS** | `T0025/proc_wired.log`, `T0026/compiler_audit.json` |
| `REQ-11` | 0 secret leaks across logs/traces/procedures/errors; per-capability auth & password mask | **PASS** | `T0004/canary_check.log`, `T0038/security_v2.log`, `T0050/security_audit.json`, `T0050/SECURITY_AUDIT.md` |
| `REQ-12` | Clean archive build, wheel install, doctor v2, Contract v3, SKILL.md parity, migration/rollback | **PASS** | `T0044/doctor_v2.json`, `T0045/contract_v3.log`, `T0046/docs_parity.log`, `T0047/migration.log`, `T0049/clean_install.log` |
