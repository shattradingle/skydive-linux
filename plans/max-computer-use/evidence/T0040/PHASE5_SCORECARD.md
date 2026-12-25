# Phase 5 Integration Gate Scorecard (`T0040`)

- **Date:** 2026-12-25 UTC
- **Verdict:** **`PASS`** (Phase 6 Chaos Soak, Packaging & Day-90 Acceptance unlocked)
- **Test Harness:** `tests/test_phase5_stress.py` (`2 passed in 7.77 s` across 2 concurrent isolated headed Sway seats managed by `SwarmSeatHub(max_seats=2)`)
- **Raw Data:** `plans/max-computer-use/evidence/T0040/4app_stress.json`
- **Oracle Negative Proof:** `plans/max-computer-use/evidence/T0040/oracle_neg.log`

## Gate Results vs Phase 5 Thresholds

| Metric | Phase 5 Gate Target | Measured Result | Status |
|---|---|---|---|
| **100-Job 4-App Verified Completion** | `>= 95 / 100` (`>= 95%`) | **`100 / 100` (`100.0%`)** in **`7.62 s`** | **PASS** |
| **App Coverage Matrix (25 each)** | Chromium, Electron, GTK4, Terminal | **`25` Chromium · `25` Electron · `25` GTK4 · `25` Terminal** | **PASS** |
| **False `verified` Claims** | `0` | **`0`** | **PASS** |
| **Unintended Mutations** | `< 0.5%` | **`0` (`0.0%`)** | **PASS** |
| **Stuck Inputs After Teardown** | `0` | **`0`** | **PASS** |
| **Orphan Sway PIDs After Teardown** | `0` | **`0`** | **PASS** |
| **Capture Ceiling (`T0034` / `T0014`)** | `CAP_DIFF` p50 `<= 5 ms`, ASan 500-frame `0` errors | **`4.552 ms` p50 (`99.49%` bytes)**, ASan `0` errors | **PASS** |
| **Independent Oracle Self-Grading Guard** | Broken paste rejected | **`Order_café_東京` -> `Order_caf_` rejected (`unverified`)** | **PASS** |

## Refill Review (`queue.py --pace 1.5`)
- Completed `40 / 52` core packets (`76.9%`) — Phases 1–5 complete!
- Remaining core scope: **Phase 6 (`T0041`–`T0052`, `12` packets = `8.0` working days at `1.5/day`)** covering 1,000-trial chaos soak, live takeover certification, CI latency/cost regression gate, packaging/`doctor` v2, Contract v3 freeze, docs parity, upgrade/rollback rehearsal, 20-workflow held-out real-world benchmark, clean-archive install, security audit, RC certification (`T0051`), and Day-90 live demo (`T0052`).
- Reserve (`R1`–`R10`): keep on deck until Phase 6 core (`T0041`–`T0052`) passes RC certification; no repair packets required.
