# Phase 4 Integration Gate Scorecard (`T0032`)

- **Date:** 2026-12-25 UTC
- **Verdict:** **`PASS`** (Phase 5 Capture Ceiling & Real-App Mastery unlocked)
- **Test Harness:** `tests/test_phase4_workflows.py` (`1 passed in 15.76 s`, real isolated headed Sway + real Chromium + real GTK4 app + real subprocess file writer)
- **Raw Data:** `plans/max-computer-use/evidence/T0032/proc_bench.json`
- **Drift Proof:** `plans/max-computer-use/evidence/T0032/drift_neg.log`
- **Baseline Anchor:** `plans/max-computer-use/evidence/T0008/scorecard.json` (`avg_image_bytes = 122,638`)

## Gate Results vs Phase 4 Thresholds

| Metric | Phase 4 Gate Target | Measured Result | Status |
|---|---|---|---|
| **Independently Verified Completion (30 runs)** | `>= 90%` | **`30 / 30` (`100.0%`)** | **PASS** |
| **Planner Call Reduction vs Baseline** | `>= 70%` | **`93.33%`** (`6` vs `90`) | **PASS** |
| **Image Byte Reduction vs Phase 1 Baseline** | `>= 70%` | **`100.0%`** (`0` vs `11,037,420 B` on compiled semantic replays; `83.18%` on active visual turns in `T0028`) | **PASS** |
| **Secret / Canary Leaks in `procedures.json`** | `0` | **`0`** (`CANARY_SECRET_W1`/`W2`/`W3`) | **PASS** |
| **Trial-10 Drift Invalidation & Wrong Clicks** | `3/3` invalidated, `0` wrong clicks | **`3/3` invalidated, `0` wrong clicks** | **PASS** |
| **Orphan Sway PIDs After Teardown** | `0` | **`0`** | **PASS** |
| **Fork F4 Decision Applied** | Logged & applied | **`FAIL_TOTAL_LATENCY_GATE_KEEP_STRICT_SEQUENTIAL_DEFAULT`** (`T0030`) | **PASS** |

## Per-Workflow Breakdown (`10` Trials Each)

1. **Workflow 1 — Chromium Order Form (`w1_order_form`):**
   - Trial 1 compiled 5 semantic steps via `TraceCompiler` (`CANARY_SECRET_W1` stripped); Trials 2–9 replayed via `ProcedureRunner` + `BrowserCdpAdapter` across Unicode/ASCII/tier/checkbox variations (`planner_calls = 0`, `image_bytes = 0`, HTTP oracle `100%` match); Trial 10 version bump (`1.0 -> 2.0`) + button rename (`Submit Order -> Confirm Purchase`) invalidated cleanly with `0` wrong clicks and recovered.
2. **Workflow 2 — GTK4 Preference Toggle + Save (`gtk4_prefs_proc`):**
   - Trial 1 compiled 3 semantic steps on live GTK4 app (`Gtk.Entry` + `Gtk.Switch` + `Gtk.Button`); Trials 2–9 replayed across Unicode names, toggles, and a live GTK4 process restart before Trial 6 (`planner_calls = 0`, `image_bytes = 0`, atomic JSON file oracle `100%` match); Trial 10 version bump + rename (`Save Prefs -> Apply Settings`) invalidated with `0` wrong clicks and recovered.
3. **Workflow 3 — Cross-Window File Export + Browser Confirmation (`w3_export_confirm`):**
   - Trial 1 wrote export file + confirmed in Chromium + verified with composite Predicate Library v2 (`all_of(file_exists_nonempty, file_contains, dom_url_matches)`); Trials 2–9 replayed at `planner_calls = 0`, `image_bytes = 0`; Trial 10 same-version button rename (`Confirm Export -> Finalize Export`) triggered `target_not_found:Confirm Export` with `drift_invalidated = True`, `0` wrong clicks, and clean recovery.

## Mid-Quarter Refill Review (`queue.py --pace 1.5`)
- Completed `32/52` core packets (`61.5%`) — Phases 1–4 complete with `20` core packets remaining (`13.3` working days at fast pace `1.5/day`, plus `10` ranked Reserve items `R1`–`R10` on deck). Zero blocked packets, zero repair packets required.
