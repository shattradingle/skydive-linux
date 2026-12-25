# Skydive Performance Regression & Cost Dashboard

- **Verdict:** **`PASS`**
- **Baseline:** `plans/max-computer-use/evidence/T0008/scorecard.json`
- **Current:** `plans/max-computer-use/evidence/T0048/score.json`
- **Max Allowed p95 Regression:** `+20%`
- **Min Verified Rate:** `95.0%`

| Metric | Baseline | Current | Delta | Status |
|---|---:|---:|---:|---|
| Capture p50 (ms) (`cap_p50_ms`) | 7.39 | — | — | **BASELINE_ONLY** |
| Capture p95 (ms) (`cap_p95_ms`) | 12.64 | — | — | **BASELINE_ONLY** |
| CAP_DIFF p50 (ms) (`diff_p50_ms`) | — | — | — | **N/A** |
| CAP_DIFF p95 (ms) (`diff_p95_ms`) | — | — | — | **N/A** |
| VLM / Planner Calls (`vlm_calls`) | 0 | 1 | +1.00 | **SLOWER/HIGHER** |
| Avg Image Bytes (`image_bytes`) | 122,638 | 459 | -122179.10 (-99.6%) | **IMPROVED** |
| Verified Completion Rate (`verified_rate`) | 100.00% | 95.00% | -0.05 (-5.0%) | **LOWER** |
| Verified Jobs / Human-Hour (`verified_jobs_per_human_hour`) | 7578.90 | 284525.80 | +276946.90 (+3654.2%) | **IMPROVED** |
