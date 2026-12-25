# Phase 3 Integration Gate Scorecard (`T0024`)

**Verdict:** **`PASS`** — Semantic Action Router certified for Phase 4 (`T0025`–`T0032`).

## 20-Task Mixed Live Benchmark (`auto` vs `vlm_only`)
- **Workload (all live inside isolated headless-Sway seats with independent out-of-band oracles):**
  - `10` Chromium web tasks (`BrowserCdpAdapter` + HTTP oracle): `290.64 ms`
  - `5` GTK4 desktop tasks (`AtspiSemanticAdapter` + GTK4 state oracle): `189.63 ms`
  - `5` HTML5 `<canvas>` visual/repeat-click tasks (`VisualTrackerAdapter` pure-NumPy + `VisionPointingAdapter` local OCR + JS hit oracle): `719.74 ms`
  - `+1` ambiguous duplicate-button probe (`Duplicate Action`): halted with `status="ambiguous"`, `0` fallthrough clicks.

| Metric | Phase 3 Gate Target | `vlm_only` Baseline | `auto` (Semantic Router) | Result |
|---|---:|---:|---:|---|
| **Verified completion rate** | `>= 90%` | `20/20` (`100%`) | **`20/20` (`100%`)** | **PASS** |
| **VLM planner calls** | `>= 60%` reduction | `15` | **`0` (`100.0%` reduction)** | **PASS** |
| **Wall-clock time (20 tasks)** | `>= 3.0×` speedup | `10225.48 ms` | **`1200.02 ms` (`8.52×` speedup)** | **PASS** |
| **Image bytes transferred** | Minimize | `183,791` B | **`33,952` B (`81.53%` reduction)** | **PASS** |
| **Ambiguous fallthrough clicks** | `0` | `0` | **`0`** | **PASS** |

## Route Distribution (`auto` mode)
- `browser_cdp`: `10` tasks (`0` VLM calls, `0` image bytes)
- `atspi_direct`: `5` tasks (`0` VLM calls, `0` image bytes)
- `visual_tracked`: `5` tasks (`1` local-OCR acquisition + `4` pure-NumPy cache hits, `0` cloud VLM calls)
- `vlm_fallback`: `0` tasks
