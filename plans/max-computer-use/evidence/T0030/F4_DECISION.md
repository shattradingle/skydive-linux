# Fork Experiment F4 Decision (`T0030`): Speculative Prefetch & Action Pipelining

- **Date:** 2026-12-25 UTC
- **Decision:** **`FAIL_TOTAL_LATENCY_GATE_KEEP_STRICT_SEQUENTIAL_DEFAULT`**
- **Action Taken:** Keep strict sequential `CAP_DIFF` capture as the default in `SkydiveAgent` (no speculative `CAP_DIFF` prefetch enabled by default). Retire default speculative prefetch on `CAP_DIFF` turns; retain proven `FrameSubmissionFence` + `ObservationRegistry` + serialized IPC drain guard for any future opt-in local-model (<30 ms decode) mode.

## Experiment Summary (`200` Trials: `100` Clean + `100` Injected Chaos)
- **Harness:** `plans/max-computer-use/evidence/T0030/run_f4.py`
- **Raw Data:** `plans/max-computer-use/evidence/T0030/f4_bench.json`
- **Chaos Mix (`100/200` trials):** `25` mid-prefetch focus steals, `25` window moves, `25` geometry resizes, `25` native IPC timeouts/stalls.
- **Model Decode Window:** Uniform `150–400 ms` per turn; realistic `CAP_DIFF` (`5–12 ms`) + scoped AX delta (`10–22 ms`).

| Metric | Candidate B: Strict Sequential | Candidate A: Speculative + Fence | Delta / Gate |
|---|---:|---:|---|
| **Total Turn Latency p50** | `283.349 ms` | `269.012 ms` | **`-5.06%`** (**FAIL** `< 25%` gate) |
| **Total Turn Latency p95** | `415.312 ms` | `398.665 ms` | `-4.01%` |
| **Client Turnaround p50** (capture + AX + dispatch) | `27.355 ms` | `10.205 ms` | `-62.69%` |
| **Client Turnaround p95** | `39.652 ms` | `32.224 ms` | `-18.73%` |
| **Stale-Frame Mutations** | **`0`** | **`0`** | **PASS** (`== 0`) |
| **Native IPC Framing Errors** | **`0`** | **`0`** | **PASS** (`== 0`) |
| **Clean Prefetch Hits / Chaos Invalidations** | N/A | `100` hits / `100` invalidated & refreshed (`25/25` timeouts recovered) | Clean recovery |

## Negative Control Proof (`f4_control.log`)
- Running the exact same `100` chaos trials with `FrameSubmissionFence` + `ObservationRegistry` disabled produced **`75` stale-frame mutations** (100% of the `75` focus-steal/window-move/geometry-resize chaos trials; threshold `>= 10`), confirming the harness genuinely detects mid-prefetch races.

## Rationale
1. **Why strict sequential wins as default:** Because native `CAP_DIFF` (`~4.5 ms` p50 from `T0014`) and active-window scoped AX (`~1.6–20 ms` from `T0020`) are already an order of magnitude faster than VLM decode (`150–400 ms`), hiding client turnaround behind decode only reduces end-to-end turn latency by **5.06%** — far below the **>=25%** threshold required to justify speculative capture complexity, `prev_diff_pixels` reference-buffer invalidation risk, and extra captures on chaos turns.
2. **Safety verified:** Serialized IPC draining + `FrameSubmissionFence` + `ObservationRegistry` achieved `0` stale mutations and `0` framing errors across all 200 trials (including 25 injected pipe timeouts), so the safety primitives are sound and remain intact.
3. **Downstream guidance (`T0032`, `T0034`):** Focus optimization budget on eliminating VLM calls (procedures, semantic router, diff crops) and GPU/capture micro-efficiency rather than speculative capture prefetch.
