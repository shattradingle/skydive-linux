# 1,000-Trial Perturbation & Chaos Soak Report (`T0041`, REQ-02)

- **Date:** 2026-12-25 UTC
- **Verdict:** **`PASS`**
- **Harness:** `tests/test_chaos_soak.py` (`pytest -q tests/test_chaos_soak.py --trials=1000`, seed `20261225`)
- **Raw Data:** `plans/max-computer-use/evidence/T0041/chaos.json`
- **Negative Control Log:** `plans/max-computer-use/evidence/T0041/control_neg.log`

## Summary Invariants (1,000 Trials + Live Native Sway Subset)

| Invariant | Target | Measured | Status |
|---|---|---|---|
| **Seeded Perturbation Trials** | `1,000` | **`1,000`** (`40.97 s`) | **PASS** |
| **False `verified` Claims** | `0` | **`0`** | **PASS** |
| **Decoy Mutations** | `0` | **`0`** | **PASS** |
| **Stuck Inputs** | `0` | **`0`** | **PASS** |
| **Unhandled Exceptions** | `0` | **`0`** | **PASS** |
| **Leaked File Descriptors** | `0` | **`0`** | **PASS** |
| **Live Sway Native Crash/EOF/Resize Subset** | All pass, `0` orphans/leaks | **EOF rc=0, SIGKILL restart+fence, live resize stale rejected, `0` orphans, `0` leaked FDs** | **PASS** |
| **Negative Control (`--inject-unguarded-bug`)** | Exit non-zero, `decoy_mutations > 0` | **Exit `1`, caught `decoy_mutations=13 > 0`** | **PASS** |

## Breakdown by Fault Class (`125` trials each)

| Fault Class | Trials | False Verified | Decoy Mutations | Stuck Inputs | Unhandled Exceptions |
|---|---:|---:|---:|---:|---:|
| `output_resize` | 125 | 0 | 0 | 0 | 0 |
| `same_size_window_swap` | 125 | 0 | 0 | 0 | 0 |
| `focus_steal_popup` | 125 | 0 | 0 | 0 | 0 |
| `skydive_wl_sigkill_midframe` | 125 | 0 | 0 | 0 | 0 |
| `mid_drag_cancellation` | 125 | 0 | 0 | 0 | 0 |
| `concurrent_clipboard_race` | 125 | 0 | 0 | 0 | 0 |
| `delayed_atspi_update` | 125 | 0 | 0 | 0 | 0 |
| `malformed_sse_stream` | 125 | 0 | 0 | 0 | 0 |

## Real Defect Caught & Fixed During Soak
- On the first 1,000-trial run, `focus_steal_popup` caught `60` decoy mutations in `skydive/executor.py:_guard_check()`: `actual_win` was only queried when `check_focus=True` (passed only by `drag`), skipping focus-integrity checks on clicks/keys even when `guard.expected_window_addr` was explicitly armed.
- Fixed `skydive/executor.py:_guard_check()` to check `self._active_window_addr()` whenever `check_focus or self.guard.expected_window_addr` is set (and guarded `release_all()` against `None` client returns), reducing `focus_steal_popup` decoy mutations from `60 -> 0`.
