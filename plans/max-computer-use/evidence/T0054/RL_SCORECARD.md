# Skydive Verifiable Linux RL Harness — Oracle-Replay Sanity Check

- **Generated (UTC):** `2026-12-25T03:24:49Z`
- **Environment:** `SkydiveRLEnv (headless Sway + real Linux apps + out-of-band verifiers)`
- **Evaluation Type:** `scripted_oracle_replay_sanity_check` (**no live VLM evaluated**)
- **`capture_on_step`:** `enabled (real Wayland screencopy + hash per step)`
- **Tasks Evaluated:** `24` real Linux tasks (Terminal/SQLite, Chromium CDP, GTK4, LibreOffice/Cross-App)
- **Orphan Sway PIDs:** `0`

> **Scope note:** Built-in entries replay author-written reference actions (`scripted_oracle_replay`), an adapter-ablated replay (`scripted_ablation_replay`), and a blind-click negative control. They verify the RL environment and out-of-band state oracles end-to-end — they are **not** autonomous VLM `pass@1` benchmark scores.

## Scripted Harness & Verifier Sanity Check

| Harness Entry | Kind | Oracle Verified | False Completion Rate | Wall p50 (ms) | Wall p95 (ms) | Env Overhead p50/p95 (ms) | Total Step p50/p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `skydive-semantic-v3` | `scripted_oracle_replay` | **24/24 (100.0%)** | 0/24 (0.0%) | 701.9 | 1166.4 | 15.427 / 16.775 | 16.36 / 915.77 |
| `atspi-terminal-ablation` | `scripted_ablation_replay` | **12/24 (50.0%)** | 0/12 (0.0%) | 445.6 | 1125.6 | 15.804 / 16.517 | 16.05 / 751.93 |
| `blind-pixel-unverified` | `blind_click_negative_control` | **0/24 (0.0%)** | 24/24 (100.0%) | 461.1 | 1066.5 | 15.902 / 16.919 | 15.94 / 16.95 |

## Failure Taxonomy Breakdown

- **`skydive-semantic-v3`:** `{'none': 0}` — by category: `{'terminal_sqlite': {'passed': 6, 'total': 6}, 'browser': {'passed': 6, 'total': 6}, 'gtk4': {'passed': 6, 'total': 6}, 'office_cross_app': {'passed': 6, 'total': 6}}`
- **`atspi-terminal-ablation`:** `{'oracle_mismatch': 12}` — by category: `{'terminal_sqlite': {'passed': 6, 'total': 6}, 'browser': {'passed': 0, 'total': 6}, 'gtk4': {'passed': 6, 'total': 6}, 'office_cross_app': {'passed': 0, 'total': 6}}`
- **`blind-pixel-unverified`:** `{'oracle_mismatch': 24}` — by category: `{'terminal_sqlite': {'passed': 0, 'total': 6}, 'browser': {'passed': 0, 'total': 6}, 'gtk4': {'passed': 0, 'total': 6}, 'office_cross_app': {'passed': 0, 'total': 6}}`
