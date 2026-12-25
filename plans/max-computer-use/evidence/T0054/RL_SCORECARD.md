# Skydive Verifiable Linux RL Scorecard (Harbor/OSWorld-Style)

- **Generated (UTC):** `2026-12-25T03:02:51Z`
- **Environment:** `SkydiveRLEnv (headless Sway + real Linux apps + out-of-band verifiers)`
- **Tasks Evaluated:** `24` real Linux tasks (Terminal/SQLite, Chromium CDP, GTK4, LibreOffice/Cross-App)
- **Orphan Sway PIDs:** `0`

## Model / Policy Comparison

| Model / Policy | pass@1 | False Completion Rate | Wall p50 (ms) | Wall p95 (ms) | Env-Step p50 (ms) | Env-Step p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `skydive-semantic-v3` | **24/24 (100.0%)** | 0/24 (0.0%) | 644.9 | 1204.2 | 0.004 | 0.009 |
| `atspi-terminal-ablation` | **12/24 (50.0%)** | 0/12 (0.0%) | 440.9 | 1168.5 | 0.003 | 0.009 |
| `blind-pixel-unverified` | **0/24 (0.0%)** | 24/24 (100.0%) | 438.6 | 916.6 | 0.002 | 0.004 |

## Failure Taxonomy Breakdown

- **`skydive-semantic-v3`:** `{'none': 0}` — by category: `{'terminal_sqlite': {'passed': 6, 'total': 6}, 'browser': {'passed': 6, 'total': 6}, 'gtk4': {'passed': 6, 'total': 6}, 'office_cross_app': {'passed': 6, 'total': 6}}`
- **`atspi-terminal-ablation`:** `{'oracle_mismatch': 12}` — by category: `{'terminal_sqlite': {'passed': 6, 'total': 6}, 'browser': {'passed': 0, 'total': 6}, 'gtk4': {'passed': 6, 'total': 6}, 'office_cross_app': {'passed': 0, 'total': 6}}`
- **`blind-pixel-unverified`:** `{'oracle_mismatch': 24}` — by category: `{'terminal_sqlite': {'passed': 0, 'total': 6}, 'browser': {'passed': 0, 'total': 6}, 'gtk4': {'passed': 0, 'total': 6}, 'office_cross_app': {'passed': 0, 'total': 6}}`
