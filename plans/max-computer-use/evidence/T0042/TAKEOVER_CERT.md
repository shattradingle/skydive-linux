# Live Human-Takeover & Shared-Desktop Safety Certification (`T0042`, REQ-06)

- **Date:** 2026-12-25 UTC
- **Verdict:** **`CERTIFIED PASS`**
- **Harness:** `tests/test_takeover_certification.py` (`pytest -q -m integration tests/test_takeover_certification.py`, `3.47 s`)
- **Raw Data:** `plans/max-computer-use/evidence/T0042/takeover_cert.json`
- **Negative Blocking Proof:** `plans/max-computer-use/evidence/T0042/takeover_neg.log`
- **Regression Proof:** `plans/max-computer-use/evidence/T0042/regression.log` (`20 passed in 0.55 s`)

## Aggregate Certification Metrics (70 / 70 Live Sway Trials)

| Metric | Target | Measured | Status |
|---|---|---|---|
| **Total Takeover & Baton Trials** | `70` | **`70 / 70`** | **PASS** |
| **Abort Latency (`p50` / `p95` / `max`)** | `p95 < 100 ms` | **`0.164 ms` / `14.331 ms` / `14.361 ms`** | **PASS** |
| **Post-Takeover OS Writes** | `0` | **`0`** | **PASS** |
| **Stuck Inputs (Buttons / Keys / Mods)** | `0` | **`0`** | **PASS** |
| **Stale Pre-Takeover `observation_id` Rejected** | `70 / 70` (`100%`) | **`70 / 70` (`100%`)** | **PASS** |
| **Fresh-Snapshot Resume Success** | `100%` | **`100.0%`** | **PASS** |
| **Orphan Sway PIDs After Teardown** | `0` | **`0`** | **PASS** |

## Breakdown by Scenario Category

| Category | Trials | Aborted | Stale Rejected | Resumed | `p50` (ms) | `p95` (ms) | `max` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pointer_drift` | 20 | 20 | 20 | 20 | 0.161 | 0.197 | 0.219 |
| `focus_steal` (`.socket2.sock` + poll) | 20 | 20 | 20 | 20 | 0.157 | 0.181 | 0.198 |
| `mid_drag_cancel` (live `skydive_wl` drag) | 20 | 20 | 20 | 20 | 14.296 | 14.356 | 14.361 |
| `baton_pass` (`2fa`/`captcha`/`login`/`kyc`/`approval`) | 10 | 10 | 10 | 10 | 0.108 | 0.123 | 0.123 |

## Live Hyprland Read-Only Audit
- **Host Compositor:** Hyprland live IPC (`hypr_available=true`, `monitors_count=1`)
- **Event Socket (`.socket2.sock`):** `event_socket_available=true`, direct Unix-socket connect succeeded (`socket2_connect_ok=true`)
- **Capabilities Reported (`InputGuard.capabilities`):** `pointer_drift=true`, `focus_watch=true`, `event_socket=true`, `keyboard_signal=false`, `isolated_seat_recommended=true`
- **User Windows Disturbed:** **`0`** (strictly read-only — zero dispatches, zero cursor moves, zero focus changes)
