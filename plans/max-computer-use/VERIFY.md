# Verification & Acceptance Matrix — Skydive Max Computer Use

This document maps every requirement (`REQ-01`..`REQ-12`), critical failure mode, cross-task interaction, clean setup, migration, and acceptance gate to a concrete task ID, test/fixture, runnable command, observable pass condition, isolated mutation proof ("how to prove the test actually catches the bug"), and evidence artifact path.

All evidence artifacts write under `/home/zero/code/skydive-linux/plans/max-computer-use/evidence/<task-id>/` (gitignored or kept out of production code).

---

## 1. Requirement-to-Proof Matrix

| Req ID | Requirement Summary | Certifying Tasks | Test / Fixture | Runnable Command / Procedure | Observable Pass Condition | Isolated Defect-Catching Proof | Evidence Path |
|---|---|---|---|---|---|---|---|
| `REQ-01` | ≥3× verified jobs / human-attention hour, ≥90% verified completion on 20-job held-out mix | `T0001`, `T0008`, `T0048`, `T0052` | `tests/test_benchmark_suite.py` + `bench_jobs.py` (20 held-out multi-app workflows) | `pytest -q tests/test_benchmark_suite.py && python3 bench_jobs.py --mix heldout20 --out plans/max-computer-use/evidence/T0048/score.json` | `verified_rate >= 0.90`, `verified_jobs_per_human_hour >= 3.0 * baseline`, independent app oracles confirm every byte/state | Inject wrong field value in 1 oracle fixture → verify score drops to 19/20 and marks `unverified` (never `verified`) | `evidence/T0048/score.json`, `evidence/T0052/final_scorecard.md` |
| `REQ-02` | 0 false `verified`, 0 wrong-window mutations, 0 stuck inputs across 1,000 chaos trials | `T0015`, `T0031`, `T0041`, `T0051` | `tests/test_chaos_soak.py` (1,000 seeded trials: resize, focus steal, SIGKILL, drag cancel, clipboard race) | `pytest -q tests/test_chaos_soak.py --trials=1000 --json-report=plans/max-computer-use/evidence/T0041/chaos.json` | `false_verified == 0`, `decoy_mutations == 0`, `stuck_inputs == 0` across all 1,000 trials | Disable `observation_id` window check temporarily in isolated harness → verify chaos test immediately catches decoy write and fails | `evidence/T0041/chaos.json` |
| `REQ-03` | ≥65% fewer VLM calls & ≥70% fewer image bytes on mixed suite; 0 planner calls on compiled procedures | `T0017`, `T0024`, `T0025`, `T0026`, `T0028`, `T0032` | `tests/test_router_efficiency.py`, `tests/test_procedures_wired.py`, `tests/test_diff_crop_context.py` | `pytest -q tests/test_router_efficiency.py tests/test_procedures_wired.py tests/test_diff_crop_context.py` | `vlm_calls <= 0.35 * baseline`, `image_bytes <= 0.30 * baseline`, compiled replay `planner_calls == 0` | Force `SKYDIVE_ROUTER_MODE=vlm_only` → verify assertion fails on VLM-call and byte budgets | `evidence/T0024/router_bench.json`, `evidence/T0032/proc_bench.json` |
| `REQ-04` | ≥2 concurrent isolated headed Sway seats, GPU-accelerated, private clipboard/AT-SPI, 0 host hijack | `T0006`, `T0009`, `T0010`, `T0012`, `T0016` | `tests/test_isolated_seat.py` (2 parallel headless Sway seats + host canary clipboard/window) | `pytest -q -m integration tests/test_isolated_seat.py` | Both seats boot <2 s (or F1 threshold), run 50 verified jobs concurrently, host clipboard/active window/cursor byte-identical before & after | Point seat 2 at host `WAYLAND_DISPLAY` in negative fixture → verify isolation check fails on lock/canary drift | `evidence/T0016/seat_soak.json` |
| `REQ-05` | Semantic router: IPC/CLI → CDP → AT-SPI direct → local point/track → VLM | `T0003`, `T0007`, `T0017`, `T0018`, `T0019`, `T0022`, `T0023` | `tests/test_atspi_direct.py`, `tests/test_browser_cdp.py`, `tests/test_router.py` | `pytest -q tests/test_atspi_direct.py tests/test_browser_cdp.py tests/test_router.py` | Each layer resolves its target without touching lower layers; ambiguous semantic match halts (`status="ambiguous"`) with 0 clicks | Inject duplicate AT-SPI button label → verify router returns `ambiguous` and never falls through to pixel click | `evidence/T0018/atspi.log`, `evidence/T0019/cdp.log` |
| `REQ-06` | Pointer + keyboard + focus takeover detection (<100 ms) + baton pass + `observation_id` resume | `T0005`, `T0011`, `T0042` | `tests/test_input_guard_v2.py`, `tests/test_baton_pass.py` | `pytest -q tests/test_input_guard_v2.py tests/test_baton_pass.py` | Synthetic human key/pointer/focus event aborts in-flight action <100 ms, releases all keys/buttons, stays locked until fresh `skydive_resume(observation_id)` | Replay old `observation_id` to `skydive_resume` → verify rejected with `status="blocked"` | `evidence/T0005/guard.log`, `evidence/T0042/takeover_cert.json` |
| `REQ-07` | Multi-monitor, 1.5×/2× HiDPI, and 90°/270° rotated output accuracy ≤3 px | `T0013` | `tests/test_geometry_transforms.py` (headless Sway configured at `scale 1.5`, `scale 2`, `transform 90`, `transform 270`, dual outputs) | `pytest -q -m integration tests/test_geometry_transforms.py` | Target click lands within ≤3 px of rendered hitbox across all scale/transform/dual-output configs | Remove transform rotation matrix in unit test → verify rotated click misses hitbox by >100 px and fails test | `evidence/T0013/geometry_matrix.json` |
| `REQ-08` | ≤12 ms p95 full-frame capture (no >20% regression) & ≤5 ms p50 dirty-rect diff capture | `T0014`, `T0033`, `T0034`, `T0043` | `bench_latency.py` + `tests/test_cap_diff.py` | `python3 bench_latency.py -n 100 --diff --json > plans/max-computer-use/evidence/T0034/latency.json` | `full_p95_ms <= 12.0` (or ≤1.20× Day-1 p95) AND `diff_p50_ms <= 5.0` AND unchanged frame returns `bytes == 0` | Inject 25 ms sleep in mock capture → verify regression gate (`T0043`) exits non-zero | `evidence/T0014/cap_diff.json`, `evidence/T0034/latency.json` |
| `REQ-09` | Verified adapters across Chromium, Electron/WebView, GTK/Qt, Terminal/TUI | `T0002`, `T0035`, `T0036`, `T0037`, `T0040` | `tests/test_app_adapters.py` + 4-app headless Sway fixture suite | `pytest -q -m integration tests/test_app_adapters.py` | 100 seeded jobs across all 4 app classes pass independent oracles with <0.5% unintended mutations | Corrupt paste target in Electron fixture → verify oracle fails and rejects false success | `evidence/T0040/4app_stress.json` |
| `REQ-10` | Auto-compiled procedures: zero coords/screenshots/secrets, drift invalidation, planner fallback | `T0025`, `T0026`, `T0032` | `tests/test_compiler_and_procedures.py` | `pytest -q tests/test_compiler_and_procedures.py` | Compiled JSON passes `validate_procedure`, regex scan finds 0 secret literals/coords/base64, version bump triggers `fallback_to_planner=True` | Inject `"x": 500` or literal `"secret123"` into compiled procedure → `ProcedureStore.save` raises `ValueError` | `evidence/T0026/compiler_audit.json` |
| `REQ-11` | Zero secret leakage in logs/traces/procedures/errors; per-capability auth & masking | `T0004`, `T0038`, `T0050` | `tests/test_security_v2.py` (canary secrets in fields, passwords, headers, WS errors) | `pytest -q tests/test_security_v2.py` | Canary strings (`CANARY_PW_991`, `CANARY_TOK_772`) have **0 occurrences** across logs, JSONL traces, stored procedures, screenshots of protected fields, and HTTP/WS responses | Disable `redact_for_log` on one trace path → verify canary grep immediately catches leak and fails | `evidence/T0050/security_audit.json` |
| `REQ-12` | Clean archive build, wheel + editable install, `doctor` v2, Contract v3 freeze, updated `SKILL.md` | `T0044`, `T0045`, `T0046`, `T0047`, `T0049` | `tests/test_packaging_and_discovery.py`, `tests/test_contract_v3.py`, clean-archive script | `git archive HEAD \| tar -x -C /tmp/sky-clean && make -C /tmp/sky-clean/native -j4 && python3 -m venv /tmp/sky-venv && /tmp/sky-venv/bin/pip install /tmp/sky-clean && (cd /tmp && /tmp/sky-venv/bin/skydive doctor --json)` | Exit 0, `import skydive` succeeds outside repo, all v2 & v3 contract tests pass, upgrade/rollback preserves procedure store | Remove `skydive_wl` from PATH/package → verify `doctor --json` reports `mode="unavailable"` and exits 1 | `evidence/T0049/clean_install.log` |

---

## 2. Serious Failure Mode Mapping

| Failure Mode | Owning Task(s) | Exact Catching Check |
|---|---|---|
| Silent text truncation / Unicode drop / clipboard restore race | `T0003`, `T0035`, `T0041` | `tests/test_complete_command_input.py` + `tests/test_app_adapters.py` (slow-app 100 ms paste lag oracle) |
| Wrong-window / popup / same-size decoy mutation | `T0005`, `T0015`, `T0041` | `tests/test_target_and_ownership.py` + `tests/test_chaos_soak.py` (focus steal mid-batch) |
| Stuck Ctrl/Shift/Alt/button after crash, cancel, or `skydive_wl` EOF | `T0015`, `T0041` | Native watchdog test killing Python client mid-hold and asserting `skydive_wl` releases all held codes before exit |
| Permanent takeover lockout with no recovery | `T0005`, `T0042` | `tests/test_audit_fixes.py::test_mcp_resume_tool_and_batch_emits_fresh_observation_id` + `T0042` live handover |
| Competing processes / concurrent WS race | `T0012`, `T0039` | `tests/test_isolated_seat.py` + `tests/test_swarm_hub.py` (2 clients racing on same seat vs 2 separate seats) |
| Infinite agent loop / token blowup on animation | `T0028`, `T0029`, `T0041` | `tests/test_outcome_driven_agent.py` + animated spinner fixture asserting stall termination & zero spurious hash-trigger loops |
| Model hallucinates coordinates for absent UI target | `T0021`, `T0022` | 200-case negative held-out set in `tests/test_presence_and_pointing.py` (0 clicks on absent/ambiguous) |
| Stale compiled procedure clicks wrong control after app update | `T0025`, `T0026` | App version bump + label rename fixture asserting `drift_invalidated=True` and `fallback_to_planner=True` |
| Upgrade breaks existing v2 MCP clients or stored procedures | `T0045`, `T0047` | `tests/test_upgrade_migration.py` loading `a5dee90`-format procedures & v2 MCP tool payloads |

---

## 3. What Must Stay Unchanged (Non-Regression Invariants)
- Existing **163 passing unit/contract tests** (`tests/test_skydive.py`, `test_hardening.py`, `test_complete_command_input.py`, `test_truthful_status_and_batches.py`, `test_target_and_ownership.py`, `test_ax_readback_and_set_value.py`, `test_security_and_lifecycle.py`, `test_presence_and_pointing.py`, `test_outcome_driven_agent.py`, `test_procedures_and_job_suite.py`, `test_audit_fixes.py`) remain green at every task boundary.
- `native/skydive_wl.c` compiles with `-O3 -Wall -Wextra -Werror` and parallel `make -C native -j4` from a clean `git archive` with zero pre-generated headers.
- Existing MCP tool names (`skydive_snapshot`, `skydive_batch`, `skydive_windows`, `skydive_focus`, `skydive_ax`, `skydive_run_subtask`, `skydive_set_value`, `skydive_resume`, `skydive_timing`) remain backward compatible.
- `allow_launch` stays `False` by default; `SecurityPolicy` stays fail-closed; non-loopback HTTP/WS binding continues to require explicit `--allow-remote` + auth token.
- No tests or scripts may mutate the user's real desktop windows, clipboard, or browser profiles during automated CI runs (isolated headless Sway seats only).

---

## 4. Integration & Final Acceptance Chain
- **Phase 1 Gate (`T0008`)** depends on `T0001`–`T0007`.
- **Phase 2 Gate (`T0016`)** depends on `T0008`–`T0015`.
- **Phase 3 Gate (`T0024`)** depends on `T0016`–`T0023`.
- **Phase 4 Gate (`T0032`)** depends on `T0024`–`T0031`.
- **Phase 5 Gate (`T0040`)** depends on `T0032`–`T0039`.
- **Release Candidate Certification (`T0051`)** depends on `T0040`–`T0050` (certifies every requirement and chaos/soak/security/clean-install check together).
- **Day-90 Live Demo & Handoff (`T0052`)** depends on `T0051` and closes the plan only after live scorecard verification.
