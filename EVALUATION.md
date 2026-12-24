# Skydive Linux · Evaluation and build plan

> **Status note (24 Dec 2026):** This report records the **`30fdb26` baseline**. Revisions `a5dee90+` subsequently implemented verified `set_value`, contract v2 status/batch preflight, `Atspi.Text.get_text` readback, `ObservationRegistry`, `DesktopSessionOwner`, `SecurityPolicy`, takeover resume (`skydive_resume` / `/resume`), multi-output hotplug handling in `skydive_wl.c`, `OUTPUT <name>` selection, and the regression suite in `tests/`. Treat remaining numbers below as historical baseline measurements.

20 December 2026 · Source revision `30fdb26` · Local evaluation of the Wayland engine, CLI, MCP tools, HTTP/WS service, pointing library and streaming agent.

**Keep the native engine. Build the next release around verified actions.** The engine handled 300 timed clicks across three controlled runs. The local agent reported completion on all five field-entry tasks, yet the app received the correct value once. A scripted MCP client got all five right. The highest-value engineering work is to give every caller a reliable way to identify the target, express the intended change and check the result.

For today, use Skydive for supervised, narrowly scoped desktop actions. Treat `finished` as a model claim. Check state before submitting anything consequential. I would hold unattended use on a shared desktop until the wrong-window, false-completion and takeover tests below pass.

## 1. What broke and what worked

### A real field exposed three separate failure modes

I opened a fresh GTK Zenity entry for every attempt. The goal was “Set the text field to exactly ‘…’ and confirm with Enter. Finish once the dialog closes.” I scored the bytes written by the application on a successful exit, ignoring its terminal newline. Both local model runs returned `ok=true` and `finished=true` on every row.

| Starting text | Requested | Live text streaming | Buffered text | Scripted MCP |
|---|---|---|---|---|
| Empty | `Sky42` | Exact | Exact | Exact |
| Empty | `café 東京` | `caf ` (trailing space) | Exact | Exact |
| `replace me` | `hello world` | `replace mehello world` | `replace mehello world` | Exact |
| `old` | `A+B=3` | `oldA+B=3` | `oldA+B=3` | Exact |
| `old` | `Grüße` | `oldGre` | Exact | Exact |
| **Exact matches** | | **1/5** | **3/5** | **5/5** |

The agent used local Qwen3-VL 2B, four turns maximum, AX inspection disabled and a restricted set of input commands. The second run changed `live_text_streaming` to false. Model output can vary between runs. The script had a known focused field, used Ctrl+A and a complete text command, then Enter. It isolates execution from planning. This is a diagnostic sample of one app, with no estimate of the default planner's success rate.

1. **Text delivery depends on token boundaries.** I replayed identical JSON with a mock SSE stream and real GTK input. A single complete command preserved `café 東京`. Splitting just before the closing quote and brace produced `caf `. A truncated command ending in `partial` typed those seven letters before validation. Buffering preserved the split value and left the truncated field empty. Short and 40-character ASCII controls passed both ways. In `agent.py`, deltas become `text_append`. In `executor.py` that path forces key events and skips unmapped characters. Clipboard failure can also fall through to that loop.
2. **Replacing a value is a distinct operation.** Even intact text can land beside the old value. I replayed a scripted select-all plus buffered split text through the agent parser three times on each field. All 15 values matched when the harness pressed Enter. This supports a first-class `set_value` operation. The precondition is a verified editable field. Ctrl+A in the wrong context can select an entire document.
3. **Completion has no independent check.** A scripted unsupported action followed by `finish` returned both success flags. A wait that exhausted the turn budget returned `ok=true, finished=false`. The current `ok` means the run avoided an input interruption. A closed dialog, changed frame or emitted command cannot establish the exact value.

### The readback path is within reach

I repeated the five scripted edits through the real stdio MCP process with a private AT-SPI accessibility bus and registry. A snapshot correctly identified a focused editable text node. Its value was missing after every edit. On this PyGObject binding, `ti.get_text(0, n)` resolved to `Accessible.get_text` and raised an argument-count error caught inside `AXTreeDiffer.snapshot_atspi`. **Calling `Atspi.Text.get_text(ti, 0, n)` directly returned all five exact values before Enter.** I tested that call in the harness only.

There are two more limits. The extracted nodes all had screen origin `(0, 0)` in this setup, even though the dialog was centered. The executor clicks the center of the returned bounds for an element ID. Also, the display tree truncates text and strips whitespace. Keep a separate exact local readback for eligible fields, check coordinate validity independently, and exclude protected fields before retrieving values. Importing AT-SPI in `doctor` only tests availability of the binding.

### Pointing is good at choosing between two visible options

I asked the local grounder for both buttons in six dialogs, then swapped their placement and repeated. Each case ran in both views. A hit required the correct application exit code after an actual click. For absent targets I collected proposals only.

| Input to the grounder | Correct exits | Median locate time | p95 |
|---|---:|---:|---:|
| Half-size desktop, 960×540 | 24/24 | 347 ms | 494 ms |
| Native window crop, 300×226 | 24/24 | 266 ms | 396 ms |

For **Print, Undo, Help and Export** on a Save/Cancel dialog, seven of eight calls returned coordinates. One failed parsing. None returned an explicit “absent” result. The grammar in `pointing.py` only allows a box. A parse error is also different from evidence that a target is missing. Require an explicit decision about presence and uniqueness before dispatch.

The crop is a promising optimization. The harness supplied its rectangle and remapped coordinates. Timings include the local HTTP request and parsing, exclude capture, window discovery and clicking, and can include cache or startup effects. These are repeated layouts and two-button dialogs. Dense toolbars, icons, scrolling, overlapping windows and distractors remain unscored.

### The speed worth protecting

All rows contain 100 timed samples. Times are in milliseconds. Different compositors and measurement boundaries make direct subtraction misleading.

| Path | Environment | p50 | p95 |
|---|---|---:|---:|
| In-process MCP snapshot | Live Hyprland, 1920×1080 | 8.17 | 13.11 |
| Empty batch with post-frame | Same | 12.15 | 14.84 |
| Scripted SSE turn, no inference | Same | 9.90 | 12.95 |
| Stdio MCP snapshot round trip | Headless Sway, 1920×1080, 60 Hz | 16.07 | 16.93 |
| Detect square, click, verify next frame | Headless Sway, 1280×720, 60 Hz | 16.57 | 17.50 |
| Same at 165 Hz | Headless Sway, 1280×720 | 12.43 | 13.41 |
| Tracked repeats at 165 Hz | Same, after acquisition | 6.77 | 12.89 |

The tracking run spent 1,735 ms acquiring the first target and reached the first verified click at 1,749 ms. Its repeat time excludes that cost. Detection differs between benchmark modes. Tracking and local pointing are opt-in library paths. The general agent does not automatically get those results. An avoided model call is worth investigating before another round of JPEG tuning.

## 2. Where the system can fail

### Reproduced outside the model

| Priority | Evidence | Consequence and source |
|---|---|---|
| P0 | After a live change from 1920×1080 to 1280×720, the next frame had the right dimensions. Generation stayed at 1, the old frame still passed the fence, and normalized center mapped to (960,540) instead of (640,360). | A valid-looking action can miss by hundreds of pixels. `native_client.py` caches startup dimensions. `timing.py` has a generation fence but the geometry change did not advance it. |
| P0 | After an unsupported action, MCP still wrote a test file to its in-memory VFS. HTTP TestClient returned top-level `ok=true` and executed the next wait. | A failed prerequisite can be followed by a dependent action. `mcp_server.py` and `server.py` iterate past failed result objects. |
| P0 | The window planner accepted a click without coordinates, an ID-only click and a relative move without resolving their destination against the window. | The window check cannot establish containment for every form of input. This was a planning check. No out-of-window click was attempted. |
| P1 | With the frame ring active on 1280×720, requests at scales 0.5 and 1 both returned 853×480. | `server.py` returns the ring's latest frame without matching the requested capture options. A precision crop or coordinate mapping can use the wrong image size. |
| P1 | In a simulated pointer takeover the guard rejected both the first attempt and a retry after 760 ms at the same new cursor position. | Safe stop, unclear recovery. Require explicit resumption against a new observation and synchronized cursor. |

### Release readiness

A clean `git archive` of the revision failed `make -C native` with exit 2 because `gen/wlr-screencopy-unstable-v1-protocol.c` was missing. Git ignores the generated directory. The Makefile references three generated C files but lacks rules to build them. Running `wayland-scanner` with `client-header` and `private-code` on the three committed XML files reproduced all six local outputs byte for byte. The native build then passed with `-Werror`.

A clean wheel build and a fresh editable installation both failed with exit 1. Setuptools discovered both `native` and `skydive` in the flat layout. Explicit package discovery is only half the repair. `DEFAULT_WL_BIN` also assumes the repository directory structure.

| Local test environment after restoring native inputs | Result |
|---|---|
| No desktop session | 74 passed, 5 failed, 1 skipped |
| Private 1920×1080 Sway session | 79 passed, tracking module skipped |
| Same session with OpenCV available | **85 passed**, one TestClient deprecation warning |

The checked-in CI job attempts the native build and editable install, then runs pytest without provisioning a compositor. The bench extra installs Pillow, leaving tracking optional. The live handshake test assumes 1920×1080. These are local reproductions and a workflow review. Hosted CI was not run. The green suite and the wrong field values can coexist because the suite does not assert these end-to-end outcomes.

### Risks found by inspection

These are code observations and failure scenarios to test. No unauthorized access, data exposure or accidental real-world action was observed.

| Area | Current behavior | Required change |
|---|---|---|
| Target identity | `native/skydive_wl.c` binds the first output and ignores scale and transform details. `window_control.py` plans before focus. MCP emits frame IDs but batches cannot require the frame they used. | Carry a window, output, transform and observation ID through every entry point. Recheck before a mutation. Reject unsupported configurations explicitly. |
| Human control | `input_guard.py` samples Hyprland cursor displacement against an 18 px threshold. It cannot establish keyboard inactivity or continuous control during a drag. | Show which signals exist. Yield on focus loss, takeover or cancellation, release held inputs, and require a fresh observation to resume. Restrict unattended work to isolated sessions when signals are missing. |
| Service boundaries | `cli.py` accepts a host override despite README's loopback-only claim. HTTP/WS lacks a caller or origin check. Launch and clipboard actions use the same executor. Agent endpoints can be supplied separately from environment-derived credentials. | Enforce a local default and an authenticated session for network control. Separate observe, input, clipboard, launch and image egress permissions. Bind credentials to configured endpoints. Redact commands and field values in logs. |
| Concurrent users and lifecycle | The native lock covers one IPC operation. HTTP/WS clients share executor state. Disconnect handling does not release a dedicated owner's inputs. Native reads lack deadlines. | One mutation owner per desktop, including across processes. Scope held inputs, VFS and AX state by task. Test disconnect, cancellation, hung helper and mid-frame restart. Never replay an uncertain write. |
| Agent feedback | Prior frames become text placeholders. An unrelated animation can change a frame hash. Repeated failed actions have no explicit progress budget. | Keep a compact record of checked state, attempts and remaining goals. Verify target-specific state and terminate stalled loops. |
| Observability | `timing.py` accumulates samples and totals across a reused runtime. The vision benchmark covers a narrower task than the README tables. | Emit bounded per-task timings and a reproducible fixture manifest. Separate cold, warm, model, transport, execution, waiting and verification time. |

## 3. What a major improvement should mean

**Primary measure — independently verified jobs per hour of human attention.** Divide verified completions by active minutes spent instructing, supervising, correcting and recovering, then multiply by 60. Count time spent on failures. Keep a fixed task mix and record unattended wall time separately. If measured attention is zero, report completions and the observation window directly. The current baseline is unknown. There is no evidence yet for a 1,000× multiplier.

First record a manual run, current MCP use and the current agent on identical seeded tasks. Then publish the following per workflow and across a frozen mix.

- **Correctness** — exact outcomes divided by all eligible tasks. Timeouts, refusals on valid requests and partial completions stay in the denominator.
- **Trust** — false completions per claimed success and per attempt, unintended mutations per attempt, and correct abstentions on missing, ambiguous or disallowed targets. Record model claims separately.
- **Effort and speed** — interventions per 100 attempts, human seconds per verified job, p50/p95 wall time, total elapsed time across failures per success, planner calls, image bytes and tokens per success.
- **Coverage** — how often a supported job could be verified, broken down by application, backend, display and accessibility availability. Report unsupported cases separately.

A simple illustration of why this matters is a 20-step workflow with independent actions. At 95% success per step, only 36% finish cleanly. At 99.5%, about 90% do. Real errors can be correlated. Reduce uncertain choices, check intermediate state and measure whole jobs directly.

### First product contract

Give the planner and MCP client the same high-level operation. For example, “Replace the query in this window with `café 東京`. Leave it open.” The caller supplies the intended final state. Skydive owns the mechanics.

1. **Observe** one permitted window. Return an opaque observation ID bound to session, window, active surface, output geometry, transform, capture time and accessibility revision.
2. **Resolve** one editable target. Prefer a verified application or accessibility action. Use window-local vision where needed. Return `absent`, `ambiguous` or `unsupported` when evidence is insufficient.
3. **Guard** the mutation. Recheck identity, editability, focus, human takeover and geometry immediately before input. Refuse a stale observation. A window becoming active can change its layout.
4. **Apply** the complete validated value. Skip the write when already exact. Use direct editable text where supported or a tested selection and input path. Preserve concurrent clipboard changes. A submission is a separate action.
5. **Verify** the exact untrimmed value from a fresh local read. Keep secrets and field contents out of telemetry. Return a receipt with status, predicate, observation IDs, attempts and elapsed time. With no trustworthy readback, report `unverified` and stop before submitting.
6. **Recover** once from a stale observation by reacquiring the same target and reading current state. Retry only a provably safe, idempotent operation. An uncertain submission, missing target or human interruption stops the run.

For a general task, `finish` requests verification. Reserve `verified` for an independently satisfied predicate. Expose `executed_unverified`, `blocked`, `failed`, `interrupted` and `timed_out` distinctly. A successful transport can still carry a failed task. Version the contract so existing callers can migrate without guessing the meaning of `ok`.

## 4. Delivery plan

The time boxes below are planning estimates for one engineer. Advance on passing checks. The first milestone is **replace the exact field in the intended window, verify it before Enter, and stop safely when the window changes**.

### First 48 hours · Make failures reproducible and stop silent errors

- [ ] **PR 1 — Clean install and test desktop.** Add parallel-safe scanner rules and header dependencies in `native/Makefile`. Declare the Python package in `pyproject.toml`. Choose a platform wheel with the helper or an explicit system-helper dependency and discovery path. Update `native_client.py`, `doctor.py`, README and `.github/workflows/ci.yml`. Split display-free tests from Sway integration and tracking jobs. Start a private accessibility registry for a real text fixture.
  - **Pass** on a fresh archive with no generated inputs, editable and wheel installs in separate environments, CLI from outside the checkout, MCP initialize and snapshot, full integration suite with tracking, and a clear diagnostic on a missing compositor. Test two display sizes.
- [ ] **PR 2 — Regressions first, then complete-command input.** Turn the table in section 1 into a fixture with an independent application oracle. In `agent.py`, `streaming_parser.py` and `executor.py`, buffer mutations until a complete command passes validation. Preflight character support. Return explicit failure if exact input is impossible. Preserve clipboard ownership and restore only where safe, including cancellation.
  - **Pass** every split position of the short fixtures, escaped JSON, combining characters, emoji and whitespace. Malformed or truncated commands produce zero input. Include unavailable clipboard, changed clipboard owner and cancelled paste. Maintain streaming for observations and progress.
- [ ] **PR 3 — Truthful status and fail-fast batches.** Share validation and result handling across `agent.py`, `mcp_server.py` and `server.py`. Preflight a supplied batch before execution. On runtime failure, identify the failed step, completed prefix and skipped suffix. Never describe previous side effects as rolled back.
  - **Pass** unsupported → write, timeout → finish, interruption, stale result and no-evidence completion tests through all transports. No dependent action may run. Expose the new status in CLI exit behavior and the MCP tool schema.

### Days 3–10 · Ship the first verified action

- [ ] **PR 4 — One target and one owner.** Put session ownership and observation validation in `runtime.py`, `timing.py` and `window_control.py`. Track output and transform changes in the native helper and client. Carry the observation through MCP, CLI, HTTP/WS and agent dispatch. Resolve relative, omitted and AX targets before bounds checks, or reject them. Match ring frames by age, options and generation.
  - **Pass** resize, same-size window swap, focus theft, overlay, moved window, output change, two competing clients and user takeover. Invalidate old observations. Confirm zero input in a decoy window. Mark mixed-scale or rotated outputs unsupported until mapped and tested.
- [ ] **PR 5 — Exact readback and `set_value`.** Add a scoped accessibility reader in `ax_tree.py`. Use the explicit AT-SPI text interface on this binding. Preserve spacing and length, handle protected fields without reading them, and distinguish inaccessible, empty and truncated. Separate focus and identity from positional bounds. Implement the contract above in the shared executor, expose via MCP and teach the agent when to request it.
  - **Pass** 100 seeded supported replacements across at least two applications with exact readback before submission, including already-correct text. Test delayed updates, duplicate labels, hidden controls, long strings and an unavailable accessibility bus. Unsupported cases must stop with a reason. Check application output independently so a faulty reader cannot grade itself.
- [ ] **PR 6 — Contain failures before wider use.** Enforce local service policy, scoped privileges and allowed model destinations. Add per-operation deadlines, disconnect cleanup, bounded telemetry and a clean native restart path. Release inputs on cancellation and retire stale frame IDs. Show degraded capabilities in `doctor`.
  - **Pass** policy tests with synthetic data, two-session isolation, stalled capture, cancellation mid-drag, mid-JPEG disconnect, and a fresh valid capture after restart. No stuck inputs, duplicate writes, leaked field contents in logs or unexpected outbound requests. Keep network control disabled outside trusted local use until this passes.

### Weeks 3–4 · Choose targets reliably and recover

- [ ] **PR 7 — Presence before pointing.** Add `found / absent / ambiguous` to `pointing.py` and evaluate separate presence detection against a single structured response. Prefer a unique application or AX match, then a native window crop. Require corroboration for uncertain visual matches. Use `tracking.py` only while geometry, appearance and identity remain valid. Reacquire after any mismatch.
  - **Pass** the original 48 button cases and eight missing cases. Expand to at least 200 held-out present and 200 absent or ambiguous cases. Require ≥95% correct present actions, zero wrong-target clicks and zero clicks on negative cases. Report abstentions and proposal errors separately. Compare crop and full-frame latency using the same cache conditions and include discovery time.
- [ ] **PR 8 — Outcome-driven agent.** Add `activate`, `ensure_checked` and `wait_until` with named predicates. Stop on repeated unchanged state. Replan once after a recoverable failure, then return the last checked state and the specific blocker. Keep irreversible actions outside automatic retries.
  - **Pass** delayed dialogs, disabled buttons, duplicate controls, disappearing targets, focus changes and unrelated animation. Verify a checkbox stays checked when the same request is repeated. Compare the same planner, seed and limits with and without the new actions.

### Weeks 5–6 · Make recurring jobs cheap

- [ ] **PR 9 — Reuse successful procedures.** Select the three most frequent workflows from measured use. Record parameterized targets, prerequisites and checks, without screenshots, input values or fixed coordinates. Version by application and invalidate on drift. Let the planner handle genuinely unfamiliar states. Keep a visible stop control and a concise outcome receipt.
  - **Pass** held-out layouts and app restarts. Target ≥90% independently verified completion on the frozen eligible mix, at least 50% fewer planner calls on recurring jobs, and a 3× improvement in verified jobs per human hour over the recorded baseline. Require the same safety gates. If human attention is still dominated by supervision, fix the causes of intervention before optimizing inference.

### Benchmark and rollout rules

Build the following as a headless job suite. Each fixture owns the starting state and the final assertion. Keep a separate held-out set of labels, positions, delays and app versions.

| Job | Independent check | Perturbation |
|---|---|---|
| Replace a field | Submitted bytes, plus untouched sibling field | Prefilled text, Unicode, clipboard loss |
| Choose a dialog action | App event ID or exit status | Reversed, missing, disabled or duplicate labels |
| Set a preference twice | Persisted value after reopening | Already set, delayed save, stale AX ID |
| Edit and save a scratch file | File contents and untouched decoy | Same title in another window, modal prompt |
| Find a row in a long list | Selected stable record ID | Scroll, row reorder, visual duplicates |
| Recover after interruption | App event log and released input state | Resize, takeover, cancelled drag, service restart |

Run a small deterministic suite per change, a broader seeded suite nightly and a frozen release set separately. Keep local planner and default planner scores separate. Store source revision, environment, backend, model, seed, cache state, task status, redacted evidence and stage timings. Capture synthetic fixture images on failures only. Use the same host and refresh rate for latency comparisons. Investigate a sustained p95 regression over 20% in the raw capture or click path.

Roll out first in isolated sessions, then supervised opt-in. Compare predicted outcomes with the existing path in read-only shadow mode, never by duplicating input. Any wrong-window action, unintended submission or false verified result blocks promotion. Disable the affected operation and retain diagnostics on regression. For rare errors, zero observed failures in 3,000 independent trials gives a rough 95% upper bound of 0.1%. Repeated copies of one dialog do not provide that independence.

**Defer** a native rewrite, more pixel-loop optimization, bigger model purchases and broad desktop support until the job suite identifies a bottleneck. The first decision after PR 5 is whether exact readback and focus checks generalize to a second application. If they fail there, improve the adapter and keep the unsupported cases visible.

## 5. Reproduction notes and limits

- The local CLI resolved to the checkout. `./bin/skydive doctor --json` reported full control on Hyprland with clipboard tools and AT-SPI available. OpenCV was supplied separately for tracking. The personal desktop was used for read-only latency checks. Input and model tests used synthetic windows on private headless Sway sessions.
- Run `python3 bench_latency.py -n 100` for in-process measurements. For the wire check, initialize `./bin/skydive mcp` over JSON-RPC stdio, list the seven tools and time 100 sequential default snapshots after two warmups, including JSON parsing. The separate mock turn benchmark measures intervals between scripted requests.
- Run `python3 bench_click.py -n 100 --refresh 165 --seed 17`, repeat at 60 Hz, then add `--track` at 165 Hz with the local pointing endpoint. The model server used llama.cpp Vulkan, Qwen3-VL 2B Instruct Q4_K_M, Q8_0 projector, 16–256 image tokens, one slot. Context was 2,048 for the initial pointing run and 8,192 for reversed dialogs and agent runs.
- Pointing used fresh `zenity --question` dialogs with Save/Cancel, Next/Back, Apply/Reset, Accept/Decline, Open/Close and Keep/Discard. Request both labels in both placements with `locate_target` and its default grammar. Alternate views, JPEG quality 86, cursor off. Map the returned normalized center through the known capture rectangle and check the process exit within 550 ms. Use nearest-rank p95.
- To reproduce the chunk bug, encode the text action as literal UTF-8 JSON. Feed once whole and once as two SSE deltas split immediately before the closing quote and brace. Follow each with `finish`. Run against an empty `zenity --entry`, press Enter independently and compare output. Repeat with `live_text_streaming=False`. For AX, start the private bus and registry, request full snapshots and compare the focused text node with the direct text interface before Enter.
- The custom probes were temporary evaluation harnesses. The proposed fixture suite and product changes remain unimplemented. No paid or cloud planner, real personal workflow, multi-monitor hardware, long soak, or live human takeover was benchmarked. The default agent's real-world completion rate remains open.
