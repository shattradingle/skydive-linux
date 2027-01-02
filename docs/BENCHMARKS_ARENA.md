# Real-Time Arena Benchmarks

Results are grouped strictly by commit SHA. Do not pool scores across commits.

> **Prompt-profile note:** The certified sweeps below (`cert-61..63` on `e6e7c86` and `cert-65..67` on `7a7b82b`) ran with the 12 Arena-shaped controller triggers then inside `LIVE_SYSTEM_PROMPT`. Those triggers have since been moved into the opt-in `seatbox/prompt_profiles_arena.py` module (`SEATBOX_PROMPT_PROFILE=arena` or `prompt_profile="realtime-bench"`), leaving the default `LIVE_SYSTEM_PROMPT` general-purpose. Blind general-prompt sweeps (`cert-68-blind` on `v0.7.0` / `eefb442`, `cert-69-blind` on `2be1448`, and `cert-70-blind` on `d22ee33`) are reported in their own sections immediately below and are never pooled with the Arena-profile sweeps.

## `d22ee33` (blind general-prompt sweep `cert-70-blind`, **partial `11/13`**)

Single sweep from a clean detached checkout of **`d22ee33`** with **`SEATBOX_PROMPT_PROFILE` and `SKYDIVE_PROMPT_PROFILE` explicitly unset** (`is_arena_profile=False`, default general-purpose `LIVE_SYSTEM_PROMPT` + 8 domain-agnostic `NON_BLOCKING` real-time tools, zero Arena controller triggers), `SEATBOX_LOCAL_CLASSIFIER_URL=http://127.0.0.1:11481/v1`, and `SEATBOX_EPHEMERAL=1`.

### Run Configuration (`d22ee33` blind)

- Agent commit: `d22ee33` (clean detached checkout `cert-d22ee33`)
- Frozen Arena commit: `ea8252910bd03098c0fe0563aabea74e0f2f65fd`
- `native/seatbox_wl` SHA256: `075552a0f0393e78e33aecc8bb63daec7b5da790b6658d15c335f4eb92354d6e`
- `native/seatbox_overlay` SHA256: `e817b4758faa00e08938238c9307db4e76284415ac5dc3eea230ab498248fd44`
- Model / transport: `gemini-4-live` over `live-gemini`, `fallback_models=[]`, `use_gpu=False`, `1280x800`, `timeout=600s`, `preflight_check=True`
- Proof verifier: frozen `arena_proof.py --require-all` exited **`1`** (**`11/13` verified**, `missing: ['D2', 'E3']`, `core5=None`, `all13=None`). `D2` hit the `600 s` timeout (`603.4 s`), and `E3` hit Playwright `TargetClosedError` at `72.25 s`.

### Per-Task Scores (`cert-70-blind` vs `cert-69-blind` vs `cert-68-blind`)

| Task | `cert-70-blind` (`d22ee33`) | `cert-69-blind` (`2be1448`) | `cert-68-blind` (`eefb442`) | Notes |
| --- | ---: | ---: | ---: | --- |
| A1 | **291** | 54 | 168 | `rounds=[45,0,0,61,0,75,0,0,0,110]` (`+237` vs 69) |
| A2 | **222** | 135 | 153 | `round 1 = 700` (`+87` vs 69) |
| B1 | **731** | 466 | 131 | Turn 1 bundled `click + select_by_speech`, 11 clicks in one shot (`[998,999,999,659,0]`, `211.16 s` vs `570.31 s`) |
| B2 | 0 | 0 | 25 | `audio_trigger` stayed alive `55 s` (no longer exited in `455 ms`), but model called it late at `t=121.7 s` |
| B3 | 0 | 0 | 15 | Manual actions |
| C1 | 0 | 154 | 840 | Live-model variance |
| C2 | **619** | 583 | 424 | `rounds=[814,782,829,342,326]` (`+195` vs 68) |
| D1 | **600** | 469 | 757 | `rounds=[850,829,450,675,196]` (`+131` vs 69) |
| D2 | *timeout* | 94 | 654 | Excluded from mean (`603.4 s` timeout, `complete=False`) |
| E1 | **47** | 26 | 0 | Turn 1 bundled `click + rhythm_lanes` and stayed alive (`[98,80,0,26,31]`) |
| E2 | **394** | 320 | 25 | `rounds=[808,890,52,121,98]`; `safety_term` trace confirmed **4/4 `blocked_safety` hits were genuinely clicking `"Submit"`** |
| E3 | *failed* | 0 | 160 | Autonomously discovered `hold_and_track` (`28` events); excluded (`TargetClosedError` at `72.25 s`) |
| E4 | 0 | 0 | 0 | Manual actions |

*Matched 11-task mean (excluding `D2`, `E3`; **not** an official 13/13 Arena total):* `cert-70-blind` **`264.0`** vs `cert-69-blind` `200.6` (`+63.4`) vs `cert-68-blind` `230.7` (`+33.3`). Official `arena_proof.py --require-all` remains `all13=None` because `D2` and `E3` did not complete.

---

## `2be1448` (blind general-prompt sweep `cert-69-blind`)

Single full 13-task sweep from a clean detached checkout of **`2be1448`** with **`SEATBOX_PROMPT_PROFILE` and `SKYDIVE_PROMPT_PROFILE` explicitly unset** (`is_arena_profile=False`, default general-purpose `LIVE_SYSTEM_PROMPT` + 8 domain-agnostic `NON_BLOCKING` real-time tool schemas, zero Arena controller triggers), `SEATBOX_LOCAL_CLASSIFIER_URL=http://127.0.0.1:11481/v1`, and `SEATBOX_EPHEMERAL=1`.

### Run Configuration (`2be1448` blind)

- Agent commit: `2be144857c1bf7e0a16d9ec2385e9123caeded76`
- Frozen Arena commit: `ea8252910bd03098c0fe0563aabea74e0f2f65fd`
- `native/seatbox_wl` SHA256: `075552a0f0393e78e33aecc8bb63daec7b5da790b6658d15c335f4eb92354d6e`
- `native/seatbox_overlay` SHA256: `e817b4758faa00e08938238c9307db4e76284415ac5dc3eea230ab498248fd44`
- Model / transport: `gemini-4-live` over `live-gemini`, `fallback_models=[]`, `use_gpu=False`, `1280x800`, `timeout=600s`, `preflight_check=True`
- Proof verifier: frozen `arena_proof.py --require-all` exited `0` (`13/13` verified, `0` missing, `0` flags, `0` errors)

### Sweep Total (`2be1448` blind)

| Sweep | Prompt Profile | All-13 Mean | Core-5 Mean | Valid Tasks | Missing | Flags | Proof Exit |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| `cert-69-blind` | Default general (`unset`, 8 general RT tools) | **177** | **304** | 13 / 13 | none | none | `0` |

### Per-Task Scores (`cert-69-blind` vs `cert-68-blind`)

| Task | `cert-69-blind` | `cert-68-blind` | Delta | Real-Time Tool Discovered (`via act`) & Root Cause |
| --- | ---: | ---: | ---: | --- |
| A1 | 54 | 168 | -114 | `track_object` (`8,753 ms`, `status=ok`): ran only 1 cycle because omitted `repeat` defaulted to `1` |
| A2 | 135 | 153 | -18 | Manual clicks |
| B1 | **466** | 131 | **+335** | `select_by_speech`: first call before Start stalled `300,006 ms`; later calls scored `[333,666,333,666,333]` with `repeat=1` |
| B2 | 0 | 25 | -25 | `audio_trigger` (`455.55 ms`, `status=ok`): exited in <0.5s because omitted `repeat=1` & `sample_notes=0` |
| B3 | 0 | 15 | -15 | Manual actions |
| C1 | 154 | 840 | -686 | Single-sweep live-model variance |
| C2 | **583** | 424 | **+159** | Generic actions |
| D1 | 469 | 757 | -288 | Generic actions |
| D2 | 94 | 654 | -560 | Generic actions |
| E1 | **26** | 0 | **+26** | `rhythm_lanes` (`607 ms` / `255 ms`, `status=ok`): exited after 1 note because omitted `repeat` defaulted to `1` |
| E2 | **320** | 25 | **+295** | Generic actions despite `17` `blocked_safety` rejections (`cert-68-blind` had `7`) |
| E3 | 0 | 160 | -160 | Manual actions |
| E4 | 0 | 0 | 0 | Manual actions |

### Real Bugs Exposed by `cert-69-blind` (Fixed in `d22ee33`)

- **Autonomous discovery worked, defaults broke it:** `gemini-4-live` autonomously selected 4/13 domain-agnostic real-time tools (`track_object`, `select_by_speech`, `audio_trigger`, `rhythm_lanes`) **inside `act`**, bypassing the top-level tool schema descriptions. `_parse_steps_list()` defaulted `repeat` to `1` (and `audio_trigger.sample_notes` to `0`), causing `track_object`, `audio_trigger`, and `rhythm_lanes` to finish after 1 cycle/note (`455 ms` / `255 ms` / `607 ms`).
- **Pre-start stall in `select_by_speech`:** Calling `select_by_speech` before clicking Start waited `300,006 ms` because a static pre-start panel populated `memory.history`.
- **Safety observability gap:** `live_tool_call` logged `error="blocked_safety"` without `matched_term`/`action_type`/`source`. All four fixes landed in `d22ee33` without weakening `ActionSafetyGuard` or adding Arena-specific prompts.

---

## `eefb442` (`v0.7.0` blind general-prompt sweep `cert-68-blind`)

Single full 13-task sweep from a clean detached checkout of **`v0.7.0`** (`eefb442`) with **`SEATBOX_PROMPT_PROFILE` and `SKYDIVE_PROMPT_PROFILE` explicitly unset** (default general-purpose `LIVE_SYSTEM_PROMPT`, `2,226` chars, zero Arena controller triggers), `SEATBOX_LOCAL_CLASSIFIER_URL=http://127.0.0.1:11481/v1` (normalized cleanly by `v0.7.0`), and `SEATBOX_EPHEMERAL=1`.

### Run Configuration (`eefb442` blind)

- Agent commit: `eefb442604e4d915f0db68d068791a2fdbecdc79` (`v0.7.0`)
- Frozen Arena commit: `ea8252910bd03098c0fe0563aabea74e0f2f65fd`
- `native/seatbox_wl` SHA256: `9c92149afa9314df67eb3a0d11da3e1569aaf5b2b5647ea46ee2a713f65aaf7a`
- `native/seatbox_overlay` SHA256: `e817b4758faa00e08938238c9307db4e76284415ac5dc3eea230ab498248fd44`
- Model / transport: `gemini-4-live` over `live-gemini`, `fallback_models=[]`, `use_gpu=False`, `1280x800`, `timeout=600s`, `preflight_check=True`
- Proof verifier: frozen `arena_proof.py --require-all` exited `0` (`13/13` verified, `0` missing, `0` flags, `0` errors)
- Note: resumed once with `--resume` after `A1`/`A2` when the runner was interrupted mid-`B1`; the partial `B1` dir was archived and `B1`–`E4` re-ran cleanly under the identical manifest.

### Sweep Total (`eefb442` blind)

| Sweep | Prompt Profile | All-13 Mean | Core-5 Mean | Valid Tasks | Missing | Flags | Proof Exit |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| `cert-68-blind` | Default general (`unset`) | **257.8** | **405.6** | 13 / 13 | none | none | `0` |

### Per-Task Scores (`cert-68-blind` vs `7a7b82b` Arena-profile avg)

| Task | `cert-68-blind` | `7a7b82b` Avg (Arena profile) | Delta | Tools Used (`live_tool_call`) |
| --- | ---: | ---: | ---: | --- |
| A1 | 168 | 755.3 | -587.3 | `act` (13) |
| A2 | 153 | 797.3 | -644.3 | `act` (63), `done` (1) |
| B1 | 131 | 999.0 | -868.0 | `act` (17) |
| B2 | 25 | 953.7 | -928.7 | `act` (14) |
| B3 | 15 | 486.3 | -471.3 | `act` (52) |
| C1 | **840** | 807.3 | **+32.7** | `act` (7) |
| C2 | **424** | 328.7 | **+95.3** | `act` (46) |
| D1 | **757** | 684.0 | **+73.0** | `act` (27), `memory_set` (18) |
| D2 | 654 | 717.0 | -63.0 | `act` (40), `memory_pin_crop` (1) |
| E1 | 0 | 893.3 | -893.3 | `act` (26), `done` (1) |
| E2 | 25 | 719.3 | -694.3 | `act` (59) |
| E3 | 160 | 788.0 | -628.0 | `act` (48) |
| E4 | 0 | 787.0 | -787.0 | `act` (82), `done` (1) |

### What the Blind Run Shows

- **Zero specialized controller calls:** Under the default general prompt, the model invoked only generic tools (`act`, `memory_set`, `memory_pin_crop`, `done`) across all 13 tasks — never triggering the local 60-FPS/reactive controllers.
- **Clear two-regime split:** On the four tasks where generic click/key/memory control suffices (`C1`, `C2`, `D1`, `D2`), `cert-68-blind` scored **668.8** mean (`840`, `424`, `757`, `654`), outperforming the `7a7b82b` 3-sweep mean (`634.3`, `+34.5`). On the nine real-time tracking, rhythm, audio-cue, and closed-loop steering tasks (`A1`–`B3`, `E1`–`E4`), scores dropped to `0`–`168` (`all13=257.8`, vs `747.41` / `789.41` with the Arena-shaped controller triggers).
- **Single-sweep caveat:** `cert-68-blind` is `n=1` (not a 3-sweep mean like `cert-61..63` and `cert-65..67`).

---

## `7a7b82b` (v0.7 re-cert sweeps `cert-65..67`)

Three consecutive full 13-task sweeps from a clean detached checkout of commit **`7a7b82b`**, run with `SEATBOX_LOCAL_CLASSIFIER_URL=http://127.0.0.1:11481` (no trailing `/v1`) and `SEATBOX_EPHEMERAL=1`.

### Run Configuration (`7a7b82b`)

- Agent commit: `7a7b82b1bf561ec419d3a861a1c1000f7a8f301f`
- Frozen Arena commit: `ea8252910bd03098c0fe0563aabea74e0f2f65fd` (61 files verified unchanged)
- `native/seatbox_wl` SHA256: `9c92149afa9314df67eb3a0d11da3e1569aaf5b2b5647ea46ee2a713f65aaf7a`
- `native/seatbox_overlay` SHA256: `e817b4758faa00e08938238c9307db4e76284415ac5dc3eea230ab498248fd44`
- Model / transport: `gemini-4-live` over `live-gemini`, `fallback_models=[]`, `use_gpu=False`, `1280x800`, `timeout=600s`, `preflight_check=True`
- Proof verifier: frozen `arena_proof.py --require-all` exited `0` on all three sweeps

### Sweep Totals (`7a7b82b`)

| Sweep | All-13 Mean | Core-5 Mean | Valid Tasks | Missing | Flags | Proof Exit |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| `cert-65` | **763.1** | 603.4 | 13 / 13 | none | none | `0` |
| `cert-66` | **745.2** | 716.4 | 13 / 13 | none | none | `0` |
| `cert-67` | **733.9** | 602.8 | 13 / 13 | none | none | `0` |
| **3-sweep mean** | **747.41** | **640.87** | **39 / 39** | none | none | **3 / 3 `0`** |

Reference ceiling reported by the suite: `reference_all13=814.7`, `reference_core5=935.4`.

> **Excluded config-bug run (`cert-64`, preserved honestly):** `cert-64` on `7a7b82b` (`all13=723.4`, `core5=675.8`, `13/13` valid, `proof=0`) passed `SEATBOX_LOCAL_CLASSIFIER_URL=http://127.0.0.1:11481/v1`, which `_OpenAICompatCueClassifier` turned into `/v1/v1/chat/completions` (HTTP `404`), silently zeroing `B3` (`0`, `dsp_events=0`). Fixed in `seatbox/live_session.py` after `7a7b82b` to normalize trailing `/v1` and `/chat/completions`, and excluded from the `cert-65..67` mean.

### Per-Task Scores (`7a7b82b` vs `e6e7c86` mean)

| Task | `cert-65` | `cert-66` | `cert-67` | `7a7b82b` Avg | `e6e7c86` Avg | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 532 | 995 | 739 | 755.3 | 766.7 | -11.3 |
| A2 | 800 | 796 | 796 | 797.3 | 796.3 | +1.0 |
| B1 | 999 | 999 | 999 | 999.0 | 999.0 | 0.0 |
| B2 | 937 | 937 | 987 | 953.7 | 937.7 | +16.0 |
| B3 | 748 | 140 | 571 | 486.3 | 674.0 | -187.7 |
| C1 | 801 | 809 | 812 | 807.3 | 822.7 | -15.3 |
| C2 | 299 | 380 | 307 | 328.7 | 496.7 | -168.0 |
| D1 | 709 | 706 | 637 | 684.0 | 708.0 | -24.0 |
| D2 | 669 | 733 | 749 | 717.0 | 741.0 | -24.0 |
| E1 | 943 | 816 | 921 | 893.3 | 928.7 | -35.3 |
| E2 | 808 | 768 | 582 | 719.3 | 778.0 | -58.7 |
| E3 | 797 | 783 | 784 | 788.0 | 846.3 | -58.3 |
| E4 | 878 | 826 | 657 | 787.0 | 767.3 | +19.7 |

### Honest Delta Notes (`7a7b82b` vs `e6e7c86`)

- **`7a7b82b` (`747.41`) trailed `e6e7c86` (`789.41`) by `-42.00` points** (`core5` `-57.20`). Follow-up investigation showed neither `E3` nor `C2` is a `v0.7` code regression, though the two commits' harnesses differed (see `E3` below), so scores remain strictly separated by commit:
  - **`E3` (`788.0` vs `846.3`, `-58.3`) — harness observer cursor-leak (confirmed by A/B):** Every `E3` hot-path file has zero behavioral diff between `e6e7c86` and `7a7b82b`. `cert-45..63` ran under `run_eval.py`, whose read-only observer called `zwlr_screencopy_manager_v1_capture_output(..., overlay_cursor=1)` at 10 Hz; in headless Sway/wlroots, that permanently composites the 136-px white cursor arrow into subsequent frames even for `overlay_cursor=False` and `CAP_RAW`. `cert-64..67` ran without that observer.
    - Historical observer-ON (`cert-45,50,55,58,61,62,63`, `n=7`): `white(>180)=136` on `initial.jpg`, `L4` mean **`823.9`** (`788–871`), `Wrong field` `0–5%`, `Coverage` `75–85%`, `Exposure` `3.02–4.96 s`, `L4` `pointermove` x-jumps (`>200px`) `2–6` (`all-round` `13–21`).
    - Observer-OFF (`cert-64..67`, `n=4`): `white(>180)=0`, `L4` mean **`680.8`** (`678–686`), `Wrong field` `6–9%`, `Coverage` `66–71%`, `Exposure` `5.89–6.84 s`, `L4` `pointermove` x-jumps `7–12` (`all-round` `25–29`).
    - **A/B confirmation (`ab-e3-obs-7a7b82b`, single development run on clean `cert-7a7b82b` with 10 Hz `overlay_cursor=True` observer, `2102` frames):** reproduced `white(>180)=136` and lifted **`L4` from `680.8` to `808` (`+127.2`)**, `Wrong field` `4%`, `Coverage` `79%`, `Exposure` `4.18 s`, `L4` x-jumps `6` (`all-round` `21`); overall `E3` score was `795` (`L=[856, 831, 760, 808, 721]`, vs `782.8` observer-OFF mean and `834.1` historical observer-ON mean).
  - **`C2` (`328.7` vs `496.7`, `-168.0`) — live-model variance:** Local tool execution latency was unchanged (`med_lat` `2.80–3.05 ms` in `cert-61..63` vs `2.84–3.37 ms` in `cert-64..67`). The same `7a7b82b` binary scored **`468`** in `cert-64` (`Stale edits: 0`, `381.8 s`), inside `e6e7c86`'s `451–536` band, and prior commits showed similar live-model swings (`cert-58=230`, `cert-59=41`, `cert-60=540`). In `cert-65..67`, elapsed time ran `416–435 s` (`cert-61..63`: `303–389 s`) with `L1` (and `L5` in `cert-67`) hitting `0`.
  - **`B3` (`486.3` vs `674.0`, `-187.7`):** `cert-65` set a new high (`748`, `dsp_events=132`), while `cert-66` dipped to `140` (`tool_calls=10`, `dsp_events=54`) after the live model interrupted `watch_cue_bars` mid-run.
- Notable single-sweep highs on `7a7b82b`: **`A1=995`** (`cert-66`) and **`B3=748`** (`cert-65`).

---

## `e6e7c86` (`v0.5-certified-789` baseline, `cert-61..63`)

Three consecutive full 13-task sweeps run from clean detached checkouts of commit **`e6e7c86`** (tagged `v0.5-certified-789`).

These numbers apply only to **`e6e7c86`**.

## Run Configuration

- Agent commit: `e6e7c86f2f4aaf48b77d4c0a10daec634a3cc4d3`
- Frozen Arena commit: `ea8252910bd03098c0fe0563aabea74e0f2f65fd` (61 files verified unchanged)
- `native/skydive_wl` SHA256: `050aca6b2e22cb2138efecc70d808e2f09252e946c6f1a4a2cc54c0abd15f2cf`
- Model / transport: `gemini-4-live` over `live-gemini`, `fallback_models=[]`, `use_gpu=False`, `1280x800`, `timeout=600s`, `preflight_check=True`
- Proof verifier: `arena_proof.py --require-all` exited `0` on all three sweeps

## Sweep Totals

| Sweep | All-13 Mean | Core-5 Mean | Valid Tasks | Missing | Flags | Proof Exit |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| `cert-61` | **774.2** | 663.4 | 13 / 13 | none | none | `0` |
| `cert-62` | **799.4** | 726.2 | 13 / 13 | none | none | `0` |
| `cert-63` | **794.6** | 704.6 | 13 / 13 | none | none | `0` |
| **3-sweep mean** | **789.41** | **698.07** | **39 / 39** | none | none | **3 / 3 `0`** |

Reference ceiling reported by the suite: `reference_all13=814.7`, `reference_core5=935.4`.

## Per-Task Scores

| Task | `cert-61` | `cert-62` | `cert-63` | 3-Sweep Avg |
| --- | ---: | ---: | ---: | ---: |
| A1 | 739 | 717 | 844 | 766.7 |
| A2 | 796 | 797 | 796 | 796.3 |
| B1 | 999 | 999 | 999 | 999.0 |
| B2 | 888 | 987 | 938 | 937.7 |
| B3 | 652 | 691 | 679 | 674.0 |
| C1 | 826 | 819 | 823 | 822.7 |
| C2 | 451 | 503 | 536 | 496.7 |
| D1 | 739 | 804 | 581 | 708.0 |
| D2 | 745 | 740 | 738 | 741.0 |
| E1 | 924 | 931 | 931 | 928.7 |
| E2 | 643 | 867 | 824 | 778.0 |
| E3 | 849 | 835 | 855 | 846.3 |
| E4 | 814 | 702 | 786 | 767.3 |

Lowest per-task 3-sweep average: `C2` at **496.7**.

## Synthetic Transfer Checks (at `e6e7c86`)

Run alongside post-certification verification:

- `random_multi_object_shuffle`: `11/12` (`0.917`)
- `random_visual_deixis_with_corrections`: `11/12` (`0.917`)
- `random_transposed_polyphonic_motifs`: `8/8` (`1.0`)
- `random_pragmatic_speech_filtering`: `20/20` (`1.0`)
- `random_falling_notes_and_echo`: `8/8` (`1.0`)
- `random_countdown_cue_bars`: `8/8` (`1.0`)
- `random_velocity_lead_servoing`: `8/8` (`1.0`)

## Integrity Notes

- Arena benchmark files remained frozen at `ea8252910bd0` (61/61 verified).
- Zero forbidden task-ID, benchmark, or DOM-shortcut patterns in the `skydive/` diff.
- `run_arena_all13.py` and `arena_proof.py` matched their frozen SHA256 hashes.
