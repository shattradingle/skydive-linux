# Real-Time Arena Benchmark (`e6e7c86`)

Three consecutive full 13-task sweeps run from clean detached checkouts of commit **`e6e7c86`** (tagged `v0.5-certified-789`).

These numbers apply only to **`e6e7c86`**. Later desktop features (`v0.6` cockpit, BYOS pool, and `v0.7` memory/provider/voice additions) have not been re-run on the Arena suite yet.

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
