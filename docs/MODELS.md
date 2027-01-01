# Seatbox Model Latency Shootout

Measured on `2027-01-01T03:49:48Z` (`warm_runs=3`, `effort=low`) via `bench_models.py` on Linux.
Only completed runs are tabulated; failing routes show their real error.

## Warm vs Cold CLI Shootout

| Provider | Model | Cold Turn (ms) | Warm p50 (ms) | Warm p95 (ms) | First Delta (ms) | Valid JSON | Valid Batch | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `opencode` | `default` | 5139 | **2628** | 4971 | **749** | 100% | 25% | `ok` |
| `codex` | `default` | 5737 | **4195** | 4220 | 2889 | 100% | 50% | `ok` |
| `agy` | `default` | — | — | — | — | — | — | `ACP agy error: Authentication required` (isolated workspace) |

Notes:
- `claude` CLI was not installed on the test host when measured.
- Valid batch counts responses emitting all 4–5 requested control steps plus `done: true` in one turn.
- `agy` requires passing existing auth environment into isolated ACP workspaces (tracked follow-up).

## Verified Local Grounder Packs (`seatbox models`)

| Profile | License | Approx Size | Files & Pinned SHA-256 Verification |
| --- | --- | ---: | --- |
| `dive-vision-0.8b` | Apache-2.0 | 620 MiB | `dive-vision-0.8b-Q4_K_M.gguf` (`534,707,392` B, `8c5473ac...`) + `dive-vision-0.8b.mmproj-Q8_0.gguf` (`115,923,136` B, `833083ec...`) — downloaded & verified via `seatbox models install dive-vision-0.8b` + `verify` (`ok: true`) |
| `qwen3vl-2b` | Apache-2.0 | 1.48 GiB | `Qwen3VL-2B-Instruct-Q4_K_M.gguf` (`089d75c5...`) + `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` (`f9a68fab...`) |

## Reproduce

```bash
python bench_models.py --providers codex,agy,opencode --effort low --warm-runs 3 --md docs/MODELS.md
seatbox models install dive-vision-0.8b
seatbox models verify dive-vision-0.8b
```
