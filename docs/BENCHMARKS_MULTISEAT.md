# Multi-Seat Wayland Isolation Benchmark

Reproducible, zero-account infrastructure benchmark measuring two concurrent isolated headless Sway seats via native `seatbox_wl` — zero host cursor hijacking, zero model calls, zero network access.

**Disclosure:** `kind: "infra_isolation_benchmark"`, `not_a_real_model_run: true`. This measures compositor boot, concurrent Wayland capture pacing, private clipboard isolation, secret env stripping, memory footprint, and teardown cleanliness — **not** LLM task accuracy.

## Reproduce

```bash
PYTHONPATH=. .venv/bin/python benchmarks/bench_multiseat.py \
  --seats 2 --frames 30 --json-out docs/benchmarks/multiseat_isolation.json
```

Raw output: [docs/benchmarks/multiseat_isolation.json](benchmarks/multiseat_isolation.json).

## Verified Run (2027-01-02, `pixman_headless`, `1920x1080` → `1280x720` q75 @ 60 Hz)

| Metric | `bench-0` | `bench-1` |
| --- | ---: | ---: |
| Boot time | **95.18 ms** | **77.12 ms** |
| Resident memory (`VmRSS`) | **91.39 MiB** | **91.97 MiB** |
| Concurrent capture p50 (`n=30`) | **16.01 ms** | **16.00 ms** |
| Concurrent capture p95 (`n=30`) | **16.63 ms** | **16.61 ms** |
| Concurrent capture max (`n=30`) | 16.63 ms | 16.84 ms |
| Private clipboard canary | `match` | `match` |

- **Parallel wall time (`60` frames across `2` seats):** **521.18 ms** (full 60 Hz pacing with no cross-seat stall).
- **Host secret stripping (`SEATBOX_API_KEY` canary):** `true` (absent from both seat envs).
- **Clipboard isolation (`wl-copy` / `wl-paste`):** `true`.
- **Clean teardown:** `orphans_alive: false`, `runtime_dirs_left: false`.
