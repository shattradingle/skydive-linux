# Fork Experiment F5 Decision (`T0033`): SHM Dirty-Rect vs DMA-BUF / `ext-image-copy-capture`

- **Date:** 2026-12-25 UTC
- **Decision:** **`KEEP_SHM_OPTIMIZE_TILE_CACHE_AND_SWAR`**
- **Action Taken:** Do **not** rewrite `native/skydive_wl.c` to DMA-BUF. Keep `wlr-screencopy` SHM + `CAP_DIFF` and direct `T0034` to optimize the SHM diff/encode cache & SWAR downscale pipeline + wire `FrameRingBuffer` for sub-millisecond cached reads.

## Protocol Probe Results (`probe_proto.c`)
- **Hyprland (live host, 73 globals):** `ext_image_copy_capture_v1` v1 (`supported`), `ext_output_image_capture_source_v1` v1, `zwp_linux_dmabuf_v1` v5, `zwlr_screencopy_manager_v1` v3 (`copy_with_damage=true`).
- **Headless Sway (57 globals):** `ext_image_copy_capture_v1` v1 (`supported`), `ext_output_image_capture_source_v1` v1, `zwp_linux_dmabuf_v1` v5, `zwlr_screencopy_manager_v1` v3 (`copy_with_damage=true`).
- **Negative fallback probe (`proto_neg.log`):** Simulating missing `ext_image_copy_capture_v1` cleanly logged `status="unsupported"` and selected `wlr_screencopy_shm` without error or segfault.

## 200-Frame Benchmark Results (`/dev/dri/renderD128` AMD RX 6600, `f5_bench.json`)

| Scenario (200 frames/seat) | SHM `CAP` Full (p50 / p95 / CPU%) | SHM `CAP_DIFF` (p50 / p95 / CPU%) | DMA-BUF `renderD128` (p50 / p95 / CPU%) | DMA-BUF vs SHM Full (p95 / CPU) |
|---|---|---|---|---|
| **1080p — 1 seat** | `16.10 / 17.89 ms` · `13.70%` | `16.02 / 17.53 ms` · **`4.67%`** | `16.04 / 16.60 ms` · `21.53%` | `+7.20%` p95 / **`-57.15%` CPU** |
| **1080p — 2 seats** | `16.05 / 16.81 ms` · `11.05%` | `16.04 / 17.33 ms` · **`5.13%`** | `16.04 / 17.06 ms` · `22.87%` | `-1.52%` p95 / **`-106.97%` CPU** |
| **1440p — 1 seat** | `16.12 / 16.68 ms` · `18.71%` | `16.03 / 17.06 ms` · **`5.92%`** | `16.02 / 17.08 ms` · `36.78%` | `-2.40%` p95 / **`-96.58%` CPU** |
| **1440p — 2 seats** | `16.16 / 20.70 ms` · `34.62%` | `15.94 / 19.41 ms` · **`10.73%`** | `16.08 / 19.09 ms` · `42.06%` | `+7.77%` p95 / **`-21.49%` CPU** |

## Rationale
1. **Fails F5 gate (`>=35%` p95 speedup OR `>=40%` CPU reduction):** Although DMA-BUF via `gbm_bo_create` + `wlr-screencopy` v3 worked cleanly (`200/200` frames, `0` failures in all 4 scenarios), `gbm_bo_map` (`GBM_BO_TRANSFER_READ`) + CPU TurboJPEG over PCIe on the discrete RX 6600 produced at most `+7.77%` p95 gain while **increasing CPU usage by 21%–107%** compared to SHM `CAP`, and using **3.9×–4.6× MORE CPU** than SHM `CAP_DIFF` (`4.67%–10.73%` CPU).
2. **SHM `CAP_DIFF` already wins decisively on CPU and bytes:** `enc_p50_ms` under SHM `CAP_DIFF` is `0.64–1.51 ms` with `0` bytes on static frames vs `4.72–9.78 ms` for DMA-BUF linear readback + encode.
3. **Exact `T0034` implementation scope:**
   - Optimize SHM tile/row-hash diffing & SWAR downscale + cache hit fast path in `native/skydive_wl.c` (preserving 100% wire compatibility for `PING`/`CAP`/`CAP_REGION`/`CAP_DIFF`/`OUTPUT`).
   - Wire `FrameRingBuffer` with strict `(scale, quality, generation, max_age_ms)` matching into `NativeWaylandClient` for ~0 ms hot-cache reads without serving stale frames.
   - Certify with `-Werror`, ASan 500-frame resize soak, and `bench_latency.py -n 100 --diff --json`.
