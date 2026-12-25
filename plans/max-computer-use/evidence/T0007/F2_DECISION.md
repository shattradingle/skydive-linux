# Fork Experiment F2 Decision — Browser Fast Path (CDP vs AT-SPI vs Pixels)

- **Date:** 2026-12-24
- **Verdict:** **PASS — Select Candidate A (`warm_headed_chromium_cdp` via Playwright loopback CDP)**
- **Raw Data:** [f2_bench.json](file:///home/zero/code/skydive-linux/plans/max-computer-use/evidence/T0007/f2_bench.json), [f2_neg.log](file:///home/zero/code/skydive-linux/plans/max-computer-use/evidence/T0007/f2_neg.log)

## Measured Results (20 Local Web Flows inside Private Headless Sway)

| Method | Accuracy | Latency (p50 / p95) | Image Bytes | Speedup vs Baseline | Notes |
|---|---|---|---|---|---|
| **A: Warm Headed CDP** | **20/20 (100%)** | **30.12 ms / 48.77 ms** | **0 B** | **21.0× vs Pixel+VLM**<br>**15.9× vs AT-SPI walk** | Shadow DOM, below-fold scroll (`#row_40`/`#row_50`), delayed async (`150 ms`), Unicode all native; bad port rejected in 9.3 ms; duplicate button count=2 blocked (`0` clicks). |
| **B: Chromium AT-SPI2** | 18/20 visible static | 479.42 ms / walk | 0 B | — | 161 nodes, `bounds_valid=true`, but ~480 ms per tree walk and misses dynamic/hidden modal & async nodes until re-walked. |
| **C: Pixel + VLM Floor** | Unscored off-screen/shadow | 32.16 ms I/O floor (+~600 ms/turn VLM) | **1,214,080 B** (~1.21 MB) | 1.0× | Requires full JPEG transfer + VLM think every turn; breaks on below-fold rows and dynamic modals without multi-turn loops. |

## Branch Selection & Implementation Notes for Phase 3 (`T0019` & `T0035`)
- Proceed directly with **Candidate A** (`skydive/adapters/browser_cdp.py` using loopback-only `connect_over_cdp`).
- **Key finding for `T0019`/`T0035`:** Playwright `fill()` emits DOM `input` immediately (and `change` on blur); ensure `BrowserCdpAdapter.set_value` verifies exact `input_value()` readback and optionally triggers `blur` / `change` for legacy `onchange`-only forms.
- Keep Chromium AT-SPI2 only as secondary fallback when a Chromium/Electron window has no debug port open.
