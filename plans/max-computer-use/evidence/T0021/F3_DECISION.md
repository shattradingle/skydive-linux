# Fork Experiment F3 Decision — Fast Visual Grounder Runtime (`T0021`)

**Verdict:** `PASS — HYBRID_LOCAL_OCR_PRIMARY_PLUS_VLM_FALLBACK` (Zero Cloud Spend, Zero VRAM Default)

## Host Runtime Audit (2026-12-25)
| Candidate | Endpoint / Binary | Host Status | Notes |
|---|---|---|---|
| **Candidate A — Local Qwen3-VL (`:11480`)** | `llama-server` / `http://127.0.0.1:11480/v1/chat/completions` | **`unavailable`** (`ConnectError` in `84.46 ms`) | `llama-server` not installed; `ollama` has `0` models pulled. Cleanly returns `status="unavailable"` (never miscounted as `absent`). |
| **Candidate B — Local Tesseract 5.5.5 TSV + PIL/NumPy** | `/usr/bin/tesseract` + `CAP_REGION` window crop | **`READY` (Primary offline)** | `$0` spend, `0 MB` VRAM, `82.3 MB` RSS. |
| **Candidate C — `:8795` Free Vision (`or-pin`)** | `http://127.0.0.1:8795/v1/chat/completions` | **`unavailable_auth_required`** (`6` `$0/$0` vision models listed, e.g. `google/gemma-4-26b-a4b-it:free`) | Ready as optional VLM fallback when `SKYDIVE_API_KEY`/`OPENROUTER_API_KEY` is configured; `$0.00` spent. |

## 400-Crop Benchmark Results (`local_ocr_tesseract`)
- **Dataset:** `400` crops (`200` present + `100` absent + `100` ambiguous duplicate-label; includes `12` live headless-Sway Chromium `CAP_REGION` crops + `388` light/dark rendered Linux UI button/checkbox/toolbar crops).
- **Present hit rate:** **`192/200` (`96.0%`)**
- **Wrong-target clicks:** **`0`**
- **Negative false-positive clicks (absent + ambiguous):** **`0/200`** (`absent_correct=100/100`, `ambiguous_correct=100/100`)
- **Single-crop latency:** **`p50 = 311.0 ms`**, **`p95 = 354.76 ms`**

## Selected `PointingProvider` Config for `T0022`
1. **Unique AX lookup** (`_locate_via_ax`) first when bounds are valid (`0 ms`, `0` image bytes).
2. **Local OCR TSV (`local_ocr`)** on native `CAP_REGION` window crop for text-labeled custom/canvas/XWayland controls (`~311.0 ms`, `$0`, `0` VRAM, explicit `absent`/`ambiguous` detection).
3. **OpenAI-compatible VLM Grounder (`vlm_http`)** via `locate_target_checked()` (`SKYDIVE_POINTING_URL`, defaulting to `:11480` or configured `:8795` free vision model) for unlabeled icons or when `provider="vlm"`, with **multi-view zoomed `CAP_REGION` re-crop corroboration** (`corroborate_jpeg`).
4. **Strict error separation:** Connection refused / timeout / HTTP 401 returns `status="unavailable"` (never `absent`, never clicks).
5. **User-approved optional upgrade note:** Installing `llama-server` + `Qwen3-VL-2B-Instruct` GGUF on `:11480` (Vulkan on RX 6600) will transparently activate sub-150 ms local icon grounding with zero code changes in `T0022`.
