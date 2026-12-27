---
created: 2026-12-27
project: skydive-linux
type: audit
status: complete
---

# Audit: `skydive-linux` vs OpenAI Skydive (Video-Measured Teardown & Latency Math)

> **Question:** "well do research and watch some videos on openai's skydive and math out it and then lmk every difference we gotta meet."

## Verdict
`skydive-linux` already beats OpenAI Skydive on raw capture/input I/O (`6 ms` vs continuous stream + cloud RTT), semantic DOM/AT-SPI shortcuts, cost (`£0` vs `$100–500/mo` with `<3–5 h/wk` quota), and non-blocking isolated seats. The real gap is **1) no fast local actor brain + multi-action burst loop** (OpenAI hits **5–6 clicks/sec** in bursts and **~200–450 ms** reaction latency vs `skydive-linux`'s 3–5 s MCP turn loop with `:11480` offline), **2) no native click-through Wayland overlay** (separate cursor, floating status/text-steer capsule, self-masked glass annotations), and **3) no live Review-Pause safety gate or `CAP_DIFF` settle-prefetch**. Voice/mic is intentionally out of scope.

---

## Primary Video Evidence Watched Frame-by-Frame

All three videos downloaded to `/data/scratch/github-goal/skydive-research/` and inspected frame-by-frame at `0.2–2.0 FPS`:
1. **OpenAI Official — *Meet Skydive in ChatGPT*** (`https://www.youtube.com/watch?v=PTuBIC_1tmc`, 140 s)
   - `00:03`: Top-center notch orb + compact `"Listening"` capsule.
   - `00:53`: Floating translucent glass sticky-note cards rendered directly on the desktop next to Mail.app summarizing emails.
   - `01:13–01:23`: Overlays elevation chart directly on screen, captures crop, attaches to email.
2. **OpenAI Official — *Introducing Skydive*** (`https://www.youtube.com/watch?v=OA4coY6IbQ4`, 173 s)
   - `00:40`: `"Usually ChatGPT takes a screenshot, clicks, then checks what changed. With Skydive, it starts working while you're still talking."`
   - `00:52`: Glass annotation overlay — white arrow + rounded callout card (`"1. Quick Selection (W) is highlighted in the left toolbar..."`) + floating top blue text/voice input bar.
   - `01:48–01:50.5`: Real-time Flight Control drag path (~500 ms) and 2048 at **3 moves/sec (~330 ms/move)**.
3. **Every Vibe Check — *OpenAI's Skydive Is So Fast We Asked It to Slow Down*** (`https://www.youtube.com/watch?v=2YJkQ2wXHXE`, 266 s)
   - `00:03.5–00:13.0` (`2 FPS` measured): Top-center `"Talk or type"` pill + live 1-line sub-pill (`"Working"` -> `"Open latest video analytics"` -> `"Gather video analytics"`). **Separate Skydive rounded-triangle cursor** operates simultaneously while the user's real cursor stays parked on the far right (`00:08.5`, `00:12.5`).
   - `03:36.5–03:37.5` (`2 FPS` measured): Checked **5 YouTube Analytics checkboxes + opened `Interactions` accordion in 1.0 s** = **6 clicks/s (~167 ms/click)**.
   - `03:41.0–03:42.5` (`2 FPS` measured): Checked **8 checkboxes + clicked `Apply` in 1.5 s** = **6 clicks/s (~167 ms/click)** — directly matching OpenAI researcher Hanson Wang's stated **300 clicks/min (5/s)** ceiling.
   - `02:18` verbatim quote: `"it's actually kind of hard to use my computer while Skydive is working... reminds me a lot of what it's like to drive with a Tesla."`

---

## Latency & Hardware Math (Ryzen 5 5600 + RX 6600 8 GB VRAM)

### Why OpenAI hits 6 clicks/sec (It's NOT 6 cloud round-trips/sec)
A single cloud prefill + RTT takes `~150–400 ms`. Hitting 5 checkboxes in `500 ms` (`03:37.0–03:37.5`) proves **multi-action burst emission (action chunking)**: the model sees the modal once and emits a burst of `5–9` clicks executed at `~80–120 ms/click` while the stream watches for unexpected state divergence.

### RX 6600 (`224 GB/s` GDDR6, `8 GB VRAM`, `/data/zero/tools/llama-vulkan/llama-server`) Budget
- **Model:** 2B–4B Q4_K_M GUI grounding VLM (`UI-TARS-2B` / `Qwen2.5-VL-3B` / `UGround-2B` / `Qwen3-VL-4B`).
- **VRAM footprint:** ~2.0–2.8 GB weights + ~0.6 GB mmproj + ~0.4 GB KV cache = **~3.2–3.8 GB VRAM** (leaves >4 GB free on RX 6600 for Hyprland + apps).
- **Prefill (720p or `CAP_REGION` crop, ~400–650 vision tokens):** `~150–280 ms` on RX 6600 Vulkan.
- **Decode (10–25 action tokens @ ~60–70 tok/s bandwidth-bound):** `~150–350 ms` (single click coordinate `~80–140 ms`).
- **Total single local visual step:** `6 ms (skydive_wl)` + `~200 ms (prefill)` + `~100 ms (decode)` + `1 ms (click)` = **~307 ms** — inside OpenAI Skydive's **~200–450 ms** reaction window, at `£0/mo`.

### 30-Step Desktop Workflow Math (End-to-End)
- **OpenAI Skydive (OSWorld 2.1):** Dropped from `~11 min` (legacy CUA) to `~2 min` (**5.5×** end-to-end; bounded by app/page loads despite 17×–26× single-step reaction speedup).
- **`skydive-linux` today (pure MCP):** `30 steps × 4.0 s LLM round-trip + 10 s app loads` = **`~130 s`**.
- **`skydive-linux` v0.5 (Split Slow Planner + Fast Local RX 6600 Actor + CDP/AT-SPI):**
  - 4 Slow Planner micro-plans (`4 × 2.5 s = 10 s`)
  - 10 visual grounded steps on RX 6600 (`10 × 0.31 s = 3.1 s`)
  - 20 CDP / AT-SPI / burst clicks (`20 × 0.03 s = 0.6 s`)
  - App/page loads (`10 s`)
  - **Total: ~24 s** (**5.4× faster than today**, parity or faster than OpenAI Skydive on web/GTK apps, ~8× fewer cloud tokens).

---

## Ranked Gaps to Close (Impact × Cheapness, 1–5 each)

| Rank | Difference vs OpenAI Skydive | Impact | Cheapness | Score | Exact Build Fix |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | **Fast Actor Brain + Multi-Action Chunking** (`:11480` offline; MCP micromanages 1 click/turn at 3–5 s) | 5 | 4 | **20** | Wire `/data/zero/tools/llama-vulkan/llama-server` on `:11480` with a 2B–4B Q4 GUI grounder + add `skydive_run_goal` (Slow Planner emits 5–10 step chunks; tight local loop executes via CDP/AT-SPI `<15 ms`, RX 6600 crop grounder `~300 ms`, or multi-click bursts at 6–12 clicks/s; escalates only on verify failure). |
| **2** | **`CAP_DIFF` Settle-Triggered Prefetch (replaces full video stream)** | 4 | 5 | **20** | Don't build H.264 streaming (saves <5 ms). Add `wait_for_settle()` on `skydive_wl`'s 6 ms `CAP_DIFF`: wait for UI change -> wait for 2 consecutive `0 B` frames -> hand already-captured frame immediately to grounder. Eliminates blind sleeps. |
| **3** | **Native Self-Masking Wayland Overlay (`zwlr_layer_shell_v1`)** | 5 | 3 | **15** | Click-through Hyprland layer-shell overlay drawing: (a) distinct cyan/black agent cursor + trail, (b) target bounding box + label, (c) top-center floating `"Working / Step"` capsule + text-steer input + Stop button, (d) `glass_annotate` arrows/sticky cards, hidden/unrendered during `CAP` so the model never sees its own overlay. |
| **4** | **Live "Review Pause" Visual Action Guard** | 4 | 4 | **16** | Before executing click/Enter in the fast loop, inspect target AX/DOM label or `120×40` `CAP_REGION` crop OCR: if it matches destructive verbs (`Send`, `Delete`, `Pay`, `Buy`, `Post`, `Publish`, `Transfer`), flash red overlay box and hold a 3 s countdown / confirm gate. |
| **5** | **Instant `Esc×2` Override + Mid-Task Text Steering** | 4 | 4 | **16** | Hyprland hotkey (`Esc×2` / `Super+Esc`) sends immediate abort/pause to daemon (fixing Wayland's `keyboard_signal=false`), plus live text-steering box in the top-center capsule that redirects the running loop without restarting. |
| **6** | **Headless Seat Live PiP Viewer** | 3 | 4 | **12** | Optional small floating GTK window streaming the isolated headless Sway seat (`skydive_wl` 30–60 fps) in the corner of your monitor so you can watch/click-in without giving up your real mouse (beating OpenAI's live-session lock-up). |

---

## Falsification (Strongest Opposing Claim)
- **Opposing claim:** "A 2B–4B local RX 6600 model can't match OpenAI's GPT-6.1 Terra end-to-end accuracy on unfamiliar apps, so local-only Skydive will misclick and loop."
- **Why that's partly right & how the design beats it:** Pure 2B–4B end-to-end planning *does* lose to GPT-6.1 on novel multi-app reasoning. That is why **#1 uses a Split Planner + Local Grounder** (frontier model plans the 5–10 step chunk; 2B–4B local model only does coordinate grounding on `CAP_REGION` crops, where 2B–7B specialists like `UI-TARS` / `UGround` already rival frontier models) AND falls back to the planner whenever a post-action `CAP_DIFF`/AX assertion fails.
- **What would reverse this:** If on-hardware RX 6600 Vulkan prefill for a 3B Q4 VLM exceeds `~800 ms` at 720p, swap the local grounder to a lower-res crop (`640×360` + zoom crop) or a fast cloud flash vision endpoint (`~250–400 ms`) while keeping the exact same local fast-actor loop.
