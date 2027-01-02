"""Split-brain ChunkPlanner: Tier-0 1ms instant grammar -> Tier-1 FastActor multi-step chunks (live | dry_run | guide)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from .fast_actor import ActorRunResult, ActorStep, FastActor
from .instant_commands import InstantCommandRouter, describe_plan
from .planner_transport import ThinkingStallError, ThinkingStallGuard, VisionTransport, pooled_client
from .pointing import normalize_pointing_url
from .prompt_registry import PromptProfile, build_desktop_system_prompt
from .safety_guard import ActionSafetyGuard
from .streaming_parser import StepsFirstActionParser
from .timing import monotonic_ms
from .visual_memory import VisualMemoryBank, normalize_key
from .visual_stream import VisualEventStream, compose_keyframe_strip
from .warm_providers import (
    WARM_PROVIDER_ORDER,
    TurnDelta,
    WarmProviderPool,
    WarmTurnRequest,
    get_warm_provider_pool,
)

_SUPPORTED_CLI_BRAINS: tuple[str, ...] = WARM_PROVIDER_ORDER


def detect_cli_planner(preferred: str = "auto") -> tuple[str, str] | None:
    """Detect an installed authenticated local coding CLI for zero-API-key planning (DeskDive #307, OpenSky #1002)."""
    pref = str(preferred or "").strip().lower()
    if pref in ("off", "none", "false", "0"):
        return None
    order = (pref,) if pref in _SUPPORTED_CLI_BRAINS else _SUPPORTED_CLI_BRAINS
    for name in order:
        path = shutil.which(name)
        if path:
            return name, path
    return None


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ).strip()
    return ""


_PRUNED_SCREENSHOT_STUB = "[earlier screenshot omitted to preserve KV prefix cache]"
_PRUNED_AUX_IMAGE_STUB = "[earlier auxiliary images omitted to preserve KV prefix cache]"


def _strip_turn_images(
    content: list[dict[str, Any]],
    *,
    keep_first_image: bool,
    flatten_text_only: bool = False,
) -> list[dict[str, Any]] | str:
    """Strip all or auxiliary image_url parts from a user turn, emitting at most one concise text stub."""
    kept_first = False
    stripped_images = 0
    had_prev_stub = False
    out_parts: list[dict[str, Any]] = []
    stub_insert_at: int | None = None

    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            if keep_first_image and not kept_first:
                kept_first = True
                out_parts.append(part)
            else:
                stripped_images += 1
                if stub_insert_at is None:
                    stub_insert_at = len(out_parts)
        elif (
            isinstance(part, dict)
            and part.get("type") == "text"
            and part.get("text") in (_PRUNED_SCREENSHOT_STUB, _PRUNED_AUX_IMAGE_STUB)
        ):
            had_prev_stub = True
            if stub_insert_at is None:
                stub_insert_at = len(out_parts)
        else:
            out_parts.append(part)

    if stripped_images > 0 or had_prev_stub:
        stub_txt = _PRUNED_AUX_IMAGE_STUB if (keep_first_image and kept_first) else _PRUNED_SCREENSHOT_STUB
        pos = stub_insert_at if stub_insert_at is not None else 0
        out_parts.insert(pos, {"type": "text", "text": stub_txt})

    if flatten_text_only and not (keep_first_image and kept_first):
        return "\n".join(str(p.get("text") or "") for p in out_parts if isinstance(p, dict))
    return out_parts


def _compact_prefix_history(
    messages: list[dict[str, Any]],
    *,
    max_in_prefix_images: int = 2,
) -> None:
    """Compact conv_messages in-place after a turn completes so aged-out/auxiliary base64 JPEGs do not accumulate."""
    keep_primary = max(0, int(max_in_prefix_images) - 1)
    img_indices = [
        idx
        for idx, msg in enumerate(messages)
        if msg.get("role") == "user"
        and isinstance(msg.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in msg["content"])
    ]
    keep_set = set(img_indices[-keep_primary:]) if keep_primary > 0 else set()
    for idx in img_indices:
        content = messages[idx].get("content")
        if not isinstance(content, list):
            continue
        compacted = _strip_turn_images(
            content,
            keep_first_image=(idx in keep_set),
            flatten_text_only=False,
        )
        messages[idx] = {**messages[idx], "content": compacted}


def prune_prefix_messages(
    messages: list[dict[str, Any]],
    *,
    max_in_prefix_images: int = 2,
    max_prefix_turns: int = 12,
    flatten_text_only: bool = False,
) -> list[dict[str, Any]]:
    """Build outbound multi-turn messages preserving the text prefix while capping images and turns.

    - Keeps only the latest `max_in_prefix_images` screenshots (replacing older `image_url` blocks
      with a stable text stub to preserve 55-90% server KV-cache hit rates).
    - Caps total user/assistant pairs to `max_prefix_turns` by folding dropped middle turns into a
      compact memory note attached to the first turn so long sessions never hit upstream context/400 limits.
    """
    keep = max(1, int(max_in_prefix_images))
    max_turns = max(2, int(max_prefix_turns))

    # Separate optional leading system prompt from conversation turns
    sys_msgs: list[dict[str, Any]] = []
    conv = list(messages)
    if conv and conv[0].get("role") == "system":
        sys_msgs.append(conv.pop(0))

    # Enforce strict user/assistant alternation (drop dangling consecutive same-role duplicates)
    clean_conv: list[dict[str, Any]] = []
    for msg in conv:
        role = msg.get("role")
        if clean_conv and clean_conv[-1].get("role") == role:
            clean_conv[-1] = msg
        else:
            clean_conv.append(msg)

    # Fold middle turns if conversation exceeds max_prefix_turns pairs (+ current user turn)
    max_conv_msgs = max_turns * 2 + 1
    if len(clean_conv) > max_conv_msgs:
        head = clean_conv[:2]  # initial user goal + first assistant reply
        tail_len = max(3, (max_turns - 1) * 2 + 1)
        if tail_len % 2 == 0:
            tail_len += 1
        tail = clean_conv[-tail_len:]
        dropped = clean_conv[2 : len(clean_conv) - tail_len]
        # Ensure tail starts with user after head ends with assistant
        while tail and tail[0].get("role") != "user":
            dropped.append(tail.pop(0))
        notes: list[str] = []
        for dm in dropped:
            if dm.get("role") == "assistant":
                raw_txt = _extract_text_from_content(dm.get("content"))
                obj = _extract_json_object(raw_txt)
                rep = str(obj.get("reply") or "").strip() if isinstance(obj, dict) else raw_txt[:120].strip()
                if rep:
                    notes.append(rep[:140])
        if notes:
            summary_line = "[Earlier turn notes: " + " | ".join(notes[-8:]) + "]"
            first_u = dict(head[0])
            c0 = first_u.get("content")
            if isinstance(c0, list):
                first_u["content"] = list(c0) + [{"type": "text", "text": summary_line}]
            else:
                first_u["content"] = f"{c0}\n{summary_line}"
            head[0] = first_u
        clean_conv = head + tail

    combined = sys_msgs + clean_conv
    img_msg_indices: list[int] = []
    for idx, msg in enumerate(combined):
        content = msg.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            img_msg_indices.append(idx)
    keep_set = set(img_msg_indices[-keep:])
    last_user_idx = max(
        (i for i, m in enumerate(combined) if m.get("role") == "user"),
        default=-1,
    )
    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(combined):
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        if idx in keep_set and idx == last_user_idx:
            out.append(msg)
            continue
        if idx in keep_set:
            pruned_content = _strip_turn_images(
                content,
                keep_first_image=True,
                flatten_text_only=False,
            )
            out.append({**msg, "content": pruned_content})
            continue
        pruned_content = _strip_turn_images(
            content,
            keep_first_image=False,
            flatten_text_only=flatten_text_only,
        )
        out.append({**msg, "content": pruned_content})
    return out


def extract_prompt_cache_usage(data: dict[str, Any]) -> tuple[int, int]:
    """Return (prompt_tokens, cached_prompt_tokens) from OpenAI/DeepSeek/Anthropic/llama.cpp payloads."""
    usage = data.get("usage")
    prompt_toks = 0
    cached_toks = 0
    if isinstance(usage, dict):
        prompt_toks = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached_toks = int(details.get("cached_tokens") or 0)
        if cached_toks <= 0:
            cached_toks = int(
                usage.get("prompt_cache_hit_tokens")
                or usage.get("cache_read_input_tokens")
                or 0
            )
    timings = data.get("timings")
    if isinstance(timings, dict):
        cache_n = int(timings.get("cache_n") or 0)
        prompt_n = int(timings.get("prompt_n") or 0)
        if cache_n > 0 and cached_toks <= 0:
            cached_toks = cache_n
        if prompt_toks <= 0 and (cache_n + prompt_n) > 0:
            prompt_toks = cache_n + prompt_n
    return max(0, prompt_toks), max(0, cached_toks)

def draw_coordinate_grid(jpeg: bytes, *, step: int = 100) -> bytes:
    """Draw a subtle 0..1000 normalized ruler grid on outbound planner JPEGs for accurate @xy:X,Y targeting."""
    if not jpeg:
        return jpeg
    try:
        from PIL import Image, ImageDraw  # type: ignore[import-not-found]
    except ImportError:
        return jpeg
    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            rgb = im.convert("RGBA")
        w, h = rgb.size
        if w < 120 or h < 120:
            return jpeg
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        line_col = (0, 230, 255, 58)
        minor_col = (0, 230, 255, 24)
        badge_bg = (0, 0, 0, 150)
        text_col = (0, 245, 255, 230)
        if step >= 100:
            half = step // 2
            for v in range(half, 1000, step):
                x = int(round(v * (w - 1) / 1000.0))
                y = int(round(v * (h - 1) / 1000.0))
                draw.line([(x, 0), (x, h)], fill=minor_col, width=1)
                draw.line([(0, y), (w, y)], fill=minor_col, width=1)
        for v in range(step, 1000, step):
            x = int(round(v * (w - 1) / 1000.0))
            y = int(round(v * (h - 1) / 1000.0))
            draw.line([(x, 0), (x, h)], fill=line_col, width=1)
            draw.line([(0, y), (w, y)], fill=line_col, width=1)
            lbl = str(v)
            draw.rectangle([(max(0, x - 14), 1), (min(w - 1, x + 16), 14)], fill=badge_bg)
            draw.text((max(1, x - 11), 2), lbl, fill=text_col)
            draw.rectangle([(1, max(0, y - 7)), (28, min(h - 1, y + 7))], fill=badge_bg)
            draw.text((3, max(0, y - 6)), lbl, fill=text_col)
        merged = Image.alpha_composite(rgb, overlay).convert("RGB")
        buf = io.BytesIO()
        merged.save(buf, format="JPEG", quality=82)
        return buf.getvalue()
    except Exception:
        return jpeg


CHUNK_SYSTEM_PROMPT = """You are Seatbox's high-speed Linux desktop planner.
Given a user goal, the current screen image, and optional visible UI labels or live audio transcript, emit a compact JSON object with a multi-step action chunk that executes locally at 30+ actions/sec without waiting per click.

Return ONLY valid JSON:
{
  "done": false,
  "reply": "short 1-line summary or remembered facts (keep key facts here across turns!)",
  "memory_set": {"key": "fact to persist across turns"},
  "memory_delete": ["obsolete_key"],
  "memory_pin_crop": [{"key": "crop_id", "box": [100, 200, 300, 400], "note": "short visual label"}],
  "memory_recall": ["crop_id"],
  "steps": [
    {"kind": "click", "target": "Analytics"},
    {"kind": "wait_settle"},
    {"kind": "click_many", "targets": ["Views", "Likes", "Apply Filter"]},
    {"kind": "fill_many", "fields": [["Recipient", "alice@example.com"], ["Subject", "Hi"]]},
    {"kind": "fill_cells", "fields": [["@xy:320,280", "4500"], ["@xy:420,280", "120"]]},
    {"kind": "select_option", "target": "Highest level of education", "text": "Master's degree"},
    {"kind": "drag", "target": "Card A", "drag_to": "In Progress"},
    {"kind": "drag_many", "drags": [["@xy:200,750", "@xy:300,320"], ["@xy:400,750", "@xy:500,320"]]},
    {"kind": "track_object", "target": "@xy:500,560", "click_after": true, "track_timeout_ms": 9000, "settle_ms": 650},
    {"kind": "watch_and_track", "click_after": true, "repeat": 1},
    {"kind": "hotkey", "keys": "ctrl+l"},
    {"kind": "type_text", "text": "hello"},
    {"kind": "scroll", "scroll_dy": 120},
    {"kind": "annotate", "card_rect": [100, 100, 320, 90], "text": "Look here"}
  ]
}

Rules:
- Batch consecutive clicks into "click_many", consecutive text/date form inputs into "fill_many", spreadsheet/grid cell edits into "fill_cells" (types directly and presses Return without Ctrl+A sheet-wipe), and multiple drag-and-drop pairs into one "drag_many".
- For dropdown/select menus (e.g. "Choose one"), ALWAYS use {"kind": "select_option", "target": "<dropdown label>", "text": "<option text>"} (never put dropdowns inside "fill_many"). Confirm all visible fields are populated before clicking Save/Submit.
- ONLY target elements currently visible in the screenshot! If fields or buttons are below the viewport, interact with the visible ones first, then emit {"kind": "scroll", "scroll_dy": 450} with "done": false and finish the rest on the next round.
- Use short exact visible labels as printed on screen (e.g. "Total years of full-time work", NOT concatenated help-text paragraphs).
- Always emit {"kind": "wait_settle"} after clicking a tab/navigation link that changes the view.
- For unlabeled canvas objects, icons, or spreadsheet cells, pass "@xy:X,Y" (0..1000 normalized screen coordinates — read the cyan 100..900 ruler ticks when shown) as "target" or "drag_to".
- When an object is about to move/shuffle rapidly on screen and you must follow where it lands:
  - If a dynamic challenge reveals/highlights an object and then rapidly moves/shuffles identical objects across one or more rounds (e.g. shell/cup shuffle or moving-target tracking), emit {"kind": "watch_and_track", "click_after": true, "repeat": <rounds>} right after clicking Start (in the SAME chunk!) so System-1 auto-latches every reveal at 60 FPS and tracks all objects until settled without missing fast windows between LLM turns.
  - If you already see the specific target right before motion starts, you may also emit {"kind": "track_object", "target": "@xy:X,Y", "click_after": true}.
- Additional images may be attached after Image 1 (the current screen) as labeled in the turn text: a transient screen changes strip (labeled T-X.Xs, showing brief flash reveals/overlays while the previous turn ran) and/or a [Pinned Visual Memory] contact sheet (attached as Image 2, or Image 3 when a transient strip is also attached). Read every attached image carefully.
- If [NEW SPOKEN INSTRUCTION] appears in the audio transcript, prioritize acting on that new spoken instruction immediately!
- NEVER click page/app header chrome controls (like Sound on/Muted, Exit, Records, Agent Guide, Help) unless the user goal explicitly asks you to.
- Use optional "memory_set" (key-value JSON) to store important rules, constraints, route/schedule facts, source data, or explicit arithmetic steps (e.g. summing individual date spans/durations before entering totals) across turns; it stays pinned in [Pinned Working Memory] and is never pruned.
- Use optional "memory_pin_crop" (list of {"key", "box":[x1,y1,x2,y2], "note"} in 0..1000 coords) to pin visual crops from the current screen into [Pinned Visual Memory] so icons, symbols, or visual details remain visible on a labeled contact sheet across view changes; use "memory_recall": ["key1", ...] to focus the next turn's recall sheet on specific keys, and "memory_delete" to remove stale text or visual keys.
- Before clicking a final Save/Submit button on a multi-field form, inspect EVERY visible field, checkbox (checked=true/false), dropdown, and date input in the UI digest/screenshot to confirm none are accidentally blank, unchecked, or extra-checked, and double-check computed numbers (e.g. full-time vs part-time years) and optional fields that should stay blank.
- Never set "done": true in the same round as clicking Save/Submit; confirm the saved/completed state on the next screenshot before setting "done": true with "steps": [].
- Put important remembered facts from the current screen or audio in "reply" (and "memory_set") so they persist across turns. When switching tabs/views or scrolling away from source information, transcribe ALL key values you will need later verbatim into "memory_set"/"reply" so they stay in text memory after earlier screenshots are pruned.
- In GUIDE mode, emit only {"kind": "annotate", ...} or target clicks to highlight — the runtime will highlight targets without clicking.
"""


REACTION_PROMPT = """
Local real-time controls (use in the same chunk as Start for fast tasks, repeat on later rounds):
- draw_path: points:[[x,y],[x,y],...], drag_duration_ms per stroke (use 4-8 waypoints for arcs/bridges/roofs; faster and smoother than straight drag).
- draw_paths: paths:[[[x,y],...], [[x,y],...]], drag_duration_ms (batch 2-6 smooth strokes in ONE turn!).
- hold_and_track: target:"@xy:x,y", track_timeout_ms, optional release_on:"phrase1|phrase2", reacquire_label:"text", or voice_targets:["label1","label2",...] for continuous live voice-switched tracking + instant release.
- rhythm_lanes: keys:"a,s,d,f,g,h,j,k,l,;", optional black_keys:"1:w,2:e,4:t,5:y,6:u,8:o,9:p", watch_box (optional keyboard region), repeat:500, track_timeout_ms:300000 (60 FPS falling-note visual lane trigger + partner key-highlight echo playback).
- watch_cue_bars: keys:"1,2,3,4,5", watch_box:[200,120,800,320], repeat:60, track_timeout_ms:300000 (60 FPS shrinking countdown cue-bar detector + async fast semantic classification + <20ms trigger on bar completion).
- sort_topview: repeat:60, track_timeout_ms:300000 (60 FPS orthographic top-view drag/pick-and-place sorting with cached color->bin rules and live spoken reroutes).
- watch_trigger: watch_box:[left,top,right,bottom], keys:"1" or target, threshold:0.06 changed pixel fraction,
  baseline_mode:"auto"|"diff" (auto calibrates quiet background baseline when color is omitted),
  optional color:[R,G,B] to trigger on appearance, repeat, interval_ms, track_timeout_ms. For independent key lanes
  pass cues:[{"watch_box":[x1,y1,x2,y2],"keys":"a","color":[R,G,B]}]. Keep boxes tight around the cue.
- servo_target: target:"@xy:x,y" (or start_xy:[x,y]), lead_ms:80, optional watch_box:[x1,y1,x2,y2],
  trigger_color:[R,G,B], trigger_keys:"space", reacquire_label, cooldown_ms:250, repeat, track_timeout_ms.
  Tracks moving target with velocity-lead pointer aiming and fires trigger_keys on alignment cue.
- select_by_speech: remember successive image previews and choose among thumbnails using live spoken relative references. Set repeat and track_timeout_ms.
- speech_loop: keys (repeated), interval_ms, addressee (your name), stop_keys, track_timeout_ms.
  Use for repeated keypress work while listening for a direct stop command, ignoring negations, quotes and other names.
- audio_trigger: keys, sample_notes:N (learn first N tonal notes then trigger on exact pitch match; -1=auto-detect sample phrase length before silence gap; 0=each onset), transpose:bool, reset_on_pause_ms:N (relearn reference after mid-track pause or speech), on_beat:bool (align press to next beat), repeat, track_timeout_ms.
- hold_key: keys:"s", hold_ms. All boxes and points use 0..1000. Use track_timeout_ms to bound listening.
"""

LIVE_PROMPT = """Control the visible desktop in real time. Emit one terse JSON object, no markdown:
{"steps":[{"kind":"click","target":"@xy:500,650"}],"memory_set":{"fact":"value"},"done":false}.
Use the cyan 0..1000 grid (major lines every 100, faint minor lines every 50). Prefer direct "@xy:X,Y" coordinates for visible buttons/canvas elements to avoid OCR misses. Image 1 is NOW. Extra images follow the turn text labels: a numbered timeline strip (#1..#N, T-X.Xs; amber [VOICE ONSET] marks speech start) when present (Image 2), and/or a [Pinned Visual Memory] contact sheet (Image 2, or Image 3 when a timeline strip is also attached).
Batch visible inputs: click_many(targets), drag(target,drag_to), drag_many(drags:[[from,to]]), fill_cells(fields:[["@xy:x,y","val"]]), hotkey(keys — single key or chord like "ctrl+s", NEVER comma-separated!), type_text(text).
Choose the right local real-time control for fast tasks (arm it in the SAME chunk as clicking Start, and re-arm on new rounds):
- Identical objects physically shuffling/swapping -> watch_and_track(repeat:<total rounds>, follow_cursor:true, click_after:true) (NEVER for slideshows, grids, drawing, or audio).
- Remembering sequential single-image previews and selecting from a thumbnail grid by spoken time references (including corrections) -> select_by_speech(repeat:30, track_timeout_ms:300000) (ONLY for single-image slideshow + thumbnail grid tasks — NEVER for sorting/order/table tasks!).
- Side-scrolling platformer/walker where you drag from bank to bank or build bridges across open gaps -> bridge_gaps(repeat:200, track_timeout_ms:300000) (auto-detects solid banks and draws minimal-ink flat lines in real time; do NOT manually drag bridges!).
- 3D manipulation / moving-belt color sorting with a right-side orthographic 'Top view · drag' viewport and A/B/C bins -> sort_topview(repeat:60, track_timeout_ms:300000) (auto-caches rules, tracks items, listens for spoken reroutes, lowers/grasps/lifts/drops into bins in real time!).
- Drawing curves/bridges/roofs -> draw_paths(paths:[[[x,y],...],...], drag_duration_ms:220). Prefer flat low-ink bridges across open gaps from bank to bank (do not waste ink over solid ground or tall arcs); if 'Eraser on' is shown, press E once to switch back to draw mode first; if ink drops below 35%, press E to erase old behind-you strokes and press E again to draw.
- Repeated keypress while listening for an addressed direct stop command -> speech_loop(keys, interval_ms:140, addressee:"<your name>", stop_keys, repeat:10, track_timeout_ms:300000).
- Triggering on a heard melody/phrase or beat -> audio_trigger(keys, sample_notes (N or -1 auto), transpose:true, reset_on_pause_ms:1000, on_beat, repeat:60, track_timeout_ms:300000).
- Falling notes onto labeled piano/rhythm keys (+ partner highlight echo) -> rhythm_lanes(keys:"<comma-separated white/main keys>", black_keys:"<idx:key,...>", repeat:500, track_timeout_ms:300000).
- Animated events with countdown cue bars ('Ready' -> 'Play now') -> watch_cue_bars(keys:"1,2,3,4,5", repeat:60, track_timeout_ms:300000).
- Triggering on visual impacts/color cues -> watch_trigger(watch_box or cues, keys, color, baseline_mode, threshold, repeat, track_timeout_ms).
- Press-and-hold covering/following moving labeled fields with live voice target switching & release -> hold_and_track(voice_targets:["<field1>","<field2>",...], release_on:"show everything|let go", track_timeout_ms:300000).
- Velocity-lead tracking & timed firing on moving target -> servo_target(target or start_xy, lead_ms, watch_box, trigger_color, trigger_keys, reacquire_label, repeat, track_timeout_ms).
In spreadsheets: read column letters, row numbers, and the active Name Box with the cyan grid; match rows by label name (NOT position) and NEVER overwrite Row 1 column headers or Column A row labels! Data cells start at row 2, column B.
Pin facts, rules, and corrections in memory_set before they vanish. Pin visual regions across view changes with memory_pin_crop:[{"key","box":[x1,y1,x2,y2],"note"}] and focus them with memory_recall:["key"]. Use memory_delete for stale text or visual keys. Act on the latest request.
Never operate page header controls (Records, Exit, Agent Guide, Sound on) unless explicitly asked. If header already shows "Sound on", do NOT click it (clicking mutes audio). Do not keep clicking Start. Wait silently during automatic transitions/countdowns. Only return done:true at the final result with no actions.
"""


@dataclass(frozen=True)
class TierDecision:
    """Deterministic Task 4 routing decision respecting local-only £0 default and spend limits."""

    tier: Literal["local", "budget", "frontier"]
    allowed: bool
    reason: str
    estimated_cost_usd: float = 0.0
    remaining_budget_usd: float = 0.0


class TieredPlannerRouter:
    """Routes turns across `local`, `budget`, and `frontier` by uncertainty, progress, and spend cap.

    Defaults strictly to `local`-only (`max_spend_usd=0.0`, `allow_remote=False`) so zero paid
    escalation or paid retry can occur unless explicitly authorized by the user.
    """

    def __init__(
        self,
        *,
        max_spend_usd: float = 0.0,
        allow_remote: bool = False,
        budget_turn_cost_usd: float = 0.002,
        frontier_turn_cost_usd: float = 0.02,
    ) -> None:
        self.max_spend_usd = max(0.0, float(max_spend_usd))
        self.allow_remote = bool(allow_remote)
        self.budget_turn_cost_usd = max(0.0, float(budget_turn_cost_usd))
        self.frontier_turn_cost_usd = max(0.0, float(frontier_turn_cost_usd))
        self.spent_usd: float = 0.0

    @property
    def remaining_budget_usd(self) -> float:
        return round(max(0.0, self.max_spend_usd - self.spent_usd), 6)

    def record_spend(self, cost_usd: float) -> None:
        self.spent_usd = round(self.spent_usd + max(0.0, float(cost_usd)), 6)

    def select_tier(
        self,
        *,
        deterministic_ready: bool = False,
        structured_screen: bool = True,
        no_progress_rounds: int = 0,
        sparse_canvas: bool = False,
        requested_tier: Literal["auto", "local", "budget", "frontier"] = "auto",
    ) -> TierDecision:
        if deterministic_ready or requested_tier == "local":
            return TierDecision(
                tier="local",
                allowed=True,
                reason="deterministic_or_local_requested",
                estimated_cost_usd=0.0,
                remaining_budget_usd=self.remaining_budget_usd,
            )

        wants_frontier = (
            requested_tier == "frontier"
            or sparse_canvas
            or int(no_progress_rounds) >= 2
        )
        desired: Literal["local", "budget", "frontier"]
        if wants_frontier:
            desired = "frontier"
            est_cost = self.frontier_turn_cost_usd
            reason = (
                "explicit_frontier"
                if requested_tier == "frontier"
                else ("sparse_canvas" if sparse_canvas else "two_no_progress_rounds")
            )
        elif requested_tier == "budget" or structured_screen:
            desired = "budget"
            est_cost = self.budget_turn_cost_usd
            reason = "routine_structured_screen"
        else:
            desired = "local"
            est_cost = 0.0
            reason = "local_default"

        if desired == "local":
            return TierDecision(
                tier="local",
                allowed=True,
                reason=reason,
                estimated_cost_usd=0.0,
                remaining_budget_usd=self.remaining_budget_usd,
            )

        if not self.allow_remote or self.max_spend_usd <= 0.0:
            if requested_tier in ("budget", "frontier"):
                return TierDecision(
                    tier=desired,
                    allowed=False,
                    reason="remote_spend_disabled_local_only_default",
                    estimated_cost_usd=est_cost,
                    remaining_budget_usd=self.remaining_budget_usd,
                )
            return TierDecision(
                tier="local",
                allowed=True,
                reason="local_only_default_fallback",
                estimated_cost_usd=0.0,
                remaining_budget_usd=self.remaining_budget_usd,
            )

        if est_cost > self.remaining_budget_usd + 1e-9:
            return TierDecision(
                tier=desired,
                allowed=False,
                reason="spend_limit_exceeded",
                estimated_cost_usd=est_cost,
                remaining_budget_usd=self.remaining_budget_usd,
            )

        return TierDecision(
            tier=desired,
            allowed=True,
            reason=reason,
            estimated_cost_usd=est_cost,
            remaining_budget_usd=round(self.remaining_budget_usd - est_cost, 6),
        )


@dataclass
class DoResult:
    """Unified receipt from ChunkPlanner.execute() across live, dry_run, and guide modes."""

    ok: bool
    status: str  # "completed" | "dry_run" | "guided" | "blocked_safety" | "aborted" | "steered" | "user_takeover" | "unavailable" | "error"
    mode: str  # "live" | "dry_run" | "guide"
    route: str  # "instant_local" | "chunk_planner" | "cli_planner" | "none"
    reply: str = ""
    total_ms: float = 0.0
    planner_calls: int = 0
    clicks_executed: int = 0
    fast_ocr_hits: int = 0
    vlm_calls: int = 0
    kv_cache_hits: int = 0
    conversation_mode: str = "prefix_cache"
    rounds_executed: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    kv_cache_hit_rate: float = 0.0
    warm_cli_hit: bool = False
    compaction_rollover_ms: float = 0.0
    thinking_ms: float = 0.0
    first_action_ms: float = 0.0
    prompt_addenda: list[str] = field(default_factory=list)
    reflection_triggers: int = 0
    transient_strips_attached: int = 0
    working_memory: dict[str, Any] = field(default_factory=dict)
    planned_steps: list[dict[str, Any]] = field(default_factory=list)
    review_prompt: dict[str, Any] | None = None
    takeover: dict[str, Any] | None = None
    effect_warnings: list[dict[str, Any]] = field(default_factory=list)
    guide_boxes: list[list[float]] = field(default_factory=list)
    guide_arrows: list[list[float]] = field(default_factory=list)
    profile: str = "desktop"
    transport: str = "http"
    capabilities: list[str] = field(default_factory=list)
    error: str = ""


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # Scan backwards for balanced JSON dicts (handles CLI banners, hooks, or stray braces in prose)
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = len(text)
    while True:
        idx = text.rfind("{", 0, pos)
        if idx < 0:
            break
        try:
            parsed, _end = decoder.raw_decode(text, idx)
            if isinstance(parsed, dict):
                if "steps" in parsed or "done" in parsed:
                    return parsed
                candidates.append(parsed)
        except json.JSONDecodeError:
            pass
        pos = idx
    return candidates[0] if candidates else None


def _parse_steps_list(raw_steps: list[Any], default_region: tuple[int, int, int, int] | None) -> list[ActorStep]:
    def _opt_int(val: Any, default: int) -> int:
        return default if val is None else int(val)

    def _opt_float(val: Any, default: float) -> float:
        return default if val is None else float(val)

    def _opt_rgb(val: Any) -> tuple[int, int, int] | None:
        if val is None:
            return None
        if not isinstance(val, (list, tuple)) or len(val) != 3:
            raise ValueError(f"invalid RGB color: {val!r}")
        channels: list[int] = []
        for v in val:
            if isinstance(v, bool) or v is None:
                raise ValueError(f"invalid RGB channel: {val!r}")
            fv = float(v)
            if not math.isfinite(fv) or not (0.0 <= fv <= 255.0):
                raise ValueError(f"RGB channel out of range 0..255: {val!r}")
            channels.append(int(round(fv)))
        return (channels[0], channels[1], channels[2])

    out: list[ActorStep] = []
    for item in raw_steps:
        if not isinstance(item, dict):
            continue
        reg = item.get("region")
        step_reg = (
            tuple(int(v) for v in reg)
            if isinstance(reg, list) and len(reg) == 4 and all(v is not None for v in reg)
            else default_region
        )
        crect = item.get("card_rect")
        card_rect = (
            tuple(int(v) for v in crect)
            if isinstance(crect, list) and len(crect) == 4 and all(v is not None for v in crect)
            else None
        )
        raw_fields = item.get("fields") or []
        fields = [
            (str(p[0]), str(p[1]))
            for p in raw_fields
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        raw_drags = item.get("drags") or []
        drags = [
            (str(p[0]), str(p[1]))
            for p in raw_drags
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        wbox = item.get("watch_box")
        watch_box = (
            (float(wbox[0]), float(wbox[1]), float(wbox[2]), float(wbox[3]))
            if isinstance(wbox, (list, tuple)) and len(wbox) == 4 and all(v is not None for v in wbox)
            else None
        )
        sxy = item.get("start_xy")
        start_xy = (
            (float(sxy[0]), float(sxy[1]))
            if isinstance(sxy, (list, tuple)) and len(sxy) == 2 and sxy[0] is not None and sxy[1] is not None
            else None
        )
        raw_tk = item.get("trigger_keys")
        if raw_tk is None:
            trigger_keys: str | list[str] = ""
        elif isinstance(raw_tk, (list, tuple)):
            trigger_keys = [
                " " if str(k) == " " else str(k).strip()
                for k in raw_tk
                if k is not None and (str(k) == " " or str(k).strip())
            ]
        else:
            s_tk = str(raw_tk)
            trigger_keys = " " if s_tk == " " else s_tk
        raw_kind = str(item.get("kind") or item.get("action") or "click").strip()
        if raw_kind == "type":
            raw_kind = "type_text"
        elif raw_kind in ("press_key", "keypress", "key_press"):
            raw_kind = "hotkey"
        raw_keys = item.get("keys")
        if raw_keys is None:
            raw_keys = item.get("key")
        out.append(
            ActorStep(
                kind=raw_kind,
                target=str(item.get("target") or ""),
                targets=[str(t) for t in (item.get("targets") or [])],
                fields=fields,
                drags=drags,
                drag_to=str(item.get("drag_to") or ""),
                drag_steps=_opt_int(item.get("drag_steps"), 12),
                drag_duration_ms=_opt_float(item.get("drag_duration_ms"), 110.0),
                scroll_dx=_opt_float(item.get("scroll_dx"), 0.0),
                scroll_dy=_opt_float(item.get("scroll_dy"), 0.0),
                text=str(item.get("text") or ""),
                keys=raw_keys if raw_keys is not None else "",
                key_code=_opt_int(item.get("key_code"), 0),
                clear_first=bool(item.get("clear_first", True)),
                commit_enter=bool(item.get("commit_enter", False)),
                instant_paste=item.get("instant_paste"),
                region=step_reg,  # type: ignore[arg-type]
                card_rect=card_rect,  # type: ignore[arg-type]
                click_delay_ms=_opt_float(item.get("click_delay_ms"), 18.0),
                wait_after=bool(item.get("wait_after", False)),
                button=str(item.get("button") or "left"),
                click_count=_opt_int(item.get("click_count"), 1),
                zoom_refine=bool(item.get("zoom_refine", False)),
                verify_effect=item.get("verify_effect"),
                click_after=bool(item.get("click_after", True)),
                follow_cursor=bool(item.get("follow_cursor", False)),
                track_timeout_ms=_opt_float(item.get("track_timeout_ms"), 9000.0),
                settle_ms=float(item["settle_ms"]) if item.get("settle_ms") is not None else None,
                watch_box=watch_box,
                repeat=_opt_int(
                    item.get("repeat"),
                    200 if raw_kind == "bridge_gaps" else (60 if raw_kind == "sort_topview" else 1),
                ),
                idle_timeout_ms=_opt_float(item.get("idle_timeout_ms"), 8000.0),
                click_offset=tuple(int(v) for v in item["click_offset"])
                if isinstance(item.get("click_offset"), (list, tuple))
                and len(item["click_offset"]) == 2
                and all(v is not None for v in item["click_offset"])
                else (0, 0),
                points=item.get("points") or item.get("path") or [],
                paths=item.get("paths") or [],
                cues=item.get("cues") or [],
                color=_opt_rgb(item.get("color")),
                threshold=_opt_float(item.get("threshold"), 0.08),
                hold_ms=_opt_float(item.get("hold_ms"), 300.0),
                interval_ms=_opt_float(item.get("interval_ms"), 180.0),
                addressee=str(item.get("addressee") or ""),
                release_on=str(item.get("release_on") or ""),
                voice_targets=[str(v).strip() for v in (item.get("voice_targets") or []) if str(v).strip()],
                black_keys=str(item.get("black_keys") or ""),
                stop_keys=str(item.get("stop_keys") or ""),
                sample_notes=_opt_int(item.get("sample_notes"), 0),
                transpose=bool(item.get("transpose", False)),
                reset_on_pause_ms=_opt_int(item.get("reset_on_pause_ms"), 0),
                on_beat=bool(item.get("on_beat", False)),
                start_xy=start_xy,
                reacquire_label=str(item.get("reacquire_label") or ""),
                baseline_mode=str(item.get("baseline_mode") or "auto").strip().lower() or "auto",
                lead_ms=_opt_float(item.get("lead_ms"), 80.0),
                trigger_color=_opt_rgb(item.get("trigger_color")),
                trigger_keys=trigger_keys,
                tolerance=int(item["tolerance"]) if item.get("tolerance") is not None else None,
                cooldown_ms=_opt_float(item.get("cooldown_ms"), 250.0),
                min_ratio=float(item["min_ratio"]) if item.get("min_ratio") is not None else None,
            )
        )
    return out


_TURN1_STRATEGY_CHECKLIST = (
    "[Turn-1 Strategy Selection — decide BEFORE acting and pin in memory_set.strategy]:\n"
    "Inspect the goal instructions and screenshot, pick the matching reusable control mode, and "
    "if a Start button is visible, ALWAYS emit BOTH the Start click (@xy:X,Y) AND the local controller "
    "in the SAME Turn-1 steps list (NEVER click Start alone first when a real-time controller applies, or you will miss Round 1!):\n"
    "- Moving/shuffling identical objects after a brief reveal -> watch_and_track "
    "(click_after:true, follow_cursor:true, repeat:<total rounds>).\n"
    "- Sequential single-image previews + spoken relative time reference ('previous', 'two before', corrections) "
    "to pick from a later thumbnail grid (NEVER for parcel/order/sorting tasks) -> select_by_speech (repeat:30, track_timeout_ms:300000).\n"
    "- Sample melody/notes followed by matching motifs (possibly transposed or mid-track change) -> "
    "audio_trigger (keys:'space', sample_notes:-1, transpose:true, reset_on_pause_ms:1000, repeat:60, track_timeout_ms:300000).\n"
    "- Repeated keypress while listening for an addressed direct stop command (ignoring quotes/negations/other names) -> "
    "speech_loop (keys:'enter', interval_ms:140, addressee:'<your name>', stop_keys:'space', repeat:10, track_timeout_ms:300000).\n"
    "- Press-and-hold covering/following moving labeled fields with live voice target switching & release -> "
    "hold_and_track(voice_targets:['<field1>','<field2>',...], release_on:'show everything|let go', track_timeout_ms:300000).\n"
    "- Falling notes onto labeled piano/rhythm keys (+ partner highlight echo) -> "
    "rhythm_lanes(keys:'<comma-separated white/main keys>', black_keys:'<idx:key,...>', repeat:500, track_timeout_ms:300000).\n"
    "- Animated events with shrinking countdown cue bars ('Ready' -> 'Play now') -> "
    "watch_cue_bars(keys:'1,2,3,4,5', repeat:60, track_timeout_ms:300000).\n"
    "- Side-scrolling platformer/walker where you drag from bank to bank or build bridges across open gaps -> "
    "bridge_gaps(repeat:200, track_timeout_ms:300000) (bundle with Start click; do NOT manually drag bridges!).\n"
    "- 3D manipulation / moving-belt color sorting with a right-side orthographic 'Top view · drag' viewport and A/B/C bins -> "
    "sort_topview(repeat:60, track_timeout_ms:300000) (bundle with Start click!).\n"
    "- Freehand drawing non-gap curves/shields -> click Start, then emit ALL needed strokes in one draw_paths(paths:[[[x,y],...],...], drag_duration_ms:220).\n"
    "- Velocity-lead firing/clicking on a single fast 2D target (NOT 3D robot/conveyor/drag-sorting tasks) -> click Start, then servo_target.\n"
    "- Multi-step UI editing, sorting, scheduling, memory Q&A, or spreadsheets -> interactive chunks using "
    "click_many, drag_many, fill_cells, hotkey, memory_set, and memory_pin_crop. "
    "For spreadsheets: NEVER overwrite header row 1; aim strictly at row 2+ cell centers, match rows by label name (NOT position), and check the active Name Box.\n"
    "Every step object MUST use key 'kind' (e.g. {\"kind\":\"click\",\"target\":\"@xy:500,650\"})."
)


class ChunkPlanner:
    """Combines 1ms InstantCommandRouter + Split-Brain LLM chunk planning + FastActor execution.

    Modes:
    - `live`: executes inputs through `FastActor` + `ActionSafetyGuard` + Glass HUD overlay.
    - `dry_run`: resolves and highlights target boxes on the Glass HUD overlay, posts ZERO OS inputs.
    - `guide`: highlights targets and draws Glass HUD explanation cards, refuses ALL OS mutations.
    """

    def __init__(
        self,
        client: Any,
        *,
        overlay: Any = None,
        safety: ActionSafetyGuard | None = None,
        planner_url: str | None = None,
        planner_api_key: str | None = None,
        planner_model: str | None = None,
        planner_cli: str | None = None,
        pointing_url: str | None = None,
        pointing_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        use_fast_ocr: bool = True,
        takeover_policy: str = "mouse_and_keyboard",
        verify_effects: bool = False,
        privacy_masking: bool = True,
        conversation_mode: str = "prefix_cache",
        max_in_prefix_images: int = 2,
        max_prefix_turns: int = 12,
        smart_reflect: bool = True,
        context_digest_fn: Any = None,
        audio_context_fn: Any = None,
        coordinate_grid: bool | str = "auto",
        enable_visual_stream: bool = False,
        guard_session_chrome: bool = True,
        realtime: bool = False,
        stream_http: bool = False,
        request_timeout_s: float | None = None,
        trace_fn: Any = None,
        audio_source: Any = None,
        reasoning_effort: str | None = None,
        json_mode: bool | None = None,
        planner_fallback_models: tuple[str, ...] | list[str] = (),
        visual_memory_max_items: int = 12,
        profile: Literal["desktop", "realtime"] | None = None,
        prompt_profile: PromptProfile | Literal["legacy"] = "auto",
        capabilities: tuple[str, ...] | list[str] | None = None,
        warm_cli: bool | None = None,
        cli_isolation: bool = True,
        codex_fast: bool | None = None,
        warm_pool: WarmProviderPool | None = None,
        thought_speculator: Any = None,
        app_memory: Any | None = None,
        session_store: Any | None = None,
        session_id: str = "",
        profile_store: Any | None = None,
        profile_name: str = "",
        ephemeral: bool = False,
    ) -> None:
        self.client = client
        self.overlay = overlay
        self.safety = safety or ActionSafetyGuard(review_mode="block")
        self.planner_url = planner_url or os.environ.get("SEATBOX_API_BASE") or os.environ.get("OPENAI_API_BASE") or ""
        self.planner_api_key = (planner_api_key if planner_api_key is not None else
                                os.environ.get("SEATBOX_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
        self.planner_model = planner_model or os.environ.get("SEATBOX_MODEL") or ""
        self.planner_fallback_models: tuple[str, ...] = tuple(
            str(m).strip() for m in (planner_fallback_models or ()) if str(m).strip()
        )
        self.planner_cli = planner_cli if planner_cli is not None else os.environ.get("SEATBOX_PLANNER_CLI", "off")
        self.prompt_profile: str = str(prompt_profile or "auto")
        if profile in ("desktop", "realtime"):
            self.profile: Literal["desktop", "realtime"] = profile
        elif realtime or self.prompt_profile == "realtime-bench":
            self.profile = "realtime"
        else:
            self.profile = "desktop"
        if capabilities is not None:
            self.capabilities: tuple[str, ...] = tuple(str(c).strip() for c in capabilities if str(c).strip())
        elif self.profile == "realtime":
            self.capabilities = ("screen", "audio", "input")
        else:
            self.capabilities = ("screen", "input", "ax", "cdp")
        self.transport_kind: str = "cli" if str(self.planner_cli).strip().lower() not in ("", "off", "none", "false", "0") else "http"
        self.warm_cli: bool = (
            bool(warm_cli)
            if warm_cli is not None
            else os.environ.get("SEATBOX_WARM_CLI", "1").strip() not in ("0", "false", "no", "off")
        )
        self.cli_isolation: bool = bool(cli_isolation)
        self.codex_fast: bool = (
            bool(codex_fast)
            if codex_fast is not None
            else os.environ.get("SEATBOX_CODEX_FAST", "").strip() in ("1", "true", "yes")
        )
        self._warm_pool: WarmProviderPool | None = warm_pool
        self.thought_speculator = thought_speculator
        self.ephemeral: bool = bool(ephemeral) or os.environ.get("SEATBOX_EPHEMERAL", "").strip() in ("1", "true", "yes")
        self.app_memory = None if self.ephemeral else app_memory
        self.session_store = None if self.ephemeral else session_store
        self.session_id: str = str(session_id or "").strip()
        self.profile_store = profile_store
        self.profile_name: str = str(profile_name or "").strip()
        self._last_warm_meta: dict[str, Any] = {}
        self.pointing_url = pointing_url
        self.pointing_model = pointing_model
        self._http_client = http_client
        self._session: httpx.AsyncClient | None = None
        self.realtime = realtime
        self.reasoning_effort = ("adaptive" if realtime else None) if reasoning_effort is None else reasoning_effort
        self.json_mode = bool(realtime) if json_mode is None else bool(json_mode)
        self._supports_reasoning_effort = True
        self._supports_json_mode = True
        self._model_cooldowns: dict[str, float] = {}
        self.transport = VisionTransport(stream=stream_http, timeout_s=request_timeout_s or (7.5 if realtime else 60))
        self.trace_fn = trace_fn
        self.audio_source = audio_source
        self._cancel = asyncio.Event()
        self._use_fast_ocr = use_fast_ocr
        self.conversation_mode = conversation_mode if conversation_mode in ("prefix_cache", "single_turn") else "prefix_cache"
        self.max_in_prefix_images = max(1, int(max_in_prefix_images))
        self.max_prefix_turns = max(2, int(max_prefix_turns))
        self.smart_reflect = bool(smart_reflect)
        self.context_digest_fn = context_digest_fn
        self.audio_context_fn = audio_context_fn or getattr(audio_source, "recent_transcript", None)
        self.coordinate_grid = coordinate_grid
        self.enable_visual_stream = bool(enable_visual_stream)
        self.guard_session_chrome = bool(guard_session_chrome)
        self._visual_stream: VisualEventStream | None = None
        self.working_memory: dict[str, Any] = {}
        self.visual_memory: VisualMemoryBank = VisualMemoryBank(max_items=visual_memory_max_items)
        self._pending_visual_recall: list[str] | None = None
        self._last_delivered_recall_keys: tuple[str, ...] = ()
        self._last_ungridded_jpeg: bytes = b""
        self._memory_goal: str = ""
        self._seen_audio_lines: set[str] = set()
        self.last_telemetry: dict[str, Any] = {}
        self.instant = InstantCommandRouter()
        self.actor = FastActor(
            client,
            overlay=overlay,
            safety=self.safety,
            pointing_url=pointing_url,
            pointing_model=pointing_model,
            http_client=http_client,
            use_fast_ocr=use_fast_ocr,
            takeover_policy=takeover_policy,
            verify_effects=verify_effects,
            privacy_masking=privacy_masking,
            guard_session_chrome=guard_session_chrome,
            audio_source=audio_source,
            classifier_fn=self._quick_classify_image,
        )

    def _resolve_system_prompt(self, *, goal: str, mode: str, digest: str) -> tuple[str, list[str]]:
        if self.prompt_profile == "legacy":
            return (LIVE_PROMPT if self.realtime else CHUNK_SYSTEM_PROMPT) + REACTION_PROMPT, ["legacy"]
        if (self.realtime or self.profile == "realtime") and self.prompt_profile == "auto":
            return LIVE_PROMPT + REACTION_PROMPT, ["realtime_live"]
        win_title = ""
        hypr = getattr(self.client, "hypr", None)
        if hypr is not None and getattr(hypr, "available", False):
            with contextlib.suppress(Exception):
                aw = hypr.active_window()
                if isinstance(aw, dict):
                    win_title = f"{aw.get('class', '')} {aw.get('title', '')}".strip()
        if self.prompt_profile == "realtime-bench":
            eff_profile: PromptProfile = "realtime-bench"
        elif self.profile == "desktop":
            eff_profile = "desktop"
        else:
            eff_profile = "auto"
        return build_desktop_system_prompt(
            goal=goal,
            window_title=win_title,
            digest=digest,
            mode=mode,
            profile=eff_profile,
            realtime=(self.profile == "realtime" and self.realtime),
        )

    async def _handle_thought_speculation(self, chunk: str, digest: str) -> None:
        spec = self.thought_speculator
        if spec is None or not chunk:
            return
        hints = spec.push_thought(chunk, digest=digest)
        for h in hints:
            if getattr(h, "kind", "") == "pre_glide" and self.overlay is not None:
                with contextlib.suppress(Exception):
                    await self.overlay.cursor(float(h.x), float(h.y))

    async def aclose(self) -> None:
        if self._warm_pool is not None:
            await self._warm_pool.close_all()
        if self._session is not None:
            await self._session.aclose()
            self._session = None

    async def _quick_classify_image(self, jpeg_bytes: bytes, prompt: str) -> dict[str, Any] | None:
        """Fast single-frame semantic JSON classification for async reactive cue controllers."""
        endpoint = normalize_pointing_url(self.planner_url) if self.planner_url else ""
        if not endpoint or not jpeg_bytes:
            return None
        http = self._session or self._http_client
        if http is None:
            return None
        now_t = time.monotonic()
        model_chain = [self.planner_model or "qwen3-vl:2b-instruct"] + [
            m for m in self.planner_fallback_models if m != self.planner_model
        ]
        ready = [m for m in model_chain if self._model_cooldowns.get(m, 0.0) <= now_t]
        ordered = ready if ready else model_chain
        img_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.planner_api_key:
            headers["Authorization"] = f"Bearer {self.planner_api_key}"
        for attempt_i, m in enumerate(ordered[:4]):
            payload: dict[str, Any] = {
                "model": m,
                "temperature": 0.0,
                "max_tokens": 128,
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            }
            try:
                resp, data = await asyncio.wait_for(
                    self.transport.send(http, endpoint, headers, payload),
                    timeout=3.0,
                )
                if resp.status_code == 429:
                    self._model_cooldowns[m] = time.monotonic() + 12.0
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    self._model_cooldowns[m] = time.monotonic() + 8.0
                    if attempt_i < 2:
                        await asyncio.sleep(0.08)
                    continue
                if resp.is_error:
                    continue
                raw = _extract_text_from_content(data["choices"][0]["message"]["content"])
                return _extract_json_object(raw)
            except Exception:
                continue
        return None

    async def __aenter__(self) -> ChunkPlanner:
        """Keep a shared connection pool warm across execute calls and actor chunks."""
        if self._session is not None:
            raise RuntimeError("Planner session already open")
        self._session = self._http_client or pooled_client()
        self.actor._http_client = self._session
        # Pre-warm TLS connection to planner origin so Turn 1 never pays a cold handshake stall
        if self.planner_url and self._http_client is None:
            try:
                from urllib.parse import urlsplit

                parts = urlsplit(str(self.planner_url))
                if parts.scheme in ("http", "https") and parts.netloc:
                    await asyncio.wait_for(self._session.head(f"{parts.scheme}://{parts.netloc}/"), timeout=1.5)
            except Exception:
                pass
        return self

    async def __aexit__(self, *exc: object) -> None:
        session, self._session = self._session, None
        self.actor._http_client = self._http_client
        if session is not None and session is not self._http_client:
            await session.aclose()

    def _trace(self, event: str, **values: Any) -> None:
        if self.trace_fn is not None:
            self.trace_fn({"event": event, "at_ms": round(monotonic_ms(), 2), **values})

    def reset_memory(self) -> None:
        """Clear pinned structured working memory and pinned visual episodic memory."""
        self.working_memory.clear()
        self.visual_memory.clear()
        self._pending_visual_recall = None
        self._last_delivered_recall_keys = ()
        self._last_ungridded_jpeg = b""
        self._memory_goal = ""
        self._seen_audio_lines.clear()

    def _apply_memory_updates(
        self,
        plan_obj: dict[str, Any],
        *,
        source_jpeg: bytes | None = None,
    ) -> None:
        """Apply optional memory_set / memory_delete / memory_pin_crop / memory_recall updates."""
        mem_del = plan_obj.get("memory_delete")
        if isinstance(mem_del, list):
            for k in mem_del:
                if isinstance(k, bool) or k is None or isinstance(k, (dict, list)):
                    continue
                ks = normalize_key(k if isinstance(k, str) else str(k))
                if ks:
                    self.working_memory.pop(ks, None)
                    self.visual_memory.delete(ks)
        mem_unpin = plan_obj.get("memory_unpin")
        if isinstance(mem_unpin, list):
            for k in mem_unpin:
                ks = normalize_key(k)
                if ks:
                    self.visual_memory.delete(ks)
        mem_set = plan_obj.get("memory_set")
        if isinstance(mem_set, dict):
            for k, v in mem_set.items():
                ks = normalize_key(k if isinstance(k, str) else str(k))
                if not ks:
                    continue
                if v is None:
                    self.working_memory.pop(ks, None)
                elif isinstance(v, (str, int, float, bool)):
                    self.working_memory[ks] = v if not isinstance(v, str) else v[:240]
                else:
                    self.working_memory[ks] = json.dumps(v, ensure_ascii=False)[:240]
            while len(self.working_memory) > 24:
                oldest = next(iter(self.working_memory))
                self.working_memory.pop(oldest, None)

        crop_src = self._last_ungridded_jpeg if source_jpeg is None else source_jpeg
        pin_crops = plan_obj.get("memory_pin_crop")
        if isinstance(pin_crops, list) and crop_src:
            for entry in pin_crops:
                if not isinstance(entry, dict):
                    continue
                ks = normalize_key(entry.get("key"))
                if not ks:
                    continue
                box = entry.get("box")
                note = entry.get("note", "")
                note_s = note if isinstance(note, str) else ("" if note is None else str(note))
                self.visual_memory.pin_crop(ks, crop_src, box, note=note_s)

        raw_recall = plan_obj.get("memory_recall")
        if isinstance(raw_recall, list) and self.visual_memory.max_items > 0:
            recall_cap = max(12, self.visual_memory.max_items)
            req_keys: list[str] = []
            seen_recall: set[str] = set()
            for k in raw_recall:
                nk = normalize_key(k)
                if nk and nk not in seen_recall:
                    seen_recall.add(nk)
                    req_keys.append(nk)
                    if len(req_keys) >= recall_cap:
                        break
            self._pending_visual_recall = req_keys or None
        else:
            self._pending_visual_recall = None

    def _has_fresh_pending_visual_recall(self) -> bool:
        """True only when pending recall resolves to pinned items different from the previous turn's sheet."""
        if not self._pending_visual_recall or not self.visual_memory:
            return False
        resolved = tuple(it.key for it in self.visual_memory.select_items(self._pending_visual_recall))
        return bool(resolved) and resolved != self._last_delivered_recall_keys

    def _format_working_memory(self) -> str:
        if not self.working_memory:
            return ""
        return "[Pinned Working Memory]:\n" + json.dumps(self.working_memory, ensure_ascii=False)

    def _prepare_visual_memory_payload(self) -> tuple[bytes, str]:
        """Return (recall_sheet_jpeg, description_lines) for active/requested pinned visual crops."""
        if not self.visual_memory:
            self._last_delivered_recall_keys = ()
            return b"", ""
        recall_keys = self._pending_visual_recall
        selected = self.visual_memory.select_items(recall_keys)
        sheet_jpeg = self.visual_memory.compose_recall_sheet(keys=recall_keys)
        self._last_delivered_recall_keys = tuple(it.key for it in selected) if sheet_jpeg else ()
        all_desc = self.visual_memory.describe_items()
        if recall_keys:
            matched_keys = [it.key for it in selected]
            if matched_keys:
                header = f"Showing recalled crops: {', '.join(matched_keys)}"
            else:
                header = f"Requested recall keys not found ({', '.join(recall_keys)}); available crops:"
            return sheet_jpeg, f"{header}\n{all_desc}"
        return sheet_jpeg, all_desc

    def _recent_speech_onsets(self) -> list[tuple[float, float, str]]:
        """Return recent (perf_mono_ms, age_s, text) tuples from audio_source for audio-visual alignment."""
        src = self.audio_source
        if src is None or not hasattr(src, "speech_since"):
            return []
        try:
            events = [e for e in src.speech_since(0) if not getattr(e, "partial", False)]
        except Exception:
            return []
        if not events:
            return []
        now_mono = time.monotonic()
        now_perf_ms = monotonic_ms()
        out: list[tuple[float, float, str]] = []
        for ev in events[-8:]:
            age_s = max(0.0, now_mono - float(ev.onset))
            if age_s <= 20.0:
                out.append((now_perf_ms - age_s * 1000.0, age_s, str(ev.text)))
        return out

    def _pop_transient_strip(
        self,
        current_jpeg: bytes,
        *,
        speech_onsets: list[tuple[float, float, str]] | None = None,
    ) -> tuple[bytes, list[tuple[int, float, str]]]:
        vs = self._visual_stream
        if vs is None:
            return b"", []
        pinned = [ts for ts, _age, _txt in (speech_onsets or [])]
        max_f = 6 if self.realtime else 3
        transient = vs.pop_transient_keyframes(
            current_jpeg,
            max_frames=max_f,
            pinned_mono_ms=pinned or None,
        )
        vs.note_reference_frame(current_jpeg)
        if not transient:
            return b"", []
        now_ms = monotonic_ms()
        strip = compose_keyframe_strip(transient, now_mono_ms=now_ms, max_frames=max_f, tile_width=440)
        meta = [
            (idx + 1, max(0.0, (now_ms - kf.mono_ms) / 1000.0), kf.tag)
            for idx, kf in enumerate(transient)
        ]
        return strip, meta

    def steer(self, message: str) -> None:
        self.actor.steer(message)

    def abort(self) -> None:
        self._cancel.set()
        self.actor.abort()

    async def _preview_steps_without_acting(
        self,
        steps: list[ActorStep],
        *,
        mode: str,
        reply: str,
        region: tuple[int, int, int, int] | None,
        http: httpx.AsyncClient,
        hover_clear_timeout_s: float = 0.0,
    ) -> tuple[int, int, int, list[list[float]], list[list[float]]]:
        """Locate targets and draw Glass HUD highlights/arrows/cards with ZERO mouse/keyboard mutations."""
        targets: list[str] = []
        for st in steps:
            if st.kind in ("click", "select_option", "track_object") and st.target and st.target.strip().lower() not in ("@auto", "auto"):
                targets.append(st.target)
            elif st.kind == "click_many":
                targets.extend(st.targets)
            elif st.kind in ("fill_many", "fill_cells"):
                targets.extend(lbl for lbl, _ in st.fields)
            elif st.kind == "drag":
                if st.target:
                    targets.append(st.target)
                if st.drag_to:
                    targets.append(st.drag_to)
            elif st.kind == "drag_many":
                for src_lbl, dst_lbl in st.drags:
                    targets.extend([src_lbl, dst_lbl])
            elif st.kind == "annotate" and self.overlay is not None and st.card_rect is not None:
                await self.overlay.card(*st.card_rect, st.text)

        ocr_hits = 0
        vlm_calls = 0
        kv_hits = 0
        drawn_boxes: list[list[float]] = []
        drawn_arrows: list[list[float]] = []
        if targets:
            jpeg = await self.actor._capture_masked(region=region)
            res_list, ocr_hits, vlm_calls, kv_hits = await self.actor._locate_batch(
                jpeg, targets, http, region=region,
            )
            if self.overlay is not None:
                color = "amber" if mode == "dry_run" else "cyan"
                first_box: tuple[float, float, float, float] | None = None
                for lbl, r in zip(targets, res_list, strict=True):
                    if r is not None and r.status == "found":
                        sbox = self.actor._bbox_to_screen(r.bbox, region)
                        if sbox is not None:
                            drawn_boxes.append([sbox[0], sbox[1], sbox[2], sbox[3]])
                            if first_box is None:
                                first_box = sbox
                            prefix = "DRY-RUN" if mode == "dry_run" else "GUIDE"
                            await self.overlay.box(*sbox, color=color, label=f"{prefix}: {lbl}")
                        if r.point is not None:
                            sx, sy = self.actor._norm_to_screen(r.point, region)
                            await self.overlay.cursor(sx, sy)
                if mode == "guide" and first_box is not None:
                    cx = max(20.0, min(self.actor.display_size[0] - 360.0, first_box[2] + 36.0))
                    cy = max(60.0, min(self.actor.display_size[1] - 120.0, first_box[1]))
                    if reply:
                        await self.overlay.card(cx, cy, 340, 92, reply)
                    # OpenAI-Seatbox-style directional pointer arrow from callout to target box
                    ax1 = cx - 6.0 if cx > first_box[2] else cx + 346.0
                    ay1 = cy + 28.0
                    ax2 = first_box[2] + 4.0 if cx > first_box[2] else first_box[0] - 4.0
                    ay2 = 0.5 * (first_box[1] + first_box[3])
                    drawn_arrows.append([ax1, ay1, ax2, ay2])
                    if hasattr(self.overlay, "arrow"):
                        await self.overlay.arrow(ax1, ay1, ax2, ay2, color="white")

        if self.overlay is not None:
            label = f"Dry-run ({len(steps)} steps, 0 clicks)" if mode == "dry_run" else f"Guide: {reply or 'highlighted'}"
            await self.overlay.status("done", label)

        # Guide-mode hover-to-clear ergonomics (DeskDive #211): clear boxes once user points inside a box
        if mode == "guide" and hover_clear_timeout_s > 0 and drawn_boxes and self.overlay is not None:
            await self.watch_guide_hover_clear(drawn_boxes, timeout_s=hover_clear_timeout_s)

        return ocr_hits, vlm_calls, kv_hits, drawn_boxes, drawn_arrows

    async def watch_guide_hover_clear(
        self,
        boxes: list[list[float]],
        *,
        timeout_s: float = 8.0,
        poll_interval_s: float = 0.08,
    ) -> bool:
        """Auto-clear guide overlay once the user moves their pointer inside any highlighted box (DeskDive #211)."""
        hypr = getattr(self.client, "hypr", None)
        if not boxes or self.overlay is None or hypr is None or not getattr(hypr, "available", False):
            return False
        deadline = asyncio.get_running_loop().time() + max(0.1, float(timeout_s))
        while asyncio.get_running_loop().time() < deadline:
            if self.actor._check_external_abort():
                await self.overlay.clear()
                return True
            pos = hypr.cursor_pos()
            if pos is not None:
                px, py = float(pos[0]), float(pos[1])
                if any(b[0] <= px <= b[2] and b[1] <= py <= b[3] for b in boxes):
                    await self.overlay.clear()
                    return True
            await asyncio.sleep(max(0.02, poll_interval_s))
        return False

    async def _collect_context_digest(self, region: tuple[int, int, int, int] | None) -> str:
        """Optionally collect compact structured CDP/AT-SPI context for the planner (capped to 1800 chars)."""
        fn = self.context_digest_fn
        if fn is None:
            return ""
        try:
            res = fn(region)
            if asyncio.iscoroutine(res):
                res = await res
            txt = str(res or "").strip()
            return txt[:1800]
        except Exception:
            return ""

    async def _collect_audio_context(self) -> str:
        """Optionally collect recent live desktop/seat audio transcript (capped to 1200 chars)."""
        fn = self.audio_context_fn
        if fn is None:
            return ""
        try:
            res = fn()
            if asyncio.iscoroutine(res):
                res = await res
            txt = str(res or "").strip()
            return txt[:1200]
        except Exception:
            return ""

    def _render_app_memory_block(self, goal: str, *, digest: str = "") -> str:
        """Render optional bounded AppMemoryStore hint block (<250 tokens)."""
        if self.app_memory is None:
            return ""
        try:
            app_class = self._infer_app_class(digest)
            return str(
                self.app_memory.render_memory_block(
                    app_class=app_class,
                    query=goal,
                    max_tokens=200,
                )
                or ""
            )
        except Exception:
            return ""

    @staticmethod
    def _infer_app_class(digest: str) -> str:
        for line in (digest or "").splitlines():
            low = line.lower()
            if "window:" in low or "app:" in low or "class:" in low:
                _, _, rhs = line.partition(":")
                tok = rhs.strip().split()[0] if rhs.strip() else ""
                if tok:
                    return tok.lower()[:48]
        return ""

    async def _plan_chunk_with_cli(
        self,
        cli_name: str,
        cli_path: str,
        goal: str,
        *,
        mode: str,
        region: tuple[int, int, int, int] | None,
        history: list[str],
        digest: str = "",
        reflection_hint: str = "",
    ) -> tuple[dict[str, Any] | None, str, bool]:
        """Zero-API-key planner delegating to local authenticated claude/codex/opencode/agy CLI (DeskDive #307)."""
        raw_jpeg = await self.actor._capture_masked(region=region)
        self._last_ungridded_jpeg = raw_jpeg
        strip_jpeg, _strip_meta = self._pop_transient_strip(raw_jpeg, speech_onsets=self._recent_speech_onsets())
        recall_jpeg, visual_mem_txt = self._prepare_visual_memory_payload()
        use_grid = (
            self.coordinate_grid is True
            or (self.coordinate_grid == "auto" and self.context_digest_fn is None)
        )
        jpeg = draw_coordinate_grid(raw_jpeg) if use_grid else raw_jpeg
        hist_txt = "\n".join(f"- {h}" for h in history[-8:]) if history else "(none)"
        img_path = ""
        strip_path = ""
        recall_path = ""
        try:
            with tempfile.NamedTemporaryFile(prefix="seatbox-plan-", suffix=".jpg", delete=False) as tf:
                img_path = tf.name
                tf.write(jpeg)
            if strip_jpeg:
                with tempfile.NamedTemporaryFile(prefix="seatbox-strip-", suffix=".jpg", delete=False) as sf:
                    strip_path = sf.name
                    sf.write(strip_jpeg)
            if recall_jpeg:
                with tempfile.NamedTemporaryFile(prefix="seatbox-recall-", suffix=".jpg", delete=False) as rf:
                    recall_path = rf.name
                    rf.write(recall_jpeg)
            mem_txt = self._format_working_memory()
            system_prompt, addenda_names = self._resolve_system_prompt(goal=goal, mode=mode, digest=digest)
            turn_parts = [
                f"Mode: {mode}\nGoal: {goal}",
                f"Previous rounds:\n{hist_txt}",
            ]
            if mem_txt:
                turn_parts.append(mem_txt)
            if visual_mem_txt:
                if recall_path:
                    turn_parts.append(f"[Pinned Visual Memory] (contact sheet path: {recall_path}):\n{visual_mem_txt}")
                else:
                    turn_parts.append(f"[Pinned Visual Memory]:\n{visual_mem_txt}")
            if strip_path:
                turn_parts.append(
                    f"Recent transient screen changes strip path: {strip_path}\n"
                    "(Shows brief flash reveals/overlays captured T-X.Xs before the current screen while the previous turn ran.)"
                )
            if digest:
                turn_parts.append(f"Structured UI digest:\n{digest}")
            app_mem_txt = self._render_app_memory_block(goal, digest=digest)
            if app_mem_txt:
                turn_parts.append(app_mem_txt)
            if reflection_hint:
                turn_parts.append(f"Reflection note: {reflection_hint}")
            turn_parts.append("Inspect the attached screenshot(s) and return ONLY the JSON object.")

            # Phase 1: Warm persistent BYOS CLI session (0ms cold start, cli_isolation, streaming deltas, token/turn rollover)
            can_use_warm = (
                self.warm_cli
                and cli_name in WARM_PROVIDER_ORDER
                and (self._warm_pool is not None or (bool(cli_path) and Path(cli_path).is_file()))
            )
            if can_use_warm:
                try:
                    pool = self._warm_pool or get_warm_provider_pool(isolated=self.cli_isolation)
                    if self.session_store is not None and pool.session_store is None:
                        pool.session_store = self.session_store
                    if self.profile_store is not None and pool.profile_store is None:
                        pool.profile_store = self.profile_store
                    if self.profile_name:
                        pool.set_profile(self.profile_name)
                    img_list = [p for p in (img_path, strip_path, recall_path) if p]
                    steps_parser = StepsFirstActionParser()
                    stall_guard = ThinkingStallGuard(effort=str(self.reasoning_effort or "low"))
                    t_turn = monotonic_ms()
                    first_action_ms = 0.0

                    async def _on_delta(delta: TurnDelta) -> None:
                        nonlocal first_action_ms
                        if delta.kind == "thought":
                            if self.thought_speculator is not None:
                                await self._handle_thought_speculation(delta.text, digest)
                            if stall_guard.observe("thought", delta.text):
                                await pool.cancel_active(cli_name)
                                raise ThinkingStallError(
                                    f"ThinkingStall ({stall_guard.thinking_ms:.0f}ms) on {cli_name}"
                                )
                        else:
                            stall_guard.observe("text", delta.text)
                            emitted = steps_parser.feed(delta.text)
                            if emitted and first_action_ms == 0.0:
                                first_action_ms = round(monotonic_ms() - t_turn, 2)

                    warm_res = await pool.send_turn(
                        cli_name,
                        WarmTurnRequest(
                            prompt="\n\n".join(turn_parts),
                            system_prompt=system_prompt,
                            image_paths=img_list,
                            model=self.planner_model,
                            effort=str(self.reasoning_effort or "low"),
                            new_session=(not history),
                            codex_fast=self.codex_fast,
                            timeout_s=60.0,
                        ),
                        executable=cli_path,
                        on_delta=_on_delta,
                        turn_summary_hint=goal[:120],
                        session_id=self.session_id or None,
                        goal_hint=goal[:200],
                    )
                    self._last_warm_meta = {
                        "warm_cli_hit": warm_res.warm_session_hit,
                        "compaction_rollover_ms": warm_res.rollover_ms,
                        "thinking_ms": warm_res.thinking_ms,
                        "first_action_ms": first_action_ms or warm_res.first_token_ms,
                        "prompt_addenda": addenda_names,
                        "context_ratio": warm_res.context_ratio,
                        "context_used_tokens": warm_res.context_used_tokens,
                        "context_window_tokens": warm_res.context_window_tokens,
                    }
                    parsed = _extract_json_object(warm_res.text)
                    if parsed is not None:
                        return parsed, "", bool(strip_jpeg)
                except ThinkingStallError as exc:
                    return None, f"thinking_stall:{cli_name}:{exc}", bool(strip_jpeg)
                except Exception:
                    # Cleanly fall back to legacy one-shot CLI invocation if warm transport unavailable
                    pass

            parts = [
                system_prompt,
                f"Screen screenshot path: {img_path}",
                *turn_parts,
            ]
            prompt = "\n\n".join(parts)
            fallback_cmd: list[str] | None = None
            if cli_name == "claude":
                cmd = [cli_path, "-p", prompt, "--output-format", "text"]
            elif cli_name == "codex":
                img_args = ["-i", img_path]
                if strip_path:
                    img_args += ["-i", strip_path]
                if recall_path:
                    img_args += ["-i", recall_path]
                fallback_cmd = [
                    cli_path,
                    "exec",
                    "--skip-git-repo-check",
                    "--ephemeral",
                    "-s",
                    "read-only",
                    *img_args,
                    "--",
                    prompt,
                ]
                cmd = [
                    cli_path,
                    "exec",
                    "--skip-git-repo-check",
                    "--ephemeral",
                    "-s",
                    "read-only",
                    *img_args,
                    "--ignore-user-config",
                    "--ignore-rules",
                    "--effort",
                    "low",
                    "--no-read-memories",
                    "--no-subagents",
                    "--disable",
                    "hooks",
                    "--web-search",
                    "disabled",
                    "-C",
                    str(Path(img_path).parent),
                    "--",
                    prompt,
                ]
            elif cli_name == "agy":
                cmd = [
                    cli_path,
                    "-p",
                    prompt,
                    "--output-format",
                    "text",
                    "--effort",
                    "low",
                    "--disable-slash-commands",
                    "--add-dir",
                    str(Path(img_path).parent),
                ]
            else:
                cmd = [cli_path, "run", prompt]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
            raw = stdout.decode("utf-8", errors="replace").strip()
            err_raw = stderr.decode("utf-8", errors="replace").strip()
            if proc.returncode != 0 and not raw and fallback_cmd is not None and "unexpected argument" in err_raw.lower():
                proc = await asyncio.create_subprocess_exec(
                    *fallback_cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
                raw = stdout.decode("utf-8", errors="replace").strip()
                err_raw = stderr.decode("utf-8", errors="replace").strip()
            if proc.returncode != 0 and not raw:
                err_s = err_raw[:160]
                return None, f"cli_planner_failed:{cli_name}:{err_s}", bool(strip_jpeg)
            parsed = _extract_json_object(raw)
            if parsed is None:
                return None, f"cli_planner_invalid_json:{cli_name}:{raw[:120]}", bool(strip_jpeg)
            return parsed, "", bool(strip_jpeg)
        except Exception as exc:
            return None, f"cli_planner_error:{cli_name}:{type(exc).__name__}:{exc}", bool(strip_jpeg)
        finally:
            for p in (img_path, strip_path, recall_path):
                if p:
                    with contextlib.suppress(OSError):
                        os.unlink(p)

    async def _plan_chunk_with_llm(
        self,
        goal: str,
        *,
        mode: str,
        region: tuple[int, int, int, int] | None,
        history: list[str],
        http: httpx.AsyncClient,
        messages: list[dict[str, Any]] | None = None,
        round_num: int = 1,
        last_feedback: str = "",
        reflection_hint: str = "",
    ) -> tuple[dict[str, Any] | None, str, str, int, int, bool]:
        digest = await self._collect_context_digest(region)
        dsp = getattr(self.audio_source, "dsp", None)
        if dsp is not None:
            digest = (digest + "\n" + dsp.summary()).strip()
        audio_txt = await self._collect_audio_context()
        if audio_txt:
            all_lines = [ln.strip() for ln in audio_txt.splitlines() if ln.strip()]
            new_lines = [ln for ln in all_lines if ln not in self._seen_audio_lines]
            self._seen_audio_lines.update(all_lines)
            if len(self._seen_audio_lines) > 256:
                self._seen_audio_lines = set(all_lines)
            if new_lines:
                audio_block = (
                    "[NEW SPOKEN INSTRUCTION — ACT IMMEDIATELY]:\n"
                    + "\n".join(new_lines)
                    + "\n[Live Audio Transcript]:\n"
                    + audio_txt
                )
            else:
                audio_block = f"[Live Audio Transcript]:\n{audio_txt}"
            digest = f"{digest}\n{audio_block}".strip() if digest else audio_block
        endpoint = normalize_pointing_url(self.planner_url) if self.planner_url else ""
        if not endpoint:
            cli_hit = detect_cli_planner(self.planner_cli)
            if cli_hit is not None:
                obj, err, had_strip = await self._plan_chunk_with_cli(
                    cli_hit[0], cli_hit[1], goal,
                    mode=mode, region=region, history=history,
                    digest=digest, reflection_hint=reflection_hint,
                )
                return obj, err, "cli_planner", 0, 0, had_strip
            return None, "no_planner_configured: set SEATBOX_API_BASE + SEATBOX_MODEL or SEATBOX_PLANNER_CLI=auto", "chunk_planner", 0, 0, False
        model = self.planner_model or "qwen3-vl:2b-instruct"
        raw_jpeg = await self.actor._capture_masked(region=region)
        self._last_ungridded_jpeg = raw_jpeg
        speech_onsets = self._recent_speech_onsets()
        strip_jpeg, strip_meta = self._pop_transient_strip(raw_jpeg, speech_onsets=speech_onsets)
        recall_jpeg, visual_mem_txt = self._prepare_visual_memory_payload()
        self._trace("observation", jpeg=raw_jpeg, strip=strip_jpeg)
        if strip_meta and speech_onsets:
            # Align each recent utterance with the nearest numbered tile in the attached strip
            align_lines: list[str] = []
            for _ts, age_s, txt in speech_onsets[-4:]:
                best_idx, best_age, _tag = min(strip_meta, key=lambda m: abs(m[1] - age_s))
                if abs(best_age - age_s) <= 4.5:
                    align_lines.append(f'T-{age_s:.1f}s (onset at strip #{best_idx}): "{txt}"')
            if align_lines:
                align_block = "[Audio-Visual Timeline Alignment]:\n" + "\n".join(align_lines)
                digest = f"{digest}\n{align_block}".strip() if digest else align_block
        use_grid = (
            self.coordinate_grid is True
            or (self.coordinate_grid == "auto" and self.context_digest_fn is None)
        )
        jpeg = draw_coordinate_grid(raw_jpeg) if use_grid else raw_jpeg
        img_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        strip_uri = (
            "data:image/jpeg;base64," + base64.b64encode(strip_jpeg).decode("ascii")
            if strip_jpeg
            else ""
        )
        recall_uri = (
            "data:image/jpeg;base64," + base64.b64encode(recall_jpeg).decode("ascii")
            if recall_jpeg
            else ""
        )
        recall_img_num = 3 if strip_uri else 2
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.planner_api_key:
            headers["Authorization"] = f"Bearer {self.planner_api_key}"

        mem_txt = self._format_working_memory()
        app_mem_txt = self._render_app_memory_block(goal, digest=digest)
        if app_mem_txt:
            mem_txt = f"{mem_txt}\n\n{app_mem_txt}".strip() if mem_txt else app_mem_txt
        system, addenda_names = self._resolve_system_prompt(goal=goal, mode=mode, digest=digest)
        self._last_warm_meta["prompt_addenda"] = addenda_names
        use_prefix = self.conversation_mode == "prefix_cache" and messages is not None
        appended_user = False
        if use_prefix:
            assert messages is not None
            if not messages:
                messages.append({"role": "system", "content": system})
            turn_lines = [f"Round {round_num} | Mode: {mode}"]
            if round_num == 1:
                turn_lines.append(f"Goal: {goal}")
                if self.realtime and self.profile == "realtime":
                    turn_lines.append(_TURN1_STRATEGY_CHECKLIST)
            if mem_txt:
                turn_lines.append(mem_txt)
            if visual_mem_txt:
                if recall_uri:
                    turn_lines.append(
                        f"[Pinned Visual Memory] (contact sheet attached as image {recall_img_num}):\n{visual_mem_txt}"
                    )
                else:
                    turn_lines.append(f"[Pinned Visual Memory]:\n{visual_mem_txt}")
            if last_feedback:
                turn_lines.append(f"Previous round outcome: {last_feedback}")
            if strip_uri:
                turn_lines.append(
                    "[Transient screen changes strip attached as image 2: shows brief flash reveals/overlays that appeared T-X.Xs before the current screenshot.]"
                )
            if digest:
                turn_lines.append(f"Structured UI digest:\n{digest}")
            if reflection_hint:
                turn_lines.append(f"[Reflect] {reflection_hint}")
            turn_lines.append("Return ONLY valid JSON for the next chunk.")
            user_content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": img_uri}}]
            if strip_uri:
                user_content.append({"type": "image_url", "image_url": {"url": strip_uri}})
            if recall_uri:
                user_content.append({"type": "image_url", "image_url": {"url": recall_uri}})
            user_content.append({"type": "text", "text": "\n".join(turn_lines)})
            messages.append({"role": "user", "content": user_content})
            appended_user = True
            outbound_messages = prune_prefix_messages(
                messages,
                max_in_prefix_images=self.max_in_prefix_images,
                max_prefix_turns=self.max_prefix_turns,
            )
        else:
            hist_txt = "\n".join(f"- {h}" for h in history[-4:]) if history else "(none)"
            parts = [f"Mode: {mode}", f"Goal: {goal}", f"Previous rounds:\n{hist_txt}"]
            if mem_txt:
                parts.append(mem_txt)
            if visual_mem_txt:
                if recall_uri:
                    parts.append(
                        f"[Pinned Visual Memory] (contact sheet attached as image {recall_img_num}):\n{visual_mem_txt}"
                    )
                else:
                    parts.append(f"[Pinned Visual Memory]:\n{visual_mem_txt}")
            if strip_uri:
                parts.append(
                    "[Transient screen changes strip attached as image 2: shows brief flash reveals/overlays captured T-X.Xs before the current screen.]"
                )
            if digest:
                parts.append(f"Structured UI digest:\n{digest}")
            if reflection_hint:
                parts.append(f"[Reflect] {reflection_hint}")
            parts.append("Return JSON now.")
            st_content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": img_uri}}]
            if strip_uri:
                st_content.append({"type": "image_url", "image_url": {"url": strip_uri}})
            if recall_uri:
                st_content.append({"type": "image_url", "image_url": {"url": recall_uri}})
            st_content.append({"type": "text", "text": "\n".join(parts)})
            outbound_messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": st_content},
            ]

        def _rollback_dangling_user() -> None:
            nonlocal appended_user
            if appended_user and messages is not None and messages and messages[-1].get("role") == "user":
                messages.pop()
                appended_user = False

        total_ptoks = 0
        total_ctoks = 0
        recovered_400 = False
        now_t = time.monotonic()
        model_chain = [model] + [m for m in self.planner_fallback_models if m != model]
        # Prefer models not currently in 429 cooldown, while keeping primary as final fallback
        ready_models = [m for m in model_chain if self._model_cooldowns.get(m, 0.0) <= now_t]
        ordered_models = ready_models + [m for m in model_chain if m not in ready_models]
        eff_reasoning = self.reasoning_effort
        if eff_reasoning == "adaptive":
            eff_reasoning = "low" if (round_num <= 1 or bool(reflection_hint)) else "none"
        for attempt in range(2):
            model_idx = 0
            payload: dict[str, Any] = {
                "model": ordered_models[0],
                "temperature": 0.0,
                "max_tokens": 1024 if self.realtime else 4096,
                "messages": outbound_messages,
            }
            if eff_reasoning and self._supports_reasoning_effort:
                payload["reasoning_effort"] = eff_reasoning
            if self.json_mode and self._supports_json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp: httpx.Response | None = None
                for http_try in range(5):
                    try:
                        resp, data = await self.transport.send(http, endpoint, headers, payload)
                    finally:
                        self._trace("request", **self.transport.last)
                    if resp.status_code in (429, 502, 503, 504) and http_try < 4:
                        if resp.status_code == 429:
                            ra_hdr = resp.headers.get("retry-after", "").strip()
                            try:
                                cd = min(30.0, max(8.0, float(ra_hdr))) if ra_hdr else 12.0
                            except ValueError:
                                cd = 12.0
                            self._model_cooldowns[payload["model"]] = time.monotonic() + cd
                        if model_idx + 1 < len(ordered_models):
                            model_idx += 1
                            payload["model"] = ordered_models[model_idx]
                            continue
                        if self.realtime:
                            if resp.status_code == 429 or http_try >= 1:
                                resp.raise_for_status()
                            await asyncio.sleep(0.35)
                            continue
                        ra = resp.headers.get("retry-after", "").strip()
                        try:
                            wait_s = min(15.0, max(1.0, float(ra))) if ra else min(10.0, 1.5 * (2 ** http_try))
                        except ValueError:
                            wait_s = min(10.0, 1.5 * (2 ** http_try))
                        await asyncio.sleep(wait_s)
                        continue
                    if resp.status_code == 400 and (
                        "reasoning_effort" in payload or "response_format" in payload
                    ):
                        # Strip optional latency/JSON params if upstream rejects them and retry immediately
                        if "reasoning_effort" in payload:
                            payload.pop("reasoning_effort", None)
                            self._supports_reasoning_effort = False
                        if "response_format" in payload:
                            payload.pop("response_format", None)
                            self._supports_json_mode = False
                        continue
                    if (
                        resp.status_code == 400
                        and not recovered_400
                        and use_prefix
                        and messages is not None
                        and len(outbound_messages) > 2
                    ):
                        # Upstream rejected long/multimodal prefix -> compact aggressively and retry once
                        recovered_400 = True
                        outbound_messages = prune_prefix_messages(
                            messages,
                            max_in_prefix_images=1,
                            max_prefix_turns=3,
                            flatten_text_only=True,
                        )
                        payload["messages"] = outbound_messages
                        continue
                    resp.raise_for_status()
                    break
                assert resp is not None
                resp.raise_for_status()
                ptoks, ctoks = extract_prompt_cache_usage(data)
                total_ptoks += ptoks
                total_ctoks += ctoks
                raw = _extract_text_from_content(data["choices"][0]["message"]["content"])
                parsed = _extract_json_object(raw)
                if parsed is not None:
                    if use_prefix and messages is not None:
                        messages.append({"role": "assistant", "content": raw})
                        appended_user = False
                        _compact_prefix_history(messages, max_in_prefix_images=self.max_in_prefix_images)
                    return parsed, "", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
                # Resilient 1-retry repair on malformed JSON (MiniSeatbox #95)
                if attempt == 0:
                    repair_msgs = list(outbound_messages) + [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": 'Your reply was not valid JSON. Return ONLY a JSON object with keys "done", "reply", and "steps".',
                        },
                    ]
                    outbound_messages = repair_msgs
                    continue
                _rollback_dangling_user()
                return None, f"planner_invalid_json:{raw[:120]}", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
            except asyncio.CancelledError:
                _rollback_dangling_user()
                raise
            except Exception as exc:
                _rollback_dangling_user()
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else ""
                return None, f"planner_error:{type(exc).__name__}:{status}", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
        _rollback_dangling_user()
        return None, "planner_invalid_json:empty", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)

    async def execute(
        self,
        instruction: str,
        *,
        mode: str = "live",  # "live" | "dry_run" | "guide"
        region: tuple[int, int, int, int] | None = None,
        max_rounds: int = 16,
        hover_clear_timeout_s: float = 0.0,
    ) -> DoResult:
        """Execute any natural-language instruction via Tier-0 1ms grammar -> Tier-1 Split-Brain ChunkPlanner."""
        t0 = monotonic_ms()
        eff_mode = mode if mode in ("live", "dry_run", "guide") else "live"
        self._cancel.clear()
        own_http = self._session is None and self._http_client is None
        http = self._session or self._http_client or pooled_client()
        self.actor._http_client = http
        try:
            # Tier 0: <1 ms deterministic instant command grammar (ZERO LLM calls, £0)
            plan = self.instant.parse(instruction, region=region)
            if plan.matched:
                described = describe_plan(plan)
                if eff_mode in ("dry_run", "guide"):
                    ocr_h, vlm_c, kv_h, g_boxes, g_arrows = await self._preview_steps_without_acting(
                        plan.steps, mode=eff_mode, reply=plan.summary, region=region, http=http,
                        hover_clear_timeout_s=hover_clear_timeout_s,
                    )
                    return DoResult(
                        ok=True,
                        status="dry_run" if eff_mode == "dry_run" else "guided",
                        mode=eff_mode,
                        route="instant_local",
                        reply=plan.summary,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=0,
                        clicks_executed=0,
                        fast_ocr_hits=ocr_h,
                        vlm_calls=vlm_c,
                        kv_cache_hits=kv_h,
                        conversation_mode=self.conversation_mode,
                        planned_steps=described,
                        guide_boxes=g_boxes,
                        guide_arrows=g_arrows,
                    )

                if plan.focus_target:
                    hypr = getattr(self.client, "hypr", None)
                    if hypr is not None and hypr.available:
                        win = hypr.find_window(window=plan.focus_target)
                        if not win:
                            return DoResult(
                                ok=False,
                                status="error",
                                mode=eff_mode,
                                route="instant_local",
                                error=f"window_not_found:{plan.focus_target}",
                                total_ms=round(monotonic_ms() - t0, 2),
                                conversation_mode=self.conversation_mode,
                                planned_steps=described,
                            )
                        hypr.focus_window(address=win.get("address"))
                        if self.overlay is not None:
                            await self.overlay.status("done", f"Focused {win.get('class') or plan.focus_target}")
                        return DoResult(
                            ok=True,
                            status="completed",
                            mode=eff_mode,
                            route="instant_local",
                            reply=f"Focused {win.get('title') or plan.focus_target}",
                            total_ms=round(monotonic_ms() - t0, 2),
                            conversation_mode=self.conversation_mode,
                            planned_steps=described,
                        )
                    return DoResult(
                        ok=False,
                        status="unavailable",
                        mode=eff_mode,
                        route="instant_local",
                        error="hyprland_ipc_unavailable",
                        total_ms=round(monotonic_ms() - t0, 2),
                        conversation_mode=self.conversation_mode,
                        planned_steps=described,
                    )

                res: ActorRunResult = await self.actor.run_chunk(plan.steps)
                return DoResult(
                    ok=res.ok,
                    status=res.status,
                    mode=eff_mode,
                    route="instant_local",
                    reply=plan.summary,
                    total_ms=round(monotonic_ms() - t0, 2),
                    planner_calls=0,
                    clicks_executed=res.clicks_executed,
                    fast_ocr_hits=res.fast_ocr_hits,
                    vlm_calls=res.vlm_calls,
                    kv_cache_hits=res.kv_cache_hits,
                    conversation_mode=self.conversation_mode,
                    planned_steps=described,
                    review_prompt=res.review_prompt,
                    takeover=res.takeover,
                    effect_warnings=res.effect_warnings,
                )

            # Tier 1: Split-brain multi-step chunk planner (prefix_cache rolling context + smart reflection)
            if self._memory_goal and self._memory_goal != instruction:
                self.reset_memory()
            self._memory_goal = instruction
            self.actor._active_goal = instruction

            if self.enable_visual_stream and hasattr(self.client, "capture"):
                self._visual_stream = VisualEventStream(
                    self.client,
                    overlay=self.overlay,
                    region=self.actor._resolve_effective_region(region),
                    mask_fn=self.actor._apply_privacy_mask,
                )
                await self._visual_stream.start()

            history: list[str] = []
            conv_messages: list[dict[str, Any]] = []
            total_clicks = 0
            total_ocr = 0
            total_vlm = 0
            total_kv = 0
            total_ptoks = 0
            total_ctoks = 0
            planner_calls = 0
            rounds_exec = 0
            reflect_triggers = 0
            transient_strips = 0
            stall_count = 0
            last_step_sig = ""
            last_feedback = ""
            pending_reflect = ""
            all_planned: list[dict[str, Any]] = []
            all_warnings: list[dict[str, Any]] = []
            last_reply = ""
            route_used = "chunk_planner"

            def _hit_rate() -> float:
                return round(total_ctoks / total_ptoks, 4) if total_ptoks > 0 else 0.0

            def _sync_telemetry() -> None:
                self.last_telemetry = {
                    "route": route_used,
                    "planner_calls": planner_calls,
                    "rounds_executed": rounds_exec,
                    "clicks_executed": total_clicks,
                    "fast_ocr_hits": total_ocr,
                    "vlm_calls": total_vlm,
                    "kv_cache_hits": total_kv,
                    "prompt_tokens": total_ptoks,
                    "cached_prompt_tokens": total_ctoks,
                    "kv_cache_hit_rate": _hit_rate(),
                    "reflection_triggers": reflect_triggers,
                    "transient_strips_attached": transient_strips,
                    "working_memory_keys": len(self.working_memory),
                    "visual_memory_keys": len(self.visual_memory),
                    "conversation_mode": self.conversation_mode,
                    "planned_steps_count": len(all_planned),
                }

            for rnd in range(1, max(1, max_rounds) + 1):
                rounds_exec = rnd
                if self.overlay is not None:
                    await self.overlay.status("working", f"Planning chunk {rnd}: {instruction[:48]}")
                if self._visual_stream is not None:
                    self._visual_stream.resume()
                turn_start = monotonic_ms()
                plan_obj, err, route_used, ptoks, ctoks, had_strip = await self._plan_chunk_with_llm(
                    instruction,
                    mode=eff_mode,
                    region=region,
                    history=history,
                    http=http,
                    messages=conv_messages if self.conversation_mode == "prefix_cache" else None,
                    round_num=rnd,
                    last_feedback=last_feedback,
                    reflection_hint=pending_reflect,
                )
                pending_reflect = ""
                planner_calls += 1
                total_ptoks += ptoks
                total_ctoks += ctoks
                if had_strip:
                    transient_strips += 1
                _sync_telemetry()
                self._trace("plan", latency_ms=round(monotonic_ms() - turn_start, 2),
                            round=rnd, route=route_used, ok=plan_obj is not None,
                            kinds=[str(s.get("kind", "")) for s in ((plan_obj or {}).get("steps") or []) if isinstance(s, dict)])
                if self._cancel.is_set():
                    return DoResult(ok=False, status="aborted", mode=eff_mode, route=route_used,
                                    total_ms=round(monotonic_ms() - t0, 2))
                if plan_obj is None:
                    return DoResult(
                        ok=False,
                        status="unavailable" if err.startswith("no_planner_configured") else "error",
                        mode=eff_mode,
                        route=route_used,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                        error=err,
                    )

                self._apply_memory_updates(plan_obj, source_jpeg=self._last_ungridded_jpeg)
                _sync_telemetry()
                last_reply = str(plan_obj.get("reply") or "")
                raw_steps = plan_obj.get("steps") if isinstance(plan_obj.get("steps"), list) else []
                try:
                    steps = _parse_steps_list(raw_steps, region)
                except (TypeError, ValueError, OverflowError):
                    last_feedback = "Invalid action fields. Check numeric types and required parameters."
                    continue
                all_planned.extend(s for s in raw_steps if isinstance(s, dict))

                if bool(plan_obj.get("done")) and not steps:
                    if self.overlay is not None:
                        await self.overlay.status("done", last_reply or "Done")
                    return DoResult(
                        ok=True,
                        status="completed" if eff_mode == "live" else ("dry_run" if eff_mode == "dry_run" else "guided"),
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                    )

                if eff_mode in ("dry_run", "guide"):
                    ocr_h, vlm_c, kv_h, g_boxes, g_arrows = await self._preview_steps_without_acting(
                        steps, mode=eff_mode, reply=last_reply, region=region, http=http,
                        hover_clear_timeout_s=hover_clear_timeout_s,
                    )
                    total_ocr += ocr_h
                    total_vlm += vlm_c
                    total_kv += kv_h
                    return DoResult(
                        ok=True,
                        status="dry_run" if eff_mode == "dry_run" else "guided",
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=0,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        guide_boxes=g_boxes,
                        guide_arrows=g_arrows,
                    )

                if not steps and self.realtime and not bool(plan_obj.get("done")) and not self._has_fresh_pending_visual_recall():
                    # Event-driven wait on no-op turns: avoid tight-loop API polling during animations/transitions/partner turns.
                    base_vis = self._visual_stream.events_recorded if self._visual_stream is not None else 0
                    base_aud = (
                        len([e for e in self.audio_source.speech_since(0) if not getattr(e, "partial", False)])
                        if self.audio_source is not None and hasattr(self.audio_source, "speech_since")
                        else 0
                    )
                    wait_start = time.monotonic()
                    min_wait_end = wait_start + 1.2
                    wait_end = wait_start + 6.0
                    while time.monotonic() < wait_end and not self._cancel.is_set():
                        if time.monotonic() >= min_wait_end:
                            if self._visual_stream is not None and (self._visual_stream.events_recorded - base_vis) >= 4:
                                break
                            if (
                                self.audio_source is not None
                                and hasattr(self.audio_source, "speech_since")
                                and len([e for e in self.audio_source.speech_since(0) if not getattr(e, "partial", False)]) > base_aud
                            ):
                                break
                        await asyncio.sleep(0.08)

                if self._visual_stream is not None:
                    self._visual_stream.pause()
                try:
                    run_res = await self.actor.run_chunk(steps)
                finally:
                    if self._visual_stream is not None:
                        self._visual_stream.resume()
                total_clicks += run_res.clicks_executed
                if run_res.clicks_executed > 0 and run_res.status == "completed" and not bool(plan_obj.get("done")):
                    # Give compositor/browser >=1 frame to render UI transitions (e.g. dismissing Start modal)
                    await asyncio.sleep(0.065)
                self._trace("actions", status=run_res.status, clicks=run_res.clicks_executed,
                            steps=[{"kind": o.kind, "elapsed_ms": o.elapsed_ms, "status": o.status,
                                    "metrics": {k: v for k, v in o.detail.items() if isinstance(v, (int, float))}}
                                   for o in run_res.steps])
                total_ocr += run_res.fast_ocr_hits
                total_vlm += run_res.vlm_calls
                total_kv += run_res.kv_cache_hits
                all_warnings.extend(run_res.effect_warnings)
                _sync_telemetry()

                if run_res.status in ("blocked_safety", "aborted", "user_takeover"):
                    return DoResult(
                        ok=False,
                        status=run_res.status,
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        review_prompt=run_res.review_prompt,
                        takeover=run_res.takeover,
                        effect_warnings=all_warnings,
                    )
                if run_res.status == "steered":
                    last_feedback = f"Steered by user: {run_res.steering_message}"
                    history.append(f"Round {rnd} steered by user: {run_res.steering_message}")
                    instruction = run_res.steering_message
                    self.actor._active_goal = instruction
                    stall_count = 0
                    continue
                if run_res.ok and bool(plan_obj.get("done")):
                    return DoResult(
                        ok=True,
                        status="completed",
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                    )

                # Track stalls for smart reflection without false-triggering on scroll/key steps (MiniSeatbox #100)
                step_sig = json.dumps(raw_steps, sort_keys=True)
                nav_only = bool(steps) and all(st.kind in ("scroll", "key", "hotkey", "wait_settle") for st in steps)
                not_found_targets = [
                    str(o.detail.get("target") or "")
                    for o in run_res.steps
                    if o.status == "not_found"
                ]
                blocked_chrome = [
                    str(o.detail.get("chrome_control") or o.detail.get("target") or "")
                    for o in run_res.steps
                    if o.status == "blocked_chrome"
                ]
                had_problem = (
                    run_res.status == "escalate_planner"
                    or bool(run_res.effect_warnings)
                    or (not nav_only and step_sig == last_step_sig)
                )
                last_step_sig = step_sig
                if had_problem:
                    stall_count += 1
                else:
                    stall_count = 0

                fb_bits = [f"status={run_res.status}", f"clicks={run_res.clicks_executed}"]
                if run_res.steps and run_res.steps[-1].status != "ok":
                    fb_bits.append(f"last action={run_res.steps[-1].kind}:{run_res.steps[-1].status}")
                if not_found_targets:
                    fb_bits.append(f"not_found={not_found_targets}")
                if blocked_chrome:
                    fb_bits.append(
                        f"blocked_chrome_control={blocked_chrome} (do NOT click header/audio/exit chrome unless explicitly asked)"
                    )
                if run_res.effect_warnings:
                    fb_bits.append(f"warnings={len(run_res.effect_warnings)} (no visual change)")
                last_feedback = ", ".join(fb_bits)
                reply_snip = f" reply={last_reply[:600]!r}" if last_reply else ""
                history.append(f"Round {rnd} {last_feedback}{reply_snip}")

                if self.smart_reflect and stall_count >= 2:
                    reflect_triggers += 1
                    pending_reflect = (
                        f"Two consecutive rounds stalled ({last_feedback}). "
                        "Re-read the current screen carefully and pick a different action, scroll, hotkey, or exact visible label."
                    )
                    stall_count = 0

            return DoResult(
                ok=True,
                status="completed",
                mode=eff_mode,
                route=route_used,
                reply=last_reply,
                total_ms=round(monotonic_ms() - t0, 2),
                planner_calls=planner_calls,
                clicks_executed=total_clicks,
                fast_ocr_hits=total_ocr,
                vlm_calls=total_vlm,
                kv_cache_hits=total_kv,
                conversation_mode=self.conversation_mode,
                rounds_executed=rounds_exec,
                prompt_tokens=total_ptoks,
                cached_prompt_tokens=total_ctoks,
                kv_cache_hit_rate=_hit_rate(),
                reflection_triggers=reflect_triggers,
                transient_strips_attached=transient_strips,
                working_memory=dict(self.working_memory),
                planned_steps=all_planned,
                effect_warnings=all_warnings,
                profile=self.profile,
                transport=self.transport_kind,
                capabilities=list(self.capabilities),
            )
        finally:
            self._last_ungridded_jpeg = b""
            if self._visual_stream is not None:
                with contextlib.suppress(Exception):
                    await self._visual_stream.stop()
                self._visual_stream = None
            if own_http:
                self.actor._http_client = None
                await http.aclose()
